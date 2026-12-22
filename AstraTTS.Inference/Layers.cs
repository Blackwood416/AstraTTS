using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>
/// Dense 1D convolution over channel-major [C, T] buffers.
/// - kernel==1, padding==0 uses pre-packed <see cref="NativeBlas.SgemmPackedB"/> over [T, C].
/// - Large dilation (&gt;=16) or large WaveNet-like kernels (&gt;=512x512, k&lt;=5) use tap-wise
///   pre-packed <see cref="NativeBlas.SgemmPackedB"/> to avoid massive halo tile blowup.
/// - Other AVX2/FMA convolutions use a fused direct 4x16 convolution with shared tile fills
///   when tileCount &lt; threads and vectorized tail handling.
/// </summary>
internal sealed class Conv1d
{
    private readonly int _inChannels;
    private readonly int _outChannels;
    private readonly int _kernel;
    private readonly int _dilation;
    private readonly int _padding;
    private readonly float[][] _weightTaps;
    private readonly float[]? _packedK1;
    private readonly float[][]? _packedTaps;
    private readonly float[] _bias;

    public Conv1d(Dictionary<string, SafeTensor> tensors, string prefix, int dilation = 1, int? padding = null)
    {
        var weight = tensors[prefix + ".weight"];
        if (weight.Shape.Length != 3) throw new InvalidDataException($"{prefix}.weight must rank 3");
        _outChannels = weight.Shape[0];
        _inChannels = weight.Shape[1];
        _kernel = weight.Shape[2];
        _dilation = dilation;
        _padding = padding ?? ((_kernel - 1) * dilation) / 2;
        _bias = tensors[prefix + ".bias"].Data;

        if (_kernel == 1 && _padding == 0 && _outChannels > 4)
        {
            var wt = new float[checked(_inChannels * _outChannels)];
            for (int o = 0; o < _outChannels; o++)
            {
                int oBase = o * _inChannels;
                for (int c = 0; c < _inChannels; c++)
                    wt[c * _outChannels + o] = weight.Data[oBase + c];
            }
            _packedK1 = NativeBlas.PackWeightB(wt, _inChannels, _outChannels);
            _weightTaps = Array.Empty<float[]>();
            return;
        }

        if (MathOps.HasAvx2Fma && _kernel > 1 && _outChannels > 4 &&
            (_dilation >= 16 || (_inChannels >= 512 && _outChannels >= 512 && _kernel <= 5)))
        {
            _packedTaps = new float[_kernel][];
            int tapSize = checked(_inChannels * _outChannels);
            for (int k = 0; k < _kernel; k++)
            {
                var wt = new float[tapSize];
                for (int o = 0; o < _outChannels; o++)
                {
                    int oBase = o * _inChannels;
                    for (int c = 0; c < _inChannels; c++)
                        wt[c * _outChannels + o] = weight.Data[(oBase + c) * _kernel + k];
                }
                _packedTaps[k] = NativeBlas.PackWeightB(wt, _inChannels, _outChannels);
            }
            _weightTaps = Array.Empty<float[]>();
            return;
        }

        _weightTaps = new float[_kernel][];
        int size = checked(_outChannels * _inChannels);
        for (int k = 0; k < _kernel; k++)
        {
            var tap = new float[size];
            for (int o = 0; o < _outChannels; o++)
            {
                int oBase = o * _inChannels;
                for (int c = 0; c < _inChannels; c++)
                    tap[oBase + c] = weight.Data[(oBase + c) * _kernel + k];
            }
            _weightTaps[k] = tap;
        }
    }

    public int InChannels => _inChannels;
    public int OutChannels => _outChannels;

    /// <summary>
    /// Runs leaky-ReLU (when <paramref name="leakySlope"/> != 0) followed by the convolution.
    /// Applying the activation while copying into the tile buffer avoids a separate full-size
    /// activation pass and allocation in ResBlock1.
    /// </summary>
    public float[] Forward(float[] x, int frames, float leakySlope = 0f)
    {
        if (_packedK1 != null) return ForwardK1(x, frames, leakySlope);
        if (_packedTaps != null) return ForwardTapPacked(x, frames, leakySlope);
        if (_outChannels <= 4) return ForwardSmallOutput(x, frames, leakySlope);
        if (Avx2.IsSupported && Fma.IsSupported && _outChannels % MR == 0)
            return ForwardFusedAvx(x, frames, leakySlope);
        return ForwardTapGemm(x, frames, leakySlope);
    }

    private unsafe float[] ForwardK1(float[] x, int frames, float leakySlope)
    {
        int st = Math.Min(Math.Max(1, NativeBlas.Threads), 12);
        var output = new float[checked(_outChannels * frames)];
        if (frames == 1)
        {
            float[] xIn = x;
            float[]? rented = null;
            if (leakySlope != 0f)
            {
                rented = ArrayPool<float>.Shared.Rent(_inChannels);
                xIn = rented;
                for (int c = 0; c < _inChannels; c++)
                {
                    float v = x[c];
                    xIn[c] = v >= 0f ? v : v * leakySlope;
                }
            }
            try
            {
                NativeBlas.SgemmPackedB(1, _outChannels, _inChannels, xIn, _inChannels, _packedK1!,
                                        output, _outChannels, maxThreads: st);
            }
            finally
            {
                if (rented != null) ArrayPool<float>.Shared.Return(rented);
            }
            fixed (float* op = output, bp = _bias)
            {
                int o = 0;
                if (MathOps.HasAvx2Fma)
                {
                    for (; o + 8 <= _outChannels; o += 8)
                        Avx.Store(op + o, Avx.Add(Avx.LoadVector256(op + o), Avx.LoadVector256(bp + o)));
                }
                for (; o < _outChannels; o++) op[o] += bp[o];
            }
            return output;
        }

        int inLen = checked(frames * _inChannels);
        int outLen = checked(frames * _outChannels);
        var xTM = ArrayPool<float>.Shared.Rent(inLen);
        var yTM = ArrayPool<float>.Shared.Rent(outLen);
        try
        {
            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, NativeBlas.Threads) };
            TransposeCToT(x, _inChannels, frames, xTM, leakySlope, po);
            NativeBlas.SgemmPackedB(frames, _outChannels, _inChannels, xTM, _inChannels, _packedK1!,
                                    yTM, _outChannels, maxThreads: st);
            TransposeTToCAddBias(yTM, _outChannels, frames, _bias, output, po);
            return output;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xTM);
            ArrayPool<float>.Shared.Return(yTM);
        }
    }

    private unsafe float[] ForwardTapPacked(float[] x, int frames, float leakySlope)
    {
        int st = Math.Min(Math.Max(1, NativeBlas.Threads), 12);
        var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, NativeBlas.Threads) };
        var output = new float[checked(_outChannels * frames)];
        int inLen = checked(frames * _inChannels);
        int outLen = checked(frames * _outChannels);
        var xTM = ArrayPool<float>.Shared.Rent(inLen);
        var xTap = ArrayPool<float>.Shared.Rent(inLen);
        var yTM = ArrayPool<float>.Shared.Rent(outLen);
        try
        {
            TransposeCToT(x, _inChannels, frames, xTM, leakySlope, po);
            int rowBytes = _inChannels * sizeof(float);
            var taps = _packedTaps!;
            for (int k = 0; k < _kernel; k++)
            {
                int shift = k * _dilation - _padding;
                if (shift == 0)
                {
                    NativeBlas.SgemmPackedB(frames, _outChannels, _inChannels, xTM, _inChannels, taps[k],
                                            yTM, _outChannels, accumulate: k > 0, maxThreads: st);
                }
                else
                {
                    int tStart = Math.Max(0, -shift);
                    int tEnd = Math.Min(frames, frames - shift);
                    int copyCount = Math.Max(0, tEnd - tStart);
                    if (tStart > 0) Array.Clear(xTap, 0, tStart * _inChannels);
                    int tailStart = tStart + copyCount;
                    if (tailStart < frames) Array.Clear(xTap, tailStart * _inChannels, (frames - tailStart) * _inChannels);
                    if (copyCount > 0)
                    {
                        fixed (float* src = xTM, dst = xTap)
                        {
                            long bytes = (long)copyCount * rowBytes;
                            Buffer.MemoryCopy(src + (long)(tStart + shift) * _inChannels,
                                              dst + (long)tStart * _inChannels, bytes, bytes);
                        }
                    }
                    NativeBlas.SgemmPackedB(frames, _outChannels, _inChannels, xTap, _inChannels, taps[k],
                                            yTM, _outChannels, accumulate: k > 0, maxThreads: st);
                }
            }
            TransposeTToCAddBias(yTM, _outChannels, frames, _bias, output, po);
            return output;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xTM);
            ArrayPool<float>.Shared.Return(xTap);
            ArrayPool<float>.Shared.Return(yTM);
        }
    }

    private static unsafe void TransposeCToT(float[] src, int channels, int frames, float[] dst, float leakySlope, ParallelOptions po)
    {
        bool avx = MathOps.HasAvx2Fma;
        const int blockC = 16;
        const int blockT = 16;
        int tBlocks = (frames + blockT - 1) / blockT;
        var zero = Vector256<float>.Zero;
        var slopeV = Vector256.Create(leakySlope);
        Parallel.For(0, tBlocks, po, tb =>
        {
            int t0 = tb * blockT;
            int t1 = Math.Min(frames, t0 + blockT);
            fixed (float* sp = src, dp = dst)
            {
                for (int c0 = 0; c0 < channels; c0 += blockC)
                {
                    int c1 = Math.Min(channels, c0 + blockC);
                    if (avx && c1 - c0 == 16 && t1 - t0 >= 8)
                    {
                        for (int t = t0; t < t1; t += 8)
                        {
                            int cnt = Math.Min(8, t1 - t);
                            if (cnt == 8)
                            {
                                // Load 8 contiguous frames for each of 16 channels, or 8x8 blocks to avoid 4K aliasing.
                                Transpose8x8ToTM(sp, frames, dp, channels, c0, t, leakySlope, zero, slopeV);
                                Transpose8x8ToTM(sp, frames, dp, channels, c0 + 8, t, leakySlope, zero, slopeV);
                                continue;
                            }
                            for (int tt = t; tt < t1; tt++)
                            {
                                float* dRow = dp + (long)tt * channels + c0;
                                for (int c = 0; c < 16; c++)
                                {
                                    float v = sp[(long)(c0 + c) * frames + tt];
                                    dRow[c] = (leakySlope != 0f && v < 0f) ? v * leakySlope : v;
                                }
                            }
                        }
                    }
                    else
                    {
                        for (int t = t0; t < t1; t++)
                        {
                            float* dRow = dp + (long)t * channels;
                            for (int c = c0; c < c1; c++)
                            {
                                float v = sp[(long)c * frames + t];
                                dRow[c] = (leakySlope != 0f && v < 0f) ? v * leakySlope : v;
                            }
                        }
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Transpose8x8ToTM(float* sp, int frames, float* dp, int channels, int c0, int t0,
        float leakySlope, Vector256<float> zero, Vector256<float> slopeV)
    {
        var r0 = Avx.LoadVector256(sp + (long)(c0 + 0) * frames + t0);
        var r1 = Avx.LoadVector256(sp + (long)(c0 + 1) * frames + t0);
        var r2 = Avx.LoadVector256(sp + (long)(c0 + 2) * frames + t0);
        var r3 = Avx.LoadVector256(sp + (long)(c0 + 3) * frames + t0);
        var r4 = Avx.LoadVector256(sp + (long)(c0 + 4) * frames + t0);
        var r5 = Avx.LoadVector256(sp + (long)(c0 + 5) * frames + t0);
        var r6 = Avx.LoadVector256(sp + (long)(c0 + 6) * frames + t0);
        var r7 = Avx.LoadVector256(sp + (long)(c0 + 7) * frames + t0);
        if (leakySlope != 0f)
        {
            r0 = Avx.BlendVariable(Avx.Multiply(r0, slopeV), r0, Avx.CompareGreaterThanOrEqual(r0, zero));
            r1 = Avx.BlendVariable(Avx.Multiply(r1, slopeV), r1, Avx.CompareGreaterThanOrEqual(r1, zero));
            r2 = Avx.BlendVariable(Avx.Multiply(r2, slopeV), r2, Avx.CompareGreaterThanOrEqual(r2, zero));
            r3 = Avx.BlendVariable(Avx.Multiply(r3, slopeV), r3, Avx.CompareGreaterThanOrEqual(r3, zero));
            r4 = Avx.BlendVariable(Avx.Multiply(r4, slopeV), r4, Avx.CompareGreaterThanOrEqual(r4, zero));
            r5 = Avx.BlendVariable(Avx.Multiply(r5, slopeV), r5, Avx.CompareGreaterThanOrEqual(r5, zero));
            r6 = Avx.BlendVariable(Avx.Multiply(r6, slopeV), r6, Avx.CompareGreaterThanOrEqual(r6, zero));
            r7 = Avx.BlendVariable(Avx.Multiply(r7, slopeV), r7, Avx.CompareGreaterThanOrEqual(r7, zero));
        }
        var t0v = Avx.UnpackLow(r0, r1);
        var t1v = Avx.UnpackHigh(r0, r1);
        var t2v = Avx.UnpackLow(r2, r3);
        var t3v = Avx.UnpackHigh(r2, r3);
        var t4v = Avx.UnpackLow(r4, r5);
        var t5v = Avx.UnpackHigh(r4, r5);
        var t6v = Avx.UnpackLow(r6, r7);
        var t7v = Avx.UnpackHigh(r6, r7);
        var tt0 = Avx.Shuffle(t0v, t2v, 0x44);
        var tt1 = Avx.Shuffle(t0v, t2v, 0xEE);
        var tt2 = Avx.Shuffle(t1v, t3v, 0x44);
        var tt3 = Avx.Shuffle(t1v, t3v, 0xEE);
        var tt4 = Avx.Shuffle(t4v, t6v, 0x44);
        var tt5 = Avx.Shuffle(t4v, t6v, 0xEE);
        var tt6 = Avx.Shuffle(t5v, t7v, 0x44);
        var tt7 = Avx.Shuffle(t5v, t7v, 0xEE);
        Avx.Store(dp + (long)(t0 + 0) * channels + c0, Avx.Permute2x128(tt0, tt4, 0x20));
        Avx.Store(dp + (long)(t0 + 1) * channels + c0, Avx.Permute2x128(tt1, tt5, 0x20));
        Avx.Store(dp + (long)(t0 + 2) * channels + c0, Avx.Permute2x128(tt2, tt6, 0x20));
        Avx.Store(dp + (long)(t0 + 3) * channels + c0, Avx.Permute2x128(tt3, tt7, 0x20));
        Avx.Store(dp + (long)(t0 + 4) * channels + c0, Avx.Permute2x128(tt0, tt4, 0x31));
        Avx.Store(dp + (long)(t0 + 5) * channels + c0, Avx.Permute2x128(tt1, tt5, 0x31));
        Avx.Store(dp + (long)(t0 + 6) * channels + c0, Avx.Permute2x128(tt2, tt6, 0x31));
        Avx.Store(dp + (long)(t0 + 7) * channels + c0, Avx.Permute2x128(tt3, tt7, 0x31));
    }

    private static unsafe void TransposeTToCAddBias(float[] srcTM, int channels, int frames, float[] bias, float[] dst, ParallelOptions po)
    {
        // Cache-blocked 8x8 AVX2 transpose + bias add: eliminates the catastrophic 4K aliasing
        // when channels==1024 (stride 4096B) and keeps both read/write cache lines warm.
        bool avx = MathOps.HasAvx2Fma;
        const int blockC = 16;
        int cBlocks = (channels + blockC - 1) / blockC;
        Parallel.For(0, cBlocks, po, cb =>
        {
            int c0 = cb * blockC;
            int c1 = Math.Min(channels, c0 + blockC);
            fixed (float* sp = srcTM, bp = bias, dp = dst)
            {
                if (avx && c1 - c0 == 16 && frames >= 8)
                {
                    var b0 = Avx.LoadVector256(bp + c0);
                    var b1 = Avx.LoadVector256(bp + c0 + 8);
                    int t = 0;
                    for (; t + 8 <= frames; t += 8)
                    {
                        Transpose8x8ToCAddBias(sp, channels, dp, frames, c0, t, b0);
                        Transpose8x8ToCAddBias(sp, channels, dp, frames, c0 + 8, t, b1);
                    }
                    for (; t < frames; t++)
                    {
                        float* sRow = sp + (long)t * channels;
                        for (int c = c0; c < c1; c++)
                            dp[(long)c * frames + t] = sRow[c] + bp[c];
                    }
                }
                else
                {
                    for (int t = 0; t < frames; t++)
                    {
                        float* sRow = sp + (long)t * channels;
                        for (int c = c0; c < c1; c++)
                            dp[(long)c * frames + t] = sRow[c] + bp[c];
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Transpose8x8ToCAddBias(float* sp, int channels, float* dp, int frames, int c0, int t0, Vector256<float> biasV)
    {
        var r0 = Avx.Add(Avx.LoadVector256(sp + (long)(t0 + 0) * channels + c0), biasV);
        var r1 = Avx.Add(Avx.LoadVector256(sp + (long)(t0 + 1) * channels + c0), biasV);
        var r2 = Avx.Add(Avx.LoadVector256(sp + (long)(t0 + 2) * channels + c0), biasV);
        var r3 = Avx.Add(Avx.LoadVector256(sp + (long)(t0 + 3) * channels + c0), biasV);
        var r4 = Avx.Add(Avx.LoadVector256(sp + (long)(t0 + 4) * channels + c0), biasV);
        var r5 = Avx.Add(Avx.LoadVector256(sp + (long)(t0 + 5) * channels + c0), biasV);
        var r6 = Avx.Add(Avx.LoadVector256(sp + (long)(t0 + 6) * channels + c0), biasV);
        var r7 = Avx.Add(Avx.LoadVector256(sp + (long)(t0 + 7) * channels + c0), biasV);
        var t0v = Avx.UnpackLow(r0, r1);
        var t1v = Avx.UnpackHigh(r0, r1);
        var t2v = Avx.UnpackLow(r2, r3);
        var t3v = Avx.UnpackHigh(r2, r3);
        var t4v = Avx.UnpackLow(r4, r5);
        var t5v = Avx.UnpackHigh(r4, r5);
        var t6v = Avx.UnpackLow(r6, r7);
        var t7v = Avx.UnpackHigh(r6, r7);
        var tt0 = Avx.Shuffle(t0v, t2v, 0x44);
        var tt1 = Avx.Shuffle(t0v, t2v, 0xEE);
        var tt2 = Avx.Shuffle(t1v, t3v, 0x44);
        var tt3 = Avx.Shuffle(t1v, t3v, 0xEE);
        var tt4 = Avx.Shuffle(t4v, t6v, 0x44);
        var tt5 = Avx.Shuffle(t4v, t6v, 0xEE);
        var tt6 = Avx.Shuffle(t5v, t7v, 0x44);
        var tt7 = Avx.Shuffle(t5v, t7v, 0xEE);
        Avx.Store(dp + (long)(c0 + 0) * frames + t0, Avx.Permute2x128(tt0, tt4, 0x20));
        Avx.Store(dp + (long)(c0 + 1) * frames + t0, Avx.Permute2x128(tt1, tt5, 0x20));
        Avx.Store(dp + (long)(c0 + 2) * frames + t0, Avx.Permute2x128(tt2, tt6, 0x20));
        Avx.Store(dp + (long)(c0 + 3) * frames + t0, Avx.Permute2x128(tt3, tt7, 0x20));
        Avx.Store(dp + (long)(c0 + 4) * frames + t0, Avx.Permute2x128(tt0, tt4, 0x31));
        Avx.Store(dp + (long)(c0 + 5) * frames + t0, Avx.Permute2x128(tt1, tt5, 0x31));
        Avx.Store(dp + (long)(c0 + 6) * frames + t0, Avx.Permute2x128(tt2, tt6, 0x31));
        Avx.Store(dp + (long)(c0 + 7) * frames + t0, Avx.Permute2x128(tt3, tt7, 0x31));
    }

    private float[] ForwardTapGemm(float[] x, int frames, float leakySlope)
    {
        int paddedFrames = checked(frames + 2 * _padding);
        var padded = new float[checked(_inChannels * paddedFrames)];
        for (int c = 0; c < _inChannels; c++)
        {
            int src = c * frames;
            int dst = c * paddedFrames + _padding;
            if (leakySlope == 0f)
            {
                Array.Copy(x, src, padded, dst, frames);
            }
            else
            {
                for (int t = 0; t < frames; t++)
                {
                    float v = x[src + t];
                    padded[dst + t] = v >= 0f ? v : v * leakySlope;
                }
            }
        }

        var output = new float[checked(_outChannels * frames)];
        for (int k = 0; k < _kernel; k++)
        {
            NativeBlas.Sgemm(_outChannels, frames, _inChannels, _weightTaps[k], _inChannels,
                             padded, paddedFrames, output, frames,
                             accumulate: k > 0, bOffset: k * _dilation);
        }
        for (int o = 0; o < _outChannels; o++)
        {
            float bias = _bias[o];
            int offset = o * frames;
            for (int t = 0; t < frames; t++) output[offset + t] += bias;
        }
        return output;
    }

    [ThreadStatic] private static float[]? _convTile;

    private const int MR = 4;
    private const int NR = 16;

    private unsafe float[] ForwardFusedAvx(float[] x, int frames, float leakySlope)
    {
        var output = new float[checked(_outChannels * frames)];
        int tileFrames = _inChannels <= 32 ? 512 : _inChannels <= 64 ? 256 : 128;
        if (frames < tileFrames) tileFrames = Math.Max(NR, (frames + NR - 1) / NR * NR);
        int halo = (_kernel - 1) * _dilation;
        int tileStride = (tileFrames + halo + NR - 1) / NR * NR;
        int tileSize = checked(_inChannels * tileStride);
        int tileCount = (frames + tileFrames - 1) / tileFrames;
        int hwThreads = Math.Max(1, NativeBlas.Threads);

        if (tileCount >= hwThreads)
        {
            var po = new ParallelOptions { MaxDegreeOfParallelism = hwThreads };
            Parallel.For(0, tileCount, po, ti =>
            {
                int t0 = ti * tileFrames;
                int count = Math.Min(tileFrames, frames - t0);
                var tb = _convTile;
                if (tb == null || tb.Length < tileSize)
                {
                    tb = new float[tileSize];
                    _convTile = tb;
                }
                fixed (float* tile = tb)
                fixed (float* xp = x)
                fixed (float* op = output)
                {
                    FillTile(xp, frames, tile, tileStride, t0, leakySlope);
                    ComputeTileRange(tile, tileStride, op, frames, t0, count, 0, _outChannels);
                }
            });
            return output;
        }

        // When tileCount < hwThreads, fill each tile ONCE into a shared pooled buffer before
        // splitting output channels across workers so FillTile is never duplicated across tasks.
        int maxGroups = Math.Max(1, _outChannels / MR);
        int baseTasks = hwThreads / tileCount;
        int extra = hwThreads % tileCount;
        var tiles = new List<int>(hwThreads);
        var o0s = new List<int>(hwThreads);
        var o1s = new List<int>(hwThreads);
        for (int ti = 0; ti < tileCount; ti++)
        {
            int want = Math.Min(maxGroups, baseTasks + (ti < extra ? 1 : 0));
            for (int k = 0; k < want; k++)
            {
                int g0 = k * maxGroups / want;
                int g1 = (k + 1) * maxGroups / want;
                if (g1 <= g0) continue;
                tiles.Add(ti);
                o0s.Add(g0 * MR);
                o1s.Add(Math.Min(_outChannels, g1 * MR));
            }
        }
        int totalTasks = tiles.Count;
        var sharedTiles = ArrayPool<float>.Shared.Rent(checked(tileCount * tileSize));
        try
        {
            var fillPo = new ParallelOptions { MaxDegreeOfParallelism = Math.Min(hwThreads, tileCount) };
            Parallel.For(0, tileCount, fillPo, ti =>
            {
                fixed (float* xp = x, st = sharedTiles)
                    FillTile(xp, frames, st + (long)ti * tileSize, tileStride, ti * tileFrames, leakySlope);
            });

            var runPo = new ParallelOptions { MaxDegreeOfParallelism = Math.Min(hwThreads, Math.Max(1, totalTasks)) };
            Parallel.For(0, totalTasks, runPo, task =>
            {
                int ti = tiles[task];
                int oStart = o0s[task];
                int oEnd = o1s[task];
                int t0 = ti * tileFrames;
                int count = Math.Min(tileFrames, frames - t0);
                fixed (float* st = sharedTiles, op = output)
                    ComputeTileRange(st + (long)ti * tileSize, tileStride, op, frames, t0, count, oStart, oEnd);
            });
        }
        finally
        {
            ArrayPool<float>.Shared.Return(sharedTiles);
        }
        return output;
    }

    private unsafe void ComputeTileRange(float* tile, int tileStride, float* output, int frames, int t0, int count,
        int oStart, int oEnd)
    {
        for (int o = oStart; o < oEnd; o += MR)
        {
            for (int j = 0; j < count; j += NR)
            {
                int cols = Math.Min(NR, count - j);
                if (cols == NR)
                    KernelConv4x16(tile, tileStride, output, frames, t0 + j, o, j);
                else
                    KernelConvGeneric(tile, tileStride, output, frames, t0 + j, o, j, cols);
            }
        }
    }

    private unsafe void FillTile(float* x, int frames, float* tile, int tileStride, int t0, float leakySlope)
    {
        int start = t0 - _padding;
        int copyStart = Math.Max(0, start);
        int copyEnd = Math.Min(frames, start + tileStride);
        int dstOffset = copyStart - start;
        int copyCount = Math.Max(0, copyEnd - copyStart);
        bool avx = MathOps.HasAvx2Fma;
        var zero = Vector256<float>.Zero;
        var slopeV = Vector256.Create(leakySlope);
        for (int c = 0; c < _inChannels; c++)
        {
            float* dst = tile + (long)c * tileStride;
            if (dstOffset > 0) new Span<float>(dst, dstOffset).Clear();
            int tailStart = dstOffset + copyCount;
            if (tailStart < tileStride) new Span<float>(dst + tailStart, tileStride - tailStart).Clear();
            float* src = x + (long)c * frames + copyStart;
            if (copyCount > 0)
            {
                if (leakySlope == 0f)
                {
                    new ReadOnlySpan<float>(src, copyCount).CopyTo(new Span<float>(dst + dstOffset, copyCount));
                }
                else if (avx && copyCount >= 8)
                {
                    float* d = dst + dstOffset;
                    int i = 0;
                    for (; i + 8 <= copyCount; i += 8)
                    {
                        var v = Avx.LoadVector256(src + i);
                        var mask = Avx.CompareGreaterThanOrEqual(v, zero);
                        Avx.Store(d + i, Avx.BlendVariable(Avx.Multiply(v, slopeV), v, mask));
                    }
                    for (; i < copyCount; i++)
                    {
                        float v = src[i];
                        d[i] = v >= 0f ? v : v * leakySlope;
                    }
                }
                else
                {
                    for (int i = 0; i < copyCount; i++)
                    {
                        float v = src[i];
                        dst[dstOffset + i] = v >= 0f ? v : v * leakySlope;
                    }
                }
            }
        }
    }

    private unsafe void ComputeTile(float* tile, int tileStride, float* output, int frames, int t0, int count)
        => ComputeTileRange(tile, tileStride, output, frames, t0, count, 0, _outChannels);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void KernelConv4x16(float* tile, int tileStride, float* output, int frames, int outCol, int o, int j)
    {
        var c00 = Vector256.Create(_bias[o]);
        var c01 = c00;
        var c10 = Vector256.Create(_bias[o + 1]);
        var c11 = c10;
        var c20 = Vector256.Create(_bias[o + 2]);
        var c21 = c20;
        var c30 = Vector256.Create(_bias[o + 3]);
        var c31 = c30;

        for (int k = 0; k < _kernel; k++)
        {
            fixed (float* wt = _weightTaps[k])
            {
                float* w = wt + (long)o * _inChannels;
                float* w0 = w;
                float* w1 = w + _inChannels;
                float* w2 = w + 2 * _inChannels;
                float* w3 = w + 3 * _inChannels;
                float* bBase = tile + j + k * _dilation;
                for (int c = 0; c < _inChannels; c++)
                {
                    float* bp = bBase + (long)c * tileStride;
                    var b0 = Avx.LoadVector256(bp);
                    var b1 = Avx.LoadVector256(bp + 8);
                    var a0 = Avx.BroadcastScalarToVector256(w0 + c);
                    c00 = Fma.MultiplyAdd(a0, b0, c00);
                    c01 = Fma.MultiplyAdd(a0, b1, c01);
                    var a1 = Avx.BroadcastScalarToVector256(w1 + c);
                    c10 = Fma.MultiplyAdd(a1, b0, c10);
                    c11 = Fma.MultiplyAdd(a1, b1, c11);
                    var a2 = Avx.BroadcastScalarToVector256(w2 + c);
                    c20 = Fma.MultiplyAdd(a2, b0, c20);
                    c21 = Fma.MultiplyAdd(a2, b1, c21);
                    var a3 = Avx.BroadcastScalarToVector256(w3 + c);
                    c30 = Fma.MultiplyAdd(a3, b0, c30);
                    c31 = Fma.MultiplyAdd(a3, b1, c31);
                }
            }
        }
        Avx.Store(output + (long)o * frames + outCol, c00);
        Avx.Store(output + (long)o * frames + outCol + 8, c01);
        Avx.Store(output + (long)(o + 1) * frames + outCol, c10);
        Avx.Store(output + (long)(o + 1) * frames + outCol + 8, c11);
        Avx.Store(output + (long)(o + 2) * frames + outCol, c20);
        Avx.Store(output + (long)(o + 2) * frames + outCol + 8, c21);
        Avx.Store(output + (long)(o + 3) * frames + outCol, c30);
        Avx.Store(output + (long)(o + 3) * frames + outCol + 8, c31);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void KernelConvGeneric(float* tile, int tileStride, float* output, int frames, int outCol, int o, int j, int cols)
    {
        int col = 0;
        if (MathOps.HasAvx2Fma)
        {
            if (cols >= 8)
            {
                var c0 = Vector256.Create(_bias[o]);
                var c1 = Vector256.Create(_bias[o + 1]);
                var c2 = Vector256.Create(_bias[o + 2]);
                var c3 = Vector256.Create(_bias[o + 3]);
                for (int k = 0; k < _kernel; k++)
                {
                    fixed (float* wt = _weightTaps[k])
                    {
                        float* w = wt + (long)o * _inChannels;
                        float* w1 = w + _inChannels;
                        float* w2 = w + 2 * _inChannels;
                        float* w3 = w + 3 * _inChannels;
                        float* bBase = tile + j + k * _dilation;
                        for (int c = 0; c < _inChannels; c++)
                        {
                            var bv = Avx.LoadVector256(bBase + (long)c * tileStride);
                            c0 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(w + c), bv, c0);
                            c1 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(w1 + c), bv, c1);
                            c2 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(w2 + c), bv, c2);
                            c3 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(w3 + c), bv, c3);
                        }
                    }
                }
                Avx.Store(output + (long)o * frames + outCol, c0);
                Avx.Store(output + (long)(o + 1) * frames + outCol, c1);
                Avx.Store(output + (long)(o + 2) * frames + outCol, c2);
                Avx.Store(output + (long)(o + 3) * frames + outCol, c3);
                col = 8;
            }
            if (cols - col >= 4)
            {
                var c0 = Vector128.Create(_bias[o]);
                var c1 = Vector128.Create(_bias[o + 1]);
                var c2 = Vector128.Create(_bias[o + 2]);
                var c3 = Vector128.Create(_bias[o + 3]);
                for (int k = 0; k < _kernel; k++)
                {
                    fixed (float* wt = _weightTaps[k])
                    {
                        float* w = wt + (long)o * _inChannels;
                        float* w1 = w + _inChannels;
                        float* w2 = w + 2 * _inChannels;
                        float* w3 = w + 3 * _inChannels;
                        float* bBase = tile + j + col + k * _dilation;
                        for (int c = 0; c < _inChannels; c++)
                        {
                            var bv = Sse.LoadVector128(bBase + (long)c * tileStride);
                            c0 = Fma.MultiplyAdd(Vector128.Create(w[c]), bv, c0);
                            c1 = Fma.MultiplyAdd(Vector128.Create(w1[c]), bv, c1);
                            c2 = Fma.MultiplyAdd(Vector128.Create(w2[c]), bv, c2);
                            c3 = Fma.MultiplyAdd(Vector128.Create(w3[c]), bv, c3);
                        }
                    }
                }
                Sse.Store(output + (long)o * frames + outCol + col, c0);
                Sse.Store(output + (long)(o + 1) * frames + outCol + col, c1);
                Sse.Store(output + (long)(o + 2) * frames + outCol + col, c2);
                Sse.Store(output + (long)(o + 3) * frames + outCol + col, c3);
                col += 4;
            }
        }
        int rem = cols - col;
        if (rem <= 0) return;
        Span<float> acc = stackalloc float[MR * 4];
        for (int r = 0; r < MR; r++)
        {
            float b = _bias[o + r];
            for (int q = 0; q < rem; q++) acc[r * 4 + q] = b;
        }
        for (int k = 0; k < _kernel; k++)
        {
            fixed (float* wt = _weightTaps[k])
            {
                float* w = wt + (long)o * _inChannels;
                float* bBase = tile + j + col + k * _dilation;
                for (int c = 0; c < _inChannels; c++)
                {
                    float* bp = bBase + (long)c * tileStride;
                    for (int r = 0; r < MR; r++)
                    {
                        float av = w[(long)r * _inChannels + c];
                        for (int q = 0; q < rem; q++) acc[r * 4 + q] += av * bp[q];
                    }
                }
            }
        }
        for (int r = 0; r < MR; r++)
            for (int q = 0; q < rem; q++)
                output[(long)(o + r) * frames + outCol + col + q] = acc[r * 4 + q];
    }

    /// <summary>SIMD-over-time path for 1..4 output channels (e.g. the final conv_post).</summary>
    private float[] ForwardSmallOutput(float[] x, int frames, float leakySlope)
    {
        var output = new float[checked(_outChannels * frames)];
        const int chunk = 4096;
        int chunks = (frames + chunk - 1) / chunk;
        int width = Vector<float>.Count;
        void RunChunk(int chunkIndex)
        {
            int start = chunkIndex * chunk;
            int end = Math.Min(frames, start + chunk);
            for (int o = 0; o < _outChannels; o++)
            {
                int yBase = o * frames;
                int wBase = o * _inChannels;
                int interiorStart = Math.Max(start, _padding);
                int interiorEnd = Math.Min(end, frames - _padding);
                int vectorStart = interiorStart;
                int vectorEnd = interiorStart + Math.Max(0, (interiorEnd - interiorStart) / width) * width;
                for (int t = start; t < Math.Min(end, interiorStart); t++)
                    output[yBase + t] = Scalar(o, t, wBase, x, frames, leakySlope);
                for (int t = vectorStart; t < vectorEnd; t += width)
                {
                    var acc = new Vector<float>(_bias[o]);
                    for (int c = 0; c < _inChannels; c++)
                        for (int k = 0; k < _kernel; k++)
                        {
                            int sourceT = t - _padding + k * _dilation;
                            var xv = new Vector<float>(x, c * frames + sourceT);
                            if (leakySlope != 0f)
                            {
                                var zero = Vector<float>.Zero;
                                var slope = new Vector<float>(leakySlope);
                                xv = Vector.ConditionalSelect(Vector.GreaterThanOrEqual(xv, zero), xv, Vector.Multiply(xv, slope));
                            }
                            var wv = new Vector<float>(_weightTaps[k][wBase + c]);
                            acc = Vector.Add(acc, Vector.Multiply(xv, wv));
                        }
                    acc.CopyTo(output, yBase + t);
                }
                for (int t = Math.Max(start, vectorEnd); t < end; t++)
                    output[yBase + t] = Scalar(o, t, wBase, x, frames, leakySlope);
            }
        }
        if (frames >= 8192) Parallel.For(0, chunks, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(8, chunks) }, RunChunk);
        else for (int i = 0; i < chunks; i++) RunChunk(i);
        return output;
    }

    private float Scalar(int o, int t, int wBase, float[] x, int frames, float leakySlope)
    {
        float sum = _bias[o];
        for (int c = 0; c < _inChannels; c++)
            for (int k = 0; k < _kernel; k++)
            {
                int sourceT = t - _padding + k * _dilation;
                if ((uint)sourceT < (uint)frames)
                {
                    float v = x[c * frames + sourceT];
                    if (leakySlope != 0f && v < 0f) v *= leakySlope;
                    sum += v * _weightTaps[k][wBase + c];
                }
            }
        return sum;
    }
}

internal sealed class ConvTranspose1d
{
    private sealed record PhasePlan(int Phase, int InputOffset, int[] Taps, float[] PackedWeights);
    private readonly int _inChannels;
    private readonly int _outChannels;
    private readonly int _kernel;
    private readonly int _stride;
    private readonly int _padding;
    private readonly float[] _bias;
    private readonly PhasePlan[] _phases;

    public ConvTranspose1d(Dictionary<string, SafeTensor> tensors, string prefix, int stride, int padding)
    {
        var weight = tensors[prefix + ".weight"];
        if (weight.Shape.Length != 3) throw new InvalidDataException($"{prefix}.weight must rank 3");
        _inChannels = weight.Shape[0];
        _outChannels = weight.Shape[1];
        _kernel = weight.Shape[2];
        _stride = stride;
        _padding = padding;
        _bias = tensors[prefix + ".bias"].Data;
        _phases = new PhasePlan[stride];
        for (int phase = 0; phase < stride; phase++)
        {
            int k0 = Mod(phase + padding, stride);
            int inputOffset = (phase + padding - k0) / stride;
            var taps = new List<int>();
            for (int k = k0; k < _kernel; k += stride) taps.Add(k);
            var packed = new float[checked(taps.Count * _inChannels * _outChannels)];
            for (int j = 0; j < taps.Count; j++)
                for (int c = 0; c < _inChannels; c++)
                    for (int o = 0; o < _outChannels; o++)
                        packed[(j * _inChannels + c) * _outChannels + o] =
                            weight.Data[(c * _outChannels + o) * _kernel + taps[j]];
            _phases[phase] = new PhasePlan(phase, inputOffset, taps.ToArray(), packed);
        }
    }

    public int InChannels => _inChannels;
    public int OutChannels => _outChannels;

    public float[] Forward(float[] x, int frames)
    {
        int outFrames = checked((frames - 1) * _stride - 2 * _padding + _kernel);
        var output = new float[checked(_outChannels * outFrames)];
        var timeMajor = new float[checked(frames * _inChannels)];
        for (int c = 0; c < _inChannels; c++)
            for (int t = 0; t < frames; t++) timeMajor[t * _inChannels + c] = x[c * frames + t];
        foreach (var plan in _phases)
        {
            int phase = plan.Phase;
            int phaseFrames = phase < outFrames ? (outFrames - 1 - phase) / _stride + 1 : 0;
            if (phaseFrames == 0) continue;
            int reduction = plan.Taps.Length * _inChannels;
            const int blockFramesMax = 8192;
            int blockFrames = Math.Min(phaseFrames, blockFramesMax);
            var columns = new float[checked(blockFrames * reduction)];
            var rowMajor = new float[checked(blockFrames * _outChannels)];
            for (int start = 0; start < phaseFrames; start += blockFrames)
            {
                int count = Math.Min(blockFrames, phaseFrames - start);
                bool clearColumns = start + plan.InputOffset - (plan.Taps.Length - 1) < 0 ||
                                    start + count - 1 + plan.InputOffset >= frames;
                if (clearColumns) Array.Clear(columns);
                for (int local = 0; local < count; local++)
                {
                    int n = start + local;
                    int colBase = local * reduction;
                    for (int j = 0; j < plan.Taps.Length; j++)
                    {
                        int inputFrame = n + plan.InputOffset - j;
                        if ((uint)inputFrame >= (uint)frames) continue;
                        int dst = colBase + j * _inChannels;
                        Array.Copy(timeMajor, inputFrame * _inChannels, columns, dst, _inChannels);
                    }
                }
                NativeBlas.Sgemm(count, _outChannels, reduction, columns, reduction,
                                 plan.PackedWeights, _outChannels, rowMajor, _outChannels);
                for (int local = 0; local < count; local++)
                {
                    int outFrame = (start + local) * _stride + phase;
                    int row = local * _outChannels;
                    for (int o = 0; o < _outChannels; o++)
                        output[o * outFrames + outFrame] = rowMajor[row + o] + _bias[o];
                }
            }
        }
        return output;
    }

    private static int Mod(int value, int modulus) => ((value % modulus) + modulus) % modulus;
}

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
    public bool SupportsTimeMajor => _packedK1 != null || _packedTaps != null;

    /// <summary>
    /// Time-major [frames, inChannels] -> [frames, outChannels] fast path for kernel==1 or
    /// fused multi-tap dilated Conv1d (used by WaveNet to eliminate all per-layer transposes).
    /// </summary>
    public unsafe void ForwardTimeMajor(float[] xTM, int frames, float[] yTM, int maxThreads = 0)
    {
        if (_packedK1 == null && _packedTaps == null)
            throw new NotSupportedException("ForwardTimeMajor requires pre-packed k==1 or multi-tap Conv1d");
        int threads = Math.Max(1, NativeBlas.Threads);
        int st = maxThreads > 0 ? Math.Min(threads, maxThreads) : Math.Min(threads, 16);
        if (_packedK1 != null)
        {
            NativeBlas.SgemmPackedB(frames, _outChannels, _inChannels, xTM, _inChannels, _packedK1,
                                    yTM, _outChannels, maxThreads: st);
        }
        else
        {
            var shifts = new int[_kernel];
            for (int k = 0; k < _kernel; k++) shifts[k] = k * _dilation - _padding;
            NativeBlas.SgemmPackedBTaps(frames, _outChannels, _inChannels, xTM, _packedTaps!, shifts, yTM, maxThreads: st);
        }
        AddBiasRowsTM(yTM, frames, _outChannels, _bias, threads);
    }

    private static unsafe void AddBiasRowsTM(float[] data, int rows, int cols, float[] bias, int threads)
    {
        bool avx = MathOps.HasAvx2Fma && cols >= 8;
        void DoRow(int r)
        {
            fixed (float* dp = data, bp = bias)
            {
                float* d = dp + (long)r * cols;
                int c = 0;
                if (avx)
                {
                    for (; c + 8 <= cols; c += 8)
                        Avx.Store(d + c, Avx.Add(Avx.LoadVector256(d + c), Avx.LoadVector256(bp + c)));
                }
                for (; c < cols; c++) d[c] += bp[c];
            }
        }
        if (rows * cols >= 65536 && threads > 1)
            Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, DoRow);
        else
            for (int r = 0; r < rows; r++) DoRow(r);
    }

    /// <summary>
    /// Runs leaky-ReLU (when <paramref name="leakySlope"/> != 0) followed by the convolution.
    /// Applying the activation while copying into the tile buffer avoids a separate full-size
    /// activation pass and allocation in ResBlock1.
    /// </summary>
    public float[] Forward(float[] x, int frames, float leakySlope = 0f, int maxThreads = 0)
    {
        if (_packedK1 != null) return ForwardK1(x, frames, leakySlope, maxThreads);
        if (_packedTaps != null) return ForwardTapPacked(x, frames, leakySlope, maxThreads);
        if (_outChannels <= 4) return ForwardSmallOutput(x, frames, leakySlope, null, false, maxThreads);
        if (Avx2.IsSupported && Fma.IsSupported && _outChannels % MR == 0)
            return ForwardFusedAvx(x, frames, leakySlope, null, false, maxThreads);
        return ForwardTapGemm(x, frames, leakySlope, maxThreads);
    }

    /// <summary>
    /// Runs optional leaky-ReLU + Conv1d into a caller-supplied channel-major buffer
    /// (<paramref name="output"/>), optionally accumulating (<c>output += bias + conv(x)</c>)
    /// to avoid intermediate buffers and separate residual add passes in ResBlock1.
    /// </summary>
    public unsafe void ForwardInto(float[] x, int frames, float leakySlope, float[] output, bool accumulate = false, int maxThreads = 0)
    {
        int outLen = checked(_outChannels * frames);
        if (output.Length < outLen) throw new ArgumentException("Conv1d output buffer too small");
        if (_packedK1 == null && _packedTaps == null)
        {
            if (_outChannels <= 4)
            {
                ForwardSmallOutput(x, frames, leakySlope, output, accumulate, maxThreads);
                return;
            }
            if (Avx2.IsSupported && Fma.IsSupported && _outChannels % MR == 0)
            {
                ForwardFusedAvx(x, frames, leakySlope, output, accumulate, maxThreads);
                return;
            }
        }
        var tmp = Forward(x, frames, leakySlope, maxThreads);
        if (accumulate)
        {
            fixed (float* dp = output, sp = tmp)
            {
                int i = 0;
                if (MathOps.HasAvx2Fma)
                {
                    for (; i + 8 <= outLen; i += 8)
                        Avx.Store(dp + i, Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i)));
                }
                for (; i < outLen; i++) dp[i] += sp[i];
            }
        }
        else
        {
            Array.Copy(tmp, 0, output, 0, outLen);
        }
    }

    private unsafe float[] ForwardK1(float[] x, int frames, float leakySlope, int maxThreads)
    {
        int hw = Math.Max(1, NativeBlas.Threads);
        int threads = maxThreads > 0 ? Math.Min(hw, maxThreads) : hw;
        int st = Math.Min(threads, 16);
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
            var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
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

    private unsafe float[] ForwardTapPacked(float[] x, int frames, float leakySlope, int maxThreads)
    {
        int hw = Math.Max(1, NativeBlas.Threads);
        int threads = maxThreads > 0 ? Math.Min(hw, maxThreads) : hw;
        int st = Math.Min(threads, 16);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        var output = new float[checked(_outChannels * frames)];
        int inLen = checked(frames * _inChannels);
        int outLen = checked(frames * _outChannels);
        var xTM = ArrayPool<float>.Shared.Rent(inLen);
        var yTM = ArrayPool<float>.Shared.Rent(outLen);
        try
        {
            TransposeCToT(x, _inChannels, frames, xTM, leakySlope, po);
            var shifts = new int[_kernel];
            for (int k = 0; k < _kernel; k++) shifts[k] = k * _dilation - _padding;
            NativeBlas.SgemmPackedBTaps(frames, _outChannels, _inChannels, xTM, _packedTaps!, shifts, yTM, maxThreads: st);
            TransposeTToCAddBias(yTM, _outChannels, frames, _bias, output, po);
            return output;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xTM);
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

    private float[] ForwardTapGemm(float[] x, int frames, float leakySlope, int maxThreads)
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
                             accumulate: k > 0, bOffset: k * _dilation, maxThreads: maxThreads);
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
    private const int NR = 24;

    private unsafe float[] ForwardFusedAvx(float[] x, int frames, float leakySlope, float[]? providedOutput, bool accumulate, int maxThreads)
    {
        var output = providedOutput ?? new float[checked(_outChannels * frames)];
        int tileFrames = _inChannels <= 16 ? 768 : _inChannels <= 32 ? 576 : _inChannels <= 64 ? 384 : _inChannels <= 128 ? 240 : _inChannels <= 192 ? 216 : 144;
        if (frames < tileFrames) tileFrames = Math.Max(NR, (frames + NR - 1) / NR * NR);
        int halo = (_kernel - 1) * _dilation;
        int tileStride = (tileFrames + halo + NR - 1) / NR * NR;
        int tileSize = checked(_inChannels * tileStride);
        int tileCount = (frames + tileFrames - 1) / tileFrames;
        int baseThreads = Math.Max(1, NativeBlas.Threads);
        int hwThreads = maxThreads > 0 ? Math.Min(baseThreads, maxThreads) : baseThreads;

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
                    ComputeTileRange(tile, tileStride, op, frames, t0, count, 0, _outChannels, accumulate);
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
                    ComputeTileRange(st + (long)ti * tileSize, tileStride, op, frames, t0, count, oStart, oEnd, accumulate);
            });
        }
        finally
        {
            ArrayPool<float>.Shared.Return(sharedTiles);
        }
        return output;
    }

    private unsafe void ComputeTileRange(float* tile, int tileStride, float* output, int frames, int t0, int count,
        int oStart, int oEnd, bool accumulate)
    {
        for (int o = oStart; o < oEnd; o += MR)
        {
            int j = 0;
            for (; j + NR <= count; j += NR)
                KernelConv4x24(tile, tileStride, output, frames, t0 + j, o, j, accumulate);
            int rem = count - j;
            if (rem >= 16)
            {
                KernelConv4x16(tile, tileStride, output, frames, t0 + j, o, j, accumulate);
                j += 16;
                rem -= 16;
            }
            if (rem > 0)
                KernelConvGeneric(tile, tileStride, output, frames, t0 + j, o, j, rem, accumulate);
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
        => ComputeTileRange(tile, tileStride, output, frames, t0, count, 0, _outChannels, false);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void KernelConv4x24(float* tile, int tileStride, float* output, int frames, int outCol, int o, int j, bool accumulate)
    {
        var c00 = Vector256.Create(_bias[o]);
        var c01 = c00; var c02 = c00;
        var c10 = Vector256.Create(_bias[o + 1]);
        var c11 = c10; var c12 = c10;
        var c20 = Vector256.Create(_bias[o + 2]);
        var c21 = c20; var c22 = c20;
        var c30 = Vector256.Create(_bias[o + 3]);
        var c31 = c30; var c32 = c30;

        for (int k = 0; k < _kernel; k++)
        {
            fixed (float* wt = _weightTaps[k])
            {
                float* w0 = wt + (long)o * _inChannels;
                float* w1 = w0 + _inChannels;
                float* w2 = w1 + _inChannels;
                float* w3 = w2 + _inChannels;
                float* bBase = tile + j + k * _dilation;
                for (int c = 0; c < _inChannels; c++)
                {
                    float* bp = bBase + (long)c * tileStride;
                    var b0 = Avx.LoadVector256(bp);
                    var b1 = Avx.LoadVector256(bp + 8);
                    var b2 = Avx.LoadVector256(bp + 16);
                    var a = Avx.BroadcastScalarToVector256(w0 + c);
                    c00 = Fma.MultiplyAdd(a, b0, c00);
                    c01 = Fma.MultiplyAdd(a, b1, c01);
                    c02 = Fma.MultiplyAdd(a, b2, c02);
                    a = Avx.BroadcastScalarToVector256(w1 + c);
                    c10 = Fma.MultiplyAdd(a, b0, c10);
                    c11 = Fma.MultiplyAdd(a, b1, c11);
                    c12 = Fma.MultiplyAdd(a, b2, c12);
                    a = Avx.BroadcastScalarToVector256(w2 + c);
                    c20 = Fma.MultiplyAdd(a, b0, c20);
                    c21 = Fma.MultiplyAdd(a, b1, c21);
                    c22 = Fma.MultiplyAdd(a, b2, c22);
                    a = Avx.BroadcastScalarToVector256(w3 + c);
                    c30 = Fma.MultiplyAdd(a, b0, c30);
                    c31 = Fma.MultiplyAdd(a, b1, c31);
                    c32 = Fma.MultiplyAdd(a, b2, c32);
                }
            }
        }
        float* op0 = output + (long)o * frames + outCol;
        float* op1 = op0 + frames;
        float* op2 = op1 + frames;
        float* op3 = op2 + frames;
        if (accumulate)
        {
            c00 = Avx.Add(Avx.LoadVector256(op0), c00);
            c01 = Avx.Add(Avx.LoadVector256(op0 + 8), c01);
            c02 = Avx.Add(Avx.LoadVector256(op0 + 16), c02);
            c10 = Avx.Add(Avx.LoadVector256(op1), c10);
            c11 = Avx.Add(Avx.LoadVector256(op1 + 8), c11);
            c12 = Avx.Add(Avx.LoadVector256(op1 + 16), c12);
            c20 = Avx.Add(Avx.LoadVector256(op2), c20);
            c21 = Avx.Add(Avx.LoadVector256(op2 + 8), c21);
            c22 = Avx.Add(Avx.LoadVector256(op2 + 16), c22);
            c30 = Avx.Add(Avx.LoadVector256(op3), c30);
            c31 = Avx.Add(Avx.LoadVector256(op3 + 8), c31);
            c32 = Avx.Add(Avx.LoadVector256(op3 + 16), c32);
        }
        Avx.Store(op0, c00); Avx.Store(op0 + 8, c01); Avx.Store(op0 + 16, c02);
        Avx.Store(op1, c10); Avx.Store(op1 + 8, c11); Avx.Store(op1 + 16, c12);
        Avx.Store(op2, c20); Avx.Store(op2 + 8, c21); Avx.Store(op2 + 16, c22);
        Avx.Store(op3, c30); Avx.Store(op3 + 8, c31); Avx.Store(op3 + 16, c32);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void KernelConv4x16(float* tile, int tileStride, float* output, int frames, int outCol, int o, int j, bool accumulate)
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
        float* op0 = output + (long)o * frames + outCol;
        float* op1 = output + (long)(o + 1) * frames + outCol;
        float* op2 = output + (long)(o + 2) * frames + outCol;
        float* op3 = output + (long)(o + 3) * frames + outCol;
        if (accumulate)
        {
            c00 = Avx.Add(Avx.LoadVector256(op0), c00);
            c01 = Avx.Add(Avx.LoadVector256(op0 + 8), c01);
            c10 = Avx.Add(Avx.LoadVector256(op1), c10);
            c11 = Avx.Add(Avx.LoadVector256(op1 + 8), c11);
            c20 = Avx.Add(Avx.LoadVector256(op2), c20);
            c21 = Avx.Add(Avx.LoadVector256(op2 + 8), c21);
            c30 = Avx.Add(Avx.LoadVector256(op3), c30);
            c31 = Avx.Add(Avx.LoadVector256(op3 + 8), c31);
        }
        Avx.Store(op0, c00);
        Avx.Store(op0 + 8, c01);
        Avx.Store(op1, c10);
        Avx.Store(op1 + 8, c11);
        Avx.Store(op2, c20);
        Avx.Store(op2 + 8, c21);
        Avx.Store(op3, c30);
        Avx.Store(op3 + 8, c31);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void KernelConvGeneric(float* tile, int tileStride, float* output, int frames, int outCol, int o, int j, int cols, bool accumulate)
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
                float* op0 = output + (long)o * frames + outCol;
                float* op1 = output + (long)(o + 1) * frames + outCol;
                float* op2 = output + (long)(o + 2) * frames + outCol;
                float* op3 = output + (long)(o + 3) * frames + outCol;
                if (accumulate)
                {
                    c0 = Avx.Add(Avx.LoadVector256(op0), c0);
                    c1 = Avx.Add(Avx.LoadVector256(op1), c1);
                    c2 = Avx.Add(Avx.LoadVector256(op2), c2);
                    c3 = Avx.Add(Avx.LoadVector256(op3), c3);
                }
                Avx.Store(op0, c0);
                Avx.Store(op1, c1);
                Avx.Store(op2, c2);
                Avx.Store(op3, c3);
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
                float* op0 = output + (long)o * frames + outCol + col;
                float* op1 = output + (long)(o + 1) * frames + outCol + col;
                float* op2 = output + (long)(o + 2) * frames + outCol + col;
                float* op3 = output + (long)(o + 3) * frames + outCol + col;
                if (accumulate)
                {
                    c0 = Sse.Add(Sse.LoadVector128(op0), c0);
                    c1 = Sse.Add(Sse.LoadVector128(op1), c1);
                    c2 = Sse.Add(Sse.LoadVector128(op2), c2);
                    c3 = Sse.Add(Sse.LoadVector128(op3), c3);
                }
                Sse.Store(op0, c0);
                Sse.Store(op1, c1);
                Sse.Store(op2, c2);
                Sse.Store(op3, c3);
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
            {
                long idx = (long)(o + r) * frames + outCol + col + q;
                output[idx] = accumulate ? output[idx] + acc[r * 4 + q] : acc[r * 4 + q];
            }
    }

    /// <summary>SIMD-over-time path for 1..4 output channels (e.g. the final conv_post).</summary>
    private float[] ForwardSmallOutput(float[] x, int frames, float leakySlope, float[]? providedOutput, bool accumulate, int maxThreads)
    {
        var output = providedOutput ?? new float[checked(_outChannels * frames)];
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
                {
                    float v = Scalar(o, t, wBase, x, frames, leakySlope);
                    output[yBase + t] = accumulate ? output[yBase + t] + v : v;
                }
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
                    if (accumulate) acc = Vector.Add(new Vector<float>(output, yBase + t), acc);
                    acc.CopyTo(output, yBase + t);
                }
                for (int t = Math.Max(start, vectorEnd); t < end; t++)
                {
                    float v = Scalar(o, t, wBase, x, frames, leakySlope);
                    output[yBase + t] = accumulate ? output[yBase + t] + v : v;
                }
            }
        }
        int smallCap = maxThreads > 0 ? Math.Min(8, maxThreads) : 8;
        if (frames >= 8192) Parallel.For(0, chunks, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(smallCap, chunks) }, RunChunk);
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

    // Fast path for kernel == tapsPerPhase * stride (all V5 and v2ProPlus ups layers:
    // tapsPerPhase = 1, 2, 4): every input frame multiplies all taps of every phase in ONE
    // pre-packed SgemmPackedB call ([inC, T*stride*outC]), eliminating ForwardFallback.
    private readonly float[]? _packedAll;
    private readonly int[]? _phaseInputOffset;
    private readonly int _tapsPerPhase;
    private readonly int _minInOff;
    private readonly int _maxInOff;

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

        if (MathOps.HasAvx2Fma && _kernel >= _stride && _kernel % _stride == 0 &&
            _outChannels >= 8 && _outChannels % 8 == 0 && _inChannels >= 8)
        {
            int tapsPerPhase = _kernel / _stride;
            int totalN = checked(tapsPerPhase * _stride * _outChannels);
            var wt = new float[checked(_inChannels * totalN)];
            var inOff = new int[_stride];
            int minOff = int.MaxValue;
            int maxOff = int.MinValue;
            for (int phase = 0; phase < _stride; phase++)
            {
                int k0 = Mod(phase + _padding, _stride);
                int off = (phase + _padding - k0) / _stride;
                inOff[phase] = off;
                if (off - (tapsPerPhase - 1) < minOff) minOff = off - (tapsPerPhase - 1);
                if (off > maxOff) maxOff = off;
                for (int j = 0; j < tapsPerPhase; j++)
                {
                    int k = k0 + j * _stride;
                    int dstBase = (j * _stride + phase) * _outChannels;
                    for (int c = 0; c < _inChannels; c++)
                    {
                        int cRow = c * totalN + dstBase;
                        int wCBase = c * _outChannels;
                        for (int o = 0; o < _outChannels; o++)
                            wt[cRow + o] = weight.Data[(wCBase + o) * _kernel + k];
                    }
                }
            }
            _packedAll = NativeBlas.PackWeightB(wt, _inChannels, totalN);
            _phaseInputOffset = inOff;
            _tapsPerPhase = tapsPerPhase;
            _minInOff = minOff;
            _maxInOff = maxOff;
            _phases = Array.Empty<PhasePlan>();
            return;
        }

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
        ForwardInto(x, frames, output);
        return output;
    }

    public void ForwardInto(float[] x, int frames, float[] output, int maxThreads = 0)
    {
        int outFrames = checked((frames - 1) * _stride - 2 * _padding + _kernel);
        int outLen = checked(_outChannels * outFrames);
        if (output.Length < outLen) throw new ArgumentException("ConvTranspose1d output buffer too small");
        if (_packedAll != null)
        {
            ForwardTwoTapPacked(x, frames, outFrames, output, maxThreads);
            return;
        }
        ForwardFallback(x, frames, outFrames, output, maxThreads);
    }

    private unsafe void ForwardTwoTapPacked(float[] x, int frames, int outFrames, float[] output, int maxThreads)
    {
        int tapsPerPhase = _tapsPerPhase;
        int totalN = tapsPerPhase * _stride * _outChannels;
        int outNCount = (outFrames + _stride - 1) / _stride;
        // Keep chunk workspace (xTM + yTM) comfortably inside L3 cache (~6-10 MB).
        int blockN = totalN >= 4096 ? 512 : totalN >= 1024 ? 1024 : totalN >= 256 ? 4096 : totalN >= 128 ? 8192 : 16384;
        if (blockN > outNCount) blockN = outNCount;

        int maxInSpan = blockN + (_maxInOff - _minInOff);
        var xTM = ArrayPool<float>.Shared.Rent(checked(maxInSpan * _inChannels));
        var yTM = ArrayPool<float>.Shared.Rent(checked(maxInSpan * totalN));
        int baseThreads = Math.Max(1, NativeBlas.Threads);
        int threads = maxThreads > 0 ? Math.Min(baseThreads, maxThreads) : baseThreads;
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        int gemmThreads = Math.Min(threads, 16);
        var inOff = _phaseInputOffset!;
        int safeGlobalStart = Math.Max(0, -_minInOff);
        int safeGlobalEnd = Math.Min(outFrames / _stride, frames - _maxInOff);

        try
        {
            for (int nStart = 0; nStart < outNCount; nStart += blockN)
            {
                int nEnd = Math.Min(outNCount, nStart + blockN);
                int inStart = Math.Max(0, nStart + _minInOff);
                int inEnd = Math.Min(frames, nEnd + _maxInOff);
                int inCount = inEnd - inStart;
                if (inCount > 0)
                {
                    TransposeSliceCToT(x, _inChannels, frames, inStart, inCount, xTM, po);
                    NativeBlas.SgemmPackedB(inCount, totalN, _inChannels, xTM, _inChannels, _packedAll!,
                                            yTM, totalN, maxThreads: gemmThreads);
                }

                int oBlocks = _outChannels / 8;
                int nSplits = oBlocks >= threads ? 1 : Math.Min(Math.Max(1, (threads + oBlocks - 1) / oBlocks), Math.Max(1, (nEnd - nStart + 63) / 64));
                int totalTasks = oBlocks * nSplits;
                int chunkN = ((nEnd - nStart + nSplits - 1) / nSplits + 7) & ~7;
                if (chunkN <= 0) chunkN = nEnd - nStart;
                int safeN0 = Math.Max(nStart, safeGlobalStart);
                int safeN1 = Math.Min(nEnd, safeGlobalEnd);

                Parallel.For(0, totalTasks, po, task =>
                {
                    int ob = task / nSplits;
                    int ns = task % nSplits;
                    int o0 = ob * 8;
                    int loN = nStart + ns * chunkN;
                    int hiN = Math.Min(nEnd, loN + chunkN);
                    if (loN >= hiN) return;

                    fixed (float* yp = yTM, bp = _bias, op = output)
                    {
                        if (_stride == 2)
                        {
                            if (tapsPerPhase == 2)
                                ScatterStride2(yp, totalN, bp, op, outFrames, o0, loN, hiN, safeN0, safeN1,
                                               inStart, frames, inOff[0], inOff[1]);
                            else
                                ScatterStride2Multi(yp, totalN, bp, op, outFrames, o0, loN, hiN, safeN0, safeN1,
                                                    inStart, frames, inOff[0], inOff[1], tapsPerPhase);
                        }
                        else
                        {
                            ScatterGeneral(yp, totalN, bp, op, outFrames, o0, loN, hiN, safeN0, safeN1,
                                           inStart, frames, inOff);
                        }
                    }
                });
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xTM);
            ArrayPool<float>.Shared.Return(yTM);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void ScatterStride2(float* yp, int totalN, float* bp, float* op, int outFrames, int o0,
        int loN, int hiN, int safeN0, int safeN1, int inStart, int frames, int off0, int off1)
    {
        var biasV = Avx.LoadVector256(bp + o0);
        int outC = _outChannels;
        int colP0T0 = o0;
        int colP1T0 = outC + o0;
        int colP0T1 = 2 * outC + o0;
        int colP1T1 = 3 * outC + o0;

        int i0 = Math.Max(loN, safeN0);
        int i1 = Math.Min(hiN, safeN1);

        // Left boundary
        for (int n = loN; n < Math.Min(hiN, i0); n++)
            ScatterOneStride2(yp, totalN, bp, op, outFrames, o0, n, inStart, frames, off0, off1);

        // Interior fast path: 4 input frames (8 output frames) x 8 channels -> 8x8 AVX2 transpose.
        int nVec = i0;
        for (; nVec + 4 <= i1; nVec += 4)
        {
            int t0_0 = nVec + off0 - inStart;
            int t1_0 = nVec + off1 - inStart;
            var r0 = Avx.Add(Avx.Add(Avx.LoadVector256(yp + (long)t0_0 * totalN + colP0T0),
                                     Avx.LoadVector256(yp + (long)(t0_0 - 1) * totalN + colP0T1)), biasV);
            var r1 = Avx.Add(Avx.Add(Avx.LoadVector256(yp + (long)t1_0 * totalN + colP1T0),
                                     Avx.LoadVector256(yp + (long)(t1_0 - 1) * totalN + colP1T1)), biasV);
            var r2 = Avx.Add(Avx.Add(Avx.LoadVector256(yp + (long)(t0_0 + 1) * totalN + colP0T0),
                                     Avx.LoadVector256(yp + (long)t0_0 * totalN + colP0T1)), biasV);
            var r3 = Avx.Add(Avx.Add(Avx.LoadVector256(yp + (long)(t1_0 + 1) * totalN + colP1T0),
                                     Avx.LoadVector256(yp + (long)t1_0 * totalN + colP1T1)), biasV);
            var r4 = Avx.Add(Avx.Add(Avx.LoadVector256(yp + (long)(t0_0 + 2) * totalN + colP0T0),
                                     Avx.LoadVector256(yp + (long)(t0_0 + 1) * totalN + colP0T1)), biasV);
            var r5 = Avx.Add(Avx.Add(Avx.LoadVector256(yp + (long)(t1_0 + 2) * totalN + colP1T0),
                                     Avx.LoadVector256(yp + (long)(t1_0 + 1) * totalN + colP1T1)), biasV);
            var r6 = Avx.Add(Avx.Add(Avx.LoadVector256(yp + (long)(t0_0 + 3) * totalN + colP0T0),
                                     Avx.LoadVector256(yp + (long)(t0_0 + 2) * totalN + colP0T1)), biasV);
            var r7 = Avx.Add(Avx.Add(Avx.LoadVector256(yp + (long)(t1_0 + 3) * totalN + colP1T0),
                                     Avx.LoadVector256(yp + (long)(t1_0 + 2) * totalN + colP1T1)), biasV);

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
            int dstT = nVec * 2;
            Avx.Store(op + (long)(o0 + 0) * outFrames + dstT, Avx.Permute2x128(tt0, tt4, 0x20));
            Avx.Store(op + (long)(o0 + 1) * outFrames + dstT, Avx.Permute2x128(tt1, tt5, 0x20));
            Avx.Store(op + (long)(o0 + 2) * outFrames + dstT, Avx.Permute2x128(tt2, tt6, 0x20));
            Avx.Store(op + (long)(o0 + 3) * outFrames + dstT, Avx.Permute2x128(tt3, tt7, 0x20));
            Avx.Store(op + (long)(o0 + 4) * outFrames + dstT, Avx.Permute2x128(tt0, tt4, 0x31));
            Avx.Store(op + (long)(o0 + 5) * outFrames + dstT, Avx.Permute2x128(tt1, tt5, 0x31));
            Avx.Store(op + (long)(o0 + 6) * outFrames + dstT, Avx.Permute2x128(tt2, tt6, 0x31));
            Avx.Store(op + (long)(o0 + 7) * outFrames + dstT, Avx.Permute2x128(tt3, tt7, 0x31));
        }
        for (int n = nVec; n < i1; n++)
            ScatterOneStride2(yp, totalN, bp, op, outFrames, o0, n, inStart, frames, off0, off1);

        // Right boundary
        for (int n = Math.Max(loN, i1); n < hiN; n++)
            ScatterOneStride2(yp, totalN, bp, op, outFrames, o0, n, inStart, frames, off0, off1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private unsafe void ScatterOneStride2(float* yp, int totalN, float* bp, float* op, int outFrames, int o0,
        int n, int inStart, int frames, int off0, int off1)
    {
        int outC = _outChannels;
        for (int phase = 0; phase < 2; phase++)
        {
            int outFrame = n * 2 + phase;
            if (outFrame >= outFrames) continue;
            int gn0 = n + (phase == 0 ? off0 : off1);
            int gn1 = gn0 - 1;
            bool h0 = (uint)gn0 < (uint)frames;
            bool h1 = (uint)gn1 < (uint)frames;
            float* p0 = yp + (long)(gn0 - inStart) * totalN + phase * outC + o0;
            float* p1 = yp + (long)(gn1 - inStart) * totalN + (2 + phase) * outC + o0;
            for (int r = 0; r < 8; r++)
            {
                float v = bp[o0 + r];
                if (h0) v += p0[r];
                if (h1) v += p1[r];
                op[(long)(o0 + r) * outFrames + outFrame] = v;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void ScatterStride2Multi(float* yp, int totalN, float* bp, float* op, int outFrames, int o0,
        int loN, int hiN, int safeN0, int safeN1, int inStart, int frames, int off0, int off1, int taps)
    {
        var biasV = Avx.LoadVector256(bp + o0);
        int outC = _outChannels;
        int tapStride = 2 * outC;
        int i0 = Math.Max(loN, safeN0);
        int i1 = Math.Min(hiN, safeN1);

        void WriteBoundary(int n)
        {
            for (int phase = 0; phase < 2; phase++)
            {
                int outFrame = n * 2 + phase;
                if (outFrame >= outFrames) continue;
                int gn0 = n + (phase == 0 ? off0 : off1);
                for (int r = 0; r < 8; r++)
                {
                    float v = bp[o0 + r];
                    for (int j = 0; j < taps; j++)
                    {
                        int gn = gn0 - j;
                        if ((uint)gn < (uint)frames)
                            v += yp[(long)(gn - inStart) * totalN + j * tapStride + phase * outC + o0 + r];
                    }
                    op[(long)(o0 + r) * outFrames + outFrame] = v;
                }
            }
        }

        for (int n = loN; n < Math.Min(hiN, i0); n++) WriteBoundary(n);

        int nVec = i0;
        for (; nVec + 4 <= i1; nVec += 4)
        {
            int t0_0 = nVec + off0 - inStart;
            int t1_0 = nVec + off1 - inStart;
            Vector256<float> r0 = biasV, r1 = biasV, r2 = biasV, r3 = biasV;
            Vector256<float> r4 = biasV, r5 = biasV, r6 = biasV, r7 = biasV;
            for (int j = 0; j < taps; j++)
            {
                int col0 = j * tapStride + o0;
                int col1 = col0 + outC;
                r0 = Avx.Add(r0, Avx.LoadVector256(yp + (long)(t0_0 - j) * totalN + col0));
                r1 = Avx.Add(r1, Avx.LoadVector256(yp + (long)(t1_0 - j) * totalN + col1));
                r2 = Avx.Add(r2, Avx.LoadVector256(yp + (long)(t0_0 + 1 - j) * totalN + col0));
                r3 = Avx.Add(r3, Avx.LoadVector256(yp + (long)(t1_0 + 1 - j) * totalN + col1));
                r4 = Avx.Add(r4, Avx.LoadVector256(yp + (long)(t0_0 + 2 - j) * totalN + col0));
                r5 = Avx.Add(r5, Avx.LoadVector256(yp + (long)(t1_0 + 2 - j) * totalN + col1));
                r6 = Avx.Add(r6, Avx.LoadVector256(yp + (long)(t0_0 + 3 - j) * totalN + col0));
                r7 = Avx.Add(r7, Avx.LoadVector256(yp + (long)(t1_0 + 3 - j) * totalN + col1));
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
            int dstT = nVec * 2;
            Avx.Store(op + (long)(o0 + 0) * outFrames + dstT, Avx.Permute2x128(tt0, tt4, 0x20));
            Avx.Store(op + (long)(o0 + 1) * outFrames + dstT, Avx.Permute2x128(tt1, tt5, 0x20));
            Avx.Store(op + (long)(o0 + 2) * outFrames + dstT, Avx.Permute2x128(tt2, tt6, 0x20));
            Avx.Store(op + (long)(o0 + 3) * outFrames + dstT, Avx.Permute2x128(tt3, tt7, 0x20));
            Avx.Store(op + (long)(o0 + 4) * outFrames + dstT, Avx.Permute2x128(tt0, tt4, 0x31));
            Avx.Store(op + (long)(o0 + 5) * outFrames + dstT, Avx.Permute2x128(tt1, tt5, 0x31));
            Avx.Store(op + (long)(o0 + 6) * outFrames + dstT, Avx.Permute2x128(tt2, tt6, 0x31));
            Avx.Store(op + (long)(o0 + 7) * outFrames + dstT, Avx.Permute2x128(tt3, tt7, 0x31));
        }
        for (int n = nVec; n < i1; n++) WriteBoundary(n);
        for (int n = Math.Max(loN, i1); n < hiN; n++) WriteBoundary(n);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void ScatterGeneral(float* yp, int totalN, float* bp, float* op, int outFrames, int o0,
        int loN, int hiN, int safeN0, int safeN1, int inStart, int frames, int[] inOff)
    {
        int stride = _stride;
        int outC = _outChannels;
        int taps = _tapsPerPhase;
        int i0 = Math.Max(loN, safeN0);
        int i1 = Math.Min(hiN, safeN1);

        void WriteBoundary(int n)
        {
            for (int phase = 0; phase < stride; phase++)
            {
                int outFrame = n * stride + phase;
                if (outFrame >= outFrames) continue;
                int gn0 = n + inOff[phase];
                for (int r = 0; r < 8; r++)
                {
                    float v = bp[o0 + r];
                    for (int j = 0; j < taps; j++)
                    {
                        int gn = gn0 - j;
                        if ((uint)gn < (uint)frames)
                            v += yp[(long)(gn - inStart) * totalN + (j * stride + phase) * outC + o0 + r];
                    }
                    op[(long)(o0 + r) * outFrames + outFrame] = v;
                }
            }
        }

        for (int n = loN; n < Math.Min(hiN, i0); n++) WriteBoundary(n);

        // Interior: keep output writes strictly sequential per channel across all phases of each n.
        for (int r = 0; r < 8; r++)
        {
            int o = o0 + r;
            float bias = bp[o];
            float* dstBase = op + (long)o * outFrames;
            for (int n = i0; n < i1; n++)
            {
                float* dst = dstBase + (long)n * stride;
                for (int phase = 0; phase < stride; phase++)
                {
                    int t0 = n + inOff[phase] - inStart;
                    float v = bias;
                    for (int j = 0; j < taps; j++)
                        v += yp[(long)(t0 - j) * totalN + (j * stride + phase) * outC + o];
                    dst[phase] = v;
                }
            }
        }

        for (int n = Math.Max(loN, i1); n < hiN; n++) WriteBoundary(n);
    }

    private static unsafe void TransposeSliceCToT(float[] src, int channels, int totalFrames, int inStart, int inCount, float[] dst, ParallelOptions po)
    {
        const int blockT = 16;
        const int blockC = 16;
        int tBlocks = (inCount + blockT - 1) / blockT;
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, tBlocks, po, tb =>
        {
            int lt0 = tb * blockT;
            int lt1 = Math.Min(inCount, lt0 + blockT);
            fixed (float* sp = src, dp = dst)
            {
                for (int c0 = 0; c0 < channels; c0 += blockC)
                {
                    int c1 = Math.Min(channels, c0 + blockC);
                    if (avx && c1 - c0 == 16 && lt1 - lt0 >= 8)
                    {
                        int lt = lt0;
                        for (; lt + 8 <= lt1; lt += 8)
                        {
                            Transpose8x8Slice(sp, totalFrames, dp, channels, c0, inStart + lt, lt);
                            Transpose8x8Slice(sp, totalFrames, dp, channels, c0 + 8, inStart + lt, lt);
                        }
                        for (; lt < lt1; lt++)
                        {
                            float* dRow = dp + (long)lt * channels;
                            int st = inStart + lt;
                            for (int c = c0; c < c1; c++) dRow[c] = sp[(long)c * totalFrames + st];
                        }
                    }
                    else
                    {
                        for (int lt = lt0; lt < lt1; lt++)
                        {
                            float* dRow = dp + (long)lt * channels;
                            int st = inStart + lt;
                            for (int c = c0; c < c1; c++) dRow[c] = sp[(long)c * totalFrames + st];
                        }
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Transpose8x8Slice(float* sp, int totalFrames, float* dp, int channels, int c0, int srcT0, int dstT0)
    {
        var r0 = Avx.LoadVector256(sp + (long)(c0 + 0) * totalFrames + srcT0);
        var r1 = Avx.LoadVector256(sp + (long)(c0 + 1) * totalFrames + srcT0);
        var r2 = Avx.LoadVector256(sp + (long)(c0 + 2) * totalFrames + srcT0);
        var r3 = Avx.LoadVector256(sp + (long)(c0 + 3) * totalFrames + srcT0);
        var r4 = Avx.LoadVector256(sp + (long)(c0 + 4) * totalFrames + srcT0);
        var r5 = Avx.LoadVector256(sp + (long)(c0 + 5) * totalFrames + srcT0);
        var r6 = Avx.LoadVector256(sp + (long)(c0 + 6) * totalFrames + srcT0);
        var r7 = Avx.LoadVector256(sp + (long)(c0 + 7) * totalFrames + srcT0);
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
        Avx.Store(dp + (long)(dstT0 + 0) * channels + c0, Avx.Permute2x128(tt0, tt4, 0x20));
        Avx.Store(dp + (long)(dstT0 + 1) * channels + c0, Avx.Permute2x128(tt1, tt5, 0x20));
        Avx.Store(dp + (long)(dstT0 + 2) * channels + c0, Avx.Permute2x128(tt2, tt6, 0x20));
        Avx.Store(dp + (long)(dstT0 + 3) * channels + c0, Avx.Permute2x128(tt3, tt7, 0x20));
        Avx.Store(dp + (long)(dstT0 + 4) * channels + c0, Avx.Permute2x128(tt0, tt4, 0x31));
        Avx.Store(dp + (long)(dstT0 + 5) * channels + c0, Avx.Permute2x128(tt1, tt5, 0x31));
        Avx.Store(dp + (long)(dstT0 + 6) * channels + c0, Avx.Permute2x128(tt2, tt6, 0x31));
        Avx.Store(dp + (long)(dstT0 + 7) * channels + c0, Avx.Permute2x128(tt3, tt7, 0x31));
    }

    private void ForwardFallback(float[] x, int frames, int outFrames, float[] output, int maxThreads)
    {
        var timeMajor = ArrayPool<float>.Shared.Rent(checked(frames * _inChannels));
        try
        {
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
                var columns = ArrayPool<float>.Shared.Rent(checked(blockFrames * reduction));
                var rowMajor = ArrayPool<float>.Shared.Rent(checked(blockFrames * _outChannels));
                try
                {
                    for (int start = 0; start < phaseFrames; start += blockFrames)
                    {
                        int count = Math.Min(blockFrames, phaseFrames - start);
                        bool clearColumns = start + plan.InputOffset - (plan.Taps.Length - 1) < 0 ||
                                            start + count - 1 + plan.InputOffset >= frames;
                        if (clearColumns) Array.Clear(columns, 0, count * reduction);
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
                finally
                {
                    ArrayPool<float>.Shared.Return(columns);
                    ArrayPool<float>.Shared.Return(rowMajor);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(timeMajor);
        }
    }

    private static int Mod(int value, int modulus) => ((value % modulus) + modulus) % modulus;
}

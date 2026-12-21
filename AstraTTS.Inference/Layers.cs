using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>
/// Dense 1D convolution over channel-major [C, T] buffers.
/// On AVX2/FMA machines this uses a fused direct convolution: each thread copies a small time tile
/// of the input (with its halo) into an L2-resident buffer once, then keeps the 4x16 accumulators
/// in registers across all kernel taps and input channels. This avoids the kernel-times im2col
/// blowup and avoids re-packing the activation for every tap.
/// </summary>
internal sealed class Conv1d
{
    private readonly int _inChannels;
    private readonly int _outChannels;
    private readonly int _kernel;
    private readonly int _dilation;
    private readonly int _padding;
    private readonly float[][] _weightTaps;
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
        _weightTaps = new float[_kernel][];
        int tapSize = checked(_outChannels * _inChannels);
        for (int k = 0; k < _kernel; k++)
        {
            var tap = new float[tapSize];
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
        if (_outChannels <= 4) return ForwardSmallOutput(x, frames, leakySlope);
        if (Avx2.IsSupported && Fma.IsSupported && _outChannels % MR == 0)
            return ForwardFusedAvx(x, frames, leakySlope);
        return ForwardTapGemm(x, frames, leakySlope);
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

        // Split output channels into blocks as well as time tiles so small-frame convolutions
        // (v5_encp Conformer/WaveNet/ref_enc, short parity cases) still use all workers, while
        // avoiding a tiny second wave when tileCount * outGroups slightly exceeds the thread count.
        int hwThreads = Math.Max(1, NativeBlas.Threads);
        int[] taskTile, taskO0, taskO1;
        if (tileCount >= hwThreads)
        {
            taskTile = new int[tileCount];
            taskO0 = new int[tileCount];
            taskO1 = new int[tileCount];
            for (int ti = 0; ti < tileCount; ti++)
            {
                taskTile[ti] = ti;
                taskO0[ti] = 0;
                taskO1[ti] = _outChannels;
            }
        }
        else
        {
            int maxGroups = Math.Max(1, _outChannels / MR);
            int baseTasks = hwThreads / tileCount;
            int extra = hwThreads % tileCount;
            var tiles = new List<int>();
            var o0s = new List<int>();
            var o1s = new List<int>();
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
            taskTile = tiles.ToArray();
            taskO0 = o0s.ToArray();
            taskO1 = o1s.ToArray();
        }
        int totalTasks = taskTile.Length;
        int threads = Math.Min(hwThreads, Math.Max(1, totalTasks));

        Parallel.For(0, totalTasks, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
        {
            int ti = taskTile[task];
            int oStart = taskO0[task];
            int oEnd = taskO1[task];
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
                ComputeTileRange(tile, tileStride, op, frames, t0, count, oStart, oEnd);
            }
        });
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

    private unsafe void KernelConvGeneric(float* tile, int tileStride, float* output, int frames, int outCol, int o, int j, int cols)
    {
        Span<float> acc = stackalloc float[MR * NR];
        for (int r = 0; r < MR; r++)
        {
            float b = _bias[o + r];
            for (int q = 0; q < cols; q++) acc[r * NR + q] = b;
        }
        for (int k = 0; k < _kernel; k++)
        {
            fixed (float* wt = _weightTaps[k])
            {
                float* w = wt + (long)o * _inChannels;
                float* bBase = tile + j + k * _dilation;
                for (int c = 0; c < _inChannels; c++)
                {
                    float* bp = bBase + (long)c * tileStride;
                    for (int r = 0; r < MR; r++)
                    {
                        float av = w[(long)r * _inChannels + c];
                        for (int q = 0; q < cols; q++) acc[r * NR + q] += av * bp[q];
                    }
                }
            }
        }
        for (int r = 0; r < MR; r++)
            for (int q = 0; q < cols; q++)
                output[(long)(o + r) * frames + outCol + q] = acc[r * NR + q];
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

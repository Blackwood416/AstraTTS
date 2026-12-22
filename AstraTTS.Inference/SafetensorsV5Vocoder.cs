using System.Buffers;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

internal sealed class ResBlock1
{
    private readonly Conv1d[] _conv1;
    private readonly Conv1d[] _conv2;

    public ResBlock1(Dictionary<string, SafeTensor> tensors, string prefix, int channels, int[] dilations)
    {
        _conv1 = new Conv1d[3];
        _conv2 = new Conv1d[3];
        for (int i = 0; i < 3; i++)
        {
            _conv1[i] = new Conv1d(tensors, $"{prefix}.convs1.{i}", dilations[i]);
            _conv2[i] = new Conv1d(tensors, $"{prefix}.convs2.{i}");
            if (_conv1[i].InChannels != channels || _conv1[i].OutChannels != channels ||
                _conv2[i].InChannels != channels || _conv2[i].OutChannels != channels)
                throw new InvalidDataException($"{prefix} channel mismatch at conv {i}");
        }
    }

    /// <summary>
    /// Runs the 3-layer residual block using caller-provided workspace buffers (<paramref name="bufX"/>,
    /// <paramref name="bufH"/>) and fuses <c>bufX += conv2(bufH)</c> inside Conv1d to eliminate Clone()
    /// and intermediate LOH allocations.
    /// </summary>
    public void ForwardInto(float[] input, int frames, int length, float[] bufX, float[] bufH, ParallelOptions po)
    {
        if (!ReferenceEquals(input, bufX))
            SafetensorsV5Vocoder.ParallelCopy(input, bufX, length, po);
        for (int i = 0; i < 3; i++)
        {
            _conv1[i].ForwardInto(bufX, frames, 0.1f, bufH, accumulate: false);
            _conv2[i].ForwardInto(bufH, frames, 0.1f, bufX, accumulate: true);
        }
    }
}

/// <summary>Native CPU implementation of the GPT-SoVITS V5 48 kHz Generator.</summary>
public sealed class SafetensorsV5Vocoder : IV5Vocoder
{
    private static readonly int[] Rates = [10, 6, 2, 2, 2];
    private static readonly int[] UpKernels = [20, 12, 4, 4, 4];
    private static readonly int[] Dilations = [1, 3, 5];
    private readonly Conv1d _pre;
    private readonly Conv1d _post;
    private readonly ConvTranspose1d[] _ups;
    private readonly ResBlock1[] _resblocks;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsV5Vocoder Load(string weightsPath, int blasThreads = 8)
    {
        NativeBlas.Initialize(blasThreads);
        var tensors = SafeTensorFile.LoadV5Vocoder(weightsPath);
        return new SafetensorsV5Vocoder(tensors);
    }

    private SafetensorsV5Vocoder(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 194) throw new InvalidDataException($"Expected 194 V5 vocoder tensors, found {tensors.Count}");
        _pre = new Conv1d(tensors, "conv_pre");
        _ups = new ConvTranspose1d[Rates.Length];
        _resblocks = new ResBlock1[Rates.Length * 3];
        for (int stage = 0; stage < Rates.Length; stage++)
        {
            int inputChannels = 512 >> stage;
            int outputChannels = 512 >> (stage + 1);
            int padding = (UpKernels[stage] - Rates[stage]) / 2;
            _ups[stage] = new ConvTranspose1d(tensors, $"ups.{stage}", Rates[stage], padding);
            if (_ups[stage].InChannels != inputChannels || _ups[stage].OutChannels != outputChannels)
                throw new InvalidDataException($"ups.{stage} channel mismatch");
            for (int branch = 0; branch < 3; branch++)
                _resblocks[stage * 3 + branch] = new ResBlock1(
                    tensors, $"resblocks.{stage * 3 + branch}", outputChannels, Dilations);
        }
        _post = new Conv1d(tensors, "conv_post");
        if (_pre.InChannels != 100 || _pre.OutChannels != 512 || _post.OutChannels != 1)
            throw new InvalidDataException("V5 vocoder channel contract mismatch");
    }

    public float[] Synthesize(float[] deNormalizedMel, int frames)
    {
        if (frames <= 0 || deNormalizedMel.Length != 100 * frames)
            throw new ArgumentException("V5 vocoder expects channel-major mel [100,frames]");
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_NATIVE_VOCODER_TIMING") == "1";
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        // Maximum activation size across all stages is 16 * (frames * 480) = 64 * 120 * frames == 128 * 60 * frames == 32 * 240 * frames == 16 * 480 * frames.
        // Pre-rent 4 reusable pooled buffers for the whole synthesis pass (zero LOH churn / Gen2 GCs).
        int maxLen = checked(frames * 480 * 16);
        var bufIn = ArrayPool<float>.Shared.Rent(maxLen);
        var bufSum = ArrayPool<float>.Shared.Rent(maxLen);
        var bufX = ArrayPool<float>.Shared.Rent(maxLen);
        var bufH = ArrayPool<float>.Shared.Rent(maxLen);
        try
        {
            int curLen = checked(512 * frames);
            _pre.ForwardInto(deNormalizedMel, frames, 0f, bufIn, accumulate: false);
            long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
            if (timing) Console.WriteLine($"[native-vocoder] pre={System.Diagnostics.Stopwatch.GetElapsedTime(t0, t1).TotalMilliseconds:F1}ms");

            int workFrames = frames;
            for (int stage = 0; stage < _ups.Length; stage++)
            {
                LeakyInPlaceAvx(bufIn, curLen, 0.1f, po);
                long s0 = System.Diagnostics.Stopwatch.GetTimestamp();
                int nextFrames = checked((workFrames - 1) * Rates[stage]
                                         - 2 * ((UpKernels[stage] - Rates[stage]) / 2) + UpKernels[stage]);
                int nextLen = checked(_ups[stage].OutChannels * nextFrames);
                _ups[stage].ForwardInto(bufIn, workFrames, bufSum);
                long s1 = System.Diagnostics.Stopwatch.GetTimestamp();

                // Reuse bufSum as ups output input-to-resblocks; accumulate branches 0..2 into bufIn.
                // Branch 2 runs in-place on upOut since upOut is no longer needed afterward (zero copy).
                var upOut = bufSum;
                var accSum = bufIn;
                _resblocks[stage * 3].ForwardInto(upOut, nextFrames, nextLen, accSum, bufH, po);
                _resblocks[stage * 3 + 1].ForwardInto(upOut, nextFrames, nextLen, bufX, bufH, po);
                AddInPlaceAvx(accSum, bufX, nextLen, po);
                _resblocks[stage * 3 + 2].ForwardInto(upOut, nextFrames, nextLen, upOut, bufH, po);
                AddAndScaleAvx(accSum, upOut, nextLen, 1f / 3f, po);

                // Swap so accSum (now bufIn) remains the active tensor for the next stage.
                workFrames = nextFrames;
                curLen = nextLen;
                long s2 = System.Diagnostics.Stopwatch.GetTimestamp();
                if (timing) Console.WriteLine($"[native-vocoder] stage={stage} frames={workFrames} ups={System.Diagnostics.Stopwatch.GetElapsedTime(s0, s1).TotalMilliseconds:F1}ms res={System.Diagnostics.Stopwatch.GetElapsedTime(s1, s2).TotalMilliseconds:F1}ms");
            }

            LeakyInPlaceAvx(bufIn, curLen, 0.01f, po);
            long p0 = System.Diagnostics.Stopwatch.GetTimestamp();
            int outLen = checked(frames * 480);
            if (workFrames != outLen)
                throw new InvalidDataException($"V5 vocoder length mismatch: mel={frames}, workFrames={workFrames}");
            var output = new float[outLen];
            _post.ForwardInto(bufIn, workFrames, 0f, output, accumulate: false);
            TanhInPlaceAvx(output, po);
            if (timing) Console.WriteLine($"[native-vocoder] post+tanh={System.Diagnostics.Stopwatch.GetElapsedTime(p0).TotalMilliseconds:F1}ms total={System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F1}ms");
            return output;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(bufIn);
            ArrayPool<float>.Shared.Return(bufSum);
            ArrayPool<float>.Shared.Return(bufX);
            ArrayPool<float>.Shared.Return(bufH);
        }
    }

    internal static unsafe void ParallelCopy(float[] src, float[] dst, int len, ParallelOptions po)
    {
        if (len < 65536)
        {
            Array.Copy(src, 0, dst, 0, len);
            return;
        }
        const int chunk = 65536;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int count = Math.Min(chunk, len - start);
            fixed (float* sp = src, dp = dst)
                Buffer.MemoryCopy(sp + start, dp + start, (long)count * sizeof(float), (long)count * sizeof(float));
        });
    }

    private static unsafe void LeakyInPlaceAvx(float[] x, int len, float slope, ParallelOptions po)
    {
        if (!MathOps.HasAvx2Fma || len < 1024)
        {
            for (int i = 0; i < len; i++) if (x[i] < 0f) x[i] *= slope;
            return;
        }
        const int chunk = 16384;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            var zero = Vector256<float>.Zero;
            var slopeV = Vector256.Create(slope);
            fixed (float* xp = x)
            {
                int i = start;
                for (; i + 8 <= end; i += 8)
                {
                    var v = Avx.LoadVector256(xp + i);
                    Avx.Store(xp + i, Avx.BlendVariable(Avx.Multiply(v, slopeV), v, Avx.CompareGreaterThanOrEqual(v, zero)));
                }
                for (; i < end; i++) if (xp[i] < 0f) xp[i] *= slope;
            }
        });
    }

    private static unsafe void AddInPlaceAvx(float[] dst, float[] src, int len, ParallelOptions po)
    {
        if (!MathOps.HasAvx2Fma || len < 1024)
        {
            for (int i = 0; i < len; i++) dst[i] += src[i];
            return;
        }
        const int chunk = 16384;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            fixed (float* dp = dst, sp = src)
            {
                int i = start;
                for (; i + 8 <= end; i += 8)
                    Avx.Store(dp + i, Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i)));
                for (; i < end; i++) dp[i] += sp[i];
            }
        });
    }

    private static unsafe void AddAndScaleAvx(float[] dst, float[] src, int len, float scale, ParallelOptions po)
    {
        if (!MathOps.HasAvx2Fma || len < 1024)
        {
            for (int i = 0; i < len; i++) dst[i] = (dst[i] + src[i]) * scale;
            return;
        }
        const int chunk = 16384;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            var scaleV = Vector256.Create(scale);
            fixed (float* dp = dst, sp = src)
            {
                int i = start;
                for (; i + 8 <= end; i += 8)
                {
                    var s = Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i));
                    Avx.Store(dp + i, Avx.Multiply(s, scaleV));
                }
                for (; i < end; i++) dp[i] = (dp[i] + sp[i]) * scale;
            }
        });
    }

    private static unsafe void TanhInPlaceAvx(float[] x, ParallelOptions po)
    {
        int len = x.Length;
        if (!MathOps.HasAvx2Fma || len < 1024)
        {
            for (int i = 0; i < len; i++) x[i] = MathF.Tanh(x[i]);
            return;
        }
        const int chunk = 8192;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            fixed (float* xp = x)
            {
                int i = start;
                for (; i + 8 <= end; i += 8)
                    Avx.Store(xp + i, MathOps.Tanh256(Avx.LoadVector256(xp + i)));
                for (; i < end; i++) xp[i] = MathF.Tanh(xp[i]);
            }
        });
    }
}

using System.Buffers;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>V5 DiT static-condition encoder (cfm_cond.onnx): text ConvNeXtV2 + prompt mel projection.</summary>
public interface IV5CfmCondition
{
    string ComputeBackend { get; }

    /// <summary>
    /// Computes the per-Euler-step static condition and its negative (zero prompt) counterpart.
    /// <paramref name="promptX"/> is channel-major [100, frames] (already zero-padded past the prompt),
    /// <paramref name="condition"/> is frame-major [frames, 512].
    /// Returns two frame-major [frames, 1024] buffers.
    /// </summary>
    (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition);

    (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Compute(promptX, frames, condition);
    }
}

/// <summary>
/// Native CPU implementation of cfm_cond.onnx: 4 ConvNeXtV2 text blocks (depthwise conv, LayerNorm,
/// pointwise conv + exact GELU + GRN) followed by concatenation with the prompt mel and projection.
/// </summary>
public sealed class SafetensorsV5CfmCondition : IV5CfmCondition
{
    private const int MelChannels = 100;
    private const int Channels = 512;
    private const int Hidden = 1024;
    private const int Blocks = 4;
    private const int Kernel = 7;
    private const int Padding = 3;
    private const int PosMax = 4096;
    private const int ProjIn = MelChannels + Channels; // 612
    private const float LayerNormEps = 1e-6f;
    private const float GrnEps = 1e-6f;

    private sealed class Block
    {
        public required float[] DwWeight; // [Kernel, Channels] (prepacked)
        public required float[] DwBias;   // [Channels]
        public required float[] NormWeight;
        public required float[] NormBias;
        public required float[] Pw1Weight; // [Channels, Hidden]
        public required float[] Pw1Bias;   // [Hidden]
        public required float[] GrnGamma;  // [Hidden]
        public required float[] GrnBeta;   // [Hidden]
        public required float[] Pw2Weight; // [Hidden, Channels]
        public required float[] Pw2Bias;   // [Channels]
    }

    private readonly Block[] _blocks;
    private readonly float[] _projWeightMel;  // packed [MelChannels, Hidden]
    private readonly float[] _projWeightText; // packed [Channels, Hidden]
    private readonly float[] _projBias;       // [Hidden]
    private readonly float[] _posEmbed;       // [PosMax, Channels]

    // 共享后端（ReuseMemory=true + PoolCapacity>1）可被多个引擎并发调用；
    // 每次 Compute 从池中租用独立 workspace，返回后归还，避免实例锁串行化。
    internal const int MaxPooledWorkspaces = 8;
    private readonly ConcurrentBag<ConditionWorkspace> _workspacePool = new();
    private readonly object _workspacePoolGate = new();

    internal int PooledWorkspaceCount => _workspacePool.Count;

    private sealed class ConditionWorkspace
    {
        public int Frames;
        public float[] X = Array.Empty<float>();
        public float[] DwOut = Array.Empty<float>();
        public float[] Normed = Array.Empty<float>();
        public float[] Pw1 = Array.Empty<float>();
        public float[] GrnOut = Array.Empty<float>();
        public float[] Pw2 = Array.Empty<float>();
        public float[] MelT = Array.Empty<float>();
        public readonly double[] Norms = new double[Hidden];
        public double[] PartNorms = Array.Empty<double>();
        public int PartThreads;

        public void Ensure(int frames, int threads)
        {
            if (frames > Frames)
            {
                Frames = frames;
                X = new float[checked(frames * Channels)];
                DwOut = new float[checked(frames * Channels)];
                Normed = new float[checked(frames * Channels)];
                Pw1 = new float[checked(frames * Hidden)];
                GrnOut = new float[checked(frames * Hidden)];
                Pw2 = new float[checked(frames * Channels)];
                MelT = new float[checked(frames * MelChannels)];
            }
            if (threads > PartThreads)
            {
                PartThreads = threads;
                PartNorms = new double[checked(threads * Hidden)];
            }
        }
    }

    /// <summary>
    /// 预热：构造一个按 <paramref name="frames"/> 预分配的 workspace 并放入池中，
    /// 供后续 Compute 复用；ConcurrentBag 的并发 Add/TryTake 保证与并发 Compute 无竞争。
    /// </summary>
    public void Warmup(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        var ws = new ConditionWorkspace();
        ws.Ensure(frames, Math.Max(1, NativeBlas.Threads));
        ReturnWorkspace(ws);
    }

    private void ReturnWorkspace(ConditionWorkspace ws)
    {
        lock (_workspacePoolGate)
        {
            if (_workspacePool.Count >= MaxPooledWorkspaces) return;
            _workspacePool.Add(ws);
        }
    }

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsV5CfmCondition Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadV5CfmCondition(weightsPath);
        return new SafetensorsV5CfmCondition(tensors);
    }

    private static float[] Get(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        var tensor = tensors[name];
        if (tensor.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: expected rank {shape.Length}, got {tensor.Shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (tensor.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: expected shape [{string.Join(",", shape)}], got [{string.Join(",", tensor.Shape)}]");
        return tensor.Data;
    }

    private static float[] Take(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        var data = Get(tensors, name, shape);
        tensors.Remove(name);
        return data;
    }

    private SafetensorsV5CfmCondition(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 43)
            throw new InvalidDataException($"Expected 43 cfm_cond tensors, found {tensors.Count}");
        var projW = Take(tensors, "input_embed.proj.weight", Hidden, 712);
        _projBias = Get(tensors, "input_embed.proj.bias", Hidden);
        _posEmbed = Get(tensors, "pos_embed", PosMax, Channels);
        var projWeightMelRaw = new float[MelChannels * Hidden];
        var projWeightTextRaw = new float[Channels * Hidden];
        for (int o = 0; o < Hidden; o++)
        {
            int oBase = o * 712 + MelChannels;
            for (int j = 0; j < MelChannels; j++)
                projWeightMelRaw[j * Hidden + o] = projW[oBase + j];
            for (int j = 0; j < Channels; j++)
                projWeightTextRaw[j * Hidden + o] = projW[oBase + MelChannels + j];
        }
        _projWeightMel = NativeBlas.PackWeightB(projWeightMelRaw, MelChannels, Hidden);
        _projWeightText = NativeBlas.PackWeightB(projWeightTextRaw, Channels, Hidden);

        _blocks = new Block[Blocks];
        for (int b = 0; b < Blocks; b++)
        {
            string prefix = $"text_blocks.{b}.";
            var dwRaw = Take(tensors, prefix + "dwconv.weight", Channels, 1, Kernel);
            var dw = new float[Kernel * Channels];
            for (int c = 0; c < Channels; c++)
                for (int k = 0; k < Kernel; k++)
                    dw[k * Channels + c] = dwRaw[(c * Kernel) + k];
            var gamma = Get(tensors, prefix + "grn.gamma", 1, 1, Hidden);
            var beta = Get(tensors, prefix + "grn.beta", 1, 1, Hidden);
            _blocks[b] = new Block
            {
                DwWeight = dw,
                DwBias = Get(tensors, prefix + "dwconv.bias", Channels),
                NormWeight = Get(tensors, prefix + "norm.weight", Channels),
                NormBias = Get(tensors, prefix + "norm.bias", Channels),
                Pw1Weight = NativeBlas.PackWeightB(Take(tensors, prefix + "pwconv1.weight", Channels, Hidden), Channels, Hidden),
                Pw1Bias = Get(tensors, prefix + "pwconv1.bias", Hidden),
                GrnGamma = gamma,
                GrnBeta = beta,
                Pw2Weight = NativeBlas.PackWeightB(Take(tensors, prefix + "pwconv2.weight", Hidden, Channels), Hidden, Channels),
                Pw2Bias = Get(tensors, prefix + "pwconv2.bias", Channels),
            };
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public unsafe (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
    {
        if (frames <= 0) throw new ArgumentException("frames must be positive", nameof(frames));
        if (promptX.Length != MelChannels * frames)
            throw new ArgumentException($"promptX expects [{MelChannels},{frames}] = {MelChannels * frames} values, got {promptX.Length}");
        if (condition.Length != frames * Channels)
            throw new ArgumentException($"condition expects [{frames},{Channels}] = {frames * Channels} values, got {condition.Length}");

        var ws = _workspacePool.TryTake(out var pooled) ? pooled : new ConditionWorkspace();
        try
        {
            return ComputeWithWorkspace(promptX, frames, condition, ws);
        }
        finally
        {
            ReturnWorkspace(ws);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe (float[] Static, float[] NegativeStatic) ComputeWithWorkspace(float[] promptX, int frames, float[] condition, ConditionWorkspace ws)
    {
        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        bool avx = MathOps.HasAvx2Fma;
        ws.Ensure(frames, threads);

        // text = condition + pos_embed[clamp(t, 0, 4095)]
        var x = ws.X;
        Parallel.For(0, frames, po, t =>
        {
            int pos = Math.Min(t, PosMax - 1) * Channels;
            int off = t * Channels;
            fixed (float* xp = x, cp = condition, pp = _posEmbed)
            {
                int c = 0;
                if (avx)
                {
                    for (; c + 8 <= Channels; c += 8)
                        Avx.Store(xp + off + c, Avx.Add(Avx.LoadVector256(cp + off + c), Avx.LoadVector256(pp + pos + c)));
                }
                for (; c < Channels; c++) xp[off + c] = cp[off + c] + pp[pos + c];
            }
        });

        var dwOut = ws.DwOut;
        var normed = ws.Normed;
        var pw1 = ws.Pw1;
        var grnOut = ws.GrnOut;
        var pw2 = ws.Pw2;
        var norms = ws.Norms;
        var partNorms = ws.PartNorms;
        var grnScale = stackalloc float[Hidden];

        for (int b = 0; b < Blocks; b++)
        {
            var block = _blocks[b];
            // Depthwise conv (kernel 7, pad 3) over frame-major [T, C].
            Parallel.For(0, frames, po, t =>
            {
                int dst = t * Channels;
                fixed (float* xp = x, wp = block.DwWeight, bp = block.DwBias, dp = dwOut)
                {
                    if (avx)
                    {
                        float* outRow = dp + dst;
                        bool interior = t >= Padding && t + Padding < frames;
                        if (interior)
                        {
                            float* xBase = xp + (long)(t - Padding) * Channels;
                            for (int c = 0; c < Channels; c += 8)
                            {
                                var acc = Avx.LoadVector256(bp + c);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(xBase + 0 * Channels + c), Avx.LoadVector256(wp + 0 * Channels + c), acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(xBase + 1 * Channels + c), Avx.LoadVector256(wp + 1 * Channels + c), acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(xBase + 2 * Channels + c), Avx.LoadVector256(wp + 2 * Channels + c), acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(xBase + 3 * Channels + c), Avx.LoadVector256(wp + 3 * Channels + c), acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(xBase + 4 * Channels + c), Avx.LoadVector256(wp + 4 * Channels + c), acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(xBase + 5 * Channels + c), Avx.LoadVector256(wp + 5 * Channels + c), acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(xBase + 6 * Channels + c), Avx.LoadVector256(wp + 6 * Channels + c), acc);
                                Avx.Store(outRow + c, acc);
                            }
                        }
                        else
                        {
                            for (int c = 0; c < Channels; c += 8)
                            {
                                var acc = Avx.LoadVector256(bp + c);
                                for (int k = 0; k < Kernel; k++)
                                {
                                    int srcT = t - Padding + k;
                                    if ((uint)srcT >= (uint)frames) continue;
                                    acc = Fma.MultiplyAdd(Avx.LoadVector256(xp + (long)srcT * Channels + c), Avx.LoadVector256(wp + k * Channels + c), acc);
                                }
                                Avx.Store(outRow + c, acc);
                            }
                        }
                    }
                    else
                    {
                        for (int c = 0; c < Channels; c++)
                        {
                            float acc = bp[c];
                            for (int k = 0; k < Kernel; k++)
                            {
                                int srcT = t - Padding + k;
                                if ((uint)srcT >= (uint)frames) continue;
                                acc += xp[srcT * Channels + c] * wp[k * Channels + c];
                            }
                            dp[dst + c] = acc;
                        }
                    }
                }
            });

            // LayerNorm over channels per frame (double accumulation vectorized via Vector256<double>).
            Parallel.For(0, frames, po, t =>
            {
                int row = t * Channels;
                fixed (float* dp = dwOut, np = normed, gp = block.NormWeight, bp = block.NormBias)
                {
                    float* src = dp + row;
                    float* dst = np + row;
                    if (avx)
                    {
                        var s0 = Vector256<double>.Zero;
                        var s1 = Vector256<double>.Zero;
                        for (int c = 0; c < Channels; c += 8)
                        {
                            var v = Avx.LoadVector256(src + c);
                            s0 = Avx.Add(s0, Avx.ConvertToVector256Double(v.GetLower()));
                            s1 = Avx.Add(s1, Avx.ConvertToVector256Double(v.GetUpper()));
                        }
                        double mean = Vector256.Sum(s0 + s1) / Channels;
                        var meanD = Vector256.Create(mean);
                        var v0 = Vector256<double>.Zero;
                        var v1 = Vector256<double>.Zero;
                        for (int c = 0; c < Channels; c += 8)
                        {
                            var v = Avx.LoadVector256(src + c);
                            var d0 = Avx.Subtract(Avx.ConvertToVector256Double(v.GetLower()), meanD);
                            var d1 = Avx.Subtract(Avx.ConvertToVector256Double(v.GetUpper()), meanD);
                            v0 = Fma.MultiplyAdd(d0, d0, v0);
                            v1 = Fma.MultiplyAdd(d1, d1, v1);
                        }
                        float invStd = 1f / MathF.Sqrt((float)(Vector256.Sum(v0 + v1) / Channels) + LayerNormEps);
                        float meanF = (float)mean;
                        var mfV = Vector256.Create(meanF);
                        var invV = Vector256.Create(invStd);
                        for (int c = 0; c < Channels; c += 8)
                        {
                            var n = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(src + c), mfV), invV);
                            Avx.Store(dst + c, Fma.MultiplyAdd(n, Avx.LoadVector256(gp + c), Avx.LoadVector256(bp + c)));
                        }
                    }
                    else
                    {
                        double sum = 0;
                        for (int c = 0; c < Channels; c++) sum += src[c];
                        double mean = sum / Channels;
                        double variance = 0;
                        for (int c = 0; c < Channels; c++)
                        {
                            double d = src[c] - mean;
                            variance += d * d;
                        }
                        float invStd = 1f / MathF.Sqrt((float)(variance / Channels) + LayerNormEps);
                        float meanF = (float)mean;
                        for (int c = 0; c < Channels; c++)
                            dst[c] = (src[c] - meanF) * invStd * gp[c] + bp[c];
                    }
                }
            });

            // pwconv1: [T, 512] @ [512, 1024] (pre-packed!)
            NativeBlas.SgemmPackedB(frames, Hidden, Channels, normed, Channels, block.Pw1Weight, pw1, Hidden);

            // Fuse bias + exact GELU + row-major GRN L2 partial-sum accumulation (eliminates 4K-aliased column loop!).
            int normWorkers = Math.Min(threads, Math.Max(1, (frames + 15) / 16));
            Array.Clear(partNorms, 0, normWorkers * Hidden);
            Parallel.For(0, normWorkers, po, w =>
            {
                int t0 = w * frames / normWorkers;
                int t1 = (w + 1) * frames / normWorkers;
                int pOff = w * Hidden;
                fixed (float* pp = pw1, bp = block.Pw1Bias)
                fixed (double* pnp = partNorms)
                {
                    double* acc = pnp + pOff;
                    if (avx)
                    {
                        for (int t = t0; t < t1; t++)
                        {
                            float* row = pp + (long)t * Hidden;
                            for (int h = 0; h < Hidden; h += 8)
                            {
                                var g = MathOps.Gelu256(Avx.Add(Avx.LoadVector256(row + h), Avx.LoadVector256(bp + h)));
                                Avx.Store(row + h, g);
                                var lo = Avx.ConvertToVector256Double(g.GetLower());
                                var hi = Avx.ConvertToVector256Double(g.GetUpper());
                                Avx.Store(acc + h, Fma.MultiplyAdd(lo, lo, Avx.LoadVector256(acc + h)));
                                Avx.Store(acc + h + 4, Fma.MultiplyAdd(hi, hi, Avx.LoadVector256(acc + h + 4)));
                            }
                        }
                    }
                    else
                    {
                        for (int t = t0; t < t1; t++)
                        {
                            float* row = pp + (long)t * Hidden;
                            for (int h = 0; h < Hidden; h++)
                            {
                                float g = MathOps.Gelu(row[h] + bp[h]);
                                row[h] = g;
                                acc[h] += (double)g * g;
                            }
                        }
                    }
                }
            });

            double meanNorm = 0;
            for (int h = 0; h < Hidden; h++)
            {
                double sum = 0;
                for (int w = 0; w < normWorkers; w++) sum += partNorms[w * Hidden + h];
                double n = Math.Sqrt(sum);
                norms[h] = n;
                meanNorm += n;
            }
            meanNorm /= Hidden;
            float invDenom = 1f / (float)(meanNorm + GrnEps);
            for (int h = 0; h < Hidden; h++) grnScale[h] = (float)norms[h] * invDenom;

            Parallel.For(0, frames, po, t =>
            {
                int row = t * Hidden;
                fixed (float* pp = pw1, gp = grnOut, gam = block.GrnGamma, bet = block.GrnBeta)
                {
                    float* src = pp + row;
                    float* dst = gp + row;
                    if (avx)
                    {
                        for (int h = 0; h < Hidden; h += 8)
                        {
                            var v = Avx.LoadVector256(src + h);
                            var s = Avx.Multiply(Avx.LoadVector256(grnScale + h), Avx.LoadVector256(gam + h));
                            var y = Fma.MultiplyAdd(v, s, Avx.Add(Avx.LoadVector256(bet + h), v));
                            Avx.Store(dst + h, y);
                        }
                    }
                    else
                    {
                        for (int h = 0; h < Hidden; h++)
                        {
                            float v = src[h];
                            dst[h] = v * grnScale[h] * gam[h] + bet[h] + v;
                        }
                    }
                }
            });

            // pwconv2: [T, 1024] @ [1024, 512] (pre-packed!), residual add + bias.
            NativeBlas.SgemmPackedB(frames, Channels, Hidden, grnOut, Hidden, block.Pw2Weight, pw2, Channels);
            Parallel.For(0, frames, po, t =>
            {
                int row = t * Channels;
                fixed (float* xp = x, p2p = pw2, bp = block.Pw2Bias)
                {
                    float* xd = xp + row;
                    float* s = p2p + row;
                    int c = 0;
                    if (avx)
                    {
                        for (; c + 8 <= Channels; c += 8)
                            Avx.Store(xd + c, Avx.Add(Avx.LoadVector256(xd + c), Avx.Add(Avx.LoadVector256(s + c), Avx.LoadVector256(bp + c))));
                    }
                    for (; c < Channels; c++) xd[c] += s[c] + bp[c];
                }
            });
        }

        // Split final projection to reuse the shared text matmul:
        //   negative  = x @ W_text + bias
        //   staticOut = promptMel @ W_mel + negative   (45% fewer FLOPs than [mel,x] @ W_proj + x @ W_text!)
        var melT = ws.MelT;
        Parallel.For(0, frames, po, t =>
        {
            int dst = t * MelChannels;
            fixed (float* pxp = promptX, mp = melT)
            {
                for (int c = 0; c < MelChannels; c++) mp[dst + c] = pxp[(long)c * frames + t];
            }
        });

        var negative = new float[frames * Hidden];
        NativeBlas.SgemmPackedB(frames, Hidden, Channels, x, Channels, _projWeightText, negative, Hidden);
        var staticOut = new float[frames * Hidden];
        NativeBlas.SgemmPackedB(frames, Hidden, MelChannels, melT, MelChannels, _projWeightMel, staticOut, Hidden);
        Parallel.For(0, frames, po, t =>
        {
            int row = t * Hidden;
            fixed (float* sp = staticOut, np = negative, bp = _projBias)
            {
                float* s = sp + row;
                float* n = np + row;
                int h = 0;
                if (avx)
                {
                    for (; h + 8 <= Hidden; h += 8)
                    {
                        var nv = Avx.Add(Avx.LoadVector256(n + h), Avx.LoadVector256(bp + h));
                        Avx.Store(n + h, nv);
                        Avx.Store(s + h, Avx.Add(Avx.LoadVector256(s + h), nv));
                    }
                }
                for (; h < Hidden; h++)
                {
                    float nv = n[h] + bp[h];
                    n[h] = nv;
                    s[h] += nv;
                }
            }
        });
        return (staticOut, negative);
    }
}

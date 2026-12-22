using System.Numerics;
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
    private readonly float[] _projWeight;     // [ProjIn, Hidden] = W[:, 100:712]^T
    private readonly float[] _projWeightText; // [Channels, Hidden] = rows 100..611 of _projWeight
    private readonly float[] _projBias;       // [Hidden]
    private readonly float[] _posEmbed;       // [PosMax, Channels]
    private int _wsFrames;
    private float[] _wsX = Array.Empty<float>();
    private float[] _wsDwOut = Array.Empty<float>();
    private float[] _wsNormed = Array.Empty<float>();
    private float[] _wsPw1 = Array.Empty<float>();
    private float[] _wsGrnOut = Array.Empty<float>();
    private float[] _wsPw2 = Array.Empty<float>();
    private float[] _wsConcat = Array.Empty<float>();
    private readonly double[] _wsNorms = new double[Hidden];

    private void EnsureWorkspace(int frames)
    {
        if (frames <= _wsFrames) return;
        _wsFrames = frames;
        _wsX = new float[checked(frames * Channels)];
        _wsDwOut = new float[checked(frames * Channels)];
        _wsNormed = new float[checked(frames * Channels)];
        _wsPw1 = new float[checked(frames * Hidden)];
        _wsGrnOut = new float[checked(frames * Hidden)];
        _wsPw2 = new float[checked(frames * Channels)];
        _wsConcat = new float[checked(frames * ProjIn)];
    }

    /// <summary>Preallocates the persistent workspace for a typical frame count.</summary>
    public void Warmup(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        EnsureWorkspace(frames);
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

    private SafetensorsV5CfmCondition(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 43)
            throw new InvalidDataException($"Expected 43 cfm_cond tensors, found {tensors.Count}");
        var projW = Get(tensors, "input_embed.proj.weight", Hidden, 712);
        _projBias = Get(tensors, "input_embed.proj.bias", Hidden);
        _posEmbed = Get(tensors, "pos_embed", PosMax, Channels);
        _projWeight = new float[ProjIn * Hidden];
        _projWeightText = new float[Channels * Hidden];
        for (int o = 0; o < Hidden; o++)
            for (int j = 0; j < ProjIn; j++)
            {
                float value = projW[o * 712 + MelChannels + j];
                _projWeight[j * Hidden + o] = value;
                if (j >= MelChannels) _projWeightText[(j - MelChannels) * Hidden + o] = value;
            }

        _blocks = new Block[Blocks];
        for (int b = 0; b < Blocks; b++)
        {
            string prefix = $"text_blocks.{b}.";
            var dwRaw = Get(tensors, prefix + "dwconv.weight", Channels, 1, Kernel);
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
                Pw1Weight = Get(tensors, prefix + "pwconv1.weight", Channels, Hidden),
                Pw1Bias = Get(tensors, prefix + "pwconv1.bias", Hidden),
                GrnGamma = gamma,
                GrnBeta = beta,
                Pw2Weight = Get(tensors, prefix + "pwconv2.weight", Hidden, Channels),
                Pw2Bias = Get(tensors, prefix + "pwconv2.bias", Channels),
            };
        }
    }

    public unsafe (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
    {
        if (frames <= 0) throw new ArgumentException("frames must be positive", nameof(frames));
        if (promptX.Length != MelChannels * frames)
            throw new ArgumentException($"promptX expects [{MelChannels},{frames}] = {MelChannels * frames} values, got {promptX.Length}");
        if (condition.Length != frames * Channels)
            throw new ArgumentException($"condition expects [{frames},{Channels}] = {frames * Channels} values, got {condition.Length}");

        // text = condition + pos_embed[clamp(t, 0, 4095)]
        EnsureWorkspace(frames);
        var x = _wsX;
        for (int t = 0; t < frames; t++)
        {
            int pos = Math.Min(t, PosMax - 1) * Channels;
            int dst = t * Channels;
            int src = t * Channels;
            for (int c = 0; c < Channels; c++) x[dst + c] = condition[src + c] + _posEmbed[pos + c];
        }

        var dwOut = _wsDwOut;
        var normed = _wsNormed;
        var pw1 = _wsPw1;
        var grnOut = _wsGrnOut;
        var pw2 = _wsPw2;
        var norms = _wsNorms;

        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        for (int b = 0; b < Blocks; b++)
        {
            var block = _blocks[b];
            // Depthwise conv (kernel 7, pad 3) over frame-major [T, C].
            Parallel.For(0, frames, po, t =>
            {
                int dst = t * Channels;
                int width = Vector<float>.Count;
                int c = 0;
                for (; c <= Channels - width; c += width)
                {
                    var acc = new Vector<float>(block.DwBias, c);
                    for (int k = 0; k < Kernel; k++)
                    {
                        int srcT = t - Padding + k;
                        if ((uint)srcT >= (uint)frames) continue;
                        acc += new Vector<float>(x, srcT * Channels + c) * new Vector<float>(block.DwWeight, k * Channels + c);
                    }
                    acc.CopyTo(dwOut, dst + c);
                }
                for (; c < Channels; c++)
                {
                    float acc = block.DwBias[c];
                    for (int k = 0; k < Kernel; k++)
                    {
                        int srcT = t - Padding + k;
                        if ((uint)srcT >= (uint)frames) continue;
                        acc += x[srcT * Channels + c] * block.DwWeight[k * Channels + c];
                    }
                    dwOut[dst + c] = acc;
                }
            });

            // LayerNorm over channels per frame.
            Parallel.For(0, frames, po, t =>
            {
                int row = t * Channels;
                double sum = 0;
                for (int c = 0; c < Channels; c++) sum += dwOut[row + c];
                double mean = sum / Channels;
                double variance = 0;
                for (int c = 0; c < Channels; c++)
                {
                    double d = dwOut[row + c] - mean;
                    variance += d * d;
                }
                float invStd = 1f / MathF.Sqrt((float)(variance / Channels) + LayerNormEps);
                float meanF = (float)mean;
                for (int c = 0; c < Channels; c++)
                    normed[row + c] = (dwOut[row + c] - meanF) * invStd * block.NormWeight[c] + block.NormBias[c];
            });

            // pwconv1: [T, 512] @ [512, 1024] + bias
            NativeBlas.Sgemm(frames, Hidden, Channels, normed, Channels, block.Pw1Weight, Hidden, pw1, Hidden);
            // GELU(exact) then GRN.
            if (MathOps.HasAvx2Fma && Hidden >= 8)
            {
                Parallel.For(0, frames, po, t =>
                {
                    fixed (float* pp = pw1)
                    fixed (float* bp = block.Pw1Bias)
                    {
                        float* row = pp + (long)t * Hidden;
                        int h = 0;
                        for (; h + 8 <= Hidden; h += 8)
                            Avx.Store(row + h, MathOps.Gelu256(Avx.Add(Avx.LoadVector256(row + h), Avx.LoadVector256(bp + h))));
                        for (; h < Hidden; h++) row[h] = MathOps.Gelu(row[h] + bp[h]);
                    }
                });
            }
            else
            {
                Parallel.For(0, frames, po, t =>
                {
                    int row = t * Hidden;
                    for (int h = 0; h < Hidden; h++)
                    {
                        float v = pw1[row + h] + block.Pw1Bias[h];
                        pw1[row + h] = MathOps.Gelu(v);
                    }
                });
            }
            Parallel.For(0, Hidden, po, h =>
            {
                double sum = 0;
                for (int t = 0; t < frames; t++)
                {
                    float v = pw1[t * Hidden + h];
                    sum += v * v;
                }
                norms[h] = Math.Sqrt(sum);
            });
            double meanNorm = 0;
            for (int h = 0; h < Hidden; h++) meanNorm += norms[h];
            meanNorm /= Hidden;
            float denom = (float)(meanNorm + GrnEps);
            Parallel.For(0, frames, po, t =>
            {
                int row = t * Hidden;
                for (int h = 0; h < Hidden; h++)
                {
                    float v = pw1[row + h];
                    float scale = (float)norms[h] / denom;
                    grnOut[row + h] = v * scale * block.GrnGamma[h] + block.GrnBeta[h] + v;
                }
            });

            // pwconv2: [T, 1024] @ [1024, 512] + bias, residual add.
            NativeBlas.Sgemm(frames, Channels, Hidden, grnOut, Hidden, block.Pw2Weight, Channels, pw2, Channels);
            Parallel.For(0, frames, po, t =>
            {
                int row = t * Channels;
                for (int c = 0; c < Channels; c++) x[row + c] += pw2[row + c] + block.Pw2Bias[c];
            });
        }

        // Concat prompt mel (transposed from [100, T]) with text_out [T, 512].
        var concat = _wsConcat;
        for (int t = 0; t < frames; t++)
        {
            int dst = t * ProjIn;
            for (int c = 0; c < MelChannels; c++) concat[dst + c] = promptX[c * frames + t];
            Array.Copy(x, t * Channels, concat, dst + MelChannels, Channels);
        }

        var staticOut = new float[frames * Hidden];
        NativeBlas.Sgemm(frames, Hidden, ProjIn, concat, ProjIn, _projWeight, Hidden, staticOut, Hidden);
        var negative = new float[frames * Hidden];
        NativeBlas.Sgemm(frames, Hidden, Channels, x, Channels, _projWeightText, Hidden, negative, Hidden);
        Parallel.For(0, frames, po, t =>
        {
            int row = t * Hidden;
            for (int h = 0; h < Hidden; h++)
            {
                float bias = _projBias[h];
                staticOut[row + h] += bias;
                negative[row + h] += bias;
            }
        });
        return (staticOut, negative);
    }
}

using System.Numerics;

namespace AstraTTS.Inference;

/// <summary>V5 CFM DiT single-step velocity estimator.</summary>
public interface IV5CfmStep
{
    string ComputeBackend { get; }

    /// <summary>
    /// Runs one DiT step.
    /// </summary>
    /// <param name="x">Channel-major noisy mel [100, frames].</param>
    /// <param name="frames">Number of mel frames T.</param>
    /// <param name="t">Flow time in [0, 1).</param>
    /// <param name="staticCond">Static conditioning [frames, 1024] row-major (from cfm_cond).</param>
    /// <returns>Channel-major velocity [100, frames].</returns>
    float[] Step(float[] x, int frames, float t, float[] staticCond);
}

/// <summary>
/// Native CPU implementation of cfm_step.onnx: 22-layer DiT (hidden 1024, 16 heads x 64,
/// FFN 2048 with tanh-GELU), sinusoidal time MLP, AdaLN modulation, grouped positional convs
/// (16 groups x 64 channels, kernel 31), partial RoPE on the first 64 channels of Q/K, and
/// channel-major mel input/output.
/// </summary>
public sealed class SafetensorsV5CfmStep : IV5CfmStep
{
    private const int Hidden = 1024;
    private const int Blocks = 22;
    private const int Heads = 16;
    private const int HeadDim = 64;
    private const int Ffn = 2048;
    private const int Mel = 100;
    private const int ConvGroups = 16;
    private const int ConvChannels = 64;
    private const int ConvKernel = 31;
    private const int ConvPad = 15;
    private const float LayerNormEps = 1e-6f;
    private const float QkScale = 0.35355339f; // 64^(-1/4)
    private const float GeluC = 0.044715f;
    private const float GeluSqrt2OverPi = 0.7978845608f;

    private sealed class Block
    {
        public required float[] AttnNormWeight, AttnNormBias; // [6144, 1024], [6144]
        public required float[] QWeight, QBias;              // [1024, 1024]
        public required float[] KWeight, KBias;
        public required float[] VWeight, VBias;
        public required float[] OutWeight, OutBias;
        public required float[] Ff1Weight, Ff1Bias;          // [1024, 2048], [2048]
        public required float[] Ff2Weight, Ff2Bias;          // [2048, 1024], [1024]
    }

    private readonly float[] _timeFreq;       // [128]
    private readonly float[] _ropeFreq;       // [32]
    private readonly float[] _timeW0, _timeB0; // [1024, 256], [1024]
    private readonly float[] _timeW2, _timeB2; // [1024, 1024], [1024]
    private readonly float[] _inputProjW;     // [100, 1024]
    private readonly float[][][] _conv0Taps, _conv2Taps; // [16][31][64*64]
    private readonly float[] _conv0Bias, _conv2Bias;
    private readonly float[] _normOutW, _normOutB; // [2048, 1024], [2048]
    private readonly float[] _projOutW, _projOutB; // [1024, 100], [100]
    private readonly Block[] _blocks;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsV5CfmStep Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadV5CfmStep(weightsPath);
        return new SafetensorsV5CfmStep(tensors);
    }

    private static float[] Get(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var tensor))
            throw new InvalidDataException($"Missing cfm_step tensor: {name}");
        if (tensor.Int8 != null) throw new InvalidDataException($"{name}: expected F32");
        if (tensor.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: expected rank {shape.Length}, got {tensor.Shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (tensor.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: expected shape [{string.Join(",", shape)}], got [{string.Join(",", tensor.Shape)}]");
        return tensor.Data;
    }

    private static float[][][] BuildConvTaps(Dictionary<string, SafeTensor> tensors, string prefix)
    {
        var w = Get(tensors, prefix + ".weight", 1024, ConvChannels, ConvKernel);
        var taps = new float[ConvGroups][][];
        for (int g = 0; g < ConvGroups; g++)
        {
            taps[g] = new float[ConvKernel][];
            for (int k = 0; k < ConvKernel; k++)
            {
                var tap = new float[ConvChannels * ConvChannels];
                for (int o = 0; o < ConvChannels; o++)
                {
                    int outChannel = g * ConvChannels + o;
                    for (int c = 0; c < ConvChannels; c++)
                        tap[o * ConvChannels + c] = w[((outChannel * ConvChannels + c) * ConvKernel) + k];
                }
                taps[g][k] = tap;
            }
        }
        return taps;
    }

    private SafetensorsV5CfmStep(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 323)
            throw new InvalidDataException($"Expected 323 cfm_step tensors, found {tensors.Count}");

        _timeFreq = Get(tensors, "time_freq", 128);
        _ropeFreq = Get(tensors, "rope_freq", 32);
        _timeW0 = Get(tensors, "time_mlp.0.weight", 1024, 256);
        _timeB0 = Get(tensors, "time_mlp.0.bias", 1024);
        _timeW2 = Get(tensors, "time_mlp.2.weight", 1024, 1024);
        _timeB2 = Get(tensors, "time_mlp.2.bias", 1024);
        _inputProjW = Get(tensors, "input_embed.proj.weight", Mel, Hidden);
        _conv0Taps = BuildConvTaps(tensors, "conv_pos.0");
        _conv0Bias = Get(tensors, "conv_pos.0.bias", 1024);
        _conv2Taps = BuildConvTaps(tensors, "conv_pos.2");
        _conv2Bias = Get(tensors, "conv_pos.2.bias", 1024);
        _normOutW = Get(tensors, "norm_out.linear.weight", 2048, 1024);
        _normOutB = Get(tensors, "norm_out.linear.bias", 2048);
        _projOutW = Get(tensors, "proj_out.weight", 1024, Mel);
        _projOutB = Get(tensors, "proj_out.bias", Mel);

        _blocks = new Block[Blocks];
        for (int n = 0; n < Blocks; n++)
        {
            string p = $"blocks.{n}.";
            _blocks[n] = new Block
            {
                AttnNormWeight = Get(tensors, p + "attn_norm.weight", 6144, 1024),
                AttnNormBias = Get(tensors, p + "attn_norm.bias", 6144),
                QWeight = Get(tensors, p + "to_q.weight", Hidden, Hidden),
                QBias = Get(tensors, p + "to_q.bias", Hidden),
                KWeight = Get(tensors, p + "to_k.weight", Hidden, Hidden),
                KBias = Get(tensors, p + "to_k.bias", Hidden),
                VWeight = Get(tensors, p + "to_v.weight", Hidden, Hidden),
                VBias = Get(tensors, p + "to_v.bias", Hidden),
                OutWeight = Get(tensors, p + "to_out.weight", Hidden, Hidden),
                OutBias = Get(tensors, p + "to_out.bias", Hidden),
                Ff1Weight = Get(tensors, p + "ff1.weight", Hidden, Ffn),
                Ff1Bias = Get(tensors, p + "ff1.bias", Ffn),
                Ff2Weight = Get(tensors, p + "ff2.weight", Ffn, Hidden),
                Ff2Bias = Get(tensors, p + "ff2.bias", Hidden),
            };
        }
    }

    public float[] Step(float[] x, int frames, float t, float[] staticCond)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (staticCond == null) throw new ArgumentNullException(nameof(staticCond));
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (x.Length != Mel * frames)
            throw new ArgumentException($"x must have {Mel * frames} values, got {x.Length}", nameof(x));
        if (staticCond.Length != Hidden * frames)
            throw new ArgumentException($"staticCond must have {Hidden * frames} values, got {staticCond.Length}", nameof(staticCond));
        int threads = Math.Max(1, NativeBlas.Threads);

        // 1. input_embed: x^T @ proj[:, 0:100]^T + static -> [T, 1024].
        var xT = new float[frames * Mel];
        for (int c = 0; c < Mel; c++)
        {
            int src = c * frames;
            for (int i = 0; i < frames; i++) xT[i * Mel + c] = x[src + i];
        }
        var hidden = new float[frames * Hidden];
        NativeBlas.Sgemm(frames, Hidden, Mel, xT, Mel, _inputProjW, Hidden, hidden, Hidden);
        for (int i = 0; i < hidden.Length; i++) hidden[i] += staticCond[i];

        // 2. conv_pos_embed: transpose to channel-major, two grouped convs (GELU-like
        //    x*tanh(softplus(x))) with residual, then transpose back.
        var channelMajor = new float[Hidden * frames];
        for (int i = 0; i < frames; i++)
        {
            int src = i * Hidden;
            for (int c = 0; c < Hidden; c++) channelMajor[c * frames + i] = hidden[src + c];
        }
        var conv1 = new float[Hidden * frames];
        GroupedConv(channelMajor, frames, _conv0Taps, _conv0Bias, conv1);
        var conv2 = new float[Hidden * frames];
        GroupedConv(conv1, frames, _conv2Taps, _conv2Bias, conv2);
        for (int i = 0; i < conv2.Length; i++) conv2[i] += channelMajor[i];
        for (int i = 0; i < frames; i++)
        {
            int dst = i * Hidden;
            for (int c = 0; c < Hidden; c++) hidden[dst + c] = conv2[c * frames + i];
        }

        // 3. time embedding + SiLU (reused by every block and norm_out).
        var timeSiLU = ComputeTimeEmbedding(t);

        // 4. 22 DiT blocks.
        for (int n = 0; n < Blocks; n++)
            ForwardBlock(hidden, frames, timeSiLU, _blocks[n], threads);

        // 5. norm_out AdaLN + proj_out -> velocity [100, T].
        var modOut = new float[2 * Hidden];
        MatVec(timeSiLU, _normOutW, 2 * Hidden, Hidden, _normOutB, modOut);
        LayerNormModulate(hidden, hidden, frames, modOut, scaleOffset: 0, shiftOffset: Hidden, threads);
        var velT = new float[frames * Mel];
        NativeBlas.Sgemm(frames, Mel, Hidden, hidden, Hidden, _projOutW, Mel, velT, Mel);
        AddBiasRows(velT, frames, Mel, _projOutB, threads);
        var velocity = new float[Mel * frames];
        for (int i = 0; i < frames; i++)
            for (int c = 0; c < Mel; c++) velocity[c * frames + i] = velT[i * Mel + c];
        return velocity;
    }

    private float[] ComputeTimeEmbedding(float t)
    {
        var emb = new float[256];
        float scaled = t * 1000f;
        for (int j = 0; j < 128; j++)
        {
            float angle = scaled * _timeFreq[j];
            emb[j] = MathF.Sin(angle);
            emb[128 + j] = MathF.Cos(angle);
        }
        var h = new float[Hidden];
        MatVec(emb, _timeW0, Hidden, 256, _timeB0, h);
        for (int i = 0; i < Hidden; i++) h[i] = Silu(h[i]);
        var te = new float[Hidden];
        MatVec(h, _timeW2, Hidden, Hidden, _timeB2, te);
        for (int i = 0; i < Hidden; i++) te[i] = Silu(te[i]);
        return te;
    }

    private void ForwardBlock(float[] hidden, int frames, float[] timeSiLU, Block block, int threads)
    {
        // AdaLN modulation: 6 chunks of 1024 (shift_attn, scale_attn, gate_attn,
        // shift_ff, scale_ff, gate_ff).
        var mod = new float[6 * Hidden];
        MatVec(timeSiLU, block.AttnNormWeight, 6 * Hidden, Hidden, block.AttnNormBias, mod);

        // Attention path.
        var norm = new float[frames * Hidden];
        LayerNormModulate(hidden, norm, frames, mod, scaleOffset: Hidden, shiftOffset: 0, threads);
        var q = new float[frames * Hidden];
        var k = new float[frames * Hidden];
        var v = new float[frames * Hidden];
        NativeBlas.Sgemm(frames, Hidden, Hidden, norm, Hidden, block.QWeight, Hidden, q, Hidden);
        NativeBlas.Sgemm(frames, Hidden, Hidden, norm, Hidden, block.KWeight, Hidden, k, Hidden);
        NativeBlas.Sgemm(frames, Hidden, Hidden, norm, Hidden, block.VWeight, Hidden, v, Hidden);
        AddBiasRows(q, frames, Hidden, block.QBias, threads);
        AddBiasRows(k, frames, Hidden, block.KBias, threads);
        AddBiasRows(v, frames, Hidden, block.VBias, threads);
        ApplyRope(q, frames);
        ApplyRope(k, frames);

        var attnOut = new float[frames * Hidden];
        Parallel.For(0, Heads, new ParallelOptions { MaxDegreeOfParallelism = threads }, head =>
        {
            int col = head * HeadDim;
            var qh = new float[frames * HeadDim];
            var kh = new float[frames * HeadDim];
            var vh = new float[frames * HeadDim];
            for (int i = 0; i < frames; i++)
            {
                int src = i * Hidden + col;
                int dst = i * HeadDim;
                for (int d = 0; d < HeadDim; d++)
                {
                    qh[dst + d] = q[src + d] * QkScale;
                    kh[dst + d] = k[src + d] * QkScale;
                    vh[dst + d] = v[src + d];
                }
            }
            var khT = new float[HeadDim * frames];
            for (int i = 0; i < frames; i++)
                for (int d = 0; d < HeadDim; d++)
                    khT[d * frames + i] = kh[i * HeadDim + d];

            var scores = new float[frames * frames];
            NativeBlas.Sgemm(frames, frames, HeadDim, qh, HeadDim, khT, frames, scores, frames, maxThreads: 1);
            for (int i = 0; i < frames; i++)
            {
                int row = i * frames;
                float max = float.NegativeInfinity;
                for (int j = 0; j < frames; j++) if (scores[row + j] > max) max = scores[row + j];
                double sum = 0;
                for (int j = 0; j < frames; j++)
                {
                    float e = MathF.Exp(scores[row + j] - max);
                    scores[row + j] = e;
                    sum += e;
                }
                float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                for (int j = 0; j < frames; j++) scores[row + j] *= inv;
            }
            var outH = new float[frames * HeadDim];
            NativeBlas.Sgemm(frames, HeadDim, frames, scores, frames, vh, HeadDim, outH, HeadDim, maxThreads: 1);
            for (int i = 0; i < frames; i++)
                Array.Copy(outH, i * HeadDim, attnOut, i * Hidden + col, HeadDim);
        });

        var proj = new float[frames * Hidden];
        NativeBlas.Sgemm(frames, Hidden, Hidden, attnOut, Hidden, block.OutWeight, Hidden, proj, Hidden);
        AddBiasRows(proj, frames, Hidden, block.OutBias, threads);
        int gateA = 2 * Hidden;
        for (int i = 0; i < frames; i++)
        {
            int row = i * Hidden;
            for (int c = 0; c < Hidden; c++) hidden[row + c] += mod[gateA + c] * proj[row + c];
        }

        // Feed-forward path.
        LayerNormModulate(hidden, norm, frames, mod, scaleOffset: 4 * Hidden, shiftOffset: 3 * Hidden, threads);
        var inter = new float[frames * Ffn];
        NativeBlas.Sgemm(frames, Ffn, Hidden, norm, Hidden, block.Ff1Weight, Ffn, inter, Ffn);
        AddBiasRows(inter, frames, Ffn, block.Ff1Bias, threads);
        GeluTanhInPlace(inter, threads);
        var ffOut = new float[frames * Hidden];
        NativeBlas.Sgemm(frames, Hidden, Ffn, inter, Ffn, block.Ff2Weight, Hidden, ffOut, Hidden);
        AddBiasRows(ffOut, frames, Hidden, block.Ff2Bias, threads);
        int gateF = 5 * Hidden;
        for (int i = 0; i < frames; i++)
        {
            int row = i * Hidden;
            for (int c = 0; c < Hidden; c++) hidden[row + c] += mod[gateF + c] * ffOut[row + c];
        }
    }

    private void ApplyRope(float[] data, int frames)
    {
        // Partial RoPE on the first 64 channels using interleaved (even, odd) pairs and the
        // duplicated cos/sin table of cfm_step.onnx.
        for (int i = 0; i < frames; i++)
        {
            int baseIdx = i * Hidden;
            for (int p = 0; p < 32; p++)
            {
                float angle = i * _ropeFreq[p];
                float c = MathF.Cos(angle);
                float s = MathF.Sin(angle);
                int idx = baseIdx + 2 * p;
                float a = data[idx];
                float b = data[idx + 1];
                data[idx] = a * c - b * s;
                data[idx + 1] = b * c + a * s;
            }
        }
    }

    private static void GroupedConv(float[] input, int frames, float[][][] taps, float[] bias, float[] output)
    {
        int paddedLen = frames + 2 * ConvPad;
        var padded = new float[ConvChannels * paddedLen];
        var outG = new float[ConvChannels * frames];
        for (int g = 0; g < ConvGroups; g++)
        {
            for (int c = 0; c < ConvChannels; c++)
                Array.Copy(input, (g * ConvChannels + c) * frames, padded, c * paddedLen + ConvPad, frames);
            for (int tap = 0; tap < ConvKernel; tap++)
                NativeBlas.Sgemm(ConvChannels, frames, ConvChannels, taps[g][tap], ConvChannels,
                                 padded, paddedLen, outG, frames, accumulate: tap > 0, bOffset: tap);
            for (int o = 0; o < ConvChannels; o++)
            {
                float b = bias[g * ConvChannels + o];
                int row = o * frames;
                int outRow = (g * ConvChannels + o) * frames;
                for (int i = 0; i < frames; i++)
                {
                    float v = outG[row + i] + b;
                    output[outRow + i] = v * MathF.Tanh(Softplus(v));
                }
            }
        }
    }

    private static float Softplus(float x)
    {
        if (x > 20f) return x;
        return MathF.Log(1f + MathF.Exp(x));
    }

    private static float Silu(float x) => x / (1f + MathF.Exp(-x));

    private static void MatVec(float[] x, float[] w, int outDim, int inDim, float[]? bias, float[] y)
    {
        int threads = Math.Max(1, NativeBlas.Threads);
        Parallel.For(0, outDim, new ParallelOptions { MaxDegreeOfParallelism = threads }, o =>
        {
            int row = o * inDim;
            float sum = 0f;
            int c = 0;
            int vc = Vector<float>.Count;
            if (Vector.IsHardwareAccelerated)
            {
                var acc = Vector<float>.Zero;
                for (; c + vc <= inDim; c += vc)
                    acc += new Vector<float>(x, c) * new Vector<float>(w, row + c);
                for (int i = 0; i < vc; i++) sum += acc[i];
            }
            for (; c < inDim; c++) sum += x[c] * w[row + c];
            y[o] = sum + (bias != null ? bias[o] : 0f);
        });
    }

    private static void LayerNormModulate(float[] input, float[] output, int rows, float[] mod, int scaleOffset, int shiftOffset, int threads)
    {
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * Hidden;
            double sum = 0;
            for (int c = 0; c < Hidden; c++) sum += input[row + c];
            double mean = sum / Hidden;
            double variance = 0;
            for (int c = 0; c < Hidden; c++)
            {
                double d = input[row + c] - mean;
                variance += d * d;
            }
            float invStd = 1f / MathF.Sqrt((float)(variance / Hidden) + LayerNormEps);
            float meanF = (float)mean;
            for (int c = 0; c < Hidden; c++)
            {
                float n = (input[row + c] - meanF) * invStd;
                output[row + c] = n * (1f + mod[scaleOffset + c]) + mod[shiftOffset + c];
            }
        });
    }

    private static void AddBiasRows(float[] data, int rows, int cols, float[] bias, int threads)
    {
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * cols;
            for (int c = 0; c < cols; c++) data[row + c] += bias[c];
        });
    }

    private static void GeluTanhInPlace(float[] data, int threads)
    {
        Parallel.For(0, data.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            float x = data[i];
            data[i] = 0.5f * x * (1f + MathF.Tanh(GeluSqrt2OverPi * (x + GeluC * x * x * x)));
        });
    }
}

namespace AstraTTS.Inference;

/// <summary>HuBERT / Wav2Vec2 SSL feature extractor (16 kHz waveform -> 50 Hz [768, T] features).</summary>
public interface ISslEncoder
{
    string ComputeBackend { get; }

    /// <summary>
    /// Extracts channel-major SSL content [768, T] from a mono 16 kHz waveform.
    /// The input buffer is not modified.
    /// </summary>
    float[] Extract(float[] audio16k);
}

/// <summary>
/// Native CPU implementation of ssl.onnx: 7-layer conv feature extractor (with per-channel
/// InstanceNorm affine on the first layer), feature projection, weight-normalized grouped
/// positional convolution, and a 12-layer post-norm Transformer encoder.
/// </summary>
public sealed class SafetensorsSslEncoder : ISslEncoder
{
    private const int FeatureDim = 512;
    private const int Hidden = 768;
    private const int Heads = 12;
    private const int HeadDim = 64;
    private const int Ffn = 3072;
    private const int Layers = 12;
    private const int PosGroups = 16;
    private const int PosGroupChannels = 48; // Hidden / PosGroups
    private const int PosKernel = 128;
    private const int PosPadding = 64;
    private const float LayerNormEps = 1e-5f;
    private const float InstanceNormEps = 1e-5f;
    private static readonly int[] ConvKernels = { 10, 3, 3, 3, 3, 2, 2 };
    private static readonly int[] ConvStrides = { 5, 2, 2, 2, 2, 2, 2 };

    private sealed class ConvLayer
    {
        public required float[][] Taps; // [kernel][outChannels * inChannels]
        public required int InChannels;
        public required int OutChannels;
        public required int Kernel;
        public required int Stride;
    }

    private sealed class AttentionLayer
    {
        public required float[] QWeight, QBias;
        public required float[] KWeight, KBias;
        public required float[] VWeight, VBias;
        public required float[] OutWeight, OutBias;
    }

    private sealed class EncoderLayer
    {
        public required AttentionLayer Attention;
        public required float[] LayerNormWeight, LayerNormBias;
        public required float[] Ff1Weight, Ff1Bias;
        public required float[] Ff2Weight, Ff2Bias;
        public required float[] FinalLayerNormWeight, FinalLayerNormBias;
    }

    private readonly ConvLayer[] _convs;
    private readonly float[] _conv0NormWeight;
    private readonly float[] _conv0NormBias;
    private readonly float[] _fpNormWeight, _fpNormBias;
    private readonly float[] _fpProjWeight, _fpProjBias;
    private readonly float[][][] _posWeights; // [group][tap][48 * 48]
    private readonly float[] _posBias;
    private readonly float[] _encoderNormWeight, _encoderNormBias;
    private readonly EncoderLayer[] _layers;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsSslEncoder Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadSslEncoder(weightsPath);
        return new SafetensorsSslEncoder(tensors);
    }

    private static float[] Get(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var tensor))
            throw new InvalidDataException($"Missing ssl tensor: {name}");
        if (tensor.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: expected rank {shape.Length}, got {tensor.Shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (tensor.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: expected shape [{string.Join(",", shape)}], got [{string.Join(",", tensor.Shape)}]");
        return tensor.Data;
    }

    private SafetensorsSslEncoder(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 210)
            throw new InvalidDataException($"Expected 210 ssl tensors, found {tensors.Count}");

        _convs = new ConvLayer[ConvKernels.Length];
        for (int i = 0; i < ConvKernels.Length; i++)
        {
            int inChannels = i == 0 ? 1 : FeatureDim;
            int kernel = ConvKernels[i];
            var raw = Get(tensors, $"feature_extractor.conv.{i}.weight", FeatureDim, inChannels, kernel);
            var taps = new float[kernel][];
            for (int k = 0; k < kernel; k++)
            {
                var tap = new float[FeatureDim * inChannels];
                for (int o = 0; o < FeatureDim; o++)
                    for (int c = 0; c < inChannels; c++)
                        tap[o * inChannels + c] = raw[(o * inChannels + c) * kernel + k];
                taps[k] = tap;
            }
            _convs[i] = new ConvLayer
            {
                Taps = taps,
                InChannels = inChannels,
                OutChannels = FeatureDim,
                Kernel = kernel,
                Stride = ConvStrides[i],
            };
        }
        _conv0NormWeight = Get(tensors, "feature_extractor.conv0.norm.weight", FeatureDim);
        _conv0NormBias = Get(tensors, "feature_extractor.conv0.norm.bias", FeatureDim);

        _fpNormWeight = Get(tensors, "feature_projection.layer_norm.weight", FeatureDim);
        _fpNormBias = Get(tensors, "feature_projection.layer_norm.bias", FeatureDim);
        _fpProjWeight = Get(tensors, "feature_projection.projection.weight", FeatureDim, Hidden);
        _fpProjBias = Get(tensors, "feature_projection.projection.bias", Hidden);

        _posBias = Get(tensors, "encoder.pos_conv.bias", Hidden);
        var orig0 = Get(tensors, "encoder.pos_conv.orig0", 1, 1, PosKernel);
        var orig1 = Get(tensors, "encoder.pos_conv.orig1", Hidden, PosGroupChannels, PosKernel);
        var norms = new double[PosKernel];
        for (int k = 0; k < PosKernel; k++)
        {
            double sum = 0;
            for (int o = 0; o < Hidden; o++)
                for (int c = 0; c < PosGroupChannels; c++)
                {
                    double v = orig1[(o * PosGroupChannels + c) * PosKernel + k];
                    sum += v * v;
                }
            norms[k] = Math.Sqrt(sum);
        }
        _posWeights = new float[PosGroups][][];
        for (int g = 0; g < PosGroups; g++)
        {
            _posWeights[g] = new float[PosKernel][];
            for (int k = 0; k < PosKernel; k++)
            {
                var w = new float[PosGroupChannels * PosGroupChannels];
                float scale = (float)(orig0[k] / norms[k]);
                for (int ol = 0; ol < PosGroupChannels; ol++)
                {
                    int o = g * PosGroupChannels + ol;
                    for (int cl = 0; cl < PosGroupChannels; cl++)
                        w[ol * PosGroupChannels + cl] = orig1[(o * PosGroupChannels + cl) * PosKernel + k] * scale;
                }
                _posWeights[g][k] = w;
            }
        }

        _encoderNormWeight = Get(tensors, "encoder.layer_norm.weight", Hidden);
        _encoderNormBias = Get(tensors, "encoder.layer_norm.bias", Hidden);
        _layers = new EncoderLayer[Layers];
        for (int n = 0; n < Layers; n++)
        {
            string p = $"encoder.layers.{n}.";
            _layers[n] = new EncoderLayer
            {
                Attention = new AttentionLayer
                {
                    QWeight = Get(tensors, p + "attention.q_proj.weight", Hidden, Hidden),
                    QBias = Get(tensors, p + "attention.q_proj.bias", Hidden),
                    KWeight = Get(tensors, p + "attention.k_proj.weight", Hidden, Hidden),
                    KBias = Get(tensors, p + "attention.k_proj.bias", Hidden),
                    VWeight = Get(tensors, p + "attention.v_proj.weight", Hidden, Hidden),
                    VBias = Get(tensors, p + "attention.v_proj.bias", Hidden),
                    OutWeight = Get(tensors, p + "attention.out_proj.weight", Hidden, Hidden),
                    OutBias = Get(tensors, p + "attention.out_proj.bias", Hidden),
                },
                LayerNormWeight = Get(tensors, p + "layer_norm.weight", Hidden),
                LayerNormBias = Get(tensors, p + "layer_norm.bias", Hidden),
                Ff1Weight = Get(tensors, p + "feed_forward.intermediate.weight", Hidden, Ffn),
                Ff1Bias = Get(tensors, p + "feed_forward.intermediate.bias", Ffn),
                Ff2Weight = Get(tensors, p + "feed_forward.output.weight", Ffn, Hidden),
                Ff2Bias = Get(tensors, p + "feed_forward.output.bias", Hidden),
                FinalLayerNormWeight = Get(tensors, p + "final_layer_norm.weight", Hidden),
                FinalLayerNormBias = Get(tensors, p + "final_layer_norm.bias", Hidden),
            };
        }
    }

    public float[] Extract(float[] audio16k)
    {
        if (audio16k == null) throw new ArgumentNullException(nameof(audio16k));
        if (audio16k.Length < ConvKernels[0])
            throw new ArgumentException($"audio must have at least {ConvKernels[0]} samples", nameof(audio16k));
        int threads = Math.Max(1, NativeBlas.Threads);

        // 1. Feature extractor.
        int frames = audio16k.Length;
        var x = ConvStrided(audio16k, frames, _convs[0], threads);
        frames = (frames - ConvKernels[0]) / ConvStrides[0] + 1;
        InstanceNormAffineGelu(x, frames, _conv0NormWeight, _conv0NormBias, threads);
        for (int i = 1; i < _convs.Length; i++)
        {
            x = ConvStrided(x, frames, _convs[i], threads);
            frames = (frames - ConvKernels[i]) / ConvStrides[i] + 1;
            GeluInPlace(x, threads);
        }
        int t = frames;

        // 2. Transpose to [T, 512], feature projection LayerNorm + Linear(512 -> 768).
        var feature = new float[t * FeatureDim];
        for (int c = 0; c < FeatureDim; c++)
        {
            int src = c * t;
            for (int i = 0; i < t; i++) feature[i * FeatureDim + c] = x[src + i];
        }
        LayerNormRows(feature, t, FeatureDim, _fpNormWeight, _fpNormBias, threads);
        var hidden = new float[t * Hidden];
        NativeBlas.Sgemm(t, Hidden, FeatureDim, feature, FeatureDim, _fpProjWeight, Hidden, hidden, Hidden);
        AddBiasRows(hidden, t, Hidden, _fpProjBias, threads);

        // 3. Positional grouped convolution + GELU, then add to feature projection.
        var posOut = new float[t * Hidden];
        PositionalConv(hidden, t, posOut, threads);
        for (int i = 0; i < hidden.Length; i++) hidden[i] += posOut[i];

        // 4. Encoder layer norm + 12 Transformer layers.
        LayerNormRows(hidden, t, Hidden, _encoderNormWeight, _encoderNormBias, threads);
        for (int n = 0; n < Layers; n++) ForwardLayer(hidden, t, _layers[n], threads);

        // 5. Transpose back to channel-major [768, T].
        var result = new float[Hidden * t];
        for (int i = 0; i < t; i++)
        {
            int src = i * Hidden;
            for (int c = 0; c < Hidden; c++) result[c * t + i] = hidden[src + c];
        }
        return result;
    }

    private static float[] ConvStrided(float[] x, int frames, ConvLayer conv, int threads)
    {
        int inChannels = conv.InChannels;
        int outChannels = conv.OutChannels;
        int kernel = conv.Kernel;
        int stride = conv.Stride;
        int outFrames = (frames - kernel) / stride + 1;
        int phaseLength = (frames + stride - 1) / stride;
        int maxOffset = (kernel - 1) / stride;
        if (phaseLength < outFrames + maxOffset) phaseLength = outFrames + maxOffset;

        float[][] phases;
        if (stride == 1)
        {
            phases = new[] { x };
            phaseLength = frames;
        }
        else
        {
            phases = new float[stride][];
            for (int p = 0; p < stride; p++) phases[p] = new float[inChannels * phaseLength];
            for (int c = 0; c < inChannels; c++)
            {
                int srcBase = c * frames;
                for (int p = 0; p < stride; p++)
                {
                    int dstBase = c * phaseLength;
                    int count = (frames - p + stride - 1) / stride;
                    var dst = phases[p];
                    for (int m = 0; m < count; m++) dst[dstBase + m] = x[srcBase + m * stride + p];
                }
            }
        }

        var output = new float[outChannels * outFrames];
        for (int tap = 0; tap < kernel; tap++)
        {
            int phase = tap % stride;
            int offset = tap / stride;
            NativeBlas.Sgemm(outChannels, outFrames, inChannels, conv.Taps[tap], inChannels,
                             phases[phase], phaseLength, output, outFrames,
                             accumulate: tap > 0, bOffset: offset);
        }
        return output;
    }

    private static void InstanceNormAffineGelu(float[] x, int frames, float[] weight, float[] bias, int threads)
    {
        Parallel.For(0, FeatureDim, new ParallelOptions { MaxDegreeOfParallelism = threads }, c =>
        {
            int row = c * frames;
            double sum = 0;
            for (int t = 0; t < frames; t++) sum += x[row + t];
            double mean = sum / frames;
            double variance = 0;
            for (int t = 0; t < frames; t++)
            {
                double d = x[row + t] - mean;
                variance += d * d;
            }
            float invStd = 1f / MathF.Sqrt((float)(variance / frames) + InstanceNormEps);
            float meanF = (float)mean;
            float w = weight[c];
            float b = bias[c];
            for (int t = 0; t < frames; t++)
                x[row + t] = MathOps.Gelu((x[row + t] - meanF) * invStd * w + b);
        });
    }

    private static void LayerNormRows(float[] data, int rows, int cols, float[] weight, float[] bias, int threads)
    {
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * cols;
            double sum = 0;
            for (int c = 0; c < cols; c++) sum += data[row + c];
            double mean = sum / cols;
            double variance = 0;
            for (int c = 0; c < cols; c++)
            {
                double d = data[row + c] - mean;
                variance += d * d;
            }
            float invStd = 1f / MathF.Sqrt((float)(variance / cols) + LayerNormEps);
            float meanF = (float)mean;
            for (int c = 0; c < cols; c++)
                data[row + c] = (data[row + c] - meanF) * invStd * weight[c] + bias[c];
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

    private static void GeluInPlace(float[] data, int threads)
    {
        if (data.Length < 4096)
        {
            for (int i = 0; i < data.Length; i++) data[i] = MathOps.Gelu(data[i]);
            return;
        }
        Parallel.For(0, data.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            data[i] = MathOps.Gelu(data[i]);
        });
    }

    private void PositionalConv(float[] hidden, int t, float[] posOut, int threads)
    {
        int paddedFrames = t + 2 * PosPadding;
        var padded = new float[Hidden * paddedFrames];
        for (int c = 0; c < Hidden; c++)
        {
            int src = c * paddedFrames + PosPadding;
            for (int i = 0; i < t; i++) padded[src + i] = hidden[i * Hidden + c];
        }

        Parallel.For(0, PosGroups, new ParallelOptions { MaxDegreeOfParallelism = threads }, g =>
        {
            var xg = new float[PosGroupChannels * paddedFrames];
            for (int cl = 0; cl < PosGroupChannels; cl++)
                Array.Copy(padded, (g * PosGroupChannels + cl) * paddedFrames, xg, cl * paddedFrames, paddedFrames);
            var outG = new float[PosGroupChannels * t];
            for (int tap = 0; tap < PosKernel; tap++)
            {
                NativeBlas.Sgemm(PosGroupChannels, t, PosGroupChannels, _posWeights[g][tap], PosGroupChannels,
                                 xg, paddedFrames, outG, t, accumulate: tap > 0, bOffset: tap, maxThreads: 1);
            }
            for (int ol = 0; ol < PosGroupChannels; ol++)
            {
                float bias = _posBias[g * PosGroupChannels + ol];
                int row = ol * t;
                int o = g * PosGroupChannels + ol;
                for (int i = 0; i < t; i++)
                    posOut[i * Hidden + o] = MathOps.Gelu(outG[row + i] + bias);
            }
        });
    }

    private void ForwardLayer(float[] hidden, int t, EncoderLayer layer, int threads)
    {
        var attn = layer.Attention;
        var q = new float[t * Hidden];
        var k = new float[t * Hidden];
        var v = new float[t * Hidden];
        NativeBlas.Sgemm(t, Hidden, Hidden, hidden, Hidden, attn.QWeight, Hidden, q, Hidden);
        NativeBlas.Sgemm(t, Hidden, Hidden, hidden, Hidden, attn.KWeight, Hidden, k, Hidden);
        NativeBlas.Sgemm(t, Hidden, Hidden, hidden, Hidden, attn.VWeight, Hidden, v, Hidden);
        AddBiasRows(q, t, Hidden, attn.QBias, threads);
        AddBiasRows(k, t, Hidden, attn.KBias, threads);
        AddBiasRows(v, t, Hidden, attn.VBias, threads);

        var attnOut = new float[t * Hidden];
        Parallel.For(0, Heads, new ParallelOptions { MaxDegreeOfParallelism = threads }, head =>
        {
            int col = head * HeadDim;
            var qh = new float[t * HeadDim];
            var kh = new float[t * HeadDim];
            var vh = new float[t * HeadDim];
            for (int i = 0; i < t; i++)
            {
                Array.Copy(q, i * Hidden + col, qh, i * HeadDim, HeadDim);
                Array.Copy(k, i * Hidden + col, kh, i * HeadDim, HeadDim);
                Array.Copy(v, i * Hidden + col, vh, i * HeadDim, HeadDim);
            }
            var khT = new float[HeadDim * t];
            for (int i = 0; i < t; i++)
                for (int d = 0; d < HeadDim; d++) khT[d * t + i] = kh[i * HeadDim + d];

            var scores = new float[t * t];
            NativeBlas.Sgemm(t, t, HeadDim, qh, HeadDim, khT, t, scores, t, maxThreads: 1);
            float scale = 1f / MathF.Sqrt(HeadDim);
            for (int i = 0; i < scores.Length; i++) scores[i] *= scale;
            for (int i = 0; i < t; i++)
            {
                int row = i * t;
                float max = float.NegativeInfinity;
                for (int j = 0; j < t; j++) if (scores[row + j] > max) max = scores[row + j];
                double sum = 0;
                for (int j = 0; j < t; j++)
                {
                    float e = MathF.Exp(scores[row + j] - max);
                    scores[row + j] = e;
                    sum += e;
                }
                float inv = (float)(1.0 / sum);
                for (int j = 0; j < t; j++) scores[row + j] *= inv;
            }
            var outH = new float[t * HeadDim];
            NativeBlas.Sgemm(t, HeadDim, t, scores, t, vh, HeadDim, outH, HeadDim, maxThreads: 1);
            for (int i = 0; i < t; i++) Array.Copy(outH, i * HeadDim, attnOut, i * Hidden + col, HeadDim);
        });

        var attnProj = new float[t * Hidden];
        NativeBlas.Sgemm(t, Hidden, Hidden, attnOut, Hidden, attn.OutWeight, Hidden, attnProj, Hidden);
        AddBiasRows(attnProj, t, Hidden, attn.OutBias, threads);
        for (int i = 0; i < hidden.Length; i++) hidden[i] += attnProj[i];

        LayerNormRows(hidden, t, Hidden, layer.LayerNormWeight, layer.LayerNormBias, threads);
        var inter = new float[t * Ffn];
        NativeBlas.Sgemm(t, Ffn, Hidden, hidden, Hidden, layer.Ff1Weight, Ffn, inter, Ffn);
        AddBiasRows(inter, t, Ffn, layer.Ff1Bias, threads);
        GeluInPlace(inter, threads);
        var ffOut = new float[t * Hidden];
        NativeBlas.Sgemm(t, Hidden, Ffn, inter, Ffn, layer.Ff2Weight, Hidden, ffOut, Hidden);
        AddBiasRows(ffOut, t, Hidden, layer.Ff2Bias, threads);
        for (int i = 0; i < hidden.Length; i++) hidden[i] += ffOut[i];
        LayerNormRows(hidden, t, Hidden, layer.FinalLayerNormWeight, layer.FinalLayerNormBias, threads);
    }
}

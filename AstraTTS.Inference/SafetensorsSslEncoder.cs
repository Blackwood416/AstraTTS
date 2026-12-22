using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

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
    private const int PosBlocks = PosGroupChannels / 16; // 3
    private const int PosKernel = 128;
    private const int PosPadding = 64;
    private const int AttnQueryBlock = 8;
    private const float AttnScale = 0.125f; // 1 / sqrt(64)
    private const float LayerNormEps = 1e-5f;
    private const float InstanceNormEps = 1e-5f;
    private static readonly int[] ConvKernels = { 10, 3, 3, 3, 3, 2, 2 };
    private static readonly int[] ConvStrides = { 5, 2, 2, 2, 2, 2, 2 };

    [ThreadStatic] private static float[]? _threadScores;
    [ThreadStatic] private static float[]? _threadPosInput;
    [ThreadStatic] private static float[]? _threadPosOut;

    private sealed class ConvLayer
    {
        public required float[][] PackedWT; // [kernel] packed [inChannels, outChannels] for SgemmPackedB
        public required float[] Raw0;       // for conv0 (inChannels == 1): [outChannels * kernel]
        public required int InChannels;
        public required int OutChannels;
        public required int Kernel;
        public required int Stride;
    }

    private sealed class EncoderLayer
    {
        public required float[] QkvWeight, QkvBias;     // packed [768, 2304], [2304]
        public required float[] OutWeight, OutBias;     // packed [768, 768], [768]
        public required float[] LayerNormWeight, LayerNormBias;
        public required float[] Ff1Weight, Ff1Bias;     // packed [768, 3072], [3072]
        public required float[] Ff2Weight, Ff2Bias;     // packed [3072, 768], [768]
        public required float[] FinalLayerNormWeight, FinalLayerNormBias;
    }

    private readonly ConvLayer[] _convs;
    private readonly float[] _conv0NormWeight;
    private readonly float[] _conv0NormBias;
    private readonly float[] _fpNormWeight, _fpNormBias;
    private readonly float[] _fpProjWeight, _fpProjBias; // packed [512, 768]
    private readonly float[][][] _posPacked;             // [group][ob][tap * 48 * 16 + cl * 16 + lane]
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
            if (i == 0)
            {
                _convs[i] = new ConvLayer
                {
                    PackedWT = Array.Empty<float[]>(),
                    Raw0 = raw,
                    InChannels = inChannels,
                    OutChannels = FeatureDim,
                    Kernel = kernel,
                    Stride = ConvStrides[i],
                };
            }
            else
            {
                var packedWT = new float[kernel][];
                for (int k = 0; k < kernel; k++)
                {
                    // Y^T[T, Out] = X^T[T, In] * W^T[In, Out], W^T[c, o] = raw[(o * In + c) * K + k]
                    var wt = new float[inChannels * FeatureDim];
                    for (int o = 0; o < FeatureDim; o++)
                        for (int c = 0; c < inChannels; c++)
                            wt[c * FeatureDim + o] = raw[(o * inChannels + c) * kernel + k];
                    packedWT[k] = NativeBlas.PackWeightB(wt, inChannels, FeatureDim);
                }
                _convs[i] = new ConvLayer
                {
                    PackedWT = packedWT,
                    Raw0 = Array.Empty<float>(),
                    InChannels = inChannels,
                    OutChannels = FeatureDim,
                    Kernel = kernel,
                    Stride = ConvStrides[i],
                };
            }
        }
        _conv0NormWeight = Get(tensors, "feature_extractor.conv0.norm.weight", FeatureDim);
        _conv0NormBias = Get(tensors, "feature_extractor.conv0.norm.bias", FeatureDim);

        _fpNormWeight = Get(tensors, "feature_projection.layer_norm.weight", FeatureDim);
        _fpNormBias = Get(tensors, "feature_projection.layer_norm.bias", FeatureDim);
        _fpProjWeight = NativeBlas.PackWeightB(Get(tensors, "feature_projection.projection.weight", FeatureDim, Hidden), FeatureDim, Hidden);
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
        _posPacked = new float[PosGroups][][];
        for (int g = 0; g < PosGroups; g++)
        {
            _posPacked[g] = new float[PosBlocks][];
            for (int ob = 0; ob < PosBlocks; ob++)
            {
                var w = new float[PosKernel * PosGroupChannels * 16];
                for (int k = 0; k < PosKernel; k++)
                {
                    float scale = (float)(orig0[k] / norms[k]);
                    int kBase = k * PosGroupChannels * 16;
                    for (int lane = 0; lane < 16; lane++)
                    {
                        int o = g * PosGroupChannels + ob * 16 + lane;
                        for (int cl = 0; cl < PosGroupChannels; cl++)
                            w[kBase + cl * 16 + lane] = orig1[(o * PosGroupChannels + cl) * PosKernel + k] * scale;
                    }
                }
                _posPacked[g][ob] = w;
            }
        }

        _encoderNormWeight = Get(tensors, "encoder.layer_norm.weight", Hidden);
        _encoderNormBias = Get(tensors, "encoder.layer_norm.bias", Hidden);
        _layers = new EncoderLayer[Layers];
        for (int n = 0; n < Layers; n++)
        {
            string p = $"encoder.layers.{n}.";
            var qPacked = NativeBlas.PackWeightB(Get(tensors, p + "attention.q_proj.weight", Hidden, Hidden), Hidden, Hidden);
            var kPacked = NativeBlas.PackWeightB(Get(tensors, p + "attention.k_proj.weight", Hidden, Hidden), Hidden, Hidden);
            var vPacked = NativeBlas.PackWeightB(Get(tensors, p + "attention.v_proj.weight", Hidden, Hidden), Hidden, Hidden);
            var qkvPacked = new float[qPacked.Length + kPacked.Length + vPacked.Length];
            Buffer.BlockCopy(qPacked, 0, qkvPacked, 0, qPacked.Length * sizeof(float));
            Buffer.BlockCopy(kPacked, 0, qkvPacked, qPacked.Length * sizeof(float), kPacked.Length * sizeof(float));
            Buffer.BlockCopy(vPacked, 0, qkvPacked, (qPacked.Length + kPacked.Length) * sizeof(float), vPacked.Length * sizeof(float));

            var qb = Get(tensors, p + "attention.q_proj.bias", Hidden);
            var kb = Get(tensors, p + "attention.k_proj.bias", Hidden);
            var vb = Get(tensors, p + "attention.v_proj.bias", Hidden);
            var qkvBias = new float[3 * Hidden];
            Array.Copy(qb, 0, qkvBias, 0, Hidden);
            Array.Copy(kb, 0, qkvBias, Hidden, Hidden);
            Array.Copy(vb, 0, qkvBias, 2 * Hidden, Hidden);

            _layers[n] = new EncoderLayer
            {
                QkvWeight = qkvPacked,
                QkvBias = qkvBias,
                OutWeight = NativeBlas.PackWeightB(Get(tensors, p + "attention.out_proj.weight", Hidden, Hidden), Hidden, Hidden),
                OutBias = Get(tensors, p + "attention.out_proj.bias", Hidden),
                LayerNormWeight = Get(tensors, p + "layer_norm.weight", Hidden),
                LayerNormBias = Get(tensors, p + "layer_norm.bias", Hidden),
                Ff1Weight = NativeBlas.PackWeightB(Get(tensors, p + "feed_forward.intermediate.weight", Hidden, Ffn), Hidden, Ffn),
                Ff1Bias = Get(tensors, p + "feed_forward.intermediate.bias", Ffn),
                Ff2Weight = NativeBlas.PackWeightB(Get(tensors, p + "feed_forward.output.weight", Ffn, Hidden), Ffn, Hidden),
                Ff2Bias = Get(tensors, p + "feed_forward.output.bias", Hidden),
                FinalLayerNormWeight = Get(tensors, p + "final_layer_norm.weight", Hidden),
                FinalLayerNormBias = Get(tensors, p + "final_layer_norm.bias", Hidden),
            };
        }
    }

    public unsafe float[] Extract(float[] audio16k)
    {
        if (audio16k == null) throw new ArgumentNullException(nameof(audio16k));
        if (audio16k.Length < ConvKernels[0])
            throw new ArgumentException($"audio must have at least {ConvKernels[0]} samples", nameof(audio16k));
        int threads = Math.Max(1, NativeBlas.Threads);
        int st = Math.Min(threads, 16);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        // 1. Feature extractor directly in time-major [T, 512] layout (avoids channel->time transpose
        //    before feature projection and keeps SgemmPackedB weights prepacked).
        int frames = (audio16k.Length - ConvKernels[0]) / ConvStrides[0] + 1;
        var featureA = ArrayPool<float>.Shared.Rent(frames * FeatureDim);
        var featureB = ArrayPool<float>.Shared.Rent(frames * FeatureDim);
        var tapBuf = ArrayPool<float>.Shared.Rent(((frames - ConvKernels[1]) / ConvStrides[1] + 1) * FeatureDim);
        try
        {
            Conv0InstanceNormGelu(audio16k, frames, _convs[0].Raw0, _conv0NormWeight, _conv0NormBias, featureA, po);
            float[] cur = featureA;
            float[] next = featureB;
            for (int i = 1; i < _convs.Length; i++)
            {
                var conv = _convs[i];
                int outFrames = (frames - conv.Kernel) / conv.Stride + 1;
                ConvStridedPackedTM(cur, frames, conv, tapBuf, next, outFrames, st);
                GeluInPlace(next, outFrames * FeatureDim, po);
                frames = outFrames;
                (cur, next) = (next, cur);
            }
            int t = frames;

            // 2. feature projection LayerNorm + Linear(512 -> 768) in [T, C].
            LayerNormRows(cur, t, FeatureDim, _fpNormWeight, _fpNormBias, po);
            var hidden = ArrayPool<float>.Shared.Rent(t * Hidden);
            var posOut = ArrayPool<float>.Shared.Rent(t * Hidden);
            var qkv = ArrayPool<float>.Shared.Rent(t * 3 * Hidden);
            var attnOut = ArrayPool<float>.Shared.Rent(t * Hidden);
            var proj = ArrayPool<float>.Shared.Rent(t * Hidden);
            var inter = ArrayPool<float>.Shared.Rent(t * Ffn);
            try
            {
                NativeBlas.SgemmPackedB(t, Hidden, FeatureDim, cur, FeatureDim, _fpProjWeight, hidden, Hidden, maxThreads: st);
                AddBiasRows(hidden, t, Hidden, _fpProjBias, po);

                // 3. Positional grouped convolution (16 groups direct AVX2) + GELU, then residual add.
                PositionalConvDirectAvx(hidden, t, posOut, po);
                AddArrays(hidden, posOut, t * Hidden);

                // 4. Encoder layer norm + 12 Transformer layers.
                LayerNormRows(hidden, t, Hidden, _encoderNormWeight, _encoderNormBias, po);
                for (int n = 0; n < Layers; n++)
                    ForwardLayer(hidden, t, _layers[n], st, po, qkv, attnOut, proj, inter);

                // 5. Transpose back to channel-major [768, T].
                var result = new float[Hidden * t];
                fixed (float* hp = hidden, rp = result)
                {
                    for (int i = 0; i < t; i++)
                    {
                        float* src = hp + i * Hidden;
                        for (int c = 0; c < Hidden; c++) rp[c * t + i] = src[c];
                    }
                }
                return result;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(hidden);
                ArrayPool<float>.Shared.Return(posOut);
                ArrayPool<float>.Shared.Return(qkv);
                ArrayPool<float>.Shared.Return(attnOut);
                ArrayPool<float>.Shared.Return(proj);
                ArrayPool<float>.Shared.Return(inter);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(featureA);
            ArrayPool<float>.Shared.Return(featureB);
            ArrayPool<float>.Shared.Return(tapBuf);
        }
    }

    private static unsafe void Conv0InstanceNormGelu(float[] audio, int outFrames, float[] rawW,
        float[] normW, float[] normB, float[] outputTM, ParallelOptions po)
    {
        // Process 16 output channels per task so writes to [outFrames, 512] cover full 64B cache lines
        // with zero false sharing, reading audio16k once per group instead of 10 Sgemm passes.
        const int block = 16;
        int blocks = FeatureDim / block;
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, blocks, po, b =>
        {
            int c0 = b * block;
            var tmp = new float[block * outFrames];
            fixed (float* ap = audio, wp = rawW, nwp = normW, nbp = normB, tp = tmp, op = outputTM)
            {
                for (int lane = 0; lane < block; lane++)
                {
                    int c = c0 + lane;
                    float* w = wp + c * 10;
                    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
                    float w5 = w[5], w6 = w[6], w7 = w[7], w8 = w[8], w9 = w[9];
                    float* dst = tp + lane * outFrames;
                    double sum = 0;
                    for (int t = 0; t < outFrames; t++)
                    {
                        float* x = ap + t * 5;
                        float v = x[0] * w0 + x[1] * w1 + x[2] * w2 + x[3] * w3 + x[4] * w4
                                + x[5] * w5 + x[6] * w6 + x[7] * w7 + x[8] * w8 + x[9] * w9;
                        dst[t] = v;
                        sum += v;
                    }
                    double mean = sum / outFrames;
                    double variance;
                    if (avx)
                    {
                        var meanD = Vector256.Create(mean);
                        var varV = Vector256<double>.Zero;
                        int t = 0;
                        for (; t + 8 <= outFrames; t += 8)
                        {
                            var v8 = Avx.LoadVector256(dst + t);
                            var d0 = Avx.Subtract(Avx.ConvertToVector256Double(v8.GetLower()), meanD);
                            var d1 = Avx.Subtract(Avx.ConvertToVector256Double(v8.GetUpper()), meanD);
                            varV = Fma.MultiplyAdd(d0, d0, varV);
                            varV = Fma.MultiplyAdd(d1, d1, varV);
                        }
                        variance = Vector256.Sum(varV);
                        for (; t < outFrames; t++) { double d = dst[t] - mean; variance += d * d; }
                        float invStd = 1f / MathF.Sqrt((float)(variance / outFrames) + InstanceNormEps);
                        float meanF = (float)mean;
                        var meanFV = Vector256.Create(meanF);
                        var scaleV = Vector256.Create(invStd * nwp[c]);
                        var biasV = Vector256.Create(nbp[c]);
                        t = 0;
                        for (; t + 8 <= outFrames; t += 8)
                        {
                            var norm = Fma.MultiplyAdd(Avx.Subtract(Avx.LoadVector256(dst + t), meanFV), scaleV, biasV);
                            Avx.Store(dst + t, MathOps.Gelu256(norm));
                        }
                        for (; t < outFrames; t++)
                            dst[t] = MathOps.Gelu((dst[t] - meanF) * invStd * nwp[c] + nbp[c]);
                    }
                    else
                    {
                        variance = 0;
                        for (int t = 0; t < outFrames; t++) { double d = dst[t] - mean; variance += d * d; }
                        float invStd = 1f / MathF.Sqrt((float)(variance / outFrames) + InstanceNormEps);
                        float meanF = (float)mean;
                        float nw = nwp[c], nb = nbp[c];
                        for (int t = 0; t < outFrames; t++)
                            dst[t] = MathOps.Gelu((dst[t] - meanF) * invStd * nw + nb);
                    }
                }
                for (int t = 0; t < outFrames; t++)
                {
                    float* dst = op + (long)t * FeatureDim + c0;
                    for (int lane = 0; lane < block; lane++)
                        dst[lane] = tp[lane * outFrames + t];
                }
            }
        });
    }

    private static unsafe void ConvStridedPackedTM(float[] inputTM, int frames, ConvLayer conv,
        float[] tapBuf, float[] outputTM, int outFrames, int st)
    {
        int inC = conv.InChannels;
        int outC = conv.OutChannels;
        int stride = conv.Stride;
        int rowBytes = inC * sizeof(float);
        for (int tap = 0; tap < conv.Kernel; tap++)
        {
            fixed (float* ip = inputTM, tp = tapBuf)
            {
                for (int t = 0; t < outFrames; t++)
                    Buffer.MemoryCopy(ip + (long)(t * stride + tap) * inC, tp + (long)t * inC, rowBytes, rowBytes);
            }
            NativeBlas.SgemmPackedB(outFrames, outC, inC, tapBuf, inC, conv.PackedWT[tap],
                                    outputTM, outC, accumulate: tap > 0, maxThreads: st);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void PositionalConvDirectAvx(float[] hidden, int t, float[] posOut, ParallelOptions po)
    {
        int paddedFrames = t + 2 * PosPadding;
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, PosGroups, po, g =>
        {
            int gOff = g * PosGroupChannels;
            int xgLen = paddedFrames * PosGroupChannels;
            var xg = _threadPosInput;
            if (xg == null || xg.Length < xgLen)
            {
                xg = new float[xgLen];
                _threadPosInput = xg;
            }
            int ogLen = t * PosGroupChannels;
            var og = _threadPosOut;
            if (og == null || og.Length < ogLen)
            {
                og = new float[ogLen];
                _threadPosOut = og;
            }
            Array.Clear(xg, 0, PosPadding * PosGroupChannels);
            Array.Clear(xg, (PosPadding + t) * PosGroupChannels, PosPadding * PosGroupChannels);
            fixed (float* hp = hidden, xgp = xg, ogp = og, pop = posOut, bp = _posBias)
            {
                int rowBytes = PosGroupChannels * sizeof(float);
                for (int i = 0; i < t; i++)
                    Buffer.MemoryCopy(hp + (long)i * Hidden + gOff, xgp + (long)(PosPadding + i) * PosGroupChannels, rowBytes, rowBytes);

                var groupWeights = _posPacked[g];
                if (avx)
                {
                    for (int ob = 0; ob < PosBlocks; ob++)
                    {
                        int colOff = ob * 16;
                        float* wp = null;
                        var b0 = Avx.LoadVector256(bp + gOff + colOff);
                        var b1 = Avx.LoadVector256(bp + gOff + colOff + 8);
                        fixed (float* wBlock = groupWeights[ob])
                        {
                            wp = wBlock;
                            for (int tap = 0; tap < PosKernel; tap++)
                            {
                                bool first = tap == 0;
                                bool last = tap == PosKernel - 1;
                                float* wTap = wp + (long)tap * PosGroupChannels * 16;
                                int i = 0;
                                for (; i + 6 <= t; i += 6)
                                {
                                    Vector256<float> c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
                                    if (first)
                                    {
                                        c00 = c10 = c20 = c30 = c40 = c50 = b0;
                                        c01 = c11 = c21 = c31 = c41 = c51 = b1;
                                    }
                                    else
                                    {
                                        float* op = ogp + (long)i * PosGroupChannels + colOff;
                                        c00 = Avx.LoadVector256(op + 0 * PosGroupChannels);
                                        c01 = Avx.LoadVector256(op + 0 * PosGroupChannels + 8);
                                        c10 = Avx.LoadVector256(op + 1 * PosGroupChannels);
                                        c11 = Avx.LoadVector256(op + 1 * PosGroupChannels + 8);
                                        c20 = Avx.LoadVector256(op + 2 * PosGroupChannels);
                                        c21 = Avx.LoadVector256(op + 2 * PosGroupChannels + 8);
                                        c30 = Avx.LoadVector256(op + 3 * PosGroupChannels);
                                        c31 = Avx.LoadVector256(op + 3 * PosGroupChannels + 8);
                                        c40 = Avx.LoadVector256(op + 4 * PosGroupChannels);
                                        c41 = Avx.LoadVector256(op + 4 * PosGroupChannels + 8);
                                        c50 = Avx.LoadVector256(op + 5 * PosGroupChannels);
                                        c51 = Avx.LoadVector256(op + 5 * PosGroupChannels + 8);
                                    }
                                    float* xBase = xgp + (long)(i + tap) * PosGroupChannels;
                                    float* wPtr = wTap;
                                    for (int cl = 0; cl < PosGroupChannels; cl++)
                                    {
                                        var wv0 = Avx.LoadVector256(wPtr);
                                        var wv1 = Avx.LoadVector256(wPtr + 8);
                                        var a0 = Avx.BroadcastScalarToVector256(xBase + 0 * PosGroupChannels + cl);
                                        var a1 = Avx.BroadcastScalarToVector256(xBase + 1 * PosGroupChannels + cl);
                                        c00 = Fma.MultiplyAdd(a0, wv0, c00);
                                        c01 = Fma.MultiplyAdd(a0, wv1, c01);
                                        c10 = Fma.MultiplyAdd(a1, wv0, c10);
                                        c11 = Fma.MultiplyAdd(a1, wv1, c11);
                                        a0 = Avx.BroadcastScalarToVector256(xBase + 2 * PosGroupChannels + cl);
                                        a1 = Avx.BroadcastScalarToVector256(xBase + 3 * PosGroupChannels + cl);
                                        c20 = Fma.MultiplyAdd(a0, wv0, c20);
                                        c21 = Fma.MultiplyAdd(a0, wv1, c21);
                                        c30 = Fma.MultiplyAdd(a1, wv0, c30);
                                        c31 = Fma.MultiplyAdd(a1, wv1, c31);
                                        a0 = Avx.BroadcastScalarToVector256(xBase + 4 * PosGroupChannels + cl);
                                        a1 = Avx.BroadcastScalarToVector256(xBase + 5 * PosGroupChannels + cl);
                                        c40 = Fma.MultiplyAdd(a0, wv0, c40);
                                        c41 = Fma.MultiplyAdd(a0, wv1, c41);
                                        c50 = Fma.MultiplyAdd(a1, wv0, c50);
                                        c51 = Fma.MultiplyAdd(a1, wv1, c51);
                                        wPtr += 16;
                                    }
                                    if (last)
                                    {
                                        float* dst = pop + (long)i * Hidden + gOff + colOff;
                                        Avx.Store(dst + 0 * Hidden, MathOps.Gelu256(c00));
                                        Avx.Store(dst + 0 * Hidden + 8, MathOps.Gelu256(c01));
                                        Avx.Store(dst + 1 * Hidden, MathOps.Gelu256(c10));
                                        Avx.Store(dst + 1 * Hidden + 8, MathOps.Gelu256(c11));
                                        Avx.Store(dst + 2 * Hidden, MathOps.Gelu256(c20));
                                        Avx.Store(dst + 2 * Hidden + 8, MathOps.Gelu256(c21));
                                        Avx.Store(dst + 3 * Hidden, MathOps.Gelu256(c30));
                                        Avx.Store(dst + 3 * Hidden + 8, MathOps.Gelu256(c31));
                                        Avx.Store(dst + 4 * Hidden, MathOps.Gelu256(c40));
                                        Avx.Store(dst + 4 * Hidden + 8, MathOps.Gelu256(c41));
                                        Avx.Store(dst + 5 * Hidden, MathOps.Gelu256(c50));
                                        Avx.Store(dst + 5 * Hidden + 8, MathOps.Gelu256(c51));
                                    }
                                    else
                                    {
                                        float* op = ogp + (long)i * PosGroupChannels + colOff;
                                        Avx.Store(op + 0 * PosGroupChannels, c00);
                                        Avx.Store(op + 0 * PosGroupChannels + 8, c01);
                                        Avx.Store(op + 1 * PosGroupChannels, c10);
                                        Avx.Store(op + 1 * PosGroupChannels + 8, c11);
                                        Avx.Store(op + 2 * PosGroupChannels, c20);
                                        Avx.Store(op + 2 * PosGroupChannels + 8, c21);
                                        Avx.Store(op + 3 * PosGroupChannels, c30);
                                        Avx.Store(op + 3 * PosGroupChannels + 8, c31);
                                        Avx.Store(op + 4 * PosGroupChannels, c40);
                                        Avx.Store(op + 4 * PosGroupChannels + 8, c41);
                                        Avx.Store(op + 5 * PosGroupChannels, c50);
                                        Avx.Store(op + 5 * PosGroupChannels + 8, c51);
                                    }
                                }
                                for (; i < t; i++)
                                {
                                    float* op = ogp + (long)i * PosGroupChannels + colOff;
                                    var c0 = first ? b0 : Avx.LoadVector256(op);
                                    var c1 = first ? b1 : Avx.LoadVector256(op + 8);
                                    float* xBase = xgp + (long)(i + tap) * PosGroupChannels;
                                    float* wPtr = wTap;
                                    for (int cl = 0; cl < PosGroupChannels; cl++)
                                    {
                                        var av = Avx.BroadcastScalarToVector256(xBase + cl);
                                        c0 = Fma.MultiplyAdd(av, Avx.LoadVector256(wPtr), c0);
                                        c1 = Fma.MultiplyAdd(av, Avx.LoadVector256(wPtr + 8), c1);
                                        wPtr += 16;
                                    }
                                    if (last)
                                    {
                                        float* dst = pop + (long)i * Hidden + gOff + colOff;
                                        Avx.Store(dst, MathOps.Gelu256(c0));
                                        Avx.Store(dst + 8, MathOps.Gelu256(c1));
                                    }
                                    else
                                    {
                                        Avx.Store(op, c0);
                                        Avx.Store(op + 8, c1);
                                    }
                                }
                            }
                        }
                    }
                }
                else
                {
                    for (int ob = 0; ob < PosBlocks; ob++)
                    {
                        int colOff = ob * 16;
                        fixed (float* wp = groupWeights[ob])
                        {
                            for (int i = 0; i < t; i++)
                            {
                                for (int lane = 0; lane < 16; lane++)
                                {
                                    float acc = bp[gOff + colOff + lane];
                                    for (int tap = 0; tap < PosKernel; tap++)
                                    {
                                        int xOff = (i + tap) * PosGroupChannels;
                                        int wOff = tap * PosGroupChannels * 16 + lane;
                                        for (int cl = 0; cl < PosGroupChannels; cl++)
                                            acc += xgp[xOff + cl] * wp[wOff + cl * 16];
                                    }
                                    pop[(long)i * Hidden + gOff + colOff + lane] = MathOps.Gelu(acc);
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    private static void ForwardLayer(float[] hidden, int t, EncoderLayer layer, int st, ParallelOptions po,
        float[] qkv, float[] attnOut, float[] proj, float[] inter)
    {
        const int qkvStride = 3 * Hidden;
        NativeBlas.SgemmPackedB(t, qkvStride, Hidden, hidden, Hidden, layer.QkvWeight, qkv, qkvStride, maxThreads: st);
        AddBiasRows(qkv, t, qkvStride, layer.QkvBias, po);

        AttentionAvx2(qkv, attnOut, t, po);

        NativeBlas.SgemmPackedB(t, Hidden, Hidden, attnOut, Hidden, layer.OutWeight, proj, Hidden, maxThreads: st);
        AddBiasResidualLayerNorm(hidden, proj, t, Hidden, layer.OutBias, layer.LayerNormWeight, layer.LayerNormBias, po);

        NativeBlas.SgemmPackedB(t, Ffn, Hidden, hidden, Hidden, layer.Ff1Weight, inter, Ffn, maxThreads: st);
        AddBiasGelu(inter, t, Ffn, layer.Ff1Bias, po);

        NativeBlas.SgemmPackedB(t, Hidden, Ffn, inter, Ffn, layer.Ff2Weight, proj, Hidden, maxThreads: st);
        AddBiasResidualLayerNorm(hidden, proj, t, Hidden, layer.Ff2Bias, layer.FinalLayerNormWeight, layer.FinalLayerNormBias, po);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AttentionAvx2(float[] qkv, float[] attnOut, int t, ParallelOptions po)
    {
        const int stride = 3 * Hidden;
        int qBlocks = (t + AttnQueryBlock - 1) / AttnQueryBlock;
        int totalTasks = Heads * qBlocks;
        bool useAvx = MathOps.HasAvx2Fma;

        void RunTask(int task)
        {
            int head = task / qBlocks;
            int qb = task % qBlocks;
            int i0 = qb * AttnQueryBlock;
            int rows = Math.Min(AttnQueryBlock, t - i0);
            int col = head * HeadDim;
            int scNeed = AttnQueryBlock * t;
            var scores = _threadScores;
            if (scores == null || scores.Length < scNeed)
            {
                scores = new float[scNeed];
                _threadScores = scores;
            }
            fixed (float* qkvp = qkv, op = attnOut, sc = scores)
            {
                if (useAvx && rows == AttnQueryBlock)
                {
                    float* q0 = qkvp + (long)(i0 + 0) * stride + col;
                    float* q1 = qkvp + (long)(i0 + 1) * stride + col;
                    float* q2 = qkvp + (long)(i0 + 2) * stride + col;
                    float* q3 = qkvp + (long)(i0 + 3) * stride + col;
                    float* q4 = qkvp + (long)(i0 + 4) * stride + col;
                    float* q5 = qkvp + (long)(i0 + 5) * stride + col;
                    float* q6 = qkvp + (long)(i0 + 6) * stride + col;
                    float* q7 = qkvp + (long)(i0 + 7) * stride + col;
                    for (int j = 0; j < t; j++)
                    {
                        float* krow = qkvp + (long)j * stride + Hidden + col;
                        var k0 = Avx.LoadVector256(krow);
                        var a0 = Avx.Multiply(Avx.LoadVector256(q0), k0);
                        var a1 = Avx.Multiply(Avx.LoadVector256(q1), k0);
                        var a2 = Avx.Multiply(Avx.LoadVector256(q2), k0);
                        var a3 = Avx.Multiply(Avx.LoadVector256(q3), k0);
                        var a4 = Avx.Multiply(Avx.LoadVector256(q4), k0);
                        var a5 = Avx.Multiply(Avx.LoadVector256(q5), k0);
                        var a6 = Avx.Multiply(Avx.LoadVector256(q6), k0);
                        var a7 = Avx.Multiply(Avx.LoadVector256(q7), k0);
                        for (int d = 8; d < HeadDim; d += 8)
                        {
                            var kd = Avx.LoadVector256(krow + d);
                            a0 = Fma.MultiplyAdd(Avx.LoadVector256(q0 + d), kd, a0);
                            a1 = Fma.MultiplyAdd(Avx.LoadVector256(q1 + d), kd, a1);
                            a2 = Fma.MultiplyAdd(Avx.LoadVector256(q2 + d), kd, a2);
                            a3 = Fma.MultiplyAdd(Avx.LoadVector256(q3 + d), kd, a3);
                            a4 = Fma.MultiplyAdd(Avx.LoadVector256(q4 + d), kd, a4);
                            a5 = Fma.MultiplyAdd(Avx.LoadVector256(q5 + d), kd, a5);
                            a6 = Fma.MultiplyAdd(Avx.LoadVector256(q6 + d), kd, a6);
                            a7 = Fma.MultiplyAdd(Avx.LoadVector256(q7 + d), kd, a7);
                        }
                        sc[0 * t + j] = HorizontalSum(a0) * AttnScale;
                        sc[1 * t + j] = HorizontalSum(a1) * AttnScale;
                        sc[2 * t + j] = HorizontalSum(a2) * AttnScale;
                        sc[3 * t + j] = HorizontalSum(a3) * AttnScale;
                        sc[4 * t + j] = HorizontalSum(a4) * AttnScale;
                        sc[5 * t + j] = HorizontalSum(a5) * AttnScale;
                        sc[6 * t + j] = HorizontalSum(a6) * AttnScale;
                        sc[7 * t + j] = HorizontalSum(a7) * AttnScale;
                    }
                    for (int r = 0; r < AttnQueryBlock; r++)
                        SoftmaxRowAvx2(sc + r * t, t);

                    float* o0 = op + (long)(i0 + 0) * Hidden + col;
                    float* o1 = op + (long)(i0 + 1) * Hidden + col;
                    float* o2 = op + (long)(i0 + 2) * Hidden + col;
                    float* o3 = op + (long)(i0 + 3) * Hidden + col;
                    float* o4 = op + (long)(i0 + 4) * Hidden + col;
                    float* o5 = op + (long)(i0 + 5) * Hidden + col;
                    float* o6 = op + (long)(i0 + 6) * Hidden + col;
                    float* o7 = op + (long)(i0 + 7) * Hidden + col;
                    for (int dc = 0; dc < HeadDim; dc += 8)
                    {
                        var a0 = Vector256<float>.Zero;
                        var a1 = Vector256<float>.Zero;
                        var a2 = Vector256<float>.Zero;
                        var a3 = Vector256<float>.Zero;
                        var a4 = Vector256<float>.Zero;
                        var a5 = Vector256<float>.Zero;
                        var a6 = Vector256<float>.Zero;
                        var a7 = Vector256<float>.Zero;
                        float* vp = qkvp + 2 * Hidden + col + dc;
                        for (int j = 0; j < t; j++)
                        {
                            var vv = Avx.LoadVector256(vp + (long)j * stride);
                            a0 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 0 * t + j), vv, a0);
                            a1 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 1 * t + j), vv, a1);
                            a2 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 2 * t + j), vv, a2);
                            a3 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 3 * t + j), vv, a3);
                            a4 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 4 * t + j), vv, a4);
                            a5 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 5 * t + j), vv, a5);
                            a6 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 6 * t + j), vv, a6);
                            a7 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 7 * t + j), vv, a7);
                        }
                        Avx.Store(o0 + dc, a0);
                        Avx.Store(o1 + dc, a1);
                        Avx.Store(o2 + dc, a2);
                        Avx.Store(o3 + dc, a3);
                        Avx.Store(o4 + dc, a4);
                        Avx.Store(o5 + dc, a5);
                        Avx.Store(o6 + dc, a6);
                        Avx.Store(o7 + dc, a7);
                    }
                }
                else if (useAvx)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int qi = i0 + r;
                        float* qr = qkvp + (long)qi * stride + col;
                        float* row = sc + r * t;
                        for (int j = 0; j < t; j++)
                        {
                            float* krow = qkvp + (long)j * stride + Hidden + col;
                            var acc = Vector256<float>.Zero;
                            for (int d = 0; d < HeadDim; d += 8)
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + d), Avx.LoadVector256(krow + d), acc);
                            row[j] = HorizontalSum(acc) * AttnScale;
                        }
                        SoftmaxRowAvx2(row, t);
                        var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
                        var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
                        var a4 = Vector256<float>.Zero; var a5 = Vector256<float>.Zero;
                        var a6 = Vector256<float>.Zero; var a7 = Vector256<float>.Zero;
                        for (int j = 0; j < t; j++)
                        {
                            var pv = Avx.BroadcastScalarToVector256(row + j);
                            float* vr = qkvp + (long)j * stride + 2 * Hidden + col;
                            a0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), a0);
                            a1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), a1);
                            a2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), a2);
                            a3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), a3);
                            a4 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 32), a4);
                            a5 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 40), a5);
                            a6 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 48), a6);
                            a7 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 56), a7);
                        }
                        float* orow = op + (long)qi * Hidden + col;
                        Avx.Store(orow + 0, a0); Avx.Store(orow + 8, a1);
                        Avx.Store(orow + 16, a2); Avx.Store(orow + 24, a3);
                        Avx.Store(orow + 32, a4); Avx.Store(orow + 40, a5);
                        Avx.Store(orow + 48, a6); Avx.Store(orow + 56, a7);
                    }
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int qi = i0 + r;
                        float* qr = qkvp + (long)qi * stride + col;
                        float* row = sc + r * t;
                        float max = float.NegativeInfinity;
                        for (int j = 0; j < t; j++)
                        {
                            float* kr = qkvp + (long)j * stride + Hidden + col;
                            float dot = 0f;
                            for (int d = 0; d < HeadDim; d++) dot += qr[d] * kr[d];
                            float s = dot * AttnScale;
                            row[j] = s;
                            if (s > max) max = s;
                        }
                        double sum = 0;
                        for (int j = 0; j < t; j++)
                        {
                            float e = MathF.Exp(row[j] - max);
                            row[j] = e;
                            sum += e;
                        }
                        float inv = (float)(1.0 / sum);
                        for (int j = 0; j < t; j++) row[j] *= inv;
                        float* orow = op + (long)qi * Hidden + col;
                        for (int d = 0; d < HeadDim; d++)
                        {
                            float acc = 0f;
                            for (int j = 0; j < t; j++)
                                acc += row[j] * qkvp[(long)j * stride + 2 * Hidden + col + d];
                            orow[d] = acc;
                        }
                    }
                }
            }
        }
        Parallel.For(0, totalTasks, po, RunTask);
    }

    private static unsafe void SoftmaxRowAvx2(float* row, int len)
    {
        var vmax = Vector256.Create(float.NegativeInfinity);
        int j = 0;
        for (; j + 8 <= len; j += 8)
            vmax = Avx.Max(vmax, Avx.LoadVector256(row + j));
        float max = HorizontalMax(vmax);
        for (; j < len; j++) if (row[j] > max) max = row[j];

        var maxV = Vector256.Create(max);
        var sumD = Vector256<double>.Zero;
        j = 0;
        for (; j + 8 <= len; j += 8)
        {
            var e = MathOps.Exp256(Avx.Subtract(Avx.LoadVector256(row + j), maxV));
            Avx.Store(row + j, e);
            sumD = Avx.Add(sumD, Avx.ConvertToVector256Double(e.GetLower()));
            sumD = Avx.Add(sumD, Avx.ConvertToVector256Double(e.GetUpper()));
        }
        double sum = Vector256.Sum(sumD);
        for (; j < len; j++)
        {
            float e = MathF.Exp(row[j] - max);
            row[j] = e;
            sum += e;
        }
        float inv = (float)(1.0 / sum);
        var invV = Vector256.Create(inv);
        j = 0;
        for (; j + 8 <= len; j += 8)
            Avx.Store(row + j, Avx.Multiply(Avx.LoadVector256(row + j), invV));
        for (; j < len; j++) row[j] *= inv;
    }

    private static unsafe void LayerNormRows(float[] data, int rows, int cols, float[] weight, float[] bias, ParallelOptions po)
    {
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, rows, po, r =>
        {
            fixed (float* dp = data, wp = weight, bp = bias)
                LayerNormRow(dp + (long)r * cols, cols, wp, bp, avx);
        });
    }

    private static unsafe void AddBiasResidualLayerNorm(float[] hidden, float[] proj, int rows, int cols,
        float[] projBias, float[] normWeight, float[] normBias, ParallelOptions po)
    {
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, rows, po, r =>
        {
            fixed (float* hp = hidden, pp = proj, pbp = projBias, wp = normWeight, bp = normBias)
            {
                float* hRow = hp + (long)r * cols;
                float* pRow = pp + (long)r * cols;
                int c = 0;
                if (avx)
                {
                    for (; c + 8 <= cols; c += 8)
                    {
                        var v = Avx.Add(Avx.LoadVector256(hRow + c), Avx.Add(Avx.LoadVector256(pRow + c), Avx.LoadVector256(pbp + c)));
                        Avx.Store(hRow + c, v);
                    }
                }
                for (; c < cols; c++) hRow[c] += pRow[c] + pbp[c];
                LayerNormRow(hRow, cols, wp, bp, avx);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void LayerNormRow(float* row, int cols, float* wp, float* bp, bool avx)
    {
        double sum, variance;
        if (avx)
        {
            var sumV = Vector256<double>.Zero;
            int c = 0;
            for (; c + 8 <= cols; c += 8)
            {
                var v8 = Avx.LoadVector256(row + c);
                sumV = Avx.Add(sumV, Avx.ConvertToVector256Double(v8.GetLower()));
                sumV = Avx.Add(sumV, Avx.ConvertToVector256Double(v8.GetUpper()));
            }
            sum = Vector256.Sum(sumV);
            for (; c < cols; c++) sum += row[c];
            double mean = sum / cols;
            var meanD = Vector256.Create(mean);
            var varV = Vector256<double>.Zero;
            c = 0;
            for (; c + 8 <= cols; c += 8)
            {
                var v8 = Avx.LoadVector256(row + c);
                var d0 = Avx.Subtract(Avx.ConvertToVector256Double(v8.GetLower()), meanD);
                var d1 = Avx.Subtract(Avx.ConvertToVector256Double(v8.GetUpper()), meanD);
                varV = Fma.MultiplyAdd(d0, d0, varV);
                varV = Fma.MultiplyAdd(d1, d1, varV);
            }
            variance = Vector256.Sum(varV);
            for (; c < cols; c++) { double d = row[c] - mean; variance += d * d; }
            float invStd = 1f / MathF.Sqrt((float)(variance / cols) + LayerNormEps);
            float meanF = (float)mean;
            var meanFV = Vector256.Create(meanF);
            var invV = Vector256.Create(invStd);
            c = 0;
            for (; c + 8 <= cols; c += 8)
            {
                var n = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(row + c), meanFV), invV);
                Avx.Store(row + c, Fma.MultiplyAdd(n, Avx.LoadVector256(wp + c), Avx.LoadVector256(bp + c)));
            }
            for (; c < cols; c++) row[c] = (row[c] - meanF) * invStd * wp[c] + bp[c];
        }
        else
        {
            sum = 0;
            for (int c = 0; c < cols; c++) sum += row[c];
            double mean = sum / cols;
            variance = 0;
            for (int c = 0; c < cols; c++) { double d = row[c] - mean; variance += d * d; }
            float invStd = 1f / MathF.Sqrt((float)(variance / cols) + LayerNormEps);
            float meanF = (float)mean;
            for (int c = 0; c < cols; c++) row[c] = (row[c] - meanF) * invStd * wp[c] + bp[c];
        }
    }

    private static unsafe void AddBiasRows(float[] data, int rows, int cols, float[] bias, ParallelOptions po)
    {
        bool avx = MathOps.HasAvx2Fma && cols >= 8;
        Parallel.For(0, rows, po, r =>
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
        });
    }

    private static unsafe void AddBiasGelu(float[] data, int rows, int cols, float[] bias, ParallelOptions po)
    {
        bool avx = MathOps.HasAvx2Fma && cols >= 8;
        Parallel.For(0, rows, po, r =>
        {
            fixed (float* dp = data, bp = bias)
            {
                float* d = dp + (long)r * cols;
                int c = 0;
                if (avx)
                {
                    for (; c + 8 <= cols; c += 8)
                        Avx.Store(d + c, MathOps.Gelu256(Avx.Add(Avx.LoadVector256(d + c), Avx.LoadVector256(bp + c))));
                }
                for (; c < cols; c++) d[c] = MathOps.Gelu(d[c] + bp[c]);
            }
        });
    }

    private static unsafe void GeluInPlace(float[] data, int length, ParallelOptions po)
    {
        if (MathOps.HasAvx2Fma && length >= 64)
        {
            const int chunk = 256;
            int chunks = (length + chunk - 1) / chunk;
            Parallel.For(0, chunks, po, ch =>
            {
                int start = ch * chunk;
                int end = Math.Min(length, start + chunk);
                fixed (float* dp = data)
                {
                    int i = start;
                    for (; i + 8 <= end; i += 8)
                        Avx.Store(dp + i, MathOps.Gelu256(Avx.LoadVector256(dp + i)));
                    for (; i < end; i++) dp[i] = MathOps.Gelu(dp[i]);
                }
            });
            return;
        }
        Parallel.For(0, length, po, i => data[i] = MathOps.Gelu(data[i]));
    }

    private static unsafe void AddArrays(float[] dst, float[] src, int length)
    {
        fixed (float* dp = dst, sp = src)
        {
            int i = 0;
            if (MathOps.HasAvx2Fma)
            {
                for (; i + 8 <= length; i += 8)
                    Avx.Store(dp + i, Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i)));
            }
            for (; i < length; i++) dp[i] += sp[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalSum(Vector256<float> v)
    {
        var s = v.GetLower() + v.GetUpper();
        var s2 = s.GetLower() + s.GetUpper();
        return s2.ToScalar() + s2.GetElement(1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalMax(Vector256<float> v)
    {
        var s = Avx.Max(v.GetLower(), v.GetUpper());
        var lo = s.GetLower();
        var hi = s.GetUpper();
        return MathF.Max(MathF.Max(lo.ToScalar(), lo.GetElement(1)), MathF.Max(hi.ToScalar(), hi.GetElement(1)));
    }
}

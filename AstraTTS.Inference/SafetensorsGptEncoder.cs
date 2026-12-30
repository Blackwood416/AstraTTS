using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>Output of the GPT text encoder (gpt_encoder.onnx).</summary>
public sealed class GptEncoderOutput
{
    public required float[] TopkValues { get; init; }   // [50]
    public required long[] TopkIndices { get; init; }   // [50]
    public required float[] KCache { get; init; }       // [24, 1, rows, 512], rows = max(1024, T+P)
    public required float[] VCache { get; init; }       // [24, 1, rows, 512], rows = max(1024, T+P)
    public required long[] XLen { get; init; }          // [1]
    public required long[] YLen { get; init; }          // [1]
    public float[]? Logits { get; init; }               // [1025] optional full raw logits
}

/// <summary>GPT text encoder for the V2ProPlus / V5 autoregressive model.</summary>
public interface IGptEncoder
{
    string ComputeBackend { get; }

    /// <summary>
    /// Runs the text encoder.
    /// </summary>
    /// <param name="phonemeIds">Text phoneme ids [T], values in [0, 732).</param>
    /// <param name="prompts">Reference audio prompt tokens [P], values in [0, 1025).</param>
    /// <param name="bertFeature">Channel-major BERT features [1024, T] (d * T + t).</param>
    GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature);

    /// <summary>
    /// Runs the text encoder, optionally writing K/V caches into caller-owned buffers of length
    /// <c>24 * max(1024, T + P) * 512</c>. Padding rows <c>[T + P, rows)</c> are zeroed when writing
    /// into caller-provided buffers.
    /// </summary>
    GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
        float[]? kCacheDest, float[]? vCacheDest)
        => Encode(phonemeIds, prompts, bertFeature);

    GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
        float[]? kCacheDest, float[]? vCacheDest,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return (kCacheDest != null && vCacheDest != null)
            ? Encode(phonemeIds, prompts, bertFeature, kCacheDest, vCacheDest)
            : Encode(phonemeIds, prompts, bertFeature);
    }
}

/// <summary>
/// Native CPU implementation of gpt_encoder.onnx: 24-layer GPT encoder (hidden 512, 16 heads x 32,
/// FFN 2048 with ReLU), sinusoidal text/audio position embeddings, bidirectional text attention +
/// causal audio attention over text, per-layer K/V cache output and top-50 next-token prediction.
/// </summary>
public sealed class SafetensorsGptEncoder : IGptEncoder
{
    private const int Hidden = 512;
    private const int Layers = 24;
    private const int Heads = 16;
    private const int HeadDim = 32;
    private const int Ffn = 2048;
    private const int TextVocab = 732;
    private const int AudioVocab = 1025;
    private const int PredictVocab = 1025;
    private const int MaxPositions = 4000;
    private const int MaxCache = 2000;
    private const int MinCacheRows = 1024;
    private const int TopK = 50;
    private const int AttnQueryBlock = 8;
    private const float LayerNormEps = 1e-5f;
    // gpt_encoder.onnx scales Q and K by sqrt(1 / sqrt(32)).
    private const float QkScale = 0.42044821f;
    private const float QkScaleSq = QkScale * QkScale;

    [ThreadStatic] private static float[]? _threadScores;

    private sealed class Layer
    {
        public required float[] InProjWeight, InProjBias;     // packed [512, 1536], [1536]
        public required float[] OutProjWeight, OutProjBias;   // packed [512, 512], [512]
        public required float[] Linear1Weight, Linear1Bias;   // packed [512, 2048], [2048]
        public required float[] Linear2Weight, Linear2Bias;   // packed [2048, 512], [512]
        public required float[] Norm1Weight, Norm1Bias;       // [512]
        public required float[] Norm2Weight, Norm2Bias;       // [512]
    }

    private readonly float[] _positionTable;      // [4000, 512]
    private readonly float _textAlpha;
    private readonly float _audioAlpha;
    private readonly float[] _textEmbedding;      // [732, 512]
    private readonly float[] _audioEmbedding;     // [1025, 512]
    private readonly float[] _bertProjWeight;     // packed [1024, 512]
    private readonly float[] _bertProjBias;       // [512]
    private readonly float[] _predictWeightT;     // transposed [1025, 512] for contiguous AVX2 dot product
    private readonly Layer[] _layers;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsGptEncoder Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadGptEncoder(weightsPath);
        return new SafetensorsGptEncoder(tensors);
    }

    private static float[] Get(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var tensor))
            throw new InvalidDataException($"Missing gpt_encoder tensor: {name}");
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

    internal SafetensorsGptEncoder(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 296)
            throw new InvalidDataException($"Expected 296 gpt_encoder tensors, found {tensors.Count}");

        _positionTable = Get(tensors, "position_table", MaxPositions, Hidden);
        _textAlpha = Get(tensors, "text_alpha", 1)[0];
        _audioAlpha = Get(tensors, "audio_alpha", 1)[0];
        _textEmbedding = Get(tensors, "text_embedding", TextVocab, Hidden);
        _audioEmbedding = Get(tensors, "audio_embedding", AudioVocab, Hidden);
        _bertProjWeight = NativeBlas.PackWeightB(Take(tensors, "bert_proj.weight", 1024, Hidden), 1024, Hidden);
        _bertProjBias = Get(tensors, "bert_proj.bias", Hidden);

        var predRaw = Take(tensors, "predict.weight", Hidden, PredictVocab);
        _predictWeightT = new float[PredictVocab * Hidden];
        for (int c = 0; c < Hidden; c++)
            for (int j = 0; j < PredictVocab; j++)
                _predictWeightT[j * Hidden + c] = predRaw[c * PredictVocab + j];

        _layers = new Layer[Layers];
        for (int n = 0; n < Layers; n++)
        {
            string p = $"layers.{n}.";
            _layers[n] = new Layer
            {
                InProjWeight = NativeBlas.PackWeightB(Take(tensors, p + "in_proj.weight", Hidden, 3 * Hidden), Hidden, 3 * Hidden),
                InProjBias = Get(tensors, p + "in_proj.bias", 3 * Hidden),
                OutProjWeight = NativeBlas.PackWeightB(Take(tensors, p + "out_proj.weight", Hidden, Hidden), Hidden, Hidden),
                OutProjBias = Get(tensors, p + "out_proj.bias", Hidden),
                Linear1Weight = NativeBlas.PackWeightB(Take(tensors, p + "linear1.weight", Hidden, Ffn), Hidden, Ffn),
                Linear1Bias = Get(tensors, p + "linear1.bias", Ffn),
                Linear2Weight = NativeBlas.PackWeightB(Take(tensors, p + "linear2.weight", Ffn, Hidden), Ffn, Hidden),
                Linear2Bias = Get(tensors, p + "linear2.bias", Hidden),
                Norm1Weight = Get(tensors, p + "norm1.weight", Hidden),
                Norm1Bias = Get(tensors, p + "norm1.bias", Hidden),
                Norm2Weight = Get(tensors, p + "norm2.weight", Hidden),
                Norm2Bias = Get(tensors, p + "norm2.bias", Hidden),
            };
        }
    }

    public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
        => Encode(phonemeIds, prompts, bertFeature, null, null);

    public unsafe GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
        float[]? kCacheDest, float[]? vCacheDest)
    {
        if (phonemeIds == null) throw new ArgumentNullException(nameof(phonemeIds));
        if (prompts == null) throw new ArgumentNullException(nameof(prompts));
        if (bertFeature == null) throw new ArgumentNullException(nameof(bertFeature));
        int t = phonemeIds.Length;
        int p = prompts.Length;
        if (t < 1) throw new ArgumentException("phonemeIds must not be empty", nameof(phonemeIds));
        if (p < 1) throw new ArgumentException("prompts must not be empty", nameof(prompts));
        if (bertFeature.Length != 1024 * t)
            throw new ArgumentException($"bertFeature must have 1024 * {t} values, got {bertFeature.Length}", nameof(bertFeature));
        int l = checked(t + p);
        if (l > MaxCache)
            throw new ArgumentException($"text + prompt length {l} exceeds cache length {MaxCache}");
        int rows = Math.Max(MinCacheRows, l);
        int expectedCacheLen = checked(Layers * rows * Hidden);
        if (kCacheDest != null && kCacheDest.Length != expectedCacheLen)
            throw new ArgumentException($"kCacheDest must have {expectedCacheLen} floats, got {kCacheDest.Length}", nameof(kCacheDest));
        if (vCacheDest != null && vCacheDest.Length != expectedCacheLen)
            throw new ArgumentException($"vCacheDest must have {expectedCacheLen} floats, got {vCacheDest.Length}", nameof(vCacheDest));
        int threads = Math.Max(1, NativeBlas.Threads);
        int st = Math.Min(threads, 16);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        // 1. Embeddings: text = word_emb + bert_proj(bert^T) + alpha_text * pos_table[t];
        //    audio = audio_word_emb + alpha_audio * pos_table[p] (positions restart at 0).
        var hidden = new float[l * Hidden];
        var bertT = ArrayPool<float>.Shared.Rent(t * 1024);
        var bertOut = ArrayPool<float>.Shared.Rent(t * Hidden);
        var qkv = ArrayPool<float>.Shared.Rent(l * 3 * Hidden);
        var attnOut = ArrayPool<float>.Shared.Rent(l * Hidden);
        var proj = ArrayPool<float>.Shared.Rent(l * Hidden);
        var inter = ArrayPool<float>.Shared.Rent(l * Ffn);
        bool clearKPadding = kCacheDest != null;
        bool clearVPadding = vCacheDest != null;
        var kCache = kCacheDest ?? new float[expectedCacheLen];
        var vCache = vCacheDest ?? new float[expectedCacheLen];
        var logits = new float[PredictVocab];
        try
        {
            for (int d = 0; d < 1024; d++)
            {
                int src = d * t;
                for (int i = 0; i < t; i++)
                    bertT[i * 1024 + d] = bertFeature[src + i];
            }
            NativeBlas.SgemmPackedB(t, Hidden, 1024, bertT, 1024, _bertProjWeight, bertOut, Hidden, maxThreads: st);
            AddBiasRows(bertOut, t, Hidden, _bertProjBias, po);

            fixed (float* hp = hidden, tep = _textEmbedding, aep = _audioEmbedding, bop = bertOut, ptp = _positionTable)
            {
                var taV = Vector256.Create(_textAlpha);
                var aaV = Vector256.Create(_audioAlpha);
                bool avx = MathOps.HasAvx2Fma;
                for (int i = 0; i < t; i++)
                {
                    long id = phonemeIds[i];
                    if (id < 0 || id >= TextVocab)
                        throw new ArgumentOutOfRangeException(nameof(phonemeIds), $"phoneme id {id} out of range [0, {TextVocab})");
                    float* dst = hp + i * Hidden;
                    float* wRow = tep + (int)id * Hidden;
                    float* bRow = bop + i * Hidden;
                    float* pRow = ptp + i * Hidden;
                    int c = 0;
                    if (avx)
                    {
                        for (; c + 8 <= Hidden; c += 8)
                        {
                            var v = Fma.MultiplyAdd(taV, Avx.LoadVector256(pRow + c),
                                    Avx.Add(Avx.LoadVector256(wRow + c), Avx.LoadVector256(bRow + c)));
                            Avx.Store(dst + c, v);
                        }
                    }
                    for (; c < Hidden; c++) dst[c] = wRow[c] + bRow[c] + _textAlpha * pRow[c];
                }
                for (int i = 0; i < p; i++)
                {
                    long id = prompts[i];
                    if (id < 0 || id >= AudioVocab)
                        throw new ArgumentOutOfRangeException(nameof(prompts), $"prompt token {id} out of range [0, {AudioVocab})");
                    float* dst = hp + (t + i) * Hidden;
                    float* wRow = aep + (int)id * Hidden;
                    float* pRow = ptp + i * Hidden;
                    int c = 0;
                    if (avx)
                    {
                        for (; c + 8 <= Hidden; c += 8)
                            Avx.Store(dst + c, Fma.MultiplyAdd(aaV, Avx.LoadVector256(pRow + c), Avx.LoadVector256(wRow + c)));
                    }
                    for (; c < Hidden; c++) dst[c] = wRow[c] + _audioAlpha * pRow[c];
                }
            }

            // 2. 24 layers. K/V caches store the raw unscaled per-layer K/V projections [L, 512].
            for (int n = 0; n < Layers; n++)
                ForwardLayer(hidden, t, l, rows, n, _layers[n], kCache, vCache, clearKPadding, clearVPadding, st, po, qkv, attnOut, proj, inter);

            // 3. Predict top-50 next tokens from the last position (Gather axis=1 index=-1).
            int lastBase = (l - 1) * Hidden;
            bool useAvx = MathOps.HasAvx2Fma;
            Parallel.For(0, PredictVocab, po, j =>
            {
                fixed (float* hp = hidden, wp = _predictWeightT)
                {
                    float* hRow = hp + lastBase;
                    float* wRow = wp + j * Hidden;
                    float sum;
                    if (useAvx)
                    {
                        var acc0 = Vector256<float>.Zero;
                        var acc1 = Vector256<float>.Zero;
                        var acc2 = Vector256<float>.Zero;
                        var acc3 = Vector256<float>.Zero;
                        int c = 0;
                        for (; c + 32 <= Hidden; c += 32)
                        {
                            acc0 = Fma.MultiplyAdd(Avx.LoadVector256(hRow + c), Avx.LoadVector256(wRow + c), acc0);
                            acc1 = Fma.MultiplyAdd(Avx.LoadVector256(hRow + c + 8), Avx.LoadVector256(wRow + c + 8), acc1);
                            acc2 = Fma.MultiplyAdd(Avx.LoadVector256(hRow + c + 16), Avx.LoadVector256(wRow + c + 16), acc2);
                            acc3 = Fma.MultiplyAdd(Avx.LoadVector256(hRow + c + 24), Avx.LoadVector256(wRow + c + 24), acc3);
                        }
                        sum = HorizontalSum((acc0 + acc1) + (acc2 + acc3));
                        for (; c < Hidden; c++) sum += hRow[c] * wRow[c];
                    }
                    else
                    {
                        sum = 0f;
                        for (int c = 0; c < Hidden; c++) sum += hRow[c] * wRow[c];
                    }
                    logits[j] = sum;
                }
            });
        }
        finally
        {
            ArrayPool<float>.Shared.Return(bertT);
            ArrayPool<float>.Shared.Return(bertOut);
            ArrayPool<float>.Shared.Return(qkv);
            ArrayPool<float>.Shared.Return(attnOut);
            ArrayPool<float>.Shared.Return(proj);
            ArrayPool<float>.Shared.Return(inter);
        }

        var topkValues = new float[TopK];
        var topkIndices = new long[TopK];
        var used = new bool[PredictVocab];
        for (int k = 0; k < TopK; k++)
        {
            float best = float.NegativeInfinity;
            int bestIdx = 0;
            for (int j = 0; j < PredictVocab; j++)
            {
                if (used[j]) continue;
                float v = logits[j];
                if (v > best)
                {
                    best = v;
                    bestIdx = j;
                }
            }
            used[bestIdx] = true;
            topkValues[k] = best;
            topkIndices[k] = bestIdx;
        }

        return new GptEncoderOutput
        {
            TopkValues = topkValues,
            TopkIndices = topkIndices,
            KCache = kCache,
            VCache = vCache,
            XLen = new[] { (long)t },
            YLen = new[] { (long)p },
            Logits = logits,
        };
    }

    private static void ForwardLayer(float[] hidden, int t, int l, int rows, int layerIndex, Layer layer,
        float[] kCache, float[] vCache, bool clearKPadding, bool clearVPadding, int st, ParallelOptions po,
        float[] qkv, float[] attnOut, float[] proj, float[] inter)
    {
        const int qkvStride = 3 * Hidden;
        NativeBlas.SgemmPackedB(l, qkvStride, Hidden, hidden, Hidden, layer.InProjWeight, qkv, qkvStride, maxThreads: st);
        AddBiasRows(qkv, l, qkvStride, layer.InProjBias, po);

        // Cache raw K and V (unscaled, biased), padded to `rows` rows.
        int cacheOffset = layerIndex * rows * Hidden;
        for (int i = 0; i < l; i++)
        {
            int src = i * qkvStride;
            Array.Copy(qkv, src + Hidden, kCache, cacheOffset + i * Hidden, Hidden);
            Array.Copy(qkv, src + 2 * Hidden, vCache, cacheOffset + i * Hidden, Hidden);
        }
        int padElems = (rows - l) * Hidden;
        if (padElems > 0)
        {
            int padOffset = cacheOffset + l * Hidden;
            if (clearKPadding) Array.Clear(kCache, padOffset, padElems);
            if (clearVPadding) Array.Clear(vCache, padOffset, padElems);
        }

        AttentionAvx2(qkv, attnOut, t, l, po);

        NativeBlas.SgemmPackedB(l, Hidden, Hidden, attnOut, Hidden, layer.OutProjWeight, proj, Hidden, maxThreads: st);
        AddBiasResidualLayerNorm(hidden, proj, l, Hidden, layer.OutProjBias, layer.Norm1Weight, layer.Norm1Bias, po);

        NativeBlas.SgemmPackedB(l, Ffn, Hidden, hidden, Hidden, layer.Linear1Weight, inter, Ffn, maxThreads: st);
        AddBiasRelu(inter, l, Ffn, layer.Linear1Bias, po);

        NativeBlas.SgemmPackedB(l, Hidden, Ffn, inter, Ffn, layer.Linear2Weight, proj, Hidden, maxThreads: st);
        AddBiasResidualLayerNorm(hidden, proj, l, Hidden, layer.Linear2Bias, layer.Norm2Weight, layer.Norm2Bias, po);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AttentionAvx2(float[] qkv, float[] attnOut, int t, int l, ParallelOptions po)
    {
        const int stride = 3 * Hidden;
        int qBlocks = (l + AttnQueryBlock - 1) / AttnQueryBlock;
        int totalTasks = Heads * qBlocks;
        bool useAvx = MathOps.HasAvx2Fma;

        void RunTask(int task)
        {
            int head = task / qBlocks;
            int qb = task % qBlocks;
            int i0 = qb * AttnQueryBlock;
            int rows = Math.Min(AttnQueryBlock, l - i0);
            int col = head * HeadDim;
            int scNeed = AttnQueryBlock * l;
            var scores = _threadScores;
            if (scores == null || scores.Length < scNeed)
            {
                scores = new float[scNeed];
                _threadScores = scores;
            }
            // Mask: text queries attend only to text keys [0, t); audio queries attend to [0, qi + 1).
            int maxKeyLimit = 0;
            for (int r = 0; r < rows; r++)
            {
                int qi = i0 + r;
                int lim = qi < t ? t : qi + 1;
                if (lim > maxKeyLimit) maxKeyLimit = lim;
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
                    for (int j = 0; j < maxKeyLimit; j++)
                    {
                        float* krow = qkvp + (long)j * stride + Hidden + col;
                        var k0 = Avx.LoadVector256(krow);
                        var k1 = Avx.LoadVector256(krow + 8);
                        var k2 = Avx.LoadVector256(krow + 16);
                        var k3 = Avx.LoadVector256(krow + 24);
                        var a0 = Fma.MultiplyAdd(Avx.LoadVector256(q0 + 24), k3, Fma.MultiplyAdd(Avx.LoadVector256(q0 + 16), k2, Fma.MultiplyAdd(Avx.LoadVector256(q0 + 8), k1, Avx.Multiply(Avx.LoadVector256(q0), k0))));
                        var a1 = Fma.MultiplyAdd(Avx.LoadVector256(q1 + 24), k3, Fma.MultiplyAdd(Avx.LoadVector256(q1 + 16), k2, Fma.MultiplyAdd(Avx.LoadVector256(q1 + 8), k1, Avx.Multiply(Avx.LoadVector256(q1), k0))));
                        var a2 = Fma.MultiplyAdd(Avx.LoadVector256(q2 + 24), k3, Fma.MultiplyAdd(Avx.LoadVector256(q2 + 16), k2, Fma.MultiplyAdd(Avx.LoadVector256(q2 + 8), k1, Avx.Multiply(Avx.LoadVector256(q2), k0))));
                        var a3 = Fma.MultiplyAdd(Avx.LoadVector256(q3 + 24), k3, Fma.MultiplyAdd(Avx.LoadVector256(q3 + 16), k2, Fma.MultiplyAdd(Avx.LoadVector256(q3 + 8), k1, Avx.Multiply(Avx.LoadVector256(q3), k0))));
                        var a4 = Fma.MultiplyAdd(Avx.LoadVector256(q4 + 24), k3, Fma.MultiplyAdd(Avx.LoadVector256(q4 + 16), k2, Fma.MultiplyAdd(Avx.LoadVector256(q4 + 8), k1, Avx.Multiply(Avx.LoadVector256(q4), k0))));
                        var a5 = Fma.MultiplyAdd(Avx.LoadVector256(q5 + 24), k3, Fma.MultiplyAdd(Avx.LoadVector256(q5 + 16), k2, Fma.MultiplyAdd(Avx.LoadVector256(q5 + 8), k1, Avx.Multiply(Avx.LoadVector256(q5), k0))));
                        var a6 = Fma.MultiplyAdd(Avx.LoadVector256(q6 + 24), k3, Fma.MultiplyAdd(Avx.LoadVector256(q6 + 16), k2, Fma.MultiplyAdd(Avx.LoadVector256(q6 + 8), k1, Avx.Multiply(Avx.LoadVector256(q6), k0))));
                        var a7 = Fma.MultiplyAdd(Avx.LoadVector256(q7 + 24), k3, Fma.MultiplyAdd(Avx.LoadVector256(q7 + 16), k2, Fma.MultiplyAdd(Avx.LoadVector256(q7 + 8), k1, Avx.Multiply(Avx.LoadVector256(q7), k0))));
                        sc[0 * l + j] = HorizontalSum(a0) * QkScaleSq;
                        sc[1 * l + j] = HorizontalSum(a1) * QkScaleSq;
                        sc[2 * l + j] = HorizontalSum(a2) * QkScaleSq;
                        sc[3 * l + j] = HorizontalSum(a3) * QkScaleSq;
                        sc[4 * l + j] = HorizontalSum(a4) * QkScaleSq;
                        sc[5 * l + j] = HorizontalSum(a5) * QkScaleSq;
                        sc[6 * l + j] = HorizontalSum(a6) * QkScaleSq;
                        sc[7 * l + j] = HorizontalSum(a7) * QkScaleSq;
                    }
                    for (int r = 0; r < AttnQueryBlock; r++)
                    {
                        int qi = i0 + r;
                        int keyLimit = qi < t ? t : qi + 1;
                        float* row = sc + r * l;
                        SoftmaxRowAvx2(row, keyLimit);
                        for (int kj = keyLimit; kj < maxKeyLimit; kj++) row[kj] = 0f;
                    }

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
                        for (int j = 0; j < maxKeyLimit; j++)
                        {
                            var vv = Avx.LoadVector256(vp + (long)j * stride);
                            a0 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 0 * l + j), vv, a0);
                            a1 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 1 * l + j), vv, a1);
                            a2 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 2 * l + j), vv, a2);
                            a3 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 3 * l + j), vv, a3);
                            a4 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 4 * l + j), vv, a4);
                            a5 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 5 * l + j), vv, a5);
                            a6 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 6 * l + j), vv, a6);
                            a7 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(sc + 7 * l + j), vv, a7);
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
                        int keyLimit = qi < t ? t : qi + 1;
                        float* qr = qkvp + (long)qi * stride + col;
                        float* row = sc + r * l;
                        for (int j = 0; j < keyLimit; j++)
                        {
                            float* kr = qkvp + (long)j * stride + Hidden + col;
                            var acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 24), Avx.LoadVector256(kr + 24),
                                      Fma.MultiplyAdd(Avx.LoadVector256(qr + 16), Avx.LoadVector256(kr + 16),
                                      Fma.MultiplyAdd(Avx.LoadVector256(qr + 8), Avx.LoadVector256(kr + 8),
                                      Avx.Multiply(Avx.LoadVector256(qr), Avx.LoadVector256(kr)))));
                            row[j] = HorizontalSum(acc) * QkScaleSq;
                        }
                        SoftmaxRowAvx2(row, keyLimit);
                        var a0 = Vector256<float>.Zero;
                        var a1 = Vector256<float>.Zero;
                        var a2 = Vector256<float>.Zero;
                        var a3 = Vector256<float>.Zero;
                        for (int j = 0; j < keyLimit; j++)
                        {
                            var pv = Avx.BroadcastScalarToVector256(row + j);
                            float* vr = qkvp + (long)j * stride + 2 * Hidden + col;
                            a0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), a0);
                            a1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), a1);
                            a2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), a2);
                            a3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), a3);
                        }
                        float* orow = op + (long)qi * Hidden + col;
                        Avx.Store(orow + 0, a0);
                        Avx.Store(orow + 8, a1);
                        Avx.Store(orow + 16, a2);
                        Avx.Store(orow + 24, a3);
                    }
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int qi = i0 + r;
                        int keyLimit = qi < t ? t : qi + 1;
                        float* qr = qkvp + (long)qi * stride + col;
                        float* row = sc + r * l;
                        float max = float.NegativeInfinity;
                        for (int j = 0; j < keyLimit; j++)
                        {
                            float* kr = qkvp + (long)j * stride + Hidden + col;
                            float dot = 0f;
                            for (int d = 0; d < HeadDim; d++) dot += qr[d] * kr[d];
                            float s = dot * QkScaleSq;
                            row[j] = s;
                            if (s > max) max = s;
                        }
                        double sum = 0;
                        for (int j = 0; j < keyLimit; j++)
                        {
                            float e = MathF.Exp(row[j] - max);
                            row[j] = e;
                            sum += e;
                        }
                        float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                        for (int j = 0; j < keyLimit; j++) row[j] *= inv;
                        float* orow = op + (long)qi * Hidden + col;
                        for (int d = 0; d < HeadDim; d++)
                        {
                            float acc = 0f;
                            for (int j = 0; j < keyLimit; j++)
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
        if (float.IsNegativeInfinity(max))
        {
            for (int k = 0; k < len; k++) row[k] = 0f;
            return;
        }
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
        float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
        var invV = Vector256.Create(inv);
        j = 0;
        for (; j + 8 <= len; j += 8)
            Avx.Store(row + j, Avx.Multiply(Avx.LoadVector256(row + j), invV));
        for (; j < len; j++) row[j] *= inv;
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

    private static unsafe void AddBiasRelu(float[] data, int rows, int cols, float[] bias, ParallelOptions po)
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
                    var zero = Vector256<float>.Zero;
                    for (; c + 8 <= cols; c += 8)
                        Avx.Store(d + c, Avx.Max(Avx.Add(Avx.LoadVector256(d + c), Avx.LoadVector256(bp + c)), zero));
                }
                for (; c < cols; c++)
                {
                    float v = d[c] + bp[c];
                    d[c] = v < 0f ? 0f : v;
                }
            }
        });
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

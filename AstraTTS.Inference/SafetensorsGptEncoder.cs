namespace AstraTTS.Inference;

/// <summary>Output of the GPT text encoder (gpt_encoder.onnx).</summary>
public sealed class GptEncoderOutput
{
    public required float[] TopkValues { get; init; }   // [50]
    public required long[] TopkIndices { get; init; }   // [50]
    public required float[] KCache { get; init; }       // [24, 1, 2000, 512]
    public required float[] VCache { get; init; }       // [24, 1, 2000, 512]
    public required long[] XLen { get; init; }          // [1]
    public required long[] YLen { get; init; }          // [1]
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
    private const int TopK = 50;
    private const float LayerNormEps = 1e-5f;
    // gpt_encoder.onnx scales Q and K by sqrt(1 / sqrt(32)).
    private const float QkScale = 0.42044821f;

    private sealed class Layer
    {
        public required float[] InProjWeight, InProjBias;     // [512, 1536], [1536]
        public required float[] OutProjWeight, OutProjBias;   // [512, 512], [512]
        public required float[] Linear1Weight, Linear1Bias;   // [512, 2048], [2048]
        public required float[] Linear2Weight, Linear2Bias;   // [2048, 512], [512]
        public required float[] Norm1Weight, Norm1Bias;       // [512]
        public required float[] Norm2Weight, Norm2Bias;       // [512]
    }

    private readonly float[] _positionTable;      // [4000, 512]
    private readonly float _textAlpha;
    private readonly float _audioAlpha;
    private readonly float[] _textEmbedding;      // [732, 512]
    private readonly float[] _audioEmbedding;     // [1025, 512]
    private readonly float[] _bertProjWeight;     // [1024, 512]
    private readonly float[] _bertProjBias;       // [512]
    private readonly float[] _predictWeight;      // [512, 1025]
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

    private SafetensorsGptEncoder(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 296)
            throw new InvalidDataException($"Expected 296 gpt_encoder tensors, found {tensors.Count}");

        _positionTable = Get(tensors, "position_table", MaxPositions, Hidden);
        _textAlpha = Get(tensors, "text_alpha", 1)[0];
        _audioAlpha = Get(tensors, "audio_alpha", 1)[0];
        _textEmbedding = Get(tensors, "text_embedding", TextVocab, Hidden);
        _audioEmbedding = Get(tensors, "audio_embedding", AudioVocab, Hidden);
        _bertProjWeight = Get(tensors, "bert_proj.weight", 1024, Hidden);
        _bertProjBias = Get(tensors, "bert_proj.bias", Hidden);
        _predictWeight = Get(tensors, "predict.weight", Hidden, PredictVocab);

        _layers = new Layer[Layers];
        for (int n = 0; n < Layers; n++)
        {
            string p = $"layers.{n}.";
            _layers[n] = new Layer
            {
                InProjWeight = Get(tensors, p + "in_proj.weight", Hidden, 3 * Hidden),
                InProjBias = Get(tensors, p + "in_proj.bias", 3 * Hidden),
                OutProjWeight = Get(tensors, p + "out_proj.weight", Hidden, Hidden),
                OutProjBias = Get(tensors, p + "out_proj.bias", Hidden),
                Linear1Weight = Get(tensors, p + "linear1.weight", Hidden, Ffn),
                Linear1Bias = Get(tensors, p + "linear1.bias", Ffn),
                Linear2Weight = Get(tensors, p + "linear2.weight", Ffn, Hidden),
                Linear2Bias = Get(tensors, p + "linear2.bias", Hidden),
                Norm1Weight = Get(tensors, p + "norm1.weight", Hidden),
                Norm1Bias = Get(tensors, p + "norm1.bias", Hidden),
                Norm2Weight = Get(tensors, p + "norm2.weight", Hidden),
                Norm2Bias = Get(tensors, p + "norm2.bias", Hidden),
            };
        }
    }

    public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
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
        int threads = Math.Max(1, NativeBlas.Threads);

        // 1. Embeddings: text = word_emb + bert_proj(bert^T) + alpha_text * pos_table[t];
        //    audio = audio_word_emb + alpha_audio * pos_table[p] (positions restart at 0).
        var hidden = new float[l * Hidden];

        var bertT = new float[t * 1024];
        for (int d = 0; d < 1024; d++)
        {
            int src = d * t;
            for (int i = 0; i < t; i++)
                bertT[i * 1024 + d] = bertFeature[src + i];
        }
        var bertOut = new float[t * Hidden];
        NativeBlas.Sgemm(t, Hidden, 1024, bertT, 1024, _bertProjWeight, Hidden, bertOut, Hidden);
        AddBiasRows(bertOut, t, Hidden, _bertProjBias, threads);

        for (int i = 0; i < t; i++)
        {
            long id = phonemeIds[i];
            if (id < 0 || id >= TextVocab)
                throw new ArgumentOutOfRangeException(nameof(phonemeIds), $"phoneme id {id} out of range [0, {TextVocab})");
            int dst = i * Hidden;
            int wordBase = (int)id * Hidden;
            int posBase = i * Hidden;
            for (int c = 0; c < Hidden; c++)
                hidden[dst + c] = _textEmbedding[wordBase + c] + bertOut[dst + c] + _textAlpha * _positionTable[posBase + c];
        }
        for (int i = 0; i < p; i++)
        {
            long id = prompts[i];
            if (id < 0 || id >= AudioVocab)
                throw new ArgumentOutOfRangeException(nameof(prompts), $"prompt token {id} out of range [0, {AudioVocab})");
            int dst = (t + i) * Hidden;
            int wordBase = (int)id * Hidden;
            int posBase = i * Hidden;
            for (int c = 0; c < Hidden; c++)
                hidden[dst + c] = _audioEmbedding[wordBase + c] + _audioAlpha * _positionTable[posBase + c];
        }

        // 2. 24 layers. K/V caches store the unscaled per-layer K/V projections [L, 512].
        var kCache = new float[Layers * MaxCache * Hidden];
        var vCache = new float[Layers * MaxCache * Hidden];
        for (int n = 0; n < Layers; n++)
            ForwardLayer(hidden, t, l, n, _layers[n], kCache, vCache, threads);

        // 3. Predict top-50 next tokens from the last position (Gather axis=1 index=-1).
        var logits = new float[PredictVocab];
        int lastBase = (l - 1) * Hidden;
        Parallel.For(0, PredictVocab, new ParallelOptions { MaxDegreeOfParallelism = threads }, j =>
        {
            float sum = 0;
            for (int c = 0; c < Hidden; c++)
                sum += hidden[lastBase + c] * _predictWeight[c * PredictVocab + j];
            logits[j] = sum;
        });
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
        };
    }

    private void ForwardLayer(float[] hidden, int t, int l, int layerIndex, Layer layer,
        float[] kCache, float[] vCache, int threads)
    {
        // in_proj -> [L, 1536] = [Q | K | V]
        var qkv = new float[l * 3 * Hidden];
        NativeBlas.Sgemm(l, 3 * Hidden, Hidden, hidden, Hidden, layer.InProjWeight, 3 * Hidden, qkv, 3 * Hidden);
        AddBiasRows(qkv, l, 3 * Hidden, layer.InProjBias, threads);

        // Cache raw K and V (unscaled), padded to MaxCache rows.
        int cacheOffset = layerIndex * MaxCache * Hidden;
        for (int i = 0; i < l; i++)
        {
            int src = i * 3 * Hidden;
            Array.Copy(qkv, src + Hidden, kCache, cacheOffset + i * Hidden, Hidden);
            Array.Copy(qkv, src + 2 * Hidden, vCache, cacheOffset + i * Hidden, Hidden);
        }

        var attnOut = new float[l * Hidden];
        Parallel.For(0, Heads, new ParallelOptions { MaxDegreeOfParallelism = threads }, head =>
        {
            int col = head * HeadDim;
            var qh = new float[l * HeadDim];
            var kh = new float[l * HeadDim];
            var vh = new float[l * HeadDim];
            for (int i = 0; i < l; i++)
            {
                int qkvBase = i * 3 * Hidden;
                int dst = i * HeadDim;
                for (int d = 0; d < HeadDim; d++)
                {
                    qh[dst + d] = qkv[qkvBase + col + d] * QkScale;
                    kh[dst + d] = qkv[qkvBase + Hidden + col + d] * QkScale;
                    vh[dst + d] = qkv[qkvBase + 2 * Hidden + col + d];
                }
            }
            var khT = new float[HeadDim * l];
            for (int i = 0; i < l; i++)
                for (int d = 0; d < HeadDim; d++)
                    khT[d * l + i] = kh[i * HeadDim + d];

            var scores = new float[l * l];
            NativeBlas.Sgemm(l, l, HeadDim, qh, HeadDim, khT, l, scores, l, maxThreads: 1);

            // Mask: text queries attend only to text keys; audio queries attend to all text keys
            // and causally to audio keys (key <= query). Masked entries become -inf then exp -> 0.
            for (int qi = 0; qi < l; qi++)
            {
                int row = qi * l;
                int keyLimit = qi < t ? t : qi + 1; // allowed keys are [0, keyLimit)
                float max = float.NegativeInfinity;
                for (int kj = 0; kj < keyLimit; kj++)
                    if (scores[row + kj] > max) max = scores[row + kj];
                if (float.IsNegativeInfinity(max))
                {
                    for (int kj = 0; kj < l; kj++) scores[row + kj] = 0f;
                    continue;
                }
                double sum = 0;
                for (int kj = 0; kj < keyLimit; kj++)
                {
                    float e = MathF.Exp(scores[row + kj] - max);
                    scores[row + kj] = e;
                    sum += e;
                }
                float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                for (int kj = 0; kj < keyLimit; kj++) scores[row + kj] *= inv;
                for (int kj = keyLimit; kj < l; kj++) scores[row + kj] = 0f;
            }

            var outH = new float[l * HeadDim];
            NativeBlas.Sgemm(l, HeadDim, l, scores, l, vh, HeadDim, outH, HeadDim, maxThreads: 1);
            for (int i = 0; i < l; i++)
                Array.Copy(outH, i * HeadDim, attnOut, i * Hidden + col, HeadDim);
        });

        // Residual + norm1, then MLP (ReLU) residual around norm1 output, then norm2.
        var proj = new float[l * Hidden];
        NativeBlas.Sgemm(l, Hidden, Hidden, attnOut, Hidden, layer.OutProjWeight, Hidden, proj, Hidden);
        AddBiasRows(proj, l, Hidden, layer.OutProjBias, threads);
        for (int i = 0; i < hidden.Length; i++) hidden[i] += proj[i];
        LayerNormRows(hidden, l, Hidden, layer.Norm1Weight, layer.Norm1Bias, LayerNormEps, threads);

        var inter = new float[l * Ffn];
        NativeBlas.Sgemm(l, Ffn, Hidden, hidden, Hidden, layer.Linear1Weight, Ffn, inter, Ffn);
        AddBiasRows(inter, l, Ffn, layer.Linear1Bias, threads);
        ReluInPlace(inter, threads);
        var ffOut = new float[l * Hidden];
        NativeBlas.Sgemm(l, Hidden, Ffn, inter, Ffn, layer.Linear2Weight, Hidden, ffOut, Hidden);
        AddBiasRows(ffOut, l, Hidden, layer.Linear2Bias, threads);
        for (int i = 0; i < hidden.Length; i++) hidden[i] += ffOut[i];
        LayerNormRows(hidden, l, Hidden, layer.Norm2Weight, layer.Norm2Bias, LayerNormEps, threads);
    }

    private static void LayerNormRows(float[] data, int rows, int cols, float[] weight, float[] bias, float eps, int threads)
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
            float invStd = 1f / MathF.Sqrt((float)(variance / cols) + eps);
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

    private static void ReluInPlace(float[] data, int threads)
    {
        Parallel.For(0, data.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            if (data[i] < 0f) data[i] = 0f;
        });
    }
}

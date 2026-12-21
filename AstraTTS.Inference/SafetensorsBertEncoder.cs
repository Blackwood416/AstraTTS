namespace AstraTTS.Inference;

/// <summary>RoBERTa-large text encoder used by the V2/V5 frontend and the engine's BERT API.</summary>
public interface IBertEncoder
{
    string ComputeBackend { get; }

    /// <summary>
    /// Runs the encoder and returns row-major hidden states [seqLen, 1024] (the flattened
    /// equivalent of ONNX hidden_states [1, seqLen, 1024]).
    /// </summary>
    float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds);

    /// <summary>
    /// Runs the encoder, drops the leading [CLS] and trailing [SEP] tokens, and repeats each
    /// remaining token's hidden vector repeats[i] times (the roberta.onnx phone_features path).
    /// Returns row-major [sum(repeats), 1024].
    /// </summary>
    float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats);
}

/// <summary>
/// Native CPU implementation of the 22-layer RoBERTa-large graph (hidden 1024, 16 heads x 64,
/// FFN 4096, vocab 21128, max positions 512, LayerNorm eps 1e-12, post-norm Transformer).
/// </summary>
public sealed class SafetensorsBertEncoder : IBertEncoder
{
    private const int Hidden = 1024;
    private const int Layers = 22;
    private const int Heads = 16;
    private const int HeadDim = 64;
    private const int Ffn = 4096;
    private const int Vocab = 21128;
    private const int MaxPositions = 512;
    private const int TokenTypes = 2;
    private const float LayerNormEps = 1e-12f;
    private const float AttentionMaskFill = -3.4028235e38f;
    // roberta.onnx scales both Q and K by sqrt(1 / sqrt(64)).
    private const float QkScale = 0.35355338f;

    private sealed class Layer
    {
        public required float[] QWeight, QBias;
        public required float[] KWeight, KBias;
        public required float[] VWeight, VBias;
        public required float[] OutWeight, OutBias;
        public required float[] AttnNormWeight, AttnNormBias;
        public required float[] Ff1Weight, Ff1Bias;
        public required float[] Ff2Weight, Ff2Bias;
        public required float[] OutNormWeight, OutNormBias;
    }

    private readonly float[] _wordEmbeddings;
    private readonly float[] _positionEmbeddings;
    private readonly float[] _tokenTypeEmbeddings;
    private readonly float[] _embeddingNormWeight, _embeddingNormBias;
    private readonly Layer[] _layers;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsBertEncoder Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadBertEncoder(weightsPath);
        return new SafetensorsBertEncoder(tensors);
    }

    private static float[] Get(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var tensor))
            throw new InvalidDataException($"Missing bert tensor: {name}");
        if (tensor.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: expected rank {shape.Length}, got {tensor.Shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (tensor.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: expected shape [{string.Join(",", shape)}], got [{string.Join(",", tensor.Shape)}]");
        return tensor.Data;
    }

    private SafetensorsBertEncoder(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 357)
            throw new InvalidDataException($"Expected 357 bert tensors, found {tensors.Count}");

        _wordEmbeddings = Get(tensors, "embeddings.word_embeddings.weight", Vocab, Hidden);
        _positionEmbeddings = Get(tensors, "embeddings.position_embeddings.weight", MaxPositions, Hidden);
        _tokenTypeEmbeddings = Get(tensors, "embeddings.token_type_embeddings.weight", TokenTypes, Hidden);
        _embeddingNormWeight = Get(tensors, "embeddings.layer_norm.weight", Hidden);
        _embeddingNormBias = Get(tensors, "embeddings.layer_norm.bias", Hidden);

        _layers = new Layer[Layers];
        for (int n = 0; n < Layers; n++)
        {
            string p = $"encoder.layer.{n}.";
            _layers[n] = new Layer
            {
                QWeight = Get(tensors, p + "attention.self.query.weight", Hidden, Hidden),
                QBias = Get(tensors, p + "attention.self.query.bias", Hidden),
                KWeight = Get(tensors, p + "attention.self.key.weight", Hidden, Hidden),
                KBias = Get(tensors, p + "attention.self.key.bias", Hidden),
                VWeight = Get(tensors, p + "attention.self.value.weight", Hidden, Hidden),
                VBias = Get(tensors, p + "attention.self.value.bias", Hidden),
                OutWeight = Get(tensors, p + "attention.output.dense.weight", Hidden, Hidden),
                OutBias = Get(tensors, p + "attention.output.dense.bias", Hidden),
                AttnNormWeight = Get(tensors, p + "attention.output.layer_norm.weight", Hidden),
                AttnNormBias = Get(tensors, p + "attention.output.layer_norm.bias", Hidden),
                Ff1Weight = Get(tensors, p + "intermediate.dense.weight", Hidden, Ffn),
                Ff1Bias = Get(tensors, p + "intermediate.dense.bias", Ffn),
                Ff2Weight = Get(tensors, p + "output.dense.weight", Ffn, Hidden),
                Ff2Bias = Get(tensors, p + "output.dense.bias", Hidden),
                OutNormWeight = Get(tensors, p + "output.layer_norm.weight", Hidden),
                OutNormBias = Get(tensors, p + "output.layer_norm.bias", Hidden),
            };
        }
    }

    public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
    {
        if (inputIds == null) throw new ArgumentNullException(nameof(inputIds));
        if (attentionMask == null) throw new ArgumentNullException(nameof(attentionMask));
        if (tokenTypeIds == null) throw new ArgumentNullException(nameof(tokenTypeIds));
        int t = inputIds.Length;
        if (attentionMask.Length != t || tokenTypeIds.Length != t)
            throw new ArgumentException("inputIds, attentionMask and tokenTypeIds must have equal length");
        if (t == 0) return Array.Empty<float>();
        if (t > MaxPositions)
            throw new ArgumentException($"sequence length {t} exceeds max positions {MaxPositions}");
        int threads = Math.Max(1, NativeBlas.Threads);

        // 1. Embeddings: word + token_type + position, then LayerNorm.
        var hidden = new float[t * Hidden];
        for (int i = 0; i < t; i++)
        {
            long id = inputIds[i];
            if (id < 0 || id >= Vocab)
                throw new ArgumentOutOfRangeException(nameof(inputIds), $"token id {id} out of range [0, {Vocab})");
            long type = tokenTypeIds[i];
            if (type < 0 || type >= TokenTypes)
                throw new ArgumentOutOfRangeException(nameof(tokenTypeIds), $"token type {type} out of range [0, {TokenTypes})");
            int dst = i * Hidden;
            int wordBase = (int)id * Hidden;
            int typeBase = (int)type * Hidden;
            int posBase = i * Hidden;
            for (int c = 0; c < Hidden; c++)
                hidden[dst + c] = _wordEmbeddings[wordBase + c] + _tokenTypeEmbeddings[typeBase + c] + _positionEmbeddings[posBase + c];
        }
        LayerNormRows(hidden, t, Hidden, _embeddingNormWeight, _embeddingNormBias, LayerNormEps, threads);

        // 2. Key padding mask: masked key positions get -FLT_MAX added to every query row.
        var keyBias = new float[t];
        for (int j = 0; j < t; j++)
            keyBias[j] = attentionMask[j] == 0 ? AttentionMaskFill : 0f;

        // 3. 22 post-norm Transformer layers.
        for (int n = 0; n < Layers; n++)
            ForwardLayer(hidden, t, _layers[n], keyBias, threads);
        return hidden;
    }

    public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
    {
        if (inputIds == null) throw new ArgumentNullException(nameof(inputIds));
        if (attentionMask == null) throw new ArgumentNullException(nameof(attentionMask));
        if (repeats == null) throw new ArgumentNullException(nameof(repeats));
        int t = inputIds.Length;
        int expectedRepeats = Math.Max(0, t - 2);
        if (repeats.Length != expectedRepeats)
            throw new ArgumentException($"repeats length {repeats.Length} does not match sequence length {t} (expected {expectedRepeats})", nameof(repeats));
        if (expectedRepeats == 0) return Array.Empty<float>();

        var tokenTypeIds = new long[t];
        var hidden = Encode(inputIds, attentionMask, tokenTypeIds);

        long total = 0;
        for (int i = 0; i < repeats.Length; i++)
        {
            if (repeats[i] < 0) throw new ArgumentOutOfRangeException(nameof(repeats), "repeats must be non-negative");
            total = checked(total + repeats[i]);
        }
        if (total > int.MaxValue / Hidden)
            throw new ArgumentOutOfRangeException(nameof(repeats), "total repeated rows too large");

        var result = new float[checked((int)total * Hidden)];
        int dstRow = 0;
        for (int i = 0; i < repeats.Length; i++)
        {
            int count = checked((int)repeats[i]);
            if (count == 0) continue;
            int src = (i + 1) * Hidden;
            for (int r = 0; r < count; r++)
                Array.Copy(hidden, src, result, (dstRow + r) * Hidden, Hidden);
            dstRow += count;
        }
        return result;
    }

    private void ForwardLayer(float[] hidden, int t, Layer layer, float[] keyBias, int threads)
    {
        var q = new float[t * Hidden];
        var k = new float[t * Hidden];
        var v = new float[t * Hidden];
        NativeBlas.Sgemm(t, Hidden, Hidden, hidden, Hidden, layer.QWeight, Hidden, q, Hidden);
        NativeBlas.Sgemm(t, Hidden, Hidden, hidden, Hidden, layer.KWeight, Hidden, k, Hidden);
        NativeBlas.Sgemm(t, Hidden, Hidden, hidden, Hidden, layer.VWeight, Hidden, v, Hidden);
        AddBiasRows(q, t, Hidden, layer.QBias, threads);
        AddBiasRows(k, t, Hidden, layer.KBias, threads);
        AddBiasRows(v, t, Hidden, layer.VBias, threads);

        var attnOut = new float[t * Hidden];
        Parallel.For(0, Heads, new ParallelOptions { MaxDegreeOfParallelism = threads }, head =>
        {
            int col = head * HeadDim;
            var qh = new float[t * HeadDim];
            var kh = new float[t * HeadDim];
            var vh = new float[t * HeadDim];
            for (int i = 0; i < t; i++)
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
            var khT = new float[HeadDim * t];
            for (int i = 0; i < t; i++)
                for (int d = 0; d < HeadDim; d++)
                    khT[d * t + i] = kh[i * HeadDim + d];

            var scores = new float[t * t];
            NativeBlas.Sgemm(t, t, HeadDim, qh, HeadDim, khT, t, scores, t, maxThreads: 1);
            for (int i = 0; i < t; i++)
            {
                int row = i * t;
                for (int j = 0; j < t; j++)
                    if (keyBias[j] != 0f) scores[row + j] += keyBias[j];
                float max = float.NegativeInfinity;
                for (int j = 0; j < t; j++) if (scores[row + j] > max) max = scores[row + j];
                double sum = 0;
                for (int j = 0; j < t; j++)
                {
                    float e = MathF.Exp(scores[row + j] - max);
                    scores[row + j] = e;
                    sum += e;
                }
                float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                for (int j = 0; j < t; j++) scores[row + j] *= inv;
            }
            var outH = new float[t * HeadDim];
            NativeBlas.Sgemm(t, HeadDim, t, scores, t, vh, HeadDim, outH, HeadDim, maxThreads: 1);
            for (int i = 0; i < t; i++)
                Array.Copy(outH, i * HeadDim, attnOut, i * Hidden + col, HeadDim);
        });

        var attnProj = new float[t * Hidden];
        NativeBlas.Sgemm(t, Hidden, Hidden, attnOut, Hidden, layer.OutWeight, Hidden, attnProj, Hidden);
        AddBiasRows(attnProj, t, Hidden, layer.OutBias, threads);
        for (int i = 0; i < hidden.Length; i++) hidden[i] += attnProj[i];
        LayerNormRows(hidden, t, Hidden, layer.AttnNormWeight, layer.AttnNormBias, LayerNormEps, threads);

        var inter = new float[t * Ffn];
        NativeBlas.Sgemm(t, Ffn, Hidden, hidden, Hidden, layer.Ff1Weight, Ffn, inter, Ffn);
        AddBiasRows(inter, t, Ffn, layer.Ff1Bias, threads);
        GeluInPlace(inter, threads);
        var ffOut = new float[t * Hidden];
        NativeBlas.Sgemm(t, Hidden, Ffn, inter, Ffn, layer.Ff2Weight, Hidden, ffOut, Hidden);
        AddBiasRows(ffOut, t, Hidden, layer.Ff2Bias, threads);
        for (int i = 0; i < hidden.Length; i++) hidden[i] += ffOut[i];
        LayerNormRows(hidden, t, Hidden, layer.OutNormWeight, layer.OutNormBias, LayerNormEps, threads);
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
}

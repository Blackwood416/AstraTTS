using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>One sequence input for <see cref="IBertEncoder.EncodeBatch"/>.</summary>
public sealed record BertEncodeInput(long[] InputIds, long[] AttentionMask, long[] TokenTypeIds);

/// <summary>One sequence input for <see cref="IBertEncoder.EncodePhoneFeaturesBatch"/>.</summary>
public sealed record BertPhoneFeaturesInput(long[] InputIds, long[] AttentionMask, long[] Repeats);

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

    /// <summary>
    /// Runs the encoder on multiple variable-length sequences in a ragged batch.
    /// Returns one row-major [seqLen_b, 1024] hidden state array per input.
    /// </summary>
    float[][] EncodeBatch(IReadOnlyList<BertEncodeInput> inputs)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Count == 0) return Array.Empty<float[]>();
        var results = new float[inputs.Count][];
        for (int i = 0; i < inputs.Count; i++)
        {
            var item = inputs[i] ?? throw new ArgumentNullException(nameof(inputs), "batch item is null");
            results[i] = Encode(item.InputIds, item.AttentionMask, item.TokenTypeIds);
        }
        return results;
    }

    /// <summary>
    /// Runs the encoder on multiple variable-length sequences in a ragged batch and applies
    /// per-sequence [CLS]/[SEP] stripping and phone repeats.
    /// Returns one row-major [sum(repeats_b), 1024] array per input.
    /// </summary>
    float[][] EncodePhoneFeaturesBatch(IReadOnlyList<BertPhoneFeaturesInput> inputs)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Count == 0) return Array.Empty<float[]>();
        var results = new float[inputs.Count][];
        for (int i = 0; i < inputs.Count; i++)
        {
            var item = inputs[i] ?? throw new ArgumentNullException(nameof(inputs), "batch item is null");
            results[i] = EncodePhoneFeatures(item.InputIds, item.AttentionMask, item.Repeats);
        }
        return results;
    }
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
    public const int MaxPositions = 512;
    private const int TokenTypes = 2;
    private const int AttnQueryBlock = 8;
    private const float LayerNormEps = 1e-12f;
    private const float AttentionMaskFill = -3.4028235e38f;
    // roberta.onnx scales both Q and K by sqrt(1 / sqrt(64)).
    private const float QkScale = 0.35355338f;
    private const float QkScaleSq = QkScale * QkScale;

    [ThreadStatic] private static float[]? _threadScores;

    private sealed class Layer
    {
        public required float[] QkvWeight, QkvBias;     // packed [1024, 3072], [3072]
        public required float[] OutWeight, OutBias;     // packed [1024, 1024], [1024]
        public required float[] AttnNormWeight, AttnNormBias;
        public required float[] Ff1Weight, Ff1Bias;     // packed [1024, 4096], [4096]
        public required float[] Ff2Weight, Ff2Bias;     // packed [4096, 1024], [1024]
        public required float[] OutNormWeight, OutNormBias;
    }

    private readonly float[] _wordEmbeddings;
    private readonly float[] _positionEmbeddings;
    private readonly float[] _tokenTypeEmbeddings;
    private readonly float[] _embeddingNormWeight, _embeddingNormBias;
    private readonly Layer[] _layers;
    private int _lastEncodeThreads;

    public string ComputeBackend => NativeBlas.BackendName;
    internal int LastEncodeThreads => Volatile.Read(ref _lastEncodeThreads);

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
            var qPacked = NativeBlas.PackWeightB(Get(tensors, p + "attention.self.query.weight", Hidden, Hidden), Hidden, Hidden);
            var kPacked = NativeBlas.PackWeightB(Get(tensors, p + "attention.self.key.weight", Hidden, Hidden), Hidden, Hidden);
            var vPacked = NativeBlas.PackWeightB(Get(tensors, p + "attention.self.value.weight", Hidden, Hidden), Hidden, Hidden);
            var qkvPacked = new float[qPacked.Length + kPacked.Length + vPacked.Length];
            Buffer.BlockCopy(qPacked, 0, qkvPacked, 0, qPacked.Length * sizeof(float));
            Buffer.BlockCopy(kPacked, 0, qkvPacked, qPacked.Length * sizeof(float), kPacked.Length * sizeof(float));
            Buffer.BlockCopy(vPacked, 0, qkvPacked, (qPacked.Length + kPacked.Length) * sizeof(float), vPacked.Length * sizeof(float));

            var qb = Get(tensors, p + "attention.self.query.bias", Hidden);
            var kb = Get(tensors, p + "attention.self.key.bias", Hidden);
            var vb = Get(tensors, p + "attention.self.value.bias", Hidden);
            var qkvBias = new float[3 * Hidden];
            Array.Copy(qb, 0, qkvBias, 0, Hidden);
            Array.Copy(kb, 0, qkvBias, Hidden, Hidden);
            Array.Copy(vb, 0, qkvBias, 2 * Hidden, Hidden);

            _layers[n] = new Layer
            {
                QkvWeight = qkvPacked,
                QkvBias = qkvBias,
                OutWeight = NativeBlas.PackWeightB(Get(tensors, p + "attention.output.dense.weight", Hidden, Hidden), Hidden, Hidden),
                OutBias = Get(tensors, p + "attention.output.dense.bias", Hidden),
                AttnNormWeight = Get(tensors, p + "attention.output.layer_norm.weight", Hidden),
                AttnNormBias = Get(tensors, p + "attention.output.layer_norm.bias", Hidden),
                Ff1Weight = NativeBlas.PackWeightB(Get(tensors, p + "intermediate.dense.weight", Hidden, Ffn), Hidden, Ffn),
                Ff1Bias = Get(tensors, p + "intermediate.dense.bias", Ffn),
                Ff2Weight = NativeBlas.PackWeightB(Get(tensors, p + "output.dense.weight", Ffn, Hidden), Ffn, Hidden),
                Ff2Bias = Get(tensors, p + "output.dense.bias", Hidden),
                OutNormWeight = Get(tensors, p + "output.layer_norm.weight", Hidden),
                OutNormBias = Get(tensors, p + "output.layer_norm.bias", Hidden),
            };
        }
    }

    private SafetensorsBertEncoder(
        float[] wordEmbeddings,
        float[] positionEmbeddings,
        float[] tokenTypeEmbeddings,
        float[] embeddingNormWeight,
        float[] embeddingNormBias,
        Layer[] layers)
    {
        _wordEmbeddings = wordEmbeddings;
        _positionEmbeddings = positionEmbeddings;
        _tokenTypeEmbeddings = tokenTypeEmbeddings;
        _embeddingNormWeight = embeddingNormWeight;
        _embeddingNormBias = embeddingNormBias;
        _layers = layers;
    }

    /// <summary>
    /// Creates a synthetic-weight encoder with a configurable layer count for deterministic
    /// unit testing without requiring the 1.2 GB external bert.safetensors file.
    /// </summary>
    internal static SafetensorsBertEncoder CreateForTesting(int layerCount = 2, int seed = 42)
    {
        if (layerCount < 1 || layerCount > Layers)
            throw new ArgumentOutOfRangeException(nameof(layerCount));
        NativeBlas.Initialize();
        var rng = new Random(seed);
        float[] Rand(int count, float scale = 0.05f)
        {
            var a = new float[count];
            for (int i = 0; i < count; i++) a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return a;
        }
        float[] Ones(int count)
        {
            var a = new float[count];
            Array.Fill(a, 1f);
            return a;
        }

        var wordEmb = Rand(Vocab * Hidden, 0.1f);
        var posEmb = Rand(MaxPositions * Hidden, 0.05f);
        var typeEmb = Rand(TokenTypes * Hidden, 0.05f);
        var embNormW = Ones(Hidden);
        var embNormB = Rand(Hidden, 0.02f);

        var layers = new Layer[layerCount];
        for (int n = 0; n < layerCount; n++)
        {
            var qPacked = NativeBlas.PackWeightB(Rand(Hidden * Hidden, 0.03f), Hidden, Hidden);
            var kPacked = NativeBlas.PackWeightB(Rand(Hidden * Hidden, 0.03f), Hidden, Hidden);
            var vPacked = NativeBlas.PackWeightB(Rand(Hidden * Hidden, 0.03f), Hidden, Hidden);
            var qkvPacked = new float[qPacked.Length + kPacked.Length + vPacked.Length];
            Buffer.BlockCopy(qPacked, 0, qkvPacked, 0, qPacked.Length * sizeof(float));
            Buffer.BlockCopy(kPacked, 0, qkvPacked, qPacked.Length * sizeof(float), kPacked.Length * sizeof(float));
            Buffer.BlockCopy(vPacked, 0, qkvPacked, (qPacked.Length + kPacked.Length) * sizeof(float), vPacked.Length * sizeof(float));

            layers[n] = new Layer
            {
                QkvWeight = qkvPacked,
                QkvBias = Rand(3 * Hidden, 0.02f),
                OutWeight = NativeBlas.PackWeightB(Rand(Hidden * Hidden, 0.03f), Hidden, Hidden),
                OutBias = Rand(Hidden, 0.02f),
                AttnNormWeight = Ones(Hidden),
                AttnNormBias = Rand(Hidden, 0.02f),
                Ff1Weight = NativeBlas.PackWeightB(Rand(Hidden * Ffn, 0.02f), Hidden, Ffn),
                Ff1Bias = Rand(Ffn, 0.02f),
                Ff2Weight = NativeBlas.PackWeightB(Rand(Ffn * Hidden, 0.02f), Ffn, Hidden),
                Ff2Bias = Rand(Hidden, 0.02f),
                OutNormWeight = Ones(Hidden),
                OutNormBias = Rand(Hidden, 0.02f),
            };
        }

        return new SafetensorsBertEncoder(wordEmb, posEmb, typeEmb, embNormW, embNormB, layers);
    }

    internal static void ValidateEncodeInput(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
    {
        if (inputIds == null) throw new ArgumentNullException(nameof(inputIds));
        if (attentionMask == null) throw new ArgumentNullException(nameof(attentionMask));
        if (tokenTypeIds == null) throw new ArgumentNullException(nameof(tokenTypeIds));
        int t = inputIds.Length;
        if (attentionMask.Length != t || tokenTypeIds.Length != t)
            throw new ArgumentException("inputIds, attentionMask and tokenTypeIds must have equal length");
        if (t > MaxPositions)
            throw new ArgumentException($"sequence length {t} exceeds max positions {MaxPositions}");
        for (int i = 0; i < t; i++)
        {
            long id = inputIds[i];
            if (id < 0 || id >= Vocab)
                throw new ArgumentOutOfRangeException(nameof(inputIds), $"token id {id} out of range [0, {Vocab})");
            long type = tokenTypeIds[i];
            if (type < 0 || type >= TokenTypes)
                throw new ArgumentOutOfRangeException(nameof(tokenTypeIds), $"token type {type} out of range [0, {TokenTypes})");
        }
    }

    internal static long ValidatePhoneFeaturesInput(long[] inputIds, long[] attentionMask, long[] repeats)
    {
        if (inputIds == null) throw new ArgumentNullException(nameof(inputIds));
        if (attentionMask == null) throw new ArgumentNullException(nameof(attentionMask));
        if (repeats == null) throw new ArgumentNullException(nameof(repeats));
        int t = inputIds.Length;
        if (attentionMask.Length != t)
            throw new ArgumentException("inputIds and attentionMask must have equal length");
        if (t > MaxPositions)
            throw new ArgumentException($"sequence length {t} exceeds max positions {MaxPositions}");
        int expectedRepeats = Math.Max(0, t - 2);
        if (repeats.Length != expectedRepeats)
            throw new ArgumentException($"repeats length {repeats.Length} does not match sequence length {t} (expected {expectedRepeats})", nameof(repeats));
        for (int i = 0; i < t; i++)
        {
            long id = inputIds[i];
            if (id < 0 || id >= Vocab)
                throw new ArgumentOutOfRangeException(nameof(inputIds), $"token id {id} out of range [0, {Vocab})");
        }
        long total = 0;
        for (int i = 0; i < repeats.Length; i++)
        {
            if (repeats[i] < 0) throw new ArgumentOutOfRangeException(nameof(repeats), "repeats must be non-negative");
            total = checked(total + repeats[i]);
        }
        if (total > int.MaxValue / Hidden)
            throw new ArgumentOutOfRangeException(nameof(repeats), "total repeated rows too large");
        return total;
    }

    public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
        => Encode(inputIds, attentionMask, tokenTypeIds, 0);

    public unsafe float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds, int maxThreads)
    {
        ValidateEncodeInput(inputIds, attentionMask, tokenTypeIds);
        int t = inputIds.Length;
        if (t == 0) return Array.Empty<float>();
        int threads = Math.Max(1, NativeBlas.Threads);
        if (maxThreads > 0) threads = Math.Min(threads, maxThreads);
        Volatile.Write(ref _lastEncodeThreads, threads);
        int st = Math.Min(threads, 16);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        // 1. Embeddings: word + token_type + position, then LayerNorm.
        var hidden = new float[t * Hidden];
        fixed (float* hp = hidden, wp = _wordEmbeddings, tp = _tokenTypeEmbeddings, pp = _positionEmbeddings)
        {
            for (int i = 0; i < t; i++)
            {
                long id = inputIds[i];
                long type = tokenTypeIds[i];
                float* dst = hp + i * Hidden;
                float* wRow = wp + (int)id * Hidden;
                float* tRow = tp + (int)type * Hidden;
                float* pRow = pp + i * Hidden;
                int c = 0;
                if (MathOps.HasAvx2Fma)
                {
                    for (; c + 8 <= Hidden; c += 8)
                    {
                        var v = Avx.Add(Avx.Add(Avx.LoadVector256(wRow + c), Avx.LoadVector256(tRow + c)), Avx.LoadVector256(pRow + c));
                        Avx.Store(dst + c, v);
                    }
                }
                for (; c < Hidden; c++) dst[c] = wRow[c] + tRow[c] + pRow[c];
            }
        }
        LayerNormRows(hidden, t, Hidden, _embeddingNormWeight, _embeddingNormBias, LayerNormEps, po);

        // 2. Key padding mask: masked key positions get -FLT_MAX added to every query row.
        var keyBias = new float[t];
        bool hasMask = false;
        for (int j = 0; j < t; j++)
        {
            if (attentionMask[j] == 0)
            {
                keyBias[j] = AttentionMaskFill;
                hasMask = true;
            }
        }

        // 3. Post-norm Transformer layers with pooled workspace.
        var qkv = ArrayPool<float>.Shared.Rent(t * 3 * Hidden);
        var attnOut = ArrayPool<float>.Shared.Rent(t * Hidden);
        var proj = ArrayPool<float>.Shared.Rent(t * Hidden);
        var inter = ArrayPool<float>.Shared.Rent(t * Ffn);
        try
        {
            for (int n = 0; n < _layers.Length; n++)
                ForwardLayer(hidden, t, _layers[n], keyBias, hasMask, st, po, qkv, attnOut, proj, inter);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qkv);
            ArrayPool<float>.Shared.Return(attnOut);
            ArrayPool<float>.Shared.Return(proj);
            ArrayPool<float>.Shared.Return(inter);
        }
        return hidden;
    }

    public float[][] EncodeBatch(IReadOnlyList<BertEncodeInput> inputs)
        => EncodeBatch(inputs, 0);

    public float[][] EncodeBatch(IReadOnlyList<BertEncodeInput> inputs, int maxThreads)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));
        int count = inputs.Count;
        if (count == 0) return Array.Empty<float[]>();
        if (count == 1)
        {
            var x = inputs[0] ?? throw new ArgumentNullException(nameof(inputs), "batch item is null");
            return new[] { Encode(x.InputIds, x.AttentionMask, x.TokenTypeIds, maxThreads) };
        }

        for (int i = 0; i < count; i++)
        {
            var item = inputs[i] ?? throw new ArgumentNullException(nameof(inputs), "batch item is null");
            ValidateEncodeInput(item.InputIds, item.AttentionMask, item.TokenTypeIds);
        }

        var results = new float[count][];
        var activeIndices = new int[count];
        var activeIds = new long[count][];
        var activeMasks = new long[count][];
        var activeTypes = new long[count][];
        int activeCount = 0;
        for (int i = 0; i < count; i++)
        {
            var item = inputs[i];
            if (item.InputIds.Length == 0)
            {
                results[i] = Array.Empty<float>();
                continue;
            }
            activeIndices[activeCount] = i;
            activeIds[activeCount] = item.InputIds;
            activeMasks[activeCount] = item.AttentionMask;
            activeTypes[activeCount] = item.TokenTypeIds;
            activeCount++;
        }

        if (activeCount == 0) return results;
        if (activeCount == 1)
        {
            results[activeIndices[0]] = Encode(activeIds[0], activeMasks[0], activeTypes[0], maxThreads);
            return results;
        }

        var offsets = new int[activeCount + 1];
        var lengths = new int[activeCount];
        int sumT = 0;
        for (int b = 0; b < activeCount; b++)
        {
            offsets[b] = sumT;
            lengths[b] = activeIds[b].Length;
            sumT = checked(sumT + lengths[b]);
        }
        offsets[activeCount] = sumT;

        var hidden = ArrayPool<float>.Shared.Rent(checked(sumT * Hidden));
        try
        {
            EncodeRaggedCore(hidden, activeIds, activeMasks, activeTypes, activeCount, offsets, lengths, sumT, maxThreads);
            for (int b = 0; b < activeCount; b++)
            {
                int len = lengths[b] * Hidden;
                var sampleOut = new float[len];
                Buffer.BlockCopy(hidden, offsets[b] * Hidden * sizeof(float), sampleOut, 0, len * sizeof(float));
                results[activeIndices[b]] = sampleOut;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(hidden);
        }
        return results;
    }

    public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
        => EncodePhoneFeatures(inputIds, attentionMask, repeats, 0);

    public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats, int maxThreads)
    {
        long total = ValidatePhoneFeaturesInput(inputIds, attentionMask, repeats);
        if (repeats.Length == 0) return Array.Empty<float>();

        var tokenTypeIds = new long[inputIds.Length];
        var hidden = Encode(inputIds, attentionMask, tokenTypeIds, maxThreads);
        return GatherPhoneFeatures(hidden, 0, repeats, total);
    }

    public float[][] EncodePhoneFeaturesBatch(IReadOnlyList<BertPhoneFeaturesInput> inputs)
        => EncodePhoneFeaturesBatch(inputs, 0);

    public float[][] EncodePhoneFeaturesBatch(IReadOnlyList<BertPhoneFeaturesInput> inputs, int maxThreads)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));
        int count = inputs.Count;
        if (count == 0) return Array.Empty<float[]>();
        if (count == 1)
        {
            var x = inputs[0] ?? throw new ArgumentNullException(nameof(inputs), "batch item is null");
            return new[] { EncodePhoneFeatures(x.InputIds, x.AttentionMask, x.Repeats, maxThreads) };
        }

        var totals = new long[count];
        for (int i = 0; i < count; i++)
        {
            var item = inputs[i] ?? throw new ArgumentNullException(nameof(inputs), "batch item is null");
            totals[i] = ValidatePhoneFeaturesInput(item.InputIds, item.AttentionMask, item.Repeats);
        }

        var results = new float[count][];
        var activeIndices = new int[count];
        var activeIds = new long[count][];
        var activeMasks = new long[count][];
        int activeCount = 0;
        for (int i = 0; i < count; i++)
        {
            var item = inputs[i];
            if (item.Repeats.Length == 0)
            {
                results[i] = Array.Empty<float>();
                continue;
            }
            activeIndices[activeCount] = i;
            activeIds[activeCount] = item.InputIds;
            activeMasks[activeCount] = item.AttentionMask;
            activeCount++;
        }

        if (activeCount == 0) return results;
        if (activeCount == 1)
        {
            int idx = activeIndices[0];
            var item = inputs[idx];
            results[idx] = EncodePhoneFeatures(item.InputIds, item.AttentionMask, item.Repeats, maxThreads);
            return results;
        }

        var offsets = new int[activeCount + 1];
        var lengths = new int[activeCount];
        int sumT = 0;
        for (int b = 0; b < activeCount; b++)
        {
            offsets[b] = sumT;
            lengths[b] = activeIds[b].Length;
            sumT = checked(sumT + lengths[b]);
        }
        offsets[activeCount] = sumT;

        var hidden = ArrayPool<float>.Shared.Rent(checked(sumT * Hidden));
        try
        {
            EncodeRaggedCore(hidden, activeIds, activeMasks, null, activeCount, offsets, lengths, sumT, maxThreads);
            for (int b = 0; b < activeCount; b++)
            {
                int idx = activeIndices[b];
                results[idx] = GatherPhoneFeatures(hidden, offsets[b], inputs[idx].Repeats, totals[idx]);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(hidden);
        }
        return results;
    }

    internal static float[] GatherPhoneFeatures(float[] hidden, int rowOffset, long[] repeats, long total)
    {
        var result = new float[checked((int)total * Hidden)];
        int dstRow = 0;
        for (int i = 0; i < repeats.Length; i++)
        {
            int count = checked((int)repeats[i]);
            if (count == 0) continue;
            int src = (rowOffset + i + 1) * Hidden;
            for (int r = 0; r < count; r++)
                Array.Copy(hidden, src, result, (dstRow + r) * Hidden, Hidden);
            dstRow += count;
        }
        return result;
    }

    private unsafe void EncodeRaggedCore(
        float[] hidden,
        long[][] inputIdsBatch,
        long[][] attentionMaskBatch,
        long[][]? tokenTypeIdsBatch,
        int batchCount,
        int[] offsets,
        int[] lengths,
        int sumT,
        int maxThreads)
    {
        using var batchWeightScope = NativeBlas.BeginBatchWeightScope(batchCount);
        int threads = Math.Max(1, NativeBlas.Threads);
        if (maxThreads > 0) threads = Math.Min(threads, maxThreads);
        Volatile.Write(ref _lastEncodeThreads, threads);
        int st = Math.Min(threads, 16);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        // 1. Embeddings: word + token_type + sample-local position, then LayerNorm across [sumT, 1024].
        fixed (float* hp = hidden, wp = _wordEmbeddings, tp = _tokenTypeEmbeddings, pp = _positionEmbeddings)
        {
            for (int b = 0; b < batchCount; b++)
            {
                var ids = inputIdsBatch[b];
                var types = tokenTypeIdsBatch?[b];
                int rowBase = offsets[b];
                int t = lengths[b];
                for (int i = 0; i < t; i++)
                {
                    long id = ids[i];
                    long type = types != null ? types[i] : 0L;
                    float* dst = hp + (long)(rowBase + i) * Hidden;
                    float* wRow = wp + (int)id * Hidden;
                    float* tRow = tp + (int)type * Hidden;
                    float* pRow = pp + i * Hidden;
                    int c = 0;
                    if (MathOps.HasAvx2Fma)
                    {
                        for (; c + 8 <= Hidden; c += 8)
                        {
                            var v = Avx.Add(Avx.Add(Avx.LoadVector256(wRow + c), Avx.LoadVector256(tRow + c)), Avx.LoadVector256(pRow + c));
                            Avx.Store(dst + c, v);
                        }
                    }
                    for (; c < Hidden; c++) dst[c] = wRow[c] + tRow[c] + pRow[c];
                }
            }
        }
        LayerNormRows(hidden, sumT, Hidden, _embeddingNormWeight, _embeddingNormBias, LayerNormEps, po);

        // 2. Per-sample key padding masks.
        var keyBiases = new float[batchCount][];
        var hasMasks = new bool[batchCount];
        for (int b = 0; b < batchCount; b++)
        {
            int t = lengths[b];
            var mask = attentionMaskBatch[b];
            var kb = new float[t];
            bool hasMask = false;
            for (int j = 0; j < t; j++)
            {
                if (mask[j] == 0)
                {
                    kb[j] = AttentionMaskFill;
                    hasMask = true;
                }
            }
            keyBiases[b] = kb;
            hasMasks[b] = hasMask;
        }

        // 3. Precompute flattened ragged attention task schedule once for all 22 layers.
        int totalAttnTasks = 0;
        for (int b = 0; b < batchCount; b++)
            totalAttnTasks += Heads * ((lengths[b] + AttnQueryBlock - 1) / AttnQueryBlock);
        var taskSample = new int[totalAttnTasks];
        var taskHead = new int[totalAttnTasks];
        var taskQb = new int[totalAttnTasks];
        int ti = 0;
        for (int b = 0; b < batchCount; b++)
        {
            int qBlocks = (lengths[b] + AttnQueryBlock - 1) / AttnQueryBlock;
            for (int h = 0; h < Heads; h++)
            {
                for (int qb = 0; qb < qBlocks; qb++)
                {
                    taskSample[ti] = b;
                    taskHead[ti] = h;
                    taskQb[ti] = qb;
                    ti++;
                }
            }
        }

        // 4. 22 post-norm Transformer layers: 4 shared SGEMMs over [sumT, 1024] + isolated per-sample attention.
        var qkv = ArrayPool<float>.Shared.Rent(checked(sumT * 3 * Hidden));
        var attnOut = ArrayPool<float>.Shared.Rent(checked(sumT * Hidden));
        var proj = ArrayPool<float>.Shared.Rent(checked(sumT * Hidden));
        var inter = ArrayPool<float>.Shared.Rent(checked(sumT * Ffn));
        try
        {
            for (int n = 0; n < _layers.Length; n++)
            {
                var layer = _layers[n];
                int qkvStride = 3 * Hidden;
                NativeBlas.SgemmPackedB(sumT, qkvStride, Hidden, hidden, Hidden, layer.QkvWeight, qkv, qkvStride, maxThreads: st);
                AddBiasRows(qkv, sumT, qkvStride, layer.QkvBias, po);

                AttentionRaggedAvx2(qkv, attnOut, offsets, lengths, keyBiases, hasMasks, taskSample, taskHead, taskQb, po);

                NativeBlas.SgemmPackedB(sumT, Hidden, Hidden, attnOut, Hidden, layer.OutWeight, proj, Hidden, maxThreads: st);
                AddBiasResidualLayerNorm(hidden, proj, sumT, Hidden, layer.OutBias, layer.AttnNormWeight, layer.AttnNormBias, LayerNormEps, po);

                NativeBlas.SgemmPackedB(sumT, Ffn, Hidden, hidden, Hidden, layer.Ff1Weight, inter, Ffn, maxThreads: st);
                AddBiasGelu(inter, sumT, Ffn, layer.Ff1Bias, po);

                NativeBlas.SgemmPackedB(sumT, Hidden, Ffn, inter, Ffn, layer.Ff2Weight, proj, Hidden, maxThreads: st);
                AddBiasResidualLayerNorm(hidden, proj, sumT, Hidden, layer.Ff2Bias, layer.OutNormWeight, layer.OutNormBias, LayerNormEps, po);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qkv);
            ArrayPool<float>.Shared.Return(attnOut);
            ArrayPool<float>.Shared.Return(proj);
            ArrayPool<float>.Shared.Return(inter);
        }
    }

    private static void ForwardLayer(float[] hidden, int t, Layer layer, float[] keyBias, bool hasMask,
        int st, ParallelOptions po, float[] qkv, float[] attnOut, float[] proj, float[] inter)
    {
        int qkvStride = 3 * Hidden;
        NativeBlas.SgemmPackedB(t, qkvStride, Hidden, hidden, Hidden, layer.QkvWeight, qkv, qkvStride, maxThreads: st);
        AddBiasRows(qkv, t, qkvStride, layer.QkvBias, po);

        AttentionAvx2(qkv, attnOut, t, keyBias, hasMask, po);

        NativeBlas.SgemmPackedB(t, Hidden, Hidden, attnOut, Hidden, layer.OutWeight, proj, Hidden, maxThreads: st);
        AddBiasResidualLayerNorm(hidden, proj, t, Hidden, layer.OutBias, layer.AttnNormWeight, layer.AttnNormBias, LayerNormEps, po);

        NativeBlas.SgemmPackedB(t, Ffn, Hidden, hidden, Hidden, layer.Ff1Weight, inter, Ffn, maxThreads: st);
        AddBiasGelu(inter, t, Ffn, layer.Ff1Bias, po);

        NativeBlas.SgemmPackedB(t, Hidden, Ffn, inter, Ffn, layer.Ff2Weight, proj, Hidden, maxThreads: st);
        AddBiasResidualLayerNorm(hidden, proj, t, Hidden, layer.Ff2Bias, layer.OutNormWeight, layer.OutNormBias, LayerNormEps, po);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AttentionAvx2(float[] qkv, float[] attnOut, int t, float[] keyBias, bool hasMask, ParallelOptions po)
    {
        int qBlocks = (t + AttnQueryBlock - 1) / AttnQueryBlock;
        int totalTasks = Heads * qBlocks;
        bool useAvx = MathOps.HasAvx2Fma;

        Parallel.For(0, totalTasks, po, task =>
        {
            int head = task / qBlocks;
            int qb = task % qBlocks;
            AttentionBlockCore(qkv, attnOut, 0, t, head, qb, keyBias, hasMask, useAvx);
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AttentionRaggedAvx2(
        float[] qkv,
        float[] attnOut,
        int[] offsets,
        int[] lengths,
        float[][] keyBiases,
        bool[] hasMasks,
        int[] taskSample,
        int[] taskHead,
        int[] taskQb,
        ParallelOptions po)
    {
        bool useAvx = MathOps.HasAvx2Fma;
        Parallel.For(0, taskSample.Length, po, task =>
        {
            int b = taskSample[task];
            AttentionBlockCore(qkv, attnOut, offsets[b], lengths[b], taskHead[task], taskQb[task], keyBiases[b], hasMasks[b], useAvx);
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AttentionBlockCore(
        float[] qkv,
        float[] attnOut,
        int rowOffset,
        int t,
        int head,
        int qb,
        float[] keyBias,
        bool hasMask,
        bool useAvx)
    {
        const int stride = 3 * Hidden;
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
        fixed (float* qkvBase = qkv, outBase = attnOut, sc = scores, kbp = keyBias)
        {
            float* qkvp = qkvBase + (long)rowOffset * stride;
            float* op = outBase + (long)rowOffset * Hidden;
            if (useAvx && rows == AttnQueryBlock)
            {
                // QK^T: stream each K row once across 8 queries (6 YMM live: acc0..7 + k + q = 10 YMM).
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
                    float bias = hasMask ? kbp[j] : 0f;
                    sc[0 * t + j] = HorizontalSum(a0) * QkScaleSq + bias;
                    sc[1 * t + j] = HorizontalSum(a1) * QkScaleSq + bias;
                    sc[2 * t + j] = HorizontalSum(a2) * QkScaleSq + bias;
                    sc[3 * t + j] = HorizontalSum(a3) * QkScaleSq + bias;
                    sc[4 * t + j] = HorizontalSum(a4) * QkScaleSq + bias;
                    sc[5 * t + j] = HorizontalSum(a5) * QkScaleSq + bias;
                    sc[6 * t + j] = HorizontalSum(a6) * QkScaleSq + bias;
                    sc[7 * t + j] = HorizontalSum(a7) * QkScaleSq + bias;
                }
                for (int r = 0; r < AttnQueryBlock; r++)
                    SoftmaxRowAvx2(sc + r * t, t);

                // P @ V: stream each V row once across 8 queries for each 8-wide output chunk.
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
                        row[j] = HorizontalSum(acc) * QkScaleSq + (hasMask ? kbp[j] : 0f);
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
                        float s = dot * QkScaleSq + (hasMask ? kbp[j] : 0f);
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
                    float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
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
        float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
        var invV = Vector256.Create(inv);
        j = 0;
        for (; j + 8 <= len; j += 8)
            Avx.Store(row + j, Avx.Multiply(Avx.LoadVector256(row + j), invV));
        for (; j < len; j++) row[j] *= inv;
    }

    private static unsafe void LayerNormRows(float[] data, int rows, int cols, float[] weight, float[] bias, float eps, ParallelOptions po)
    {
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, rows, po, r =>
        {
            fixed (float* dp = data, wp = weight, bp = bias)
                LayerNormRow(dp + (long)r * cols, cols, wp, bp, eps, avx);
        });
    }

    private static unsafe void AddBiasResidualLayerNorm(float[] hidden, float[] proj, int rows, int cols,
        float[] projBias, float[] normWeight, float[] normBias, float eps, ParallelOptions po)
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
                LayerNormRow(hRow, cols, wp, bp, eps, avx);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void LayerNormRow(float* row, int cols, float* wp, float* bp, float eps, bool avx)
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
            float invStd = 1f / MathF.Sqrt((float)(variance / cols) + eps);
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
            float invStd = 1f / MathF.Sqrt((float)(variance / cols) + eps);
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

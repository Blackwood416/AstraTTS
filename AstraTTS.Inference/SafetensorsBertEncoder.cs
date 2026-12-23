using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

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

    public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
        => Encode(inputIds, attentionMask, tokenTypeIds, 0);

    public unsafe float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds, int maxThreads)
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
        if (maxThreads > 0) threads = Math.Min(threads, maxThreads);
        int st = Math.Min(threads, 16);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        // 1. Embeddings: word + token_type + position, then LayerNorm.
        var hidden = new float[t * Hidden];
        fixed (float* hp = hidden, wp = _wordEmbeddings, tp = _tokenTypeEmbeddings, pp = _positionEmbeddings)
        {
            for (int i = 0; i < t; i++)
            {
                long id = inputIds[i];
                if (id < 0 || id >= Vocab)
                    throw new ArgumentOutOfRangeException(nameof(inputIds), $"token id {id} out of range [0, {Vocab})");
                long type = tokenTypeIds[i];
                if (type < 0 || type >= TokenTypes)
                    throw new ArgumentOutOfRangeException(nameof(tokenTypeIds), $"token type {type} out of range [0, {TokenTypes})");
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

        // 3. 22 post-norm Transformer layers with pooled workspace.
        var qkv = ArrayPool<float>.Shared.Rent(t * 3 * Hidden);
        var attnOut = ArrayPool<float>.Shared.Rent(t * Hidden);
        var proj = ArrayPool<float>.Shared.Rent(t * Hidden);
        var inter = ArrayPool<float>.Shared.Rent(t * Ffn);
        try
        {
            for (int n = 0; n < Layers; n++)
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

    public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
        => EncodePhoneFeatures(inputIds, attentionMask, repeats, 0);

    public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats, int maxThreads)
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
        var hidden = Encode(inputIds, attentionMask, tokenTypeIds, maxThreads);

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
            fixed (float* qkvp = qkv, op = attnOut, sc = scores, kbp = keyBias)
            {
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

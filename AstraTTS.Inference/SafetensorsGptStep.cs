using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>Output of one autoregressive GPT step (gpt_step.onnx slot form).</summary>
public sealed class GptStepOutput
{
    public required float[] TopkValues { get; init; }   // [50]
    public required long[] TopkIndices { get; init; }   // [50]
    public required float[] KNew { get; init; }         // [24, 1, 512]
    public required float[] VNew { get; init; }         // [24, 1, 512]
    public required long WriteIdx { get; init; }        // cache row to write
}

/// <summary>Single-step quantized GPT decoder with caller-owned KV cache.</summary>
public interface IGptStep
{
    string ComputeBackend { get; }

    /// <summary>
    /// Runs one decoding step.
    /// </summary>
    /// <param name="token">Input token id [0, 1025).</param>
    /// <param name="kCache">K cache [24, 1, 512, 512] (batch 1, max seq 512, hidden 512).</param>
    /// <param name="vCache">V cache [24, 1, 512, 512].</param>
    /// <param name="xLen">Text length T.</param>
    /// <param name="yLen">Prompt token length P.</param>
    /// <param name="idx">Zero-based decoding step.</param>
    GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx);
}

/// <summary>
/// Native CPU implementation of the quantized gpt_step.onnx: per-tensor dynamic uint8
/// activation quantization + symmetric int8 weight MatMulInteger (replicating ONNX
/// DynamicQuantizeLinear/MatMulInteger), 24 GPT layers with 16x32 attention over the
/// caller-owned KV cache, and top-50 prediction.
/// </summary>
public sealed class SafetensorsGptStep : IGptStep
{
    private const int Hidden = 512;
    private const int Layers = 24;
    private const int Heads = 16;
    private const int HeadDim = 32;
    private const int Ffn = 2048;
    private const int AudioVocab = 1025;
    private const int PredictVocab = 1025;
    private const int MaxPositions = 4000;
    private const int CacheSeq = 512;
    private const int TopK = 50;
    private const float LayerNormEps = 1e-5f;
    private const float QkScale = 0.176776695f; // 1 / sqrt(32)

    private sealed class QuantWeight
    {
        public required sbyte[] Weight; // [outDim, inDim] int8
        public required float[] Scale;  // [outDim]
        public required int[] RowSum;   // [outDim] sum of int8 weights per output row
        public required int InDim;
        public required int OutDim;
    }

    private sealed class Layer
    {
        public required QuantWeight InProj;
        public required float[] InProjBias;
        public required QuantWeight OutProj;
        public required float[] OutProjBias;
        public required QuantWeight Linear1;
        public required float[] Linear1Bias;
        public required QuantWeight Linear2;
        public required float[] Linear2Bias;
        public required float[] Norm1Weight, Norm1Bias;
        public required float[] Norm2Weight, Norm2Bias;
    }

    private readonly float[] _positionTable;   // [4000, 512]
    private readonly float _audioAlpha;
    private readonly float[] _audioEmbedding;  // [1025, 512]
    private readonly QuantWeight _predict;
    private readonly Layer[] _layers;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsGptStep Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadGptStep(weightsPath);
        return new SafetensorsGptStep(tensors);
    }

    private static float[] GetF32(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var tensor))
            throw new InvalidDataException($"Missing gpt_step tensor: {name}");
        if (tensor.Int8 != null)
            throw new InvalidDataException($"{name}: expected F32, got I8");
        ValidateShape(name, tensor, shape);
        return tensor.Data;
    }

    private static QuantWeight GetQuant(Dictionary<string, SafeTensor> tensors, string prefix, int inDim, int outDim)
    {
        string weightName = prefix + ".weight";
        string scaleName = prefix + ".scale";
        if (!tensors.TryGetValue(weightName, out var weight) || weight.Int8 == null)
            throw new InvalidDataException($"Missing or non-I8 gpt_step tensor: {weightName}");
        ValidateShape(weightName, weight, new[] { outDim, inDim });
        if (!tensors.TryGetValue(scaleName, out var scale))
            throw new InvalidDataException($"Missing gpt_step tensor: {scaleName}");
        if (scale.Int8 != null) throw new InvalidDataException($"{scaleName}: expected F32");
        ValidateShape(scaleName, scale, new[] { outDim });
        var rowSum = new int[outDim];
        var weightBytes = weight.Int8;
        for (int o = 0; o < outDim; o++)
        {
            int sum = 0;
            int offset = o * inDim;
            for (int k = 0; k < inDim; k++) sum += weightBytes[offset + k];
            rowSum[o] = sum;
        }
        return new QuantWeight { Weight = weightBytes, Scale = scale.Data, RowSum = rowSum, InDim = inDim, OutDim = outDim };
    }

    private static void ValidateShape(string name, SafeTensor tensor, int[] shape)
    {
        if (tensor.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: expected rank {shape.Length}, got {tensor.Shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (tensor.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: expected shape [{string.Join(",", shape)}], got [{string.Join(",", tensor.Shape)}]");
    }

    private SafetensorsGptStep(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 389)
            throw new InvalidDataException($"Expected 389 gpt_step tensors, found {tensors.Count}");

        _positionTable = GetF32(tensors, "position_table", MaxPositions, Hidden);
        _audioAlpha = GetF32(tensors, "audio_alpha", 1)[0];
        _audioEmbedding = GetF32(tensors, "audio_embedding", AudioVocab, Hidden);
        _predict = GetQuant(tensors, "predict", Hidden, PredictVocab);

        _layers = new Layer[Layers];
        for (int n = 0; n < Layers; n++)
        {
            string p = $"layers.{n}.";
            _layers[n] = new Layer
            {
                InProj = GetQuant(tensors, p + "in_proj", Hidden, 3 * Hidden),
                InProjBias = GetF32(tensors, p + "in_proj.bias", 3 * Hidden),
                OutProj = GetQuant(tensors, p + "out_proj", Hidden, Hidden),
                OutProjBias = GetF32(tensors, p + "out_proj.bias", Hidden),
                Linear1 = GetQuant(tensors, p + "linear1", Hidden, Ffn),
                Linear1Bias = GetF32(tensors, p + "linear1.bias", Ffn),
                Linear2 = GetQuant(tensors, p + "linear2", Ffn, Hidden),
                Linear2Bias = GetF32(tensors, p + "linear2.bias", Hidden),
                Norm1Weight = GetF32(tensors, p + "norm1.weight", Hidden),
                Norm1Bias = GetF32(tensors, p + "norm1.bias", Hidden),
                Norm2Weight = GetF32(tensors, p + "norm2.weight", Hidden),
                Norm2Bias = GetF32(tensors, p + "norm2.bias", Hidden),
            };
        }
    }

    public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
    {
        if (kCache == null) throw new ArgumentNullException(nameof(kCache));
        if (vCache == null) throw new ArgumentNullException(nameof(vCache));
        long expectedCache = (long)Layers * CacheSeq * Hidden;
        if (kCache.LongLength != expectedCache || vCache.LongLength != expectedCache)
            throw new ArgumentException($"kCache/vCache must contain {expectedCache} floats each");
        if (token < 0 || token >= AudioVocab)
            throw new ArgumentOutOfRangeException(nameof(token), $"token {token} out of range [0, {AudioVocab})");
        if (xLen < 0 || yLen < 0 || idx < 0)
            throw new ArgumentOutOfRangeException(nameof(idx), "xLen, yLen and idx must be non-negative");
        long writePosL = xLen + yLen + idx;
        if (writePosL < 0 || writePosL >= CacheSeq)
            throw new ArgumentOutOfRangeException(nameof(idx), $"cache write position {writePosL} out of range [0, {CacheSeq})");
        int writePos = (int)writePosL;
        int validLen = writePos + 1;
        long posL = yLen + idx;
        if (posL < 0 || posL >= MaxPositions)
            throw new ArgumentOutOfRangeException(nameof(idx), $"position {posL} out of range [0, {MaxPositions})");
        int pos = (int)posL;

        // 1. Token embedding + audio position embedding (positions continue after the prompt).
        var hidden = new float[Hidden];
        int tokenBase = (int)token * Hidden;
        int posBase = pos * Hidden;
        for (int c = 0; c < Hidden; c++)
            hidden[c] = _audioEmbedding[tokenBase + c] + _audioAlpha * _positionTable[posBase + c];

        // 2. 24 layers.
        var kNew = new float[Layers * Hidden];
        var vNew = new float[Layers * Hidden];
        var qbuf = new byte[Ffn];
        for (int n = 0; n < Layers; n++)
            ForwardLayer(hidden, n, kCache, vCache, writePos, validLen, kNew, vNew, qbuf);

        // 3. Quantized prediction + top-50.
        var logits = new float[PredictVocab];
        QuantizedMatMul(hidden, Hidden, _predict, null, logits, qbuf);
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

        return new GptStepOutput
        {
            TopkValues = topkValues,
            TopkIndices = topkIndices,
            KNew = kNew,
            VNew = vNew,
            WriteIdx = writePos,
        };
    }

    private void ForwardLayer(float[] hidden, int layerIndex, float[] kCache, float[] vCache,
        int writePos, int validLen, float[] kNew, float[] vNew, byte[] qbuf)
    {
        var layer = _layers[layerIndex];
        var qkv = new float[3 * Hidden];
        QuantizedMatMul(hidden, Hidden, layer.InProj, layer.InProjBias, qkv, qbuf);

        int newBase = layerIndex * Hidden;
        Array.Copy(qkv, Hidden, kNew, newBase, Hidden);
        Array.Copy(qkv, 2 * Hidden, vNew, newBase, Hidden);

        long layerCacheBase = (long)layerIndex * CacheSeq * Hidden;
        var attnOut = new float[Hidden];
        for (int head = 0; head < Heads; head++)
        {
            int col = head * HeadDim;
            var scores = new float[validLen];
            float max = float.NegativeInfinity;
            for (int j = 0; j < writePos; j++)
            {
                long row = layerCacheBase + (long)j * Hidden + col;
                float s = Dot32(qkv, col, kCache, row) * QkScale;
                scores[j] = s;
                if (s > max) max = s;
            }
            {
                float s = Dot32(qkv, col, kNew, newBase + col) * QkScale;
                scores[writePos] = s;
                if (s > max) max = s;
            }
            double sum = 0;
            for (int j = 0; j < validLen; j++)
            {
                float e = MathF.Exp(scores[j] - max);
                scores[j] = e;
                sum += e;
            }
            float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
            for (int j = 0; j < validLen; j++) scores[j] *= inv;

            // Weighted sum of V rows (cache rows 0..writePos-1 plus the new row).
            var ctx = new float[HeadDim];
            for (int j = 0; j < writePos; j++)
            {
                float p = scores[j];
                long row = layerCacheBase + (long)j * Hidden + col;
                for (int d = 0; d < HeadDim; d++) ctx[d] += p * vCache[row + d];
            }
            {
                float p = scores[writePos];
                int newRow = newBase + col;
                for (int d = 0; d < HeadDim; d++) ctx[d] += p * vNew[newRow + d];
            }
            Array.Copy(ctx, 0, attnOut, col, HeadDim);
        }

        var proj = new float[Hidden];
        QuantizedMatMul(attnOut, Hidden, layer.OutProj, layer.OutProjBias, proj, qbuf);
        for (int c = 0; c < Hidden; c++) hidden[c] += proj[c];
        LayerNormInPlace(hidden, Hidden, layer.Norm1Weight, layer.Norm1Bias);

        var inter = new float[Ffn];
        QuantizedMatMul(hidden, Hidden, layer.Linear1, layer.Linear1Bias, inter, qbuf);
        for (int c = 0; c < Ffn; c++) if (inter[c] < 0f) inter[c] = 0f;

        var ff = new float[Hidden];
        QuantizedMatMul(inter, Ffn, layer.Linear2, layer.Linear2Bias, ff, qbuf);
        for (int c = 0; c < Hidden; c++) hidden[c] += ff[c];
        LayerNormInPlace(hidden, Hidden, layer.Norm2Weight, layer.Norm2Bias);
    }

    private static void QuantizedMatMul(float[] input, int inDim, QuantWeight w, float[]? bias, float[] output, byte[] qbuf)
    {
        float min = 0f, max = 0f;
        for (int k = 0; k < inDim; k++)
        {
            float v = input[k];
            if (v < min) min = v;
            if (v > max) max = v;
        }
        float range = max - min;
        float scale;
        int zp = 0;
        if (range <= 0f)
        {
            scale = 0f;
            for (int k = 0; k < inDim; k++) qbuf[k] = 0;
        }
        else
        {
            scale = range / 255f;
            zp = (int)MathF.Round(-min / scale);
            if (zp < 0) zp = 0; else if (zp > 255) zp = 255;
            float invScale = 1f / scale;
            for (int k = 0; k < inDim; k++)
            {
                int q = (int)MathF.Round(input[k] * invScale) + zp;
                if (q < 0) q = 0; else if (q > 255) q = 255;
                qbuf[k] = (byte)q;
            }
        }
        int outDim = w.OutDim;
        for (int o = 0; o < outDim; o++)
        {
            // ORT's AVX2 MatMulInteger kernel uses vpmaddubsw, which saturates each
            // adjacent uint8*int8 pair sum to int16; replicate that to stay bit-compatible
            // with the reference ONNX Runtime execution.
            int sum = DotU8S8Sat(qbuf, w.Weight, o * inDim, inDim) - zp * w.RowSum[o];
            float v = (float)sum * (scale * w.Scale[o]);
            if (bias != null) v += bias[o];
            output[o] = v;
        }
    }

    private static unsafe int DotU8S8Sat(byte[] a, sbyte[] w, int wOffset, int len)
    {
        int sum = 0;
        int k = 0;
        fixed (byte* ap = a)
        fixed (sbyte* wp = w)
        {
            if (Avx2.IsSupported)
            {
                var acc = Vector256<int>.Zero;
                for (; k + 32 <= len; k += 32)
                {
                    var av = Avx.LoadVector256(ap + k);
                    var wv = Avx.LoadVector256(wp + wOffset + k);
                    var pairs = Avx2.MultiplyAddAdjacent(av, wv); // 16 saturated int16 pair sums
                    var lo = Avx2.ConvertToVector256Int32(pairs.GetLower());
                    var hi = Avx2.ConvertToVector256Int32(pairs.GetUpper());
                    acc = Avx2.Add(acc, Avx2.Add(lo, hi));
                }
                sum = Vector256.Sum(acc);
            }
            for (; k + 1 < len; k += 2)
            {
                int pair = ap[k] * wp[wOffset + k] + ap[k + 1] * wp[wOffset + k + 1];
                if (pair > short.MaxValue) pair = short.MaxValue;
                else if (pair < short.MinValue) pair = short.MinValue;
                sum += pair;
            }
            if (k < len) sum += ap[k] * wp[wOffset + k];
        }
        return sum;
    }

    private static unsafe float Dot32(float[] a, int aOff, float[] b, long bOff)
    {
        fixed (float* ap = a)
        fixed (float* bp = b)
        {
            float* pa = ap + aOff;
            float* pb = bp + bOff;
            if (Avx.IsSupported)
            {
                var v0 = Avx.LoadVector256(pa);
                var v1 = Avx.LoadVector256(pa + 8);
                var v2 = Avx.LoadVector256(pa + 16);
                var v3 = Avx.LoadVector256(pa + 24);
                var acc = Avx.Multiply(v0, Avx.LoadVector256(pb));
                acc = Fma.MultiplyAdd(v1, Avx.LoadVector256(pb + 8), acc);
                acc = Fma.MultiplyAdd(v2, Avx.LoadVector256(pb + 16), acc);
                acc = Fma.MultiplyAdd(v3, Avx.LoadVector256(pb + 24), acc);
                return Vector256.Sum(acc);
            }
            float sum = 0f;
            for (int i = 0; i < 32; i++) sum += pa[i] * pb[i];
            return sum;
        }
    }

    private static void LayerNormInPlace(float[] data, int len, float[] weight, float[] bias)
    {
        double sum = 0;
        for (int i = 0; i < len; i++) sum += data[i];
        double mean = sum / len;
        double variance = 0;
        for (int i = 0; i < len; i++)
        {
            double d = data[i] - mean;
            variance += d * d;
        }
        float invStd = 1f / MathF.Sqrt((float)(variance / len) + LayerNormEps);
        float meanF = (float)mean;
        for (int i = 0; i < len; i++)
            data[i] = (data[i] - meanF) * invStd * weight[i] + bias[i];
    }
}

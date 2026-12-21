namespace AstraTTS.Inference;

/// <summary>Semantic VQ encoder (SSL features -> 25 Hz prompt codes).</summary>
public interface IVqEncoder
{
    /// <summary>Matrix backend name for diagnostics.</summary>
    string ComputeBackend { get; }

    /// <summary>
    /// Encodes channel-major SSL content [768, T] into prompt code indices.
    /// The input buffer is not modified.
    /// </summary>
    long[] Encode(float[] sslContent);
}

/// <summary>
/// Native CPU implementation of the GPT-SoVITS vq_encoder: stride-2 Conv1d(768,768,k=2)
/// followed by nearest-codebook lookup. Weights come from a safetensors bundle produced by
/// tools/converter/vq_encoder_safetensors.py.
/// </summary>
public sealed class SafetensorsVqEncoder : IVqEncoder
{
    private const int Hidden = 768;
    private const int CodebookSize = 1024;
    private readonly float[] _weightTap0;
    private readonly float[] _weightTap1;
    private readonly float[] _bias;
    private readonly float[] _codebook;
    private readonly float[] _codebookSq;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsVqEncoder Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadVqEncoder(weightsPath);
        return new SafetensorsVqEncoder(tensors);
    }

    private SafetensorsVqEncoder(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 3)
            throw new InvalidDataException($"Expected 3 vq_encoder tensors, found {tensors.Count}");
        var weight = tensors["ssl_proj.weight"];
        var bias = tensors["ssl_proj.bias"];
        var codebook = tensors["quantizer.codebook"];
        if (weight.Shape.Length != 3 || weight.Shape[0] != Hidden || weight.Shape[1] != Hidden || weight.Shape[2] != 2)
            throw new InvalidDataException("ssl_proj.weight must have shape [768,768,2]");
        if (bias.Shape.Length != 1 || bias.Shape[0] != Hidden)
            throw new InvalidDataException("ssl_proj.bias must have shape [768]");
        if (codebook.Shape.Length != 2 || codebook.Shape[0] != Hidden || codebook.Shape[1] != CodebookSize)
            throw new InvalidDataException("quantizer.codebook must have shape [768,1024]");

        _bias = bias.Data;
        _codebook = codebook.Data;
        _weightTap0 = new float[Hidden * Hidden];
        _weightTap1 = new float[Hidden * Hidden];
        for (int o = 0; o < Hidden; o++)
        {
            int oBase = o * Hidden;
            for (int c = 0; c < Hidden; c++)
            {
                int wBase = (oBase + c) * 2;
                _weightTap0[oBase + c] = weight.Data[wBase];
                _weightTap1[oBase + c] = weight.Data[wBase + 1];
            }
        }
        _codebookSq = new float[CodebookSize];
        for (int c = 0; c < Hidden; c++)
        {
            int cBase = c * CodebookSize;
            for (int j = 0; j < CodebookSize; j++)
            {
                float v = _codebook[cBase + j];
                _codebookSq[j] += v * v;
            }
        }
    }

    public long[] Encode(float[] sslContent)
    {
        if (sslContent == null) throw new ArgumentNullException(nameof(sslContent));
        if (sslContent.Length % Hidden != 0)
            throw new ArgumentException($"sslContent length must be a multiple of {Hidden}, got {sslContent.Length}");
        int frames = sslContent.Length / Hidden;
        int outFrames = frames >= 2 ? (frames - 2) / 2 + 1 : 0;
        if (outFrames <= 0) return Array.Empty<long>();

        var even = new float[Hidden * outFrames];
        var odd = new float[Hidden * outFrames];
        for (int c = 0; c < Hidden; c++)
        {
            int src = c * frames;
            int dst = c * outFrames;
            for (int t = 0; t < outFrames; t++)
            {
                even[dst + t] = sslContent[src + 2 * t];
                odd[dst + t] = sslContent[src + 2 * t + 1];
            }
        }

        var projected = new float[Hidden * outFrames];
        NativeBlas.Sgemm(Hidden, outFrames, Hidden, _weightTap0, Hidden, even, outFrames, projected, outFrames);
        NativeBlas.Sgemm(Hidden, outFrames, Hidden, _weightTap1, Hidden, odd, outFrames, projected, outFrames, accumulate: true);

        // Transpose to [frames, 768] and scale by 2 exactly like the exported quantizer graph
        // (Mul_2 = z * 2 before MatMul with the codebook).
        var scaled = new float[outFrames * Hidden];
        var squared = new float[outFrames];
        for (int t = 0; t < outFrames; t++)
        {
            float sum = 0f;
            int zBase = t * Hidden;
            for (int c = 0; c < Hidden; c++)
            {
                float v = projected[c * outFrames + t] + _bias[c];
                scaled[zBase + c] = 2f * v;
                sum += v * v;
            }
            squared[t] = sum;
        }

        var dots = new float[outFrames * CodebookSize];
        NativeBlas.Sgemm(outFrames, CodebookSize, Hidden, scaled, Hidden, _codebook, CodebookSize, dots, CodebookSize);

        var codes = new long[outFrames];
        for (int t = 0; t < outFrames; t++)
        {
            int dBase = t * CodebookSize;
            float zSq = squared[t];
            float best = float.PositiveInfinity;
            int bestIndex = 0;
            for (int j = 0; j < CodebookSize; j++)
            {
                float value = zSq - dots[dBase + j] + _codebookSq[j];
                if (value < best)
                {
                    best = value;
                    bestIndex = j;
                }
            }
            codes[t] = bestIndex;
        }
        return codes;
    }
}

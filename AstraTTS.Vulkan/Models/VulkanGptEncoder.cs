using System.Runtime.InteropServices;
using AstraTTS.Inference;

namespace AstraTTS.Vulkan;

/// <summary>
/// Vulkan (F32) implementation of the GPT text encoder (gpt_encoder.onnx):
/// 24-layer GPT (hidden 512, 16 heads x 32, FFN 2048 + ReLU), sinusoidal text/audio
/// position embeddings, bidirectional text attention + causal audio attention, raw per-layer
/// K/V cache output and top-50 next-token prediction. All activations are time-major [L, C].
/// </summary>
public sealed class VulkanGptEncoder : IGptEncoder, IDisposable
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
    private const int MinCacheRows = 512;
    private const int TopK = 50;
    private const float LayerNormEps = 1e-5f;
    private const float QkScale = 0.42044821f;
    private const float QkScaleSq = QkScale * QkScale;

    private sealed class LayerW
    {
        public required VulkanBufferSlice InProjW, InProjB;
        public required VulkanBufferSlice OutProjW, OutProjB;
        public required VulkanBufferSlice Lin1W, Lin1B;
        public required VulkanBufferSlice Lin2W, Lin2B;
        public required VulkanBufferSlice Norm1G, Norm1B, Norm2G, Norm2B;
    }

    private sealed class Ws
    {
        public VulkanBufferSlice Hidden, QkvRaw, Qkv, AttnOut, Proj, NormTmp, Inter, InterAct;
        public VulkanBufferSlice BertIn, BertT, BertOut, Ids, Logits;
        public VulkanBufferSlice CacheK, CacheV;
    }

    private readonly VulkanRuntime _runtime;
    private readonly bool _ownsRuntime;
    private readonly VulkanArena _weights;
    private readonly VulkanArena _workspace;
    private readonly VulkanGraphRecorder _recorder;
    private readonly Ws _ws = new();
    private (int T, int P, int Rows) _wsKey;

    private readonly float _textAlpha;
    private readonly float _audioAlpha;
    private readonly VulkanBufferSlice _posTable, _textEmb, _audioEmb;
    private readonly VulkanBufferSlice _bertProjW, _bertProjB, _predictW;
    private readonly LayerW[] _layers = new LayerW[Layers];

    private bool _disposed;

    public string ComputeBackend => "Vulkan F32";

    public static VulkanGptEncoder Load(string path, VulkanRuntime runtime)
    {
        var tensors = SafeTensorFile.LoadGptEncoder(path);
        return new VulkanGptEncoder(tensors, runtime, ownsRuntime: false);
    }

    public static VulkanGptEncoder Load(string path)
    {
        var runtime = VulkanRuntime.Create();
        try
        {
            var tensors = SafeTensorFile.LoadGptEncoder(path);
            return new VulkanGptEncoder(tensors, runtime, ownsRuntime: true);
        }
        catch
        {
            runtime.Dispose();
            throw;
        }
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

    private VulkanBufferSlice Upload(float[] data)
    {
        var slice = _weights.Allocate((ulong)data.Length * 4UL);
        _weights.Upload(slice, MemoryMarshal.AsBytes(data.AsSpan()));
        return slice;
    }

    private VulkanGptEncoder(Dictionary<string, SafeTensor> tensors, VulkanRuntime runtime, bool ownsRuntime)
    {
        _runtime = runtime;
        _ownsRuntime = ownsRuntime;
        if (tensors.Count != 296)
            throw new InvalidDataException($"Expected 296 gpt_encoder tensors, found {tensors.Count}");
        _weights = new VulkanArena(runtime.Context, "gpt_encoder_weights", preserveOnGrow: true, initialCapacity: 384UL << 20);
        _workspace = new VulkanArena(runtime.Context, "gpt_encoder_workspace", preserveOnGrow: false);
        _recorder = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
        try
        {
            _posTable = Upload(Get(tensors, "position_table", MaxPositions, Hidden));
            _textAlpha = Get(tensors, "text_alpha", 1)[0];
            _audioAlpha = Get(tensors, "audio_alpha", 1)[0];
            _textEmb = Upload(Get(tensors, "text_embedding", TextVocab, Hidden));
            _audioEmb = Upload(Get(tensors, "audio_embedding", AudioVocab, Hidden));
            _bertProjW = Upload(Get(tensors, "bert_proj.weight", 1024, Hidden));
            _bertProjB = Upload(Get(tensors, "bert_proj.bias", Hidden));
            _predictW = Upload(Get(tensors, "predict.weight", Hidden, PredictVocab));

            for (int n = 0; n < Layers; n++)
            {
                string p = $"layers.{n}.";
                _layers[n] = new LayerW
                {
                    InProjW = Upload(Get(tensors, p + "in_proj.weight", Hidden, 3 * Hidden)),
                    InProjB = Upload(Get(tensors, p + "in_proj.bias", 3 * Hidden)),
                    OutProjW = Upload(Get(tensors, p + "out_proj.weight", Hidden, Hidden)),
                    OutProjB = Upload(Get(tensors, p + "out_proj.bias", Hidden)),
                    Lin1W = Upload(Get(tensors, p + "linear1.weight", Hidden, Ffn)),
                    Lin1B = Upload(Get(tensors, p + "linear1.bias", Ffn)),
                    Lin2W = Upload(Get(tensors, p + "linear2.weight", Ffn, Hidden)),
                    Lin2B = Upload(Get(tensors, p + "linear2.bias", Hidden)),
                    Norm1G = Upload(Get(tensors, p + "norm1.weight", Hidden)),
                    Norm1B = Upload(Get(tensors, p + "norm1.bias", Hidden)),
                    Norm2G = Upload(Get(tensors, p + "norm2.weight", Hidden)),
                    Norm2B = Upload(Get(tensors, p + "norm2.bias", Hidden)),
                };
            }
        }
        catch
        {
            _workspace.Dispose();
            _weights.Dispose();
            throw;
        }
    }

    private static ulong Align256(ulong v) => (v + 255UL) & ~255UL;

    private void EnsureWorkspace(int t, int p, int rows)
    {
        var key = (t, p, rows);
        if (key == _wsKey && _workspace.Used > 0) return;
        int l = checked(t + p);
        ulong cacheElems = (ulong)Layers * (ulong)rows * Hidden;

        ulong[] sizes =
        {
            (ulong)l * Hidden,                 // Hidden
            (ulong)l * 3 * Hidden,             // QkvRaw
            (ulong)l * 3 * Hidden,             // Qkv
            (ulong)l * Hidden,                 // AttnOut
            (ulong)l * Hidden,                 // Proj
            (ulong)l * Hidden,                 // NormTmp
            (ulong)l * Ffn,                    // Inter
            (ulong)l * Ffn,                    // InterAct
            (ulong)t * 1024,                   // BertIn
            (ulong)t * 1024,                   // BertT
            (ulong)t * Hidden,                 // BertOut
            (ulong)l,                          // Ids (uint32)
            (ulong)PredictVocab,               // Logits
            cacheElems,                        // CacheK
            cacheElems,                        // CacheV
        };
        ulong total = 0;
        foreach (var s in sizes) total += Align256(s * 4UL);
        _workspace.EnsureCapacity(total);
        _workspace.Reset();
        VulkanBufferSlice A(ulong elems) => _workspace.Allocate(elems * 4UL);
        _ws.Hidden = A(sizes[0]); _ws.QkvRaw = A(sizes[1]); _ws.Qkv = A(sizes[2]);
        _ws.AttnOut = A(sizes[3]); _ws.Proj = A(sizes[4]); _ws.NormTmp = A(sizes[5]);
        _ws.Inter = A(sizes[6]); _ws.InterAct = A(sizes[7]);
        _ws.BertIn = A(sizes[8]); _ws.BertT = A(sizes[9]); _ws.BertOut = A(sizes[10]);
        _ws.Ids = A(sizes[11]); _ws.Logits = A(sizes[12]);
        _ws.CacheK = A(sizes[13]); _ws.CacheV = A(sizes[14]);
        _wsKey = key;
    }

    private static VulkanBufferSlice Sub(VulkanBufferSlice s, ulong elemOffset, ulong elemCount)
        => new(s.Buffer, s.Offset + elemOffset * 4UL, elemCount * 4UL);

    private static void DownloadFloats(VulkanBufferSlice slice, float[] dst)
        => slice.Buffer.Download(MemoryMarshal.AsBytes(dst.AsSpan()), slice.Offset);

    public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanGptEncoder));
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

        var ids = new uint[l];
        for (int i = 0; i < t; i++)
        {
            long id = phonemeIds[i];
            if (id < 0 || id >= TextVocab)
                throw new ArgumentOutOfRangeException(nameof(phonemeIds), $"phoneme id {id} out of range [0, {TextVocab})");
            ids[i] = (uint)id;
        }
        for (int i = 0; i < p; i++)
        {
            long id = prompts[i];
            if (id < 0 || id >= AudioVocab)
                throw new ArgumentOutOfRangeException(nameof(prompts), $"prompt token {id} out of range [0, {AudioVocab})");
            ids[t + i] = (uint)id;
        }

        var logits = new float[PredictVocab];
        float[] kCache, vCache;
        var ctx = _runtime.Context;
        lock (ctx.SyncRoot)
        {
            EnsureWorkspace(t, p, rows);
            _workspace.Upload(_ws.BertIn, MemoryMarshal.AsBytes(bertFeature.AsSpan()));
            _workspace.Upload(_ws.Ids, MemoryMarshal.AsBytes(ids.AsSpan()));

            var rec = _recorder;
            rec.Begin();
            uint uT = (uint)t, uP = (uint)p, uL = (uint)l;

            // Zero cache rows [L, rows) for every layer; written rows [0, L) are filled per layer below.
            uint cacheCount = checked((uint)(Layers * rows * Hidden));
            VulkanEncpOps.Fill(rec, _ws.CacheK, cacheCount, 0f);
            VulkanEncpOps.Fill(rec, _ws.CacheV, cacheCount, 0f);

            // 1. BERT projection: transpose [1024, T] -> [T, 1024], GEMM -> [T, 512].
            VulkanGptOps.Transpose2D(rec, _ws.BertIn, _ws.BertT, 1024, uT);
            VulkanCfmOps.GemmF32(rec, _ws.BertT, _bertProjW, _ws.BertOut, uT, Hidden, 1024);

            // 2. Input embeddings (text + audio) with position tables and BERT bias.
            VulkanGptOps.Embed(rec, _ws.Ids, _textEmb, _audioEmb, _posTable, _ws.BertOut, _bertProjB,
                _ws.Hidden, uT, uP, _textAlpha, _audioAlpha);

            // 3. 24 transformer layers.
            ulong layerStride = (ulong)rows * Hidden;
            for (int n = 0; n < Layers; n++)
            {
                var w = _layers[n];
                VulkanCfmOps.GemmF32(rec, _ws.Hidden, w.InProjW, _ws.QkvRaw, uL, 3 * Hidden, Hidden);
                VulkanCfmOps.BiasAct(rec, _ws.QkvRaw, w.InProjB, _ws.Qkv, uL, 3 * Hidden);
                var kSlice = Sub(_ws.CacheK, (ulong)n * layerStride, (ulong)l * Hidden);
                var vSlice = Sub(_ws.CacheV, (ulong)n * layerStride, (ulong)l * Hidden);
                VulkanGptOps.CacheKv(rec, _ws.Qkv, kSlice, vSlice, uL, Hidden, 3 * Hidden);
                VulkanGptOps.Attention(rec, _ws.Qkv, _ws.AttnOut, uT, uL, Heads, HeadDim, 3 * Hidden, Hidden, QkScaleSq);

                VulkanCfmOps.GemmF32(rec, _ws.AttnOut, w.OutProjW, _ws.Proj, uL, Hidden, Hidden);
                VulkanCfmOps.CfmResidualBias(rec, _ws.Hidden, _ws.Proj, w.OutProjB, _ws.NormTmp,
                    checked(uL * Hidden), Hidden);
                VulkanCfmOps.LayerNorm(rec, _ws.NormTmp, w.Norm1G, w.Norm1B, _ws.Hidden, uL, Hidden, LayerNormEps);

                VulkanCfmOps.GemmF32(rec, _ws.Hidden, w.Lin1W, _ws.Inter, uL, Ffn, Hidden);
                VulkanCfmOps.BiasAct(rec, _ws.Inter, w.Lin1B, _ws.InterAct, uL, Ffn,
                    VulkanActivation.LeakyRelu, 0f);
                VulkanCfmOps.GemmF32(rec, _ws.InterAct, w.Lin2W, _ws.Proj, uL, Hidden, Ffn);
                VulkanCfmOps.CfmResidualBias(rec, _ws.Hidden, _ws.Proj, w.Lin2B, _ws.NormTmp,
                    checked(uL * Hidden), Hidden);
                VulkanCfmOps.LayerNorm(rec, _ws.NormTmp, w.Norm2G, w.Norm2B, _ws.Hidden, uL, Hidden, LayerNormEps);
            }

            // 4. Predict next-token logits from the last hidden row.
            var lastRow = Sub(_ws.Hidden, (ulong)(l - 1) * Hidden, Hidden);
            VulkanCfmOps.GemmF32(rec, lastRow, _predictW, _ws.Logits, 1, PredictVocab, Hidden);
            rec.EndAndWait();

            DownloadFloats(_ws.Logits, logits);
            kCache = GC.AllocateUninitializedArray<float>(Layers * rows * Hidden);
            vCache = GC.AllocateUninitializedArray<float>(Layers * rows * Hidden);
            DownloadFloats(_ws.CacheK, kCache);
            DownloadFloats(_ws.CacheV, vCache);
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
        };
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { _workspace.Dispose(); } catch { }
        try { _weights.Dispose(); } catch { }
        if (_ownsRuntime) _runtime.Dispose();
    }
}

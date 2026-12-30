using System.Runtime.InteropServices;
using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Vulkan (F32) implementation of the GPT text encoder (gpt_encoder.onnx):
/// 24-layer GPT (hidden 512, 16 heads x 32, FFN 2048 + ReLU), sinusoidal text/audio
/// position embeddings, bidirectional text attention + causal audio attention, raw per-layer
/// K/V cache output and top-50 next-token prediction. All activations are time-major [L, C].
///
/// Optimized execution:
/// - Single command buffer submission per Encode() including staging H2D/D2H transfers.
/// - Persistent host-visible upload/download staging buffers (zero per-call VkBuffer alloc).
/// - Compact [24, L, 512] GPU K/V cache (zero GPU Fill); parallel CPU scatter + pad-zero.
/// - Split-K vec4 F32 GEMMs with fused bias/cache/ReLU/residual+LayerNorm epilogues.
/// - Subgroup-32 SLM-tiled K/V attention (portable fallback if subgroupSize != 32).
/// - Pre-transposed predict matvec.
/// </summary>
public sealed unsafe class VulkanGptEncoder : IGptEncoder, IVulkanMemoryTracked, IDisposable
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
        public VulkanBufferSlice Hidden, HiddenAlt, Qkv, AttnOut, InterAct, Partial;
        public VulkanBufferSlice BertIn, BertT, Ids, Logits;
        public VulkanBufferSlice CacheK, CacheV;
    }

    private readonly VulkanRuntime _runtime;
    private readonly bool _ownsRuntime;
    private readonly object _modelLock = new();
    private readonly bool _useSubgroup32Attn;
    private readonly VulkanArena _weights;
    private readonly VulkanArena _workspace;
    private readonly VulkanGraphRecorder _recorder;
    private readonly Ws _ws = new();
    private int _wsMaxT;
    private int _wsMaxL;

    private VulkanBuffer? _uploadStaging;
    private void* _uploadPtr;
    private VulkanBuffer? _downloadStaging;
    private void* _downloadPtr;

    private readonly float _textAlpha;
    private readonly float _audioAlpha;
    private readonly VulkanBufferSlice _posTable, _textEmb, _audioEmb;
    private readonly VulkanBufferSlice _bertProjW, _bertProjB, _predictWT;
    private readonly LayerW[] _layers = new LayerW[Layers];
    private VulkanArenaUploadBatch? _uploadBatch;

    private bool _disposed;

    internal ulong WorkspaceHighWaterThresholdBytes { get; set; } = 128UL << 20;
    internal ulong WorkspaceTrimTargetBytes { get; set; } = 64UL << 20;

    public string ComputeBackend => "Vulkan F32";
    public long DeviceWeightBytes => (long)(_weights.Buffer?.AllocationSize ?? _weights.Capacity);
    public long DeviceWorkspaceBytes => (long)(_workspace.Buffer?.AllocationSize ?? _workspace.Capacity);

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
        var bytes = MemoryMarshal.AsBytes(data.AsSpan());
        if (_uploadBatch != null)
            return _uploadBatch.Stage(bytes);
        var slice = _weights.Allocate((ulong)data.Length * 4UL);
        _weights.Upload(slice, bytes);
        return slice;
    }

    private static float[] Transpose(float[] src, int rows, int cols)
    {
        var dst = new float[src.Length];
        for (int r = 0; r < rows; r++)
        {
            int ro = r * cols;
            for (int c = 0; c < cols; c++)
                dst[c * rows + r] = src[ro + c];
        }
        return dst;
    }

    private VulkanGptEncoder(Dictionary<string, SafeTensor> tensors, VulkanRuntime runtime, bool ownsRuntime)
    {
        _runtime = runtime;
        _ownsRuntime = ownsRuntime;
        _useSubgroup32Attn = runtime.Context.DeviceInfo.SubgroupSize == 32;
        if (tensors.Count != 296)
            throw new InvalidDataException($"Expected 296 gpt_encoder tensors, found {tensors.Count}");
        _weights = new VulkanArena(runtime.Context, "gpt_encoder_weights", preserveOnGrow: true, initialCapacity: 384UL << 20);
        _workspace = new VulkanArena(runtime.Context, "gpt_encoder_workspace", preserveOnGrow: false);
        _recorder = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
        try
        {
            using var uploadBatch = _weights.BeginUploadBatch();
            _uploadBatch = uploadBatch;
            try
            {
                _posTable = Upload(Get(tensors, "position_table", MaxPositions, Hidden));
                _textAlpha = Get(tensors, "text_alpha", 1)[0];
                _audioAlpha = Get(tensors, "audio_alpha", 1)[0];
                _textEmb = Upload(Get(tensors, "text_embedding", TextVocab, Hidden));
                _audioEmb = Upload(Get(tensors, "audio_embedding", AudioVocab, Hidden));
                _bertProjW = Upload(Get(tensors, "bert_proj.weight", 1024, Hidden));
                _bertProjB = Upload(Get(tensors, "bert_proj.bias", Hidden));
                _predictWT = Upload(Transpose(Get(tensors, "predict.weight", Hidden, PredictVocab), Hidden, PredictVocab));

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
                uploadBatch.Flush();
            }
            finally
            {
                _uploadBatch = null;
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

    private static uint ChooseBertKs(int t) => t <= 256 ? 16u : 8u;
    private static uint ChooseInProjKs(int l) => l <= 64 ? 8u : (l <= 256 ? 4u : 2u);
    private static uint ChooseOutProjKs(int l) => l <= 256 ? 8u : 4u;
    private static uint ChooseLin1Ks(int l) => l <= 64 ? 8u : (l <= 256 ? 4u : 1u);
    private static uint ChooseLin2Ks(int l) => l <= 256 ? 16u : 8u;

    private static ulong MaxPartialElems(int maxT, int maxL)
    {
        ulong e = (ulong)maxT * ChooseBertKs(maxT) * Hidden;
        e = Math.Max(e, (ulong)maxL * ChooseInProjKs(maxL) * (3 * Hidden));
        e = Math.Max(e, (ulong)maxL * ChooseOutProjKs(maxL) * Hidden);
        e = Math.Max(e, (ulong)maxL * ChooseLin1Ks(maxL) * Ffn);
        e = Math.Max(e, (ulong)maxL * ChooseLin2Ks(maxL) * Hidden);
        // Also cover smaller L within [1, maxL] where KS tier steps up (e.g., L=64 uses KS=8 for lin1).
        int cap64 = Math.Min(maxL, 64);
        e = Math.Max(e, (ulong)cap64 * 8UL * Ffn);
        int cap256 = Math.Min(maxL, 256);
        e = Math.Max(e, (ulong)cap256 * 4UL * Ffn);
        e = Math.Max(e, (ulong)cap256 * 16UL * Hidden);
        int capT256 = Math.Min(maxT, 256);
        e = Math.Max(e, (ulong)capT256 * 16UL * Hidden);
        return e;
    }

    private void EnsureWorkspace(int t, int l)
    {
        bool needWs = t > _wsMaxT || l > _wsMaxL || _workspace.Used == 0;
        if (needWs)
        {
            int newT = Math.Max(_wsMaxT, t);
            int newL = Math.Max(_wsMaxL, l);
            ulong cacheElems = (ulong)Layers * (ulong)newL * Hidden;
            ulong partialElems = MaxPartialElems(newT, newL);

            ulong[] sizes =
            {
                (ulong)newL * Hidden,              // Hidden
                (ulong)newL * Hidden,              // HiddenAlt
                (ulong)newL * 3 * Hidden,          // Qkv
                (ulong)newL * Hidden,              // AttnOut
                (ulong)newL * Ffn,                 // InterAct
                partialElems,                      // Partial (Split-K scratch)
                (ulong)newT * 1024,                // BertIn
                (ulong)newT * 1024,                // BertT
                (ulong)newL,                       // Ids (uint32)
                (ulong)PredictVocab,               // Logits
                cacheElems,                        // CacheK (compact [24, L, 512])
                cacheElems,                        // CacheV (compact [24, L, 512])
            };
            ulong total = 0;
            foreach (var s in sizes) total += Align256(s * 4UL);
            _workspace.EnsureCapacity(total);
            _workspace.Reset();
            VulkanBufferSlice A(ulong elems) => _workspace.Allocate(elems * 4UL);
            _ws.Hidden = A(sizes[0]); _ws.HiddenAlt = A(sizes[1]); _ws.Qkv = A(sizes[2]);
            _ws.AttnOut = A(sizes[3]); _ws.InterAct = A(sizes[4]); _ws.Partial = A(sizes[5]);
            _ws.BertIn = A(sizes[6]); _ws.BertT = A(sizes[7]);
            _ws.Ids = A(sizes[8]); _ws.Logits = A(sizes[9]);
            _ws.CacheK = A(sizes[10]); _ws.CacheV = A(sizes[11]);
            _wsMaxT = newT;
            _wsMaxL = newL;
        }

        ulong upNeed = Align256((ulong)t * 1024UL * 4UL) + Align256((ulong)l * 4UL);
        if (_uploadStaging == null || _uploadStaging.Size < upNeed)
        {
            if (_uploadStaging != null)
            {
                _uploadStaging.Unmap();
                _uploadStaging.Dispose();
                _uploadPtr = null;
            }
            ulong cap = Math.Max(upNeed, 2UL << 20);
            _uploadStaging = _runtime.Context.CreateBuffer(cap, VkBufferUsageFlags.TransferSrc,
                VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent);
            _uploadPtr = _uploadStaging.Map();
        }

        ulong compactBytes = (ulong)Layers * (ulong)l * Hidden * 4UL;
        ulong dlNeed = Align256((ulong)PredictVocab * 4UL) + Align256(compactBytes) * 2UL;
        if (_downloadStaging == null || _downloadStaging.Size < dlNeed)
        {
            if (_downloadStaging != null)
            {
                _downloadStaging.Unmap();
                _downloadStaging.Dispose();
                _downloadPtr = null;
            }
            ulong cap = Math.Max(dlNeed, 32UL << 20);
            _downloadStaging = _runtime.Context.CreateBuffer(cap, VkBufferUsageFlags.TransferDst,
                VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
                VkMemoryPropertyFlags.HostCached);
            _downloadPtr = _downloadStaging.Map();
        }
    }

    private static VulkanBufferSlice Sub(VulkanBufferSlice s, ulong elemOffset, ulong elemCount)
        => new(s.Buffer, s.Offset + elemOffset * 4UL, elemCount * 4UL);

    public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
        => Encode(phonemeIds, prompts, bertFeature, null, null, default, BatchPriority.Normal);

    public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
        float[]? kCacheDest, float[]? vCacheDest)
        => Encode(phonemeIds, prompts, bertFeature, kCacheDest, vCacheDest, default, BatchPriority.Normal);

    public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
        float[]? kCacheDest, float[]? vCacheDest,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanGptEncoder));
        cancellationToken.ThrowIfCancellationRequested();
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
        float[] kCache = kCacheDest ?? GC.AllocateUninitializedArray<float>(expectedCacheLen);
        float[] vCache = vCacheDest ?? GC.AllocateUninitializedArray<float>(expectedCacheLen);

        uint uT = (uint)t, uP = (uint)p, uL = (uint)l;
        uint bertKs = ChooseBertKs(t);
        uint inKs = ChooseInProjKs(l);
        uint outKs = ChooseOutProjKs(l);
        uint lin1Ks = ChooseLin1Ks(l);
        uint lin2Ks = ChooseLin2Ks(l);
        bool tile64Small = l <= 64;

        var ctx = _runtime.Context;
        var api = ctx.DeviceApi;
        int validElems = l * Hidden;
        int padElems = (rows - l) * Hidden;
        int maxDop = Math.Min(8, Environment.ProcessorCount);
        lock (_modelLock)
        {
            EnsureWorkspace(t, l);

            // Populate persistently mapped upload staging buffer outside shared GPU lock.
            ulong bertBytes = (ulong)bertFeature.Length * 4UL;
            ulong idsBytes = (ulong)l * 4UL;
            ulong idsOff = Align256(bertBytes);
            MemoryMarshal.AsBytes(bertFeature.AsSpan()).CopyTo(new Span<byte>(_uploadPtr, (int)bertBytes));
            MemoryMarshal.AsBytes(ids.AsSpan()).CopyTo(new Span<byte>((byte*)_uploadPtr + idsOff, (int)idsBytes));

            ulong logitsBytes = (ulong)PredictVocab * 4UL;
            ulong compactLayerElems = (ulong)l * Hidden;
            ulong compactBytes = (ulong)Layers * compactLayerElems * 4UL;
            ulong kDlOff = Align256(logitsBytes);
            ulong vDlOff = kDlOff + Align256(compactBytes);

            using (_runtime.Scheduler.Acquire(priority, cancellationToken))
            lock (ctx.SyncRoot)
            {
                var rec = _recorder;
                rec.Begin();
                var cmd = ctx.CommandBuffer;

                // Upload H2D copies into workspace inside the same command buffer.
                ctx.MemoryBarrier(VkPipelineStageFlags.Host, VkAccessFlags.HostWrite,
                    VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                var upBert = new VkBufferCopy { srcOffset = 0, dstOffset = _ws.BertIn.Offset, size = bertBytes };
                var upIds = new VkBufferCopy { srcOffset = idsOff, dstOffset = _ws.Ids.Offset, size = idsBytes };
                api.vkCmdCopyBuffer(cmd, _uploadStaging!.Buffer, _ws.BertIn.Buffer.Buffer, 1, &upBert);
                api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, _ws.Ids.Buffer.Buffer, 1, &upIds);
                ctx.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                    VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead);

                // Exact-sized workspace slices for current (t, l).
                var bertIn = Sub(_ws.BertIn, 0, (ulong)t * 1024);
                var bertT = Sub(_ws.BertT, 0, (ulong)t * 1024);
                var idsSlice = Sub(_ws.Ids, 0, uL);
                var hidden = Sub(_ws.Hidden, 0, (ulong)l * Hidden);
                var hiddenAlt = Sub(_ws.HiddenAlt, 0, (ulong)l * Hidden);
                var qkv = Sub(_ws.Qkv, 0, (ulong)l * 3 * Hidden);
                var attnOut = Sub(_ws.AttnOut, 0, (ulong)l * Hidden);
                var interAct = Sub(_ws.InterAct, 0, (ulong)l * Ffn);

                var pBert = Sub(_ws.Partial, 0, (ulong)t * bertKs * Hidden);
                var pIn = Sub(_ws.Partial, 0, (ulong)l * inKs * 3 * Hidden);
                var pOut = Sub(_ws.Partial, 0, (ulong)l * outKs * Hidden);
                var pLin1 = Sub(_ws.Partial, 0, (ulong)l * lin1Ks * Ffn);
                var pLin2 = Sub(_ws.Partial, 0, (ulong)l * lin2Ks * Hidden);

                // 1. BERT projection: transpose [1024, T] -> [T, 1024], Split-K GEMM -> [bertKS, T, 512].
                VulkanGptOps.Transpose2D(rec, bertIn, bertT, 1024, uT);
                VulkanGptOps.GemmVec4SplitK(rec, bertT, _bertProjW, pBert, uT, Hidden, 1024, bertKs, tile64x64: true);

                // 2. Input embeddings (fuses Split-K reduction over bertOut).
                VulkanGptOps.Embed(rec, idsSlice, _textEmb, _audioEmb, _posTable, pBert, _bertProjB,
                    hidden, uT, uP, _textAlpha, _audioAlpha, bertKs);

                // 3. 24 transformer layers (9 fused dispatches per layer).
                for (int n = 0; n < Layers; n++)
                {
                    var w = _layers[n];
                    VulkanGptOps.GemmVec4SplitK(rec, hidden, w.InProjW, pIn, uL, 3 * Hidden, Hidden, inKs, tile64x64: tile64Small);
                    var kSlice = Sub(_ws.CacheK, (ulong)n * compactLayerElems, compactLayerElems);
                    var vSlice = Sub(_ws.CacheV, (ulong)n * compactLayerElems, compactLayerElems);
                    VulkanGptOps.ReduceBiasCache(rec, pIn, w.InProjB, qkv, kSlice, vSlice, uL, Hidden, inKs);
                    VulkanGptOps.Attention(rec, qkv, attnOut, uT, uL, Heads, HeadDim, 3 * Hidden, Hidden,
                        QkScaleSq, _useSubgroup32Attn);

                    VulkanGptOps.GemmVec4SplitK(rec, attnOut, w.OutProjW, pOut, uL, Hidden, Hidden, outKs, tile64x64: !tile64Small);
                    VulkanGptOps.ReduceResBiasLayerNorm(rec, hidden, pOut, w.OutProjB, w.Norm1G, w.Norm1B,
                        hiddenAlt, uL, outKs, LayerNormEps);
                    (hidden, hiddenAlt) = (hiddenAlt, hidden);

                    VulkanGptOps.GemmVec4SplitK(rec, hidden, w.Lin1W, pLin1, uL, Ffn, Hidden, lin1Ks, tile64x64: false);
                    VulkanGptOps.ReduceBiasRelu(rec, pLin1, w.Lin1B, interAct, uL, Ffn, lin1Ks);
                    VulkanGptOps.GemmVec4SplitK(rec, interAct, w.Lin2W, pLin2, uL, Hidden, Ffn, lin2Ks, tile64x64: tile64Small);
                    VulkanGptOps.ReduceResBiasLayerNorm(rec, hidden, pLin2, w.Lin2B, w.Norm2G, w.Norm2B,
                        hiddenAlt, uL, lin2Ks, LayerNormEps);
                    (hidden, hiddenAlt) = (hiddenAlt, hidden);
                }

                // 4. Predict next-token logits from the last hidden row via pre-transposed matvec.
                var lastRow = Sub(hidden, (ulong)(l - 1) * Hidden, Hidden);
                VulkanGptOps.MatVec(rec, _predictWT, lastRow, _ws.Logits, PredictVocab, Hidden, barrierAfter: false);

                // Download D2H copies (logits + compact [24, L, 512] K/V caches) in the same command buffer.
                ctx.MemoryBarrier(VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
                    VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                var dlLogits = new VkBufferCopy { srcOffset = _ws.Logits.Offset, dstOffset = 0, size = logitsBytes };
                var dlK = new VkBufferCopy { srcOffset = _ws.CacheK.Offset, dstOffset = kDlOff, size = compactBytes };
                var dlV = new VkBufferCopy { srcOffset = _ws.CacheV.Offset, dstOffset = vDlOff, size = compactBytes };
                api.vkCmdCopyBuffer(cmd, _ws.Logits.Buffer.Buffer, _downloadStaging!.Buffer, 1, &dlLogits);
                api.vkCmdCopyBuffer(cmd, _ws.CacheK.Buffer.Buffer, _downloadStaging.Buffer, 1, &dlK);
                api.vkCmdCopyBuffer(cmd, _ws.CacheV.Buffer.Buffer, _downloadStaging.Buffer, 1, &dlV);
                ctx.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                    VkPipelineStageFlags.Host, VkAccessFlags.HostRead);

                rec.EndAndWait();
            }

            // Copy logits + valid [24, L, 512] slices out of persistent download staging outside shared GPU lock.
            new ReadOnlySpan<float>(_downloadPtr, PredictVocab).CopyTo(logits);
            nint kSrcBase = (nint)((byte*)_downloadPtr + kDlOff);
            nint vSrcBase = (nint)((byte*)_downloadPtr + vDlOff);
            Parallel.For(0, Layers, new ParallelOptions { MaxDegreeOfParallelism = maxDop }, n =>
            {
                int srcOff = n * validElems;
                int dstOff = n * rows * Hidden;
                var kSrc = new ReadOnlySpan<float>((float*)kSrcBase + srcOff, validElems);
                var vSrc = new ReadOnlySpan<float>((float*)vSrcBase + srcOff, validElems);
                kSrc.CopyTo(kCache.AsSpan(dstOff, validElems));
                vSrc.CopyTo(vCache.AsSpan(dstOff, validElems));
            });

            if (_workspace.Trim(WorkspaceTrimTargetBytes, WorkspaceHighWaterThresholdBytes))
            {
                _wsMaxT = 0;
                _wsMaxL = 0;
            }
        }

        if (padElems > 0)
        {
            Parallel.For(0, Layers, new ParallelOptions { MaxDegreeOfParallelism = maxDop }, n =>
            {
                int dstOff = n * rows * Hidden;
                Array.Clear(kCache, dstOff + validElems, padElems);
                Array.Clear(vCache, dstOff + validElems, padElems);
            });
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

    public bool TrimWorkspace(ulong targetCapacityBytes = 0)
    {
        if (_disposed) return false;
        lock (_modelLock)
        lock (_runtime.Context.SyncRoot)
        {
            return TrimWorkspaceLocked(targetCapacityBytes);
        }
    }

    public bool TryTrimWorkspace(ulong targetCapacityBytes = 0)
    {
        if (_disposed) return false;
        if (!Monitor.TryEnter(_modelLock)) return false;
        try
        {
            if (_disposed) return false;
            if (!Monitor.TryEnter(_runtime.Context.SyncRoot)) return false;
            try
            {
                return TrimWorkspaceLocked(targetCapacityBytes);
            }
            finally
            {
                Monitor.Exit(_runtime.Context.SyncRoot);
            }
        }
        finally
        {
            Monitor.Exit(_modelLock);
        }
    }

    private bool TrimWorkspaceLocked(ulong targetCapacityBytes)
    {
        if (_disposed) return false;
        if (_workspace.Trim(targetCapacityBytes))
        {
            _wsMaxT = 0;
            _wsMaxL = 0;
            return true;
        }
        return false;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            if (_uploadStaging != null)
            {
                if (_uploadPtr != null) _uploadStaging.Unmap();
                _uploadStaging.Dispose();
                _uploadStaging = null;
                _uploadPtr = null;
            }
        }
        catch { }
        try
        {
            if (_downloadStaging != null)
            {
                if (_downloadPtr != null) _downloadStaging.Unmap();
                _downloadStaging.Dispose();
                _downloadStaging = null;
                _downloadPtr = null;
            }
        }
        catch { }
        try { _workspace.Dispose(); } catch { }
        try { _weights.Dispose(); } catch { }
        if (_ownsRuntime) _runtime.Dispose();
    }
}

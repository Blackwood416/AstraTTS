using System.Runtime.InteropServices;
using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Vulkan (F32) implementation of the V5 condition encoder (decode_encp):
/// reference style encoder + quantizer decode + Conformer SSL/text encoders + MRTE cross-attention
/// + bridge + WaveNet. All activations are time-major [frames, channels] on GPU.
/// </summary>
public sealed class VulkanV5Encp : IV5Encp, IVulkanMemoryTracked, IDisposable
{
    private const int Hidden = 192;
    private const int Heads = 2;
    private const int HeadDim = 96;
    private const int Window = 4;
    private const int MrteHidden = 512;
    private const int MrteHeads = 4;
    private const int MrteHeadDim = 128;
    private const int WnHidden = 512;
    private const int WnLayers = 8;

    private sealed class ConvW
    {
        public required VulkanBufferSlice Weight;
        public required VulkanBufferSlice Bias;
        public int InC, OutC, Kernel, Dilation, Pad, TapStrideBytes;

        public VulkanBufferSlice Tap(int k)
            => new(Weight.Buffer, Weight.Offset + (ulong)k * (ulong)TapStrideBytes, (ulong)InC * (ulong)OutC * 4UL);
    }

    private sealed class ConformerLayerW
    {
        public required ConvW Q, K, V, O, Ffn1, Ffn2;
        public required VulkanBufferSlice RelK, RelV;
        public required VulkanBufferSlice Norm1G, Norm1B, Norm2G, Norm2B;
    }

    private sealed class ConformerW
    {
        public required ConformerLayerW[] Layers;
    }

    private sealed class Ws
    {
        public VulkanBufferSlice RSpec, RH, RTmp, RQ, RK, RV, RAttn, RProj, RFeats;
        public VulkanBufferSlice DY, DH, DText, DCPre, DTextPre, DQ, DK, DV, DAttn, DMrte;
        public VulkanBufferSlice DBridge, DUp, DX, DOut, DActs, DXIn, DRs, DG, DGRaw, DGe;
        public VulkanBufferSlice DConvTmp, DPadded;
        public VulkanBufferSlice TQ, TK, TV, TAttn, TY, TNorm, TFF;
    }

    private readonly VulkanRuntime _runtime;
    private readonly bool _ownsRuntime;
    private readonly object _modelLock = new();
    private readonly VulkanArena _weights;
    private readonly VulkanArena _workspace;
    private readonly VulkanGraphRecorder _recorder;
    private readonly VulkanStaging _staging;
    private readonly Ws _ws = new();
    private (int RefFrames, int MaxCodes, int MaxPhones) _wsKey;

    private readonly float[] _codebook;
    private readonly float[] _textEmbedding;

    // Reference style encoder weights.
    private readonly ConvW _refW0, _refW3, _refWq, _refWk, _refWv, _refWfc, _refWout;
    private readonly ConvW _refTemporal0, _refTemporal1;

    // enc_p weights.
    private readonly ConvW _sslProj;
    private readonly ConformerW _encSsl, _encText, _enc2;
    private readonly ConvW _cPre, _textPre, _crossQ, _crossK, _crossV, _crossO, _cPost;
    private readonly ConvW _bridge;
    private readonly ConvW _wnPre, _wnCond, _wnProj;
    private readonly ConvW[] _wnIn = new ConvW[WnLayers];
    private readonly ConvW[] _wnResSkip = new ConvW[WnLayers];

    // Shared bounded LRU cache matching the CPU backend (refer spec -> ge; prompt tokens -> feaRef).
    private readonly V5EncpCache _cache = new();
    private readonly int _wnHaloFrames;
    private readonly HashSet<VulkanTargetContext> _activeTargetContexts = new();
    private long _textEncoderInvocations;
    private long _lastDecodeDownloadBytes;
    private VulkanArenaUploadBatch? _uploadBatch;

    private bool _disposed;

    internal long TextEncoderInvocations => Interlocked.Read(ref _textEncoderInvocations);
    internal long LastDecodeDownloadBytes => Volatile.Read(ref _lastDecodeDownloadBytes);

    private sealed class VulkanTargetContext : IV5EncpTargetContext
    {
        public readonly VulkanV5Encp Owner;
        public readonly V5RefSpecKey RefKey;
        public int PhoneFrames { get; }
        public readonly VulkanBufferSlice DGe;
        public readonly VulkanBufferSlice DG;
        public readonly VulkanBufferSlice DK;
        public readonly VulkanBufferSlice DV;
        private VulkanBuffer? _buffer;
        private volatile bool _disposed;

        public VulkanTargetContext(
            VulkanV5Encp owner,
            V5RefSpecKey refKey,
            int phoneFrames,
            VulkanBuffer buffer,
            VulkanBufferSlice dGe,
            VulkanBufferSlice dG,
            VulkanBufferSlice dK,
            VulkanBufferSlice dV)
        {
            Owner = owner;
            RefKey = refKey;
            PhoneFrames = phoneFrames;
            _buffer = buffer;
            DGe = dGe;
            DG = dG;
            DK = dK;
            DV = dV;
        }

        public bool IsDisposed => _disposed;

        internal void DisposeLocked()
        {
            if (_disposed) return;
            _disposed = true;
            try { _buffer?.Dispose(); } catch { }
            _buffer = null;
        }

        public void Dispose()
        {
            if (_disposed) return;
            lock (Owner._modelLock)
            {
                if (_disposed) return;
                Owner._activeTargetContexts.Remove(this);
                DisposeLocked();
            }
        }
    }

    internal ulong WorkspaceHighWaterThresholdBytes { get; set; } = 128UL << 20;
    internal ulong WorkspaceTrimTargetBytes { get; set; } = 48UL << 20;

    public string ComputeBackend => "Vulkan F32";
    public long DeviceWeightBytes => (long)(_weights.Buffer?.AllocationSize ?? _weights.Capacity);
    public long DeviceWorkspaceBytes => (long)(_workspace.Buffer?.AllocationSize ?? _workspace.Capacity);

    public static VulkanV5Encp Load(string path, VulkanRuntime runtime)
    {
        var tensors = SafeTensorFile.LoadV5Encp(path);
        return new VulkanV5Encp(tensors, runtime, ownsRuntime: false);
    }

    public static VulkanV5Encp Load(string path)
    {
        var runtime = VulkanRuntime.Create();
        try
        {
            var tensors = SafeTensorFile.LoadV5Encp(path);
            return new VulkanV5Encp(tensors, runtime, ownsRuntime: true);
        }
        catch
        {
            runtime.Dispose();
            throw;
        }
    }

    private static float[] Get(Dictionary<string, SafeTensor> t, string name, params int[] shape)
    {
        if (!t.TryGetValue(name, out var st))
            throw new InvalidDataException($"v5_encp bundle missing tensor {name}");
        if (st.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: rank {st.Shape.Length} != {shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (st.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: shape [{string.Join(",", st.Shape)}] != [{string.Join(",", shape)}]");
        return st.Data;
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

    private static ulong Align256(ulong v) => (v + 255UL) & ~255UL;

    private ConvW UploadConv(Dictionary<string, SafeTensor> tensors, string prefix, int dilation = 1)
    {
        var w = tensors.TryGetValue(prefix + ".weight", out var wt)
            ? wt : throw new InvalidDataException($"Missing v5_encp tensor: {prefix}.weight");
        var b = tensors.TryGetValue(prefix + ".bias", out var bt)
            ? bt : throw new InvalidDataException($"Missing v5_encp tensor: {prefix}.bias");
        if (w.Shape.Length != 3) throw new InvalidDataException($"{prefix}.weight must rank 3");
        int outC = w.Shape[0], inC = w.Shape[1], kernel = w.Shape[2];
        if (b.Shape.Length != 1 || b.Shape[0] != outC)
            throw new InvalidDataException($"{prefix}.bias shape mismatch");
        int strideBytes = checked((int)Align256((ulong)inC * (ulong)outC * 4UL));
        int strideFloats = strideBytes / 4;
        var packed = new float[checked(kernel * strideFloats)];
        for (int k = 0; k < kernel; k++)
            for (int c = 0; c < inC; c++)
                for (int o = 0; o < outC; o++)
                    packed[k * strideFloats + c * outC + o] = w.Data[(o * inC + c) * kernel + k];
        return new ConvW
        {
            Weight = Upload(packed),
            Bias = Upload(b.Data),
            InC = inC,
            OutC = outC,
            Kernel = kernel,
            Dilation = dilation,
            Pad = (kernel - 1) * dilation / 2,
            TapStrideBytes = strideBytes,
        };
    }

    private ConvW UploadLinear(Dictionary<string, SafeTensor> tensors, string weightName, string biasName, int inC, int outC)
    {
        var w = Get(tensors, weightName, inC, outC);
        var b = Get(tensors, biasName, outC);
        int strideBytes = checked((int)Align256((ulong)inC * (ulong)outC * 4UL));
        int strideFloats = strideBytes / 4;
        var packed = new float[strideFloats];
        Array.Copy(w, packed, inC * outC);
        return new ConvW
        {
            Weight = Upload(packed),
            Bias = Upload(b),
            InC = inC,
            OutC = outC,
            Kernel = 1,
            Dilation = 1,
            Pad = 0,
            TapStrideBytes = strideBytes,
        };
    }

    private ConformerW UploadConformer(Dictionary<string, SafeTensor> t, string prefix, int layers)
    {
        var arr = new ConformerLayerW[layers];
        for (int i = 0; i < layers; i++)
        {
            string a = $"{prefix}.attn_layers.{i}";
            arr[i] = new ConformerLayerW
            {
                Q = UploadConv(t, a + ".conv_q"),
                K = UploadConv(t, a + ".conv_k"),
                V = UploadConv(t, a + ".conv_v"),
                O = UploadConv(t, a + ".conv_o"),
                RelK = Upload(Get(t, a + ".emb_rel_k", 1, 9, HeadDim)),
                RelV = Upload(Get(t, a + ".emb_rel_v", 1, 9, HeadDim)),
                Norm1G = Upload(Get(t, $"{prefix}.norm_layers_1.{i}.gamma", Hidden)),
                Norm1B = Upload(Get(t, $"{prefix}.norm_layers_1.{i}.beta", Hidden)),
                Norm2G = Upload(Get(t, $"{prefix}.norm_layers_2.{i}.gamma", Hidden)),
                Norm2B = Upload(Get(t, $"{prefix}.norm_layers_2.{i}.beta", Hidden)),
                Ffn1 = UploadConv(t, $"{prefix}.ffn_layers.{i}.conv_1"),
                Ffn2 = UploadConv(t, $"{prefix}.ffn_layers.{i}.conv_2"),
            };
        }
        return new ConformerW { Layers = arr };
    }

    private VulkanV5Encp(Dictionary<string, SafeTensor> tensors, VulkanRuntime runtime, bool ownsRuntime)
    {
        _runtime = runtime;
        _ownsRuntime = ownsRuntime;
        if (tensors.Count != 292)
            throw new InvalidDataException($"Expected 292 v5_encp tensors, found {tensors.Count}");
        _weights = new VulkanArena(runtime.Context, "encp_weights", preserveOnGrow: true, initialCapacity: 256UL << 20);
        _workspace = new VulkanArena(runtime.Context, "encp_workspace", preserveOnGrow: false);
        _recorder = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
        _staging = new VulkanStaging(runtime.Context);
        try
        {
            using var uploadBatch = _weights.BeginUploadBatch();
            _uploadBatch = uploadBatch;
            try
            {
                _codebook = Get(tensors, "quantizer.vq.layers.0._codebook.embed", 1024, 768);
                _textEmbedding = Get(tensors, "enc_p.text_embedding.weight", 732, Hidden);

                _refW0 = UploadLinear(tensors, "ref_enc.spectral.0.fc.weight", "ref_enc.spectral.0.fc.bias", 704, 128);
                _refW3 = UploadLinear(tensors, "ref_enc.spectral.3.fc.weight", "ref_enc.spectral.3.fc.bias", 128, 128);
                _refTemporal0 = UploadConv(tensors, "ref_enc.temporal.0.conv1.conv");
                _refTemporal1 = UploadConv(tensors, "ref_enc.temporal.1.conv1.conv");
                _refWq = UploadLinear(tensors, "ref_enc.slf_attn.w_qs.weight", "ref_enc.slf_attn.w_qs.bias", 128, 128);
                _refWk = UploadLinear(tensors, "ref_enc.slf_attn.w_ks.weight", "ref_enc.slf_attn.w_ks.bias", 128, 128);
                _refWv = UploadLinear(tensors, "ref_enc.slf_attn.w_vs.weight", "ref_enc.slf_attn.w_vs.bias", 128, 128);
                _refWfc = UploadLinear(tensors, "ref_enc.slf_attn.fc.weight", "ref_enc.slf_attn.fc.bias", 128, 128);
                _refWout = UploadLinear(tensors, "ref_enc.fc.fc.weight", "ref_enc.fc.fc.bias", 128, 512);

                _sslProj = UploadConv(tensors, "enc_p.ssl_proj");
                _encSsl = UploadConformer(tensors, "enc_p.encoder_ssl", 3);
                _encText = UploadConformer(tensors, "enc_p.encoder_text", 6);
                _enc2 = UploadConformer(tensors, "enc_p.encoder2", 3);

                _cPre = UploadConv(tensors, "enc_p.mrte.c_pre");
                _textPre = UploadConv(tensors, "enc_p.mrte.text_pre");
                _crossQ = UploadConv(tensors, "enc_p.mrte.cross_attention.conv_q");
                _crossK = UploadConv(tensors, "enc_p.mrte.cross_attention.conv_k");
                _crossV = UploadConv(tensors, "enc_p.mrte.cross_attention.conv_v");
                _crossO = UploadConv(tensors, "enc_p.mrte.cross_attention.conv_o");
                _cPost = UploadConv(tensors, "enc_p.mrte.c_post");

                _bridge = UploadConv(tensors, "bridge.0");
                _wnPre = UploadConv(tensors, "wns1.pre");
                _wnCond = UploadConv(tensors, "wns1.enc.cond_layer");
                int wnHalo = 0;
                for (int i = 0; i < WnLayers; i++)
                {
                    _wnIn[i] = UploadConv(tensors, $"wns1.enc.in_layers.{i}");
                    _wnResSkip[i] = UploadConv(tensors, $"wns1.enc.res_skip_layers.{i}");
                    wnHalo += _wnIn[i].Pad;
                }
                _wnHaloFrames = wnHalo;
                _wnProj = UploadConv(tensors, "wns1.proj");
                uploadBatch.Flush();
            }
            finally
            {
                _uploadBatch = null;
            }
        }
        catch
        {
            _staging.Dispose();
            _workspace.Dispose();
            _weights.Dispose();
            throw;
        }
    }

    private void EnsureWorkspace(int refFrames, int maxCodes, int maxPhones)
    {
        var key = (refFrames, maxCodes, maxPhones);
        if (key == _wsKey && _workspace.Used > 0) return;
        int d2 = checked(maxCodes * 2);
        int dOut = checked(maxCodes * 4);
        int maxCF = Math.Max(d2, maxPhones);
        int convOut = Math.Max(
            Math.Max(checked(dOut * 1024), checked(d2 * 768)),
            Math.Max(Math.Max(checked(maxPhones * 768), checked(refFrames * 512)),
                     Math.Max(checked(d2 * 512), checked(maxPhones * 512))));
        int padded = Math.Max(
            Math.Max(checked((dOut + 4) * 512), checked((d2 + 2) * 768)),
            Math.Max(checked((maxPhones + 2) * 768), checked((refFrames + 4) * 128)));

        ulong[] sizes =
        {
            (ulong)refFrames * 704, (ulong)refFrames * 128, (ulong)refFrames * 256,
            (ulong)refFrames * 128, (ulong)refFrames * 128, (ulong)refFrames * 128,
            (ulong)refFrames * 128, (ulong)refFrames * 128, (ulong)refFrames * 512,
            (ulong)d2 * 768, (ulong)d2 * 192, (ulong)maxPhones * 192,
            (ulong)d2 * 512, (ulong)maxPhones * 512, (ulong)d2 * 512,
            (ulong)maxPhones * 512, (ulong)maxPhones * 512, (ulong)d2 * 512, (ulong)d2 * 512,
            (ulong)d2 * 512, (ulong)dOut * 512, (ulong)dOut * 512, (ulong)dOut * 512,
            (ulong)dOut * 512, (ulong)dOut * 1024, (ulong)dOut * 1024, 8192UL, 8192UL, 512UL,
            (ulong)convOut, (ulong)padded,
            (ulong)maxCF * 192, (ulong)maxCF * 192, (ulong)maxCF * 192, (ulong)maxCF * 192,
            (ulong)maxCF * 192, (ulong)maxCF * 192, (ulong)maxCF * 768,
        };
        ulong total = 0;
        foreach (var s in sizes) total += Align256(s * 4UL);
        _workspace.EnsureCapacity(total);
        _workspace.Reset();
        VulkanBufferSlice A(ulong elems) => _workspace.Allocate(elems * 4UL);
        _ws.RSpec = A(sizes[0]); _ws.RH = A(sizes[1]); _ws.RTmp = A(sizes[2]);
        _ws.RQ = A(sizes[3]); _ws.RK = A(sizes[4]); _ws.RV = A(sizes[5]);
        _ws.RAttn = A(sizes[6]); _ws.RProj = A(sizes[7]); _ws.RFeats = A(sizes[8]);
        _ws.DY = A(sizes[9]); _ws.DH = A(sizes[10]); _ws.DText = A(sizes[11]);
        _ws.DCPre = A(sizes[12]); _ws.DTextPre = A(sizes[13]); _ws.DQ = A(sizes[14]);
        _ws.DK = A(sizes[15]); _ws.DV = A(sizes[16]); _ws.DAttn = A(sizes[17]); _ws.DMrte = A(sizes[18]);
        _ws.DBridge = A(sizes[19]); _ws.DUp = A(sizes[20]); _ws.DX = A(sizes[21]); _ws.DOut = A(sizes[22]);
        _ws.DActs = A(sizes[23]); _ws.DXIn = A(sizes[24]); _ws.DRs = A(sizes[25]);
        _ws.DG = A(sizes[26]); _ws.DGRaw = A(sizes[27]); _ws.DGe = A(sizes[28]);
        _ws.DConvTmp = A(sizes[29]); _ws.DPadded = A(sizes[30]);
        _ws.TQ = A(sizes[31]); _ws.TK = A(sizes[32]); _ws.TV = A(sizes[33]); _ws.TAttn = A(sizes[34]);
        _ws.TY = A(sizes[35]); _ws.TNorm = A(sizes[36]); _ws.TFF = A(sizes[37]);
        _wsKey = key;
    }

    private static VulkanBufferSlice Sub(VulkanBufferSlice s, ulong elemOffset, ulong elemCount)
        => new(s.Buffer, s.Offset + elemOffset * 4UL, elemCount * 4UL);

    private static void DownloadFloats(VulkanBufferSlice slice, float[] dst)
        => slice.Buffer.Download(MemoryMarshal.AsBytes(dst.AsSpan()), slice.Offset);

    private static void RecordConv(VulkanGraphRecorder rec, ConvW conv, VulkanBufferSlice input, VulkanBufferSlice output,
        VulkanBufferSlice convTmp, VulkanBufferSlice padded, uint frames, float leakySlope = 1f,
        VulkanActivation activation = VulkanActivation.None, float param = 0f)
    {
        if ((activation == VulkanActivation.None || activation == VulkanActivation.LeakyRelu) &&
            conv.InC % 4 == 0 && conv.OutC % 4 == 0)
        {
            float slope = conv.Kernel == 1 ? 1f : leakySlope;
            VulkanVocoderOps.ConvGemm(rec, input, conv.Weight, conv.Bias, conv.Bias, output,
                frames, (uint)conv.InC, (uint)conv.OutC, (uint)conv.Kernel, (uint)conv.Dilation,
                (uint)conv.Pad, (uint)(conv.TapStrideBytes / 4), addResidual: false, slope, activation, param);
            return;
        }
        if (conv.Kernel == 1)
        {
            VulkanCfmOps.GemmF32(rec, input, conv.Tap(0), convTmp, frames, (uint)conv.OutC, (uint)conv.InC);
        }
        else
        {
            VulkanVocoderOps.PadTime(rec, input, padded, frames, (uint)conv.InC, (uint)conv.Pad, leakySlope);
            for (int k = 0; k < conv.Kernel; k++)
                VulkanVocoderOps.GemmOffsetAcc(rec, padded, conv.Tap(k), convTmp,
                    frames, (uint)conv.OutC, (uint)conv.InC, (uint)(k * conv.Dilation), k > 0);
        }
        VulkanCfmOps.BiasAct(rec, convTmp, conv.Bias, output, frames, (uint)conv.OutC, activation, param);
    }

    private void RecordConformer(VulkanGraphRecorder rec, ConformerW enc, VulkanBufferSlice x, uint frames)
    {
        uint count = checked(frames * Hidden);
        float scale = 1f / MathF.Sqrt(HeadDim);
        foreach (var layer in enc.Layers)
        {
            // Attention: Q/K/V k1 convs, relative-position attention, O conv, residual add.
            RecordConv(rec, layer.Q, x, _ws.TQ, _ws.DConvTmp, _ws.DPadded, frames);
            RecordConv(rec, layer.K, x, _ws.TK, _ws.DConvTmp, _ws.DPadded, frames);
            RecordConv(rec, layer.V, x, _ws.TV, _ws.DConvTmp, _ws.DPadded, frames);
            VulkanEncpOps.Attention(rec, _ws.TQ, _ws.TK, _ws.TV, _ws.TAttn, layer.RelK, layer.RelV,
                frames, frames, HeadDim, Hidden, Heads, Window, scale);
            RecordConv(rec, layer.O, _ws.TAttn, _ws.TY, _ws.DConvTmp, _ws.DPadded, frames);
            VulkanVocoderOps.AddInPlace(rec, x, _ws.TY, count);
            VulkanCfmOps.LayerNorm(rec, x, layer.Norm1G, layer.Norm1B, _ws.TNorm, frames, Hidden, 1e-6f);

            // FFN: conv1 k3 192->768 + ReLU, conv2 k3 768->192, residual + LayerNorm2.
            RecordConv(rec, layer.Ffn1, _ws.TNorm, _ws.TFF, _ws.DConvTmp, _ws.DPadded, frames,
                1f, VulkanActivation.LeakyRelu, 0f);
            RecordConv(rec, layer.Ffn2, _ws.TFF, _ws.TY, _ws.DConvTmp, _ws.DPadded, frames);
            VulkanVocoderOps.AddInPlace(rec, _ws.TNorm, _ws.TY, count);
            VulkanCfmOps.LayerNorm(rec, _ws.TNorm, layer.Norm2G, layer.Norm2B, x, frames, Hidden, 1e-6f);
        }
    }

    private float[] RefEncode(float[] referSpec, int frames, int maxCodes, int maxPhones,
        CancellationToken cancellationToken, BatchPriority priority)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var specTM = new float[frames * 704];
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < 704; c++)
                specTM[t * 704 + c] = referSpec[c * frames + t];
        var feats = new float[frames * 512];

        var ctx = _runtime.Context;
        lock (_modelLock)
        {
            EnsureWorkspace(frames, maxCodes, maxPhones);
            _staging.Begin(Align256((ulong)specTM.Length * 4UL), Align256(checked((ulong)frames * 512UL * 4UL)));
            _staging.StageUpload(_ws.RSpec, MemoryMarshal.AsBytes(specTM.AsSpan()));

            _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
            {
                _staging.FlushUploads(rec);
                uint uT = (uint)frames;
                // spectral MLP: 704 -> 128 + Mish, 128 -> 128 + Mish
                VulkanCfmOps.GemmF32(rec, _ws.RSpec, _refW0.Tap(0), _ws.DConvTmp, uT, 128, 704);
                VulkanEncpOps.MishBias(rec, _ws.DConvTmp, _refW0.Bias, _ws.RH, uT, 128);
                VulkanCfmOps.GemmF32(rec, _ws.RH, _refW3.Tap(0), _ws.DConvTmp, uT, 128, 128);
                VulkanEncpOps.MishBias(rec, _ws.DConvTmp, _refW3.Bias, _ws.RH, uT, 128);
                // temporal Conv1dGLU x2 (k5 pad2)
                RecordConv(rec, _refTemporal0, _ws.RH, _ws.RTmp, _ws.DConvTmp, _ws.DPadded, uT);
                VulkanEncpOps.GluAdd(rec, _ws.RTmp, _ws.RH, uT, 128);
                RecordConv(rec, _refTemporal1, _ws.RH, _ws.RTmp, _ws.DConvTmp, _ws.DPadded, uT);
                VulkanEncpOps.GluAdd(rec, _ws.RTmp, _ws.RH, uT, 128);
                // self-attention: 2 heads x 64, temperature sqrt(128)
                RecordConv(rec, _refWq, _ws.RH, _ws.RQ, _ws.DConvTmp, _ws.DPadded, uT);
                RecordConv(rec, _refWk, _ws.RH, _ws.RK, _ws.DConvTmp, _ws.DPadded, uT);
                RecordConv(rec, _refWv, _ws.RH, _ws.RV, _ws.DConvTmp, _ws.DPadded, uT);
                VulkanEncpOps.Attention(rec, _ws.RQ, _ws.RK, _ws.RV, _ws.RAttn, _ws.DGe, _ws.DGe,
                    uT, uT, 64, 128, 2, 0, 1f / MathF.Sqrt(128f));
                RecordConv(rec, _refWfc, _ws.RAttn, _ws.RProj, _ws.DConvTmp, _ws.DPadded, uT);
                VulkanVocoderOps.AddInPlace(rec, _ws.RH, _ws.RProj, checked(uT * 128));
                // fc 128 -> 512 and temporal average pool
                VulkanCfmOps.GemmF32(rec, _ws.RH, _refWout.Tap(0), _ws.DConvTmp, uT, 512, 128);
                VulkanCfmOps.BiasAct(rec, _ws.DConvTmp, _refWout.Bias, _ws.RFeats, uT, 512);
                _staging.Download(rec, _ws.RFeats, frames * 512 * 4);
            });

            _staging.ReadDownload(MemoryMarshal.AsBytes(feats.AsSpan()));
        }

        var geSum = new double[512];
        for (int t = 0; t < frames; t++)
        {
            int off = t * 512;
            for (int c = 0; c < 512; c++) geSum[c] += feats[off + c];
        }
        double inv = 1.0 / frames;
        var ge = new float[512];
        for (int c = 0; c < 512; c++) ge[c] = (float)(geSum[c] * inv);
        return ge;
    }

    private float[] DecodeEncp(long[] codes, long[] phones, float[] ge, int refFrames, int maxCodes, int maxPhones,
        CancellationToken cancellationToken, BatchPriority priority)
        => DecodeEncpSlice(codes, phones, ge, refFrames, maxCodes, maxPhones,
            sliceStart: 0, sliceFrames: checked(codes.Length * 4), targetCtx: null,
            cancellationToken, priority);

    private float[] DecodeEncpSlice(
        long[] codes, long[] phones, float[]? ge, int refFrames, int maxCodes, int maxPhones,
        int sliceStart, int sliceFrames, VulkanTargetContext? targetCtx,
        CancellationToken cancellationToken, BatchPriority priority)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int codeFrames = codes.Length;
        int frames2 = checked(codeFrames * 2);
        int outFrames = checked(codeFrames * 4);
        int phoneFrames = phones.Length;
        V5EncpSlicing.ValidateSlice(outFrames, sliceStart, sliceFrames);

        int wnStart = Math.Max(0, sliceStart - _wnHaloFrames);
        int wnEnd = Math.Min(outFrames, sliceStart + sliceFrames + _wnHaloFrames);
        int wnFrames = wnEnd - wnStart;
        int projOffset = sliceStart - wnStart;

        // Quantizer decode (codebook gather + nearest x2) on CPU; tiny (codes ~ tens..hundreds).
        var qTM = new float[frames2 * 768];
        for (int t = 0; t < codeFrames; t++)
        {
            long id = codes[t];
            if (id < 0 || id >= 1024) throw new ArgumentException($"semantic code out of range: {id}");
            int src = (int)id * 768;
            int row0 = (2 * t) * 768;
            int row1 = (2 * t + 1) * 768;
            Array.Copy(_codebook, src, qTM, row0, 768);
            Array.Copy(_codebook, src, qTM, row1, 768);
        }
        float[]? textTM = null;
        if (targetCtx == null)
        {
            textTM = new float[phoneFrames * Hidden];
            for (int p = 0; p < phoneFrames; p++)
            {
                long id = phones[p];
                if (id < 0 || id >= 732) throw new ArgumentException($"phone id out of range: {id}");
                Array.Copy(_textEmbedding, (int)id * Hidden, textTM, p * Hidden, Hidden);
            }
        }
        var tm = new float[checked(sliceFrames * 512)];
        int downloadBytes = checked(sliceFrames * 512 * 4);

        lock (_modelLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5Encp));
            if (targetCtx != null && targetCtx.IsDisposed)
                throw new ObjectDisposedException(nameof(IV5EncpTargetContext));

            EnsureWorkspace(refFrames, maxCodes, maxPhones);
            ulong upReserve = targetCtx != null
                ? Align256((ulong)qTM.Length * 4UL)
                : Align256((ulong)qTM.Length * 4UL) + Align256((ulong)textTM!.Length * 4UL) + Align256((ulong)ge!.Length * 4UL);
            ulong dlReserve = Align256((ulong)downloadBytes);
            _staging.Begin(upReserve, dlReserve);
            _staging.StageUpload(_ws.DY, MemoryMarshal.AsBytes(qTM.AsSpan()));
            if (targetCtx == null)
            {
                _staging.StageUpload(_ws.DText, MemoryMarshal.AsBytes(textTM!.AsSpan()));
                _staging.StageUpload(_ws.DGe, MemoryMarshal.AsBytes(ge!.AsSpan()));
            }

            _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
            {
                _staging.FlushUploads(rec);
                uint uF2 = (uint)frames2;
                uint uP = (uint)phoneFrames;
                uint uWn = (uint)wnFrames;
                uint uSlice = (uint)sliceFrames;

                VulkanBufferSlice dGe, dG, dK, dV;
                if (targetCtx != null)
                {
                    dGe = targetCtx.DGe;
                    dG = targetCtx.DG;
                    dK = targetCtx.DK;
                    dV = targetCtx.DV;
                }
                else
                {
                    dGe = _ws.DGe;
                    dG = _ws.DG;
                    dK = _ws.DK;
                    dV = _ws.DV;

                    // WaveNet conditioning g = cond_layer(ge): [1,512] -> [8192]
                    VulkanCfmOps.GemmF32(rec, dGe, _wnCond.Tap(0), _ws.DGRaw, 1, 8192, 512);
                    VulkanCfmOps.BiasAct(rec, _ws.DGRaw, _wnCond.Bias, dG, 1, 8192);
                }

                // ssl_proj: 768 -> 192
                RecordConv(rec, _sslProj, _ws.DY, _ws.DH, _ws.DConvTmp, _ws.DPadded, uF2);
                RecordConformer(rec, _encSsl, _ws.DH, uF2);
                if (targetCtx == null)
                {
                    RecordConformer(rec, _encText, _ws.DText, uP);
                    Interlocked.Increment(ref _textEncoderInvocations);
                }

                // MRTE: c_pre, (cached or computed text_pre/K/V), cross-attention Q/K/V, attention, O + c_pre + ge, c_post
                RecordConv(rec, _cPre, _ws.DH, _ws.DCPre, _ws.DConvTmp, _ws.DPadded, uF2);
                RecordConv(rec, _crossQ, _ws.DCPre, _ws.DQ, _ws.DConvTmp, _ws.DPadded, uF2);
                if (targetCtx == null)
                {
                    RecordConv(rec, _textPre, _ws.DText, _ws.DTextPre, _ws.DConvTmp, _ws.DPadded, uP);
                    RecordConv(rec, _crossK, _ws.DTextPre, dK, _ws.DConvTmp, _ws.DPadded, uP);
                    RecordConv(rec, _crossV, _ws.DTextPre, dV, _ws.DConvTmp, _ws.DPadded, uP);
                }
                VulkanEncpOps.Attention(rec, _ws.DQ, dK, dV, _ws.DAttn, dGe, dGe,
                    uF2, uP, MrteHeadDim, MrteHidden, MrteHeads, 0, 1f / MathF.Sqrt(MrteHeadDim));
                RecordConv(rec, _crossO, _ws.DAttn, _ws.DBridge, _ws.DConvTmp, _ws.DPadded, uF2);
                VulkanCfmOps.CfmResidualBias(rec, _ws.DBridge, _ws.DCPre, dGe, _ws.DMrte, uF2 * 512, 512);
                RecordConv(rec, _cPost, _ws.DMrte, _ws.DH, _ws.DConvTmp, _ws.DPadded, uF2);
                RecordConformer(rec, _enc2, _ws.DH, uF2);

                // bridge 192 -> 512 + LeakyReLU(0.01), nearest x2 upsample
                RecordConv(rec, _bridge, _ws.DH, _ws.DBridge, _ws.DConvTmp, _ws.DPadded, uF2,
                    1f, VulkanActivation.LeakyRelu, 0.01f);
                VulkanEncpOps.Upsample2(rec, _ws.DBridge, _ws.DUp, uF2, 512);

                // WaveNet wns1 over exact [wnStart .. wnEnd) slice (16-frame halo on each side),
                // then project & download only [sliceStart .. sliceStart + sliceFrames).
                var wnIn = Sub(_ws.DUp, (ulong)wnStart * 512UL, (ulong)wnFrames * 512UL);
                RecordConv(rec, _wnPre, wnIn, _ws.DX, _ws.DConvTmp, _ws.DPadded, uWn);
                VulkanEncpOps.Fill(rec, _ws.DOut, checked(uWn * 512u), 0f);
                for (int i = 0; i < WnLayers; i++)
                {
                    RecordConv(rec, _wnIn[i], _ws.DX, _ws.DXIn, _ws.DConvTmp, _ws.DPadded, uWn);
                    var gt = Sub(dG, (ulong)(i * 1024), 512);
                    var gs = Sub(dG, (ulong)(i * 1024 + 512), 512);
                    VulkanEncpOps.WnGate(rec, _ws.DXIn, gt, gs, _ws.DActs, uWn);
                    RecordConv(rec, _wnResSkip[i], _ws.DActs, _ws.DRs, _ws.DConvTmp, _ws.DPadded, uWn);
                    if (i < WnLayers - 1)
                        VulkanEncpOps.WnAddSplit(rec, _ws.DX, _ws.DOut, _ws.DRs, checked(uWn * 512u));
                    else
                        VulkanVocoderOps.AddInPlace(rec, _ws.DOut, _ws.DRs, checked(uWn * 512u));
                }
                var projIn = Sub(_ws.DOut, (ulong)projOffset * 512UL, (ulong)sliceFrames * 512UL);
                RecordConv(rec, _wnProj, projIn, _ws.DUp, _ws.DConvTmp, _ws.DPadded, uSlice);
                _staging.Download(rec, _ws.DUp, downloadBytes);
                Volatile.Write(ref _lastDecodeDownloadBytes, downloadBytes);
            });

            _staging.ReadDownload(MemoryMarshal.AsBytes(tm.AsSpan()));
            if (_workspace.Trim(WorkspaceTrimTargetBytes, WorkspaceHighWaterThresholdBytes))
                _wsKey = default;
        }

        var result = new float[checked(512 * sliceFrames)];
        for (int t = 0; t < sliceFrames; t++)
        {
            int src = t * 512;
            for (int c = 0; c < 512; c++) result[c * sliceFrames + t] = tm[src + c];
        }
        return result;
    }

    public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen)
        => Compute(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey: null, default, BatchPriority.Normal);

    public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey)
        => Compute(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey, default, BatchPriority.Normal);

    public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey,
        CancellationToken cancellationToken,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ValidateInputs(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen);

        int maxCodes = Math.Max(promptSemantic.Length, targetSemantic.Length);
        int maxPhones = Math.Max(promptPhones.Length, targetPhones.Length);

        V5PromptKey promptKey = ResolvePromptKey(cacheKey, promptSemantic, promptPhones, referSpec, referSpecLen);
        _cache.TryGetPrompt(promptKey, out var ge, out var feaRef);
        bool refHit = ge != null;
        bool feaRefHit = feaRef != null;
        if (ge == null) ge = RefEncode(referSpec, referSpecLen, maxCodes, maxPhones, cancellationToken, priority);
        if (feaRef == null) feaRef = DecodeEncp(promptSemantic, promptPhones, ge, referSpecLen, maxCodes, maxPhones, cancellationToken, priority);
        if (!refHit || !feaRefHit)
            _cache.SetPrompt(promptKey, ge, feaRef);

        bool targetMatchesPrompt = TargetMatchesPrompt(targetSemantic, targetPhones, promptSemantic, promptPhones);
        var feaTodo = targetMatchesPrompt
            ? (float[])feaRef.Clone()
            : DecodeEncp(targetSemantic, targetPhones, ge, referSpecLen, maxCodes, maxPhones, cancellationToken, priority);
        return ((float[])feaRef.Clone(), promptSemantic.Length * 4, feaTodo, targetSemantic.Length * 4, (float[])ge.Clone());
    }

    public (float[] FeaRef, int FeaRefFrames) ComputeReference(
        long[] promptSemantic, long[] promptPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null)
        => ComputeReference(promptSemantic, promptPhones, referSpec, referSpecLen, cacheKey, default, BatchPriority.Normal);

    public (float[] FeaRef, int FeaRefFrames) ComputeReference(
        long[] promptSemantic, long[] promptPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey,
        CancellationToken cancellationToken,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ValidateInputs(promptSemantic, promptPhones, promptSemantic, promptPhones, referSpec, referSpecLen);

        int maxCodes = promptSemantic.Length;
        int maxPhones = promptPhones.Length;

        V5PromptKey promptKey = ResolvePromptKey(cacheKey, promptSemantic, promptPhones, referSpec, referSpecLen);
        _cache.TryGetPrompt(promptKey, out var ge, out var feaRef);
        bool refHit = ge != null;
        bool feaRefHit = feaRef != null;
        if (ge == null) ge = RefEncode(referSpec, referSpecLen, maxCodes, maxPhones, cancellationToken, priority);
        if (feaRef == null) feaRef = DecodeEncp(promptSemantic, promptPhones, ge, referSpecLen, maxCodes, maxPhones, cancellationToken, priority);
        if (!refHit || !feaRefHit)
            _cache.SetPrompt(promptKey, ge, feaRef);

        return ((float[])feaRef.Clone(), promptSemantic.Length * 4);
    }

    public (float[] FeaTodo, int FeaTodoFrames) ComputeTarget(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null)
        => ComputeTarget(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey, default, BatchPriority.Normal);

    public (float[] FeaTodo, int FeaTodoFrames) ComputeTarget(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey,
        CancellationToken cancellationToken,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ValidateInputs(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen);

        int maxCodes = Math.Max(promptSemantic.Length, targetSemantic.Length);
        int maxPhones = Math.Max(promptPhones.Length, targetPhones.Length);

        V5RefSpecKey refKey = ResolveRefSpecKey(cacheKey, referSpec, referSpecLen);
        if (!_cache.TryGetGe(refKey, out var ge) || ge == null)
        {
            ge = RefEncode(referSpec, referSpecLen, maxCodes, maxPhones, cancellationToken, priority);
            _cache.SetGe(refKey, ge);
        }

        if (TargetMatchesPrompt(targetSemantic, targetPhones, promptSemantic, promptPhones))
        {
            V5PromptKey promptKey = ResolvePromptKey(cacheKey, promptSemantic, promptPhones, referSpec, referSpecLen, refKey);
            if (_cache.TryGetFeaRef(promptKey, out var cachedFeaRef) && cachedFeaRef != null)
                return ((float[])cachedFeaRef.Clone(), targetSemantic.Length * 4);
        }

        var feaTodo = DecodeEncp(targetSemantic, targetPhones, ge, referSpecLen, maxCodes, maxPhones, cancellationToken, priority);
        return (feaTodo, targetSemantic.Length * 4);
    }

    public IV5EncpTargetContext? PrepareTargetContext(
        long[] promptSemantic, long[] promptPhones,
        long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ValidateInputs(promptSemantic, promptPhones, promptSemantic, targetPhones, referSpec, referSpecLen);

        int phoneFrames = targetPhones.Length;
        V5RefSpecKey refKey = ResolveRefSpecKey(cacheKey, referSpec, referSpecLen);
        if (!_cache.TryGetGe(refKey, out var ge) || ge == null)
        {
            ge = RefEncode(referSpec, referSpecLen, promptSemantic.Length, Math.Max(promptPhones.Length, phoneFrames),
                cancellationToken, priority);
            _cache.SetGe(refKey, ge);
        }

        cancellationToken.ThrowIfCancellationRequested();
        var textTM = new float[checked(phoneFrames * Hidden)];
        for (int p = 0; p < phoneFrames; p++)
        {
            long id = targetPhones[p];
            if (id < 0 || id >= 732) throw new ArgumentException($"phone id out of range: {id}");
            Array.Copy(_textEmbedding, (int)id * Hidden, textTM, p * Hidden, Hidden);
        }

        ulong sizeGe = Align256(512UL * 4UL);
        ulong sizeG = Align256(8192UL * 4UL);
        ulong sizeKV = Align256(checked((ulong)phoneFrames * (ulong)MrteHidden * 4UL));
        ulong totalBytes = checked(sizeGe + sizeG + sizeKV * 2UL);

        var buffer = _runtime.Context.CreateBuffer(
            totalBytes,
            VkBufferUsageFlags.StorageBuffer | VkBufferUsageFlags.TransferDst | VkBufferUsageFlags.TransferSrc,
            VkMemoryPropertyFlags.DeviceLocal);

        try
        {
            var dGe = new VulkanBufferSlice(buffer, 0UL, 512UL * 4UL);
            var dG = new VulkanBufferSlice(buffer, sizeGe, 8192UL * 4UL);
            var dK = new VulkanBufferSlice(buffer, sizeGe + sizeG, checked((ulong)phoneFrames * (ulong)MrteHidden * 4UL));
            var dV = new VulkanBufferSlice(buffer, sizeGe + sizeG + sizeKV, checked((ulong)phoneFrames * (ulong)MrteHidden * 4UL));

            lock (_modelLock)
            {
                if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5Encp));

                int wsRef = Math.Max(referSpecLen, _wsKey.RefFrames);
                int wsCodes = Math.Max(promptSemantic.Length, _wsKey.MaxCodes);
                int wsPhones = Math.Max(phoneFrames, _wsKey.MaxPhones);
                EnsureWorkspace(wsRef, wsCodes, wsPhones);

                ulong upReserve = Align256((ulong)textTM.Length * 4UL) + Align256((ulong)ge.Length * 4UL);
                _staging.Begin(upReserve, 0UL);
                _staging.StageUpload(_ws.DText, MemoryMarshal.AsBytes(textTM.AsSpan()));
                _staging.StageUpload(dGe, MemoryMarshal.AsBytes(ge.AsSpan()));

                _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
                {
                    _staging.FlushUploads(rec);
                    uint uP = (uint)phoneFrames;

                    // Precompute WaveNet conditioning g = cond_layer(ge) -> dG
                    VulkanCfmOps.GemmF32(rec, dGe, _wnCond.Tap(0), _ws.DGRaw, 1, 8192, 512);
                    VulkanCfmOps.BiasAct(rec, _ws.DGRaw, _wnCond.Bias, dG, 1, 8192);

                    // Precompute 6-layer text encoder + MRTE text_pre + K/V -> GPU-resident dK, dV
                    RecordConformer(rec, _encText, _ws.DText, uP);
                    Interlocked.Increment(ref _textEncoderInvocations);
                    RecordConv(rec, _textPre, _ws.DText, _ws.DTextPre, _ws.DConvTmp, _ws.DPadded, uP);
                    RecordConv(rec, _crossK, _ws.DTextPre, dK, _ws.DConvTmp, _ws.DPadded, uP);
                    RecordConv(rec, _crossV, _ws.DTextPre, dV, _ws.DConvTmp, _ws.DPadded, uP);
                });

                if (_workspace.Trim(WorkspaceTrimTargetBytes, WorkspaceHighWaterThresholdBytes))
                    _wsKey = default;

                var ctx = new VulkanTargetContext(this, refKey, phoneFrames, buffer, dGe, dG, dK, dV);
                _activeTargetContexts.Add(ctx);
                return ctx;
            }
        }
        catch
        {
            try { buffer.Dispose(); } catch { }
            throw;
        }
    }

    public (float[] FeaTodoSlice, int SliceFrames, int TotalFrames) ComputeTargetSlice(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        int sliceStart, int sliceFrames,
        V5PromptKey? cacheKey = null,
        IV5EncpTargetContext? targetContext = null,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ValidateInputs(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen);
        int totalFrames = checked(targetSemantic.Length * 4);
        V5EncpSlicing.ValidateSlice(totalFrames, sliceStart, sliceFrames);

        VulkanTargetContext? ctx = null;
        if (targetContext != null)
        {
            if (targetContext is VulkanTargetContext typed && ReferenceEquals(typed.Owner, this))
            {
                if (typed.IsDisposed)
                    throw new ObjectDisposedException(nameof(IV5EncpTargetContext));
                if (typed.PhoneFrames == targetPhones.Length)
                    ctx = typed;
            }
        }

        int maxCodes = Math.Max(promptSemantic.Length, targetSemantic.Length);
        int maxPhones = Math.Max(promptPhones.Length, targetPhones.Length);

        V5RefSpecKey refKey = ResolveRefSpecKey(cacheKey, referSpec, referSpecLen);
        float[]? ge = null;
        if (ctx != null && ctx.RefKey != refKey)
            ctx = null;

        if (ctx == null)
        {
            if (!_cache.TryGetGe(refKey, out ge) || ge == null)
            {
                ge = RefEncode(referSpec, referSpecLen, maxCodes, maxPhones, cancellationToken, priority);
                _cache.SetGe(refKey, ge);
            }
        }

        if (TargetMatchesPrompt(targetSemantic, targetPhones, promptSemantic, promptPhones))
        {
            V5PromptKey promptKey = ResolvePromptKey(cacheKey, promptSemantic, promptPhones, referSpec, referSpecLen, refKey);
            if (_cache.TryGetFeaRef(promptKey, out var cachedFeaRef) && cachedFeaRef != null)
            {
                Volatile.Write(ref _lastDecodeDownloadBytes, 0);
                return V5EncpSlicing.SliceFeaTodo(cachedFeaRef, totalFrames, sliceStart, sliceFrames, cloneFullSlice: true);
            }
        }

        var feaSlice = DecodeEncpSlice(
            targetSemantic, targetPhones, ge, referSpecLen, maxCodes, maxPhones,
            sliceStart, sliceFrames, ctx, cancellationToken, priority);
        return (feaSlice, sliceFrames, totalFrames);
    }

    private void ValidateInputs(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5Encp));
        if (promptSemantic.Length == 0) throw new ArgumentException("prompt semantic codes empty");
        if (targetSemantic.Length == 0) throw new ArgumentException("target semantic codes empty");
        if (promptPhones.Length == 0 || targetPhones.Length == 0) throw new ArgumentException("phones empty");
        if (referSpecLen <= 0) throw new ArgumentException("referSpecLen must be positive");
        if (referSpec.Length < 1025 * referSpecLen)
            throw new ArgumentException("referSpec too short for 1025 channels");
    }

    private static V5RefSpecKey ResolveRefSpecKey(V5PromptKey? cacheKey, float[] referSpec, int referSpecLen)
    {
        if (cacheKey is { } k && k.RefSpecKey.ReferSpecLen == referSpecLen)
            return k.RefSpecKey;
        return V5RefSpecKey.Compute(referSpec, referSpecLen);
    }

    private static V5PromptKey ResolvePromptKey(
        V5PromptKey? cacheKey,
        long[] promptSemantic, long[] promptPhones,
        float[] referSpec, int referSpecLen,
        V5RefSpecKey? precomputedRefKey = null)
    {
        if (cacheKey is { } k &&
            k.RefSpecKey.ReferSpecLen == referSpecLen &&
            k.PromptSemanticLen == promptSemantic.Length &&
            k.PromptPhonesLen == promptPhones.Length)
        {
            return k;
        }
        var refKey = precomputedRefKey ?? V5RefSpecKey.Compute(referSpec, referSpecLen);
        return V5PromptKey.Compute(refKey, promptSemantic, promptPhones);
    }

    private static bool TargetMatchesPrompt(
        long[] targetSemantic, long[] targetPhones,
        long[] promptSemantic, long[] promptPhones)
        => (ReferenceEquals(targetSemantic, promptSemantic) || targetSemantic.AsSpan().SequenceEqual(promptSemantic.AsSpan())) &&
           (ReferenceEquals(targetPhones, promptPhones) || targetPhones.AsSpan().SequenceEqual(promptPhones.AsSpan()));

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
            _wsKey = default;
            return true;
        }
        return false;
    }

    public void Dispose()
    {
        if (_disposed) return;
        lock (_modelLock)
        {
            if (_disposed) return;
            _disposed = true;
            if (_activeTargetContexts != null)
            {
                foreach (var ctx in _activeTargetContexts)
                    ctx.DisposeLocked();
                _activeTargetContexts.Clear();
            }
        }
        try { _staging.Dispose(); } catch { }
        try { _workspace.Dispose(); } catch { }
        try { _weights.Dispose(); } catch { }
        if (_ownsRuntime) _runtime.Dispose();
    }
}

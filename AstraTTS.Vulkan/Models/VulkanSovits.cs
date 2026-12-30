using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Vulkan (F32) implementation of v2ProPlus SoVITS (VITS posterior-free decode path):
/// MelStyleEncoder ref_enc + sv_emb/PReLU/ge_to512, codebook + enc_p (Conformer SSL/text/encoder2
/// + MRTE), 4-block ResidualCouplingBlock flow and VITS Generator decoder (32 kHz).
/// All activations are time-major [frames, channels] on GPU.
/// </summary>
public sealed class VulkanSovits : ISovits, IVulkanMemoryTracked, IDisposable
{
    private const int Hidden = 192;
    private const int Heads = 2;
    private const int HeadDim = 96;
    private const int Window = 4;
    private const int MrteHidden = 512;
    private const int MrteHeads = 4;
    private const int MrteHeadDim = 128;
    private const int FlowHidden = 192;
    private const int FlowLayers = 4;
    private const int Gin = 1024;
    private const int RefStyleDim = 1024;
    private const int SvDim = 20480;
    private const int DecChannels = 768;
    private const int TextVocab = 732;
    private const int SamplesPerCode = 1280;

    private static readonly int[] Rates = [10, 8, 2, 2, 2];
    private static readonly int[] UpKernels = [20, 16, 8, 2, 2];
    private static readonly int[] Dilations = [1, 3, 5];

    private sealed class ConvW
    {
        public required VulkanBufferSlice Weight;
        public required VulkanBufferSlice Bias;
        public int InC, OutC, Kernel, Dilation, Pad, TapStrideBytes;

        public VulkanBufferSlice Tap(int k)
            => new(Weight.Buffer, Weight.Offset + (ulong)k * (ulong)TapStrideBytes,
                   (ulong)InC * (ulong)OutC * 4UL);
    }

    private sealed class UpW
    {
        public required VulkanBufferSlice Weight;
        public required VulkanBufferSlice Bias;
        public int InC, OutC, Rate, Kernel, Pad, Taps;
    }

    private sealed class ResBlockW
    {
        public required ConvW[] Conv1;
        public required ConvW[] Conv2;
    }

    private sealed class FlowW
    {
        public required ConvW Pre, Post, Cond;
        public required ConvW[] InLayers;
        public required ConvW[] ResSkip;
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

    private readonly VulkanRuntime _runtime;
    internal object ExecutionLock => _runtime.ExecutionLock;
    private readonly bool _ownsRuntime;
    private readonly object _modelLock = new();
    private readonly VulkanArena _weights;
    private readonly VulkanArena _workspace;
    private readonly VulkanGraphRecorder _recorder;
    private readonly VulkanStaging _staging;

    // CPU-side tensors (codebook/text/speaker embedding).
    private readonly float[] _codebook;
    private readonly float[] _textEmbedding;
    private readonly float[] _svWeight;
    private readonly float[] _svBias;
    private readonly float[] _preluSlope;
    private readonly float[] _geTo512Weight;
    private readonly float[] _geTo512Bias;

    // Reference encoder weights.
    private readonly ConvW _refW0, _refW3, _refWq, _refWk, _refWv, _refWfc, _refWout;
    private readonly ConvW _refTemporal0, _refTemporal1;

    // enc_p weights.
    private readonly ConvW _sslProj;
    private readonly ConformerW _encoderSsl, _encoderText, _encoder2;
    private readonly ConvW _cPre, _textPre, _crossQ, _crossK, _crossV, _crossO, _cPost;
    private readonly ConvW _proj;

    // flow weights.
    private readonly FlowW[] _flows = new FlowW[4];

    // decoder weights.
    private readonly ConvW _decPre, _decCond, _decPost;
    private readonly UpW[] _ups = new UpW[5];
    private readonly ResBlockW[] _resblocks = new ResBlockW[15];

    private readonly object _cacheLock = new();
    private readonly SpeakerGeCache _speakerCache;
    private long[]? _cachedTextSeq;
    private float[]? _cachedTextEnc;

    private bool _disposed;
    private int _belowThresholdStreak;
    private VulkanArenaUploadBatch? _uploadBatch;
    private readonly bool _useSmallConv;
    private readonly bool _useMedConv;
    private readonly bool _timing = Environment.GetEnvironmentVariable("ASTRATTS_SOVITS_TIMING") == "1";

    internal ulong WorkspaceHighWaterThresholdBytes { get; set; } = 192UL << 20;
    internal ulong WorkspaceTrimTargetBytes { get; set; } = 64UL << 20;
    internal ulong? WorkspaceOutlierCeilingBytes { get; set; }
    internal int WorkspaceTrimHysteresisCalls { get; set; } = 8;
    internal int WorkspaceAllocationCount => _workspace.BufferAllocationCount;
    internal ulong WorkspaceCapacityBytes => _workspace.Capacity;
    internal ulong LastDecodeWorkspaceBytes { get; private set; }

    public string ComputeBackend => "Vulkan F32";
    public long DeviceWeightBytes => (long)(_weights.Buffer?.AllocationSize ?? _weights.Capacity);
    public long DeviceWorkspaceBytes => (long)(_workspace.Buffer?.AllocationSize ?? _workspace.Capacity);
    internal SpeakerGeCache SpeakerCache => _speakerCache;

    public static VulkanSovits Load(string path, VulkanRuntime runtime, int? speakerCacheCapacity = null)
    {
        var tensors = SafeTensorFile.LoadSovits(path);
        return new VulkanSovits(tensors, runtime, ownsRuntime: false, speakerCacheCapacity);
    }

    public static VulkanSovits Load(string path, int? speakerCacheCapacity = null)
    {
        var runtime = VulkanRuntime.Create();
        try
        {
            var tensors = SafeTensorFile.LoadSovits(path);
            return new VulkanSovits(tensors, runtime, ownsRuntime: true, speakerCacheCapacity);
        }
        catch
        {
            runtime.Dispose();
            throw;
        }
    }

    private static float[] Get(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var st))
            throw new InvalidDataException($"sovits bundle missing tensor {name}");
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

    private ConvW UploadConv(Dictionary<string, SafeTensor> t, string prefix, int dilation = 1)
    {
        if (!t.TryGetValue(prefix + ".weight", out var w) || !t.TryGetValue(prefix + ".bias", out var b))
            throw new InvalidDataException($"Missing sovits tensor: {prefix}");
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

    private ConvW UploadLinearRaw(Dictionary<string, SafeTensor> t, string weightName, string biasName, int inC, int outC)
    {
        var w = Get(t, weightName, inC, outC);
        var b = Get(t, biasName, outC);
        return new ConvW
        {
            Weight = Upload(w),
            Bias = Upload(b),
            InC = inC,
            OutC = outC,
            Kernel = 1,
            Dilation = 1,
            Pad = 0,
            TapStrideBytes = checked(inC * outC * 4),
        };
    }

    private UpW UploadUp(Dictionary<string, SafeTensor> t, int stage)
    {
        string prefix = $"dec.ups.{stage}";
        if (!t.TryGetValue(prefix + ".weight", out var w) || !t.TryGetValue(prefix + ".bias", out var b))
            throw new InvalidDataException($"Missing sovits tensor: {prefix}");
        if (w.Shape.Length != 3) throw new InvalidDataException($"{prefix}.weight must rank 3");
        int inC = w.Shape[0], outC = w.Shape[1], kernel = w.Shape[2];
        int rate = Rates[stage];
        int padding = (kernel - rate) / 2;
        if (kernel % rate != 0) throw new InvalidDataException($"{prefix}: kernel {kernel} not divisible by rate {rate}");
        int taps = kernel / rate;
        var packed = new float[checked(rate * taps * inC * outC)];
        for (int phase = 0; phase < rate; phase++)
        {
            int k0 = ((phase + padding) % rate + rate) % rate;
            for (int j = 0; j < taps; j++)
            {
                int k = k0 + j * rate;
                int dstBase = (phase * taps + j) * inC * outC;
                for (int c = 0; c < inC; c++)
                    for (int o = 0; o < outC; o++)
                        packed[dstBase + c * outC + o] = w.Data[(c * outC + o) * kernel + k];
            }
        }
        return new UpW
        {
            Weight = Upload(packed),
            Bias = Upload(b.Data),
            InC = inC,
            OutC = outC,
            Rate = rate,
            Kernel = kernel,
            Pad = padding,
            Taps = taps,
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

    private VulkanSovits(Dictionary<string, SafeTensor> tensors, VulkanRuntime runtime, bool ownsRuntime, int? speakerCacheCapacity = null)
    {
        _runtime = runtime;
        _ownsRuntime = ownsRuntime;
        _speakerCache = new SpeakerGeCache(SpeakerGeCache.ResolveCapacity(speakerCacheCapacity));
        _useSmallConv = runtime.Context.DeviceInfo.MaxComputeSharedMemorySize >= 20 * 1024;
        _useMedConv = runtime.Context.DeviceInfo.MaxComputeSharedMemorySize >= 32 * 1024;
        if (tensors.Count != 543)
            throw new InvalidDataException($"Expected 543 sovits tensors, found {tensors.Count}");
        _weights = new VulkanArena(runtime.Context, "sovits_weights", preserveOnGrow: true, initialCapacity: 320UL << 20);
        _workspace = new VulkanArena(runtime.Context, "sovits_workspace", preserveOnGrow: false);
        _recorder = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
        _staging = new VulkanStaging(runtime.Context);
        try
        {
            using var uploadBatch = _weights.BeginUploadBatch();
            _uploadBatch = uploadBatch;
            try
            {
                _codebook = Get(tensors, "quantizer.vq.layers.0._codebook.embed", 1024, 768);
                _textEmbedding = Get(tensors, "enc_p.text_embedding.weight", TextVocab, Hidden);
                _svWeight = Get(tensors, "sv_emb.weight", Gin, SvDim);
                _svBias = Get(tensors, "sv_emb.bias", Gin);
                _preluSlope = Get(tensors, "prelu.weight", Gin, 1);
                _geTo512Weight = Get(tensors, "ge_to512.weight", Gin, 512);
                _geTo512Bias = Get(tensors, "ge_to512.bias", 512);

                _refW0 = UploadLinearRaw(tensors, "ref_enc.spectral.0.fc.weight", "ref_enc.spectral.0.fc.bias", 704, 128);
                _refW3 = UploadLinearRaw(tensors, "ref_enc.spectral.3.fc.weight", "ref_enc.spectral.3.fc.bias", 128, 128);
                _refTemporal0 = UploadConv(tensors, "ref_enc.temporal.0.conv1.conv");
                _refTemporal1 = UploadConv(tensors, "ref_enc.temporal.1.conv1.conv");
                _refWq = UploadLinearRaw(tensors, "ref_enc.slf_attn.w_qs.weight", "ref_enc.slf_attn.w_qs.bias", 128, 128);
                _refWk = UploadLinearRaw(tensors, "ref_enc.slf_attn.w_ks.weight", "ref_enc.slf_attn.w_ks.bias", 128, 128);
                _refWv = UploadLinearRaw(tensors, "ref_enc.slf_attn.w_vs.weight", "ref_enc.slf_attn.w_vs.bias", 128, 128);
                _refWfc = UploadLinearRaw(tensors, "ref_enc.slf_attn.fc.weight", "ref_enc.slf_attn.fc.bias", 128, 128);
                _refWout = UploadLinearRaw(tensors, "ref_enc.fc.fc.weight", "ref_enc.fc.fc.bias", 128, RefStyleDim);

                _sslProj = UploadConv(tensors, "enc_p.ssl_proj");
                _encoderSsl = UploadConformer(tensors, "enc_p.encoder_ssl", 3);
                _encoderText = UploadConformer(tensors, "enc_p.encoder_text", 6);
                _encoder2 = UploadConformer(tensors, "enc_p.encoder2", 3);
                _cPre = UploadConv(tensors, "enc_p.mrte.c_pre");
                _textPre = UploadConv(tensors, "enc_p.mrte.text_pre");
                _crossQ = UploadConv(tensors, "enc_p.mrte.cross_attention.conv_q");
                _crossK = UploadConv(tensors, "enc_p.mrte.cross_attention.conv_k");
                _crossV = UploadConv(tensors, "enc_p.mrte.cross_attention.conv_v");
                _crossO = UploadConv(tensors, "enc_p.mrte.cross_attention.conv_o");
                _cPost = UploadConv(tensors, "enc_p.mrte.c_post");
                _proj = UploadConv(tensors, "enc_p.proj");

                for (int i = 0; i < 4; i++)
                {
                    string p = $"flow.flows.{i * 2}";
                    var f = new FlowW
                    {
                        Pre = UploadConv(tensors, p + ".pre"),
                        Post = UploadConv(tensors, p + ".post"),
                        Cond = UploadConv(tensors, p + ".enc.cond_layer"),
                        InLayers = new ConvW[FlowLayers],
                        ResSkip = new ConvW[FlowLayers],
                    };
                    for (int l = 0; l < FlowLayers; l++)
                    {
                        f.InLayers[l] = UploadConv(tensors, $"{p}.enc.in_layers.{l}");
                        f.ResSkip[l] = UploadConv(tensors, $"{p}.enc.res_skip_layers.{l}");
                    }
                    _flows[i] = f;
                }

                _decPre = UploadConv(tensors, "dec.conv_pre");
                _decCond = UploadConv(tensors, "dec.cond");
                for (int stage = 0; stage < 5; stage++)
                    _ups[stage] = UploadUp(tensors, stage);
                for (int block = 0; block < 15; block++)
                {
                    var rb = new ResBlockW { Conv1 = new ConvW[3], Conv2 = new ConvW[3] };
                    for (int i = 0; i < 3; i++)
                    {
                        rb.Conv1[i] = UploadConv(tensors, $"dec.resblocks.{block}.convs1.{i}", Dilations[i]);
                        rb.Conv2[i] = UploadConv(tensors, $"dec.resblocks.{block}.convs2.{i}", 1);
                    }
                    _resblocks[block] = rb;
                }
                _decPost = UploadConv(tensors, "dec.conv_post");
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

    private VulkanBufferSlice[] AllocWs(ulong[] elems)
    {
        ulong total = 0;
        foreach (var e in elems) total += Align256(e * 4UL);
        _workspace.EnsureCapacity(total);
        _workspace.Reset();
        var slices = new VulkanBufferSlice[elems.Length];
        for (int i = 0; i < elems.Length; i++)
            slices[i] = _workspace.Allocate(elems[i] * 4UL);
        return slices;
    }

    private (VulkanBufferSlice[] Pinned, VulkanBufferSlice[][] Scratch, ulong TotalBytes) AllocAliasedRegions(
        ulong[] pinnedElems, ulong[][] scratchGroups)
    {
        ulong pinnedBytes = 0;
        for (int i = 0; i < pinnedElems.Length; i++)
            pinnedBytes = checked(pinnedBytes + Align256(checked(pinnedElems[i] * 4UL)));

        ulong maxScratchBytes = 0;
        for (int g = 0; g < scratchGroups.Length; g++)
        {
            ulong groupBytes = 0;
            var grp = scratchGroups[g];
            for (int i = 0; i < grp.Length; i++)
                groupBytes = checked(groupBytes + Align256(checked(grp[i] * 4UL)));
            if (groupBytes > maxScratchBytes) maxScratchBytes = groupBytes;
        }

        ulong totalBytes = checked(pinnedBytes + maxScratchBytes);
        _workspace.EnsureCapacity(totalBytes);
        _workspace.Reset();

        var pinned = new VulkanBufferSlice[pinnedElems.Length];
        for (int i = 0; i < pinnedElems.Length; i++)
            pinned[i] = _workspace.Allocate(checked(pinnedElems[i] * 4UL));

        ulong scratchBase = Align256(_workspace.Used);
        var buf = _workspace.Buffer!;
        var scratch = new VulkanBufferSlice[scratchGroups.Length][];
        for (int g = 0; g < scratchGroups.Length; g++)
        {
            var grp = scratchGroups[g];
            var slices = new VulkanBufferSlice[grp.Length];
            ulong off = scratchBase;
            for (int i = 0; i < grp.Length; i++)
            {
                ulong size = checked(grp[i] * 4UL);
                slices[i] = new VulkanBufferSlice(buf, off, size);
                off = checked(Align256(off + size));
            }
            scratch[g] = slices;
        }
        return (pinned, scratch, totalBytes);
    }

    private static VulkanBufferSlice Sub(VulkanBufferSlice s, ulong elemOffset, ulong elemCount)
        => new(s.Buffer, s.Offset + elemOffset * 4UL, elemCount * 4UL);

    private static void DownloadFloats(VulkanBufferSlice slice, float[] dst)
        => slice.Buffer.Download(MemoryMarshal.AsBytes(dst.AsSpan()), slice.Offset);

    private static void RecordConv(VulkanGraphRecorder rec, ConvW conv, VulkanBufferSlice input, VulkanBufferSlice output,
        VulkanBufferSlice convTmp, VulkanBufferSlice padded, uint frames, float leakySlope = 1f,
        VulkanActivation activation = VulkanActivation.None, float param = 0f)
    {
        if (conv.OutC == 1 && conv.InC <= 24 && conv.Kernel <= 11 && conv.Pad <= 4 &&
            (activation == VulkanActivation.None || activation == VulkanActivation.Tanh))
        {
            VulkanVocoderOps.ConvOut1(rec, input, conv.Weight, conv.Bias, output,
                frames, (uint)conv.InC, (uint)conv.Kernel, (uint)conv.Dilation, (uint)conv.Pad,
                (uint)(conv.TapStrideBytes / 4), (uint)activation, leakySlope);
            return;
        }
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

    private static void RecordConformer(VulkanGraphRecorder rec, ConformerW enc, VulkanBufferSlice x,
        uint frames, VulkanBufferSlice tq, VulkanBufferSlice tk, VulkanBufferSlice tv, VulkanBufferSlice tAttn,
        VulkanBufferSlice ty, VulkanBufferSlice tNorm, VulkanBufferSlice tFf,
        VulkanBufferSlice convTmp, VulkanBufferSlice padded, VulkanBufferSlice dummy)
    {
        uint count = checked(frames * Hidden);
        float scale = 1f / MathF.Sqrt(HeadDim);
        foreach (var layer in enc.Layers)
        {
            RecordConv(rec, layer.Q, x, tq, convTmp, padded, frames);
            RecordConv(rec, layer.K, x, tk, convTmp, padded, frames);
            RecordConv(rec, layer.V, x, tv, convTmp, padded, frames);
            VulkanEncpOps.Attention(rec, tq, tk, tv, tAttn, layer.RelK, layer.RelV,
                frames, frames, HeadDim, Hidden, Heads, Window, scale);
            RecordConv(rec, layer.O, tAttn, ty, convTmp, padded, frames);
            VulkanVocoderOps.AddInPlace(rec, x, ty, count);
            VulkanCfmOps.LayerNorm(rec, x, layer.Norm1G, layer.Norm1B, tNorm, frames, Hidden, 1e-6f);

            RecordConv(rec, layer.Ffn1, tNorm, tFf, convTmp, padded, frames,
                1f, VulkanActivation.LeakyRelu, 0f);
            RecordConv(rec, layer.Ffn2, tFf, ty, convTmp, padded, frames);
            VulkanVocoderOps.AddInPlace(rec, tNorm, ty, count);
            VulkanCfmOps.LayerNorm(rec, tNorm, layer.Norm2G, layer.Norm2B, x, frames, Hidden, 1e-6f);
        }
    }

    private void RecordResBlock(VulkanGraphRecorder rec, ResBlockW block, VulkanBufferSlice input, VulkanBufferSlice output,
        VulkanBufferSlice temp, VulkanBufferSlice resAlt, uint frames, uint channels)
    {
        bool small = channels <= 32u && _useSmallConv;
        bool med = !small && channels <= 48u && _useMedConv;
        for (int i = 0; i < 3; i++)
        {
            // i=0: input -> output (read-only input); i=1: output -> resAlt; i=2: resAlt -> output.
            var cur = i == 0 ? input : (i == 1 ? output : resAlt);
            var dst = i == 1 ? resAlt : output;

            var c1 = block.Conv1[i];
            if (small)
            {
                VulkanVocoderOps.ConvSmall(rec, cur, c1.Weight, c1.Bias, c1.Bias, temp,
                    frames, channels, channels, (uint)c1.Kernel, (uint)c1.Dilation, (uint)c1.Pad,
                    (uint)(c1.TapStrideBytes / 4), addResidual: false, 0.1f);
            }
            else if (med)
            {
                VulkanVocoderOps.ConvMed(rec, cur, c1.Weight, c1.Bias, c1.Bias, temp,
                    frames, channels, channels, (uint)c1.Kernel, (uint)c1.Dilation, (uint)c1.Pad,
                    (uint)(c1.TapStrideBytes / 4), addResidual: false, 0.1f);
            }
            else if (channels % 4u == 0u)
            {
                VulkanVocoderOps.ConvGemm(rec, cur, c1.Weight, c1.Bias, c1.Bias, temp,
                    frames, channels, channels, (uint)c1.Kernel, (uint)c1.Dilation, (uint)c1.Pad,
                    (uint)(c1.TapStrideBytes / 4), addResidual: false, 0.1f);
            }
            else
            {
                throw new NotSupportedException($"Unsupported SoVITS resblock channels: {channels}");
            }

            var c2 = block.Conv2[i];
            if (small)
            {
                VulkanVocoderOps.ConvSmall(rec, temp, c2.Weight, c2.Bias, cur, dst,
                    frames, channels, channels, (uint)c2.Kernel, (uint)c2.Dilation, (uint)c2.Pad,
                    (uint)(c2.TapStrideBytes / 4), addResidual: true, 0.1f);
            }
            else if (med)
            {
                VulkanVocoderOps.ConvMed(rec, temp, c2.Weight, c2.Bias, cur, dst,
                    frames, channels, channels, (uint)c2.Kernel, (uint)c2.Dilation, (uint)c2.Pad,
                    (uint)(c2.TapStrideBytes / 4), addResidual: true, 0.1f);
            }
            else if (channels % 4u == 0u)
            {
                VulkanVocoderOps.ConvGemm(rec, temp, c2.Weight, c2.Bias, cur, dst,
                    frames, channels, channels, (uint)c2.Kernel, (uint)c2.Dilation, (uint)c2.Pad,
                    (uint)(c2.TapStrideBytes / 4), addResidual: true, 0.1f);
            }
            else
            {
                throw new NotSupportedException($"Unsupported SoVITS resblock channels: {channels}");
            }
        }
    }

    // ---------------------------------------------------------------- CPU helpers

    private static float DotVector(float[] a, float[] b, int bOffset, int count)
    {
        int vl = Vector<float>.Count;
        var acc = Vector<float>.Zero;
        int j = 0;
        for (; j + vl <= count; j += vl)
            acc += new Vector<float>(a, j) * new Vector<float>(b, bOffset + j);
        float sum = Vector.Sum(acc);
        for (; j < count; j++) sum += a[j] * b[bOffset + j];
        return sum;
    }

    private float[] ComputeSvProjection(float[]? svEmb)
    {
        var sv = new float[Gin];
        if (svEmb == null)
        {
            Array.Copy(_svBias, sv, Gin);
            return sv;
        }
        var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount) };
        Parallel.For(0, Gin, po, o =>
        {
            sv[o] = DotVector(svEmb, _svWeight, o * SvDim, SvDim) + _svBias[o];
        });
        return sv;
    }

    private float[] ComputeGe512(float[] ge)
    {
        var ge512 = new float[512];
        var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount) };
        Parallel.For(0, 512, po, o =>
        {
            float sum = _geTo512Bias[o];
            for (int k = 0; k < Gin; k++) sum += ge[k] * _geTo512Weight[k * 512 + o];
            ge512[o] = sum;
        });
        return ge512;
    }

    // ---------------------------------------------------------------- RefEncode / ge

    private float[] RefEncode(float[] referSpec, int frames,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var specTM = new float[frames * 704];
        for (int t = 0; t < frames; t++)
        {
            for (int c = 0; c < 704; c++)
                specTM[t * 704 + c] = referSpec[c * frames + t];
        }
        var featsCpu = new float[frames * 1024];

        var ctx = _runtime.Context;
        lock (_modelLock)
        {
            var ws = AllocWs(new ulong[]
            {
                (ulong)frames * 704,     // 0 spec
                (ulong)frames * 128,     // 1 h
                (ulong)frames * 256,     // 2 tmp (temporal out)
                (ulong)frames * 128,     // 3 q
                (ulong)frames * 128,     // 4 k
                (ulong)frames * 128,     // 5 v
                (ulong)frames * 128,     // 6 attn
                (ulong)frames * 128,     // 7 proj
                (ulong)frames * 1024,    // 8 feats
                (ulong)frames * 1024,    // 9 convTmp
                (ulong)(frames + 4) * 128, // 10 padded (temporal k5)
                64,                      // 11 dummy
            });
            var spec = ws[0]; var h = ws[1]; var tmp = ws[2];
            var q = ws[3]; var k = ws[4]; var v = ws[5]; var attn = ws[6]; var proj = ws[7];
            var feats = ws[8]; var convTmp = ws[9]; var padded = ws[10]; var dummy = ws[11];

            _staging.Begin(Align256((ulong)specTM.Length * 4UL), Align256(checked((ulong)frames * 1024UL * 4UL)));
            _staging.StageUpload(spec, MemoryMarshal.AsBytes(specTM.AsSpan()));

            _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
            {
                _staging.FlushUploads(rec);
                uint uR = (uint)frames;
                VulkanCfmOps.GemmF32(rec, spec, _refW0.Tap(0), convTmp, uR, 128, 704);
                VulkanEncpOps.MishBias(rec, convTmp, _refW0.Bias, h, uR, 128);
                VulkanCfmOps.GemmF32(rec, h, _refW3.Tap(0), convTmp, uR, 128, 128);
                VulkanEncpOps.MishBias(rec, convTmp, _refW3.Bias, h, uR, 128);

                RecordConv(rec, _refTemporal0, h, tmp, convTmp, padded, uR);
                VulkanEncpOps.GluAdd(rec, tmp, h, uR, 128);
                RecordConv(rec, _refTemporal1, h, tmp, convTmp, padded, uR);
                VulkanEncpOps.GluAdd(rec, tmp, h, uR, 128);

                RecordConv(rec, _refWq, h, q, convTmp, padded, uR);
                RecordConv(rec, _refWk, h, k, convTmp, padded, uR);
                RecordConv(rec, _refWv, h, v, convTmp, padded, uR);
                VulkanEncpOps.Attention(rec, q, k, v, attn, dummy, dummy,
                    uR, uR, 64, 128, 2, 0, 1f / MathF.Sqrt(128f));
                RecordConv(rec, _refWfc, attn, proj, convTmp, padded, uR);
                VulkanVocoderOps.AddInPlace(rec, h, proj, checked(uR * 128));
                RecordConv(rec, _refWout, h, feats, convTmp, padded, uR);
                _staging.Download(rec, feats, frames * 1024 * 4);
            });

            _staging.ReadDownload(MemoryMarshal.AsBytes(featsCpu.AsSpan()));
        }

        var sum = new double[1024];
        for (int t = 0; t < frames; t++)
        {
            int off = t * 1024;
            for (int c = 0; c < 1024; c++) sum[c] += featsCpu[off + c];
        }
        double inv = 1.0 / frames;
        var ge = new float[1024];
        for (int c = 0; c < 1024; c++) ge[c] = (float)(sum[c] * inv);
        return ge;
    }

    private (float[] Ge, float[] Ge512) GetGe(float[] referSpec, int referSpecLen, float[]? svEmb,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        var key = SpeakerGeCacheKey.Compute(referSpec, referSpecLen, svEmb);
        return _speakerCache.GetOrAdd(key, () => ComputeGeUncached(referSpec, referSpecLen, svEmb, cancellationToken, priority));
    }

    private (float[] Ge, float[] Ge512) ComputeGeUncached(float[] referSpec, int referSpecLen, float[]? svEmb,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        var ge = RefEncode(referSpec, referSpecLen, cancellationToken, priority);
        var sv = ComputeSvProjection(svEmb);
        for (int i = 0; i < Gin; i++) ge[i] += sv[i];
        for (int i = 0; i < Gin; i++)
            if (ge[i] < 0f) ge[i] *= _preluSlope[i];
        var ge512 = ComputeGe512(ge);
        return (ge, ge512);
    }

    // ---------------------------------------------------------------- text encoder

    private float[] GetTextEnc(long[] textSeq,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        lock (_cacheLock)
        {
            if (_cachedTextSeq != null && _cachedTextEnc != null &&
                _cachedTextSeq.AsSpan().SequenceEqual(textSeq.AsSpan()))
                return _cachedTextEnc;
        }

        cancellationToken.ThrowIfCancellationRequested();
        int p = textSeq.Length;
        var textTM = new float[p * Hidden];
        for (int i = 0; i < p; i++)
        {
            long id = textSeq[i];
            if (id < 0 || id >= TextVocab)
                throw new ArgumentOutOfRangeException(nameof(textSeq), $"phone id out of range: {id}");
            Array.Copy(_textEmbedding, (int)id * Hidden, textTM, i * Hidden, Hidden);
        }

        var result = new float[p * Hidden];
        var ctx = _runtime.Context;
        lock (_modelLock)
        {
            var ws = AllocWs(new ulong[]
            {
                (ulong)p * Hidden,             // 0 x
                (ulong)p * Hidden,             // 1 tq
                (ulong)p * Hidden,             // 2 tk
                (ulong)p * Hidden,             // 3 tv
                (ulong)p * Hidden,             // 4 tAttn
                (ulong)p * Hidden,             // 5 ty
                (ulong)p * Hidden,             // 6 tNorm
                (ulong)p * 768,                // 7 tFf
                (ulong)p * 768,                // 8 convTmp
                (ulong)(p + 2) * 768,          // 9 padded
                64,                            // 10 dummy
            });
            var x = ws[0]; var tq = ws[1]; var tk = ws[2]; var tv = ws[3]; var tAttn = ws[4];
            var ty = ws[5]; var tNorm = ws[6]; var tFf = ws[7]; var convTmp = ws[8]; var padded = ws[9]; var dummy = ws[10];

            _staging.Begin(Align256((ulong)textTM.Length * 4UL), Align256(checked((ulong)p * Hidden * 4UL)));
            _staging.StageUpload(x, MemoryMarshal.AsBytes(textTM.AsSpan()));

            _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
            {
                _staging.FlushUploads(rec);
                RecordConformer(rec, _encoderText, x, (uint)p, tq, tk, tv, tAttn, ty, tNorm, tFf, convTmp, padded, dummy);
                _staging.Download(rec, x, p * Hidden * 4);
            });

            _staging.ReadDownload(MemoryMarshal.AsBytes(result.AsSpan()));
        }
        lock (_cacheLock)
        {
            _cachedTextSeq = (long[])textSeq.Clone();
            _cachedTextEnc = result;
        }
        return result;
    }

    // ---------------------------------------------------------------- Fused EncodeZ + SampleZ + Flow + Sliced Decode

    private void ComputeDecodeSizes(int winFrames, out int maxLen, out int outFramesFinal)
    {
        if (winFrames <= 0) throw new ArgumentException("winFrames must be positive", nameof(winFrames));
        maxLen = checked(DecChannels * winFrames);
        int curFrames = winFrames;
        for (int stage = 0; stage < 5; stage++)
        {
            curFrames = checked(curFrames * Rates[stage]);
            int stageLen = checked((DecChannels >> (stage + 1)) * curFrames);
            if (stageLen > maxLen) maxLen = stageLen;
        }
        outFramesFinal = curFrames;
    }

    internal Action<int>? OnStageChunkBoundary { get; set; }
    internal int LastStageYieldCount { get; private set; }

    private void EncodeFlowDecode(
        ReadOnlySpan<long> codes,
        int phoneFrames,
        int winStartFrame,
        int winFrames,
        float noiseScale,
        bool perFrameNoise,
        int frameOffset,
        Span<float> audioOut,
        VulkanBufferSlice? persistentText,
        VulkanBufferSlice? persistentGe512,
        VulkanBufferSlice? persistentGe1024,
        float[]? uploadText,
        float[]? uploadGe512,
        float[]? uploadGe1024,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int codeFrames = codes.Length;
        int frames = checked(codeFrames * 2);
        int p = phoneFrames;
        if (winStartFrame < 0 || winFrames <= 0 || winStartFrame + winFrames > frames)
            throw new ArgumentOutOfRangeException(nameof(winFrames),
                $"Invalid decode window [{winStartFrame}..{winStartFrame + winFrames}) for frames={frames}");

        ComputeDecodeSizes(winFrames, out int maxLen, out int outFramesFinal);
        if (audioOut.Length < outFramesFinal)
            throw new ArgumentException($"audioOut too small: {audioOut.Length} < {outFramesFinal}", nameof(audioOut));

        int qElems = checked(frames * 768);
        float[] qTM = ArrayPool<float>.Shared.Rent(qElems);
        try
        {
            for (int t = 0; t < codeFrames; t++)
            {
                long id = codes[t];
                if (id < 0 || id >= 1024) throw new ArgumentException($"semantic code out of range: {id}");
                int src = (int)id * 768;
                Array.Copy(_codebook, src, qTM, (2 * t) * 768, 768);
                Array.Copy(_codebook, src, qTM, (2 * t + 1) * 768, 768);
            }

            bool hasPersistent = persistentText.HasValue && persistentGe512.HasValue && persistentGe1024.HasValue;
            int maxCF = Math.Max(frames, p);

            ulong[] pinnedElems = hasPersistent
                ? new ulong[]
                {
                    (ulong)frames * Hidden, // 0 z
                    64,                     // 1 dummy
                }
                : new ulong[]
                {
                    (ulong)frames * Hidden, // 0 z
                    64,                     // 1 dummy
                    (ulong)p * Hidden,      // 2 text
                    512,                    // 3 ge512
                    1024,                   // 4 ge1024
                };

            ulong[][] scratchGroups =
            {
                // Phase 0: EncodeZ (enc_p)
                new ulong[]
                {
                    (ulong)frames * 768,      // 0 q
                    (ulong)frames * Hidden,   // 1 y
                    (ulong)maxCF * Hidden,    // 2 tq
                    (ulong)maxCF * Hidden,    // 3 tk
                    (ulong)maxCF * Hidden,    // 4 tv
                    (ulong)maxCF * Hidden,    // 5 tAttn
                    (ulong)maxCF * Hidden,    // 6 ty
                    (ulong)maxCF * Hidden,    // 7 tNorm
                    (ulong)maxCF * 768,       // 8 tFf
                    (ulong)maxCF * 768,       // 9 convTmp
                    (ulong)(maxCF + 2) * 768, // 10 padded
                    (ulong)frames * 512,      // 11 cPre
                    (ulong)p * 512,           // 12 textPre
                    (ulong)frames * 512,      // 13 dq
                    (ulong)p * 512,           // 14 dk
                    (ulong)p * 512,           // 15 dv
                    (ulong)frames * 512,      // 16 dAttn
                    (ulong)frames * 512,      // 17 crossO
                    (ulong)frames * 512,      // 18 mrte
                    (ulong)frames * 384,      // 19 stats
                },
                // Phase 1: Flow reverse (4 blocks)
                new ulong[]
                {
                    (ulong)frames * 96,                     // 0 x0
                    (ulong)frames * Hidden,                 // 1 h
                    (ulong)frames * Hidden,                 // 2 outBuf
                    (ulong)frames * 384,                    // 3 xIn
                    (ulong)frames * Hidden,                 // 4 acts
                    (ulong)frames * 384,                    // 5 rs
                    (ulong)frames * 96,                     // 6 postOut
                    1536,                                   // 7 gBuf
                    Math.Max((ulong)frames * 384, 1536UL),  // 8 fConvTmp
                    (ulong)(frames + 4) * Hidden,           // 9 fPadded
                },
                // Phase 2: Sliced Decode (winFrames)
                new ulong[]
                {
                    (ulong)maxLen,         // 0 A
                    (ulong)maxLen,         // 1 U
                    (ulong)maxLen,         // 2 B1
                    (ulong)maxLen,         // 3 temp
                    (ulong)maxLen,         // 4 resAlt
                    (ulong)outFramesFinal, // 5 postOut
                    768,                   // 6 cond
                },
            };

            cancellationToken.ThrowIfCancellationRequested();
            var ctx = _runtime.Context;
            lock (_modelLock)
            {
                var (pinned, scratch, totalWorkspaceBytes) = AllocAliasedRegions(pinnedElems, scratchGroups);
                LastDecodeWorkspaceBytes = totalWorkspaceBytes;
                var z = pinned[0];
                var dummy = pinned[1];
                var text = hasPersistent ? persistentText!.Value : pinned[2];
                var ge512Slice = hasPersistent ? persistentGe512!.Value : pinned[3];
                var ge1024Slice = hasPersistent ? persistentGe1024!.Value : pinned[4];

                var e = scratch[0];
                var q = e[0]; var y = e[1];
                var tq = e[2]; var tk = e[3]; var tv = e[4]; var tAttn = e[5];
                var ty = e[6]; var tNorm = e[7]; var tFf = e[8]; var convTmp = e[9]; var padded = e[10];
                var cPre = e[11]; var textPre = e[12]; var dq = e[13]; var dk = e[14]; var dv = e[15];
                var dAttn = e[16]; var crossO = e[17]; var mrte = e[18]; var stats = e[19];

                var f = scratch[1];
                var x0 = f[0]; var h = f[1]; var outBuf = f[2]; var xIn = f[3];
                var acts = f[4]; var rs = f[5]; var fPostOut = f[6]; var gBuf = f[7];
                var fConvTmp = f[8]; var fPadded = f[9];

                var d = scratch[2];
                var A = d[0]; var U = d[1]; var B1 = d[2]; var temp = d[3];
                var resAlt = d[4]; var dPostOut = d[5]; var cond = d[6];

                ulong upReserve = Align256((ulong)qElems * 4UL);
                if (uploadText != null) upReserve += Align256((ulong)uploadText.Length * 4UL);
                if (uploadGe512 != null) upReserve += Align256((ulong)uploadGe512.Length * 4UL);
                if (uploadGe1024 != null) upReserve += Align256((ulong)uploadGe1024.Length * 4UL);
                ulong dlReserve = Align256(checked((ulong)outFramesFinal * 4UL));
                _staging.Begin(upReserve, dlReserve);

                _staging.StageUpload(q, MemoryMarshal.AsBytes(qTM.AsSpan(0, qElems)));
                if (uploadText != null) _staging.StageUpload(text, MemoryMarshal.AsBytes(uploadText.AsSpan()));
                if (uploadGe512 != null) _staging.StageUpload(ge512Slice, MemoryMarshal.AsBytes(uploadGe512.AsSpan()));
                if (uploadGe1024 != null) _staging.StageUpload(ge1024Slice, MemoryMarshal.AsBytes(uploadGe1024.AsSpan()));

                LastStageYieldCount = 0;
                uint uF = (uint)frames;
                uint uP = (uint)p;
                var zWin = Sub(z, checked((ulong)winStartFrame * Hidden), checked((ulong)winFrames * Hidden));
                uint uWinF = (uint)winFrames;

                void RecordPhase1(VulkanGraphRecorder rec)
                {
                    _staging.FlushUploads(rec);
                    RecordConv(rec, _sslProj, q, y, convTmp, padded, uF);
                    RecordConformer(rec, _encoderSsl, y, uF, tq, tk, tv, tAttn, ty, tNorm, tFf, convTmp, padded, dummy);

                    RecordConv(rec, _cPre, y, cPre, convTmp, padded, uF);
                    RecordConv(rec, _textPre, text, textPre, convTmp, padded, uP);
                    RecordConv(rec, _crossQ, cPre, dq, convTmp, padded, uF);
                    RecordConv(rec, _crossK, textPre, dk, convTmp, padded, uP);
                    RecordConv(rec, _crossV, textPre, dv, convTmp, padded, uP);
                    VulkanEncpOps.Attention(rec, dq, dk, dv, dAttn, dummy, dummy,
                        uF, uP, MrteHeadDim, MrteHidden, MrteHeads, 0, 1f / MathF.Sqrt(MrteHeadDim));
                    RecordConv(rec, _crossO, dAttn, crossO, convTmp, padded, uF);
                    VulkanCfmOps.CfmResidualBias(rec, crossO, cPre, ge512Slice, mrte, checked(uF * 512), 512);
                    RecordConv(rec, _cPost, mrte, y, convTmp, padded, uF);
                    RecordConformer(rec, _encoder2, y, uF, tq, tk, tv, tAttn, ty, tNorm, tFf, convTmp, padded, dummy);
                    RecordConv(rec, _proj, y, stats, convTmp, padded, uF);
                    VulkanSovitsOps.SampleZ(rec, stats, z, uF, Hidden, noiseScale, perFrameNoise, (uint)frameOffset);
                }

                void RecordPhase2(VulkanGraphRecorder rec)
                {
                    for (int i = 3; i >= 0; i--)
                    {
                        var flow = _flows[i];
                        VulkanSovitsOps.FlipChannels(rec, z, uF, Hidden);
                        VulkanSovitsOps.SplitHalf(rec, z, x0, uF, Hidden, 96);
                        RecordConv(rec, flow.Pre, x0, h, fConvTmp, fPadded, uF);
                        RecordConv(rec, flow.Cond, ge1024Slice, gBuf, fConvTmp, fPadded, 1);
                        VulkanEncpOps.Fill(rec, outBuf, checked(uF * Hidden), 0f);
                        for (int l = 0; l < FlowLayers; l++)
                        {
                            RecordConv(rec, flow.InLayers[l], h, xIn, fConvTmp, fPadded, uF);
                            var gt = Sub(gBuf, (ulong)(l * 2 * FlowHidden), FlowHidden);
                            var gs = Sub(gBuf, (ulong)(l * 2 * FlowHidden + FlowHidden), FlowHidden);
                            VulkanSovitsOps.WnGate(rec, xIn, gt, gs, acts, uF, FlowHidden);
                            RecordConv(rec, flow.ResSkip[l], acts, rs, fConvTmp, fPadded, uF);
                            if (l < FlowLayers - 1)
                                VulkanSovitsOps.WnAddSplit(rec, h, outBuf, rs, uF, FlowHidden);
                            else
                                VulkanVocoderOps.AddInPlace(rec, outBuf, rs, checked(uF * FlowHidden));
                        }
                        RecordConv(rec, flow.Post, outBuf, fPostOut, fConvTmp, fPadded, uF);
                        VulkanSovitsOps.SubHalf(rec, z, fPostOut, uF, Hidden, 96);
                    }
                }

                void RecordDecodeStage(VulkanGraphRecorder rec, int stage, ref int curF, ref int curC)
                {
                    var up = _ups[stage];
                    int outFrames = checked(curF * up.Rate);
                    int outCh = up.OutC;
                    uint outCount = checked((uint)outFrames * (uint)outCh);
                    VulkanVocoderOps.ConvT(rec, A, up.Weight, up.Bias, U,
                        (uint)curF, (uint)outFrames, (uint)curC, (uint)outCh,
                        (uint)up.Rate, (uint)up.Pad, (uint)up.Taps, 0.1f);

                    RecordResBlock(rec, _resblocks[stage * 3], U, A, temp, resAlt,
                        (uint)outFrames, (uint)outCh);
                    RecordResBlock(rec, _resblocks[stage * 3 + 1], U, B1, temp, resAlt,
                        (uint)outFrames, (uint)outCh);
                    VulkanVocoderOps.AddInPlace(rec, A, B1, outCount);
                    RecordResBlock(rec, _resblocks[stage * 3 + 2], U, B1, temp, resAlt,
                        (uint)outFrames, (uint)outCh);
                    VulkanVocoderOps.AddScaleInPlace(rec, A, B1, outCount, 1f / 3f);

                    curF = outFrames;
                    curC = outCh;
                }

                if (priority == BatchPriority.High)
                {
                    _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
                    {
                        RecordPhase1(rec);
                        RecordPhase2(rec);

                        RecordConv(rec, _decPre, zWin, A, dummy, dummy, uWinF);
                        RecordConv(rec, _decCond, ge1024Slice, cond, dummy, dummy, 1);
                        VulkanSovitsOps.AddCond(rec, A, cond, uWinF, DecChannels);

                        int curF = winFrames;
                        int curC = DecChannels;
                        for (int stage = 0; stage < 5; stage++)
                            RecordDecodeStage(rec, stage, ref curF, ref curC);
                        if (curF != outFramesFinal || curC != 24)
                            throw new InvalidDataException($"SoVITS decoder length mismatch: frames={winFrames}, workFrames={curF}, channels={curC}");
                        RecordConv(rec, _decPost, A, dPostOut, dummy, dummy, (uint)outFramesFinal, 0.01f, VulkanActivation.Tanh);
                        _staging.Download(rec, dPostOut, outFramesFinal * 4);
                    });
                }
                else
                {
                    // Normal-priority runs submit in bounded chunks at Phase 1, Phase 2, and decode
                    // stage boundaries so High-priority streaming requests can preempt promptly.
                    var lease = _runtime.Scheduler.Acquire(priority, cancellationToken);
                    int boundaryIndex = 0;
                    void FinishChunkAndYieldIfNeeded(VulkanGraphRecorder rec)
                    {
                        rec.EndAndWait();
                        OnStageChunkBoundary?.Invoke(boundaryIndex++);
                        cancellationToken.ThrowIfCancellationRequested();
                        if (_runtime.Scheduler.HighQueueDepth > 0)
                        {
                            lease!.Dispose();
                            lease = null;
                            LastStageYieldCount++;
                            lease = _runtime.Scheduler.Acquire(priority, cancellationToken);
                        }
                        rec.Begin(cancellationToken);
                    }

                    try
                    {
                        var rec = _recorder;
                        rec.Begin(cancellationToken);
                        try
                        {
                            // Phase 1: enc_p + SampleZ -> z
                            RecordPhase1(rec);
                            FinishChunkAndYieldIfNeeded(rec);

                            // Phase 2: 4-block reverse Flow (in-place on z)
                            RecordPhase2(rec);
                            FinishChunkAndYieldIfNeeded(rec);

                            // Phase 3: Sliced Decode
                            RecordConv(rec, _decPre, zWin, A, dummy, dummy, uWinF);
                            RecordConv(rec, _decCond, ge1024Slice, cond, dummy, dummy, 1);
                            VulkanSovitsOps.AddCond(rec, A, cond, uWinF, DecChannels);

                            int curF = winFrames;
                            int curC = DecChannels;
                            for (int stage = 0; stage < 5; stage++)
                            {
                                RecordDecodeStage(rec, stage, ref curF, ref curC);
                                if (stage < 4)
                                    FinishChunkAndYieldIfNeeded(rec);
                            }
                            if (curF != outFramesFinal || curC != 24)
                                throw new InvalidDataException($"SoVITS decoder length mismatch: frames={winFrames}, workFrames={curF}, channels={curC}");
                            RecordConv(rec, _decPost, A, dPostOut, dummy, dummy, (uint)outFramesFinal, 0.01f, VulkanActivation.Tanh);

                            _staging.Download(rec, dPostOut, outFramesFinal * 4);
                            rec.EndAndWait();
                        }
                        catch
                        {
                            if (rec.IsRecording) rec.Abort();
                            throw;
                        }
                    }
                    finally
                    {
                        lease?.Dispose();
                    }
                }

                _staging.ReadDownload(MemoryMarshal.AsBytes(audioOut.Slice(0, outFramesFinal)));
                TryTrimWorkspaceAfterCall(totalWorkspaceBytes);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qTM);
        }
    }

    // ---------------------------------------------------------------- public API

    public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale)
        => Synthesize(codes, textSeq, referSpec, referSpecLen, svEmb, noiseScale, default, BatchPriority.Normal);

    public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanSovits));
        cancellationToken.ThrowIfCancellationRequested();
        if (codes == null || codes.Length == 0) throw new ArgumentException("semantic codes empty", nameof(codes));
        if (textSeq == null || textSeq.Length == 0) throw new ArgumentException("textSeq empty", nameof(textSeq));
        if (referSpecLen <= 0) throw new ArgumentException("referSpecLen must be positive", nameof(referSpecLen));
        if (referSpec == null || referSpec.Length < 1025 * referSpecLen)
            throw new ArgumentException("referSpec too short for 1025 channels", nameof(referSpec));
        if (svEmb != null && svEmb.Length != SvDim)
            throw new ArgumentException($"svEmb must have {SvDim} floats", nameof(svEmb));

        var (ge, ge512) = GetGe(referSpec, referSpecLen, svEmb, cancellationToken, priority);
        var textEnc = GetTextEnc(textSeq, cancellationToken, priority);
        long t0 = _timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        int frames = checked(codes.Length * 2);
        var audio = new float[checked(codes.Length * SamplesPerCode)];
        EncodeFlowDecode(
            codes,
            textSeq.Length,
            winStartFrame: 0,
            winFrames: frames,
            noiseScale,
            perFrameNoise: false,
            frameOffset: 0,
            audio,
            persistentText: null,
            persistentGe512: null,
            persistentGe1024: null,
            uploadText: textEnc,
            uploadGe512: ge512,
            uploadGe1024: ge,
            cancellationToken,
            priority);
        if (_timing)
        {
            double totalMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            Console.WriteLine($"[sovits-vk] codes={codes.Length} frames={frames} fused={totalMs:F1}ms");
        }
        return audio;
    }

    public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale)
        => CreateStream(textSeq, referSpec, referSpecLen, svEmb, noiseScale, default, BatchPriority.Normal);

    public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanSovits));
        cancellationToken.ThrowIfCancellationRequested();
        if (textSeq == null || textSeq.Length == 0) throw new ArgumentException("textSeq empty", nameof(textSeq));
        if (referSpecLen <= 0) throw new ArgumentException("referSpecLen must be positive", nameof(referSpecLen));
        if (referSpec == null || referSpec.Length < 1025 * referSpecLen)
            throw new ArgumentException("referSpec too short for 1025 channels", nameof(referSpec));
        if (svEmb != null && svEmb.Length != SvDim)
            throw new ArgumentException($"svEmb must have {SvDim} floats", nameof(svEmb));
        return new SovitsStream(this, textSeq, referSpec, referSpecLen, svEmb, noiseScale, cancellationToken, priority);
    }

    /// <summary>Prewarms pipelines and workspace with tiny synthetic inputs.</summary>
    public void Warmup()
    {
        var codes = new long[] { 0, 0 };
        var phones = new long[] { 0, 0 };
        var spec = new float[1025 * 4];
        Synthesize(codes, phones, spec, 4, null, 0f);
    }

    private sealed class SovitsStream : IThreadedVitsStream
    {
        private readonly VulkanSovits _owner;
        private readonly BatchPriority _defaultPriority;
        private readonly int _phoneFrames;
        private readonly float _noiseScale;
        private readonly VulkanBuffer _condBuf;
        private readonly VulkanBufferSlice _textSlice;
        private readonly VulkanBufferSlice _ge512Slice;
        private readonly VulkanBufferSlice _ge1024Slice;
        private float[]? _pendingTextEnc;
        private float[]? _pendingGe512;
        private float[]? _pendingGe;
        private bool _condUploaded;
        private readonly List<long> _allCodes = new();
        private readonly int _contextCodes;
        private readonly int _overlapCodes;
        private readonly int _lookaheadCodes;
        private readonly bool _timing;
        private readonly float[] _winIn;
        private readonly float[] _winOut;
        private float[] _held = Array.Empty<float>();
        private int _processedCodes;
        private int _maxThreads;
        private bool _disposed;

        public int MaxThreads
        {
            get => _maxThreads;
            set => _maxThreads = Math.Max(0, value);
        }

        public SovitsStream(VulkanSovits owner, long[] textSeq, float[] referSpec, int referSpecLen,
            float[]? svEmb, float noiseScale,
            CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
        {
            _owner = owner;
            _defaultPriority = priority;
            _noiseScale = noiseScale;
            _timing = Environment.GetEnvironmentVariable("ASTRATTS_SOVITS_TIMING") == "1";
            long ti0 = _timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            var (ge, ge512) = owner.GetGe(referSpec, referSpecLen, svEmb, cancellationToken, priority);
            double tGe = _timing ? System.Diagnostics.Stopwatch.GetElapsedTime(ti0).TotalMilliseconds : 0;
            long ti1 = _timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            _phoneFrames = textSeq.Length;
            var textEnc = owner.GetTextEnc(textSeq, cancellationToken, priority);
            if (_timing)
                Console.WriteLine($"[sovits-vk-stream-init] ge={tGe:F1}ms text={System.Diagnostics.Stopwatch.GetElapsedTime(ti1).TotalMilliseconds:F1}ms");

            ulong textBytes = checked((ulong)textEnc.Length * 4UL);
            ulong ge512Bytes = checked((ulong)ge512.Length * 4UL);
            ulong ge1024Bytes = checked((ulong)ge.Length * 4UL);
            ulong offGe512 = Align256(textBytes);
            ulong offGe1024 = checked(offGe512 + Align256(ge512Bytes));
            ulong totalCondBytes = checked(offGe1024 + Align256(ge1024Bytes));
            _condBuf = owner._runtime.Context.CreateBuffer(totalCondBytes,
                VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            _textSlice = new VulkanBufferSlice(_condBuf, 0, textBytes);
            _ge512Slice = new VulkanBufferSlice(_condBuf, offGe512, ge512Bytes);
            _ge1024Slice = new VulkanBufferSlice(_condBuf, offGe1024, ge1024Bytes);
            _pendingTextEnc = textEnc;
            _pendingGe512 = ge512;
            _pendingGe = ge;

            _contextCodes = ParseEnvInt("ASTRATTS_V2_STREAM_CONTEXT", 12, 0, 64);
            _overlapCodes = Math.Min(ParseEnvInt("ASTRATTS_V2_STREAM_OVERLAP", 2, 0, 16), _contextCodes);
            _lookaheadCodes = ParseEnvInt("ASTRATTS_V2_STREAM_LOOKAHEAD", 0, 0, 64);

            int maxOverlapSamples = _overlapCodes * SamplesPerCode;
            _winIn = new float[maxOverlapSamples];
            _winOut = new float[maxOverlapSamples];
            for (int j = 0; j < maxOverlapSamples; j++)
            {
                float t = (j + 0.5f) / maxOverlapSamples;
                _winIn[j] = MathF.Sin(0.5f * MathF.PI * t);
                _winOut[j] = MathF.Cos(0.5f * MathF.PI * t);
            }
        }

        private static int ParseEnvInt(string name, int def, int min, int max)
        {
            string? s = Environment.GetEnvironmentVariable(name);
            return int.TryParse(s, out int v) ? Math.Clamp(v, min, max) : def;
        }

        public float[] Push(long[] newCodes, bool isFinal) => Push(newCodes, isFinal, CancellationToken.None, _defaultPriority);

        public float[] Push(long[] newCodes, bool isFinal, CancellationToken cancellationToken)
            => Push(newCodes, isFinal, cancellationToken, _defaultPriority);

        public float[] Push(long[] newCodes, bool isFinal, CancellationToken cancellationToken, BatchPriority priority)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(SovitsStream));
            cancellationToken.ThrowIfCancellationRequested();
            int newLen = newCodes?.Length ?? 0;
            if (newLen > 0)
            {
                for (int i = 0; i < newLen; i++)
                {
                    long id = newCodes![i];
                    if (id < 0 || id >= 1024) throw new ArgumentException($"semantic code out of range: {id}");
                }
                _allCodes.AddRange(newCodes!);
            }
            int total = _allCodes.Count;
            int S = _processedCodes;
            int E = isFinal ? total : total - _lookaheadCodes;
            if (E <= S)
            {
                if (!isFinal || _held.Length == 0) return Array.Empty<float>();
                var flush = _held;
                _held = Array.Empty<float>();
                return flush;
            }

            cancellationToken.ThrowIfCancellationRequested();

            int winStart = Math.Max(0, S - _contextCodes);
            int winEnd = Math.Min(total, E + _lookaheadCodes);
            int winLen = winEnd - winStart;
            int winStartFrame = winStart * 2;
            int winFrames = winLen * 2;
            int winSamples = checked(winLen * SamplesPerCode);
            long t0 = _timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

            float[] audioWin = ArrayPool<float>.Shared.Rent(winSamples);
            try
            {
                _owner.EncodeFlowDecode(
                    CollectionsMarshal.AsSpan(_allCodes),
                    _phoneFrames,
                    winStartFrame,
                    winFrames,
                    _noiseScale,
                    perFrameNoise: true,
                    frameOffset: 0,
                    audioWin.AsSpan(0, winSamples),
                    _textSlice,
                    _ge512Slice,
                    _ge1024Slice,
                    _condUploaded ? null : _pendingTextEnc,
                    _condUploaded ? null : _pendingGe512,
                    _condUploaded ? null : _pendingGe,
                    cancellationToken,
                    priority);
                if (!_condUploaded)
                {
                    _condUploaded = true;
                    _pendingTextEnc = null;
                    _pendingGe512 = null;
                    _pendingGe = null;
                }
                if (_timing)
                {
                    double ms = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    Console.WriteLine($"[sovits-vk-stream] new={newLen} region={S}..{E} win={winStart}..{winEnd} final={isFinal} ms={ms:F1}");
                }

                int regionCodes = E - S;
                int regionSamples = regionCodes * SamplesPerCode;
                int offsetS = (S - winStart) * SamplesPerCode;
                int holdCodes = isFinal ? 0 : Math.Min(_overlapCodes, regionCodes);
                int holdSamples = holdCodes * SamplesPerCode;
                int heldLen = _held.Length;
                var output = new float[heldLen + regionSamples - holdSamples];
                int outPos = 0;
                if (heldLen > 0)
                {
                    int heldOffset = offsetS - heldLen;
                    if (heldOffset >= 0 && heldLen == _winIn.Length)
                    {
                        for (int j = 0; j < heldLen; j++)
                            output[outPos + j] = _held[j] * _winOut[j] + audioWin[heldOffset + j] * _winIn[j];
                    }
                    else if (heldOffset >= 0)
                    {
                        for (int j = 0; j < heldLen; j++)
                        {
                            float t = (j + 0.5f) / heldLen;
                            output[outPos + j] = _held[j] * MathF.Cos(0.5f * MathF.PI * t) + audioWin[heldOffset + j] * MathF.Sin(0.5f * MathF.PI * t);
                        }
                    }
                    else
                    {
                        Array.Copy(_held, 0, output, outPos, heldLen);
                    }
                    outPos += heldLen;
                }
                int copyNew = regionSamples - holdSamples;
                Array.Copy(audioWin, offsetS, output, outPos, copyNew);
                if (holdSamples > 0)
                {
                    if (_held.Length != holdSamples) _held = new float[holdSamples];
                    Array.Copy(audioWin, offsetS + copyNew, _held, 0, holdSamples);
                }
                else
                {
                    _held = Array.Empty<float>();
                }
                _processedCodes = E;
                return output;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(audioWin);
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _held = Array.Empty<float>();
            _allCodes.Clear();
            _pendingTextEnc = null;
            _pendingGe512 = null;
            _pendingGe = null;
            _condBuf.Dispose();
        }
    }

    private bool TryTrimWorkspaceAfterCall(ulong callUsedBytes)
    {
        ulong capacity = _workspace.Capacity;
        ulong threshold = Math.Max(WorkspaceHighWaterThresholdBytes, WorkspaceTrimTargetBytes);
        if (capacity <= threshold)
        {
            _belowThresholdStreak = 0;
            return false;
        }

        ulong outlierCeiling = WorkspaceOutlierCeilingBytes
            ?? (threshold <= ulong.MaxValue / 2 ? threshold * 2 : ulong.MaxValue);
        if (capacity > outlierCeiling)
        {
            _belowThresholdStreak = 0;
            return _workspace.Trim(WorkspaceTrimTargetBytes, threshold);
        }

        if (callUsedBytes <= threshold)
        {
            _belowThresholdStreak++;
            int required = Math.Max(1, WorkspaceTrimHysteresisCalls);
            if (_belowThresholdStreak >= required)
            {
                _belowThresholdStreak = 0;
                return _workspace.Trim(WorkspaceTrimTargetBytes, threshold);
            }
        }
        else
        {
            _belowThresholdStreak = 0;
        }
        return false;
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
            _belowThresholdStreak = 0;
            return true;
        }
        return false;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _speakerCache.Clear();
        try { _staging.Dispose(); } catch { }
        try { _workspace.Dispose(); } catch { }
        try { _weights.Dispose(); } catch { }
        if (_ownsRuntime) _runtime.Dispose();
    }
}

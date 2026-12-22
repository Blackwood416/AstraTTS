using System.Runtime.InteropServices;
using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Vulkan implementation of the V5 CFM DiT single-step velocity estimator.
/// Supports full F32 ("f32", default) and mixed precision FP16 ("fp16": fp16_io_f32, where
/// input_embed.proj and proj_out stay F32, the 22 DiT blocks' 132 GEMMs run on FP16
/// cooperative matrix with F32 accumulation, and LayerNorm/Modulate/RoPE/Attention/Conv/
/// GELU/Gate stay F32). One call records the full 22-block DiT graph into one command buffer.
/// </summary>
public sealed class VulkanV5CfmStep : IV5CfmStep, IDisposable
{
    private const int Hidden = 1024;
    private const int Blocks = 22;
    private const int Heads = 16;
    private const int HeadDim = 64;
    private const int Ffn = 2048;
    private const int Mel = 100;
    private const int ConvGroups = 16;
    private const int ConvChannels = 64;
    private const int ConvKernel = 31;
    private const float LayerNormEps = 1e-6f;
    private const float Fp16Max = 65504f;

    private sealed class Block
    {
        public required VulkanBufferSlice AttnNormWeight;
        public required VulkanBufferSlice AttnNormBias;
        public required VulkanBufferSlice QWeight, QBias;
        public required VulkanBufferSlice KWeight, KBias;
        public required VulkanBufferSlice VWeight, VBias;
        public required VulkanBufferSlice OutWeight, OutBias;
        public required VulkanBufferSlice Ff1Weight, Ff1Bias;
        public required VulkanBufferSlice Ff2Weight, Ff2Bias;
    }

    private readonly VulkanRuntime _runtime;
    private readonly bool _ownsRuntime;
    private readonly bool _useFp16;
    private readonly bool _useSubgroup32Attn;
    private readonly VulkanArena _weights;
    private readonly VulkanArena _workspace;
    private readonly VulkanGraphRecorder _recorder;
    private readonly Block[] _blocks = new Block[Blocks];

    // CPU-side time embedding weights (small, computed per step on CPU).
    private readonly float[] _timeFreq;
    private readonly float[] _timeW0, _timeB0, _timeW2, _timeB2;

    private readonly VulkanBufferSlice _inputProjW;
    private readonly VulkanBufferSlice _conv0W, _conv0B, _conv2W, _conv2B;
    private readonly VulkanBufferSlice _normOutW, _normOutB;
    private readonly VulkanBufferSlice _projOutW, _projOutB;
    private readonly VulkanBufferSlice _ropeFreq;
    private readonly VulkanBufferSlice _ones, _zeros;

    // Persistent static-condition upload cache (static / negative alternate across CFG steps).
    private readonly VulkanBuffer?[] _staticSlots = new VulkanBuffer?[2];
    private readonly float[]?[] _staticRefs = new float[]?[2];
    private readonly int[] _staticFrames = new int[2];
    private int _staticNext;

    private VulkanBufferSlice _xT, _hidden, _hiddenAlt, _conv1, _norm, _normMod;
    private VulkanBufferSlice _q, _k, _v, _attn, _proj, _inter, _inter2, _ffOut;
    private VulkanBufferSlice _aLow1024, _aLow2048;
    private VulkanBufferSlice _velT, _velOut, _mod, _modOut, _timeEmb;
    private int _wsFrames;
    private bool _disposed;

    public string ComputeBackend => _useFp16 ? "Vulkan FP16-mixed" : "Vulkan F32";

    public static bool SupportsFp16Mixed(VulkanDeviceInfo info)
    {
        if (!info.HasCooperativeMatrix || !info.HasShaderFloat16 || !info.HasStorageBuffer16Bit)
            return false;
        if (info.SubgroupSize != 32)
            return false;
        foreach (var cm in info.CooperativeMatrix)
        {
            if (cm.M == 8 && cm.N == 8 && cm.K == 16 &&
                cm.AType == VkComponentTypeKHR.Float16 &&
                cm.BType == VkComponentTypeKHR.Float16 &&
                cm.ResultType == VkComponentTypeKHR.Float32 &&
                cm.Scope == VkScopeKHR.Subgroup)
                return true;
        }
        return false;
    }

    public static VulkanV5CfmStep Load(string weightsPath, VulkanRuntime runtime)
        => Load(weightsPath, runtime, "f32");

    public static VulkanV5CfmStep Load(string weightsPath, VulkanRuntime runtime, string precision)
    {
        bool useFp16 = ParsePrecision(precision);
        if (useFp16 && !SupportsFp16Mixed(runtime.Context.DeviceInfo))
            throw new NotSupportedException(
                $"Vulkan device '{runtime.Context.DeviceInfo.Name}' does not support FP16 8x8x16 cooperative matrix with subgroupSize=32.");
        var tensors = SafeTensorFile.LoadV5CfmStep(weightsPath);
        return new VulkanV5CfmStep(tensors, runtime, ownsRuntime: false, useFp16);
    }

    public static VulkanV5CfmStep Load(string weightsPath)
    {
        var runtime = VulkanRuntime.Create();
        try
        {
            var tensors = SafeTensorFile.LoadV5CfmStep(weightsPath);
            return new VulkanV5CfmStep(tensors, runtime, ownsRuntime: true, useFp16: false);
        }
        catch
        {
            runtime.Dispose();
            throw;
        }
    }

    private static bool ParsePrecision(string? precision)
    {
        string p = string.IsNullOrWhiteSpace(precision) ? "f32" : precision.Trim().ToLowerInvariant();
        return p switch
        {
            "f32" => false,
            "fp16" => true,
            "bf16" => throw new NotSupportedException("VulkanV5CfmStep does not enable bf16 (fails numerical gate; use fp16 or f32)."),
            _ => throw new ArgumentException($"Unsupported VulkanV5CfmStep precision '{precision}'. Expected 'f32' or 'fp16'.", nameof(precision)),
        };
    }

    private static float[] Get(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var tensor))
            throw new InvalidDataException($"Missing cfm_step tensor: {name}");
        if (tensor.Int8 != null) throw new InvalidDataException($"{name}: expected F32");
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

    private VulkanBufferSlice UploadFp16Clamped(float[] data, int k, int n)
    {
        if ((k & 15) != 0 || (n & 63) != 0)
            throw new InvalidDataException($"FP16 CoopMat weight requires K%16==0 and N%64==0, got [{k},{n}]");
        if (data.Length != checked(k * n))
            throw new InvalidDataException($"Expected {k * n} elements, got {data.Length}");
        var packed = new ushort[data.Length];
        for (int i = 0; i < data.Length; i++)
        {
            float v = data[i];
            if (!float.IsNaN(v)) v = Math.Clamp(v, -Fp16Max, Fp16Max);
            packed[i] = BitConverter.HalfToUInt16Bits((Half)v);
        }
        var slice = _weights.Allocate((ulong)packed.Length * 2UL);
        _weights.Upload(slice, MemoryMarshal.AsBytes(packed.AsSpan()));
        return slice;
    }

    private VulkanBufferSlice UploadDitWeight(Dictionary<string, SafeTensor> tensors, string name, int k, int n)
    {
        var data = Get(tensors, name, k, n);
        return _useFp16 ? UploadFp16Clamped(data, k, n) : Upload(data);
    }

    private static float[] BuildConvWeight(Dictionary<string, SafeTensor> tensors, string prefix)
    {
        var w = Get(tensors, prefix + ".weight", 1024, ConvChannels, ConvKernel);
        // Prepack [out=16*64, in=64, tap=31] -> [g=16, tap=31, o=64, c=64] for coalesced shader reads.
        var taps = new float[ConvGroups * ConvKernel * ConvChannels * ConvChannels];
        for (int g = 0; g < ConvGroups; g++)
            for (int tap = 0; tap < ConvKernel; tap++)
                for (int o = 0; o < ConvChannels; o++)
                {
                    int outChannel = g * ConvChannels + o;
                    int dst = ((g * ConvKernel + tap) * ConvChannels + o) * ConvChannels;
                    for (int c = 0; c < ConvChannels; c++)
                        taps[dst + c] = w[((outChannel * ConvChannels + c) * ConvKernel) + tap];
                }
        return taps;
    }

    private VulkanV5CfmStep(Dictionary<string, SafeTensor> tensors, VulkanRuntime runtime, bool ownsRuntime, bool useFp16)
    {
        _runtime = runtime;
        _ownsRuntime = ownsRuntime;
        _useFp16 = useFp16;
        var info = runtime.Context.DeviceInfo;
        _useSubgroup32Attn = info.SubgroupSize == 32 && info.MaxComputeWorkGroupInvocations >= 512;
        if (tensors.Count != 323)
            throw new InvalidDataException($"Expected 323 cfm_step tensors, found {tensors.Count}");
        // F32: ~1.30 GB (554 MB attn_norm + 738 MB DiT + ~35 MB conv/io).
        // FP16-mixed: ~960 MB (554 MB F32 attn_norm + 369 MB FP16 DiT + ~35 MB F32 conv/io).
        // Must fit without arena growth so previously handed-out VulkanBufferSlices remain valid.
        ulong weightCap = useFp16 ? (1024UL << 20) : (1400UL << 20);
        _weights = new VulkanArena(runtime.Context, useFp16 ? "cfm_step_weights_fp16" : "cfm_step_weights",
            preserveOnGrow: false, initialCapacity: weightCap);
        _workspace = new VulkanArena(runtime.Context, "cfm_step_workspace", preserveOnGrow: false);
        _recorder = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
        try
        {
            _timeFreq = Get(tensors, "time_freq", 128);
            _ropeFreq = Upload(Get(tensors, "rope_freq", 32));
            _timeW0 = Get(tensors, "time_mlp.0.weight", 1024, 256);
            _timeB0 = Get(tensors, "time_mlp.0.bias", 1024);
            _timeW2 = Get(tensors, "time_mlp.2.weight", 1024, 1024);
            _timeB2 = Get(tensors, "time_mlp.2.bias", 1024);

            // input_embed.proj and proj_out always stay F32 (fp16_io_f32 mixed precision).
            _inputProjW = Upload(Get(tensors, "input_embed.proj.weight", Mel, Hidden));
            _conv0W = Upload(BuildConvWeight(tensors, "conv_pos.0"));
            _conv0B = Upload(Get(tensors, "conv_pos.0.bias", Hidden));
            _conv2W = Upload(BuildConvWeight(tensors, "conv_pos.2"));
            _conv2B = Upload(Get(tensors, "conv_pos.2.bias", Hidden));
            _normOutW = Upload(Get(tensors, "norm_out.linear.weight", 2 * Hidden, Hidden));
            _normOutB = Upload(Get(tensors, "norm_out.linear.bias", 2 * Hidden));
            _projOutW = Upload(Get(tensors, "proj_out.weight", Hidden, Mel));
            _projOutB = Upload(Get(tensors, "proj_out.bias", Mel));

            var ones = new float[Hidden];
            Array.Fill(ones, 1f);
            _ones = Upload(ones);
            _zeros = Upload(new float[Hidden]);

            var initialWeightsBuf = _weights.Buffer;
            for (int n = 0; n < Blocks; n++)
            {
                string p = $"blocks.{n}.";
                _blocks[n] = new Block
                {
                    AttnNormWeight = Upload(Get(tensors, p + "attn_norm.weight", 6 * Hidden, Hidden)),
                    AttnNormBias = Upload(Get(tensors, p + "attn_norm.bias", 6 * Hidden)),
                    QWeight = UploadDitWeight(tensors, p + "to_q.weight", Hidden, Hidden),
                    QBias = Upload(Get(tensors, p + "to_q.bias", Hidden)),
                    KWeight = UploadDitWeight(tensors, p + "to_k.weight", Hidden, Hidden),
                    KBias = Upload(Get(tensors, p + "to_k.bias", Hidden)),
                    VWeight = UploadDitWeight(tensors, p + "to_v.weight", Hidden, Hidden),
                    VBias = Upload(Get(tensors, p + "to_v.bias", Hidden)),
                    OutWeight = UploadDitWeight(tensors, p + "to_out.weight", Hidden, Hidden),
                    OutBias = Upload(Get(tensors, p + "to_out.bias", Hidden)),
                    Ff1Weight = UploadDitWeight(tensors, p + "ff1.weight", Hidden, Ffn),
                    Ff1Bias = Upload(Get(tensors, p + "ff1.bias", Ffn)),
                    Ff2Weight = UploadDitWeight(tensors, p + "ff2.weight", Ffn, Hidden),
                    Ff2Bias = Upload(Get(tensors, p + "ff2.bias", Hidden)),
                };
            }
            if (!ReferenceEquals(initialWeightsBuf, _weights.Buffer))
                throw new InvalidOperationException("cfm_step weight arena resized during load, invalidating slices.");
        }
        catch
        {
            _workspace.Dispose();
            _weights.Dispose();
            throw;
        }
    }

    private static ulong Align(ulong v) => (v + 255UL) & ~255UL;
    private static int PadUp64(int v) => (v + 63) & ~63;

    private void EnsureWorkspace(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (frames == _wsFrames && _workspace.Used > 0) return;
        int t = frames;
        int tGemm = _useFp16 ? PadUp64(frames) : frames;
        ulong[] bytes =
        {
            (ulong)t * Mel * 4UL,           // xT
            (ulong)t * Hidden * 4UL,        // hidden
            (ulong)t * Hidden * 4UL,        // hiddenAlt
            (ulong)t * Hidden * 4UL,        // conv1
            (ulong)t * Hidden * 4UL,        // norm
            (ulong)t * Hidden * 4UL,        // normMod
            (ulong)tGemm * Hidden * 4UL,    // q
            (ulong)tGemm * Hidden * 4UL,    // k
            (ulong)tGemm * Hidden * 4UL,    // v
            (ulong)t * Hidden * 4UL,        // attn
            (ulong)tGemm * Hidden * 4UL,    // proj
            (ulong)tGemm * Ffn * 4UL,       // inter
            (ulong)t * Ffn * 4UL,           // inter2
            (ulong)tGemm * Hidden * 4UL,    // ffOut
            (ulong)t * Mel * 4UL,           // velT
            (ulong)t * Mel * 4UL,           // velOut
            (ulong)(6 * Hidden) * 4UL,      // mod
            (ulong)(2 * Hidden) * 4UL,      // modOut
            (ulong)Hidden * 4UL,            // timeEmb
            _useFp16 ? (ulong)tGemm * Hidden * 2UL : 0UL, // aLow1024
            _useFp16 ? (ulong)tGemm * Ffn * 2UL : 0UL,    // aLow2048
        };
        ulong total = 0;
        foreach (var b in bytes)
            if (b > 0) total += Align(b);
        _workspace.EnsureCapacity(total);
        _workspace.Reset();
        _xT = _workspace.Allocate(bytes[0]);
        _hidden = _workspace.Allocate(bytes[1]);
        _hiddenAlt = _workspace.Allocate(bytes[2]);
        _conv1 = _workspace.Allocate(bytes[3]);
        _norm = _workspace.Allocate(bytes[4]);
        _normMod = _workspace.Allocate(bytes[5]);
        _q = _workspace.Allocate(bytes[6]);
        _k = _workspace.Allocate(bytes[7]);
        _v = _workspace.Allocate(bytes[8]);
        _attn = _workspace.Allocate(bytes[9]);
        _proj = _workspace.Allocate(bytes[10]);
        _inter = _workspace.Allocate(bytes[11]);
        _inter2 = _workspace.Allocate(bytes[12]);
        _ffOut = _workspace.Allocate(bytes[13]);
        _velT = _workspace.Allocate(bytes[14]);
        _velOut = _workspace.Allocate(bytes[15]);
        _mod = _workspace.Allocate(bytes[16]);
        _modOut = _workspace.Allocate(bytes[17]);
        _timeEmb = _workspace.Allocate(bytes[18]);
        if (_useFp16)
        {
            _aLow1024 = _workspace.Allocate(bytes[19]);
            _aLow2048 = _workspace.Allocate(bytes[20]);
        }
        _wsFrames = frames;
    }

    public void Warmup(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        lock (_runtime.Context.SyncRoot) EnsureWorkspace(frames);
    }

    private static VulkanBufferSlice Sub(VulkanBufferSlice baseSlice, ulong byteOffset, ulong byteSize)
        => new(baseSlice.Buffer, baseSlice.Offset + byteOffset, byteSize);

    private VulkanBufferSlice GetStaticSlice(float[] cond, int frames)
    {
        ulong needed = checked((ulong)frames * Hidden * 4UL);
        for (int i = 0; i < 2; i++)
        {
            if (_staticSlots[i] != null && _staticFrames[i] == frames && ReferenceEquals(_staticRefs[i], cond))
                return new VulkanBufferSlice(_staticSlots[i]!, 0, needed);
        }
        int slot = _staticNext;
        _staticNext ^= 1;
        var buf = _staticSlots[slot];
        if (buf == null || buf.Size < needed)
        {
            buf?.Dispose();
            buf = _runtime.Context.CreateBuffer(needed, VkBufferUsageFlags.StorageBuffer,
                VkMemoryPropertyFlags.DeviceLocal);
            _staticSlots[slot] = buf;
        }
        buf.Upload(MemoryMarshal.AsBytes(cond.AsSpan()), 0);
        _staticRefs[slot] = cond;
        _staticFrames[slot] = frames;
        return new VulkanBufferSlice(buf, 0, needed);
    }

    private static void MatVecCpu(float[] x, float[] w, int outDim, int inDim, float[] bias, float[] y)
    {
        for (int o = 0; o < outDim; o++)
        {
            int baseOff = o * inDim;
            float sum = 0f;
            for (int j = 0; j < inDim; j++) sum += w[baseOff + j] * x[j];
            y[o] = sum + bias[o];
        }
    }

    private float[] ComputeTimeEmbedding(float t)
    {
        var emb = new float[256];
        float scaled = t * 1000f;
        for (int j = 0; j < 128; j++)
        {
            float angle = scaled * _timeFreq[j];
            emb[j] = MathF.Sin(angle);
            emb[128 + j] = MathF.Cos(angle);
        }
        var h = new float[Hidden];
        MatVecCpu(emb, _timeW0, Hidden, 256, _timeB0, h);
        for (int i = 0; i < Hidden; i++) h[i] = h[i] / (1f + MathF.Exp(-h[i]));
        var te = new float[Hidden];
        MatVecCpu(h, _timeW2, Hidden, Hidden, _timeB2, te);
        for (int i = 0; i < Hidden; i++) te[i] = te[i] / (1f + MathF.Exp(-te[i]));
        return te;
    }

    private static void DownloadFloats(VulkanBufferSlice slice, float[] destination)
    {
        var bytes = MemoryMarshal.AsBytes(destination.AsSpan());
        slice.Buffer.Download(bytes, slice.Offset);
    }

    public float[] Step(float[] x, int frames, float t, float[] staticCond)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5CfmStep));
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (staticCond == null) throw new ArgumentNullException(nameof(staticCond));
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (x.Length != Mel * frames)
            throw new ArgumentException($"x must have {Mel * frames} values, got {x.Length}", nameof(x));
        if (staticCond.Length != Hidden * frames)
            throw new ArgumentException($"staticCond must have {Hidden * frames} values, got {staticCond.Length}", nameof(staticCond));

        var timeSiLU = ComputeTimeEmbedding(t);
        var xT = new float[frames * Mel];
        for (int c = 0; c < Mel; c++)
        {
            int src = c * frames;
            for (int i = 0; i < frames; i++) xT[i * Mel + c] = x[src + i];
        }

        var ctx = _runtime.Context;
        float[] velTmp;
        lock (ctx.SyncRoot)
        {
            EnsureWorkspace(frames);
            _workspace.Upload(_xT, MemoryMarshal.AsBytes(xT.AsSpan()));
            _workspace.Upload(_timeEmb, MemoryMarshal.AsBytes(timeSiLU.AsSpan()));
            var staticSlice = GetStaticSlice(staticCond, frames);

            uint uT = (uint)frames;
            uint tPad = (uint)PadUp64(frames);
            uint hiddenCount = checked(uT * Hidden);
            ulong hiddenBytes = (ulong)hiddenCount * 4UL;
            ulong ffnBytes = checked((ulong)uT * Ffn * 4UL);
            ulong modBytes = Hidden * 4UL;
            var hidden = _hidden;
            var hiddenAlt = _hiddenAlt;

            // Exact-sized [T, C] views for downstream F32 ops when FP16 GEMM outputs are row-padded.
            var qView = _useFp16 ? Sub(_q, 0, hiddenBytes) : _q;
            var kView = _useFp16 ? Sub(_k, 0, hiddenBytes) : _k;
            var vView = _useFp16 ? Sub(_v, 0, hiddenBytes) : _v;
            var projView = _useFp16 ? Sub(_proj, 0, hiddenBytes) : _proj;
            var interView = _useFp16 ? Sub(_inter, 0, ffnBytes) : _inter;
            var ffOutView = _useFp16 ? Sub(_ffOut, 0, hiddenBytes) : _ffOut;

            var rec = _recorder;
            rec.Begin();
            VulkanCfmOps.GemmF32(rec, _xT, _inputProjW, hidden, uT, Hidden, Mel);
            VulkanCfmOps.Axpy(rec, hidden, staticSlice, hiddenAlt, hiddenCount);
            (hidden, hiddenAlt) = (hiddenAlt, hidden);

            VulkanCfmOps.CfmGroupedConv31(rec, hidden, _conv0W, _conv0B, hidden, _conv1, uT, hasResidual: false);
            VulkanCfmOps.CfmGroupedConv31(rec, _conv1, _conv2W, _conv2B, hidden, hiddenAlt, uT, hasResidual: true);
            (hidden, hiddenAlt) = (hiddenAlt, hidden);

            for (int n = 0; n < Blocks; n++)
            {
                var block = _blocks[n];
                VulkanCfmOps.MatVecBias(rec, block.AttnNormWeight, _timeEmb, block.AttnNormBias, _mod, 6 * Hidden, Hidden);
                VulkanCfmOps.LayerNorm(rec, hidden, _ones, _zeros, _norm, uT, Hidden, LayerNormEps);
                VulkanCfmOps.Modulate(rec, _norm, Sub(_mod, 0, modBytes), Sub(_mod, modBytes, modBytes),
                    _normMod, uT, Hidden);
                if (_useFp16)
                {
                    VulkanCfmOps.PadF32ToFp16(rec, _normMod, _aLow1024, uT, Hidden, tPad, Hidden);
                    VulkanCfmOps.GemmFp16Cm(rec, _aLow1024, block.QWeight, _q, tPad, Hidden, Hidden, barrierAfter: false);
                    VulkanCfmOps.GemmFp16Cm(rec, _aLow1024, block.KWeight, _k, tPad, Hidden, Hidden, barrierAfter: false);
                    VulkanCfmOps.GemmFp16Cm(rec, _aLow1024, block.VWeight, _v, tPad, Hidden, Hidden, barrierAfter: true);
                }
                else
                {
                    VulkanCfmOps.GemmF32(rec, _normMod, block.QWeight, _q, uT, Hidden, Hidden, barrierAfter: false);
                    VulkanCfmOps.GemmF32(rec, _normMod, block.KWeight, _k, uT, Hidden, Hidden, barrierAfter: false);
                    VulkanCfmOps.GemmF32(rec, _normMod, block.VWeight, _v, uT, Hidden, Hidden, barrierAfter: true);
                }
                VulkanCfmOps.CfmBiasRope(rec, qView, kView, vView, block.QBias, block.KBias, block.VBias, _ropeFreq, uT);
                VulkanCfmOps.CfmAttention(rec, qView, kView, vView, _attn, uT, _useSubgroup32Attn);
                if (_useFp16)
                {
                    VulkanCfmOps.PadF32ToFp16(rec, _attn, _aLow1024, uT, Hidden, tPad, Hidden);
                    VulkanCfmOps.GemmFp16Cm(rec, _aLow1024, block.OutWeight, _proj, tPad, Hidden, Hidden);
                }
                else
                {
                    VulkanCfmOps.GemmF32(rec, _attn, block.OutWeight, _proj, uT, Hidden, Hidden);
                }
                VulkanCfmOps.CfmGateResidual(rec, projView, block.OutBias, Sub(_mod, 2 * modBytes, modBytes),
                    hidden, hiddenAlt, uT, Hidden);
                (hidden, hiddenAlt) = (hiddenAlt, hidden);

                VulkanCfmOps.LayerNorm(rec, hidden, _ones, _zeros, _norm, uT, Hidden, LayerNormEps);
                VulkanCfmOps.Modulate(rec, _norm, Sub(_mod, 3 * modBytes, modBytes), Sub(_mod, 4 * modBytes, modBytes),
                    _normMod, uT, Hidden);
                if (_useFp16)
                {
                    VulkanCfmOps.PadF32ToFp16(rec, _normMod, _aLow1024, uT, Hidden, tPad, Hidden);
                    VulkanCfmOps.GemmFp16Cm(rec, _aLow1024, block.Ff1Weight, _inter, tPad, Ffn, Hidden);
                }
                else
                {
                    VulkanCfmOps.GemmF32(rec, _normMod, block.Ff1Weight, _inter, uT, Ffn, Hidden);
                }
                VulkanCfmOps.BiasAct(rec, interView, block.Ff1Bias, _inter2, uT, Ffn, VulkanActivation.GeluTanh);
                if (_useFp16)
                {
                    VulkanCfmOps.PadF32ToFp16(rec, _inter2, _aLow2048, uT, Ffn, tPad, Ffn);
                    VulkanCfmOps.GemmFp16Cm(rec, _aLow2048, block.Ff2Weight, _ffOut, tPad, Hidden, Ffn);
                }
                else
                {
                    VulkanCfmOps.GemmF32(rec, _inter2, block.Ff2Weight, _ffOut, uT, Hidden, Ffn);
                }
                VulkanCfmOps.CfmGateResidual(rec, ffOutView, block.Ff2Bias, Sub(_mod, 5 * modBytes, modBytes),
                    hidden, hiddenAlt, uT, Hidden);
                (hidden, hiddenAlt) = (hiddenAlt, hidden);
            }

            VulkanCfmOps.MatVecBias(rec, _normOutW, _timeEmb, _normOutB, _modOut, 2 * Hidden, Hidden);
            VulkanCfmOps.LayerNorm(rec, hidden, _ones, _zeros, _norm, uT, Hidden, LayerNormEps);
            VulkanCfmOps.Modulate(rec, _norm, Sub(_modOut, modBytes, modBytes), Sub(_modOut, 0, modBytes),
                _normMod, uT, Hidden);
            VulkanCfmOps.GemmF32(rec, _normMod, _projOutW, _velT, uT, Mel, Hidden);
            VulkanCfmOps.BiasAct(rec, _velT, _projOutB, _velOut, uT, Mel, VulkanActivation.None);
            rec.EndAndWait();

            velTmp = new float[frames * Mel];
            DownloadFloats(_velOut, velTmp);
        }

        var velocity = new float[Mel * frames];
        for (int i = 0; i < frames; i++)
        {
            int row = i * Mel;
            for (int c = 0; c < Mel; c++) velocity[c * frames + i] = velTmp[row + c];
        }
        return velocity;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var b in _staticSlots) { try { b?.Dispose(); } catch { } }
        try { _workspace.Dispose(); } catch { }
        try { _weights.Dispose(); } catch { }
        if (_ownsRuntime) _runtime.Dispose();
    }
}

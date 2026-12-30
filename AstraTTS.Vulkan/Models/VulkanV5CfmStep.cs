using System.Buffers;
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>Single request input for <see cref="VulkanV5CfmStep.StepBatch"/>.</summary>
public readonly record struct V5CfmStepInput(float[] X, int Frames, float T, float[] StaticCond);

/// <summary>
/// Vulkan implementation of the V5 CFM DiT single-step velocity estimator.
/// Supports full F32 ("f32", default) and mixed precision FP16 ("fp16": fp16_io_f32, where
/// input_embed.proj and proj_out stay F32, the 22 DiT blocks' 132 GEMMs run on FP16
/// cooperative matrix with F32 accumulation, and LayerNorm/Modulate/RoPE/Attention/Conv/
/// GELU/Gate stay F32).
///
/// Optimized execution (M7):
/// - Single command buffer submission per Step() including persistent mapped H2D/D2H staging
///   (even on staticCond cache miss) and zero per-step VkBuffer allocations.
/// - GPU-side time_mlp (vec4 subgroup matvec + SiLU).
/// - SLM-tiled grouped Conv1d k=31 with prepacked [g, tap, k, o] weights (6.7-8.1x faster).
/// - Fused LayerNorm(gamma=1,beta=0,cols=1024) + AdaLN Modulate (eliminates 45 dispatches/barriers).
/// - Vectorized subgroup MatVecBias for attn_norm / norm_out.
/// - Adaptive small-M F32 GEMM (cfm_gemm_32x64_f32 for T<=256, upgraded vec4-sB gemm_f32 for T>256).
/// - Reused CPU scratch arrays for xT transpose and time sin/cos embedding.
/// </summary>
public sealed unsafe class VulkanV5CfmStep : IV5CfmStep, IVulkanMemoryTracked, IDisposable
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
    private const int TimeIn = 256;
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

    public const int MaxBatchSize = 4;
    internal const int StaticCacheCapacity = 16;
    public const int DefaultMaxBatchFramesF32 = 1536;
    public const int DefaultMaxBatchFramesFp16 = 2560;
    public const int DefaultMaxConsecutiveHighBatches = 4;

    private enum PendingState
    {
        Queued = 0,
        Running = 1,
        Completed = 2,
        Cancelled = 3,
    }

    private sealed class PendingCfmStep
    {
        public PendingCfmStep(V5CfmStepInput input, BatchPriority priority)
        {
            Input = input;
            Priority = priority;
            SlotCount = 1;
            TotalFrames = input.Frames;
        }

        public PendingCfmStep(V5CfmStepInput positive, V5CfmStepInput negative, BatchPriority priority)
        {
            Input = positive;
            SecondInput = negative;
            Priority = priority;
            SlotCount = 2;
            TotalFrames = checked(positive.Frames + negative.Frames);
        }

        public V5CfmStepInput Input { get; }
        public V5CfmStepInput SecondInput { get; }
        public BatchPriority Priority { get; }
        public int SlotCount { get; }
        public int TotalFrames { get; }
        public LinkedListNode<PendingCfmStep>? Node;
        public PendingState State = PendingState.Queued;
        public bool ActiveCounted;
        public float[]? Result;
        public float[]? SecondResult;
        public Exception? Error;
    }

    private readonly object _stepBatchLock = new();
    private readonly LinkedList<PendingCfmStep> _highQueue = new();
    private readonly LinkedList<PendingCfmStep> _normalQueue = new();
    private int _maxStepBatchSize = MaxBatchSize;
    private int _maxBatchFrames = DefaultMaxBatchFramesF32;
    private int _maxConsecutiveHighBatches = DefaultMaxConsecutiveHighBatches;
    private int _consecutiveHighBatches;
    private bool _stepBatchEnabled;
    private int _stepBatchDisposed;
    private int _activeStepCalls;
    private int _activeCfmSessions;
    private int _stepLeader;
    private double _stepBatchWaitMs = 2.0;
    private bool _stepBatchDebug;
    private long _cancelledBeforeRun;
    private int _lastLeaderTarget;
    private int _lastLeaderWaitCount;
    private double _lastLeaderWaitMs;

    private readonly Func<V5CfmStepInput, float[]>? _singleExecutorOverride;
    private readonly Func<IReadOnlyList<V5CfmStepInput>, float[][]>? _batchExecutorOverride;

    public int MaxBatchFrames => _maxBatchFrames;
    public long CancelledBeforeRun => Interlocked.Read(ref _cancelledBeforeRun);

    internal double StepBatchWaitMs
    {
        get => _stepBatchWaitMs;
        set => _stepBatchWaitMs = Math.Clamp(value, 0.0, 50.0);
    }

    internal int MaxConsecutiveHighBatches
    {
        get => _maxConsecutiveHighBatches;
        set => _maxConsecutiveHighBatches = Math.Max(1, value);
    }

    internal int ActiveCfmSessions
    {
        get
        {
            lock (_stepBatchLock) return _activeCfmSessions;
        }
    }

    internal int QueuedCount
    {
        get
        {
            lock (_stepBatchLock) return _highQueue.Count + _normalQueue.Count;
        }
    }

    internal int LastLeaderTarget => Volatile.Read(ref _lastLeaderTarget);
    internal int LastLeaderWaitCount => Volatile.Read(ref _lastLeaderWaitCount);
    internal double LastLeaderWaitMs => Volatile.Read(ref _lastLeaderWaitMs);
    internal long BatchWaitSpins => 0;

    public void BeginCfmSession()
    {
        lock (_stepBatchLock)
        {
            _activeCfmSessions++;
        }
    }

    public void EndCfmSession()
    {
        lock (_stepBatchLock)
        {
            if (_activeCfmSessions > 0) _activeCfmSessions--;
            Monitor.PulseAll(_stepBatchLock);
        }
    }

    private readonly VulkanRuntime _runtime;
    private readonly bool _ownsRuntime;
    private readonly object _modelLock = new();
    private readonly bool _useFp16;
    private readonly bool _useSubgroup32Attn;
    private readonly bool _useSubgroupClusteredAttn;
    private readonly bool _useSubgroupMatVec;
    private readonly uint _subgroupSize;
    private readonly VulkanArena _weights;
    private readonly VulkanArena _workspace;
    private VulkanArena? _batchWorkspace;
    private readonly VulkanGraphRecorder _recorder;
    private readonly Block[] _blocks = new Block[Blocks];

    // CPU-side time frequencies (128 floats) + GPU time_mlp weights.
    private readonly float[] _timeFreq;
    private readonly VulkanBufferSlice _timeW0, _timeB0, _timeW2, _timeB2;

    private readonly VulkanBufferSlice _inputProjW;
    private readonly VulkanBufferSlice _conv0W, _conv0B, _conv2W, _conv2B;
    private readonly VulkanBufferSlice _normOutW, _normOutB;
    private readonly VulkanBufferSlice _projOutW, _projOutB;
    private readonly VulkanBufferSlice _ropeFreq;

    // Persistent static-condition upload cache (static / negative alternate across CFG steps).
    private readonly VulkanBuffer?[] _staticSlots = new VulkanBuffer?[2];
    private readonly float[]?[] _staticRefs = new float[]?[2];
    private readonly int[] _staticFrames = new int[2];
    private int _staticNext;

    // Reusable device-local buffer for multi-step ODE time embeddings [steps, TimeIn].
    private VulkanBuffer? _odeTimeBuffer;
    private int _odeTimeMaxSteps;

    public const int DefaultNormalOdeStepsPerChunk = 4;
    public const int DefaultHighCancellableOdeStepsPerChunk = 8;
    internal int? OdeStepsPerChunkOverride { get; set; }
    internal Action<int>? OnOdeChunkBoundary { get; set; }
    internal int LastOdeSubmitCount { get; private set; }
    internal int LastOdeDownloadCount { get; private set; }
    internal int LastOdeYieldCount { get; private set; }

    public bool SupportsGpuOde => _runtime != null;

    // Multi-entry device-local LRU static-condition cache for StepBatchCore (+ _bStatic ordered-layout fast path).
    private readonly StaticCondLruCache<VulkanBuffer>? _batchStaticCache;

    // Persistent mapped staging buffers.
    private VulkanBuffer? _uploadStaging;
    private void* _uploadPtr;
    private VulkanBuffer? _downloadStaging;
    private void* _downloadPtr;

    private VulkanBufferSlice _xT, _hidden, _hiddenAlt, _conv1, _normMod;
    private VulkanBufferSlice _q, _k, _v, _attn, _proj, _inter, _inter2, _ffOut;
    private VulkanBufferSlice _aLow1024, _aLow2048;
    private VulkanBufferSlice _velT, _velOut, _mod, _modOut, _timeIn, _timeH, _timeEmb;
    private int _wsMaxFrames;
    private VulkanBufferSlice _bMeta, _bStatic, _bMod, _bModOut, _bTimeIn, _bTimeH, _bTimeEmb;
    private int _wsMaxBatchFrames;
    private int _wsBelowThresholdStreak;
    private int _batchWsBelowThresholdStreak;
    private VulkanArenaUploadBatch? _uploadBatch;
    private bool _disposed;

    internal ulong WorkspaceHighWaterThresholdBytes { get; set; } = 192UL << 20;
    internal ulong WorkspaceTrimTargetBytes { get; set; } = 96UL << 20;
    internal ulong? WorkspaceOutlierCeilingBytes { get; set; }
    internal int WorkspaceTrimHysteresisCalls { get; set; } = 8;

    public string ComputeBackend => _useFp16 ? "Vulkan FP16-mixed" : "Vulkan F32";

    public long DeviceWeightBytes => _weights == null ? 0 : (long)(_weights.Buffer?.AllocationSize ?? _weights.Capacity);

    public long DeviceWorkspaceBytes
    {
        get
        {
            long total = 0;
            if (_workspace != null) total += (long)(_workspace.Buffer?.AllocationSize ?? _workspace.Capacity);
            if (_batchWorkspace != null) total += (long)(_batchWorkspace.Buffer?.AllocationSize ?? _batchWorkspace.Capacity);
            for (int i = 0; i < _staticSlots.Length; i++)
            {
                var slot = _staticSlots[i];
                if (slot != null) total += (long)slot.AllocationSize;
            }
            if (_odeTimeBuffer != null) total += (long)_odeTimeBuffer.AllocationSize;
            if (_batchStaticCache != null) total += _batchStaticCache.DeviceBytes;
            return total;
        }
    }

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
        => Load(weightsPath, runtime, "f32", null);

    public static VulkanV5CfmStep Load(string weightsPath, VulkanRuntime runtime, string precision, int? batchSize = null)
    {
        bool useFp16 = ParsePrecision(precision);
        if (useFp16 && !SupportsFp16Mixed(runtime.Context.DeviceInfo))
            throw new NotSupportedException(
                $"Vulkan device '{runtime.Context.DeviceInfo.Name}' does not support FP16 8x8x16 cooperative matrix with subgroupSize=32.");
        var tensors = SafeTensorFile.LoadV5CfmStep(weightsPath);
        return new VulkanV5CfmStep(tensors, runtime, ownsRuntime: false, useFp16, batchSize);
    }

    public static VulkanV5CfmStep Load(string weightsPath)
    {
        var runtime = VulkanRuntime.Create();
        try
        {
            var tensors = SafeTensorFile.LoadV5CfmStep(weightsPath);
            return new VulkanV5CfmStep(tensors, runtime, ownsRuntime: true, useFp16: false, batchSize: null);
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
        var bytes = MemoryMarshal.AsBytes(data.AsSpan());
        if (_uploadBatch != null)
            return _uploadBatch.Stage(bytes);
        var slice = _weights.Allocate((ulong)data.Length * 4UL);
        _weights.Upload(slice, bytes);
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
        var bytes = MemoryMarshal.AsBytes(packed.AsSpan());
        if (_uploadBatch != null)
            return _uploadBatch.Stage(bytes);
        var slice = _weights.Allocate((ulong)packed.Length * 2UL);
        _weights.Upload(slice, bytes);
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
        // Prepack [out=16*64, in=64, tap=31] -> [g=16, tap=31, k=64, o=64] for coalesced vec4 reads along o.
        var taps = new float[ConvGroups * ConvKernel * ConvChannels * ConvChannels];
        for (int g = 0; g < ConvGroups; g++)
            for (int tap = 0; tap < ConvKernel; tap++)
                for (int c = 0; c < ConvChannels; c++)
                {
                    int dst = ((g * ConvKernel + tap) * ConvChannels + c) * ConvChannels;
                    for (int o = 0; o < ConvChannels; o++)
                    {
                        int outChannel = g * ConvChannels + o;
                        taps[dst + o] = w[((outChannel * ConvChannels + c) * ConvKernel) + tap];
                    }
                }
        return taps;
    }

    internal static VulkanV5CfmStep CreateForBatcherTesting(
        Func<V5CfmStepInput, float[]> singleExecutor,
        Func<IReadOnlyList<V5CfmStepInput>, float[][]> batchExecutor,
        bool useFp16 = false,
        int? batchSize = null,
        int? maxBatchFrames = null,
        double? batchWaitMs = null,
        int? maxConsecutiveHighBatches = null)
        => new VulkanV5CfmStep(singleExecutor, batchExecutor, useFp16, batchSize, maxBatchFrames, batchWaitMs, maxConsecutiveHighBatches);

    private VulkanV5CfmStep(
        Func<V5CfmStepInput, float[]> singleExecutor,
        Func<IReadOnlyList<V5CfmStepInput>, float[][]> batchExecutor,
        bool useFp16,
        int? batchSize,
        int? maxBatchFrames,
        double? batchWaitMs,
        int? maxConsecutiveHighBatches)
    {
        _singleExecutorOverride = singleExecutor ?? throw new ArgumentNullException(nameof(singleExecutor));
        _batchExecutorOverride = batchExecutor ?? throw new ArgumentNullException(nameof(batchExecutor));
        _useFp16 = useFp16;
        _runtime = null!;
        _weights = null!;
        _workspace = null!;
        _recorder = null!;
        _timeFreq = Array.Empty<float>();
        InitStepBatch(batchSize, maxBatchFrames, batchWaitMs, maxConsecutiveHighBatches);
    }

    private VulkanV5CfmStep(Dictionary<string, SafeTensor> tensors, VulkanRuntime runtime, bool ownsRuntime, bool useFp16, int? batchSize)
    {
        _runtime = runtime;
        _ownsRuntime = ownsRuntime;
        _useFp16 = useFp16;
        _batchStaticCache = new StaticCondLruCache<VulkanBuffer>(
            StaticCacheCapacity,
            MaxBatchSize,
            size => _runtime.Context.CreateBuffer(size, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal),
            buf => buf.Size);
        InitStepBatch(batchSize);
        var info = runtime.Context.DeviceInfo;
        _subgroupSize = info.SubgroupSize;
        _useSubgroup32Attn = info.SubgroupSize == 32 && info.MaxComputeWorkGroupInvocations >= 512;
        _useSubgroupClusteredAttn = info.SubgroupSize >= 8 && (info.SubgroupSize % 8) == 0
            && info.HasSubgroupClustered && info.MaxComputeWorkGroupInvocations >= 256;
        _useSubgroupMatVec = info.SubgroupSize >= 8 && info.SubgroupSize <= 64;
        if (tensors.Count != 323)
            throw new InvalidDataException($"Expected 323 cfm_step tensors, found {tensors.Count}");
        // F32: ~1.30 GB (554 MB attn_norm + 738 MB DiT + ~40 MB conv/io/time_mlp).
        // FP16-mixed: ~686 MB (277 MB FP16 attn_norm + 369 MB FP16 DiT + ~40 MB F32 conv/io/time_mlp).
        // Must fit without arena growth so previously handed-out VulkanBufferSlices remain valid.
        ulong weightCap = useFp16 ? (720UL << 20) : (1400UL << 20);
        _weights = new VulkanArena(runtime.Context, useFp16 ? "cfm_step_weights_fp16" : "cfm_step_weights",
            preserveOnGrow: false, initialCapacity: weightCap);
        _workspace = new VulkanArena(runtime.Context, "cfm_step_workspace", preserveOnGrow: false);
        _recorder = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
        try
        {
            var initialWeightsBuf = _weights.Buffer;
            using var uploadBatch = _weights.BeginUploadBatch();
            _uploadBatch = uploadBatch;
            try
            {
                _timeFreq = Get(tensors, "time_freq", 128);
                _ropeFreq = Upload(Get(tensors, "rope_freq", 32));
                _timeW0 = Upload(Get(tensors, "time_mlp.0.weight", Hidden, TimeIn));
                _timeB0 = Upload(Get(tensors, "time_mlp.0.bias", Hidden));
                _timeW2 = Upload(Get(tensors, "time_mlp.2.weight", Hidden, Hidden));
                _timeB2 = Upload(Get(tensors, "time_mlp.2.bias", Hidden));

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

                for (int n = 0; n < Blocks; n++)
                {
                    string p = $"blocks.{n}.";
                    _blocks[n] = new Block
                    {
                        AttnNormWeight = _useFp16
                            ? UploadFp16Clamped(Get(tensors, p + "attn_norm.weight", 6 * Hidden, Hidden), 6 * Hidden, Hidden)
                            : Upload(Get(tensors, p + "attn_norm.weight", 6 * Hidden, Hidden)),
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
                uploadBatch.Flush();
            }
            finally
            {
                _uploadBatch = null;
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
        if (frames > _wsMaxFrames || _workspace.Used == 0)
        {
            int t = Math.Max(_wsMaxFrames, frames);
            int tGemm = _useFp16 ? PadUp64(t) : t;
            ulong[] bytes =
            {
                (ulong)t * Mel * 4UL,           // xT
                (ulong)t * Hidden * 4UL,        // hidden
                (ulong)t * Hidden * 4UL,        // hiddenAlt
                (ulong)t * Hidden * 4UL,        // conv1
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
                (ulong)TimeIn * 4UL,            // timeIn
                (ulong)Hidden * 4UL,            // timeH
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
            _normMod = _workspace.Allocate(bytes[4]);
            _q = _workspace.Allocate(bytes[5]);
            _k = _workspace.Allocate(bytes[6]);
            _v = _workspace.Allocate(bytes[7]);
            _attn = _workspace.Allocate(bytes[8]);
            _proj = _workspace.Allocate(bytes[9]);
            _inter = _workspace.Allocate(bytes[10]);
            _inter2 = _workspace.Allocate(bytes[11]);
            _ffOut = _workspace.Allocate(bytes[12]);
            _velT = _workspace.Allocate(bytes[13]);
            _velOut = _workspace.Allocate(bytes[14]);
            _mod = _workspace.Allocate(bytes[15]);
            _modOut = _workspace.Allocate(bytes[16]);
            _timeIn = _workspace.Allocate(bytes[17]);
            _timeH = _workspace.Allocate(bytes[18]);
            _timeEmb = _workspace.Allocate(bytes[19]);
            if (_useFp16)
            {
                _aLow1024 = _workspace.Allocate(bytes[20]);
                _aLow2048 = _workspace.Allocate(bytes[21]);
            }
            _wsMaxFrames = t;
        }

        // Upload staging holds xT + timeSinCos + optional staticCond (for single-submit cache misses).
        ulong upNeed = Align((ulong)frames * Mel * 4UL) + Align(TimeIn * 4UL) + Align((ulong)frames * Hidden * 4UL);
        if (_uploadStaging == null || _uploadStaging.Size < upNeed)
        {
            if (_uploadStaging != null)
            {
                if (_uploadPtr != null) _uploadStaging.Unmap();
                _uploadStaging.Dispose();
                _uploadPtr = null;
            }
            ulong cap = Math.Max(upNeed, 8UL << 20);
            _uploadStaging = _runtime.Context.CreateBuffer(cap, VkBufferUsageFlags.TransferSrc,
                VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent);
            _uploadPtr = _uploadStaging.Map();
        }

        ulong dlNeed = Align((ulong)frames * Mel * 4UL);
        if (_downloadStaging == null || _downloadStaging.Size < dlNeed)
        {
            if (_downloadStaging != null)
            {
                if (_downloadPtr != null) _downloadStaging.Unmap();
                _downloadStaging.Dispose();
                _downloadPtr = null;
            }
            ulong cap = Math.Max(dlNeed, 1UL << 20);
            _downloadStaging = _runtime.Context.CreateBuffer(cap, VkBufferUsageFlags.TransferDst,
                VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
                VkMemoryPropertyFlags.HostCached);
            _downloadPtr = _downloadStaging.Map();
        }
    }

    public void Warmup(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        lock (_modelLock) EnsureWorkspace(frames);
    }

    private static VulkanBufferSlice Sub(VulkanBufferSlice baseSlice, ulong byteOffset, ulong byteSize)
        => new(baseSlice.Buffer, baseSlice.Offset + byteOffset, byteSize);

    private (VulkanBufferSlice Slice, bool NeedsCopy, int Slot) PrepareStaticSlot(float[] cond, int frames)
    {
        ulong needed = checked((ulong)frames * Hidden * 4UL);
        for (int i = 0; i < 2; i++)
        {
            if (_staticSlots[i] != null && _staticFrames[i] == frames && ReferenceEquals(_staticRefs[i], cond))
                return (new VulkanBufferSlice(_staticSlots[i]!, 0, needed), false, i);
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
        _staticRefs[slot] = null;
        _staticFrames[slot] = 0;
        return (new VulkanBufferSlice(buf, 0, needed), true, slot);
    }

    private void FillTimeSinCos(float t, Span<float> dst)
    {
        float scaled = t * 1000f;
        for (int j = 0; j < 128; j++)
        {
            float angle = scaled * _timeFreq[j];
            dst[j] = MathF.Sin(angle);
            dst[128 + j] = MathF.Cos(angle);
        }
    }

    private void EnsureBatchStaging(ulong upNeed, ulong dlNeed)
    {
        if (_uploadStaging == null || _uploadStaging.Size < upNeed)
        {
            if (_uploadStaging != null)
            {
                if (_uploadPtr != null) _uploadStaging.Unmap();
                _uploadStaging.Dispose();
                _uploadPtr = null;
            }
            ulong cap = Math.Max(upNeed, 8UL << 20);
            _uploadStaging = _runtime.Context.CreateBuffer(cap, VkBufferUsageFlags.TransferSrc,
                VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent);
            _uploadPtr = _uploadStaging.Map();
        }
        if (_downloadStaging == null || _downloadStaging.Size < dlNeed)
        {
            if (_downloadStaging != null)
            {
                if (_downloadPtr != null) _downloadStaging.Unmap();
                _downloadStaging.Dispose();
                _downloadPtr = null;
            }
            ulong cap = Math.Max(dlNeed, 1UL << 20);
            _downloadStaging = _runtime.Context.CreateBuffer(cap, VkBufferUsageFlags.TransferDst,
                VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
                VkMemoryPropertyFlags.HostCached);
            _downloadPtr = _downloadStaging.Map();
        }
    }

    private void EnsureBatchWorkspace(int sumFrames)
    {
        EnsureWorkspace(sumFrames);
        if (_batchWorkspace == null || sumFrames > _wsMaxBatchFrames)
        {
            _batchWorkspace ??= new VulkanArena(_runtime.Context, "cfm_step_batch_workspace", preserveOnGrow: false);
            int t = Math.Max(_wsMaxBatchFrames, sumFrames);
            ulong[] bytes =
            {
                MaxBatchSize * 16UL,                            // meta uvec4[MaxBatchSize]
                (ulong)t * Hidden * 4UL,                        // staticBatch
                MaxBatchSize * 6UL * Hidden * 4UL,              // modBatch
                MaxBatchSize * 2UL * Hidden * 4UL,              // modOutBatch
                MaxBatchSize * TimeIn * 4UL,                    // timeInBatch
                MaxBatchSize * Hidden * 4UL,                    // timeHBatch
                MaxBatchSize * Hidden * 4UL,                    // timeEmbBatch
            };
            ulong total = 0;
            foreach (var b in bytes) total += Align(b);
            _batchWorkspace.EnsureCapacity(total);
            _batchWorkspace.Reset();
            _bMeta = _batchWorkspace.Allocate(bytes[0]);
            _bStatic = _batchWorkspace.Allocate(bytes[1]);
            _bMod = _batchWorkspace.Allocate(bytes[2]);
            _bModOut = _batchWorkspace.Allocate(bytes[3]);
            _bTimeIn = _batchWorkspace.Allocate(bytes[4]);
            _bTimeH = _batchWorkspace.Allocate(bytes[5]);
            _bTimeEmb = _batchWorkspace.Allocate(bytes[6]);
            _wsMaxBatchFrames = t;
            InvalidateBatchStaticCache();
        }
    }

    private void InvalidateBatchStaticCache()
    {
        _batchStaticCache?.InvalidateBStaticLayout();
    }

    private bool ReleaseBatchStaticCache()
    {
        if (_batchStaticCache == null || _batchStaticCache.DeviceBytes == 0)
            return false;
        _batchStaticCache.ReleaseBuffers();
        return true;
    }

    private void RecordLinearF32(VulkanGraphRecorder rec, VulkanBufferSlice a, VulkanBufferSlice b,
        VulkanBufferSlice c, uint m, uint n, uint k, bool barrierAfter = true)
    {
        if (m <= 256u && (k & 3u) == 0u && (n & 3u) == 0u
            && ((a.Offset | b.Offset | c.Offset) & 15UL) == 0UL)
            VulkanCfmOps.CfmGemm32x64F32(rec, a, b, c, m, n, k, barrierAfter);
        else if ((k & 15u) == 0u && (n & 63u) == 0u
                 && ((a.Offset | b.Offset | c.Offset) & 15UL) == 0UL)
            VulkanCfmOps.GemmF32Vec4Full(rec, a, b, c, m, n, k, barrierAfter);
        else
            VulkanCfmOps.GemmF32(rec, a, b, c, m, n, k, barrierAfter);
    }

    private void InitStepBatch(
        int? batchSize,
        int? maxBatchFrames = null,
        double? batchWaitMs = null,
        int? maxConsecutiveHighBatches = null)
    {
        int env = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_CFM_STEP_BATCH_SIZE"), out int eb) ? eb : 0;
        int requested = batchSize ?? (env > 0 ? env : MaxBatchSize);
        _maxStepBatchSize = Math.Clamp(requested, 1, MaxBatchSize);

        int defaultFrames = _useFp16 ? DefaultMaxBatchFramesFp16 : DefaultMaxBatchFramesF32;
        int envFrames = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_CFM_MAX_BATCH_FRAMES"), out int ef) && ef > 0 ? ef : 0;
        _maxBatchFrames = Math.Max(1, maxBatchFrames ?? (envFrames > 0 ? envFrames : defaultFrames));

        if (batchWaitMs.HasValue)
        {
            _stepBatchWaitMs = Math.Clamp(batchWaitMs.Value, 0.0, 50.0);
        }
        else if (double.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_CFM_STEP_BATCH_WAIT_MS"),
                     System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double waitMs))
        {
            _stepBatchWaitMs = Math.Clamp(waitMs, 0.0, 10.0);
        }

        _maxConsecutiveHighBatches = Math.Max(1, maxConsecutiveHighBatches ?? DefaultMaxConsecutiveHighBatches);
        _stepBatchEnabled = _maxStepBatchSize > 1;
        _stepBatchDebug = Environment.GetEnvironmentVariable("ASTRATTS_CFM_STEP_BATCH_DEBUG") == "1";
    }

    private void DisposeStepBatch()
    {
        if (Interlocked.Exchange(ref _stepBatchDisposed, 1) != 0) return;
        var disposedEx = new ObjectDisposedException(nameof(VulkanV5CfmStep));
        lock (_stepBatchLock)
        {
            FailQueueLocked(_highQueue, disposedEx);
            FailQueueLocked(_normalQueue, disposedEx);
            Monitor.PulseAll(_stepBatchLock);
        }
    }

    private void ReleaseActiveCallLocked(PendingCfmStep pending)
    {
        if (pending.ActiveCounted)
        {
            pending.ActiveCounted = false;
            if (_activeStepCalls > 0) _activeStepCalls--;
        }
    }

    private void FailQueueLocked(LinkedList<PendingCfmStep> queue, Exception ex)
    {
        while (queue.First != null)
        {
            var pending = queue.First.Value;
            queue.RemoveFirst();
            pending.Node = null;
            pending.Error = ex;
            pending.State = PendingState.Completed;
            ReleaseActiveCallLocked(pending);
        }
    }

    private void CancelQueuedItemLocked(PendingCfmStep pending)
    {
        if (pending.State == PendingState.Queued)
        {
            if (pending.Node != null)
            {
                var q = pending.Priority == BatchPriority.High ? _highQueue : _normalQueue;
                q.Remove(pending.Node);
                pending.Node = null;
            }
            pending.State = PendingState.Cancelled;
            ReleaseActiveCallLocked(pending);
            Interlocked.Increment(ref _cancelledBeforeRun);
        }
    }

    private void ValidateStepArgs(float[] x, int frames, float[] staticCond)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5CfmStep));
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (staticCond == null) throw new ArgumentNullException(nameof(staticCond));
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (x.Length != Mel * frames)
            throw new ArgumentException($"x must have {Mel * frames} values, got {x.Length}", nameof(x));
        if (staticCond.Length != Hidden * frames)
            throw new ArgumentException($"staticCond must have {Hidden * frames} values, got {staticCond.Length}", nameof(staticCond));
    }

    /// <summary>
    /// Single CFM Euler step. Concurrent callers on a shared model automatically collect into a
    /// ragged batch (up to 4, bounded by <see cref="MaxBatchFrames"/>) and execute one StepBatchCore,
    /// sharing the 1.3 GB weights.
    /// </summary>
    public float[] Step(float[] x, int frames, float t, float[] staticCond)
        => Step(x, frames, t, staticCond, default, BatchPriority.Normal);

    public float[] Step(
        float[] x,
        int frames,
        float t,
        float[] staticCond,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        ValidateStepArgs(x, frames, staticCond);
        cancellationToken.ThrowIfCancellationRequested();
        if (!_stepBatchEnabled)
        {
            if (Volatile.Read(ref _stepBatchDisposed) != 0)
                throw new ObjectDisposedException(nameof(VulkanV5CfmStep));
            return _singleExecutorOverride != null
                ? _singleExecutorOverride(new V5CfmStepInput(x, frames, t, staticCond))
                : StepCore(x, frames, t, staticCond, cancellationToken, priority);
        }

        var pending = new PendingCfmStep(new V5CfmStepInput(x, frames, t, staticCond), priority);
        EnqueueAndWait(pending, cancellationToken);
        return pending.Result!;
    }

    private void EnqueueAndWait(PendingCfmStep pending, CancellationToken cancellationToken)
    {
        if (Volatile.Read(ref _stepBatchDisposed) != 0)
            throw new ObjectDisposedException(nameof(VulkanV5CfmStep));

        lock (_stepBatchLock)
        {
            if (Volatile.Read(ref _stepBatchDisposed) != 0)
                throw new ObjectDisposedException(nameof(VulkanV5CfmStep));
            _activeStepCalls++;
            pending.ActiveCounted = true;
            var queue = pending.Priority == BatchPriority.High ? _highQueue : _normalQueue;
            pending.Node = queue.AddLast(pending);
            Monitor.PulseAll(_stepBatchLock);
        }

        CancellationTokenRegistration registration = default;
        if (cancellationToken.CanBeCanceled)
        {
            registration = cancellationToken.Register(() =>
            {
                lock (_stepBatchLock)
                {
                    CancelQueuedItemLocked(pending);
                    Monitor.PulseAll(_stepBatchLock);
                }
            });
        }

        try
        {
            while (true)
            {
                bool lead = false;
                lock (_stepBatchLock)
                {
                    if (pending.State == PendingState.Completed) break;
                    if (pending.State == PendingState.Cancelled)
                        throw new OperationCanceledException(cancellationToken);

                    if (cancellationToken.IsCancellationRequested && pending.State == PendingState.Queued)
                    {
                        CancelQueuedItemLocked(pending);
                        Monitor.PulseAll(_stepBatchLock);
                        cancellationToken.ThrowIfCancellationRequested();
                    }

                    if (Volatile.Read(ref _stepBatchDisposed) != 0 && pending.State == PendingState.Queued)
                        throw new ObjectDisposedException(nameof(VulkanV5CfmStep));

                    if (_stepLeader == 0 && (_highQueue.Count > 0 || _normalQueue.Count > 0))
                    {
                        _stepLeader = 1;
                        lead = true;
                    }
                    else
                    {
                        Monitor.Wait(_stepBatchLock);
                        continue;
                    }
                }

                if (lead)
                {
                    try
                    {
                        ProcessStepLeader(pending, cancellationToken);
                    }
                    finally
                    {
                        lock (_stepBatchLock)
                        {
                            _stepLeader = 0;
                            Monitor.PulseAll(_stepBatchLock);
                        }
                    }
                }
            }
        }
        finally
        {
            registration.Dispose();
            lock (_stepBatchLock)
            {
                CancelQueuedItemLocked(pending);
                ReleaseActiveCallLocked(pending);
                Monitor.PulseAll(_stepBatchLock);
            }
        }

        if (pending.Error != null)
            ExceptionDispatchInfo.Capture(pending.Error).Throw();
    }

    private void ComputeEligibleLocked(bool preferNormal, out int entries, out int slots, out int frames, out bool blocked)
    {
        entries = 0;
        slots = 0;
        frames = 0;
        blocked = false;
        var firstQ = preferNormal ? _normalQueue : _highQueue;
        var secondQ = preferNormal ? _highQueue : _normalQueue;

        ScanQueueLocked(firstQ, ref entries, ref slots, ref frames, ref blocked);
        if (!blocked && slots < _maxStepBatchSize)
            ScanQueueLocked(secondQ, ref entries, ref slots, ref frames, ref blocked);
    }

    private void ScanQueueLocked(
        LinkedList<PendingCfmStep> queue,
        ref int entries,
        ref int slots,
        ref int frames,
        ref bool blocked)
    {
        for (var node = queue.First; node != null && slots < _maxStepBatchSize; node = node.Next)
        {
            var item = node.Value;
            if (slots > 0 &&
                (slots + item.SlotCount > _maxStepBatchSize ||
                 frames + item.TotalFrames > _maxBatchFrames))
            {
                blocked = true;
                break;
            }
            entries++;
            slots += item.SlotCount;
            frames += item.TotalFrames;
        }
    }

    private void ProcessStepLeader(PendingCfmStep leaderPending, CancellationToken leaderCt)
    {
        List<PendingCfmStep> batch;
        int batchSlots = 0;
        double waitedMs = 0.0;
        int activeSnapshot;
        int sessionsSnapshot;
        int target = 1;
        int waitCount = 0;
        double freq = Stopwatch.Frequency;

        lock (_stepBatchLock)
        {
            if (_highQueue.Count == 0 && _normalQueue.Count == 0) return;

            long waitStart = Stopwatch.GetTimestamp();

            // Coalesce while keeping items in queues so any cancelled caller (including the leader)
            // can remove its queued node in O(1) before execution begins.
            while ((_highQueue.Count > 0 || _normalQueue.Count > 0) && Volatile.Read(ref _stepBatchDisposed) == 0)
            {
                if (leaderCt.IsCancellationRequested && leaderPending.State == PendingState.Queued)
                {
                    CancelQueuedItemLocked(leaderPending);
                    return;
                }

                bool preferNormal = _consecutiveHighBatches >= _maxConsecutiveHighBatches && _normalQueue.Count > 0;
                ComputeEligibleLocked(preferNormal, out int eligibleEntries, out int eligibleSlots, out int eligibleFrames, out bool blocked);
                int expectedEntries = Math.Max(_activeStepCalls, _activeCfmSessions);
                int missingEntries = Math.Max(0, expectedEntries - eligibleEntries);
                target = Math.Min(_maxStepBatchSize, eligibleSlots + missingEntries);

                // Zero idle-latency overhead: dispatch immediately when no other active session/caller
                // is expected, or when batch size / frame budget is already reached.
                if (eligibleSlots >= target || blocked || eligibleFrames >= _maxBatchFrames || _stepBatchWaitMs <= 0.0)
                    break;

                double elapsedMs = (Stopwatch.GetTimestamp() - waitStart) * 1000.0 / freq;
                double remainingMs = _stepBatchWaitMs - elapsedMs;
                if (remainingMs <= 0.0) break;

                int sleepMs = Math.Max(1, (int)Math.Ceiling(remainingMs));
                waitCount++;
                Monitor.Wait(_stepBatchLock, sleepMs);
            }

            if (leaderCt.IsCancellationRequested && leaderPending.State == PendingState.Queued)
            {
                CancelQueuedItemLocked(leaderPending);
                return;
            }

            if ((_highQueue.Count == 0 && _normalQueue.Count == 0) || Volatile.Read(ref _stepBatchDisposed) != 0)
                return;

            waitedMs = waitCount == 0 ? 0.0 : (Stopwatch.GetTimestamp() - waitStart) * 1000.0 / freq;
            activeSnapshot = _activeStepCalls;
            sessionsSnapshot = _activeCfmSessions;
            Volatile.Write(ref _lastLeaderTarget, target);
            Volatile.Write(ref _lastLeaderWaitCount, waitCount);
            Volatile.Write(ref _lastLeaderWaitMs, waitedMs);

            bool claimPreferNormal = _consecutiveHighBatches >= _maxConsecutiveHighBatches && _normalQueue.Count > 0;
            bool hadNormal = _normalQueue.Count > 0;
            var firstQ = claimPreferNormal ? _normalQueue : _highQueue;
            var secondQ = claimPreferNormal ? _highQueue : _normalQueue;

            batch = new List<PendingCfmStep>(_maxStepBatchSize);
            int batchFrames = 0;
            bool tookHigh = false;
            bool tookNormal = false;
            bool blockedOnDrain = false;

            DrainQueueIntoBatchLocked(firstQ, batch, ref batchSlots, ref batchFrames, ref tookHigh, ref tookNormal, ref blockedOnDrain);
            if (!blockedOnDrain && batchSlots < _maxStepBatchSize)
                DrainQueueIntoBatchLocked(secondQ, batch, ref batchSlots, ref batchFrames, ref tookHigh, ref tookNormal, ref blockedOnDrain);

            if (claimPreferNormal || tookNormal || !hadNormal)
                _consecutiveHighBatches = 0;
            else if (tookHigh)
                _consecutiveHighBatches++;
        }

        if (batch.Count == 0) return;

        long execStart = _stepBatchDebug ? Stopwatch.GetTimestamp() : 0;
        try
        {
            if (batchSlots == 1)
            {
                var p = batch[0];
                var output = _singleExecutorOverride != null
                    ? _singleExecutorOverride(p.Input)
                    : StepCore(p.Input.X, p.Input.Frames, p.Input.T, p.Input.StaticCond, default, p.Priority);
                lock (_stepBatchLock)
                {
                    p.Result = output;
                    p.State = PendingState.Completed;
                    ReleaseActiveCallLocked(p);
                    Monitor.PulseAll(_stepBatchLock);
                }
            }
            else
            {
                var inputs = new V5CfmStepInput[batchSlots];
                var batchPriority = BatchPriority.Normal;
                int slot = 0;
                for (int i = 0; i < batch.Count; i++)
                {
                    var p = batch[i];
                    inputs[slot++] = p.Input;
                    if (p.SlotCount == 2)
                        inputs[slot++] = p.SecondInput;
                    if (p.Priority == BatchPriority.High)
                        batchPriority = BatchPriority.High;
                }
                var outputs = _batchExecutorOverride != null
                    ? _batchExecutorOverride(inputs)
                    : StepBatchCore(inputs, default, batchPriority);
                lock (_stepBatchLock)
                {
                    slot = 0;
                    for (int i = 0; i < batch.Count; i++)
                    {
                        var p = batch[i];
                        p.Result = outputs[slot++];
                        if (p.SlotCount == 2)
                            p.SecondResult = outputs[slot++];
                        p.State = PendingState.Completed;
                        ReleaseActiveCallLocked(p);
                    }
                    Monitor.PulseAll(_stepBatchLock);
                }
            }
            if (_stepBatchDebug)
            {
                int sumFrames = 0;
                foreach (var it in batch) sumFrames += it.TotalFrames;
                double execMs = (Stopwatch.GetTimestamp() - execStart) * 1000.0 / freq;
                Console.WriteLine($"[cfm_batch] slots={batchSlots} entries={batch.Count} frames={sumFrames} active={activeSnapshot} sessions={sessionsSnapshot} target={target} waitMs={waitedMs:F2} execMs={execMs:F2}");
            }
        }
        catch (Exception ex)
        {
            lock (_stepBatchLock)
            {
                foreach (var p in batch)
                {
                    p.Error = ex;
                    p.State = PendingState.Completed;
                    ReleaseActiveCallLocked(p);
                }
                Monitor.PulseAll(_stepBatchLock);
            }
        }
    }

    private void DrainQueueIntoBatchLocked(
        LinkedList<PendingCfmStep> queue,
        List<PendingCfmStep> batch,
        ref int batchSlots,
        ref int batchFrames,
        ref bool tookHigh,
        ref bool tookNormal,
        ref bool blocked)
    {
        while (batchSlots < _maxStepBatchSize && queue.First != null)
        {
            var item = queue.First.Value;
            if (batchSlots > 0 &&
                (batchSlots + item.SlotCount > _maxStepBatchSize ||
                 batchFrames + item.TotalFrames > _maxBatchFrames))
            {
                blocked = true;
                break;
            }
            queue.RemoveFirst();
            item.Node = null;
            item.State = PendingState.Running;
            batch.Add(item);
            batchSlots += item.SlotCount;
            batchFrames += item.TotalFrames;
            if (item.Priority == BatchPriority.High) tookHigh = true;
            else tookNormal = true;
        }
    }

    private float[] StepCore(float[] x, int frames, float t, float[] staticCond,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        ValidateStepArgs(x, frames, staticCond);
        cancellationToken.ThrowIfCancellationRequested();

        int melElems = checked(Mel * frames);
        Span<float> timeSinCos = stackalloc float[TimeIn];
        FillTimeSinCos(t, timeSinCos);

        var velocity = new float[melElems];
        float[] xT = ArrayPool<float>.Shared.Rent(melElems);
        float[] velT = ArrayPool<float>.Shared.Rent(melElems);
        try
        {
            for (int c = 0; c < Mel; c++)
            {
                int src = c * frames;
                for (int i = 0; i < frames; i++) xT[i * Mel + c] = x[src + i];
            }

            uint uT = (uint)frames;
            uint tPad = (uint)PadUp64(frames);
            uint hiddenCount = checked(uT * Hidden);
            ulong melBytes = checked((ulong)uT * Mel * 4UL);
            ulong timeBytes = TimeIn * 4UL;
            ulong hiddenBytes = (ulong)hiddenCount * 4UL;
            ulong ffnBytes = checked((ulong)uT * Ffn * 4UL);
            ulong modBytes = Hidden * 4UL;
            ulong timeUpOff = Align(melBytes);
            ulong staticUpOff = timeUpOff + Align(timeBytes);

            var ctx = _runtime.Context;
            var api = ctx.DeviceApi;
            lock (_modelLock)
            {
                EnsureWorkspace(frames);
                var (staticSlice, copyStatic, staticSlot) = PrepareStaticSlot(staticCond, frames);

                // Populate persistently mapped upload staging buffer outside shared GPU lock.
                MemoryMarshal.AsBytes(xT.AsSpan(0, melElems)).CopyTo(new Span<byte>(_uploadPtr, (int)melBytes));
                MemoryMarshal.AsBytes(timeSinCos).CopyTo(new Span<byte>((byte*)_uploadPtr + timeUpOff, (int)timeBytes));
                if (copyStatic)
                    MemoryMarshal.AsBytes(staticCond.AsSpan()).CopyTo(new Span<byte>((byte*)_uploadPtr + staticUpOff, (int)hiddenBytes));

                // Exact-sized [T, C] views (safe for high-water-mark workspace & padded FP16 outputs).
                var xTView = Sub(_xT, 0, melBytes);
                var hidden = Sub(_hidden, 0, hiddenBytes);
                var hiddenAlt = Sub(_hiddenAlt, 0, hiddenBytes);
                var conv1View = Sub(_conv1, 0, hiddenBytes);
                var normModView = Sub(_normMod, 0, hiddenBytes);
                var qView = Sub(_q, 0, hiddenBytes);
                var kView = Sub(_k, 0, hiddenBytes);
                var vView = Sub(_v, 0, hiddenBytes);
                var attnView = Sub(_attn, 0, hiddenBytes);
                var projView = Sub(_proj, 0, hiddenBytes);
                var interView = Sub(_inter, 0, ffnBytes);
                var inter2View = Sub(_inter2, 0, ffnBytes);
                var ffOutView = Sub(_ffOut, 0, hiddenBytes);
                var velTView = Sub(_velT, 0, melBytes);
                var velOutView = Sub(_velOut, 0, melBytes);

                VulkanBufferSlice qCm = default, kCm = default, vCm = default, projCm = default, interCm = default, ffOutCm = default;
                VulkanBufferSlice aLow1024 = default, aLow2048 = default;
                if (_useFp16)
                {
                    ulong padHiddenBytes = (ulong)tPad * Hidden * 4UL;
                    ulong padFfnBytes = (ulong)tPad * Ffn * 4UL;
                    qCm = Sub(_q, 0, padHiddenBytes);
                    kCm = Sub(_k, 0, padHiddenBytes);
                    vCm = Sub(_v, 0, padHiddenBytes);
                    projCm = Sub(_proj, 0, padHiddenBytes);
                    interCm = Sub(_inter, 0, padFfnBytes);
                    ffOutCm = Sub(_ffOut, 0, padHiddenBytes);
                    aLow1024 = Sub(_aLow1024, 0, (ulong)tPad * Hidden * 2UL);
                    aLow2048 = Sub(_aLow2048, 0, (ulong)tPad * Ffn * 2UL);
                }

                _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
                {
                    var cmd = rec.CommandBuffer;

                    // H2D copies in the same command buffer (single vkQueueSubmit per Step).
                    rec.MemoryBarrier(VkPipelineStageFlags.Host, VkAccessFlags.HostWrite,
                        VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                    var upX = new VkBufferCopy { srcOffset = 0, dstOffset = xTView.Offset, size = melBytes };
                    var upTime = new VkBufferCopy { srcOffset = timeUpOff, dstOffset = _timeIn.Offset, size = timeBytes };
                    api.vkCmdCopyBuffer(cmd, _uploadStaging!.Buffer, xTView.Buffer.Buffer, 1, &upX);
                    api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, _timeIn.Buffer.Buffer, 1, &upTime);
                    if (copyStatic)
                    {
                        var upStatic = new VkBufferCopy { srcOffset = staticUpOff, dstOffset = staticSlice.Offset, size = hiddenBytes };
                        api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, staticSlice.Buffer.Buffer, 1, &upStatic);
                    }
                    rec.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                        VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead);

                    RecordSingleDiTForward(rec, xTView, _timeIn, staticSlice,
                        hidden, hiddenAlt, conv1View, normModView,
                        qView, kView, vView, attnView, projView, interView, inter2View, ffOutView,
                        velTView, velOutView,
                        qCm, kCm, vCm, projCm, interCm, ffOutCm, aLow1024, aLow2048,
                        uT, tPad, hiddenCount, modBytes);

                    // D2H copy in the same command buffer.
                    rec.MemoryBarrier(VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
                        VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                    var dlVel = new VkBufferCopy { srcOffset = velOutView.Offset, dstOffset = 0, size = melBytes };
                    api.vkCmdCopyBuffer(cmd, velOutView.Buffer.Buffer, _downloadStaging!.Buffer, 1, &dlVel);
                    rec.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                        VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
                });

                if (copyStatic)
                {
                    _staticRefs[staticSlot] = staticCond;
                    _staticFrames[staticSlot] = frames;
                }

                new ReadOnlySpan<float>(_downloadPtr, melElems).CopyTo(velT.AsSpan(0, melElems));
                if (TryTrimWorkspaceAfterCall(_workspace, ref _wsBelowThresholdStreak))
                    _wsMaxFrames = 0;
            }

            // Transpose outside ExecutionLock.
            for (int i = 0; i < frames; i++)
            {
                int row = i * Mel;
                for (int c = 0; c < Mel; c++) velocity[c * frames + i] = velT[row + c];
            }
            return velocity;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xT);
            ArrayPool<float>.Shared.Return(velT);
        }
    }

    /// <summary>
    /// Runs a CFG positive/negative pair sharing (x, frames, t) as an atomic 2-slot entry in the
    /// priority-aware batch coalescer, coalescing two concurrent CFG requests into a single B = 4
    /// submission when within <see cref="MaxBatchFrames"/> while sharing DiT weights and reusing
    /// device-local cached static conditions across Euler steps.
    /// </summary>
    public (float[] Positive, float[] Negative) StepPair(
        float[] x, int frames, float t, float[] positiveCond, float[] negativeCond)
        => StepPair(x, frames, t, positiveCond, negativeCond, default, BatchPriority.Normal);

    public (float[] Positive, float[] Negative) StepPair(
        float[] x, int frames, float t, float[] positiveCond, float[] negativeCond,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        ValidateStepArgs(x, frames, positiveCond);
        ValidateStepArgs(x, frames, negativeCond);
        cancellationToken.ThrowIfCancellationRequested();

        var pos = new V5CfmStepInput(x, frames, t, positiveCond);
        var neg = new V5CfmStepInput(x, frames, t, negativeCond);

        if (!_stepBatchEnabled || _maxStepBatchSize < 2)
        {
            if (Volatile.Read(ref _stepBatchDisposed) != 0)
                throw new ObjectDisposedException(nameof(VulkanV5CfmStep));
            var directInputs = new[] { pos, neg };
            var pair = _batchExecutorOverride != null
                ? _batchExecutorOverride(directInputs)
                : StepBatchCore(directInputs, cancellationToken, priority);
            return (pair[0], pair[1]);
        }

        var pending = new PendingCfmStep(pos, neg, priority);
        EnqueueAndWait(pending, cancellationToken);
        return (pending.Result!, pending.SecondResult!);
    }

    /// <summary>
    /// Transposes each sample's channel-major [100, frames] array into contiguous [sumFrames, 100],
    /// deduplicating identical (X reference, Frames) inputs via slice copy. Returns the number of
    /// unique transpose loops executed.
    /// </summary>
    internal static int TransposeBatchInputs(
        IReadOnlyList<V5CfmStepInput> inputs,
        ReadOnlySpan<uint> batchMetaHost,
        Span<float> xT)
    {
        int batch = inputs.Count;
        int uniqueTransposes = 0;
        for (int b = 0; b < batch; b++)
        {
            var item = inputs[b];
            int baseT = (int)batchMetaHost[b * 4 + 0];
            int f = item.Frames;
            int dupOf = -1;
            for (int prev = 0; prev < b; prev++)
            {
                if (inputs[prev].Frames == f && ReferenceEquals(inputs[prev].X, item.X))
                {
                    dupOf = prev;
                    break;
                }
            }
            if (dupOf >= 0)
            {
                int srcBaseT = (int)batchMetaHost[dupOf * 4 + 0];
                xT.Slice(srcBaseT * Mel, f * Mel).CopyTo(xT.Slice(baseT * Mel, f * Mel));
            }
            else
            {
                uniqueTransposes++;
                for (int c = 0; c < Mel; c++)
                {
                    int src = c * f;
                    for (int i = 0; i < f; i++) xT[(baseT + i) * Mel + c] = item.X[src + i];
                }
            }
        }
        return uniqueTransposes;
    }

    /// <summary>
    /// Runs a ragged cross-request batch (B = 1..4) with variable frame counts and time values in one
    /// Vulkan command buffer submission, flattening GEMMs along sum(frames) so model weights are read once.
    /// Conv1d and Attention stay physically isolated per sample via WorkGroupID.z and metadata offsets.
    /// </summary>
    public float[][] StepBatch(IReadOnlyList<V5CfmStepInput> inputs)
        => StepBatch(inputs, default, BatchPriority.Normal);

    public float[][] StepBatch(IReadOnlyList<V5CfmStepInput> inputs,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));
        cancellationToken.ThrowIfCancellationRequested();
        int batch = inputs.Count;
        if (batch == 0) return Array.Empty<float[]>();
        if (batch == 1)
        {
            var single = inputs[0];
            return new[] { StepCore(single.X, single.Frames, single.T, single.StaticCond, cancellationToken, priority) };
        }
        if (batch > MaxBatchSize)
            throw new ArgumentOutOfRangeException(nameof(inputs), $"Batch size must be in [1, {MaxBatchSize}], got {batch}");

        return StepBatchCore(inputs, cancellationToken, priority);
    }

    private float[][] StepBatchCore(IReadOnlyList<V5CfmStepInput> inputs,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5CfmStep));
        cancellationToken.ThrowIfCancellationRequested();
        int batch = inputs.Count;
        int sumFrames = 0;
        int maxFrames = 0;
        Span<uint> uniqueTBits = stackalloc uint[MaxBatchSize];
        Span<float> timeSinCosBatch = stackalloc float[MaxBatchSize * TimeIn];
        Span<uint> batchMetaHost = stackalloc uint[MaxBatchSize * 4];
        int uniqueT = 0;

        for (int b = 0; b < batch; b++)
        {
            var item = inputs[b];
            if (item.X == null) throw new ArgumentNullException(nameof(inputs), $"inputs[{b}].X is null");
            if (item.StaticCond == null) throw new ArgumentNullException(nameof(inputs), $"inputs[{b}].StaticCond is null");
            if (item.Frames <= 0) throw new ArgumentOutOfRangeException(nameof(inputs), $"inputs[{b}].Frames must be > 0");
            if (item.X.Length != Mel * item.Frames)
                throw new ArgumentException($"inputs[{b}].X must have {Mel * item.Frames} values, got {item.X.Length}", nameof(inputs));
            if (item.StaticCond.Length != Hidden * item.Frames)
                throw new ArgumentException($"inputs[{b}].StaticCond must have {Hidden * item.Frames} values, got {item.StaticCond.Length}", nameof(inputs));

            float tNorm = item.T == 0f ? 0f : item.T;
            uint bits = BitConverter.SingleToUInt32Bits(tNorm);
            int slot = -1;
            for (int u = 0; u < uniqueT; u++)
            {
                if (uniqueTBits[u] == bits) { slot = u; break; }
            }
            if (slot < 0)
            {
                slot = uniqueT++;
                uniqueTBits[slot] = bits;
                FillTimeSinCos(tNorm, timeSinCosBatch.Slice(slot * TimeIn, TimeIn));
            }

            batchMetaHost[b * 4 + 0] = (uint)sumFrames;
            batchMetaHost[b * 4 + 1] = (uint)item.Frames;
            batchMetaHost[b * 4 + 2] = (uint)slot;
            batchMetaHost[b * 4 + 3] = 0u;
            sumFrames = checked(sumFrames + item.Frames);
            if (item.Frames > maxFrames) maxFrames = item.Frames;
        }

        int melElems = checked(sumFrames * Mel);
        var results = new float[batch][];
        for (int b = 0; b < batch; b++) results[b] = new float[Mel * inputs[b].Frames];

        float[] xT = ArrayPool<float>.Shared.Rent(melElems);
        float[] velT = ArrayPool<float>.Shared.Rent(melElems);
        try
        {
            // Transpose each sample's channel-major [100, frames] into contiguous [sumFrames, 100] outside ExecutionLock.
            TransposeBatchInputs(inputs, batchMetaHost, xT.AsSpan(0, melElems));

            uint uSum = (uint)sumFrames;
            uint uMax = (uint)maxFrames;
            uint uB = (uint)batch;
            uint uU = (uint)uniqueT;
            uint tPad = (uint)PadUp64(sumFrames);
            uint hiddenCount = checked(uSum * Hidden);
            ulong melBytes = checked((ulong)uSum * Mel * 4UL);
            ulong timeBytes = checked((ulong)uU * TimeIn * 4UL);
            ulong metaBytes = checked((ulong)uB * 16UL);
            ulong hiddenBytes = (ulong)hiddenCount * 4UL;
            ulong ffnBytes = checked((ulong)uSum * Ffn * 4UL);

            ulong timeUpOff = Align(melBytes);
            ulong metaUpOff = timeUpOff + Align(timeBytes);
            ulong staticUpOff = metaUpOff + Align(metaBytes);
            var ctx = _runtime.Context;
            var api = ctx.DeviceApi;
            lock (_modelLock)
            {
                EnsureBatchWorkspace(sumFrames);

                var staticPlan = _batchStaticCache!.PrepareBatch(inputs, Hidden * 4UL, Align);

                ulong upNeed = staticUpOff + staticPlan.StagingBytes;
                EnsureBatchStaging(upNeed, Align(melBytes));

                // Populate persistently mapped upload staging buffer outside shared GPU lock.
                MemoryMarshal.AsBytes(xT.AsSpan(0, melElems)).CopyTo(new Span<byte>(_uploadPtr, (int)melBytes));
                MemoryMarshal.AsBytes(timeSinCosBatch.Slice(0, uniqueT * TimeIn)).CopyTo(new Span<byte>((byte*)_uploadPtr + timeUpOff, (int)timeBytes));
                MemoryMarshal.AsBytes(batchMetaHost.Slice(0, batch * 4)).CopyTo(new Span<byte>((byte*)_uploadPtr + metaUpOff, (int)metaBytes));
                if (!staticPlan.ExactBStaticMatch)
                {
                    for (int b = 0; b < batch; b++)
                    {
                        var slot = staticPlan.Slots[b];
                        if (slot.Action == StaticSlotCopyAction.UploadToCacheAndBStatic)
                        {
                            var cond = inputs[b].StaticCond;
                            ulong dstOff = staticUpOff + slot.StagingOffset;
                            MemoryMarshal.AsBytes(cond.AsSpan()).CopyTo(new Span<byte>((byte*)_uploadPtr + dstOff, cond.Length * 4));
                        }
                    }
                }

                var xTView = Sub(_xT, 0, melBytes);
                var staticView = Sub(_bStatic, 0, hiddenBytes);
                var metaView = Sub(_bMeta, 0, metaBytes);
                var timeInView = Sub(_bTimeIn, 0, timeBytes);
                var timeHView = Sub(_bTimeH, 0, (ulong)uU * Hidden * 4UL);
                var timeEmbView = Sub(_bTimeEmb, 0, (ulong)uU * Hidden * 4UL);
                var modView = Sub(_bMod, 0, (ulong)uU * 6UL * Hidden * 4UL);
                var modOutView = Sub(_bModOut, 0, (ulong)uU * 2UL * Hidden * 4UL);

                var hidden = Sub(_hidden, 0, hiddenBytes);
                var hiddenAlt = Sub(_hiddenAlt, 0, hiddenBytes);
                var conv1View = Sub(_conv1, 0, hiddenBytes);
                var normModView = Sub(_normMod, 0, hiddenBytes);
                var qView = Sub(_q, 0, hiddenBytes);
                var kView = Sub(_k, 0, hiddenBytes);
                var vView = Sub(_v, 0, hiddenBytes);
                var attnView = Sub(_attn, 0, hiddenBytes);
                var projView = Sub(_proj, 0, hiddenBytes);
                var interView = Sub(_inter, 0, ffnBytes);
                var inter2View = Sub(_inter2, 0, ffnBytes);
                var ffOutView = Sub(_ffOut, 0, hiddenBytes);
                var velTView = Sub(_velT, 0, melBytes);
                var velOutView = Sub(_velOut, 0, melBytes);

                VulkanBufferSlice qCm = default, kCm = default, vCm = default, projCm = default, interCm = default, ffOutCm = default;
                VulkanBufferSlice aLow1024 = default, aLow2048 = default;
                if (_useFp16)
                {
                    ulong padHiddenBytes = (ulong)tPad * Hidden * 4UL;
                    ulong padFfnBytes = (ulong)tPad * Ffn * 4UL;
                    qCm = Sub(_q, 0, padHiddenBytes);
                    kCm = Sub(_k, 0, padHiddenBytes);
                    vCm = Sub(_v, 0, padHiddenBytes);
                    projCm = Sub(_proj, 0, padHiddenBytes);
                    interCm = Sub(_inter, 0, padFfnBytes);
                    ffOutCm = Sub(_ffOut, 0, padHiddenBytes);
                    aLow1024 = Sub(_aLow1024, 0, (ulong)tPad * Hidden * 2UL);
                    aLow2048 = Sub(_aLow2048, 0, (ulong)tPad * Ffn * 2UL);
                }

                var metaHostCopy = batchMetaHost.Slice(0, batch * 4).ToArray();
                _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
                {
                    var cmd = rec.CommandBuffer;

                    rec.MemoryBarrier(VkPipelineStageFlags.Host, VkAccessFlags.HostWrite,
                        VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                    var upX = new VkBufferCopy { srcOffset = 0, dstOffset = xTView.Offset, size = melBytes };
                    var upTime = new VkBufferCopy { srcOffset = timeUpOff, dstOffset = timeInView.Offset, size = timeBytes };
                    var upMeta = new VkBufferCopy { srcOffset = metaUpOff, dstOffset = metaView.Offset, size = metaBytes };
                    api.vkCmdCopyBuffer(cmd, _uploadStaging!.Buffer, xTView.Buffer.Buffer, 1, &upX);
                    api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, timeInView.Buffer.Buffer, 1, &upTime);
                    api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, metaView.Buffer.Buffer, 1, &upMeta);
                    if (!staticPlan.ExactBStaticMatch)
                    {
                        for (int b = 0; b < batch; b++)
                        {
                            var slot = staticPlan.Slots[b];
                            int baseT = (int)metaHostCopy[b * 4 + 0];
                            ulong bStaticDstOff = staticView.Offset + (ulong)baseT * Hidden * 4UL;
                            ulong entryBytes = slot.ByteSize;
                            if (slot.Action == StaticSlotCopyAction.UploadToCacheAndBStatic)
                            {
                                ulong srcOff = staticUpOff + slot.StagingOffset;
                                var toCache = new VkBufferCopy { srcOffset = srcOff, dstOffset = 0, size = entryBytes };
                                var toBatch = new VkBufferCopy { srcOffset = srcOff, dstOffset = bStaticDstOff, size = entryBytes };
                                api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, slot.CacheBuffer!.Buffer, 1, &toCache);
                                api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, staticView.Buffer.Buffer, 1, &toBatch);
                            }
                            else if (slot.Action == StaticSlotCopyAction.CopyFromStagingToBStatic)
                            {
                                ulong srcOff = staticUpOff + slot.StagingOffset;
                                var toBatch = new VkBufferCopy { srcOffset = srcOff, dstOffset = bStaticDstOff, size = entryBytes };
                                api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, staticView.Buffer.Buffer, 1, &toBatch);
                            }
                            else if (slot.Action == StaticSlotCopyAction.CopyFromCacheToBStatic)
                            {
                                var d2d = new VkBufferCopy { srcOffset = 0, dstOffset = bStaticDstOff, size = entryBytes };
                                api.vkCmdCopyBuffer(cmd, slot.CacheBuffer!.Buffer, staticView.Buffer.Buffer, 1, &d2d);
                            }
                        }
                    }
                    if (_useFp16 && tPad > uSum)
                    {
                        // Zero-initialize tail padding rows [uSum, tPad) of aLow1024 once before the 22-block loop
                        // so ragged batched attention only needs to write valid rows [0, uSum).
                        ulong tailOffset = aLow1024.Offset + (ulong)uSum * Hidden * 2UL;
                        ulong tailBytes = (ulong)(tPad - uSum) * Hidden * 2UL;
                        api.vkCmdFillBuffer(cmd, aLow1024.Buffer!.Buffer, tailOffset, tailBytes, 0u);
                    }
                    rec.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                        VkPipelineStageFlags.ComputeShader,
                        _useFp16 && tPad > uSum
                            ? VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite
                            : VkAccessFlags.ShaderRead);

                    RecordBatchDiTForward(rec, xTView, staticView, metaView, timeInView, timeHView, timeEmbView,
                        modView, modOutView, hidden, hiddenAlt, conv1View, normModView,
                        qView, kView, vView, attnView, projView, interView, inter2View, ffOutView,
                        velTView, velOutView,
                        qCm, kCm, vCm, projCm, interCm, ffOutCm, aLow1024, aLow2048,
                        uSum, uMax, uB, uU, tPad, hiddenCount);

                    rec.MemoryBarrier(VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
                        VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                    var dlVel = new VkBufferCopy { srcOffset = velOutView.Offset, dstOffset = 0, size = melBytes };
                    api.vkCmdCopyBuffer(cmd, velOutView.Buffer.Buffer, _downloadStaging!.Buffer, 1, &dlVel);
                    rec.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                        VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
                });

                _batchStaticCache.CommitBatch(inputs, staticPlan);

                new ReadOnlySpan<float>(_downloadPtr, melElems).CopyTo(velT.AsSpan(0, melElems));
                if (TryTrimWorkspaceAfterCall(_workspace, ref _wsBelowThresholdStreak))
                    _wsMaxFrames = 0;
                if (_batchWorkspace != null && TryTrimWorkspaceAfterCall(_batchWorkspace, ref _batchWsBelowThresholdStreak))
                {
                    _wsMaxBatchFrames = 0;
                    InvalidateBatchStaticCache();
                }
            }

            // Transpose outside ExecutionLock.
            for (int b = 0; b < batch; b++)
            {
                int baseT = (int)batchMetaHost[b * 4 + 0];
                int f = inputs[b].Frames;
                var dst = results[b];
                for (int i = 0; i < f; i++)
                {
                    int row = (baseT + i) * Mel;
                    for (int c = 0; c < Mel; c++) dst[c * f + i] = velT[row + c];
                }
            }
            return results;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xT);
            ArrayPool<float>.Shared.Return(velT);
        }
    }

    private void RecordSingleDiTForward(
        VulkanGraphRecorder rec,
        VulkanBufferSlice xTView,
        VulkanBufferSlice timeInSlice,
        VulkanBufferSlice staticSlice,
        VulkanBufferSlice hidden,
        VulkanBufferSlice hiddenAlt,
        VulkanBufferSlice conv1View,
        VulkanBufferSlice normModView,
        VulkanBufferSlice qView,
        VulkanBufferSlice kView,
        VulkanBufferSlice vView,
        VulkanBufferSlice attnView,
        VulkanBufferSlice projView,
        VulkanBufferSlice interView,
        VulkanBufferSlice inter2View,
        VulkanBufferSlice ffOutView,
        VulkanBufferSlice velTView,
        VulkanBufferSlice velOutView,
        VulkanBufferSlice qCm,
        VulkanBufferSlice kCm,
        VulkanBufferSlice vCm,
        VulkanBufferSlice projCm,
        VulkanBufferSlice interCm,
        VulkanBufferSlice ffOutCm,
        VulkanBufferSlice aLow1024,
        VulkanBufferSlice aLow2048,
        uint uT,
        uint tPad,
        uint hiddenCount,
        ulong modBytes)
    {
        // GPU time_mlp: 256 -> 1024 SiLU -> 1024 SiLU.
        VulkanCfmOps.CfmMatVecBias(rec, _timeW0, timeInSlice, _timeB0, _timeH, Hidden, TimeIn, applySilu: true, _subgroupSize);
        VulkanCfmOps.CfmMatVecBias(rec, _timeW2, _timeH, _timeB2, _timeEmb, Hidden, Hidden, applySilu: true, _subgroupSize);

        // Input projection (always F32) + staticCond + 2x SLM-tiled grouped Conv1d k=31.
        RecordLinearF32(rec, xTView, _inputProjW, hidden, uT, Hidden, Mel);
        VulkanCfmOps.Axpy(rec, hidden, staticSlice, hiddenAlt, hiddenCount);
        (hidden, hiddenAlt) = (hiddenAlt, hidden);

        VulkanCfmOps.CfmGroupedConv31(rec, hidden, _conv0W, _conv0B, hidden, conv1View, uT, hasResidual: false);
        VulkanCfmOps.CfmGroupedConv31(rec, conv1View, _conv2W, _conv2B, hidden, hiddenAlt, uT, hasResidual: true);
        (hidden, hiddenAlt) = (hiddenAlt, hidden);

        for (int n = 0; n < Blocks; n++)
        {
            var block = _blocks[n];
            if (_useFp16)
                VulkanCfmOps.CfmMatVecBiasFp16W(rec, block.AttnNormWeight, _timeEmb, block.AttnNormBias, _mod, 6 * Hidden, Hidden, applySilu: false, _subgroupSize);
            else
                VulkanCfmOps.CfmMatVecBias(rec, block.AttnNormWeight, _timeEmb, block.AttnNormBias, _mod, 6 * Hidden, Hidden, applySilu: false, _subgroupSize);
            if (_useFp16)
            {
                VulkanCfmOps.CfmLayerNormModulateFp16(rec, hidden, Sub(_mod, 0, modBytes), Sub(_mod, modBytes, modBytes),
                    aLow1024, uT, tPad, LayerNormEps);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.QWeight, qCm, tPad, Hidden, Hidden, barrierAfter: false);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.KWeight, kCm, tPad, Hidden, Hidden, barrierAfter: false);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.VWeight, vCm, tPad, Hidden, Hidden, barrierAfter: true);
            }
            else
            {
                VulkanCfmOps.CfmLayerNormModulate(rec, hidden, Sub(_mod, 0, modBytes), Sub(_mod, modBytes, modBytes),
                    normModView, uT, LayerNormEps);
                RecordLinearF32(rec, normModView, block.QWeight, qView, uT, Hidden, Hidden, barrierAfter: false);
                RecordLinearF32(rec, normModView, block.KWeight, kView, uT, Hidden, Hidden, barrierAfter: false);
                RecordLinearF32(rec, normModView, block.VWeight, vView, uT, Hidden, Hidden, barrierAfter: true);
            }
            VulkanCfmOps.CfmBiasRope(rec, qView, kView, vView, block.QBias, block.KBias, block.VBias, _ropeFreq, uT);
            if (_useFp16)
            {
                VulkanCfmOps.CfmAttentionFp16(rec, qView, kView, vView, aLow1024, uT, tPad, _useSubgroupClusteredAttn);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.OutWeight, projCm, tPad, Hidden, Hidden);
            }
            else
            {
                VulkanCfmOps.CfmAttention(rec, qView, kView, vView, attnView, uT, _useSubgroup32Attn, _useSubgroupClusteredAttn);
                RecordLinearF32(rec, attnView, block.OutWeight, projView, uT, Hidden, Hidden);
            }
            VulkanCfmOps.CfmGateResidual(rec, projView, block.OutBias, Sub(_mod, 2 * modBytes, modBytes),
                hidden, hiddenAlt, uT, Hidden);
            (hidden, hiddenAlt) = (hiddenAlt, hidden);

            if (_useFp16)
            {
                VulkanCfmOps.CfmLayerNormModulateFp16(rec, hidden, Sub(_mod, 3 * modBytes, modBytes), Sub(_mod, 4 * modBytes, modBytes),
                    aLow1024, uT, tPad, LayerNormEps);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.Ff1Weight, interCm, tPad, Ffn, Hidden);
            }
            else
            {
                VulkanCfmOps.CfmLayerNormModulate(rec, hidden, Sub(_mod, 3 * modBytes, modBytes), Sub(_mod, 4 * modBytes, modBytes),
                    normModView, uT, LayerNormEps);
                RecordLinearF32(rec, normModView, block.Ff1Weight, interView, uT, Ffn, Hidden);
            }
            if (_useFp16)
            {
                VulkanCfmOps.CfmBiasGeluFp16(rec, interView, block.Ff1Bias, aLow2048, uT, tPad);
                VulkanCfmOps.GemmFp16Cm(rec, aLow2048, block.Ff2Weight, ffOutCm, tPad, Hidden, Ffn);
            }
            else
            {
                VulkanCfmOps.CfmBiasGeluF32(rec, interView, block.Ff1Bias, inter2View, uT);
                RecordLinearF32(rec, inter2View, block.Ff2Weight, ffOutView, uT, Hidden, Ffn);
            }
            VulkanCfmOps.CfmGateResidual(rec, ffOutView, block.Ff2Bias, Sub(_mod, 5 * modBytes, modBytes),
                hidden, hiddenAlt, uT, Hidden);
            (hidden, hiddenAlt) = (hiddenAlt, hidden);
        }

        VulkanCfmOps.CfmMatVecBias(rec, _normOutW, _timeEmb, _normOutB, _modOut, 2 * Hidden, Hidden, applySilu: false, _subgroupSize);
        VulkanCfmOps.CfmLayerNormModulate(rec, hidden, Sub(_modOut, modBytes, modBytes), Sub(_modOut, 0, modBytes),
            normModView, uT, LayerNormEps);
        RecordLinearF32(rec, normModView, _projOutW, velTView, uT, Mel, Hidden);
        VulkanCfmOps.BiasAct(rec, velTView, _projOutB, velOutView, uT, Mel, VulkanActivation.None);
    }

    private void RecordBatchDiTForward(
        VulkanGraphRecorder rec,
        VulkanBufferSlice xTView,
        VulkanBufferSlice staticView,
        VulkanBufferSlice metaView,
        VulkanBufferSlice timeInView,
        VulkanBufferSlice timeHView,
        VulkanBufferSlice timeEmbView,
        VulkanBufferSlice modView,
        VulkanBufferSlice modOutView,
        VulkanBufferSlice hidden,
        VulkanBufferSlice hiddenAlt,
        VulkanBufferSlice conv1View,
        VulkanBufferSlice normModView,
        VulkanBufferSlice qView,
        VulkanBufferSlice kView,
        VulkanBufferSlice vView,
        VulkanBufferSlice attnView,
        VulkanBufferSlice projView,
        VulkanBufferSlice interView,
        VulkanBufferSlice inter2View,
        VulkanBufferSlice ffOutView,
        VulkanBufferSlice velTView,
        VulkanBufferSlice velOutView,
        VulkanBufferSlice qCm,
        VulkanBufferSlice kCm,
        VulkanBufferSlice vCm,
        VulkanBufferSlice projCm,
        VulkanBufferSlice interCm,
        VulkanBufferSlice ffOutCm,
        VulkanBufferSlice aLow1024,
        VulkanBufferSlice aLow2048,
        uint uSum,
        uint uMax,
        uint uB,
        uint uU,
        uint tPad,
        uint hiddenCount)
    {
        // GPU time_mlp per distinct t (reads time_mlp weights ONCE).
        VulkanCfmOps.CfmMatVecBiasBatch(rec, _timeW0, timeInView, _timeB0, timeHView, Hidden, TimeIn, uU, applySilu: true, _subgroupSize);
        VulkanCfmOps.CfmMatVecBiasBatch(rec, _timeW2, timeHView, _timeB2, timeEmbView, Hidden, Hidden, uU, applySilu: true, _subgroupSize);

        // Input projection (flattened [sumFrames, 100] x [100, 1024]) + staticCond + 2x isolated grouped Conv1d k=31.
        RecordLinearF32(rec, xTView, _inputProjW, hidden, uSum, Hidden, Mel);
        VulkanCfmOps.Axpy(rec, hidden, staticView, hiddenAlt, hiddenCount);
        (hidden, hiddenAlt) = (hiddenAlt, hidden);

        VulkanCfmOps.CfmGroupedConv31Batch(rec, hidden, _conv0W, _conv0B, hidden, conv1View, metaView, uMax, uB, hasResidual: false);
        VulkanCfmOps.CfmGroupedConv31Batch(rec, conv1View, _conv2W, _conv2B, hidden, hiddenAlt, metaView, uMax, uB, hasResidual: true);
        (hidden, hiddenAlt) = (hiddenAlt, hidden);

        const uint ModStride = 6u * Hidden;
        for (int n = 0; n < Blocks; n++)
        {
            var block = _blocks[n];
            if (_useFp16)
                VulkanCfmOps.CfmMatVecBiasBatchFp16W(rec, block.AttnNormWeight, timeEmbView, block.AttnNormBias,
                    modView, 6 * Hidden, Hidden, uU, applySilu: false, _subgroupSize);
            else
                VulkanCfmOps.CfmMatVecBiasBatch(rec, block.AttnNormWeight, timeEmbView, block.AttnNormBias,
                    modView, 6 * Hidden, Hidden, uU, applySilu: false, _subgroupSize);
            if (_useFp16)
            {
                VulkanCfmOps.CfmLayerNormModulateBatchFp16(rec, hidden, modView, metaView, aLow1024,
                    uSum, tPad, uB, ModStride, 0u, Hidden, LayerNormEps);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.QWeight, qCm, tPad, Hidden, Hidden, barrierAfter: false);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.KWeight, kCm, tPad, Hidden, Hidden, barrierAfter: false);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.VWeight, vCm, tPad, Hidden, Hidden, barrierAfter: true);
            }
            else
            {
                VulkanCfmOps.CfmLayerNormModulateBatch(rec, hidden, modView, metaView, normModView,
                    uSum, uB, ModStride, 0u, Hidden, LayerNormEps);
                RecordLinearF32(rec, normModView, block.QWeight, qView, uSum, Hidden, Hidden, barrierAfter: false);
                RecordLinearF32(rec, normModView, block.KWeight, kView, uSum, Hidden, Hidden, barrierAfter: false);
                RecordLinearF32(rec, normModView, block.VWeight, vView, uSum, Hidden, Hidden, barrierAfter: true);
            }
            VulkanCfmOps.CfmBiasRopeBatch(rec, qView, kView, vView, block.QBias, block.KBias, block.VBias,
                _ropeFreq, metaView, uSum, uB);
            if (_useFp16)
            {
                VulkanCfmOps.CfmAttentionBatchFp16(rec, qView, kView, vView, aLow1024, metaView, uMax, uB, _useSubgroupClusteredAttn);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.OutWeight, projCm, tPad, Hidden, Hidden);
            }
            else
            {
                VulkanCfmOps.CfmAttentionBatch(rec, qView, kView, vView, attnView, metaView, uMax, uB, _useSubgroup32Attn, _useSubgroupClusteredAttn);
                RecordLinearF32(rec, attnView, block.OutWeight, projView, uSum, Hidden, Hidden);
            }
            VulkanCfmOps.CfmGateResidualBatch(rec, projView, block.OutBias, modView, hidden, hiddenAlt,
                metaView, uSum, Hidden, uB, ModStride, 2u * Hidden);
            (hidden, hiddenAlt) = (hiddenAlt, hidden);

            if (_useFp16)
            {
                VulkanCfmOps.CfmLayerNormModulateBatchFp16(rec, hidden, modView, metaView, aLow1024,
                    uSum, tPad, uB, ModStride, 3u * Hidden, 4u * Hidden, LayerNormEps);
                VulkanCfmOps.GemmFp16Cm(rec, aLow1024, block.Ff1Weight, interCm, tPad, Ffn, Hidden);
            }
            else
            {
                VulkanCfmOps.CfmLayerNormModulateBatch(rec, hidden, modView, metaView, normModView,
                    uSum, uB, ModStride, 3u * Hidden, 4u * Hidden, LayerNormEps);
                RecordLinearF32(rec, normModView, block.Ff1Weight, interView, uSum, Ffn, Hidden);
            }
            if (_useFp16)
            {
                VulkanCfmOps.CfmBiasGeluFp16(rec, interView, block.Ff1Bias, aLow2048, uSum, tPad);
                VulkanCfmOps.GemmFp16Cm(rec, aLow2048, block.Ff2Weight, ffOutCm, tPad, Hidden, Ffn);
            }
            else
            {
                VulkanCfmOps.CfmBiasGeluF32(rec, interView, block.Ff1Bias, inter2View, uSum);
                RecordLinearF32(rec, inter2View, block.Ff2Weight, ffOutView, uSum, Hidden, Ffn);
            }
            VulkanCfmOps.CfmGateResidualBatch(rec, ffOutView, block.Ff2Bias, modView, hidden, hiddenAlt,
                metaView, uSum, Hidden, uB, ModStride, 5u * Hidden);
            (hidden, hiddenAlt) = (hiddenAlt, hidden);
        }

        // Note norm_out layout: scale at offset 0, shift at offset Hidden.
        VulkanCfmOps.CfmMatVecBiasBatch(rec, _normOutW, timeEmbView, _normOutB, modOutView,
            2 * Hidden, Hidden, uU, applySilu: false, _subgroupSize);
        VulkanCfmOps.CfmLayerNormModulateBatch(rec, hidden, modOutView, metaView, normModView,
            uSum, uB, 2u * Hidden, Hidden, 0u, LayerNormEps);
        RecordLinearF32(rec, normModView, _projOutW, velTView, uSum, Mel, Hidden);
        VulkanCfmOps.BiasAct(rec, velTView, _projOutB, velOutView, uSum, Mel, VulkanActivation.None);
    }

    private void EnsureOdeTimeBuffer(int steps)
    {
        if (_odeTimeBuffer != null && _odeTimeMaxSteps >= steps) return;
        _odeTimeBuffer?.Dispose();
        int capSteps = Math.Max(steps, 32);
        ulong bytes = checked((ulong)capSteps * TimeIn * 4UL);
        _odeTimeBuffer = _runtime.Context.CreateBuffer(bytes, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
        _odeTimeMaxSteps = capSteps;
    }

    /// <summary>
    /// Runs a full multi-step CFM Euler ODE integration on the GPU, keeping the latent tensor
    /// resident in device memory across steps and downloading only the final latent once per session.
    /// Executes CFG combination, Euler updates, and prompt-frame masking on the GPU, while honoring
    /// cooperative cancellation and Normal-priority preemption between bounded step chunks.
    /// </summary>
    public float[] RunOde(
        float[] initialX,
        int frames,
        int promptLen,
        int steps,
        float stepSize,
        float cfg,
        float[] positiveCond,
        float[]? negativeCond,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5CfmStep));
        if (_runtime == null) throw new NotSupportedException("GPU ODE requires a live VulkanRuntime.");
        cancellationToken.ThrowIfCancellationRequested();
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (promptLen < 0 || promptLen > frames) throw new ArgumentOutOfRangeException(nameof(promptLen));
        if (steps < 0) throw new ArgumentOutOfRangeException(nameof(steps));
        if (initialX == null) throw new ArgumentNullException(nameof(initialX));
        if (positiveCond == null) throw new ArgumentNullException(nameof(positiveCond));
        if (initialX.Length != Mel * frames)
            throw new ArgumentException($"x expects [100,{frames}] = {Mel * frames}, got {initialX.Length}");
        if (positiveCond.Length != frames * Hidden)
            throw new ArgumentException($"positiveCond expects [{frames},1024] = {frames * Hidden}, got {positiveCond.Length}");
        bool hasCfg = cfg > 1e-5f;
        if (hasCfg)
        {
            if (negativeCond == null) throw new ArgumentNullException(nameof(negativeCond));
            if (negativeCond.Length != frames * Hidden)
                throw new ArgumentException($"negativeCond expects [{frames},1024] = {frames * Hidden}, got {negativeCond.Length}");
        }

        if (steps == 0)
        {
            var copy = (float[])initialX.Clone();
            for (int c = 0; c < Mel; c++) Array.Clear(copy, c * frames, promptLen);
            return copy;
        }

        int singleMelElems = checked(frames * Mel);
        int sumFrames = hasCfg ? checked(frames * 2) : frames;
        int totalMelElems = checked(sumFrames * Mel);
        float[] xT = ArrayPool<float>.Shared.Rent(totalMelElems);
        float[] outT = ArrayPool<float>.Shared.Rent(singleMelElems);
        float[] allTimeSinCos = ArrayPool<float>.Shared.Rent(checked(steps * TimeIn));
        try
        {
            for (int i = 0; i < frames; i++)
            {
                int row = i * Mel;
                if (i < promptLen)
                {
                    Array.Clear(xT, row, Mel);
                }
                else
                {
                    for (int c = 0; c < Mel; c++)
                        xT[row + c] = initialX[c * frames + i];
                }
            }
            if (hasCfg)
                Array.Copy(xT, 0, xT, singleMelElems, singleMelElems);

            for (int s = 0; s < steps; s++)
                FillTimeSinCos(s * stepSize, allTimeSinCos.AsSpan(s * TimeIn, TimeIn));

            int stepsPerChunk = OdeStepsPerChunkOverride ?? (priority == BatchPriority.Normal
                ? DefaultNormalOdeStepsPerChunk
                : (cancellationToken.CanBeCanceled ? DefaultHighCancellableOdeStepsPerChunk : steps));
            stepsPerChunk = Math.Clamp(stepsPerChunk, 1, steps);

            uint uFrames = (uint)frames;
            uint uSum = (uint)sumFrames;
            uint tPad = (uint)PadUp64(sumFrames);
            uint hiddenCount = checked(uSum * Hidden);
            ulong singleMelBytes = checked((ulong)uFrames * Mel * 4UL);
            ulong totalMelBytes = checked((ulong)uSum * Mel * 4UL);
            ulong allTimeBytes = checked((ulong)steps * TimeIn * 4UL);
            ulong hiddenBytes = (ulong)hiddenCount * 4UL;
            ulong ffnBytes = checked((ulong)uSum * Ffn * 4UL);
            ulong modBytes = Hidden * 4UL;

            var ctx = _runtime.Context;
            var api = ctx.DeviceApi;
            var output = new float[singleMelElems];

            lock (_modelLock)
            {
                LastOdeSubmitCount = 0;
                LastOdeDownloadCount = 0;
                LastOdeYieldCount = 0;
                EnsureOdeTimeBuffer(steps);
                var odeTimeSlice = new VulkanBufferSlice(_odeTimeBuffer!, 0, allTimeBytes);

                if (hasCfg)
                {
                    EnsureBatchWorkspace(sumFrames);
                    var inputs = new V5CfmStepInput[]
                    {
                        new(initialX, frames, 0f, positiveCond),
                        new(initialX, frames, 0f, negativeCond!),
                    };
                    var staticPlan = _batchStaticCache!.PrepareBatch(inputs, Hidden * 4UL, Align);
                    ulong metaBytes = 2UL * 16UL;
                    ulong timeUpOff = Align(totalMelBytes);
                    ulong metaUpOff = timeUpOff + Align(allTimeBytes);
                    ulong staticUpOff = metaUpOff + Align(metaBytes);
                    ulong upNeed = staticUpOff + staticPlan.StagingBytes;
                    EnsureBatchStaging(upNeed, Align(singleMelBytes));

                    var metaHost = new uint[]
                    {
                        0u, uFrames, 0u, 0u,
                        uFrames, uFrames, 0u, 0u,
                    };

                    MemoryMarshal.AsBytes(xT.AsSpan(0, totalMelElems)).CopyTo(new Span<byte>(_uploadPtr, (int)totalMelBytes));
                    MemoryMarshal.AsBytes(allTimeSinCos.AsSpan(0, steps * TimeIn)).CopyTo(new Span<byte>((byte*)_uploadPtr + timeUpOff, (int)allTimeBytes));
                    MemoryMarshal.AsBytes(metaHost.AsSpan()).CopyTo(new Span<byte>((byte*)_uploadPtr + metaUpOff, (int)metaBytes));
                    if (!staticPlan.ExactBStaticMatch)
                    {
                        for (int b = 0; b < 2; b++)
                        {
                            var slot = staticPlan.Slots[b];
                            if (slot.Action == StaticSlotCopyAction.UploadToCacheAndBStatic)
                            {
                                var cond = inputs[b].StaticCond;
                                ulong dstOff = staticUpOff + slot.StagingOffset;
                                MemoryMarshal.AsBytes(cond.AsSpan()).CopyTo(new Span<byte>((byte*)_uploadPtr + dstOff, cond.Length * 4));
                            }
                        }
                    }

                    var xTView = Sub(_xT, 0, totalMelBytes);
                    var staticView = Sub(_bStatic, 0, hiddenBytes);
                    var metaView = Sub(_bMeta, 0, metaBytes);
                    var timeHView = Sub(_bTimeH, 0, Hidden * 4UL);
                    var timeEmbView = Sub(_bTimeEmb, 0, Hidden * 4UL);
                    var modView = Sub(_bMod, 0, 6UL * Hidden * 4UL);
                    var modOutView = Sub(_bModOut, 0, 2UL * Hidden * 4UL);
                    var hidden = Sub(_hidden, 0, hiddenBytes);
                    var hiddenAlt = Sub(_hiddenAlt, 0, hiddenBytes);
                    var conv1View = Sub(_conv1, 0, hiddenBytes);
                    var normModView = Sub(_normMod, 0, hiddenBytes);
                    var qView = Sub(_q, 0, hiddenBytes);
                    var kView = Sub(_k, 0, hiddenBytes);
                    var vView = Sub(_v, 0, hiddenBytes);
                    var attnView = Sub(_attn, 0, hiddenBytes);
                    var projView = Sub(_proj, 0, hiddenBytes);
                    var interView = Sub(_inter, 0, ffnBytes);
                    var inter2View = Sub(_inter2, 0, ffnBytes);
                    var ffOutView = Sub(_ffOut, 0, hiddenBytes);
                    var velTView = Sub(_velT, 0, totalMelBytes);
                    var velOutView = Sub(_velOut, 0, totalMelBytes);

                    VulkanBufferSlice qCm = default, kCm = default, vCm = default, projCm = default, interCm = default, ffOutCm = default;
                    VulkanBufferSlice aLow1024 = default, aLow2048 = default;
                    if (_useFp16)
                    {
                        ulong padHiddenBytes = (ulong)tPad * Hidden * 4UL;
                        ulong padFfnBytes = (ulong)tPad * Ffn * 4UL;
                        qCm = Sub(_q, 0, padHiddenBytes);
                        kCm = Sub(_k, 0, padHiddenBytes);
                        vCm = Sub(_v, 0, padHiddenBytes);
                        projCm = Sub(_proj, 0, padHiddenBytes);
                        interCm = Sub(_inter, 0, padFfnBytes);
                        ffOutCm = Sub(_ffOut, 0, padHiddenBytes);
                        aLow1024 = Sub(_aLow1024, 0, (ulong)tPad * Hidden * 2UL);
                        aLow2048 = Sub(_aLow2048, 0, (ulong)tPad * Ffn * 2UL);
                    }

                    bool committedStatic = false;
                    var lease = _runtime.Scheduler.Acquire(priority, cancellationToken);
                    try
                    {
                        int chunkIdx = 0;
                        for (int stepStart = 0; stepStart < steps; stepStart += stepsPerChunk)
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            int stepEnd = Math.Min(steps, stepStart + stepsPerChunk);
                            bool isFirst = stepStart == 0;
                            bool isLast = stepEnd == steps;

                            var rec = _recorder;
                            rec.Begin(cancellationToken);
                            try
                            {
                                var cmd = rec.CommandBuffer;
                                if (isFirst)
                                {
                                    rec.MemoryBarrier(VkPipelineStageFlags.Host, VkAccessFlags.HostWrite,
                                        VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                                    var upX = new VkBufferCopy { srcOffset = 0, dstOffset = xTView.Offset, size = totalMelBytes };
                                    var upTime = new VkBufferCopy { srcOffset = timeUpOff, dstOffset = odeTimeSlice.Offset, size = allTimeBytes };
                                    var upMeta = new VkBufferCopy { srcOffset = metaUpOff, dstOffset = metaView.Offset, size = metaBytes };
                                    api.vkCmdCopyBuffer(cmd, _uploadStaging!.Buffer, xTView.Buffer.Buffer, 1, &upX);
                                    api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, odeTimeSlice.Buffer.Buffer, 1, &upTime);
                                    api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, metaView.Buffer.Buffer, 1, &upMeta);
                                    if (!staticPlan.ExactBStaticMatch)
                                    {
                                        for (int b = 0; b < 2; b++)
                                        {
                                            var slot = staticPlan.Slots[b];
                                            int baseT = (int)metaHost[b * 4 + 0];
                                            ulong bStaticDstOff = staticView.Offset + (ulong)baseT * Hidden * 4UL;
                                            ulong entryBytes = slot.ByteSize;
                                            if (slot.Action == StaticSlotCopyAction.UploadToCacheAndBStatic)
                                            {
                                                ulong srcOff = staticUpOff + slot.StagingOffset;
                                                var toCache = new VkBufferCopy { srcOffset = srcOff, dstOffset = 0, size = entryBytes };
                                                var toBatch = new VkBufferCopy { srcOffset = srcOff, dstOffset = bStaticDstOff, size = entryBytes };
                                                api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, slot.CacheBuffer!.Buffer, 1, &toCache);
                                                api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, staticView.Buffer.Buffer, 1, &toBatch);
                                            }
                                            else if (slot.Action == StaticSlotCopyAction.CopyFromStagingToBStatic)
                                            {
                                                ulong srcOff = staticUpOff + slot.StagingOffset;
                                                var toBatch = new VkBufferCopy { srcOffset = srcOff, dstOffset = bStaticDstOff, size = entryBytes };
                                                api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, staticView.Buffer.Buffer, 1, &toBatch);
                                            }
                                            else if (slot.Action == StaticSlotCopyAction.CopyFromCacheToBStatic)
                                            {
                                                var d2d = new VkBufferCopy { srcOffset = 0, dstOffset = bStaticDstOff, size = entryBytes };
                                                api.vkCmdCopyBuffer(cmd, slot.CacheBuffer!.Buffer, staticView.Buffer.Buffer, 1, &d2d);
                                            }
                                        }
                                    }
                                    if (_useFp16 && tPad > uSum)
                                    {
                                        ulong tailOffset = aLow1024.Offset + (ulong)uSum * Hidden * 2UL;
                                        ulong tailBytes = (ulong)(tPad - uSum) * Hidden * 2UL;
                                        api.vkCmdFillBuffer(cmd, aLow1024.Buffer!.Buffer, tailOffset, tailBytes, 0u);
                                    }
                                    rec.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                                        VkPipelineStageFlags.ComputeShader,
                                        _useFp16 && tPad > uSum
                                            ? VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite
                                            : VkAccessFlags.ShaderRead);
                                }

                                for (int s = stepStart; s < stepEnd; s++)
                                {
                                    var timeInStep = Sub(odeTimeSlice, (ulong)s * TimeIn * 4UL, TimeIn * 4UL);
                                    RecordBatchDiTForward(rec, xTView, staticView, metaView, timeInStep, timeHView, timeEmbView,
                                        modView, modOutView, hidden, hiddenAlt, conv1View, normModView,
                                        qView, kView, vView, attnView, projView, interView, inter2View, ffOutView,
                                        velTView, velOutView,
                                        qCm, kCm, vCm, projCm, interCm, ffOutCm, aLow1024, aLow2048,
                                        uSum, uFrames, 2u, 1u, tPad, hiddenCount);
                                    VulkanCfmOps.CfmEulerStep(rec, xTView, velOutView, uFrames, Mel, (uint)promptLen, stepSize, cfg, hasCfg: true);
                                }

                                if (isLast)
                                {
                                    rec.MemoryBarrier(VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
                                        VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                                    var dlX = new VkBufferCopy { srcOffset = xTView.Offset, dstOffset = 0, size = singleMelBytes };
                                    api.vkCmdCopyBuffer(cmd, xTView.Buffer.Buffer, _downloadStaging!.Buffer, 1, &dlX);
                                    rec.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                                        VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
                                    LastOdeDownloadCount++;
                                }

                                rec.EndAndWait();
                                LastOdeSubmitCount++;
                                if (isFirst && !committedStatic)
                                {
                                    _batchStaticCache.CommitBatch(inputs, staticPlan);
                                    committedStatic = true;
                                }
                            }
                            catch
                            {
                                if (rec.IsRecording) rec.Abort();
                                throw;
                            }

                            if (!isLast)
                            {
                                OnOdeChunkBoundary?.Invoke(chunkIdx++);
                                cancellationToken.ThrowIfCancellationRequested();
                                if (priority == BatchPriority.Normal && _runtime.Scheduler.HighQueueDepth > 0)
                                {
                                    lease.Dispose();
                                    lease = null;
                                    LastOdeYieldCount++;
                                    lease = _runtime.Scheduler.Acquire(priority, cancellationToken);
                                }
                            }
                        }
                    }
                    finally
                    {
                        lease?.Dispose();
                    }
                }
                else
                {
                    EnsureWorkspace(frames);
                    var (staticSlice, copyStatic, staticSlot) = PrepareStaticSlot(positiveCond, frames);
                    ulong timeUpOff = Align(singleMelBytes);
                    ulong staticUpOff = timeUpOff + Align(allTimeBytes);
                    ulong upNeed = staticUpOff + (copyStatic ? Align(hiddenBytes) : 0UL);
                    EnsureBatchStaging(upNeed, Align(singleMelBytes));

                    MemoryMarshal.AsBytes(xT.AsSpan(0, singleMelElems)).CopyTo(new Span<byte>(_uploadPtr, (int)singleMelBytes));
                    MemoryMarshal.AsBytes(allTimeSinCos.AsSpan(0, steps * TimeIn)).CopyTo(new Span<byte>((byte*)_uploadPtr + timeUpOff, (int)allTimeBytes));
                    if (copyStatic)
                        MemoryMarshal.AsBytes(positiveCond.AsSpan()).CopyTo(new Span<byte>((byte*)_uploadPtr + staticUpOff, (int)hiddenBytes));

                    var xTView = Sub(_xT, 0, singleMelBytes);
                    var hidden = Sub(_hidden, 0, hiddenBytes);
                    var hiddenAlt = Sub(_hiddenAlt, 0, hiddenBytes);
                    var conv1View = Sub(_conv1, 0, hiddenBytes);
                    var normModView = Sub(_normMod, 0, hiddenBytes);
                    var qView = Sub(_q, 0, hiddenBytes);
                    var kView = Sub(_k, 0, hiddenBytes);
                    var vView = Sub(_v, 0, hiddenBytes);
                    var attnView = Sub(_attn, 0, hiddenBytes);
                    var projView = Sub(_proj, 0, hiddenBytes);
                    var interView = Sub(_inter, 0, ffnBytes);
                    var inter2View = Sub(_inter2, 0, ffnBytes);
                    var ffOutView = Sub(_ffOut, 0, hiddenBytes);
                    var velTView = Sub(_velT, 0, singleMelBytes);
                    var velOutView = Sub(_velOut, 0, singleMelBytes);

                    VulkanBufferSlice qCm = default, kCm = default, vCm = default, projCm = default, interCm = default, ffOutCm = default;
                    VulkanBufferSlice aLow1024 = default, aLow2048 = default;
                    if (_useFp16)
                    {
                        ulong padHiddenBytes = (ulong)tPad * Hidden * 4UL;
                        ulong padFfnBytes = (ulong)tPad * Ffn * 4UL;
                        qCm = Sub(_q, 0, padHiddenBytes);
                        kCm = Sub(_k, 0, padHiddenBytes);
                        vCm = Sub(_v, 0, padHiddenBytes);
                        projCm = Sub(_proj, 0, padHiddenBytes);
                        interCm = Sub(_inter, 0, padFfnBytes);
                        ffOutCm = Sub(_ffOut, 0, padHiddenBytes);
                        aLow1024 = Sub(_aLow1024, 0, (ulong)tPad * Hidden * 2UL);
                        aLow2048 = Sub(_aLow2048, 0, (ulong)tPad * Ffn * 2UL);
                    }

                    bool committedStatic = false;
                    var lease = _runtime.Scheduler.Acquire(priority, cancellationToken);
                    try
                    {
                        int chunkIdx = 0;
                        for (int stepStart = 0; stepStart < steps; stepStart += stepsPerChunk)
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            int stepEnd = Math.Min(steps, stepStart + stepsPerChunk);
                            bool isFirst = stepStart == 0;
                            bool isLast = stepEnd == steps;

                            var rec = _recorder;
                            rec.Begin(cancellationToken);
                            try
                            {
                                var cmd = rec.CommandBuffer;
                                if (isFirst)
                                {
                                    rec.MemoryBarrier(VkPipelineStageFlags.Host, VkAccessFlags.HostWrite,
                                        VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                                    var upX = new VkBufferCopy { srcOffset = 0, dstOffset = xTView.Offset, size = singleMelBytes };
                                    var upTime = new VkBufferCopy { srcOffset = timeUpOff, dstOffset = odeTimeSlice.Offset, size = allTimeBytes };
                                    api.vkCmdCopyBuffer(cmd, _uploadStaging!.Buffer, xTView.Buffer.Buffer, 1, &upX);
                                    api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, odeTimeSlice.Buffer.Buffer, 1, &upTime);
                                    if (copyStatic)
                                    {
                                        var upStatic = new VkBufferCopy { srcOffset = staticUpOff, dstOffset = staticSlice.Offset, size = hiddenBytes };
                                        api.vkCmdCopyBuffer(cmd, _uploadStaging.Buffer, staticSlice.Buffer.Buffer, 1, &upStatic);
                                    }
                                    rec.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                                        VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead);
                                }

                                for (int s = stepStart; s < stepEnd; s++)
                                {
                                    var timeInStep = Sub(odeTimeSlice, (ulong)s * TimeIn * 4UL, TimeIn * 4UL);
                                    RecordSingleDiTForward(rec, xTView, timeInStep, staticSlice,
                                        hidden, hiddenAlt, conv1View, normModView,
                                        qView, kView, vView, attnView, projView, interView, inter2View, ffOutView,
                                        velTView, velOutView,
                                        qCm, kCm, vCm, projCm, interCm, ffOutCm, aLow1024, aLow2048,
                                        uFrames, tPad, hiddenCount, modBytes);
                                    VulkanCfmOps.CfmEulerStep(rec, xTView, velOutView, uFrames, Mel, (uint)promptLen, stepSize, 0f, hasCfg: false);
                                }

                                if (isLast)
                                {
                                    rec.MemoryBarrier(VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
                                        VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                                    var dlX = new VkBufferCopy { srcOffset = xTView.Offset, dstOffset = 0, size = singleMelBytes };
                                    api.vkCmdCopyBuffer(cmd, xTView.Buffer.Buffer, _downloadStaging!.Buffer, 1, &dlX);
                                    rec.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                                        VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
                                    LastOdeDownloadCount++;
                                }

                                rec.EndAndWait();
                                LastOdeSubmitCount++;
                                if (isFirst && copyStatic && !committedStatic)
                                {
                                    _staticRefs[staticSlot] = positiveCond;
                                    _staticFrames[staticSlot] = frames;
                                    committedStatic = true;
                                }
                            }
                            catch
                            {
                                if (rec.IsRecording) rec.Abort();
                                throw;
                            }

                            if (!isLast)
                            {
                                OnOdeChunkBoundary?.Invoke(chunkIdx++);
                                cancellationToken.ThrowIfCancellationRequested();
                                if (priority == BatchPriority.Normal && _runtime.Scheduler.HighQueueDepth > 0)
                                {
                                    lease.Dispose();
                                    lease = null;
                                    LastOdeYieldCount++;
                                    lease = _runtime.Scheduler.Acquire(priority, cancellationToken);
                                }
                            }
                        }
                    }
                    finally
                    {
                        lease?.Dispose();
                    }
                }

                new ReadOnlySpan<float>(_downloadPtr, singleMelElems).CopyTo(outT.AsSpan(0, singleMelElems));
                if (TryTrimWorkspaceAfterCall(_workspace, ref _wsBelowThresholdStreak))
                    _wsMaxFrames = 0;
                if (_batchWorkspace != null && TryTrimWorkspaceAfterCall(_batchWorkspace, ref _batchWsBelowThresholdStreak))
                {
                    _wsMaxBatchFrames = 0;
                    InvalidateBatchStaticCache();
                }
            }

            for (int i = 0; i < frames; i++)
            {
                int row = i * Mel;
                for (int c = 0; c < Mel; c++) output[c * frames + i] = outT[row + c];
            }
            return output;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xT);
            ArrayPool<float>.Shared.Return(outT);
            ArrayPool<float>.Shared.Return(allTimeSinCos);
        }
    }

    public bool TrimWorkspace(ulong targetCapacityBytes = 0)
    {
        if (_disposed || _runtime == null) return false;
        lock (_modelLock)
        lock (_runtime.Context.SyncRoot)
        {
            return TrimWorkspaceLocked(targetCapacityBytes);
        }
    }

    public bool TryTrimWorkspace(ulong targetCapacityBytes = 0)
    {
        if (_disposed || _runtime == null) return false;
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

    private bool TryTrimWorkspaceAfterCall(VulkanArena arena, ref int belowThresholdStreak)
    {
        ulong capacity = arena.Capacity;
        ulong threshold = Math.Max(WorkspaceHighWaterThresholdBytes, WorkspaceTrimTargetBytes);
        if (capacity <= threshold)
        {
            belowThresholdStreak = 0;
            return false;
        }

        ulong outlierCeiling = WorkspaceOutlierCeilingBytes
            ?? (threshold <= ulong.MaxValue / 2 ? threshold * 2 : ulong.MaxValue);
        if (capacity > outlierCeiling)
        {
            belowThresholdStreak = 0;
            return arena.Trim(WorkspaceTrimTargetBytes, threshold);
        }

        if (arena.Used <= threshold)
        {
            belowThresholdStreak++;
            int required = Math.Max(1, WorkspaceTrimHysteresisCalls);
            if (belowThresholdStreak >= required)
            {
                belowThresholdStreak = 0;
                return arena.Trim(WorkspaceTrimTargetBytes, threshold);
            }
        }
        else
        {
            belowThresholdStreak = 0;
        }
        return false;
    }

    private bool TrimWorkspaceLocked(ulong targetCapacityBytes)
    {
        if (_disposed) return false;
        bool trimmed = false;
        _wsBelowThresholdStreak = 0;
        _batchWsBelowThresholdStreak = 0;
        if (_workspace != null && _workspace.Trim(targetCapacityBytes))
        {
            _wsMaxFrames = 0;
            trimmed = true;
        }
        if (_batchWorkspace != null && _batchWorkspace.Trim(targetCapacityBytes))
        {
            _wsMaxBatchFrames = 0;
            InvalidateBatchStaticCache();
            trimmed = true;
        }
        if (targetCapacityBytes == 0)
        {
            for (int i = 0; i < _staticSlots.Length; i++)
            {
                if (_staticSlots[i] != null)
                {
                    _staticSlots[i]!.Dispose();
                    _staticSlots[i] = null;
                    _staticRefs[i] = null;
                    _staticFrames[i] = 0;
                    trimmed = true;
                }
            }
            if (_odeTimeBuffer != null)
            {
                _odeTimeBuffer.Dispose();
                _odeTimeBuffer = null;
                _odeTimeMaxSteps = 0;
                trimmed = true;
            }
            if (ReleaseBatchStaticCache())
                trimmed = true;
        }
        return trimmed;
    }

    public void Dispose()
    {
        if (_disposed) return;
        DisposeStepBatch();
        _disposed = true;
        if (_runtime == null) return;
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
        foreach (var b in _staticSlots) { try { b?.Dispose(); } catch { } }
        try { _odeTimeBuffer?.Dispose(); _odeTimeBuffer = null; _odeTimeMaxSteps = 0; } catch { }
        try { _batchStaticCache?.Dispose(); } catch { }
        try { _batchWorkspace?.Dispose(); } catch { }
        try { _workspace.Dispose(); } catch { }
        try { _weights.Dispose(); } catch { }
        if (_ownsRuntime) _runtime.Dispose();
    }
}

internal enum StaticSlotCopyAction : byte
{
    None = 0,
    UploadToCacheAndBStatic = 1,
    CopyFromStagingToBStatic = 2,
    CopyFromCacheToBStatic = 3,
}

internal readonly struct BatchStaticSlotPlan<TBuffer> where TBuffer : class, IDisposable
{
    public BatchStaticSlotPlan(StaticSlotCopyAction action, TBuffer? cacheBuffer, int cacheIndex, ulong stagingOffset, ulong byteSize)
    {
        Action = action;
        CacheBuffer = cacheBuffer;
        CacheIndex = cacheIndex;
        StagingOffset = stagingOffset;
        ByteSize = byteSize;
    }

    public StaticSlotCopyAction Action { get; }
    public TBuffer? CacheBuffer { get; }
    public int CacheIndex { get; }
    public ulong StagingOffset { get; }
    public ulong ByteSize { get; }
}

internal readonly struct BatchStaticPlan<TBuffer> where TBuffer : class, IDisposable
{
    public BatchStaticPlan(bool exactBStaticMatch, ulong stagingBytes, BatchStaticSlotPlan<TBuffer>[] slots)
    {
        ExactBStaticMatch = exactBStaticMatch;
        StagingBytes = stagingBytes;
        Slots = slots;
    }

    public bool ExactBStaticMatch { get; }
    public ulong StagingBytes { get; }
    public BatchStaticSlotPlan<TBuffer>[] Slots { get; }
}

/// <summary>
/// Bounded multi-entry device-local LRU cache keyed by (float[] StaticCond, int Frames) reference identity,
/// paired with an ordered _bStatic layout tracker for the zero-copy fast path.
/// </summary>
internal sealed class StaticCondLruCache<TBuffer> : IDisposable where TBuffer : class, IDisposable
{
    private struct CacheEntry
    {
        public float[]? CondRef;
        public int Frames;
        public TBuffer? Buffer;
        public long LastUsedTick;
    }

    private readonly CacheEntry[] _entries;
    private readonly int _maxBatchSize;
    private readonly Func<ulong, TBuffer> _allocate;
    private readonly Func<TBuffer, ulong> _getSize;
    private readonly float[]?[] _bStaticRefs;
    private readonly int[] _bStaticFrames;
    private readonly BatchStaticSlotPlan<TBuffer>[] _planSlots;
    private int _bStaticCount;
    private long _clock;
    private bool _disposed;

    public StaticCondLruCache(int capacity, int maxBatchSize, Func<ulong, TBuffer> allocate, Func<TBuffer, ulong> getSize)
    {
        if (capacity < maxBatchSize)
            throw new ArgumentOutOfRangeException(nameof(capacity), $"Cache capacity ({capacity}) must be >= maxBatchSize ({maxBatchSize}).");
        _entries = new CacheEntry[capacity];
        _maxBatchSize = maxBatchSize;
        _allocate = allocate ?? throw new ArgumentNullException(nameof(allocate));
        _getSize = getSize ?? throw new ArgumentNullException(nameof(getSize));
        _bStaticRefs = new float[]?[maxBatchSize];
        _bStaticFrames = new int[maxBatchSize];
        _planSlots = new BatchStaticSlotPlan<TBuffer>[maxBatchSize];
    }

    public int Capacity => _entries.Length;

    public long DeviceBytes
    {
        get
        {
            long total = 0;
            for (int i = 0; i < _entries.Length; i++)
            {
                var buf = _entries[i].Buffer;
                if (buf != null) total += (long)_getSize(buf);
            }
            return total;
        }
    }

    /// <summary>Disposes all cached device buffers while keeping the cache reusable.</summary>
    public void ReleaseBuffers()
    {
        InvalidateBStaticLayout();
        for (int i = 0; i < _entries.Length; i++)
        {
            var buf = _entries[i].Buffer;
            _entries[i].Buffer = null;
            _entries[i].CondRef = null;
            _entries[i].Frames = 0;
            _entries[i].LastUsedTick = 0;
            try { buf?.Dispose(); } catch { }
        }
    }

    public void InvalidateBStaticLayout()
    {
        _bStaticCount = 0;
        Array.Clear(_bStaticRefs, 0, _bStaticRefs.Length);
        Array.Clear(_bStaticFrames, 0, _bStaticFrames.Length);
    }

    private int FindEntry(float[] cond, int frames)
    {
        for (int i = 0; i < _entries.Length; i++)
        {
            if (_entries[i].Buffer != null && _entries[i].Frames == frames && ReferenceEquals(_entries[i].CondRef, cond))
                return i;
        }
        return -1;
    }

    private int SelectLruVictim(long excludeAfterTick)
    {
        int victim = -1;
        long oldest = long.MaxValue;
        for (int i = 0; i < _entries.Length; i++)
        {
            if (_entries[i].LastUsedTick > excludeAfterTick) continue;
            if (_entries[i].Buffer == null) return i;
            if (_entries[i].CondRef == null && _entries[i].LastUsedTick < oldest)
            {
                oldest = _entries[i].LastUsedTick;
                victim = i;
            }
        }
        if (victim >= 0) return victim;
        for (int i = 0; i < _entries.Length; i++)
        {
            if (_entries[i].LastUsedTick > excludeAfterTick) continue;
            if (_entries[i].LastUsedTick < oldest)
            {
                oldest = _entries[i].LastUsedTick;
                victim = i;
            }
        }
        return victim >= 0 ? victim : 0;
    }

    public BatchStaticPlan<TBuffer> PrepareBatch(
        IReadOnlyList<V5CfmStepInput> inputs,
        ulong bytesPerFrame,
        Func<ulong, ulong> align)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(StaticCondLruCache<TBuffer>));
        int batch = inputs.Count;
        if (batch > _maxBatchSize)
            throw new ArgumentOutOfRangeException(nameof(inputs), $"Batch size {batch} exceeds maxBatchSize {_maxBatchSize}.");

        bool exactMatch = _bStaticCount == batch;
        if (exactMatch)
        {
            for (int b = 0; b < batch; b++)
            {
                if (_bStaticFrames[b] != inputs[b].Frames ||
                    !ReferenceEquals(_bStaticRefs[b], inputs[b].StaticCond))
                {
                    exactMatch = false;
                    break;
                }
            }
        }

        if (exactMatch)
        {
            for (int b = 0; b < batch; b++)
            {
                int idx = FindEntry(inputs[b].StaticCond, inputs[b].Frames);
                if (idx >= 0) _entries[idx].LastUsedTick = ++_clock;
            }
            return new BatchStaticPlan<TBuffer>(exactBStaticMatch: true, stagingBytes: 0, slots: _planSlots);
        }

        _bStaticCount = 0;
        long batchMinTick = _clock;

        // Pass 1: find and pin all device-local cache hits so Pass 2 cannot evict an entry needed by this batch.
        for (int b = 0; b < batch; b++)
        {
            var item = inputs[b];
            ulong entryBytes = checked((ulong)item.Frames * bytesPerFrame);
            int idx = FindEntry(item.StaticCond, item.Frames);
            if (idx >= 0)
            {
                _entries[idx].LastUsedTick = ++_clock;
                _planSlots[b] = new BatchStaticSlotPlan<TBuffer>(
                    StaticSlotCopyAction.CopyFromCacheToBStatic, _entries[idx].Buffer, idx, stagingOffset: 0, byteSize: entryBytes);
            }
            else
            {
                _planSlots[b] = new BatchStaticSlotPlan<TBuffer>(
                    StaticSlotCopyAction.None, cacheBuffer: null, cacheIndex: -1, stagingOffset: 0, byteSize: entryBytes);
            }
        }

        // Pass 2: allocate/evict LRU slots for misses (deduplicating identical refs within the same batch).
        ulong stagingBytes = 0;
        for (int b = 0; b < batch; b++)
        {
            if (_planSlots[b].Action != StaticSlotCopyAction.None) continue;

            var item = inputs[b];
            int dupOf = -1;
            for (int prev = 0; prev < b; prev++)
            {
                if (_planSlots[prev].Action == StaticSlotCopyAction.UploadToCacheAndBStatic &&
                    inputs[prev].Frames == item.Frames &&
                    ReferenceEquals(inputs[prev].StaticCond, item.StaticCond))
                {
                    dupOf = prev;
                    break;
                }
            }
            if (dupOf >= 0)
            {
                var src = _planSlots[dupOf];
                _planSlots[b] = new BatchStaticSlotPlan<TBuffer>(
                    StaticSlotCopyAction.CopyFromStagingToBStatic, src.CacheBuffer, src.CacheIndex, src.StagingOffset, _planSlots[b].ByteSize);
                continue;
            }

            ulong needed = _planSlots[b].ByteSize;
            int victim = SelectLruVictim(batchMinTick);
            _entries[victim].CondRef = null;
            _entries[victim].Frames = 0;
            var buf = _entries[victim].Buffer;
            if (buf == null || _getSize(buf) < needed)
            {
                _entries[victim].Buffer = null;
                buf?.Dispose();
                buf = _allocate(needed);
                _entries[victim].Buffer = buf;
            }
            _entries[victim].LastUsedTick = ++_clock;

            ulong stagingOffset = stagingBytes;
            stagingBytes = checked(stagingBytes + align(needed));
            _planSlots[b] = new BatchStaticSlotPlan<TBuffer>(
                StaticSlotCopyAction.UploadToCacheAndBStatic, buf, victim, stagingOffset, needed);
        }

        return new BatchStaticPlan<TBuffer>(exactBStaticMatch: false, stagingBytes: stagingBytes, slots: _planSlots);
    }

    public void CommitBatch(IReadOnlyList<V5CfmStepInput> inputs, BatchStaticPlan<TBuffer> plan)
    {
        if (plan.ExactBStaticMatch) return;
        int batch = inputs.Count;
        for (int b = 0; b < batch; b++)
        {
            var slot = plan.Slots[b];
            if (slot.Action == StaticSlotCopyAction.UploadToCacheAndBStatic)
            {
                int idx = slot.CacheIndex;
                _entries[idx].CondRef = inputs[b].StaticCond;
                _entries[idx].Frames = inputs[b].Frames;
            }
            _bStaticRefs[b] = inputs[b].StaticCond;
            _bStaticFrames[b] = inputs[b].Frames;
        }
        for (int b = batch; b < _maxBatchSize; b++)
        {
            _bStaticRefs[b] = null;
            _bStaticFrames[b] = 0;
        }
        _bStaticCount = batch;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ReleaseBuffers();
    }
}

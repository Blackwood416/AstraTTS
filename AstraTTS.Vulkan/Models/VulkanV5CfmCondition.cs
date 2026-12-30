using System.Runtime.InteropServices;
using AstraTTS.Inference;

namespace AstraTTS.Vulkan;

/// <summary>
/// Vulkan (F32) implementation of the V5 cfm_cond static-condition encoder:
/// 4 ConvNeXtV2 blocks (depthwise conv k=7, LayerNorm, pointwise conv + exact GELU + GRN)
/// followed by prompt-mel/text projection.
/// </summary>
public sealed class VulkanV5CfmCondition : IV5CfmCondition, IVulkanMemoryTracked, IDisposable
{
    private const int MelChannels = 100;
    private const int Channels = 512;
    private const int Hidden = 1024;
    private const int Blocks = 4;
    private const int Kernel = 7;
    private const int PosMax = 4096;
    private const float LayerNormEps = 1e-6f;

    private sealed class Block
    {
        public required VulkanBufferSlice DwWeight;
        public required VulkanBufferSlice DwBias;
        public required VulkanBufferSlice NormWeight;
        public required VulkanBufferSlice NormBias;
        public required VulkanBufferSlice Pw1Weight;
        public required VulkanBufferSlice Pw1Bias;
        public required VulkanBufferSlice GrnGamma;
        public required VulkanBufferSlice GrnBeta;
        public required VulkanBufferSlice Pw2Weight;
        public required VulkanBufferSlice Pw2Bias;
    }

    private readonly VulkanRuntime _runtime;
    private readonly bool _ownsRuntime;
    private readonly object _modelLock = new();
    private readonly VulkanArena _weights;
    private readonly VulkanArena _workspace;
    private readonly VulkanGraphRecorder _recorder;
    private readonly VulkanStaging _staging;
    private readonly Block[] _blocks = new Block[Blocks];
    private readonly VulkanBufferSlice _posEmbed;
    private readonly VulkanBufferSlice _projWeightMel;
    private readonly VulkanBufferSlice _projWeightText;
    private readonly VulkanBufferSlice _projBias;

    private VulkanBufferSlice _condIn, _x, _xAlt, _dwOut, _normed, _pw1, _pw1Act, _norms, _grnOut, _pw2;
    private VulkanBufferSlice _melT, _negRaw, _staticMel, _negative, _staticOut;
    private int _wsFrames;
    private VulkanArenaUploadBatch? _uploadBatch;
    private bool _disposed;

    internal ulong WorkspaceHighWaterThresholdBytes { get; set; } = 128UL << 20;
    internal ulong WorkspaceTrimTargetBytes { get; set; } = 32UL << 20;

    public string ComputeBackend => "Vulkan F32";
    public long DeviceWeightBytes => (long)(_weights.Buffer?.AllocationSize ?? _weights.Capacity);
    public long DeviceWorkspaceBytes => (long)(_workspace.Buffer?.AllocationSize ?? _workspace.Capacity);

    public static VulkanV5CfmCondition Load(string weightsPath, VulkanRuntime runtime)
    {
        var tensors = SafeTensorFile.LoadV5CfmCondition(weightsPath);
        return new VulkanV5CfmCondition(tensors, runtime, ownsRuntime: false);
    }

    public static VulkanV5CfmCondition Load(string weightsPath)
    {
        var runtime = VulkanRuntime.Create();
        try
        {
            var tensors = SafeTensorFile.LoadV5CfmCondition(weightsPath);
            return new VulkanV5CfmCondition(tensors, runtime, ownsRuntime: true);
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
            throw new InvalidDataException($"Missing cfm_cond tensor: {name}");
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

    private VulkanV5CfmCondition(Dictionary<string, SafeTensor> tensors, VulkanRuntime runtime, bool ownsRuntime)
    {
        _runtime = runtime;
        _ownsRuntime = ownsRuntime;
        if (tensors.Count != 43)
            throw new InvalidDataException($"Expected 43 cfm_cond tensors, found {tensors.Count}");
        _weights = new VulkanArena(runtime.Context, "cfm_cond_weights", preserveOnGrow: true, initialCapacity: 64UL << 20);
        _workspace = new VulkanArena(runtime.Context, "cfm_cond_workspace", preserveOnGrow: false);
        _recorder = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
        _staging = new VulkanStaging(runtime.Context);
        try
        {
            using var uploadBatch = _weights.BeginUploadBatch();
            _uploadBatch = uploadBatch;
            try
            {
                var projW = Get(tensors, "input_embed.proj.weight", Hidden, 712);
                var projBias = Get(tensors, "input_embed.proj.bias", Hidden);
                _posEmbed = Upload(Get(tensors, "pos_embed", PosMax, Channels));
                var melW = new float[MelChannels * Hidden];
                var textW = new float[Channels * Hidden];
                for (int o = 0; o < Hidden; o++)
                {
                    int baseOff = o * 712 + MelChannels;
                    for (int j = 0; j < MelChannels; j++) melW[j * Hidden + o] = projW[baseOff + j];
                    for (int j = 0; j < Channels; j++) textW[j * Hidden + o] = projW[baseOff + MelChannels + j];
                }
                _projWeightMel = Upload(melW);
                _projWeightText = Upload(textW);
                _projBias = Upload(projBias);

                for (int b = 0; b < Blocks; b++)
                {
                    string prefix = $"text_blocks.{b}.";
                    var dwRaw = Get(tensors, prefix + "dwconv.weight", Channels, 1, Kernel);
                    var dw = new float[Kernel * Channels];
                    for (int c = 0; c < Channels; c++)
                        for (int k = 0; k < Kernel; k++)
                            dw[k * Channels + c] = dwRaw[c * Kernel + k];
                    _blocks[b] = new Block
                    {
                        DwWeight = Upload(dw),
                        DwBias = Upload(Get(tensors, prefix + "dwconv.bias", Channels)),
                        NormWeight = Upload(Get(tensors, prefix + "norm.weight", Channels)),
                        NormBias = Upload(Get(tensors, prefix + "norm.bias", Channels)),
                        Pw1Weight = Upload(Get(tensors, prefix + "pwconv1.weight", Channels, Hidden)),
                        Pw1Bias = Upload(Get(tensors, prefix + "pwconv1.bias", Hidden)),
                        GrnGamma = Upload(Get(tensors, prefix + "grn.gamma", 1, 1, Hidden)),
                        GrnBeta = Upload(Get(tensors, prefix + "grn.beta", 1, 1, Hidden)),
                        Pw2Weight = Upload(Get(tensors, prefix + "pwconv2.weight", Hidden, Channels)),
                        Pw2Bias = Upload(Get(tensors, prefix + "pwconv2.bias", Channels)),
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
            _staging.Dispose();
            _workspace.Dispose();
            _weights.Dispose();
            throw;
        }
    }

    private static ulong Align(ulong v) => (v + 255UL) & ~255UL;

    private void EnsureWorkspace(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (frames == _wsFrames && _workspace.Used > 0) return;
        int t = frames;
        // Element counts per slice.
        ulong[] elems =
        {
            (ulong)t * Channels,   // condIn
            (ulong)t * Channels,   // x
            (ulong)t * Channels,   // xAlt
            (ulong)t * Channels,   // dwOut
            (ulong)t * Channels,   // normed
            (ulong)t * Hidden,     // pw1
            (ulong)t * Hidden,     // pw1Act
            (ulong)Hidden,         // norms
            (ulong)t * Hidden,     // grnOut
            (ulong)t * Channels,   // pw2
            (ulong)t * MelChannels,// melT
            (ulong)t * Hidden,     // negRaw
            (ulong)t * Hidden,     // staticMel
            (ulong)t * Hidden,     // negative
            (ulong)t * Hidden,     // staticOut
        };
        ulong total = 0;
        foreach (var e in elems) total += Align(e * 4UL);
        _workspace.EnsureCapacity(total);
        _workspace.Reset();
        _condIn = _workspace.Allocate(elems[0] * 4UL);
        _x = _workspace.Allocate(elems[1] * 4UL);
        _xAlt = _workspace.Allocate(elems[2] * 4UL);
        _dwOut = _workspace.Allocate(elems[3] * 4UL);
        _normed = _workspace.Allocate(elems[4] * 4UL);
        _pw1 = _workspace.Allocate(elems[5] * 4UL);
        _pw1Act = _workspace.Allocate(elems[6] * 4UL);
        _norms = _workspace.Allocate(elems[7] * 4UL);
        _grnOut = _workspace.Allocate(elems[8] * 4UL);
        _pw2 = _workspace.Allocate(elems[9] * 4UL);
        _melT = _workspace.Allocate(elems[10] * 4UL);
        _negRaw = _workspace.Allocate(elems[11] * 4UL);
        _staticMel = _workspace.Allocate(elems[12] * 4UL);
        _negative = _workspace.Allocate(elems[13] * 4UL);
        _staticOut = _workspace.Allocate(elems[14] * 4UL);
        _wsFrames = frames;
    }

    /// <summary>Preallocates workspace for a typical frame count.</summary>
    public void Warmup(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        lock (_modelLock) EnsureWorkspace(frames);
    }

    private static void DownloadFloats(VulkanBufferSlice slice, float[] destination)
    {
        var bytes = MemoryMarshal.AsBytes(destination.AsSpan());
        slice.Buffer.Download(bytes, slice.Offset);
    }

    public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
        => Compute(promptX, frames, condition, default, BatchPriority.Normal);

    public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5CfmCondition));
        cancellationToken.ThrowIfCancellationRequested();
        if (frames <= 0) throw new ArgumentException("frames must be positive", nameof(frames));
        if (promptX.Length != MelChannels * frames)
            throw new ArgumentException($"promptX expects [{MelChannels},{frames}] = {MelChannels * frames} values, got {promptX.Length}");
        if (condition.Length != frames * Channels)
            throw new ArgumentException($"condition expects [{frames},{Channels}] = {frames * Channels} values, got {condition.Length}");

        var melT = new float[frames * MelChannels];
        for (int c = 0; c < MelChannels; c++)
        {
            int src = c * frames;
            for (int i = 0; i < frames; i++) melT[i * MelChannels + c] = promptX[src + i];
        }
        var negative = new float[frames * Hidden];
        var staticOut = new float[frames * Hidden];

        var ctx = _runtime.Context;
        lock (_modelLock)
        {
            EnsureWorkspace(frames);
            ulong upReserve = Align((ulong)condition.Length * 4UL) + Align((ulong)melT.Length * 4UL);
            ulong dlReserve = Align(checked((ulong)frames * Hidden * 4UL)) * 2UL;
            _staging.Begin(upReserve, dlReserve);
            _staging.StageUpload(_condIn, MemoryMarshal.AsBytes(condition.AsSpan()));
            _staging.StageUpload(_melT, MemoryMarshal.AsBytes(melT.AsSpan()));

            using (_runtime.Scheduler.Acquire(priority, cancellationToken))
            lock (ctx.SyncRoot)
            {
                var rec = _recorder;
                rec.Begin();
                _staging.FlushUploads(rec);
                VulkanCfmOps.CfmPosAdd(rec, _condIn, _posEmbed, _x, (uint)frames);
                var x = _x;
                var xAlt = _xAlt;
                for (int b = 0; b < Blocks; b++)
                {
                    var block = _blocks[b];
                    VulkanCfmOps.CfmDwConv7(rec, x, block.DwWeight, block.DwBias, _dwOut, (uint)frames);
                    VulkanCfmOps.LayerNorm(rec, _dwOut, block.NormWeight, block.NormBias, _normed,
                        (uint)frames, Channels, LayerNormEps);
                    VulkanCfmOps.GemmF32(rec, _normed, block.Pw1Weight, _pw1, (uint)frames, Hidden, Channels);
                    VulkanCfmOps.BiasAct(rec, _pw1, block.Pw1Bias, _pw1Act, (uint)frames, Hidden, VulkanActivation.GeluErf);
                    VulkanCfmOps.CfmColL2Norm(rec, _pw1Act, _norms, (uint)frames, Hidden);
                    VulkanCfmOps.CfmGrnApply(rec, _pw1Act, _norms, block.GrnGamma, block.GrnBeta, _grnOut,
                        (uint)frames, Hidden);
                    VulkanCfmOps.GemmF32(rec, _grnOut, block.Pw2Weight, _pw2, (uint)frames, Channels, Hidden);
                    VulkanCfmOps.CfmResidualBias(rec, x, _pw2, block.Pw2Bias, xAlt,
                        checked((uint)frames * Channels), Channels);
                    (x, xAlt) = (xAlt, x);
                }
                VulkanCfmOps.GemmF32(rec, x, _projWeightText, _negRaw, (uint)frames, Hidden, Channels);
                VulkanCfmOps.GemmF32(rec, _melT, _projWeightMel, _staticMel, (uint)frames, Hidden, MelChannels);
                VulkanCfmOps.CfmProjFinal(rec, _negRaw, _staticMel, _projBias, _negative, _staticOut,
                    checked((uint)frames * Hidden), Hidden);
                _staging.BeginDownloads();
                _staging.Download(rec, _negative, frames * Hidden * 4);
                _staging.Download(rec, _staticOut, frames * Hidden * 4);
                _staging.FlushDownloads(rec);
                rec.EndAndWait();
            }

            _staging.ReadDownload(MemoryMarshal.AsBytes(negative.AsSpan()), 0);
            _staging.ReadDownload(MemoryMarshal.AsBytes(staticOut.AsSpan()), 1);
            if (_workspace.Trim(WorkspaceTrimTargetBytes, WorkspaceHighWaterThresholdBytes))
                _wsFrames = 0;
        }
        return (staticOut, negative);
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
            _wsFrames = 0;
            return true;
        }
        return false;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { _staging.Dispose(); } catch { }
        try { _workspace.Dispose(); } catch { }
        try { _weights.Dispose(); } catch { }
        if (_ownsRuntime) _runtime.Dispose();
    }
}

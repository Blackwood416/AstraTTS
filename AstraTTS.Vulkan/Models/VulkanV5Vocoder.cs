using System.Runtime.InteropServices;
using AstraTTS.Inference;

namespace AstraTTS.Vulkan;

/// <summary>
/// Vulkan (F32) implementation of the V5 48 kHz Generator vocoder.
/// Keeps all activations time-major [frames, channels] on GPU; Conv1d is executed as
/// per-tap F32 GEMMs on a zero-padded, leaky-ReLU-prefused input buffer, and ConvTranspose1d
/// uses a dedicated two-tap-per-phase shader. The whole synthesis pass is recorded into one
/// command buffer and submitted once.
/// </summary>
public sealed class VulkanV5Vocoder : IV5Vocoder, IVulkanMemoryTracked, IDisposable
{
    private static readonly int[] Rates = [10, 6, 2, 2, 2];
    private static readonly int[] UpKernels = [20, 12, 4, 4, 4];
    private static readonly int[] Dilations = [1, 3, 5];

    private sealed class ConvW
    {
        public required VulkanBufferSlice Weight;
        public required VulkanBufferSlice Bias;
        public int InC, OutC, Kernel, Dilation, Pad, TapStrideBytes;

        public VulkanBufferSlice Tap(int k)
            => new(Weight.Buffer, Weight.Offset + (ulong)k * (ulong)TapStrideBytes, (ulong)InC * (ulong)OutC * 4UL);
    }

    private sealed class ResBlockW
    {
        public required ConvW[] Conv1;
        public required ConvW[] Conv2;
    }

    private sealed class UpW
    {
        public required VulkanBufferSlice Weight;
        public required VulkanBufferSlice Bias;
        public int InC, OutC, Rate, Kernel, Pad, Taps;
    }

    private readonly VulkanRuntime _runtime;
    private readonly bool _ownsRuntime;
    private readonly object _modelLock = new();
    private readonly VulkanArena _weights;
    private readonly VulkanArena _workspace;
    private readonly VulkanGraphRecorder _recorder;
    private readonly VulkanStaging _staging;
    private readonly ConvW _pre;
    private readonly ConvW _post;
    private readonly UpW[] _ups = new UpW[5];
    private readonly ResBlockW[] _resblocks = new ResBlockW[15];

    private VulkanBufferSlice _melTM, _a, _u, _b1, _temp, _resAlt, _postOut;
    private int _wsFrames;
    private ulong _wsNeededBytes;
    private int _belowThresholdStreak;
    private VulkanArenaUploadBatch? _uploadBatch;
    private readonly bool _useSmallConv;
    private bool _disposed;

    internal ulong WorkspaceHighWaterThresholdBytes { get; set; } = 128UL << 20;
    internal ulong WorkspaceTrimTargetBytes { get; set; } = 64UL << 20;
    internal ulong? WorkspaceOutlierCeilingBytes { get; set; }
    internal int WorkspaceTrimHysteresisCalls { get; set; } = 8;
    internal int WorkspaceAllocationCount => _workspace.BufferAllocationCount;
    internal ulong WorkspaceUsedBytes => _workspace.Used;
    internal ulong WorkspaceCapacityBytes => _workspace.Capacity;

    public string ComputeBackend => "Vulkan F32";
    public long DeviceWeightBytes => (long)(_weights.Buffer?.AllocationSize ?? _weights.Capacity);
    public long DeviceWorkspaceBytes => (long)(_workspace.Buffer?.AllocationSize ?? _workspace.Capacity);

    public static VulkanV5Vocoder Load(string weightsPath, VulkanRuntime runtime)
    {
        var tensors = SafeTensorFile.LoadV5Vocoder(weightsPath);
        return new VulkanV5Vocoder(tensors, runtime, ownsRuntime: false);
    }

    public static VulkanV5Vocoder Load(string weightsPath)
    {
        var runtime = VulkanRuntime.Create();
        try
        {
            var tensors = SafeTensorFile.LoadV5Vocoder(weightsPath);
            return new VulkanV5Vocoder(tensors, runtime, ownsRuntime: true);
        }
        catch
        {
            runtime.Dispose();
            throw;
        }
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

    private ConvW UploadConv(Dictionary<string, SafeTensor> tensors, string prefix, int dilation)
    {
        if (!tensors.TryGetValue(prefix + ".weight", out var w) || !tensors.TryGetValue(prefix + ".bias", out var b))
            throw new InvalidDataException($"Missing vocoder tensor: {prefix}");
        if (w.Shape.Length != 3) throw new InvalidDataException($"{prefix}.weight must rank 3");
        int outC = w.Shape[0], inC = w.Shape[1], kernel = w.Shape[2];
        if (b.Shape.Length != 1 || b.Shape[0] != outC)
            throw new InvalidDataException($"{prefix}.bias shape mismatch");
        ulong tapBytes = (ulong)inC * (ulong)outC * 4UL;
        int strideBytes = checked((int)Align256(tapBytes));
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

    private UpW UploadUp(Dictionary<string, SafeTensor> tensors, int stage)
    {
        string prefix = $"ups.{stage}";
        if (!tensors.TryGetValue(prefix + ".weight", out var w) || !tensors.TryGetValue(prefix + ".bias", out var b))
            throw new InvalidDataException($"Missing vocoder tensor: {prefix}");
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

    private VulkanV5Vocoder(Dictionary<string, SafeTensor> tensors, VulkanRuntime runtime, bool ownsRuntime)
    {
        _runtime = runtime;
        _ownsRuntime = ownsRuntime;
        _useSmallConv = runtime.Context.DeviceInfo.MaxComputeSharedMemorySize >= 20 * 1024;
        if (tensors.Count != 194)
            throw new InvalidDataException($"Expected 194 V5 vocoder tensors, found {tensors.Count}");
        _weights = new VulkanArena(runtime.Context, "vocoder_weights", preserveOnGrow: true, initialCapacity: 96UL << 20);
        _workspace = new VulkanArena(runtime.Context, "vocoder_workspace", preserveOnGrow: false);
        _recorder = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
        _staging = new VulkanStaging(runtime.Context);
        try
        {
            using var uploadBatch = _weights.BeginUploadBatch();
            _uploadBatch = uploadBatch;
            try
            {
                _pre = UploadConv(tensors, "conv_pre", 1);
                if (_pre.InC != 100 || _pre.OutC != 512 || _pre.Kernel != 7)
                    throw new InvalidDataException("V5 vocoder conv_pre contract mismatch");
                for (int stage = 0; stage < Rates.Length; stage++)
                {
                    _ups[stage] = UploadUp(tensors, stage);
                    int expectedIn = 512 >> stage, expectedOut = 512 >> (stage + 1);
                    if (_ups[stage].InC != expectedIn || _ups[stage].OutC != expectedOut)
                        throw new InvalidDataException($"ups.{stage} channel mismatch");
                    for (int branch = 0; branch < 3; branch++)
                    {
                        int blockIdx = stage * 3 + branch;
                        var rb = new ResBlockW { Conv1 = new ConvW[3], Conv2 = new ConvW[3] };
                        for (int i = 0; i < 3; i++)
                        {
                            rb.Conv1[i] = UploadConv(tensors, $"resblocks.{blockIdx}.convs1.{i}", Dilations[i]);
                            rb.Conv2[i] = UploadConv(tensors, $"resblocks.{blockIdx}.convs2.{i}", 1);
                            if (rb.Conv1[i].InC != expectedOut || rb.Conv1[i].OutC != expectedOut ||
                                rb.Conv2[i].InC != expectedOut || rb.Conv2[i].OutC != expectedOut)
                                throw new InvalidDataException($"resblocks.{blockIdx} channel mismatch");
                        }
                        _resblocks[blockIdx] = rb;
                    }
                }
                _post = UploadConv(tensors, "conv_post", 1);
                if (_post.InC != 16 || _post.OutC != 1 || _post.Kernel != 7)
                    throw new InvalidDataException("V5 vocoder conv_post contract mismatch");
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

    private void EnsureWorkspace(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (frames == _wsFrames && _workspace.Used > 0) return;
        int maxLen = checked(frames * 480 * 16);
        int melLen = checked(frames * 100);
        int postLen = checked(frames * 480);
        ulong[] elems =
        {
            (ulong)melLen,
            (ulong)maxLen,   // A
            (ulong)maxLen,   // U
            (ulong)maxLen,   // B1
            (ulong)maxLen,   // temp
            (ulong)maxLen,   // resAlt
            (ulong)postLen,  // postOut
        };
        ulong total = 0;
        foreach (var e in elems) total += Align256(e * 4UL);
        _workspace.EnsureCapacity(total);
        _workspace.Reset();
        _melTM = _workspace.Allocate(elems[0] * 4UL);
        _a = _workspace.Allocate(elems[1] * 4UL);
        _u = _workspace.Allocate(elems[2] * 4UL);
        _b1 = _workspace.Allocate(elems[3] * 4UL);
        _temp = _workspace.Allocate(elems[4] * 4UL);
        _resAlt = _workspace.Allocate(elems[5] * 4UL);
        _postOut = _workspace.Allocate(elems[6] * 4UL);
        _wsFrames = frames;
        _wsNeededBytes = total;
    }

    public void Warmup(int frames)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        lock (_modelLock) EnsureWorkspace(frames);
    }

    private static void RecordConv(VulkanGraphRecorder rec, ConvW conv, VulkanBufferSlice input, VulkanBufferSlice output,
        uint frames, float leakySlope, VulkanActivation activation)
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
            VulkanVocoderOps.ConvGemm(rec, input, conv.Weight, conv.Bias, conv.Bias, output,
                frames, (uint)conv.InC, (uint)conv.OutC, (uint)conv.Kernel, (uint)conv.Dilation,
                (uint)conv.Pad, (uint)(conv.TapStrideBytes / 4), addResidual: false, leakySlope, activation, 0f);
            return;
        }
        throw new NotSupportedException(
            $"Unsupported V5 vocoder conv shape: inC={conv.InC}, outC={conv.OutC}, kernel={conv.Kernel}, pad={conv.Pad}, act={activation}");
    }

    private void RecordResBlock(VulkanGraphRecorder rec, ResBlockW block, VulkanBufferSlice input, VulkanBufferSlice output,
        VulkanBufferSlice temp, VulkanBufferSlice resAlt, uint frames, uint channels)
    {
        bool small = channels <= 32u && _useSmallConv;
        for (int i = 0; i < 3; i++)
        {
            // i=0: input -> output (read-only input); i=1: output -> resAlt; i=2: resAlt -> output.
            var cur = i == 0 ? input : (i == 1 ? output : resAlt);
            var dst = i == 1 ? resAlt : output;

            // conv1: cur (leaky 0.1) -> temp
            var c1 = block.Conv1[i];
            if (small)
            {
                VulkanVocoderOps.ConvSmall(rec, cur, c1.Weight, c1.Bias, c1.Bias, temp,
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
                throw new NotSupportedException($"Unsupported V5 vocoder resblock channels: {channels}");
            }

            // conv2: temp (leaky 0.1) + cur + bias -> dst
            var c2 = block.Conv2[i];
            if (small)
            {
                VulkanVocoderOps.ConvSmall(rec, temp, c2.Weight, c2.Bias, cur, dst,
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
                throw new NotSupportedException($"Unsupported V5 vocoder resblock channels: {channels}");
            }
        }
    }

    internal Action<int>? OnStageChunkBoundary { get; set; }
    internal int LastStageYieldCount { get; private set; }

    public float[] Synthesize(float[] deNormalizedMel, int frames)
        => Synthesize(deNormalizedMel, frames, default, BatchPriority.Normal);

    public float[] Synthesize(float[] deNormalizedMel, int frames,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanV5Vocoder));
        cancellationToken.ThrowIfCancellationRequested();
        if (frames <= 0 || deNormalizedMel.Length != 100 * frames)
            throw new ArgumentException("V5 vocoder expects channel-major mel [100,frames]");
        int outLen = checked(frames * 480);
        var melTM = new float[frames * 100];
        for (int c = 0; c < 100; c++)
        {
            int src = c * frames;
            for (int i = 0; i < frames; i++) melTM[i * 100 + c] = deNormalizedMel[src + i];
        }
        var output = new float[outLen];

        lock (_modelLock)
        {
            LastStageYieldCount = 0;
            EnsureWorkspace(frames);
            _staging.Begin((ulong)melTM.Length * 4UL, checked((ulong)outLen * 4UL));
            _staging.StageUpload(_melTM, MemoryMarshal.AsBytes(melTM.AsSpan()));

            if (priority == BatchPriority.High)
            {
                _recorder.ExecuteScheduled(_runtime.Scheduler, priority, cancellationToken, rec =>
                {
                    _staging.FlushUploads(rec);
                    RecordConv(rec, _pre, _melTM, _a, (uint)frames, 1f, VulkanActivation.None);

                    int curFrames = frames;
                    int curCh = 512;
                    for (int stage = 0; stage < Rates.Length; stage++)
                    {
                        RecordUpsampleStage(rec, stage, ref curFrames, ref curCh);
                    }

                    if (curFrames != outLen || curCh != 16)
                        throw new InvalidDataException($"V5 vocoder length mismatch: mel={frames}, workFrames={curFrames}, channels={curCh}");
                    RecordConv(rec, _post, _a, _postOut, (uint)outLen, 0.01f, VulkanActivation.Tanh);
                    _staging.Download(rec, _postOut, outLen * 4);
                });
            }
            else
            {
                // Normal-priority runs submit in bounded stage chunks so High-priority streaming
                // requests can preempt at stage boundaries and CancellationToken is checked promptly.
                int curFrames = frames;
                int curCh = 512;
                var lease = _runtime.Scheduler.Acquire(priority, cancellationToken);
                try
                {
                    var rec = _recorder;
                    rec.Begin(cancellationToken);
                    try
                    {
                        _staging.FlushUploads(rec);
                        // conv_pre: [frames,100] -> [frames,512]
                        RecordConv(rec, _pre, _melTM, _a, (uint)frames, 1f, VulkanActivation.None);

                        for (int stage = 0; stage < Rates.Length; stage++)
                        {
                            RecordUpsampleStage(rec, stage, ref curFrames, ref curCh);

                            if (stage < Rates.Length - 1)
                            {
                                rec.EndAndWait();
                                OnStageChunkBoundary?.Invoke(stage);
                                cancellationToken.ThrowIfCancellationRequested();
                                if (_runtime.Scheduler.HighQueueDepth > 0)
                                {
                                    lease.Dispose();
                                    lease = null;
                                    LastStageYieldCount++;
                                    lease = _runtime.Scheduler.Acquire(priority, cancellationToken);
                                }
                                rec.Begin(cancellationToken);
                            }
                        }

                        if (curFrames != outLen || curCh != 16)
                            throw new InvalidDataException($"V5 vocoder length mismatch: mel={frames}, workFrames={curFrames}, channels={curCh}");
                        // Final LeakyReLU(0.01) fused into ConvOut1; post conv 16->1 k7 + bias + tanh.
                        RecordConv(rec, _post, _a, _postOut, (uint)outLen, 0.01f, VulkanActivation.Tanh);
                        _staging.Download(rec, _postOut, outLen * 4);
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

            _staging.ReadDownload(MemoryMarshal.AsBytes(output.AsSpan()));
            if (TryTrimWorkspaceAfterCall(_wsNeededBytes))
            {
                _wsFrames = 0;
                _wsNeededBytes = 0;
            }
        }
        return output;
    }

    private void RecordUpsampleStage(VulkanGraphRecorder rec, int stage, ref int curFrames, ref int curCh)
    {
        var up = _ups[stage];
        int outFrames = checked(curFrames * up.Rate);
        int outCh = up.OutC;
        uint outCount = checked((uint)outFrames * (uint)outCh);
        // LeakyReLU(0.1) is fused into the ConvTranspose input read.
        VulkanVocoderOps.ConvT(rec, _a, up.Weight, up.Bias, _u,
            (uint)curFrames, (uint)outFrames, (uint)curCh, (uint)outCh,
            (uint)up.Rate, (uint)up.Pad, (uint)up.Taps, 0.1f);

        // branch0: _u (read-only) -> _a
        RecordResBlock(rec, _resblocks[stage * 3], _u, _a, _temp, _resAlt,
            (uint)outFrames, (uint)outCh);
        // branch1: _u (read-only) -> _b1, accumulate into _a
        RecordResBlock(rec, _resblocks[stage * 3 + 1], _u, _b1, _temp, _resAlt,
            (uint)outFrames, (uint)outCh);
        VulkanVocoderOps.AddInPlace(rec, _a, _b1, outCount);
        // branch2: _u (read-only) -> _b1 (now free), accumulate and scale by 1/3
        RecordResBlock(rec, _resblocks[stage * 3 + 2], _u, _b1, _temp, _resAlt,
            (uint)outFrames, (uint)outCh);
        VulkanVocoderOps.AddScaleInPlace(rec, _a, _b1, outCount, 1f / 3f);

        curFrames = outFrames;
        curCh = outCh;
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
            _wsFrames = 0;
            _wsNeededBytes = 0;
            _belowThresholdStreak = 0;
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

using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Records multiple compute dispatches into a leased <see cref="VulkanCommandSlot"/> with compute memory barriers,
/// then submits once. Recording and fence waits run outside <see cref="VulkanContext.SyncRoot"/>;
/// <see cref="VulkanContext.SyncRoot"/> is acquired only for <c>vkQueueSubmit</c>.
/// Requires VK_KHR_push_descriptor for multi-dispatch graphs (A770 supports it);
/// on devices without push descriptors only a single dispatch per submit is allowed.
/// </summary>
public sealed class VulkanGraphRecorder
{
    public VulkanContext Context { get; }
    public VulkanOperatorLibrary Ops { get; }
    public int DispatchCount { get; private set; }
    public bool IsRecording => _recording;
    public VkCommandBuffer CommandBuffer => _slotLease != null ? _slotLease.Slot.CommandBuffer : Context.CommandBuffer;
    internal VulkanCommandSlot? ActiveSlot => _slotLease?.Slot;
    internal Action<string>? DispatchObserver { get; set; }
    private bool _recording;
    private VulkanCommandSlotLease? _slotLease;

    internal delegate void DispatchSpanCallback(
        string shader,
        uint pushConstantSize,
        int bindingCount,
        ReadOnlySpan<VulkanBufferSlice> slices,
        ReadOnlySpan<byte> pushConstants,
        uint gx,
        uint gy,
        uint gz,
        bool barrierAfter);

    private readonly Func<bool>? _supportsPushDescriptors;
    private readonly Action? _onBegin;
    private readonly Action<string, uint, int, VulkanBufferSlice[], byte[], uint, uint, uint, bool>? _onDispatch;
    private readonly DispatchSpanCallback? _onDispatchSpan;
    private readonly Action? _onEndAndWait;

    public VulkanGraphRecorder(VulkanContext context, VulkanOperatorLibrary ops)
    {
        Context = context;
        Ops = ops;
    }

    internal VulkanGraphRecorder(
        Func<bool> supportsPushDescriptors,
        Action? onBegin = null,
        Action<string, uint, int, VulkanBufferSlice[], byte[], uint, uint, uint, bool>? onDispatch = null,
        Action? onEndAndWait = null,
        DispatchSpanCallback? onDispatchSpan = null)
    {
        Context = null!;
        Ops = null!;
        _supportsPushDescriptors = supportsPushDescriptors;
        _onBegin = onBegin;
        _onDispatch = onDispatch;
        _onDispatchSpan = onDispatchSpan;
        _onEndAndWait = onEndAndWait;
    }

    public void Begin() => Begin(default);

    public void Begin(CancellationToken cancellationToken)
    {
        if (_recording) throw new InvalidOperationException("Graph already recording");
        DispatchCount = 0;
        if (_onBegin != null)
        {
            _onBegin();
        }
        else if (Context != null)
        {
            var lease = Context.AcquireCommandSlot(cancellationToken);
            try
            {
                Context.ResetAndBeginCommandBuffer(lease.Slot);
            }
            catch
            {
                lease.Dispose();
                throw;
            }
            _slotLease = lease;
        }
        _recording = true;
    }

    internal void BeginWithSlot(VulkanCommandSlotLease slotLease)
    {
        if (_recording) throw new InvalidOperationException("Graph already recording");
        DispatchCount = 0;
        try
        {
            Context.ResetAndBeginCommandBuffer(slotLease.Slot);
        }
        catch
        {
            slotLease.Dispose();
            throw;
        }
        _slotLease = slotLease;
        _recording = true;
    }

    public void MemoryBarrier(VkPipelineStageFlags srcStage, VkAccessFlags srcAccess, VkPipelineStageFlags dstStage, VkAccessFlags dstAccess)
    {
        if (!_recording) throw new InvalidOperationException("Call Begin first");
        Context.MemoryBarrier(CommandBuffer, srcStage, srcAccess, dstStage, dstAccess);
    }

    public void ComputeBarrier()
    {
        if (!_recording) throw new InvalidOperationException("Call Begin first");
        Context.ComputeBarrier(CommandBuffer);
    }

    public void Dispatch(string shader, uint pushConstantSize, int bindingCount,
        ReadOnlySpan<VulkanBufferSlice> slices, ReadOnlySpan<byte> pushConstants, uint gx, uint gy = 1, uint gz = 1, bool barrierAfter = true)
    {
        if (!_recording) throw new InvalidOperationException("Call Begin first");
        try
        {
            bool supportsPush = _supportsPushDescriptors != null
                ? _supportsPushDescriptors()
                : Context.SupportsPushDescriptors;
            if (!supportsPush && DispatchCount > 0)
                throw new NotSupportedException($"Multi-dispatch graph requires {VulkanContext.PushDescriptorExtension}");
            if (pushConstants.Length != pushConstantSize)
                throw new ArgumentException($"Expected {pushConstantSize} push bytes, got {pushConstants.Length}");
            if (_onDispatchSpan != null)
            {
                _onDispatchSpan(shader, pushConstantSize, bindingCount, slices, pushConstants, gx, gy, gz, barrierAfter);
            }
            else if (_onDispatch != null)
            {
                _onDispatch(shader, pushConstantSize, bindingCount, slices.ToArray(), pushConstants.ToArray(), gx, gy, gz, barrierAfter);
            }
            else
            {
                var pipe = Ops.GetPipeline(shader, pushConstantSize, bindingCount);
                pipe.RecordWithSlices(CommandBuffer, slices, pushConstants, gx, gy, gz);
            }
            DispatchObserver?.Invoke(shader);
            DispatchCount++;
            if (barrierAfter && _onDispatch == null && _onDispatchSpan == null) Context.ComputeBarrier(CommandBuffer);
        }
        catch
        {
            Abort();
            throw;
        }
    }

    /// <summary>
    /// Ends recording and submits the command buffer on the leased slot, returning a handle
    /// that can be waited on outside <see cref="VulkanContext.SyncRoot"/>.
    /// </summary>
    public VulkanSubmission Submit()
    {
        if (!_recording) throw new InvalidOperationException("Not recording");
        var lease = _slotLease ?? throw new InvalidOperationException("No active command slot lease.");
        _slotLease = null;
        _recording = false;
        try
        {
            Context.EndCommandBuffer(lease.Slot);
            Context.Submit(lease.Slot);
            return new VulkanSubmission(Context, lease);
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    public void EndAndWait() => EndAndWait(30_000_000_000UL);

    public void EndAndWait(ulong timeoutNs)
    {
        if (!_recording) throw new InvalidOperationException("Not recording");
        if (_onEndAndWait != null)
        {
            try
            {
                _onEndAndWait();
            }
            finally
            {
                _recording = false;
            }
            return;
        }

        var lease = _slotLease ?? throw new InvalidOperationException("No active command slot lease.");
        _slotLease = null;
        _recording = false;
        try
        {
            Context.EndCommandBuffer(lease.Slot);
            Context.Submit(lease.Slot);
            Context.WaitForSlot(lease.Slot, timeoutNs);
        }
        finally
        {
            lease.Dispose();
        }
    }

    /// <summary>
    /// Ends recording without submitting and submits/waits only after acquiring
    /// <paramref name="scheduler"/>, enabling CPU command recording to overlap with
    /// in-flight GPU execution.
    /// </summary>
    public void EndScheduleSubmitAndWait(
        VulkanExecutionScheduler scheduler,
        BatchPriority priority,
        CancellationToken cancellationToken = default,
        ulong timeoutNs = 30_000_000_000UL)
    {
        if (!_recording) throw new InvalidOperationException("Not recording");
        var lease = _slotLease ?? throw new InvalidOperationException("No active command slot lease.");
        _slotLease = null;
        _recording = false;
        try
        {
            Context.EndCommandBuffer(lease.Slot);
            using (scheduler.Acquire(priority, cancellationToken))
            {
                Context.Submit(lease.Slot);
                Context.WaitForSlot(lease.Slot, timeoutNs);
            }
        }
        finally
        {
            lease.Dispose();
        }
    }

    /// <summary>Aborts an active recording without submitting and returns the leased slot.</summary>
    public void Abort()
    {
        _recording = false;
        var lease = _slotLease;
        _slotLease = null;
        lease?.Dispose();
    }

    /// <summary>
    /// Executes a single-submission recorded graph under <paramref name="scheduler"/>.
    /// High-priority callers pre-record into an available command slot on the CPU before
    /// acquiring the scheduler so recording overlaps with in-flight GPU work; Normal-priority
    /// callers (or High callers when all slots are busy) acquire the scheduler first to avoid
    /// slot starvation or priority inversion.
    /// </summary>
    internal void ExecuteScheduled(
        VulkanExecutionScheduler scheduler,
        BatchPriority priority,
        CancellationToken cancellationToken,
        Action<VulkanGraphRecorder> record)
    {
        if (priority == BatchPriority.High && Context != null && Context.TryAcquirePreRecordCommandSlot(out var preSlot))
        {
            BeginWithSlot(preSlot!);
            try
            {
                record(this);
                EndScheduleSubmitAndWait(scheduler, priority, cancellationToken);
            }
            catch
            {
                if (_recording) Abort();
                throw;
            }
            return;
        }

        using (scheduler.Acquire(priority, cancellationToken))
        {
            Begin(cancellationToken);
            try
            {
                record(this);
                EndAndWait();
            }
            catch
            {
                if (_recording) Abort();
                throw;
            }
        }
    }
}

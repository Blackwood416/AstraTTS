namespace AstraTTS.Vulkan;

/// <summary>
/// Records multiple compute dispatches into one command buffer with compute memory barriers,
/// then submits once. Requires VK_KHR_push_descriptor for multi-dispatch graphs (A770 supports it);
/// on devices without push descriptors only a single dispatch per submit is allowed.
/// </summary>
public sealed class VulkanGraphRecorder
{
    public VulkanContext Context { get; }
    public VulkanOperatorLibrary Ops { get; }
    public int DispatchCount { get; private set; }
    private bool _recording;

    public VulkanGraphRecorder(VulkanContext context, VulkanOperatorLibrary ops)
    {
        Context = context;
        Ops = ops;
    }

    public void Begin()
    {
        if (_recording) throw new InvalidOperationException("Graph already recording");
        DispatchCount = 0;
        Context.ResetCommandBuffer();
        Context.BeginCommandBuffer();
        _recording = true;
    }

    public void Dispatch(string shader, uint pushConstantSize, int bindingCount,
        VulkanBufferSlice[] slices, ReadOnlySpan<byte> pushConstants, uint gx, uint gy = 1, uint gz = 1, bool barrierAfter = true)
    {
        if (!_recording) throw new InvalidOperationException("Call Begin first");
        if (!Context.SupportsPushDescriptors && DispatchCount > 0)
            throw new NotSupportedException("Multi-dispatch graph requires VK_KHR_push_descriptor");
        if (pushConstants.Length != pushConstantSize)
            throw new ArgumentException($"Expected {pushConstantSize} push bytes, got {pushConstants.Length}");
        var pipe = Ops.GetPipeline(shader, pushConstantSize, bindingCount);
        var pc = pushConstants.ToArray();
        pipe.RecordWithSlices(Context.CommandBuffer, slices, pc, gx, gy, gz);
        DispatchCount++;
        if (barrierAfter) Context.ComputeBarrier();
    }

    public void EndAndWait()
    {
        if (!_recording) throw new InvalidOperationException("Not recording");
        _recording = false;
        Context.EndCommandBuffer();
        Context.SubmitAndWait();
    }
}

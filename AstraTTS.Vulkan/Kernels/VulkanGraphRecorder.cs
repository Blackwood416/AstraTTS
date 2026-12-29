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
    public bool IsRecording => _recording;
    internal Action<string>? DispatchObserver { get; set; }
    private bool _recording;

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

    public void Begin()
    {
        if (_recording) throw new InvalidOperationException("Graph already recording");
        DispatchCount = 0;
        if (_onBegin != null)
        {
            _onBegin();
        }
        else if (Context != null)
        {
            Context.ResetCommandBuffer();
            Context.BeginCommandBuffer();
        }
        _recording = true;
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
                pipe.RecordWithSlices(Context.CommandBuffer, slices, pushConstants, gx, gy, gz);
            }
            DispatchObserver?.Invoke(shader);
            DispatchCount++;
            if (barrierAfter && _onDispatch == null && _onDispatchSpan == null) Context.ComputeBarrier();
        }
        catch
        {
            _recording = false;
            throw;
        }
    }

    public void EndAndWait()
    {
        if (!_recording) throw new InvalidOperationException("Not recording");
        try
        {
            if (_onEndAndWait != null)
            {
                _onEndAndWait();
            }
            else
            {
                Context.EndCommandBuffer();
                Context.SubmitAndWait();
            }
        }
        finally
        {
            _recording = false;
        }
    }
}

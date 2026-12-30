namespace AstraTTS.Vulkan;

/// <summary>
/// Shared per-device Vulkan runtime: context, persistent pipeline cache and operator library.
/// Multiple model backends (cfm_cond, cfm_step, ...) can share one runtime and its queue.
/// </summary>
public sealed class VulkanRuntime : IDisposable
{
    public VulkanContext Context { get; }
    public VulkanPipelineCache PipelineCache { get; }
    public VulkanOperatorLibrary Ops { get; }
    /// <summary>Priority-aware execution scheduler serializing Vulkan model execution across shared engine instances.</summary>
    public VulkanExecutionScheduler Scheduler { get; }
    /// <summary>Legacy unprioritized lock retained for compatibility; model backends use <see cref="Scheduler"/>.</summary>
    public object ExecutionLock { get; } = new();
    private int _disposed;
    internal bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    public VulkanRuntime(VulkanContext context, VulkanPipelineCache cache, VulkanOperatorLibrary ops,
        int maxConsecutiveHigh = VulkanExecutionScheduler.DefaultMaxConsecutiveHigh)
    {
        Context = context;
        PipelineCache = cache;
        Ops = ops;
        Scheduler = new VulkanExecutionScheduler(maxConsecutiveHigh);
        if (context != null)
            context.Scheduler = Scheduler;
    }

    public static VulkanRuntime Create(int deviceIndex = -1, bool validation = false, bool allowSoftwareDevice = false)
    {
        var ctx = VulkanContext.Create(deviceIndex, validation, requirePushDescriptors: true, allowSoftwareDevice: allowSoftwareDevice);
        VulkanPipelineCache? cache = null;
        try
        {
            if (!ctx.SupportsPushDescriptors)
                VulkanContext.EnsurePushDescriptorsSupported(ctx.DeviceInfo);
            cache = new VulkanPipelineCache(ctx);
            var ops = new VulkanOperatorLibrary(ctx, cache);
            return new VulkanRuntime(ctx, cache, ops);
        }
        catch
        {
            cache?.Dispose();
            ctx.Dispose();
            throw;
        }
    }

    internal static VulkanRuntime CreateForTest(VulkanDeviceInfo deviceInfo,
        int maxConsecutiveHigh = VulkanExecutionScheduler.DefaultMaxConsecutiveHigh)
        => new VulkanRuntime(VulkanContext.CreateForTest(deviceInfo), null!, null!, maxConsecutiveHigh);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { Scheduler.Dispose(); } catch { }
        try { Ops?.Dispose(); } catch { }
        try { PipelineCache?.Dispose(); } catch { }
        try { Context?.Dispose(); } catch { }
    }
}

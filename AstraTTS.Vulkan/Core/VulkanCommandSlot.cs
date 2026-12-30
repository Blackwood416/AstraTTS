using System.Threading;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// One independent command submission slot owned by <see cref="VulkanContext"/>.
/// Each slot owns its own <see cref="VkCommandPool"/>, <see cref="VkCommandBuffer"/>,
/// <see cref="VkFence"/>, and deferred resource retirement queue so multiple threads can
/// record command buffers concurrently and wait on fences without holding <see cref="VulkanContext.SyncRoot"/>.
/// </summary>
public sealed unsafe class VulkanCommandSlot : IDisposable
{
    private readonly VulkanContext _context;
    private readonly List<Action> _retired = new();
    private bool _inFlight;
    private bool _disposed;

    public int Index { get; }
    public VkCommandPool CommandPool { get; private set; }
    public VkCommandBuffer CommandBuffer { get; private set; }
    public VkFence Fence { get; private set; }
    public bool IsInFlight => Volatile.Read(ref _inFlight);
    internal int RetiredCount => _retired.Count;

    internal VulkanCommandSlot(VulkanContext context, int index, VkCommandPool commandPool, VkCommandBuffer commandBuffer, VkFence fence)
    {
        _context = context;
        Index = index;
        CommandPool = commandPool;
        CommandBuffer = commandBuffer;
        Fence = fence;
    }

    internal void MarkSubmitted() => Volatile.Write(ref _inFlight, true);

    internal void MarkCompleted() => Volatile.Write(ref _inFlight, false);

    /// <summary>
    /// Attaches a cleanup action (such as freeing a retired staging buffer) to be executed
    /// only after this slot's <see cref="Fence"/> has signaled.
    /// </summary>
    public void DeferRelease(Action releaseAction)
    {
        if (releaseAction == null) throw new ArgumentNullException(nameof(releaseAction));
        _retired.Add(releaseAction);
    }

    internal void ReleaseRetired()
    {
        for (int i = 0; i < _retired.Count; i++)
        {
            try { _retired[i](); } catch { }
        }
        _retired.Clear();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ReleaseRetired();
        try
        {
            if (_context.Device.IsNotNull && _context.DeviceApi != null)
            {
                if (Fence.IsNotNull) _context.DeviceApi.vkDestroyFence(Fence);
                if (CommandPool.IsNotNull) _context.DeviceApi.vkDestroyCommandPool(CommandPool);
            }
        }
        catch { }
        Fence = default;
        CommandPool = default;
        CommandBuffer = default;
    }
}

/// <summary>
/// Exclusive lease for a <see cref="VulkanCommandSlot"/> from <see cref="VulkanContext"/>.
/// Disposing the lease waits for any unwaited in-flight submission on the slot, frees any
/// retired resources attached to the slot, and returns the slot to the context pool.
/// </summary>
public sealed class VulkanCommandSlotLease : IDisposable
{
    private VulkanContext? _context;
    private VulkanCommandSlot? _slot;
    private readonly SemaphoreSlim? _preRecordGate;

    internal VulkanCommandSlotLease(VulkanContext context, VulkanCommandSlot slot, SemaphoreSlim? preRecordGate = null)
    {
        _context = context;
        _slot = slot;
        _preRecordGate = preRecordGate;
    }

    public VulkanCommandSlot Slot => _slot ?? throw new ObjectDisposedException(nameof(VulkanCommandSlotLease));

    public void Dispose()
    {
        var context = Interlocked.Exchange(ref _context, null);
        var slot = Interlocked.Exchange(ref _slot, null);
        if (context != null && slot != null)
        {
            if (context.ReleaseCommandSlot(slot))
                _preRecordGate?.Release();
        }
    }
}

/// <summary>
/// Represents an in-flight command buffer submission on a leased <see cref="VulkanCommandSlot"/>.
/// Call <see cref="Wait"/> to wait for the slot fence outside <see cref="VulkanContext.SyncRoot"/>;
/// disposing the submission guarantees the fence has signaled and returns the slot to the pool.
/// </summary>
public sealed class VulkanSubmission : IDisposable
{
    private VulkanContext? _context;
    private VulkanCommandSlotLease? _lease;

    internal VulkanSubmission(VulkanContext context, VulkanCommandSlotLease lease)
    {
        _context = context;
        _lease = lease;
    }

    public VulkanCommandSlot Slot => (_lease ?? throw new ObjectDisposedException(nameof(VulkanSubmission))).Slot;

    public void Wait(ulong timeoutNs = 30_000_000_000UL)
    {
        var context = _context ?? throw new ObjectDisposedException(nameof(VulkanSubmission));
        var lease = _lease ?? throw new ObjectDisposedException(nameof(VulkanSubmission));
        context.WaitForSlot(lease.Slot, timeoutNs);
    }

    public void Dispose()
    {
        _context = null;
        var lease = Interlocked.Exchange(ref _lease, null);
        lease?.Dispose();
    }
}

using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// A device-local bump arena backed by one VkBuffer. Weight arenas are persistent and
/// preserve data when growing; workspace arenas are reset per graph and discard data on grow.
/// Sub-allocations are aligned to max(256, minStorageBufferOffsetAlignment).
/// </summary>
public sealed unsafe class VulkanArena : IDisposable
{
    internal const ulong WorkspaceDoubleCeilingBytes = 64UL << 20;
    internal const ulong WorkspaceGrowthStepBytes = 16UL << 20;

    public VulkanContext Context { get; }
    public string Name { get; }
    public bool PreserveOnGrow { get; }
    public ulong Capacity => _buffer?.Size ?? 0;
    public ulong Used { get; private set; }
    public VulkanBuffer? Buffer => _buffer;
    internal int BufferAllocationCount { get; private set; }

    private VulkanBuffer? _buffer;
    private ulong _alignment;
    private bool _disposed;

    public VulkanArena(VulkanContext context, string name, bool preserveOnGrow = true, ulong initialCapacity = 0)
    {
        Context = context;
        Name = name;
        PreserveOnGrow = preserveOnGrow;
        _alignment = 256;
        if (initialCapacity > 0) EnsureCapacity(initialCapacity);
    }

    private ulong Align(ulong value, ulong alignment)
        => (value + alignment - 1) / alignment * alignment;

    public VulkanBufferSlice Allocate(ulong size, ulong alignment = 0)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanArena));
        if (size == 0) throw new ArgumentOutOfRangeException(nameof(size));
        ulong align = alignment == 0 ? _alignment : Math.Max(alignment, _alignment);
        ulong start = Align(Used, align);
        ulong end = checked(start + size);
        EnsureCapacity(end);
        Used = end;
        return new VulkanBufferSlice(_buffer!, start, size);
    }

    public VulkanBufferSlice AllocateAligned(ulong size) => Allocate(size, _alignment);

    public void Reset() => Used = 0;

    public void Upload(VulkanBufferSlice slice, ReadOnlySpan<byte> data)
    {
        if (slice.Buffer != _buffer) throw new InvalidOperationException("Slice does not belong to this arena");
        if ((ulong)data.Length > slice.Size) throw new ArgumentOutOfRangeException(nameof(data));
        _buffer!.Upload(data, slice.Offset);
    }

    /// <summary>
    /// Creates a reusable host-visible staging batch uploader targeting this arena.
    /// Multiple weight tensors are packed into the staging buffer and flushed in a small
    /// number of batched command buffers instead of per-tensor synchronous uploads.
    /// </summary>
    public VulkanArenaUploadBatch BeginUploadBatch(ulong stagingCapacityBytes = VulkanArenaUploadBatch.DefaultStagingCapacityBytes)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanArena));
        return new VulkanArenaUploadBatch(this, stagingCapacityBytes);
    }

    internal bool WillGrow(ulong size, ulong alignment = 0)
    {
        if (_buffer == null) return true;
        ulong align = alignment == 0 ? _alignment : Math.Max(alignment, _alignment);
        ulong start = Align(Used, align);
        ulong end = checked(start + size);
        return end > _buffer.Size;
    }

    /// <summary>
    /// Shrinks a non-persistent workspace arena (<see cref="PreserveOnGrow"/> == false) when its
    /// backing capacity exceeds <paramref name="highWaterThreshold"/> (or <paramref name="targetCapacity"/>
    /// when <paramref name="highWaterThreshold"/> is 0). Passing <paramref name="targetCapacity"/> == 0
    /// releases the backing buffer completely. Resets <see cref="Used"/> to 0 on trim so subsequent
    /// callers re-slice the new buffer. Persistent weight arenas (<see cref="PreserveOnGrow"/> == true)
    /// are never trimmed and throw <see cref="InvalidOperationException"/>.
    /// </summary>
    public bool Trim(ulong targetCapacity, ulong highWaterThreshold = 0)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanArena));
        if (PreserveOnGrow)
            throw new InvalidOperationException($"Cannot trim persistent VulkanArena '{Name}' (PreserveOnGrow == true).");
        if (_buffer == null)
        {
            Used = 0;
            return false;
        }

        ulong threshold = highWaterThreshold > 0 ? Math.Max(highWaterThreshold, targetCapacity) : targetCapacity;
        if (_buffer.Size <= threshold)
            return false;

        if (targetCapacity == 0)
        {
            _buffer.Dispose();
            _buffer = null;
            Used = 0;
            return true;
        }

        ulong newCapacity = Align(targetCapacity, _alignment);
        if (newCapacity >= _buffer.Size)
            return false;

        var newBuffer = Context.CreateBuffer(newCapacity, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
        BufferAllocationCount++;
        _buffer.Dispose();
        _buffer = newBuffer;
        Used = 0;
        return true;
    }

    public void EnsureCapacity(ulong needed)
    {
        if (_buffer != null && _buffer.Size >= needed) return;
        ulong newCapacity = _buffer?.Size ?? 0;
        if (!PreserveOnGrow)
        {
            ulong target = Align(checked(needed + (1UL << 20)), _alignment);
            if (target > WorkspaceDoubleCeilingBytes)
            {
                newCapacity = Align(target, WorkspaceGrowthStepBytes);
            }
            else if (newCapacity == 0)
            {
                newCapacity = Math.Max(target, 1UL << 20);
            }
            else
            {
                while (newCapacity < needed)
                    newCapacity = Math.Min(checked(newCapacity * 2), WorkspaceDoubleCeilingBytes);
                if (newCapacity < target)
                    newCapacity = Math.Min(target, WorkspaceDoubleCeilingBytes);
            }
        }
        else
        {
            if (newCapacity == 0) newCapacity = Math.Max(needed, 1UL << 20);
            while (newCapacity < needed) newCapacity = checked(newCapacity * 2);
            // Grow in reasonable chunks to reduce reallocation.
            if (newCapacity < needed + (1UL << 20)) newCapacity = needed + (1UL << 20);
        }
        var newBuffer = Context.CreateBuffer(newCapacity, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
        BufferAllocationCount++;
        if (PreserveOnGrow && _buffer != null && _buffer.Size > 0)
        {
            var ctx = Context;
            var api = ctx.DeviceApi;
            using (ctx.AcquireScheduler(BatchPriority.Normal))
            using (var slotLease = ctx.AcquireCommandSlot())
            {
                var slot = slotLease.Slot;
                ctx.ResetAndBeginCommandBuffer(slot);
                var copy = new VkBufferCopy { srcOffset = 0, dstOffset = 0, size = _buffer.Size };
                api.vkCmdCopyBuffer(slot.CommandBuffer, _buffer.Buffer, newBuffer.Buffer, 1, &copy);
                ctx.MemoryBarrier(slot.CommandBuffer,
                    VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                    VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead);
                ctx.EndCommandBuffer(slot);
                ctx.Submit(slot);
                ctx.WaitForSlot(slot);
            }
        }
        _buffer?.Dispose();
        _buffer = newBuffer;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _buffer?.Dispose();
        _buffer = null;
    }
}

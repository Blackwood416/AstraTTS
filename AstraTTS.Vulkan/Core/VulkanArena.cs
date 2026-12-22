using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// A device-local bump arena backed by one VkBuffer. Weight arenas are persistent and
/// preserve data when growing; workspace arenas are reset per graph and discard data on grow.
/// Sub-allocations are aligned to max(256, minStorageBufferOffsetAlignment).
/// </summary>
public sealed unsafe class VulkanArena : IDisposable
{
    public VulkanContext Context { get; }
    public string Name { get; }
    public bool PreserveOnGrow { get; }
    public ulong Capacity => _buffer?.Size ?? 0;
    public ulong Used { get; private set; }
    public VulkanBuffer? Buffer => _buffer;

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

    public void EnsureCapacity(ulong needed)
    {
        if (_buffer != null && _buffer.Size >= needed) return;
        ulong newCapacity = _buffer?.Size ?? 0;
        if (newCapacity == 0) newCapacity = Math.Max(needed, 1UL << 20);
        while (newCapacity < needed) newCapacity = checked(newCapacity * 2);
        // Grow in reasonable chunks to reduce reallocation.
        if (newCapacity < needed + (1UL << 20)) newCapacity = needed + (1UL << 20);
        var newBuffer = Context.CreateBuffer(newCapacity, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
        if (PreserveOnGrow && _buffer != null && _buffer.Size > 0)
        {
            var ctx = Context;
            var api = ctx.DeviceApi;
            lock (ctx.SyncRoot)
            {
                ctx.ResetCommandBuffer();
                ctx.BeginCommandBuffer();
                var copy = new VkBufferCopy { srcOffset = 0, dstOffset = 0, size = _buffer.Size };
                api.vkCmdCopyBuffer(ctx.CommandBuffer, _buffer.Buffer, newBuffer.Buffer, 1, &copy);
                ctx.EndCommandBuffer();
                ctx.SubmitAndWait();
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

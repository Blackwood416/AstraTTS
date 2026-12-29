namespace AstraTTS.Vulkan;

/// <summary>A sub-range of a VulkanBuffer. Descriptor offsets are aligned by the arena.</summary>
public readonly struct VulkanBufferSlice
{
    public readonly VulkanBuffer Buffer;
    public readonly ulong Offset;
    public readonly ulong Size;

    public VulkanBufferSlice(VulkanBuffer buffer, ulong offset, ulong size)
    {
        if (offset + size > buffer.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Slice [{offset},{offset + size}) exceeds buffer size {buffer.Size}");
        Buffer = buffer;
        Offset = offset;
        Size = size;
    }

    private VulkanBufferSlice(ulong offset, ulong size)
    {
        Buffer = null!;
        Offset = offset;
        Size = size;
    }

    internal static VulkanBufferSlice CreateForTest(ulong offset, ulong size) => new(offset, size);

    public static VulkanBufferSlice Whole(VulkanBuffer buffer) => new(buffer, 0, buffer.Size);
}

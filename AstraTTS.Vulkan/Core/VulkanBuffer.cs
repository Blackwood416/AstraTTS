using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>Owned VkBuffer + VkDeviceMemory pair. Device-local and host-visible buffers are both supported.</summary>
public sealed unsafe class VulkanBuffer : IDisposable
{
    public VulkanContext Context { get; }
    public VkBuffer Buffer { get; private set; }
    public VkDeviceMemory Memory { get; private set; }
    public ulong Size { get; }
    public ulong AllocationSize { get; }
    public VkMemoryPropertyFlags MemoryProperties { get; }
    public bool IsHostVisible => (MemoryProperties & VkMemoryPropertyFlags.HostVisible) != 0;
    private int _disposed;

    internal VulkanBuffer(VulkanContext context, VkBuffer buffer, VkDeviceMemory memory, ulong size, ulong allocationSize, VkMemoryPropertyFlags properties)
    {
        Context = context;
        Buffer = buffer;
        Memory = memory;
        Size = size;
        AllocationSize = allocationSize;
        MemoryProperties = properties;
    }

    public void* Map(ulong offset = 0, ulong size = VkConstants.WholeSize)
    {
        if (!IsHostVisible) throw new VulkanException("Buffer is not host-visible");
        void* ptr = null;
        ulong mapSize = size == VkConstants.WholeSize ? VkConstants.WholeSize : size;
        Context.Check(Context.DeviceApi.vkMapMemory(Memory, offset, mapSize, 0, &ptr), "vkMapMemory");
        return ptr;
    }

    public void Unmap() => Context.DeviceApi.vkUnmapMemory(Memory);

    public void Upload(ReadOnlySpan<byte> data, ulong dstOffset = 0)
    {
        if ((ulong)data.Length + dstOffset > Size) throw new ArgumentOutOfRangeException(nameof(data));
        var ctx = Context;
        using var staging = ctx.CreateBuffer((ulong)data.Length, VkBufferUsageFlags.TransferSrc,
            VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent);
        void* p = staging.Map();
        data.CopyTo(new Span<byte>(p, data.Length));
        staging.Unmap();

        using var schedLease = ctx.AcquireScheduler(BatchPriority.Normal);
        using var slotLease = ctx.AcquireCommandSlot();
        var slot = slotLease.Slot;
        ctx.ResetAndBeginCommandBuffer(slot);
        var barrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = VkAccessFlags.HostWrite,
            dstAccessMask = VkAccessFlags.TransferRead,
        };
        ctx.DeviceApi.vkCmdPipelineBarrier(slot.CommandBuffer, VkPipelineStageFlags.Host, VkPipelineStageFlags.Transfer,
            0, 1, &barrier, 0, null, 0, null);
        var copy = new VkBufferCopy { srcOffset = 0, dstOffset = dstOffset, size = (ulong)data.Length };
        ctx.DeviceApi.vkCmdCopyBuffer(slot.CommandBuffer, staging.Buffer, Buffer, 1, &copy);
        var endBarrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = VkAccessFlags.TransferWrite,
            dstAccessMask = VkAccessFlags.ShaderRead,
        };
        ctx.DeviceApi.vkCmdPipelineBarrier(slot.CommandBuffer, VkPipelineStageFlags.Transfer, VkPipelineStageFlags.ComputeShader,
            0, 1, &endBarrier, 0, null, 0, null);
        ctx.EndCommandBuffer(slot);
        ctx.Submit(slot);
        ctx.WaitForSlot(slot);
    }

    public void Download(Span<byte> destination, ulong srcOffset = 0)
    {
        if ((ulong)destination.Length + srcOffset > Size) throw new ArgumentOutOfRangeException(nameof(destination));
        var ctx = Context;
        using var staging = ctx.CreateBuffer((ulong)destination.Length, VkBufferUsageFlags.TransferDst,
            VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
            VkMemoryPropertyFlags.HostCached);

        using (ctx.AcquireScheduler(BatchPriority.Normal))
        using (var slotLease = ctx.AcquireCommandSlot())
        {
            var slot = slotLease.Slot;
            ctx.ResetAndBeginCommandBuffer(slot);
            var barrier = new VkMemoryBarrier
            {
                sType = VkStructureType.MemoryBarrier,
                srcAccessMask = VkAccessFlags.ShaderWrite,
                dstAccessMask = VkAccessFlags.TransferRead,
            };
            ctx.DeviceApi.vkCmdPipelineBarrier(slot.CommandBuffer, VkPipelineStageFlags.ComputeShader, VkPipelineStageFlags.Transfer,
                0, 1, &barrier, 0, null, 0, null);
            var copy = new VkBufferCopy { srcOffset = srcOffset, dstOffset = 0, size = (ulong)destination.Length };
            ctx.DeviceApi.vkCmdCopyBuffer(slot.CommandBuffer, Buffer, staging.Buffer, 1, &copy);
            var endBarrier = new VkMemoryBarrier
            {
                sType = VkStructureType.MemoryBarrier,
                srcAccessMask = VkAccessFlags.TransferWrite,
                dstAccessMask = VkAccessFlags.HostRead,
            };
            ctx.DeviceApi.vkCmdPipelineBarrier(slot.CommandBuffer, VkPipelineStageFlags.Transfer, VkPipelineStageFlags.Host,
                0, 1, &endBarrier, 0, null, 0, null);
            ctx.EndCommandBuffer(slot);
            ctx.Submit(slot);
            ctx.WaitForSlot(slot);
        }

        void* p = staging.Map();
        new ReadOnlySpan<byte>(p, destination.Length).CopyTo(destination);
        staging.Unmap();
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try
        {
            if (Buffer.IsNotNull) Context.DeviceApi.vkDestroyBuffer(Buffer);
            if (Memory.IsNotNull) Context.DeviceApi.vkFreeMemory(Memory);
        }
        catch { }
    }
}

internal static class VkConstants
{
    public const ulong WholeSize = ulong.MaxValue;
}

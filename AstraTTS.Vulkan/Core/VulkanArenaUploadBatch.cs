using System.Runtime.InteropServices;
using AstraTTS.Inference;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Batched host-to-device weight uploader backed by a capped reusable host-visible staging buffer.
/// Multiple weight tensors are packed into the staging buffer without holding
/// <see cref="VulkanContext.SyncRoot"/>, then flushed in a single command buffer submission per chunk.
/// </summary>
public sealed unsafe class VulkanArenaUploadBatch : IDisposable
{
    public const ulong DefaultStagingCapacityBytes = 64UL << 20; // 64 MiB cap
    private const ulong MinStagingCapacityBytes = 4096UL;

    private readonly VulkanArena _arena;
    private readonly ulong _maxStagingCapacity;
    private VulkanBuffer? _staging;
    private void* _stagingPtr;
    private ulong _stagingCap;
    private ulong _stagingUsed;
    private VulkanBuffer? _dstBuffer;
    private readonly List<VkBufferCopy> _copies = new();
    private bool _disposed;

    public int FlushCount { get; private set; }
    public ulong StagingCapacity => _stagingCap;
    public ulong MaxStagingCapacity => _maxStagingCapacity;

    public VulkanArenaUploadBatch(VulkanArena arena, ulong stagingCapacityBytes = DefaultStagingCapacityBytes)
    {
        _arena = arena ?? throw new ArgumentNullException(nameof(arena));
        if (stagingCapacityBytes < MinStagingCapacityBytes)
            throw new ArgumentOutOfRangeException(nameof(stagingCapacityBytes),
                $"Staging capacity must be at least {MinStagingCapacityBytes} bytes.");
        _maxStagingCapacity = Align256(stagingCapacityBytes);
    }

    private static ulong Align256(ulong v) => checked(v + 255UL) & ~255UL;

    private void EnsureStaging(ulong neededHint)
    {
        if (_staging != null) return;
        ulong arenaCap = _arena.Capacity;
        ulong target = arenaCap > 0 ? Math.Min(_maxStagingCapacity, Math.Max(neededHint, arenaCap)) : _maxStagingCapacity;
        target = Math.Clamp(Align256(target), MinStagingCapacityBytes, _maxStagingCapacity);

        var buf = _arena.Context.CreateBuffer(
            target,
            VkBufferUsageFlags.TransferSrc,
            VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent);
        void* ptr;
        try
        {
            ptr = buf.Map();
        }
        catch
        {
            try { buf.Dispose(); } catch { }
            throw;
        }
        _staging = buf;
        _stagingPtr = ptr;
        _stagingCap = target;
        _stagingUsed = 0;
    }

    /// <summary>
    /// Allocates a slice in the target arena and stages <paramref name="data"/> for batched GPU copy.
    /// Automatically flushes when the staging buffer fills or before the arena grows.
    /// </summary>
    public VulkanBufferSlice Stage(ReadOnlySpan<byte> data, ulong alignment = 0)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanArenaUploadBatch));
        if (data.Length == 0) throw new ArgumentOutOfRangeException(nameof(data));

        ulong size = (ulong)data.Length;

        // If allocating this slice will trigger arena buffer growth, flush all pending copies
        // targeting the old buffer first so PreserveOnGrow copies complete weight data.
        if (_copies.Count > 0 && _arena.WillGrow(size, alignment))
            Flush();

        var slice = _arena.Allocate(size, alignment);
        EnsureStaging(Math.Min(size, _maxStagingCapacity));

        if (_dstBuffer != null && !ReferenceEquals(_dstBuffer, slice.Buffer))
            Flush();

        int offset = 0;
        while (offset < data.Length)
        {
            ulong alignedUsed = Align256(_stagingUsed);
            if (alignedUsed >= _stagingCap)
            {
                Flush();
                alignedUsed = 0;
            }

            ulong available = _stagingCap - alignedUsed;
            int remaining = data.Length - offset;
            if ((ulong)remaining > available && _copies.Count > 0)
            {
                // Flush current batch so this tensor starts at offset 0 of the staging ring,
                // avoiding unnecessary splits for tensors that fit within _stagingCap.
                Flush();
                alignedUsed = 0;
                available = _stagingCap;
            }

            int chunk = (int)Math.Min((ulong)remaining, available);
            data.Slice(offset, chunk).CopyTo(new Span<byte>((byte*)_stagingPtr + alignedUsed, chunk));

            _dstBuffer = slice.Buffer;
            _copies.Add(new VkBufferCopy
            {
                srcOffset = alignedUsed,
                dstOffset = slice.Offset + (ulong)offset,
                size = (ulong)chunk,
            });
            _stagingUsed = alignedUsed + (ulong)chunk;
            offset += chunk;

            if (offset < data.Length)
                Flush();
        }

        return slice;
    }

    public VulkanBufferSlice StageFloats(ReadOnlySpan<float> data, ulong alignment = 0)
        => Stage(MemoryMarshal.AsBytes(data), alignment);

    /// <summary>
    /// Submits all pending staged copies in a single Vulkan command buffer submission.
    /// Holds <see cref="VulkanContext.SyncRoot"/> only for command recording and submission.
    /// </summary>
    public void Flush()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanArenaUploadBatch));
        if (_copies.Count == 0) return;

        var ctx = _arena.Context;
        var api = ctx.DeviceApi;
        var dst = _dstBuffer ?? throw new InvalidOperationException("No destination buffer for staged copies.");
        var staging = _staging ?? throw new InvalidOperationException("Staging buffer not initialized.");

        using (ctx.AcquireScheduler(BatchPriority.Normal))
        using (var slotLease = ctx.AcquireCommandSlot())
        {
            var slot = slotLease.Slot;
            ctx.ResetAndBeginCommandBuffer(slot);

            var hostToTransfer = new VkMemoryBarrier
            {
                sType = VkStructureType.MemoryBarrier,
                srcAccessMask = VkAccessFlags.HostWrite,
                dstAccessMask = VkAccessFlags.TransferRead,
            };
            api.vkCmdPipelineBarrier(slot.CommandBuffer,
                VkPipelineStageFlags.Host, VkPipelineStageFlags.Transfer,
                0, 1, &hostToTransfer, 0, null, 0, null);

            var copySpan = CollectionsMarshal.AsSpan(_copies);
            fixed (VkBufferCopy* pCopies = copySpan)
            {
                api.vkCmdCopyBuffer(slot.CommandBuffer, staging.Buffer, dst.Buffer, (uint)copySpan.Length, pCopies);
            }

            var transferToShader = new VkMemoryBarrier
            {
                sType = VkStructureType.MemoryBarrier,
                srcAccessMask = VkAccessFlags.TransferWrite,
                dstAccessMask = VkAccessFlags.ShaderRead,
            };
            api.vkCmdPipelineBarrier(slot.CommandBuffer,
                VkPipelineStageFlags.Transfer, VkPipelineStageFlags.ComputeShader,
                0, 1, &transferToShader, 0, null, 0, null);

            ctx.EndCommandBuffer(slot);
            ctx.Submit(slot);
            ctx.WaitForSlot(slot);
        }

        _copies.Clear();
        _stagingUsed = 0;
        _dstBuffer = null;
        FlushCount++;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _copies.Clear();
        _dstBuffer = null;
        if (_staging != null)
        {
            if (_stagingPtr != null)
            {
                try { _staging.Unmap(); } catch { }
                _stagingPtr = null;
            }
            try { _staging.Dispose(); } catch { }
            _staging = null;
        }
        _stagingCap = 0;
        _stagingUsed = 0;
    }
}

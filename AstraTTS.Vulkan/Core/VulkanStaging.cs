using System.Runtime.InteropServices;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Reusable persistent mapped staging for recording H2D/D2H copies into the same command
/// buffer as compute dispatches (one vkQueueSubmit instead of separate Upload/Download submits).
/// Call Begin() after VulkanGraphRecorder.Begin(), then Upload/Download, EndAndWait(), ReadDownload().
/// Caller must hold VulkanContext.SyncRoot.
/// </summary>
public sealed unsafe class VulkanStaging : IDisposable
{
    private readonly struct PendingCopy
    {
        public readonly VkBuffer SrcBuffer;
        public readonly ulong SrcOffset;
        public readonly VkBuffer DstBuffer;
        public readonly ulong DstOffset;
        public readonly ulong Size;

        public PendingCopy(VkBuffer srcBuffer, ulong srcOffset, VkBuffer dstBuffer, ulong dstOffset, ulong size)
        {
            SrcBuffer = srcBuffer;
            SrcOffset = srcOffset;
            DstBuffer = dstBuffer;
            DstOffset = dstOffset;
            Size = size;
        }
    }

    internal delegate void BarrierRecordCallback(
        VkPipelineStageFlags srcStage,
        VkAccessFlags srcAccess,
        VkPipelineStageFlags dstStage,
        VkAccessFlags dstAccess);

    internal delegate void CopyRecordCallback(
        VkBuffer srcBuffer,
        ulong srcOffset,
        VkBuffer dstBuffer,
        ulong dstOffset,
        ulong size);

    private readonly VulkanContext? _ctx;
    private readonly BarrierRecordCallback? _onBarrier;
    private readonly CopyRecordCallback? _onCopy;
    private readonly byte[]? _testUpBuf;
    private readonly byte[]? _testDownBuf;
    private VulkanBuffer? _up;
    private VulkanBuffer? _down;
    private void* _upPtr;
    private void* _downPtr;
    private ulong _upCap;
    private ulong _downCap;
    private ulong _upUsed;
    private ulong _downUsed;
    private bool _upBound;
    private bool _downBound;
    private bool _batchingUploads;
    private bool _batchingDownloads;
    private readonly List<PendingCopy> _pendingUploads = new();
    private readonly List<PendingCopy> _pendingDownloads = new();
    private readonly List<(IntPtr BasePtr, ulong Offset, int Size)> _downloads = new();
    private readonly List<(VulkanBuffer Buffer, IntPtr Ptr)> _retired = new();
    private readonly List<(VulkanBuffer Buffer, IntPtr Ptr)> _retiredDownloads = new();
    private bool _disposed;

    public int UploadBarrierCount { get; private set; }
    public int UploadCopyCount { get; private set; }
    public int DownloadBarrierCount { get; private set; }
    public int DownloadCopyCount { get; private set; }

    public VulkanStaging(VulkanContext context)
    {
        _ctx = context ?? throw new ArgumentNullException(nameof(context));
    }

    /// <summary>Internal test constructor for verifying barrier coalescing without a physical Vulkan device.</summary>
    internal VulkanStaging(
        BarrierRecordCallback onBarrier,
        CopyRecordCallback onCopy,
        int uploadCapacityBytes = 1 << 20,
        int downloadCapacityBytes = 1 << 20)
    {
        _ctx = null;
        _onBarrier = onBarrier ?? throw new ArgumentNullException(nameof(onBarrier));
        _onCopy = onCopy ?? throw new ArgumentNullException(nameof(onCopy));
        _testUpBuf = new byte[uploadCapacityBytes];
        _testDownBuf = new byte[downloadCapacityBytes];
        _upCap = (ulong)uploadCapacityBytes;
        _downCap = (ulong)downloadCapacityBytes;
    }

    private static ulong Align256(ulong v) => checked(v + 255UL) & ~255UL;

    private static void DisposeBuffer(VulkanBuffer? buf, IntPtr ptr)
    {
        if (buf == null) return;
        if (ptr != 0)
        {
            try { buf.Unmap(); } catch { }
        }
        try { buf.Dispose(); } catch { }
    }

    private void ReleaseRetired()
    {
        for (int i = 0; i < _retired.Count; i++)
            DisposeBuffer(_retired[i].Buffer, _retired[i].Ptr);
        _retired.Clear();
        for (int i = 0; i < _retiredDownloads.Count; i++)
            DisposeBuffer(_retiredDownloads[i].Buffer, _retiredDownloads[i].Ptr);
        _retiredDownloads.Clear();
    }

    /// <summary>
    /// Transfers any retired upload staging buffers onto <paramref name="slot"/> so they are
    /// freed only after that slot's fence signals. Retired download buffers must stay alive
    /// until the caller has read the corresponding <see cref="ReadDownload"/> entries, so they
    /// are intentionally kept out of the slot retirement queue.
    /// </summary>
    internal void AttachRetiredTo(VulkanCommandSlot? slot)
    {
        if (slot == null || _retired.Count == 0) return;
        for (int i = 0; i < _retired.Count; i++)
        {
            var (buf, ptr) = _retired[i];
            slot.DeferRelease(() => DisposeBuffer(buf, ptr));
        }
        _retired.Clear();
    }

    internal int RetiredCount => _retired.Count + _retiredDownloads.Count;

    public void Begin(ulong reserveUploadBytes = 0, ulong reserveDownloadBytes = 0)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        ReleaseRetired();
        _upUsed = 0;
        _downUsed = 0;
        _upBound = false;
        _downBound = false;
        _batchingUploads = false;
        _batchingDownloads = false;
        _pendingUploads.Clear();
        _pendingDownloads.Clear();
        _downloads.Clear();
        UploadBarrierCount = 0;
        UploadCopyCount = 0;
        DownloadBarrierCount = 0;
        DownloadCopyCount = 0;
        if (reserveUploadBytes > 0) EnsureUpload(reserveUploadBytes);
        if (reserveDownloadBytes > 0) EnsureDownload(reserveDownloadBytes);
    }

    /// <summary>
    /// Enters batched upload mode so subsequent <see cref="Upload"/> calls defer barrier and
    /// copy recording until <see cref="FlushUploads"/> is called.
    /// </summary>
    public void BeginUploads()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        _batchingUploads = true;
    }

    /// <summary>
    /// Enters batched download mode so subsequent <see cref="Download"/> calls defer barrier and
    /// copy recording until <see cref="FlushDownloads"/> is called.
    /// </summary>
    public void BeginDownloads()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        _batchingDownloads = true;
    }

    private static ulong NextCapacity(ulong prevCap, ulong needed)
    {
        ulong grown = prevCap <= (ulong.MaxValue >> 1) ? prevCap * 2UL : ulong.MaxValue;
        ulong cap = Math.Max(Math.Max(needed, grown), 1UL << 20);
        return Align256(cap);
    }

    private void EnsureUpload(ulong needed)
    {
        if (_ctx == null)
        {
            if (needed > _upCap)
                throw new InvalidOperationException($"Test staging upload capacity exceeded: {needed} > {_upCap}");
            return;
        }
        if (_up != null && _upCap >= needed) return;
        ulong cap = NextCapacity(_upCap, needed);
        var newBuf = _ctx.CreateBuffer(cap, VkBufferUsageFlags.TransferSrc,
            VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
            VkMemoryPropertyFlags.HostCached);
        void* newPtr;
        try
        {
            newPtr = newBuf.Map();
        }
        catch
        {
            try { newBuf.Dispose(); } catch { }
            throw;
        }
        if (_up != null)
        {
            if (_upBound) _retired.Add((_up, (IntPtr)_upPtr));
            else DisposeBuffer(_up, (IntPtr)_upPtr);
        }
        _up = newBuf;
        _upPtr = newPtr;
        _upCap = cap;
        _upUsed = 0;
        _upBound = false;
    }

    private void EnsureDownload(ulong needed)
    {
        if (_ctx == null)
        {
            if (needed > _downCap)
                throw new InvalidOperationException($"Test staging download capacity exceeded: {needed} > {_downCap}");
            return;
        }
        if (_down != null && _downCap >= needed) return;
        ulong cap = NextCapacity(_downCap, needed);
        var newBuf = _ctx.CreateBuffer(cap, VkBufferUsageFlags.TransferDst,
            VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
            VkMemoryPropertyFlags.HostCached);
        void* newPtr;
        try
        {
            newPtr = newBuf.Map();
        }
        catch
        {
            try { newBuf.Dispose(); } catch { }
            throw;
        }
        if (_down != null)
        {
            if (_downBound) _retiredDownloads.Add((_down, (IntPtr)_downPtr));
            else DisposeBuffer(_down, (IntPtr)_downPtr);
        }
        _down = newBuf;
        _downPtr = newPtr;
        _downCap = cap;
        _downUsed = 0;
        _downBound = false;
    }

    /// <summary>
    /// Copies <paramref name="data"/> into mapped host upload staging memory and queues a copy
    /// into <paramref name="dst"/>. Does not require holding <see cref="VulkanContext.SyncRoot"/>;
    /// call <see cref="FlushUploads"/> inside the command-buffer recording scope to emit one
    /// <c>Host -> Transfer</c> barrier, all queued copies, and one <c>Transfer -> ComputeShader</c> barrier.
    /// </summary>
    public void StageUpload(VulkanBufferSlice dst, ReadOnlySpan<byte> data)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        if (data.Length == 0) return;
        ulong len = (ulong)data.Length;
        if (len > dst.Size)
            throw new ArgumentOutOfRangeException(nameof(data), "upload exceeds destination slice");
        ulong off = Align256(_upUsed);
        if ((_ctx != null && _up == null) || off > _upCap || len > _upCap - off)
        {
            ulong target = off <= ulong.MaxValue - len ? off + len : len;
            EnsureUpload(Math.Max(len, target));
            off = 0;
        }
        if (_testUpBuf != null)
            data.CopyTo(_testUpBuf.AsSpan((int)off, data.Length));
        else
            data.CopyTo(new Span<byte>((byte*)_upPtr + off, data.Length));
        _upUsed = off + len;
        _upBound = true;

        VkBuffer srcBuf = _up != null ? _up.Buffer : default;
        VkBuffer dstBuf = dst.Buffer != null ? dst.Buffer.Buffer : default;
        _pendingUploads.Add(new PendingCopy(srcBuf, off, dstBuf, dst.Offset, len));
    }

    /// <summary>
    /// Records one <c>Host -> Transfer</c> barrier, all pending <c>vkCmdCopyBuffer</c> upload
    /// commands, and one <c>Transfer -> ComputeShader</c> barrier, then clears the pending upload list.
    /// </summary>
    public void FlushUploads(VulkanGraphRecorder? rec)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        _batchingUploads = false;
        if (_pendingUploads.Count == 0) return;

        RecordBarrier(rec, VkPipelineStageFlags.Host, VkAccessFlags.HostWrite,
            VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
        UploadBarrierCount++;

        for (int i = 0; i < _pendingUploads.Count; i++)
        {
            var item = _pendingUploads[i];
            RecordCopy(rec, item);
            UploadCopyCount++;
        }

        RecordBarrier(rec, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
            VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead);
        UploadBarrierCount++;

        _pendingUploads.Clear();
        AttachRetiredTo(rec?.ActiveSlot);
    }

    public void Upload(VulkanGraphRecorder rec, VulkanBufferSlice dst, ReadOnlySpan<byte> data)
    {
        StageUpload(dst, data);
        if (!_batchingUploads)
            FlushUploads(rec);
    }

    public void Download(VulkanGraphRecorder? rec, VulkanBufferSlice src, int byteCount)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        if (byteCount <= 0) return;
        ulong len = (ulong)byteCount;
        if (len > src.Size)
            throw new ArgumentOutOfRangeException(nameof(byteCount), "download exceeds source slice");
        ulong off = Align256(_downUsed);
        if ((_ctx != null && _down == null) || off > _downCap || len > _downCap - off)
        {
            ulong target = off <= ulong.MaxValue - len ? off + len : len;
            EnsureDownload(Math.Max(len, target));
            off = 0;
        }
        _downUsed = off + len;
        _downBound = true;
        _downloads.Add(((IntPtr)_downPtr, off, byteCount));

        VkBuffer srcBuf = src.Buffer != null ? src.Buffer.Buffer : default;
        VkBuffer dstBuf = _down != null ? _down.Buffer : default;
        _pendingDownloads.Add(new PendingCopy(srcBuf, src.Offset, dstBuf, off, len));

        if (!_batchingDownloads)
            FlushDownloads(rec);
    }

    /// <summary>
    /// Records one <c>ComputeShader -> Transfer</c> barrier, all pending <c>vkCmdCopyBuffer</c>
    /// download commands, and one <c>Transfer -> Host</c> barrier, then clears the pending download list.
    /// </summary>
    public void FlushDownloads(VulkanGraphRecorder? rec)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        _batchingDownloads = false;
        if (_pendingDownloads.Count == 0) return;

        RecordBarrier(rec, VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
            VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
        DownloadBarrierCount++;

        for (int i = 0; i < _pendingDownloads.Count; i++)
        {
            var item = _pendingDownloads[i];
            RecordCopy(rec, item);
            DownloadCopyCount++;
        }

        RecordBarrier(rec, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
            VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
        DownloadBarrierCount++;

        _pendingDownloads.Clear();
        AttachRetiredTo(rec?.ActiveSlot);
    }

    private void RecordBarrier(
        VulkanGraphRecorder? rec,
        VkPipelineStageFlags srcStage,
        VkAccessFlags srcAccess,
        VkPipelineStageFlags dstStage,
        VkAccessFlags dstAccess)
    {
        if (_onBarrier != null)
        {
            _onBarrier(srcStage, srcAccess, dstStage, dstAccess);
            return;
        }
        var ctx = rec!.Context;
        var barrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = srcAccess,
            dstAccessMask = dstAccess,
        };
        ctx.DeviceApi.vkCmdPipelineBarrier(rec.CommandBuffer, srcStage, dstStage,
            0, 1, &barrier, 0, null, 0, null);
    }

    private void RecordCopy(VulkanGraphRecorder? rec, in PendingCopy item)
    {
        if (_onCopy != null)
        {
            _onCopy(item.SrcBuffer, item.SrcOffset, item.DstBuffer, item.DstOffset, item.Size);
            return;
        }
        var ctx = rec!.Context;
        var copy = new VkBufferCopy { srcOffset = item.SrcOffset, dstOffset = item.DstOffset, size = item.Size };
        ctx.DeviceApi.vkCmdCopyBuffer(rec.CommandBuffer, item.SrcBuffer, item.DstBuffer, 1, &copy);
    }

    public void ReadDownload(Span<byte> destination, int index = 0)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        if (index < 0 || index >= _downloads.Count)
            throw new ArgumentOutOfRangeException(nameof(index), $"download index {index} out of range (count={_downloads.Count})");
        var (basePtr, off, size) = _downloads[index];
        if (destination.Length < size)
            throw new ArgumentException($"destination too small: {destination.Length} < {size}", nameof(destination));
        if (_testDownBuf != null)
        {
            _testDownBuf.AsSpan((int)off, size).CopyTo(destination);
            return;
        }
        if (basePtr == 0)
            throw new InvalidOperationException($"download index {index} has no backing staging buffer");
        new ReadOnlySpan<byte>((byte*)basePtr + off, size).CopyTo(destination);
    }

    public int DownloadCount => _downloads.Count;

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _batchingUploads = false;
        _batchingDownloads = false;
        _pendingUploads.Clear();
        _pendingDownloads.Clear();
        ReleaseRetired();
        _downloads.Clear();
        DisposeBuffer(_up, (IntPtr)_upPtr);
        DisposeBuffer(_down, (IntPtr)_downPtr);
        _up = null;
        _down = null;
        _upPtr = null;
        _downPtr = null;
        _upCap = 0;
        _downCap = 0;
    }
}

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
    private readonly VulkanContext _ctx;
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
    private readonly List<(IntPtr BasePtr, ulong Offset, int Size)> _downloads = new();
    private readonly List<(VulkanBuffer Buffer, IntPtr Ptr)> _retired = new();
    private bool _disposed;

    public VulkanStaging(VulkanContext context)
    {
        _ctx = context;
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
    }

    public void Begin(ulong reserveUploadBytes = 0, ulong reserveDownloadBytes = 0)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        ReleaseRetired();
        _upUsed = 0;
        _downUsed = 0;
        _upBound = false;
        _downBound = false;
        _downloads.Clear();
        if (reserveUploadBytes > 0) EnsureUpload(reserveUploadBytes);
        if (reserveDownloadBytes > 0) EnsureDownload(reserveDownloadBytes);
    }

    private static ulong NextCapacity(ulong prevCap, ulong needed)
    {
        ulong grown = prevCap <= (ulong.MaxValue >> 1) ? prevCap * 2UL : ulong.MaxValue;
        ulong cap = Math.Max(Math.Max(needed, grown), 1UL << 20);
        return Align256(cap);
    }

    private void EnsureUpload(ulong needed)
    {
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
            if (_downBound) _retired.Add((_down, (IntPtr)_downPtr));
            else DisposeBuffer(_down, (IntPtr)_downPtr);
        }
        _down = newBuf;
        _downPtr = newPtr;
        _downCap = cap;
        _downUsed = 0;
        _downBound = false;
    }

    public void Upload(VulkanGraphRecorder rec, VulkanBufferSlice dst, ReadOnlySpan<byte> data)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        if (data.Length == 0) return;
        ulong len = (ulong)data.Length;
        if (len > dst.Size)
            throw new ArgumentOutOfRangeException(nameof(data), "upload exceeds destination slice");
        ulong off = Align256(_upUsed);
        if (_up == null || off > _upCap || len > _upCap - off)
        {
            ulong target = off <= ulong.MaxValue - len ? off + len : len;
            EnsureUpload(Math.Max(len, target));
            off = 0;
        }
        data.CopyTo(new Span<byte>((byte*)_upPtr + off, data.Length));
        _upUsed = off + len;
        _upBound = true;

        var cmd = rec.Context.CommandBuffer;
        var barrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = VkAccessFlags.HostWrite,
            dstAccessMask = VkAccessFlags.TransferRead,
        };
        rec.Context.DeviceApi.vkCmdPipelineBarrier(cmd, VkPipelineStageFlags.Host, VkPipelineStageFlags.Transfer,
            0, 1, &barrier, 0, null, 0, null);
        var copy = new VkBufferCopy { srcOffset = off, dstOffset = dst.Offset, size = len };
        rec.Context.DeviceApi.vkCmdCopyBuffer(cmd, _up!.Buffer, dst.Buffer.Buffer, 1, &copy);
        var endBarrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = VkAccessFlags.TransferWrite,
            dstAccessMask = VkAccessFlags.ShaderRead,
        };
        rec.Context.DeviceApi.vkCmdPipelineBarrier(cmd, VkPipelineStageFlags.Transfer, VkPipelineStageFlags.ComputeShader,
            0, 1, &endBarrier, 0, null, 0, null);
    }

    public void Download(VulkanGraphRecorder rec, VulkanBufferSlice src, int byteCount)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        if (byteCount <= 0) return;
        ulong len = (ulong)byteCount;
        if (len > src.Size)
            throw new ArgumentOutOfRangeException(nameof(byteCount), "download exceeds source slice");
        ulong off = Align256(_downUsed);
        if (_down == null || off > _downCap || len > _downCap - off)
        {
            ulong target = off <= ulong.MaxValue - len ? off + len : len;
            EnsureDownload(Math.Max(len, target));
            off = 0;
        }
        _downUsed = off + len;
        _downBound = true;
        _downloads.Add(((IntPtr)_downPtr, off, byteCount));

        var cmd = rec.Context.CommandBuffer;
        var barrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = VkAccessFlags.ShaderWrite,
            dstAccessMask = VkAccessFlags.TransferRead,
        };
        rec.Context.DeviceApi.vkCmdPipelineBarrier(cmd, VkPipelineStageFlags.ComputeShader, VkPipelineStageFlags.Transfer,
            0, 1, &barrier, 0, null, 0, null);
        var copy = new VkBufferCopy { srcOffset = src.Offset, dstOffset = off, size = len };
        rec.Context.DeviceApi.vkCmdCopyBuffer(cmd, src.Buffer.Buffer, _down!.Buffer, 1, &copy);
        var endBarrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = VkAccessFlags.TransferWrite,
            dstAccessMask = VkAccessFlags.HostRead,
        };
        rec.Context.DeviceApi.vkCmdPipelineBarrier(cmd, VkPipelineStageFlags.Transfer, VkPipelineStageFlags.Host,
            0, 1, &endBarrier, 0, null, 0, null);
    }

    public void ReadDownload(Span<byte> destination, int index = 0)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanStaging));
        if (index < 0 || index >= _downloads.Count)
            throw new ArgumentOutOfRangeException(nameof(index), $"download index {index} out of range (count={_downloads.Count})");
        var (basePtr, off, size) = _downloads[index];
        if (basePtr == 0)
            throw new InvalidOperationException($"download index {index} has no backing staging buffer");
        if (destination.Length < size)
            throw new ArgumentException($"destination too small: {destination.Length} < {size}", nameof(destination));
        new ReadOnlySpan<byte>((byte*)basePtr + off, size).CopyTo(destination);
    }

    public int DownloadCount => _downloads.Count;

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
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

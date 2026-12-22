using System.Runtime.InteropServices;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Persistent VkPipelineCache. Loads existing cache data if present and writes updated data
/// on Save/Dispose. Failures to read/write disk never prevent GPU execution.
/// </summary>
public sealed unsafe class VulkanPipelineCache : IDisposable
{
    public VulkanContext Context { get; }
    public VkPipelineCache Handle { get; private set; }
    public string? CachePath { get; }
    private bool _disposed;

    public VulkanPipelineCache(VulkanContext context, string? cachePath = null)
    {
        Context = context;
        CachePath = cachePath ?? DefaultCachePath(context);
        byte[]? initial = null;
        try
        {
            if (CachePath != null && File.Exists(CachePath))
                initial = File.ReadAllBytes(CachePath);
        }
        catch { initial = null; }

        var ci = new VkPipelineCacheCreateInfo
        {
            sType = VkStructureType.PipelineCacheCreateInfo,
        };
        VkPipelineCache cache = default;
        if (initial != null && initial.Length > 0)
        {
            fixed (byte* p = initial)
            {
                ci.initialDataSize = (nuint)initial.Length;
                ci.pInitialData = p;
                VkResult r = context.DeviceApi.vkCreatePipelineCache(&ci, null, &cache);
                if (r != VkResult.Success)
                {
                    ci.initialDataSize = 0;
                    ci.pInitialData = null;
                    context.Check(context.DeviceApi.vkCreatePipelineCache(&ci, null, &cache), "vkCreatePipelineCache");
                }
            }
        }
        else
        {
            context.Check(context.DeviceApi.vkCreatePipelineCache(&ci, null, &cache), "vkCreatePipelineCache");
        }
        Handle = cache;
    }

    public static string? DefaultCachePath(VulkanContext context)
    {
        string? dir = Environment.GetEnvironmentVariable("ASTRATTS_VK_CACHE_DIR");
        if (string.IsNullOrWhiteSpace(dir))
        {
            string baseDir = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            if (string.IsNullOrWhiteSpace(baseDir)) return null;
            dir = Path.Combine(baseDir, "AstraTTS", "vk_cache");
        }
        try { Directory.CreateDirectory(dir); } catch { return null; }
        var d = context.DeviceInfo;
        string file = $"vk_cache_{d.VendorId:x4}_{d.DeviceId:x4}_{d.DriverVersion}.bin";
        return Path.Combine(dir, file);
    }

    public byte[] GetData()
    {
        if (_disposed || Handle.IsNull) return Array.Empty<byte>();
        var api = Context.DeviceApi;
        nuint size = 0;
        VkResult r = api.vkGetPipelineCacheData(Handle, &size, null);
        if (r != VkResult.Success || size == 0) return Array.Empty<byte>();
        var data = new byte[(int)size];
        fixed (byte* p = data)
        {
            nuint actual = size;
            r = api.vkGetPipelineCacheData(Handle, &actual, p);
            if (r != VkResult.Success) return Array.Empty<byte>();
            if ((int)actual < data.Length) Array.Resize(ref data, (int)actual);
        }
        return data;
    }

    public void Save()
    {
        if (_disposed || CachePath == null) return;
        try
        {
            var data = GetData();
            if (data.Length == 0) return;
            string? dir = Path.GetDirectoryName(CachePath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            string tmp = CachePath + ".tmp";
            File.WriteAllBytes(tmp, data);
            File.Move(tmp, CachePath, overwrite: true);
        }
        catch { /* cache persistence is best-effort */ }
    }

    public void Dispose()
    {
        if (_disposed) return;
        Save();
        _disposed = true;
        try
        {
            if (Handle.IsNotNull) Context.DeviceApi.vkDestroyPipelineCache(Handle);
        }
        catch { }
    }
}

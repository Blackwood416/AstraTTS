using System.Runtime.InteropServices;
using Vortice.Vulkan;
using VorticeVk = Vortice.Vulkan.Vulkan;

namespace AstraTTS.Vulkan;

public sealed class VulkanQueueFamilyInfo
{
    public uint Index;
    public VkQueueFlags Flags;
    public uint QueueCount;
    public uint TimestampValidBits;
}

public sealed class VulkanMemoryTypeInfo
{
    public uint Index;
    public VkMemoryPropertyFlags Flags;
    public uint HeapIndex;
}

public sealed class VulkanMemoryHeapInfo
{
    public uint Index;
    public ulong Size;
    public VkMemoryHeapFlags Flags;
}

public sealed class VulkanCoopMatInfo
{
    public uint M, N, K;
    public VkComponentTypeKHR AType, BType, CType, ResultType;
    public VkScopeKHR Scope;
    public bool SaturatingAccumulation;
}

public sealed class VulkanDeviceInfo
{
    public int DeviceIndex;
    public string Name = "";
    public uint VendorId;
    public uint DeviceId;
    public uint DriverVersion;
    public VkVersion ApiVersion;
    public VkPhysicalDeviceType DeviceType;
    public List<string> Extensions = new();
    public List<VulkanQueueFamilyInfo> QueueFamilies = new();
    public List<VulkanMemoryTypeInfo> MemoryTypes = new();
    public List<VulkanMemoryHeapInfo> MemoryHeaps = new();
    public List<VulkanCoopMatInfo> CooperativeMatrix = new();
    public bool HasCooperativeMatrix;
    public bool HasBfloat16Type;
    public bool HasBfloat16DotProduct;
    public bool HasBfloat16CoopMat;
    public bool HasVulkanMemoryModel;
    public bool HasShaderFloat16;
    public bool HasShaderInt8;
    public bool HasStorageBuffer16Bit;
    public bool HasStorageBuffer8Bit;
    public bool HasSynchronization2;
    public bool HasSubgroupSizeControl;
    public bool HasSubgroupClustered;
    public uint MinSubgroupSize;
    public uint MaxSubgroupSize;
    public uint SubgroupSize;
    public uint MaxComputeSharedMemorySize;
    public uint MaxComputeWorkGroupInvocations;
    public float TimestampPeriod;
}

public sealed class VulkanProbeResult
{
    public bool Available;
    public string? Error;
    public VkVersion LoaderVersion;
    public List<VulkanDeviceInfo> Devices = new();
}

/// <summary>
/// M0 capability probe. It creates a temporary Vulkan instance, enumerates physical devices
/// and their compute/cooperative-matrix capabilities, then destroys the instance.
/// No logical device is created.
/// </summary>
public static unsafe class VulkanProbe
{
    public static VulkanProbeResult Probe()
    {
        var result = new VulkanProbeResult();
        VkInstance instance = default;
        try
        {
            string loader = OperatingSystem.IsWindows() ? "vulkan-1.dll"
                : OperatingSystem.IsMacOS() ? "libvulkan.1.dylib"
                : "libvulkan.so.1";
            VkResult init = VorticeVk.vkInitialize(loader);
            if (init != VkResult.Success)
            {
                result.Error = $"Vulkan loader '{loader}' unavailable: {init}";
                return result;
            }
            uint loaderVersion = 0;
            if (VorticeVk.vkEnumerateInstanceVersion(&loaderVersion) != VkResult.Success)
            {
                result.Error = "vkEnumerateInstanceVersion failed";
                return result;
            }
            result.LoaderVersion = new VkVersion(loaderVersion);

            byte* appName = (byte*)Marshal.StringToCoTaskMemUTF8("AstraTTS.Vulkan.Probe");
            byte* engineName = (byte*)Marshal.StringToCoTaskMemUTF8("AstraTTS");
            try
            {
                var app = new VkApplicationInfo
                {
                    sType = VkStructureType.ApplicationInfo,
                    pApplicationName = appName,
                    applicationVersion = new VkVersion(1, 0, 0),
                    pEngineName = engineName,
                    engineVersion = new VkVersion(1, 0, 0),
                    apiVersion = new VkVersion(1, 3, 0),
                };
                var create = new VkInstanceCreateInfo
                {
                    sType = VkStructureType.InstanceCreateInfo,
                    pApplicationInfo = &app,
                };
                VkInstance inst = default;
                VkResult r = VorticeVk.vkCreateInstance(&create, null, &inst);
                if (r != VkResult.Success)
                {
                    result.Error = $"vkCreateInstance failed: {r}";
                    return result;
                }
                instance = inst;
            }
            finally
            {
                Marshal.FreeCoTaskMem((IntPtr)appName);
                Marshal.FreeCoTaskMem((IntPtr)engineName);
            }

            var api = VorticeVk.GetApi(instance);
            uint deviceCount = 0;
            VkResult er = api.vkEnumeratePhysicalDevices(out deviceCount);
            if (er != VkResult.Success)
            {
                result.Error = $"vkEnumeratePhysicalDevices(count) failed: {er}";
                return result;
            }
            if (deviceCount == 0)
            {
                result.Error = "No Vulkan physical devices";
                return result;
            }
            var physical = new VkPhysicalDevice[deviceCount];
            er = api.vkEnumeratePhysicalDevices(physical.AsSpan());
            if (er != VkResult.Success)
            {
                result.Error = $"vkEnumeratePhysicalDevices failed: {er}";
                return result;
            }
            for (int i = 0; i < physical.Length; i++)
                result.Devices.Add(VulkanDeviceQuery.Describe(api, physical[i], i));
            result.Available = true;
            return result;
        }
        catch (Exception ex)
        {
            result.Error = ex.GetType().Name + ": " + ex.Message;
            return result;
        }
        finally
        {
            if (instance.IsNotNull)
            {
                try { VorticeVk.GetApi(instance).vkDestroyInstance(); } catch { }
            }
        }
    }
}

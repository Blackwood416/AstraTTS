using System.Runtime.InteropServices;
using Vortice.Vulkan;
using VorticeVk = Vortice.Vulkan.Vulkan;

namespace AstraTTS.Vulkan;

public sealed class VulkanException : Exception
{
    public VulkanException(string message) : base(message) { }
    public VulkanException(string message, Exception inner) : base(message, inner) { }
}

/// <summary>
/// Minimal Vulkan compute context for M0/M1. It owns one instance, one logical device,
/// one compute queue, one command pool, one reusable command buffer and one fence.
/// All optional extensions are queried before enabling; no Vulkan SDK is required at runtime.
/// </summary>
public sealed unsafe class VulkanContext : IDisposable
{
    public const string PushDescriptorExtension = "VK_KHR_push_descriptor";

    public VkInstance Instance { get; private set; }
    public VkInstanceApi InstanceApi { get; private set; } = null!;
    public VkPhysicalDevice PhysicalDevice { get; private set; }
    public VkDevice Device { get; private set; }
    public VkDeviceApi DeviceApi { get; private set; } = null!;
    public VkQueue ComputeQueue { get; private set; }
    public uint ComputeQueueFamily { get; private set; }
    public VkCommandPool CommandPool { get; private set; }
    public VkCommandBuffer CommandBuffer { get; private set; }
    public VkFence Fence { get; private set; }
    public VulkanDeviceInfo DeviceInfo { get; private set; } = null!;
    public bool ValidationEnabled { get; private set; }
    public bool SupportsPushDescriptors { get; private set; }
    /// <summary>External synchronization for the shared command buffer/fence/submission sequence.</summary>
    public object SyncRoot { get; } = new();

    private bool _disposed;

    private VulkanContext() { }

    internal static VulkanContext CreateForTest(VulkanDeviceInfo deviceInfo)
    {
        return new VulkanContext
        {
            DeviceInfo = deviceInfo ?? throw new ArgumentNullException(nameof(deviceInfo)),
        };
    }

    public static VulkanContext Create(int deviceIndex = -1, bool enableValidation = false, bool requirePushDescriptors = false, bool allowSoftwareDevice = false)
    {
        var ctx = new VulkanContext();
        try
        {
            ctx.Initialize(deviceIndex, enableValidation, requirePushDescriptors, allowSoftwareDevice);
            return ctx;
        }
        catch
        {
            ctx.Dispose();
            throw;
        }
    }

    internal static void EnsurePushDescriptorsSupported(VulkanDeviceInfo deviceInfo)
    {
        if (!deviceInfo.Extensions.Contains(PushDescriptorExtension))
        {
            throw new VulkanException(
                $"Vulkan device '{deviceInfo.Name}' (index {deviceInfo.DeviceIndex}) does not support required extension {PushDescriptorExtension} for multi-dispatch model graphs.");
        }
    }

    private void Initialize(int deviceIndex, bool enableValidation, bool requirePushDescriptors, bool allowSoftwareDevice)
    {
        if (!VulkanLoader.TryInitialize(out string loader, out VkResult init))
            throw new VulkanException(
                $"Vulkan loader unavailable (tried {string.Join(", ", VulkanLoader.CandidateLoaders())}): {init}");
        VkVersion loaderVersion = VulkanLoader.QueryLoaderVersion();
        VkVersion appApiVersion = VulkanLoader.ClampApplicationApiVersion(loaderVersion);
        bool portability = VulkanLoader.HasInstanceExtension(VulkanLoader.PortabilityEnumerationExtension);

        // Pick physical device first using probe-like enumeration so device selection is explicit.
        byte* appName = (byte*)Marshal.StringToCoTaskMemUTF8("AstraTTS.Vulkan");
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
                apiVersion = appApiVersion,
            };

            var layerName = Marshal.StringToCoTaskMemUTF8("VK_LAYER_KHRONOS_validation");
            byte* layerPtr = (byte*)layerName;
            byte** layerPtrs = null;
            uint layerCount = 0;
            try
            {
                if (enableValidation)
                {
                    // Check layer availability first.
                    uint avail = 0;
                    VkResult lr = VorticeVk.vkEnumerateInstanceLayerProperties(&avail, null);
                    bool found = false;
                    if (lr == VkResult.Success && avail > 0)
                    {
                        var layers = new VkLayerProperties[avail];
                        fixed (VkLayerProperties* lp = layers)
                            lr = VorticeVk.vkEnumerateInstanceLayerProperties(&avail, lp);
                        if (lr == VkResult.Success)
                        {
                            foreach (var layer in layers)
                            {
                                byte* ln = layer.layerName;
                                string name = Marshal.PtrToStringUTF8((IntPtr)ln) ?? "";
                                if (name == "VK_LAYER_KHRONOS_validation") { found = true; break; }
                            }
                        }
                    }
                    if (found)
                    {
                        layerPtrs = &layerPtr;
                        layerCount = 1;
                        ValidationEnabled = true;
                    }
                }

                byte* portabilityName = portability
                    ? (byte*)Marshal.StringToCoTaskMemUTF8(VulkanLoader.PortabilityEnumerationExtension)
                    : null;
                byte** portabilityPtrs = portability ? &portabilityName : null;
                try
                {
                    var create = new VkInstanceCreateInfo
                    {
                        sType = VkStructureType.InstanceCreateInfo,
                        pApplicationInfo = &app,
                        enabledLayerCount = layerCount,
                        ppEnabledLayerNames = layerPtrs,
                        flags = portability ? VkInstanceCreateFlags.EnumeratePortabilityKHR : VkInstanceCreateFlags.None,
                        enabledExtensionCount = portability ? 1u : 0u,
                        ppEnabledExtensionNames = portabilityPtrs,
                    };
                    VkInstance instance = default;
                    VkResult r = VorticeVk.vkCreateInstance(&create, null, &instance);
                    if (r != VkResult.Success)
                        throw new VulkanException($"vkCreateInstance failed: {r}");
                    Instance = instance;
                }
                finally
                {
                    if (portabilityName != null) Marshal.FreeCoTaskMem((IntPtr)portabilityName);
                }
            }
            finally
            {
                Marshal.FreeCoTaskMem(layerName);
            }
        }
        finally
        {
            Marshal.FreeCoTaskMem((IntPtr)appName);
            Marshal.FreeCoTaskMem((IntPtr)engineName);
        }

        try
        {
            InstanceApi = VorticeVk.GetApi(Instance);
        }
        catch
        {
            DestroyInstanceRaw(Instance);
            Instance = default;
            throw;
        }

        uint deviceCount = 0;
        Check(InstanceApi.vkEnumeratePhysicalDevices(out deviceCount), "vkEnumeratePhysicalDevices(count)");
        if (deviceCount == 0) throw new VulkanException("No Vulkan physical devices");
        var physical = new VkPhysicalDevice[deviceCount];
        Check(InstanceApi.vkEnumeratePhysicalDevices(physical.AsSpan()), "vkEnumeratePhysicalDevices");

        int chosen = SelectDevice(InstanceApi, physical, deviceIndex, appApiVersion, allowSoftwareDevice);
        PhysicalDevice = physical[chosen];
        DeviceInfo = VulkanDeviceQuery.Describe(InstanceApi, PhysicalDevice, chosen, appApiVersion);
        if (requirePushDescriptors)
            EnsurePushDescriptorsSupported(DeviceInfo);

        // Choose a compute queue family. Prefer Graphics|Compute (RCS): on Intel DG2/A770
        // the pure-compute CCS family (QueueFamily=1) has a driver stall between
        // consecutive cooperative-matrix dispatches (multi-ms per dispatch) and is also
        // slower for F32 graphs; RCS avoids it and supports all our compute work.
        uint queueFamily = uint.MaxValue;
        foreach (var qf in DeviceInfo.QueueFamilies)
        {
            if ((qf.Flags & VkQueueFlags.Compute) != 0 && (qf.Flags & VkQueueFlags.Graphics) != 0)
            {
                queueFamily = qf.Index;
                break;
            }
        }
        if (queueFamily == uint.MaxValue)
        {
            foreach (var qf in DeviceInfo.QueueFamilies)
            {
                if ((qf.Flags & VkQueueFlags.Compute) != 0)
                {
                    queueFamily = qf.Index;
                    break;
                }
            }
        }
        if (queueFamily == uint.MaxValue) throw new VulkanException("No compute queue family");
        ComputeQueueFamily = queueFamily;

        // Enable required device extensions.
        var enabledExts = new List<string>();
        if (DeviceInfo.Extensions.Contains("VK_KHR_cooperative_matrix"))
            enabledExts.Add("VK_KHR_cooperative_matrix");
        if (DeviceInfo.Extensions.Contains("VK_KHR_shader_bfloat16"))
            enabledExts.Add("VK_KHR_shader_bfloat16");
        if (DeviceInfo.Extensions.Contains(PushDescriptorExtension))
            enabledExts.Add(PushDescriptorExtension);
        if (DeviceInfo.Extensions.Contains("VK_KHR_portability_subset"))
            enabledExts.Add("VK_KHR_portability_subset");
        // These are core in 1.2/1.3, but enabling when exposed is harmless and documents intent.
        // Do not enable promoted extensions that the loader may reject on strict implementations.

        var extPtrs = new IntPtr[enabledExts.Count];
        for (int i = 0; i < enabledExts.Count; i++)
            extPtrs[i] = Marshal.StringToCoTaskMemUTF8(enabledExts[i]);
        try
        {
            float priority = 1.0f;
            var qci = new VkDeviceQueueCreateInfo
            {
                sType = VkStructureType.DeviceQueueCreateInfo,
                queueFamilyIndex = queueFamily,
                queueCount = 1,
                pQueuePriorities = &priority,
            };

            bool hasCoopExt = enabledExts.Contains("VK_KHR_cooperative_matrix");
            bool hasBf16Ext = enabledExts.Contains("VK_KHR_shader_bfloat16");
            VkVersion effectiveVersion = VulkanLoader.MinVersion(DeviceInfo.ApiVersion, appApiVersion);
            bool api12 = effectiveVersion >= new VkVersion(1, 2, 0);
            bool api13 = effectiveVersion >= new VkVersion(1, 3, 0);
            var (f11, f12) = BuildVulkan11And12Features(DeviceInfo, api12);
            VkPhysicalDeviceVulkan13Features f13 = new()
            {
                sType = VkStructureType.PhysicalDeviceVulkan13Features,
                synchronization2 = api13 && DeviceInfo.HasSynchronization2,
                subgroupSizeControl = api13 && DeviceInfo.HasSubgroupSizeControl,
            };
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = new()
            {
                sType = VkStructureType.PhysicalDeviceCooperativeMatrixFeaturesKHR,
                cooperativeMatrix = hasCoopExt && DeviceInfo.HasCooperativeMatrix,
                cooperativeMatrixRobustBufferAccess = false,
            };
            VkPhysicalDeviceShaderBfloat16FeaturesKHR fbf = new()
            {
                sType = VkStructureType.PhysicalDeviceShaderBfloat16FeaturesKHR,
                shaderBFloat16Type = hasBf16Ext && DeviceInfo.HasBfloat16Type,
                shaderBFloat16DotProduct = hasBf16Ext && DeviceInfo.HasBfloat16DotProduct,
                shaderBFloat16CooperativeMatrix = hasBf16Ext && DeviceInfo.HasBfloat16CoopMat,
            };
            // Chain only feature structs supported by the device's Vulkan version/extensions.
            // MoltenVK (macOS) exposes Vulkan 1.2 and no cooperative-matrix/bfloat16 extensions;
            // putting Vulkan13Features or unsupported extension structs in pNext is invalid there.
            void* next = null;
            if (hasBf16Ext) { fbf.pNext = next; next = &fbf; }
            if (hasCoopExt) { fcm.pNext = next; next = &fcm; }
            if (api13) { f13.pNext = next; next = &f13; }
            if (api12) { f12.pNext = next; next = &f12; f11.pNext = &f12; next = &f11; }

            var deviceCreate = new VkDeviceCreateInfo
            {
                sType = VkStructureType.DeviceCreateInfo,
                pNext = next,
                queueCreateInfoCount = 1,
                pQueueCreateInfos = &qci,
                enabledExtensionCount = (uint)enabledExts.Count,
            };
            var extNamePtrs = new byte*[enabledExts.Count];
            for (int i = 0; i < enabledExts.Count; i++)
                extNamePtrs[i] = (byte*)extPtrs[i];
            VkDevice device = default;
            VkResult dr;
            fixed (byte** epp = extNamePtrs)
            {
                deviceCreate.ppEnabledExtensionNames = epp;
                dr = InstanceApi.vkCreateDevice(PhysicalDevice, &deviceCreate, null, &device);
            }
            if (dr != VkResult.Success)
                throw new VulkanException($"vkCreateDevice failed: {dr} (extensions: {string.Join(",", enabledExts)})");
            Device = device;
        }
        finally
        {
            foreach (var p in extPtrs) Marshal.FreeCoTaskMem(p);
        }

        try
        {
            DeviceApi = VorticeVk.GetApi(Instance, Device);
        }
        catch
        {
            DestroyDeviceRaw(InstanceApi, Device);
            Device = default;
            throw;
        }
        SupportsPushDescriptors = enabledExts.Contains(PushDescriptorExtension);
        VkQueue queue = default;
        DeviceApi.vkGetDeviceQueue(queueFamily, 0, &queue);
        if (queue.IsNull) throw new VulkanException("vkGetDeviceQueue returned null queue");
        ComputeQueue = queue;

        var cpci = new VkCommandPoolCreateInfo
        {
            sType = VkStructureType.CommandPoolCreateInfo,
            queueFamilyIndex = queueFamily,
            flags = VkCommandPoolCreateFlags.ResetCommandBuffer,
        };
        VkCommandPool pool = default;
        Check(DeviceApi.vkCreateCommandPool(&cpci, null, &pool), "vkCreateCommandPool");
        CommandPool = pool;

        var cbai = new VkCommandBufferAllocateInfo
        {
            sType = VkStructureType.CommandBufferAllocateInfo,
            commandPool = CommandPool,
            level = VkCommandBufferLevel.Primary,
            commandBufferCount = 1,
        };
        VkCommandBuffer cmd = default;
        Check(DeviceApi.vkAllocateCommandBuffers(&cbai, &cmd), "vkAllocateCommandBuffers");
        CommandBuffer = cmd;

        var fci = new VkFenceCreateInfo { sType = VkStructureType.FenceCreateInfo };
        VkFence fence = default;
        Check(DeviceApi.vkCreateFence(&fci, null, &fence), "vkCreateFence");
        Fence = fence;
    }

    internal static (VkPhysicalDeviceVulkan11Features Vulkan11, VkPhysicalDeviceVulkan12Features Vulkan12)
        BuildVulkan11And12Features(VulkanDeviceInfo deviceInfo, bool api12)
    {
        var f11 = new VkPhysicalDeviceVulkan11Features
        {
            sType = VkStructureType.PhysicalDeviceVulkan11Features,
            storageBuffer16BitAccess = api12 && deviceInfo.HasStorageBuffer16Bit,
            uniformAndStorageBuffer16BitAccess = api12 && deviceInfo.HasUniformAndStorageBuffer16Bit,
        };
        var f12 = new VkPhysicalDeviceVulkan12Features
        {
            sType = VkStructureType.PhysicalDeviceVulkan12Features,
            storageBuffer8BitAccess = api12 && deviceInfo.HasStorageBuffer8Bit,
            uniformAndStorageBuffer8BitAccess = api12 && deviceInfo.HasUniformAndStorageBuffer8Bit,
            shaderFloat16 = api12 && deviceInfo.HasShaderFloat16,
            shaderInt8 = api12 && deviceInfo.HasShaderInt8,
            vulkanMemoryModel = api12 && deviceInfo.HasVulkanMemoryModel,
        };
        return (f11, f12);
    }

    private static int SelectDevice(VkInstanceApi api, VkPhysicalDevice[] devices, int requested, VkVersion instanceApiVersion, bool allowSoftwareDevice)
    {
        if (requested >= 0)
        {
            if (requested >= devices.Length) throw new VulkanException($"VulkanDeviceIndex {requested} out of range (count={devices.Length})");
            return requested;
        }
        var infos = new VulkanDeviceInfo[devices.Length];
        for (int i = 0; i < devices.Length; i++)
            infos[i] = VulkanDeviceQuery.Describe(api, devices[i], i, instanceApiVersion);
        return SelectDeviceIndex(infos, requested, allowSoftwareDevice);
    }

    internal static int SelectDeviceIndex(IReadOnlyList<VulkanDeviceInfo> devices, int requested, bool allowSoftwareDevice = false)
    {
        if (devices.Count == 0) throw new VulkanException("No Vulkan physical devices");
        if (requested >= 0)
        {
            if (requested >= devices.Count) throw new VulkanException($"VulkanDeviceIndex {requested} out of range (count={devices.Count})");
            return requested;
        }
        int best = -1;
        bool bestHasPushDescriptors = false;
        int bestScore = int.MinValue;
        List<string>? skippedSoftware = null;
        for (int i = 0; i < devices.Count; i++)
        {
            var info = devices[i];
            if (!info.QueueFamilies.Any(q => (q.Flags & VkQueueFlags.Compute) != 0)) continue;
            if (info.DeviceType == VkPhysicalDeviceType.Cpu && !allowSoftwareDevice)
            {
                skippedSoftware ??= new List<string>();
                string label = string.IsNullOrWhiteSpace(info.Name) ? $"device[{i}]" : $"{info.Name} (index {i})";
                skippedSoftware.Add(label);
                continue;
            }
            bool hasPushDescriptors = info.Extensions.Contains(PushDescriptorExtension);
            int score = info.DeviceType switch
            {
                VkPhysicalDeviceType.DiscreteGpu => 1000,
                VkPhysicalDeviceType.IntegratedGpu => 200,
                VkPhysicalDeviceType.VirtualGpu => 100,
                VkPhysicalDeviceType.Cpu => -1000,
                _ => 0,
            };
            score += (int)Math.Min(24, info.MemoryHeaps.Where(h => (h.Flags & VkMemoryHeapFlags.DeviceLocal) != 0).Sum(h => (long)h.Size) / (1024L * 1024 * 1024)) * 10;
            if (info.HasCooperativeMatrix) score += 50;
            if (info.HasBfloat16CoopMat) score += 100;
            if (best < 0
                || (hasPushDescriptors && !bestHasPushDescriptors)
                || (hasPushDescriptors == bestHasPushDescriptors && score > bestScore))
            {
                best = i;
                bestHasPushDescriptors = hasPushDescriptors;
                bestScore = score;
            }
        }
        if (best < 0)
        {
            if (skippedSoftware != null && skippedSoftware.Count > 0)
            {
                throw new VulkanException(
                    $"No suitable hardware Vulkan compute device found (skipped software CPU device(s): {string.Join(", ", skippedSoftware)}; set VulkanAllowSoftwareDevice=true, ASTRATTS_VK_ALLOW_SOFTWARE=1, or an explicit VulkanDeviceIndex to opt in).");
            }
            throw new VulkanException("No suitable Vulkan compute device");
        }
        return best;
    }

    public VkPhysicalDeviceMemoryProperties GetMemoryProperties()
    {
        VkPhysicalDeviceMemoryProperties mem = default;
        InstanceApi.vkGetPhysicalDeviceMemoryProperties(PhysicalDevice, out mem);
        return mem;
    }

    public uint FindMemoryType(uint typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = VkMemoryPropertyFlags.None)
    {
        var mem = GetMemoryProperties();
        return FindMemoryType(in mem, typeBits, required, preferred);
    }

    internal static uint FindMemoryType(in VkPhysicalDeviceMemoryProperties mem, uint typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = VkMemoryPropertyFlags.None)
    {
        uint fallback = uint.MaxValue;
        for (int i = 0; i < mem.memoryTypeCount; i++)
        {
            if ((typeBits & (1u << i)) == 0) continue;
            var flags = mem.memoryTypes[i].propertyFlags;
            if ((flags & required) != required) continue;
            if (preferred == VkMemoryPropertyFlags.None || (flags & preferred) == preferred)
                return (uint)i;
            if (fallback == uint.MaxValue) fallback = (uint)i;
        }
        if (fallback == uint.MaxValue)
            throw new VulkanException($"No memory type for required={required} preferred={preferred} bits=0x{typeBits:x}");
        return fallback;
    }

    public VulkanBuffer CreateBuffer(ulong size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkMemoryPropertyFlags preferred = VkMemoryPropertyFlags.None)
    {
        var bci = new VkBufferCreateInfo
        {
            sType = VkStructureType.BufferCreateInfo,
            size = size,
            usage = usage | VkBufferUsageFlags.TransferSrc | VkBufferUsageFlags.TransferDst,
            sharingMode = VkSharingMode.Exclusive,
        };
        VkBuffer buffer = default;
        Check(DeviceApi.vkCreateBuffer(&bci, null, &buffer), "vkCreateBuffer");
        VkDeviceMemory memory = default;
        try
        {
            VkMemoryRequirements req;
            DeviceApi.vkGetBufferMemoryRequirements(buffer, &req);
            uint memType = FindMemoryType(req.memoryTypeBits, properties, preferred);
            var mai = new VkMemoryAllocateInfo
            {
                sType = VkStructureType.MemoryAllocateInfo,
                allocationSize = req.size,
                memoryTypeIndex = memType,
            };
            Check(DeviceApi.vkAllocateMemory(&mai, null, &memory), "vkAllocateMemory");
            Check(DeviceApi.vkBindBufferMemory(buffer, memory, 0), "vkBindBufferMemory");
            return new VulkanBuffer(this, buffer, memory, size, req.size, properties);
        }
        catch
        {
            DeviceApi.vkDestroyBuffer(buffer);
            if (memory.IsNotNull) DeviceApi.vkFreeMemory(memory);
            throw;
        }
    }

    public void ResetCommandBuffer()
    {
        Check(DeviceApi.vkResetCommandBuffer(CommandBuffer, default), "vkResetCommandBuffer");
    }

    public void BeginCommandBuffer()
    {
        Check(DeviceApi.vkBeginCommandBuffer(CommandBuffer, VkCommandBufferUsageFlags.OneTimeSubmit), "vkBeginCommandBuffer");
    }

    public void EndCommandBuffer()
    {
        Check(DeviceApi.vkEndCommandBuffer(CommandBuffer), "vkEndCommandBuffer");
    }

    public void Execute(Action<VkCommandBuffer> record)
    {
        ResetCommandBuffer();
        BeginCommandBuffer();
        record(CommandBuffer);
        EndCommandBuffer();
        SubmitAndWait();
    }

    /// <summary>Global memory barrier between compute dispatches.</summary>
    public unsafe void MemoryBarrier(VkPipelineStageFlags srcStage, VkAccessFlags srcAccess, VkPipelineStageFlags dstStage, VkAccessFlags dstAccess)
    {
        var barrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = srcAccess,
            dstAccessMask = dstAccess,
        };
        DeviceApi.vkCmdPipelineBarrier(CommandBuffer, srcStage, dstStage, 0, 1, &barrier, 0, null, 0, null);
    }

    public void ComputeBarrier()
    {
        MemoryBarrier(VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
            VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite);
    }

    private long _submitCount;
    internal long SubmitCount => Volatile.Read(ref _submitCount);

    public void SubmitAndWait(ulong timeoutNs = 30_000_000_000UL)
    {
        Check(DeviceApi.vkResetFences(Fence), "vkResetFences");
        var submit = new VkSubmitInfo
        {
            sType = VkStructureType.SubmitInfo,
            commandBufferCount = 1,
        };
        var cmd = CommandBuffer;
        submit.pCommandBuffers = &cmd;
        Check(DeviceApi.vkQueueSubmit(ComputeQueue, 1, &submit, Fence), "vkQueueSubmit");
        Interlocked.Increment(ref _submitCount);
        Check(DeviceApi.vkWaitForFences(Fence, VkBool32.True, timeoutNs), "vkWaitForFences");
    }

    public void SubmitAndWait(ulong timeoutNs, out double gpuMs, VkQueryPool queryPool)
    {
        Check(DeviceApi.vkResetFences(Fence), "vkResetFences");
        var submit = new VkSubmitInfo
        {
            sType = VkStructureType.SubmitInfo,
            commandBufferCount = 1,
        };
        var cmd = CommandBuffer;
        submit.pCommandBuffers = &cmd;
        Check(DeviceApi.vkQueueSubmit(ComputeQueue, 1, &submit, Fence), "vkQueueSubmit");
        Interlocked.Increment(ref _submitCount);
        Check(DeviceApi.vkWaitForFences(Fence, VkBool32.True, timeoutNs), "vkWaitForFences");
        ulong* data = stackalloc ulong[2];
        Check(DeviceApi.vkGetQueryPoolResults(queryPool, 0, 2, (nuint)16, data, 8, VkQueryResultFlags.Bit64), "vkGetQueryPoolResults");
        gpuMs = (data[1] - data[0]) * 1e-6;
    }

    public void Check(VkResult result, string what)
    {
        if (result != VkResult.Success)
            throw new VulkanException($"{what} failed: {result}");
    }

    private static void DestroyInstanceRaw(VkInstance instance)
    {
        if (instance.IsNull) return;
        try
        {
            var fn = VorticeVk.vkGetInstanceProcAddr(instance, "vkDestroyInstance"u8);
            if (fn.Value != null)
                ((delegate* unmanaged<VkInstance, VkAllocationCallbacks*, void>)fn.Value)(instance, null);
        }
        catch { }
    }

    private static void DestroyDeviceRaw(VkInstanceApi instanceApi, VkDevice device)
    {
        if (device.IsNull) return;
        try
        {
            var fn = instanceApi.vkGetDeviceProcAddr(device, "vkDestroyDevice");
            if (fn.Value != null)
                ((delegate* unmanaged<VkDevice, VkAllocationCallbacks*, void>)fn.Value)(device, null);
        }
        catch { }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            if (Device.IsNotNull)
            {
                DeviceApi?.vkDeviceWaitIdle();
                if (Fence.IsNotNull) DeviceApi?.vkDestroyFence(Fence);
                if (CommandPool.IsNotNull) DeviceApi?.vkDestroyCommandPool(CommandPool);
                DeviceApi?.vkDestroyDevice();
            }
        }
        catch { }
        try
        {
            if (Instance.IsNotNull) InstanceApi?.vkDestroyInstance();
        }
        catch { }
    }
}


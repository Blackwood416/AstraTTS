using System.Runtime.InteropServices;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>Queries physical-device capabilities using an existing instance (no temporary instance).</summary>
public static unsafe class VulkanDeviceQuery
{
    public static VulkanDeviceInfo Describe(VkInstanceApi api, VkPhysicalDevice dev, int index, VkVersion instanceApiVersion = default)
    {
        var info = new VulkanDeviceInfo { DeviceIndex = index };
        VkPhysicalDeviceProperties props = default;
        api.vkGetPhysicalDeviceProperties(dev, out props);
        info.ApiVersion = props.apiVersion;
        info.VendorId = props.vendorID;
        info.DeviceId = props.deviceID;
        info.DriverVersion = props.driverVersion;
        info.DeviceType = props.deviceType;
        info.MaxComputeSharedMemorySize = props.limits.maxComputeSharedMemorySize;
        info.MaxComputeWorkGroupInvocations = props.limits.maxComputeWorkGroupInvocations;
        info.TimestampPeriod = props.limits.timestampPeriod;
        byte* name = props.deviceName;
        info.Name = Marshal.PtrToStringUTF8((IntPtr)name) ?? "";

        uint extCount = 0;
        api.vkEnumerateDeviceExtensionProperties(dev, out extCount);
        if (extCount > 0)
        {
            var exts = new VkExtensionProperties[extCount];
            api.vkEnumerateDeviceExtensionProperties(dev, exts.AsSpan());
            foreach (var ext in exts)
            {
                byte* ep = ext.extensionName;
                string en = Marshal.PtrToStringUTF8((IntPtr)ep) ?? "";
                info.Extensions.Add(en);
            }
        }

        uint qCount = 0;
        api.vkGetPhysicalDeviceQueueFamilyProperties(dev, out qCount);
        if (qCount > 0)
        {
            var qf = new VkQueueFamilyProperties[qCount];
            api.vkGetPhysicalDeviceQueueFamilyProperties(dev, qf.AsSpan());
            for (int i = 0; i < qf.Length; i++)
            {
                info.QueueFamilies.Add(new VulkanQueueFamilyInfo
                {
                    Index = (uint)i,
                    Flags = qf[i].queueFlags,
                    QueueCount = qf[i].queueCount,
                    TimestampValidBits = qf[i].timestampValidBits,
                });
            }
        }

        VkPhysicalDeviceMemoryProperties mem = default;
        api.vkGetPhysicalDeviceMemoryProperties(dev, out mem);
        for (int i = 0; i < mem.memoryTypeCount; i++)
        {
            VkMemoryType mt = mem.memoryTypes[i];
            info.MemoryTypes.Add(new VulkanMemoryTypeInfo
            {
                Index = (uint)i,
                Flags = mt.propertyFlags,
                HeapIndex = mt.heapIndex,
            });
        }
        for (int i = 0; i < mem.memoryHeapCount; i++)
        {
            VkMemoryHeap mh = mem.memoryHeaps[i];
            info.MemoryHeaps.Add(new VulkanMemoryHeapInfo
            {
                Index = (uint)i,
                Size = mh.size,
                Flags = mh.flags,
            });
        }

        VkVersion effectiveVersion = instanceApiVersion == default
            ? info.ApiVersion
            : VulkanLoader.MinVersion(info.ApiVersion, instanceApiVersion);

        // Vulkan 1.0 devices or loaders do not expose vkGetPhysicalDeviceFeatures2/Properties2; keep defaults.
        if (effectiveVersion >= new VkVersion(1, 1, 0))
        {
            bool api12 = effectiveVersion >= new VkVersion(1, 2, 0);
            bool api13 = effectiveVersion >= new VkVersion(1, 3, 0);
            bool hasCoopExt = info.Extensions.Contains("VK_KHR_cooperative_matrix");
            bool hasBf16Ext = info.Extensions.Contains("VK_KHR_shader_bfloat16");

            VkPhysicalDeviceVulkan11Features f11 = new() { sType = VkStructureType.PhysicalDeviceVulkan11Features };
            VkPhysicalDeviceVulkan12Features f12 = new() { sType = VkStructureType.PhysicalDeviceVulkan12Features };
            VkPhysicalDeviceVulkan13Features f13 = new() { sType = VkStructureType.PhysicalDeviceVulkan13Features };
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = new() { sType = VkStructureType.PhysicalDeviceCooperativeMatrixFeaturesKHR };
            VkPhysicalDeviceShaderBfloat16FeaturesKHR fbf = new() { sType = VkStructureType.PhysicalDeviceShaderBfloat16FeaturesKHR };

            // Only chain feature structs supported by the device's Vulkan version/extensions.
            // MoltenVK (macOS) is Vulkan 1.2 without coop-matrix/bfloat16; Vulkan13Features in
            // pNext on a 1.2 driver is invalid.
            void* next = null;
            if (hasBf16Ext) { fbf.pNext = next; next = &fbf; }
            if (hasCoopExt) { fcm.pNext = next; next = &fcm; }
            if (api13) { f13.pNext = next; next = &f13; }
            if (api12) { f12.pNext = next; next = &f12; f11.pNext = &f12; next = &f11; }

            var f2 = new VkPhysicalDeviceFeatures2
            {
                sType = VkStructureType.PhysicalDeviceFeatures2,
                pNext = next,
            };
            api.vkGetPhysicalDeviceFeatures2(dev, &f2);
            info.HasStorageBuffer16Bit = api12 && f11.storageBuffer16BitAccess;
            info.HasUniformAndStorageBuffer16Bit = api12 && f11.uniformAndStorageBuffer16BitAccess;
            info.HasStorageBuffer8Bit = api12 && f12.storageBuffer8BitAccess;
            info.HasUniformAndStorageBuffer8Bit = api12 && f12.uniformAndStorageBuffer8BitAccess;
            info.HasShaderFloat16 = api12 && f12.shaderFloat16;
            info.HasShaderInt8 = api12 && f12.shaderInt8;
            info.HasCooperativeMatrix = hasCoopExt && fcm.cooperativeMatrix;
            info.HasBfloat16Type = hasBf16Ext && fbf.shaderBFloat16Type;
            info.HasBfloat16DotProduct = hasBf16Ext && fbf.shaderBFloat16DotProduct;
            info.HasBfloat16CoopMat = hasBf16Ext && fbf.shaderBFloat16CooperativeMatrix;
            info.HasVulkanMemoryModel = api12 && f12.vulkanMemoryModel;
            info.HasSynchronization2 = api13 && f13.synchronization2;
            info.HasSubgroupSizeControl = api13 && f13.subgroupSizeControl;

            VkPhysicalDeviceSubgroupSizeControlProperties sub = new() { sType = VkStructureType.PhysicalDeviceSubgroupSizeControlProperties };
            VkPhysicalDeviceSubgroupProperties subgroup = new() { sType = VkStructureType.PhysicalDeviceSubgroupProperties };
            void* propNext = &subgroup;
            if (api13)
            {
                sub.pNext = &subgroup;
                propNext = &sub;
            }
            var p2 = new VkPhysicalDeviceProperties2
            {
                sType = VkStructureType.PhysicalDeviceProperties2,
                pNext = propNext,
            };
            api.vkGetPhysicalDeviceProperties2(dev, &p2);
            info.MinSubgroupSize = api13 ? sub.minSubgroupSize : 0;
            info.MaxSubgroupSize = api13 ? sub.maxSubgroupSize : 0;
            info.SubgroupSize = subgroup.subgroupSize;
            info.HasSubgroupClustered = (subgroup.supportedOperations & VkSubgroupFeatureFlags.Clustered) != 0;

            if (hasCoopExt)
            {
                uint cmCount = 0;
                VkResult cr = api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(dev, &cmCount, null);
                if (cr == VkResult.Success && cmCount > 0)
                {
                    var cm = new VkCooperativeMatrixPropertiesKHR[cmCount];
                    for (int i = 0; i < cm.Length; i++)
                        cm[i].sType = VkStructureType.CooperativeMatrixPropertiesKHR;
                    fixed (VkCooperativeMatrixPropertiesKHR* cp = cm)
                    {
                        cr = api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(dev, &cmCount, cp);
                    }
                    if (cr == VkResult.Success)
                    {
                        for (int i = 0; i < cmCount; i++)
                        {
                            info.CooperativeMatrix.Add(new VulkanCoopMatInfo
                            {
                                M = cm[i].MSize,
                                N = cm[i].NSize,
                                K = cm[i].KSize,
                                AType = cm[i].AType,
                                BType = cm[i].BType,
                                CType = cm[i].CType,
                                ResultType = cm[i].ResultType,
                                Scope = cm[i].scope,
                                SaturatingAccumulation = cm[i].saturatingAccumulation,
                            });
                        }
                    }
                }
            }
        }
        return info;
    }
}

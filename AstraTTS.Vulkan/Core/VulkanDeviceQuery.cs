using System.Runtime.InteropServices;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>Queries physical-device capabilities using an existing instance (no temporary instance).</summary>
public static unsafe class VulkanDeviceQuery
{
    public static VulkanDeviceInfo Describe(VkInstanceApi api, VkPhysicalDevice dev, int index)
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

        VkPhysicalDeviceVulkan11Features f11 = new() { sType = VkStructureType.PhysicalDeviceVulkan11Features };
        VkPhysicalDeviceVulkan12Features f12 = new() { sType = VkStructureType.PhysicalDeviceVulkan12Features };
        VkPhysicalDeviceVulkan13Features f13 = new() { sType = VkStructureType.PhysicalDeviceVulkan13Features };
        VkPhysicalDeviceShaderFloat16Int8Features ffi = new() { sType = VkStructureType.PhysicalDeviceShaderFloat16Int8Features };
        VkPhysicalDevice16BitStorageFeatures f16 = new() { sType = VkStructureType.PhysicalDevice16BitStorageFeatures };
        VkPhysicalDevice8BitStorageFeatures f8 = new() { sType = VkStructureType.PhysicalDevice8BitStorageFeatures };
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = new() { sType = VkStructureType.PhysicalDeviceCooperativeMatrixFeaturesKHR };
        VkPhysicalDeviceShaderBfloat16FeaturesKHR fbf = new() { sType = VkStructureType.PhysicalDeviceShaderBfloat16FeaturesKHR };
        VkPhysicalDeviceSubgroupSizeControlFeatures fsc = new() { sType = VkStructureType.PhysicalDeviceSubgroupSizeControlFeatures };
        f11.pNext = &f12;
        f12.pNext = &f13;
        f13.pNext = &ffi;
        ffi.pNext = &f16;
        f16.pNext = &f8;
        f8.pNext = &fcm;
        fcm.pNext = &fbf;
        fbf.pNext = &fsc;
        var f2 = new VkPhysicalDeviceFeatures2
        {
            sType = VkStructureType.PhysicalDeviceFeatures2,
            pNext = &f11,
        };
        api.vkGetPhysicalDeviceFeatures2(dev, &f2);
        info.HasStorageBuffer16Bit = f16.storageBuffer16BitAccess;
        info.HasStorageBuffer8Bit = f8.storageBuffer8BitAccess;
        info.HasShaderFloat16 = f12.shaderFloat16 || ffi.shaderFloat16;
        info.HasShaderInt8 = f12.shaderInt8 || ffi.shaderInt8;
        info.HasCooperativeMatrix = fcm.cooperativeMatrix;
        info.HasBfloat16Type = fbf.shaderBFloat16Type;
        info.HasBfloat16DotProduct = fbf.shaderBFloat16DotProduct;
        info.HasBfloat16CoopMat = fbf.shaderBFloat16CooperativeMatrix;
        info.HasVulkanMemoryModel = f12.vulkanMemoryModel;
        info.HasSynchronization2 = f13.synchronization2;
        info.HasSubgroupSizeControl = f13.subgroupSizeControl || fsc.subgroupSizeControl;

        VkPhysicalDeviceSubgroupSizeControlProperties sub = new() { sType = VkStructureType.PhysicalDeviceSubgroupSizeControlProperties };
        VkPhysicalDeviceSubgroupProperties subgroup = new() { sType = VkStructureType.PhysicalDeviceSubgroupProperties };
        sub.pNext = &subgroup;
        var p2 = new VkPhysicalDeviceProperties2
        {
            sType = VkStructureType.PhysicalDeviceProperties2,
            pNext = &sub,
        };
        api.vkGetPhysicalDeviceProperties2(dev, &p2);
        info.MinSubgroupSize = sub.minSubgroupSize;
        info.MaxSubgroupSize = sub.maxSubgroupSize;
        info.SubgroupSize = subgroup.subgroupSize;
        info.HasSubgroupClustered = (subgroup.supportedOperations & VkSubgroupFeatureFlags.Clustered) != 0;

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
        return info;
    }
}

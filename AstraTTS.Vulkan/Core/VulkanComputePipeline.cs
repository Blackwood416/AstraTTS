using System.Runtime.InteropServices;
using Vortice.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// A single compute pipeline with N storage-buffer bindings and one push-constant block.
/// Descriptor sets are updated once per buffer binding change (not per dispatch).
/// </summary>
public sealed unsafe class VulkanComputePipeline : IDisposable
{
    public VulkanContext Context { get; }
    public VkShaderModule ShaderModule { get; private set; }
    public VkDescriptorSetLayout SetLayout { get; private set; }
    public VkPipelineLayout PipelineLayout { get; private set; }
    public VkDescriptorPool DescriptorPool { get; private set; }
    public VkDescriptorSet DescriptorSet { get; private set; }
    public VkPipeline Pipeline { get; private set; }
    public uint PushConstantSize { get; }
    public int BindingCount { get; }

    private bool _disposed;

    public VulkanComputePipeline(VulkanContext context, string shaderName, uint pushConstantSize, int bindingCount = 3)
    {
        Context = context;
        PushConstantSize = pushConstantSize;
        BindingCount = bindingCount;
        byte[] spv = VulkanShaderLibrary.Load(shaderName);
        if (spv.Length == 0 || (spv.Length & 3) != 0)
            throw new VulkanException($"Shader {shaderName} has invalid SPIR-V size {spv.Length}");

        var api = context.DeviceApi;
        VkShaderModule module = default;
        fixed (byte* code = spv)
        {
            var smci = new VkShaderModuleCreateInfo
            {
                sType = VkStructureType.ShaderModuleCreateInfo,
                codeSize = (nuint)spv.Length,
                pCode = (uint*)code,
            };
            context.Check(api.vkCreateShaderModule(&smci, null, &module), $"vkCreateShaderModule({shaderName})");
        }
        ShaderModule = module;

        var bindings = new VkDescriptorSetLayoutBinding[bindingCount];
        for (int i = 0; i < bindingCount; i++)
        {
            bindings[i] = new VkDescriptorSetLayoutBinding
            {
                binding = (uint)i,
                descriptorType = VkDescriptorType.StorageBuffer,
                descriptorCount = 1,
                stageFlags = VkShaderStageFlags.Compute,
            };
        }
        VkDescriptorSetLayout dsl = default;
        fixed (VkDescriptorSetLayoutBinding* bp = bindings)
        {
            var dslci = new VkDescriptorSetLayoutCreateInfo
            {
                sType = VkStructureType.DescriptorSetLayoutCreateInfo,
                bindingCount = (uint)bindingCount,
                pBindings = bp,
            };
            context.Check(api.vkCreateDescriptorSetLayout(&dslci, null, &dsl), "vkCreateDescriptorSetLayout");
        }
        SetLayout = dsl;

        var range = new VkPushConstantRange
        {
            stageFlags = VkShaderStageFlags.Compute,
            offset = 0,
            size = pushConstantSize,
        };
        VkPipelineLayout pl = default;
        {
            var plci = new VkPipelineLayoutCreateInfo
            {
                sType = VkStructureType.PipelineLayoutCreateInfo,
                setLayoutCount = 1,
                pSetLayouts = &dsl,
                pushConstantRangeCount = pushConstantSize > 0 ? 1u : 0u,
                pPushConstantRanges = pushConstantSize > 0 ? &range : null,
            };
            context.Check(api.vkCreatePipelineLayout(&plci, null, &pl), "vkCreatePipelineLayout");
        }
        PipelineLayout = pl;

        var poolSize = new VkDescriptorPoolSize
        {
            type = VkDescriptorType.StorageBuffer,
            descriptorCount = (uint)bindingCount,
        };
        VkDescriptorPool pool = default;
        {
            var dpci = new VkDescriptorPoolCreateInfo
            {
                sType = VkStructureType.DescriptorPoolCreateInfo,
                maxSets = 1,
                poolSizeCount = 1,
                pPoolSizes = &poolSize,
            };
            context.Check(api.vkCreateDescriptorPool(&dpci, null, &pool), "vkCreateDescriptorPool");
        }
        DescriptorPool = pool;

        VkDescriptorSet set = default;
        {
            var dsai = new VkDescriptorSetAllocateInfo
            {
                sType = VkStructureType.DescriptorSetAllocateInfo,
                descriptorPool = pool,
                descriptorSetCount = 1,
                pSetLayouts = &dsl,
            };
            context.Check(api.vkAllocateDescriptorSets(&dsai, &set), "vkAllocateDescriptorSets");
        }
        DescriptorSet = set;

        byte* entry = (byte*)Marshal.StringToCoTaskMemUTF8("main");
        VkPipeline pipeline = default;
        try
        {
            var stage = new VkPipelineShaderStageCreateInfo
            {
                sType = VkStructureType.PipelineShaderStageCreateInfo,
                stage = VkShaderStageFlags.Compute,
                module = module,
                pName = entry,
            };
            var ci = new VkComputePipelineCreateInfo
            {
                sType = VkStructureType.ComputePipelineCreateInfo,
                stage = stage,
                layout = pl,
            };
            context.Check(api.vkCreateComputePipelines(default, 1, &ci, null, &pipeline), $"vkCreateComputePipelines({shaderName})");
        }
        finally
        {
            Marshal.FreeCoTaskMem((IntPtr)entry);
        }
        Pipeline = pipeline;
    }

    public void SetBuffers(params VulkanBuffer[] buffers)
    {
        if (buffers.Length != BindingCount)
            throw new ArgumentException($"Expected {BindingCount} buffers, got {buffers.Length}");
        var api = Context.DeviceApi;
        var infos = new VkDescriptorBufferInfo[BindingCount];
        var writes = new VkWriteDescriptorSet[BindingCount];
        for (int i = 0; i < BindingCount; i++)
        {
            infos[i] = new VkDescriptorBufferInfo
            {
                buffer = buffers[i].Buffer,
                offset = 0,
                range = VkConstants.WholeSize,
            };
        }
        fixed (VkDescriptorBufferInfo* ip = infos)
        fixed (VkWriteDescriptorSet* wp = writes)
        {
            for (int i = 0; i < BindingCount; i++)
            {
                writes[i] = new VkWriteDescriptorSet
                {
                    sType = VkStructureType.WriteDescriptorSet,
                    dstSet = DescriptorSet,
                    dstBinding = (uint)i,
                    descriptorCount = 1,
                    descriptorType = VkDescriptorType.StorageBuffer,
                    pBufferInfo = &ip[i],
                };
            }
            api.vkUpdateDescriptorSets((uint)BindingCount, wp, 0, null);
        }
    }

    public void Record(VkCommandBuffer cmd, uint gx, uint gy, uint gz, ReadOnlySpan<byte> pushConstants)
    {
        if (pushConstants.Length != PushConstantSize)
            throw new ArgumentException($"Expected {PushConstantSize} push constant bytes, got {pushConstants.Length}");
        var api = Context.DeviceApi;
        api.vkCmdBindPipeline(cmd, VkPipelineBindPoint.Compute, Pipeline);
        var set = DescriptorSet;
        api.vkCmdBindDescriptorSets(cmd, VkPipelineBindPoint.Compute, PipelineLayout, 0, 1, &set, 0, null);
        if (PushConstantSize > 0)
        {
            fixed (byte* pp = pushConstants)
                api.vkCmdPushConstants(cmd, PipelineLayout, VkShaderStageFlags.Compute, 0, PushConstantSize, pp);
        }
        api.vkCmdDispatch(cmd, gx, gy, gz);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            var api = Context.DeviceApi;
            if (Pipeline.IsNotNull) api.vkDestroyPipeline(Pipeline);
            if (DescriptorPool.IsNotNull) api.vkDestroyDescriptorPool(DescriptorPool);
            if (PipelineLayout.IsNotNull) api.vkDestroyPipelineLayout(PipelineLayout);
            if (SetLayout.IsNotNull) api.vkDestroyDescriptorSetLayout(SetLayout);
            if (ShaderModule.IsNotNull) api.vkDestroyShaderModule(ShaderModule);
        }
        catch { }
    }
}

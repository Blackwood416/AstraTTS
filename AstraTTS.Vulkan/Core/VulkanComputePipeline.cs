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
    public bool UsesPushDescriptors { get; }
    private VulkanBufferSlice[]? _lastSlices;

    private bool _disposed;

    internal static VulkanComputePipeline CreateForTest(VulkanContext context, uint pushConstantSize, int bindingCount)
        => new VulkanComputePipeline(context, pushConstantSize, bindingCount);

    private VulkanComputePipeline(VulkanContext context, uint pushConstantSize, int bindingCount)
    {
        Context = context;
        PushConstantSize = pushConstantSize;
        BindingCount = bindingCount;
        UsesPushDescriptors = context.SupportsPushDescriptors;
    }

    public VulkanComputePipeline(VulkanContext context, string shaderName, uint pushConstantSize, int bindingCount = 3, VulkanPipelineCache? pipelineCache = null)
    {
        Context = context;
        PushConstantSize = pushConstantSize;
        BindingCount = bindingCount;
        UsesPushDescriptors = context.SupportsPushDescriptors;
        byte[] spv = VulkanShaderLibrary.Load(shaderName);
        if (spv.Length == 0 || (spv.Length & 3) != 0)
            throw new VulkanException($"Shader {shaderName} has invalid SPIR-V size {spv.Length}");

        var api = context.DeviceApi;
        try
        {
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
                    flags = UsesPushDescriptors ? VkDescriptorSetLayoutCreateFlags.PushDescriptor : VkDescriptorSetLayoutCreateFlags.None,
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
            VkDescriptorSet set = default;
            if (!UsesPushDescriptors)
            {
                var dpci = new VkDescriptorPoolCreateInfo
                {
                    sType = VkStructureType.DescriptorPoolCreateInfo,
                    maxSets = 1,
                    poolSizeCount = 1,
                    pPoolSizes = &poolSize,
                };
                context.Check(api.vkCreateDescriptorPool(&dpci, null, &pool), "vkCreateDescriptorPool");
                DescriptorPool = pool;

                var dsai = new VkDescriptorSetAllocateInfo
                {
                    sType = VkStructureType.DescriptorSetAllocateInfo,
                    descriptorPool = pool,
                    descriptorSetCount = 1,
                    pSetLayouts = &dsl,
                };
                context.Check(api.vkAllocateDescriptorSets(&dsai, &set), "vkAllocateDescriptorSets");
                DescriptorSet = set;
            }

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
                context.Check(api.vkCreateComputePipelines(pipelineCache?.Handle ?? default, 1, &ci, null, &pipeline), $"vkCreateComputePipelines({shaderName})");
            }
            finally
            {
                Marshal.FreeCoTaskMem((IntPtr)entry);
            }
            Pipeline = pipeline;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private const int MaxStackBindings = 16;

    public void SetBuffers(params VulkanBuffer[] buffers)
    {
        var slices = new VulkanBufferSlice[buffers.Length];
        for (int i = 0; i < buffers.Length; i++) slices[i] = VulkanBufferSlice.Whole(buffers[i]);
        SetBufferSlices(slices.AsSpan());
    }

    public void SetBufferSlices(params VulkanBufferSlice[] slices)
        => SetBufferSlices(slices.AsSpan());

    public void SetBufferSlices(ReadOnlySpan<VulkanBufferSlice> slices)
    {
        if (slices.Length != BindingCount)
            throw new ArgumentException($"Expected {BindingCount} buffers, got {slices.Length}");
        for (int i = 0; i < slices.Length; i++)
            if (slices[i].Buffer == null) throw new ArgumentException($"Buffer slice {i} has no buffer");
        if (_lastSlices == null || _lastSlices.Length != BindingCount)
            _lastSlices = new VulkanBufferSlice[BindingCount];
        slices.CopyTo(_lastSlices);
        if (UsesPushDescriptors) return;
        var api = Context.DeviceApi;
        if (BindingCount <= MaxStackBindings)
        {
            VkDescriptorBufferInfo* ip = stackalloc VkDescriptorBufferInfo[BindingCount];
            VkWriteDescriptorSet* wp = stackalloc VkWriteDescriptorSet[BindingCount];
            FillDescriptorWrites(slices, ip, wp, DescriptorSet);
            api.vkUpdateDescriptorSets((uint)BindingCount, wp, 0, null);
        }
        else
        {
            var infos = new VkDescriptorBufferInfo[BindingCount];
            var writes = new VkWriteDescriptorSet[BindingCount];
            fixed (VkDescriptorBufferInfo* ip = infos)
            fixed (VkWriteDescriptorSet* wp = writes)
            {
                FillDescriptorWrites(slices, ip, wp, DescriptorSet);
                api.vkUpdateDescriptorSets((uint)BindingCount, wp, 0, null);
            }
        }
    }

    public void RecordWithSlices(VkCommandBuffer cmd, ReadOnlySpan<VulkanBufferSlice> slices, ReadOnlySpan<byte> pushConstants, uint gx, uint gy, uint gz)
    {
        if (slices.Length != BindingCount)
            throw new ArgumentException($"Expected {BindingCount} buffers, got {slices.Length}");
        if (pushConstants.Length != PushConstantSize)
            throw new ArgumentException($"Expected {PushConstantSize} push constant bytes, got {pushConstants.Length}");
        var api = Context.DeviceApi;
        api.vkCmdBindPipeline(cmd, VkPipelineBindPoint.Compute, Pipeline);
        if (UsesPushDescriptors)
        {
            for (int i = 0; i < BindingCount; i++)
                if (slices[i].Buffer == null) throw new ArgumentException($"Buffer slice {i} has no buffer");
            if (BindingCount <= MaxStackBindings)
            {
                VkDescriptorBufferInfo* ip = stackalloc VkDescriptorBufferInfo[BindingCount];
                VkWriteDescriptorSet* wp = stackalloc VkWriteDescriptorSet[BindingCount];
                FillDescriptorWrites(slices, ip, wp, default);
                api.vkCmdPushDescriptorSetKHR(cmd, VkPipelineBindPoint.Compute, PipelineLayout, 0, (uint)BindingCount, wp);
            }
            else
            {
                var infos = new VkDescriptorBufferInfo[BindingCount];
                var writes = new VkWriteDescriptorSet[BindingCount];
                fixed (VkDescriptorBufferInfo* ip = infos)
                fixed (VkWriteDescriptorSet* wp = writes)
                {
                    FillDescriptorWrites(slices, ip, wp, default);
                    api.vkCmdPushDescriptorSetKHR(cmd, VkPipelineBindPoint.Compute, PipelineLayout, 0, (uint)BindingCount, wp);
                }
            }
        }
        else
        {
            SetBufferSlices(slices);
            var set = DescriptorSet;
            api.vkCmdBindDescriptorSets(cmd, VkPipelineBindPoint.Compute, PipelineLayout, 0, 1, &set, 0, null);
        }
        if (PushConstantSize > 0)
        {
            fixed (byte* pp = pushConstants)
                api.vkCmdPushConstants(cmd, PipelineLayout, VkShaderStageFlags.Compute, 0, PushConstantSize, pp);
        }
        api.vkCmdDispatch(cmd, gx, gy, gz);
    }

    private static void FillDescriptorWrites(
        ReadOnlySpan<VulkanBufferSlice> slices,
        VkDescriptorBufferInfo* infos,
        VkWriteDescriptorSet* writes,
        VkDescriptorSet dstSet)
    {
        for (int i = 0; i < slices.Length; i++)
        {
            infos[i] = new VkDescriptorBufferInfo
            {
                buffer = slices[i].Buffer.Buffer,
                offset = slices[i].Offset,
                range = slices[i].Size == 0 ? VkConstants.WholeSize : slices[i].Size,
            };
            writes[i] = new VkWriteDescriptorSet
            {
                sType = VkStructureType.WriteDescriptorSet,
                dstSet = dstSet,
                dstBinding = (uint)i,
                descriptorCount = 1,
                descriptorType = VkDescriptorType.StorageBuffer,
                pBufferInfo = &infos[i],
            };
        }
    }

    public void Record(VkCommandBuffer cmd, uint gx, uint gy, uint gz, ReadOnlySpan<byte> pushConstants)
    {
        if (UsesPushDescriptors)
        {
            if (_lastSlices == null)
                throw new InvalidOperationException("SetBuffers/SetBufferSlices must be called before Record");
            RecordWithSlices(cmd, _lastSlices, pushConstants, gx, gy, gz);
            return;
        }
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

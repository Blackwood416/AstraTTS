namespace AstraTTS.Vulkan;

/// <summary>M4 v5_encp compute operators recorded into a single Vulkan graph.</summary>
public static class VulkanEncpOps
{
    public static void Fill(VulkanGraphRecorder r, VulkanBufferSlice output, uint count, float value)
    {
        r.Dispatch("fill_f32", 8, 1, new[] { output },
            VulkanCfmOps.Push(count, VulkanCfmOps.F32Bits(value)), (count + 255) / 256);
    }

    public static void MishBias(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice bias,
        VulkanBufferSlice output, uint rows, uint cols)
    {
        uint total = checked(rows * cols);
        r.Dispatch("bias_mish_f32", 8, 3, new[] { x, bias, output },
            VulkanCfmOps.Push(rows, cols), (total + 255) / 256);
    }

    public static void Attention(VulkanGraphRecorder r, VulkanBufferSlice q, VulkanBufferSlice k, VulkanBufferSlice v,
        VulkanBufferSlice output, VulkanBufferSlice relK, VulkanBufferSlice relV,
        uint tq, uint tk, uint headDim, uint totalDim, uint heads, uint window, float scale)
    {
        if (headDim > 128) throw new ArgumentException("headDim must be <= 128");
        r.Dispatch("encp_attention_f32", 24, 6, new[] { q, k, v, output, relK, relV },
            VulkanCfmOps.Push(tq, tk, headDim, totalDim, window, VulkanCfmOps.F32Bits(scale)),
            (tq + 7) / 8, heads);
    }

    public static void GluAdd(VulkanGraphRecorder r, VulkanBufferSlice y, VulkanBufferSlice x, uint t, uint c)
    {
        uint total = checked(t * c);
        r.Dispatch("glu_add_f32", 8, 2, new[] { y, x }, VulkanCfmOps.Push(t, c), (total + 255) / 256);
    }

    public static void WnGate(VulkanGraphRecorder r, VulkanBufferSlice xIn, VulkanBufferSlice gt,
        VulkanBufferSlice gs, VulkanBufferSlice acts, uint t)
    {
        uint total = checked(t * 512u);
        r.Dispatch("wn_gate_f32", 4, 4, new[] { xIn, gt, gs, acts },
            VulkanCfmOps.Push(t), (total + 255) / 256);
    }

    public static void WnAddSplit(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice output,
        VulkanBufferSlice rs, uint count)
    {
        r.Dispatch("wn_add_split_f32", 4, 3, new[] { x, output, rs },
            VulkanCfmOps.Push(count), (count + 255) / 256);
    }

    public static void Upsample2(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice dst, uint t, uint c)
    {
        uint total = checked(t * 2u * c);
        r.Dispatch("upsample2_f32", 8, 2, new[] { src, dst }, VulkanCfmOps.Push(t, c), (total + 255) / 256);
    }
}

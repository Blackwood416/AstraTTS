namespace AstraTTS.Vulkan;

/// <summary>M5 gpt_encoder compute operators recorded into a single Vulkan graph.</summary>
public static class VulkanGptOps
{
    public static void Transpose2D(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice dst,
        uint rows, uint cols)
    {
        r.Dispatch("transpose2d_f32", 8, 2, new[] { src, dst },
            VulkanCfmOps.Push(rows, cols), (cols + 31) / 32, (rows + 31) / 32);
    }

    public static void Embed(VulkanGraphRecorder r, VulkanBufferSlice ids, VulkanBufferSlice textEmb,
        VulkanBufferSlice audioEmb, VulkanBufferSlice posTable, VulkanBufferSlice bertOut,
        VulkanBufferSlice bertBias, VulkanBufferSlice output,
        uint t, uint p, float textAlpha, float audioAlpha)
    {
        uint total = checked((t + p) * 512u);
        r.Dispatch("gpt_embed_f32", 16, 7,
            new[] { ids, textEmb, audioEmb, posTable, bertOut, bertBias, output },
            VulkanCfmOps.Push(t, p, VulkanCfmOps.F32Bits(textAlpha), VulkanCfmOps.F32Bits(audioAlpha)),
            (total + 255) / 256);
    }

    public static void CacheKv(VulkanGraphRecorder r, VulkanBufferSlice qkv, VulkanBufferSlice kOut,
        VulkanBufferSlice vOut, uint rows, uint hidden, uint stride)
    {
        uint total = checked(rows * hidden);
        r.Dispatch("gpt_cache_kv_f32", 12, 3, new[] { qkv, kOut, vOut },
            VulkanCfmOps.Push(rows, hidden, stride), (total + 255) / 256);
    }

    public static void Attention(VulkanGraphRecorder r, VulkanBufferSlice qkv, VulkanBufferSlice output,
        uint t, uint l, uint heads, uint headDim, uint stride, uint hidden, float scale)
    {
        uint total = checked(heads * l);
        r.Dispatch("gpt_attention_f32", 28, 2, new[] { qkv, output },
            VulkanCfmOps.Push(t, l, heads, headDim, stride, hidden, VulkanCfmOps.F32Bits(scale)),
            (total + 63) / 64);
    }
}

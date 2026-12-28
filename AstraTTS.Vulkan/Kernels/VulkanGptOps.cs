namespace AstraTTS.Vulkan;

/// <summary>M5 gpt_encoder compute operators recorded into a single Vulkan graph.</summary>
public static class VulkanGptOps
{
    public static void Transpose2D(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice dst,
        uint rows, uint cols)
    {
        r.Dispatch("transpose2d_f32", 8, 2, [src, dst],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, cols }), (cols + 31) / 32, (rows + 31) / 32);
    }

    public static void Embed(VulkanGraphRecorder r, VulkanBufferSlice ids, VulkanBufferSlice textEmb,
        VulkanBufferSlice audioEmb, VulkanBufferSlice posTable, VulkanBufferSlice bertOut,
        VulkanBufferSlice bertBias, VulkanBufferSlice output,
        uint t, uint p, float textAlpha, float audioAlpha, uint bertKS = 1)
    {
        uint total = checked((t + p) * 512u);
        r.Dispatch("gpt_embed_f32", 20, 7,
            [ids, textEmb, audioEmb, posTable, bertOut, bertBias, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { t, p, VulkanCfmOps.F32Bits(textAlpha), VulkanCfmOps.F32Bits(audioAlpha), bertKS }),
            (total + 255) / 256);
    }

    public static void CacheKv(VulkanGraphRecorder r, VulkanBufferSlice qkv, VulkanBufferSlice kOut,
        VulkanBufferSlice vOut, uint rows, uint hidden, uint stride)
    {
        uint total = checked(rows * hidden);
        r.Dispatch("gpt_cache_kv_f32", 12, 3, [qkv, kOut, vOut],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, hidden, stride }), (total + 255) / 256);
    }

    public static void Attention(VulkanGraphRecorder r, VulkanBufferSlice qkv, VulkanBufferSlice output,
        uint t, uint l, uint heads, uint headDim, uint stride, uint hidden, float scale,
        bool useSubgroup32 = true)
    {
        var pc = VulkanCfmOps.AsPushBytes(stackalloc uint[] { t, l, heads, headDim, stride, hidden, VulkanCfmOps.F32Bits(scale) });
        if (useSubgroup32 && heads == 16 && headDim == 32 && hidden == 512 && stride == 1536)
        {
            r.Dispatch("gpt_attention_f32", 28, 2, [qkv, output], pc, (l + 7) / 8, heads);
        }
        else
        {
            uint total = checked(heads * l);
            r.Dispatch("gpt_attention_portable_f32", 28, 2, [qkv, output], pc, (total + 63) / 64);
        }
    }

    public static void GemmVec4SplitK(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b,
        VulkanBufferSlice partialOut, uint m, uint n, uint k, uint ks, bool tile64x64)
    {
        var pc = VulkanCfmOps.AsPushBytes(stackalloc uint[] { m, n, k, ks });
        if (tile64x64)
        {
            r.Dispatch("gpt_gemm_vec4_sk_64x64_f32", 16, 3, [a, b, partialOut], pc, (n + 63) / 64, (m + 63) / 64, ks);
        }
        else
        {
            r.Dispatch("gpt_gemm_vec4_sk_32x64_f32", 16, 3, [a, b, partialOut], pc, (n + 63) / 64, (m + 31) / 32, ks);
        }
    }

    public static void ReduceBiasCache(VulkanGraphRecorder r, VulkanBufferSlice qkvRaw, VulkanBufferSlice bias,
        VulkanBufferSlice qkvOut, VulkanBufferSlice kOut, VulkanBufferSlice vOut,
        uint rows, uint hidden, uint ks)
    {
        uint total = checked(rows * hidden * 3u);
        r.Dispatch("gpt_reduce_bias_cache_f32", 12, 5, [qkvRaw, bias, qkvOut, kOut, vOut],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, hidden, ks }), (total + 255) / 256);
    }

    public static void ReduceBiasRelu(VulkanGraphRecorder r, VulkanBufferSlice raw, VulkanBufferSlice bias,
        VulkanBufferSlice output, uint rows, uint cols, uint ks)
    {
        uint total = checked(rows * cols);
        r.Dispatch("gpt_reduce_bias_relu_f32", 12, 3, [raw, bias, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, cols, ks }), (total + 255) / 256);
    }

    public static void ReduceResBiasLayerNorm(VulkanGraphRecorder r, VulkanBufferSlice residual,
        VulkanBufferSlice projRaw, VulkanBufferSlice bias, VulkanBufferSlice gamma, VulkanBufferSlice beta,
        VulkanBufferSlice output, uint rows, uint ks, float eps, bool barrierAfter = true)
    {
        r.Dispatch("gpt_reduce_res_bias_ln_f32", 16, 6,
            [residual, projRaw, bias, gamma, beta, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, ks, VulkanCfmOps.F32Bits(eps), 0 }),
            rows, barrierAfter: barrierAfter);
    }

    public static void MatVec(VulkanGraphRecorder r, VulkanBufferSlice w, VulkanBufferSlice x,
        VulkanBufferSlice y, uint n, uint k, bool barrierAfter = true)
    {
        r.Dispatch("matvec_f32", 8, 3, [w, x, y],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { n, k }), (n + 255) / 256, barrierAfter: barrierAfter);
    }
}

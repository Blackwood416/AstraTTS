using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace AstraTTS.Vulkan;

/// <summary>
/// M2 CFM model-specific compute operators (recorded through VulkanGraphRecorder so a whole
/// model step can be submitted as one command buffer). All shaders are F32.
/// </summary>
public static class VulkanCfmOps
{
    public static byte[] Push(params uint[] words)
    {
        var bytes = new byte[words.Length * 4];
        for (int i = 0; i < words.Length; i++)
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(i * 4, 4), words[i]);
        return bytes;
    }

    internal static ReadOnlySpan<byte> AsPushBytes(Span<uint> words)
    {
        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < words.Length; i++)
                words[i] = BinaryPrimitives.ReverseEndianness(words[i]);
        }
        return MemoryMarshal.AsBytes(words);
    }

    public static uint F32Bits(float v) => BitConverter.SingleToUInt32Bits(v);

    public static void GemmF32(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice c,
        uint m, uint n, uint k)
        => GemmF32(r, a, b, c, m, n, k, barrierAfter: true);

    public static void GemmF32(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice c,
        uint m, uint n, uint k, bool barrierAfter)
    {
        r.Dispatch("gemm_f32", 12, 3, [a, b, c], AsPushBytes(stackalloc uint[] { m, n, k }),
            (n + 63) / 64, (m + 63) / 64, barrierAfter: barrierAfter);
    }

    public static void CfmGemm32x64F32(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice c,
        uint m, uint n, uint k, bool barrierAfter = true)
    {
        r.Dispatch("cfm_gemm_32x64_f32", 12, 3, [a, b, c], AsPushBytes(stackalloc uint[] { m, n, k }),
            (n + 63) / 64, (m + 31) / 32, barrierAfter: barrierAfter);
    }

    public static void GemmF32Vec4Full(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice c,
        uint m, uint n, uint k, bool barrierAfter = true)
    {
        r.Dispatch("gemm_f32_vec4_full", 12, 3, [a, b, c], AsPushBytes(stackalloc uint[] { m, n, k }),
            n / 64, (m + 63) / 64, barrierAfter: barrierAfter);
    }

    public static void CfmBiasGeluF32(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice bias,
        VulkanBufferSlice output, uint rows)
    {
        r.Dispatch("cfm_bias_gelu_f32", 4, 3, [x, bias, output], AsPushBytes(stackalloc uint[] { rows }), rows);
    }

    public static void CfmBiasGeluFp16(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice bias,
        VulkanBufferSlice output, uint rows, uint mPadded)
    {
        if (mPadded < rows)
            throw new ArgumentOutOfRangeException(nameof(mPadded), $"mPadded ({mPadded}) must be >= rows ({rows}).");
        r.Dispatch("cfm_bias_gelu_fp16", 4, 3, new[] { x, bias, output }, Push(rows), mPadded);
    }

    public static void CfmLayerNormModulate(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice shift,
        VulkanBufferSlice scale, VulkanBufferSlice output, uint rows, float eps)
    {
        r.Dispatch("cfm_layernorm_modulate_f32", 8, 4, [x, shift, scale, output],
            AsPushBytes(stackalloc uint[] { rows, F32Bits(eps) }), rows);
    }

    public static void CfmLayerNormModulateFp16(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice shift,
        VulkanBufferSlice scale, VulkanBufferSlice output, uint rows, uint mPadded, float eps)
    {
        if (mPadded < rows)
            throw new ArgumentOutOfRangeException(nameof(mPadded), $"mPadded ({mPadded}) must be >= rows ({rows}).");
        r.Dispatch("cfm_layernorm_modulate_fp16", 8, 4, new[] { x, shift, scale, output },
            Push(rows, F32Bits(eps)), mPadded);
    }

    public static void CfmMatVecBias(VulkanGraphRecorder r, VulkanBufferSlice w, VulkanBufferSlice x,
        VulkanBufferSlice bias, VulkanBufferSlice y, uint n, uint k, bool applySilu, uint subgroupSize)
    {
        if (subgroupSize >= 8 && subgroupSize <= 64 && (k & 3u) == 0u)
        {
            uint sgPerWg = 256u / subgroupSize;
            uint gx = (n + sgPerWg - 1u) / sgPerWg;
            r.Dispatch("cfm_matvec_bias_f32", 12, 4, [w, x, bias, y],
                AsPushBytes(stackalloc uint[] { n, k, applySilu ? 1u : 0u }), gx);
        }
        else
        {
            r.Dispatch("matvec_bias_f32", 8, 4, [w, x, bias, y],
                AsPushBytes(stackalloc uint[] { n, k }), (n + 255) / 256);
            if (applySilu)
                throw new NotSupportedException("SiLU fallback in CfmMatVecBias requires subgroupSize in [8,64] and k%4==0.");
        }
    }

    public static void CfmMatVecBiasFp16W(VulkanGraphRecorder r, VulkanBufferSlice w, VulkanBufferSlice x,
        VulkanBufferSlice bias, VulkanBufferSlice y, uint n, uint k, bool applySilu, uint subgroupSize)
    {
        if (subgroupSize < 8 || subgroupSize > 64 || (k & 3u) != 0u)
            throw new NotSupportedException($"CfmMatVecBiasFp16W requires subgroupSize in [8,64] and k%4==0, got subgroupSize={subgroupSize}, k={k}.");
        uint sgPerWg = 256u / subgroupSize;
        uint gx = (n + sgPerWg - 1u) / sgPerWg;
        r.Dispatch("cfm_matvec_bias_fp16w_f32", 12, 4, [w, x, bias, y],
            AsPushBytes(stackalloc uint[] { n, k, applySilu ? 1u : 0u }), gx);
    }

    public static void PadF32ToFp16(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice dst,
        uint m, uint k, uint mPadded, uint kPadded)
    {
        uint total = checked(mPadded * (kPadded >> 1));
        r.Dispatch("pad_f32_to_fp16", 16, 2, [src, dst],
            AsPushBytes(stackalloc uint[] { m, k, mPadded, kPadded }), (total + 255) / 256);
    }

    public static void GemmFp16Cm(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice c,
        uint mPadded, uint nPadded, uint kPadded, bool barrierAfter = true)
    {
        r.Dispatch("gemm_fp16_cm", 12, 3, [a, b, c], AsPushBytes(stackalloc uint[] { mPadded, nPadded, kPadded }),
            nPadded / 64, mPadded / 64, barrierAfter: barrierAfter);
    }

    public static void LayerNorm(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice gamma, VulkanBufferSlice beta,
        VulkanBufferSlice output, uint rows, uint cols, float eps)
    {
        r.Dispatch("layernorm_f32", 16, 4, [x, gamma, beta, output],
            AsPushBytes(stackalloc uint[] { rows, cols, F32Bits(eps), 0 }), rows);
    }

    public static void Modulate(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice shift,
        VulkanBufferSlice scale, VulkanBufferSlice output, uint rows, uint cols)
    {
        uint total = checked(rows * cols);
        r.Dispatch("modulate_f32", 8, 4, [x, shift, scale, output],
            AsPushBytes(stackalloc uint[] { rows, cols }), (total + 255) / 256);
    }

    public static void BiasAct(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice bias, VulkanBufferSlice output,
        uint rows, uint cols, VulkanActivation activation = VulkanActivation.None, float param = 0f)
    {
        uint total = checked(rows * cols);
        r.Dispatch("bias_act_f32", 16, 3, [x, bias, output],
            AsPushBytes(stackalloc uint[] { rows, cols, (uint)activation, F32Bits(param) }), (total + 255) / 256);
    }

    public static void Axpy(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice output,
        uint count, float alpha = 1f)
    {
        r.Dispatch("axpy_f32", 8, 3, [a, b, output],
            AsPushBytes(stackalloc uint[] { count, F32Bits(alpha) }), (count + 255) / 256);
    }

    public static void CfmEulerStep(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice vel,
        uint frames, uint mel, uint promptLen, float stepSize, float cfg, bool hasCfg)
    {
        uint total = checked(frames * mel);
        r.Dispatch("cfm_euler_step_f32", 24, 2, [x, vel],
            AsPushBytes(stackalloc uint[] { frames, mel, promptLen, F32Bits(stepSize), F32Bits(cfg), hasCfg ? 1u : 0u }),
            (total + 255) / 256);
    }

    public static void MatVecBias(VulkanGraphRecorder r, VulkanBufferSlice w, VulkanBufferSlice x,
        VulkanBufferSlice bias, VulkanBufferSlice y, uint n, uint k)
    {
        r.Dispatch("matvec_bias_f32", 8, 4, [w, x, bias, y],
            AsPushBytes(stackalloc uint[] { n, k }), (n + 255) / 256);
    }

    public static void CfmPosAdd(VulkanGraphRecorder r, VulkanBufferSlice condition, VulkanBufferSlice posEmbed,
        VulkanBufferSlice output, uint frames)
    {
        uint total = checked(frames * 512u);
        r.Dispatch("cfm_pos_add_f32", 4, 3, [condition, posEmbed, output],
            AsPushBytes(stackalloc uint[] { frames }), (total + 255) / 256);
    }

    public static void CfmDwConv7(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight,
        VulkanBufferSlice bias, VulkanBufferSlice output, uint frames)
    {
        uint total = checked(frames * 512u);
        r.Dispatch("cfm_dwconv7_f32", 4, 4, [x, weight, bias, output],
            AsPushBytes(stackalloc uint[] { frames }), (total + 255) / 256);
    }

    public static void CfmColL2Norm(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice norms,
        uint frames, uint cols)
    {
        r.Dispatch("cfm_col_l2norm_f32", 8, 2, [x, norms],
            AsPushBytes(stackalloc uint[] { frames, cols }), cols);
    }

    public static void CfmGrnApply(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice norms,
        VulkanBufferSlice gamma, VulkanBufferSlice beta, VulkanBufferSlice output, uint frames, uint cols)
    {
        r.Dispatch("cfm_grn_apply_f32", 8, 5, [x, norms, gamma, beta, output],
            AsPushBytes(stackalloc uint[] { frames, cols }), cols);
    }

    public static void CfmResidualBias(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice y,
        VulkanBufferSlice bias, VulkanBufferSlice output, uint count, uint cols)
    {
        r.Dispatch("cfm_residual_bias_f32", 8, 4, [x, y, bias, output],
            AsPushBytes(stackalloc uint[] { count, cols }), (count + 255) / 256);
    }

    public static void CfmProjFinal(VulkanGraphRecorder r, VulkanBufferSlice negRaw, VulkanBufferSlice staticMel,
        VulkanBufferSlice bias, VulkanBufferSlice negOut, VulkanBufferSlice staticOut, uint count, uint cols)
    {
        r.Dispatch("cfm_proj_final_f32", 8, 5, [negRaw, staticMel, bias, negOut, staticOut],
            AsPushBytes(stackalloc uint[] { count, cols }), (count + 255) / 256);
    }

    public static void CfmGroupedConv31(VulkanGraphRecorder r, VulkanBufferSlice input, VulkanBufferSlice weight,
        VulkanBufferSlice bias, VulkanBufferSlice residual, VulkanBufferSlice output, uint frames, bool hasResidual)
    {
        r.Dispatch("cfm_grouped_conv31_f32", 8, 5, [input, weight, bias, residual, output],
            AsPushBytes(stackalloc uint[] { frames, hasResidual ? 1u : 0u }), (frames + 31) / 32, 16);
    }

    public static void CfmBiasRope(VulkanGraphRecorder r, VulkanBufferSlice q, VulkanBufferSlice k, VulkanBufferSlice v,
        VulkanBufferSlice qb, VulkanBufferSlice kb, VulkanBufferSlice vb, VulkanBufferSlice ropeFreq, uint frames)
    {
        r.Dispatch("cfm_bias_rope_f32", 4, 7, [q, k, v, qb, kb, vb, ropeFreq],
            AsPushBytes(stackalloc uint[] { frames }), frames);
    }

    public static void CfmAttention(VulkanGraphRecorder r, VulkanBufferSlice q, VulkanBufferSlice k, VulkanBufferSlice v,
        VulkanBufferSlice output, uint frames)
        => CfmAttention(r, q, k, v, output, frames, useSubgroup32: true);

    public static void CfmAttention(VulkanGraphRecorder r, VulkanBufferSlice q, VulkanBufferSlice k, VulkanBufferSlice v,
        VulkanBufferSlice output, uint frames, bool useSubgroup32, bool useSubgroupClustered = false)
    {
        var pc = AsPushBytes(stackalloc uint[] { frames });
        if (useSubgroupClustered)
        {
            r.Dispatch("cfm_attention_c8_f32", 4, 4, [q, k, v, output], pc, (frames + 63) / 64, 16);
        }
        else if (useSubgroup32)
        {
            if (frames <= 256)
                r.Dispatch("cfm_attention_f32", 4, 4, [q, k, v, output], pc, (frames + 31) / 32, 16);
            else
                r.Dispatch("cfm_attention_q4_f32", 4, 4, [q, k, v, output], pc, (frames + 63) / 64, 16);
        }
        else
        {
            r.Dispatch("cfm_attention_portable_f32", 4, 4, [q, k, v, output], pc, (frames + 127) / 128, 16);
        }
    }

    public static void CfmAttentionFp16(VulkanGraphRecorder r, VulkanBufferSlice q, VulkanBufferSlice k, VulkanBufferSlice v,
        VulkanBufferSlice output, uint frames, uint mPadded, bool useSubgroupClustered = false)
    {
        if (mPadded < frames || (mPadded & 63u) != 0u)
            throw new ArgumentOutOfRangeException(nameof(mPadded), $"mPadded ({mPadded}) must be a multiple of 64 and >= frames ({frames}).");
        if (useSubgroupClustered)
        {
            r.Dispatch("cfm_attention_c8_fp16", 4, 4, new[] { q, k, v, output }, Push(frames), mPadded / 64, 16);
        }
        else if (frames <= 256)
        {
            r.Dispatch("cfm_attention_fp16", 4, 4, new[] { q, k, v, output }, Push(frames), mPadded / 32, 16);
        }
        else
        {
            r.Dispatch("cfm_attention_q4_fp16", 4, 4, new[] { q, k, v, output }, Push(frames), mPadded / 64, 16);
        }
    }

    public static void CfmGateResidual(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice bias,
        VulkanBufferSlice gate, VulkanBufferSlice hiddenIn, VulkanBufferSlice hiddenOut, uint rows, uint cols)
    {
        uint total = checked(rows * cols);
        r.Dispatch("cfm_gate_residual_f32", 8, 5, [src, bias, gate, hiddenIn, hiddenOut],
            AsPushBytes(stackalloc uint[] { rows, cols }), (total + 255) / 256);
    }

    public static void CfmMatVecBiasBatch(VulkanGraphRecorder r, VulkanBufferSlice w, VulkanBufferSlice x,
        VulkanBufferSlice bias, VulkanBufferSlice y, uint n, uint k, uint uCount, bool applySilu, uint subgroupSize)
    {
        if (uCount == 0 || uCount > 4)
            throw new ArgumentOutOfRangeException(nameof(uCount), $"uCount must be in [1, 4], got {uCount}");
        if (subgroupSize >= 8 && subgroupSize <= 64 && (k & 3u) == 0u)
        {
            uint sgPerWg = 256u / subgroupSize;
            uint gx = (n + sgPerWg - 1u) / sgPerWg;
            r.Dispatch("cfm_matvec_bias_batch_f32", 16, 4, [w, x, bias, y],
                AsPushBytes(stackalloc uint[] { n, k, uCount, applySilu ? 1u : 0u }), gx);
        }
        else
        {
            if (applySilu)
                throw new NotSupportedException("SiLU fallback in CfmMatVecBiasBatch requires subgroupSize in [8,64] and k%4==0.");
            ulong xStride = (ulong)k * 4UL;
            ulong yStride = (ulong)n * 4UL;
            var pc = AsPushBytes(stackalloc uint[] { n, k });
            for (uint u = 0; u < uCount; u++)
            {
                var xSlice = new VulkanBufferSlice(x.Buffer, x.Offset + u * xStride, xStride);
                var ySlice = new VulkanBufferSlice(y.Buffer, y.Offset + u * yStride, yStride);
                r.Dispatch("matvec_bias_f32", 8, 4, [w, xSlice, bias, ySlice], pc, (n + 255) / 256,
                    barrierAfter: u + 1 == uCount);
            }
        }
    }

    public static void CfmMatVecBiasBatchFp16W(VulkanGraphRecorder r, VulkanBufferSlice w, VulkanBufferSlice x,
        VulkanBufferSlice bias, VulkanBufferSlice y, uint n, uint k, uint uCount, bool applySilu, uint subgroupSize)
    {
        if (uCount == 0 || uCount > 4)
            throw new ArgumentOutOfRangeException(nameof(uCount), $"uCount must be in [1, 4], got {uCount}");
        if (subgroupSize < 8 || subgroupSize > 64 || (k & 3u) != 0u)
            throw new NotSupportedException($"CfmMatVecBiasBatchFp16W requires subgroupSize in [8,64] and k%4==0, got subgroupSize={subgroupSize}, k={k}.");
        uint sgPerWg = 256u / subgroupSize;
        uint gx = (n + sgPerWg - 1u) / sgPerWg;
        r.Dispatch("cfm_matvec_bias_batch_fp16w_f32", 16, 4, [w, x, bias, y],
            AsPushBytes(stackalloc uint[] { n, k, uCount, applySilu ? 1u : 0u }), gx);
    }

    public static void CfmGroupedConv31Batch(VulkanGraphRecorder r, VulkanBufferSlice input, VulkanBufferSlice weight,
        VulkanBufferSlice bias, VulkanBufferSlice residual, VulkanBufferSlice output, VulkanBufferSlice meta,
        uint maxFrames, uint batchSize, bool hasResidual)
    {
        r.Dispatch("cfm_grouped_conv31_batch_f32", 4, 6, [input, weight, bias, residual, output, meta],
            AsPushBytes(stackalloc uint[] { hasResidual ? 1u : 0u }), (maxFrames + 31) / 32, 16, batchSize);
    }

    public static void CfmLayerNormModulateBatch(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice mod,
        VulkanBufferSlice meta, VulkanBufferSlice output, uint sumFrames, uint batchSize,
        uint modStride, uint shiftOff, uint scaleOff, float eps)
    {
        r.Dispatch("cfm_layernorm_modulate_batch_f32", 24, 4, [x, mod, meta, output],
            AsPushBytes(stackalloc uint[] { sumFrames, batchSize, modStride, shiftOff, scaleOff, F32Bits(eps) }), sumFrames);
    }

    public static void CfmLayerNormModulateBatchFp16(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice mod,
        VulkanBufferSlice meta, VulkanBufferSlice output, uint sumFrames, uint mPadded, uint batchSize,
        uint modStride, uint shiftOff, uint scaleOff, float eps)
    {
        if (mPadded < sumFrames)
            throw new ArgumentOutOfRangeException(nameof(mPadded), $"mPadded ({mPadded}) must be >= sumFrames ({sumFrames}).");
        r.Dispatch("cfm_layernorm_modulate_batch_fp16", 24, 4, new[] { x, mod, meta, output },
            Push(sumFrames, batchSize, modStride, shiftOff, scaleOff, F32Bits(eps)), mPadded);
    }

    public static void CfmBiasRopeBatch(VulkanGraphRecorder r, VulkanBufferSlice q, VulkanBufferSlice k, VulkanBufferSlice v,
        VulkanBufferSlice qb, VulkanBufferSlice kb, VulkanBufferSlice vb, VulkanBufferSlice ropeFreq,
        VulkanBufferSlice meta, uint sumFrames, uint batchSize)
    {
        r.Dispatch("cfm_bias_rope_batch_f32", 8, 8, [q, k, v, qb, kb, vb, ropeFreq, meta],
            AsPushBytes(stackalloc uint[] { sumFrames, batchSize }), sumFrames);
    }

    public static void CfmAttentionBatch(VulkanGraphRecorder r, VulkanBufferSlice q, VulkanBufferSlice k, VulkanBufferSlice v,
        VulkanBufferSlice output, VulkanBufferSlice meta, uint maxFrames, uint batchSize, bool useSubgroup32, bool useSubgroupClustered = false)
    {
        if (useSubgroupClustered)
        {
            r.Dispatch("cfm_attention_c8_batch_f32", 0, 5, [q, k, v, output, meta],
                ReadOnlySpan<byte>.Empty, (maxFrames + 63) / 64, 16, batchSize);
        }
        else if (useSubgroup32)
        {
            if (maxFrames <= 256)
                r.Dispatch("cfm_attention_batch_f32", 0, 5, [q, k, v, output, meta],
                    ReadOnlySpan<byte>.Empty, (maxFrames + 31) / 32, 16, batchSize);
            else
                r.Dispatch("cfm_attention_q4_batch_f32", 0, 5, [q, k, v, output, meta],
                    ReadOnlySpan<byte>.Empty, (maxFrames + 63) / 64, 16, batchSize);
        }
        else
        {
            r.Dispatch("cfm_attention_portable_batch_f32", 0, 5, [q, k, v, output, meta],
                ReadOnlySpan<byte>.Empty, (maxFrames + 127) / 128, 16, batchSize);
        }
    }

    public static void CfmAttentionBatchFp16(VulkanGraphRecorder r, VulkanBufferSlice q, VulkanBufferSlice k, VulkanBufferSlice v,
        VulkanBufferSlice output, VulkanBufferSlice meta, uint maxFrames, uint batchSize, bool useSubgroupClustered = false)
    {
        if (useSubgroupClustered)
        {
            r.Dispatch("cfm_attention_c8_batch_fp16", 0, 5, new[] { q, k, v, output, meta },
                ReadOnlySpan<byte>.Empty, (maxFrames + 63) / 64, 16, batchSize);
        }
        else if (maxFrames <= 256)
        {
            r.Dispatch("cfm_attention_batch_fp16", 0, 5, new[] { q, k, v, output, meta },
                ReadOnlySpan<byte>.Empty, (maxFrames + 31) / 32, 16, batchSize);
        }
        else
        {
            r.Dispatch("cfm_attention_q4_batch_fp16", 0, 5, new[] { q, k, v, output, meta },
                ReadOnlySpan<byte>.Empty, (maxFrames + 63) / 64, 16, batchSize);
        }
    }

    public static void CfmGateResidualBatch(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice bias,
        VulkanBufferSlice mod, VulkanBufferSlice hiddenIn, VulkanBufferSlice hiddenOut, VulkanBufferSlice meta,
        uint sumFrames, uint cols, uint batchSize, uint modStride, uint gateOff)
    {
        if (cols != 1024u)
            throw new ArgumentException($"CfmGateResidualBatch vectorized shader expects cols==1024, got {cols}", nameof(cols));
        r.Dispatch("cfm_gate_residual_batch_f32", 20, 6, [src, bias, mod, hiddenIn, hiddenOut, meta],
            AsPushBytes(stackalloc uint[] { sumFrames, cols, batchSize, modStride, gateOff }), sumFrames);
    }
}

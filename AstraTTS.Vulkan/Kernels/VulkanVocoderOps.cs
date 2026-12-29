namespace AstraTTS.Vulkan;

/// <summary>M3 V5 48 kHz vocoder compute operators recorded into a single Vulkan graph.</summary>
public static class VulkanVocoderOps
{
    public static void Copy(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice dst, uint count)
    {
        r.Dispatch("copy_f32", 4, 2, [src, dst],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count }), (count + 255) / 256);
    }

    public static void PadTime(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice dst,
        uint frames, uint channels, uint pad, float slope)
    {
        uint rows = frames + 2 * pad;
        uint total = checked(rows * channels);
        r.Dispatch("pad_time_f32", 16, 2, [src, dst],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { frames, channels, pad, VulkanCfmOps.F32Bits(slope) }),
            (total + 255) / 256);
    }

    public static void ConvSmall(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight, VulkanBufferSlice bias,
        VulkanBufferSlice residual, VulkanBufferSlice y, uint frames, uint inC, uint outC, uint kernel, uint dilation, uint pad,
        uint tapStrideFloats, bool addResidual, float slope)
    {
        r.Dispatch("conv1d_small_f32", 36, 5, [x, weight, bias, residual, y],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { frames, inC, outC, kernel, dilation, pad, tapStrideFloats,
                addResidual ? 1u : 0u, VulkanCfmOps.F32Bits(slope) }),
            1, (frames + 63) / 64, 1);
    }

    public static void ConvMed(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight, VulkanBufferSlice bias,
        VulkanBufferSlice residual, VulkanBufferSlice y, uint frames, uint inC, uint outC, uint kernel, uint dilation, uint pad,
        uint tapStrideFloats, bool addResidual, float slope)
    {
        r.Dispatch("conv1d_med_f32", 36, 5, [x, weight, bias, residual, y],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { frames, inC, outC, kernel, dilation, pad, tapStrideFloats,
                addResidual ? 1u : 0u, VulkanCfmOps.F32Bits(slope) }),
            1, (frames + 63) / 64, 1);
    }

    public static void ConvOut1(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight, VulkanBufferSlice bias,
        VulkanBufferSlice y, uint frames, uint inC, uint kernel, uint dilation, uint pad, uint tapStrideFloats,
        uint actType, float slope)
    {
        r.Dispatch("conv1d_out1_f32", 32, 4, [x, weight, bias, y],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { frames, inC, kernel, dilation, pad, tapStrideFloats, actType,
                VulkanCfmOps.F32Bits(slope) }),
            (frames + 127) / 128, 1, 1);
    }

    public static void ConvGemm(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight, VulkanBufferSlice bias,
        VulkanBufferSlice residual, VulkanBufferSlice y, uint frames, uint inC, uint outC, uint kernel, uint dilation, uint pad,
        uint tapStrideFloats, bool addResidual, float slope,
        VulkanActivation outActivation = VulkanActivation.None, float outActParam = 0f)
    {
        if ((inC & 3u) != 0u || (outC & 3u) != 0u || (tapStrideFloats & 3u) != 0u)
            throw new ArgumentException($"conv1d_gemm_f32 requires inC%4==0, outC%4==0, tapStrideFloats%4==0, got inC={inC}, outC={outC}, tapStrideFloats={tapStrideFloats}");
        if (outActivation != VulkanActivation.None && outActivation != VulkanActivation.LeakyRelu)
            throw new ArgumentException($"conv1d_gemm_f32 only supports None or LeakyRelu output activation, got {outActivation}", nameof(outActivation));
        uint k = checked(kernel * inC);
        r.Dispatch("conv1d_gemm_f32", 48, 5, [x, weight, bias, residual, y],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { frames, outC, k, inC, kernel, dilation, pad, tapStrideFloats,
                addResidual ? 1u : 0u, VulkanCfmOps.F32Bits(slope), (uint)outActivation, VulkanCfmOps.F32Bits(outActParam) }),
            (outC + 63) / 64, (frames + 63) / 64, 1);
    }

    public static void GemmOffsetAcc(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b,
        VulkanBufferSlice c, uint m, uint n, uint k, uint aRowOffset, bool accumulate)
    {
        r.Dispatch("gemm_f32_offset_acc", 20, 3, [a, b, c],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { m, n, k, aRowOffset, accumulate ? 1u : 0u }),
            (n + 63) / 64, (m + 63) / 64);
    }

    public static void ConvT(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice w, VulkanBufferSlice bias,
        VulkanBufferSlice y, uint tIn, uint tOut, uint cIn, uint cOut, uint stride, uint padding, uint taps, float slope)
    {
        bool vec4Aligned = (cIn & 3u) == 0u && (cOut & 3u) == 0u
            && ((x.Offset | w.Offset | bias.Offset | y.Offset) & 15UL) == 0UL;
        if (tOut != tIn * stride || !vec4Aligned)
        {
            uint total = checked(tOut * cOut);
            r.Dispatch("vocoder_convt_f32", 32, 4, [x, w, bias, y],
                VulkanCfmOps.AsPushBytes(stackalloc uint[] { tIn, tOut, cIn, cOut, stride, padding, taps, VulkanCfmOps.F32Bits(slope) }),
                (total + 255) / 256);
            return;
        }
        r.Dispatch("convt_gemm_f32", 28, 4, [x, w, bias, y],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { tIn, cOut, cIn, stride, padding, taps, VulkanCfmOps.F32Bits(slope) }),
            (cOut + 63) / 64, (tIn + 63) / 64, stride);
    }

    public static void AddInPlace(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, uint count)
    {
        r.Dispatch("add_inplace_f32", 4, 2, [a, b],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count }), (count + 255) / 256);
    }

    public static void AddScaleInPlace(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, uint count, float scale)
    {
        r.Dispatch("add_scale_inplace_f32", 8, 2, [a, b],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count, VulkanCfmOps.F32Bits(scale) }), (count + 255) / 256);
    }
}

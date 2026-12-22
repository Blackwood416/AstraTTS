namespace AstraTTS.Vulkan;

/// <summary>M3 V5 48 kHz vocoder compute operators recorded into a single Vulkan graph.</summary>
public static class VulkanVocoderOps
{
    public static void Copy(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice dst, uint count)
    {
        r.Dispatch("copy_f32", 4, 2, new[] { src, dst }, VulkanCfmOps.Push(count), (count + 255) / 256);
    }

    public static void PadTime(VulkanGraphRecorder r, VulkanBufferSlice src, VulkanBufferSlice dst,
        uint frames, uint channels, uint pad, float slope)
    {
        uint rows = frames + 2 * pad;
        uint total = checked(rows * channels);
        r.Dispatch("pad_time_f32", 16, 2, new[] { src, dst },
            VulkanCfmOps.Push(frames, channels, pad, VulkanCfmOps.F32Bits(slope)), (total + 255) / 256);
    }

    public static void ConvSmall(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight, VulkanBufferSlice bias,
        VulkanBufferSlice residual, VulkanBufferSlice y, uint frames, uint inC, uint outC, uint kernel, uint dilation, uint pad,
        uint tapStrideFloats, bool addResidual, float slope)
    {
        r.Dispatch("conv1d_small_f32", 36, 5, new[] { x, weight, bias, residual, y },
            VulkanCfmOps.Push(frames, inC, outC, kernel, dilation, pad, tapStrideFloats,
                addResidual ? 1u : 0u, VulkanCfmOps.F32Bits(slope)),
            1, (frames + 63) / 64, 1);
    }

    public static void ConvMed(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight, VulkanBufferSlice bias,
        VulkanBufferSlice residual, VulkanBufferSlice y, uint frames, uint inC, uint outC, uint kernel, uint dilation, uint pad,
        uint tapStrideFloats, bool addResidual, float slope)
    {
        r.Dispatch("conv1d_med_f32", 36, 5, new[] { x, weight, bias, residual, y },
            VulkanCfmOps.Push(frames, inC, outC, kernel, dilation, pad, tapStrideFloats,
                addResidual ? 1u : 0u, VulkanCfmOps.F32Bits(slope)),
            1, (frames + 63) / 64, 1);
    }

    public static void ConvOut1(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight, VulkanBufferSlice bias,
        VulkanBufferSlice y, uint frames, uint inC, uint kernel, uint dilation, uint pad, uint tapStrideFloats,
        uint actType, float slope)
    {
        r.Dispatch("conv1d_out1_f32", 32, 4, new[] { x, weight, bias, y },
            VulkanCfmOps.Push(frames, inC, kernel, dilation, pad, tapStrideFloats, actType,
                VulkanCfmOps.F32Bits(slope)),
            (frames + 127) / 128, 1, 1);
    }

    public static void ConvGemm(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice weight, VulkanBufferSlice bias,
        VulkanBufferSlice residual, VulkanBufferSlice y, uint frames, uint inC, uint outC, uint kernel, uint dilation, uint pad,
        uint tapStrideFloats, bool addResidual, float slope)
    {
        uint k = checked(kernel * inC);
        r.Dispatch("conv1d_gemm_f32", 40, 5, new[] { x, weight, bias, residual, y },
            VulkanCfmOps.Push(frames, outC, k, inC, kernel, dilation, pad, tapStrideFloats,
                addResidual ? 1u : 0u, VulkanCfmOps.F32Bits(slope)),
            (outC + 63) / 64, (frames + 63) / 64, 1);
    }

    public static void GemmOffsetAcc(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b,
        VulkanBufferSlice c, uint m, uint n, uint k, uint aRowOffset, bool accumulate)
    {
        r.Dispatch("gemm_f32_offset_acc", 20, 3, new[] { a, b, c },
            VulkanCfmOps.Push(m, n, k, aRowOffset, accumulate ? 1u : 0u),
            (n + 63) / 64, (m + 63) / 64);
    }

    public static void ConvT(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice w, VulkanBufferSlice bias,
        VulkanBufferSlice y, uint tIn, uint tOut, uint cIn, uint cOut, uint stride, uint padding, uint taps, float slope)
    {
        if (tOut != tIn * stride)
        {
            uint total = checked(tOut * cOut);
            r.Dispatch("vocoder_convt_f32", 32, 4, new[] { x, w, bias, y },
                VulkanCfmOps.Push(tIn, tOut, cIn, cOut, stride, padding, taps, VulkanCfmOps.F32Bits(slope)),
                (total + 255) / 256);
            return;
        }
        ulong tapBytes = (ulong)cIn * (ulong)cOut * 4UL;
        for (uint phase = 0u; phase < stride; phase++)
        {
            uint k0 = (phase + padding) % stride;
            int inOff = (int)((phase + padding - k0) / stride);
            for (uint j = 0u; j < taps; j++)
            {
                int rowOffset = inOff - (int)j;
                var wSlice = new VulkanBufferSlice(w.Buffer,
                    w.Offset + (ulong)(phase * taps + j) * tapBytes, tapBytes);
                r.Dispatch("convt_gemm_f32", 32, 4, new[] { x, wSlice, y, bias },
                    VulkanCfmOps.Push(tIn, cOut, cIn, phase, stride, unchecked((uint)rowOffset),
                        j == 0u ? 0u : 1u, VulkanCfmOps.F32Bits(slope)),
                    (cOut + 63) / 64, (tIn + 63) / 64, 1);
            }
        }
    }

    public static void AddInPlace(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, uint count)
    {
        r.Dispatch("add_inplace_f32", 4, 2, new[] { a, b }, VulkanCfmOps.Push(count), (count + 255) / 256);
    }

    public static void AddScaleInPlace(VulkanGraphRecorder r, VulkanBufferSlice a, VulkanBufferSlice b, uint count, float scale)
    {
        r.Dispatch("add_scale_inplace_f32", 8, 2, new[] { a, b },
            VulkanCfmOps.Push(count, VulkanCfmOps.F32Bits(scale)), (count + 255) / 256);
    }
}

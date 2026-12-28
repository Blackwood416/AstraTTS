namespace AstraTTS.Vulkan;

/// <summary>M6 SoVITS compute operators (time-major activations) recorded into Vulkan graphs.</summary>
public static class VulkanSovitsOps
{
    public static void FlipChannels(VulkanGraphRecorder r, VulkanBufferSlice x, uint frames, uint channels)
    {
        uint total = checked(frames * (channels / 2u));
        r.Dispatch("sovits_flip_f32", 8, 1, [x],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { frames, channels }), (total + 255) / 256);
    }

    public static void SplitHalf(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice output,
        uint frames, uint channels, uint halfC)
    {
        uint total = checked(frames * halfC);
        r.Dispatch("sovits_split_half_f32", 12, 2, [x, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { frames, channels, halfC }), (total + 255) / 256);
    }

    public static void SubHalf(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice y,
        uint frames, uint channels, uint halfC)
    {
        uint total = checked(frames * halfC);
        r.Dispatch("sovits_sub_half_f32", 12, 2, [x, y],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { frames, channels, halfC }), (total + 255) / 256);
    }

    public static void WnGate(VulkanGraphRecorder r, VulkanBufferSlice xIn, VulkanBufferSlice gt,
        VulkanBufferSlice gs, VulkanBufferSlice acts, uint t, uint c)
    {
        uint total = checked(t * c);
        r.Dispatch("sovits_wn_gate_f32", 8, 4, [xIn, gt, gs, acts],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { t, c }), (total + 255) / 256);
    }

    public static void WnAddSplit(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice output,
        VulkanBufferSlice rs, uint t, uint c)
    {
        uint total = checked(t * c);
        r.Dispatch("sovits_wn_add_split_f32", 8, 3, [x, output, rs],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { t, c }), (total + 255) / 256);
    }

    public static void AddCond(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice cond, uint t, uint c)
    {
        uint total = checked(t * c);
        r.Dispatch("sovits_add_cond_f32", 8, 2, [x, cond],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { t, c }), (total + 255) / 256);
    }

    public static void SampleZ(VulkanGraphRecorder r, VulkanBufferSlice stats, VulkanBufferSlice z,
        uint frames, uint channels, float noiseScale, bool perFrameNoise, uint frameOffset,
        ulong seed = 0x5EED1234UL)
    {
        uint total = checked(frames * channels);
        r.Dispatch("sovits_sample_z_f32", 28, 2, [stats, z],
            VulkanCfmOps.AsPushBytes(stackalloc uint[]
            {
                frames,
                channels,
                VulkanCfmOps.F32Bits(noiseScale),
                perFrameNoise ? 1u : 0u,
                frameOffset,
                unchecked((uint)seed),
                unchecked((uint)(seed >> 32)),
            }),
            (total + 255) / 256);
    }
}

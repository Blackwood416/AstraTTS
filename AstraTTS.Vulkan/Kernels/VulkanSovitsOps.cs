namespace AstraTTS.Vulkan;

/// <summary>M6 SoVITS compute operators (time-major activations) recorded into Vulkan graphs.</summary>
public static class VulkanSovitsOps
{
    public static void FlipChannels(VulkanGraphRecorder r, VulkanBufferSlice x, uint frames, uint channels)
    {
        uint total = checked(frames * (channels / 2u));
        r.Dispatch("sovits_flip_f32", 8, 1, new[] { x }, VulkanCfmOps.Push(frames, channels),
            (total + 255) / 256);
    }

    public static void SplitHalf(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice output,
        uint frames, uint channels, uint halfC)
    {
        uint total = checked(frames * halfC);
        r.Dispatch("sovits_split_half_f32", 12, 2, new[] { x, output },
            VulkanCfmOps.Push(frames, channels, halfC), (total + 255) / 256);
    }

    public static void SubHalf(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice y,
        uint frames, uint channels, uint halfC)
    {
        uint total = checked(frames * halfC);
        r.Dispatch("sovits_sub_half_f32", 12, 2, new[] { x, y },
            VulkanCfmOps.Push(frames, channels, halfC), (total + 255) / 256);
    }

    public static void WnGate(VulkanGraphRecorder r, VulkanBufferSlice xIn, VulkanBufferSlice gt,
        VulkanBufferSlice gs, VulkanBufferSlice acts, uint t, uint c)
    {
        uint total = checked(t * c);
        r.Dispatch("sovits_wn_gate_f32", 8, 4, new[] { xIn, gt, gs, acts },
            VulkanCfmOps.Push(t, c), (total + 255) / 256);
    }

    public static void WnAddSplit(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice output,
        VulkanBufferSlice rs, uint t, uint c)
    {
        uint total = checked(t * c);
        r.Dispatch("sovits_wn_add_split_f32", 8, 3, new[] { x, output, rs },
            VulkanCfmOps.Push(t, c), (total + 255) / 256);
    }

    public static void AddCond(VulkanGraphRecorder r, VulkanBufferSlice x, VulkanBufferSlice cond, uint t, uint c)
    {
        uint total = checked(t * c);
        r.Dispatch("sovits_add_cond_f32", 8, 2, new[] { x, cond },
            VulkanCfmOps.Push(t, c), (total + 255) / 256);
    }

    public static void SampleZ(VulkanGraphRecorder r, VulkanBufferSlice stats, VulkanBufferSlice z,
        uint frames, uint channels, float noiseScale, bool perFrameNoise, uint frameOffset,
        ulong seed = 0x5EED1234UL)
    {
        uint total = checked(frames * channels);
        r.Dispatch("sovits_sample_z_f32", 28, 2, new[] { stats, z },
            VulkanCfmOps.Push(
                frames,
                channels,
                VulkanCfmOps.F32Bits(noiseScale),
                perFrameNoise ? 1u : 0u,
                frameOffset,
                unchecked((uint)seed),
                unchecked((uint)(seed >> 32))),
            (total + 255) / 256);
    }
}

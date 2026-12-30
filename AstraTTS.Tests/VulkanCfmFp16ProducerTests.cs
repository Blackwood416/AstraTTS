using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using AstraTTS.Vulkan;
using Vortice.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Tests for fused FP16-output CFM DiT producer shaders (SPIR-V embedding, dispatch contracts,
    /// clamping, packHalf2x16 layout, and 64-row zero-padding parity vs F32 + PadF32ToFp16).
    /// </summary>
    [Collection("Vulkan")]
    public class VulkanCfmFp16ProducerTests
    {
        private static readonly string[] FusedFp16Shaders =
        {
            "cfm_layernorm_modulate_fp16",
            "cfm_layernorm_modulate_batch_fp16",
            "cfm_bias_gelu_fp16",
            "cfm_attention_fp16",
            "cfm_attention_q4_fp16",
            "cfm_attention_c8_fp16",
            "cfm_attention_batch_fp16",
            "cfm_attention_q4_batch_fp16",
            "cfm_attention_c8_batch_fp16",
        };

        private static VulkanContext? TryCreateContext()
        {
            try { return VulkanContext.Create(0, Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION") == "1"); }
            catch (Exception ex) when (ex is VulkanException || ex is DllNotFoundException || ex is TypeInitializationException)
            {
                Skip.If(true, "Vulkan context unavailable: " + ex.Message);
                return null;
            }
        }

        private static VulkanOperatorLibrary MakeOps(VulkanContext ctx, out VulkanPipelineCache cache, out string cachePath)
        {
            cachePath = Path.Combine(Path.GetTempPath(), $"astratts_vk_fp16prod_{Guid.NewGuid():N}.bin");
            cache = new VulkanPipelineCache(ctx, cachePath);
            return new VulkanOperatorLibrary(ctx, cache);
        }

        private static VulkanBuffer UploadFloats(VulkanContext ctx, float[] data)
        {
            var b = ctx.CreateBuffer((ulong)data.Length * 4UL, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            b.Upload(MemoryMarshal.AsBytes(data.AsSpan()));
            return b;
        }

        private static VulkanBuffer UploadUints(VulkanContext ctx, uint[] data)
        {
            var b = ctx.CreateBuffer((ulong)data.Length * 4UL, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            b.Upload(MemoryMarshal.AsBytes(data.AsSpan()));
            return b;
        }

        private static VulkanBuffer AllocSentinelU16(VulkanContext ctx, int halfCount)
        {
            var sentinel = new ushort[halfCount];
            Array.Fill(sentinel, (ushort)0xBEEF);
            var b = ctx.CreateBuffer((ulong)halfCount * 2UL, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            b.Upload(MemoryMarshal.AsBytes(sentinel.AsSpan()));
            return b;
        }

        private static ushort[] ReadU16(VulkanBuffer b, int halfCount)
        {
            var bytes = new byte[halfCount * 2];
            b.Download(bytes);
            return MemoryMarshal.Cast<byte, ushort>(bytes).ToArray();
        }

        private static float[] Rand(int n, int seed, float scale = 1.0f)
        {
            var rng = new Random(seed);
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
            return a;
        }

        private static void AssertFp16ExactAndTailZero(ushort[] expected, ushort[] actual, int validRows, int paddedRows, int cols, string what)
        {
            Assert.Equal(paddedRows * cols, expected.Length);
            Assert.Equal(paddedRows * cols, actual.Length);
            int validElems = validRows * cols;
            for (int i = 0; i < validElems; i++)
            {
                if (expected[i] == actual[i]) continue;

                // Different Vulkan drivers may contract the F32 GELU arithmetic differently (FMA vs
                // separate mul/add), which can flip a value sitting on an FP16 rounding boundary by
                // one ULP. Allow at most 1 ULP for valid elements; the padding tail below stays exact.
                ushort expAbs = (ushort)(expected[i] & 0x7FFF);
                ushort actAbs = (ushort)(actual[i] & 0x7FFF);
                bool bothZero = expAbs == 0 && actAbs == 0;
                bool sameSign = (expected[i] & 0x8000) == (actual[i] & 0x8000);
                int ulpDelta = Math.Abs(expAbs - actAbs);
                Assert.True(bothZero || (sameSign && ulpDelta <= 1),
                    $"{what}: FP16 mismatch at elem {i} (row {i / cols}, col {i % cols}): expected 0x{expected[i]:X4} ({BitConverter.UInt16BitsToHalf(expected[i])}), got 0x{actual[i]:X4} ({BitConverter.UInt16BitsToHalf(actual[i])}), ULP delta {ulpDelta}");
            }
            for (int i = validElems; i < actual.Length; i++)
            {
                Assert.True(actual[i] == 0,
                    $"{what}: non-zero padding tail at elem {i} (row {i / cols}, col {i % cols}): 0x{actual[i]:X4}");
            }
        }

        [Fact]
        public void AllFusedFp16ProducerShaders_AreEmbeddedAndValidSpirv()
        {
            foreach (string name in FusedFp16Shaders)
            {
                byte[] spv = VulkanShaderLibrary.Load(name);
                Assert.True(spv.Length >= 20 && (spv.Length & 3) == 0, $"{name}: invalid SPIR-V byte length {spv.Length}");
                uint magic = BinaryPrimitives.ReadUInt32LittleEndian(spv.AsSpan(0, 4));
                Assert.Equal(0x07230203u, magic);
            }
        }

        [Fact]
        public void VulkanCfmOps_Fp16DispatchWrappers_EmitExpectedShadersAndGridDims()
        {
            var dispatches = new List<(string Shader, uint PcSize, int Bindings, uint Gx, uint Gy, uint Gz)>();
            var rec = new VulkanGraphRecorder(
                supportsPushDescriptors: () => true,
                onBegin: () => { },
                onDispatch: (shader, pcSize, bindings, _, _, gx, gy, gz, _) =>
                    dispatches.Add((shader, pcSize, bindings, gx, gy, gz)),
                onEndAndWait: () => { });

            VulkanBufferSlice s = default;
            rec.Begin();
            VulkanCfmOps.CfmLayerNormModulateFp16(rec, s, s, s, s, rows: 73, mPadded: 128, eps: 1e-6f);
            VulkanCfmOps.CfmLayerNormModulateBatchFp16(rec, s, s, s, s, sumFrames: 46, mPadded: 64, batchSize: 2, modStride: 6144, shiftOff: 0, scaleOff: 1024, eps: 1e-6f);
            VulkanCfmOps.CfmBiasGeluFp16(rec, s, s, s, rows: 73, mPadded: 128);
            VulkanCfmOps.CfmAttentionFp16(rec, s, s, s, s, frames: 17, mPadded: 64, useSubgroupClustered: false);
            VulkanCfmOps.CfmAttentionFp16(rec, s, s, s, s, frames: 300, mPadded: 320, useSubgroupClustered: false);
            VulkanCfmOps.CfmAttentionFp16(rec, s, s, s, s, frames: 17, mPadded: 64, useSubgroupClustered: true);
            VulkanCfmOps.CfmAttentionBatchFp16(rec, s, s, s, s, s, maxFrames: 29, batchSize: 2, useSubgroupClustered: false);
            VulkanCfmOps.CfmAttentionBatchFp16(rec, s, s, s, s, s, maxFrames: 300, batchSize: 2, useSubgroupClustered: false);
            VulkanCfmOps.CfmAttentionBatchFp16(rec, s, s, s, s, s, maxFrames: 29, batchSize: 2, useSubgroupClustered: true);
            rec.EndAndWait();

            Assert.DoesNotContain(dispatches, d => d.Shader == "pad_f32_to_fp16");
            Assert.Equal(("cfm_layernorm_modulate_fp16", 8u, 4, 128u, 1u, 1u), dispatches[0]);
            Assert.Equal(("cfm_layernorm_modulate_batch_fp16", 24u, 4, 64u, 1u, 1u), dispatches[1]);
            Assert.Equal(("cfm_bias_gelu_fp16", 4u, 3, 128u, 1u, 1u), dispatches[2]);
            Assert.Equal(("cfm_attention_fp16", 4u, 4, 2u, 16u, 1u), dispatches[3]);
            Assert.Equal(("cfm_attention_q4_fp16", 4u, 4, 5u, 16u, 1u), dispatches[4]);
            Assert.Equal(("cfm_attention_c8_fp16", 4u, 4, 1u, 16u, 1u), dispatches[5]);
            Assert.Equal(("cfm_attention_batch_fp16", 0u, 5, 1u, 16u, 2u), dispatches[6]);
            Assert.Equal(("cfm_attention_q4_batch_fp16", 0u, 5, 5u, 16u, 2u), dispatches[7]);
            Assert.Equal(("cfm_attention_c8_batch_fp16", 0u, 5, 1u, 16u, 2u), dispatches[8]);

            Assert.Throws<ArgumentOutOfRangeException>(() => VulkanCfmOps.CfmBiasGeluFp16(rec, s, s, s, 65, 64));
            Assert.Throws<ArgumentOutOfRangeException>(() => VulkanCfmOps.CfmLayerNormModulateFp16(rec, s, s, s, s, 65, 64, 1e-6f));
            Assert.Throws<ArgumentOutOfRangeException>(() => VulkanCfmOps.CfmLayerNormModulateBatchFp16(rec, s, s, s, s, 65, 64, 2, 6144, 0, 1024, 1e-6f));
            Assert.Throws<ArgumentOutOfRangeException>(() => VulkanCfmOps.CfmAttentionFp16(rec, s, s, s, s, 17, 32));
        }

        [SkippableFact]
        public void CfmLayerNormModulateFp16_MatchesF32PlusPad_AndZeroesPaddingRows()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int cols = 1024;
                const float eps = 1e-6f;
                var rec = new VulkanGraphRecorder(ctx, ops);

                foreach (var (rows, mPadded) in new[] { (17, 64), (73, 128) })
                {
                    var x = Rand(rows * cols, 100 + rows, scale: 3.0f);
                    var shift = Rand(cols, 200 + rows, scale: 2.0f);
                    var scale = Rand(cols, 300 + rows, scale: 2.0f);
                    // Inject extreme values to verify [-65504, 65504] clamping matches pad_f32_to_fp16.
                    shift[0] = 90000f;
                    shift[1] = -90000f;
                    scale[2] = 100000f;

                    using var bX = UploadFloats(ctx, x);
                    using var bShift = UploadFloats(ctx, shift);
                    using var bScale = UploadFloats(ctx, scale);
                    using var bF32 = ctx.CreateBuffer((ulong)rows * cols * 4UL, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
                    using var bRefFp16 = AllocSentinelU16(ctx, mPadded * cols);
                    using var bFusedFp16 = AllocSentinelU16(ctx, mPadded * cols);

                    rec.Begin();
                    VulkanCfmOps.CfmLayerNormModulate(rec, new(bX, 0, bX.Size), new(bShift, 0, bShift.Size), new(bScale, 0, bScale.Size),
                        new(bF32, 0, bF32.Size), (uint)rows, eps);
                    VulkanCfmOps.PadF32ToFp16(rec, new(bF32, 0, bF32.Size), new(bRefFp16, 0, bRefFp16.Size),
                        (uint)rows, cols, (uint)mPadded, cols);
                    VulkanCfmOps.CfmLayerNormModulateFp16(rec, new(bX, 0, bX.Size), new(bShift, 0, bShift.Size), new(bScale, 0, bScale.Size),
                        new(bFusedFp16, 0, bFusedFp16.Size), (uint)rows, (uint)mPadded, eps);
                    rec.EndAndWait();

                    AssertFp16ExactAndTailZero(ReadU16(bRefFp16, mPadded * cols), ReadU16(bFusedFp16, mPadded * cols),
                        rows, mPadded, cols, $"CfmLayerNormModulateFp16(rows={rows},mPadded={mPadded})");
                }
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void CfmLayerNormModulateBatchFp16_MatchesF32PlusPad_AndZeroesPaddingRows()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int cols = 1024;
                const uint modStride = 6u * cols;
                const float eps = 1e-6f;
                int f0 = 17, f1 = 29;
                int sum = f0 + f1; // 46 (non-64-aligned)
                int mPadded = 64;

                var x = Rand(sum * cols, 401, scale: 3.0f);
                var mod = Rand((int)(2 * modStride), 402, scale: 2.0f);
                mod[0] = 85000f;
                mod[modStride + 1] = -85000f;
                uint[] meta = { 0u, (uint)f0, 0u, 0u, (uint)f0, (uint)f1, 1u, 0u };

                using var bX = UploadFloats(ctx, x);
                using var bMod = UploadFloats(ctx, mod);
                using var bMeta = UploadUints(ctx, meta);
                using var bF32 = ctx.CreateBuffer((ulong)sum * cols * 4UL, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
                using var bRefFp16 = AllocSentinelU16(ctx, mPadded * cols);
                using var bFusedFp16 = AllocSentinelU16(ctx, mPadded * cols);

                var rec = new VulkanGraphRecorder(ctx, ops);
                rec.Begin();
                VulkanCfmOps.CfmLayerNormModulateBatch(rec, new(bX, 0, bX.Size), new(bMod, 0, bMod.Size), new(bMeta, 0, bMeta.Size),
                    new(bF32, 0, bF32.Size), (uint)sum, 2u, modStride, 0u, cols, eps);
                VulkanCfmOps.PadF32ToFp16(rec, new(bF32, 0, bF32.Size), new(bRefFp16, 0, bRefFp16.Size),
                    (uint)sum, cols, (uint)mPadded, cols);
                VulkanCfmOps.CfmLayerNormModulateBatchFp16(rec, new(bX, 0, bX.Size), new(bMod, 0, bMod.Size), new(bMeta, 0, bMeta.Size),
                    new(bFusedFp16, 0, bFusedFp16.Size), (uint)sum, (uint)mPadded, 2u, modStride, 0u, cols, eps);
                rec.EndAndWait();

                AssertFp16ExactAndTailZero(ReadU16(bRefFp16, mPadded * cols), ReadU16(bFusedFp16, mPadded * cols),
                    sum, mPadded, cols, "CfmLayerNormModulateBatchFp16");
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void CfmBiasGeluFp16_MatchesF32PlusPad_AndZeroesPaddingRows()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int cols = 2048;
                const int rows = 19;
                const int mPadded = 64;

                var x = Rand(rows * cols, 501, scale: 4.0f);
                var bias = Rand(cols, 502, scale: 2.0f);
                x[0] = 100000f;
                x[1] = -100000f;
                x[256 * 4] = 80000f;

                using var bX = UploadFloats(ctx, x);
                using var bBias = UploadFloats(ctx, bias);
                using var bF32 = ctx.CreateBuffer((ulong)rows * cols * 4UL, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
                using var bRefFp16 = AllocSentinelU16(ctx, mPadded * cols);
                using var bFusedFp16 = AllocSentinelU16(ctx, mPadded * cols);

                var rec = new VulkanGraphRecorder(ctx, ops);
                rec.Begin();
                VulkanCfmOps.CfmBiasGeluF32(rec, new(bX, 0, bX.Size), new(bBias, 0, bBias.Size),
                    new(bF32, 0, bF32.Size), (uint)rows);
                VulkanCfmOps.PadF32ToFp16(rec, new(bF32, 0, bF32.Size), new(bRefFp16, 0, bRefFp16.Size),
                    (uint)rows, cols, (uint)mPadded, cols);
                VulkanCfmOps.CfmBiasGeluFp16(rec, new(bX, 0, bX.Size), new(bBias, 0, bBias.Size),
                    new(bFusedFp16, 0, bFusedFp16.Size), (uint)rows, (uint)mPadded);
                rec.EndAndWait();

                AssertFp16ExactAndTailZero(ReadU16(bRefFp16, mPadded * cols), ReadU16(bFusedFp16, mPadded * cols),
                    rows, mPadded, cols, "CfmBiasGeluFp16");
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void CfmAttentionFp16_MatchesF32PlusPad_AndZeroesPaddingRows()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            var info = ctx.DeviceInfo;
            bool canC8 = info.SubgroupSize >= 8 && (info.SubgroupSize % 8) == 0
                && info.HasSubgroupClustered && info.MaxComputeWorkGroupInvocations >= 256;
            bool canSg32 = info.SubgroupSize == 32 && info.MaxComputeWorkGroupInvocations >= 512;
            Skip.If(!canC8 && !canSg32, $"Neither subgroupSize==32 nor clustered subgroup available (sg={info.SubgroupSize}, clustered={info.HasSubgroupClustered})");

            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int cols = 1024;
                var rec = new VulkanGraphRecorder(ctx, ops);

                void RunCase(int frames, int mPadded, bool clustered, string label)
                {
                    var q = Rand(frames * cols, 601 + frames, scale: 1.5f);
                    var k = Rand(frames * cols, 602 + frames, scale: 1.5f);
                    var v = Rand(frames * cols, 603 + frames, scale: 2.0f);
                    v[0] = 90000f;
                    v[1] = -90000f;

                    using var bQ = UploadFloats(ctx, q);
                    using var bK = UploadFloats(ctx, k);
                    using var bV = UploadFloats(ctx, v);
                    using var bF32 = ctx.CreateBuffer((ulong)frames * cols * 4UL, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
                    using var bRefFp16 = AllocSentinelU16(ctx, mPadded * cols);
                    using var bFusedFp16 = AllocSentinelU16(ctx, mPadded * cols);

                    rec.Begin();
                    VulkanCfmOps.CfmAttention(rec, new(bQ, 0, bQ.Size), new(bK, 0, bK.Size), new(bV, 0, bV.Size),
                        new(bF32, 0, bF32.Size), (uint)frames, useSubgroup32: canSg32, useSubgroupClustered: clustered);
                    VulkanCfmOps.PadF32ToFp16(rec, new(bF32, 0, bF32.Size), new(bRefFp16, 0, bRefFp16.Size),
                        (uint)frames, cols, (uint)mPadded, cols);
                    VulkanCfmOps.CfmAttentionFp16(rec, new(bQ, 0, bQ.Size), new(bK, 0, bK.Size), new(bV, 0, bV.Size),
                        new(bFusedFp16, 0, bFusedFp16.Size), (uint)frames, (uint)mPadded, useSubgroupClustered: clustered);
                    rec.EndAndWait();

                    AssertFp16ExactAndTailZero(ReadU16(bRefFp16, mPadded * cols), ReadU16(bFusedFp16, mPadded * cols),
                        frames, mPadded, cols, label);
                }

                if (canC8)
                {
                    RunCase(17, 64, clustered: true, "cfm_attention_c8_fp16(T=17)");
                    RunCase(73, 128, clustered: true, "cfm_attention_c8_fp16(T=73)");
                }
                if (canSg32)
                {
                    RunCase(17, 64, clustered: false, "cfm_attention_fp16(T=17)");
                    RunCase(273, 320, clustered: false, "cfm_attention_q4_fp16(T=273)");
                }
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void CfmAttentionBatchFp16_MatchesF32PlusPad_AndPreservesPreClearedTail()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            var info = ctx.DeviceInfo;
            bool canC8 = info.SubgroupSize >= 8 && (info.SubgroupSize % 8) == 0
                && info.HasSubgroupClustered && info.MaxComputeWorkGroupInvocations >= 256;
            bool canSg32 = info.SubgroupSize == 32 && info.MaxComputeWorkGroupInvocations >= 512;
            Skip.If(!canC8 && !canSg32, $"Neither subgroupSize==32 nor clustered subgroup available (sg={info.SubgroupSize}, clustered={info.HasSubgroupClustered})");

            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int cols = 1024;
                var rec = new VulkanGraphRecorder(ctx, ops);

                void RunBatchCase(int f0, int f1, bool clustered, string label)
                {
                    int sum = f0 + f1;
                    int maxF = Math.Max(f0, f1);
                    int mPadded = (sum + 63) & ~63;

                    var q = Rand(sum * cols, 701 + sum, scale: 1.5f);
                    var k = Rand(sum * cols, 702 + sum, scale: 1.5f);
                    var v = Rand(sum * cols, 703 + sum, scale: 2.0f);
                    v[0] = 90000f;
                    v[f0 * cols + 1] = -90000f;
                    uint[] meta = { 0u, (uint)f0, 0u, 0u, (uint)f0, (uint)f1, 1u, 0u };

                    using var bQ = UploadFloats(ctx, q);
                    using var bK = UploadFloats(ctx, k);
                    using var bV = UploadFloats(ctx, v);
                    using var bMeta = UploadUints(ctx, meta);
                    using var bF32 = ctx.CreateBuffer((ulong)sum * cols * 4UL, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
                    using var bRefFp16 = AllocSentinelU16(ctx, mPadded * cols);
                    using var bFusedFp16 = AllocSentinelU16(ctx, mPadded * cols);

                    rec.Begin();
                    if (mPadded > sum)
                    {
                        ulong tailOffset = (ulong)sum * cols * 2UL;
                        ulong tailBytes = (ulong)(mPadded - sum) * cols * 2UL;
                        ctx.DeviceApi.vkCmdFillBuffer(ctx.CommandBuffer, bFusedFp16.Buffer, tailOffset, tailBytes, 0u);
                        ctx.MemoryBarrier(VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
                            VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite);
                    }
                    VulkanCfmOps.CfmAttentionBatch(rec, new(bQ, 0, bQ.Size), new(bK, 0, bK.Size), new(bV, 0, bV.Size),
                        new(bF32, 0, bF32.Size), new(bMeta, 0, bMeta.Size), (uint)maxF, 2u, useSubgroup32: canSg32, useSubgroupClustered: clustered);
                    VulkanCfmOps.PadF32ToFp16(rec, new(bF32, 0, bF32.Size), new(bRefFp16, 0, bRefFp16.Size),
                        (uint)sum, cols, (uint)mPadded, cols);
                    VulkanCfmOps.CfmAttentionBatchFp16(rec, new(bQ, 0, bQ.Size), new(bK, 0, bK.Size), new(bV, 0, bV.Size),
                        new(bFusedFp16, 0, bFusedFp16.Size), new(bMeta, 0, bMeta.Size), (uint)maxF, 2u, useSubgroupClustered: clustered);
                    rec.EndAndWait();

                    AssertFp16ExactAndTailZero(ReadU16(bRefFp16, mPadded * cols), ReadU16(bFusedFp16, mPadded * cols),
                        sum, mPadded, cols, label);
                }

                if (canC8)
                    RunBatchCase(17, 29, clustered: true, "cfm_attention_c8_batch_fp16");
                if (canSg32)
                {
                    RunBatchCase(17, 29, clustered: false, "cfm_attention_batch_fp16");
                    RunBatchCase(260, 17, clustered: false, "cfm_attention_q4_batch_fp16");
                }
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }
    }
}

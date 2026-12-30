using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Tests for batched staging ring weight uploads, VulkanArena.Trim workspace shrinking,
    /// and synthetic VulkanV5Vocoder outlier workspace trimming.
    /// </summary>
    [Collection("Vulkan")]
    public class VulkanStagingUploadAndTrimTests
    {
        private static VulkanRuntime? TryCreateRuntime()
        {
            try
            {
                bool validation = Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION") == "1";
                return VulkanRuntime.Create(0, validation);
            }
            catch (Exception ex) when (ex is VulkanException || ex is DllNotFoundException || ex is TypeInitializationException)
            {
                Skip.If(true, "Vulkan runtime unavailable: " + ex.Message);
                return null;
            }
        }

        [SkippableFact]
        public void VulkanArenaUploadBatch_PacksMultipleTensors_IntoCappedStagingChunks_AndMatchesByteExact()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            var ctx = runtime.Context;
            using var arena = new VulkanArena(ctx, "test_batched_weights", preserveOnGrow: true, initialCapacity: 256UL << 10);

            const ulong stagingCap = 16UL << 10; // 16 KiB staging cap
            var rng = new Random(1234);
            var expected = new List<(VulkanBufferSlice Slice, byte[] Data)>();

            long submitsBefore = ctx.SubmitCount;
            using (var batch = arena.BeginUploadBatch(stagingCap))
            {
                // Stage 40 small tensors + 1 large tensor exceeding the 16 KiB staging cap.
                for (int i = 0; i < 40; i++)
                {
                    int len = 512 + (i % 7) * 256;
                    var bytes = new byte[len];
                    rng.NextBytes(bytes);
                    expected.Add((batch.Stage(bytes), bytes));
                }

                var oversized = new byte[40 * 1024]; // 40 KiB > 16 KiB cap
                rng.NextBytes(oversized);
                expected.Add((batch.Stage(oversized), oversized));

                batch.Flush();

                Assert.Equal(stagingCap, batch.StagingCapacity);
                Assert.True(batch.FlushCount >= 4 && batch.FlushCount < 10,
                    $"Expected small batched flush count in [4, 10), got {batch.FlushCount}");
                Assert.Equal(batch.FlushCount, ctx.SubmitCount - submitsBefore);
            }

            // Download every staged slice and verify bit-for-bit equality.
            foreach (var (slice, data) in expected)
            {
                var actual = new byte[data.Length];
                slice.Buffer.Download(actual, slice.Offset);
                Assert.Equal(data, actual);
            }
        }

        [SkippableFact]
        public void VulkanArenaUploadBatch_FlushesBeforeArenaGrowth_PreservingPreviouslyStagedWeights()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            var ctx = runtime.Context;
            // Small initial capacity so staging triggers PreserveOnGrow reallocation mid-batch.
            using var arena = new VulkanArena(ctx, "test_grow_weights", preserveOnGrow: true, initialCapacity: 4096UL);

            var rng = new Random(5678);
            var payloads = new List<(ulong Offset, byte[] Data)>();

            using (var batch = arena.BeginUploadBatch(64UL << 10))
            {
                for (int i = 0; i < 8; i++)
                {
                    var bytes = new byte[2048];
                    rng.NextBytes(bytes);
                    var slice = batch.Stage(bytes);
                    payloads.Add((slice.Offset, bytes));
                }
                batch.Flush();
                Assert.True(arena.Capacity > 4096UL);
            }

            Assert.NotNull(arena.Buffer);
            foreach (var (offset, data) in payloads)
            {
                var actual = new byte[data.Length];
                arena.Buffer!.Download(actual, offset);
                Assert.Equal(data, actual);
            }
        }

        [SkippableFact]
        public void VulkanArena_Trim_ShrinksNonPersistentArena_AndRefusesPersistentArena()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            var ctx = runtime.Context;

            using var persistent = new VulkanArena(ctx, "persistent_weights", preserveOnGrow: true, initialCapacity: 4UL << 20);
            ulong persistentCap = persistent.Capacity;
            Assert.True(persistentCap >= (4UL << 20));
            Assert.Throws<InvalidOperationException>(() => persistent.Trim(1UL << 20));
            Assert.Equal(persistentCap, persistent.Capacity);

            using var workspace = new VulkanArena(ctx, "transient_workspace", preserveOnGrow: false);
            workspace.Allocate(10UL << 20); // grows to >= 10 MiB
            ulong peakCap = workspace.Capacity;
            Assert.True(peakCap >= (10UL << 20));

            // Below high-water threshold => no-op.
            Assert.False(workspace.Trim(2UL << 20, highWaterThreshold: peakCap + (1UL << 20)));
            Assert.Equal(peakCap, workspace.Capacity);

            // Above high-water threshold => shrinks to target and resets Used to 0.
            Assert.True(workspace.Trim(2UL << 20, highWaterThreshold: 4UL << 20));
            Assert.Equal(2UL << 20, workspace.Capacity);
            Assert.Equal(0UL, workspace.Used);

            // Subsequent allocation + round-trip works cleanly on the trimmed buffer.
            var slice = workspace.Allocate(1024);
            var payload = new byte[1024];
            new Random(99).NextBytes(payload);
            workspace.Upload(slice, payload);
            var readback = new byte[1024];
            slice.Buffer.Download(readback, slice.Offset);
            Assert.Equal(payload, readback);

            // Trim(0) releases backing buffer completely.
            Assert.True(workspace.Trim(0));
            Assert.Equal(0UL, workspace.Capacity);
            Assert.Null(workspace.Buffer);
            Assert.False(workspace.Trim(0));
        }

        [SkippableFact]
        public void VulkanV5Vocoder_BatchedLoad_AndOutlierWorkspaceTrim_ShrinksVramAndProducesIdenticalAudio()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_vocoder_trim_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            try
            {
                string weightsPath = SyntheticSafetensorsBuilder.WriteV5Vocoder(tempDir, seed: 2026);
                long submitsBeforeLoad = runtime.Context.SubmitCount;

                using var vocoder = VulkanV5Vocoder.Load(weightsPath, runtime);
                long loadSubmits = runtime.Context.SubmitCount - submitsBeforeLoad;

                // 194 weight tensors must be uploaded in a small fixed batch count (< 10), not 194 submits.
                Assert.True(loadSubmits >= 1 && loadSubmits < 10,
                    $"Expected batched vocoder weight load to issue < 10 queue submissions, got {loadSubmits}");
                Assert.True(vocoder.DeviceWeightBytes > 0);

                // Baseline short synthesis (2 frames).
                const int shortFrames = 2;
                var rng = new Random(77);
                var shortMel = new float[100 * shortFrames];
                for (int i = 0; i < shortMel.Length; i++)
                    shortMel[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

                float[] baselineAudio = vocoder.Synthesize(shortMel, shortFrames);
                Assert.Equal(shortFrames * 480, baselineAudio.Length);
                long baselineWsBytes = vocoder.DeviceWorkspaceBytes;
                Assert.True(baselineWsBytes > 0);

                // Configure a test-sized high-water threshold so a 16-frame outlier triggers auto-trim,
                // first verifying workspace growth when threshold is high.
                vocoder.WorkspaceHighWaterThresholdBytes = 256UL << 20;
                const int outlierFrames = 16;
                var outlierMel = new float[100 * outlierFrames];
                for (int i = 0; i < outlierMel.Length; i++)
                    outlierMel[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

                _ = vocoder.Synthesize(outlierMel, outlierFrames);
                long peakWsBytes = vocoder.DeviceWorkspaceBytes;
                Assert.True(peakWsBytes > baselineWsBytes,
                    $"Expected outlier utterance workspace ({peakWsBytes}) > baseline ({baselineWsBytes})");

                // Enable automatic outlier trim and verify workspace shrinks after next outlier call.
                vocoder.WorkspaceTrimTargetBytes = (ulong)baselineWsBytes;
                vocoder.WorkspaceHighWaterThresholdBytes = (ulong)baselineWsBytes;
                _ = vocoder.Synthesize(outlierMel, outlierFrames);
                long trimmedWsBytes = vocoder.DeviceWorkspaceBytes;
                Assert.True(trimmedWsBytes < peakWsBytes,
                    $"Expected auto-trimmed workspace ({trimmedWsBytes}) < peak ({peakWsBytes})");

                // Subsequent synthesis after auto-trim must produce identical audio.
                float[] audioAfterAutoTrim = vocoder.Synthesize(shortMel, shortFrames);
                Assert.Equal(baselineAudio, audioAfterAutoTrim);

                // Explicit idle trim to 0 releases workspace VRAM completely, and subsequent synthesis still matches.
                Assert.True(vocoder.TrimWorkspace(0));
                Assert.Equal(0L, vocoder.DeviceWorkspaceBytes);
                float[] audioAfterIdleTrim = vocoder.Synthesize(shortMel, shortFrames);
                Assert.Equal(baselineAudio, audioAfterIdleTrim);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanBuffer_Dispose_ConcurrentCalls_AreAtomicAndIdempotent()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            var ctx = runtime.Context;
            for (int iter = 0; iter < 32; iter++)
            {
                var buffer = ctx.CreateBuffer(
                    4096,
                    Vortice.Vulkan.VkBufferUsageFlags.StorageBuffer | Vortice.Vulkan.VkBufferUsageFlags.TransferDst,
                    Vortice.Vulkan.VkMemoryPropertyFlags.DeviceLocal);

                using var startBarrier = new ManualResetEventSlim(false);
                var workers = Enumerable.Range(0, 8).Select(_ => Task.Factory.StartNew(() =>
                {
                    startBarrier.Wait();
                    buffer.Dispose();
                }, TaskCreationOptions.LongRunning)).ToArray();

                startBarrier.Set();
                Task.WaitAll(workers);

                // Subsequent dispose must also remain a safe no-op.
                buffer.Dispose();
            }
        }
    }
}

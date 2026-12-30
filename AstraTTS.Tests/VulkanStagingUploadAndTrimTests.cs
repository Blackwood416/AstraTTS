using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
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
        public void VulkanArena_EnsureCapacity_UsesBoundedStepGrowthAbove64MiB_ForNonPersistentWorkspace()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            using var workspace = new VulkanArena(runtime.Context, "step_growth_workspace", preserveOnGrow: false);

            // Below 64 MiB: grows normally up to 64 MiB.
            workspace.EnsureCapacity(63UL << 20);
            Assert.Equal(64UL << 20, workspace.Capacity);

            // Just above 64 MiB (65 MiB + 1 MiB headroom = 66 MiB) -> 80 MiB (64 + 16 MiB), not 128 MiB.
            workspace.EnsureCapacity(65UL << 20);
            Assert.Equal(80UL << 20, workspace.Capacity);

            // Above 128 MiB (129 MiB + 1 MiB headroom = 130 MiB) -> 144 MiB (128 + 16 MiB), not 256 MiB.
            workspace.EnsureCapacity(129UL << 20);
            Assert.Equal(144UL << 20, workspace.Capacity);

            // SoVITS 310-code (620-frame) 5-slice workspace (~184 MiB) -> 192 MiB, not 256 MiB.
            workspace.EnsureCapacity(184UL << 20);
            Assert.Equal(192UL << 20, workspace.Capacity);

            // Explicit Trim(0) still releases 100% of VRAM.
            Assert.True(workspace.Trim(0));
            Assert.Equal(0UL, workspace.Capacity);
            Assert.Null(workspace.Buffer);
        }

        [SkippableFact]
        public void VulkanV5Vocoder_FiveSliceScratch_AndHystereticTrim_AvoidsReallocationsAndMatchesCpu()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_vocoder_hyst_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            try
            {
                string weightsPath = SyntheticSafetensorsBuilder.WriteV5Vocoder(tempDir, seed: 2027);
                using var vocoder = VulkanV5Vocoder.Load(weightsPath, runtime);
                var cpuVocoder = SafetensorsV5Vocoder.Load(weightsPath);

                // Verify 613-frame (~6.1s) workspace fits in 96 MiB (5 slices, 28.6% smaller than 7 slices)
                // and does not reallocate on repeated warmups.
                static ulong Align256(ulong v) => (v + 255UL) & ~255UL;
                const int longFrames = 613;
                ulong expected613Used =
                    Align256((ulong)(longFrames * 100) * 4UL) +
                    5UL * Align256((ulong)(longFrames * 480 * 16) * 4UL) +
                    (ulong)(longFrames * 480) * 4UL;
                vocoder.Warmup(longFrames);
                Assert.Equal(expected613Used, vocoder.WorkspaceUsedBytes);
                Assert.Equal(96UL << 20, vocoder.WorkspaceCapacityBytes);
                Assert.True(vocoder.WorkspaceCapacityBytes <= vocoder.WorkspaceHighWaterThresholdBytes);
                int allocsAfter613 = vocoder.WorkspaceAllocationCount;
                vocoder.Warmup(longFrames);
                Assert.Equal(allocsAfter613, vocoder.WorkspaceAllocationCount);
                Assert.True(vocoder.TrimWorkspace(0));
                Assert.Equal(0L, vocoder.DeviceWorkspaceBytes);

                // Verify CPU parity with 5-slice workspace on short synthesis.
                const int shortFrames = 2;
                var rng = new Random(88);
                var shortMel = new float[100 * shortFrames];
                for (int i = 0; i < shortMel.Length; i++)
                    shortMel[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

                float[] cpuShort = cpuVocoder.Synthesize(shortMel, shortFrames);
                float[] vkShort = vocoder.Synthesize(shortMel, shortFrames);
                Assert.Equal(cpuShort.Length, vkShort.Length);
                double maxAbs = 0;
                for (int i = 0; i < cpuShort.Length; i++)
                    maxAbs = Math.Max(maxAbs, Math.Abs(cpuShort[i] - vkShort[i]));
                Assert.True(maxAbs < 1e-3, $"Vocoder CPU/Vulkan drift too high: {maxAbs:E3}");

                ulong baselineCap = vocoder.WorkspaceCapacityBytes;

                // Configure hysteretic trim: threshold = baselineCap, outlier ceiling = 8x baselineCap,
                // hysteresis window = 3 consecutive below-threshold calls.
                vocoder.WorkspaceTrimTargetBytes = baselineCap;
                vocoder.WorkspaceHighWaterThresholdBytes = baselineCap;
                vocoder.WorkspaceOutlierCeilingBytes = baselineCap * 8;
                vocoder.WorkspaceTrimHysteresisCalls = 3;

                const int mediumFrames = 12;
                var mediumMel = new float[100 * mediumFrames];
                for (int i = 0; i < mediumMel.Length; i++)
                    mediumMel[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

                // First medium call grows workspace; repeated medium calls trigger ZERO reallocations.
                _ = vocoder.Synthesize(mediumMel, mediumFrames);
                ulong peakCap = vocoder.WorkspaceCapacityBytes;
                Assert.True(peakCap > baselineCap);
                int allocsAtPeak = vocoder.WorkspaceAllocationCount;

                for (int i = 0; i < 3; i++)
                {
                    _ = vocoder.Synthesize(mediumMel, mediumFrames);
                    Assert.Equal(allocsAtPeak, vocoder.WorkspaceAllocationCount);
                    Assert.Equal(peakCap, vocoder.WorkspaceCapacityBytes);
                }

                // 2 short calls (< hysteresis window of 3) must NOT shrink yet.
                _ = vocoder.Synthesize(shortMel, shortFrames);
                _ = vocoder.Synthesize(shortMel, shortFrames);
                Assert.Equal(peakCap, vocoder.WorkspaceCapacityBytes);
                Assert.Equal(allocsAtPeak, vocoder.WorkspaceAllocationCount);

                // An above-threshold call resets the below-threshold streak.
                _ = vocoder.Synthesize(mediumMel, mediumFrames);
                Assert.Equal(peakCap, vocoder.WorkspaceCapacityBytes);
                _ = vocoder.Synthesize(shortMel, shortFrames);
                _ = vocoder.Synthesize(shortMel, shortFrames);
                Assert.Equal(peakCap, vocoder.WorkspaceCapacityBytes);

                // 3rd consecutive below-threshold call shrinks back to target capacity.
                float[] shrunkAudio = vocoder.Synthesize(shortMel, shortFrames);
                Assert.Equal(baselineCap, vocoder.WorkspaceCapacityBytes);
                Assert.Equal(vkShort, shrunkAudio);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanSovits_FiveSliceScratch_AndHystereticTrim_AvoidsReallocationsAndMatchesCpu()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_sovits_hyst_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            try
            {
                string weightsPath = SyntheticSafetensorsBuilder.WriteSovits(tempDir, seed: 2028);
                using var sovits = VulkanSovits.Load(weightsPath, runtime);
                var cpuSovits = SafetensorsSovits.Load(weightsPath);

                var rng = new Random(91);
                var phones = new long[] { 1, 2, 3, 4 };
                var spec = new float[1025 * 8];
                for (int i = 0; i < spec.Length; i++) spec[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                var sv = new float[20480];
                for (int i = 0; i < sv.Length; i++) sv[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

                var shortCodes = new long[] { 5 };
                var mediumCodes = new long[] { 5, 10, 15 };

                // Verify CPU parity and 5-slice Phase 2 workspace sizing.
                float[] cpuAudio = cpuSovits.Synthesize(shortCodes, phones, spec, 8, sv, 0f);
                float[] vkAudio = sovits.Synthesize(shortCodes, phones, spec, 8, sv, 0f);
                Assert.Equal(cpuAudio.Length, vkAudio.Length);
                double maxAbs = 0;
                for (int i = 0; i < cpuAudio.Length; i++)
                    maxAbs = Math.Max(maxAbs, Math.Abs(cpuAudio[i] - vkAudio[i]));
                Assert.True(maxAbs < 5e-3, $"SoVITS CPU/Vulkan drift too high: {maxAbs:E3}");

                // Phase 2 for shortCodes (winFrames=2): maxLen = 2 * 640 * 24 = 30,720 floats;
                // 5 slices instead of 7 saves 2 * 120 KiB = 240 KiB.
                static ulong Align256(ulong v) => (v + 255UL) & ~255UL;
                ulong maxLenShort = 2UL * 640UL * 24UL;
                ulong sevenSliceLowerBound = 7UL * Align256(maxLenShort * 4UL);
                Assert.True(sovits.LastDecodeWorkspaceBytes < sevenSliceLowerBound,
                    $"Expected 5-slice SoVITS workspace ({sovits.LastDecodeWorkspaceBytes}) < 7-slice lower bound ({sevenSliceLowerBound})");

                ulong baselineCap = sovits.WorkspaceCapacityBytes;
                sovits.WorkspaceTrimTargetBytes = baselineCap;
                sovits.WorkspaceHighWaterThresholdBytes = baselineCap;
                sovits.WorkspaceOutlierCeilingBytes = baselineCap * 8;
                sovits.WorkspaceTrimHysteresisCalls = 3;

                // First medium call grows workspace; repeated medium calls trigger ZERO reallocations.
                _ = sovits.Synthesize(mediumCodes, phones, spec, 8, sv, 0f);
                ulong peakCap = sovits.WorkspaceCapacityBytes;
                Assert.True(peakCap > baselineCap);
                int allocsAtPeak = sovits.WorkspaceAllocationCount;

                for (int i = 0; i < 2; i++)
                {
                    _ = sovits.Synthesize(mediumCodes, phones, spec, 8, sv, 0f);
                    Assert.Equal(allocsAtPeak, sovits.WorkspaceAllocationCount);
                    Assert.Equal(peakCap, sovits.WorkspaceCapacityBytes);
                }

                // 2 short calls do not trim; 3rd consecutive short call trims back to baselineCap.
                _ = sovits.Synthesize(shortCodes, phones, spec, 8, sv, 0f);
                _ = sovits.Synthesize(shortCodes, phones, spec, 8, sv, 0f);
                Assert.Equal(peakCap, sovits.WorkspaceCapacityBytes);
                float[] audioAfterShrink = sovits.Synthesize(shortCodes, phones, spec, 8, sv, 0f);
                Assert.Equal(baselineCap, sovits.WorkspaceCapacityBytes);
                Assert.Equal(vkAudio, audioAfterShrink);

                // Explicit TrimWorkspace(0) releases 100% of VRAM.
                Assert.True(sovits.TrimWorkspace(0));
                Assert.Equal(0L, sovits.DeviceWorkspaceBytes);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanModels_ConcurrentSynthesizeAndTrimWorkspace_NoDisposedBufferOrDeadlock()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_trim_race_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            try
            {
                string vocoderPath = SyntheticSafetensorsBuilder.WriteV5Vocoder(tempDir, seed: 2029);
                using var vocoder = VulkanV5Vocoder.Load(vocoderPath, runtime);

                const int frames = 4;
                var rng = new Random(101);
                var mel = new float[100 * frames];
                for (int i = 0; i < mel.Length; i++) mel[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                float[] baseline = vocoder.Synthesize(mel, frames);

                using var stop = new CancellationTokenSource();
                var trimmerTask = Task.Factory.StartNew(() =>
                {
                    int iter = 0;
                    while (!stop.IsCancellationRequested)
                    {
                        if ((iter++ & 1) == 0)
                            vocoder.TrimWorkspace(0);
                        else
                            vocoder.TryTrimWorkspace(0);
                        Thread.Yield();
                    }
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

                try
                {
                    for (int i = 0; i < 15; i++)
                    {
                        float[] actual = vocoder.Synthesize(mel, frames);
                        Assert.Equal(baseline, actual);
                    }
                }
                finally
                {
                    stop.Cancel();
                }

                Assert.True(trimmerTask.Wait(TimeSpan.FromSeconds(10)), "Concurrent vocoder trim task deadlocked");
                Assert.True(vocoder.TryTrimWorkspace(0) || vocoder.DeviceWorkspaceBytes == 0);
                Assert.Equal(0L, vocoder.DeviceWorkspaceBytes);

                // Also stress-test VulkanSovits with concurrent Synthesize + TrimWorkspace(0) / TryTrimWorkspace(0).
                string sovitsPath = SyntheticSafetensorsBuilder.WriteSovits(tempDir, seed: 2030);
                using var sovits = VulkanSovits.Load(sovitsPath, runtime);

                var phones = new long[] { 1, 2, 3, 4 };
                var spec = new float[1025 * 8];
                for (int i = 0; i < spec.Length; i++) spec[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                var sv = new float[20480];
                for (int i = 0; i < sv.Length; i++) sv[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
                var codes = new long[] { 5, 10 };
                float[] sovitsBaseline = sovits.Synthesize(codes, phones, spec, 8, sv, 0f);

                using var stopSovits = new CancellationTokenSource();
                var sovitsTrimmerTask = Task.Factory.StartNew(() =>
                {
                    int iter = 0;
                    while (!stopSovits.IsCancellationRequested)
                    {
                        if ((iter++ & 1) == 0)
                            sovits.TrimWorkspace(0);
                        else
                            sovits.TryTrimWorkspace(0);
                        Thread.Yield();
                    }
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

                try
                {
                    for (int i = 0; i < 8; i++)
                    {
                        float[] actual = sovits.Synthesize(codes, phones, spec, 8, sv, 0f);
                        Assert.Equal(sovitsBaseline, actual);
                    }
                }
                finally
                {
                    stopSovits.Cancel();
                }

                Assert.True(sovitsTrimmerTask.Wait(TimeSpan.FromSeconds(10)), "Concurrent SoVITS trim task deadlocked");
                Assert.True(sovits.TryTrimWorkspace(0) || sovits.DeviceWorkspaceBytes == 0);
                Assert.Equal(0L, sovits.DeviceWorkspaceBytes);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        private sealed class TrimRaceFakeEngine : ITtsEngine
        {
            private readonly Action? _onTrim;
            private int _trimCalls;
            public int TrimCalls => Volatile.Read(ref _trimCalls);
            public int SamplingRate => 32000;

            public TrimRaceFakeEngine(Action? onTrim = null) => _onTrim = onTrim;

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = 32000 });
            public async IAsyncEnumerable<float[]> PredictStreamAsync(string text, TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new[] { 0.1f };
            }
            public bool TrimIdleResources()
            {
                Interlocked.Increment(ref _trimCalls);
                _onTrim?.Invoke();
                return true;
            }
            public void Dispose() { }
        }

        [Fact]
        public async Task TtsEnginePool_TrimIdleResources_AbortsWhenNewLeaseAcquiredMidTrim()
        {
            var config = new TTSConfig
            {
                PoolCapacity = 2,
                ReuseMemory = false,
            };

            var engines = new List<TrimRaceFakeEngine>();
            TtsEnginePool? pool = null;
            EngineLease? acquiredLease = null;

            pool = new TtsEnginePool(config, _ =>
            {
                int idx = engines.Count;
                var eng = new TrimRaceFakeEngine(() =>
                {
                    if (idx == 0 && acquiredLease == null)
                    {
                        // Simulate a new request acquiring a lease while background trim is in progress.
                        acquiredLease = pool!.LeaseAsync().GetAwaiter().GetResult();
                    }
                });
                engines.Add(eng);
                return eng;
            });

            try
            {
                await pool.InitializeAsync();
                Assert.Equal(2, engines.Count);

                // Engine 0 trims and triggers a concurrent lease; Engine 1 must be skipped due to generation change.
                bool trimmed = pool.TrimIdleResources();
                Assert.True(trimmed);
                Assert.NotNull(acquiredLease);
                Assert.Equal(1, engines[0].TrimCalls);
                Assert.Equal(0, engines[1].TrimCalls);

                // While lease is active, TrimIdleResources returns false immediately.
                Assert.False(pool.TrimIdleResources());
                Assert.Equal(0, engines[1].TrimCalls);

                // Once lease is returned, TrimIdleResources trims both idle engines.
                acquiredLease!.Dispose();
                Assert.True(pool.TrimIdleResources());
                Assert.Equal(2, engines[0].TrimCalls);
                Assert.Equal(1, engines[1].TrimCalls);
            }
            finally
            {
                acquiredLease?.Dispose();
                pool.Dispose();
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

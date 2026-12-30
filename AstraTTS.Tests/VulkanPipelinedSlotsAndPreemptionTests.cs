using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    public class VulkanPipelinedSlotsAndPreemptionTests
    {
        private static void WaitUntil(Func<bool> predicate, int timeoutMs = 5000)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            while (!predicate())
            {
                if (sw.ElapsedMilliseconds > timeoutMs)
                    throw new TimeoutException($"Condition not met within {timeoutMs}ms.");
                Thread.Sleep(2);
            }
        }

        private static float[] RandomArray(int len, int seed, float scale = 0.25f)
        {
            var rng = new Random(seed);
            var arr = new float[len];
            for (int i = 0; i < len; i++)
                arr[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return arr;
        }

        private static float MaxAbsDiff(float[] a, float[] b)
        {
            Assert.Equal(a.Length, b.Length);
            float max = 0f;
            for (int i = 0; i < a.Length; i++)
            {
                float d = MathF.Abs(a[i] - b[i]);
                if (d > max) max = d;
            }
            return max;
        }

        private static void SetCfmStepBackend(InferenceEngineV2 engine, IV5CfmStep backend)
        {
            var field = typeof(InferenceEngineV2).GetField(
                "_v5CfmStepBackend", BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(field);
            field!.SetValue(engine, backend);
        }

        private static VulkanRuntime TryCreateRuntime()
        {
            bool validation = string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION"), "1", StringComparison.Ordinal);
            try
            {
                return VulkanRuntime.Create(0, validation);
            }
            catch (Exception ex)
            {
                Skip.If(true, "Vulkan runtime unavailable: " + ex.Message);
                throw;
            }
        }

        private static VulkanBuffer CreateStorage(VulkanContext ctx, ulong sizeBytes) => ctx.CreateBuffer(
            sizeBytes,
            Vortice.Vulkan.VkBufferUsageFlags.StorageBuffer | Vortice.Vulkan.VkBufferUsageFlags.TransferSrc | Vortice.Vulkan.VkBufferUsageFlags.TransferDst,
            Vortice.Vulkan.VkMemoryPropertyFlags.DeviceLocal);

        [SkippableFact]
        public async Task CommandSlots_AllowConcurrentInFlightSubmissions_AndDoNotHoldSyncRootDuringRecordingOrWait()
        {
            using var runtime = TryCreateRuntime();
            var ctx = runtime.Context;

            Assert.True(ctx.CommandSlotCount >= 2, $"Expected at least 2 command slots, got {ctx.CommandSlotCount}.");

            const int n = 64;
            ulong bytes = (ulong)(n * sizeof(float));
            using var a1 = CreateStorage(ctx, bytes);
            using var b1 = CreateStorage(ctx, bytes);
            using var out1 = CreateStorage(ctx, bytes);
            using var a2 = CreateStorage(ctx, bytes);
            using var b2 = CreateStorage(ctx, bytes);
            using var out2 = CreateStorage(ctx, bytes);

            var dataA1 = RandomArray(n, 11);
            var dataB1 = RandomArray(n, 12);
            var dataA2 = RandomArray(n, 21);
            var dataB2 = RandomArray(n, 22);
            a1.Upload(MemoryMarshal.AsBytes(dataA1.AsSpan()));
            b1.Upload(MemoryMarshal.AsBytes(dataB1.AsSpan()));
            a2.Upload(MemoryMarshal.AsBytes(dataA2.AsSpan()));
            b2.Upload(MemoryMarshal.AsBytes(dataB2.AsSpan()));

            // Pre-warm pipeline so GetPipeline does not contend on SyncRoot during the test below.
            var pipe = runtime.Ops.GetPipeline("axpy_f32", 3, 8);
            Assert.True(pipe.UsesPushDescriptors);

            using var slot1 = ctx.AcquireCommandSlot();
            using var slot2 = ctx.AcquireCommandSlot();
            Assert.NotEqual(slot1.Slot.Index, slot2.Slot.Index);

            // Hold SyncRoot on another thread while recording BOTH command buffers to prove recording is lock-free wrt SyncRoot.
            using var syncRootHeld = new ManualResetEventSlim(false);
            using var releaseSyncRoot = new ManualResetEventSlim(false);
            var lockerTask = Task.Run(() =>
            {
                lock (ctx.SyncRoot)
                {
                    syncRootHeld.Set();
                    releaseSyncRoot.Wait(TimeSpan.FromSeconds(5));
                }
            });
            Assert.True(syncRootHeld.Wait(TimeSpan.FromSeconds(5)));

            try
            {
                var pcUints = new uint[] { n, BitConverter.SingleToUInt32Bits(1.0f) };
                var pc = MemoryMarshal.AsBytes(pcUints.AsSpan());
                var rec1 = new VulkanGraphRecorder(ctx, runtime.Ops);
                var rec2 = new VulkanGraphRecorder(ctx, runtime.Ops);

                rec1.BeginWithSlot(slot1);
                rec1.Dispatch("axpy_f32", 8, 3, new VulkanBufferSlice[] { new(a1, 0, bytes), new(b1, 0, bytes), new(out1, 0, bytes) }, pc, 1);
                ctx.EndCommandBuffer(slot1.Slot);

                rec2.BeginWithSlot(slot2);
                rec2.Dispatch("axpy_f32", 8, 3, new VulkanBufferSlice[] { new(a2, 0, bytes), new(b2, 0, bytes), new(out2, 0, bytes) }, pc, 1);
                ctx.EndCommandBuffer(slot2.Slot);
            }
            finally
            {
                releaseSyncRoot.Set();
                await lockerTask.WaitAsync(TimeSpan.FromSeconds(5));
            }

            // Submit both slots back-to-back so both are concurrently in flight.
            ctx.Submit(slot1.Slot);
            ctx.Submit(slot2.Slot);

            // Hold SyncRoot while waiting on both fences to prove WaitForSlot does not acquire SyncRoot.
            using var syncRootHeld2 = new ManualResetEventSlim(false);
            using var releaseSyncRoot2 = new ManualResetEventSlim(false);
            var lockerTask2 = Task.Run(() =>
            {
                lock (ctx.SyncRoot)
                {
                    syncRootHeld2.Set();
                    releaseSyncRoot2.Wait(TimeSpan.FromSeconds(5));
                }
            });
            Assert.True(syncRootHeld2.Wait(TimeSpan.FromSeconds(5)));

            try
            {
                ctx.WaitForSlot(slot1.Slot);
                ctx.WaitForSlot(slot2.Slot);
            }
            finally
            {
                releaseSyncRoot2.Set();
                await lockerTask2.WaitAsync(TimeSpan.FromSeconds(5));
            }

            var got1Bytes = new byte[bytes];
            var got2Bytes = new byte[bytes];
            out1.Download(got1Bytes);
            out2.Download(got2Bytes);
            var got1 = MemoryMarshal.Cast<byte, float>(got1Bytes);
            var got2 = MemoryMarshal.Cast<byte, float>(got2Bytes);
            for (int i = 0; i < n; i++)
            {
                Assert.Equal(dataA1[i] + dataB1[i], got1[i], precision: 5);
                Assert.Equal(dataA2[i] + dataB2[i], got2[i], precision: 5);
            }
        }

        [SkippableFact]
        public void StagingBufferRetirement_DefersFreeUntilAssociatedSlotFenceSignals()
        {
            using var runtime = TryCreateRuntime();
            var ctx = runtime.Context;
            using var staging = new VulkanStaging(ctx);
            using var dst = CreateStorage(ctx, 4UL << 20); // 4 MiB
            var rec = new VulkanGraphRecorder(ctx, runtime.Ops);

            // Within a single command buffer, upload a small payload (binds initial 1 MiB staging buffer),
            // then upload a >1 MiB payload which forces staging buffer growth and retires the bound 1 MiB buffer.
            var small = RandomArray(1024, 303);
            var big = RandomArray(300 * 1024, 304); // ~1.2 MiB > 1 MiB initial staging capacity
            rec.Begin();
            var activeSlot = rec.ActiveSlot;
            Assert.NotNull(activeSlot);
            staging.Begin();
            staging.BeginUploads();
            ulong smallBytes = (ulong)(small.Length * sizeof(float));
            ulong bigOffset = 64UL << 10;
            ulong bigBytes = (ulong)(big.Length * sizeof(float));
            staging.Upload(rec, new VulkanBufferSlice(dst, 0, smallBytes),
                MemoryMarshal.AsBytes(small.AsSpan()));
            staging.Upload(rec, new VulkanBufferSlice(dst, bigOffset, bigBytes),
                MemoryMarshal.AsBytes(big.AsSpan()));
            Assert.Equal(1, staging.RetiredCount);
            staging.FlushUploads(rec);
            Assert.Equal(0, staging.RetiredCount); // Transferred to activeSlot for post-fence retirement.
            Assert.Equal(1, activeSlot!.RetiredCount);

            using var sub = rec.Submit();
            sub.Wait();
            Assert.Equal(0, activeSlot.RetiredCount);

            // Both the retired 1 MiB staging buffer (small payload) and the grown 2 MiB buffer (big payload)
            // must remain valid until the slot fence signals.
            var smallReadbackBytes = new byte[smallBytes];
            dst.Download(smallReadbackBytes, 0);
            var smallReadback = new float[small.Length];
            MemoryMarshal.Cast<byte, float>(smallReadbackBytes).CopyTo(smallReadback);
            Assert.Equal(small, smallReadback);

            var readbackBytes = new byte[bigBytes];
            dst.Download(readbackBytes, bigOffset);
            var readback = new float[big.Length];
            MemoryMarshal.Cast<byte, float>(readbackBytes).CopyTo(readback);
            Assert.Equal(big, readback);
        }

        [SkippableFact]
        public void PreRecordSlotGate_LeavesAtLeastOneSlotForSchedulerHolder()
        {
            using var runtime = TryCreateRuntime();
            var ctx = runtime.Context;
            if (ctx.CommandSlotCount <= 1)
                return;

            int preRecordPermits = ctx.CommandSlotCount - 1;
            var leases = new List<VulkanCommandSlotLease>();
            try
            {
                for (int i = 0; i < preRecordPermits; i++)
                {
                    Assert.True(ctx.TryAcquirePreRecordCommandSlot(out var lease));
                    leases.Add(lease!);
                }
                Assert.False(ctx.TryAcquirePreRecordCommandSlot(out _));

                // The remaining slot is still available to the scheduler holder (Normal path).
                using (var normal = ctx.AcquireCommandSlot())
                    Assert.NotNull(normal);

                leases[0].Dispose();
                leases.RemoveAt(0);
                Assert.True(ctx.TryAcquirePreRecordCommandSlot(out var reacquired));
                leases.Add(reacquired!);
            }
            finally
            {
                foreach (var lease in leases) lease.Dispose();
            }
        }

        [SkippableFact]
        public void DownloadStagingGrowth_RetainsRetiredDownloadBufferUntilReadDownload()
        {
            using var runtime = TryCreateRuntime();
            var ctx = runtime.Context;
            using var staging = new VulkanStaging(ctx);
            using var src = CreateStorage(ctx, 4UL << 20);

            var small = RandomArray(1024, 401);
            var big = RandomArray(300 * 1024, 402);
            ulong smallBytes = (ulong)(small.Length * sizeof(float));
            ulong bigOffset = 64UL << 10;
            ulong bigBytes = (ulong)(big.Length * sizeof(float));
            src.Upload(MemoryMarshal.AsBytes(small.AsSpan()), 0);
            src.Upload(MemoryMarshal.AsBytes(big.AsSpan()), bigOffset);

            var rec = new VulkanGraphRecorder(ctx, runtime.Ops);
            rec.Begin();
            staging.Begin();
            staging.BeginDownloads();
            staging.Download(rec, new VulkanBufferSlice(src, 0, smallBytes), (int)smallBytes);
            staging.Download(rec, new VulkanBufferSlice(src, bigOffset, bigBytes), (int)bigBytes);
            Assert.Equal(1, staging.RetiredCount);
            staging.FlushDownloads(rec);
            Assert.Equal(1, staging.RetiredCount); // Download retirement stays host-side until ReadDownload.
            rec.EndAndWait();

            var gotSmallBytes = new byte[smallBytes];
            staging.ReadDownload(gotSmallBytes, 0);
            var gotSmall = new float[small.Length];
            MemoryMarshal.Cast<byte, float>(gotSmallBytes).CopyTo(gotSmall);
            Assert.Equal(small, gotSmall);

            var gotBigBytes = new byte[bigBytes];
            staging.ReadDownload(gotBigBytes, 1);
            var gotBig = new float[big.Length];
            MemoryMarshal.Cast<byte, float>(gotBigBytes).CopyTo(gotBig);
            Assert.Equal(big, gotBig);
        }

        [SkippableFact]
        public async Task VulkanV5Vocoder_NormalPriority_YieldsToHighWaiter_MatchesHighOutput_AndHonorsCancellation()
        {
            using var runtime = TryCreateRuntime();
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_vk_voc_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            try
            {
                string weightsPath = SyntheticSafetensorsBuilder.WriteV5Vocoder(tempDir, seed: 501);
                using var vocoder = VulkanV5Vocoder.Load(weightsPath, runtime);

                const int frames = 4;
                var mel = RandomArray(100 * frames, seed: 502, scale: 0.2f);

                // Reference High-priority single-submit output.
                var expected = vocoder.Synthesize(mel, frames, default, BatchPriority.High);
                Assert.Equal(0, vocoder.LastStageYieldCount);

                // Normal priority with High waiter arriving at stage boundary 1.
                var events = new List<string>();
                var gate = new object();
                Task? highTask = null;

                vocoder.OnStageChunkBoundary = stage =>
                {
                    if (stage == 1)
                    {
                        highTask = Task.Run(() =>
                        {
                            using var lease = runtime.Scheduler.Acquire(BatchPriority.High);
                            lock (gate) events.Add("HighRan");
                        });
                        WaitUntil(() => runtime.Scheduler.HighQueueDepth == 1);
                    }
                };

                var actual = vocoder.Synthesize(mel, frames, default, BatchPriority.Normal);
                lock (gate) events.Add("VocoderDone");
                Assert.NotNull(highTask);
                await highTask!.WaitAsync(TimeSpan.FromSeconds(5));

                Assert.Equal(new[] { "HighRan", "VocoderDone" }, events);
                Assert.True(vocoder.LastStageYieldCount >= 1);
                Assert.True(MaxAbsDiff(expected, actual) < 1e-5f,
                    $"Chunked Normal vocoder output diverged from High output: maxDiff={MaxAbsDiff(expected, actual)}");

                // Cancellation mid-vocoder between stage chunks.
                using var cts = new CancellationTokenSource();
                int observedBoundary = -1;
                vocoder.OnStageChunkBoundary = stage =>
                {
                    observedBoundary = stage;
                    if (stage == 0)
                        cts.Cancel();
                };

                Assert.Throws<OperationCanceledException>(() =>
                    vocoder.Synthesize(mel, frames, cts.Token, BatchPriority.Normal));
                Assert.Equal(0, observedBoundary);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [SkippableFact]
        public async Task VulkanSovits_NormalPriority_YieldsToHighWaiter_MatchesHighOutput_AndHonorsCancellation()
        {
            using var runtime = TryCreateRuntime();
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_vk_sovits_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            try
            {
                string weightsPath = SyntheticSafetensorsBuilder.WriteSovits(tempDir, seed: 601);
                using var sovits = VulkanSovits.Load(weightsPath, runtime);

                var codes = new long[] { 3, 17 };
                var textSeq = new long[] { 5, 11, 23 };
                int referSpecLen = 4;
                var referSpec = RandomArray(1025 * referSpecLen, seed: 602, scale: 0.1f);

                // Reference High-priority single-submit output.
                var expected = sovits.Synthesize(codes, textSeq, referSpec, referSpecLen, null, noiseScale: 0f,
                    default, BatchPriority.High);
                Assert.Equal(0, sovits.LastStageYieldCount);

                // Normal priority with High waiter arriving at boundary 1.
                var events = new List<string>();
                var gate = new object();
                Task? highTask = null;

                sovits.OnStageChunkBoundary = boundary =>
                {
                    if (boundary == 1)
                    {
                        highTask = Task.Run(() =>
                        {
                            using var lease = runtime.Scheduler.Acquire(BatchPriority.High);
                            lock (gate) events.Add("HighRan");
                        });
                        WaitUntil(() => runtime.Scheduler.HighQueueDepth == 1);
                    }
                };

                var actual = sovits.Synthesize(codes, textSeq, referSpec, referSpecLen, null, noiseScale: 0f,
                    default, BatchPriority.Normal);
                lock (gate) events.Add("SovitsDone");
                Assert.NotNull(highTask);
                await highTask!.WaitAsync(TimeSpan.FromSeconds(5));

                Assert.Equal(new[] { "HighRan", "SovitsDone" }, events);
                Assert.True(sovits.LastStageYieldCount >= 1);
                Assert.True(MaxAbsDiff(expected, actual) < 1e-5f,
                    $"Chunked Normal SoVITS output diverged from High output: maxDiff={MaxAbsDiff(expected, actual)}");

                // Cancellation between stage chunks.
                using var cts = new CancellationTokenSource();
                int observedBoundary = -1;
                sovits.OnStageChunkBoundary = boundary =>
                {
                    observedBoundary = boundary;
                    if (boundary == 0)
                        cts.Cancel();
                };

                Assert.Throws<OperationCanceledException>(() =>
                    sovits.Synthesize(codes, textSeq, referSpec, referSpecLen, null, noiseScale: 0f,
                        cts.Token, BatchPriority.Normal));
                Assert.Equal(0, observedBoundary);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [SkippableTheory]
        [InlineData(0.7f)]
        [InlineData(0.0f)]
        public async Task VulkanV5CfmStep_RunOde_MatchesSequentialCpuEuler_SingleDownload_PreemptsAndCancels(float cfg)
        {
            using var runtime = TryCreateRuntime();
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_vk_cfm_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            try
            {
                string weightsPath = SyntheticSafetensorsBuilder.WriteV5CfmStep(tempDir, seed: 701);
                using var cfm = VulkanV5CfmStep.Load(weightsPath, runtime);

                const int melCh = 100;
                const int frames = 4;
                const int promptLen = 1;
                const int steps = 2;
                float stepSize = 1.0f / steps;

                var initX = RandomArray(melCh * frames, seed: 702, scale: 0.3f);
                for (int c = 0; c < melCh; c++) Array.Clear(initX, c * frames, promptLen);
                var posCond = RandomArray(frames * 1024, seed: 703, scale: 0.1f);
                var negCond = cfg > 1e-5f ? RandomArray(frames * 1024, seed: 704, scale: 0.1f) : null;

                // 1. Reference trajectory via existing per-step StepPair / Step + CPU Euler loop.
                var refX = (float[])initX.Clone();
                cfm.BeginCfmSession();
                try
                {
                    for (int s = 0; s < steps; s++)
                    {
                        float t = s * stepSize;
                        float[] vel;
                        if (cfg > 1e-5f)
                        {
                            var (vPos, vNeg) = cfm.StepPair(refX, frames, t, posCond, negCond!);
                            vel = new float[vPos.Length];
                            for (int i = 0; i < vel.Length; i++)
                                vel[i] = vPos[i] + cfg * (vPos[i] - vNeg[i]);
                        }
                        else
                        {
                            vel = cfm.Step(refX, frames, t, posCond);
                        }
                        for (int i = 0; i < refX.Length; i++) refX[i] += stepSize * vel[i];
                        for (int c = 0; c < melCh; c++) Array.Clear(refX, c * frames, promptLen);
                    }
                }
                finally
                {
                    cfm.EndCfmSession();
                }

                // 2. GPU-resident RunOde at High priority (uncancellable -> single submission, single download).
                Assert.True(cfm.SupportsGpuOde);
                cfm.OdeStepsPerChunkOverride = null;
                cfm.OnOdeChunkBoundary = null;
                float[] gpuHigh;
                cfm.BeginCfmSession();
                try
                {
                    gpuHigh = cfm.RunOde(initX, frames, promptLen, steps, stepSize, cfg, posCond, negCond,
                        CancellationToken.None, BatchPriority.High);
                }
                finally
                {
                    cfm.EndCfmSession();
                }

                Assert.Equal(1, cfm.LastOdeSubmitCount);
                Assert.Equal(1, cfm.LastOdeDownloadCount);
                Assert.Equal(0, cfm.LastOdeYieldCount);
                float diffHigh = MaxAbsDiff(refX, gpuHigh);
                Assert.True(diffHigh < 1e-4f, $"GPU ODE High output diverged from CPU Euler reference: maxDiff={diffHigh}");
                for (int c = 0; c < melCh; c++)
                    for (int f = 0; f < promptLen; f++)
                        Assert.Equal(0f, gpuHigh[c * frames + f]);

                // 3. GPU-resident RunOde at Normal priority with chunking + High-priority preemption.
                var events = new List<string>();
                var gate = new object();
                Task? highTask = null;

                cfm.OdeStepsPerChunkOverride = 1;
                cfm.OnOdeChunkBoundary = chunkIdx =>
                {
                    if (chunkIdx == 0)
                    {
                        highTask = Task.Run(() =>
                        {
                            using var lease = runtime.Scheduler.Acquire(BatchPriority.High);
                            lock (gate) events.Add("HighRan");
                        });
                        WaitUntil(() => runtime.Scheduler.HighQueueDepth == 1);
                    }
                };

                float[] gpuNormal;
                cfm.BeginCfmSession();
                try
                {
                    gpuNormal = cfm.RunOde(initX, frames, promptLen, steps, stepSize, cfg, posCond, negCond,
                        CancellationToken.None, BatchPriority.Normal);
                }
                finally
                {
                    cfm.EndCfmSession();
                }
                lock (gate) events.Add("OdeDone");
                Assert.NotNull(highTask);
                await highTask!.WaitAsync(TimeSpan.FromSeconds(5));

                Assert.Equal(new[] { "HighRan", "OdeDone" }, events);
                Assert.Equal(2, cfm.LastOdeSubmitCount);
                Assert.Equal(1, cfm.LastOdeDownloadCount);
                Assert.True(cfm.LastOdeYieldCount >= 1);
                float diffNormal = MaxAbsDiff(refX, gpuNormal);
                Assert.True(diffNormal < 1e-4f, $"GPU ODE Normal chunked output diverged: maxDiff={diffNormal}");

                // 4. Cooperative cancellation between chunks.
                using var cts = new CancellationTokenSource();
                cfm.OnOdeChunkBoundary = chunkIdx =>
                {
                    if (chunkIdx == 0)
                        cts.Cancel();
                };

                cfm.BeginCfmSession();
                try
                {
                    Assert.Throws<OperationCanceledException>(() =>
                        cfm.RunOde(initX, frames, promptLen, steps, stepSize, cfg, posCond, negCond,
                            cts.Token, BatchPriority.Normal));
                }
                finally
                {
                    cfm.EndCfmSession();
                }
                Assert.Equal(1, cfm.LastOdeSubmitCount);
                Assert.Equal(0, cfm.LastOdeDownloadCount);

                // 5. InferenceEngineV2.RunV5CfmInferenceStatic routes through VulkanV5CfmStep.RunOde
                //    and matches the per-step CPU Euler loop on the same NoiseSource.
                cfm.OdeStepsPerChunkOverride = null;
                cfm.OnOdeChunkBoundary = null;
                using var gpuEngine = new InferenceEngineV2 { NoiseSource = _ => (float[])initX.Clone() };
                SetCfmStepBackend(gpuEngine, cfm);
                var engineOut = gpuEngine.RunV5CfmInferenceStatic(posCond, negCond ?? new float[posCond.Length],
                    frames, promptLen, steps, cfg, melCh, stepSize, CancellationToken.None, BatchPriority.High);

                Assert.Equal(steps, gpuEngine.Stats.CfmStepCalls);
                Assert.Equal(1, cfm.LastOdeSubmitCount);
                Assert.Equal(1, cfm.LastOdeDownloadCount);

                using var cpuLoopEngine = new InferenceEngineV2 { NoiseSource = _ => (float[])initX.Clone() };
                SetCfmStepBackend(cpuLoopEngine, new StepOnlyCfmAdapter(cfm));
                var cpuLoopOut = cpuLoopEngine.RunV5CfmInferenceStatic(posCond, negCond ?? new float[posCond.Length],
                    frames, promptLen, steps, cfg, melCh, stepSize, CancellationToken.None, BatchPriority.High);
                Assert.True(MaxAbsDiff(cpuLoopOut, engineOut) < 1e-4f,
                    $"InferenceEngineV2 GPU ODE diverged from per-step CPU Euler loop: maxDiff={MaxAbsDiff(cpuLoopOut, engineOut)}");

                // ODE time buffer + workspace must be accounted for and fully released by TrimWorkspace(0).
                Assert.True(cfm.DeviceWorkspaceBytes > 0);
                Assert.True(cfm.TrimWorkspace(0));
                Assert.Equal(0L, cfm.DeviceWorkspaceBytes);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        private sealed class StepOnlyCfmAdapter : IV5CfmStep
        {
            private readonly IV5CfmStep _inner;
            public StepOnlyCfmAdapter(IV5CfmStep inner) => _inner = inner;
            public string ComputeBackend => _inner.ComputeBackend;
            public bool SupportsGpuOde => false;
            public void BeginCfmSession() => _inner.BeginCfmSession();
            public void EndCfmSession() => _inner.EndCfmSession();
            public float[] Step(float[] x, int frames, float t, float[] staticCond) => _inner.Step(x, frames, t, staticCond);
            public float[] Step(float[] x, int frames, float t, float[] staticCond, CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
                => _inner.Step(x, frames, t, staticCond, cancellationToken, priority);
            public (float[] Positive, float[] Negative) StepPair(float[] x, int frames, float t, float[] positiveCond, float[] negativeCond)
                => _inner.StepPair(x, frames, t, positiveCond, negativeCond);
            public (float[] Positive, float[] Negative) StepPair(float[] x, int frames, float t, float[] positiveCond, float[] negativeCond, CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
                => _inner.StepPair(x, frames, t, positiveCond, negativeCond, cancellationToken, priority);
            public void Dispose() { }
        }
    }
}

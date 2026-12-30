using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    [Collection("SyntheticSafetensors")]
    public class PoolSchedulerTests
    {
        private sealed class TempResources : IDisposable
        {
            public string Root { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-sched-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "default"));
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
                }
                catch { /* best effort */ }
            }
        }

        private sealed class GatedEngine : ITtsEngine
        {
            private readonly Func<string, Task>? _onPredict;
            private readonly Func<string, CancellationToken, Task>? _onPredictStream;
            private readonly bool _isVulkanActive;
            private readonly bool _hasCpuInferenceStages;
            public int PredictCalls;
            public int PredictStreamCalls;
            public int DisposeCount;
            public int SamplingRate => 32000;
            public bool IsVulkanActive => _isVulkanActive;
            public bool HasCpuInferenceStages => _hasCpuInferenceStages;

            public GatedEngine(
                Func<string, Task>? onPredict = null,
                Func<string, CancellationToken, Task>? onPredictStream = null,
                bool isVulkanActive = false,
                bool? hasCpuInferenceStages = null)
            {
                _onPredict = onPredict;
                _onPredictStream = onPredictStream;
                _isVulkanActive = isVulkanActive;
                _hasCpuInferenceStages = hasCpuInferenceStages ?? !isVulkanActive;
            }

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public async Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                Interlocked.Increment(ref PredictCalls);
                if (_onPredict != null) await _onPredict(text).ConfigureAwait(false);
                return new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = SamplingRate };
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                Interlocked.Increment(ref PredictStreamCalls);
                if (_onPredictStream != null) await _onPredictStream(text, cancellationToken).ConfigureAwait(false);
                yield return new[] { 0.1f };
            }

            public void Dispose() => Interlocked.Increment(ref DisposeCount);
        }

        private static TTSConfig CreateConfig(TempResources res) => new()
        {
            ResourcesDir = res.Root,
            DefaultAvatarId = "default",
            UseEngineV2 = true,
            Avatars = new List<Avatar> { new Avatar { Id = "default" } }
        };

        private static async Task WaitUntilAsync(Func<bool> condition, int timeoutMs = 30000)
        {
            var deadline = DateTime.UtcNow.AddMilliseconds(timeoutMs);
            while (!condition())
            {
                if (DateTime.UtcNow >= deadline)
                    throw new TimeoutException("Timed out waiting for condition.");
                await Task.Delay(5);
            }
        }

        [Fact]
        public async Task PredictStreamAsync_PreemptsQueuedBatchItems_During32ItemBatchLoad()
        {
            using var res = new TempResources();
            var config = CreateConfig(res);
            config.PoolCapacity = 2;
            config.MaxBatchConcurrency = 4; // 2 active + 2 queued in Normal lane
            config.MaxQueueDepth = 64;
            config.QueueTimeoutMs = 30000;

            var executionOrder = new ConcurrentQueue<string>();
            var firstTwoEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseFirst = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseSecond = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int startedCount = 0;

            using var sdk = new AstraTtsSdk(config, _ => new GatedEngine(
                onPredict: async text =>
                {
                    executionOrder.Enqueue("batch:" + text);
                    int n = Interlocked.Increment(ref startedCount);
                    if (n == 1)
                    {
                        await releaseFirst.Task;
                    }
                    else if (n == 2)
                    {
                        firstTwoEntered.TrySetResult();
                        await releaseSecond.Task;
                    }
                },
                onPredictStream: (text, _) =>
                {
                    executionOrder.Enqueue("stream:" + text);
                    return Task.CompletedTask;
                }));

            await sdk.InitializeAsync();

            var batchItems = Enumerable.Range(0, 32)
                .Select(i => new TtsBatchRequestItem($"item-{i}"))
                .ToList();

            var batchTask = sdk.PredictBatchAsync(batchItems);
            await firstTwoEntered.Task.WaitAsync(TimeSpan.FromSeconds(30));

            // Wait until the other 2 batch workers are queued in the Normal lane.
            await WaitUntilAsync(() =>
            {
                var status = sdk.GetModelPools().Single();
                return status.ActiveLeases == 2 && status.NormalPriorityQueueDepth == 2;
            });

            // Now submit an interactive streaming request (High priority).
            var streamTask = Task.Run(async () =>
            {
                var chunks = new List<float[]>();
                await foreach (var c in sdk.PredictStreamAsync("interactive"))
                    chunks.Add(c);
                return chunks;
            });

            await WaitUntilAsync(() => sdk.GetModelPools().Single().HighPriorityQueueDepth == 1);

            var snapshot = sdk.GetModelPools().Single();
            Assert.Equal(1, snapshot.HighPriorityQueueDepth);
            Assert.Equal(2, snapshot.NormalPriorityQueueDepth);

            // Release one of the two active batch items while keeping the second engine held;
            // the High priority stream must acquire this freed slot ahead of the 2 queued Normal batch workers.
            releaseFirst.SetResult();

            var streamChunks = await streamTask.WaitAsync(TimeSpan.FromSeconds(30));
            Assert.Single(streamChunks);

            // Release the second active batch item so the remaining batch items complete.
            releaseSecond.SetResult();

            var batchResults = await batchTask;
            Assert.Equal(32, batchResults.Length);
            Assert.All(batchResults, r => Assert.True(r.Success));

            var order = executionOrder.ToArray();
            int streamIdx = Array.IndexOf(order, "stream:interactive");
            Assert.Equal(2, streamIdx); // Immediately after the initial 2 in-flight batch items
        }

        [Fact]
        public async Task Pool_StarvationPrevention_AdmitsNormalAfterConsecutiveHighThreshold()
        {
            var config = new TTSConfig
            {
                PoolCapacity = 1,
                MaxQueueDepth = 16,
                QueueTimeoutMs = 15000,
                MaxConsecutiveHighPriorityLeases = 3
            };
            using var pool = new TtsEnginePool(config, _ => new GatedEngine());
            await pool.InitializeAsync();

            var initialLease = await pool.LeaseAsync(EngineLeasePriority.Normal);

            var granted = new List<string>();
            var normal1 = pool.LeaseAsync(EngineLeasePriority.Normal);
            var high1 = pool.LeaseAsync(EngineLeasePriority.High);
            var high2 = pool.LeaseAsync(EngineLeasePriority.High);
            var high3 = pool.LeaseAsync(EngineLeasePriority.High);
            var high4 = pool.LeaseAsync(EngineLeasePriority.High);

            await WaitUntilAsync(() => pool.HighQueueDepth == 4 && pool.NormalQueueDepth == 1);

            var namedTasks = new Dictionary<Task<EngineLease>, string>
            {
                [normal1] = "Normal1",
                [high1] = "High1",
                [high2] = "High2",
                [high3] = "High3",
                [high4] = "High4",
            };

            var pending = new HashSet<Task<EngineLease>>(namedTasks.Keys);
            initialLease.Dispose();

            while (pending.Count > 0)
            {
                var finished = await Task.WhenAny(pending);
                pending.Remove(finished);
                var lease = await finished;
                granted.Add(namedTasks[finished]);
                lease.Dispose();
            }

            Assert.Equal(new[] { "High1", "High2", "High3", "Normal1", "High4" }, granted);
        }

        [Fact]
        public async Task Sdk_PredictBatch_And_BatchStream_CapConcurrentFanOutToPoolCapacity()
        {
            using var res = new TempResources();
            var config = CreateConfig(res);
            config.PoolCapacity = 2;
            config.MaxBatchConcurrency = 0; // auto -> PoolCapacity (2)
            config.MaxQueueDepth = 2;       // Would immediately throw 429 if 32 items fanned out at once!
            config.QueueTimeoutMs = 15000;

            int active = 0;
            int maxObservedActive = 0;
            int maxObservedQueue = 0;
            AstraTtsSdk? sdkRef = null;

            using var sdk = new AstraTtsSdk(config, _ => new GatedEngine(onPredict: async _ =>
            {
                int cur = Interlocked.Increment(ref active);
                int prev;
                while (cur > (prev = Volatile.Read(ref maxObservedActive)))
                    Interlocked.CompareExchange(ref maxObservedActive, cur, prev);

                var status = sdkRef!.GetModelPools().Single();
                int q = status.HighPriorityQueueDepth + status.NormalPriorityQueueDepth;
                while (q > (prev = Volatile.Read(ref maxObservedQueue)))
                    Interlocked.CompareExchange(ref maxObservedQueue, q, prev);

                await Task.Delay(5);
                Interlocked.Decrement(ref active);
            }));
            sdkRef = sdk;
            await sdk.InitializeAsync();

            var items = Enumerable.Range(0, 32)
                .Select(i => new TtsBatchRequestItem($"text-{i}"))
                .ToList();

            var results = await sdk.PredictBatchAsync(items);
            Assert.Equal(32, results.Length);
            Assert.All(results, r => Assert.True(r.Success));
            Assert.InRange(maxObservedActive, 1, 2);
            Assert.Equal(0, maxObservedQueue);

            var streamResults = new List<TtsBatchItemResult>();
            await foreach (var r in sdk.PredictBatchStreamAsync(items))
                streamResults.Add(r);

            Assert.Equal(32, streamResults.Count);
            Assert.All(streamResults, r => Assert.True(r.Success));
            Assert.Equal(0, maxObservedQueue);
        }

        [Fact]
        public async Task Pool_MaxQueueDepth_ThrowsTtsQueueFullException()
        {
            var config = new TTSConfig
            {
                PoolCapacity = 1,
                MaxQueueDepth = 2, // default split: High=1, Normal=1
                QueueRetryAfterSeconds = 5,
                QueueTimeoutMs = 15000
            };
            using var pool = new TtsEnginePool(config, _ => new GatedEngine());
            await pool.InitializeAsync();

            using var active = await pool.LeaseAsync();
            using var cts = new CancellationTokenSource();
            var w1 = pool.LeaseAsync(EngineLeasePriority.Normal, cts.Token);
            var w2 = pool.LeaseAsync(EngineLeasePriority.High, cts.Token);

            await WaitUntilAsync(() => pool.QueuedWaiters == 2);

            var ex = await Assert.ThrowsAsync<TtsQueueFullException>(() => pool.LeaseAsync(EngineLeasePriority.Normal));
            Assert.Equal(1, ex.MaxQueueDepth);
            Assert.Equal(EngineLeasePriority.Normal, ex.Priority);
            Assert.Equal(5, ex.RetryAfterSeconds);

            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => w1);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => w2);
            Assert.Equal(0, pool.QueuedWaiters);
        }

        [Fact]
        public async Task Pool_NormalQueueFull_StillAdmitsHighPriorityWaiter()
        {
            // Only MaxQueueDepth is configured; default split reserves High headroom (High=1, Normal=3).
            var config = new TTSConfig
            {
                PoolCapacity = 1,
                MaxQueueDepth = 4,
                QueueRetryAfterSeconds = 2,
                QueueTimeoutMs = 15000
            };
            using var pool = new TtsEnginePool(config, _ => new GatedEngine());
            await pool.InitializeAsync();

            var active = await pool.LeaseAsync(EngineLeasePriority.Normal);
            using var normalCts = new CancellationTokenSource();
            var n1 = pool.LeaseAsync(EngineLeasePriority.Normal, normalCts.Token);
            var n2 = pool.LeaseAsync(EngineLeasePriority.Normal, normalCts.Token);
            var n3 = pool.LeaseAsync(EngineLeasePriority.Normal, normalCts.Token);

            await WaitUntilAsync(() => pool.NormalQueueDepth == 3);

            // Normal lane is now full -> 4th Normal request is rejected.
            var normalEx = await Assert.ThrowsAsync<TtsQueueFullException>(() => pool.LeaseAsync(EngineLeasePriority.Normal));
            Assert.Equal(3, normalEx.MaxQueueDepth);
            Assert.Equal(EngineLeasePriority.Normal, normalEx.Priority);

            // High lane still has reserved capacity -> enters _highQueue and succeeds when active lease is released.
            var highTask = pool.LeaseAsync(EngineLeasePriority.High);
            await WaitUntilAsync(() => pool.HighQueueDepth == 1);

            active.Dispose();
            using var highLease = await highTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.NotNull(highLease.Engine);
            Assert.Equal(0, pool.HighQueueDepth);

            normalCts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => n1);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => n2);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => n3);
        }

        [Fact]
        public async Task Pool_ExplicitPerLaneCaps_EnforcedIndependently()
        {
            var config = new TTSConfig
            {
                PoolCapacity = 1,
                MaxQueueDepth = 64,
                MaxNormalQueueDepth = 1,
                MaxHighQueueDepth = 2,
                QueueRetryAfterSeconds = 3,
                QueueTimeoutMs = 15000
            };
            using var pool = new TtsEnginePool(config, _ => new GatedEngine());
            await pool.InitializeAsync();

            var active = await pool.LeaseAsync(EngineLeasePriority.Normal);
            using var cts = new CancellationTokenSource();

            var n1 = pool.LeaseAsync(EngineLeasePriority.Normal, cts.Token);
            await WaitUntilAsync(() => pool.NormalQueueDepth == 1);

            var normalEx = await Assert.ThrowsAsync<TtsQueueFullException>(() => pool.LeaseAsync(EngineLeasePriority.Normal));
            Assert.Equal(1, normalEx.MaxQueueDepth);
            Assert.Equal(EngineLeasePriority.Normal, normalEx.Priority);

            var h1 = pool.LeaseAsync(EngineLeasePriority.High, cts.Token);
            var h2 = pool.LeaseAsync(EngineLeasePriority.High, cts.Token);
            await WaitUntilAsync(() => pool.HighQueueDepth == 2);

            var highEx = await Assert.ThrowsAsync<TtsQueueFullException>(() => pool.LeaseAsync(EngineLeasePriority.High));
            Assert.Equal(2, highEx.MaxQueueDepth);
            Assert.Equal(EngineLeasePriority.High, highEx.Priority);

            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => n1);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => h1);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => h2);
            active.Dispose();
        }

        [Fact]
        public async Task Pool_QueueTimeoutMs_ThrowsTtsQueueTimeoutException_AndCleansQueue()
        {
            var config = new TTSConfig
            {
                PoolCapacity = 1,
                MaxQueueDepth = 4,
                QueueTimeoutMs = 80
            };
            using var pool = new TtsEnginePool(config, _ => new GatedEngine());
            await pool.InitializeAsync();

            using var active = await pool.LeaseAsync();
            var ex = await Assert.ThrowsAsync<TtsQueueTimeoutException>(() => pool.LeaseAsync(EngineLeasePriority.Normal));
            Assert.Equal(80, ex.TimeoutMs);
            Assert.Equal(0, pool.QueuedWaiters);
            Assert.Equal(1, pool.ActiveLeases);
        }

        [Fact]
        public async Task Sdk_CanceledQueuedRequests_AreRemovedImmediately_AndNeverInvokeEngine()
        {
            using var res = new TempResources();
            var config = CreateConfig(res);
            config.PoolCapacity = 1;
            config.MaxQueueDepth = 16;
            config.QueueTimeoutMs = 15000;

            var blockerEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseBlocker = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var engine = new GatedEngine(
                onPredict: async text =>
                {
                    if (text == "blocker")
                    {
                        blockerEntered.SetResult();
                        await releaseBlocker.Task;
                    }
                });

            using var sdk = new AstraTtsSdk(config, _ => engine);
            await sdk.InitializeAsync();

            var blockerTask = sdk.PredictAsync("blocker");
            await blockerEntered.Task;

            using var normalCts = new CancellationTokenSource();
            using var highCts = new CancellationTokenSource();

            var queuedNormal = sdk.PredictAsync("canceled-normal", cancellationToken: normalCts.Token);
            var queuedHigh = Task.Run(async () =>
            {
                await foreach (var _ in sdk.PredictStreamAsync("canceled-high", cancellationToken: highCts.Token))
                {
                }
            });

            await WaitUntilAsync(() =>
            {
                var status = sdk.GetModelPools().Single();
                return status.NormalPriorityQueueDepth == 1 && status.HighPriorityQueueDepth == 1;
            });

            normalCts.Cancel();
            highCts.Cancel();

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => queuedNormal);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => queuedHigh);

            var afterCancel = sdk.GetModelPools().Single();
            Assert.Equal(0, afterCancel.NormalPriorityQueueDepth);
            Assert.Equal(0, afterCancel.HighPriorityQueueDepth);

            releaseBlocker.SetResult();
            await blockerTask;

            // Only the blocker invoked PredictAsync; neither canceled request ever ran on the engine.
            Assert.Equal(1, engine.PredictCalls);
            Assert.Equal(0, engine.PredictStreamCalls);
        }

        [Fact]
        public async Task Pool_Dispose_FailsQueuedWaitersWithObjectDisposedException()
        {
            var config = new TTSConfig
            {
                PoolCapacity = 1,
                MaxQueueDepth = 8,
                QueueTimeoutMs = 15000
            };
            var engine = new GatedEngine();
            var pool = new TtsEnginePool(config, _ => engine);
            await pool.InitializeAsync();

            var active = await pool.LeaseAsync();
            var queued = pool.LeaseAsync(EngineLeasePriority.High);
            await WaitUntilAsync(() => pool.HighQueueDepth == 1);

            pool.Dispose();

            await Assert.ThrowsAsync<ObjectDisposedException>(() => queued);
            Assert.Equal(0, pool.QueuedWaiters);
            Assert.Equal(0, engine.DisposeCount);

            active.Dispose();
            Assert.Equal(1, engine.DisposeCount);
        }

        [Fact]
        public async Task Pool_DynamicCpuThreadCap_DividesUnder1_2_4ConcurrentLeases_AndRestoresOnDispose()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;
            Assert.Equal(configured, NativeBlas.Threads);

            var config = new TTSConfig
            {
                PoolCapacity = 4,
                MaxQueueDepth = 8,
                QueueTimeoutMs = 15000
            };
            using var pool = new TtsEnginePool(config, _ => new GatedEngine());
            await pool.InitializeAsync();

            var l1Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l1After2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l1After4 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l1AfterRelease34 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l1AfterRelease2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var check2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var check4 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var checkAfter34 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var checkAfter2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseL1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseL2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseL34 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l2Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l3Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l4Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            int l1At1 = -1, l1At2 = -1, l1At4 = -1, l1BackAt2 = -1, l1BackAt1 = -1, l1AfterDispose = -1;
            int l2At2 = -1, l3At4 = -1, l4At4 = -1;

            var t1 = Task.Run(async () =>
            {
                using (var lease = await pool.LeaseAsync())
                {
                    l1At1 = NativeBlas.Threads;
                    l1Entered.SetResult();

                    await check2.Task;
                    l1At2 = NativeBlas.Threads;
                    l1After2.SetResult();

                    await check4.Task;
                    l1At4 = NativeBlas.Threads;
                    l1After4.SetResult();

                    await checkAfter34.Task;
                    l1BackAt2 = NativeBlas.Threads;
                    l1AfterRelease34.SetResult();

                    await checkAfter2.Task;
                    l1BackAt1 = NativeBlas.Threads;
                    l1AfterRelease2.SetResult();

                    await releaseL1.Task;
                }
                l1AfterDispose = NativeBlas.Threads;
            });

            await l1Entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(1, pool.ActiveCpuLeases);
            Assert.Equal(Math.Max(1, configured / 1), l1At1);

            var t2 = Task.Run(async () =>
            {
                using var lease = await pool.LeaseAsync();
                l2At2 = NativeBlas.Threads;
                l2Entered.SetResult();
                await releaseL2.Task;
            });

            await l2Entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(2, pool.ActiveCpuLeases);
            check2.SetResult();
            await l1After2.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(Math.Max(1, configured / 2), l2At2);
            Assert.Equal(Math.Max(1, configured / 2), l1At2);

            var t3 = Task.Run(async () =>
            {
                using var lease = await pool.LeaseAsync();
                l3At4 = NativeBlas.Threads;
                l3Entered.SetResult();
                await releaseL34.Task;
            });
            var t4 = Task.Run(async () =>
            {
                using var lease = await pool.LeaseAsync();
                await l3Entered.Task;
                l4At4 = NativeBlas.Threads;
                l4Entered.SetResult();
                await releaseL34.Task;
            });

            await l4Entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(4, pool.ActiveCpuLeases);
            check4.SetResult();
            await l1After4.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(Math.Max(1, configured / 4), l1At4);
            Assert.Equal(Math.Max(1, configured / 4), l4At4);
            Assert.InRange(l3At4, Math.Max(1, configured / 4), Math.Max(1, configured / 3));

            releaseL34.SetResult();
            await Task.WhenAll(t3, t4).WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(2, pool.ActiveCpuLeases);
            checkAfter34.SetResult();
            await l1AfterRelease34.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(Math.Max(1, configured / 2), l1BackAt2);

            releaseL2.SetResult();
            await t2.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(1, pool.ActiveCpuLeases);
            checkAfter2.SetResult();
            await l1AfterRelease2.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(configured, l1BackAt1);

            releaseL1.SetResult();
            await t1.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(0, pool.ActiveCpuLeases);
            Assert.Equal(configured, l1AfterDispose);
            Assert.Equal(configured, NativeBlas.Threads);
        }

        [Fact]
        public async Task Pool_VulkanLeases_DoNotThrottleCpuBudget()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;

            int created = 0;
            var config = new TTSConfig
            {
                PoolCapacity = 3,
                MaxQueueDepth = 4,
                QueueTimeoutMs = 15000
            };
            // Engine 0 & 1 are Vulkan-backed, Engine 2 is CPU-only (popped first from stack).
            using var pool = new TtsEnginePool(config, _ =>
            {
                int idx = Interlocked.Increment(ref created) - 1;
                return new GatedEngine(isVulkanActive: idx < 2);
            });
            await pool.InitializeAsync();

            using var lease1 = await pool.LeaseAsync(); // CPU
            Assert.False(lease1.Engine.IsVulkanActive);
            Assert.Equal(1, pool.ActiveLeases);
            Assert.Equal(1, pool.ActiveCpuLeases);
            Assert.Equal(configured, NativeBlas.Threads);

            using var lease2 = await pool.LeaseAsync(); // Vulkan
            Assert.True(lease2.Engine.IsVulkanActive);
            Assert.Equal(2, pool.ActiveLeases);
            Assert.Equal(1, pool.ActiveCpuLeases);
            Assert.Equal(configured, NativeBlas.Threads);

            using var lease3 = await pool.LeaseAsync(); // Vulkan
            Assert.True(lease3.Engine.IsVulkanActive);
            Assert.Equal(3, pool.ActiveLeases);
            Assert.Equal(1, pool.ActiveCpuLeases);
            Assert.Equal(configured, NativeBlas.Threads);
        }

        [Fact]
        public async Task Pool_QueuedWaiterHandoff_AppliesCapOnWaiterContext_AndDoesNotLeakToReturningThread()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;

            var config = new TTSConfig
            {
                PoolCapacity = 2,
                MaxQueueDepth = 8,
                QueueTimeoutMs = 15000
            };
            using var pool = new TtsEnginePool(config, _ => new GatedEngine());
            await pool.InitializeAsync();

            var holder1Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var holder2Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseHolder1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseHolder2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var waiterAcquired = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseWaiter = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var checkWaiterAfterHolder2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var waiterCheckedAfterHolder2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            int holder1AfterDispose = -1;
            int waiterAtHandoff = -1;
            int waiterAfterHolder2Dispose = -1;
            int waiterAfterOwnDispose = -1;

            var holder1Task = Task.Run(async () =>
            {
                using (var lease = await pool.LeaseAsync())
                {
                    holder1Entered.SetResult();
                    await releaseHolder1.Task;
                }
                // Returning thread must have its cap cleanly restored and must NOT inherit waiter's cap.
                holder1AfterDispose = NativeBlas.Threads;
            });

            var holder2Task = Task.Run(async () =>
            {
                using var lease = await pool.LeaseAsync();
                holder2Entered.SetResult();
                await releaseHolder2.Task;
            });

            await Task.WhenAll(holder1Entered.Task, holder2Entered.Task).WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(2, pool.ActiveCpuLeases);

            var waiterTask = Task.Run(async () =>
            {
                using (var lease = await pool.LeaseAsync())
                {
                    waiterAtHandoff = NativeBlas.Threads;
                    waiterAcquired.SetResult();

                    await checkWaiterAfterHolder2.Task;
                    waiterAfterHolder2Dispose = NativeBlas.Threads;
                    waiterCheckedAfterHolder2.SetResult();

                    await releaseWaiter.Task;
                }
                waiterAfterOwnDispose = NativeBlas.Threads;
            });

            await WaitUntilAsync(() => pool.QueuedWaiters == 1);

            // Release holder1 -> hands engine directly to queued waiter on a different thread.
            releaseHolder1.SetResult();
            await holder1Task.WaitAsync(TimeSpan.FromSeconds(10));
            await waiterAcquired.Task.WaitAsync(TimeSpan.FromSeconds(10));

            Assert.Equal(configured, holder1AfterDispose);
            Assert.Equal(Math.Max(1, configured / 2), waiterAtHandoff);
            Assert.Equal(2, pool.ActiveCpuLeases);

            // Release holder2 -> waiter is now the sole CPU lease and dynamically regains full threads.
            releaseHolder2.SetResult();
            await holder2Task.WaitAsync(TimeSpan.FromSeconds(10));
            checkWaiterAfterHolder2.SetResult();
            await waiterCheckedAfterHolder2.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(configured, waiterAfterHolder2Dispose);

            releaseWaiter.SetResult();
            await waiterTask.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(configured, waiterAfterOwnDispose);
            Assert.Equal(0, pool.ActiveCpuLeases);
            Assert.Equal(configured, NativeBlas.Threads);
        }

        [Fact]
        public async Task Pool_NestedBeginThreadCap_IntersectsWithLeaseCap_AndRestoresOnInnerDispose()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;

            var config = new TTSConfig
            {
                PoolCapacity = 2,
                MaxQueueDepth = 4,
                QueueTimeoutMs = 15000
            };
            using var pool = new TtsEnginePool(config, _ => new GatedEngine());
            await pool.InitializeAsync();

            var holderEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseHolder = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var holderTask = Task.Run(async () =>
            {
                using var lease = await pool.LeaseAsync();
                holderEntered.SetResult();
                await releaseHolder.Task;
            });

            await holderEntered.Task.WaitAsync(TimeSpan.FromSeconds(10));

            int expectedLeaseCap = Math.Max(1, configured / 2);
            using (var lease = await pool.LeaseAsync())
            {
                Assert.Equal(expectedLeaseCap, NativeBlas.Threads);

                // Tighter nested cap takes minimum (1) and restores to lease cap.
                using (NativeBlas.BeginThreadCap(1))
                    Assert.Equal(1, NativeBlas.Threads);
                Assert.Equal(expectedLeaseCap, NativeBlas.Threads);

                // Wider nested cap does not loosen the pool lease cap.
                using (NativeBlas.BeginThreadCap(configured + 10))
                    Assert.Equal(expectedLeaseCap, NativeBlas.Threads);
                Assert.Equal(expectedLeaseCap, NativeBlas.Threads);

                // Simulated V5Streaming.PushAsync background Task.Run nested BeginThreadCap.
                int bgTight = await Task.Run(() =>
                {
                    using var _ = NativeBlas.BeginThreadCap(1);
                    return NativeBlas.Threads;
                });
                int bgWide = await Task.Run(() =>
                {
                    using var _ = NativeBlas.BeginThreadCap(configured + 10);
                    return NativeBlas.Threads;
                });
                Assert.Equal(1, bgTight);
                Assert.Equal(expectedLeaseCap, bgWide);
                Assert.Equal(expectedLeaseCap, NativeBlas.Threads);
            }

            Assert.Equal(configured, NativeBlas.Threads);
            releaseHolder.SetResult();
            await holderTask.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(0, pool.ActiveCpuLeases);
        }

        [Fact]
        public async Task Router_LeaseAsync_PropagatesDynamicCpuThreadCap()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;

            using var res = new TempResources();
            var config = CreateConfig(res);
            config.PoolCapacity = 2;
            config.MaxQueueDepth = 4;
            config.QueueTimeoutMs = 15000;

            using var router = new TtsModelPoolRouter(config, _ => new GatedEngine());
            await router.InitializeAsync();

            var holderEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseHolder = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var holderTask = Task.Run(async () =>
            {
                using var lease = await router.LeaseAsync("default");
                holderEntered.SetResult();
                await releaseHolder.Task;
            });

            await holderEntered.Task.WaitAsync(TimeSpan.FromSeconds(10));

            using (var lease = await router.LeaseAsync("default"))
            {
                Assert.Equal(Math.Max(1, configured / 2), NativeBlas.Threads);
            }

            Assert.Equal(configured, NativeBlas.Threads);
            releaseHolder.SetResult();
            await holderTask.WaitAsync(TimeSpan.FromSeconds(10));
        }

        [Fact]
        public async Task Router_ConcurrentLeasesAcrossTwoPools_ShareOneCpuBudgetDivisor_AndRestoreOnDispose()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;

            using var res = new TempResources();
            Directory.CreateDirectory(Path.Combine(res.Root, "models_v2", "model-b"));
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 2,
                MaxQueueDepth = 4,
                QueueTimeoutMs = 15000,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default", ModelId = "default" },
                    new Avatar { Id = "avatar-b", ModelId = "model-b" }
                }
            };

            using var router = new TtsModelPoolRouter(config, _ => new GatedEngine());
            await router.InitializeAsync();

            var leaseAEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var checkAAt2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var aCheckedAt2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var checkAAt3 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var aCheckedAt3 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var checkAAt1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var aCheckedAt1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseA = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            int aThreadsAt1 = -1;
            int aThreadsAt2 = -1;
            int aThreadsAt3 = -1;
            int aThreadsBackAt1 = -1;
            int aThreadsAfterDispose = -1;

            var taskA = Task.Run(async () =>
            {
                using (var lease = await router.LeaseAsync("default"))
                {
                    aThreadsAt1 = NativeBlas.Threads;
                    leaseAEntered.SetResult();

                    await checkAAt2.Task;
                    aThreadsAt2 = NativeBlas.Threads;
                    aCheckedAt2.SetResult();

                    await checkAAt3.Task;
                    aThreadsAt3 = NativeBlas.Threads;
                    aCheckedAt3.SetResult();

                    await checkAAt1.Task;
                    aThreadsBackAt1 = NativeBlas.Threads;
                    aCheckedAt1.SetResult();

                    await releaseA.Task;
                }
                aThreadsAfterDispose = NativeBlas.Threads;
            });

            await leaseAEntered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(1, router.SharedCpuBudgetDivisor);
            Assert.Equal(configured, aThreadsAt1);

            var leaseB1Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseB1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int b1ThreadsAt2 = -1;
            var taskB1 = Task.Run(async () =>
            {
                using var lease = await router.LeaseAsync("avatar-b");
                b1ThreadsAt2 = NativeBlas.Threads;
                leaseB1Entered.SetResult();
                await releaseB1.Task;
            });

            await leaseB1Entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(2, router.SharedCpuBudgetDivisor);
            checkAAt2.SetResult();
            await aCheckedAt2.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(Math.Max(1, configured / 2), aThreadsAt2);
            Assert.Equal(Math.Max(1, configured / 2), b1ThreadsAt2);

            var leaseB2Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseB2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int b2ThreadsAt3 = -1;
            int b2BatchWeighted2 = -1;
            var taskB2 = Task.Run(async () =>
            {
                using var lease = await router.LeaseAsync("avatar-b");
                b2ThreadsAt3 = NativeBlas.Threads;
                using (NativeBlas.BeginBatchWeightScope(2))
                    b2BatchWeighted2 = NativeBlas.Threads;
                leaseB2Entered.SetResult();
                await releaseB2.Task;
            });

            await leaseB2Entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(3, router.SharedCpuBudgetDivisor);
            checkAAt3.SetResult();
            await aCheckedAt3.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(Math.Max(1, configured / 3), aThreadsAt3);
            Assert.Equal(Math.Max(1, configured / 3), b2ThreadsAt3);
            Assert.Equal(Math.Clamp(configured * 2 / 3, 1, configured), b2BatchWeighted2);

            releaseB1.SetResult();
            releaseB2.SetResult();
            await Task.WhenAll(taskB1, taskB2).WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(1, router.SharedCpuBudgetDivisor);

            checkAAt1.SetResult();
            await aCheckedAt1.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(configured, aThreadsBackAt1);

            releaseA.SetResult();
            await taskA.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(0, router.SharedCpuBudgetDivisor);
            Assert.Equal(configured, aThreadsAfterDispose);
            Assert.Equal(configured, NativeBlas.Threads);
        }

        [Fact]
        public async Task Pool_HybridVulkanEngines_EnterDynamicCpuCapping_AndKeepFullThreadsWhenSingleLease()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;

            var config = new TTSConfig
            {
                PoolCapacity = 2,
                MaxQueueDepth = 4,
                QueueTimeoutMs = 15000
            };
            using var pool = new TtsEnginePool(
                config,
                _ => new GatedEngine(isVulkanActive: true, hasCpuInferenceStages: true));
            await pool.InitializeAsync();

            var l1Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var checkL1At2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l1CheckedAt2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var checkL1BackAt1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var l1CheckedBackAt1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseL1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            int l1At1 = -1;
            int l1At2 = -1;
            int l1Weighted2At2 = -1;
            int l1FixedCapAt2 = -1;
            int l1BackAt1 = -1;

            var t1 = Task.Run(async () =>
            {
                using var lease = await pool.LeaseAsync();
                Assert.True(lease.Engine.IsVulkanActive);
                Assert.True(lease.Engine.HasCpuInferenceStages);
                l1At1 = NativeBlas.Threads;
                l1Entered.SetResult();

                await checkL1At2.Task;
                l1At2 = NativeBlas.Threads;
                using (NativeBlas.BeginBatchWeightScope(2))
                {
                    l1Weighted2At2 = NativeBlas.Threads;
                    using (NativeBlas.BeginThreadCap(1))
                        l1FixedCapAt2 = NativeBlas.Threads;
                }
                l1CheckedAt2.SetResult();

                await checkL1BackAt1.Task;
                l1BackAt1 = NativeBlas.Threads;
                l1CheckedBackAt1.SetResult();

                await releaseL1.Task;
            });

            await l1Entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(1, pool.ActiveLeases);
            Assert.Equal(1, pool.ActiveCpuLeases);
            Assert.Equal(configured, l1At1);

            var l2Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseL2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int l2At2 = -1;
            var t2 = Task.Run(async () =>
            {
                using var lease = await pool.LeaseAsync();
                Assert.True(lease.Engine.IsVulkanActive);
                Assert.True(lease.Engine.HasCpuInferenceStages);
                l2At2 = NativeBlas.Threads;
                l2Entered.SetResult();
                await releaseL2.Task;
            });

            await l2Entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(2, pool.ActiveLeases);
            Assert.Equal(2, pool.ActiveCpuLeases);
            checkL1At2.SetResult();
            await l1CheckedAt2.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(Math.Max(1, configured / 2), l1At2);
            Assert.Equal(Math.Max(1, configured / 2), l2At2);
            Assert.Equal(configured, l1Weighted2At2);
            Assert.Equal(1, l1FixedCapAt2);

            releaseL2.SetResult();
            await t2.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(1, pool.ActiveCpuLeases);

            checkL1BackAt1.SetResult();
            await l1CheckedBackAt1.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(configured, l1BackAt1);

            releaseL1.SetResult();
            await t1.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(0, pool.ActiveCpuLeases);
            Assert.Equal(configured, NativeBlas.Threads);
        }
    }
}

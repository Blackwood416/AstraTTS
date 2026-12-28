using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using Xunit;

namespace AstraTTS.Tests
{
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
            public int PredictCalls;
            public int PredictStreamCalls;
            public int DisposeCount;
            public int SamplingRate => 32000;

            public GatedEngine(
                Func<string, Task>? onPredict = null,
                Func<string, CancellationToken, Task>? onPredictStream = null)
            {
                _onPredict = onPredict;
                _onPredictStream = onPredictStream;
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
    }
}

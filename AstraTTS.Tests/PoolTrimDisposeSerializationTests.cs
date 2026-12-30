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
    /// <summary>
    /// Verifies per-pool trim/dispose serialization, slot trimming eviction guards,
    /// deferred shared-resource disposal, and concurrent stress safety across
    /// TtsEnginePool and TtsModelPoolRouter.
    /// </summary>
    public class PoolTrimDisposeSerializationTests
    {
        private sealed class LifecycleTrackingEngine : ITtsEngine
        {
            private int _inTrim;
            private int _inDispose;
            private int _overlapCount;
            private int _trimCount;
            private int _disposeCount;

            public int SamplingRate { get; set; } = 32000;
            public EngineMemoryUsage MemoryUsage { get; set; } = new(1024, 512, 256);
            public Func<bool>? OnTrim { get; set; }
            public Action? OnDispose { get; set; }

            public int TrimCount => Volatile.Read(ref _trimCount);
            public int DisposeCount => Volatile.Read(ref _disposeCount);
            public int OverlapCount => Volatile.Read(ref _overlapCount);
            public bool IsInTrim => Volatile.Read(ref _inTrim) > 0;

            public EngineMemoryUsage GetMemoryUsage() => MemoryUsage;

            public bool TrimIdleResources()
            {
                Interlocked.Increment(ref _trimCount);
                Interlocked.Increment(ref _inTrim);
                try
                {
                    if (Volatile.Read(ref _inDispose) > 0 || Volatile.Read(ref _disposeCount) > 0)
                        Interlocked.Increment(ref _overlapCount);

                    if (OnTrim != null)
                        return OnTrim();

                    return true;
                }
                finally
                {
                    Interlocked.Decrement(ref _inTrim);
                }
            }

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public Task LoadAsync(TTSConfig config, CancellationToken cancellationToken) => Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new[] { 0.1f };
            }

            public void Dispose()
            {
                Interlocked.Increment(ref _inDispose);
                try
                {
                    if (Volatile.Read(ref _inTrim) > 0)
                        Interlocked.Increment(ref _overlapCount);

                    Interlocked.Increment(ref _disposeCount);
                    OnDispose?.Invoke();
                }
                finally
                {
                    Interlocked.Decrement(ref _inDispose);
                }
            }
        }

        private sealed class TempResources : IDisposable
        {
            public string Root { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts_trim_lock_" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Root);
            }

            public void CreateModelDir(string baseName, string modelId)
            {
                Directory.CreateDirectory(Path.Combine(Root, baseName, modelId));
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root))
                        Directory.Delete(Root, recursive: true);
                }
                catch { /* best effort */ }
            }
        }

        private static TTSConfig CreateConfig(TempResources res, int poolCapacity = 1, bool reuseMemory = true)
        {
            return new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = poolCapacity,
                ReuseMemory = reuseMemory,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                }
            };
        }

        [Fact]
        public async Task EnginePool_TrimIdleResources_SkipsOverlappingConcurrentCallsWithoutBlocking()
        {
            using var res = new TempResources();
            var config = CreateConfig(res, poolCapacity: 1);

            using var trimEntered = new ManualResetEventSlim(false);
            using var releaseTrim = new ManualResetEventSlim(false);
            var engine = new LifecycleTrackingEngine
            {
                OnTrim = () =>
                {
                    trimEntered.Set();
                    releaseTrim.Wait(TimeSpan.FromSeconds(5));
                    return true;
                }
            };

            using var pool = new TtsEnginePool(config, _ => engine);
            await pool.InitializeAsync();

            var firstTrim = Task.Factory.StartNew(() => pool.TrimIdleResources(), TaskCreationOptions.LongRunning);
            Assert.True(trimEntered.Wait(TimeSpan.FromSeconds(5)));

            // Second concurrent trim must skip immediately via Monitor.TryEnter(_trimLock).
            bool secondResult = pool.TrimIdleResources();
            Assert.False(secondResult);
            Assert.Equal(1, engine.TrimCount);

            releaseTrim.Set();
            Assert.True(await firstTrim.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal(1, engine.TrimCount);
            Assert.Equal(0, engine.OverlapCount);
        }

        [Fact]
        public async Task EnginePool_DisposeDuringActiveTrim_WaitsForTrimThenDisposesAllRetiredEngines()
        {
            using var res = new TempResources();
            var config = CreateConfig(res, poolCapacity: 2, reuseMemory: false);

            using var trimEntered = new ManualResetEventSlim(false);
            using var releaseTrim = new ManualResetEventSlim(false);
            var engines = new List<LifecycleTrackingEngine>();
            int created = 0;

            var pool = new TtsEnginePool(config, _ =>
            {
                int idx = Interlocked.Increment(ref created);
                var engine = new LifecycleTrackingEngine();
                if (idx == 1)
                {
                    engine.OnTrim = () =>
                    {
                        trimEntered.Set();
                        releaseTrim.Wait(TimeSpan.FromSeconds(5));
                        return true;
                    };
                }
                lock (engines) engines.Add(engine);
                return engine;
            });

            await pool.InitializeAsync();
            Assert.Equal(2, engines.Count);

            var trimTask = Task.Factory.StartNew(() => pool.TrimIdleResources(), TaskCreationOptions.LongRunning);
            Assert.True(trimEntered.Wait(TimeSpan.FromSeconds(5)));

            var disposeTask = Task.Factory.StartNew(() => pool.Dispose(), TaskCreationOptions.LongRunning);

            // Give Dispose() a moment to reach _trimLock; neither engine should be disposed yet.
            await Task.Delay(50);
            Assert.False(disposeTask.IsCompleted);
            Assert.All(engines, e => Assert.Equal(0, e.DisposeCount));

            // Releasing the trim allows Dispose() to complete and dispose all retired engines with zero overlap.
            releaseTrim.Set();
            await trimTask.WaitAsync(TimeSpan.FromSeconds(5));
            await disposeTask.WaitAsync(TimeSpan.FromSeconds(5));

            Assert.All(engines, e =>
            {
                Assert.Equal(1, e.DisposeCount);
                Assert.Equal(0, e.OverlapCount);
            });
        }

        [Fact]
        public async Task Router_TrimmingSlot_IsSkippedByEvictIdlePoolsAndAcquireSlot_AndStillEvictsAfterTimeout()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "model1");
            res.CreateModelDir("models_v2", "model2");

            var config = CreateConfig(res);
            config.MaxLoadedModels = 2;
            config.ModelPoolIdleTimeoutSeconds = 60;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });

            var now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            using var trimEntered = new ManualResetEventSlim(false);
            using var releaseTrim = new ManualResetEventSlim(false);
            var engines = new ConcurrentDictionary<string, LifecycleTrackingEngine>();

            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new LifecycleTrackingEngine();
                if (cfg.RuntimeModelId == "model1")
                {
                    engine.OnTrim = () =>
                    {
                        trimEntered.Set();
                        releaseTrim.Wait(TimeSpan.FromSeconds(5));
                        return true;
                    };
                }
                engines[cfg.RuntimeModelId!] = engine;
                return engine;
            }, () => now);
            router.IdleTrimThreshold = TimeSpan.FromSeconds(30);

            await router.InitializeAsync();
            using (await router.LeaseAsync("m1")) { }

            DateTime m1LastUsedBeforeTrim = router.GetPoolStatuses().Single(s => s.Key == "v2:model1").LastUsedUtc.UtcDateTime;

            // Advance past trim threshold (30s) but below idle timeout (60s).
            now = now.AddSeconds(35);
            var trimCall = Task.Factory.StartNew(() => router.EvictIdlePools(now), TaskCreationOptions.LongRunning);
            Assert.True(trimEntered.Wait(TimeSpan.FromSeconds(5)));

            // Concurrent EvictIdlePools even past idle timeout must skip the trimming slot.
            DateTime pastTimeout = now.AddSeconds(40); // 75s after LastUsedUtc
            Assert.Equal(0, router.EvictIdlePools(pastTimeout));
            Assert.Contains("v2:model1", router.ModelKeys);
            Assert.Equal(1, engines["model1"].TrimCount);

            // Capacity eviction in AcquireSlot must also skip the trimming slot.
            await Assert.ThrowsAsync<InvalidOperationException>(() => router.LeaseAsync("m2"));
            Assert.Equal(0, engines["model1"].DisposeCount);

            // Release trim; verify LastUsedUtc was NOT updated by trimming.
            releaseTrim.Set();
            Assert.Equal(0, await trimCall.WaitAsync(TimeSpan.FromSeconds(5)));

            DateTime m1LastUsedAfterTrim = router.GetPoolStatuses().Single(s => s.Key == "v2:model1").LastUsedUtc.UtcDateTime;
            Assert.Equal(m1LastUsedBeforeTrim, m1LastUsedAfterTrim);

            // Because LastUsedUtc was not refreshed, idle eviction past timeout now evicts model1.
            Assert.Equal(1, router.EvictIdlePools(pastTimeout));
            await router.DrainBackgroundDisposalsAsync();
            Assert.DoesNotContain("v2:model1", router.ModelKeys);
            Assert.Equal(1, engines["model1"].DisposeCount);
            Assert.Equal(0, engines["model1"].OverlapCount);
        }

        [Fact]
        public async Task Router_DisposeDuringActiveTrim_DefersSharedResourceDisposalUntilTrimCompletes()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);

            var now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            using var trimEntered = new ManualResetEventSlim(false);
            using var releaseTrim = new ManualResetEventSlim(false);
            var vulkanRegistry = new SharedVulkanRuntimeRegistry();
            var bertRegistry = new SharedBertRegistry();

            LifecycleTrackingEngine? defaultEngine = null;
            var router = new TtsModelPoolRouter(config, _ =>
            {
                defaultEngine = new LifecycleTrackingEngine
                {
                    OnTrim = () =>
                    {
                        trimEntered.Set();
                        releaseTrim.Wait(TimeSpan.FromSeconds(5));
                        return true;
                    }
                };
                return defaultEngine;
            }, () => now, vulkanRegistry: vulkanRegistry, bertRegistry: bertRegistry);
            router.IdleTrimThreshold = TimeSpan.FromSeconds(10);

            await router.InitializeAsync();
            now = now.AddSeconds(15);

            var trimTask = Task.Factory.StartNew(() => router.EvictIdlePools(now), TaskCreationOptions.LongRunning);
            Assert.True(trimEntered.Wait(TimeSpan.FromSeconds(5)));

            // Dispose() blocks on pool.Dispose() -> _trimLock while trim is active, and must not dispose shared registries early.
            var disposeTask = Task.Factory.StartNew(() => router.Dispose(), TaskCreationOptions.LongRunning);
            await Task.Delay(50);

            Assert.False(disposeTask.IsCompleted);
            Assert.Equal(0, defaultEngine!.DisposeCount);
            // SharedVulkanRuntimeRegistry is not yet disposed (EntryCount accessible and Acquire does not throw ODE;
            // we check via reflection on _disposed to avoid creating a real Vulkan device).
            var vkDisposedField = typeof(SharedVulkanRuntimeRegistry).GetField("_disposed", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
            var bertDisposedField = typeof(SharedBertRegistry).GetField("_disposed", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
            Assert.False((bool)vkDisposedField.GetValue(vulkanRegistry)!);
            Assert.False((bool)bertDisposedField.GetValue(bertRegistry)!);

            releaseTrim.Set();
            await trimTask.WaitAsync(TimeSpan.FromSeconds(5));
            await disposeTask.WaitAsync(TimeSpan.FromSeconds(5));

            // Shared resources are disposed once active trim finishes.
            var deadline = DateTime.UtcNow.AddSeconds(5);
            while (!(bool)vkDisposedField.GetValue(vulkanRegistry)! || !(bool)bertDisposedField.GetValue(bertRegistry)!)
            {
                Assert.True(DateTime.UtcNow < deadline, "Timed out waiting for deferred shared resource disposal.");
                await Task.Delay(10);
            }

            Assert.Equal(1, defaultEngine.DisposeCount);
            Assert.Equal(0, defaultEngine.OverlapCount);
        }

        [Fact]
        public async Task Router_InlineEvictIdlePools_IsolatesObjectDisposedExceptionInLeaseAndGetSamplingRate()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");

            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice" });

            var now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new LifecycleTrackingEngine { SamplingRate = 48000 };
                if (cfg.RuntimeModelId == "default")
                {
                    engine.OnTrim = () => throw new ObjectDisposedException("SimulatedBackend");
                }
                return engine;
            }, () => now);
            router.IdleTrimThreshold = TimeSpan.FromSeconds(10);

            await router.InitializeAsync();
            now = now.AddSeconds(20);

            // Both LeaseAsync and GetSamplingRateAsync invoke EvictIdlePools() inline and must succeed despite trim ODE.
            int rate = await router.GetSamplingRateAsync("alice");
            Assert.Equal(48000, rate);

            using var lease = await router.LeaseAsync("alice");
            Assert.Equal(48000, lease.Engine.SamplingRate);
        }

        [Fact]
        public async Task Stress_ConcurrentEvictAcquireAndDispose_ZeroOverlapAndZeroUnexpectedObjectDisposedExceptions()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "m1");
            res.CreateModelDir("models_v2", "m2");
            res.CreateModelDir("models_v2", "m3");

            var allEngines = new ConcurrentBag<LifecycleTrackingEngine>();
            var unexpectedErrors = new ConcurrentQueue<Exception>();

            for (int round = 0; round < 15; round++)
            {
                var config = CreateConfig(res, poolCapacity: 2, reuseMemory: (round % 2) == 0);
                config.MaxLoadedModels = 3;
                config.ModelPoolIdleTimeoutSeconds = 1;
                config.Avatars.Add(new Avatar { Id = "m1", ModelId = "m1" });
                config.Avatars.Add(new Avatar { Id = "m2", ModelId = "m2" });
                config.Avatars.Add(new Avatar { Id = "m3", ModelId = "m3" });

                long clockTicks = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc).Ticks;
                DateTime UtcNow() => new DateTime(Interlocked.Add(ref clockTicks, TimeSpan.FromMilliseconds(250).Ticks), DateTimeKind.Utc);

                var router = new TtsModelPoolRouter(config, _ =>
                {
                    var engine = new LifecycleTrackingEngine
                    {
                        OnTrim = () =>
                        {
                            Thread.SpinWait(500);
                            return true;
                        },
                        OnDispose = () =>
                        {
                            Thread.SpinWait(300);
                        }
                    };
                    allEngines.Add(engine);
                    return engine;
                }, UtcNow);
                router.IdleTrimThreshold = TimeSpan.FromMilliseconds(200);

                await router.InitializeAsync();
                using var cts = new CancellationTokenSource();
                var avatars = new[] { "default", "m1", "m2", "m3" };

                // Eviction / trimming workers (simulating StreamBackgroundService)
                var evictWorkers = Enumerable.Range(0, 2).Select(_ => Task.Factory.StartNew(() =>
                {
                    while (!cts.IsCancellationRequested)
                    {
                        try
                        {
                            router.EvictIdlePools();
                        }
                        catch (Exception ex)
                        {
                            // EvictIdlePools must never throw ObjectDisposedException or any other exception.
                            unexpectedErrors.Enqueue(ex);
                        }
                        Thread.Yield();
                    }
                }, TaskCreationOptions.LongRunning)).ToArray();

                // Lease / GetSamplingRate workers (simulating live requests)
                var requestWorkers = Enumerable.Range(0, 3).Select(w => Task.Factory.StartNew(() =>
                {
                    int i = w;
                    while (!cts.IsCancellationRequested)
                    {
                        string avatar = avatars[(i++) % avatars.Length];
                        try
                        {
                            if ((i & 1) == 0)
                            {
                                using var lease = router.LeaseAsync(avatar).GetAwaiter().GetResult();
                            }
                            else
                            {
                                _ = router.GetSamplingRateAsync(avatar).GetAwaiter().GetResult();
                            }
                        }
                        catch (ObjectDisposedException)
                        {
                            // Expected once router.Dispose() is called at the end of the round.
                        }
                        catch (InvalidOperationException)
                        {
                            // Expected when MaxLoadedModels capacity is temporarily pinned by active leases/trims.
                        }
                        catch (Exception ex)
                        {
                            unexpectedErrors.Enqueue(ex);
                        }
                    }
                }, TaskCreationOptions.LongRunning)).ToArray();

                await Task.Delay(35);
                // Dispose router while evictions, trims, and requests are actively racing.
                router.Dispose();
                cts.Cancel();

                await Task.WhenAll(evictWorkers.Concat(requestWorkers)).WaitAsync(TimeSpan.FromSeconds(10));
            }

            Assert.Empty(unexpectedErrors);
            Assert.NotEmpty(allEngines);
            Assert.All(allEngines, e => Assert.Equal(0, e.OverlapCount));
        }
    }
}

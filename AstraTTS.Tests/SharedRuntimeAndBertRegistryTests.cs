using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    [Collection("Vulkan")]
    public class SharedRuntimeAndBertRegistryTests
    {
        private sealed class TempV2Workspace : IDisposable
        {
            public string Root { get; }
            public string SharedBertPath { get; }

            public TempV2Workspace(bool createSharedBert = true)
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts_shared_reg_" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Root);
                string sharedBertDir = Path.Combine(Root, "shared", "v1_extra", "bert");
                Directory.CreateDirectory(sharedBertDir);
                SharedBertPath = Path.Combine(sharedBertDir, "bert.safetensors");
                if (createSharedBert)
                    File.WriteAllBytes(SharedBertPath, Array.Empty<byte>());
            }

            public string CreateV2ModelDir(string modelId, bool isV5 = false, bool createModelBert = false)
            {
                string dir = Path.Combine(Root, "models_v2", modelId);
                Directory.CreateDirectory(dir);
                File.WriteAllText(
                    Path.Combine(dir, "config.json"),
                    isV5
                        ? """{"model":{"version":"v5turbo"},"data":{"sampling_rate":48000}}"""
                        : """{"model":{"version":"v2ProPlus"},"data":{"sampling_rate":32000}}""");

                var files = isV5
                    ? new[] { "gpt_step.safetensors", "gpt_encoder.safetensors", "ssl.safetensors", "vq_encoder.safetensors", "cfm_step.safetensors", "vocoder.safetensors", "v5_frontend.safetensors", "v5_encp.safetensors", "cfm_cond.safetensors" }
                    : new[] { "gpt_step.safetensors", "gpt_encoder.safetensors", "ssl.safetensors", "vq_encoder.safetensors", "sovits.safetensors" };

                foreach (var f in files)
                    File.WriteAllBytes(Path.Combine(dir, f), Array.Empty<byte>());

                if (createModelBert)
                    File.WriteAllBytes(Path.Combine(dir, "bert.safetensors"), Array.Empty<byte>());

                return dir;
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root))
                        Directory.Delete(Root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        private sealed class CountingBertEncoder : IBertEncoder, IDisposable
        {
            private int _disposeCount;
            public int DisposeCount => Volatile.Read(ref _disposeCount);
            public string ComputeBackend => "FakeBERT";
            public string LoadedPath { get; }

            public CountingBertEncoder(string loadedPath) => LoadedPath = loadedPath;

            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
                => new float[inputIds.Length * 1024];

            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
            {
                long total = 0;
                foreach (var r in repeats) total += r;
                return new float[total * 1024];
            }

            public void Dispose() => Interlocked.Increment(ref _disposeCount);
        }

        private sealed class CancellableFakeEngine : ITtsEngine
        {
            private int _disposeCount;
            public int DisposeCount => Volatile.Read(ref _disposeCount);
            public int SamplingRate { get; set; } = 32000;
            public Func<TTSConfig, CancellationToken, Task>? OnLoadAsync { get; set; }
            public Action? OnDispose { get; set; }

            public Task LoadAsync(TTSConfig config) => LoadAsync(config, CancellationToken.None);

            public async Task LoadAsync(TTSConfig config, CancellationToken cancellationToken)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (OnLoadAsync != null)
                    await OnLoadAsync(config, cancellationToken).ConfigureAwait(false);
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = SamplingRate });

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
                Interlocked.Increment(ref _disposeCount);
                OnDispose?.Invoke();
            }
        }

        private static VulkanRuntime CreateFakeVulkanRuntime(int deviceIndex, bool validation)
        {
            var info = new VulkanDeviceInfo
            {
                DeviceIndex = deviceIndex,
                Name = $"FakeGPU-{deviceIndex}-val:{validation}",
                SubgroupSize = 32,
            };
            return VulkanRuntime.CreateForTest(info);
        }

        private static InferenceEngineV2.ModelLoaderSeams MakeFakeModelSeams(
            Func<string, VulkanRuntime, ISovits>? loadVulkanSovits = null,
            Func<string, int?, IGptStep>? loadGptStep = null)
        {
            return new InferenceEngineV2.ModelLoaderSeams
            {
                LoadGptStep = loadGptStep ?? ((_, _) => new FakeGptStep()),
                LoadVulkanGptEncoder = (_, _) => new FakeGptEncoder("Vulkan GptEncoder"),
                LoadCpuGptEncoder = _ => new FakeGptEncoder("CPU GptEncoder"),
                LoadCpuBert = path => new CountingBertEncoder(path),
                LoadCpuSsl = _ => new FakeSslEncoder(),
                LoadCpuVqEncoder = _ => new FakeVqEncoder(),
                LoadVulkanSovits = loadVulkanSovits ?? ((_, _) => new FakeSovits("Vulkan Sovits")),
                LoadCpuSovits = (_, _) => new FakeSovits("CPU Sovits"),
                LoadVulkanV5CfmStep = (_, _, _, _) => new FakeV5CfmStep("Vulkan CfmStep"),
                LoadCpuV5CfmStep = _ => new FakeV5CfmStep("CPU CfmStep"),
                LoadVulkanV5Vocoder = (_, _) => new FakeV5Vocoder("Vulkan Vocoder"),
                LoadCpuV5Vocoder = (_, _) => new FakeV5Vocoder("CPU Vocoder"),
                LoadCpuV5Frontend = _ => new FakeV5Frontend(),
                LoadVulkanV5Encp = (_, _) => new FakeV5Encp("Vulkan Encp"),
                LoadCpuV5Encp = _ => new FakeV5Encp("CPU Encp"),
                LoadVulkanV5CfmCondition = (_, _) => new FakeV5CfmCondition("Vulkan CfmCond"),
                LoadCpuV5CfmCondition = _ => new FakeV5CfmCondition("CPU CfmCond"),
                SkipWarmup = true,
            };
        }

        [Fact]
        public async Task Router_SharedVulkanRuntime_SameDeviceAndValidation_ReusesInstance_AndDisposesOnlyOnRouterDispose()
        {
            using var ws = new TempV2Workspace();
            ws.CreateV2ModelDir("default", isV5: false);
            ws.CreateV2ModelDir("v5model", isV5: true);

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                V2Accelerator = "vulkan",
                VulkanDeviceIndex = 0,
                VulkanValidation = false,
                ModelPoolIdleTimeoutSeconds = 30,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "v5", ModelId = "v5model" },
                }
            };

            int runtimeCreateCount = 0;
            var createdRuntimes = new List<VulkanRuntime>();
            var vulkanRegistry = new SharedVulkanRuntimeRegistry((dev, val) =>
            {
                Interlocked.Increment(ref runtimeCreateCount);
                var rt = CreateFakeVulkanRuntime(dev, val);
                lock (createdRuntimes) createdRuntimes.Add(rt);
                return rt;
            });
            var bertRegistry = new SharedBertRegistry(path => new CountingBertEncoder(path));

            DateTime now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var createdEngines = new ConcurrentDictionary<string, TtsEngineV2>();

            var router = new TtsModelPoolRouter(
                config,
                cfg =>
                {
                    var engine = new TtsEngineV2(vulkanRegistry, bertRegistry)
                    {
                        SkipG2pAndReferenceForTest = true
                    };
                    engine.InferenceEngine.TestSeams = MakeFakeModelSeams();
                    createdEngines[cfg.RuntimeModelId ?? cfg.DefaultAvatarId] = engine;
                    return engine;
                },
                () => now,
                vulkanRegistry,
                bertRegistry);

            await router.InitializeAsync();
            using (await router.LeaseAsync("v5")) { }

            Assert.Equal(1, runtimeCreateCount);
            Assert.Single(createdRuntimes);
            var sharedRuntime = createdRuntimes[0];

            var defaultEngine = createdEngines["default"];
            var v5Engine = createdEngines["v5model"];
            Assert.Same(sharedRuntime, defaultEngine.InferenceEngine.VulkanRuntimeInstance);
            Assert.Same(sharedRuntime, v5Engine.InferenceEngine.VulkanRuntimeInstance);
            Assert.False(sharedRuntime.IsDisposed);

            bool effectiveValidation = string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION"), "1", StringComparison.Ordinal);
            bool effectiveAllowSoftware = string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE"), "1", StringComparison.Ordinal);
            Assert.Equal(2, vulkanRegistry.GetActiveLeaseCount(0, effectiveValidation, effectiveAllowSoftware));

            // Evicting the v5 pool releases its lease without disposing the shared VulkanRuntime.
            now = now.AddSeconds(60);
            Assert.Equal(1, router.EvictIdlePools(now));
            await router.DrainBackgroundDisposalsAsync();
            Assert.Equal(1, vulkanRegistry.GetActiveLeaseCount(0, effectiveValidation, effectiveAllowSoftware));
            Assert.False(sharedRuntime.IsDisposed);

            // Disposing the router disposes remaining pools and deterministically disposes the shared VulkanRuntime.
            router.Dispose();
            Assert.Equal(0, vulkanRegistry.GetActiveLeaseCount(0, effectiveValidation, effectiveAllowSoftware));
            Assert.True(sharedRuntime.IsDisposed);
        }

        [Fact]
        public void SharedVulkanRuntimeRegistry_SeparatesDistinctKeys_AndFallbackReleasesLeaseWithoutDisposingRuntime()
        {
            var created = new List<VulkanRuntime>();
            using var registry = new SharedVulkanRuntimeRegistry((dev, val) =>
            {
                var rt = CreateFakeVulkanRuntime(dev, val);
                created.Add(rt);
                return rt;
            });

            using (var l1 = registry.Acquire(0, false))
            using (var l2 = registry.Acquire(0, false))
            using (var l3 = registry.Acquire(1, false))
            using (var l4 = registry.Acquire(0, true))
            {
                Assert.Same(l1.Runtime, l2.Runtime);
                Assert.NotSame(l1.Runtime, l3.Runtime);
                Assert.NotSame(l1.Runtime, l4.Runtime);
                Assert.Equal(3, created.Count);
            }

            // All leases released, but registry still owns runtimes until registry.Dispose().
            Assert.All(created, rt => Assert.False(rt.IsDisposed));

            // Verify InferenceEngineV2 fallback releases its lease without disposing the shared runtime.
            using var ws = new TempV2Workspace();
            string v2Dir = ws.CreateV2ModelDir("default", isV5: false, createModelBert: true);
            var cfg = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                V2Accelerator = "vulkan",
                VulkanDeviceIndex = 0,
                VulkanValidation = false,
                VulkanFallbackToCpu = true,
            };

            using (var inf = new InferenceEngineV2
            {
                TestSeams = MakeFakeModelSeams(loadVulkanSovits: (_, _) => throw new VulkanException("forced sovits fallback"))
            })
            {
                inf.LoadModels(v2Dir, cfg, sharedBertBackend: null, ownsBertBackend: true, vulkanRegistry: registry);
                Assert.Null(inf.VulkanRuntimeInstance);
                Assert.Equal(0, registry.GetActiveLeaseCount(0, false));
                Assert.False(created[0].IsDisposed);
            }

            registry.Dispose();
            Assert.All(created, rt => Assert.True(rt.IsDisposed));
        }

        [Fact]
        public async Task Router_SharedBertRegistry_SharesEncoderAndBatcherAcrossThreePools_AndKeepsAliveUntilRouterDispose()
        {
            using var ws = new TempV2Workspace(createSharedBert: true);
            ws.CreateV2ModelDir("default", isV5: false);
            ws.CreateV2ModelDir("model_a", isV5: true);
            ws.CreateV2ModelDir("model_b", isV5: false);

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                V2Accelerator = "cpu",
                ModelPoolIdleTimeoutSeconds = 30,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "a", ModelId = "model_a" },
                    new Avatar { Id = "b", ModelId = "model_b" },
                }
            };

            int encoderCreateCount = 0;
            var createdEncoders = new List<CountingBertEncoder>();
            var bertRegistry = new SharedBertRegistry(path =>
            {
                Interlocked.Increment(ref encoderCreateCount);
                var enc = new CountingBertEncoder(path);
                lock (createdEncoders) createdEncoders.Add(enc);
                return enc;
            });
            var vulkanRegistry = new SharedVulkanRuntimeRegistry(CreateFakeVulkanRuntime);

            DateTime now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var createdEngines = new ConcurrentDictionary<string, TtsEngineV2>();

            var router = new TtsModelPoolRouter(
                config,
                cfg =>
                {
                    var engine = new TtsEngineV2(vulkanRegistry, bertRegistry)
                    {
                        SkipG2pAndReferenceForTest = true
                    };
                    engine.InferenceEngine.TestSeams = MakeFakeModelSeams();
                    createdEngines[cfg.RuntimeModelId ?? cfg.DefaultAvatarId] = engine;
                    return engine;
                },
                () => now,
                vulkanRegistry,
                bertRegistry);

            await router.InitializeAsync();
            using (await router.LeaseAsync("a")) { }
            using (await router.LeaseAsync("b")) { }

            Assert.Equal(1, encoderCreateCount);
            Assert.Single(createdEncoders);
            var sharedEncoder = createdEncoders[0];

            var defEngine = createdEngines["default"];
            var engineA = createdEngines["model_a"];
            var engineB = createdEngines["model_b"];

            Assert.Same(sharedEncoder, defEngine.BertEncoder);
            Assert.Same(sharedEncoder, engineA.BertEncoder);
            Assert.Same(sharedEncoder, engineB.BertEncoder);
            Assert.NotNull(defEngine.BertBatcher);
            Assert.Same(defEngine.BertBatcher, engineA.BertBatcher);
            Assert.Same(defEngine.BertBatcher, engineB.BertBatcher);
            Assert.Equal(3, bertRegistry.GetActiveLeaseCount(ws.SharedBertPath));
            Assert.Equal(0, sharedEncoder.DisposeCount);

            // Evicting model_a and model_b must NOT dispose the shared BERT encoder or batcher while default uses it.
            now = now.AddSeconds(60);
            Assert.Equal(2, router.EvictIdlePools(now));
            await router.DrainBackgroundDisposalsAsync();

            Assert.Equal(1, bertRegistry.GetActiveLeaseCount(ws.SharedBertPath));
            Assert.Equal(0, sharedEncoder.DisposeCount);

            // The shared BertBatcher must still be usable by the remaining pool.
            var output = defEngine.BertBatcher!.Encode(new long[] { 101, 102 }, new long[] { 1, 1 }, new long[] { 0, 0 });
            Assert.Equal(2 * 1024, output.Length);

            // Disposing the router disposes the shared BERT encoder deterministically once.
            router.Dispose();
            Assert.Equal(0, bertRegistry.GetActiveLeaseCount(ws.SharedBertPath));
            Assert.Equal(1, sharedEncoder.DisposeCount);
        }

        [Fact]
        public void SharedBertRegistry_CanonicalizesPaths_ToSingleInstance()
        {
            using var ws = new TempV2Workspace(createSharedBert: true);
            string nonCanonical = Path.Combine(
                Path.GetDirectoryName(ws.SharedBertPath)!,
                ".",
                "..",
                "bert",
                "bert.safetensors");

            int createCount = 0;
            using var registry = new SharedBertRegistry(path =>
            {
                Interlocked.Increment(ref createCount);
                return new CountingBertEncoder(path);
            });

            using var lease1 = registry.Acquire(ws.SharedBertPath);
            using var lease2 = registry.Acquire(nonCanonical);

            Assert.Equal(1, createCount);
            Assert.Same(lease1.Encoder, lease2.Encoder);
            Assert.Same(lease1.Batcher, lease2.Batcher);
        }

        [Fact]
        public async Task Router_EvictIdlePools_DoesNotBlockCallerOnSlowDispose_AndRouterDisposeDrains()
        {
            using var ws = new TempV2Workspace();
            ws.CreateV2ModelDir("default");
            ws.CreateV2ModelDir("slow");

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                ModelPoolIdleTimeoutSeconds = 30,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "slow", ModelId = "slow" },
                }
            };

            using var disposeStarted = new ManualResetEventSlim(false);
            using var allowDispose = new ManualResetEventSlim(false);
            using var disposeCompleted = new ManualResetEventSlim(false);
            CancellableFakeEngine? slowEngine = null;
            DateTime now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);

            var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new CancellableFakeEngine();
                if ((cfg.RuntimeModelId ?? cfg.DefaultAvatarId) == "slow")
                {
                    slowEngine = engine;
                    engine.OnDispose = () =>
                    {
                        disposeStarted.Set();
                        allowDispose.Wait(TimeSpan.FromSeconds(30));
                        disposeCompleted.Set();
                    };
                }
                return engine;
            }, () => now);

            await router.InitializeAsync();
            using (await router.LeaseAsync("slow")) { }

            now = now.AddSeconds(60);
            var sw = Stopwatch.StartNew();
            int evicted = router.EvictIdlePools(now);
            sw.Stop();

            Assert.Equal(1, evicted);
            Assert.Equal(1, router.PoolCount);
            Assert.False(disposeCompleted.IsSet, "EvictIdlePools waited for slow disposal to complete");
            Assert.True(sw.Elapsed < TimeSpan.FromSeconds(5), $"EvictIdlePools blocked caller for {sw.ElapsedMilliseconds}ms");
            Assert.True(disposeStarted.Wait(TimeSpan.FromSeconds(30)), "Background disposal worker did not start");

            // Router.Dispose must wait for the in-progress background disposal to complete.
            var disposeTask = Task.Run(() => router.Dispose());
            await Task.Delay(50);
            Assert.False(disposeTask.IsCompleted);

            allowDispose.Set();
            await disposeTask.WaitAsync(TimeSpan.FromSeconds(30));
            Assert.True(disposeCompleted.IsSet, "Router.Dispose did not wait for background disposal to complete");
            Assert.NotNull(slowEngine);
            Assert.Equal(1, slowEngine!.DisposeCount);
        }

        [Fact]
        public async Task Router_AcquireSlotLruEviction_DoesNotBlockCallerOnSlowDispose()
        {
            using var ws = new TempV2Workspace();
            ws.CreateV2ModelDir("default");
            ws.CreateV2ModelDir("m1");
            ws.CreateV2ModelDir("m2");

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                MaxLoadedModels = 2,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "m1", ModelId = "m1" },
                    new Avatar { Id = "m2", ModelId = "m2" },
                }
            };

            using var disposeStarted = new ManualResetEventSlim(false);
            using var allowDispose = new ManualResetEventSlim(false);
            using var disposeCompleted = new ManualResetEventSlim(false);
            CancellableFakeEngine? m1Engine = null;

            var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new CancellableFakeEngine();
                if ((cfg.RuntimeModelId ?? cfg.DefaultAvatarId) == "m1")
                {
                    m1Engine = engine;
                    engine.OnDispose = () =>
                    {
                        disposeStarted.Set();
                        allowDispose.Wait(TimeSpan.FromSeconds(30));
                        disposeCompleted.Set();
                    };
                }
                return engine;
            });

            await router.InitializeAsync();
            using (await router.LeaseAsync("m1")) { }

            var sw = Stopwatch.StartNew();
            using (await router.LeaseAsync("m2")) { }
            sw.Stop();

            Assert.False(disposeCompleted.IsSet, "AcquireSlot LRU eviction waited for slow disposal to complete");
            Assert.True(sw.Elapsed < TimeSpan.FromSeconds(5), $"AcquireSlot LRU eviction blocked caller for {sw.ElapsedMilliseconds}ms");
            Assert.True(disposeStarted.Wait(TimeSpan.FromSeconds(30)), "Background disposal worker did not start");

            allowDispose.Set();
            router.Dispose();
            Assert.True(disposeCompleted.IsSet, "Router.Dispose did not wait for background disposal to complete");
            Assert.NotNull(m1Engine);
            Assert.Equal(1, m1Engine!.DisposeCount);
        }

        [Fact]
        public async Task Router_AsyncDisposal_LogsExceptionsWithoutCrashing_AndContinuesDraining()
        {
            using var ws = new TempV2Workspace();
            ws.CreateV2ModelDir("default");
            ws.CreateV2ModelDir("bad");
            ws.CreateV2ModelDir("good");

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                ModelPoolIdleTimeoutSeconds = 10,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "bad", ModelId = "bad" },
                    new Avatar { Id = "good", ModelId = "good" },
                }
            };

            var loggedErrors = new ConcurrentBag<Exception>();
            DateTime now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            CancellableFakeEngine? goodEngine = null;

            using var router = new TtsModelPoolRouter(
                config,
                cfg =>
                {
                    var engine = new CancellableFakeEngine();
                    if ((cfg.RuntimeModelId ?? cfg.DefaultAvatarId) == "bad")
                    {
                        // TtsEnginePool catches per-engine exceptions; also verify AsyncDisposalQueue directly below.
                        engine.OnDispose = () => throw new InvalidOperationException("engine dispose boom");
                    }
                    else if ((cfg.RuntimeModelId ?? cfg.DefaultAvatarId) == "good")
                    {
                        goodEngine = engine;
                    }
                    return engine;
                },
                () => now,
                disposalErrorLogger: ex => loggedErrors.Add(ex));

            await router.InitializeAsync();
            using (await router.LeaseAsync("bad")) { }
            using (await router.LeaseAsync("good")) { }

            now = now.AddSeconds(30);
            Assert.Equal(2, router.EvictIdlePools(now));
            await router.DrainBackgroundDisposalsAsync();
            Assert.NotNull(goodEngine);
            Assert.Equal(1, goodEngine!.DisposeCount);

            // Also verify AsyncDisposalQueue directly logs throwing IDisposable and keeps processing.
            var queueErrors = new ConcurrentBag<Exception>();
            int secondDisposed = 0;
            using (var queue = new AsyncDisposalQueue(capacity: 4, errorLogger: ex => queueErrors.Add(ex)))
            {
                queue.Enqueue(new ThrowingDisposable());
                queue.Enqueue(new ActionDisposable(() => Interlocked.Increment(ref secondDisposed)));
                await queue.WaitForIdleAsync();
            }

            Assert.Single(queueErrors);
            Assert.Equal(1, secondDisposed);
        }

        [Fact]
        public async Task Router_CancelColdLoad_InLeaseAsync_ThrowsOperationCanceled_PreservesSharedSlot_AndAllowsSubsequentReuse()
        {
            using var ws = new TempV2Workspace();
            ws.CreateV2ModelDir("default");
            ws.CreateV2ModelDir("alice");

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "alice", ModelId = "alice" },
                }
            };

            var loadStarted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseLoad = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            int aliceAttempts = 0;
            var aliceEngines = new List<CancellableFakeEngine>();

            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new CancellableFakeEngine();
                if ((cfg.RuntimeModelId ?? cfg.DefaultAvatarId) == "alice")
                {
                    lock (aliceEngines) aliceEngines.Add(engine);
                    engine.OnLoadAsync = async (_, ct) =>
                    {
                        if (Interlocked.Increment(ref aliceAttempts) == 1)
                        {
                            loadStarted.TrySetResult(true);
                            await releaseLoad.Task.WaitAsync(ct).ConfigureAwait(false);
                        }
                    };
                }
                return engine;
            });

            await router.InitializeAsync();
            Assert.Equal(1, router.PoolCount);

            using var cts = new CancellationTokenSource();
            var leaseTask = router.LeaseAsync("alice", cts.Token);
            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            cts.Cancel();

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => leaseTask);
            Assert.Equal(2, router.PoolCount);
            Assert.Single(aliceEngines);
            Assert.Equal(0, aliceEngines[0].DisposeCount);

            // Release the shared cold load; subsequent non-cancelled request reuses the same pool without reloading.
            releaseLoad.TrySetResult(true);
            using (var lease = await router.LeaseAsync("alice")) { }
            Assert.Equal(2, router.PoolCount);
            Assert.Single(aliceEngines);
            Assert.Equal(0, aliceEngines[0].DisposeCount);
        }

        [Fact]
        public async Task Router_DisposeDuringColdLoad_InInitializeAsync_DisposesPartiallyLoadedEngines_AndRemovesSlot()
        {
            using var ws = new TempV2Workspace();
            ws.CreateV2ModelDir("default");

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                PoolCapacity = 2,
                ReuseMemory = false,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };

            var secondLoadStarted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var secondLoadCancelled = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            int loadIndex = 0;
            var engines = new List<CancellableFakeEngine>();

            var router = new TtsModelPoolRouter(config, _ =>
            {
                var engine = new CancellableFakeEngine();
                lock (engines) engines.Add(engine);
                engine.OnLoadAsync = async (_, ct) =>
                {
                    int idx = Interlocked.Increment(ref loadIndex);
                    if (idx == 2)
                    {
                        secondLoadStarted.TrySetResult(true);
                        try
                        {
                            await Task.Delay(TimeSpan.FromSeconds(30), ct).ConfigureAwait(false);
                        }
                        finally
                        {
                            if (ct.IsCancellationRequested)
                                secondLoadCancelled.TrySetResult(true);
                        }
                    }
                };
                return engine;
            });

            var initTask = router.InitializeAsync();
            await secondLoadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            router.Dispose();

            await secondLoadCancelled.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await Assert.ThrowsAnyAsync<ObjectDisposedException>(() => initTask);
            Assert.Equal(0, router.PoolCount);
            Assert.False(router.IsInitialized);
            Assert.Equal(2, engines.Count);
            Assert.All(engines, e => Assert.Equal(1, e.DisposeCount));
        }

        [Fact]
        public async Task TtsEngineV2_CancelDuringLoad_ReleasesSharedVulkanAndBertLeases()
        {
            using var ws = new TempV2Workspace(createSharedBert: true);
            ws.CreateV2ModelDir("default", isV5: false);

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                V2Accelerator = "vulkan",
                VulkanDeviceIndex = 0,
                VulkanValidation = false,
            };

            VulkanRuntime? sharedRuntime = null;
            CountingBertEncoder? sharedEncoder = null;
            using var vulkanRegistry = new SharedVulkanRuntimeRegistry((dev, val) =>
            {
                sharedRuntime = CreateFakeVulkanRuntime(dev, val);
                return sharedRuntime;
            });
            using var bertRegistry = new SharedBertRegistry(path =>
            {
                sharedEncoder = new CountingBertEncoder(path);
                return sharedEncoder;
            });

            using var cts = new CancellationTokenSource();
            using var engine = new TtsEngineV2(vulkanRegistry, bertRegistry)
            {
                SkipG2pAndReferenceForTest = true
            };
            engine.InferenceEngine.TestSeams = MakeFakeModelSeams(
                loadGptStep: (_, _) =>
                {
                    cts.Cancel();
                    cts.Token.ThrowIfCancellationRequested();
                    return new FakeGptStep();
                });

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.LoadAsync(config, cts.Token));

            bool effectiveValidation = string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION"), "1", StringComparison.Ordinal);
            bool effectiveAllowSoftware = string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE"), "1", StringComparison.Ordinal);
            Assert.Equal(0, vulkanRegistry.GetActiveLeaseCount(0, effectiveValidation, effectiveAllowSoftware));
            Assert.Equal(0, bertRegistry.GetActiveLeaseCount(ws.SharedBertPath));
            Assert.NotNull(sharedEncoder);
            Assert.Equal(0, sharedEncoder!.DisposeCount);
            if (sharedRuntime != null)
                Assert.False(sharedRuntime.IsDisposed);
        }

        [Fact]
        public async Task Router_DisposeWithInFlightLease_DefersRegistryDisposalUntilLeaseReturned()
        {
            using var ws = new TempV2Workspace(createSharedBert: true);
            ws.CreateV2ModelDir("default", isV5: false);

            var config = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                V2Accelerator = "vulkan",
                VulkanDeviceIndex = 0,
                VulkanValidation = false,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };

            VulkanRuntime? sharedRuntime = null;
            CountingBertEncoder? sharedEncoder = null;
            var vulkanRegistry = new SharedVulkanRuntimeRegistry((dev, val) =>
            {
                sharedRuntime = CreateFakeVulkanRuntime(dev, val);
                return sharedRuntime;
            });
            var bertRegistry = new SharedBertRegistry(path =>
            {
                sharedEncoder = new CountingBertEncoder(path);
                return sharedEncoder;
            });

            var router = new TtsModelPoolRouter(
                config,
                _ =>
                {
                    var engine = new TtsEngineV2(vulkanRegistry, bertRegistry)
                    {
                        SkipG2pAndReferenceForTest = true
                    };
                    engine.InferenceEngine.TestSeams = MakeFakeModelSeams();
                    return engine;
                },
                null,
                vulkanRegistry,
                bertRegistry);

            await router.InitializeAsync();
            var lease = await router.LeaseAsync("default");

            router.Dispose();
            // Shared resources stay alive while an active lease is still in flight.
            Assert.NotNull(sharedRuntime);
            Assert.NotNull(sharedEncoder);
            Assert.False(sharedRuntime!.IsDisposed);
            Assert.Equal(0, sharedEncoder!.DisposeCount);

            // Returning the last lease deterministically disposes both shared resources.
            lease.Dispose();
            Assert.True(sharedRuntime.IsDisposed);
            Assert.Equal(1, sharedEncoder.DisposeCount);
        }

        private sealed class ThrowingDisposable : IDisposable
        {
            public void Dispose() => throw new InvalidOperationException("disposal failure");
        }

        private sealed class ActionDisposable : IDisposable
        {
            private readonly Action _action;
            public ActionDisposable(Action action) => _action = action;
            public void Dispose() => _action();
        }

        private sealed class FakeGptStep : IGptStep, IDisposable
        {
            public string ComputeBackend => "FakeGptStep";
            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int step)
                => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeGptEncoder(string backend) : IGptEncoder, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
                => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeSslEncoder : ISslEncoder, IDisposable
        {
            public string ComputeBackend => "FakeSsl";
            public float[] Extract(float[] audio16k) => Array.Empty<float>();
            public void Dispose() { }
        }

        private sealed class FakeVqEncoder : IVqEncoder, IDisposable
        {
            public string ComputeBackend => "FakeVq";
            public long[] Encode(float[] sslContent) => Array.Empty<long>();
            public void Dispose() { }
        }

        private sealed class FakeSovits(string backend) : ISovits, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => Array.Empty<float>();
            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeV5CfmStep(string backend) : IV5CfmStep, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public float[] Step(float[] x, int frames, float t, float[] staticCond) => Array.Empty<float>();
            public void Dispose() { }
        }

        private sealed class FakeV5Vocoder(string backend) : IV5Vocoder, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public float[] Synthesize(float[] deNormalizedMel, int frames) => Array.Empty<float>();
            public void Dispose() { }
        }

        private sealed class FakeV5Frontend : IV5Frontend, IDisposable
        {
            public string ComputeBackend => "FakeFrontend";
            public (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k)
                => (Array.Empty<float>(), 0, Array.Empty<float>(), 0);
            public void Dispose() { }
        }

        private sealed class FakeV5Encp(string backend) : IV5Encp, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones, long[] targetSemantic, long[] targetPhones, float[] referSpec, int referSpecLen)
                => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeV5CfmCondition(string backend) : IV5CfmCondition, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
                => throw new NotImplementedException();
            public void Dispose() { }
        }
    }
}

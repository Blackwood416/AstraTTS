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
    /// 多模型目录路由测试：不需要真实模型权重，使用临时资源目录 + 假引擎验证
    /// Avatar.ModelId/自动目录探测、V1/V2 路由、惰性初始化、失败重试、释放语义以及 SDK 选项透传。
    /// </summary>
    public class MultiModelRoutingTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            private int _loadCount;
            private int _disposeCount;

            public TTSConfig? Config { get; private set; }
            public TtsOptions? LastOptions { get; private set; }
            public string? LastText { get; private set; }
            public int LoadCount => Volatile.Read(ref _loadCount);
            public int DisposeCount => Volatile.Read(ref _disposeCount);
            public int SamplingRate { get; set; } = 32000;
            public Func<TTSConfig, Task>? OnLoad { get; set; }
            public Action? OnDispose { get; set; }
            public EngineMemoryUsage MemoryUsage { get; set; }
            public int TrimCount => Volatile.Read(ref _trimCount);
            private int _trimCount;

            public EngineMemoryUsage GetMemoryUsage() => MemoryUsage;

            public bool TrimIdleResources()
            {
                Interlocked.Increment(ref _trimCount);
                if (MemoryUsage.DeviceWorkspaceBytes > 0 || MemoryUsage.HostKvCacheBytes > 0)
                {
                    MemoryUsage = new EngineMemoryUsage(MemoryUsage.DeviceWeightBytes, 0, 0);
                    return true;
                }
                return false;
            }

            public async Task LoadAsync(TTSConfig config)
            {
                Config = config;
                Interlocked.Increment(ref _loadCount);
                if (OnLoad != null)
                    await OnLoad(config).ConfigureAwait(false);
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                LastText = text;
                LastOptions = options;
                return Task.FromResult(new TtsResult
                {
                    Audio = new[] { 0.1f },
                    TokenCount = 1,
                    SampleRate = SamplingRate
                });
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                LastText = text;
                LastOptions = options;
                await Task.Yield();
                yield return new[] { 0.1f };
            }

            public void Dispose()
            {
                Interlocked.Increment(ref _disposeCount);
                OnDispose?.Invoke();
            }
        }

        private sealed class TempResources : IDisposable
        {
            public string Root { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts_routing_" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Root);
            }

            public string CreateModelDir(string baseName, string modelId)
            {
                string dir = Path.Combine(Root, baseName, modelId);
                Directory.CreateDirectory(dir);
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
                    // best effort temp cleanup
                }
            }
        }

        private static TTSConfig CreateConfig(TempResources res, bool useEngineV2 = true, int poolCapacity = 1)
        {
            return new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = useEngineV2,
                PoolCapacity = poolCapacity,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                }
            };
        }

        [Fact]
        public async Task Router_ModelId_RoutesToExplicitModelDirectory_AndLeavesOriginalConfigUnchanged()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            var loaded = new List<(FakeEngine Engine, TTSConfig Config)>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new FakeEngine();
                lock (loaded) loaded.Add((engine, cfg));
                return engine;
            });

            await router.InitializeAsync();
            using (var lease = await router.LeaseAsync("alice")) { }

            var defaultCfg = loaded.Single(x => x.Config.RuntimeModelId == "default").Config;
            var aliceCfg = loaded.Single(x => x.Config.RuntimeModelId == "alice_model").Config;

            Assert.True(defaultCfg.UseEngineV2);
            Assert.Equal("default", defaultCfg.DefaultAvatarId);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "default"), defaultCfg.ModelsV2Dir);
            Assert.True(aliceCfg.UseEngineV2);
            Assert.Equal("default", aliceCfg.DefaultAvatarId);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "alice_model"), aliceCfg.ModelsV2Dir);

            // 原始配置不能被克隆过程修改。
            Assert.Equal("default", config.DefaultAvatarId);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "default"), config.ModelsV2Dir);
            Assert.Equal(new[] { "v2:alice_model", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());
            Assert.Equal(2, router.PoolCount);
        }

        [Fact]
        public async Task Router_AutoDetectsAvatarModelDirectory_AndFallsBackToDefault()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice" }); // models_v2/alice 存在 -> 自动路由
            config.Avatars.Add(new Avatar { Id = "bob" });   // 无对应目录 -> 回退默认模型

            var loadedConfigs = new List<TTSConfig>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                lock (loadedConfigs) loadedConfigs.Add(cfg);
                return new FakeEngine();
            });

            await router.InitializeAsync();
            using (var lease = await router.LeaseAsync("alice")) { }
            using (var lease = await router.LeaseAsync("bob")) { }
            await Assert.ThrowsAsync<TtsValidationException>(() => router.LeaseAsync("ghost"));

            Assert.Contains(loadedConfigs, c =>
                c.RuntimeModelId == "alice" &&
                c.DefaultAvatarId == "default" &&
                c.ModelsV2Dir == Path.Combine(res.Root, "models_v2", "alice"));
            Assert.Equal(2, router.PoolCount);
            Assert.Equal(2, loadedConfigs.Count);

            Assert.Equal("v2:default", router.ResolveRoute(null).Key);
            Assert.Equal("v2:default", router.ResolveRoute("bob").Key);
            Assert.Equal("v2:default", router.ResolveRoute("ghost").Key);
            Assert.Equal("v2:alice", router.ResolveRoute("alice").Key);
        }

        [Fact]
        public async Task Router_RoutesPerAvatarEngineKind_WithMatchingBaseDirectory()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v1", "legacy");
            var config = CreateConfig(res, useEngineV2: true);
            config.Avatars.Add(new Avatar { Id = "legacy", UseEngineV2 = false }); // models_v1/legacy 自动探测
            config.Avatars.Add(new Avatar { Id = "v2explicit", ModelId = "custom_v2" });

            var loaded = new List<TTSConfig>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                lock (loaded) loaded.Add(cfg);
                return new FakeEngine();
            });

            await router.InitializeAsync();
            using (var lease = await router.LeaseAsync("legacy")) { }
            using (var lease = await router.LeaseAsync("v2explicit")) { }

            var legacyCfg = loaded.Single(c => c.RuntimeModelId == "legacy");
            Assert.False(legacyCfg.UseEngineV2);
            Assert.Equal("default", legacyCfg.DefaultAvatarId);
            Assert.Equal(Path.Combine(res.Root, "models_v1", "legacy"), legacyCfg.ModelsV1Dir);
            Assert.Equal(legacyCfg.ModelsV1Dir, legacyCfg.V1TtsDir);

            var v2Cfg = loaded.Single(c => c.RuntimeModelId == "custom_v2");
            Assert.True(v2Cfg.UseEngineV2);
            Assert.Equal("default", v2Cfg.DefaultAvatarId);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "custom_v2"), v2Cfg.ModelsV2Dir);

            Assert.Contains("v1:legacy", router.ModelKeys);
            Assert.Contains("v2:custom_v2", router.ModelKeys);
        }

        [Fact]
        public async Task Router_GlobalV1_AvatarOverrideV2_RoutesToV2Model()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v1", "default");
            var config = CreateConfig(res, useEngineV2: false);
            config.Avatars.Add(new Avatar { Id = "modern", UseEngineV2 = true, ModelId = "modern_v2" });

            var loaded = new List<TTSConfig>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                lock (loaded) loaded.Add(cfg);
                return new FakeEngine();
            });

            await router.InitializeAsync();
            var defaultCfg = loaded.Single(c => c.RuntimeModelId == "default");
            Assert.False(defaultCfg.UseEngineV2);
            Assert.Equal(Path.Combine(res.Root, "models_v1", "default"), defaultCfg.ModelsV1Dir);

            using (var lease = await router.LeaseAsync("modern")) { }
            var modernCfg = loaded.Single(c => c.RuntimeModelId == "modern_v2");
            Assert.True(modernCfg.UseEngineV2);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "modern_v2"), modernCfg.ModelsV2Dir);
            Assert.Contains("v1:default", router.ModelKeys);
            Assert.Contains("v2:modern_v2", router.ModelKeys);
        }

        [Fact]
        public async Task Router_InitializeAsync_LoadsOnlyDefault_OtherModelsLazyLoadOnce()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            var factoryCalls = new List<TTSConfig>();
            var engines = new List<FakeEngine>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new FakeEngine();
                lock (factoryCalls)
                {
                    factoryCalls.Add(cfg);
                    engines.Add(engine);
                }
                return engine;
            });

            await router.InitializeAsync();

            Assert.True(router.IsInitialized);
            Assert.Equal(1, router.PoolCount);
            Assert.Equal(new[] { "v2:default" }, router.ModelKeys);
            Assert.Single(factoryCalls);
            Assert.Equal("default", factoryCalls[0].RuntimeModelId);

            using (var lease = await router.LeaseAsync("alice")) { }
            using (var lease = await router.LeaseAsync("alice")) { }

            Assert.Equal(2, router.PoolCount);
            Assert.Equal(2, factoryCalls.Count);
            Assert.Equal(1, factoryCalls.Count(c => c.RuntimeModelId == "alice_model"));
            Assert.Equal(1, engines.Single(e => e.Config?.RuntimeModelId == "alice_model").LoadCount);
            Assert.Equal(1, engines.Single(e => e.Config?.RuntimeModelId == "default").LoadCount);
        }

        [Fact]
        public async Task Router_ConcurrentLeases_InitializeEachModelOnce()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });
            config.Avatars.Add(new Avatar { Id = "bob", ModelId = "bob_model" });

            var factoryCalls = new ConcurrentDictionary<string, int>();
            var loadCalls = new ConcurrentDictionary<string, int>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                factoryCalls.AddOrUpdate(cfg.RuntimeModelId!, 1, (_, v) => v + 1);
                return new FakeEngine
                {
                    OnLoad = async c =>
                    {
                        loadCalls.AddOrUpdate(c.RuntimeModelId!, 1, (_, v) => v + 1);
                        await Task.Delay(40).ConfigureAwait(false);
                    }
                };
            });

            var tasks = new List<Task>();
            for (int i = 0; i < 4; i++)
            {
                tasks.Add(Task.Run(async () =>
                {
                    using var lease = await router.LeaseAsync("alice");
                }));
                tasks.Add(Task.Run(async () =>
                {
                    using var lease = await router.LeaseAsync("bob");
                }));
            }
            await Task.WhenAll(tasks);

            Assert.Equal(1, factoryCalls["alice_model"]);
            Assert.Equal(1, factoryCalls["bob_model"]);
            Assert.Equal(1, loadCalls["alice_model"]);
            Assert.Equal(1, loadCalls["bob_model"]);
            Assert.Equal(2, router.PoolCount);
        }

        [Fact]
        public async Task Router_FailedModelLoad_DisposesPartialPool_AndRetrySucceeds()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            int aliceAttempts = 0;
            var engines = new List<FakeEngine>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new FakeEngine();
                if (cfg.RuntimeModelId == "alice_model")
                {
                    engine.OnLoad = _ =>
                    {
                        if (Interlocked.Increment(ref aliceAttempts) == 1)
                            throw new InvalidOperationException("fake model load failure");
                        return Task.CompletedTask;
                    };
                }
                lock (engines) engines.Add(engine);
                return engine;
            });

            await router.InitializeAsync();
            await Assert.ThrowsAsync<InvalidOperationException>(() => router.LeaseAsync("alice"));

            Assert.Equal(1, router.PoolCount); // 失败的池已移除
            var failedEngine = engines.Single(e => e.Config?.RuntimeModelId == "alice_model");
            Assert.Equal(1, failedEngine.DisposeCount);

            using (var lease = await router.LeaseAsync("alice")) { }

            Assert.Equal(2, router.PoolCount);
            Assert.Equal(2, aliceAttempts);
            var aliceEngines = engines.Where(e => e.Config?.RuntimeModelId == "alice_model").ToList();
            Assert.Equal(2, aliceEngines.Count);
            Assert.Equal(1, aliceEngines.Count(e => e.DisposeCount == 1));
            Assert.Equal(1, aliceEngines.Count(e => e.DisposeCount == 0));
        }

        [Fact]
        public async Task Router_DisposeWithInFlightLease_DefersEngineDisposal_AndIsIdempotent()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            FakeEngine? engine = null;
            var router = new TtsModelPoolRouter(config, _ =>
            {
                engine = new FakeEngine();
                return engine;
            });

            await router.InitializeAsync();
            var lease = await router.LeaseAsync("default");
            Assert.Equal(1, router.ActiveLeases);
            Assert.Equal(0, router.Available);

            router.Dispose();
            Assert.NotNull(engine);
            Assert.Equal(0, engine!.DisposeCount);
            Assert.False(router.IsInitialized);
            await Assert.ThrowsAsync<ObjectDisposedException>(() => router.LeaseAsync("default"));

            lease.Dispose();
            Assert.Equal(1, engine.DisposeCount);
            lease.Dispose(); // idempotent
            Assert.Equal(1, engine.DisposeCount);

            router.Dispose(); // idempotent
            Assert.Equal(1, engine.DisposeCount);
        }

        [Fact]
        public async Task Router_DisposeWhileInitializing_AbortsInitialization_AndDisposesEngine()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            var loadStarted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var allowLoadFinish = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            FakeEngine? engine = null;
            var router = new TtsModelPoolRouter(config, _ =>
            {
                engine = new FakeEngine
                {
                    OnLoad = async _ =>
                    {
                        loadStarted.TrySetResult(true);
                        await allowLoadFinish.Task.ConfigureAwait(false);
                    }
                };
                return engine;
            });

            var initTask = router.InitializeAsync();
            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            router.Dispose();
            allowLoadFinish.TrySetResult(true);

            await Assert.ThrowsAnyAsync<ObjectDisposedException>(() => initTask);
            Assert.NotNull(engine);
            Assert.Equal(1, engine!.DisposeCount);
        }

        [Fact]
        public async Task Router_AggregatesCapacityLeasesAvailableAndSamplingRate()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 2);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            using var router = new TtsModelPoolRouter(config, cfg => new FakeEngine
            {
                SamplingRate = cfg.RuntimeModelId == "alice_model" ? 48000 : 32000
            });

            Assert.Equal(2, router.Capacity);
            Assert.False(router.IsInitialized);
            Assert.Equal(32000, router.SamplingRate);

            // 默认池尚未初始化时，采样率取任意已初始化池。
            using (var aliceLease = await router.LeaseAsync("alice"))
            {
                Assert.False(router.IsInitialized);
                Assert.Equal(48000, router.SamplingRate);
                Assert.Equal(1, router.PoolCount);
                Assert.Equal(1, router.ActiveLeases);
            }

            await router.InitializeAsync();
            Assert.True(router.IsInitialized);
            Assert.Equal(2, router.PoolCount);
            Assert.Equal(32000, router.SamplingRate); // 默认池已初始化 -> 优先默认池
            Assert.Equal(4, router.Available);        // 默认池容量 2 + alice 池空闲 2

            using (var lease1 = await router.LeaseAsync("alice"))
            using (var lease2 = await router.LeaseAsync("alice"))
            {
                Assert.Equal(2, router.ActiveLeases);
                Assert.Equal(2, router.Available); // 默认池空闲 2 + alice 池空闲 0
                Assert.Equal(32000, router.SamplingRate);
            }

            Assert.Equal(0, router.ActiveLeases);
            Assert.Equal(4, router.Available);
        }

        [Fact]
        public async Task Sdk_OptionsAvatarIdAndReferenceId_ArePassedThrough_AndRouteModel()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar
            {
                Id = "alice",
                ModelId = "alice_model",
                References = new List<ReferenceAudio>
                {
                    new ReferenceAudio { Id = "ref2", AudioPath = "ref2.wav", Text = "hi" },
                    new ReferenceAudio { Id = "ref3", AudioPath = "ref3.wav", Text = "hello" },
                }
            });

            var engines = new List<FakeEngine>();
            using var sdk = new AstraTtsSdk(config, cfg =>
            {
                var engine = new FakeEngine();
                lock (engines) engines.Add(engine);
                return engine;
            });

            await sdk.InitializeAsync();

            // 通过 options.AvatarId/ReferenceId 路由，不传方法参数。
            var options = new TtsOptions { AvatarId = "alice", ReferenceId = "ref2" };
            await sdk.PredictAsync("hello", options);

            var aliceEngine = engines.Single(e => e.Config?.RuntimeModelId == "alice_model");
            Assert.Equal("alice", aliceEngine.LastOptions!.AvatarId);
            Assert.Equal("ref2", aliceEngine.LastOptions.ReferenceId);
            Assert.Equal("alice", options.AvatarId); // 不修改调用方 options
            Assert.Equal("ref2", options.ReferenceId);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "alice_model"), aliceEngine.Config!.ModelsV2Dir);

            // 流式路径同样透传并路由。
            options = new TtsOptions { AvatarId = "alice", ReferenceId = "ref3" };
            int chunks = 0;
            await foreach (var _ in sdk.PredictStreamAsync("hello stream", options))
                chunks++;
            Assert.True(chunks > 0);
            Assert.Equal("alice", aliceEngine.LastOptions!.AvatarId);
            Assert.Equal("ref3", aliceEngine.LastOptions.ReferenceId);

            // 显式参数优先于 options。
            await sdk.PredictAsync(
                "hello",
                new TtsOptions { AvatarId = "alice", ReferenceId = "ref2" },
                avatarId: "default",
                referenceId: "ref9");
            var defaultEngine = engines.Single(e => e.Config?.RuntimeModelId == "default");
            Assert.Equal("default", defaultEngine.LastOptions!.AvatarId);
            Assert.Equal("ref9", defaultEngine.LastOptions.ReferenceId);

            // 两者都未提供时回退 DefaultAvatarId / null ReferenceId。
            await sdk.PredictAsync("hello", new TtsOptions());
            Assert.Equal("default", defaultEngine.LastOptions!.AvatarId);
            Assert.Null(defaultEngine.LastOptions.ReferenceId);
        }

        [Fact]
        public async Task Router_PoolConfig_ClonesSettingsWithoutSharingMutableState()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 3);
            config.ReuseMemory = false;
            config.MaxLoadedModels = 5;
            config.MaxVramBudgetBytes = 4L << 30;
            config.MaxKvCacheBudgetBytes = 512L << 20;
            config.UseDirectML = true;
            config.VulkanModules = new List<string> { "cfm", "vocoder" };
            config.AllowedBrowseRoots = new List<string> { res.Root };
            config.G2P.PriorityMode = 2;
            config.G2P.Languages = new List<string> { "zh", "ja" };
            config.Inference.SampleSteps = 8;
            config.Inference.CfgRate = 1.3f;
            config.Inference.V5StreamCoreFrames = 160;
            config.Inference.V5StreamCoreFramesMax = 568;
            config.Avatars[0].References.Add(new ReferenceAudio { Id = "ref0", AudioPath = "ref0.wav", Text = "hi" });

            var loaded = new List<TTSConfig>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                lock (loaded) loaded.Add(cfg);
                return new FakeEngine();
            });

            await router.InitializeAsync();
            var poolConfig = loaded.First();
            Assert.All(loaded, c => Assert.Equal(3, c.PoolCapacity));

            // 克隆后修改原配置不应影响已创建的池配置。
            config.Avatars[0].Id = "mutated";
            config.Avatars[0].References.Clear();
            config.G2P.Languages!.Add("en");
            config.VulkanModules!.Add("sovits");
            config.AllowedBrowseRoots!.Add("elsewhere");
            config.Inference.V5StreamCoreFrames = 320;
            config.Inference.V5StreamCoreFramesMax = 400;

            Assert.Equal(res.Root, poolConfig.ResourcesDir);
            Assert.Equal(3, poolConfig.PoolCapacity);
            Assert.False(poolConfig.ReuseMemory);
            Assert.Equal(5, poolConfig.MaxLoadedModels);
            Assert.Equal(4L << 30, poolConfig.MaxVramBudgetBytes);
            Assert.Equal(512L << 20, poolConfig.MaxKvCacheBudgetBytes);
            Assert.True(poolConfig.UseDirectML);
            Assert.Equal(2, poolConfig.G2P.PriorityMode);
            Assert.Equal(new[] { "zh", "ja" }, poolConfig.G2P.Languages);
            Assert.Equal(8, poolConfig.Inference.SampleSteps);
            Assert.Equal(1.3f, poolConfig.Inference.CfgRate);
            Assert.Equal(160, poolConfig.Inference.V5StreamCoreFrames);
            Assert.Equal(568, poolConfig.Inference.V5StreamCoreFramesMax);
            Assert.Equal(new[] { "cfm", "vocoder" }, poolConfig.VulkanModules);
            Assert.Equal(new[] { res.Root }, poolConfig.AllowedBrowseRoots);
            Assert.Equal("default", poolConfig.Avatars.Single().Id);
            Assert.Single(poolConfig.Avatars.Single().References);
        }

        [Fact]
        public async Task Sdk_ApplyConfigAsync_SwapsRouter_AndDisposesOldPools()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice_model");
            var config1 = CreateConfig(res);
            var config2 = CreateConfig(res);
            config2.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            var engines = new List<FakeEngine>();
            using var sdk = new AstraTtsSdk(config1, cfg =>
            {
                var engine = new FakeEngine();
                lock (engines) engines.Add(engine);
                return engine;
            });

            await sdk.InitializeAsync();
            var oldDefaultEngine = engines.Single();

            await sdk.ApplyConfigAsync(config2);
            Assert.Same(config2, sdk.Config);
            Assert.Equal(1, oldDefaultEngine.DisposeCount);

            await sdk.PredictAsync("hello", new TtsOptions { AvatarId = "alice", ReferenceId = "ref" });
            var aliceEngine = engines.Single(e => e.Config?.RuntimeModelId == "alice_model");
            Assert.Equal("alice", aliceEngine.LastOptions!.AvatarId);
            Assert.Equal("ref", aliceEngine.LastOptions.ReferenceId);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "alice_model"), aliceEngine.Config!.ModelsV2Dir);
        }

        [Fact]
        public async Task Router_GetSamplingRateAsync_ResolvesPerAvatarRate_AndLazilyInitializesPool()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "v5model");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "v5", ModelId = "v5model" });

            var loaded = new List<FakeEngine>();
            using var sdk = new AstraTtsSdk(config, cfg =>
            {
                var engine = new FakeEngine
                {
                    SamplingRate = cfg.RuntimeModelId == "v5model" ? 48000 : 32000
                };
                lock (loaded) loaded.Add(engine);
                return engine;
            });

            await sdk.InitializeAsync();
            Assert.Equal(32000, sdk.SamplingRate);
            Assert.Single(loaded);

            int v5Rate = await sdk.GetSamplingRateAsync("v5");
            Assert.Equal(48000, v5Rate);
            Assert.Equal(2, loaded.Count);
            Assert.Equal(32000, sdk.SamplingRate);

            int defaultRate = await sdk.GetSamplingRateAsync(null);
            Assert.Equal(32000, defaultRate);
            Assert.Equal(2, loaded.Count);
        }

        [Fact]
        public async Task Router_EvictsIdlePools_AfterTimeout_AndKeepsDefaultAndActiveLeasePools()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "v5model");
            res.CreateModelDir("models_v2", "idlemodel");
            var config = CreateConfig(res);
            config.ModelPoolIdleTimeoutSeconds = 60;
            config.Avatars.Add(new Avatar { Id = "v5", ModelId = "v5model" });
            config.Avatars.Add(new Avatar { Id = "idle", ModelId = "idlemodel" });

            DateTime now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var engines = new List<FakeEngine>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new FakeEngine
                {
                    SamplingRate = cfg.RuntimeModelId == "v5model" ? 48000 : 32000
                };
                lock (engines) engines.Add(engine);
                return engine;
            }, () => now);

            await router.InitializeAsync();
            using (await router.LeaseAsync("idle")) { }
            var lease = await router.LeaseAsync("v5");
            Assert.Equal(3, router.PoolCount);

            now = now.AddSeconds(61);
            // 空闲非默认池 idlemodel 被回收；默认池固定保留；v5 有活跃租约保留
            Assert.Equal(1, router.EvictIdlePools(now));
            Assert.Equal(2, router.PoolCount);
            Assert.True(router.IsInitialized);
            var statuses = router.GetPoolStatuses();
            Assert.Equal(new[] { "v2:default", "v2:v5model" }, statuses.Select(s => s.Key).ToArray());
            var v5Status = statuses.Single(s => s.Key == "v2:v5model");
            Assert.Equal("v5model", v5Status.ModelId);
            Assert.True(v5Status.Initialized);
            Assert.Equal(48000, v5Status.SamplingRate);
            Assert.Equal(1, v5Status.ActiveLeases);

            lease.Dispose();
            now = now.AddSeconds(61);
            Assert.Equal(1, router.EvictIdlePools(now));
            await router.DrainBackgroundDisposalsAsync();
            Assert.Equal(1, router.PoolCount);
            Assert.True(router.IsInitialized);
            Assert.Equal(new[] { "v2:default" }, router.ModelKeys);

            Assert.Equal(0, engines.Single(e => e.Config?.RuntimeModelId == "default").DisposeCount);
            Assert.Equal(1, engines.Single(e => e.Config?.RuntimeModelId == "idlemodel").DisposeCount);
            Assert.Equal(1, engines.Single(e => e.Config?.RuntimeModelId == "v5model").DisposeCount);
        }

        [Fact]
        public async Task Router_MaxLoadedModels_EvictsLeastRecentlyUsedIdleNonDefaultPool_AndPinsDefault()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.MaxLoadedModels = 3;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });
            config.Avatars.Add(new Avatar { Id = "m3", ModelId = "model3" });

            DateTime now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var engines = new List<FakeEngine>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new FakeEngine();
                lock (engines) engines.Add(engine);
                return engine;
            }, () => now);

            await router.InitializeAsync(); // default at T=0

            now = now.AddSeconds(10);
            using (await router.LeaseAsync("m1")) { } // model1 at T=10

            now = now.AddSeconds(10);
            using (await router.LeaseAsync("m2")) { } // model2 at T=20

            // Touch model1 at T=30 so model2 becomes the least-recently-used idle non-default pool.
            now = now.AddSeconds(10);
            using (await router.LeaseAsync("m1")) { }

            Assert.Equal(3, router.PoolCount);

            // Loading model3 at capacity (3) must evict model2, keeping default (pinned) and model1 (MRU).
            now = now.AddSeconds(10);
            using (await router.LeaseAsync("m3")) { }
            await router.DrainBackgroundDisposalsAsync();

            Assert.Equal(3, router.PoolCount);
            Assert.True(router.IsInitialized);
            Assert.Equal(
                new[] { "v2:default", "v2:model1", "v2:model3" },
                router.ModelKeys.OrderBy(k => k).ToArray());

            Assert.Equal(0, engines.Single(e => e.Config?.RuntimeModelId == "default").DisposeCount);
            Assert.Equal(0, engines.Single(e => e.Config?.RuntimeModelId == "model1").DisposeCount);
            Assert.Equal(1, engines.Single(e => e.Config?.RuntimeModelId == "model2").DisposeCount);
            Assert.Equal(0, engines.Single(e => e.Config?.RuntimeModelId == "model3").DisposeCount);
        }

        [Fact]
        public async Task Router_MaxLoadedModels_FailsFast_WhenAllSlotsPinnedOrBusy()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.MaxLoadedModels = 2;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });

            var engines = new List<FakeEngine>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new FakeEngine();
                lock (engines) engines.Add(engine);
                return engine;
            });

            await router.InitializeAsync();
            using var activeLease = await router.LeaseAsync("m1");
            Assert.Equal(2, router.PoolCount);

            // default is pinned and m1 is actively leased -> cannot evict anything to load m2.
            var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => router.LeaseAsync("m2"));
            Assert.Contains("capacity", ex.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Equal(2, router.PoolCount);
            Assert.True(router.IsInitialized);
            Assert.All(engines, e => Assert.Equal(0, e.DisposeCount));
        }

        [Fact]
        public async Task Router_MaxLoadedModelsOne_NeverEvictsDefaultPool()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.MaxLoadedModels = 1;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });

            using var router = new TtsModelPoolRouter(config, _ => new FakeEngine());
            await router.InitializeAsync();

            var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => router.LeaseAsync("m1"));
            Assert.Contains("capacity", ex.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Equal(1, router.PoolCount);
            Assert.True(router.IsInitialized);
            Assert.Equal(new[] { "v2:default" }, router.ModelKeys);
        }

        [Fact]
        public async Task Router_ReturningLeaseAfterLongSynthesis_RefreshesLastUsedUtc_AndPreventsImmediateEviction()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.ModelPoolIdleTimeoutSeconds = 60;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });

            DateTime now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var engines = new List<FakeEngine>();
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new FakeEngine();
                lock (engines) engines.Add(engine);
                return engine;
            }, () => now);

            await router.InitializeAsync();
            var lease = await router.LeaseAsync("m1");

            // Long synthesis runs for 90 seconds (> 60s idle timeout) before returning the lease.
            now = now.AddSeconds(90);
            lease.Dispose();

            // 30 seconds after lease return (T=120): only 30s idle, must NOT be evicted.
            now = now.AddSeconds(30);
            Assert.Equal(0, router.EvictIdlePools(now));
            Assert.Equal(2, router.PoolCount);

            // 61 seconds after lease return (T=151): now idle past timeout, must be evicted while default stays.
            now = now.AddSeconds(31);
            Assert.Equal(1, router.EvictIdlePools(now));
            await router.DrainBackgroundDisposalsAsync();
            Assert.Equal(1, router.PoolCount);
            Assert.True(router.IsInitialized);
            Assert.Equal(0, engines.Single(e => e.Config?.RuntimeModelId == "default").DisposeCount);
            Assert.Equal(1, engines.Single(e => e.Config?.RuntimeModelId == "model1").DisposeCount);
        }

        [Fact]
        public async Task Router_DoesNotEvict_WhenIdleTimeoutDisabled()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.ModelPoolIdleTimeoutSeconds = 0;
            using var router = new TtsModelPoolRouter(config, _ => new FakeEngine(), () => new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc));

            await router.InitializeAsync();
            Assert.Equal(0, router.EvictIdlePools(new DateTime(2030, 1, 1, 0, 0, 0, DateTimeKind.Utc)));
            Assert.Equal(1, router.PoolCount);
        }

        [Fact]
        public async Task Sdk_PredictBatchAsync_PreservesOrder_AndIsolatesItemErrors()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            using var sdk = new AstraTtsSdk(config, _ => new FakeEngine());
            await sdk.InitializeAsync();

            var results = await sdk.PredictBatchAsync(new[]
            {
                new TtsBatchRequestItem("first"),
                new TtsBatchRequestItem("   "),
                new TtsBatchRequestItem("third", AvatarId: "default"),
            });

            Assert.Equal(3, results.Length);
            Assert.True(results[0].Success);
            Assert.Equal("first", results[0].Text);
            Assert.Equal(0, results[0].Index);
            Assert.False(results[1].Success);
            Assert.Equal(1, results[1].Index);
            Assert.Contains("empty", results[1].Error, StringComparison.OrdinalIgnoreCase);
            Assert.True(results[2].Success);
            Assert.Equal("third", results[2].Text);
            Assert.Equal(2, results[2].Index);
        }

        [Fact]
        public async Task Sdk_PredictBatchStreamAsync_YieldsAllItems_AndIsolatesItemErrors()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            using var sdk = new AstraTtsSdk(config, _ => new FakeEngine());
            await sdk.InitializeAsync();

            var results = new List<TtsBatchItemResult>();
            await foreach (var r in sdk.PredictBatchStreamAsync(new[]
            {
                new TtsBatchRequestItem("first"),
                new TtsBatchRequestItem("   "),
                new TtsBatchRequestItem("third", AvatarId: "default"),
            }))
            {
                results.Add(r);
            }

            Assert.Equal(3, results.Count);
            var byIndex = results.ToDictionary(r => r.Index);
            Assert.True(byIndex[0].Success);
            Assert.Equal("first", byIndex[0].Text);
            Assert.False(byIndex[1].Success);
            Assert.Contains("empty", byIndex[1].Error, StringComparison.OrdinalIgnoreCase);
            Assert.True(byIndex[2].Success);
            Assert.Equal("third", byIndex[2].Text);
        }

        [Fact]
        public async Task Sdk_PredictAsync_ObservesCancellationBeforeLease()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            int factoryCalls = 0;
            using var sdk = new AstraTtsSdk(config, _ =>
            {
                Interlocked.Increment(ref factoryCalls);
                return new FakeEngine();
            });

            using var cts = new CancellationTokenSource();
            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(
                () => sdk.PredictAsync("hello", cancellationToken: cts.Token));
            Assert.Equal(0, factoryCalls);
        }

        [Fact]
        public async Task Router_LeaseAsync_UnknownAvatar_ThrowsValidationExceptionBeforeAcquireSlot_WithZeroEvictions()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "shared_v2");
            res.CreateModelDir("models_v2", "model1");
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = false,
                MaxLoadedModels = 2,
                PoolCapacity = 1,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "chenxing", ModelId = "shared_v2", UseEngineV2 = true },
                    new Avatar { Id = "m1", ModelId = "model1", UseEngineV2 = true },
                }
            };

            var engines = new List<FakeEngine>();
            using var router = new TtsModelPoolRouter(config, _ =>
            {
                var engine = new FakeEngine();
                lock (engines) engines.Add(engine);
                return engine;
            });

            await router.InitializeAsync();
            using (await router.LeaseAsync("m1")) { }

            Assert.Equal(2, router.PoolCount);
            Assert.Equal(0, router.ActiveLeases);
            Assert.Equal(2, router.Available);

            await Assert.ThrowsAsync<TtsValidationException>(() => router.LeaseAsync("nonexistent"));
            await Assert.ThrowsAsync<TtsValidationException>(() => router.GetSamplingRateAsync("nonexistent"));

            Assert.Equal(2, router.PoolCount);
            Assert.Equal(2, engines.Count);
            Assert.Equal(0, router.ActiveLeases);
            Assert.Equal(2, router.Available);
            Assert.Equal(
                new[] { "v2:model1", "v2:shared_v2" },
                router.ModelKeys.OrderBy(k => k).ToArray());
            Assert.All(engines, e => Assert.Equal(0, e.DisposeCount));
        }

        [Fact]
        public void Router_ResolveRoute_SecondaryAvatarWithoutModelDir_InheritsDefaultCustomModelIdAndUseEngineV2()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "shared_v2");
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = false,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default", ModelId = "shared_v2", UseEngineV2 = true },
                    new Avatar { Id = "secondary" },
                }
            };

            using var router = new TtsModelPoolRouter(config, _ => new FakeEngine());

            var defaultRoute = router.ResolveRoute(null);
            var secondaryRoute = router.ResolveRoute("secondary");

            Assert.Equal(("v2:shared_v2", "shared_v2", true), defaultRoute);
            Assert.Equal(defaultRoute, secondaryRoute);
        }

        [Fact]
        public void Router_CreatePoolConfig_PreservesDefaultAvatarId_DirectsModelDirs_AndIgnoresOverrideOnSave()
        {
            using var res = new TempResources();
            var source = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = false,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "chenxing", ModelId = "shared_v2" }
                }
            };

            var poolConfig = TtsModelPoolRouter.CreatePoolConfig(source, "shared_v2", useEngineV2: true);

            Assert.Equal("default", poolConfig.DefaultAvatarId);
            Assert.Equal("shared_v2", poolConfig.RuntimeModelId);
            Assert.True(poolConfig.UseEngineV2);
            Assert.Equal(Path.Combine(res.Root, "models_v1", "shared_v2"), poolConfig.ModelsV1Dir);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "shared_v2"), poolConfig.ModelsV2Dir);

            // 原始配置未受影响
            Assert.Null(source.RuntimeModelId);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "default"), source.ModelsV2Dir);

            // 持久化 JSON/YAML 不应包含 RuntimeModelId 字段
            string jsonPath = Path.Combine(res.Root, "pool.json");
            string yamlPath = Path.Combine(res.Root, "pool.yaml");
            poolConfig.Save(jsonPath);
            poolConfig.Save(yamlPath);
            Assert.DoesNotContain("RuntimeModelId", File.ReadAllText(jsonPath), StringComparison.Ordinal);
            Assert.DoesNotContain("RuntimeModelId", File.ReadAllText(yamlPath), StringComparison.Ordinal);
        }

        [Fact]
        public async Task Sdk_LegacyConfig_DefaultSynthesisAndResolveReference_SucceedWhenDefaultAvatarIdNotInAvatars()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "chenxing");
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                Avatars = new List<Avatar>
                {
                    new Avatar
                    {
                        Id = "chenxing",
                        References = new List<ReferenceAudio>
                        {
                            new ReferenceAudio { Id = "ref1", AudioPath = "ref1.wav", Text = "你好" }
                        }
                    }
                }
            };

            (Avatar Avatar, ReferenceAudio Reference)? initResolved = null;
            (Avatar Avatar, ReferenceAudio Reference)? predictResolved = null;
            TTSConfig? loadedPoolConfig = null;

            using var sdk = new AstraTtsSdk(config, _ =>
            {
                var engine = new FakeEngine();
                engine.OnLoad = cfg =>
                {
                    loadedPoolConfig = cfg;
                    // 模拟 TtsEngineV2.PrepareDefaultReference -> EnsureReference(null, null)
                    initResolved = TtsEngineV2.ResolveReference(cfg, null, null);
                    return Task.CompletedTask;
                };
                return engine;
            });

            await sdk.InitializeAsync();
            Assert.NotNull(loadedPoolConfig);
            Assert.Equal("default", loadedPoolConfig!.DefaultAvatarId);
            Assert.Equal(Path.Combine(res.Root, "models_v2", "chenxing"), loadedPoolConfig.ModelsV2Dir);
            Assert.NotNull(initResolved);
            Assert.Equal("chenxing", initResolved!.Value.Avatar.Id);
            Assert.Equal("ref1", initResolved.Value.Reference.Id);

            // 模拟默认合成：PrepareOptions 会填充 opt.AvatarId = config.DefaultAvatarId ("default")
            var result = await sdk.PredictAsync("今天天气不错");
            Assert.NotNull(result);
            predictResolved = TtsEngineV2.ResolveReference(loadedPoolConfig, config.DefaultAvatarId, null);
            Assert.Equal("chenxing", predictResolved.Value.Avatar.Id);
            Assert.Equal("ref1", predictResolved.Value.Reference.Id);
        }

        [Fact]
        public async Task Router_MaxVramBudgetBytes_Zero_DisablesByteEviction()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            res.CreateModelDir("models_v2", "bob");
            var config = CreateConfig(res);
            config.MaxVramBudgetBytes = 0; // disabled (backward-compatible default)
            config.Avatars.Add(new Avatar { Id = "alice" });
            config.Avatars.Add(new Avatar { Id = "bob" });

            using var router = new TtsModelPoolRouter(config, _ => new FakeEngine
            {
                MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 1_000_000_000L, DeviceWorkspaceBytes: 100_000_000L, HostKvCacheBytes: 96L << 20)
            });

            await router.InitializeAsync();
            using (var _ = await router.LeaseAsync("alice")) { }
            using (var _ = await router.LeaseAsync("bob")) { }

            Assert.Equal(3, router.PoolCount);
        }

        [Fact]
        public async Task Router_MaxVramBudgetBytes_EvictsLruIdleNonDefaultPools_AndPinsDefault()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            res.CreateModelDir("models_v2", "bob");
            res.CreateModelDir("models_v2", "carol");

            var config = CreateConfig(res);
            config.MaxVramBudgetBytes = 1000; // fits 2 pools of 400 bytes each (800 <= 1000), not 3 (1200 > 1000)
            config.Avatars.Add(new Avatar { Id = "alice" });
            config.Avatars.Add(new Avatar { Id = "bob" });
            config.Avatars.Add(new Avatar { Id = "carol" });

            DateTime now = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var engines = new Dictionary<string, FakeEngine>(StringComparer.Ordinal);
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 350, DeviceWorkspaceBytes: 50, HostKvCacheBytes: 100)
                };
                lock (engines) engines[cfg.RuntimeModelId!] = eng;
                return eng;
            }, () => now);

            await router.InitializeAsync();
            now = now.AddSeconds(1);
            using (var _ = await router.LeaseAsync("alice")) { }
            Assert.Equal(new[] { "v2:alice", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());

            // Verify memory accounting is exposed via ModelPoolStatus.
            var statuses = router.GetPoolStatuses();
            Assert.All(statuses, s =>
            {
                Assert.Equal(350, s.DeviceWeightBytes);
                Assert.Equal(50, s.DeviceWorkspaceBytes);
                Assert.Equal(100, s.HostKvCacheBytes);
            });

            // Loading bob exceeds 1000 bytes (400 + 400 + 400 = 1200 > 1000) -> evicts LRU idle non-default alice, keeps default.
            now = now.AddSeconds(1);
            using (var _ = await router.LeaseAsync("bob")) { }
            await router.DrainBackgroundDisposalsAsync();

            Assert.Equal(new[] { "v2:bob", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());
            Assert.Equal(1, engines["alice"].DisposeCount);
            Assert.Equal(0, engines["default"].DisposeCount);

            // Loading carol evicts bob and still keeps default pinned.
            now = now.AddSeconds(1);
            using (var _ = await router.LeaseAsync("carol")) { }
            await router.DrainBackgroundDisposalsAsync();

            Assert.Equal(new[] { "v2:carol", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());
            Assert.Equal(1, engines["bob"].DisposeCount);
            Assert.Equal(0, engines["default"].DisposeCount);
        }

        [Fact]
        public async Task Router_MaxVramBudgetBytes_FailsFast_WhenAllPoolsPinnedOrActive()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            res.CreateModelDir("models_v2", "bob");

            var config = CreateConfig(res);
            config.MaxVramBudgetBytes = 1000;
            config.Avatars.Add(new Avatar { Id = "alice" });
            config.Avatars.Add(new Avatar { Id = "bob" });

            var engines = new Dictionary<string, FakeEngine>(StringComparer.Ordinal);
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 400, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 0)
                };
                lock (engines) engines[cfg.RuntimeModelId!] = eng;
                return eng;
            });

            await router.InitializeAsync();
            using var activeAlice = await router.LeaseAsync("alice");

            // Both default (pinned) and alice (active lease) cannot be evicted.
            var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => router.LeaseAsync("bob"));
            Assert.Contains("VRAM budget", ex.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("v2:bob", ex.Message, StringComparison.Ordinal);

            Assert.Equal(new[] { "v2:alice", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());
            Assert.Equal(0, engines["alice"].DisposeCount);
            Assert.Equal(0, engines["default"].DisposeCount);
        }

        [Fact]
        public async Task Router_MaxKvCacheBudgetBytes_EvictsLruIdleNonDefaultPool()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            res.CreateModelDir("models_v2", "bob");

            var config = CreateConfig(res);
            config.MaxKvCacheBudgetBytes = 250; // fits 2 pools of 100 bytes each, not 3
            config.Avatars.Add(new Avatar { Id = "alice" });
            config.Avatars.Add(new Avatar { Id = "bob" });

            DateTime now = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            using var router = new TtsModelPoolRouter(config, _ => new FakeEngine
            {
                MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 0, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 100)
            }, () => now);

            await router.InitializeAsync();
            now = now.AddSeconds(1);
            using (var _ = await router.LeaseAsync("alice")) { }
            now = now.AddSeconds(1);
            using (var _ = await router.LeaseAsync("bob")) { }
            await router.DrainBackgroundDisposalsAsync();

            Assert.Equal(new[] { "v2:bob", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());
        }

        [Fact]
        public async Task Router_EvictIdlePools_TrimsIdlePoolsIncludingDefault_WithoutTrimmingActivePools()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");

            var config = CreateConfig(res);
            config.ModelPoolIdleTimeoutSeconds = 0; // no eviction, only idle resource trimming
            config.Avatars.Add(new Avatar { Id = "alice" });

            DateTime now = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var engines = new Dictionary<string, FakeEngine>(StringComparer.Ordinal);
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 500, DeviceWorkspaceBytes: 200, HostKvCacheBytes: 96L << 20)
                };
                lock (engines) engines[cfg.RuntimeModelId!] = eng;
                return eng;
            }, () => now);
            router.IdleTrimThreshold = TimeSpan.FromSeconds(10);

            await router.InitializeAsync();
            using var activeAlice = await router.LeaseAsync("alice");

            // Advance past trim threshold while alice is active and default is idle.
            now = now.AddSeconds(15);
            int evicted = router.EvictIdlePools(now);
            Assert.Equal(0, evicted);
            Assert.Equal(1, engines["default"].TrimCount);
            Assert.Equal(0, engines["alice"].TrimCount);
            Assert.Equal(0, engines["default"].MemoryUsage.DeviceWorkspaceBytes);
            Assert.Equal(0, engines["default"].MemoryUsage.HostKvCacheBytes);
            Assert.Equal(500, engines["default"].MemoryUsage.DeviceWeightBytes);

            // Release alice and advance past trim threshold -> alice is now trimmed too.
            activeAlice.Dispose();
            now = now.AddSeconds(15);
            router.EvictIdlePools(now);
            Assert.Equal(1, engines["alice"].TrimCount);
            Assert.Equal(0, engines["alice"].MemoryUsage.DeviceWorkspaceBytes);
            Assert.Equal(0, engines["alice"].MemoryUsage.HostKvCacheBytes);
        }
    }
}

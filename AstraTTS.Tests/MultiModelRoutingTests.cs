using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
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

            public Func<string, TtsOptions, Task>? OnPredict { get; set; }

            public Func<TTSConfig, CancellationToken, Task>? OnLoadWithToken { get; set; }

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
                await LoadAsync(config, CancellationToken.None).ConfigureAwait(false);
            }

            public async Task LoadAsync(TTSConfig config, CancellationToken cancellationToken)
            {
                Config = config;
                Interlocked.Increment(ref _loadCount);
                if (OnLoadWithToken != null)
                    await OnLoadWithToken(config, cancellationToken).ConfigureAwait(false);
                else if (OnLoad != null)
                    await OnLoad(config).ConfigureAwait(false);
            }

            public async Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                LastText = text;
                LastOptions = options;
                if (OnPredict != null)
                    await OnPredict(text, options).ConfigureAwait(false);
                return new TtsResult
                {
                    Audio = new[] { 0.1f },
                    TokenCount = 1,
                    SampleRate = SamplingRate
                };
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
            config.Inference.V5StreamReferenceFrames = 240;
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
            config.Inference.V5StreamReferenceFrames = 360;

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
            Assert.Equal(240, poolConfig.Inference.V5StreamReferenceFrames);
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
        public void Router_CreatePoolConfig_PreservesAllInferenceQualityGuardFields()
        {
            using var res = new TempResources();
            var source = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                Inference = new TTSConfig.InferenceConfig
                {
                    MaxRetries = 7,
                    MinTokenMultiplierChinese = 3.25f,
                    MinTokenMultiplierJapanese = 2.75f,
                    MinTokenMultiplierEnglish = 1.85f,
                    MinTokenMultiplierOther = 0.95f,
                    SampleSteps = 16,
                    CfgRate = 1.5f,
                    V5StreamCoreFrames = 120,
                    V5StreamCoreFramesMax = 480,
                    V5StreamReferenceFrames = 240,
                    EnableQualityGuards = false,
                    QualityGuardMaxSilenceMs = 1234,
                    QualityGuardMaxIdenticalTokens = 42,
                    QualityGuardNoiseCollapseMs = 321,
                    QualityGuardSibilanceMs = 654,
                    QualityGuardAutoRetry = true,
                    QualityGuardMaxRetries = 3,
                }
            };

            var poolConfig = TtsModelPoolRouter.CreatePoolConfig(source, "shared_v2", useEngineV2: true);

            var properties = typeof(TTSConfig.InferenceConfig).GetProperties(BindingFlags.Public | BindingFlags.Instance);
            Assert.NotEmpty(properties);
            foreach (var property in properties)
            {
                Assert.Equal(property.GetValue(source.Inference), property.GetValue(poolConfig.Inference));
            }

            // 必须是独立副本，修改子池配置不能污染原始配置。
            poolConfig.Inference.QualityGuardMaxSilenceMs = 99;
            Assert.Equal(1234, source.Inference.QualityGuardMaxSilenceMs);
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

        [Fact]
        public async Task Sdk_PredictBatchAsync_GroupsByResolvedRoute_RunsLoadedPoolsFirst_AndPreservesInputOrder()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 1);
            config.MaxBatchConcurrency = 1;
            config.Avatars.Add(new Avatar { Id = "default_alias" }); // 无专属模型目录 -> 共享 v2:default
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });
            config.Avatars.Add(new Avatar { Id = "alice_alt", ModelId = "alice_model" });
            config.Avatars.Add(new Avatar { Id = "bob", ModelId = "bob_model" });

            var dispatchLog = new List<(string ModelId, string Text)>();
            using var sdk = new AstraTtsSdk(config, cfg => new FakeEngine
            {
                SamplingRate = cfg.RuntimeModelId switch
                {
                    "alice_model" => 44100,
                    "bob_model" => 48000,
                    _ => 32000
                },
                OnPredict = (text, _) =>
                {
                    lock (dispatchLog)
                        dispatchLog.Add((cfg.RuntimeModelId!, text));
                    return Task.CompletedTask;
                }
            });

            // 仅预热默认模型池：v2:default 已加载，alice_model / bob_model 尚未加载。
            await sdk.InitializeAsync();

            var items = new[]
            {
                new TtsBatchRequestItem("a-short", AvatarId: "alice"),
                new TtsBatchRequestItem("b-short", AvatarId: "bob"),
                new TtsBatchRequestItem("d-short", AvatarId: "default"),
                new TtsBatchRequestItem("a-much-longer-utterance", Options: new TtsOptions { AvatarId = "alice_alt" }),
                new TtsBatchRequestItem("d-much-longer-utterance", AvatarId: "default_alias"),
                new TtsBatchRequestItem("b-much-longer-utterance", AvatarId: "bob"),
            };

            var results = await sdk.PredictBatchAsync(items);

            // 调度顺序：已加载的 default 组优先，其次按首次出现顺序执行未加载的 alice_model / bob_model 组；
            // 每组内部按文本长度降序。
            Assert.Equal(
                new (string, string)[]
                {
                    ("default", "d-much-longer-utterance"),
                    ("default", "d-short"),
                    ("alice_model", "a-much-longer-utterance"),
                    ("alice_model", "a-short"),
                    ("bob_model", "b-much-longer-utterance"),
                    ("bob_model", "b-short"),
                },
                dispatchLog);

            // 返回数组严格保持调用方输入索引顺序与对应模型结果。
            Assert.Equal(items.Length, results.Length);
            for (int i = 0; i < items.Length; i++)
            {
                Assert.True(results[i].Success);
                Assert.Equal(i, results[i].Index);
                Assert.Equal(items[i].Text, results[i].Text);
                Assert.NotNull(results[i].Result);
            }
            Assert.Equal(44100, results[0].Result!.SampleRate);
            Assert.Equal(48000, results[1].Result!.SampleRate);
            Assert.Equal(32000, results[2].Result!.SampleRate);
            Assert.Equal(44100, results[3].Result!.SampleRate);
            Assert.Equal(32000, results[4].Result!.SampleRate);
            Assert.Equal(48000, results[5].Result!.SampleRate);
        }

        [Fact]
        public async Task Sdk_PredictBatchAsync_MaxLoadedModelsTwo_DrainsActiveGroupBeforeEvicting_AndSucceedsForInterleavedModels()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 2);
            config.MaxBatchConcurrency = 4;
            config.MaxLoadedModels = 2;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });
            config.Avatars.Add(new Avatar { Id = "m3", ModelId = "model3" });

            var activeModels = new ConcurrentDictionary<string, int>();
            int maxConcurrentDistinctModels = 0;

            using var sdk = new AstraTtsSdk(config, cfg => new FakeEngine
            {
                SamplingRate = cfg.RuntimeModelId switch
                {
                    "model1" => 24000,
                    "model2" => 44100,
                    "model3" => 48000,
                    _ => 32000
                },
                OnPredict = async (_, _) =>
                {
                    string modelId = cfg.RuntimeModelId!;
                    activeModels.AddOrUpdate(modelId, 1, (_, v) => v + 1);
                    int distinct = activeModels.Count(kv => kv.Value > 0);
                    int prev;
                    while (distinct > (prev = Volatile.Read(ref maxConcurrentDistinctModels)))
                        Interlocked.CompareExchange(ref maxConcurrentDistinctModels, distinct, prev);

                    await Task.Delay(15).ConfigureAwait(false);
                    activeModels.AddOrUpdate(modelId, 0, (_, v) => Math.Max(0, v - 1));
                }
            });

            await sdk.InitializeAsync();

            var items = new[]
            {
                new TtsBatchRequestItem("m1-a", AvatarId: "m1"),
                new TtsBatchRequestItem("m2-a", AvatarId: "m2"),
                new TtsBatchRequestItem("m3-a", AvatarId: "m3"),
                new TtsBatchRequestItem("def-a", AvatarId: "default"),
                new TtsBatchRequestItem("m2-longer-b", AvatarId: "m2"),
                new TtsBatchRequestItem("m1-longer-b", AvatarId: "m1"),
                new TtsBatchRequestItem("def-longer-b", AvatarId: "default"),
                new TtsBatchRequestItem("m3-longer-b", AvatarId: "m3"),
                new TtsBatchRequestItem("m3-longest-item-c", AvatarId: "m3"),
                new TtsBatchRequestItem("m1-longest-item-c", AvatarId: "m1"),
                new TtsBatchRequestItem("m2-longest-item-c", AvatarId: "m2"),
                new TtsBatchRequestItem("def-longest-item-c", AvatarId: "default"),
            };

            var results = await sdk.PredictBatchAsync(items);

            Assert.Equal(items.Length, results.Length);
            Assert.All(results, r => Assert.True(r.Success, r.Error));
            for (int i = 0; i < items.Length; i++)
            {
                Assert.Equal(i, results[i].Index);
                Assert.Equal(items[i].Text, results[i].Text);
            }
            Assert.Equal(1, maxConcurrentDistinctModels);
            Assert.True(sdk.GetModelPools().Count <= 2);
        }

        [Fact]
        public async Task Sdk_PredictBatchAsync_MaxLoadedModelsOne_DrainsActiveGroupBeforeEvicting_WhenDefaultNotLoaded()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 2);
            config.MaxBatchConcurrency = 2;
            config.MaxLoadedModels = 1;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });

            using var sdk = new AstraTtsSdk(config, _ => new FakeEngine
            {
                OnPredict = async (_, _) => await Task.Delay(15).ConfigureAwait(false)
            });

            // 未调用 InitializeAsync：所有模型均未加载，包含默认模型与两个非默认模型且交错提交。
            var items = new[]
            {
                new TtsBatchRequestItem("def-1", AvatarId: "default"),
                new TtsBatchRequestItem("m1-1", AvatarId: "m1"),
                new TtsBatchRequestItem("m2-1", AvatarId: "m2"),
                new TtsBatchRequestItem("m1-2-longer", AvatarId: "m1"),
                new TtsBatchRequestItem("def-2-longer", AvatarId: "default"),
                new TtsBatchRequestItem("m2-2-longer", AvatarId: "m2"),
            };

            var results = await sdk.PredictBatchAsync(items);

            Assert.Equal(items.Length, results.Length);
            Assert.All(results, r => Assert.True(r.Success, r.Error));
            for (int i = 0; i < items.Length; i++)
            {
                Assert.Equal(i, results[i].Index);
                Assert.Equal(items[i].Text, results[i].Text);
            }
            Assert.Single(sdk.GetModelPools());
        }

        [Fact]
        public async Task Sdk_PredictBatchAsync_SortsByDescendingTextLengthWithinGroup_AndIsolatesPerItemErrors()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 1);
            config.MaxBatchConcurrency = 1;

            var dispatchedTexts = new List<string>();
            using var sdk = new AstraTtsSdk(config, _ => new FakeEngine
            {
                OnPredict = (text, _) =>
                {
                    lock (dispatchedTexts)
                        dispatchedTexts.Add(text);
                    if (text.StartsWith("boom", StringComparison.Ordinal))
                        throw new InvalidOperationException("simulated synthesis failure");
                    return Task.CompletedTask;
                }
            });
            await sdk.InitializeAsync();

            var items = new[]
            {
                new TtsBatchRequestItem("short"),                                  // 0: len 5 (valid)
                new TtsBatchRequestItem("   "),                                    // 1: whitespace (validation error)
                new TtsBatchRequestItem("this is the longest sentence in batch"),  // 2: len 37 (valid)
                new TtsBatchRequestItem("boom-medium-failing-item"),               // 3: len 24 (engine throws)
                new TtsBatchRequestItem("ghost-avatar-utterance", AvatarId: "ghost"), // 4: unknown avatar (validation error)
                new TtsBatchRequestItem("medium length text"),                     // 5: len 18 (valid)
            };

            var results = await sdk.PredictBatchAsync(items);

            // 到达引擎的条目按文本长度严格降序调度。
            Assert.Equal(
                new[]
                {
                    "this is the longest sentence in batch",
                    "boom-medium-failing-item",
                    "medium length text",
                    "short",
                },
                dispatchedTexts);

            Assert.Equal(items.Length, results.Length);
            Assert.True(results[0].Success);
            Assert.Equal(0, results[0].Index);
            Assert.Equal("short", results[0].Text);

            Assert.False(results[1].Success);
            Assert.Equal(1, results[1].Index);
            Assert.Contains("empty", results[1].Error, StringComparison.OrdinalIgnoreCase);

            Assert.True(results[2].Success);
            Assert.Equal(2, results[2].Index);
            Assert.Equal("this is the longest sentence in batch", results[2].Text);

            Assert.False(results[3].Success);
            Assert.Equal(3, results[3].Index);
            Assert.Contains("simulated synthesis failure", results[3].Error, StringComparison.OrdinalIgnoreCase);

            Assert.False(results[4].Success);
            Assert.Equal(4, results[4].Index);
            Assert.Contains("ghost", results[4].Error, StringComparison.OrdinalIgnoreCase);

            Assert.True(results[5].Success);
            Assert.Equal(5, results[5].Index);
            Assert.Equal("medium length text", results[5].Text);
        }

        [Fact]
        public async Task Sdk_PredictBatchAsync_BackpressureCancelsSiblingWorkers_WhenGroupDrainIsActive()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 1);
            config.MaxBatchConcurrency = 4;
            config.MaxQueueDepth = 1;
            config.MaxNormalQueueDepth = 1;
            config.QueueTimeoutMs = 5000;
            config.MaxLoadedModels = 2;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });

            var firstStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseFirst = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int m1Loads = 0;
            int m2Loads = 0;

            using var sdk = new AstraTtsSdk(config, cfg => new FakeEngine
            {
                OnLoad = c =>
                {
                    if (c.RuntimeModelId == "model1") Interlocked.Increment(ref m1Loads);
                    if (c.RuntimeModelId == "model2") Interlocked.Increment(ref m2Loads);
                    return Task.CompletedTask;
                },
                OnPredict = async (_, _) =>
                {
                    firstStarted.TrySetResult();
                    await releaseFirst.Task.ConfigureAwait(false);
                }
            });

            await sdk.InitializeAsync();

            var items = new[]
            {
                new TtsBatchRequestItem("def-1", AvatarId: "default"),
                new TtsBatchRequestItem("def-2", AvatarId: "default"),
                new TtsBatchRequestItem("def-3", AvatarId: "default"),
                new TtsBatchRequestItem("def-4", AvatarId: "default"),
                new TtsBatchRequestItem("m1-1", AvatarId: "m1"),
                new TtsBatchRequestItem("m2-1", AvatarId: "m2"),
            };

            var batchTask = sdk.PredictBatchAsync(items);
            await firstStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            // 等待其余 worker 进入队列并触发 TtsQueueFullException（放宽等待以容忍全量并行测试时的线程池调度延迟），再放行第一个正在执行的请求。
            await Task.Delay(500);
            releaseFirst.TrySetResult();

            await Assert.ThrowsAsync<TtsQueueFullException>(() => batchTask);
            Assert.Equal(0, Volatile.Read(ref m1Loads));
            Assert.Equal(0, Volatile.Read(ref m2Loads));
        }

        [Fact]
        public async Task Sdk_PredictBatchStreamAsync_MaxLoadedModelsOne_DrainsGroupsSequentially_AndPreservesOriginalIndices()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 2);
            config.MaxBatchConcurrency = 4;
            config.MaxLoadedModels = 1;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });

            var activeModels = new ConcurrentDictionary<string, int>();
            int maxConcurrentDistinctModels = 0;

            using var sdk = new AstraTtsSdk(config, cfg => new FakeEngine
            {
                SamplingRate = cfg.RuntimeModelId switch
                {
                    "model1" => 24000,
                    "model2" => 48000,
                    _ => 32000
                },
                OnPredict = async (_, _) =>
                {
                    string modelId = cfg.RuntimeModelId!;
                    activeModels.AddOrUpdate(modelId, 1, (_, v) => v + 1);
                    int distinct = activeModels.Count(kv => kv.Value > 0);
                    int prev;
                    while (distinct > (prev = Volatile.Read(ref maxConcurrentDistinctModels)))
                        Interlocked.CompareExchange(ref maxConcurrentDistinctModels, distinct, prev);

                    await Task.Delay(15).ConfigureAwait(false);
                    activeModels.AddOrUpdate(modelId, 0, (_, v) => Math.Max(0, v - 1));
                }
            });

            // 未预热默认池：交错提交默认与多个非默认模型，MaxLoadedModels=1 下必须按组排空避免驱逐失败。
            var items = new[]
            {
                new TtsBatchRequestItem("def-short", AvatarId: "default"),
                new TtsBatchRequestItem("m1-short", AvatarId: "m1"),
                new TtsBatchRequestItem("m2-short", AvatarId: "m2"),
                new TtsBatchRequestItem("m1-much-longer-item", AvatarId: "m1"),
                new TtsBatchRequestItem("def-much-longer-item", AvatarId: "default"),
                new TtsBatchRequestItem("m2-much-longer-item", AvatarId: "m2"),
            };

            var streamed = new List<TtsBatchItemResult>();
            await foreach (var result in sdk.PredictBatchStreamAsync(items))
                streamed.Add(result);

            Assert.Equal(items.Length, streamed.Count);
            Assert.All(streamed, r => Assert.True(r.Success, r.Error));
            Assert.Equal(1, maxConcurrentDistinctModels);
            Assert.Single(sdk.GetModelPools());

            var byIndex = streamed.ToDictionary(r => r.Index);
            Assert.Equal(items.Length, byIndex.Count);
            for (int i = 0; i < items.Length; i++)
            {
                Assert.Equal(items[i].Text, byIndex[i].Text);
                Assert.NotNull(byIndex[i].Result);
            }
            Assert.Equal(32000, byIndex[0].Result!.SampleRate);
            Assert.Equal(24000, byIndex[1].Result!.SampleRate);
            Assert.Equal(48000, byIndex[2].Result!.SampleRate);
            Assert.Equal(24000, byIndex[3].Result!.SampleRate);
            Assert.Equal(32000, byIndex[4].Result!.SampleRate);
            Assert.Equal(48000, byIndex[5].Result!.SampleRate);
        }

        [Fact]
        public async Task Sdk_PredictBatchStreamAsync_GroupsByRoute_SortsByDescendingTextLength_AndIsolatesPerItemErrors()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 1);
            config.MaxBatchConcurrency = 1;
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            var dispatchLog = new List<(string ModelId, string Text)>();
            using var sdk = new AstraTtsSdk(config, cfg => new FakeEngine
            {
                OnPredict = (text, _) =>
                {
                    lock (dispatchLog)
                        dispatchLog.Add((cfg.RuntimeModelId!, text));
                    return Task.CompletedTask;
                }
            });
            await sdk.InitializeAsync();

            var items = new[]
            {
                new TtsBatchRequestItem("a-short", AvatarId: "alice"),                // 0
                new TtsBatchRequestItem("d-short", AvatarId: "default"),              // 1
                new TtsBatchRequestItem("ghost-item", AvatarId: "ghost"),             // 2: unknown avatar -> isolated error
                new TtsBatchRequestItem("a-much-longer-text", AvatarId: "alice"),     // 3
                new TtsBatchRequestItem("d-much-longer-text", AvatarId: "default"),   // 4
                new TtsBatchRequestItem("   ", AvatarId: "default"),                  // 5: blank -> isolated error
            };

            var streamed = new List<TtsBatchItemResult>();
            await foreach (var result in sdk.PredictBatchStreamAsync(items))
                streamed.Add(result);

            Assert.Equal(
                new (string, string)[]
                {
                    ("default", "d-much-longer-text"),
                    ("default", "d-short"),
                    ("alice_model", "a-much-longer-text"),
                    ("alice_model", "a-short"),
                },
                dispatchLog);

            var byIndex = streamed.ToDictionary(r => r.Index);
            Assert.Equal(items.Length, byIndex.Count);
            Assert.True(byIndex[0].Success);
            Assert.True(byIndex[1].Success);
            Assert.False(byIndex[2].Success);
            Assert.Contains("ghost", byIndex[2].Error, StringComparison.OrdinalIgnoreCase);
            Assert.True(byIndex[3].Success);
            Assert.True(byIndex[4].Success);
            Assert.False(byIndex[5].Success);
            Assert.Contains("empty", byIndex[5].Error, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task Sdk_PredictBatchStreamAsync_MaxLoadedModelsOne_EarlyBreak_DrainsActiveGroupAndSkipsSubsequentGroups()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 2);
            config.MaxBatchConcurrency = 2;
            config.MaxLoadedModels = 1;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });

            var slowStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int slowCompleted = 0;
            int m1Loads = 0;
            int m2Loads = 0;

            using var sdk = new AstraTtsSdk(config, cfg => new FakeEngine
            {
                OnLoad = c =>
                {
                    if (c.RuntimeModelId == "model1") Interlocked.Increment(ref m1Loads);
                    if (c.RuntimeModelId == "model2") Interlocked.Increment(ref m2Loads);
                    return Task.CompletedTask;
                },
                OnPredict = async (text, _) =>
                {
                    if (text == "def-slow")
                    {
                        slowStarted.TrySetResult();
                        await Task.Delay(120).ConfigureAwait(false);
                        Interlocked.Exchange(ref slowCompleted, 1);
                    }
                }
            });

            await sdk.InitializeAsync();

            var items = new[]
            {
                new TtsBatchRequestItem("def-fast-item", AvatarId: "default"),
                new TtsBatchRequestItem("def-slow", AvatarId: "default"),
                new TtsBatchRequestItem("m1-item", AvatarId: "m1"),
                new TtsBatchRequestItem("m2-item", AvatarId: "m2"),
            };

            int received = 0;
            await foreach (var _ in sdk.PredictBatchStreamAsync(items))
            {
                received++;
                await slowStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
                break;
            }

            Assert.Equal(1, received);
            Assert.Equal(1, Volatile.Read(ref slowCompleted));
            Assert.Equal(0, Volatile.Read(ref m1Loads));
            Assert.Equal(0, Volatile.Read(ref m2Loads));
        }

        [Fact]
        public async Task Sdk_PredictBatchStreamAsync_BackpressureCancelsSiblingWorkers_AndSkipsLaterModelGroups()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res, poolCapacity: 1);
            config.MaxBatchConcurrency = 4;
            config.MaxQueueDepth = 1;
            config.MaxNormalQueueDepth = 1;
            config.QueueTimeoutMs = 5000;
            config.MaxLoadedModels = 1;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });

            var firstStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseFirst = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int m1Loads = 0;
            int m2Loads = 0;

            using var sdk = new AstraTtsSdk(config, cfg => new FakeEngine
            {
                OnLoad = c =>
                {
                    if (c.RuntimeModelId == "model1") Interlocked.Increment(ref m1Loads);
                    if (c.RuntimeModelId == "model2") Interlocked.Increment(ref m2Loads);
                    return Task.CompletedTask;
                },
                OnPredict = async (_, _) =>
                {
                    firstStarted.TrySetResult();
                    await releaseFirst.Task.ConfigureAwait(false);
                }
            });

            await sdk.InitializeAsync();

            var items = new[]
            {
                new TtsBatchRequestItem("def-1", AvatarId: "default"),
                new TtsBatchRequestItem("def-2", AvatarId: "default"),
                new TtsBatchRequestItem("def-3", AvatarId: "default"),
                new TtsBatchRequestItem("def-4", AvatarId: "default"),
                new TtsBatchRequestItem("m1-1", AvatarId: "m1"),
                new TtsBatchRequestItem("m2-1", AvatarId: "m2"),
            };

            var consumeTask = Task.Run(async () =>
            {
                await foreach (var _ in sdk.PredictBatchStreamAsync(items))
                {
                    // Drain until backpressure exception surfaces.
                }
            });

            await firstStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await Task.Delay(500);
            releaseFirst.TrySetResult();

            await Assert.ThrowsAsync<TtsQueueFullException>(() => consumeTask);
            Assert.Equal(0, Volatile.Read(ref m1Loads));
            Assert.Equal(0, Volatile.Read(ref m2Loads));
        }

        [Fact]
        public async Task Router_ColdLoad_FirstCallerCancels_SecondCallerSucceedsOnSamePool()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseLoad = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            CancellationToken observedLoadToken = default;
            int factoryCalls = 0;
            FakeEngine? createdEngine = null;

            using var router = new TtsModelPoolRouter(config, _ =>
            {
                Interlocked.Increment(ref factoryCalls);
                createdEngine = new FakeEngine
                {
                    SamplingRate = 48000,
                    OnLoadWithToken = async (_, ct) =>
                    {
                        observedLoadToken = ct;
                        loadStarted.TrySetResult();
                        await releaseLoad.Task.ConfigureAwait(false);
                    }
                };
                return createdEngine;
            });

            using var cts1 = new CancellationTokenSource();
            var caller1 = router.LeaseAsync("alice", cts1.Token);
            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            var caller2 = router.LeaseAsync("alice");

            // Cancelling the first caller must unblock only caller1 without cancelling LoadAsync or disposing the pool.
            cts1.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => caller1.WaitAsync(TimeSpan.FromSeconds(5)));

            Assert.False(observedLoadToken.IsCancellationRequested);
            Assert.False(caller2.IsCompleted);
            Assert.NotNull(createdEngine);
            Assert.Equal(0, createdEngine!.DisposeCount);

            // Release the shared cold load; caller2 succeeds on the same pool.
            releaseLoad.SetResult();
            using var lease2 = await caller2.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Same(createdEngine, lease2.Engine);
            Assert.Equal(1, Volatile.Read(ref factoryCalls));
            Assert.Equal(1, createdEngine.LoadCount);
            Assert.Equal(0, createdEngine.DisposeCount);
        }

        [Fact]
        public async Task Router_ColdLoad_InitializeLeaseAndGetSamplingRate_ShareSingleFlight_AndSurviveCallerCancellation()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);

            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseLoad = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int factoryCalls = 0;
            FakeEngine? createdEngine = null;

            using var router = new TtsModelPoolRouter(config, _ =>
            {
                Interlocked.Increment(ref factoryCalls);
                createdEngine = new FakeEngine
                {
                    SamplingRate = 48000,
                    OnLoadWithToken = async (_, ct) =>
                    {
                        loadStarted.TrySetResult();
                        await releaseLoad.Task.ConfigureAwait(false);
                        ct.ThrowIfCancellationRequested();
                    }
                };
                return createdEngine;
            });

            using var initCts = new CancellationTokenSource();
            using var rateCts = new CancellationTokenSource();

            var initCaller = router.InitializeAsync(initCts.Token);
            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            var rateCaller = router.GetSamplingRateAsync("default", rateCts.Token);
            var leaseCaller = router.LeaseAsync("default");

            initCts.Cancel();
            rateCts.Cancel();

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => initCaller.WaitAsync(TimeSpan.FromSeconds(5)));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => rateCaller.WaitAsync(TimeSpan.FromSeconds(5)));

            Assert.False(leaseCaller.IsCompleted);
            Assert.Equal(0, createdEngine!.DisposeCount);

            releaseLoad.SetResult();

            using (var lease = await leaseCaller.WaitAsync(TimeSpan.FromSeconds(5)))
            {
                Assert.Same(createdEngine, lease.Engine);
            }

            // InitError was not poisoned: subsequent calls succeed immediately on the same pool.
            Assert.True(router.IsInitialized);
            Assert.Equal(48000, await router.GetSamplingRateAsync("default"));
            Assert.Equal(1, Volatile.Read(ref factoryCalls));
            Assert.Equal(1, createdEngine.LoadCount);
        }

        [Fact]
        public async Task Router_ColdLoad_RealException_RemovesSlotDisposesPoolSurfacesToAllWaiters_AndAllowsRetry()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var failLoad = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int attempts = 0;
            var engines = new List<FakeEngine>();

            using var router = new TtsModelPoolRouter(config, _ =>
            {
                int attempt = Interlocked.Increment(ref attempts);
                var engine = new FakeEngine
                {
                    OnLoadWithToken = async (_, _) =>
                    {
                        if (attempt == 1)
                        {
                            loadStarted.TrySetResult();
                            await failLoad.Task.ConfigureAwait(false);
                            throw new InvalidOperationException("real model load error");
                        }
                    }
                };
                lock (engines) engines.Add(engine);
                return engine;
            });

            var caller1 = router.LeaseAsync("alice");
            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var caller2 = router.GetSamplingRateAsync("alice");

            failLoad.SetResult();

            var ex1 = await Assert.ThrowsAsync<InvalidOperationException>(() => caller1.WaitAsync(TimeSpan.FromSeconds(5)));
            var ex2 = await Assert.ThrowsAsync<InvalidOperationException>(() => caller2.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal("real model load error", ex1.Message);
            Assert.Equal("real model load error", ex2.Message);

            Assert.Equal(0, router.PoolCount);
            Assert.Single(engines);
            Assert.Equal(1, engines[0].DisposeCount);

            // Subsequent caller retries on a fresh slot and succeeds.
            using (var lease = await router.LeaseAsync("alice"))
            {
                Assert.Same(engines[1], lease.Engine);
            }
            Assert.Equal(1, router.PoolCount);
            Assert.Equal(2, Volatile.Read(ref attempts));
            Assert.Equal(0, engines[1].DisposeCount);
        }

        [Fact]
        public async Task Router_ColdLoad_AllCallersCancel_PreventsEvictionWhileLoading_AndAllowsEvictionAfterCompletion()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.MaxLoadedModels = 2;
            config.ModelPoolIdleTimeoutSeconds = 60;
            config.Avatars.Add(new Avatar { Id = "m1", ModelId = "model1" });
            config.Avatars.Add(new Avatar { Id = "m2", ModelId = "model2" });

            var m1LoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseM1Load = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var engines = new List<FakeEngine>();

            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var engine = new FakeEngine();
                if (cfg.RuntimeModelId == "model1")
                {
                    engine.OnLoadWithToken = async (_, _) =>
                    {
                        m1LoadStarted.TrySetResult();
                        await releaseM1Load.Task.ConfigureAwait(false);
                    };
                }
                lock (engines) engines.Add(engine);
                return engine;
            }, () => now);

            await router.InitializeAsync();

            using var cts = new CancellationTokenSource();
            var m1Caller = router.LeaseAsync("m1", cts.Token);
            await m1LoadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Cancel the only caller so m1's InUse drops to 0 while LoadAsync is still running.
            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => m1Caller.WaitAsync(TimeSpan.FromSeconds(5)));

            // Idle eviction must not remove the initializing slot.
            now = now.AddSeconds(120);
            Assert.Equal(0, router.EvictIdlePools(now));
            Assert.Equal(2, router.PoolCount);

            // LRU eviction must not remove the initializing slot either.
            await Assert.ThrowsAsync<InvalidOperationException>(() => router.LeaseAsync("m2"));
            Assert.Equal(2, router.PoolCount);
            var m1Engine = engines.Single(e => e.Config?.RuntimeModelId == "model1");
            Assert.Equal(0, m1Engine.DisposeCount);

            // Allow m1 to finish loading in the background.
            releaseM1Load.SetResult();
            var deadline = DateTime.UtcNow.AddSeconds(5);
            while (!router.GetPoolStatuses().Single(s => s.Key == "v2:model1").Initialized)
            {
                Assert.True(DateTime.UtcNow < deadline, "Timed out waiting for background cold load to finish.");
                await Task.Delay(10);
            }

            // Once finished, m1 is subject to normal LRU eviction when loading m2.
            using (await router.LeaseAsync("m2")) { }
            await router.DrainBackgroundDisposalsAsync();
            Assert.Equal(1, m1Engine.DisposeCount);
            Assert.Equal(new[] { "v2:default", "v2:model2" }, router.ModelKeys.OrderBy(k => k).ToArray());

            // And m2 is subject to normal idle eviction after timeout.
            now = now.AddSeconds(61);
            Assert.Equal(1, router.EvictIdlePools(now));
            await router.DrainBackgroundDisposalsAsync();
            Assert.Equal(new[] { "v2:default" }, router.ModelKeys);
        }

        [Fact]
        public async Task Router_ColdLoad_AllCallersCancelBeforeBackgroundFault_DoesNotLeakUnobservedException_AndAllowsRetry()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);
            config.Avatars.Add(new Avatar { Id = "alice", ModelId = "alice_model" });

            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseFault = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var unobserved = new ConcurrentQueue<Exception>();
            void OnUnobserved(object? sender, UnobservedTaskExceptionEventArgs e)
            {
                if (e.Exception.InnerExceptions.Any(ex => ex.Message == "background-fault-sentinel"))
                {
                    unobserved.Enqueue(e.Exception);
                    e.SetObserved();
                }
            }

            TaskScheduler.UnobservedTaskException += OnUnobserved;
            try
            {
                int attempts = 0;
                var engines = new List<FakeEngine>();
                using var router = new TtsModelPoolRouter(config, _ =>
                {
                    int attempt = Interlocked.Increment(ref attempts);
                    var engine = new FakeEngine
                    {
                        OnLoadWithToken = async (_, _) =>
                        {
                            if (attempt == 1)
                            {
                                loadStarted.TrySetResult();
                                await releaseFault.Task.ConfigureAwait(false);
                                throw new InvalidOperationException("background-fault-sentinel");
                            }
                        }
                    };
                    lock (engines) engines.Add(engine);
                    return engine;
                });

                using var cts = new CancellationTokenSource();
                var caller = router.LeaseAsync("alice", cts.Token);
                await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

                cts.Cancel();
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => caller.WaitAsync(TimeSpan.FromSeconds(5)));

                // Fault the background load after all callers have already cancelled.
                releaseFault.SetResult();
                var deadline = DateTime.UtcNow.AddSeconds(5);
                while (router.PoolCount > 0 || engines[0].DisposeCount == 0)
                {
                    Assert.True(DateTime.UtcNow < deadline, "Timed out waiting for failed background slot cleanup.");
                    await Task.Delay(10);
                }

                GC.Collect();
                GC.WaitForPendingFinalizers();
                GC.Collect();

                Assert.Empty(unobserved);

                // Subsequent caller can retry cleanly.
                using (await router.LeaseAsync("alice")) { }
                Assert.Equal(1, router.PoolCount);
                Assert.Equal(2, Volatile.Read(ref attempts));
            }
            finally
            {
                TaskScheduler.UnobservedTaskException -= OnUnobserved;
            }
        }

        [Fact]
        public async Task Router_DisposeDuringActiveColdLoad_CancelsLoadAsyncToken_AndDisposesEngineCleanly()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            var config = CreateConfig(res);

            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var loadCancelled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            FakeEngine? createdEngine = null;

            var router = new TtsModelPoolRouter(config, _ =>
            {
                createdEngine = new FakeEngine
                {
                    OnLoadWithToken = async (_, ct) =>
                    {
                        loadStarted.TrySetResult();
                        try
                        {
                            await Task.Delay(Timeout.Infinite, ct).ConfigureAwait(false);
                        }
                        finally
                        {
                            if (ct.IsCancellationRequested)
                                loadCancelled.TrySetResult();
                        }
                    }
                };
                return createdEngine;
            });

            var initTask = router.InitializeAsync();
            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            router.Dispose();

            await loadCancelled.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await Assert.ThrowsAnyAsync<ObjectDisposedException>(() => initTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.NotNull(createdEngine);
            Assert.Equal(1, createdEngine!.DisposeCount);
        }

        [Fact]
        public async Task Router_MaxVramBudgetBytes_ConcurrentColdLoads_SerializeAndNeverOvershootBudget()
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

            int activeLoads = 0;
            int maxConcurrentLoads = 0;
            long liveVramBytes = 0;
            long peakLiveVramBytes = 0;

            void RecordMax(ref int target, int value)
            {
                int current;
                while ((current = Volatile.Read(ref target)) < value)
                {
                    if (Interlocked.CompareExchange(ref target, value, current) == current)
                        break;
                }
            }

            void RecordMaxLong(ref long target, long value)
            {
                long current;
                while ((current = Volatile.Read(ref target)) < value)
                {
                    if (Interlocked.CompareExchange(ref target, value, current) == current)
                        break;
                }
            }

            DateTime now = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    SamplingRate = cfg.RuntimeModelId == "carol" ? 48000 : 32000,
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 350, DeviceWorkspaceBytes: 50, HostKvCacheBytes: 100)
                };
                eng.OnLoad = async _ =>
                {
                    int concurrent = Interlocked.Increment(ref activeLoads);
                    RecordMax(ref maxConcurrentLoads, concurrent);
                    long live = Interlocked.Add(ref liveVramBytes, 400);
                    RecordMaxLong(ref peakLiveVramBytes, live);
                    try
                    {
                        await Task.Delay(25).ConfigureAwait(false);
                    }
                    finally
                    {
                        Interlocked.Decrement(ref activeLoads);
                    }
                };
                eng.OnDispose = () => Interlocked.Add(ref liveVramBytes, -400);
                return eng;
            }, () => now = now.AddSeconds(1));

            await router.InitializeAsync();

            // Launch concurrent LeaseAsync and GetSamplingRateAsync calls for distinct unloaded models.
            // Depending on scheduling, a waiting cold load may enter the gate while the prior pool is still
            // actively leased (triggering a fast budget rejection) or after it becomes idle (triggering eviction).
            // In all schedules, cold loads must serialize (maxConcurrentLoads == 1) and live VRAM must never overshoot.
            int succeeded = 0;
            int budgetRejected = 0;

            async Task RunLeaseAsync(string avatarId)
            {
                try
                {
                    using var lease = await router.LeaseAsync(avatarId).ConfigureAwait(false);
                    Interlocked.Increment(ref succeeded);
                }
                catch (InvalidOperationException ex) when (ex.Message.Contains("VRAM budget", StringComparison.OrdinalIgnoreCase))
                {
                    Interlocked.Increment(ref budgetRejected);
                }
            }

            async Task RunSamplingRateAsync(string avatarId)
            {
                try
                {
                    int rate = await router.GetSamplingRateAsync(avatarId).ConfigureAwait(false);
                    Assert.Equal(48000, rate);
                    Interlocked.Increment(ref succeeded);
                }
                catch (InvalidOperationException ex) when (ex.Message.Contains("VRAM budget", StringComparison.OrdinalIgnoreCase))
                {
                    Interlocked.Increment(ref budgetRejected);
                }
            }

            var tasks = new[]
            {
                Task.Run(() => RunLeaseAsync("alice")),
                Task.Run(() => RunLeaseAsync("bob")),
                Task.Run(() => RunSamplingRateAsync("carol"))
            };

            await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(10));

            Assert.True(Volatile.Read(ref succeeded) >= 1, "At least one concurrent cold load should succeed.");
            Assert.Equal(3, Volatile.Read(ref succeeded) + Volatile.Read(ref budgetRejected));
            Assert.Equal(1, Volatile.Read(ref maxConcurrentLoads));
            Assert.True(
                Volatile.Read(ref peakLiveVramBytes) <= config.MaxVramBudgetBytes,
                $"Peak live VRAM ({Volatile.Read(ref peakLiveVramBytes)}) exceeded MaxVramBudgetBytes ({config.MaxVramBudgetBytes}).");
            Assert.True(router.PoolCount <= 2);
        }

        [Fact]
        public async Task Router_MaxKvCacheBudgetBytes_ConcurrentColdLoads_SerializeAndNeverOvershootBudget()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            res.CreateModelDir("models_v2", "bob");
            res.CreateModelDir("models_v2", "carol");

            var config = CreateConfig(res);
            config.MaxKvCacheBudgetBytes = 250; // fits 2 pools of 100 bytes each, not 3
            config.Avatars.Add(new Avatar { Id = "alice" });
            config.Avatars.Add(new Avatar { Id = "bob" });
            config.Avatars.Add(new Avatar { Id = "carol" });

            int activeLoads = 0;
            int maxConcurrentLoads = 0;
            long liveKvBytes = 0;
            long peakLiveKvBytes = 0;

            void RecordMax(ref int target, int value)
            {
                int current;
                while ((current = Volatile.Read(ref target)) < value)
                {
                    if (Interlocked.CompareExchange(ref target, value, current) == current)
                        break;
                }
            }

            void RecordMaxLong(ref long target, long value)
            {
                long current;
                while ((current = Volatile.Read(ref target)) < value)
                {
                    if (Interlocked.CompareExchange(ref target, value, current) == current)
                        break;
                }
            }

            DateTime now = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            using var router = new TtsModelPoolRouter(config, _ =>
            {
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 0, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 100)
                };
                eng.OnLoad = async _ =>
                {
                    int concurrent = Interlocked.Increment(ref activeLoads);
                    RecordMax(ref maxConcurrentLoads, concurrent);
                    long live = Interlocked.Add(ref liveKvBytes, 100);
                    RecordMaxLong(ref peakLiveKvBytes, live);
                    try
                    {
                        await Task.Delay(25).ConfigureAwait(false);
                    }
                    finally
                    {
                        Interlocked.Decrement(ref activeLoads);
                    }
                };
                eng.OnDispose = () => Interlocked.Add(ref liveKvBytes, -100);
                return eng;
            }, () => now = now.AddSeconds(1));

            await router.InitializeAsync();

            int succeeded = 0;
            int budgetRejected = 0;

            async Task RunLeaseAsync(string avatarId)
            {
                try
                {
                    using var lease = await router.LeaseAsync(avatarId).ConfigureAwait(false);
                    Interlocked.Increment(ref succeeded);
                }
                catch (InvalidOperationException ex) when (ex.Message.Contains("KV-cache budget", StringComparison.OrdinalIgnoreCase))
                {
                    Interlocked.Increment(ref budgetRejected);
                }
            }

            async Task RunSamplingRateAsync(string avatarId)
            {
                try
                {
                    await router.GetSamplingRateAsync(avatarId).ConfigureAwait(false);
                    Interlocked.Increment(ref succeeded);
                }
                catch (InvalidOperationException ex) when (ex.Message.Contains("KV-cache budget", StringComparison.OrdinalIgnoreCase))
                {
                    Interlocked.Increment(ref budgetRejected);
                }
            }

            var tasks = new[]
            {
                Task.Run(() => RunLeaseAsync("alice")),
                Task.Run(() => RunSamplingRateAsync("bob")),
                Task.Run(() => RunLeaseAsync("carol"))
            };

            await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(10));

            Assert.True(Volatile.Read(ref succeeded) >= 1, "At least one concurrent cold load should succeed.");
            Assert.Equal(3, Volatile.Read(ref succeeded) + Volatile.Read(ref budgetRejected));
            Assert.Equal(1, Volatile.Read(ref maxConcurrentLoads));
            Assert.True(
                Volatile.Read(ref peakLiveKvBytes) <= config.MaxKvCacheBudgetBytes,
                $"Peak live KV cache ({Volatile.Read(ref peakLiveKvBytes)}) exceeded MaxKvCacheBudgetBytes ({config.MaxKvCacheBudgetBytes}).");
            Assert.True(router.PoolCount <= 2);
        }

        [Fact]
        public async Task Router_BudgetColdLoad_DrainsEvictedVictimsSynchronouslyBeforeIncomingInitialize()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            res.CreateModelDir("models_v2", "bob");

            var config = CreateConfig(res);
            config.MaxVramBudgetBytes = 1000; // fits 2 pools of 400 bytes each
            config.Avatars.Add(new Avatar { Id = "alice" });
            config.Avatars.Add(new Avatar { Id = "bob" });

            var events = new ConcurrentQueue<string>();
            var aliceDisposeStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            using var allowAliceDisposeFinish = new ManualResetEventSlim(false);
            var bobLoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            DateTime now = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var engines = new ConcurrentDictionary<string, FakeEngine>(StringComparer.Ordinal);

            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                string id = cfg.RuntimeModelId!;
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 400, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 0)
                };
                if (id == "alice")
                {
                    eng.OnDispose = () =>
                    {
                        events.Enqueue("alice:dispose-start");
                        aliceDisposeStarted.TrySetResult();
                        Assert.True(allowAliceDisposeFinish.Wait(TimeSpan.FromSeconds(5)));
                        events.Enqueue("alice:dispose-end");
                    };
                }
                else if (id == "bob")
                {
                    eng.OnLoad = _ =>
                    {
                        events.Enqueue("bob:load-start");
                        bobLoadStarted.TrySetResult();
                        Assert.Equal(1, engines["alice"].DisposeCount);
                        return Task.CompletedTask;
                    };
                }
                engines[id] = eng;
                return eng;
            }, () => now);

            await router.InitializeAsync();
            now = now.AddSeconds(1);
            using (await router.LeaseAsync("alice")) { }

            now = now.AddSeconds(1);
            var bobLeaseTask = router.LeaseAsync("bob");

            // Wait until alice's disposal has started in AsyncDisposalQueue.
            await aliceDisposeStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // While alice's Dispose() is still blocked, bob MUST NOT have started LoadAsync yet.
            await Task.Delay(50);
            Assert.False(bobLoadStarted.Task.IsCompleted, "Incoming pool LoadAsync started before evicted victim finished Dispose().");

            // Allow alice's Dispose() to finish; bob should now proceed and complete.
            allowAliceDisposeFinish.Set();
            using (await bobLeaseTask.WaitAsync(TimeSpan.FromSeconds(5))) { }

            Assert.Equal(
                new[] { "alice:dispose-start", "alice:dispose-end", "bob:load-start" },
                events.ToArray());
        }

        [Fact]
        public async Task Router_BudgetColdLoad_WarmPoolRequestsBypassColdLoadGate()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");

            var config = CreateConfig(res, poolCapacity: 2);
            config.MaxVramBudgetBytes = 1000;
            config.Avatars.Add(new Avatar { Id = "alice" });

            var aliceLoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseAliceLoad = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    SamplingRate = 32000,
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 400, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 0)
                };
                if (cfg.RuntimeModelId == "alice")
                {
                    eng.OnLoad = async _ =>
                    {
                        aliceLoadStarted.TrySetResult();
                        await releaseAliceLoad.Task.ConfigureAwait(false);
                    };
                }
                return eng;
            });

            await router.InitializeAsync();

            // Start a cold load for alice that holds the cold-load admission gate.
            var aliceTask = router.LeaseAsync("alice");
            await aliceLoadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Warm requests for default must bypass the cold-load gate and complete immediately.
            int warmRate = await router.GetSamplingRateAsync("default").WaitAsync(TimeSpan.FromSeconds(2));
            Assert.Equal(32000, warmRate);
            using (var warmLease = await router.LeaseAsync("default").WaitAsync(TimeSpan.FromSeconds(2)))
            {
                Assert.NotNull(warmLease.Engine);
            }

            Assert.False(aliceTask.IsCompleted);

            releaseAliceLoad.SetResult();
            using (await aliceTask.WaitAsync(TimeSpan.FromSeconds(5))) { }
        }

        [Fact]
        public async Task Router_BudgetColdLoad_BurstForSameUnloadedModel_InitializesOnceAndReusesWarmSlot()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");

            var config = CreateConfig(res, poolCapacity: 2);
            config.MaxVramBudgetBytes = 1000;
            config.Avatars.Add(new Avatar { Id = "alice" });

            var aliceLoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseAliceLoad = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int aliceLoadCount = 0;

            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 400, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 0)
                };
                if (cfg.RuntimeModelId == "alice")
                {
                    eng.OnLoad = async _ =>
                    {
                        Interlocked.Increment(ref aliceLoadCount);
                        aliceLoadStarted.TrySetResult();
                        await releaseAliceLoad.Task.ConfigureAwait(false);
                    };
                }
                return eng;
            });

            await router.InitializeAsync();

            var waiters = Enumerable.Range(0, 5)
                .Select(_ => Task.Run(async () =>
                {
                    using var lease = await router.LeaseAsync("alice").ConfigureAwait(false);
                }))
                .ToArray();

            await aliceLoadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            releaseAliceLoad.SetResult();

            await Task.WhenAll(waiters).WaitAsync(TimeSpan.FromSeconds(5));

            // PoolCapacity=2 with ReuseMemory=false creates 2 engine instances in one pool, or with default ReuseMemory=true creates 1 template.
            // Either way, only one pool initialization ran for v2:alice.
            Assert.Equal(2, router.PoolCount);
            Assert.Equal(new[] { "v2:alice", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());
            int expectedLoadsPerInit = config.ReuseMemory ? 1 : config.PoolCapacity;
            Assert.Equal(expectedLoadsPerInit, Volatile.Read(ref aliceLoadCount));
        }

        [Fact]
        public async Task Router_BudgetColdLoad_CanceledWaiterOnGate_ThrowsOperationCanceledWithoutLeakingGateOrCorruptingPools()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            res.CreateModelDir("models_v2", "bob");
            res.CreateModelDir("models_v2", "carol");

            var config = CreateConfig(res);
            config.MaxVramBudgetBytes = 1000;
            config.Avatars.Add(new Avatar { Id = "alice" });
            config.Avatars.Add(new Avatar { Id = "bob" });
            config.Avatars.Add(new Avatar { Id = "carol" });

            var aliceLoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseAliceLoad = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int bobLoadCount = 0;

            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 400, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 0)
                };
                if (cfg.RuntimeModelId == "alice")
                {
                    eng.OnLoad = async _ =>
                    {
                        aliceLoadStarted.TrySetResult();
                        await releaseAliceLoad.Task.ConfigureAwait(false);
                    };
                }
                else if (cfg.RuntimeModelId == "bob")
                {
                    eng.OnLoad = _ =>
                    {
                        Interlocked.Increment(ref bobLoadCount);
                        return Task.CompletedTask;
                    };
                }
                return eng;
            });

            await router.InitializeAsync();

            // Hold the cold-load gate with alice.
            var aliceTask = router.LeaseAsync("alice");
            await aliceLoadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Queue bob on the cold-load gate and cancel bob while waiting.
            using var bobCts = new CancellationTokenSource();
            var bobTask = router.LeaseAsync("bob", bobCts.Token);
            await Task.Delay(30);
            bobCts.Cancel();

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => bobTask.WaitAsync(TimeSpan.FromSeconds(5)));

            // Release alice and verify pools are intact and bob never loaded.
            releaseAliceLoad.SetResult();
            using (await aliceTask.WaitAsync(TimeSpan.FromSeconds(5))) { }

            Assert.Equal(0, Volatile.Read(ref bobLoadCount));
            Assert.Equal(new[] { "v2:alice", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());

            // Subsequent cold load (carol) must acquire the gate cleanly, proving no semaphore leak.
            using (await router.LeaseAsync("carol").WaitAsync(TimeSpan.FromSeconds(5))) { }
            Assert.Equal(new[] { "v2:carol", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());
        }

        [Fact]
        public async Task Router_BudgetColdLoad_InitializeAsyncParticipatesInColdLoadGate()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");

            var config = CreateConfig(res);
            config.MaxVramBudgetBytes = 1000;
            config.Avatars.Add(new Avatar { Id = "alice" });

            var defaultLoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseDefaultLoad = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var aliceLoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 400, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 0)
                };
                if (cfg.RuntimeModelId == "default")
                {
                    eng.OnLoad = async _ =>
                    {
                        defaultLoadStarted.TrySetResult();
                        await releaseDefaultLoad.Task.ConfigureAwait(false);
                    };
                }
                else if (cfg.RuntimeModelId == "alice")
                {
                    eng.OnLoad = _ =>
                    {
                        aliceLoadStarted.TrySetResult();
                        return Task.CompletedTask;
                    };
                }
                return eng;
            });

            // Start InitializeAsync (startup pre-warm) and race an early LeaseAsync("alice") against it.
            var initTask = router.InitializeAsync();
            await defaultLoadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            var aliceTask = router.LeaseAsync("alice");

            // While default is still initializing inside the cold-load gate, alice must wait.
            await Task.Delay(50);
            Assert.False(aliceLoadStarted.Task.IsCompleted, "Early LeaseAsync raced ahead of InitializeAsync while budget gate was held.");

            releaseDefaultLoad.SetResult();
            await initTask.WaitAsync(TimeSpan.FromSeconds(5));
            using (await aliceTask.WaitAsync(TimeSpan.FromSeconds(5))) { }

            Assert.Equal(new[] { "v2:alice", "v2:default" }, router.ModelKeys.OrderBy(k => k).ToArray());
        }

        [Fact]
        public async Task Router_BudgetColdLoad_DisposeWhileWaiterQueuedOnGate_ThrowsObjectDisposedCleanly()
        {
            using var res = new TempResources();
            res.CreateModelDir("models_v2", "default");
            res.CreateModelDir("models_v2", "alice");
            res.CreateModelDir("models_v2", "bob");

            var config = CreateConfig(res);
            config.MaxVramBudgetBytes = 1000;
            config.Avatars.Add(new Avatar { Id = "alice" });
            config.Avatars.Add(new Avatar { Id = "bob" });

            var aliceLoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            var router = new TtsModelPoolRouter(config, cfg =>
            {
                var eng = new FakeEngine
                {
                    MemoryUsage = new EngineMemoryUsage(DeviceWeightBytes: 400, DeviceWorkspaceBytes: 0, HostKvCacheBytes: 0)
                };
                if (cfg.RuntimeModelId == "alice")
                {
                    eng.OnLoadWithToken = async (_, ct) =>
                    {
                        aliceLoadStarted.TrySetResult();
                        await Task.Delay(Timeout.Infinite, ct).ConfigureAwait(false);
                    };
                }
                return eng;
            });

            await router.InitializeAsync();

            var aliceTask = router.LeaseAsync("alice");
            await aliceLoadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            var bobTask = router.LeaseAsync("bob");
            await Task.Delay(30);

            router.Dispose();

            await Assert.ThrowsAnyAsync<ObjectDisposedException>(() => aliceTask.WaitAsync(TimeSpan.FromSeconds(5)));
            await Assert.ThrowsAnyAsync<ObjectDisposedException>(() => bobTask.WaitAsync(TimeSpan.FromSeconds(5)));
        }
    }
}

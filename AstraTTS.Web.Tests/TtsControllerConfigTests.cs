using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    [Collection(nameof(ConfigHardeningCollection))]
    public class TtsControllerConfigTests
    {
        private sealed class ConfigurableFakeEngine : ITtsEngine
        {
            private readonly int _loadDelayMs;
            private readonly Func<bool> _shouldFailLoad;
            private readonly Func<TTSConfig, Task>? _onLoad;
            public int SamplingRate => 32000;

            public ConfigurableFakeEngine(int loadDelayMs, Func<bool> shouldFailLoad, Func<TTSConfig, Task>? onLoad = null)
            {
                _loadDelayMs = loadDelayMs;
                _shouldFailLoad = shouldFailLoad;
                _onLoad = onLoad;
            }

            public async Task LoadAsync(TTSConfig config)
            {
                if (_onLoad != null)
                    await _onLoad(config);
                if (_loadDelayMs > 0)
                    await Task.Delay(_loadDelayMs);
                if (_shouldFailLoad())
                    throw new InvalidOperationException("Simulated reload failure");
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = new float[16], TokenCount = 1, SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new float[16];
            }

            public void Dispose() { }
        }

        private sealed class TempWorkspace : IDisposable
        {
            public string Root { get; }
            public string ConfigPath { get; }

            public TempWorkspace()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-ctrl-cfg-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "default"));
                ConfigPath = Path.Combine(Root, "config.yaml");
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

        private static TtsController CreateController(AstraTtsSdk sdk)
        {
            return new TtsController(sdk, new StreamSessionManager())
            {
                ControllerContext = new ControllerContext { HttpContext = new DefaultHttpContext() }
            };
        }

        [Fact]
        public async Task AddOrUpdateAvatar_ConcurrentRequests_DoNotLoseUpdates()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            initial.Save(ws.ConfigPath);
            var loaded = TTSConfig.Load(ws.ConfigPath);

            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(loadDelayMs: 25, () => false));
            await sdk.InitializeAsync();

            var tasks = Enumerable.Range(1, 5).Select(i =>
            {
                var controller = CreateController(sdk);
                return controller.AddOrUpdateAvatar(new Avatar
                {
                    Id = $"avatar_{i}",
                    Name = $"Avatar {i}"
                });
            }).ToArray();

            var results = await Task.WhenAll(tasks);

            Assert.All(results, r => Assert.IsType<OkObjectResult>(r));
            Assert.Equal(6, sdk.Config.Avatars.Count);
            for (int i = 1; i <= 5; i++)
            {
                Assert.Contains(sdk.Config.Avatars, a => a.Id == $"avatar_{i}");
            }

            var persisted = TTSConfig.Load(ws.ConfigPath);
            Assert.Equal(6, persisted.Avatars.Count);
        }

        [Fact]
        public async Task AddOrUpdateAvatar_WhenReloadFails_Returns500AndDoesNotMutateLiveConfig()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            initial.Save(ws.ConfigPath);
            var loaded = TTSConfig.Load(ws.ConfigPath);

            bool failLoads = false;
            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(loadDelayMs: 0, () => failLoads));
            await sdk.InitializeAsync();

            failLoads = true;
            var diskBefore = File.ReadAllText(ws.ConfigPath);
            var controller = CreateController(sdk);
            var result = await controller.AddOrUpdateAvatar(new Avatar { Id = "broken", Name = "Broken" });

            var obj = Assert.IsType<ObjectResult>(result);
            Assert.Equal(500, obj.StatusCode);
            Assert.Single(sdk.Config.Avatars);
            Assert.DoesNotContain(sdk.Config.Avatars, a => a.Id == "broken");
            Assert.Equal(diskBefore, File.ReadAllText(ws.ConfigPath));
            var persisted = TTSConfig.DeserializeFile(ws.ConfigPath);
            Assert.Single(persisted.Avatars);
            Assert.DoesNotContain(persisted.Avatars, a => a.Id == "broken");
        }

        [Fact]
        public async Task AddAndDeleteReference_WhenReloadFails_Returns500AndPreservesLiveConfig()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar>
                {
                    new Avatar
                    {
                        Id = "default",
                        Name = "Default",
                        References = new List<ReferenceAudio>
                        {
                            new ReferenceAudio { Id = "ref1", AudioPath = "ref1.wav", Text = "hi" }
                        }
                    }
                }
            };
            initial.Save(ws.ConfigPath);
            var loaded = TTSConfig.Load(ws.ConfigPath);

            bool failLoads = false;
            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(loadDelayMs: 0, () => failLoads));
            await sdk.InitializeAsync();

            var controller = CreateController(sdk);

            // Successful add reference
            var okAdd = await controller.AddReference("default", new ReferenceAudio { Id = "ref2", AudioPath = "ref2.wav", Text = "hello" });
            Assert.IsType<OkObjectResult>(okAdd);
            Assert.Equal(2, sdk.Config.Avatars[0].References.Count);

            // Failing add reference does not mutate live config or disk
            var diskBeforeFailure = File.ReadAllText(ws.ConfigPath);
            failLoads = true;
            var failAdd = await controller.AddReference("default", new ReferenceAudio { Id = "ref3", AudioPath = "ref3.wav", Text = "fail" });
            var failAddObj = Assert.IsType<ObjectResult>(failAdd);
            Assert.Equal(500, failAddObj.StatusCode);
            Assert.Equal(2, sdk.Config.Avatars[0].References.Count);
            Assert.DoesNotContain(sdk.Config.Avatars[0].References, r => r.Id == "ref3");
            Assert.Equal(diskBeforeFailure, File.ReadAllText(ws.ConfigPath));

            // Failing delete reference does not mutate live config or disk
            var failDel = await controller.DeleteReference("default", "ref1");
            var failDelObj = Assert.IsType<ObjectResult>(failDel);
            Assert.Equal(500, failDelObj.StatusCode);
            Assert.Equal(2, sdk.Config.Avatars[0].References.Count);
            Assert.Contains(sdk.Config.Avatars[0].References, r => r.Id == "ref1");
            Assert.Equal(diskBeforeFailure, File.ReadAllText(ws.ConfigPath));

            var persisted = TTSConfig.DeserializeFile(ws.ConfigPath);
            Assert.Equal(2, persisted.Avatars[0].References.Count);
            Assert.Contains(persisted.Avatars[0].References, r => r.Id == "ref1");
            Assert.DoesNotContain(persisted.Avatars[0].References, r => r.Id == "ref3");
        }

        [Fact]
        public async Task UpdateConfig_WhenReloadFails_Returns500AndPreservesLiveConfig()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                Speed = 1.0f,
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            initial.Save(ws.ConfigPath);
            var loaded = TTSConfig.Load(ws.ConfigPath);

            bool failLoads = false;
            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(loadDelayMs: 0, () => failLoads));
            await sdk.InitializeAsync();

            failLoads = true;
            var diskBefore = File.ReadAllText(ws.ConfigPath);
            var controller = CreateController(sdk);
            var updated = sdk.Config.Clone();
            updated.Speed = 1.75f;

            var result = await controller.UpdateConfig(JsonSerializer.SerializeToElement(updated));

            var obj = Assert.IsType<ObjectResult>(result);
            Assert.Equal(500, obj.StatusCode);
            Assert.Equal(1.0f, sdk.Config.Speed);
            Assert.Equal(diskBefore, File.ReadAllText(ws.ConfigPath));
            Assert.Equal(1.0f, TTSConfig.DeserializeFile(ws.ConfigPath).Speed);
        }

        [Fact]
        public async Task ResetConfig_WhenApplyFails_Returns500AndPreservesLiveConfigAndDisk()
        {
            using var ws = new TempWorkspace();
            var templatePath = Path.Combine(ws.Root, "config.template.yaml");
            var template = new TTSConfig
            {
                ResourcesDir = "./resources",
                DefaultAvatarId = "default",
                Speed = 1.0f,
                TopK = 15,
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            template.Save(templatePath);

            var initial = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                Speed = 1.8f,
                TopK = 42,
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            initial.Save(ws.ConfigPath);
            var loaded = TTSConfig.Load(ws.ConfigPath);

            bool failLoads = false;
            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(loadDelayMs: 0, () => failLoads));
            await sdk.InitializeAsync();

            failLoads = true;
            var diskBefore = File.ReadAllText(ws.ConfigPath);
            var controller = CreateController(sdk);

            var result = await controller.ResetConfig();

            var obj = Assert.IsType<ObjectResult>(result);
            Assert.Equal(500, obj.StatusCode);
            Assert.Equal(1.8f, sdk.Config.Speed);
            Assert.Equal(42, sdk.Config.TopK);
            Assert.Equal(diskBefore, File.ReadAllText(ws.ConfigPath));
            var persisted = TTSConfig.DeserializeFile(ws.ConfigPath);
            Assert.Equal(1.8f, persisted.Speed);
            Assert.Equal(42, persisted.TopK);
        }

        [Fact]
        public async Task UpdateConfig_WhenSaveFails_Returns500AndRollsBackLiveConfig()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                Speed = 1.0f,
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            initial.Save(ws.ConfigPath);
            var loaded = TTSConfig.Load(ws.ConfigPath);

            int loadCount = 0;
            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(
                loadDelayMs: 0,
                () => false,
                _ =>
                {
                    Interlocked.Increment(ref loadCount);
                    return Task.CompletedTask;
                }));
            await sdk.InitializeAsync();

            // Replace config.yaml with a directory so File.Move in TTSConfig.Save fails deterministically across platforms.
            File.Delete(ws.ConfigPath);
            Directory.CreateDirectory(ws.ConfigPath);

            var controller = CreateController(sdk);
            var updated = sdk.Config.Clone();
            updated.Speed = 1.75f;

            var result = await controller.UpdateConfig(JsonSerializer.SerializeToElement(updated));

            var obj = Assert.IsType<ObjectResult>(result);
            Assert.Equal(500, obj.StatusCode);
            Assert.Equal(1.0f, sdk.Config.Speed);
            // 1 initial load + 1 candidate apply + 1 rollback apply
            Assert.Equal(3, loadCount);
            Assert.True(Directory.Exists(ws.ConfigPath));
        }

        [Fact]
        public async Task Reload_ConcurrentWithUpdateConfig_WaitsForMutationLock()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                Speed = 1.0f,
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            initial.Save(ws.ConfigPath);
            var loaded = TTSConfig.Load(ws.ConfigPath);

            var updateLoadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var allowUpdateLoadToFinish = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int loadStarts = 0;

            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(
                loadDelayMs: 0,
                () => false,
                async _ =>
                {
                    int call = Interlocked.Increment(ref loadStarts);
                    if (call == 2)
                    {
                        updateLoadStarted.TrySetResult();
                        await allowUpdateLoadToFinish.Task;
                    }
                }));
            await sdk.InitializeAsync();

            var updateController = CreateController(sdk);
            var reloadController = CreateController(sdk);
            var updated = sdk.Config.Clone();
            updated.Speed = 1.6f;

            var updateTask = updateController.UpdateConfig(JsonSerializer.SerializeToElement(updated));
            await updateLoadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // While UpdateConfig is applying (before saving), Reload must block on _configMutationLock.
            var reloadTask = reloadController.Reload();
            await Task.Delay(50);
            Assert.False(reloadTask.IsCompleted);
            Assert.Equal(2, Volatile.Read(ref loadStarts));
            Assert.Equal(1.0f, TTSConfig.DeserializeFile(ws.ConfigPath).Speed);

            allowUpdateLoadToFinish.TrySetResult();

            var updateResult = await updateTask.WaitAsync(TimeSpan.FromSeconds(5));
            var reloadResult = await reloadTask.WaitAsync(TimeSpan.FromSeconds(5));

            Assert.IsType<OkObjectResult>(updateResult);
            Assert.IsType<OkObjectResult>(reloadResult);
            Assert.Equal(3, Volatile.Read(ref loadStarts));
            Assert.Equal(1.6f, sdk.Config.Speed);
            Assert.Equal(1.6f, TTSConfig.DeserializeFile(ws.ConfigPath).Speed);
        }
    }
}

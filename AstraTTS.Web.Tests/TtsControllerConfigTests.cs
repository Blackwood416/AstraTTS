using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    [Collection(nameof(WebSharedStateCollection))]
    public class TtsControllerConfigTests
    {
        private sealed class ConfigurableFakeEngine : ITtsEngine
        {
            private readonly int _loadDelayMs;
            private readonly Func<bool> _shouldFailLoad;
            public int SamplingRate => 32000;

            public ConfigurableFakeEngine(int loadDelayMs, Func<bool> shouldFailLoad)
            {
                _loadDelayMs = loadDelayMs;
                _shouldFailLoad = shouldFailLoad;
            }

            public async Task LoadAsync(TTSConfig config)
            {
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
            var controller = CreateController(sdk);
            var result = await controller.AddOrUpdateAvatar(new Avatar { Id = "broken", Name = "Broken" });

            var obj = Assert.IsType<ObjectResult>(result);
            Assert.Equal(500, obj.StatusCode);
            Assert.Single(sdk.Config.Avatars);
            Assert.DoesNotContain(sdk.Config.Avatars, a => a.Id == "broken");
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

            // Failing add reference does not mutate live config
            failLoads = true;
            var failAdd = await controller.AddReference("default", new ReferenceAudio { Id = "ref3", AudioPath = "ref3.wav", Text = "fail" });
            var failAddObj = Assert.IsType<ObjectResult>(failAdd);
            Assert.Equal(500, failAddObj.StatusCode);
            Assert.Equal(2, sdk.Config.Avatars[0].References.Count);
            Assert.DoesNotContain(sdk.Config.Avatars[0].References, r => r.Id == "ref3");

            // Failing delete reference does not mutate live config
            var failDel = await controller.DeleteReference("default", "ref1");
            var failDelObj = Assert.IsType<ObjectResult>(failDel);
            Assert.Equal(500, failDelObj.StatusCode);
            Assert.Equal(2, sdk.Config.Avatars[0].References.Count);
            Assert.Contains(sdk.Config.Avatars[0].References, r => r.Id == "ref1");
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
            var controller = CreateController(sdk);
            var updated = sdk.Config.Clone();
            updated.Speed = 1.75f;

            var result = await controller.UpdateConfig(JsonSerializer.SerializeToElement(updated));

            var obj = Assert.IsType<ObjectResult>(result);
            Assert.Equal(500, obj.StatusCode);
            Assert.Equal(1.0f, sdk.Config.Speed);
        }

        [Fact]
        public async Task AddOrUpdateAvatar_NormalizesAndPersistsModelId()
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

            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(loadDelayMs: 0, () => false));
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            // 1. Trims and persists explicit shared ModelId
            var saveShared = await controller.AddOrUpdateAvatar(new Avatar
            {
                Id = "child_voice",
                Name = "Child Voice",
                ModelId = "  shared_v2  "
            });
            Assert.IsType<OkObjectResult>(saveShared);
            Assert.Equal("shared_v2", sdk.Config.Avatars.Single(a => a.Id == "child_voice").ModelId);
            Assert.Equal("shared_v2", TTSConfig.Load(ws.ConfigPath).Avatars.Single(a => a.Id == "child_voice").ModelId);

            // 2. Normalizes whitespace-only ModelId to null
            var clearModelId = await controller.AddOrUpdateAvatar(new Avatar
            {
                Id = "child_voice",
                Name = "Child Voice",
                ModelId = "   "
            });
            Assert.IsType<OkObjectResult>(clearModelId);
            Assert.Null(sdk.Config.Avatars.Single(a => a.Id == "child_voice").ModelId);
            Assert.Null(TTSConfig.Load(ws.ConfigPath).Avatars.Single(a => a.Id == "child_voice").ModelId);

            // 3. Preserves absolute/custom ModelId path without rejecting it
            var customPath = Path.Combine(ws.Root, "external_models", "custom_v5");
            var saveAbsolute = await controller.AddOrUpdateAvatar(new Avatar
            {
                Id = "external_voice",
                Name = "External Voice",
                ModelId = $"  {customPath}  "
            });
            Assert.IsType<OkObjectResult>(saveAbsolute);
            Assert.Equal(customPath, sdk.Config.Avatars.Single(a => a.Id == "external_voice").ModelId);
            Assert.Equal(customPath, TTSConfig.Load(ws.ConfigPath).Avatars.Single(a => a.Id == "external_voice").ModelId);
        }
    }
}

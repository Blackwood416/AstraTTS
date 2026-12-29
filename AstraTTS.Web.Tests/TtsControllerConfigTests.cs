using System.Text.Json;
using System.Text.Json.Nodes;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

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

        private sealed class FakeHostEnvironment : IHostEnvironment
        {
            public string EnvironmentName { get; set; } = Environments.Production;
            public string ApplicationName { get; set; } = "AstraTTS.Web.Tests";
            public string ContentRootPath { get; set; } = AppContext.BaseDirectory;
            public IFileProvider ContentRootFileProvider { get; set; } = new NullFileProvider();
        }

        private sealed class RecordingLogger<T> : ILogger<T>
        {
            public List<(LogLevel Level, string Message, Exception? Exception)> Entries { get; } = new();

            public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
            public bool IsEnabled(LogLevel logLevel) => true;

            public void Log<TState>(
                LogLevel logLevel,
                EventId eventId,
                TState state,
                Exception? exception,
                Func<TState, Exception?, string> formatter)
            {
                Entries.Add((logLevel, formatter(state, exception), exception));
            }
        }

        private static JsonElement SerializeActionResultValue(object? value)
        {
            var json = JsonSerializer.Serialize(value);
            using var doc = JsonDocument.Parse(json);
            return doc.RootElement.Clone();
        }

        [Fact]
        public async Task GetStatus_DoesNotExposeHostFilesystemPaths()
        {
            using var ws = new TempWorkspace();
            var cfg = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new ConfigurableFakeEngine(0, () => false));
            await sdk.InitializeAsync();

            var controller = CreateController(sdk);
            var ok = Assert.IsType<OkObjectResult>(controller.GetStatus());
            var body = SerializeActionResultValue(ok.Value);
            var rawJson = body.GetRawText();

            var modelVersion = body.GetProperty("ModelVersion").GetString();
            Assert.Equal("v2", modelVersion);
            Assert.DoesNotContain(ws.Root, rawJson);
            Assert.DoesNotContain("models_v2", rawJson);
        }

        [Fact]
        public async Task GetAvatarAndReferences_DoNotExposeAudioPathOrHostPaths()
        {
            using var ws = new TempWorkspace();
            var secretAudioPath = Path.Combine(ws.Root, "secret_dir", "private_voice.wav");
            var cfg = new TTSConfig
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
                        DefaultReferenceId = "ref1",
                        References = new List<ReferenceAudio>
                        {
                            new ReferenceAudio
                            {
                                Id = "ref1",
                                Name = "Calm",
                                Text = "Hello",
                                Language = "en",
                                AudioPath = secretAudioPath
                            }
                        }
                    }
                }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new ConfigurableFakeEngine(0, () => false));
            await sdk.InitializeAsync();

            var controller = CreateController(sdk);

            var avatarOk = Assert.IsType<OkObjectResult>(controller.GetAvatar("default"));
            var avatarBody = SerializeActionResultValue(avatarOk.Value);
            var avatarRaw = avatarBody.GetRawText();
            var avatarRef = Assert.Single(avatarBody.GetProperty("References").EnumerateArray());
            Assert.False(avatarRef.TryGetProperty("AudioPath", out _));
            Assert.False(avatarRef.TryGetProperty("audioPath", out _));
            Assert.DoesNotContain(ws.Root, avatarRaw);
            Assert.DoesNotContain("private_voice.wav", avatarRaw);

            var refsOk = Assert.IsType<OkObjectResult>(controller.GetAvatarReferences("default"));
            var refsBody = SerializeActionResultValue(refsOk.Value);
            var refsRaw = refsBody.GetRawText();
            var singleRef = Assert.Single(refsBody.EnumerateArray());
            Assert.False(singleRef.TryGetProperty("AudioPath", out _));
            Assert.False(singleRef.TryGetProperty("audioPath", out _));
            Assert.DoesNotContain(ws.Root, refsRaw);
            Assert.DoesNotContain("private_voice.wav", refsRaw);
        }

        [Fact]
        public async Task ResetConfig_WhenTemplateMissing_ReturnsGeneric404WithoutHostPaths()
        {
            using var ws = new TempWorkspace();
            var cfg = new TTSConfig
            {
                ResourcesDir = ws.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default", Name = "Default" } }
            };
            cfg.Save(ws.ConfigPath);
            var loaded = TTSConfig.Load(ws.ConfigPath);

            // Ensure base directory template does not accidentally exist during this test
            var baseTemplate = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "config.template.yaml");
            string? backupPath = null;
            if (File.Exists(baseTemplate))
            {
                backupPath = baseTemplate + ".bak." + Guid.NewGuid().ToString("N");
                File.Move(baseTemplate, backupPath);
            }

            try
            {
                using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(0, () => false));
                await sdk.InitializeAsync();

                var logger = new RecordingLogger<TtsController>();
                var controller = new TtsController(
                    sdk,
                    new StreamSessionManager(),
                    environment: new FakeHostEnvironment { EnvironmentName = Environments.Production },
                    logger: logger)
                {
                    ControllerContext = new ControllerContext { HttpContext = new DefaultHttpContext() }
                };

                var result = await controller.ResetConfig();
                var obj = Assert.IsType<ObjectResult>(result);
                Assert.Equal(404, obj.StatusCode);

                var body = SerializeActionResultValue(obj.Value);
                var message = body.GetProperty("message").GetString();
                Assert.NotNull(message);
                Assert.DoesNotContain(ws.Root, message);
                Assert.DoesNotContain(AppDomain.CurrentDomain.BaseDirectory, message);
                Assert.Contains(logger.Entries, e => e.Level == LogLevel.Warning && e.Message.Contains(ws.Root));
            }
            finally
            {
                if (backupPath != null && File.Exists(backupPath))
                    File.Move(backupPath, baseTemplate, overwrite: true);
            }
        }

        [Theory]
        [InlineData("Production", false, false)]
        [InlineData(null, false, false)]
        [InlineData("Development", true, false)]
        [InlineData("Development", true, true)]
        public async Task ControllerCatchBlocks_RedactExceptionsOutsideDevelopment_AndLogFullException(
            string? environmentName,
            bool expectRawMessage,
            bool resolveFromRequestServices)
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
            using var sdk = new AstraTtsSdk(loaded, _ => new ConfigurableFakeEngine(0, () => failLoads));
            await sdk.InitializeAsync();
            failLoads = true;

            var logger = new RecordingLogger<TtsController>();
            IHostEnvironment? env = environmentName == null
                ? null
                : new FakeHostEnvironment { EnvironmentName = environmentName };

            var http = new DefaultHttpContext();
            TtsController controller;
            if (resolveFromRequestServices)
            {
                var services = new ServiceCollection();
                if (env != null) services.AddSingleton<IHostEnvironment>(env);
                services.AddSingleton<ILogger<TtsController>>(logger);
                http.RequestServices = services.BuildServiceProvider();
                controller = new TtsController(sdk, new StreamSessionManager())
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };
            }
            else
            {
                controller = new TtsController(sdk, new StreamSessionManager(), environment: env, logger: logger)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };
            }

            // 1. Reload catch block
            var reloadObj = Assert.IsType<ObjectResult>(await controller.Reload());
            Assert.Equal(500, reloadObj.StatusCode);
            var reloadMsg = SerializeActionResultValue(reloadObj.Value).GetProperty("message").GetString();

            // 2. UpdateConfig catch block
            var updated = sdk.Config.Clone();
            updated.Speed = 1.5f;
            var updateObj = Assert.IsType<ObjectResult>(await controller.UpdateConfig(JsonSerializer.SerializeToElement(updated)));
            Assert.Equal(500, updateObj.StatusCode);
            var updateMsg = SerializeActionResultValue(updateObj.Value).GetProperty("message").GetString();

            // 3. SaveAndApplyConfigAsync catch block (via AddOrUpdateAvatar)
            var saveObj = Assert.IsType<ObjectResult>(await controller.AddOrUpdateAvatar(new Avatar { Id = "broken", Name = "Broken" }));
            Assert.Equal(500, saveObj.StatusCode);
            var saveMsg = SerializeActionResultValue(saveObj.Value).GetProperty("message").GetString();

            foreach (var msg in new[] { reloadMsg, updateMsg, saveMsg })
            {
                Assert.NotNull(msg);
                if (expectRawMessage)
                {
                    Assert.Contains("Simulated reload failure", msg);
                }
                else
                {
                    Assert.Equal("An internal server error occurred.", msg);
                    Assert.DoesNotContain("Simulated reload failure", msg);
                }
            }

            Assert.True(logger.Entries.Count(e => e.Level == LogLevel.Error && e.Exception?.Message.Contains("Simulated reload failure") == true) >= 3);
        }

        [Fact]
        public void BuildRedactedConfigResponse_IncludesV2AcceleratorAndVulkanFieldsInCamelCase()
        {
            var config = new TTSConfig
            {
                V2Accelerator = "vulkan",
                VulkanPrecision = "fp16",
                VulkanFallbackToCpu = false,
                VulkanDeviceIndex = 1
            };

            var json = TtsController.BuildRedactedConfigResponse(config);

            Assert.Equal("vulkan", json["v2Accelerator"]?.GetValue<string>());
            Assert.Equal("fp16", json["vulkanPrecision"]?.GetValue<string>());
            Assert.False(json["vulkanFallbackToCpu"]?.GetValue<bool>());
            Assert.Equal(1, json["vulkanDeviceIndex"]?.GetValue<int>());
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

            // 3. Rejects absolute/custom ModelId paths under the shared core path-confinement policy
            var customPath = Path.Combine(ws.Root, "external_models", "custom_v5");
            var saveAbsolute = await controller.AddOrUpdateAvatar(new Avatar
            {
                Id = "external_voice",
                Name = "External Voice",
                ModelId = $"  {customPath}  "
            });
            Assert.IsType<BadRequestObjectResult>(saveAbsolute);
            Assert.DoesNotContain(sdk.Config.Avatars, a => a.Id == "external_voice");
            Assert.DoesNotContain(TTSConfig.Load(ws.ConfigPath).Avatars, a => a.Id == "external_voice");
        }
    }
}

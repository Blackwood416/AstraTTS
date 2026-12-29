using System.Net;
using System.Reflection;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Configuration;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

namespace AstraTTS.Web.Tests
{
    [Collection(nameof(WebSharedStateCollection))]
    public class PathConfinementHttpTests
    {
        private static readonly JsonSerializerOptions CamelCaseOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        private sealed class FakeEngine : ITtsEngine
        {
            public int SamplingRate => 32000;
            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = new float[16], TokenCount = 1, SampleRate = SamplingRate });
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

        private sealed class MissingRefThrowingEngine : ITtsEngine
        {
            private TTSConfig? _config;
            public int SamplingRate => 32000;
            public Task LoadAsync(TTSConfig config)
            {
                _config = config;
                return Task.CompletedTask;
            }
            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                var (avatar, reference) = TtsEngineV2.ResolveReference(_config!, options.AvatarId, options.ReferenceId);
                TtsEngineV2.ResolveReferenceAudioPath(_config!, avatar, reference);
                return Task.FromResult(new TtsResult { Audio = new float[16], TokenCount = 1, SampleRate = SamplingRate });
            }
            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield break;
            }
            public void Dispose() { }
        }

        private sealed class TempWorkspace : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string OutsideDir { get; }
            public string ConfigPath { get; }

            public TempWorkspace()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-web-confine-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                OutsideDir = Path.Combine(Root, "outside");
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "shared"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v1", "default"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v2", "default"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "avatars", "default", "references"));
                Directory.CreateDirectory(OutsideDir);
                ConfigPath = Path.Combine(Root, "config.yaml");
            }

            public TTSConfig CreateAndLoadInitialConfig()
            {
                var initial = new TTSConfig
                {
                    ResourcesDir = ResourcesDir,
                    DefaultAvatarId = "default",
                    UseEngineV2 = true,
                    PoolCapacity = 1,
                    Avatars = new List<Avatar>
                    {
                        new Avatar
                        {
                            Id = "default",
                            Name = "Default",
                            DefaultReferenceId = "default",
                            References = new List<ReferenceAudio>
                            {
                                new ReferenceAudio { Id = "default", AudioPath = "normal.wav", Text = "你好" }
                            }
                        }
                    }
                };
                initial.Save(ConfigPath);
                return TTSConfig.Load(ConfigPath);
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
                    // best effort cleanup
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

        private static JsonElement ToJsonElement(object value)
        {
            var json = JsonSerializer.Serialize(value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            return doc.RootElement.Clone();
        }

        [Theory]
        [InlineData("../outside")]
        [InlineData("/etc")]
        [InlineData("C:\\models")]
        [InlineData("bad/id")]
        [InlineData("..")]
        public async Task UpdateConfig_RejectsInvalidDefaultAvatarId_With400AndNoDiskMutation(string badDefaultAvatarId)
        {
            using var ws = new TempWorkspace();
            var loaded = ws.CreateAndLoadInitialConfig();
            var originalYaml = File.ReadAllText(ws.ConfigPath);

            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            var payload = sdk.Config.Clone();
            payload.DefaultAvatarId = badDefaultAvatarId;

            var result = await controller.UpdateConfig(ToJsonElement(payload));
            Assert.IsType<BadRequestObjectResult>(result);
            Assert.Equal("default", sdk.Config.DefaultAvatarId);
            Assert.Equal(originalYaml, File.ReadAllText(ws.ConfigPath));
        }

        [Theory]
        [InlineData("/etc/passwd")]
        [InlineData("C:\\secret.txt")]
        [InlineData("../outside/secret.txt")]
        [InlineData("..\\outside\\secret.txt")]
        [InlineData("bad\0dict.txt")]
        public async Task UpdateConfig_RejectsEscapedCustomDictPath_With400AndNoDiskMutation(string badDictPath)
        {
            using var ws = new TempWorkspace();
            var loaded = ws.CreateAndLoadInitialConfig();
            var originalYaml = File.ReadAllText(ws.ConfigPath);

            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            var payload = sdk.Config.Clone();
            payload.G2P.CustomDictPath = badDictPath;

            var result = await controller.UpdateConfig(ToJsonElement(payload));
            Assert.IsType<BadRequestObjectResult>(result);
            Assert.Equal("custom_dict.txt", sdk.Config.G2P.CustomDictPath);
            Assert.Equal(originalYaml, File.ReadAllText(ws.ConfigPath));
        }

        [Theory]
        [InlineData("../outside")]
        [InlineData("/etc")]
        [InlineData("C:\\models")]
        [InlineData("bad/model")]
        public async Task UpdateConfig_RejectsInvalidAvatarModelId_With400AndNoDiskMutation(string badModelId)
        {
            using var ws = new TempWorkspace();
            var loaded = ws.CreateAndLoadInitialConfig();
            var originalYaml = File.ReadAllText(ws.ConfigPath);

            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            var payload = sdk.Config.Clone();
            payload.Avatars.Add(new Avatar { Id = "alice", Name = "Alice", ModelId = badModelId });

            var result = await controller.UpdateConfig(ToJsonElement(payload));
            Assert.IsType<BadRequestObjectResult>(result);
            Assert.DoesNotContain(sdk.Config.Avatars, a => a.Id == "alice");
            Assert.Equal(originalYaml, File.ReadAllText(ws.ConfigPath));
        }

        [Theory]
        [InlineData("/etc/passwd")]
        [InlineData("C:\\secret.wav")]
        [InlineData("../outside.wav")]
        [InlineData("..\\outside.wav")]
        [InlineData("sub/../../outside.wav")]
        public async Task UpdateConfig_RejectsEscapedReferenceAudioPath_With400AndNoDiskMutation(string badAudioPath)
        {
            using var ws = new TempWorkspace();
            var loaded = ws.CreateAndLoadInitialConfig();
            var originalYaml = File.ReadAllText(ws.ConfigPath);

            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            var payload = sdk.Config.Clone();
            payload.Avatars[0].References[0].AudioPath = badAudioPath;

            var result = await controller.UpdateConfig(ToJsonElement(payload));
            Assert.IsType<BadRequestObjectResult>(result);
            Assert.Equal("normal.wav", sdk.Config.Avatars[0].References[0].AudioPath);
            Assert.Equal(originalYaml, File.ReadAllText(ws.ConfigPath));
        }

        [SkippableFact]
        public async Task UpdateConfig_RejectsSymlinkEscapes_With400()
        {
            using var ws = new TempWorkspace();
            var outsideFile = Path.Combine(ws.OutsideDir, "secret.txt");
            File.WriteAllText(outsideFile, "secret");

            var dictLink = Path.Combine(ws.ResourcesDir, "shared", "escape_dict.txt");
            var modelLink = Path.Combine(ws.ResourcesDir, "models_v2", "escape_model");
            var audioLink = Path.Combine(ws.ResourcesDir, "avatars", "default", "references", "escape.wav");
            try
            {
                File.CreateSymbolicLink(dictLink, outsideFile);
                Directory.CreateSymbolicLink(modelLink, ws.OutsideDir);
                File.CreateSymbolicLink(audioLink, outsideFile);
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
            {
                Skip.If(true, $"Environment cannot create symlinks: {ex.Message}");
            }

            var loaded = ws.CreateAndLoadInitialConfig();
            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            var badDictCfg = sdk.Config.Clone();
            badDictCfg.G2P.CustomDictPath = "escape_dict.txt";
            Assert.IsType<BadRequestObjectResult>(await controller.UpdateConfig(ToJsonElement(badDictCfg)));

            var badModelCfg = sdk.Config.Clone();
            badModelCfg.Avatars.Add(new Avatar { Id = "alice", ModelId = "escape_model" });
            Assert.IsType<BadRequestObjectResult>(await controller.UpdateConfig(ToJsonElement(badModelCfg)));

            var badAudioCfg = sdk.Config.Clone();
            badAudioCfg.Avatars[0].References[0].AudioPath = "escape.wav";
            Assert.IsType<BadRequestObjectResult>(await controller.UpdateConfig(ToJsonElement(badAudioCfg)));
        }

        [Theory]
        [InlineData("../outside")]
        [InlineData("/etc")]
        [InlineData("C:\\models")]
        [InlineData("a/b")]
        public async Task AddOrUpdateAvatar_RejectsInvalidModelId_With400AndNoMutation(string badModelId)
        {
            using var ws = new TempWorkspace();
            var loaded = ws.CreateAndLoadInitialConfig();
            var originalYaml = File.ReadAllText(ws.ConfigPath);

            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            var result = await controller.AddOrUpdateAvatar(new Avatar
            {
                Id = "alice",
                Name = "Alice",
                ModelId = badModelId
            });

            Assert.IsType<BadRequestObjectResult>(result);
            Assert.DoesNotContain(sdk.Config.Avatars, a => a.Id == "alice");
            Assert.Equal(originalYaml, File.ReadAllText(ws.ConfigPath));
        }

        [Theory]
        [InlineData("/etc/passwd")]
        [InlineData("C:\\secret.wav")]
        [InlineData("../outside.wav")]
        [InlineData("..\\outside.wav")]
        public async Task AddOrUpdateAvatar_And_AddReference_RejectEscapedAudioPath_With400AndNoMutation(string badAudioPath)
        {
            using var ws = new TempWorkspace();
            var loaded = ws.CreateAndLoadInitialConfig();
            var originalYaml = File.ReadAllText(ws.ConfigPath);

            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            var avatarResult = await controller.AddOrUpdateAvatar(new Avatar
            {
                Id = "alice",
                Name = "Alice",
                References = new List<ReferenceAudio>
                {
                    new ReferenceAudio { Id = "ref1", AudioPath = badAudioPath, Text = "hi" }
                }
            });
            Assert.IsType<BadRequestObjectResult>(avatarResult);
            Assert.DoesNotContain(sdk.Config.Avatars, a => a.Id == "alice");

            var refResult = await controller.AddReference("default", new ReferenceAudio
            {
                Id = "evil_ref",
                AudioPath = badAudioPath,
                Text = "hi"
            });
            Assert.IsType<BadRequestObjectResult>(refResult);
            Assert.DoesNotContain(sdk.Config.Avatars[0].References, r => r.Id == "evil_ref");
            Assert.Equal(originalYaml, File.ReadAllText(ws.ConfigPath));
        }

        [Fact]
        public async Task ValidRelativePathsAndIds_StillSaveSuccessfully()
        {
            using var ws = new TempWorkspace();
            var loaded = ws.CreateAndLoadInitialConfig();
            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var controller = CreateController(sdk);

            var cfg = sdk.Config.Clone();
            cfg.G2P.CustomDictPath = "sub/custom_dict.txt";
            cfg.Avatars.Add(new Avatar
            {
                Id = "alice",
                Name = "Alice",
                ModelId = "alice_v2",
                References = new List<ReferenceAudio>
                {
                    new ReferenceAudio { Id = "happy", AudioPath = "moods/happy.wav", Text = "hello" }
                }
            });

            Assert.IsType<OkObjectResult>(await controller.UpdateConfig(ToJsonElement(cfg)));
            Assert.IsType<OkObjectResult>(await controller.AddReference("alice", new ReferenceAudio
            {
                Id = "calm",
                AudioPath = "moods/calm.wav",
                Text = "calm"
            }));
        }

        [Fact]
        public async Task Synthesis_MissingReferenceAudio_ReturnsHttp400WithIdsAndNoHostPath()
        {
            using var ws = new TempWorkspace();
            var config = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                DefaultAvatarId = "alice",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar>
                {
                    new Avatar
                    {
                        Id = "alice",
                        Name = "Alice",
                        DefaultReferenceId = "missing_ref",
                        References = new List<ReferenceAudio>
                        {
                            new ReferenceAudio
                            {
                                Id = "missing_ref",
                                AudioPath = "does_not_exist.wav",
                                Text = "你好"
                            }
                        }
                    }
                }
            };

            var builder = WebApplication.CreateBuilder(new WebApplicationOptions
            {
                EnvironmentName = Environments.Production,
                ApplicationName = typeof(TtsController).Assembly.GetName().Name
            });
            builder.WebHost.UseUrls("http://127.0.0.1:0");

            var sdk = new AstraTtsSdk(config, _ => new MissingRefThrowingEngine());
            await sdk.InitializeAsync();

            builder.Services.AddSingleton(sdk);
            builder.Services.AddSingleton<StreamSessionManager>();
            builder.Services.AddSingleton<AdminEndpointGuard>();
            builder.Services.AddSingleton<TtsApiKeyGuard>();
            builder.Services.AddSingleton<OpenAIApiKeyGuard>();
            builder.Services.AddControllers()
                .ConfigureAstraOpenAIModelValidation()
                .AddApplicationPart(typeof(TtsController).Assembly);
            builder.Services.AddAstraRateLimiting(builder.Configuration);

            await using var app = builder.Build();
            app.UseMiddleware<TtsExceptionMiddleware>();
            app.UseRateLimiter();
            app.MapControllers();
            await app.StartAsync();

            try
            {
                var server = app.Services.GetRequiredService<IServer>();
                var address = server.Features.Get<IServerAddressesFeature>()!.Addresses.First();
                using var client = new HttpClient { BaseAddress = new Uri(address) };

                var bodyJson = JsonSerializer.Serialize(new
                {
                    text = "你好世界",
                    avatarId = "alice",
                    referenceId = "missing_ref"
                });
                using var resp = await client.PostAsync(
                    "/api/tts/predict",
                    new StringContent(bodyJson, Encoding.UTF8, "application/json"));

                var responseBody = await resp.Content.ReadAsStringAsync();
                Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
                Assert.Contains("alice", responseBody);
                Assert.Contains("missing_ref", responseBody);
                Assert.DoesNotContain(ws.Root, responseBody, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain(ws.ResourcesDir, responseBody, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("does_not_exist.wav", responseBody, StringComparison.OrdinalIgnoreCase);
            }
            finally
            {
                await app.StopAsync();
                sdk.Dispose();
            }
        }
    }
}

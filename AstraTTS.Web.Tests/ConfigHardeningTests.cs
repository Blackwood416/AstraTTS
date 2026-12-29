using System.Text.Json;
using System.Text.Json.Nodes;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    [Collection(nameof(WebSharedStateCollection))]
    public class ConfigHardeningTests
    {
        private static readonly JsonSerializerOptions CamelCaseOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        private sealed class EnvScope : IDisposable
        {
            private readonly string? _prevAdmin;
            private readonly string? _prevOpenAi;
            private readonly string? _prevTts;

            public EnvScope(string? adminKey, string? openAiKey, string? ttsKey = null)
            {
                _prevAdmin = Environment.GetEnvironmentVariable(TTSConfig.AdminApiKeyEnvVar);
                _prevOpenAi = Environment.GetEnvironmentVariable(TTSConfig.OpenAIApiKeyEnvVar);
                _prevTts = Environment.GetEnvironmentVariable(TTSConfig.TtsApiKeyEnvVar);
                Environment.SetEnvironmentVariable(TTSConfig.AdminApiKeyEnvVar, adminKey);
                Environment.SetEnvironmentVariable(TTSConfig.OpenAIApiKeyEnvVar, openAiKey);
                Environment.SetEnvironmentVariable(TTSConfig.TtsApiKeyEnvVar, ttsKey);
            }

            public void Dispose()
            {
                Environment.SetEnvironmentVariable(TTSConfig.AdminApiKeyEnvVar, _prevAdmin);
                Environment.SetEnvironmentVariable(TTSConfig.OpenAIApiKeyEnvVar, _prevOpenAi);
                Environment.SetEnvironmentVariable(TTSConfig.TtsApiKeyEnvVar, _prevTts);
            }
        }

        private sealed class FakeEngine : ITtsEngine
        {
            public int SamplingRate => 32000;
            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = Array.Empty<float>(), TokenCount = 0, SampleRate = SamplingRate });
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
            public string ConfigPath { get; }
            public string TemplatePath { get; }
            public string ResourcesDir { get; }

            public TempWorkspace()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-hardening-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v2", "default"));
                ConfigPath = Path.Combine(Root, "config.yaml");
                TemplatePath = Path.Combine(Root, "config.template.yaml");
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

        private static JsonElement ToJsonElement(object value)
        {
            var json = JsonSerializer.Serialize(value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            return doc.RootElement.Clone();
        }

        [Fact]
        public void EnvOverrides_ApplyOnLoadAndReload_AndAreNotPersistedToDisk()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                AdminApiKey = null,
                OpenAIApiKey = null,
                TtsApiKey = null
            };
            initial.Save(ws.ConfigPath);

            using var env = new EnvScope("env-admin-secret", "env-openai-secret", "env-tts-secret");

            var loaded = TTSConfig.Load(ws.ConfigPath);
            Assert.Equal("env-admin-secret", loaded.AdminApiKey);
            Assert.Equal("env-openai-secret", loaded.OpenAIApiKey);
            Assert.Equal("env-tts-secret", loaded.TtsApiKey);
            Assert.True(loaded.IsAdminApiKeyFromEnvironment);
            Assert.True(loaded.IsOpenAIApiKeyFromEnvironment);
            Assert.True(loaded.IsTtsApiKeyFromEnvironment);
            Assert.Null(loaded.PersistedAdminApiKey);
            Assert.Null(loaded.PersistedOpenAIApiKey);
            Assert.Null(loaded.PersistedTtsApiKey);

            // Saving must NOT write env-injected secrets back to disk
            loaded.Speed = 1.4f;
            loaded.Save(ws.ConfigPath);

            var diskContent = File.ReadAllText(ws.ConfigPath);
            Assert.DoesNotContain("env-admin-secret", diskContent);
            Assert.DoesNotContain("env-openai-secret", diskContent);
            Assert.DoesNotContain("env-tts-secret", diskContent);

            var reloaded = TTSConfig.Reload();
            Assert.Equal(1.4f, reloaded.Speed);
            Assert.Equal("env-admin-secret", reloaded.AdminApiKey);
            Assert.Equal("env-openai-secret", reloaded.OpenAIApiKey);
            Assert.Equal("env-tts-secret", reloaded.TtsApiKey);
        }

        [Fact]
        public void EnvOverrides_TakePrecedenceOverDiskKeys_AndPreserveDiskKeysOnSave()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                AdminApiKey = "disk-admin-key",
                OpenAIApiKey = "disk-openai-key"
            };
            initial.Save(ws.ConfigPath);

            using var env = new EnvScope("env-admin-key", "env-openai-key");

            var loaded = TTSConfig.Load(ws.ConfigPath);
            Assert.Equal("env-admin-key", loaded.AdminApiKey);
            Assert.Equal("env-openai-key", loaded.OpenAIApiKey);
            Assert.Equal("disk-admin-key", loaded.PersistedAdminApiKey);
            Assert.Equal("disk-openai-key", loaded.PersistedOpenAIApiKey);

            loaded.Save(ws.ConfigPath);
            var diskConfig = TTSConfig.DeserializeFile(ws.ConfigPath);
            Assert.Equal("disk-admin-key", diskConfig.AdminApiKey);
            Assert.Equal("disk-openai-key", diskConfig.OpenAIApiKey);
        }

        [Fact]
        public void EnvOverrides_ApplyOnLoadOrCreate_WithoutWritingEnvSecretsToNewFile()
        {
            using var ws = new TempWorkspace();
            using var env = new EnvScope("env-admin-new", "env-openai-new");

            var created = TTSConfig.LoadOrCreate(ws.ConfigPath);

            Assert.Equal("env-admin-new", created.AdminApiKey);
            Assert.Equal("env-openai-new", created.OpenAIApiKey);

            var diskContent = File.ReadAllText(ws.ConfigPath);
            Assert.DoesNotContain("env-admin-new", diskContent);
            Assert.DoesNotContain("env-openai-new", diskContent);
        }

        [Fact]
        public void OpenAIApiKeyGuard_EnforcesEnvOverriddenKey()
        {
            using var ws = new TempWorkspace();
            new TTSConfig { ResourcesDir = ws.ResourcesDir, OpenAIApiKey = null }.Save(ws.ConfigPath);
            using var env = new EnvScope(null, "env-openai-guard-key");

            var config = TTSConfig.Load(ws.ConfigPath);
            using var sdk = new AstraTtsSdk(config);
            var guard = new OpenAIApiKeyGuard(sdk, NullLogger<OpenAIApiKeyGuard>.Instance);

            var missingCtx = new DefaultHttpContext();
            var missingFailure = guard.Authorize(missingCtx);
            Assert.NotNull(missingFailure);
            Assert.Equal(StatusCodes.Status401Unauthorized, missingFailure!.Value.StatusCode);

            var validCtx = new DefaultHttpContext();
            validCtx.Request.Headers.Authorization = "Bearer env-openai-guard-key";
            Assert.Null(guard.Authorize(validCtx));
        }

        [Fact]
        public void GetConfig_OmitsPlaintextKeys_AndExposesConfiguredFlags()
        {
            var configWithKeys = new TTSConfig
            {
                AdminApiKey = "super-secret-admin",
                OpenAIApiKey = "super-secret-openai",
                TtsApiKey = "super-secret-tts"
            };
            using var sdk1 = new AstraTtsSdk(configWithKeys);
            var controller1 = new TtsController(sdk1, new StreamSessionManager());

            var ok1 = Assert.IsType<OkObjectResult>(controller1.GetConfig());
            var json1 = JsonSerializer.Serialize(ok1.Value, CamelCaseOptions);
            Assert.DoesNotContain("super-secret-admin", json1);
            Assert.DoesNotContain("super-secret-openai", json1);
            Assert.DoesNotContain("super-secret-tts", json1);

            using var doc1 = JsonDocument.Parse(json1);
            Assert.False(doc1.RootElement.TryGetProperty("adminApiKey", out _));
            Assert.False(doc1.RootElement.TryGetProperty("openAIApiKey", out _));
            Assert.False(doc1.RootElement.TryGetProperty("ttsApiKey", out _));
            Assert.True(doc1.RootElement.GetProperty("adminApiKeyConfigured").GetBoolean());
            Assert.True(doc1.RootElement.GetProperty("openAIApiKeyConfigured").GetBoolean());
            Assert.True(doc1.RootElement.GetProperty("ttsApiKeyConfigured").GetBoolean());

            var configWithoutKeys = new TTSConfig
            {
                AdminApiKey = null,
                OpenAIApiKey = null,
                TtsApiKey = null
            };
            using var sdk2 = new AstraTtsSdk(configWithoutKeys);
            var controller2 = new TtsController(sdk2, new StreamSessionManager());

            var ok2 = Assert.IsType<OkObjectResult>(controller2.GetConfig());
            var json2 = JsonSerializer.Serialize(ok2.Value, CamelCaseOptions);
            using var doc2 = JsonDocument.Parse(json2);
            Assert.False(doc2.RootElement.TryGetProperty("adminApiKey", out _));
            Assert.False(doc2.RootElement.TryGetProperty("openAIApiKey", out _));
            Assert.False(doc2.RootElement.TryGetProperty("ttsApiKey", out _));
            Assert.False(doc2.RootElement.GetProperty("adminApiKeyConfigured").GetBoolean());
            Assert.False(doc2.RootElement.GetProperty("openAIApiKeyConfigured").GetBoolean());
            Assert.False(doc2.RootElement.GetProperty("ttsApiKeyConfigured").GetBoolean());
        }

        [Fact]
        public async Task UpdateConfig_AllowsUnchangedRoundTripAndTuningUpdates_WithoutPersistingEnvSecrets()
        {
            using var ws = new TempWorkspace();
            var allowedRoot = Path.Combine(ws.Root, "allowed");
            Directory.CreateDirectory(allowedRoot);

            var initial = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                ConverterPython = "/opt/venv/bin/python3",
                ConverterUpstream = "/opt/gpt-sovits-upstream",
                AllowedBrowseRoots = new List<string> { allowedRoot },
                EnableAdminEndpoints = true,
                AdminApiKey = null,
                OpenAIApiKey = null,
                Speed = 1.0f,
                TopK = 15
            };
            initial.Save(ws.ConfigPath);

            using var env = new EnvScope("env-admin-roundtrip", "env-openai-roundtrip");
            var loaded = TTSConfig.Load(ws.ConfigPath);
            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            var controller = new TtsController(sdk, new StreamSessionManager());

            // Simulate WebUI round-trip: GET /api/tts/config -> modify tuning & G2P -> POST /api/tts/config
            var getOk = Assert.IsType<OkObjectResult>(controller.GetConfig());
            var redactedNode = Assert.IsType<JsonObject>(getOk.Value);
            redactedNode["speed"] = 1.35f;
            redactedNode["topK"] = 25;
            redactedNode["g2P"]!["priorityMode"] = 2;

            var payload = ToJsonElement(redactedNode);
            var result = await controller.UpdateConfig(payload);
            var ok = Assert.IsType<OkObjectResult>(result);
            Assert.NotNull(ok.Value);

            // Verify tuning updated and frozen fields + env overrides preserved
            Assert.Equal(1.35f, sdk.Config.Speed);
            Assert.Equal(25, sdk.Config.TopK);
            Assert.Equal(2, sdk.Config.G2P.PriorityMode);
            Assert.Equal(ws.ResourcesDir, sdk.Config.ResourcesDir);
            Assert.Equal("/opt/venv/bin/python3", sdk.Config.ConverterPython);
            Assert.Equal("/opt/gpt-sovits-upstream", sdk.Config.ConverterUpstream);
            Assert.Equal(new[] { allowedRoot }, sdk.Config.AllowedBrowseRoots);
            Assert.Equal("env-admin-roundtrip", sdk.Config.AdminApiKey);
            Assert.Equal("env-openai-roundtrip", sdk.Config.OpenAIApiKey);

            // Verify env secrets were never written to disk
            var diskContent = File.ReadAllText(ws.ConfigPath);
            Assert.DoesNotContain("env-admin-roundtrip", diskContent);
            Assert.DoesNotContain("env-openai-roundtrip", diskContent);
        }

        [Theory]
        [InlineData("converterPython", "/bin/sh")]
        [InlineData("converterUpstream", "/tmp/evil-upstream")]
        [InlineData("resourcesDir", "/etc")]
        [InlineData("adminApiKey", "attacker-key")]
        [InlineData("openAIApiKey", "attacker-openai-key")]
        [InlineData("ttsApiKey", "attacker-tts-key")]
        public async Task UpdateConfig_RejectsModifyingFrozenStringField_With403(string fieldName, string newValue)
        {
            using var ws = new TempWorkspace();
            new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                ConverterPython = "/opt/venv/bin/python3",
                ConverterUpstream = "/opt/gpt-sovits-upstream",
                AdminApiKey = "real-admin-key",
                OpenAIApiKey = "real-openai-key",
                TtsApiKey = "real-tts-key"
            }.Save(ws.ConfigPath);

            using var env = new EnvScope(null, null);
            var loaded = TTSConfig.Load(ws.ConfigPath);
            using var sdk = new AstraTtsSdk(loaded);
            var controller = new TtsController(sdk, new StreamSessionManager());

            var getOk = Assert.IsType<OkObjectResult>(controller.GetConfig());
            var node = Assert.IsType<JsonObject>(getOk.Value);
            node[fieldName] = newValue;

            var result = await controller.UpdateConfig(ToJsonElement(node));
            var objResult = Assert.IsType<ObjectResult>(result);
            Assert.Equal(StatusCodes.Status403Forbidden, objResult.StatusCode);
        }

        [Fact]
        public async Task UpdateConfig_RejectsClearingConfiguredSecrets_With403()
        {
            using var ws = new TempWorkspace();
            new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                AdminApiKey = "real-admin-key",
                OpenAIApiKey = "real-openai-key"
            }.Save(ws.ConfigPath);

            using var env = new EnvScope(null, null);
            var loaded = TTSConfig.Load(ws.ConfigPath);
            using var sdk = new AstraTtsSdk(loaded);
            var controller = new TtsController(sdk, new StreamSessionManager());

            var node1 = Assert.IsType<JsonObject>(Assert.IsType<OkObjectResult>(controller.GetConfig()).Value);
            node1["adminApiKey"] = null;
            var res1 = Assert.IsType<ObjectResult>(await controller.UpdateConfig(ToJsonElement(node1)));
            Assert.Equal(StatusCodes.Status403Forbidden, res1.StatusCode);

            var node2 = Assert.IsType<JsonObject>(Assert.IsType<OkObjectResult>(controller.GetConfig()).Value);
            node2["openAIApiKey"] = "";
            var res2 = Assert.IsType<ObjectResult>(await controller.UpdateConfig(ToJsonElement(node2)));
            Assert.Equal(StatusCodes.Status403Forbidden, res2.StatusCode);
        }

        [Fact]
        public async Task UpdateConfig_RejectsModifyingEnableAdminEndpointsAndAllowedBrowseRoots_With403()
        {
            using var ws = new TempWorkspace();
            new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                EnableAdminEndpoints = true,
                AllowedBrowseRoots = new List<string> { ws.ResourcesDir }
            }.Save(ws.ConfigPath);

            using var env = new EnvScope(null, null);
            var loaded = TTSConfig.Load(ws.ConfigPath);
            using var sdk = new AstraTtsSdk(loaded);
            var controller = new TtsController(sdk, new StreamSessionManager());

            var node1 = Assert.IsType<JsonObject>(Assert.IsType<OkObjectResult>(controller.GetConfig()).Value);
            node1["enableAdminEndpoints"] = false;
            var res1 = Assert.IsType<ObjectResult>(await controller.UpdateConfig(ToJsonElement(node1)));
            Assert.Equal(StatusCodes.Status403Forbidden, res1.StatusCode);

            var node2 = Assert.IsType<JsonObject>(Assert.IsType<OkObjectResult>(controller.GetConfig()).Value);
            node2["allowedBrowseRoots"] = new JsonArray("/");
            var res2 = Assert.IsType<ObjectResult>(await controller.UpdateConfig(ToJsonElement(node2)));
            Assert.Equal(StatusCodes.Status403Forbidden, res2.StatusCode);

            var node3 = Assert.IsType<JsonObject>(Assert.IsType<OkObjectResult>(controller.GetConfig()).Value);
            node3["allowedBrowseRoots"] = null;
            var res3 = Assert.IsType<ObjectResult>(await controller.UpdateConfig(ToJsonElement(node3)));
            Assert.Equal(StatusCodes.Status403Forbidden, res3.StatusCode);
        }

        [Fact]
        public async Task ResetConfig_RestoresTemplateDefaults_WhilePreservingSecurityFieldsAndEnvOverrides()
        {
            using var ws = new TempWorkspace();
            var allowedRoot = Path.Combine(ws.Root, "allowed");
            Directory.CreateDirectory(allowedRoot);

            // Write template with default tuning values and empty security fields
            var template = new TTSConfig
            {
                ResourcesDir = "./resources",
                Speed = 1.0f,
                TopK = 15,
                ConverterPython = null,
                ConverterUpstream = null,
                AllowedBrowseRoots = null,
                EnableAdminEndpoints = true,
                AdminApiKey = null,
                OpenAIApiKey = null
            };
            template.Save(ws.TemplatePath);

            // Write active config with customized tuning AND security fields
            var active = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                Speed = 1.8f,
                TopK = 42,
                ConverterPython = "/opt/venv/bin/python3",
                ConverterUpstream = "/opt/gpt-sovits-upstream",
                AllowedBrowseRoots = new List<string> { allowedRoot },
                EnableAdminEndpoints = true,
                AdminApiKey = null,
                OpenAIApiKey = "disk-openai-key"
            };
            active.Save(ws.ConfigPath);

            using var env = new EnvScope("env-admin-reset", null);
            var loaded = TTSConfig.Load(ws.ConfigPath);
            using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
            var controller = new TtsController(sdk, new StreamSessionManager());

            var result = await controller.ResetConfig();
            Assert.IsType<OkObjectResult>(result);

            // Tuning fields restored from template
            Assert.Equal(1.0f, sdk.Config.Speed);
            Assert.Equal(15, sdk.Config.TopK);

            // Security-critical fields and env overrides preserved
            Assert.Equal(ws.ResourcesDir, sdk.Config.ResourcesDir);
            Assert.Equal("/opt/venv/bin/python3", sdk.Config.ConverterPython);
            Assert.Equal("/opt/gpt-sovits-upstream", sdk.Config.ConverterUpstream);
            Assert.Equal(new[] { allowedRoot }, sdk.Config.AllowedBrowseRoots);
            Assert.True(sdk.Config.EnableAdminEndpoints);
            Assert.Equal("env-admin-reset", sdk.Config.AdminApiKey);
            Assert.Equal("disk-openai-key", sdk.Config.OpenAIApiKey);

            // Env secret must NOT be persisted to disk
            var diskContent = File.ReadAllText(ws.ConfigPath);
            Assert.DoesNotContain("env-admin-reset", diskContent);
            Assert.Contains("disk-openai-key", diskContent);
        }

        [Fact]
        public void CopyFile_EnforcesAllowedBrowseRoots_IncludingSymlinks()
        {
            using var ws = new TempWorkspace();
            var allowedDir = Path.Combine(ws.Root, "allowed");
            var outsideDir = Path.Combine(ws.Root, "outside");
            var targetDir = Path.Combine(ws.ResourcesDir, "avatars", "demo", "references");
            Directory.CreateDirectory(allowedDir);
            Directory.CreateDirectory(outsideDir);
            Directory.CreateDirectory(targetDir);

            var allowedFile = Path.Combine(allowedDir, "ok.wav");
            var outsideFile = Path.Combine(outsideDir, "secret.wav");
            File.WriteAllText(allowedFile, "allowed-audio");
            File.WriteAllText(outsideFile, "outside-secret");

            var config = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                AllowedBrowseRoots = new List<string> { allowedDir }
            };
            using var sdk = new AstraTtsSdk(config);
            var controller = new TtsController(sdk, new StreamSessionManager());

            // 1. Inside AllowedBrowseRoots -> succeeds
            var okResult = controller.CopyFile(allowedFile, targetDir);
            Assert.IsType<OkObjectResult>(okResult);
            Assert.True(File.Exists(Path.Combine(targetDir, "ok.wav")));

            // 2. Outside AllowedBrowseRoots -> 403
            var outsideResult = Assert.IsType<ObjectResult>(controller.CopyFile(outsideFile, targetDir));
            Assert.Equal(StatusCodes.Status403Forbidden, outsideResult.StatusCode);
            Assert.False(File.Exists(Path.Combine(targetDir, "secret.wav")));

            // 3. Symlink inside AllowedBrowseRoots pointing outside -> 403
            var escapeLink = Path.Combine(allowedDir, "escape.wav");
            try
            {
                File.CreateSymbolicLink(escapeLink, outsideFile);
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
            {
                return;
            }

            var symlinkResult = Assert.IsType<ObjectResult>(controller.CopyFile(escapeLink, targetDir));
            Assert.Equal(StatusCodes.Status403Forbidden, symlinkResult.StatusCode);
            Assert.False(File.Exists(Path.Combine(targetDir, "escape.wav")));
        }

        [Fact]
        public void CopyFile_RejectsWhenAllowedBrowseRootsContainsOnlyInvalidEntries()
        {
            using var ws = new TempWorkspace();
            var sourceFile = Path.Combine(ws.Root, "sample.wav");
            var targetDir = Path.Combine(ws.ResourcesDir, "avatars", "demo");
            File.WriteAllText(sourceFile, "audio");
            Directory.CreateDirectory(targetDir);

            var config = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                AllowedBrowseRoots = new List<string> { "bad\0root" }
            };
            using var sdk = new AstraTtsSdk(config);
            var controller = new TtsController(sdk, new StreamSessionManager());

            var result = Assert.IsType<ObjectResult>(controller.CopyFile(sourceFile, targetDir));
            Assert.Equal(StatusCodes.Status403Forbidden, result.StatusCode);
        }

        [Fact]
        public void Save_UsesAtomicWriteInWritableDirectory_WithNoBomOrTempFiles()
        {
            using var ws = new TempWorkspace();
            var initial = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                Speed = 1.0f,
                TopK = 15
            };

            // Target does not exist yet: must succeed via primary temp-file + File.Move path
            initial.Save(ws.ConfigPath);
            Assert.True(File.Exists(ws.ConfigPath));

            // Update existing file in writable directory
            initial.Speed = 1.45f;
            initial.TopK = 30;
            initial.Save(ws.ConfigPath);

            var bytes = File.ReadAllBytes(ws.ConfigPath);
            Assert.False(bytes.Length >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF);
            Assert.Empty(Directory.GetFiles(ws.Root, ".*.tmp"));

            var reloaded = TTSConfig.DeserializeFile(ws.ConfigPath);
            Assert.Equal(1.45f, reloaded.Speed);
            Assert.Equal(30, reloaded.TopK);
        }

        [Fact]
        public void Save_FallsBackToInPlaceOverwrite_WhenParentDirectoryIsReadOnlyAndTargetIsWritable()
        {
            if (OperatingSystem.IsWindows())
                return;

            using var ws = new TempWorkspace();
            var lockedDir = Path.Combine(ws.Root, "locked-dir");
            Directory.CreateDirectory(lockedDir);
            var configPath = Path.Combine(lockedDir, "config.yaml");

            // Write an initially larger config so truncation is exercised when overwritten with a shorter one
            var initial = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                Speed = 1.1f,
                AllowedBrowseRoots = new List<string>
                {
                    "/very/long/path/entry/one/for/truncation/verification",
                    "/very/long/path/entry/two/for/truncation/verification",
                    "/very/long/path/entry/three/for/truncation/verification"
                }
            };
            initial.Save(configPath);

            var readOnlyDirMode = UnixFileMode.UserRead | UnixFileMode.UserExecute
                                | UnixFileMode.GroupRead | UnixFileMode.GroupExecute
                                | UnixFileMode.OtherRead | UnixFileMode.OtherExecute;
            var writableDirMode = readOnlyDirMode | UnixFileMode.UserWrite;
            var writableFileMode = UnixFileMode.UserRead | UnixFileMode.UserWrite
                                 | UnixFileMode.GroupRead | UnixFileMode.OtherRead;

            try
            {
                File.SetUnixFileMode(configPath, writableFileMode);
                File.SetUnixFileMode(lockedDir, readOnlyDirMode);

                // If running as root (UID 0), POSIX chmod 0555 does not block temp-file creation.
                var probePath = Path.Combine(lockedDir, ".probe-" + Guid.NewGuid().ToString("N"));
                try
                {
                    using (new FileStream(probePath, FileMode.CreateNew, FileAccess.Write, FileShare.None)) { }
                    File.Delete(probePath);
                    return;
                }
                catch (UnauthorizedAccessException)
                {
                    // Expected for non-root users
                }

                var updated = new TTSConfig
                {
                    ResourcesDir = ws.ResourcesDir,
                    Speed = 1.75f,
                    TopK = 22
                };
                updated.Save(configPath);

                var bytes = File.ReadAllBytes(configPath);
                Assert.False(bytes.Length >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF);
                Assert.Empty(Directory.GetFiles(lockedDir, ".*.tmp"));

                var reloaded = TTSConfig.DeserializeFile(configPath);
                Assert.Equal(1.75f, reloaded.Speed);
                Assert.Equal(22, reloaded.TopK);
                Assert.Null(reloaded.AllowedBrowseRoots);
            }
            finally
            {
                File.SetUnixFileMode(lockedDir, writableDirMode);
                if (File.Exists(configPath))
                    File.SetUnixFileMode(configPath, writableFileMode);
            }
        }

        [Fact]
        public void Save_ThrowsUnauthorizedAccess_WhenTargetFileIsReadOnly()
        {
            using var ws = new TempWorkspace();
            var lockedDir = Path.Combine(ws.Root, "ro-target-dir");
            Directory.CreateDirectory(lockedDir);
            var configPath = Path.Combine(lockedDir, "config.yaml");

            var initial = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                Speed = 1.0f
            };
            initial.Save(configPath);
            var originalContent = File.ReadAllText(configPath);

            var updated = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                Speed = 1.9f
            };

            if (OperatingSystem.IsWindows())
            {
                try
                {
                    File.SetAttributes(configPath, File.GetAttributes(configPath) | FileAttributes.ReadOnly);
                    Assert.Throws<UnauthorizedAccessException>(() => updated.Save(configPath));
                    Assert.Equal(originalContent, File.ReadAllText(configPath));
                }
                finally
                {
                    if (File.Exists(configPath))
                        File.SetAttributes(configPath, File.GetAttributes(configPath) & ~FileAttributes.ReadOnly);
                }
                return;
            }

            var readOnlyDirMode = UnixFileMode.UserRead | UnixFileMode.UserExecute
                                | UnixFileMode.GroupRead | UnixFileMode.GroupExecute
                                | UnixFileMode.OtherRead | UnixFileMode.OtherExecute;
            var writableDirMode = readOnlyDirMode | UnixFileMode.UserWrite;
            var readOnlyFileMode = UnixFileMode.UserRead | UnixFileMode.GroupRead | UnixFileMode.OtherRead;
            var writableFileMode = readOnlyFileMode | UnixFileMode.UserWrite;

            try
            {
                File.SetUnixFileMode(configPath, readOnlyFileMode);
                File.SetUnixFileMode(lockedDir, readOnlyDirMode);

                var probePath = Path.Combine(lockedDir, ".probe-" + Guid.NewGuid().ToString("N"));
                try
                {
                    using (new FileStream(probePath, FileMode.CreateNew, FileAccess.Write, FileShare.None)) { }
                    File.Delete(probePath);
                    return;
                }
                catch (UnauthorizedAccessException)
                {
                    // Expected for non-root users
                }

                Assert.Throws<UnauthorizedAccessException>(() => updated.Save(configPath));
                Assert.Equal(originalContent, File.ReadAllText(configPath));
                Assert.Empty(Directory.GetFiles(lockedDir, ".*.tmp"));

                // Also verify read-only directory with non-existent target throws rather than silently succeeding
                var missingPath = Path.Combine(lockedDir, "missing.yaml");
                Assert.Throws<UnauthorizedAccessException>(() => updated.Save(missingPath));
                Assert.False(File.Exists(missingPath));
            }
            finally
            {
                File.SetUnixFileMode(lockedDir, writableDirMode);
                if (File.Exists(configPath))
                    File.SetUnixFileMode(configPath, writableFileMode);
            }
        }
    }
}

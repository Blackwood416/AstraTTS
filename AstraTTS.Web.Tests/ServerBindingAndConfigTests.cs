using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    [CollectionDefinition(nameof(ConfigStateCollection), DisableParallelization = true)]
    public class ConfigStateCollection { }

    [Collection(nameof(ConfigStateCollection))]
    public class ServerBindingAndConfigTests
    {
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

        [Fact]
        public void ResolveFallbackUrl_UsesAstraTtsPort_WhenUrlsAndAspNetCoreUrlsUnset()
        {
            var url = ServerBindingResolver.ResolveFallbackUrl(
                args: ["--config", "/tmp/user/config.yaml"],
                aspNetCoreUrls: null,
                astraTtsPort: "5055");

            Assert.Equal("http://127.0.0.1:5055", url);
        }

        [Theory]
        [InlineData("--urls", "http://127.0.0.1:6000")]
        [InlineData("--URLS", "http://0.0.0.0:6001")]
        public void ResolveFallbackUrl_CliUrlsSplitArg_OverridesAstraTtsPort(string flag, string value)
        {
            var url = ServerBindingResolver.ResolveFallbackUrl(
                args: [flag, value],
                aspNetCoreUrls: null,
                astraTtsPort: "5055");

            Assert.Null(url);
        }

        [Theory]
        [InlineData("--urls=http://127.0.0.1:6000")]
        [InlineData("--URLS=http://+:5000")]
        public void ResolveFallbackUrl_CliUrlsEqualsArg_OverridesAstraTtsPort(string arg)
        {
            var url = ServerBindingResolver.ResolveFallbackUrl(
                args: [arg],
                aspNetCoreUrls: null,
                astraTtsPort: "5055");

            Assert.Null(url);
        }

        [Fact]
        public void ResolveFallbackUrl_AspNetCoreUrls_OverridesAstraTtsPort()
        {
            var url = ServerBindingResolver.ResolveFallbackUrl(
                args: [],
                aspNetCoreUrls: "http://+:5000",
                astraTtsPort: "5055");

            Assert.Null(url);
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   ")]
        [InlineData("not-a-port")]
        [InlineData("0")]
        [InlineData("-5050")]
        [InlineData("65536")]
        public void ResolveFallbackUrl_InvalidOrEmptyAstraTtsPort_ReturnsNull(string? port)
        {
            var url = ServerBindingResolver.ResolveFallbackUrl(
                args: [],
                aspNetCoreUrls: null,
                astraTtsPort: port);

            Assert.Null(url);
        }

        [Fact]
        public void ResolveConfigTemplatePath_PrefersLoadedConfigDir_ThenFallsBackToBaseDir()
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-template-test-" + Guid.NewGuid().ToString("N"));
            var userDir = Path.Combine(root, "user");
            var baseDir = Path.Combine(root, "bundle");
            Directory.CreateDirectory(userDir);
            Directory.CreateDirectory(baseDir);

            try
            {
                var loadedConfig = Path.Combine(userDir, "config.yaml");
                File.WriteAllText(loadedConfig, "ResourcesDir: resources\n");

                // Neither exists -> null
                Assert.Null(TtsController.ResolveConfigTemplatePath(loadedConfig, baseDir));

                // Only baseDir template exists -> falls back to baseDir
                var baseTemplate = Path.Combine(baseDir, "config.template.yaml");
                File.WriteAllText(baseTemplate, "ResourcesDir: resources\n");
                Assert.Equal(baseTemplate, TtsController.ResolveConfigTemplatePath(loadedConfig, baseDir));

                // Both exist -> prefers userDir (next to LoadedPath)
                var userTemplate = Path.Combine(userDir, "config.template.yaml");
                File.WriteAllText(userTemplate, "ResourcesDir: resources\n");
                Assert.Equal(userTemplate, TtsController.ResolveConfigTemplatePath(loadedConfig, baseDir));
            }
            finally
            {
                try { Directory.Delete(root, recursive: true); } catch { }
            }
        }

        [Fact]
        public async Task ResetConfig_FallsBackToBaseDirectoryTemplate_AndKeepsUserConfigWritable()
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-reset-test-" + Guid.NewGuid().ToString("N"));
            var userConfigPath = Path.Combine(root, "user-data", "config.yaml");
            var baseTemplatePath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "config.template.yaml");
            bool hadExistingBaseTemplate = File.Exists(baseTemplatePath);
            byte[]? originalBaseTemplateBytes = hadExistingBaseTemplate ? File.ReadAllBytes(baseTemplatePath) : null;

            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(userConfigPath)!);
                File.WriteAllText(userConfigPath, "ResourcesDir: resources\nDefaultAvatarId: custom\n");
                File.WriteAllText(baseTemplatePath, "ResourcesDir: resources\nDefaultAvatarId: default_from_template\n");

                // Simulate a read-only template inside a read-only .app bundle
                if (!OperatingSystem.IsWindows())
                {
                    File.SetUnixFileMode(baseTemplatePath, UnixFileMode.UserRead | UnixFileMode.GroupRead | UnixFileMode.OtherRead);
                }

                var loaded = TTSConfig.Load(userConfigPath);
                Assert.Equal("custom", loaded.DefaultAvatarId);

                using var sdk = new AstraTtsSdk(loaded, _ => new FakeEngine());
                var controller = new TtsController(sdk, new StreamSessionManager());

                var resetResult = await controller.ResetConfig();
                Assert.IsType<OkObjectResult>(resetResult);
                Assert.Equal("default_from_template", sdk.Config.DefaultAvatarId);

                // Subsequent config update must still succeed (user config must remain writable)
                var updated = TTSConfig.Load(userConfigPath);
                updated.DefaultAvatarId = "after_reset";
                var updateResult = await controller.UpdateConfig(JsonSerializer.SerializeToElement(updated));
                Assert.IsType<OkObjectResult>(updateResult);
                Assert.Equal("after_reset", TTSConfig.Load(userConfigPath).DefaultAvatarId);
            }
            finally
            {
                try
                {
                    if (!OperatingSystem.IsWindows() && File.Exists(baseTemplatePath))
                    {
                        File.SetUnixFileMode(
                            baseTemplatePath,
                            UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.GroupRead | UnixFileMode.OtherRead);
                    }

                    if (hadExistingBaseTemplate && originalBaseTemplateBytes != null)
                        File.WriteAllBytes(baseTemplatePath, originalBaseTemplateBytes);
                    else if (!hadExistingBaseTemplate && File.Exists(baseTemplatePath))
                        File.Delete(baseTemplatePath);
                }
                catch { }

                try { Directory.Delete(root, recursive: true); } catch { }
            }
        }

        [Fact]
        public void TTSConfig_Load_HonorsAstraTtsConfigEnv_AndAnchorsRelativeResourcesDirToBaseDirectory()
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-env-config-" + Guid.NewGuid().ToString("N"));
            var envConfigPath = Path.Combine(root, "nested", "config.yaml");
            var previousEnv = Environment.GetEnvironmentVariable(TTSConfig.ConfigPathEnvVar);

            try
            {
                Environment.SetEnvironmentVariable(TTSConfig.ConfigPathEnvVar, envConfigPath);

                var config = TTSConfig.Load();

                Assert.True(File.Exists(envConfigPath));
                Assert.Equal(Path.GetFullPath(envConfigPath), TTSConfig.LoadedPath);
                Assert.Equal(
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "resources"),
                    config.ResourcesDir);
            }
            finally
            {
                Environment.SetEnvironmentVariable(TTSConfig.ConfigPathEnvVar, previousEnv);
                try { Directory.Delete(root, recursive: true); } catch { }
            }
        }
    }
}

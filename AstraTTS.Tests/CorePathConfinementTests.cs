using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Core 路径约束与资源 ID 校验安全回归测试：
    /// 覆盖 ResourcePathSecurity、TTSConfig（CustomDictFullPath / GetModelsV1Dir / GetModelsV2Dir / ModelsV1Dir / ModelsV2Dir）、
    /// TtsModelPoolRouter、ReferenceAudio.GetFullAudioPath 以及 V1/V2 缺失参考音频错误脱敏。
    /// </summary>
    public class CorePathConfinementTests
    {
        private sealed class TempWorkspace : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string OutsideDir { get; }

            public TempWorkspace()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-core-confine-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                OutsideDir = Path.Combine(Root, "outside");
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "shared"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v1", "default"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v2", "default"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "avatars", "default", "references"));
                Directory.CreateDirectory(OutsideDir);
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

        private sealed class FakeEngine : ITtsEngine
        {
            public int SamplingRate => 32000;
            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = SamplingRate });
            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] System.Threading.CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield break;
            }
            public void Dispose() { }
        }

        [Theory]
        [InlineData("default")]
        [InlineData("alice_v2-1.0")]
        [InlineData("A")]
        public void ResourcePathSecurity_IsValidResourceId_AcceptsValidIds(string id)
        {
            Assert.True(ResourcePathSecurity.IsValidResourceId(id));
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData(".")]
        [InlineData("..")]
        [InlineData("../outside")]
        [InlineData("a/b")]
        [InlineData("a\\b")]
        [InlineData("a..b")]
        [InlineData("C:evil")]
        [InlineData("bad\0id")]
        [InlineData("with space")]
        public void ResourcePathSecurity_IsValidResourceId_RejectsInvalidIds(string? id)
        {
            Assert.False(ResourcePathSecurity.IsValidResourceId(id));
        }

        [Fact]
        public void CustomDictFullPath_AllowsEmptyAndValidRelativePaths()
        {
            using var ws = new TempWorkspace();
            var config = new TTSConfig { ResourcesDir = ws.ResourcesDir };

            config.G2P.CustomDictPath = null;
            Assert.Null(config.CustomDictFullPath);

            config.G2P.CustomDictPath = "";
            Assert.Null(config.CustomDictFullPath);

            config.G2P.CustomDictPath = "   ";
            Assert.Null(config.CustomDictFullPath);

            config.G2P.CustomDictPath = "custom_dict.txt";
            Assert.Equal(Path.GetFullPath(Path.Combine(config.SharedDir, "custom_dict.txt")), config.CustomDictFullPath);

            config.G2P.CustomDictPath = Path.Combine("dicts", "custom.txt");
            Assert.Equal(Path.GetFullPath(Path.Combine(config.SharedDir, "dicts", "custom.txt")), config.CustomDictFullPath);
        }

        [Theory]
        [InlineData("/etc/passwd")]
        [InlineData("\\Windows\\System32\\drivers\\etc\\hosts")]
        [InlineData("C:\\secret.txt")]
        [InlineData("C:secret.txt")]
        [InlineData("../outside/secret.txt")]
        [InlineData("..\\outside\\secret.txt")]
        [InlineData("sub/../../outside/secret.txt")]
        [InlineData("bad\0dict.txt")]
        public void CustomDictFullPath_RejectsRootedDriveTraversalAndNullPaths(string maliciousPath)
        {
            using var ws = new TempWorkspace();
            var config = new TTSConfig { ResourcesDir = ws.ResourcesDir };
            config.G2P.CustomDictPath = maliciousPath;

            var ex = Assert.Throws<TtsValidationException>(() => _ = config.CustomDictFullPath);
            Assert.DoesNotContain(ws.Root, ex.Message, StringComparison.OrdinalIgnoreCase);
        }

        [SkippableFact]
        public void CustomDictFullPath_RejectsSymlinkEscapingSharedDir()
        {
            using var ws = new TempWorkspace();
            var outsideFile = Path.Combine(ws.OutsideDir, "secret.txt");
            File.WriteAllText(outsideFile, "secret");

            var config = new TTSConfig { ResourcesDir = ws.ResourcesDir };
            var linkPath = Path.Combine(config.SharedDir, "evil_dict.txt");
            try
            {
                File.CreateSymbolicLink(linkPath, outsideFile);
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
            {
                Skip.If(true, $"Environment cannot create symlinks: {ex.Message}");
            }

            config.G2P.CustomDictPath = "evil_dict.txt";
            Assert.Throws<TtsValidationException>(() => _ = config.CustomDictFullPath);
        }

        [Theory]
        [InlineData("../outside")]
        [InlineData("..\\outside")]
        [InlineData("/etc")]
        [InlineData("C:\\models")]
        [InlineData("a/b")]
        [InlineData("..")]
        [InlineData(".")]
        [InlineData("")]
        public void ModelDirs_RejectInvalidIdsAndTraversal(string invalidId)
        {
            using var ws = new TempWorkspace();
            var config = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                DefaultAvatarId = invalidId
            };

            Assert.Throws<TtsValidationException>(() => config.GetModelsV1Dir(invalidId));
            Assert.Throws<TtsValidationException>(() => config.GetModelsV2Dir(invalidId));
            Assert.Throws<TtsValidationException>(() => _ = config.ModelsV1Dir);
            Assert.Throws<TtsValidationException>(() => _ = config.ModelsV2Dir);

            var runtimeConfig = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                DefaultAvatarId = "default",
                RuntimeModelId = invalidId
            };
            if (!string.IsNullOrWhiteSpace(invalidId))
            {
                Assert.Throws<TtsValidationException>(() => _ = runtimeConfig.ModelsV1Dir);
                Assert.Throws<TtsValidationException>(() => _ = runtimeConfig.ModelsV2Dir);
            }
        }

        [SkippableFact]
        public void ModelDirs_RejectSymlinkEscapingModelsBaseDir()
        {
            using var ws = new TempWorkspace();
            var config = new TTSConfig { ResourcesDir = ws.ResourcesDir };
            var v2Link = Path.Combine(config.ModelsV2BaseDir, "escape_v2");
            var v1Link = Path.Combine(config.ModelsV1BaseDir, "escape_v1");
            try
            {
                Directory.CreateSymbolicLink(v2Link, ws.OutsideDir);
                Directory.CreateSymbolicLink(v1Link, ws.OutsideDir);
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
            {
                Skip.If(true, $"Environment cannot create symlinks: {ex.Message}");
            }

            Assert.Throws<TtsValidationException>(() => config.GetModelsV2Dir("escape_v2"));
            Assert.Throws<TtsValidationException>(() => config.GetModelsV1Dir("escape_v1"));

            config.DefaultAvatarId = "escape_v2";
            Assert.Throws<TtsValidationException>(() => _ = config.ModelsV2Dir);
        }

        [Theory]
        [InlineData("../outside")]
        [InlineData("/etc")]
        [InlineData("C:\\outside")]
        [InlineData("nested/model")]
        public async Task TtsModelPoolRouter_RejectsEscapedModelIdAndDefaultAvatarId(string maliciousModelId)
        {
            using var ws = new TempWorkspace();
            var config = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "attacker", ModelId = maliciousModelId }
                }
            };

            using var router = new TtsModelPoolRouter(config, _ => new FakeEngine());
            Assert.Throws<TtsValidationException>(() => router.ResolveRoute("attacker"));
            await Assert.ThrowsAsync<TtsValidationException>(() => router.LeaseAsync("attacker"));
            Assert.Throws<TtsValidationException>(() => TtsModelPoolRouter.CreatePoolConfig(config, maliciousModelId, true));

            var badDefaultConfig = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                DefaultAvatarId = maliciousModelId,
                UseEngineV2 = true
            };
            using var badDefaultRouter = new TtsModelPoolRouter(badDefaultConfig, _ => new FakeEngine());
            Assert.Throws<TtsValidationException>(() => badDefaultRouter.ResolveRoute(null));
        }

        [SkippableFact]
        public async Task TtsModelPoolRouter_RejectsSymlinkedModelDirectory()
        {
            using var ws = new TempWorkspace();
            var linkDir = Path.Combine(ws.ResourcesDir, "models_v2", "symlink_model");
            try
            {
                Directory.CreateSymbolicLink(linkDir, ws.OutsideDir);
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
            {
                Skip.If(true, $"Environment cannot create symlinks: {ex.Message}");
            }

            var config = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "alice", ModelId = "symlink_model" }
                }
            };

            using var router = new TtsModelPoolRouter(config, _ => new FakeEngine());
            Assert.Throws<TtsValidationException>(() => router.ResolveRoute("alice"));
            await Assert.ThrowsAsync<TtsValidationException>(() => router.LeaseAsync("alice"));
            Assert.Throws<TtsValidationException>(() => TtsModelPoolRouter.CreatePoolConfig(config, "symlink_model", true));
        }

        [Fact]
        public void ReferenceAudio_GetFullAudioPath_ResolvesValidRelativePathAndIgnoresCwdFallback()
        {
            using var ws = new TempWorkspace();
            var avatarsDir = Path.Combine(ws.ResourcesDir, "avatars");
            var expectedRef = Path.Combine(avatarsDir, "default", "references", "normal.wav");
            File.WriteAllBytes(expectedRef, new byte[] { 1, 2, 3 });

            // Create a file in the current working directory with the same relative name to verify CWD fallback is removed.
            var cwdFileName = $"astratts_cwd_probe_{Guid.NewGuid():N}.wav";
            var cwdFilePath = Path.Combine(Directory.GetCurrentDirectory(), cwdFileName);
            File.WriteAllBytes(cwdFilePath, new byte[] { 9, 9, 9 });
            try
            {
                var validRef = new ReferenceAudio { Id = "default", AudioPath = "normal.wav" };
                Assert.Equal(Path.GetFullPath(expectedRef), validRef.GetFullAudioPath(avatarsDir, "default"));

                var cwdProbeRef = new ReferenceAudio { Id = "probe", AudioPath = cwdFileName };
                var resolvedProbe = cwdProbeRef.GetFullAudioPath(avatarsDir, "default");
                Assert.Equal(Path.GetFullPath(Path.Combine(avatarsDir, "default", "references", cwdFileName)), resolvedProbe);
                Assert.NotEqual(Path.GetFullPath(cwdFilePath), resolvedProbe);

                var emptyRef = new ReferenceAudio { Id = "empty", AudioPath = "" };
                Assert.Equal("", emptyRef.GetFullAudioPath(avatarsDir, "default"));
            }
            finally
            {
                if (File.Exists(cwdFilePath)) File.Delete(cwdFilePath);
            }
        }

        [Theory]
        [InlineData("/etc/passwd")]
        [InlineData("\\secret.wav")]
        [InlineData("C:\\secret.wav")]
        [InlineData("C:secret.wav")]
        [InlineData("../outside.wav")]
        [InlineData("..\\outside.wav")]
        [InlineData("sub/../../outside.wav")]
        [InlineData("bad\0.wav")]
        public void ReferenceAudio_GetFullAudioPath_RejectsRootedTraversalAndNullAudioPath(string maliciousAudioPath)
        {
            using var ws = new TempWorkspace();
            var avatarsDir = Path.Combine(ws.ResourcesDir, "avatars");
            var reference = new ReferenceAudio { Id = "ref1", AudioPath = maliciousAudioPath };

            var ex = Assert.Throws<TtsValidationException>(() => reference.GetFullAudioPath(avatarsDir, "default"));
            Assert.DoesNotContain(ws.Root, ex.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Theory]
        [InlineData("../outside")]
        [InlineData("a/b")]
        [InlineData("..")]
        public void ReferenceAudio_GetFullAudioPath_RejectsInvalidAvatarId(string invalidAvatarId)
        {
            using var ws = new TempWorkspace();
            var avatarsDir = Path.Combine(ws.ResourcesDir, "avatars");
            var reference = new ReferenceAudio { Id = "ref1", AudioPath = "normal.wav" };

            Assert.Throws<TtsValidationException>(() => reference.GetFullAudioPath(avatarsDir, invalidAvatarId));
        }

        [SkippableFact]
        public void ReferenceAudio_GetFullAudioPath_RejectsSymlinkOnFileAndReferencesDir()
        {
            using var ws = new TempWorkspace();
            var outsideFile = Path.Combine(ws.OutsideDir, "secret.wav");
            File.WriteAllBytes(outsideFile, new byte[] { 1, 2, 3 });

            var avatarsDir = Path.Combine(ws.ResourcesDir, "avatars");
            var fileLink = Path.Combine(avatarsDir, "default", "references", "escape.wav");
            var symlinkAvatarDir = Path.Combine(avatarsDir, "symavatar");
            Directory.CreateDirectory(symlinkAvatarDir);
            var refsDirLink = Path.Combine(symlinkAvatarDir, "references");
            try
            {
                File.CreateSymbolicLink(fileLink, outsideFile);
                Directory.CreateSymbolicLink(refsDirLink, ws.OutsideDir);
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
            {
                Skip.If(true, $"Environment cannot create symlinks: {ex.Message}");
            }

            var refFileLink = new ReferenceAudio { Id = "filelink", AudioPath = "escape.wav" };
            Assert.Throws<TtsValidationException>(() => refFileLink.GetFullAudioPath(avatarsDir, "default"));

            var refDirLink = new ReferenceAudio { Id = "dirlink", AudioPath = "secret.wav" };
            Assert.Throws<TtsValidationException>(() => refDirLink.GetFullAudioPath(avatarsDir, "symavatar"));
        }

        [Fact]
        public void TtsEngineV1_PrepareReference_MissingAudioFile_OmitsHostPath()
        {
            using var ws = new TempWorkspace();
            var config = new TTSConfig
            {
                ResourcesDir = ws.ResourcesDir,
                DefaultAvatarId = "default",
                Avatars = new List<Avatar>
                {
                    new Avatar
                    {
                        Id = "alice",
                        DefaultReferenceId = "ref_missing",
                        References = new List<ReferenceAudio>
                        {
                            new ReferenceAudio
                            {
                                Id = "ref_missing",
                                AudioPath = "nonexistent.wav",
                                Text = "你好",
                                Language = "zh"
                            }
                        }
                    }
                }
            };

            using var engine = new TtsEngineV1();
            var configField = typeof(TtsEngineV1).GetField("_config", BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException("Cannot find _config field on TtsEngineV1.");
            configField.SetValue(engine, config);

            var prepareMethod = typeof(TtsEngineV1).GetMethod(
                    "PrepareReference",
                    BindingFlags.Instance | BindingFlags.NonPublic,
                    binder: null,
                    types: new[] { typeof(string), typeof(string) },
                    modifiers: null)
                ?? throw new InvalidOperationException("Cannot find PrepareReference(string?, string?) method on TtsEngineV1.");

            var tie = Assert.Throws<TargetInvocationException>(() => prepareMethod.Invoke(engine, new object?[] { "alice", "ref_missing" }));
            var fnf = Assert.IsType<FileNotFoundException>(tie.InnerException);
            Assert.Contains("alice", fnf.Message);
            Assert.Contains("ref_missing", fnf.Message);
            Assert.DoesNotContain(ws.Root, fnf.Message, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("nonexistent.wav", fnf.Message, StringComparison.OrdinalIgnoreCase);
        }
    }
}

using AstraTTS.Core.Config;
using AstraTTS.Web.Services;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class ModelCatalogServiceTests
    {
        private const string V2ConfigJson = """{"model":{"version":"v2ProPlus"},"data":{"sampling_rate":32000}}""";
        private const string V5ConfigJson = """{"model":{"version":"v5turbo"},"data":{"sampling_rate":32000},"v5":{}}""";

        private sealed class TempResources : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public TTSConfig Config { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-model-catalog-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                Directory.CreateDirectory(ResourcesDir);
                Config = new TTSConfig { ResourcesDir = ResourcesDir };
            }

            public string WriteV2Model(string id, string configJson = V2ConfigJson)
            {
                var dir = Path.Combine(ResourcesDir, "models_v2", id);
                Directory.CreateDirectory(dir);
                File.WriteAllText(Path.Combine(dir, "config.json"), configJson);
                return dir;
            }

            public string WriteV1Model(string id, bool complete = true)
            {
                var dir = Path.Combine(ResourcesDir, "models_v1", id);
                Directory.CreateDirectory(dir);
                if (!complete) return dir;
                foreach (var name in new[]
                         {
                             "t2s_encoder.onnx",
                             "t2s_first_stage_decoder.onnx",
                             "t2s_stage_decoder.onnx",
                             "vits.onnx"
                         })
                {
                    File.WriteAllText(Path.Combine(dir, name), string.Empty);
                }
                return dir;
            }

            public void Dispose()
            {
                try
                {
                    Directory.Delete(Root, recursive: true);
                }
                catch
                {
                    // 临时目录清理失败不影响测试结果
                }
            }
        }

        private sealed class ManualTimeProvider : TimeProvider
        {
            private DateTimeOffset _now;

            public ManualTimeProvider(DateTimeOffset start) => _now = start;

            public override DateTimeOffset GetUtcNow() => _now;

            public void Advance(TimeSpan delta) => _now += delta;
        }

        private static ModelVerificationResult ValidV2Result() => new()
        {
            Valid = true,
            Format = "v2",
            Files = new Dictionary<string, ModelFileSummary>
            {
                ["config.json"] = new("config.json", "config", true, false, false, 128, 0, 0)
            }
        };

        [Fact]
        public async Task GetCatalogAsync_EnumeratesV2AndV1_DetectsFormat_AndSanitizesVerifierMessages()
        {
            using var temp = new TempResources();
            var alphaDir = temp.WriteV2Model("alpha", V2ConfigJson);
            var betaDir = temp.WriteV2Model("beta", V5ConfigJson);
            temp.WriteV1Model("legacy");

            var calls = new List<string>();
            var service = new ModelCatalogService(
                temp.Config,
                NullLogger.Instance,
                verifier: (dir, _) =>
                {
                    calls.Add(dir);
                    if (dir == alphaDir)
                        return Task.FromResult(ValidV2Result());

                    return Task.FromResult(new ModelVerificationResult
                    {
                        Valid = false,
                        Format = "v5",
                        Errors = new[]
                        {
                            Path.Combine(betaDir, "cfm_step.safetensors") + ": missing required file",
                            Path.Combine(temp.ResourcesDir, "shared", "v1_extra", "bert", "bert.safetensors")
                                + ": shared BERT missing"
                        },
                        Warnings = new[] { Path.Combine(betaDir, "config.json") + ": model.version warning" },
                        Files = new Dictionary<string, ModelFileSummary>
                        {
                            ["config.json"] = new("config.json", "config", true, false, false, 20, 0, 1),
                            ["cfm_step.safetensors"] = new("cfm_step.safetensors", "safetensors", false, false, false, null, 1, 0)
                        }
                    });
                },
                cache: new ModelCatalogCache());

            var catalog = await service.GetCatalogAsync(false, CancellationToken.None);

            Assert.Equal(3, catalog.Count);
            Assert.Equal(new[] { "alpha", "beta", "legacy" }, catalog.Models.Select(m => m.Id).ToArray());
            Assert.Equal(2, calls.Count);
            Assert.DoesNotContain(calls, c => c.Contains("legacy", StringComparison.Ordinal));

            var alpha = catalog.Models[0];
            Assert.Equal("v2", alpha.Format);
            Assert.Equal("models_v2", alpha.Source);
            Assert.True(alpha.Valid);
            Assert.True(alpha.ValidationAvailable);
            Assert.Null(alpha.ValidationError);
            Assert.Equal(0, alpha.ErrorCount);
            Assert.Equal(0, alpha.WarningCount);
            Assert.Single(alpha.Files);
            Assert.Equal("config", alpha.Files["config.json"].Kind);
            Assert.True(alpha.ValidatedAt > DateTimeOffset.MinValue);

            var beta = catalog.Models[1];
            Assert.Equal("v5", beta.Format);
            Assert.False(beta.Valid);
            Assert.True(beta.ValidationAvailable);
            Assert.Equal(2, beta.ErrorCount);
            Assert.Equal(1, beta.WarningCount);
            Assert.Equal("models_v2/beta/cfm_step.safetensors: missing required file", beta.Errors[0]);
            Assert.Equal("resources/shared/v1_extra/bert/bert.safetensors: shared BERT missing", beta.Errors[1]);
            Assert.Equal("models_v2/beta/config.json: model.version warning", beta.Warnings[0]);
            Assert.DoesNotContain(
                temp.Root,
                string.Join("|", beta.Errors.Concat(beta.Warnings)),
                StringComparison.OrdinalIgnoreCase);
            Assert.Equal(2, beta.Files.Count);
            Assert.False(beta.Files["cfm_step.safetensors"].Exists);
            Assert.Equal(1, beta.Files["cfm_step.safetensors"].ErrorCount);

            var legacy = catalog.Models[2];
            Assert.Equal("v1", legacy.Format);
            Assert.Equal("models_v1", legacy.Source);
            Assert.True(legacy.Valid);
            Assert.True(legacy.ValidationAvailable);
            Assert.Equal(5, legacy.Files.Count);
            Assert.False(legacy.Files["prompt_encoder.onnx"].Exists);
            Assert.True(legacy.Files["prompt_encoder.onnx"].Optional);

            Assert.False(catalog.VerifierAvailable);
            Assert.NotNull(catalog.VerifierError);
        }

        [Fact]
        public async Task GetModelAsync_CachesWithinTtl_AndRefreshBypassesCache()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("m1");
            var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
            var calls = 0;
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) =>
                {
                    Interlocked.Increment(ref calls);
                    return Task.FromResult(ValidV2Result());
                },
                cacheTtl: TimeSpan.FromSeconds(30),
                cache: new ModelCatalogCache(),
                timeProvider: time);

            var first = await service.GetModelAsync("m1", false, CancellationToken.None);
            var second = await service.GetModelAsync("m1", false, CancellationToken.None);
            Assert.NotNull(first);
            Assert.NotNull(second);
            Assert.Equal(1, calls);
            Assert.Equal(first!.ValidatedAt, second!.ValidatedAt);

            time.Advance(TimeSpan.FromSeconds(31));
            var afterExpiry = await service.GetModelAsync("m1", false, CancellationToken.None);
            Assert.Equal(2, calls);
            Assert.Equal(time.GetUtcNow(), afterExpiry!.ValidatedAt);

            var refreshed = await service.GetModelAsync("m1", true, CancellationToken.None);
            Assert.Equal(3, calls);
            Assert.Equal(time.GetUtcNow(), refreshed!.ValidatedAt);
        }

        [Fact]
        public async Task Invalidate_RemovesSingleModelOrAllCachedEntries()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("a");
            temp.WriteV2Model("b");
            var calls = 0;
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) =>
                {
                    Interlocked.Increment(ref calls);
                    return Task.FromResult(ValidV2Result());
                },
                cache: new ModelCatalogCache());

            await service.GetModelAsync("a", false, CancellationToken.None);
            await service.GetModelAsync("b", false, CancellationToken.None);
            Assert.Equal(2, calls);

            service.Invalidate("a");
            await service.GetModelAsync("a", false, CancellationToken.None);
            await service.GetModelAsync("b", false, CancellationToken.None);
            Assert.Equal(3, calls);

            service.Invalidate(null);
            await service.GetModelAsync("a", false, CancellationToken.None);
            await service.GetModelAsync("b", false, CancellationToken.None);
            Assert.Equal(5, calls);
        }

        [Fact]
        public async Task GetCatalogAsync_WithMissingDirectories_ReturnsEmptyCatalog()
        {
            using var temp = new TempResources();
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) => throw new InvalidOperationException("verifier should not run"),
                cache: new ModelCatalogCache());

            var catalog = await service.GetCatalogAsync(false, CancellationToken.None);

            Assert.Equal(0, catalog.Count);
            Assert.Empty(catalog.Models);
            Assert.Null(await service.GetModelAsync("anything", false, CancellationToken.None));
        }

        [Fact]
        public async Task GetModelAsync_VerifierUnavailable_ReturnsGracefulEntry()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("m1");
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) => Task.FromResult(ModelVerificationResult.Unavailable("Python interpreter not available.")),
                cache: new ModelCatalogCache());

            var entry = await service.GetModelAsync("m1", false, CancellationToken.None);

            Assert.NotNull(entry);
            Assert.False(entry!.Valid);
            Assert.False(entry.ValidationAvailable);
            Assert.Contains("Python interpreter not available", entry.ValidationError);
            Assert.Equal(0, entry.ErrorCount);
            Assert.Empty(entry.Errors);
            Assert.Equal("v2", entry.Format);
        }

        [Fact]
        public async Task GetModelAsync_DefaultRunner_WhenVerifierScriptMissing_ReturnsUnavailable()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("m1");
            var service = new ModelCatalogService(temp.Config, cache: new ModelCatalogCache());

            var entry = await service.GetModelAsync("m1", false, CancellationToken.None);

            Assert.NotNull(entry);
            Assert.False(entry!.Valid);
            Assert.False(entry.ValidationAvailable);
            Assert.Contains("verify_model_dir.py", entry.ValidationError);
            var status = service.GetVerifierStatus();
            Assert.False(status.Available);
            Assert.Contains("verify_model_dir.py", status.Error);
        }

        [Fact]
        public async Task GetModelAsync_DefaultRunner_WhenConfiguredPythonMissing_ReturnsUnavailable()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("m1");
            var converterDir = Path.Combine(temp.Root, "tools", "converter");
            Directory.CreateDirectory(converterDir);
            File.WriteAllText(Path.Combine(converterDir, "verify_model_dir.py"), "# stub");
            temp.Config.ConverterPython = Path.Combine(temp.Root, "missing-python");
            var service = new ModelCatalogService(temp.Config, cache: new ModelCatalogCache());

            var entry = await service.GetModelAsync("m1", false, CancellationToken.None);

            Assert.NotNull(entry);
            Assert.False(entry!.Valid);
            Assert.False(entry.ValidationAvailable);
            Assert.Contains("Python", entry.ValidationError);
        }

        [Fact]
        public async Task GetModelAsync_VerifierThrows_ReturnsUnavailable()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("m1");
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) => throw new InvalidOperationException("boom"),
                cache: new ModelCatalogCache());

            var entry = await service.GetModelAsync("m1", false, CancellationToken.None);

            Assert.NotNull(entry);
            Assert.False(entry!.Valid);
            Assert.False(entry.ValidationAvailable);
            Assert.Contains("boom", entry.ValidationError);
        }

        [Fact]
        public async Task GetModelAsync_VerifierTimesOut_ReturnsUnavailable()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("m1");
            var service = new ModelCatalogService(
                temp.Config,
                verifier: async (_, ct) =>
                {
                    await Task.Delay(Timeout.Infinite, ct);
                    return ValidV2Result();
                },
                verifyTimeout: TimeSpan.FromMilliseconds(150),
                cache: new ModelCatalogCache());

            var entry = await service.GetModelAsync("m1", false, CancellationToken.None);

            Assert.NotNull(entry);
            Assert.False(entry!.Valid);
            Assert.False(entry.ValidationAvailable);
            Assert.Contains("timed out", entry.ValidationError, StringComparison.OrdinalIgnoreCase);
        }

        [Theory]
        [InlineData("..")]
        [InlineData(".")]
        [InlineData("../evil")]
        [InlineData("..\\evil")]
        [InlineData("a/b")]
        [InlineData("a\\b")]
        [InlineData("a..b")]
        [InlineData("a b")]
        [InlineData("a\0b")]
        [InlineData("")]
        [InlineData(null)]
        public async Task GetModelAsync_RejectsInvalidIds_WithoutCallingVerifier(string? modelId)
        {
            using var temp = new TempResources();
            temp.WriteV2Model("good");
            Directory.CreateDirectory(Path.Combine(temp.Root, "evil"));
            var calls = 0;
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) =>
                {
                    Interlocked.Increment(ref calls);
                    return Task.FromResult(ValidV2Result());
                },
                cache: new ModelCatalogCache());

            var entry = await service.GetModelAsync(modelId!, false, CancellationToken.None);

            Assert.Null(entry);
            Assert.Equal(0, calls);
            Assert.False(ModelCatalogService.ValidateModelId(modelId));
        }

        [Fact]
        public async Task GetModelAsync_RejectsOversizedId_WithoutCallingVerifier()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("good");
            var calls = 0;
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) =>
                {
                    Interlocked.Increment(ref calls);
                    return Task.FromResult(ValidV2Result());
                },
                cache: new ModelCatalogCache());

            var tooLong = new string('a', WebInputValidation.MaxResourceIdLength + 1);

            Assert.Null(await service.GetModelAsync(tooLong, false, CancellationToken.None));
            Assert.Equal(0, calls);
        }

        [Fact]
        public async Task GetCatalogAsync_SkipsDirectoriesWithInvalidIds()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("good");
            Directory.CreateDirectory(Path.Combine(temp.ResourcesDir, "models_v2", "bad name"));
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) => Task.FromResult(ValidV2Result()),
                cache: new ModelCatalogCache());

            var catalog = await service.GetCatalogAsync(false, CancellationToken.None);

            Assert.Equal(new[] { "good" }, catalog.Models.Select(m => m.Id).ToArray());
        }

        [Fact]
        public async Task GetCatalogAsync_V1Model_IsValidatedLocally()
        {
            using var temp = new TempResources();
            temp.WriteV1Model("good", complete: true);
            temp.WriteV1Model("broken", complete: false);
            var calls = 0;
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) =>
                {
                    Interlocked.Increment(ref calls);
                    return Task.FromResult(ValidV2Result());
                },
                cache: new ModelCatalogCache());

            var catalog = await service.GetCatalogAsync(false, CancellationToken.None);

            Assert.Equal(0, calls);

            var good = catalog.Models.Single(m => m.Id == "good");
            Assert.Equal("v1", good.Format);
            Assert.Equal("models_v1", good.Source);
            Assert.True(good.Valid);
            Assert.True(good.ValidationAvailable);
            Assert.Equal(0, good.ErrorCount);

            var broken = catalog.Models.Single(m => m.Id == "broken");
            Assert.False(broken.Valid);
            Assert.True(broken.ValidationAvailable);
            Assert.Equal(4, broken.ErrorCount);
            Assert.Contains(broken.Errors, e => e.Contains("vits.onnx", StringComparison.Ordinal));
        }

        [Fact]
        public async Task GetModelAsync_ConcurrentCallers_ShareSingleVerification()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("m1");
            var calls = 0;
            var entered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var release = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var service = new ModelCatalogService(
                temp.Config,
                verifier: async (_, ct) =>
                {
                    Interlocked.Increment(ref calls);
                    entered.TrySetResult(true);
                    await release.Task.WaitAsync(ct);
                    return ValidV2Result();
                },
                cache: new ModelCatalogCache());

            var first = service.GetModelAsync("m1", false, CancellationToken.None);
            await entered.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var rest = Enumerable.Range(0, 7)
                .Select(_ => service.GetModelAsync("m1", false, CancellationToken.None))
                .ToArray();
            release.TrySetResult(true);
            var all = await Task.WhenAll(rest.Prepend(first));

            Assert.Equal(1, calls);
            Assert.All(all, entry => Assert.NotNull(entry));
        }

        [Fact]
        public async Task GetCatalogAsync_WithCollidingV1AndV2Ids_ReturnsBothEntries()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("shared", V2ConfigJson);
            temp.WriteV1Model("shared", complete: true);
            var verifierCalls = new List<string>();
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (dir, _) =>
                {
                    verifierCalls.Add(dir);
                    return Task.FromResult(ValidV2Result());
                },
                cache: new ModelCatalogCache());

            var catalog = await service.GetCatalogAsync(false, CancellationToken.None);

            Assert.Equal(2, catalog.Count);
            Assert.Single(verifierCalls);

            var v2 = catalog.Models[0];
            Assert.Equal("shared", v2.Id);
            Assert.Equal("models_v2", v2.Source);
            Assert.Equal("v2", v2.Format);
            Assert.True(v2.Valid);

            var v1 = catalog.Models[1];
            Assert.Equal("shared", v1.Id);
            Assert.Equal("models_v1", v1.Source);
            Assert.Equal("v1", v1.Format);
            Assert.True(v1.Valid);
        }

        [Fact]
        public async Task GetModelAsync_WithSourceFilter_ResolvesRequestedSourceWithoutCrossSourceFallback()
        {
            using var temp = new TempResources();
            temp.WriteV2Model("shared", V2ConfigJson);
            temp.WriteV1Model("shared", complete: true);
            temp.WriteV2Model("only_v2", V2ConfigJson);
            temp.WriteV1Model("only_v1", complete: true);

            var calls = 0;
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) =>
                {
                    Interlocked.Increment(ref calls);
                    return Task.FromResult(ValidV2Result());
                },
                cache: new ModelCatalogCache());

            // Explicit models_v1 resolves shadowed V1 entry without invoking V2 verifier
            var sharedV1 = await service.GetModelAsync("shared", false, CancellationToken.None, source: "models_v1");
            Assert.NotNull(sharedV1);
            Assert.Equal("models_v1", sharedV1!.Source);
            Assert.Equal("v1", sharedV1.Format);
            Assert.Equal(0, calls);

            // Explicit models_v2 resolves V2 entry
            var sharedV2 = await service.GetModelAsync("shared", false, CancellationToken.None, source: "models_v2");
            Assert.NotNull(sharedV2);
            Assert.Equal("models_v2", sharedV2!.Source);
            Assert.Equal("v2", sharedV2.Format);
            Assert.Equal(1, calls);

            // Omitting source preserves models_v2-first fallback behavior (and hits cache)
            var sharedDefault = await service.GetModelAsync("shared", false, CancellationToken.None);
            Assert.NotNull(sharedDefault);
            Assert.Equal("models_v2", sharedDefault!.Source);
            Assert.Equal(1, calls);

            var onlyV1Default = await service.GetModelAsync("only_v1", false, CancellationToken.None);
            Assert.NotNull(onlyV1Default);
            Assert.Equal("models_v1", onlyV1Default!.Source);

            // Explicit source never falls back to opposite source
            Assert.Null(await service.GetModelAsync("only_v2", false, CancellationToken.None, source: "models_v1"));
            Assert.Null(await service.GetModelAsync("only_v1", false, CancellationToken.None, source: "models_v2"));
            Assert.Equal(1, calls);
        }

        [Theory]
        [InlineData("")]
        [InlineData(" ")]
        [InlineData("v2")]
        [InlineData("models_v3")]
        [InlineData("MODELS_V2")]
        public async Task GetModelAsync_RejectsInvalidSource_WithoutCallingVerifier(string invalidSource)
        {
            using var temp = new TempResources();
            temp.WriteV2Model("shared", V2ConfigJson);
            temp.WriteV1Model("shared", complete: true);
            var calls = 0;
            var service = new ModelCatalogService(
                temp.Config,
                verifier: (_, _) =>
                {
                    Interlocked.Increment(ref calls);
                    return Task.FromResult(ValidV2Result());
                },
                cache: new ModelCatalogCache());

            var entry = await service.GetModelAsync("shared", false, CancellationToken.None, source: invalidSource);

            Assert.Null(entry);
            Assert.Equal(0, calls);
            Assert.False(ModelCatalogService.ValidateSource(invalidSource));
        }
    }
}

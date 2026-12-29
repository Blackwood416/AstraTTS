using System.Reflection;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.DependencyInjection;

namespace AstraTTS.Web.Tests
{
    public class ModelsControllerTests
    {
        private static readonly JsonSerializerOptions CamelCaseOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        private sealed class ControllerFixture : IDisposable
        {
            private readonly int _errorCountForBeta;
            private int _verifierCalls;

            public string Root { get; }
            public TTSConfig Config { get; }
            public AstraTtsSdk Sdk { get; }
            public ModelCatalogService Catalog { get; }
            public ModelsController Controller { get; }
            public int VerifierCalls => _verifierCalls;

            public ControllerFixture(int errorCountForBeta = 7)
            {
                _errorCountForBeta = errorCountForBeta;
                Root = Path.Combine(Path.GetTempPath(), "astratts-models-controller-" + Guid.NewGuid().ToString("N"));
                var resourcesDir = Path.Combine(Root, "resources");
                Directory.CreateDirectory(Path.Combine(resourcesDir, "models_v2", "alpha"));
                Directory.CreateDirectory(Path.Combine(resourcesDir, "models_v2", "beta"));
                File.WriteAllText(
                    Path.Combine(resourcesDir, "models_v2", "alpha", "config.json"),
                    """{"model":{"version":"v2ProPlus"}}""");
                File.WriteAllText(
                    Path.Combine(resourcesDir, "models_v2", "beta", "config.json"),
                    """{"model":{"version":"v5turbo"}}""");

                Config = new TTSConfig
                {
                    ResourcesDir = resourcesDir,
                    DefaultAvatarId = "alpha",
                    UseEngineV2 = true
                };

                Sdk = new AstraTtsSdk(Config);
                Catalog = new ModelCatalogService(
                    Config,
                    verifier: (dir, _) =>
                    {
                        Interlocked.Increment(ref _verifierCalls);
                        if (dir.EndsWith("alpha", StringComparison.Ordinal))
                        {
                            return Task.FromResult(new ModelVerificationResult
                            {
                                Valid = true,
                                Format = "v2",
                                Files = new Dictionary<string, ModelFileSummary>
                                {
                                    ["config.json"] = new("config.json", "config", true, false, false, 42, 0, 0)
                                }
                            });
                        }

                        return Task.FromResult(new ModelVerificationResult
                        {
                            Valid = false,
                            Format = "v5",
                            Errors = Enumerable.Range(0, _errorCountForBeta).Select(i => $"error-{i}").ToArray(),
                            Warnings = new[] { "warning-0" },
                            Files = new Dictionary<string, ModelFileSummary>
                            {
                                ["config.json"] = new("config.json", "config", true, false, false, 42, 0, 1)
                            }
                        });
                    },
                    cache: new ModelCatalogCache());
                Controller = new ModelsController(Sdk, Catalog);
            }

            public string WriteV1Model(string id, bool complete = true)
            {
                var dir = Path.Combine(Config.ResourcesDir, "models_v1", id);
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
                Sdk.Dispose();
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

        [Fact]
        public async Task GetModels_ReturnsCamelCaseListProjection_WithTruncatedErrorsAndNoAbsolutePaths()
        {
            using var fixture = new ControllerFixture(errorCountForBeta: 7);

            var result = await fixture.Controller.GetModels(CancellationToken.None);

            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            Assert.Equal(2, root.GetProperty("count").GetInt32());
            Assert.True(root.TryGetProperty("verifierAvailable", out _));
            Assert.True(root.TryGetProperty("verifierError", out _));
            Assert.True(root.TryGetProperty("generatedAt", out _));

            var models = root.GetProperty("models");
            Assert.Equal(2, models.GetArrayLength());

            var first = models[0];
            Assert.Equal("alpha", first.GetProperty("id").GetString());
            Assert.Equal("v2", first.GetProperty("format").GetString());
            Assert.Equal("models_v2", first.GetProperty("source").GetString());
            Assert.True(first.GetProperty("valid").GetBoolean());
            Assert.True(first.GetProperty("validationAvailable").GetBoolean());
            Assert.Equal(0, first.GetProperty("errorCount").GetInt32());
            Assert.Equal(0, first.GetProperty("warningCount").GetInt32());
            Assert.True(first.TryGetProperty("validatedAt", out _));
            Assert.True(first.TryGetProperty("errors", out _));
            Assert.True(first.TryGetProperty("warnings", out _));
            Assert.False(first.TryGetProperty("files", out _));

            var second = models[1];
            Assert.Equal("beta", second.GetProperty("id").GetString());
            Assert.Equal("v5", second.GetProperty("format").GetString());
            Assert.False(second.GetProperty("valid").GetBoolean());
            Assert.Equal(7, second.GetProperty("errorCount").GetInt32());
            Assert.Equal(1, second.GetProperty("warningCount").GetInt32());
            Assert.Equal(5, second.GetProperty("errors").GetArrayLength());
            Assert.Equal("error-0", second.GetProperty("errors")[0].GetString());
            Assert.DoesNotContain(fixture.Root, json, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task GetModel_ValidId_ReturnsDetailWithFullErrorsAndFiles()
        {
            using var fixture = new ControllerFixture(errorCountForBeta: 7);

            var alphaResult = await fixture.Controller.GetModel("alpha", CancellationToken.None);
            var alphaOk = Assert.IsType<OkObjectResult>(alphaResult);
            var alpha = Assert.IsType<ModelCatalogEntry>(alphaOk.Value);
            Assert.Equal("alpha", alpha.Id);
            Assert.True(alpha.Files.ContainsKey("config.json"));
            Assert.Equal(42, alpha.Files["config.json"].Size);

            var betaResult = await fixture.Controller.GetModel("beta", CancellationToken.None);
            var betaOk = Assert.IsType<OkObjectResult>(betaResult);
            var beta = Assert.IsType<ModelCatalogEntry>(betaOk.Value);
            Assert.Equal(7, beta.Errors.Count);
            Assert.Single(beta.Warnings);
        }

        [Theory]
        [InlineData("..")]
        [InlineData("../evil")]
        [InlineData("a/b")]
        [InlineData("a\\b")]
        [InlineData("a..b")]
        [InlineData("a b")]
        [InlineData("")]
        public async Task GetModel_InvalidId_ReturnsBadRequest(string modelId)
        {
            using var fixture = new ControllerFixture();

            var result = await fixture.Controller.GetModel(modelId, CancellationToken.None);

            Assert.IsType<BadRequestObjectResult>(result);
            Assert.Equal(0, fixture.VerifierCalls);
        }

        [Fact]
        public async Task GetModel_NotFound_ReturnsNotFound()
        {
            using var fixture = new ControllerFixture();

            var result = await fixture.Controller.GetModel("missing", CancellationToken.None);

            var notFound = Assert.IsType<NotFoundObjectResult>(result);
            Assert.Equal(404, notFound.StatusCode);
            Assert.Equal(0, fixture.VerifierCalls);
        }

        [Fact]
        public async Task VerifyModel_InvalidAndMissing_ReturnExpectedStatusCodes()
        {
            using var fixture = new ControllerFixture();

            Assert.IsType<BadRequestObjectResult>(
                await fixture.Controller.VerifyModel("../evil", CancellationToken.None));
            Assert.IsType<BadRequestObjectResult>(
                await fixture.Controller.VerifyModelFromQuery(null, CancellationToken.None));
            Assert.IsType<BadRequestObjectResult>(
                await fixture.Controller.VerifyModelFromQuery("", CancellationToken.None));
            Assert.IsType<NotFoundObjectResult>(
                await fixture.Controller.VerifyModel("missing", CancellationToken.None));
            Assert.IsType<NotFoundObjectResult>(
                await fixture.Controller.VerifyModelFromQuery("missing", CancellationToken.None));
            Assert.Equal(0, fixture.VerifierCalls);
        }

        [Fact]
        public async Task VerifyModel_ForcesRefresh_AndUpdatesCache()
        {
            using var fixture = new ControllerFixture();

            await fixture.Controller.GetModel("alpha", CancellationToken.None);
            await fixture.Controller.GetModel("alpha", CancellationToken.None);
            Assert.Equal(1, fixture.VerifierCalls);

            var verifyResult = await fixture.Controller.VerifyModel("alpha", CancellationToken.None);
            Assert.IsType<OkObjectResult>(verifyResult);
            Assert.Equal(2, fixture.VerifierCalls);

            await fixture.Controller.GetModel("alpha", CancellationToken.None);
            Assert.Equal(2, fixture.VerifierCalls);

            var queryResult = await fixture.Controller.VerifyModelFromQuery("alpha", CancellationToken.None);
            Assert.IsType<OkObjectResult>(queryResult);
            Assert.Equal(3, fixture.VerifierCalls);
        }

        [Fact]
        public async Task PublicGetEndpoints_AlwaysUseCache_AndDoNotExposeRefreshParameter()
        {
            using var fixture = new ControllerFixture();

            await fixture.Controller.GetModels(CancellationToken.None);
            await fixture.Controller.GetModels(CancellationToken.None);
            await fixture.Controller.GetModel("alpha", CancellationToken.None);
            await fixture.Controller.GetModel("beta", CancellationToken.None);
            Assert.Equal(2, fixture.VerifierCalls);

            // 公开 GET 动作不再接受 refresh 参数，避免 ?refresh=true 绕过缓存
            var getModelsMethod = typeof(ModelsController).GetMethod(nameof(ModelsController.GetModels));
            var getModelMethod = typeof(ModelsController).GetMethod(nameof(ModelsController.GetModel));
            Assert.NotNull(getModelsMethod);
            Assert.NotNull(getModelMethod);
            Assert.DoesNotContain(getModelsMethod!.GetParameters(), p => string.Equals(p.Name, "refresh", StringComparison.OrdinalIgnoreCase));
            Assert.DoesNotContain(getModelMethod!.GetParameters(), p => string.Equals(p.Name, "refresh", StringComparison.OrdinalIgnoreCase));
        }

        [Fact]
        public void VerifyEndpoints_AreAdminProtected()
        {
            var methods = new[]
            {
                typeof(ModelsController).GetMethod(nameof(ModelsController.VerifyModel)),
                typeof(ModelsController).GetMethod(nameof(ModelsController.VerifyModelFromQuery))
            };

            Assert.All(methods, method =>
            {
                Assert.NotNull(method);
                Assert.NotNull(method!.GetCustomAttribute<AdminEndpointAttribute>());
            });
        }

        [Fact]
        public async Task GetCurrent_ReturnsConfiguredDefaultModelSummary()
        {
            using var fixture = new ControllerFixture();

            var result = await fixture.Controller.GetCurrent(CancellationToken.None);
            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            Assert.Equal("alpha", root.GetProperty("defaultAvatarId").GetString());
            Assert.Equal("v2", root.GetProperty("engine").GetString());
            Assert.Equal("models_v2", root.GetProperty("expectedSource").GetString());
            Assert.True(root.GetProperty("found").GetBoolean());
            Assert.Equal("alpha", root.GetProperty("modelId").GetString());
            Assert.Equal("v2", root.GetProperty("format").GetString());
            Assert.True(root.GetProperty("valid").GetBoolean());

            fixture.Config.DefaultAvatarId = "missing";
            var missingResult = await fixture.Controller.GetCurrent(CancellationToken.None);
            var missingOk = Assert.IsType<OkObjectResult>(missingResult);
            var missingJson = JsonSerializer.Serialize(missingOk.Value, CamelCaseOptions);
            using var missingDoc = JsonDocument.Parse(missingJson);
            Assert.False(missingDoc.RootElement.GetProperty("found").GetBoolean());
            Assert.Equal("missing", missingDoc.RootElement.GetProperty("modelId").GetString());
        }

        [Fact]
        public void Constructor_CanBeActivatedByDependencyInjection_WithoutCatalogRegistration()
        {
            using var fixture = new ControllerFixture();
            var services = new ServiceCollection();
            services.AddSingleton(fixture.Sdk);
            services.AddLogging();
            using var provider = services.BuildServiceProvider();

            var controller = ActivatorUtilities.CreateInstance<ModelsController>(provider);

            Assert.NotNull(controller);
        }

        [Fact]
        public async Task Constructor_UsesRegisteredModelCatalogCache_WhenAvailableInDependencyInjection()
        {
            using var fixture = new ControllerFixture();
            var cache = new ModelCatalogCache();
            var services = new ServiceCollection();
            services.AddSingleton(fixture.Sdk);
            services.AddSingleton(cache);
            services.AddLogging();
            using var provider = services.BuildServiceProvider();

            var controller = ActivatorUtilities.CreateInstance<ModelsController>(provider);
            var result = await controller.GetModels(CancellationToken.None);

            Assert.IsType<OkObjectResult>(result);
            Assert.NotEmpty(cache.Entries);

            cache.Clear();
            Assert.Empty(cache.Entries);
        }

        [Fact]

        public async Task GetModels_WithCollidingV1AndV2Ids_ReturnsBothEntries()
        {
            using var fixture = new ControllerFixture();
            fixture.WriteV1Model("alpha", complete: true);

            var result = await fixture.Controller.GetModels(CancellationToken.None);

            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            var models = doc.RootElement.GetProperty("models");

            Assert.Equal(3, doc.RootElement.GetProperty("count").GetInt32());
            Assert.Equal(
                new[] { ("alpha", "models_v2"), ("beta", "models_v2"), ("alpha", "models_v1") },
                models.EnumerateArray()
                    .Select(m => (m.GetProperty("id").GetString()!, m.GetProperty("source").GetString()!))
                    .ToArray());
        }

        [Fact]
        public async Task GetModel_AndVerify_WithSourceFilter_ResolveShadowedV1AndRespectSourceBoundary()
        {
            using var fixture = new ControllerFixture();
            fixture.WriteV1Model("alpha", complete: true);

            // Requesting shadowed V1 model succeeds without calling V2 verifier
            var v1Detail = await fixture.Controller.GetModel("alpha", CancellationToken.None, source: "models_v1");
            var v1Entry = Assert.IsType<ModelCatalogEntry>(Assert.IsType<OkObjectResult>(v1Detail).Value);
            Assert.Equal("alpha", v1Entry.Id);
            Assert.Equal("models_v1", v1Entry.Source);
            Assert.Equal("v1", v1Entry.Format);
            Assert.Equal(0, fixture.VerifierCalls);

            // Requesting V2 model explicitly resolves models_v2
            var v2Detail = await fixture.Controller.GetModel("alpha", CancellationToken.None, source: "models_v2");
            var v2Entry = Assert.IsType<ModelCatalogEntry>(Assert.IsType<OkObjectResult>(v2Detail).Value);
            Assert.Equal("models_v2", v2Entry.Source);
            Assert.Equal("v2", v2Entry.Format);
            Assert.Equal(1, fixture.VerifierCalls);

            // Missing in specified source returns 404 without cross-source fallback
            Assert.IsType<NotFoundObjectResult>(
                await fixture.Controller.GetModel("beta", CancellationToken.None, source: "models_v1"));
            Assert.IsType<NotFoundObjectResult>(
                await fixture.Controller.VerifyModel("beta", CancellationToken.None, source: "models_v1"));
            Assert.IsType<NotFoundObjectResult>(
                await fixture.Controller.VerifyModelFromQuery("beta", CancellationToken.None, source: "models_v1"));
            Assert.Equal(1, fixture.VerifierCalls);

            // Verify endpoints support source=models_v1 for shadowed model
            var verifyV1 = await fixture.Controller.VerifyModel("alpha", CancellationToken.None, source: "models_v1");
            Assert.Equal("models_v1", Assert.IsType<ModelCatalogEntry>(Assert.IsType<OkObjectResult>(verifyV1).Value).Source);

            var verifyQueryV1 = await fixture.Controller.VerifyModelFromQuery("alpha", CancellationToken.None, source: "models_v1");
            Assert.Equal("models_v1", Assert.IsType<ModelCatalogEntry>(Assert.IsType<OkObjectResult>(verifyQueryV1).Value).Source);
            Assert.Equal(1, fixture.VerifierCalls);
        }

        [Theory]
        [InlineData("")]
        [InlineData(" ")]
        [InlineData("v1")]
        [InlineData("models_v3")]
        [InlineData("MODELS_V1")]
        public async Task GetModel_AndVerify_InvalidSource_ReturnBadRequestWithoutCallingVerifier(string invalidSource)
        {
            using var fixture = new ControllerFixture();

            Assert.IsType<BadRequestObjectResult>(
                await fixture.Controller.GetModel("alpha", CancellationToken.None, source: invalidSource));
            Assert.IsType<BadRequestObjectResult>(
                await fixture.Controller.VerifyModel("alpha", CancellationToken.None, source: invalidSource));
            Assert.IsType<BadRequestObjectResult>(
                await fixture.Controller.VerifyModelFromQuery("alpha", CancellationToken.None, source: invalidSource));
            Assert.Equal(0, fixture.VerifierCalls);
        }

        [Fact]
        public async Task GetCurrent_ValidatesOnlyResolvedDefaultModel()
        {
            using var fixture = new ControllerFixture();

            var result = await fixture.Controller.GetCurrent(CancellationToken.None);
            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);

            Assert.True(doc.RootElement.GetProperty("found").GetBoolean());
            Assert.Equal("alpha", doc.RootElement.GetProperty("modelId").GetString());
            // Fixture contains both alpha and beta under models_v2; GetCurrent must only verify alpha.
            Assert.Equal(1, fixture.VerifierCalls);
        }

        [Fact]
        public async Task GetCurrent_HonorsDefaultAvatarUseEngineV2Override_OnCollidingV1Model()
        {
            using var fixture = new ControllerFixture();
            fixture.WriteV1Model("alpha", complete: true);
            fixture.Config.UseEngineV2 = true;
            fixture.Config.DefaultAvatarId = "alpha";
            fixture.Config.Avatars.Add(new Avatar { Id = "alpha", UseEngineV2 = false });

            var result = await fixture.Controller.GetCurrent(CancellationToken.None);
            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            Assert.Equal("alpha", root.GetProperty("defaultAvatarId").GetString());
            Assert.Equal("v1", root.GetProperty("engine").GetString());
            Assert.Equal("models_v1", root.GetProperty("expectedSource").GetString());
            Assert.True(root.GetProperty("found").GetBoolean());
            Assert.Equal("alpha", root.GetProperty("modelId").GetString());
            Assert.Equal("models_v1", root.GetProperty("source").GetString());
            Assert.Equal("v1", root.GetProperty("format").GetString());
            Assert.Equal(0, fixture.VerifierCalls);
        }

        [Fact]
        public async Task GetCurrent_HonorsDefaultAvatarModelIdAndEngineOverride()
        {
            using var fixture = new ControllerFixture();
            fixture.Config.UseEngineV2 = false;
            fixture.Config.DefaultAvatarId = "voice_a";
            fixture.Config.Avatars.Add(new Avatar
            {
                Id = "voice_a",
                UseEngineV2 = true,
                ModelId = " beta "
            });

            var result = await fixture.Controller.GetCurrent(CancellationToken.None);
            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            Assert.Equal("voice_a", root.GetProperty("defaultAvatarId").GetString());
            Assert.Equal("v2", root.GetProperty("engine").GetString());
            Assert.Equal("models_v2", root.GetProperty("expectedSource").GetString());
            Assert.True(root.GetProperty("found").GetBoolean());
            Assert.Equal("beta", root.GetProperty("modelId").GetString());
            Assert.Equal("models_v2", root.GetProperty("source").GetString());
            Assert.Equal("v5", root.GetProperty("format").GetString());
            Assert.Equal(1, fixture.VerifierCalls);
        }

        [Fact]
        public async Task GetCurrent_DoesNotFallbackAcrossSources_WhenMissingInExpectedSource()
        {
            using var fixture = new ControllerFixture();
            // models_v2/alpha exists, but models_v1/alpha does not.
            fixture.Config.UseEngineV2 = false;
            fixture.Config.DefaultAvatarId = "alpha";

            var result = await fixture.Controller.GetCurrent(CancellationToken.None);
            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            Assert.Equal("v1", root.GetProperty("engine").GetString());
            Assert.Equal("models_v1", root.GetProperty("expectedSource").GetString());
            Assert.False(root.GetProperty("found").GetBoolean());
            Assert.Equal("alpha", root.GetProperty("modelId").GetString());
            Assert.Equal(JsonValueKind.Null, root.GetProperty("source").ValueKind);
            Assert.Equal(0, fixture.VerifierCalls);
        }

        [Fact]
        public async Task GetCurrent_MatchesRouterFirstAvatarAndDirectoryFallback()
        {
            using var fixture = new ControllerFixture();
            fixture.Config.UseEngineV2 = true;
            fixture.Config.DefaultAvatarId = "unlisted";
            fixture.Config.Avatars.Add(new Avatar { Id = "beta" });

            // DefaultAvatarId does not match any configured avatar, so GetDefaultAvatar() picks first ("beta"),
            // and models_v2/beta exists -> resolves to "beta".
            var firstResult = await fixture.Controller.GetCurrent(CancellationToken.None);
            var firstJson = JsonSerializer.Serialize(Assert.IsType<OkObjectResult>(firstResult).Value, CamelCaseOptions);
            using (var doc = JsonDocument.Parse(firstJson))
            {
                Assert.True(doc.RootElement.GetProperty("found").GetBoolean());
                Assert.Equal("beta", doc.RootElement.GetProperty("modelId").GetString());
            }
            Assert.Equal(1, fixture.VerifierCalls);

            // When first avatar has no explicit ModelId and no directory under models_v2, fall back to DefaultAvatarId.
            fixture.Config.DefaultAvatarId = "alpha";
            fixture.Config.Avatars.Clear();
            fixture.Config.Avatars.Add(new Avatar { Id = "no_dir_avatar" });

            var fallbackResult = await fixture.Controller.GetCurrent(CancellationToken.None);
            var fallbackJson = JsonSerializer.Serialize(Assert.IsType<OkObjectResult>(fallbackResult).Value, CamelCaseOptions);
            using (var doc = JsonDocument.Parse(fallbackJson))
            {
                Assert.True(doc.RootElement.GetProperty("found").GetBoolean());
                Assert.Equal("alpha", doc.RootElement.GetProperty("modelId").GetString());
            }
            Assert.Equal(2, fixture.VerifierCalls);
        }

        [Fact]
        public async Task VerifyEndpoints_ForwardStrictAndCheckValues_WithoutOverwritingDefaultCache()
        {
            using var fixture = new ControllerFixture();
            var observed = new List<ModelVerificationOptions>();
            var catalog = new ModelCatalogService(
                fixture.Config,
                cache: new ModelCatalogCache(),
                optionsVerifier: (_, options, _) =>
                {
                    observed.Add(options);
                    return Task.FromResult(new ModelVerificationResult
                    {
                        Valid = !options.Strict,
                        Format = "v2",
                        Errors = options.Strict ? new[] { "strict metadata error" } : Array.Empty<string>()
                    });
                });
            var controller = new ModelsController(fixture.Sdk, catalog);

            // Default verify updates default cache.
            var defaultVerify = Assert.IsType<OkObjectResult>(await controller.VerifyModel("alpha", CancellationToken.None));
            var defaultEntry = Assert.IsType<ModelCatalogEntry>(defaultVerify.Value);
            Assert.True(defaultEntry.Valid);
            Assert.Single(observed);
            Assert.Equal(ModelVerificationOptions.Default, observed[0]);

            // Deep + strict verify via route endpoint forwards both flags and does not overwrite default cache.
            var deepRouteVerify = Assert.IsType<OkObjectResult>(
                await controller.VerifyModel("alpha", CancellationToken.None, strict: true, checkValues: true));
            var deepRouteEntry = Assert.IsType<ModelCatalogEntry>(deepRouteVerify.Value);
            Assert.False(deepRouteEntry.Valid);
            Assert.Equal(new ModelVerificationOptions(Strict: true, CheckValues: true), observed[1]);

            // Deep + strict verify via query endpoint forwards both flags.
            var deepQueryVerify = Assert.IsType<OkObjectResult>(
                await controller.VerifyModelFromQuery("alpha", CancellationToken.None, strict: true, checkValues: true));
            var deepQueryEntry = Assert.IsType<ModelCatalogEntry>(deepQueryVerify.Value);
            Assert.False(deepQueryEntry.Valid);
            Assert.Equal(new ModelVerificationOptions(Strict: true, CheckValues: true), observed[2]);

            // Subsequent public GET still returns the valid default cached entry without re-invoking verifier.
            var cachedGet = Assert.IsType<OkObjectResult>(await controller.GetModel("alpha", CancellationToken.None));
            var cachedEntry = Assert.IsType<ModelCatalogEntry>(cachedGet.Value);
            Assert.True(cachedEntry.Valid);
            Assert.Equal(3, observed.Count);
        }

        [Fact]
        public void VerifyEndpoints_ExposeOptionalStrictAndCheckValuesFlags_AndNoCheckSources()
        {
            var methods = new[]
            {
                typeof(ModelsController).GetMethod(nameof(ModelsController.VerifyModel)),
                typeof(ModelsController).GetMethod(nameof(ModelsController.VerifyModelFromQuery))
            };

            Assert.All(methods, method =>
            {
                Assert.NotNull(method);
                var parameters = method!.GetParameters();
                var strictParam = parameters.SingleOrDefault(p => p.Name == "strict");
                var checkValuesParam = parameters.SingleOrDefault(p => p.Name == "checkValues");
                Assert.NotNull(strictParam);
                Assert.NotNull(checkValuesParam);
                Assert.Equal(typeof(bool), strictParam!.ParameterType);
                Assert.Equal(typeof(bool), checkValuesParam!.ParameterType);
                Assert.True(strictParam.HasDefaultValue && Equals(strictParam.DefaultValue, false));
                Assert.True(checkValuesParam.HasDefaultValue && Equals(checkValuesParam.DefaultValue, false));
                Assert.DoesNotContain(parameters, p => string.Equals(p.Name, "checkSources", StringComparison.OrdinalIgnoreCase));
            });

        }
    }
}

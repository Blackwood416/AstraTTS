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
using Microsoft.AspNetCore.Mvc.Abstractions;
using Microsoft.AspNetCore.Mvc.Filters;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class OpenAIApiKeyGuardTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            public int PredictStreamCalls;

            public int SamplingRate => 32000;
            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = new float[32], TokenCount = 1, SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                Interlocked.Increment(ref PredictStreamCalls);
                await Task.Yield();
                yield return new float[32];
            }

            public void Dispose() { }
        }

        private sealed class TempOpenAIWebHost : IAsyncDisposable
        {
            private readonly WebApplication _app;
            private readonly AstraTtsSdk _sdk;
            private readonly string _root;

            public HttpClient Client { get; }
            public FakeEngine Engine { get; }
            public AstraTtsSdk Sdk => _sdk;

            private TempOpenAIWebHost(WebApplication app, AstraTtsSdk sdk, FakeEngine engine, string root, Uri baseAddress)
            {
                _app = app;
                _sdk = sdk;
                Engine = engine;
                _root = root;
                Client = new HttpClient { BaseAddress = baseAddress };
            }

            public static async Task<TempOpenAIWebHost> StartAsync(
                TTSConfig? ttsConfig = null,
                Dictionary<string, string?>? configOverrides = null,
                bool initializeSdk = true)
            {
                var root = Path.Combine(Path.GetTempPath(), "astratts-openai-guard-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(root, "models_v2", "default"));

                var cfg = ttsConfig ?? new TTSConfig();
                cfg.ResourcesDir = root;
                if (cfg.Avatars == null || cfg.Avatars.Count == 0)
                {
                    cfg.Avatars = new List<Avatar>
                    {
                        new() { Id = "default", Name = "Default Voice", References = new List<ReferenceAudio>() }
                    };
                }
                cfg.DefaultAvatarId = "default";

                var engine = new FakeEngine();
                var sdk = new AstraTtsSdk(cfg, _ => engine);
                if (initializeSdk)
                {
                    await sdk.InitializeAsync();
                }

                var builder = WebApplication.CreateBuilder(new WebApplicationOptions
                {
                    EnvironmentName = Environments.Production,
                    ApplicationName = typeof(OpenAIAudioController).Assembly.GetName().Name
                });
                builder.WebHost.UseUrls("http://127.0.0.1:0");

                if (configOverrides != null)
                {
                    builder.Configuration.AddInMemoryCollection(configOverrides);
                }

                builder.Services.AddSingleton(sdk);
                builder.Services.AddSingleton<StreamSessionManager>();
                builder.Services.AddSingleton<AdminEndpointGuard>();
                builder.Services.AddSingleton<OpenAIApiKeyGuard>();
                builder.Services.AddSingleton<TtsApiKeyGuard>();
                builder.Services.AddSingleton<ModelCatalogCache>();

                builder.Services.AddControllers()
                    .ConfigureAstraOpenAIModelValidation()
                    .AddApplicationPart(typeof(OpenAIAudioController).Assembly);

                builder.Services.AddAstraRateLimiting(builder.Configuration);
                builder.Services.AddAstraForwardedHeaders(builder.Configuration);

                var app = builder.Build();
                app.UseMiddleware<TtsExceptionMiddleware>();
                app.UseAstraForwardedHeaders();
                app.UseRateLimiter();
                app.MapControllers();

                await app.StartAsync();

                var server = app.Services.GetRequiredService<IServer>();
                var address = server.Features.Get<IServerAddressesFeature>()!.Addresses.First();
                return new TempOpenAIWebHost(app, sdk, engine, root, new Uri(address));
            }

            public async ValueTask DisposeAsync()
            {
                Client.Dispose();
                await _app.StopAsync();
                await _app.DisposeAsync();
                _sdk.Dispose();
                try
                {
                    if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        private static (OpenAIApiKeyGuard Guard, AstraTtsSdk Sdk) CreateGuard(
            string? key = null,
            ILogger<OpenAIApiKeyGuard>? logger = null,
            string? ttsKey = null,
            string? adminKey = null,
            bool enableAdmin = true)
        {
            var config = new TTSConfig
            {
                OpenAIApiKey = key,
                TtsApiKey = ttsKey,
                AdminApiKey = adminKey,
                EnableAdminEndpoints = enableAdmin
            };
            var sdk = new AstraTtsSdk(config);
            var guard = new OpenAIApiKeyGuard(sdk, logger ?? NullLogger<OpenAIApiKeyGuard>.Instance);
            return (guard, sdk);
        }

        private static DefaultHttpContext CreateContext(
            Action<HttpRequest>? configure = null,
            IPAddress? remoteIp = null)
        {
            var context = new DefaultHttpContext();
            context.Connection.RemoteIpAddress = remoteIp ?? IPAddress.Loopback;
            configure?.Invoke(context.Request);
            return context;
        }

        private static AuthorizationFilterContext CreateFilterContext(
            OpenAIApiKeyGuard guard, DefaultHttpContext httpContext)
        {
            httpContext.RequestServices = new ServiceCollection()
                .AddSingleton(guard)
                .BuildServiceProvider();

            var actionContext = new ActionContext(httpContext, new RouteData(), new ActionDescriptor());
            return new AuthorizationFilterContext(actionContext, new List<IFilterMetadata>());
        }

        private static JsonElement SerializeResult(ObjectResult result)
        {
            var json = JsonSerializer.Serialize(result.Value);
            return JsonDocument.Parse(json).RootElement.Clone();
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        public void EmptyKey_DirectLoopback_AllowsRequest(string? configuredKey)
        {
            var (guard, sdk) = CreateGuard(configuredKey);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(remoteIp: IPAddress.Loopback)));
            Assert.Null(guard.Authorize(CreateContext(remoteIp: IPAddress.IPv6Loopback)));
        }

        [Fact]
        public void EmptyKey_DirectLoopback_LogsUnAuthenticatedWarningOnceWithKeyNames()
        {
            var logger = new CountingLogger();
            var (guard, sdk) = CreateGuard(null, logger);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(remoteIp: IPAddress.Loopback)));
            Assert.Null(guard.Authorize(CreateContext(remoteIp: IPAddress.IPv6Loopback)));

            Assert.Equal(1, logger.WarningCount);
            var warning = Assert.Single(logger.WarningMessages);
            Assert.Contains("OpenAIApiKey", warning, StringComparison.Ordinal);
            Assert.Contains("TtsApiKey", warning, StringComparison.Ordinal);
            Assert.Contains(TTSConfig.OpenAIApiKeyEnvVar, warning, StringComparison.Ordinal);
        }

        [Theory]
        [InlineData("192.168.1.10")]
        [InlineData("203.0.113.50")]
        [InlineData("2001:db8::1")]
        public void EmptyKey_NonLoopback_Returns403(string ipText)
        {
            var (guard, sdk) = CreateGuard();
            using var _ = sdk;

            var failure = guard.Authorize(CreateContext(remoteIp: IPAddress.Parse(ipText)));

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Fact]
        public void EmptyKey_MissingRemoteIp_Returns403()
        {
            var (guard, sdk) = CreateGuard();
            using var _ = sdk;

            var context = new DefaultHttpContext();
            context.Connection.RemoteIpAddress = null;

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Theory]
        [InlineData("X-Forwarded-For", "127.0.0.1")]
        [InlineData("Forwarded", "for=203.0.113.10")]
        [InlineData("X-Real-IP", "203.0.113.10")]
        [InlineData("X-Original-For", "203.0.113.10:12345")]
        [InlineData("X-Original-Proto", "https")]
        public void EmptyKey_ProxyForwardedLoopback_Returns403(string headerName, string headerValue)
        {
            var (guard, sdk) = CreateGuard();
            using var _ = sdk;

            var failure = guard.Authorize(CreateContext(
                r => r.Headers[headerName] = headerValue,
                remoteIp: IPAddress.Loopback));

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Fact]
        public void ConfiguredKey_DoesNotLogUnAuthenticatedWarning()
        {
            var logger = new CountingLogger();
            var (guard, sdk) = CreateGuard("secret", logger);
            using var _ = sdk;
            var context = CreateContext(r => r.Headers.Authorization = "Bearer secret");

            Assert.Null(guard.Authorize(context));
            Assert.Equal(0, logger.WarningCount);
        }

        [Fact]
        public void ValidXApiKey_Allows()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers["X-Api-Key"] = "secret");

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void ValidXApiKey_IsTrimmed()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers["X-Api-Key"] = "  secret  ");

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void ValidXAdminKey_Allows()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers["X-Admin-Key"] = "  secret  ");

            Assert.Null(guard.Authorize(context));
        }

        [Theory]
        [InlineData("Bearer secret")]
        [InlineData("bearer secret")]
        [InlineData("BEARER   secret  ")]
        public void ValidBearer_Allows(string authorization)
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers.Authorization = authorization);

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void MissingKey_Returns401()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;

            var failure = guard.Authorize(CreateContext());

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status401Unauthorized, failure!.Value.StatusCode);
            Assert.Contains("required", failure.Value.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void NonBearerAuthorization_IsTreatedAsMissingKey()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers.Authorization = "Basic secret");

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status401Unauthorized, failure!.Value.StatusCode);
        }

        [Fact]
        public void WrongXApiKey_Returns401()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers["X-Api-Key"] = "wrong");

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status401Unauthorized, failure!.Value.StatusCode);
            Assert.Contains("Invalid OpenAI API key", failure.Value.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void WrongBearer_Returns401()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers.Authorization = "Bearer wrong");

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status401Unauthorized, failure!.Value.StatusCode);
        }

        [Fact]
        public void AnyValidProvidedKey_Allows()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var context = CreateContext(r =>
            {
                r.Headers["X-Api-Key"] = "wrong";
                r.Headers.Authorization = "Bearer secret";
            });

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void OpenAIApiKeyEmpty_FallsBackToTtsApiKey_AndAcceptsAdminApiKeyWhenEnabled()
        {
            var (guard, sdk) = CreateGuard(
                key: null,
                ttsKey: "tts-secret",
                adminKey: "admin-secret",
                enableAdmin: true);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer tts-secret")));
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Api-Key"] = "tts-secret")));
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Admin-Key"] = "admin-secret")));

            var missing = guard.Authorize(CreateContext());
            Assert.NotNull(missing);
            Assert.Equal(StatusCodes.Status401Unauthorized, missing!.Value.StatusCode);

            var wrong = guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer wrong"));
            Assert.NotNull(wrong);
            Assert.Equal(StatusCodes.Status401Unauthorized, wrong!.Value.StatusCode);
        }

        [Fact]
        public void OpenAIApiKeyAndTtsApiKeyEmpty_FallsBackToEnabledAdminApiKey()
        {
            var (guard, sdk) = CreateGuard(
                key: null,
                ttsKey: null,
                adminKey: "admin-secret",
                enableAdmin: true);
            using var _ = sdk;

            var missing = guard.Authorize(CreateContext());
            Assert.NotNull(missing);
            Assert.Equal(StatusCodes.Status401Unauthorized, missing!.Value.StatusCode);

            Assert.Null(guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer admin-secret")));
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Api-Key"] = "admin-secret")));
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Admin-Key"] = "admin-secret")));
        }

        [Fact]
        public void OpenAIApiKeyAndTtsApiKeyBothSet_AcceptsOpenAIAndEnabledAdmin_RejectsTtsApiKey()
        {
            var (guard, sdk) = CreateGuard(
                key: "openai-secret",
                ttsKey: "tts-secret",
                adminKey: "admin-secret",
                enableAdmin: true);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer openai-secret")));
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Admin-Key"] = "admin-secret")));

            var ttsAttempt = guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer tts-secret"));
            Assert.NotNull(ttsAttempt);
            Assert.Equal(StatusCodes.Status401Unauthorized, ttsAttempt!.Value.StatusCode);
        }

        [Fact]
        public void AdminEndpointsDisabled_RejectsAdminApiKey()
        {
            var (guard, sdk) = CreateGuard(
                key: "openai-secret",
                adminKey: "admin-secret",
                enableAdmin: false);
            using var _ = sdk;

            var attempt = guard.Authorize(CreateContext(r => r.Headers["X-Admin-Key"] = "admin-secret"));
            Assert.NotNull(attempt);
            Assert.Equal(StatusCodes.Status401Unauthorized, attempt!.Value.StatusCode);
        }

        [Fact]
        public void AdminEndpointsDisabled_WithOnlyAdminApiKey_TreatsAsNoConfiguredKey_RejectsNonLoopbackWith403()
        {
            var (guard, sdk) = CreateGuard(
                key: null,
                ttsKey: null,
                adminKey: "admin-secret",
                enableAdmin: false);
            using var _ = sdk;

            var remoteWithAdminKey = guard.Authorize(CreateContext(
                r => r.Headers["X-Admin-Key"] = "admin-secret",
                remoteIp: IPAddress.Parse("203.0.113.10")));
            Assert.NotNull(remoteWithAdminKey);
            Assert.Equal(StatusCodes.Status403Forbidden, remoteWithAdminKey!.Value.StatusCode);
        }

        [Fact]
        public void DynamicConfigUpdate_AppliesImmediatelyPerRequest()
        {
            var (guard, sdk) = CreateGuard(key: null);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(remoteIp: IPAddress.Loopback)));

            sdk.Config.TtsApiKey = "tts-rotated";
            var unauth = guard.Authorize(CreateContext(remoteIp: IPAddress.Loopback));
            Assert.NotNull(unauth);
            Assert.Equal(StatusCodes.Status401Unauthorized, unauth!.Value.StatusCode);
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer tts-rotated")));

            sdk.Config.OpenAIApiKey = "openai-rotated";
            var oldTts = guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer tts-rotated"));
            Assert.NotNull(oldTts);
            Assert.Equal(StatusCodes.Status401Unauthorized, oldTts!.Value.StatusCode);
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer openai-rotated")));
        }

        [Fact]
        public void Filter_MissingKey_Writes401WithWWWAuthenticateAndOpenAIEnvelope()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var httpContext = CreateContext();
            var filterContext = CreateFilterContext(guard, httpContext);

            new OpenAIApiKeyAttribute().OnAuthorization(filterContext);

            var result = Assert.IsType<ObjectResult>(filterContext.Result);
            Assert.Equal(StatusCodes.Status401Unauthorized, result.StatusCode);
            Assert.Equal("Bearer", httpContext.Response.Headers.WWWAuthenticate.ToString());

            var root = SerializeResult(result);
            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("invalid_api_key", error.GetProperty("code").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
        }

        [Fact]
        public void Filter_WrongKey_Writes401WithOpenAIEnvelope()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var httpContext = CreateContext(r => r.Headers.Authorization = "Bearer wrong");
            var filterContext = CreateFilterContext(guard, httpContext);

            new OpenAIApiKeyAttribute().OnAuthorization(filterContext);

            var result = Assert.IsType<ObjectResult>(filterContext.Result);
            Assert.Equal(StatusCodes.Status401Unauthorized, result.StatusCode);
            Assert.Equal("Bearer", httpContext.Response.Headers.WWWAuthenticate.ToString());

            var root = SerializeResult(result);
            Assert.Equal("invalid_api_key", root.GetProperty("error").GetProperty("code").GetString());
        }

        [Fact]
        public void Filter_NoKeysConfigured_NonLoopback_Writes403WithoutWWWAuthenticateAndWithOpenAIEnvelope()
        {
            var (guard, sdk) = CreateGuard(null);
            using var _ = sdk;
            var httpContext = CreateContext(remoteIp: IPAddress.Parse("203.0.113.50"));
            var filterContext = CreateFilterContext(guard, httpContext);

            new OpenAIApiKeyAttribute().OnAuthorization(filterContext);

            var result = Assert.IsType<ObjectResult>(filterContext.Result);
            Assert.Equal(StatusCodes.Status403Forbidden, result.StatusCode);
            Assert.False(httpContext.Response.Headers.ContainsKey("WWW-Authenticate"));

            var root = SerializeResult(result);
            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
            Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
        }

        [Fact]
        public void Filter_ValidKey_Allows()
        {
            var (guard, sdk) = CreateGuard("secret");
            using var _ = sdk;
            var httpContext = CreateContext(r => r.Headers["X-Api-Key"] = "secret");
            var filterContext = CreateFilterContext(guard, httpContext);

            new OpenAIApiKeyAttribute().OnAuthorization(filterContext);

            Assert.Null(filterContext.Result);
        }

        [Fact]
        public void Filter_EmptyConfiguredKey_DirectLoopback_Allows()
        {
            var (guard, sdk) = CreateGuard(null);
            using var _ = sdk;
            var httpContext = CreateContext(remoteIp: IPAddress.Loopback);
            var filterContext = CreateFilterContext(guard, httpContext);

            new OpenAIApiKeyAttribute().OnAuthorization(filterContext);

            Assert.Null(filterContext.Result);
        }

        [Fact]
        public void OpenAIAudioController_ProtectsModelsAndSpeechEndpoints()
        {
            var controllerType = typeof(OpenAIAudioController);
            Assert.NotNull(controllerType.GetCustomAttribute<OpenAIApiKeyAttribute>(inherit: true));

            var listModels = controllerType.GetMethod(
                nameof(OpenAIAudioController.ListModels), BindingFlags.Public | BindingFlags.Instance);
            var getModel = controllerType.GetMethod(
                nameof(OpenAIAudioController.GetModel), BindingFlags.Public | BindingFlags.Instance);
            var speech = controllerType.GetMethod(
                nameof(OpenAIAudioController.Speech), BindingFlags.Public | BindingFlags.Instance);

            Assert.NotNull(listModels);
            Assert.NotNull(getModel);
            Assert.NotNull(speech);
            Assert.NotNull(listModels!.GetCustomAttribute<HttpGetAttribute>());
            Assert.Equal("models", listModels.GetCustomAttribute<HttpGetAttribute>()!.Template);
            Assert.NotNull(getModel!.GetCustomAttribute<HttpGetAttribute>());
            Assert.Equal("models/{model}", getModel.GetCustomAttribute<HttpGetAttribute>()!.Template);
            Assert.NotNull(speech!.GetCustomAttribute<HttpPostAttribute>());
            Assert.Equal("audio/speech", speech.GetCustomAttribute<HttpPostAttribute>()!.Template);
        }

        // --- HTTP Integration Tests ---

        [Fact]
        public async Task Http_NoKeysConfigured_DirectLoopbackSucceeds_AndProxyHeadersReturn403WithoutSynthesis()
        {
            await using var host = await TempOpenAIWebHost.StartAsync(
                new TTSConfig(),
                new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "false",
                    ["RateLimiting:TrustForwardedHeaders"] = "true",
                    ["RateLimiting:KnownProxies:0"] = "127.0.0.1"
                });

            // Proxy-forwarded requests to all /v1/* endpoints fail closed with 403 before model binding, synthesis, or ffmpeg.
            var proxyHeaders = new (string Name, string Value)[]
            {
                ("X-Forwarded-For", "127.0.0.1"),
                ("Forwarded", "for=203.0.113.10"),
                ("X-Real-IP", "203.0.113.10"),
                ("X-Original-For", "203.0.113.10:12345"),
                ("X-Original-Proto", "https")
            };

            var routes = new (HttpMethod Method, string Path, string? Body)[]
            {
                (HttpMethod.Get, "/v1/models", null),
                (HttpMethod.Get, "/v1/models/astra-tts", null),
                (HttpMethod.Post, "/v1/audio/speech", "{\"model\":\"tts-1\",\"input\":\"hello\",\"voice\":\"alloy\",\"response_format\":\"mp3\"}")
            };

            foreach (var (headerName, headerValue) in proxyHeaders)
            {
                foreach (var (method, path, body) in routes)
                {
                    using var req = new HttpRequestMessage(method, path);
                    req.Headers.Add(headerName, headerValue);
                    if (body != null)
                        req.Content = new StringContent(body, Encoding.UTF8, "application/json");

                    var resp = await host.Client.SendAsync(req);

                    Assert.Equal(HttpStatusCode.Forbidden, resp.StatusCode);
                    Assert.False(resp.Headers.WwwAuthenticate.Any());

                    using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
                    var error = doc.RootElement.GetProperty("error");
                    Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
                    Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
                    Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
                    Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
                }
            }

            Assert.Equal(0, host.Engine.PredictStreamCalls);

            // Direct loopback requests succeed.
            Assert.Equal(HttpStatusCode.OK, (await host.Client.GetAsync("/v1/models")).StatusCode);
            Assert.Equal(HttpStatusCode.OK, (await host.Client.GetAsync("/v1/models/astra-tts")).StatusCode);

            using var speechReq = new HttpRequestMessage(HttpMethod.Post, "/v1/audio/speech")
            {
                Content = new StringContent(
                    "{\"model\":\"tts-1\",\"input\":\"hello\",\"voice\":\"alloy\",\"response_format\":\"wav\"}",
                    Encoding.UTF8,
                    "application/json")
            };
            var speechResp = await host.Client.SendAsync(speechReq);
            Assert.Equal(HttpStatusCode.OK, speechResp.StatusCode);
            Assert.True(host.Engine.PredictStreamCalls > 0);
        }

        [Fact]
        public async Task Http_TtsApiKeyFallback_ProtectsAllOpenAIEndpoints_AndHealthzStaysPublic()
        {
            await using var host = await TempOpenAIWebHost.StartAsync(
                new TTSConfig
                {
                    TtsApiKey = "tts-fallback-key",
                    AdminApiKey = "admin-key",
                    EnableAdminEndpoints = true
                },
                new Dictionary<string, string?> { ["RateLimiting:Enabled"] = "false" });

            var routes = new (HttpMethod Method, string Path, string? Body)[]
            {
                (HttpMethod.Get, "/v1/models", null),
                (HttpMethod.Get, "/v1/models/astra-tts", null),
                (HttpMethod.Post, "/v1/audio/speech", "{invalid-json")
            };

            foreach (var (method, path, body) in routes)
            {
                using var req = new HttpRequestMessage(method, path);
                if (body != null)
                    req.Content = new StringContent(body, Encoding.UTF8, "application/json");

                var resp = await host.Client.SendAsync(req);

                Assert.Equal(HttpStatusCode.Unauthorized, resp.StatusCode);
                Assert.Equal("Bearer", resp.Headers.WwwAuthenticate.ToString());

                using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
                var error = doc.RootElement.GetProperty("error");
                Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
                Assert.Equal("invalid_api_key", error.GetProperty("code").GetString());
                Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            }

            // /healthz remains unauthenticated.
            Assert.Equal(HttpStatusCode.OK, (await host.Client.GetAsync("/healthz")).StatusCode);

            // TtsApiKey works via Bearer on /v1/audio/speech.
            using (var speechReq = new HttpRequestMessage(HttpMethod.Post, "/v1/audio/speech")
            {
                Content = new StringContent(
                    "{\"model\":\"tts-1\",\"input\":\"hello\",\"voice\":\"alloy\",\"response_format\":\"wav\"}",
                    Encoding.UTF8,
                    "application/json")
            })
            {
                speechReq.Headers.Add("Authorization", "Bearer tts-fallback-key");
                var resp = await host.Client.SendAsync(speechReq);
                Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            }

            // AdminApiKey works via X-Admin-Key on /v1/models.
            using (var modelsReq = new HttpRequestMessage(HttpMethod.Get, "/v1/models"))
            {
                modelsReq.Headers.Add("X-Admin-Key", "admin-key");
                var resp = await host.Client.SendAsync(modelsReq);
                Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            }
        }

        [Fact]
        public async Task Http_DedicatedOpenAIApiKey_RejectsTtsApiKey_AndAcceptsOpenAIKey()
        {
            await using var host = await TempOpenAIWebHost.StartAsync(
                new TTSConfig
                {
                    OpenAIApiKey = "openai-only-key",
                    TtsApiKey = "tts-only-key",
                    EnableAdminEndpoints = false,
                    AdminApiKey = "disabled-admin-key"
                },
                new Dictionary<string, string?> { ["RateLimiting:Enabled"] = "false" });

            using (var ttsKeyReq = new HttpRequestMessage(HttpMethod.Get, "/v1/models"))
            {
                ttsKeyReq.Headers.Add("Authorization", "Bearer tts-only-key");
                var resp = await host.Client.SendAsync(ttsKeyReq);
                Assert.Equal(HttpStatusCode.Unauthorized, resp.StatusCode);
            }

            using (var disabledAdminReq = new HttpRequestMessage(HttpMethod.Get, "/v1/models"))
            {
                disabledAdminReq.Headers.Add("X-Admin-Key", "disabled-admin-key");
                var resp = await host.Client.SendAsync(disabledAdminReq);
                Assert.Equal(HttpStatusCode.Unauthorized, resp.StatusCode);
            }

            using (var validReq = new HttpRequestMessage(HttpMethod.Get, "/v1/models/astra-tts"))
            {
                validReq.Headers.Add("Authorization", "Bearer openai-only-key");
                var resp = await host.Client.SendAsync(validReq);
                Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            }
        }

        private sealed class CountingLogger : ILogger<OpenAIApiKeyGuard>
        {
            public int WarningCount;
            public List<string> WarningMessages { get; } = new();

            public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

            public bool IsEnabled(LogLevel logLevel) => true;

            public void Log<TState>(
                LogLevel logLevel,
                EventId eventId,
                TState state,
                Exception? exception,
                Func<TState, Exception?, string> formatter)
            {
                if (logLevel == LogLevel.Warning)
                {
                    WarningCount++;
                    WarningMessages.Add(formatter(state, exception));
                }
            }
        }
    }
}

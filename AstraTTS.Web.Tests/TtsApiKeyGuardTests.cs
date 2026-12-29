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
    public class TtsApiKeyGuardTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            public int SamplingRate => 32000;
            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = new float[32], TokenCount = 1, SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new float[32];
            }

            public void Dispose() { }
        }

        private sealed class CountingLogger : ILogger<TtsApiKeyGuard>
        {
            public int WarningCount;
            public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
            public bool IsEnabled(LogLevel logLevel) => true;

            public void Log<TState>(
                LogLevel logLevel,
                EventId eventId,
                TState state,
                Exception? exception,
                Func<TState, Exception?, string> formatter)
            {
                if (logLevel == LogLevel.Warning) WarningCount++;
            }
        }

        private sealed class TempWebHost : IAsyncDisposable
        {
            private readonly WebApplication _app;
            private readonly AstraTtsSdk _sdk;
            private readonly string _root;

            public HttpClient Client { get; }
            public AstraTtsSdk Sdk => _sdk;

            private TempWebHost(WebApplication app, AstraTtsSdk sdk, string root, Uri baseAddress)
            {
                _app = app;
                _sdk = sdk;
                _root = root;
                Client = new HttpClient { BaseAddress = baseAddress };
            }

            public static async Task<TempWebHost> StartAsync(
                TTSConfig? ttsConfig = null,
                Dictionary<string, string?>? configOverrides = null,
                bool initializeSdk = false,
                Action<IApplicationBuilder>? configurePreForwarding = null)
            {
                var root = Path.Combine(Path.GetTempPath(), "astratts-tts-guard-" + Guid.NewGuid().ToString("N"));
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

                var sdk = new AstraTtsSdk(cfg, _ => new FakeEngine());
                if (initializeSdk)
                {
                    await sdk.InitializeAsync();
                }

                var builder = WebApplication.CreateBuilder(new WebApplicationOptions
                {
                    EnvironmentName = Environments.Production,
                    ApplicationName = typeof(TtsController).Assembly.GetName().Name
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
                    .AddApplicationPart(typeof(TtsController).Assembly);

                builder.Services.AddAstraRateLimiting(builder.Configuration);
                builder.Services.AddAstraForwardedHeaders(builder.Configuration);

                var app = builder.Build();
                app.UseMiddleware<TtsExceptionMiddleware>();
                configurePreForwarding?.Invoke(app);
                app.UseAstraForwardedHeaders();
                app.UseRateLimiter();
                app.MapControllers();

                await app.StartAsync();

                var server = app.Services.GetRequiredService<IServer>();
                var address = server.Features.Get<IServerAddressesFeature>()!.Addresses.First();
                return new TempWebHost(app, sdk, root, new Uri(address));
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

        private static (TtsApiKeyGuard Guard, AstraTtsSdk Sdk) CreateGuard(
            string? ttsKey = null,
            string? openAiKey = null,
            string? adminKey = null,
            bool enableAdmin = true,
            ILogger<TtsApiKeyGuard>? logger = null)
        {
            var config = new TTSConfig
            {
                TtsApiKey = ttsKey,
                OpenAIApiKey = openAiKey,
                AdminApiKey = adminKey,
                EnableAdminEndpoints = enableAdmin
            };
            var sdk = new AstraTtsSdk(config);
            var guard = new TtsApiKeyGuard(sdk, logger ?? NullLogger<TtsApiKeyGuard>.Instance);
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
            TtsApiKeyGuard guard,
            DefaultHttpContext httpContext)
        {
            httpContext.RequestServices = new ServiceCollection()
                .AddSingleton(guard)
                .BuildServiceProvider();
            var actionContext = new ActionContext(httpContext, new RouteData(), new ActionDescriptor());
            return new AuthorizationFilterContext(actionContext, new List<IFilterMetadata>());
        }

        // --- Unit Tests: Key Resolution & Loopback Fallback ---

        [Fact]
        public void NoKeysConfigured_DirectLoopback_AllowsAndLogsWarningOnce()
        {
            var logger = new CountingLogger();
            var (guard, sdk) = CreateGuard(logger: logger);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(remoteIp: IPAddress.Loopback)));
            Assert.Null(guard.Authorize(CreateContext(remoteIp: IPAddress.IPv6Loopback)));
            Assert.Equal(1, logger.WarningCount);
        }

        [Theory]
        [InlineData("192.168.1.10")]
        [InlineData("203.0.113.50")]
        [InlineData("2001:db8::1")]
        public void NoKeysConfigured_NonLoopback_Returns403(string ipText)
        {
            var (guard, sdk) = CreateGuard();
            using var _ = sdk;

            var failure = guard.Authorize(CreateContext(remoteIp: IPAddress.Parse(ipText)));
            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Theory]
        [InlineData("X-Forwarded-For", "127.0.0.1")]
        [InlineData("Forwarded", "for=203.0.113.10")]
        [InlineData("X-Real-IP", "203.0.113.10")]
        public void NoKeysConfigured_ProxyForwardedLoopback_Returns403(string headerName, string headerValue)
        {
            var (guard, sdk) = CreateGuard();
            using var _ = sdk;

            var failure = guard.Authorize(CreateContext(
                r => r.Headers[headerName] = headerValue,
                remoteIp: IPAddress.Loopback));

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Theory]
        [InlineData("Authorization", "Bearer tts-key")]
        [InlineData("Authorization", "bearer   tts-key  ")]
        [InlineData("X-Api-Key", "tts-key")]
        [InlineData("X-Api-Key", "  tts-key  ")]
        [InlineData("X-Admin-Key", "tts-key")]
        public void TtsApiKeyConfigured_AcceptsAllThreeHeaders(string headerName, string headerValue)
        {
            var (guard, sdk) = CreateGuard(ttsKey: "tts-key");
            using var _ = sdk;

            var ctx = CreateContext(r => r.Headers[headerName] = headerValue);
            Assert.Null(guard.Authorize(ctx));
        }

        [Fact]
        public void TtsApiKeySet_DoesNotAcceptOpenAIApiKeyFallback_ButAcceptsAdminApiKeyWhenEnabled()
        {
            var (guard, sdk) = CreateGuard(
                ttsKey: "tts-secret",
                openAiKey: "openai-secret",
                adminKey: "admin-secret",
                enableAdmin: true);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Api-Key"] = "tts-secret")));
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Admin-Key"] = "admin-secret")));

            var openAiAttempt = guard.Authorize(CreateContext(r => r.Headers["X-Api-Key"] = "openai-secret"));
            Assert.NotNull(openAiAttempt);
            Assert.Equal(StatusCodes.Status401Unauthorized, openAiAttempt!.Value.StatusCode);
        }

        [Fact]
        public void TtsApiKeyEmpty_FallsBackToOpenAIApiKey_AndAcceptsAdminApiKeyWhenEnabled()
        {
            var (guard, sdk) = CreateGuard(
                ttsKey: null,
                openAiKey: "openai-secret",
                adminKey: "admin-secret",
                enableAdmin: true);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(r => r.Headers.Authorization = "Bearer openai-secret")));
            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Admin-Key"] = "admin-secret")));

            var missing = guard.Authorize(CreateContext());
            Assert.NotNull(missing);
            Assert.Equal(StatusCodes.Status401Unauthorized, missing!.Value.StatusCode);
        }

        [Fact]
        public void AdminEndpointsDisabled_RejectsAdminApiKey()
        {
            var (guard, sdk) = CreateGuard(
                ttsKey: "tts-secret",
                adminKey: "admin-secret",
                enableAdmin: false);
            using var _ = sdk;

            var attempt = guard.Authorize(CreateContext(r => r.Headers["X-Admin-Key"] = "admin-secret"));
            Assert.NotNull(attempt);
            Assert.Equal(StatusCodes.Status401Unauthorized, attempt!.Value.StatusCode);
        }

        [Fact]
        public void DynamicConfigUpdate_AppliesImmediatelyPerRequest()
        {
            var (guard, sdk) = CreateGuard(ttsKey: null);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext(remoteIp: IPAddress.Loopback)));

            sdk.Config.TtsApiKey = "rotated-key";

            var unauth = guard.Authorize(CreateContext(remoteIp: IPAddress.Loopback));
            Assert.NotNull(unauth);
            Assert.Equal(StatusCodes.Status401Unauthorized, unauth!.Value.StatusCode);

            Assert.Null(guard.Authorize(CreateContext(r => r.Headers["X-Api-Key"] = "rotated-key")));
        }

        [Fact]
        public void Filter_401Response_SetsWWWAuthenticateAndNativeErrorEnvelope()
        {
            var (guard, sdk) = CreateGuard(ttsKey: "tts-secret");
            using var _ = sdk;

            var httpContext = CreateContext();
            var filterContext = CreateFilterContext(guard, httpContext);

            new TtsApiKeyAttribute().OnAuthorization(filterContext);

            var result = Assert.IsType<ObjectResult>(filterContext.Result);
            Assert.Equal(StatusCodes.Status401Unauthorized, result.StatusCode);
            Assert.Equal("Bearer", httpContext.Response.Headers.WWWAuthenticate.ToString());

            var json = JsonSerializer.Serialize(result.Value);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            Assert.False(root.GetProperty("success").GetBoolean());
            Assert.False(string.IsNullOrWhiteSpace(root.GetProperty("error").GetString()));
            Assert.False(string.IsNullOrWhiteSpace(root.GetProperty("message").GetString()));
        }

        // --- Reflection Tests: Attribute Coverage ---

        [Fact]
        public void AllNativeSynthesisAndDiscoveryEndpoints_HaveTtsApiKeyAttribute_AndGetStreamDoesNot()
        {
            var ttsMethods = new[]
            {
                nameof(TtsController.Predict),
                nameof(TtsController.PredictBatch),
                nameof(TtsController.PredictBatchStream),
                nameof(TtsController.PredictStream),
                nameof(TtsController.CreateStreamSession),
                nameof(TtsController.GetAvatars),
                nameof(TtsController.GetAvatar),
                nameof(TtsController.GetAvatarReferences),
                nameof(TtsController.GetInfo),
                nameof(TtsController.GetStatus)
            };

            foreach (var name in ttsMethods)
            {
                var method = typeof(TtsController).GetMethod(name, BindingFlags.Public | BindingFlags.Instance);
                Assert.NotNull(method);
                Assert.NotNull(method!.GetCustomAttribute<TtsApiKeyAttribute>());
            }

            var getStream = typeof(TtsController).GetMethod(nameof(TtsController.GetStream), BindingFlags.Public | BindingFlags.Instance);
            Assert.NotNull(getStream);
            Assert.Null(getStream!.GetCustomAttribute<TtsApiKeyAttribute>());

            var modelMethods = new[]
            {
                nameof(ModelsController.GetModels),
                nameof(ModelsController.GetModel),
                nameof(ModelsController.GetCurrent)
            };

            foreach (var name in modelMethods)
            {
                var method = typeof(ModelsController).GetMethod(name, BindingFlags.Public | BindingFlags.Instance);
                Assert.NotNull(method);
                Assert.NotNull(method!.GetCustomAttribute<TtsApiKeyAttribute>());
            }
        }

        // --- HTTP Integration Tests ---

        [Fact]
        public async Task OpenAIApiKeyFallback_RejectsAll13NativeEndpointsWith401_AndAllowsValidKeys()
        {
            await using var host = await TempWebHost.StartAsync(
                new TTSConfig
                {
                    OpenAIApiKey = "openai-fallback-key",
                    AdminApiKey = "admin-webui-key",
                    EnableAdminEndpoints = true
                },
                new Dictionary<string, string?> { ["RateLimiting:Enabled"] = "false" },
                initializeSdk: true);

            var routes = new (HttpMethod Method, string Path, string? Body)[]
            {
                (HttpMethod.Post, "/api/tts/predict", "{invalid-json"),
                (HttpMethod.Post, "/api/tts/batch", "{invalid-json"),
                (HttpMethod.Post, "/api/tts/batch/stream", "{invalid-json"),
                (HttpMethod.Get, "/api/tts/predict-stream?text=hi", null),
                (HttpMethod.Post, "/api/tts/stream/create", "{invalid-json"),
                (HttpMethod.Get, "/api/tts/avatars", null),
                (HttpMethod.Get, "/api/tts/avatars/default", null),
                (HttpMethod.Get, "/api/tts/avatars/default/refs", null),
                (HttpMethod.Get, "/api/tts/info", null),
                (HttpMethod.Get, "/api/tts/status", null),
                (HttpMethod.Get, "/api/tts/models", null),
                (HttpMethod.Get, "/api/tts/models/default", null),
                (HttpMethod.Get, "/api/tts/models/current", null)
            };

            foreach (var (method, path, body) in routes)
            {
                using var req = new HttpRequestMessage(method, path);
                if (body != null) req.Content = new StringContent(body, Encoding.UTF8, "application/json");
                var resp = await host.Client.SendAsync(req);

                Assert.Equal(HttpStatusCode.Unauthorized, resp.StatusCode);
                Assert.Equal("Bearer", resp.Headers.WwwAuthenticate.ToString());

                using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
                Assert.False(doc.RootElement.GetProperty("success").GetBoolean());
                Assert.False(string.IsNullOrWhiteSpace(doc.RootElement.GetProperty("error").GetString()));
                Assert.False(string.IsNullOrWhiteSpace(doc.RootElement.GetProperty("message").GetString()));
            }

            // Health probes remain unauthenticated
            Assert.Equal(HttpStatusCode.OK, (await host.Client.GetAsync("/healthz")).StatusCode);

            // AdminApiKey via X-Admin-Key works on native discovery & synthesis
            using (var infoReq = new HttpRequestMessage(HttpMethod.Get, "/api/tts/info"))
            {
                infoReq.Headers.Add("X-Admin-Key", "admin-webui-key");
                var infoResp = await host.Client.SendAsync(infoReq);
                Assert.Equal(HttpStatusCode.OK, infoResp.StatusCode);
            }

            // OpenAIApiKey fallback via Authorization: Bearer works on synthesis
            using (var predictReq = new HttpRequestMessage(HttpMethod.Post, "/api/tts/predict")
            {
                Content = new StringContent("{\"text\":\"hello\"}", Encoding.UTF8, "application/json")
            })
            {
                predictReq.Headers.Add("Authorization", "Bearer openai-fallback-key");
                var predictResp = await host.Client.SendAsync(predictReq);
                Assert.Equal(HttpStatusCode.OK, predictResp.StatusCode);
            }
        }

        [Fact]
        public async Task StreamCreate_RequiresApiKey_AndGetStreamAcceptsOneTimeCapabilityTokenWithoutApiKey()
        {
            await using var host = await TempWebHost.StartAsync(
                new TTSConfig { TtsApiKey = "stream-tts-key" },
                new Dictionary<string, string?> { ["RateLimiting:Enabled"] = "false" },
                initializeSdk: true);

            // Unauthenticated stream/create -> 401
            using (var unauthCreate = new HttpRequestMessage(HttpMethod.Post, "/api/tts/stream/create")
            {
                Content = new StringContent("{\"text\":\"hello\"}", Encoding.UTF8, "application/json")
            })
            {
                var resp = await host.Client.SendAsync(unauthCreate);
                Assert.Equal(HttpStatusCode.Unauthorized, resp.StatusCode);
            }

            // Authenticated stream/create -> 200 with sessionId + sessionToken
            string sessionId;
            string sessionToken;
            using (var authCreate = new HttpRequestMessage(HttpMethod.Post, "/api/tts/stream/create")
            {
                Content = new StringContent("{\"text\":\"hello\"}", Encoding.UTF8, "application/json")
            })
            {
                authCreate.Headers.Add("X-Api-Key", "stream-tts-key");
                var resp = await host.Client.SendAsync(authCreate);
                Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
                using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
                sessionId = doc.RootElement.GetProperty("sessionId").GetString()!;
                sessionToken = doc.RootElement.GetProperty("sessionToken").GetString()!;
            }

            // GET /api/tts/stream/{sessionId} works with only X-Stream-Token (no API key)
            using (var getStream = new HttpRequestMessage(HttpMethod.Get, $"/api/tts/stream/{sessionId}"))
            {
                getStream.Headers.Add("X-Stream-Token", sessionToken);
                var resp = await host.Client.SendAsync(getStream);
                Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            }
        }

        [Fact]
        public async Task NoKeysConfigured_ProxyForwardedReturns403_DirectLoopbackSucceeds()
        {
            await using var host = await TempWebHost.StartAsync(
                new TTSConfig(),
                new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "false",
                    ["RateLimiting:TrustForwardedHeaders"] = "true",
                    ["RateLimiting:KnownProxies:0"] = "127.0.0.1"
                },
                initializeSdk: true);

            // Direct loopback succeeds
            var loopbackResp = await host.Client.GetAsync("/api/tts/info");
            Assert.Equal(HttpStatusCode.OK, loopbackResp.StatusCode);

            // Proxy-forwarded fails closed with 403
            using var proxiedReq = new HttpRequestMessage(HttpMethod.Get, "/api/tts/info");
            proxiedReq.Headers.Add("X-Forwarded-For", "127.0.0.1");
            var proxiedResp = await host.Client.SendAsync(proxiedReq);
            Assert.Equal(HttpStatusCode.Forbidden, proxiedResp.StatusCode);
        }

        [Fact]
        public async Task BatchRateLimiting_ConsumesProportionalPermits_ForBatchAndBatchStream()
        {
            await using var host = await TempWebHost.StartAsync(
                new TTSConfig { TtsApiKey = "batch-key" },
                new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "true",
                    ["RateLimiting:PermitLimit"] = "5",
                    ["RateLimiting:WindowSeconds"] = "60",
                    ["RateLimiting:QueueLimit"] = "0"
                },
                initializeSdk: true);

            async Task<HttpResponseMessage> PostBatchAsync(string path, int itemCount)
            {
                var items = Enumerable.Range(0, itemCount).Select(i => new { text = $"item {i}" }).ToArray();
                var json = JsonSerializer.Serialize(new { items });
                using var req = new HttpRequestMessage(HttpMethod.Post, path)
                {
                    Content = new StringContent(json, Encoding.UTF8, "application/json")
                };
                req.Headers.Add("X-Api-Key", "batch-key");
                return await host.Client.SendAsync(req);
            }

            // 1. Batch of 3 items consumes 3 of 5 permits -> 200 OK (2 remaining)
            var first = await PostBatchAsync("/api/tts/batch", 3);
            Assert.Equal(HttpStatusCode.OK, first.StatusCode);

            // 2. Batch stream of 3 items needs 3 permits (1 middleware + 2 extra), only 2 remaining -> 429
            var second = await PostBatchAsync("/api/tts/batch/stream", 3);
            Assert.Equal(HttpStatusCode.TooManyRequests, second.StatusCode);
            Assert.True(second.Headers.TryGetValues("Retry-After", out _));

            // 3. Batch stream of 1 item consumes the final remaining permit -> 200 OK (0 remaining)
            var third = await PostBatchAsync("/api/tts/batch/stream", 1);
            Assert.Equal(HttpStatusCode.OK, third.StatusCode);

            // 4. Next single predict is rejected by middleware -> 429
            using var predictReq = new HttpRequestMessage(HttpMethod.Post, "/api/tts/predict")
            {
                Content = new StringContent("{\"text\":\"hello\"}", Encoding.UTF8, "application/json")
            };
            predictReq.Headers.Add("X-Api-Key", "batch-key");
            var fourth = await host.Client.SendAsync(predictReq);
            Assert.Equal(HttpStatusCode.TooManyRequests, fourth.StatusCode);
        }

        [Fact]
        public async Task BatchRateLimiting_BatchLargerThanPermitLimit_Returns429Cleanly()
        {
            await using var host = await TempWebHost.StartAsync(
                new TTSConfig { TtsApiKey = "batch-key" },
                new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "true",
                    ["RateLimiting:PermitLimit"] = "3",
                    ["RateLimiting:WindowSeconds"] = "60",
                    ["RateLimiting:QueueLimit"] = "0"
                },
                initializeSdk: true);

            var items = Enumerable.Range(0, 5).Select(i => new { text = $"item {i}" }).ToArray();
            var json = JsonSerializer.Serialize(new { items });
            using var req = new HttpRequestMessage(HttpMethod.Post, "/api/tts/batch")
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json")
            };
            req.Headers.Add("X-Api-Key", "batch-key");

            var resp = await host.Client.SendAsync(req);
            Assert.Equal(HttpStatusCode.TooManyRequests, resp.StatusCode);
            Assert.True(resp.Headers.TryGetValues("Retry-After", out _));

            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
            Assert.False(doc.RootElement.GetProperty("success").GetBoolean());
            Assert.Equal("RateLimitExceeded", doc.RootElement.GetProperty("type").GetString());
        }
    }
}

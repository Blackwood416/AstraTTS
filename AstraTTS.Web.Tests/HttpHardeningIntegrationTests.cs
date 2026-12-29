using System.Collections.Concurrent;
using System.Net;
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
using Microsoft.AspNetCore.HttpOverrides;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace AstraTTS.Web.Tests
{
    public class HttpHardeningIntegrationTests
    {
        private sealed class TestWebHost : IAsyncDisposable
        {
            private readonly WebApplication _app;
            private readonly AstraTtsSdk _sdk;
            public HttpClient Client { get; }
            public Uri BaseAddress { get; }
            public IServiceProvider Services => _app.Services;

            private TestWebHost(WebApplication app, AstraTtsSdk sdk, Uri baseAddress)
            {
                _app = app;
                _sdk = sdk;
                BaseAddress = baseAddress;
                Client = new HttpClient { BaseAddress = baseAddress };
            }

            public static async Task<TestWebHost> StartAsync(
                string environmentName,
                Dictionary<string, string?>? configOverrides = null,
                TTSConfig? ttsConfig = null,
                Action<IApplicationBuilder>? configurePreForwarding = null,
                ILoggerProvider? loggerProvider = null)
            {
                var builder = WebApplication.CreateBuilder(new WebApplicationOptions
                {
                    EnvironmentName = environmentName,
                    ApplicationName = typeof(HealthController).Assembly.GetName().Name
                });

                builder.WebHost.UseUrls("http://127.0.0.1:0");

                if (loggerProvider != null)
                {
                    builder.Logging.AddProvider(loggerProvider);
                }

                if (configOverrides != null)
                {
                    builder.Configuration.AddInMemoryCollection(configOverrides);
                }

                builder.WebHost.ConfigureAstraKestrelLimits(builder.Configuration);

                var sdk = new AstraTtsSdk(ttsConfig ?? new TTSConfig());
                builder.Services.AddSingleton(sdk);
                builder.Services.AddSingleton<StreamSessionManager>();
                builder.Services.AddSingleton<AdminEndpointGuard>();
                builder.Services.AddSingleton<OpenAIApiKeyGuard>();
                builder.Services.AddSingleton<TtsApiKeyGuard>();

                builder.Services.AddControllers()
                    .ConfigureAstraOpenAIModelValidation()
                    .AddApplicationPart(typeof(HealthController).Assembly);

                builder.Services.AddAstraRateLimiting(builder.Configuration);
                builder.Services.AddAstraForwardedHeaders(builder.Configuration);
                builder.Services.AddAstraApiDocs(builder.Environment, builder.Configuration);

                var app = builder.Build();

                app.UseMiddleware<TtsExceptionMiddleware>();
                configurePreForwarding?.Invoke(app);
                app.UseAstraForwardedHeaders();
                app.UseRateLimiter();
                app.MapAstraApiDocs();
                app.MapControllers();

                await app.StartAsync();

                var server = app.Services.GetRequiredService<IServer>();
                var address = server.Features.Get<IServerAddressesFeature>()!.Addresses.First();
                return new TestWebHost(app, sdk, new Uri(address));
            }

            public async ValueTask DisposeAsync()
            {
                Client.Dispose();
                await _app.StopAsync();
                await _app.DisposeAsync();
                _sdk.Dispose();
            }
        }

        [Fact]
        public async Task ApiDocs_InProductionByDefault_Return404()
        {
            await using var host = await TestWebHost.StartAsync(Environments.Production);

            var openApiResponse = await host.Client.GetAsync("/openapi/v1.json");
            var scalarResponse = await host.Client.GetAsync("/scalar/v1");
            var scalarRootResponse = await host.Client.GetAsync("/scalar");

            Assert.Equal(HttpStatusCode.NotFound, openApiResponse.StatusCode);
            Assert.Equal(HttpStatusCode.NotFound, scalarResponse.StatusCode);
            Assert.Equal(HttpStatusCode.NotFound, scalarRootResponse.StatusCode);
        }

        [Fact]
        public async Task ApiDocs_InDevelopment_Return200()
        {
            await using var host = await TestWebHost.StartAsync(Environments.Development);

            var openApiResponse = await host.Client.GetAsync("/openapi/v1.json");
            var scalarResponse = await host.Client.GetAsync("/scalar/v1");

            Assert.Equal(HttpStatusCode.OK, openApiResponse.StatusCode);
            Assert.Equal(HttpStatusCode.OK, scalarResponse.StatusCode);
        }

        [Fact]
        public async Task ApiDocs_InProductionWithOptInFlag_Return200()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["Security:EnableApiDocs"] = "true"
                });

            var openApiResponse = await host.Client.GetAsync("/openapi/v1.json");
            var scalarResponse = await host.Client.GetAsync("/scalar/v1");

            Assert.Equal(HttpStatusCode.OK, openApiResponse.StatusCode);
            Assert.Equal(HttpStatusCode.OK, scalarResponse.StatusCode);
        }

        [Fact]
        public async Task RequestBodyExceedingConfiguredLimit_Returns413()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["Kestrel:Limits:MaxRequestBodySize"] = "256",
                    ["RateLimiting:Enabled"] = "false"
                });

            var oversizedText = new string('a', 1024);
            var json = $"{{\"text\":\"{oversizedText}\"}}";
            using var content = new StringContent(json, Encoding.UTF8, "application/json");

            var response = await host.Client.PostAsync("/api/tts/predict", content);

            Assert.Equal(HttpStatusCode.RequestEntityTooLarge, response.StatusCode);
        }

        [Fact]
        public async Task RequestBodyExceedingConfiguredLimit_OnOpenAISpeech_Returns413OpenAIEnvelope()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["Kestrel:Limits:MaxRequestBodySize"] = "256",
                    ["RateLimiting:Enabled"] = "false"
                });

            var oversizedInput = new string('a', 1024);
            var json = $"{{\"input\":\"{oversizedInput}\",\"response_format\":\"wav\"}}";
            using var content = new StringContent(json, Encoding.UTF8, "application/json");

            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.RequestEntityTooLarge, response.StatusCode);
            using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
            var root = doc.RootElement;
            Assert.False(root.TryGetProperty("success", out _));
            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
        }

        [Fact]
        public async Task RateLimiting_OnOpenAISpeech_Returns429OpenAIEnvelopeWithRetryAfter()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "true",
                    ["RateLimiting:PermitLimit"] = "1",
                    ["RateLimiting:WindowSeconds"] = "60",
                    ["RateLimiting:QueueLimit"] = "0"
                });

            using (var firstContent = new StringContent("{\"input\":\"\"}", Encoding.UTF8, "application/json"))
            {
                var first = await host.Client.PostAsync("/v1/audio/speech", firstContent);
                Assert.Equal(HttpStatusCode.BadRequest, first.StatusCode);
            }

            using (var secondContent = new StringContent("{\"input\":\"\"}", Encoding.UTF8, "application/json"))
            {
                var openAiResponse = await host.Client.PostAsync("/v1/audio/speech", secondContent);
                Assert.Equal(HttpStatusCode.TooManyRequests, openAiResponse.StatusCode);
                Assert.True(openAiResponse.Headers.TryGetValues("Retry-After", out var retryValues));
                Assert.Contains(retryValues, v => int.TryParse(v, out int sec) && sec > 0);

                using var doc = JsonDocument.Parse(await openAiResponse.Content.ReadAsStringAsync());
                var root = doc.RootElement;
                Assert.False(root.TryGetProperty("success", out _));
                var error = root.GetProperty("error");
                Assert.Equal("rate_limit_error", error.GetProperty("type").GetString());
                Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
                Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
                Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
            }

            // Legacy /api/tts/predict must preserve its existing 429 schema.
            using (var legacyContent = new StringContent("{\"text\":\"\"}", Encoding.UTF8, "application/json"))
            {
                var legacyResponse = await host.Client.PostAsync("/api/tts/predict", legacyContent);
                Assert.Equal(HttpStatusCode.TooManyRequests, legacyResponse.StatusCode);

                using var doc = JsonDocument.Parse(await legacyResponse.Content.ReadAsStringAsync());
                var root = doc.RootElement;
                Assert.False(root.GetProperty("success").GetBoolean());
                Assert.Equal("RateLimitExceeded", root.GetProperty("type").GetString());
                Assert.False(root.TryGetProperty("error", out _));
            }
        }

        [Fact]
        public async Task RateLimiting_ThrottlesSynthesisEndpoints_AndExemptsHealthEndpoints()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "true",
                    ["RateLimiting:PermitLimit"] = "2",
                    ["RateLimiting:WindowSeconds"] = "60",
                    ["RateLimiting:QueueLimit"] = "0"
                });

            // Empty text triggers fast 400 validation without needing loaded TTS models,
            // while still exercising the synthesis endpoint rate limiter.
            async Task<HttpResponseMessage> PostPredictAsync()
            {
                using var content = new StringContent("{\"text\":\"\"}", Encoding.UTF8, "application/json");
                return await host.Client.PostAsync("/api/tts/predict", content);
            }

            var first = await PostPredictAsync();
            var second = await PostPredictAsync();
            var third = await PostPredictAsync();

            Assert.Equal(HttpStatusCode.BadRequest, first.StatusCode);
            Assert.Equal(HttpStatusCode.BadRequest, second.StatusCode);
            Assert.Equal(HttpStatusCode.TooManyRequests, third.StatusCode);

            using (var openAiContent = new StringContent("{\"input\":\"\"}", Encoding.UTF8, "application/json"))
            {
                var openAiResponse = await host.Client.PostAsync("/v1/audio/speech", openAiContent);
                Assert.Equal(HttpStatusCode.TooManyRequests, openAiResponse.StatusCode);
            }

            // /healthz and /readyz must remain exempt even after the IP's synthesis quota is exhausted.
            for (int i = 0; i < 5; i++)
            {
                var healthz = await host.Client.GetAsync("/healthz");
                var readyz = await host.Client.GetAsync("/readyz");

                Assert.Equal(HttpStatusCode.OK, healthz.StatusCode);
                Assert.Equal(HttpStatusCode.ServiceUnavailable, readyz.StatusCode);
            }
        }

        [Fact]
        public async Task AllowedHosts_RejectsDisallowedHostHeader_AndAllowsMatchingHost()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["AllowedHosts"] = "trusted.example.com"
                });

            using var blockedRequest = new HttpRequestMessage(HttpMethod.Get, "/healthz");
            blockedRequest.Headers.Host = "evil.example.com";
            var blockedResponse = await host.Client.SendAsync(blockedRequest);
            Assert.Equal(HttpStatusCode.BadRequest, blockedResponse.StatusCode);

            using var allowedRequest = new HttpRequestMessage(HttpMethod.Get, "/healthz");
            allowedRequest.Headers.Host = "trusted.example.com";
            var allowedResponse = await host.Client.SendAsync(allowedRequest);
            Assert.Equal(HttpStatusCode.OK, allowedResponse.StatusCode);
        }

        private sealed class CapturingLoggerProvider : ILoggerProvider
        {
            public ConcurrentQueue<(LogLevel Level, string Message)> Entries { get; } = new();

            public ILogger CreateLogger(string categoryName) => new CapturingLogger(Entries);

            public void Dispose() { }

            private sealed class CapturingLogger(ConcurrentQueue<(LogLevel Level, string Message)> entries) : ILogger
            {
                public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

                public bool IsEnabled(LogLevel logLevel) => true;

                public void Log<TState>(
                    LogLevel logLevel,
                    EventId eventId,
                    TState state,
                    Exception? exception,
                    Func<TState, Exception?, string> formatter)
                {
                    entries.Enqueue((logLevel, formatter(state, exception)));
                }
            }
        }

        [Fact]
        public async Task ForwardedHeaders_ForgedLoopbackOnAdminEndpoint_Returns403_WhenKnownProxiesEmpty()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:TrustForwardedHeaders"] = "true"
                },
                new TTSConfig { EnableAdminEndpoints = true, AdminApiKey = null });

            using var request = new HttpRequestMessage(HttpMethod.Get, "/api/tts/config");
            request.Headers.Add("X-Forwarded-For", "127.0.0.1");

            var response = await host.Client.SendAsync(request);

            Assert.Equal(HttpStatusCode.Forbidden, response.StatusCode);
        }

        [Fact]
        public async Task ForwardedHeaders_ForgedLoopbackOnAdminEndpoint_Returns403_WhenPeerIsTrustedProxy()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:TrustForwardedHeaders"] = "true",
                    ["RateLimiting:KnownProxies:0"] = "127.0.0.1"
                },
                new TTSConfig { EnableAdminEndpoints = true, AdminApiKey = null });

            using var request = new HttpRequestMessage(HttpMethod.Get, "/api/tts/config");
            request.Headers.Add("X-Forwarded-For", "127.0.0.1");

            var response = await host.Client.SendAsync(request);

            Assert.Equal(HttpStatusCode.Forbidden, response.StatusCode);
        }

        [Fact]
        public async Task ForwardedHeaders_ForgedLoopbackFromTrustedRemoteProxy_Returns403()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:TrustForwardedHeaders"] = "true",
                    ["RateLimiting:KnownProxies:0"] = "203.0.113.50"
                },
                new TTSConfig { EnableAdminEndpoints = true, AdminApiKey = null },
                configurePreForwarding: app => app.Use(async (context, next) =>
                {
                    context.Connection.RemoteIpAddress = IPAddress.Parse("203.0.113.50");
                    await next();
                }));

            using var request = new HttpRequestMessage(HttpMethod.Get, "/api/tts/config");
            request.Headers.Add("X-Forwarded-For", "127.0.0.1");

            var response = await host.Client.SendAsync(request);

            Assert.Equal(HttpStatusCode.Forbidden, response.StatusCode);
        }

        [Fact]
        public async Task ForwardedHeaders_DirectLoopbackAdminEndpoint_Returns200_WhenAdminApiKeyEmpty()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:TrustForwardedHeaders"] = "true",
                    ["RateLimiting:KnownProxies:0"] = "127.0.0.1"
                },
                new TTSConfig { EnableAdminEndpoints = true, AdminApiKey = null });

            var response = await host.Client.GetAsync("/api/tts/config");

            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        }

        [Fact]
        public async Task ForwardedHeaders_ValidAdminCredentialsThroughTrustedProxy_Return200()
        {
            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:TrustForwardedHeaders"] = "true",
                    ["RateLimiting:KnownProxies:0"] = "127.0.0.1"
                },
                new TTSConfig { EnableAdminEndpoints = true, AdminApiKey = "secret-admin-key" });

            using (var xAdminKeyRequest = new HttpRequestMessage(HttpMethod.Get, "/api/tts/config"))
            {
                xAdminKeyRequest.Headers.Add("X-Forwarded-For", "203.0.113.10");
                xAdminKeyRequest.Headers.Add("X-Admin-Key", "secret-admin-key");
                var response = await host.Client.SendAsync(xAdminKeyRequest);
                Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            }

            using (var bearerRequest = new HttpRequestMessage(HttpMethod.Get, "/api/tts/config"))
            {
                bearerRequest.Headers.Add("X-Forwarded-For", "203.0.113.10");
                bearerRequest.Headers.Add("Authorization", "Bearer secret-admin-key");
                var response = await host.Client.SendAsync(bearerRequest);
                Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            }
        }

        [Fact]
        public async Task ForwardedHeaders_EmptyKnownProxies_RetainsLoopbackDefaultsAndLogsWarning()
        {
            using var loggerProvider = new CapturingLoggerProvider();

            await using var host = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:TrustForwardedHeaders"] = "true"
                },
                new TTSConfig { EnableAdminEndpoints = true, AdminApiKey = null },
                configurePreForwarding: app => app.Use(async (context, next) =>
                {
                    context.Connection.RemoteIpAddress = IPAddress.Parse("203.0.113.50");
                    await next();
                }),
                loggerProvider: loggerProvider);

            var forwardedOptions = host.Services.GetRequiredService<IOptions<ForwardedHeadersOptions>>().Value;
            Assert.NotEmpty(forwardedOptions.KnownProxies);
            Assert.NotEmpty(forwardedOptions.KnownIPNetworks);
            Assert.Contains(
                loggerProvider.Entries,
                entry => entry.Level == LogLevel.Warning
                    && entry.Message.Contains("KnownProxies", StringComparison.OrdinalIgnoreCase));

            using var request = new HttpRequestMessage(HttpMethod.Get, "/api/tts/config");
            request.Headers.Add("X-Forwarded-For", "127.0.0.1");
            var response = await host.Client.SendAsync(request);
            Assert.Equal(HttpStatusCode.Forbidden, response.StatusCode);
        }

        [Fact]
        public async Task ForwardedHeaders_RateLimiting_BucketsByClientIpBehindTrustedProxy_AndIgnoresUntrustedPeers()
        {
            // Trusted proxy: each forwarded client IP gets its own rate-limit bucket.
            const string testTtsKey = "forwarded-rate-limit-test-key";
            await using (var trustedHost = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "true",
                    ["RateLimiting:PermitLimit"] = "1",
                    ["RateLimiting:WindowSeconds"] = "60",
                    ["RateLimiting:QueueLimit"] = "0",
                    ["RateLimiting:TrustForwardedHeaders"] = "true",
                    ["RateLimiting:KnownProxies:0"] = "127.0.0.1"
                },
                new TTSConfig { TtsApiKey = testTtsKey }))
            {
                async Task<HttpResponseMessage> PostPredictWithForwardedForAsync(string clientIp)
                {
                    using var request = new HttpRequestMessage(HttpMethod.Post, "/api/tts/predict")
                    {
                        Content = new StringContent("{\"text\":\"\"}", Encoding.UTF8, "application/json")
                    };
                    request.Headers.Add("X-Forwarded-For", clientIp);
                    request.Headers.Add("X-Api-Key", testTtsKey);
                    return await trustedHost.Client.SendAsync(request);
                }

                var clientAFirst = await PostPredictWithForwardedForAsync("203.0.113.10");
                var clientASecond = await PostPredictWithForwardedForAsync("203.0.113.10");
                var clientBFirst = await PostPredictWithForwardedForAsync("203.0.113.20");

                Assert.Equal(HttpStatusCode.BadRequest, clientAFirst.StatusCode);
                Assert.Equal(HttpStatusCode.TooManyRequests, clientASecond.StatusCode);
                Assert.Equal(HttpStatusCode.BadRequest, clientBFirst.StatusCode);
            }

            // Untrusted peer: connecting peer (127.0.0.1) is not in KnownProxies, so X-Forwarded-For is ignored.
            await using (var untrustedHost = await TestWebHost.StartAsync(
                Environments.Production,
                new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "true",
                    ["RateLimiting:PermitLimit"] = "1",
                    ["RateLimiting:WindowSeconds"] = "60",
                    ["RateLimiting:QueueLimit"] = "0",
                    ["RateLimiting:TrustForwardedHeaders"] = "true",
                    ["RateLimiting:KnownProxies:0"] = "198.51.100.10"
                },
                new TTSConfig { TtsApiKey = testTtsKey }))
            {
                async Task<HttpResponseMessage> PostPredictWithForwardedForAsync(string clientIp)
                {
                    using var request = new HttpRequestMessage(HttpMethod.Post, "/api/tts/predict")
                    {
                        Content = new StringContent("{\"text\":\"\"}", Encoding.UTF8, "application/json")
                    };
                    request.Headers.Add("X-Forwarded-For", clientIp);
                    request.Headers.Add("X-Api-Key", testTtsKey);
                    return await untrustedHost.Client.SendAsync(request);
                }

                var first = await PostPredictWithForwardedForAsync("203.0.113.10");
                var second = await PostPredictWithForwardedForAsync("203.0.113.20");

                Assert.Equal(HttpStatusCode.BadRequest, first.StatusCode);
                Assert.Equal(HttpStatusCode.TooManyRequests, second.StatusCode);
            }
        }
    }
}

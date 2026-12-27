using System.Net;
using System.Text;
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
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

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

            private TestWebHost(WebApplication app, AstraTtsSdk sdk, Uri baseAddress)
            {
                _app = app;
                _sdk = sdk;
                BaseAddress = baseAddress;
                Client = new HttpClient { BaseAddress = baseAddress };
            }

            public static async Task<TestWebHost> StartAsync(
                string environmentName,
                Dictionary<string, string?>? configOverrides = null)
            {
                var builder = WebApplication.CreateBuilder(new WebApplicationOptions
                {
                    EnvironmentName = environmentName,
                    ApplicationName = typeof(HealthController).Assembly.GetName().Name
                });

                builder.WebHost.UseUrls("http://127.0.0.1:0");

                if (configOverrides != null)
                {
                    builder.Configuration.AddInMemoryCollection(configOverrides);
                }

                builder.WebHost.ConfigureAstraKestrelLimits(builder.Configuration);

                var sdk = new AstraTtsSdk(new TTSConfig());
                builder.Services.AddSingleton(sdk);
                builder.Services.AddSingleton<StreamSessionManager>();
                builder.Services.AddSingleton<AdminEndpointGuard>();
                builder.Services.AddSingleton<OpenAIApiKeyGuard>();

                builder.Services.AddControllers()
                    .AddApplicationPart(typeof(HealthController).Assembly);

                builder.Services.AddAstraRateLimiting(builder.Configuration);
                builder.Services.AddAstraApiDocs(builder.Environment, builder.Configuration);

                var app = builder.Build();

                app.UseMiddleware<TtsExceptionMiddleware>();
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
    }
}

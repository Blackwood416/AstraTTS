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
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace AstraTTS.Web.Tests
{
    public class OpenAIAudioHttpIntegrationTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            private readonly Func<string, TtsOptions, Task<TtsResult>> _predict;
            public int SamplingRate => 24000;

            public FakeEngine(Func<string, TtsOptions, Task<TtsResult>>? predict = null)
            {
                _predict = predict ?? ((_, _) => Task.FromResult(new TtsResult
                {
                    Audio = new float[240],
                    TokenCount = 2,
                    SampleRate = SamplingRate
                }));
            }

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public Task<TtsResult> PredictAsync(string text, TtsOptions options) => _predict(text, options);

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return Array.Empty<float>();
            }

            public void Dispose() { }
        }

        private sealed class RecordingLoggerProvider : ILoggerProvider
        {
            public List<(string Category, LogLevel Level, string Message, Exception? Exception)> Entries { get; } = new();
            private readonly object _lock = new();

            public ILogger CreateLogger(string categoryName) => new RecordingLogger(categoryName, this);

            public void Record(string category, LogLevel level, string message, Exception? exception)
            {
                lock (_lock)
                {
                    Entries.Add((category, level, message, exception));
                }
            }

            public void Dispose() { }

            private sealed class RecordingLogger : ILogger
            {
                private readonly string _category;
                private readonly RecordingLoggerProvider _provider;

                public RecordingLogger(string category, RecordingLoggerProvider provider)
                {
                    _category = category;
                    _provider = provider;
                }

                public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
                public bool IsEnabled(LogLevel logLevel) => true;

                public void Log<TState>(
                    LogLevel logLevel,
                    EventId eventId,
                    TState state,
                    Exception? exception,
                    Func<TState, Exception?, string> formatter)
                {
                    _provider.Record(_category, logLevel, formatter(state, exception), exception);
                }
            }
        }

        private sealed class TestOpenAIHost : IAsyncDisposable
        {
            private readonly WebApplication _app;
            private readonly AstraTtsSdk _sdk;
            private readonly string? _tempDir;
            public HttpClient Client { get; }
            public RecordingLoggerProvider Logs { get; }

            private TestOpenAIHost(
                WebApplication app,
                AstraTtsSdk sdk,
                HttpClient client,
                RecordingLoggerProvider logs,
                string? tempDir)
            {
                _app = app;
                _sdk = sdk;
                Client = client;
                Logs = logs;
                _tempDir = tempDir;
            }

            public static async Task<TestOpenAIHost> StartAsync(
                string environmentName,
                bool initializeEngine = true,
                Func<string, TtsOptions, Task<TtsResult>>? predict = null,
                string? openAiApiKey = null,
                Dictionary<string, string?>? configOverrides = null)
            {
                string? tempDir = null;
                TTSConfig ttsConfig;
                AstraTtsSdk sdk;

                if (initializeEngine)
                {
                    tempDir = Path.Combine(Path.GetTempPath(), "astratts-openai-http-" + Guid.NewGuid().ToString("N"));
                    Directory.CreateDirectory(Path.Combine(tempDir, "models_v2", "default"));
                    ttsConfig = new TTSConfig
                    {
                        ResourcesDir = tempDir,
                        DefaultAvatarId = "default",
                        UseEngineV2 = true,
                        PoolCapacity = 1,
                        OpenAIApiKey = openAiApiKey,
                        Avatars = new List<Avatar> { new() { Id = "default", Name = "Default" } }
                    };
                    sdk = new AstraTtsSdk(ttsConfig, _ => new FakeEngine(predict));
                    await sdk.InitializeAsync();
                }
                else
                {
                    ttsConfig = new TTSConfig
                    {
                        DefaultAvatarId = "default",
                        OpenAIApiKey = openAiApiKey,
                        Avatars = new List<Avatar> { new() { Id = "default", Name = "Default" } }
                    };
                    sdk = new AstraTtsSdk(ttsConfig);
                }

                var builder = WebApplication.CreateBuilder(new WebApplicationOptions
                {
                    EnvironmentName = environmentName,
                    ApplicationName = typeof(OpenAIAudioController).Assembly.GetName().Name
                });

                builder.WebHost.UseUrls("http://127.0.0.1:0");

                var defaults = new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "false"
                };
                builder.Configuration.AddInMemoryCollection(defaults);
                if (configOverrides != null)
                {
                    builder.Configuration.AddInMemoryCollection(configOverrides);
                }

                builder.WebHost.ConfigureAstraKestrelLimits(builder.Configuration);

                var logProvider = new RecordingLoggerProvider();
                builder.Logging.AddProvider(logProvider);

                builder.Services.AddSingleton(sdk);
                builder.Services.AddSingleton<FfmpegProcessLimiter>();
                builder.Services.AddSingleton<StreamSessionManager>();
                builder.Services.AddSingleton<AdminEndpointGuard>();
                builder.Services.AddSingleton<OpenAIApiKeyGuard>();
                builder.Services.AddSingleton<TtsApiKeyGuard>();

                builder.Services.AddControllers()
                    .ConfigureAstraOpenAIModelValidation()
                    .AddApplicationPart(typeof(OpenAIAudioController).Assembly);

                builder.Services.AddAstraRateLimiting(builder.Configuration);

                var app = builder.Build();
                app.UseMiddleware<TtsExceptionMiddleware>();
                app.UseRateLimiter();
                app.MapControllers();

                await app.StartAsync();

                var server = app.Services.GetRequiredService<IServer>();
                var address = server.Features.Get<IServerAddressesFeature>()!.Addresses.First();
                var client = new HttpClient { BaseAddress = new Uri(address) };

                return new TestOpenAIHost(app, sdk, client, logProvider, tempDir);
            }

            public async ValueTask DisposeAsync()
            {
                Client.Dispose();
                await _app.StopAsync();
                await _app.DisposeAsync();
                _sdk.Dispose();
                if (_tempDir != null)
                {
                    try { Directory.Delete(_tempDir, recursive: true); } catch { /* best effort */ }
                }
            }
        }

        private static async Task<JsonElement> ReadJsonAsync(HttpResponseMessage response)
        {
            var body = await response.Content.ReadAsStringAsync();
            using var doc = JsonDocument.Parse(body);
            return doc.RootElement.Clone();
        }

        [Theory]
        [InlineData("{}")]
        [InlineData("{\"input\":null}")]
        [InlineData("{\"input\":\"\"}")]
        [InlineData("{\"input\":\"   \"}")]
        public async Task Speech_MissingNullEmptyOrWhitespaceInput_OverHttp_Returns400OpenAIEnvelope(string jsonBody)
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            using var content = new StringContent(jsonBody, Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            var root = await ReadJsonAsync(response);
            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("input", error.GetProperty("param").GetString());
            Assert.Equal("input is required", error.GetProperty("message").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
        }

        [Theory]
        [InlineData("")]
        [InlineData("null")]
        [InlineData("{malformed json")]
        public async Task Speech_EmptyOrMalformedJson_OverHttp_Returns400OpenAIEnvelope(string rawBody)
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            using var content = new StringContent(rawBody, Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            var root = await ReadJsonAsync(response);
            Assert.False(root.TryGetProperty("title", out _));
            Assert.False(root.TryGetProperty("errors", out _));

            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
        }

        [Fact]
        public async Task Speech_InvalidFieldTypeJson_OverHttp_Returns400WithParamName()
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            using var content = new StringContent(
                "{\"input\":\"hello\",\"speed\":\"not-a-number\"}",
                Encoding.UTF8,
                "application/json");
            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            var root = await ReadJsonAsync(response);
            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("speed", error.GetProperty("param").GetString());
            Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
        }

        [Fact]
        public async Task Speech_WhenEngineNotInitialized_OverHttp_Returns503OpenAIEnvelope()
        {
            await using var host = await TestOpenAIHost.StartAsync(
                Environments.Production,
                predict: (_, _) => throw new InvalidOperationException("TTS engine pool is not initialized"));

            using var content = new StringContent(
                "{\"input\":\"hello\",\"voice\":\"alloy\",\"response_format\":\"wav\"}",
                Encoding.UTF8,
                "application/json");
            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
            var root = await ReadJsonAsync(response);
            var error = root.GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
            Assert.Equal("TTS engine pool is not initialized", error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task Speech_UnhandledSynthesisFailure_InProduction_Redacts500AndLogsException()
        {
            const string secretDetail = "Failed to open /var/private/models/secret.onnx";
            await using var host = await TestOpenAIHost.StartAsync(
                Environments.Production,
                predict: (_, _) => throw new Exception(secretDetail));

            using var content = new StringContent(
                "{\"input\":\"hello\",\"voice\":\"alloy\",\"response_format\":\"wav\"}",
                Encoding.UTF8,
                "application/json");
            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.InternalServerError, response.StatusCode);
            var root = await ReadJsonAsync(response);
            var error = root.GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal(OpenAIErrorResponses.GenericServerErrorMessage, error.GetProperty("message").GetString());
            Assert.DoesNotContain(secretDetail, error.GetProperty("message").GetString()!);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);

            Assert.Contains(host.Logs.Entries, e =>
                e.Level == LogLevel.Error
                && e.Exception != null
                && e.Exception.Message.Contains(secretDetail, StringComparison.Ordinal));
        }

        [Fact]
        public async Task Speech_UnhandledSynthesisFailure_InDevelopment_IncludesDiagnosticMessage()
        {
            const string diagnosticDetail = "Detailed synthesis diagnostic error";
            await using var host = await TestOpenAIHost.StartAsync(
                Environments.Development,
                predict: (_, _) => throw new Exception(diagnosticDetail));

            using var content = new StringContent(
                "{\"input\":\"hello\",\"voice\":\"alloy\",\"response_format\":\"wav\"}",
                Encoding.UTF8,
                "application/json");
            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.InternalServerError, response.StatusCode);
            var root = await ReadJsonAsync(response);
            var error = root.GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Contains(diagnosticDetail, error.GetProperty("message").GetString()!);
        }

        [Fact]
        public async Task Speech_MissingApiKey_WithInvalidBody_StillReturns401WithWWWAuthenticate()
        {
            await using var host = await TestOpenAIHost.StartAsync(
                Environments.Production,
                openAiApiKey: "top-secret-key");

            using var content = new StringContent("{malformed", Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.Unauthorized, response.StatusCode);
            Assert.Contains("Bearer", response.Headers.WwwAuthenticate.ToString(), StringComparison.OrdinalIgnoreCase);

            var root = await ReadJsonAsync(response);
            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("invalid_api_key", error.GetProperty("code").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
        }

        [Fact]
        public async Task NonOpenAIRoute_MalformedJson_PreservesDefaultValidationProblemDetails()
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            using var content = new StringContent("{malformed json", Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync("/api/tts/predict", content);

            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            var root = await ReadJsonAsync(response);
            Assert.False(root.TryGetProperty("error", out _));
            Assert.True(root.TryGetProperty("errors", out _));
        }
    }
}

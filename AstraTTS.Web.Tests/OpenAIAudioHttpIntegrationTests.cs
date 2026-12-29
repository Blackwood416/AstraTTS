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
            private readonly Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>>? _predictStream;
            public int SamplingRate => 24000;

            public FakeEngine(
                Func<string, TtsOptions, Task<TtsResult>>? predict = null,
                Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>>? predictStream = null)
            {
                _predictStream = predictStream;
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
                if (_predictStream != null)
                {
                    await foreach (var chunk in _predictStream(text, options, cancellationToken).WithCancellation(cancellationToken))
                    {
                        yield return chunk;
                    }
                    yield break;
                }

                cancellationToken.ThrowIfCancellationRequested();
                var res = await _predict(text, options);
                if (res.Audio.Length > 0)
                    yield return res.Audio;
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
                Dictionary<string, string?>? configOverrides = null,
                Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>>? predictStream = null)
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
                    sdk = new AstraTtsSdk(ttsConfig, _ => new FakeEngine(predict, predictStream));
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
                app.UseAstraOpenAIStatusCodePages();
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

        [Fact]

        public async Task Speech_OverHttp_StreamsFirstPcmChunkBeforeSecondChunkCompletes()
        {
            var allowSecondChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            async IAsyncEnumerable<float[]> TwoChunkStream(
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct)
            {
                yield return new float[] { 0.25f, -0.25f, 0.5f, -0.5f };
                await allowSecondChunk.Task.WaitAsync(ct);
                yield return new float[] { 1.0f, -1.0f };
            }

            await using var host = await TestOpenAIHost.StartAsync(
                Environments.Production,
                predictStream: (_, _, ct) => TwoChunkStream(ct));

            using var req = new HttpRequestMessage(HttpMethod.Post, "/v1/audio/speech")
            {
                Content = new StringContent(
                    "{\"input\":\"hello world\",\"voice\":\"alloy\",\"response_format\":\"pcm\"}",
                    Encoding.UTF8,
                    "application/json")
            };

            using var response = await host.Client.SendAsync(req, HttpCompletionOption.ResponseHeadersRead);
            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            Assert.Equal("audio/pcm", response.Content.Headers.ContentType?.MediaType);

            await using var stream = await response.Content.ReadAsStreamAsync();
            var buf = new byte[64];
            int firstRead = await stream.ReadAsync(buf).AsTask().WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal(8, firstRead);

            allowSecondChunk.SetResult();
            int total = firstRead;
            int n;
            while ((n = await stream.ReadAsync(buf).AsTask().WaitAsync(TimeSpan.FromSeconds(5))) > 0)
                total += n;

            Assert.Equal(12, total);
        }

        [Fact]
        public async Task Speech_OverHttp_Sse_StreamsDeltaBeforeCompletionAndEmitsDone()
        {
            var allowSecondChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            async IAsyncEnumerable<float[]> TwoChunkStream(
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct)
            {
                yield return new float[] { 0.0f, 1.0f };
                await allowSecondChunk.Task.WaitAsync(ct);
                yield return new float[] { -1.0f, 0.0f };
            }

            await using var host = await TestOpenAIHost.StartAsync(
                Environments.Production,
                predictStream: (_, _, ct) => TwoChunkStream(ct));

            using var req = new HttpRequestMessage(HttpMethod.Post, "/v1/audio/speech")
            {
                Content = new StringContent(
                    "{\"input\":\"hello sse\",\"voice\":\"alloy\",\"response_format\":\"pcm\",\"stream_format\":\"sse\"}",
                    Encoding.UTF8,
                    "application/json")
            };

            using var response = await host.Client.SendAsync(req, HttpCompletionOption.ResponseHeadersRead);
            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);

            await using var stream = await response.Content.ReadAsStreamAsync();
            using var reader = new StreamReader(stream, Encoding.UTF8);

            // First SSE event must arrive BEFORE second chunk is released
            string? firstLine = await reader.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(5));
            Assert.NotNull(firstLine);
            Assert.StartsWith("data: ", firstLine);
            using (var doc = JsonDocument.Parse(firstLine!["data: ".Length..]))
            {
                Assert.Equal("speech.audio.delta", doc.RootElement.GetProperty("type").GetString());
                Assert.Equal(4, Convert.FromBase64String(doc.RootElement.GetProperty("audio").GetString()!).Length);
            }

            allowSecondChunk.SetResult();

            string rest = await reader.ReadToEndAsync().WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Contains("speech.audio.delta", rest);
            Assert.Contains("{\"type\":\"speech.audio.done\"}", rest);
        }

        [Fact]
        public async Task GetModel_AstraTts_OverHttp_Returns200MatchingListModels()
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            var listResponse = await host.Client.GetAsync("/v1/models");
            Assert.Equal(HttpStatusCode.OK, listResponse.StatusCode);
            var listedModel = (await ReadJsonAsync(listResponse)).GetProperty("data")[0];

            var getResponse = await host.Client.GetAsync("/v1/models/astra-tts");
            Assert.Equal(HttpStatusCode.OK, getResponse.StatusCode);
            var model = await ReadJsonAsync(getResponse);

            Assert.Equal("astra-tts", model.GetProperty("id").GetString());
            Assert.Equal("model", model.GetProperty("object").GetString());
            Assert.Equal(0, model.GetProperty("created").GetInt32());
            Assert.Equal("astratts", model.GetProperty("owned_by").GetString());
            Assert.Equal(listedModel.GetProperty("id").GetString(), model.GetProperty("id").GetString());
            Assert.Equal(listedModel.GetProperty("owned_by").GetString(), model.GetProperty("owned_by").GetString());
        }

        [Fact]
        public async Task GetModel_UnknownModel_OverHttp_Returns404ModelNotFound()
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            var response = await host.Client.GetAsync("/v1/models/does-not-exist");

            Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
            var root = await ReadJsonAsync(response);
            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("model", error.GetProperty("param").GetString());
            Assert.Equal("model_not_found", error.GetProperty("code").GetString());
            Assert.Contains("does-not-exist", error.GetProperty("message").GetString()!, StringComparison.Ordinal);
        }

        [Fact]
        public async Task GetModel_WhenApiKeyConfigured_RequiresAuthAndAllowsValidKey()
        {
            await using var host = await TestOpenAIHost.StartAsync(
                Environments.Production,
                openAiApiKey: "top-secret-key");

            var unauthorized = await host.Client.GetAsync("/v1/models/astra-tts");
            Assert.Equal(HttpStatusCode.Unauthorized, unauthorized.StatusCode);
            Assert.Contains("Bearer", unauthorized.Headers.WwwAuthenticate.ToString(), StringComparison.OrdinalIgnoreCase);

            var unauthRoot = await ReadJsonAsync(unauthorized);
            var error = unauthRoot.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("invalid_api_key", error.GetProperty("code").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);

            using var authedRequest = new HttpRequestMessage(HttpMethod.Get, "/v1/models/astra-tts");
            authedRequest.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", "top-secret-key");
            var authorized = await host.Client.SendAsync(authedRequest);
            Assert.Equal(HttpStatusCode.OK, authorized.StatusCode);
            var model = await ReadJsonAsync(authorized);
            Assert.Equal("astra-tts", model.GetProperty("id").GetString());
        }

        [Fact]
        public async Task UnknownOpenAIRoute_OverHttp_Returns404OpenAIEnvelope()
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            var response = await host.Client.GetAsync("/v1/unknown-endpoint");

            Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
            Assert.Equal("application/json", response.Content.Headers.ContentType?.MediaType);
            var root = await ReadJsonAsync(response);
            Assert.False(root.TryGetProperty("title", out _));
            Assert.False(root.TryGetProperty("status", out _));

            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
            Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
        }

        [Fact]
        public async Task WrongMethodOnOpenAIRoute_OverHttp_Returns405WithAllowHeaderAndOpenAIEnvelope()
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            var speechGet = await host.Client.GetAsync("/v1/audio/speech");
            Assert.Equal(HttpStatusCode.MethodNotAllowed, speechGet.StatusCode);
            Assert.Contains("POST", speechGet.Content.Headers.Allow);
            Assert.Equal("application/json", speechGet.Content.Headers.ContentType?.MediaType);

            var speechRoot = await ReadJsonAsync(speechGet);
            var speechError = speechRoot.GetProperty("error");
            Assert.Equal("invalid_request_error", speechError.GetProperty("type").GetString());
            Assert.Equal(JsonValueKind.Null, speechError.GetProperty("param").ValueKind);
            Assert.Equal(JsonValueKind.Null, speechError.GetProperty("code").ValueKind);
            Assert.False(string.IsNullOrWhiteSpace(speechError.GetProperty("message").GetString()));

            using var emptyBody = new StringContent("{}", Encoding.UTF8, "application/json");
            var modelPost = await host.Client.PostAsync("/v1/models/astra-tts", emptyBody);
            Assert.Equal(HttpStatusCode.MethodNotAllowed, modelPost.StatusCode);
            Assert.Contains("GET", modelPost.Content.Headers.Allow);
            var modelError = (await ReadJsonAsync(modelPost)).GetProperty("error");
            Assert.Equal("invalid_request_error", modelError.GetProperty("type").GetString());
        }

        [Fact]
        public async Task Speech_NonJsonContentType_OverHttp_Returns415OpenAIEnvelope()
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            using var content = new StringContent("hello world", Encoding.UTF8, "text/plain");
            var response = await host.Client.PostAsync("/v1/audio/speech", content);

            Assert.Equal(HttpStatusCode.UnsupportedMediaType, response.StatusCode);
            var root = await ReadJsonAsync(response);
            Assert.False(root.TryGetProperty("title", out _));
            Assert.False(root.TryGetProperty("status", out _));

            var error = root.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
            Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
        }

        [Fact]
        public async Task NonOpenAIRoutes_404_405_415_PreserveDefaultAspNetCoreBehavior()
        {
            await using var host = await TestOpenAIHost.StartAsync(Environments.Production);

            // 404 on unknown non-/v1/* route stays empty (no OpenAI JSON envelope)
            var notFound = await host.Client.GetAsync("/nonexistent-route");
            Assert.Equal(HttpStatusCode.NotFound, notFound.StatusCode);
            Assert.Equal(string.Empty, await notFound.Content.ReadAsStringAsync());

            // 405 on wrong method for non-/v1/* route stays empty with Allow header
            using var postEmpty = new StringContent(string.Empty);
            var methodNotAllowed = await host.Client.PostAsync("/healthz", postEmpty);
            Assert.Equal(HttpStatusCode.MethodNotAllowed, methodNotAllowed.StatusCode);
            Assert.Contains("GET", methodNotAllowed.Content.Headers.Allow);
            Assert.Equal(string.Empty, await methodNotAllowed.Content.ReadAsStringAsync());

            // 415 on non-/v1/* controller preserves RFC 7807 ProblemDetails
            using var plainText = new StringContent("hello", Encoding.UTF8, "text/plain");
            var unsupported = await host.Client.PostAsync("/api/tts/predict", plainText);
            Assert.Equal(HttpStatusCode.UnsupportedMediaType, unsupported.StatusCode);
            var root = await ReadJsonAsync(unsupported);
            Assert.False(root.TryGetProperty("error", out _));
            Assert.True(root.TryGetProperty("title", out _));
            Assert.Equal(415, root.GetProperty("status").GetInt32());

        }
    }
}

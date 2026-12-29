using System.Reflection;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace AstraTTS.Web.Tests
{
    public class TtsExceptionMiddlewareTests
    {
        private sealed class FakeHostEnvironment : IHostEnvironment
        {
            public string EnvironmentName { get; set; } = Environments.Production;
            public string ApplicationName { get; set; } = "AstraTTS.Web.Tests";
            public string ContentRootPath { get; set; } = AppContext.BaseDirectory;
            public IFileProvider ContentRootFileProvider { get; set; } = new NullFileProvider();
        }

        private sealed class RecordingLogger<T> : ILogger<T>
        {
            public List<(LogLevel Level, string Message, Exception? Exception)> Entries { get; } = new();

            public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
            public bool IsEnabled(LogLevel logLevel) => true;

            public void Log<TState>(
                LogLevel logLevel,
                EventId eventId,
                TState state,
                Exception? exception,
                Func<TState, Exception?, string> formatter)
            {
                Entries.Add((logLevel, formatter(state, exception), exception));
            }
        }

        private static async Task<(int StatusCode, JsonElement Body, RecordingLogger<TtsExceptionMiddleware> Logger, IHeaderDictionary Headers)> InvokeWithExceptionAsync(
            Exception exception,
            string environmentName,
            string? requestPath = null)
        {
            var logger = new RecordingLogger<TtsExceptionMiddleware>();
            var env = new FakeHostEnvironment { EnvironmentName = environmentName };
            var middleware = new TtsExceptionMiddleware(_ => throw exception, logger, env);

            var context = new DefaultHttpContext();
            if (!string.IsNullOrEmpty(requestPath))
            {
                context.Request.Path = requestPath;
            }
            context.Response.Body = new MemoryStream();

            await middleware.InvokeAsync(context);

            context.Response.Body.Position = 0;
            using var doc = await JsonDocument.ParseAsync(context.Response.Body);
            return (context.Response.StatusCode, doc.RootElement.Clone(), logger, context.Response.Headers);
        }

        private sealed class SecretInternalFailureException : Exception
        {
            public SecretInternalFailureException(string message) : base(message) { }
        }

        [Fact]
        public async Task UnhandledException_InProduction_RedactsMessageAndType_AndLogsFullException()
        {
            const string secretDetail = "Sensitive SQL connection string or internal file path /etc/secret";
            var ex = new SecretInternalFailureException(secretDetail);

            var (statusCode, body, logger, _) = await InvokeWithExceptionAsync(ex, Environments.Production);

            Assert.Equal(StatusCodes.Status500InternalServerError, statusCode);
            Assert.False(body.GetProperty("success").GetBoolean());

            var message = body.GetProperty("message").GetString();
            var type = body.GetProperty("type").GetString();
            Assert.Equal("An internal server error occurred.", message);
            Assert.Equal("InternalServerError", type);
            Assert.DoesNotContain(secretDetail, message);
            Assert.DoesNotContain(nameof(SecretInternalFailureException), type);

            var errorLog = Assert.Single(logger.Entries, e => e.Level == LogLevel.Error);
            Assert.Same(ex, errorLog.Exception);
            Assert.Equal(secretDetail, errorLog.Exception?.Message);
        }

        [Fact]
        public async Task UnhandledException_InStaging_RedactsMessageAndType()
        {
            var ex = new SecretInternalFailureException("staging internal secret");

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Staging);

            Assert.Equal(StatusCodes.Status500InternalServerError, statusCode);
            Assert.Equal("An internal server error occurred.", body.GetProperty("message").GetString());
            Assert.Equal("InternalServerError", body.GetProperty("type").GetString());
        }

        [Fact]
        public async Task UnhandledException_InDevelopment_IncludesMessageAndType()
        {
            const string detail = "Detailed dev diagnostic message";
            var ex = new SecretInternalFailureException(detail);

            var (statusCode, body, logger, _) = await InvokeWithExceptionAsync(ex, Environments.Development);

            Assert.Equal(StatusCodes.Status500InternalServerError, statusCode);
            Assert.False(body.GetProperty("success").GetBoolean());
            Assert.Equal(detail, body.GetProperty("message").GetString());
            Assert.Equal(nameof(SecretInternalFailureException), body.GetProperty("type").GetString());
            Assert.Single(logger.Entries, e => e.Level == LogLevel.Error && ReferenceEquals(e.Exception, ex));
        }

        [Fact]
        public async Task ValidationException_InProduction_Preserves400MessageAndType()
        {
            var ex = new TtsValidationException("Unsupported language 'xx'");

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Production);

            Assert.Equal(StatusCodes.Status400BadRequest, statusCode);
            Assert.Equal("Unsupported language 'xx'", body.GetProperty("message").GetString());
            Assert.Equal(nameof(TtsValidationException), body.GetProperty("type").GetString());
        }

        [Fact]
        public async Task ArgumentException_InProduction_Preserves400MessageAndType()
        {
            var ex = new ArgumentException("Invalid speed parameter");

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Production);

            Assert.Equal(StatusCodes.Status400BadRequest, statusCode);
            Assert.Equal("Invalid speed parameter", body.GetProperty("message").GetString());
            Assert.Equal(nameof(ArgumentException), body.GetProperty("type").GetString());
        }

        [Fact]
        public async Task InvalidOperationException_InProduction_Preserves503MessageAndType()
        {
            var ex = new InvalidOperationException("TTS engine pool is not initialized");

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Production);

            Assert.Equal(StatusCodes.Status503ServiceUnavailable, statusCode);
            Assert.Equal("TTS engine pool is not initialized", body.GetProperty("message").GetString());
            Assert.Equal(nameof(InvalidOperationException), body.GetProperty("type").GetString());
        }

        [Fact]
        public async Task BadHttpRequestException413_InProduction_Preserves413StatusCode()
        {
            var ex = new BadHttpRequestException("Request body too large.", StatusCodes.Status413PayloadTooLarge);

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Production);

            Assert.Equal(StatusCodes.Status413PayloadTooLarge, statusCode);
            Assert.False(body.GetProperty("success").GetBoolean());
            Assert.Contains("too large", body.GetProperty("message").GetString(), StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task HandleExceptionAsync_ClearsStaleStreamingHeaders_BeforeWritingJsonError()
        {
            var logger = new RecordingLogger<TtsExceptionMiddleware>();
            var env = new FakeHostEnvironment { EnvironmentName = Environments.Production };
            var middleware = new TtsExceptionMiddleware(ctx =>
            {
                ctx.Response.ContentType = "audio/pcm";
                ctx.Response.Headers.Append("Content-Disposition", "inline; filename=\"test.pcm\"");
                ctx.Response.Headers.Append("X-Audio-Sample-Rate", "32000");
                ctx.Response.Headers.Append("X-Audio-Channels", "1");
                ctx.Response.Headers.Append("X-Audio-Format", "f32le");
                ctx.Response.Headers.Append("X-Request-Id", "keep-me");
                throw new TtsQueueFullException(maxQueueDepth: 4, retryAfterSeconds: 2);
            }, logger, env);

            var context = new DefaultHttpContext();
            context.Response.Body = new MemoryStream();

            await middleware.InvokeAsync(context);

            Assert.Equal(StatusCodes.Status429TooManyRequests, context.Response.StatusCode);
            Assert.Equal("application/json", context.Response.ContentType);
            Assert.Equal("2", context.Response.Headers.RetryAfter.ToString());
            Assert.False(context.Response.Headers.ContainsKey("Content-Disposition"));
            Assert.DoesNotContain(context.Response.Headers.Keys, k => k.StartsWith("X-Audio-", StringComparison.OrdinalIgnoreCase));
            Assert.Equal("keep-me", context.Response.Headers["X-Request-Id"].ToString());
        }

        [Fact]
        public async Task OpenAIRoute_BadHttpRequestException413_ReturnsOpenAIEnvelope()
        {
            var ex = new BadHttpRequestException("Request body too large.", StatusCodes.Status413PayloadTooLarge);

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Production, "/v1/audio/speech");

            Assert.Equal(StatusCodes.Status413PayloadTooLarge, statusCode);
            Assert.False(body.TryGetProperty("success", out _));
            var error = body.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Contains("too large", error.GetProperty("message").GetString(), StringComparison.OrdinalIgnoreCase);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
        }

        [Fact]
        public async Task OpenAIRoute_QueueFull429_ReturnsRateLimitOpenAIEnvelopeWithRetryAfter()
        {
            var ex = new TtsQueueFullException(maxQueueDepth: 8, retryAfterSeconds: 5);

            var (statusCode, body, _, headers) = await InvokeWithExceptionAsync(ex, Environments.Production, "/v1/audio/speech");

            Assert.Equal(StatusCodes.Status429TooManyRequests, statusCode);
            Assert.Equal("5", headers.RetryAfter.ToString());
            var error = body.GetProperty("error");
            Assert.Equal("rate_limit_error", error.GetProperty("type").GetString());
            Assert.Equal(ex.Message, error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task OpenAIRoute_InvalidOperationException503_ReturnsServerErrorOpenAIEnvelope()
        {
            var ex = new InvalidOperationException("TTS engine pool is not initialized");

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Production, "/v1/audio/speech");

            Assert.Equal(StatusCodes.Status503ServiceUnavailable, statusCode);
            var error = body.GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal("TTS engine pool is not initialized", error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task OpenAIRoute_UnhandledException_InProduction_Redacts500InOpenAIEnvelope()
        {
            const string secretDetail = "Sensitive internal path /etc/astratts/key.pem";
            var ex = new SecretInternalFailureException(secretDetail);

            var (statusCode, body, logger, _) = await InvokeWithExceptionAsync(ex, Environments.Production, "/v1/audio/speech");

            Assert.Equal(StatusCodes.Status500InternalServerError, statusCode);
            var error = body.GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal("An internal server error occurred.", error.GetProperty("message").GetString());
            Assert.DoesNotContain(secretDetail, error.GetProperty("message").GetString()!);
            Assert.Single(logger.Entries, e => e.Level == LogLevel.Error && ReferenceEquals(e.Exception, ex));
        }

        [Fact]
        public async Task OpenAIRoute_UnhandledException_InDevelopment_IncludesMessageInOpenAIEnvelope()
        {
            const string detail = "Dev diagnostic detail";
            var ex = new SecretInternalFailureException(detail);

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Development, "/v1/audio/speech");

            Assert.Equal(StatusCodes.Status500InternalServerError, statusCode);
            var error = body.GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal(detail, error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task NonOpenAIPrefixPath_V10_PreservesLegacyErrorSchema()
        {
            var ex = new ArgumentException("bad argument");

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(ex, Environments.Production, "/v10/audio/speech");

            Assert.Equal(StatusCodes.Status400BadRequest, statusCode);
            Assert.False(body.GetProperty("success").GetBoolean());
            Assert.False(body.TryGetProperty("error", out _));
        }

        [Theory]
        [InlineData("/api/tts/predict")]
        [InlineData("/v1/audio/speech")]
        public async Task MissingReferenceAudio_TtsValidationException_DoesNotExposeHostPath(string requestPath)
        {
            var tempRoot = Path.Combine(Path.GetTempPath(), $"astratts-missing-ref-{Guid.NewGuid():N}");
            var avatar = new Avatar { Id = "chenxing" };
            var reference = new ReferenceAudio { Id = "calm", AudioPath = "secret_ref_file.wav", Text = "你好" };
            var config = new TTSConfig { ResourcesDir = tempRoot, DefaultAvatarId = "chenxing" };
            config.Avatars.Add(avatar);

            var resolveMethod = typeof(TtsEngineV2).GetMethod(
                "ResolveReferenceAudioPath",
                BindingFlags.Static | BindingFlags.NonPublic);
            Assert.NotNull(resolveMethod);

            var tie = Assert.Throws<TargetInvocationException>(() =>
                resolveMethod!.Invoke(null, new object[] { config, avatar, reference }));
            var validationEx = Assert.IsType<TtsValidationException>(tie.InnerException);

            var (statusCode, body, _, _) = await InvokeWithExceptionAsync(validationEx, Environments.Production, requestPath);

            Assert.Equal(StatusCodes.Status400BadRequest, statusCode);
            string? message = requestPath.StartsWith("/v1/", StringComparison.Ordinal)
                ? body.GetProperty("error").GetProperty("message").GetString()
                : body.GetProperty("message").GetString();

            Assert.NotNull(message);
            Assert.Contains("chenxing", message);
            Assert.Contains("calm", message);
            Assert.DoesNotContain(tempRoot, message);
            Assert.DoesNotContain("secret_ref_file.wav", message);
            Assert.DoesNotContain("avatars", message);
        }
    }
}

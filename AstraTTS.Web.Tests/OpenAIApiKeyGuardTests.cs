using System.Reflection;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Abstractions;
using Microsoft.AspNetCore.Mvc.Filters;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class OpenAIApiKeyGuardTests
    {
        private static (OpenAIApiKeyGuard Guard, AstraTtsSdk Sdk) CreateGuard(
            string? key, ILogger<OpenAIApiKeyGuard>? logger = null)
        {
            var config = new TTSConfig { OpenAIApiKey = key };
            var sdk = new AstraTtsSdk(config);
            var guard = new OpenAIApiKeyGuard(sdk, logger ?? NullLogger<OpenAIApiKeyGuard>.Instance);
            return (guard, sdk);
        }

        private static DefaultHttpContext CreateContext(Action<HttpRequest>? configure = null)
        {
            var context = new DefaultHttpContext();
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
        public void EmptyKey_AllowsRequest(string? configuredKey)
        {
            var (guard, sdk) = CreateGuard(configuredKey);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext()));
        }

        [Fact]
        public void EmptyKey_LogsUnAuthenticatedWarningOnce()
        {
            var logger = new CountingLogger();
            var (guard, sdk) = CreateGuard(null, logger);
            using var _ = sdk;

            Assert.Null(guard.Authorize(CreateContext()));
            Assert.Null(guard.Authorize(CreateContext()));

            Assert.Equal(1, logger.WarningCount);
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
        public void Filter_EmptyConfiguredKey_Allows()
        {
            var (guard, sdk) = CreateGuard(null);
            using var _ = sdk;
            var httpContext = CreateContext();
            var filterContext = CreateFilterContext(guard, httpContext);

            new OpenAIApiKeyAttribute().OnAuthorization(filterContext);

            Assert.Null(filterContext.Result);
        }

        [Fact]
        public void OpenAIAudioController_ProtectsBothModelsAndSpeechEndpoints()
        {
            var controllerType = typeof(OpenAIAudioController);
            Assert.NotNull(controllerType.GetCustomAttribute<OpenAIApiKeyAttribute>(inherit: true));

            var listModels = controllerType.GetMethod(
                nameof(OpenAIAudioController.ListModels), BindingFlags.Public | BindingFlags.Instance);
            var speech = controllerType.GetMethod(
                nameof(OpenAIAudioController.Speech), BindingFlags.Public | BindingFlags.Instance);

            Assert.NotNull(listModels);
            Assert.NotNull(speech);
            Assert.NotNull(listModels!.GetCustomAttribute<HttpGetAttribute>());
            Assert.Equal("models", listModels.GetCustomAttribute<HttpGetAttribute>()!.Template);
            Assert.NotNull(speech!.GetCustomAttribute<HttpPostAttribute>());
            Assert.Equal("audio/speech", speech.GetCustomAttribute<HttpPostAttribute>()!.Template);
        }

        private sealed class CountingLogger : ILogger<OpenAIApiKeyGuard>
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
    }
}

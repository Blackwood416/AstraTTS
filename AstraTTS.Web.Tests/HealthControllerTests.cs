using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    public class HealthControllerTests
    {
        private static (HealthController Controller, AstraTtsSdk Sdk) CreateController()
        {
            var sdk = new AstraTtsSdk(new TTSConfig());
            return (new HealthController(sdk), sdk);
        }

        private static JsonElement SerializeResult(ObjectResult result)
        {
            var json = JsonSerializer.Serialize(result.Value);
            return JsonDocument.Parse(json).RootElement.Clone();
        }

        [Fact]
        public void Healthz_Returns200_WithServiceAndTimestamp()
        {
            var (controller, sdk) = CreateController();
            using var sdkScope = sdk;

            var result = Assert.IsType<OkObjectResult>(controller.GetHealth());
            Assert.Equal(StatusCodes.Status200OK, result.StatusCode);

            var root = SerializeResult(result);
            Assert.Equal("ok", root.GetProperty("status").GetString());
            Assert.Equal("AstraTTS", root.GetProperty("service").GetString());
            Assert.True(root.TryGetProperty("timestampUtc", out var timestamp));
            Assert.True(timestamp.TryGetDateTime(out _));
        }

        [Fact]
        public void Readyz_WhenNotInitialized_Returns503WithReason()
        {
            var (controller, sdk) = CreateController();
            using var sdkScope = sdk;

            var result = Assert.IsType<ObjectResult>(controller.GetReady());
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);

            var root = SerializeResult(result);
            Assert.Equal("not_ready", root.GetProperty("status").GetString());
            Assert.False(root.GetProperty("initialized").GetBoolean());
            Assert.Equal(0, root.GetProperty("availableEngines").GetInt32());
            Assert.Equal(0, root.GetProperty("activeLeases").GetInt32());
            Assert.False(string.IsNullOrWhiteSpace(root.GetProperty("reason").GetString()));
        }

        [Fact]
        public void Readyz_WhenInitializedWithAvailableEngine_Returns200()
        {
            var result = Assert.IsType<OkObjectResult>(
                HealthController.EvaluateReadiness(initialized: true, availableEngines: 1, activeLeases: 0));

            Assert.Equal(StatusCodes.Status200OK, result.StatusCode);
            var root = SerializeResult(result);
            Assert.Equal("ready", root.GetProperty("status").GetString());
            Assert.True(root.GetProperty("initialized").GetBoolean());
            Assert.Equal(1, root.GetProperty("availableEngines").GetInt32());
            Assert.Equal(0, root.GetProperty("activeLeases").GetInt32());
        }

        [Fact]
        public void Readyz_WhenInitializedWithOnlyActiveLease_Returns200()
        {
            var result = Assert.IsType<OkObjectResult>(
                HealthController.EvaluateReadiness(initialized: true, availableEngines: 0, activeLeases: 1));

            Assert.Equal(StatusCodes.Status200OK, result.StatusCode);
            Assert.Equal("ready", SerializeResult(result).GetProperty("status").GetString());
        }

        [Fact]
        public void Readyz_WhenInitializedWithoutEngines_Returns503()
        {
            var result = Assert.IsType<ObjectResult>(
                HealthController.EvaluateReadiness(initialized: true, availableEngines: 0, activeLeases: 0));

            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
            var root = SerializeResult(result);
            Assert.Equal("not_ready", root.GetProperty("status").GetString());
            Assert.True(root.GetProperty("initialized").GetBoolean());
            Assert.False(string.IsNullOrWhiteSpace(root.GetProperty("reason").GetString()));
        }

        [Fact]
        public void Readyz_WhenNotInitializedEvenWithEngines_Returns503()
        {
            var result = Assert.IsType<ObjectResult>(
                HealthController.EvaluateReadiness(initialized: false, availableEngines: 1, activeLeases: 1));

            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
            Assert.Equal("not_ready", SerializeResult(result).GetProperty("status").GetString());
        }

        [Fact]
        public void Readyz_WhenNotInitializedWithStartupError_Returns503WithStartupError()
        {
            var result = Assert.IsType<ObjectResult>(
                HealthController.EvaluateReadiness(
                    initialized: false,
                    availableEngines: 0,
                    activeLeases: 0,
                    startupError: "model weights missing",
                    includeStartupErrorDetails: true));

            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
            var root = SerializeResult(result);
            Assert.Equal("not_ready", root.GetProperty("status").GetString());
            Assert.False(root.GetProperty("initialized").GetBoolean());
            Assert.Equal("model weights missing", root.GetProperty("startupError").GetString());
            Assert.Contains("model weights missing", root.GetProperty("reason").GetString());
        }

        [Fact]
        public void Readyz_NonDevelopment_RedactsStartupErrorDetails()
        {
            var result = Assert.IsType<ObjectResult>(
                HealthController.EvaluateReadiness(
                    initialized: false,
                    availableEngines: 0,
                    activeLeases: 0,
                    startupError: "sensitive model path /app/secret missing"));

            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
            var root = SerializeResult(result);
            Assert.Equal("not_ready", root.GetProperty("status").GetString());
            Assert.False(root.TryGetProperty("startupError", out _));
            Assert.Equal("engine pool warmup failed", root.GetProperty("reason").GetString());
            Assert.DoesNotContain("secret", root.GetRawText());
        }

        [Fact]
        public void Readyz_WhenInitializedWithStaleStartupError_IgnoresErrorAndReturns200()
        {
            var result = Assert.IsType<OkObjectResult>(
                HealthController.EvaluateReadiness(
                    initialized: true,
                    availableEngines: 1,
                    activeLeases: 0,
                    startupError: "stale warmup error"));

            Assert.Equal(StatusCodes.Status200OK, result.StatusCode);
            var root = SerializeResult(result);
            Assert.Equal("ready", root.GetProperty("status").GetString());
            Assert.True(root.GetProperty("initialized").GetBoolean());
            Assert.False(root.TryGetProperty("startupError", out _));
        }

        [Fact]
        public void Readyz_WhenInitializedWithoutEnginesAndStaleStartupError_IgnoresStaleError()
        {
            var result = Assert.IsType<ObjectResult>(
                HealthController.EvaluateReadiness(
                    initialized: true,
                    availableEngines: 0,
                    activeLeases: 0,
                    startupError: "stale warmup error"));

            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
            var root = SerializeResult(result);
            Assert.Equal("not_ready", root.GetProperty("status").GetString());
            Assert.True(root.GetProperty("initialized").GetBoolean());
            Assert.False(root.TryGetProperty("startupError", out _));
        }

        [Fact]
        public void HealthEndpoints_AreNotProtectedByAuthAttributes()
        {
            var controllerType = typeof(HealthController);
            Assert.Null(controllerType.GetCustomAttributes(typeof(OpenAIApiKeyAttribute), inherit: true).FirstOrDefault());
            Assert.Null(controllerType.GetCustomAttributes(typeof(AdminEndpointAttribute), inherit: true).FirstOrDefault());
        }
    }
}

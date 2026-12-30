using AstraTTS.Core.Core;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;
using Microsoft.Extensions.Hosting;

namespace AstraTTS.Web.Controllers
{
    /// <summary>
    /// 标准健康/就绪探针：GET /healthz（存活）与 GET /readyz（就绪）。
    /// 不需要鉴权，也不会触发模型加载。
    /// </summary>
    [ApiController]
    [DisableRateLimiting]
    public class HealthController : ControllerBase
    {
        private readonly AstraTtsSdk _sdk;
        private readonly TtsWarmupService? _warmupService;
        private readonly ShutdownCoordinator? _shutdownCoordinator;
        private readonly IHostEnvironment? _environment;

        public HealthController(
            AstraTtsSdk sdk,
            TtsWarmupService? warmupService = null,
            ShutdownCoordinator? shutdownCoordinator = null,
            IHostEnvironment? environment = null)
        {
            _sdk = sdk;
            _warmupService = warmupService;
            _shutdownCoordinator = shutdownCoordinator;
            _environment = environment;
        }

        /// <summary>存活探针：进程可响应即返回 200，SDK 未初始化或停机摘流期间也正常工作。</summary>
        [HttpGet("/healthz")]
        public IActionResult GetHealth()
        {
            return Ok(new
            {
                status = "ok",
                service = "AstraTTS",
                timestampUtc = DateTime.UtcNow
            });
        }

        /// <summary>就绪探针：未进入停机摘流、SDK 已初始化且至少有一个可用或租出中的引擎时返回 200，否则 503。</summary>
        [HttpGet("/readyz")]
        public IActionResult GetReady()
        {
            bool includeStartupErrorDetails =
                (_environment ?? HttpContext?.RequestServices?.GetService<IHostEnvironment>())?.IsDevelopment() ?? false;
            return EvaluateReadiness(
                _sdk.IsInitialized,
                _sdk.AvailableEngines,
                _sdk.ActiveLeases,
                _warmupService?.StartupError,
                _shutdownCoordinator?.IsShuttingDown ?? false,
                includeStartupErrorDetails);
        }

        public static IActionResult EvaluateReadiness(
            bool initialized,
            int availableEngines,
            int activeLeases,
            string? startupError = null,
            bool isShuttingDown = false,
            bool includeStartupErrorDetails = false)
        {
            if (isShuttingDown)
            {
                return new ObjectResult(new
                {
                    status = "not_ready",
                    initialized,
                    availableEngines,
                    activeLeases,
                    reason = "server is shutting down"
                })
                {
                    StatusCode = StatusCodes.Status503ServiceUnavailable
                };
            }

            if (initialized && availableEngines + activeLeases > 0)
            {
                return new OkObjectResult(new
                {
                    status = "ready",
                    initialized = true,
                    availableEngines,
                    activeLeases
                });
            }

            bool hasStartupError = !initialized && !string.IsNullOrWhiteSpace(startupError);
            string reason = !initialized
                ? (hasStartupError
                    ? (includeStartupErrorDetails ? $"engine pool warmup failed: {startupError}" : "engine pool warmup failed")
                    : "engine pool is not initialized")
                : "no available or active engines";

            if (hasStartupError)
            {
                if (includeStartupErrorDetails)
                {
                    return new ObjectResult(new
                    {
                        status = "not_ready",
                        initialized,
                        availableEngines,
                        activeLeases,
                        reason,
                        startupError
                    })
                    {
                        StatusCode = StatusCodes.Status503ServiceUnavailable
                    };
                }

                return new ObjectResult(new
                {
                    status = "not_ready",
                    initialized,
                    availableEngines,
                    activeLeases,
                    reason
                })
                {
                    StatusCode = StatusCodes.Status503ServiceUnavailable
                };
            }

            return new ObjectResult(new
            {
                status = "not_ready",
                initialized,
                availableEngines,
                activeLeases,
                reason
            })
            {
                StatusCode = StatusCodes.Status503ServiceUnavailable
            };
        }
    }
}

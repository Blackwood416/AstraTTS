using AstraTTS.Core.Core;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;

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

        public HealthController(AstraTtsSdk sdk, TtsWarmupService? warmupService = null)
        {
            _sdk = sdk;
            _warmupService = warmupService;
        }

        /// <summary>存活探针：进程可响应即返回 200，SDK 未初始化时也正常工作。</summary>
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

        /// <summary>就绪探针：SDK 已初始化且至少有一个可用或租出中的引擎时返回 200，否则 503。</summary>
        [HttpGet("/readyz")]
        public IActionResult GetReady()
        {
            return EvaluateReadiness(
                _sdk.IsInitialized,
                _sdk.AvailableEngines,
                _sdk.ActiveLeases,
                _warmupService?.StartupError);
        }

        public static IActionResult EvaluateReadiness(
            bool initialized,
            int availableEngines,
            int activeLeases,
            string? startupError = null)
        {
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
                ? (hasStartupError ? $"engine pool warmup failed: {startupError}" : "engine pool is not initialized")
                : "no available or active engines";

            if (hasStartupError)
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
    }
}

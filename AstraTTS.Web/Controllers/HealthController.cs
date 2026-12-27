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

        public HealthController(AstraTtsSdk sdk)
        {
            _sdk = sdk;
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
            return EvaluateReadiness(_sdk.IsInitialized, _sdk.AvailableEngines, _sdk.ActiveLeases);
        }

        public static IActionResult EvaluateReadiness(bool initialized, int availableEngines, int activeLeases)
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

            string reason = !initialized
                ? "engine pool is not initialized"
                : "no available or active engines";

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

using System.Globalization;
using System.Net;
using System.Text.Json;
using AstraTTS.Core.Core;

namespace AstraTTS.Web.Middleware
{
    /// <summary>
    /// TTS 异常处理中间件，将核心层抛出的校验、背压、状态异常映射为对应 HTTP 状态码。
    /// </summary>
    public class TtsExceptionMiddleware
    {
        private readonly RequestDelegate _next;
        private readonly ILogger<TtsExceptionMiddleware> _logger;

        public TtsExceptionMiddleware(RequestDelegate next, ILogger<TtsExceptionMiddleware> logger)
        {
            _next = next;
            _logger = logger;
        }

        public async Task InvokeAsync(HttpContext context)
        {
            try
            {
                await _next(context);
            }
            catch (TtsQueueFullException ex)
            {
                _logger.LogWarning("[AstraTTS.Web] Queue full: {Message}", ex.Message);
                await HandleExceptionAsync(context, ex, HttpStatusCode.TooManyRequests, ex.RetryAfterSeconds);
            }
            catch (TtsQueueTimeoutException ex)
            {
                _logger.LogWarning("[AstraTTS.Web] Queue timeout: {Message}", ex.Message);
                await HandleExceptionAsync(context, ex, HttpStatusCode.ServiceUnavailable);
            }
            catch (TtsValidationException ex)
            {
                _logger.LogWarning("[AstraTTS.Web] Validation: {Message}", ex.Message);
                await HandleExceptionAsync(context, ex, HttpStatusCode.BadRequest);
            }
            catch (ArgumentException ex)
            {
                _logger.LogWarning("[AstraTTS.Web] Argument: {Message}", ex.Message);
                await HandleExceptionAsync(context, ex, HttpStatusCode.BadRequest);
            }
            catch (InvalidOperationException ex)
            {
                // 模型未加载 / 引擎状态错误：503，而不是伪装成客户端 400。
                _logger.LogWarning(ex, "[AstraTTS.Web] Engine state error");
                await HandleExceptionAsync(context, ex, HttpStatusCode.ServiceUnavailable);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "[AstraTTS.Web] Unhandled Exception");
                await HandleExceptionAsync(context, ex, HttpStatusCode.InternalServerError);
            }
        }

        private static async Task HandleExceptionAsync(
            HttpContext context,
            Exception exception,
            HttpStatusCode code,
            int? retryAfterSeconds = null)
        {
            if (context.Response.HasStarted)
            {
                // 响应（例如流式 PCM）已经发出，不能再改状态码或写 JSON。
                return;
            }

            if (retryAfterSeconds.HasValue)
            {
                context.Response.Headers.RetryAfter = retryAfterSeconds.Value.ToString(CultureInfo.InvariantCulture);
            }

            context.Response.ContentType = "application/json";
            context.Response.StatusCode = (int)code;

            var result = JsonSerializer.Serialize(new
            {
                success = false,
                message = exception.Message,
                type = exception.GetType().Name
            });

            await context.Response.WriteAsync(result);
        }
    }
}

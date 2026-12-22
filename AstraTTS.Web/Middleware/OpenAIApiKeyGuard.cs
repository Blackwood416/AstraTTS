using System.Security.Cryptography;
using System.Text;
using AstraTTS.Core.Core;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Filters;

namespace AstraTTS.Web.Middleware
{
    /// <summary>
    /// OpenAI 兼容端点访问策略：根据 TTSConfig.OpenAIApiKey 决定是否放行。
    /// 每次请求读取当前 SDK 配置，配置热重载后立即生效。
    /// </summary>
    public sealed class OpenAIApiKeyGuard
    {
        private readonly AstraTtsSdk _sdk;
        private readonly ILogger<OpenAIApiKeyGuard> _logger;
        private int _unauthenticatedWarningLogged;

        public OpenAIApiKeyGuard(AstraTtsSdk sdk, ILogger<OpenAIApiKeyGuard> logger)
        {
            _sdk = sdk;
            _logger = logger;
        }

        /// <summary>返回 null 表示放行；否则返回应写入的 HTTP 状态码与错误消息。</summary>
        public OpenAIKeyAuthorizationFailure? Authorize(HttpContext context)
        {
            var expectedKey = _sdk.Config.OpenAIApiKey;
            if (string.IsNullOrEmpty(expectedKey))
            {
                if (Interlocked.Exchange(ref _unauthenticatedWarningLogged, 1) == 0)
                {
                    _logger.LogWarning(
                        "[AstraTTS.Web] OpenAI endpoints are enabled without OpenAIApiKey; /v1 endpoints are unauthenticated. " +
                        "Set OpenAIApiKey in config.yaml to require Authorization: Bearer <key> or X-Api-Key: <key>.");
                }
                return null;
            }

            var providedKeys = ExtractProvidedKeys(context.Request);
            if (providedKeys.Count == 0)
            {
                return new OpenAIKeyAuthorizationFailure(
                    StatusCodes.Status401Unauthorized,
                    "OpenAI API key is required. Provide Authorization: Bearer <key> or X-Api-Key: <key>.");
            }

            foreach (var provided in providedKeys)
            {
                if (FixedTimeEquals(provided, expectedKey)) return null;
            }

            return new OpenAIKeyAuthorizationFailure(
                StatusCodes.Status401Unauthorized,
                "Invalid OpenAI API key.");
        }

        private static List<string> ExtractProvidedKeys(HttpRequest request)
        {
            var keys = new List<string>();

            var apiKey = request.Headers["X-Api-Key"].ToString();
            if (!string.IsNullOrEmpty(apiKey))
            {
                var trimmed = apiKey.Trim();
                if (trimmed.Length > 0) keys.Add(trimmed);
            }

            var authorization = request.Headers.Authorization.ToString();
            if (!string.IsNullOrEmpty(authorization)
                && authorization.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
            {
                var token = authorization.Substring("Bearer ".Length).Trim();
                if (token.Length > 0) keys.Add(token);
            }

            return keys;
        }

        /// <summary>
        /// 先对两侧做 SHA-256 再定长比较，避免直接比较字符串时的长度/前缀时序泄漏。
        /// </summary>
        private static bool FixedTimeEquals(string provided, string expected)
        {
            var providedHash = SHA256.HashData(Encoding.UTF8.GetBytes(provided));
            var expectedHash = SHA256.HashData(Encoding.UTF8.GetBytes(expected));
            return CryptographicOperations.FixedTimeEquals(providedHash, expectedHash);
        }
    }

    public readonly record struct OpenAIKeyAuthorizationFailure(int StatusCode, string Message);

    /// <summary>
    /// 标记需要 OpenAI API Key 保护的 MVC 动作。使用授权过滤器，在模型绑定前执行，
    /// 保证无效请求体也不会绕过鉴权检查。
    /// </summary>
    [AttributeUsage(AttributeTargets.Class | AttributeTargets.Method, AllowMultiple = false, Inherited = true)]
    public sealed class OpenAIApiKeyAttribute : Attribute, IAuthorizationFilter
    {
        public void OnAuthorization(AuthorizationFilterContext context)
        {
            var guard = context.HttpContext.RequestServices.GetRequiredService<OpenAIApiKeyGuard>();
            var failure = guard.Authorize(context.HttpContext);
            if (failure is not { } denied) return;

            if (denied.StatusCode == StatusCodes.Status401Unauthorized)
            {
                context.HttpContext.Response.Headers.WWWAuthenticate = "Bearer";
            }

            context.Result = new ObjectResult(new
            {
                error = new
                {
                    message = denied.Message,
                    type = "invalid_request_error",
                    param = (string?)null,
                    code = "invalid_api_key"
                }
            })
            {
                StatusCode = denied.StatusCode
            };
        }
    }
}

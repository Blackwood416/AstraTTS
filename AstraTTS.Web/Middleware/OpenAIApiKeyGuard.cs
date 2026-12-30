using System.Security.Cryptography;
using System.Text;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Filters;

namespace AstraTTS.Web.Middleware
{
    /// <summary>
    /// OpenAI 兼容端点 (/v1/*) 访问策略：
    /// 每次请求动态读取当前 SDK 配置，配置热重载后立即生效。
    /// 接受 OpenAIApiKey（非空时优先），未设置时回退到 TtsApiKey；
    /// 当 EnableAdminEndpoints=true 且已配置 AdminApiKey 时同时接受有效的 AdminApiKey。
    /// 未配置任何密钥时仅放行本机直连回环请求，非回环或反代转发请求返回 403。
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
            var config = _sdk.Config;
            var acceptedKeys = ResolveAcceptedKeys(config);

            if (acceptedKeys.Count == 0)
            {
                if (!AdminEndpointGuard.IsDirectLoopbackRequest(context))
                {
                    return new OpenAIKeyAuthorizationFailure(
                        StatusCodes.Status403Forbidden,
                        $"OpenAI endpoints require OpenAIApiKey (or {TTSConfig.OpenAIApiKeyEnvVar} / TtsApiKey / AdminApiKey) for non-loopback or proxy-forwarded requests.");
                }

                if (Interlocked.Exchange(ref _unauthenticatedWarningLogged, 1) == 0)
                {
                    _logger.LogWarning(
                        "[AstraTTS.Web] OpenAI endpoints are enabled without OpenAIApiKey/TtsApiKey/AdminApiKey; allowing direct loopback requests only. " +
                        "Set OpenAIApiKey in config.yaml or {EnvVar} to allow authenticated remote access.",
                        TTSConfig.OpenAIApiKeyEnvVar);
                }
                return null;
            }

            var providedKeys = ExtractProvidedKeys(context.Request);
            if (providedKeys.Count == 0)
            {
                return new OpenAIKeyAuthorizationFailure(
                    StatusCodes.Status401Unauthorized,
                    "OpenAI API key is required. Provide Authorization: Bearer <key>, X-Api-Key: <key>, or X-Admin-Key: <key>.");
            }

            foreach (var provided in providedKeys)
            {
                foreach (var expected in acceptedKeys)
                {
                    if (FixedTimeEquals(provided, expected)) return null;
                }
            }

            return new OpenAIKeyAuthorizationFailure(
                StatusCodes.Status401Unauthorized,
                "Invalid OpenAI API key.");
        }

        private static List<string> ResolveAcceptedKeys(TTSConfig config)
        {
            var accepted = new List<string>(2);

            var primaryKey = !string.IsNullOrEmpty(config.OpenAIApiKey)
                ? config.OpenAIApiKey
                : config.TtsApiKey;
            if (!string.IsNullOrEmpty(primaryKey))
            {
                accepted.Add(primaryKey);
            }

            if (config.EnableAdminEndpoints && !string.IsNullOrEmpty(config.AdminApiKey))
            {
                accepted.Add(config.AdminApiKey);
            }

            return accepted;
        }

        private static List<string> ExtractProvidedKeys(HttpRequest request)
        {
            var keys = new List<string>(3);

            var apiKey = request.Headers["X-Api-Key"].ToString();
            if (!string.IsNullOrEmpty(apiKey))
            {
                var trimmed = apiKey.Trim();
                if (trimmed.Length > 0) keys.Add(trimmed);
            }

            var adminKey = request.Headers["X-Admin-Key"].ToString();
            if (!string.IsNullOrEmpty(adminKey))
            {
                var trimmed = adminKey.Trim();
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

            context.Result = OpenAIErrorResponses.CreateResult(
                denied.StatusCode,
                denied.Message,
                OpenAIErrorResponses.InvalidRequestError,
                param: null,
                code: denied.StatusCode == StatusCodes.Status401Unauthorized ? "invalid_api_key" : null);
        }
    }
}

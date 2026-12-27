using System.Security.Cryptography;
using System.Text;
using AstraTTS.Core.Core;

namespace AstraTTS.Web.Middleware
{
    /// <summary>
    /// 管理端点访问策略：根据 TTSConfig.EnableAdminEndpoints / AdminApiKey 决定是否放行。
    /// 每次请求读取当前 SDK 配置，配置热重载后立即生效。
    /// </summary>
    public sealed class AdminEndpointGuard
    {
        private readonly AstraTtsSdk _sdk;
        private readonly ILogger<AdminEndpointGuard> _logger;
        private int _unauthenticatedWarningLogged;

        public AdminEndpointGuard(AstraTtsSdk sdk, ILogger<AdminEndpointGuard> logger)
        {
            _sdk = sdk;
            _logger = logger;
        }

        /// <summary>返回 null 表示放行；否则返回应写入的 HTTP 状态码与错误消息。</summary>
        public AdminAuthorizationFailure? Authorize(HttpContext context)
        {
            var config = _sdk.Config;

            if (!config.EnableAdminEndpoints)
            {
                return new AdminAuthorizationFailure(
                    StatusCodes.Status403Forbidden,
                    "Admin endpoints are disabled. Set EnableAdminEndpoints=true in config.yaml to enable them.");
            }

            var expectedKey = config.AdminApiKey;
            if (string.IsNullOrEmpty(expectedKey))
            {
                if (Interlocked.Exchange(ref _unauthenticatedWarningLogged, 1) == 0)
                {
                    _logger.LogWarning(
                        "[AstraTTS.Web] Admin endpoints are enabled without AdminApiKey; admin endpoints are unauthenticated. " +
                        "Set AdminApiKey in config.yaml to require Authorization: Bearer <key> or X-Admin-Key: <key>.");
                }
                return null;
            }

            var providedKeys = ExtractProvidedKeys(context.Request);
            if (providedKeys.Count == 0)
            {
                return new AdminAuthorizationFailure(
                    StatusCodes.Status401Unauthorized,
                    "Admin API key is required. Provide Authorization: Bearer <key> or X-Admin-Key: <key>.");
            }

            foreach (var provided in providedKeys)
            {
                if (FixedTimeEquals(provided, expectedKey)) return null;
            }

            return new AdminAuthorizationFailure(
                StatusCodes.Status403Forbidden,
                "Invalid admin API key.");
        }

        /// <summary>
        /// 检查请求是否携带了有效的管理员凭据（要求 EnableAdminEndpoints=true 且已配置非空 AdminApiKey 且凭据匹配）。
        /// 用于同时支持会话令牌与管理员凭据的端点，避免未配置 AdminApiKey 时绕过会话令牌鉴权。
        /// </summary>
        public bool HasValidAdminCredentials(HttpContext context)
        {
            var config = _sdk.Config;
            if (!config.EnableAdminEndpoints || string.IsNullOrEmpty(config.AdminApiKey))
                return false;

            return Authorize(context) == null;
        }

        private static List<string> ExtractProvidedKeys(HttpRequest request)
        {
            var keys = new List<string>();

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

    public readonly record struct AdminAuthorizationFailure(int StatusCode, string Message);
}

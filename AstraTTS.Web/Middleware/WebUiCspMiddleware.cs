namespace AstraTTS.Web.Middleware
{
    /// <summary>
    /// 为 WebUI 路由设置严格的 Content-Security-Policy 响应头（纵深防御，避免 DOM XSS 窃取 AdminApiKey）。
    /// 跳过 /scalar 路由，避免阻止 Scalar API 参考页面加载其自身资源。
    /// </summary>
    public class WebUiCspMiddleware
    {
        public const string ContentSecurityPolicyHeader = "Content-Security-Policy";

        public const string Policy =
            "default-src 'self'; " +
            "script-src 'self'; " +
            "object-src 'none'; " +
            "base-uri 'self'; " +
            "frame-ancestors 'none'; " +
            "connect-src 'self'; " +
            "media-src 'self' blob:; " +
            "img-src 'self' data: blob:; " +
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; " +
            "font-src 'self' https://fonts.gstatic.com";

        private readonly RequestDelegate _next;

        public WebUiCspMiddleware(RequestDelegate next)
        {
            _next = next;
        }

        public static bool ShouldSkip(PathString path)
        {
            return path.StartsWithSegments("/scalar", StringComparison.OrdinalIgnoreCase);
        }

        public Task InvokeAsync(HttpContext context)
        {
            if (!ShouldSkip(context.Request.Path))
            {
                context.Response.Headers[ContentSecurityPolicyHeader] = Policy;
            }

            return _next(context);
        }
    }
}

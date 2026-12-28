using System.Net;

namespace AstraTTS.Web.Middleware
{
    /// <summary>
    /// 在 ForwardedHeadersMiddleware 改写 RemoteIpAddress 与剥离代理头之前，
    /// 记录原始传输层对端 IP 与代理转发头的存在状态（请求作用域）。
    /// </summary>
    public sealed record PreForwardingConnectionSnapshot(
        IPAddress? RemoteIpAddress,
        bool HasProxyForwardedHeaders)
    {
        private static readonly object HttpContextItemKey = new();

        public static PreForwardingConnectionSnapshot Capture(HttpContext context)
        {
            var snapshot = new PreForwardingConnectionSnapshot(
                context.Connection.RemoteIpAddress,
                AdminEndpointGuard.HasProxyForwardedHeaders(context.Request));
            Set(context, snapshot);
            return snapshot;
        }

        public static void Set(HttpContext context, PreForwardingConnectionSnapshot snapshot)
        {
            context.Items[HttpContextItemKey] = snapshot;
        }

        public static bool TryGet(HttpContext context, out PreForwardingConnectionSnapshot snapshot)
        {
            if (context.Items.TryGetValue(HttpContextItemKey, out var value)
                && value is PreForwardingConnectionSnapshot typed)
            {
                snapshot = typed;
                return true;
            }

            snapshot = null!;
            return false;
        }
    }
}

namespace AstraTTS.Web.Configuration
{
    public static class RateLimitingPolicyNames
    {
        public const string Synthesis = "synthesis";
    }

    public static class HttpHardeningDefaults
    {
        /// <summary>
        /// 默认最大请求体大小（1 MiB），足够覆盖单次与批量 JSON 合成请求（20,000 字符以内），同时限制大包滥用。
        /// </summary>
        public const long MaxRequestBodySizeBytes = 1 * 1024 * 1024;
    }

    public sealed class SecurityOptions
    {
        public const string SectionName = "Security";

        /// <summary>
        /// 是否在非 Development 环境下显式开启 /openapi 与 /scalar 文档端点（生产默认关闭）。
        /// </summary>
        public bool EnableApiDocs { get; set; } = false;
    }

    public sealed class RateLimitingOptions
    {
        public const string SectionName = "RateLimiting";

        /// <summary>是否启用合成端点速率限制。</summary>
        public bool Enabled { get; set; } = true;

        /// <summary>单个时间窗口内每个客户端 IP 允许的最大请求数。</summary>
        public int PermitLimit { get; set; } = 60;

        /// <summary>固定时间窗口长度（秒）。</summary>
        public int WindowSeconds { get; set; } = 60;

        /// <summary>超出配额时允许排队等待的请求数（0 表示立即返回 429）。</summary>
        public int QueueLimit { get; set; } = 0;
    }
}

using System.Collections.Concurrent;
using System.Threading.RateLimiting;

namespace AstraTTS.Web.Configuration
{
    /// <summary>
    /// 共享的合成端点按客户端 IP 固定窗口限流器：
    /// 供 RateLimitingPolicyNames.Synthesis 中间件（每次 HTTP 请求消耗 1 个配额）
    /// 与批量合成接口（按 batch 条目数补扣额外配额）共用同一份窗口预算。
    /// </summary>
    public sealed class SynthesisRateLimiter
    {
        private readonly ConcurrentDictionary<string, FixedWindowRateLimiter> _limiters = new(StringComparer.Ordinal);

        public bool IsEnabled { get; }
        public int PermitLimit { get; }
        public int WindowSeconds { get; }
        public int QueueLimit { get; }

        public SynthesisRateLimiter(bool enabled, int permitLimit, int windowSeconds, int queueLimit)
        {
            IsEnabled = enabled;
            PermitLimit = Math.Max(1, permitLimit);
            WindowSeconds = Math.Max(1, windowSeconds);
            QueueLimit = Math.Max(0, queueLimit);
        }

        public static string ResolvePartitionKey(HttpContext context)
        {
            return context.Connection.RemoteIpAddress?.ToString() ?? "unknown";
        }

        public FixedWindowRateLimiter GetOrCreateLimiter(string partitionKey)
        {
            return _limiters.GetOrAdd(partitionKey, _ => new FixedWindowRateLimiter(new FixedWindowRateLimiterOptions
            {
                PermitLimit = PermitLimit,
                Window = TimeSpan.FromSeconds(WindowSeconds),
                QueueProcessingOrder = QueueProcessingOrder.OldestFirst,
                QueueLimit = QueueLimit,
                AutoReplenishment = true
            }));
        }

        /// <summary>
        /// 为批量请求补扣超出首条（已由 HTTP 中间件消耗 1 个配额）的额外配额。
        /// </summary>
        public async ValueTask<(bool Acquired, TimeSpan? RetryAfter)> TryAcquireAdditionalForBatchAsync(
            HttpContext context,
            int totalItems,
            CancellationToken cancellationToken = default)
        {
            if (!IsEnabled || totalItems <= 1)
            {
                return (true, null);
            }

            if (totalItems > PermitLimit)
            {
                return (false, TimeSpan.FromSeconds(WindowSeconds));
            }

            int additionalPermits = totalItems - 1;
            var limiter = GetOrCreateLimiter(ResolvePartitionKey(context));
            using var lease = await limiter.AcquireAsync(additionalPermits, cancellationToken);
            if (lease.IsAcquired)
            {
                return (true, null);
            }

            if (lease.TryGetMetadata(MetadataName.RetryAfter, out var retryAfter))
            {
                return (false, retryAfter);
            }

            return (false, TimeSpan.FromSeconds(WindowSeconds));
        }
    }
}

using System.Collections.Concurrent;
using System.Threading.RateLimiting;

namespace AstraTTS.Web.Configuration
{
    /// <summary>
    /// 共享的合成端点按客户端 IP 固定窗口限流器：
    /// 供 RateLimitingPolicyNames.Synthesis 中间件（每次 HTTP 请求消耗 1 个配额）
    /// 与批量合成接口（按 batch 条目数补扣额外配额）共用同一份窗口预算。
    /// 每个分区由一个包装器持有底层 FixedWindowRateLimiter；ASP.NET Core 分区缓存回收时
    /// 调用包装器 Dispose 会同时从本表移除并释放底层 limiter，避免共享实例被回收后继续复用。
    /// </summary>
    public sealed class SynthesisRateLimiter : IDisposable
    {
        private readonly ConcurrentDictionary<string, SynthesisPartitionRateLimiter> _limiters = new(StringComparer.Ordinal);
        private int _disposed;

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

        public RateLimiter GetOrCreateLimiter(string partitionKey)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            while (true)
            {
                var limiter = _limiters.GetOrAdd(partitionKey, static (key, owner) =>
                    new SynthesisPartitionRateLimiter(owner, key, owner.CreateInnerLimiter()), this);
                if (!limiter.IsDisposed)
                    return limiter;
                _limiters.TryRemove(new KeyValuePair<string, SynthesisPartitionRateLimiter>(partitionKey, limiter));
            }
        }

        private FixedWindowRateLimiter CreateInnerLimiter() => new(new FixedWindowRateLimiterOptions
        {
            PermitLimit = PermitLimit,
            Window = TimeSpan.FromSeconds(WindowSeconds),
            QueueProcessingOrder = QueueProcessingOrder.OldestFirst,
            QueueLimit = QueueLimit,
            AutoReplenishment = true
        });

        private void RemovePartition(string partitionKey, SynthesisPartitionRateLimiter limiter)
        {
            _limiters.TryRemove(new KeyValuePair<string, SynthesisPartitionRateLimiter>(partitionKey, limiter));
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
            string key = ResolvePartitionKey(context);
            for (int attempt = 0; attempt < 2; attempt++)
            {
                var limiter = GetOrCreateLimiter(key);
                try
                {
                    using var lease = await limiter.AcquireAsync(additionalPermits, cancellationToken).ConfigureAwait(false);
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
                catch (ObjectDisposedException) when (attempt == 0)
                {
                    // Partition was evicted between lookup and acquire; retry with a fresh partition.
                }
            }

            return (false, TimeSpan.FromSeconds(WindowSeconds));
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
                return;
            var collection = (ICollection<KeyValuePair<string, SynthesisPartitionRateLimiter>>)_limiters;
            foreach (var pair in _limiters)
            {
                if (collection.Remove(pair))
                    pair.Value.DisposeFromOwner();
            }
        }

        private sealed class SynthesisPartitionRateLimiter : RateLimiter
        {
            private readonly SynthesisRateLimiter _owner;
            private readonly string _key;
            private readonly FixedWindowRateLimiter _inner;
            private int _disposed;

            public SynthesisPartitionRateLimiter(SynthesisRateLimiter owner, string key, FixedWindowRateLimiter inner)
            {
                _owner = owner;
                _key = key;
                _inner = inner;
            }

            public bool IsDisposed => Volatile.Read(ref _disposed) != 0;
            public override TimeSpan? IdleDuration => _inner.IdleDuration;

            private void Touch()
            {
                ObjectDisposedException.ThrowIf(IsDisposed, this);
            }

            protected override RateLimitLease AttemptAcquireCore(int permitCount)
            {
                Touch();
                return _inner.AttemptAcquire(permitCount);
            }

            protected override ValueTask<RateLimitLease> AcquireAsyncCore(int permitCount, CancellationToken cancellationToken)
            {
                Touch();
                return _inner.AcquireAsync(permitCount, cancellationToken);
            }

            public override RateLimiterStatistics? GetStatistics() => _inner.GetStatistics();

            protected override void Dispose(bool disposing)
            {
                if (!disposing) return;
                DisposeFromOwner();
            }

            public void DisposeFromOwner()
            {
                if (Interlocked.Exchange(ref _disposed, 1) != 0)
                    return;
                _owner.RemovePartition(_key, this);
                _inner.Dispose();
            }
        }
    }
}

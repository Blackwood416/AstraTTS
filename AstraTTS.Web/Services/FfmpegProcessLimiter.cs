using System;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Core;

namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 限制 OpenAI Audio 端点并发运行的 ffmpeg 子进程数量，避免高并发转码打满 CPU。
    /// </summary>
    public sealed class FfmpegProcessLimiter : IDisposable
    {
        private readonly SemaphoreSlim _semaphore;
        private readonly int _maxConcurrency;
        private int _activeCount;
        private bool _disposed;

        public FfmpegProcessLimiter(AstraTtsSdk sdk)
            : this(sdk?.Config.MaxConcurrentFfmpeg ?? 2)
        {
        }

        public FfmpegProcessLimiter(int maxConcurrency)
        {
            _maxConcurrency = Math.Max(1, maxConcurrency);
            _semaphore = new SemaphoreSlim(_maxConcurrency, _maxConcurrency);
        }

        /// <summary>最大并发 ffmpeg 进程数。</summary>
        public int MaxConcurrency => _maxConcurrency;

        /// <summary>当前正在运行的 ffmpeg 进程数。</summary>
        public int ActiveCount => Volatile.Read(ref _activeCount);

        /// <summary>
        /// 获取一个 ffmpeg 执行槽位。超时抛出 <see cref="TtsQueueTimeoutException"/>，
        /// 客户端取消抛出 <see cref="OperationCanceledException"/>。
        /// </summary>
        public async Task<IDisposable> AcquireAsync(int timeoutMs, CancellationToken cancellationToken)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(FfmpegProcessLimiter));

            cancellationToken.ThrowIfCancellationRequested();

            bool acquired;
            if (timeoutMs > 0)
            {
                acquired = await _semaphore.WaitAsync(timeoutMs, cancellationToken).ConfigureAwait(false);
            }
            else
            {
                await _semaphore.WaitAsync(cancellationToken).ConfigureAwait(false);
                acquired = true;
            }

            if (!acquired)
            {
                throw new TtsQueueTimeoutException(
                    timeoutMs,
                    $"Timed out waiting for an available ffmpeg encoding slot after {timeoutMs} ms.");
            }

            Interlocked.Increment(ref _activeCount);
            return new SlotLease(this);
        }

        private void Release()
        {
            Interlocked.Decrement(ref _activeCount);
            try
            {
                _semaphore.Release();
            }
            catch (ObjectDisposedException)
            {
                // limiter disposed while in-flight
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _semaphore.Dispose();
        }

        private sealed class SlotLease : IDisposable
        {
            private FfmpegProcessLimiter? _owner;

            public SlotLease(FfmpegProcessLimiter owner)
            {
                _owner = owner;
            }

            public void Dispose()
            {
                Interlocked.Exchange(ref _owner, null)?.Release();
            }
        }
    }
}

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;

namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 限制 OpenAI Audio 端点并发运行的 ffmpeg 子进程数量，避免高并发转码打满 CPU。
    /// 支持在运行时通过 <see cref="AstraTtsSdk.Config"/> / <see cref="AstraTtsSdk.ConfigChanged"/> 动态调整并发上限，
    /// 调整上限时不会中断或破坏在途的 ffmpeg 子进程。
    /// </summary>
    public sealed class FfmpegProcessLimiter : IDisposable
    {
        private sealed class Waiter
        {
            public TaskCompletionSource<IDisposable> Tcs { get; } =
                new(TaskCreationOptions.RunContinuationsAsynchronously);
            public LinkedListNode<Waiter>? Node { get; set; }
            public bool Completed { get; set; }
            public CancellationTokenRegistration CancelRegistration { get; set; }
            public Timer? TimeoutTimer { get; set; }
        }

        private readonly object _gate = new();
        private readonly LinkedList<Waiter> _waiters = new();
        private readonly AstraTtsSdk? _sdk;
        private readonly Func<int>? _maxConcurrencyProvider;
        private readonly Func<int>? _maxQueueDepthProvider;
        private readonly Func<int>? _retryAfterSecondsProvider;
        private int _lastKnownLimit;
        private int _lastKnownMaxQueueDepth;
        private int _lastKnownRetryAfterSeconds;
        private int _activeCount;
        private int _queuedCount;
        private bool _disposed;

        public FfmpegProcessLimiter(AstraTtsSdk sdk)
        {
            _sdk = sdk;
            if (sdk != null)
            {
                _maxConcurrencyProvider = () => sdk.Config.MaxConcurrentFfmpeg;
                _maxQueueDepthProvider = () => sdk.Config.MaxFfmpegQueueDepth;
                _retryAfterSecondsProvider = () => sdk.Config.QueueRetryAfterSeconds;
                _lastKnownLimit = ReadLimit();
                _lastKnownMaxQueueDepth = ReadMaxQueueDepth();
                _lastKnownRetryAfterSeconds = ReadRetryAfterSeconds();
                _sdk.ConfigChanged += OnConfigChanged;
            }
            else
            {
                _lastKnownLimit = 2;
                _lastKnownMaxQueueDepth = 16;
                _lastKnownRetryAfterSeconds = 1;
            }
        }

        public FfmpegProcessLimiter(int maxConcurrency, int maxQueueDepth = 16, int retryAfterSeconds = 1)
        {
            _lastKnownLimit = Math.Max(1, maxConcurrency);
            _lastKnownMaxQueueDepth = maxQueueDepth;
            _lastKnownRetryAfterSeconds = Math.Max(1, retryAfterSeconds);
        }

        /// <summary>当前生效的最大并发 ffmpeg 进程数。</summary>
        public int MaxConcurrency => ReadLimit();

        /// <summary>当前生效的最大等待队列深度（0=全忙即拒，&lt;0=不限制）。</summary>
        public int MaxQueueDepth => ReadMaxQueueDepth();

        /// <summary>队列满时建议的 Retry-After 秒数。</summary>
        public int RetryAfterSeconds => ReadRetryAfterSeconds();

        /// <summary>当前正在运行的 ffmpeg 进程数。</summary>
        public int ActiveCount => Volatile.Read(ref _activeCount);

        /// <summary>当前正在排队等待 ffmpeg 槽位的请求数。</summary>
        public int QueuedCount => Volatile.Read(ref _queuedCount);

        /// <summary>
        /// 快速非阻塞准入预检：当所有 ffmpeg 槽位均已占用且等待队列已达上限时，
        /// 抛出 <see cref="TtsQueueFullException"/>，用于在合成前快速返回 HTTP 429。
        /// 常规未满路径完全无锁；仅在疑似已满时加锁二次确认，避免并发瞬间的误判。
        /// </summary>
        public void ThrowIfQueueFull()
        {
            if (Volatile.Read(ref _disposed))
                throw new ObjectDisposedException(nameof(FfmpegProcessLimiter));

            int maxQueueDepth = ReadMaxQueueDepth();
            if (maxQueueDepth < 0)
                return;

            int limit = ReadLimit();
            if (Volatile.Read(ref _activeCount) < limit || Volatile.Read(ref _queuedCount) < maxQueueDepth)
                return;

            lock (_gate)
            {
                if (_disposed)
                    throw new ObjectDisposedException(nameof(FfmpegProcessLimiter));

                if (_activeCount >= limit && _waiters.Count >= maxQueueDepth)
                {
                    throw CreateQueueFullException(maxQueueDepth);
                }
            }
        }

        /// <summary>
        /// 获取一个 ffmpeg 执行槽位。队列已满抛出 <see cref="TtsQueueFullException"/>，
        /// 超时抛出 <see cref="TtsQueueTimeoutException"/>，
        /// 客户端取消抛出 <see cref="OperationCanceledException"/>。
        /// </summary>
        public async Task<IDisposable> AcquireAsync(int timeoutMs, CancellationToken cancellationToken)
        {
            if (Volatile.Read(ref _disposed))
                throw new ObjectDisposedException(nameof(FfmpegProcessLimiter));

            cancellationToken.ThrowIfCancellationRequested();

            int limit = ReadLimit();
            int maxQueueDepth = ReadMaxQueueDepth();
            Waiter? waiter = null;
            List<Waiter>? wokenWaiters = null;
            bool queueFull = false;

            lock (_gate)
            {
                if (_disposed)
                    throw new ObjectDisposedException(nameof(FfmpegProcessLimiter));

                cancellationToken.ThrowIfCancellationRequested();

                if (_activeCount < limit && _waiters.Count > 0)
                {
                    wokenWaiters = DequeueEligibleWaitersLocked(limit);
                }

                if (_activeCount < limit && _waiters.Count == 0)
                {
                    _activeCount++;
                    Volatile.Write(ref _activeCount, _activeCount);
                }
                else if (maxQueueDepth >= 0 && _waiters.Count >= maxQueueDepth)
                {
                    queueFull = true;
                }
                else
                {
                    waiter = new Waiter();
                    waiter.Node = _waiters.AddLast(waiter);
                    Volatile.Write(ref _queuedCount, _waiters.Count);
                }
            }

            if (wokenWaiters != null)
            {
                GrantWaiters(wokenWaiters);
            }

            if (queueFull)
            {
                throw CreateQueueFullException(maxQueueDepth);
            }

            if (waiter == null)
            {
                return new SlotLease(this);
            }

            if (cancellationToken.CanBeCanceled)
            {
                waiter.CancelRegistration = cancellationToken.Register(static state =>
                {
                    var (limiter, w, ct) = ((FfmpegProcessLimiter, Waiter, CancellationToken))state!;
                    limiter.CancelWaiter(w, ct);
                }, (this, waiter, cancellationToken));
            }

            if (timeoutMs > 0)
            {
                waiter.TimeoutTimer = new Timer(static state =>
                {
                    var (limiter, w, timeout) = ((FfmpegProcessLimiter, Waiter, int))state!;
                    limiter.TimeoutWaiter(w, timeout);
                }, (this, waiter, timeoutMs), timeoutMs, Timeout.Infinite);
            }

            try
            {
                return await waiter.Tcs.Task.ConfigureAwait(false);
            }
            finally
            {
                waiter.CancelRegistration.Dispose();
                waiter.TimeoutTimer?.Dispose();
            }
        }

        private void OnConfigChanged(TTSConfig config)
        {
            int limit = Math.Max(1, config.MaxConcurrentFfmpeg);
            Volatile.Write(ref _lastKnownLimit, limit);
            Volatile.Write(ref _lastKnownMaxQueueDepth, config.MaxFfmpegQueueDepth);
            Volatile.Write(ref _lastKnownRetryAfterSeconds, Math.Max(1, config.QueueRetryAfterSeconds));

            List<Waiter>? toGrant = null;
            lock (_gate)
            {
                if (!_disposed)
                {
                    toGrant = DequeueEligibleWaitersLocked(limit);
                }
            }

            if (toGrant != null)
            {
                GrantWaiters(toGrant);
            }
        }

        private int ReadLimit()
        {
            if (_maxConcurrencyProvider == null)
                return Volatile.Read(ref _lastKnownLimit);

            try
            {
                int limit = Math.Max(1, _maxConcurrencyProvider());
                Volatile.Write(ref _lastKnownLimit, limit);
                return limit;
            }
            catch (ObjectDisposedException)
            {
                return Volatile.Read(ref _lastKnownLimit);
            }
        }

        private int ReadMaxQueueDepth()
        {
            if (_maxQueueDepthProvider == null)
                return Volatile.Read(ref _lastKnownMaxQueueDepth);

            try
            {
                int maxQueueDepth = _maxQueueDepthProvider();
                Volatile.Write(ref _lastKnownMaxQueueDepth, maxQueueDepth);
                return maxQueueDepth;
            }
            catch (ObjectDisposedException)
            {
                return Volatile.Read(ref _lastKnownMaxQueueDepth);
            }
        }

        private int ReadRetryAfterSeconds()
        {
            if (_retryAfterSecondsProvider == null)
                return Volatile.Read(ref _lastKnownRetryAfterSeconds);

            try
            {
                int retryAfter = Math.Max(1, _retryAfterSecondsProvider());
                Volatile.Write(ref _lastKnownRetryAfterSeconds, retryAfter);
                return retryAfter;
            }
            catch (ObjectDisposedException)
            {
                return Volatile.Read(ref _lastKnownRetryAfterSeconds);
            }
        }

        private TtsQueueFullException CreateQueueFullException(int maxQueueDepth)
        {
            int retryAfterSeconds = ReadRetryAfterSeconds();
            return new TtsQueueFullException(
                maxQueueDepth,
                retryAfterSeconds,
                priority: null,
                message: $"FFmpeg encoding wait queue is full (max queue depth: {maxQueueDepth}).");
        }

        private void Release()
        {
            int limit = ReadLimit();
            List<Waiter>? toGrant = null;

            lock (_gate)
            {
                if (_activeCount > 0)
                    _activeCount--;
                Volatile.Write(ref _activeCount, _activeCount);

                if (!_disposed)
                {
                    toGrant = DequeueEligibleWaitersLocked(limit);
                }
            }

            if (toGrant != null)
            {
                GrantWaiters(toGrant);
            }
        }

        private List<Waiter>? DequeueEligibleWaitersLocked(int limit)
        {
            List<Waiter>? granted = null;
            while (_activeCount < limit && _waiters.First != null)
            {
                var node = _waiters.First;
                _waiters.RemoveFirst();
                Volatile.Write(ref _queuedCount, _waiters.Count);
                var waiter = node.Value;
                waiter.Node = null;
                if (waiter.Completed) continue;

                waiter.Completed = true;
                _activeCount++;
                Volatile.Write(ref _activeCount, _activeCount);
                granted ??= new List<Waiter>();
                granted.Add(waiter);
            }
            return granted;
        }

        private void GrantWaiters(List<Waiter> waiters)
        {
            foreach (var waiter in waiters)
            {
                if (!waiter.Tcs.TrySetResult(new SlotLease(this)))
                {
                    Release();
                }
            }
        }

        private void CancelWaiter(Waiter waiter, CancellationToken ct)
        {
            lock (_gate)
            {
                if (waiter.Completed) return;
                waiter.Completed = true;
                if (waiter.Node != null)
                {
                    _waiters.Remove(waiter.Node);
                    Volatile.Write(ref _queuedCount, _waiters.Count);
                    waiter.Node = null;
                }
            }

            waiter.Tcs.TrySetCanceled(ct);
        }

        private void TimeoutWaiter(Waiter waiter, int timeoutMs)
        {
            lock (_gate)
            {
                if (waiter.Completed) return;
                waiter.Completed = true;
                if (waiter.Node != null)
                {
                    _waiters.Remove(waiter.Node);
                    Volatile.Write(ref _queuedCount, _waiters.Count);
                    waiter.Node = null;
                }
            }

            waiter.Tcs.TrySetException(new TtsQueueTimeoutException(
                timeoutMs,
                $"Timed out waiting for an available ffmpeg encoding slot after {timeoutMs} ms."));
        }

        public void Dispose()
        {
            List<Waiter>? pending = null;
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;

                if (_waiters.Count > 0)
                {
                    pending = new List<Waiter>(_waiters.Count);
                    while (_waiters.First != null)
                    {
                        var waiter = _waiters.First.Value;
                        _waiters.RemoveFirst();
                        waiter.Node = null;
                        if (!waiter.Completed)
                        {
                            waiter.Completed = true;
                            pending.Add(waiter);
                        }
                    }
                    Volatile.Write(ref _queuedCount, 0);
                }
            }

            if (_sdk != null)
            {
                _sdk.ConfigChanged -= OnConfigChanged;
            }

            if (pending != null)
            {
                foreach (var waiter in pending)
                {
                    waiter.Tcs.TrySetException(new ObjectDisposedException(nameof(FfmpegProcessLimiter)));
                }
            }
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

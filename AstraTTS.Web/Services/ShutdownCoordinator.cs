using AstraTTS.Web.Configuration;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 分阶段停机协调器：订阅 <see cref="IHostApplicationLifetime.ApplicationStopping"/>，
    /// 立即暴露 <see cref="IsShuttingDown"/> 使 /readyz 摘流并拒绝新会话，
    /// 经过 <see cref="DrainGracePeriod"/> 后触发 <see cref="DrainExpiredToken"/> 协同取消剩余在途流。
    /// </summary>
    public sealed class ShutdownCoordinator : IDisposable
    {
        private readonly CancellationTokenSource _drainExpiredCts = new();
        private readonly CancellationToken _drainExpiredToken;
        private readonly CancellationTokenRegistration _stoppingRegistration;
        private readonly ILogger<ShutdownCoordinator> _logger;
        private readonly TimeProvider _timeProvider;
        private readonly object _timerLock = new();
        private ITimer? _drainTimer;
        private int _isShuttingDown;
        private bool _disposed;

        public ShutdownCoordinator(
            IHostApplicationLifetime lifetime,
            ShutdownOptions? options = null,
            ILogger<ShutdownCoordinator>? logger = null,
            TimeProvider? timeProvider = null)
        {
            if (lifetime == null) throw new ArgumentNullException(nameof(lifetime));

            var normalized = (options ?? new ShutdownOptions()).Normalize();
            DrainGracePeriod = normalized.DrainGracePeriod;
            HostShutdownTimeout = normalized.HostShutdownTimeout;
            _logger = logger ?? NullLogger<ShutdownCoordinator>.Instance;
            _timeProvider = timeProvider ?? TimeProvider.System;
            _drainExpiredToken = _drainExpiredCts.Token;

            _stoppingRegistration = lifetime.ApplicationStopping.Register(
                static state => ((ShutdownCoordinator)state!).OnApplicationStopping(),
                this);
        }

        /// <summary>宿主是否已进入停机摘流阶段。</summary>
        public bool IsShuttingDown => Volatile.Read(ref _isShuttingDown) != 0;

        /// <summary>宽限期到期后触发的协同取消令牌。</summary>
        public CancellationToken DrainExpiredToken => _drainExpiredToken;

        /// <summary>停机摘流宽限期（严格短于 HostShutdownTimeout）。</summary>
        public TimeSpan DrainGracePeriod { get; }

        /// <summary>宿主总停机超时。</summary>
        public TimeSpan HostShutdownTimeout { get; }

        private void OnApplicationStopping()
        {
            if (Interlocked.Exchange(ref _isShuttingDown, 1) != 0)
                return;

            _logger.LogInformation(
                "[AstraTTS] Host shutdown initiated; readiness probe disabled. Draining in-flight requests for {DrainGracePeriodSeconds:0.###}s (host timeout {HostShutdownTimeoutSeconds:0.###}s).",
                DrainGracePeriod.TotalSeconds,
                HostShutdownTimeout.TotalSeconds);

            if (DrainGracePeriod <= TimeSpan.Zero)
            {
                OnDrainExpired();
                return;
            }

            lock (_timerLock)
            {
                if (_disposed) return;
                _drainTimer = _timeProvider.CreateTimer(
                    static state => ((ShutdownCoordinator)state!).OnDrainExpired(),
                    this,
                    DrainGracePeriod,
                    Timeout.InfiniteTimeSpan);
            }
        }

        private void OnDrainExpired()
        {
            lock (_timerLock)
            {
                if (_disposed) return;
                _drainTimer?.Dispose();
                _drainTimer = null;
            }

            _logger.LogInformation("[AstraTTS] Shutdown drain grace period expired; cancelling remaining active streams.");
            try
            {
                _drainExpiredCts.Cancel();
            }
            catch (ObjectDisposedException)
            {
                // Coordinator already disposed.
            }
            catch (AggregateException ex)
            {
                _logger.LogWarning(ex, "[AstraTTS] One or more shutdown drain cancellation callbacks threw an exception.");
            }
        }

        public void Dispose()
        {
            _stoppingRegistration.Dispose();

            lock (_timerLock)
            {
                if (_disposed) return;
                _disposed = true;
                _drainTimer?.Dispose();
                _drainTimer = null;
            }

            _drainExpiredCts.Dispose();
        }
    }
}

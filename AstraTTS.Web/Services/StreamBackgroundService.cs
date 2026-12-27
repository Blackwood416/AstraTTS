using System.Diagnostics;
using AstraTTS.Core.Core;

namespace AstraTTS.Web.Services
{
    public class StreamBackgroundService : BackgroundService
    {
        private static readonly TimeSpan DefaultPollInterval = TimeSpan.FromSeconds(1);
        private static readonly TimeSpan DefaultEvictionInterval = TimeSpan.FromSeconds(10);

        private readonly StreamSessionManager _sessionManager;
        private readonly AstraTtsSdk _sdk;
        private readonly ILogger<StreamBackgroundService> _logger;
        private readonly TimeSpan _pollInterval;
        private readonly TimeSpan _evictionInterval;

        public StreamBackgroundService(StreamSessionManager sessionManager, AstraTtsSdk sdk, ILogger<StreamBackgroundService> logger)
            : this(sessionManager, sdk, logger, DefaultPollInterval, DefaultEvictionInterval)
        {
        }

        internal StreamBackgroundService(
            StreamSessionManager sessionManager,
            AstraTtsSdk sdk,
            ILogger<StreamBackgroundService> logger,
            TimeSpan pollInterval,
            TimeSpan evictionInterval)
        {
            _sessionManager = sessionManager;
            _sdk = sdk;
            _logger = logger;
            _pollInterval = pollInterval > TimeSpan.Zero ? pollInterval : DefaultPollInterval;
            _evictionInterval = evictionInterval > TimeSpan.Zero ? evictionInterval : DefaultEvictionInterval;
        }

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            long lastEvictionTimestamp = Stopwatch.GetTimestamp();
            while (!stoppingToken.IsCancellationRequested)
            {
                try
                {
                    await Task.Delay(_pollInterval, stoppingToken);

                    _sessionManager.CleanupOldSessions(TimeSpan.FromMinutes(5));

                    if (Stopwatch.GetElapsedTime(lastEvictionTimestamp) >= _evictionInterval)
                    {
                        lastEvictionTimestamp = Stopwatch.GetTimestamp();
                        int evicted = _sdk.EvictIdleModelPools();
                        if (evicted > 0)
                        {
                            _logger.LogInformation("Evicted {EvictedCount} idle model pool(s).", evicted);
                        }
                    }
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch (ObjectDisposedException) when (stoppingToken.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Error in StreamBackgroundService");
                }
            }
        }
    }
}

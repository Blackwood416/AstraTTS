using AstraTTS.Core.Core;
using Microsoft.Extensions.Hosting;

namespace AstraTTS.Web
{
    public class TtsWarmupService : BackgroundService
    {
        private readonly AstraTtsSdk _sdk;

        public TtsWarmupService(AstraTtsSdk sdk)
        {
            _sdk = sdk;
        }

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            await Task.Yield();
            Console.WriteLine("[AstraTTS] Starting SDK Initialization...");
            try
            {
                await Task.Run(() => _sdk.InitializeAsync(), stoppingToken);
                Console.WriteLine("[AstraTTS] SDK Initialized Successfully.");
            }
            catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
            {
                // Graceful shutdown
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[AstraTTS] SDK Initialization failed (server remains alive for /healthz and WebUI configuration): {ex.Message}");
            }
        }
    }
}

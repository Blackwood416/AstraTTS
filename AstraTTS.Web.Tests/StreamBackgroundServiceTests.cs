using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class StreamBackgroundServiceTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            private int _disposeCount;

            public string? ModelId { get; private set; }
            public int DisposeCount => Volatile.Read(ref _disposeCount);
            public int SamplingRate => 32000;

            public Task LoadAsync(TTSConfig config)
            {
                ModelId = Path.GetFileName(config.UseEngineV2 ? config.ModelsV2Dir : config.ModelsV1Dir);
                return Task.CompletedTask;
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                return Task.FromResult(new TtsResult
                {
                    Audio = new[] { 0.1f },
                    TokenCount = 1,
                    SampleRate = SamplingRate
                });
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new[] { 0.1f };
            }

            public void Dispose()
            {
                Interlocked.Increment(ref _disposeCount);
            }
        }

        [Fact]
        public async Task ExecuteAsync_PeriodicallyEvictsIdleNonDefaultPools_WithoutTraffic_AndKeepsReadyz200()
        {
            var config = new TTSConfig
            {
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                ModelPoolIdleTimeoutSeconds = 60,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default" },
                    new Avatar { Id = "v5", ModelId = "v5model" }
                }
            };

            DateTime now = new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            var clockLock = new object();
            DateTime GetNow()
            {
                lock (clockLock) return now;
            }

            var engines = new ConcurrentBag<FakeEngine>();
            using var sdk = new AstraTtsSdk(config, _ =>
            {
                var engine = new FakeEngine();
                engines.Add(engine);
                return engine;
            }, GetNow);

            await sdk.InitializeAsync();
            await sdk.PredictAsync("hello", new TtsOptions { AvatarId = "v5" });
            Assert.Equal(2, sdk.GetModelPools().Count);

            var sessionManager = new StreamSessionManager();
            var service = new StreamBackgroundService(
                sessionManager,
                sdk,
                NullLogger<StreamBackgroundService>.Instance,
                pollInterval: TimeSpan.FromMilliseconds(20),
                evictionInterval: TimeSpan.FromMilliseconds(20));

            await service.StartAsync(CancellationToken.None);
            try
            {
                // Advance clock past idle timeout without sending any HTTP traffic.
                lock (clockLock)
                {
                    now = now.AddSeconds(61);
                }

                // Wait for the background service to evict the idle non-default pool
                // and for the router's background disposal queue to finish disposing it.
                var v5Engine = engines.Single(e => e.ModelId == "v5model");
                var deadline = DateTime.UtcNow.AddSeconds(5);
                while ((sdk.GetModelPools().Count > 1 || v5Engine.DisposeCount == 0) && DateTime.UtcNow < deadline)
                {
                    await Task.Delay(25);
                }
            }
            finally
            {
                await service.StopAsync(CancellationToken.None);
                service.Dispose();
            }

            var remainingPools = sdk.GetModelPools();
            var remaining = Assert.Single(remainingPools);
            Assert.Equal("v2:default", remaining.Key);
            Assert.True(sdk.IsInitialized);

            Assert.Equal(0, engines.Single(e => e.ModelId == "default").DisposeCount);
            Assert.Equal(1, engines.Single(e => e.ModelId == "v5model").DisposeCount);

            // Readiness probe must stay HTTP 200 without reloading any model.
            var healthController = new HealthController(sdk);
            var readyResult = Assert.IsType<OkObjectResult>(healthController.GetReady());
            Assert.Equal(StatusCodes.Status200OK, readyResult.StatusCode);
        }
    }
}

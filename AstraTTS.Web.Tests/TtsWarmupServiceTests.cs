using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class TtsWarmupServiceTests
    {
        private sealed class FakeHostEnvironment : IHostEnvironment
        {
            public FakeHostEnvironment(string environmentName) => EnvironmentName = environmentName;
            public string EnvironmentName { get; set; }
            public string ApplicationName { get; set; } = "AstraTTS.Web.Tests";
            public string ContentRootPath { get; set; } = AppContext.BaseDirectory;
            public IFileProvider ContentRootFileProvider { get; set; } = new NullFileProvider();
        }

        private sealed class DelegateEngine : ITtsEngine
        {
            private readonly Func<TTSConfig, Task> _loadAsync;

            public DelegateEngine(Func<TTSConfig, Task> loadAsync)
            {
                _loadAsync = loadAsync;
            }

            public int SamplingRate => 32000;

            public Task LoadAsync(TTSConfig config) => _loadAsync(config);

            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = Array.Empty<float>(), TokenCount = 0, SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.CompletedTask;
                yield break;
            }

            public void Dispose() { }
        }

        private sealed class TempResources : IDisposable
        {
            public string Root { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-warmup-test-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "default"));
            }

            public TTSConfig CreateConfig() => new TTSConfig
            {
                ResourcesDir = Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        private static JsonElement SerializeResult(ObjectResult result)
        {
            var json = JsonSerializer.Serialize(result.Value);
            return JsonDocument.Parse(json).RootElement.Clone();
        }

        [Fact]
        public async Task StartAsync_ReturnsImmediatelyWhileSdkInitializationIsInProgress()
        {
            using var res = new TempResources();
            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseLoad = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new DelegateEngine(async _ =>
            {
                loadStarted.TrySetResult();
                await releaseLoad.Task;
            }));

            using var warmup = new TtsWarmupService(sdk, NullLogger<TtsWarmupService>.Instance);
            var healthController = new HealthController(sdk, warmup);

            // StartAsync must return immediately without awaiting LoadAsync.
            var startTask = warmup.StartAsync(CancellationToken.None);
            await startTask.WaitAsync(TimeSpan.FromSeconds(2));

            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.False(sdk.IsInitialized);

            // /healthz returns 200 and /readyz returns 503 while warmup is still running.
            var healthResult = Assert.IsType<OkObjectResult>(healthController.GetHealth());
            Assert.Equal(StatusCodes.Status200OK, healthResult.StatusCode);

            var notReadyResult = Assert.IsType<ObjectResult>(healthController.GetReady());
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, notReadyResult.StatusCode);
            Assert.False(SerializeResult(notReadyResult).TryGetProperty("startupError", out _));

            // Complete warmup and verify /readyz transitions to 200.
            releaseLoad.SetResult();
            await warmup.ExecuteTask!.WaitAsync(TimeSpan.FromSeconds(5));

            Assert.True(sdk.IsInitialized);
            Assert.Null(warmup.StartupError);

            var readyResult = Assert.IsType<OkObjectResult>(healthController.GetReady());
            Assert.Equal(StatusCodes.Status200OK, readyResult.StatusCode);
            Assert.Equal("ready", SerializeResult(readyResult).GetProperty("status").GetString());
        }

        [Fact]
        public async Task ExecuteAsync_WhenSdkInitializationFails_RecordsErrorWithoutCrashingAndSurfacesOnReadyz()
        {
            using var res = new TempResources();
            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new DelegateEngine(_ =>
                throw new InvalidOperationException("model weights missing")));

            using var warmup = new TtsWarmupService(sdk, NullLogger<TtsWarmupService>.Instance);
            var healthController = new HealthController(
                sdk, warmup, null, new FakeHostEnvironment(Environments.Development));

            await warmup.StartAsync(CancellationToken.None);
            await warmup.ExecuteTask!.WaitAsync(TimeSpan.FromSeconds(5));

            Assert.True(warmup.ExecuteTask.IsCompletedSuccessfully);
            Assert.False(sdk.IsInitialized);
            Assert.Equal("model weights missing", warmup.StartupError);

            // Host remains alive and /healthz still returns 200.
            var healthResult = Assert.IsType<OkObjectResult>(healthController.GetHealth());
            Assert.Equal(StatusCodes.Status200OK, healthResult.StatusCode);

            // /readyz returns 503 with startupError details in Development.
            var readyResult = Assert.IsType<ObjectResult>(healthController.GetReady());
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, readyResult.StatusCode);

            var root = SerializeResult(readyResult);
            Assert.Equal("not_ready", root.GetProperty("status").GetString());
            Assert.False(root.GetProperty("initialized").GetBoolean());
            Assert.Equal("model weights missing", root.GetProperty("startupError").GetString());

            // Production redacts raw startup errors.
            var productionController = new HealthController(
                sdk, warmup, null, new FakeHostEnvironment(Environments.Production));
            var productionResult = Assert.IsType<ObjectResult>(productionController.GetReady());
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, productionResult.StatusCode);
            var productionRoot = SerializeResult(productionResult);
            Assert.False(productionRoot.TryGetProperty("startupError", out _));
            Assert.Equal("engine pool warmup failed", productionRoot.GetProperty("reason").GetString());
            Assert.DoesNotContain("model weights missing", productionRoot.GetRawText());
        }

        [Fact]
        public async Task Readyz_WhenSdkRecoversAfterInitialWarmupFailure_IgnoresStaleStartupError()
        {
            using var res = new TempResources();
            int attempts = 0;

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new DelegateEngine(_ =>
            {
                if (Interlocked.Increment(ref attempts) == 1)
                    throw new InvalidOperationException("transient load error");
                return Task.CompletedTask;
            }));

            using var warmup = new TtsWarmupService(sdk, NullLogger<TtsWarmupService>.Instance);
            var healthController = new HealthController(sdk, warmup);

            await warmup.StartAsync(CancellationToken.None);
            await warmup.ExecuteTask!.WaitAsync(TimeSpan.FromSeconds(5));

            Assert.Equal("transient load error", warmup.StartupError);
            var failedReady = Assert.IsType<ObjectResult>(healthController.GetReady());
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, failedReady.StatusCode);

            // Later recovery (e.g. lazy request or config reload) initializes the SDK.
            await sdk.InitializeAsync();
            Assert.True(sdk.IsInitialized);

            var recoveredReady = Assert.IsType<OkObjectResult>(healthController.GetReady());
            Assert.Equal(StatusCodes.Status200OK, recoveredReady.StatusCode);
            var root = SerializeResult(recoveredReady);
            Assert.Equal("ready", root.GetProperty("status").GetString());
            Assert.False(root.TryGetProperty("startupError", out _));
        }

        private sealed class CallbackLogger<T> : ILogger<T>
        {
            private readonly Action<string> _onLog;

            public CallbackLogger(Action<string> onLog) => _onLog = onLog;

            public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

            public bool IsEnabled(LogLevel logLevel) => true;

            public void Log<TState>(
                LogLevel logLevel,
                EventId eventId,
                TState state,
                Exception? exception,
                Func<TState, Exception?, string> formatter)
            {
                _onLog(formatter(state, exception));
            }
        }

        [Fact]
        public async Task StopAsync_CancelsWarmupWaitCleanlyWithoutRecordingStartupError()
        {
            using var res = new TempResources();
            var holderEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseHolder = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var warmupEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new DelegateEngine(async _ =>
            {
                holderEntered.TrySetResult();
                await releaseHolder.Task;
            }));

            // Hold slot.InitGate via a concurrent InitializeAsync so warmup blocks on InitGate.WaitAsync(stoppingToken).
            var holderTask = sdk.InitializeAsync();
            await holderEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            var logger = new CallbackLogger<TtsWarmupService>(msg =>
            {
                if (msg.Contains("Starting SDK warmup initialization", StringComparison.Ordinal))
                    warmupEntered.TrySetResult();
            });
            using var warmup = new TtsWarmupService(sdk, logger);
            await warmup.StartAsync(CancellationToken.None);

            // Wait deterministically until the background warmup task has resumed after Task.Yield() and entered ExecuteAsync.
            await warmup.WarmupStarted.WaitAsync(TimeSpan.FromSeconds(5));

            // Shutdown cancels stoppingToken; StopAsync must complete promptly even while holderTask is still blocked.
            await warmup.StopAsync(CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(5));

            Assert.True(warmup.ExecuteTask!.IsCompletedSuccessfully);
            Assert.Null(warmup.StartupError);

            releaseHolder.SetResult();
            await holderTask.WaitAsync(TimeSpan.FromSeconds(5));
        }

        [Fact]
        public async Task InitializeAsync_WithCancelledToken_ThrowsOperationCanceledException()
        {
            using var res = new TempResources();
            int factoryCalls = 0;

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ =>
            {
                Interlocked.Increment(ref factoryCalls);
                return new DelegateEngine(_ => Task.CompletedTask);
            });

            using var cts = new CancellationTokenSource();
            cts.Cancel();

            await Assert.ThrowsAsync<OperationCanceledException>(() => sdk.InitializeAsync(cts.Token));
            Assert.Equal(0, Volatile.Read(ref factoryCalls));
            Assert.False(sdk.IsInitialized);
        }
    }
}

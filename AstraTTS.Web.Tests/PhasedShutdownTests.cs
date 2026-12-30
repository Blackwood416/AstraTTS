using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Configuration;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Models;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;

namespace AstraTTS.Web.Tests
{
    public class PhasedShutdownTests
    {
        private sealed class FakeHostApplicationLifetime : IHostApplicationLifetime, IDisposable
        {
            private readonly CancellationTokenSource _started = new();
            private readonly CancellationTokenSource _stopping = new();
            private readonly CancellationTokenSource _stopped = new();

            public CancellationToken ApplicationStarted => _started.Token;
            public CancellationToken ApplicationStopping => _stopping.Token;
            public CancellationToken ApplicationStopped => _stopped.Token;

            public void TriggerStopping() => _stopping.Cancel();

            public void StopApplication() => _stopping.Cancel();

            public void Dispose()
            {
                _started.Dispose();
                _stopping.Dispose();
                _stopped.Dispose();
            }
        }

        private sealed class ManualTimerTimeProvider : TimeProvider
        {
            private readonly object _lock = new();
            private readonly List<ManualTimer> _timers = new();
            private DateTimeOffset _now = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

            public override DateTimeOffset GetUtcNow()
            {
                lock (_lock) return _now;
            }

            public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
            {
                var timer = new ManualTimer(this, callback, state, _now + dueTime);
                lock (_lock)
                {
                    _timers.Add(timer);
                }
                return timer;
            }

            public void Advance(TimeSpan delta)
            {
                List<ManualTimer> due;
                lock (_lock)
                {
                    _now += delta;
                    due = _timers.Where(t => !t.Disposed && !t.Fired && t.DueAt <= _now).ToList();
                    foreach (var t in due) t.Fired = true;
                }

                foreach (var t in due)
                {
                    t.Callback(t.State);
                }
            }

            private void Remove(ManualTimer timer)
            {
                lock (_lock)
                {
                    _timers.Remove(timer);
                }
            }

            private sealed class ManualTimer : ITimer
            {
                private readonly ManualTimerTimeProvider _owner;
                public TimerCallback Callback { get; }
                public object? State { get; }
                public DateTimeOffset DueAt { get; private set; }
                public bool Fired { get; set; }
                public bool Disposed { get; private set; }

                public ManualTimer(ManualTimerTimeProvider owner, TimerCallback callback, object? state, DateTimeOffset dueAt)
                {
                    _owner = owner;
                    Callback = callback;
                    State = state;
                    DueAt = dueAt;
                }

                public bool Change(TimeSpan dueTime, TimeSpan period)
                {
                    if (Disposed) return false;
                    DueAt = _owner.GetUtcNow() + dueTime;
                    Fired = false;
                    return true;
                }

                public void Dispose()
                {
                    Disposed = true;
                    _owner.Remove(this);
                }

                public ValueTask DisposeAsync()
                {
                    Dispose();
                    return ValueTask.CompletedTask;
                }
            }
        }

        private sealed class FakeShutdownEngine : ITtsEngine
        {
            private readonly Func<TTSConfig, CancellationToken, Task>? _loadAsync;
            private readonly Func<string, TtsOptions, CancellationToken, Task<TtsResult>>? _predictAsync;
            private readonly Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>>? _predictStreamAsync;

            public int SamplingRate => 32000;
            public int DisposeCount { get; private set; }

            public FakeShutdownEngine(
                Func<TTSConfig, CancellationToken, Task>? loadAsync = null,
                Func<string, TtsOptions, CancellationToken, Task<TtsResult>>? predictAsync = null,
                Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>>? predictStreamAsync = null)
            {
                _loadAsync = loadAsync;
                _predictAsync = predictAsync;
                _predictStreamAsync = predictStreamAsync;
            }

            public Task LoadAsync(TTSConfig config) => LoadAsync(config, CancellationToken.None);

            public Task LoadAsync(TTSConfig config, CancellationToken cancellationToken)
            {
                return _loadAsync != null ? _loadAsync(config, cancellationToken) : Task.CompletedTask;
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => PredictAsync(text, options, CancellationToken.None);

            public Task<TtsResult> PredictAsync(string text, TtsOptions options, CancellationToken cancellationToken)
            {
                if (_predictAsync != null)
                    return _predictAsync(text, options, cancellationToken);
                return Task.FromResult(new TtsResult
                {
                    Audio = new float[] { 0.1f, -0.1f, 0.2f, -0.2f },
                    TokenCount = 4,
                    SampleRate = SamplingRate
                });
            }

            public IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                CancellationToken cancellationToken = default)
            {
                if (_predictStreamAsync != null)
                    return _predictStreamAsync(text, options, cancellationToken);
                return DefaultStream(cancellationToken);
            }

            private static async IAsyncEnumerable<float[]> DefaultStream([EnumeratorCancellation] CancellationToken ct)
            {
                await Task.CompletedTask;
                ct.ThrowIfCancellationRequested();
                yield return new float[] { 0.1f, 0.2f };
            }

            public void Dispose()
            {
                DisposeCount++;
            }
        }

        private sealed class LegacyLoadOnlyEngine : ITtsEngine
        {
            public int SamplingRate => 32000;
            public int LoadCalls { get; private set; }

            public Task LoadAsync(TTSConfig config)
            {
                LoadCalls++;
                return Task.CompletedTask;
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                Task.FromResult(new TtsResult { Audio = Array.Empty<float>(), TokenCount = 0, SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.CompletedTask;
                yield break;
            }

            public void Dispose() { }
        }

        private sealed class TempModelResources : IDisposable
        {
            public string Root { get; }

            public TempModelResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-shutdown-test-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "default"));
            }

            public TTSConfig CreateConfig(int poolCapacity = 1, bool reuseMemory = true) => new TTSConfig
            {
                ResourcesDir = Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = poolCapacity,
                ReuseMemory = reuseMemory,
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
        public void ShutdownOptions_NormalizesDrainGraceStrictlyShorterThanHostTimeout()
        {
            var config = new ConfigurationBuilder()
                .AddInMemoryCollection(new Dictionary<string, string?>
                {
                    ["Shutdown:DrainGracePeriodSeconds"] = "40",
                    ["Shutdown:HostShutdownTimeoutSeconds"] = "30"
                })
                .Build();

            var services = new ServiceCollection();
            services.AddSingleton<IHostApplicationLifetime, FakeHostApplicationLifetime>();
            services.AddAstraGracefulShutdown(config);

            using var sp = services.BuildServiceProvider();
            var shutdownOptions = sp.GetRequiredService<ShutdownOptions>();
            var hostOptions = sp.GetRequiredService<IOptions<HostOptions>>().Value;
            var coordinator = sp.GetRequiredService<ShutdownCoordinator>();

            Assert.Equal(TimeSpan.FromSeconds(30), hostOptions.ShutdownTimeout);
            Assert.Equal(TimeSpan.FromSeconds(30), shutdownOptions.HostShutdownTimeout);
            Assert.True(shutdownOptions.DrainGracePeriod < shutdownOptions.HostShutdownTimeout);
            Assert.True(coordinator.DrainGracePeriod < coordinator.HostShutdownTimeout);
        }

        [Fact]
        public void AppSettings_ConfiguresShutdownSectionWithDrainShorterThanHostTimeout()
        {
            var appSettingsPath = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "appsettings.json"));
            Assert.True(File.Exists(appSettingsPath), $"Expected appsettings.json at {appSettingsPath}");

            var config = new ConfigurationBuilder()
                .AddJsonFile(appSettingsPath, optional: false)
                .Build();

            var section = config.GetSection(ShutdownOptions.SectionName);
            Assert.True(section.Exists());

            var drain = section.GetValue<double?>(nameof(ShutdownOptions.DrainGracePeriodSeconds));
            var hostTimeout = section.GetValue<double?>(nameof(ShutdownOptions.HostShutdownTimeoutSeconds));

            Assert.NotNull(drain);
            Assert.NotNull(hostTimeout);
            Assert.True(drain > 0);
            Assert.True(drain < hostTimeout);
        }

        [Fact]
        public void ShutdownCoordinator_FlipsReadinessImmediatelyAndFiresDrainTokenAfterGracePeriod()
        {
            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            var options = new ShutdownOptions
            {
                DrainGracePeriodSeconds = 10,
                HostShutdownTimeoutSeconds = 30
            };

            using var coordinator = new ShutdownCoordinator(lifetime, options, NullLogger<ShutdownCoordinator>.Instance, timeProvider);

            Assert.False(coordinator.IsShuttingDown);
            Assert.False(coordinator.DrainExpiredToken.IsCancellationRequested);

            lifetime.TriggerStopping();

            Assert.True(coordinator.IsShuttingDown);
            Assert.False(coordinator.DrainExpiredToken.IsCancellationRequested);

            timeProvider.Advance(TimeSpan.FromSeconds(9));
            Assert.False(coordinator.DrainExpiredToken.IsCancellationRequested);

            timeProvider.Advance(TimeSpan.FromSeconds(1));
            Assert.True(coordinator.DrainExpiredToken.IsCancellationRequested);
        }

        [Fact]
        public async Task HealthController_OnApplicationStopping_ReadyzReturns503WhileHealthzRemains200()
        {
            using var res = new TempModelResources();
            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine());
            await sdk.InitializeAsync();
            Assert.True(sdk.IsInitialized);

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 15, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);

            var controller = new HealthController(sdk, null, coordinator);

            // Before shutdown: /readyz is 200 OK.
            var beforeReady = Assert.IsType<OkObjectResult>(controller.GetReady());
            Assert.Equal(StatusCodes.Status200OK, beforeReady.StatusCode);

            // Trigger ApplicationStopping: /readyz immediately returns 503 with shutdown reason.
            lifetime.TriggerStopping();

            var duringShutdownReady = Assert.IsType<ObjectResult>(controller.GetReady());
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, duringShutdownReady.StatusCode);
            var readyRoot = SerializeResult(duringShutdownReady);
            Assert.Equal("not_ready", readyRoot.GetProperty("status").GetString());
            Assert.Contains("shutting down", readyRoot.GetProperty("reason").GetString(), StringComparison.OrdinalIgnoreCase);

            // /healthz continues returning 200 OK during drain.
            var healthResult = Assert.IsType<OkObjectResult>(controller.GetHealth());
            Assert.Equal(StatusCodes.Status200OK, healthResult.StatusCode);
            Assert.Equal("ok", SerializeResult(healthResult).GetProperty("status").GetString());
        }

        [Fact]
        public async Task CreateStreamSession_DuringShutdown_Returns503WithRetryAfter()
        {
            using var res = new TempModelResources();
            int factoryCalls = 0;
            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ =>
            {
                Interlocked.Increment(ref factoryCalls);
                return new FakeShutdownEngine();
            });

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var http = new DefaultHttpContext();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            lifetime.TriggerStopping();

            var result = Assert.IsType<ObjectResult>(await controller.CreateStreamSession(new TtsRequest { Text = "hello" }));
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
            Assert.False(string.IsNullOrWhiteSpace(http.Response.Headers.RetryAfter.ToString()));
            Assert.Equal(0, Volatile.Read(ref factoryCalls));
        }

        [Fact]
        public void StreamSessionManager_KeepsActiveSessionsDuringGracePeriodAndCancelsOnDrainExpired()
        {
            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var active = sessionManager.CreateSession("active", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            var idle = sessionManager.CreateSession("idle", null, null, 1f, 0.35f, 1f, 15, 22, null, null);

            Assert.Equal(StreamSessionAccessResult.Success, sessionManager.TryStartSession(active.SessionId, active.SessionToken, out var activeSession));
            Assert.NotNull(activeSession);
            Assert.True(activeSession!.TryGetCancellationToken(out var activeToken));

            lifetime.TriggerStopping();

            // New sessions are rejected immediately once draining starts.
            Assert.False(sessionManager.TryCreateSession("new", null, null, 1f, 0.35f, 1f, 15, 22, null, null, out _));

            // Active session remains uncancelled during the drain grace period.
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.False(activeToken.IsCancellationRequested);

            // Once drain expires, active session is cancelled and unstarted session is removed.
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.True(activeToken.IsCancellationRequested);
            Assert.Null(sessionManager.GetSession(idle.SessionId));

            // Clean up active session like GetStream finally does.
            sessionManager.RemoveSession(active.SessionId);
            activeSession.DisposeCancellationTokenSource();
        }

        [Fact]
        public async Task PredictStream_StaysAliveDuringGracePeriodAndCancelsWhenDrainExpires()
        {
            using var res = new TempModelResources();
            var firstChunkSent = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            async IAsyncEnumerable<float[]> BlockingStream([EnumeratorCancellation] CancellationToken ct)
            {
                yield return new float[] { 0.25f, -0.25f };
                firstChunkSent.TrySetResult();
                try
                {
                    await Task.Delay(Timeout.Infinite, ct);
                }
                finally
                {
                    if (ct.IsCancellationRequested)
                        observedCancellation.TrySetResult();
                }
            }

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictStreamAsync: (_, _, ct) => BlockingStream(ct)));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var http = new DefaultHttpContext();
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var streamTask = controller.PredictStream("hello");
            await firstChunkSent.Task.WaitAsync(TimeSpan.FromSeconds(5));

            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.False(streamTask.IsCompleted);
            Assert.False(observedCancellation.Task.IsCompleted);

            timeProvider.Advance(TimeSpan.FromSeconds(5));
            await observedCancellation.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await streamTask.WaitAsync(TimeSpan.FromSeconds(5));
        }

        [Fact]
        public async Task GetStream_StaysAliveDuringGracePeriodAndCancelsWhenDrainExpires()
        {
            using var res = new TempModelResources();
            var firstChunkSent = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            async IAsyncEnumerable<float[]> BlockingStream([EnumeratorCancellation] CancellationToken ct)
            {
                yield return new float[] { 0.5f, -0.5f };
                firstChunkSent.TrySetResult();
                try
                {
                    await Task.Delay(Timeout.Infinite, ct);
                }
                finally
                {
                    if (ct.IsCancellationRequested)
                        observedCancellation.TrySetResult();
                }
            }

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictStreamAsync: (_, _, ct) => BlockingStream(ct)));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var created = sessionManager.CreateSession("hello", null, null, 1f, 0.35f, 1f, 15, 22, null, null);

            var http = new DefaultHttpContext();
            http.Request.Headers["X-Stream-Token"] = created.SessionToken;
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var streamTask = controller.GetStream(created.SessionId);
            await firstChunkSent.Task.WaitAsync(TimeSpan.FromSeconds(5));

            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.False(streamTask.IsCompleted);

            timeProvider.Advance(TimeSpan.FromSeconds(5));
            await observedCancellation.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await streamTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Null(sessionManager.GetSession(created.SessionId));
        }

        [Fact]
        public async Task PredictBatchStream_StaysAliveDuringGracePeriodAndCancelsWhenDrainExpires()
        {
            using var res = new TempModelResources();
            var predictEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictAsync: async (_, _, ct) =>
                {
                    predictEntered.TrySetResult();
                    try
                    {
                        await Task.Delay(Timeout.Infinite, ct);
                        return new TtsResult { Audio = Array.Empty<float>(), SampleRate = 32000 };
                    }
                    finally
                    {
                        if (ct.IsCancellationRequested)
                            observedCancellation.TrySetResult();
                    }
                }));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var http = new DefaultHttpContext();
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var req = new TtsBatchRequest
            {
                Items = new List<TtsBatchItemRequest> { new() { Text = "hello" } }
            };

            var batchTask = controller.PredictBatchStream(req);
            await predictEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.False(batchTask.IsCompleted);

            timeProvider.Advance(TimeSpan.FromSeconds(5));
            await observedCancellation.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var result = await batchTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.IsType<EmptyResult>(result);
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, http.Response.StatusCode);
            Assert.Equal(0, http.Response.Body.Length);
        }

        [Fact]
        public async Task PredictBatchStream_ClientAbortBeforeStreamStarts_Returns499()
        {
            using var res = new TempModelResources();
            var predictEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictAsync: async (_, _, ct) =>
                {
                    predictEntered.TrySetResult();
                    try
                    {
                        await Task.Delay(Timeout.Infinite, ct);
                        return new TtsResult { Audio = Array.Empty<float>(), SampleRate = 32000 };
                    }
                    finally
                    {
                        if (ct.IsCancellationRequested)
                            observedCancellation.TrySetResult();
                    }
                }));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            using var abortCts = new CancellationTokenSource();
            var http = new DefaultHttpContext { RequestAborted = abortCts.Token };
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var req = new TtsBatchRequest
            {
                Items = new List<TtsBatchItemRequest> { new() { Text = "hello" } }
            };

            var batchTask = controller.PredictBatchStream(req);
            await predictEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            abortCts.Cancel();
            await observedCancellation.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var result = await batchTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.IsType<EmptyResult>(result);
            Assert.Equal(499, http.Response.StatusCode);
            Assert.Equal(0, http.Response.Body.Length);
        }

        [Fact]
        public async Task PredictBatchStream_CancelledMidStreamAfterFirstItem_Preserves200AndWrittenEvents()
        {
            using var res = new TempModelResources();
            var secondItemEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            int callCount = 0;
            using var sdk = new AstraTtsSdk(res.CreateConfig(poolCapacity: 1), _ => new FakeShutdownEngine(
                predictAsync: async (_, _, ct) =>
                {
                    if (Interlocked.Increment(ref callCount) == 1)
                    {
                        return new TtsResult
                        {
                            Audio = new float[] { 0.1f, -0.1f },
                            TokenCount = 2,
                            SampleRate = 32000
                        };
                    }

                    secondItemEntered.TrySetResult();
                    try
                    {
                        await Task.Delay(Timeout.Infinite, ct);
                        return new TtsResult { Audio = Array.Empty<float>(), SampleRate = 32000 };
                    }
                    finally
                    {
                        if (ct.IsCancellationRequested)
                            observedCancellation.TrySetResult();
                    }
                }));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var firstItemWritten = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var body = new TrackingMemoryStream(written =>
            {
                if (written.Contains("\"type\":\"item\"", StringComparison.Ordinal))
                    firstItemWritten.TrySetResult();
            });
            var http = new DefaultHttpContext();
            http.Response.Body = body;
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var req = new TtsBatchRequest
            {
                Items = new List<TtsBatchItemRequest>
                {
                    new() { Text = "first" },
                    new() { Text = "second" }
                }
            };

            var batchTask = controller.PredictBatchStream(req);
            await secondItemEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await firstItemWritten.Task.WaitAsync(TimeSpan.FromSeconds(5));

            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(10));
            await observedCancellation.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var result = await batchTask.WaitAsync(TimeSpan.FromSeconds(5));

            Assert.IsType<EmptyResult>(result);
            Assert.Equal(StatusCodes.Status200OK, http.Response.StatusCode);
            string ndjson = body.GetWrittenText();
            Assert.Contains("\"type\":\"start\"", ndjson, StringComparison.Ordinal);
            Assert.Contains("\"type\":\"item\"", ndjson, StringComparison.Ordinal);
            Assert.DoesNotContain("\"type\":\"done\"", ndjson, StringComparison.Ordinal);
        }

        private sealed class TrackingMemoryStream : Stream
        {
            private readonly object _lock = new();
            private readonly MemoryStream _inner = new();
            private readonly Action<string> _onWrite;

            public TrackingMemoryStream(Action<string> onWrite)
            {
                _onWrite = onWrite;
            }

            public string GetWrittenText()
            {
                lock (_lock)
                {
                    return Encoding.UTF8.GetString(_inner.ToArray());
                }
            }

            public override bool CanRead => false;
            public override bool CanSeek => false;
            public override bool CanWrite => true;
            public override long Length { get { lock (_lock) return _inner.Length; } }
            public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
            public override void Flush() { }
            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();

            public override void Write(byte[] buffer, int offset, int count)
            {
                string chunk;
                lock (_lock)
                {
                    _inner.Write(buffer, offset, count);
                    chunk = Encoding.UTF8.GetString(buffer, offset, count);
                }
                _onWrite(chunk);
            }

            public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
            {
                cancellationToken.ThrowIfCancellationRequested();
                string chunk;
                lock (_lock)
                {
                    _inner.Write(buffer.Span);
                    chunk = Encoding.UTF8.GetString(buffer.Span);
                }
                _onWrite(chunk);
                return ValueTask.CompletedTask;
            }

            protected override void Dispose(bool disposing)
            {
                if (disposing)
                {
                    lock (_lock) _inner.Dispose();
                }
                base.Dispose(disposing);
            }
        }

        [Fact]
        public async Task Predict_StaysAliveDuringGracePeriodAndCancelsWhenDrainExpires_Returns503()
        {
            using var res = new TempModelResources();
            var predictEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictAsync: async (_, _, ct) =>
                {
                    predictEntered.TrySetResult();
                    try
                    {
                        await Task.Delay(Timeout.Infinite, ct);
                        return new TtsResult { Audio = Array.Empty<float>(), SampleRate = 32000 };
                    }
                    finally
                    {
                        if (ct.IsCancellationRequested)
                            observedCancellation.TrySetResult();
                    }
                }));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var http = new DefaultHttpContext();
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var predictTask = controller.Predict(new TtsRequest { Text = "hello" });
            await predictEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.False(predictTask.IsCompleted);
            Assert.False(observedCancellation.Task.IsCompleted);

            timeProvider.Advance(TimeSpan.FromSeconds(5));
            await observedCancellation.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var result = Assert.IsType<ObjectResult>(await predictTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
        }

        [Fact]
        public async Task Predict_ClientAbortAndDrainExpired_Prefers499()
        {
            using var res = new TempModelResources();
            var predictEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictAsync: async (_, _, ct) =>
                {
                    predictEntered.TrySetResult();
                    await Task.Delay(Timeout.Infinite, ct);
                    return new TtsResult { Audio = Array.Empty<float>(), SampleRate = 32000 };
                }));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            using var abortCts = new CancellationTokenSource();
            var http = new DefaultHttpContext { RequestAborted = abortCts.Token };
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var predictTask = controller.Predict(new TtsRequest { Text = "hello" });
            await predictEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            abortCts.Cancel();
            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(10));

            var result = await predictTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.IsType<EmptyResult>(result);
            Assert.Equal(499, http.Response.StatusCode);
        }

        [Fact]
        public async Task PredictBatch_StaysAliveDuringGracePeriodAndCancelsWhenDrainExpires_Returns503()
        {
            using var res = new TempModelResources();
            var predictEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictAsync: async (_, _, ct) =>
                {
                    predictEntered.TrySetResult();
                    try
                    {
                        await Task.Delay(Timeout.Infinite, ct);
                        return new TtsResult { Audio = Array.Empty<float>(), SampleRate = 32000 };
                    }
                    finally
                    {
                        if (ct.IsCancellationRequested)
                            observedCancellation.TrySetResult();
                    }
                }));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var http = new DefaultHttpContext();
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var req = new TtsBatchRequest
            {
                Items = new List<TtsBatchItemRequest> { new() { Text = "hello" } }
            };

            var batchTask = controller.PredictBatch(req);
            await predictEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.False(batchTask.IsCompleted);
            Assert.False(observedCancellation.Task.IsCompleted);

            timeProvider.Advance(TimeSpan.FromSeconds(5));
            await observedCancellation.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var result = Assert.IsType<ObjectResult>(await batchTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
        }

        [Fact]
        public async Task PredictBatch_ClientAbort_Returns499()
        {
            using var res = new TempModelResources();
            var predictEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictAsync: async (_, _, ct) =>
                {
                    predictEntered.TrySetResult();
                    await Task.Delay(Timeout.Infinite, ct);
                    return new TtsResult { Audio = Array.Empty<float>(), SampleRate = 32000 };
                }));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            using var abortCts = new CancellationTokenSource();
            var http = new DefaultHttpContext { RequestAborted = abortCts.Token };
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var req = new TtsBatchRequest
            {
                Items = new List<TtsBatchItemRequest> { new() { Text = "hello" } }
            };

            var batchTask = controller.PredictBatch(req);
            await predictEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            abortCts.Cancel();
            var result = await batchTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.IsType<EmptyResult>(result);
            Assert.Equal(499, http.Response.StatusCode);
        }

        [Fact]
        public async Task CreateStreamSession_ColdModelLoad_CancelsWhenDrainExpires_Returns503WithRetryAfter()
        {
            using var res = new TempModelResources();
            var loadEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            // Do NOT pre-initialize SDK so GetSamplingRateAsync triggers a cold model load.
            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                loadAsync: async (_, ct) =>
                {
                    loadEntered.TrySetResult();
                    try
                    {
                        await Task.Delay(Timeout.Infinite, ct);
                    }
                    finally
                    {
                        if (ct.IsCancellationRequested)
                            observedCancellation.TrySetResult();
                    }
                }));

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            var http = new DefaultHttpContext();
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var createTask = controller.CreateStreamSession(new TtsRequest { Text = "hello" });
            await loadEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Shutdown begins after initial IsShuttingDown check passed.
            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.False(createTask.IsCompleted);
            Assert.False(observedCancellation.Task.IsCompleted);

            timeProvider.Advance(TimeSpan.FromSeconds(5));
            // Caller/drain cancellation returns 503 promptly while the shared cold model load keeps running
            // (decoupled from caller cancellation by PR #132) until router shutdown.
            var result = Assert.IsType<ObjectResult>(await createTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
            Assert.Equal("5", http.Response.Headers.RetryAfter.ToString());
            Assert.False(observedCancellation.Task.IsCompleted, "Shared cold load must not be cancelled by caller drain token");
        }

        [Fact]
        public async Task CreateStreamSession_ColdModelLoad_ClientAbort_Returns499()
        {
            using var res = new TempModelResources();
            var loadEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                loadAsync: async (_, ct) =>
                {
                    loadEntered.TrySetResult();
                    await Task.Delay(Timeout.Infinite, ct);
                }));

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            using var abortCts = new CancellationTokenSource();
            var http = new DefaultHttpContext { RequestAborted = abortCts.Token };
            http.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var createTask = controller.CreateStreamSession(new TtsRequest { Text = "hello" });
            await loadEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            abortCts.Cancel();
            var result = await createTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.IsType<EmptyResult>(result);
            Assert.Equal(499, http.Response.StatusCode);
        }

        [Fact]
        public async Task OpenAIAudioController_Speech_StaysAliveDuringGracePeriodAndCancelsWhenDrainExpires()
        {
            using var res = new TempModelResources();
            var predictEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var observedCancellation = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            async IAsyncEnumerable<float[]> SlowStream([EnumeratorCancellation] CancellationToken ct)
            {
                predictEntered.TrySetResult();
                try
                {
                    await Task.Delay(Timeout.Infinite, ct);
                }
                finally
                {
                    if (ct.IsCancellationRequested)
                        observedCancellation.TrySetResult();
                }
                yield break;
            }

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictStreamAsync: (_, _, ct) => SlowStream(ct)));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 10, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);

            var http = new DefaultHttpContext();
            http.Response.Body = new MemoryStream();
            var controller = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var speechTask = controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = "alloy",
                ResponseFormat = "wav"
            });

            await predictEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));
            Assert.False(speechTask.IsCompleted);

            timeProvider.Advance(TimeSpan.FromSeconds(5));
            await observedCancellation.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var result = Assert.IsType<ObjectResult>(await speechTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
        }

        [Fact]
        public async Task EnginePoolInitializeAsync_CancelledMidEngineLoad_AbortsPromptlyAndDisposesPartialEngine()
        {
            using var res = new TempModelResources();
            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var createdEngines = new List<FakeShutdownEngine>();

            using var pool = new TtsEnginePool(res.CreateConfig(poolCapacity: 2, reuseMemory: false), _ =>
            {
                var engine = new FakeShutdownEngine(loadAsync: async (_, ct) =>
                {
                    loadStarted.TrySetResult();
                    await Task.Delay(Timeout.Infinite, ct);
                });
                createdEngines.Add(engine);
                return engine;
            });

            using var cts = new CancellationTokenSource();
            var initTask = pool.InitializeAsync(cts.Token);

            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            cts.Cancel();

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => initTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.False(pool.IsInitialized);
            Assert.Single(createdEngines);
            Assert.Equal(1, createdEngines[0].DisposeCount);
        }

        [Fact]
        public async Task EnginePoolInitializeAsync_CancelledBetweenEngineLoads_DisposesPartiallyCreatedEngines()
        {
            using var res = new TempModelResources();
            using var cts = new CancellationTokenSource();
            var createdEngines = new List<FakeShutdownEngine>();

            using var pool = new TtsEnginePool(res.CreateConfig(poolCapacity: 2, reuseMemory: false), _ =>
            {
                int index = createdEngines.Count;
                var engine = new FakeShutdownEngine(loadAsync: (_, _) =>
                {
                    if (index == 0)
                    {
                        // Cancel right after first engine finishes loading, before second engine starts.
                        cts.Cancel();
                    }
                    return Task.CompletedTask;
                });
                createdEngines.Add(engine);
                return engine;
            });

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => pool.InitializeAsync(cts.Token));
            Assert.False(pool.IsInitialized);
            Assert.Single(createdEngines);
            Assert.Equal(1, createdEngines[0].DisposeCount);
        }

        [Fact]
        public async Task SdkInitializeAsync_CallerCancellation_UnblocksCallerWithoutDisposingEngine_WhileDisposeAbortsLoad()
        {
            using var res = new TempModelResources();
            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var loadCancelled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var createdEngines = new List<FakeShutdownEngine>();

            var sdk = new AstraTtsSdk(res.CreateConfig(poolCapacity: 1, reuseMemory: false), _ =>
            {
                var engine = new FakeShutdownEngine(loadAsync: async (_, ct) =>
                {
                    loadStarted.TrySetResult();
                    try
                    {
                        await Task.Delay(Timeout.Infinite, ct);
                    }
                    finally
                    {
                        if (ct.IsCancellationRequested)
                            loadCancelled.TrySetResult();
                    }
                });
                createdEngines.Add(engine);
                return engine;
            });

            using var cts = new CancellationTokenSource();
            var initTask = sdk.InitializeAsync(cts.Token);

            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            cts.Cancel();

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => initTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.False(sdk.IsInitialized);
            Assert.Single(createdEngines);
            Assert.Equal(0, createdEngines[0].DisposeCount);

            // Disposing the SDK cancels the router-owned shutdown token and disposes the partial engine cleanly.
            sdk.Dispose();
            await loadCancelled.Task.WaitAsync(TimeSpan.FromSeconds(5));
            var deadline = DateTime.UtcNow.AddSeconds(5);
            while (createdEngines[0].DisposeCount == 0)
            {
                Assert.True(DateTime.UtcNow < deadline, "Timed out waiting for engine disposal after SDK dispose.");
                await Task.Delay(10);
            }
            Assert.Equal(1, createdEngines[0].DisposeCount);
        }

        [Fact]
        public async Task TtsController_Predict_Returns499OnClientAbort_And503OnServerCancellation()
        {
            using var res = new TempModelResources();
            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictAsync: (_, _, _) => throw new OperationCanceledException("server cancelled")));
            await sdk.InitializeAsync();
            using var sessionManager = new StreamSessionManager();

            // 1. Server-initiated cancellation (RequestAborted not cancelled) -> 503
            var serverCancelHttp = new DefaultHttpContext();
            var controller1 = new TtsController(sdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = serverCancelHttp }
            };
            var serverResult = Assert.IsType<ObjectResult>(await controller1.Predict(new TtsRequest { Text = "hello" }));
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, serverResult.StatusCode);

            // 2. Client abort (RequestAborted cancelled) -> 499
            using var clientCts = new CancellationTokenSource();
            clientCts.Cancel();
            var clientAbortHttp = new DefaultHttpContext { RequestAborted = clientCts.Token };
            var controller2 = new TtsController(sdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = clientAbortHttp }
            };
            var clientResult = await controller2.Predict(new TtsRequest { Text = "hello" });
            Assert.IsType<EmptyResult>(clientResult);
            Assert.Equal(499, clientAbortHttp.Response.StatusCode);
        }

        [Fact]
        public async Task TtsController_PredictBatch_Returns499OnClientAbort_And503OnServerCancellation()
        {
            using var res = new TempModelResources();
            var predictEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictAsync: async (_, _, ct) =>
                {
                    predictEntered.TrySetResult();
                    await Task.Delay(Timeout.Infinite, ct);
                    return new TtsResult { Audio = Array.Empty<float>(), SampleRate = 32000 };
                }));
            await sdk.InitializeAsync();

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 5, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            // 1. Server-initiated cancellation via DrainExpiredToken -> 503
            var serverCancelHttp = new DefaultHttpContext();
            var controller1 = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = serverCancelHttp }
            };
            var batchRequest = new TtsBatchRequest { Items = new List<TtsBatchItemRequest> { new() { Text = "hello" } } };
            var serverTask = controller1.PredictBatch(batchRequest);
            await predictEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));

            var serverResult = Assert.IsType<ObjectResult>(await serverTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, serverResult.StatusCode);

            // 2. Client abort (RequestAborted cancelled) -> 499
            using var clientCts = new CancellationTokenSource();
            clientCts.Cancel();
            var clientAbortHttp = new DefaultHttpContext { RequestAborted = clientCts.Token };
            var controller2 = new TtsController(sdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = clientAbortHttp }
            };
            var clientResult = await controller2.PredictBatch(batchRequest);
            Assert.IsType<EmptyResult>(clientResult);
            Assert.Equal(499, clientAbortHttp.Response.StatusCode);
        }

        [Fact]
        public async Task TtsController_CreateStreamSession_Returns499OnClientAbort_And503OnServerCancellation()
        {
            using var res = new TempModelResources();
            var loadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                loadAsync: async (_, ct) =>
                {
                    loadStarted.TrySetResult();
                    await Task.Delay(Timeout.Infinite, ct);
                }));

            using var lifetime = new FakeHostApplicationLifetime();
            var timeProvider = new ManualTimerTimeProvider();
            using var coordinator = new ShutdownCoordinator(
                lifetime,
                new ShutdownOptions { DrainGracePeriodSeconds = 5, HostShutdownTimeoutSeconds = 30 },
                NullLogger<ShutdownCoordinator>.Instance,
                timeProvider);
            using var sessionManager = new StreamSessionManager(coordinator);

            // 1. Server-initiated cancellation via DrainExpiredToken while waiting for cold GetSamplingRateAsync -> 503
            var serverCancelHttp = new DefaultHttpContext();
            var controller1 = new TtsController(sdk, sessionManager, null, coordinator)
            {
                ControllerContext = new ControllerContext { HttpContext = serverCancelHttp }
            };
            var createTask = controller1.CreateStreamSession(new TtsRequest { Text = "hello" });
            await loadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            lifetime.TriggerStopping();
            timeProvider.Advance(TimeSpan.FromSeconds(5));

            var serverResult = Assert.IsType<ObjectResult>(await createTask.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, serverResult.StatusCode);

            // 2. Client abort (RequestAborted cancelled) -> 499
            using var clientCts = new CancellationTokenSource();
            clientCts.Cancel();
            var clientAbortHttp = new DefaultHttpContext { RequestAborted = clientCts.Token };
            var controller2 = new TtsController(sdk, new StreamSessionManager())
            {
                ControllerContext = new ControllerContext { HttpContext = clientAbortHttp }
            };
            var clientResult = await controller2.CreateStreamSession(new TtsRequest { Text = "hello" });
            Assert.IsType<EmptyResult>(clientResult);
            Assert.Equal(499, clientAbortHttp.Response.StatusCode);
        }

        [Fact]
        public async Task TtsController_PredictStream_Returns499OnClientAbort_And503OnServerCancellation()
        {
            using var res = new TempModelResources();
            async IAsyncEnumerable<float[]> ThrowingStream([EnumeratorCancellation] CancellationToken ct)
            {
                await Task.CompletedTask;
                throw new OperationCanceledException("server cancelled stream");
#pragma warning disable CS0162
                yield break;
#pragma warning restore CS0162
            }

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictStreamAsync: (_, _, ct) => ThrowingStream(ct)));
            await sdk.InitializeAsync();
            using var sessionManager = new StreamSessionManager();

            // 1. Server-initiated cancellation (RequestAborted not cancelled) -> 503
            var serverCancelHttp = new DefaultHttpContext();
            serverCancelHttp.Response.Body = new MemoryStream();
            var controller1 = new TtsController(sdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = serverCancelHttp }
            };
            await controller1.PredictStream("hello");
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, serverCancelHttp.Response.StatusCode);

            // 2. Client abort (RequestAborted cancelled) -> 499
            using var clientCts = new CancellationTokenSource();
            clientCts.Cancel();
            var clientAbortHttp = new DefaultHttpContext { RequestAborted = clientCts.Token };
            clientAbortHttp.Response.Body = new MemoryStream();
            var controller2 = new TtsController(sdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = clientAbortHttp }
            };
            await controller2.PredictStream("hello");
            Assert.Equal(499, clientAbortHttp.Response.StatusCode);
        }

        [Fact]
        public async Task TtsController_GetStream_Returns499OnClientOrSessionAbort_And503OnServerCancellation()
        {
            using var res = new TempModelResources();
            async IAsyncEnumerable<float[]> ThrowingStream([EnumeratorCancellation] CancellationToken ct)
            {
                await Task.CompletedTask;
                throw new OperationCanceledException("server cancelled stream session");
#pragma warning disable CS0162
                yield break;
#pragma warning restore CS0162
            }

            using var sdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictStreamAsync: (_, _, ct) => ThrowingStream(ct)));
            await sdk.InitializeAsync();
            using var sessionManager = new StreamSessionManager();

            // 1. Server-initiated cancellation (neither RequestAborted nor session token cancelled) -> 503
            var s1 = sessionManager.CreateSession("hello", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            var serverCancelHttp = new DefaultHttpContext();
            serverCancelHttp.Request.Headers["X-Stream-Token"] = s1.SessionToken;
            serverCancelHttp.Response.Body = new MemoryStream();
            var controller1 = new TtsController(sdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = serverCancelHttp }
            };
            await controller1.GetStream(s1.SessionId);
            Assert.Equal(StatusCodes.Status503ServiceUnavailable, serverCancelHttp.Response.StatusCode);

            // 2. Client abort (RequestAborted cancelled) -> 499
            var s2 = sessionManager.CreateSession("hello", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            using var clientCts = new CancellationTokenSource();
            clientCts.Cancel();
            var clientAbortHttp = new DefaultHttpContext { RequestAborted = clientCts.Token };
            clientAbortHttp.Request.Headers["X-Stream-Token"] = s2.SessionToken;
            clientAbortHttp.Response.Body = new MemoryStream();
            var controller2 = new TtsController(sdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = clientAbortHttp }
            };
            await controller2.GetStream(s2.SessionId);
            Assert.Equal(499, clientAbortHttp.Response.StatusCode);

            // 3. Explicit session cancellation (DELETE /api/tts/stream/{id}) -> 499
            var streamStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            async IAsyncEnumerable<float[]> BlockingStream([EnumeratorCancellation] CancellationToken ct)
            {
                streamStarted.TrySetResult();
                await Task.Delay(Timeout.Infinite, ct);
                yield break;
            }
            using var blockingSdk = new AstraTtsSdk(res.CreateConfig(), _ => new FakeShutdownEngine(
                predictStreamAsync: (_, _, ct) => BlockingStream(ct)));
            await blockingSdk.InitializeAsync();

            var s3 = sessionManager.CreateSession("hello", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            var sessionCancelHttp = new DefaultHttpContext();
            sessionCancelHttp.Request.Headers["X-Stream-Token"] = s3.SessionToken;
            sessionCancelHttp.Response.Body = new MemoryStream();
            var controller3 = new TtsController(blockingSdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = sessionCancelHttp }
            };
            var streamTask = controller3.GetStream(s3.SessionId);
            await streamStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.True(sessionManager.CancelSession(s3.SessionId));
            await streamTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal(499, sessionCancelHttp.Response.StatusCode);
        }

        [Fact]
        public async Task ITtsEngine_DefaultLoadAsyncWithCancellationToken_DelegatesToLoadAsync()
        {
            var legacyEngine = new LegacyLoadOnlyEngine();
            ITtsEngine engine = legacyEngine;

            await engine.LoadAsync(new TTSConfig(), CancellationToken.None);

            Assert.Equal(1, legacyEngine.LoadCalls);
        }
    }

    [Collection(nameof(WebSharedStateCollection))]
    public class PhasedShutdownConverterTests
    {
        private sealed class FakeHostApplicationLifetime : IHostApplicationLifetime, IDisposable
        {
            private readonly CancellationTokenSource _stopping = new();
            public CancellationToken ApplicationStarted => CancellationToken.None;
            public CancellationToken ApplicationStopping => _stopping.Token;
            public CancellationToken ApplicationStopped => CancellationToken.None;
            public void TriggerStopping() => _stopping.Cancel();
            public void StopApplication() => _stopping.Cancel();
            public void Dispose() => _stopping.Dispose();
        }

        [Fact]
        public async Task ConverterRun_StaysAliveDuringGracePeriodAndTerminatesProcessWhenDrainExpires()
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-conv-shutdown-" + Guid.NewGuid().ToString("N"));
            var resourcesDir = Path.Combine(root, "resources");
            var converterDir = Path.Combine(root, "tools", "converter");
            Directory.CreateDirectory(Path.Combine(resourcesDir, "models_v1"));
            Directory.CreateDirectory(Path.Combine(resourcesDir, "avatars"));
            Directory.CreateDirectory(converterDir);

            try
            {
                File.WriteAllText(Path.Combine(converterDir, "v1_converter.py"), "# stub\n");
                var ckptFile = Path.Combine(root, "model.ckpt");
                var pthFile = Path.Combine(root, "model.pth");
                File.WriteAllText(ckptFile, "ckpt");
                File.WriteAllText(pthFile, "pth");
                var readyFile = Path.Combine(root, "started.flag");

                string fakePython;
                if (OperatingSystem.IsWindows())
                {
                    fakePython = Path.Combine(converterDir, "fake_python.cmd");
                    File.WriteAllText(fakePython, $"@echo off\r\necho started > \"{readyFile}\"\r\necho converter-running\r\nping -n 30 127.0.0.1 >nul\r\n");
                }
                else
                {
                    fakePython = Path.Combine(converterDir, "fake_python.sh");
                    File.WriteAllText(fakePython, $"#!/bin/sh\necho started > \"{readyFile}\"\necho converter-running\nsleep 30\n");
                    File.SetUnixFileMode(
                        fakePython,
                        UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
                }

                using var sdk = new AstraTtsSdk(new TTSConfig
                {
                    ResourcesDir = resourcesDir,
                    ConverterPython = fakePython
                });

                using var lifetime = new FakeHostApplicationLifetime();
                using var coordinator = new ShutdownCoordinator(
                    lifetime,
                    new ShutdownOptions { DrainGracePeriodSeconds = 0.2, HostShutdownTimeoutSeconds = 5 },
                    NullLogger<ShutdownCoordinator>.Instance);
                using var sessionManager = new StreamSessionManager(coordinator);

                var http = new DefaultHttpContext();
                http.Response.Body = new MemoryStream();
                var controller = new TtsController(sdk, sessionManager, null, coordinator)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };

                var runTask = controller.ConverterRun(ckpt: ckptFile, pth: pthFile, avatarId: "test_avatar", format: "v1");

                // Wait until the fake converter subprocess has started.
                var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(5);
                while (!File.Exists(readyFile) && DateTime.UtcNow < deadline)
                {
                    await Task.Delay(20);
                }
                Assert.True(File.Exists(readyFile), "Expected converter subprocess to start.");

                // Trigger shutdown: converter stays alive briefly during grace period, then terminates promptly on drain expiry.
                lifetime.TriggerStopping();
                await runTask.WaitAsync(TimeSpan.FromSeconds(5));

                var output = Encoding.UTF8.GetString(((MemoryStream)http.Response.Body).ToArray());
                Assert.Contains("converter-running", output);
            }
            finally
            {
                try
                {
                    if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }
    }
}

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Models;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class BackpressureAndFfmpegTests
    {
        private sealed class TempResources : IDisposable
        {
            public string Root { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-web-bp-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "default"));
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
                }
                catch { /* best effort */ }
            }
        }

        private sealed class GatedEngine : ITtsEngine
        {
            private readonly Func<string, Task>? _onPredict;
            public int SamplingRate => 24000;

            public GatedEngine(Func<string, Task>? onPredict = null)
            {
                _onPredict = onPredict;
            }

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public async Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                if (_onPredict != null) await _onPredict(text).ConfigureAwait(false);
                return new TtsResult { Audio = new float[240], TokenCount = 1, SampleRate = SamplingRate };
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                if (_onPredict != null) await _onPredict(text).ConfigureAwait(false);
                yield return new float[240];
            }

            public void Dispose() { }
        }

        private sealed class FakeHostEnvironment : IHostEnvironment
        {
            public string EnvironmentName { get; set; } = Environments.Production;
            public string ApplicationName { get; set; } = "AstraTTS.Web.Tests";
            public string ContentRootPath { get; set; } = AppContext.BaseDirectory;
            public IFileProvider ContentRootFileProvider { get; set; } = new NullFileProvider();
        }

        private sealed class StartedResponseFeature : IHttpResponseFeature
        {
            public int StatusCode { get; set; } = 200;
            public string? ReasonPhrase { get; set; }
            public IHeaderDictionary Headers { get; set; } = new HeaderDictionary();
            public Stream Body { get; set; } = new MemoryStream();
            public bool HasStarted => true;
            public void OnStarting(Func<object, Task> callback, object state) { }
            public void OnCompleted(Func<object, Task> callback, object state) { }
        }

        [Fact]
        public async Task TtsExceptionMiddleware_MapsQueueFull_To429WithRetryAfter()
        {
            var middleware = new TtsExceptionMiddleware(
                _ => throw new TtsQueueFullException(maxQueueDepth: 8, retryAfterSeconds: 3),
                NullLogger<TtsExceptionMiddleware>.Instance,
                new FakeHostEnvironment());

            var ctx = new DefaultHttpContext();
            var body = new MemoryStream();
            ctx.Response.Body = body;

            await middleware.InvokeAsync(ctx);

            Assert.Equal(429, ctx.Response.StatusCode);
            Assert.Equal("3", ctx.Response.Headers.RetryAfter.ToString());
            Assert.Equal("application/json", ctx.Response.ContentType);

            body.Position = 0;
            using var doc = JsonDocument.Parse(body);
            Assert.False(doc.RootElement.GetProperty("success").GetBoolean());
            Assert.Equal(nameof(TtsQueueFullException), doc.RootElement.GetProperty("type").GetString());
        }

        [Fact]
        public async Task TtsExceptionMiddleware_MapsQueueTimeout_To503()
        {
            var middleware = new TtsExceptionMiddleware(
                _ => throw new TtsQueueTimeoutException(250),
                NullLogger<TtsExceptionMiddleware>.Instance,
                new FakeHostEnvironment());

            var ctx = new DefaultHttpContext();
            var body = new MemoryStream();
            ctx.Response.Body = body;

            await middleware.InvokeAsync(ctx);

            Assert.Equal(503, ctx.Response.StatusCode);
            Assert.Equal("application/json", ctx.Response.ContentType);

            body.Position = 0;
            using var doc = JsonDocument.Parse(body);
            Assert.False(doc.RootElement.GetProperty("success").GetBoolean());
            Assert.Equal(nameof(TtsQueueTimeoutException), doc.RootElement.GetProperty("type").GetString());
        }

        [Fact]
        public async Task TtsExceptionMiddleware_DoesNotWrite_WhenResponseHasStarted()
        {
            var middleware = new TtsExceptionMiddleware(
                _ => throw new TtsQueueFullException(maxQueueDepth: 1, retryAfterSeconds: 2),
                NullLogger<TtsExceptionMiddleware>.Instance,
                new FakeHostEnvironment());

            var features = new FeatureCollection();
            var startedFeature = new StartedResponseFeature();
            features.Set<IHttpResponseFeature>(startedFeature);
            var ctx = new DefaultHttpContext(features);

            await middleware.InvokeAsync(ctx);

            Assert.Equal(200, startedFeature.StatusCode);
            Assert.Equal(0, startedFeature.Body.Length);
            Assert.False(startedFeature.Headers.ContainsKey("Retry-After"));
        }

        [Fact]
        public async Task TtsController_Endpoints_Return429OnQueueFull_And503OnTimeout_ViaMiddleware()
        {
            using var res = new TempResources();
            var blockerEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseBlocker = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            // 1) Queue full -> HTTP 429 + Retry-After
            var fullCfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxQueueDepth = 0,
                QueueRetryAfterSeconds = 4,
                QueueTimeoutMs = 15000,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using (var sdk = new AstraTtsSdk(fullCfg, _ => new GatedEngine(async text =>
            {
                if (text == "hold")
                {
                    blockerEntered.TrySetResult();
                    await releaseBlocker.Task;
                }
            })))
            {
                await sdk.InitializeAsync();
                var holdTask = sdk.PredictAsync("hold");
                await blockerEntered.Task;

                var sessions = new StreamSessionManager();

                // Predict -> 429
                var (status1, retry1, _) = await InvokeThroughMiddlewareAsync(http =>
                {
                    var ctrl = new TtsController(sdk, sessions) { ControllerContext = new ControllerContext { HttpContext = http } };
                    return ctrl.Predict(new TtsRequest { Text = "overflow" });
                });
                Assert.Equal(429, status1);
                Assert.Equal("4", retry1);

                // PredictStream -> 429
                var (status2, retry2, _) = await InvokeThroughMiddlewareAsync(http =>
                {
                    var ctrl = new TtsController(sdk, sessions) { ControllerContext = new ControllerContext { HttpContext = http } };
                    return ctrl.PredictStream("overflow");
                });
                Assert.Equal(429, status2);
                Assert.Equal("4", retry2);

                // PredictBatch -> 429
                var (status3, retry3, _) = await InvokeThroughMiddlewareAsync(http =>
                {
                    var ctrl = new TtsController(sdk, sessions) { ControllerContext = new ControllerContext { HttpContext = http } };
                    return ctrl.PredictBatch(new TtsBatchRequest
                    {
                        Items = new List<TtsBatchItemRequest> { new() { Text = "overflow" } }
                    });
                });
                Assert.Equal(429, status3);
                Assert.Equal("4", retry3);

                releaseBlocker.SetResult();
                await holdTask;
            }

            // 2) Queue timeout -> HTTP 503
            var timeoutEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseTimeout = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var timeoutCfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxQueueDepth = 4,
                QueueTimeoutMs = 60,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using (var sdk = new AstraTtsSdk(timeoutCfg, _ => new GatedEngine(async text =>
            {
                if (text == "hold")
                {
                    timeoutEntered.TrySetResult();
                    await releaseTimeout.Task;
                }
            })))
            {
                await sdk.InitializeAsync();
                var holdTask = sdk.PredictAsync("hold");
                await timeoutEntered.Task;

                var sessions = new StreamSessionManager();
                var (status, _, _) = await InvokeThroughMiddlewareAsync(http =>
                {
                    var ctrl = new TtsController(sdk, sessions) { ControllerContext = new ControllerContext { HttpContext = http } };
                    return ctrl.Predict(new TtsRequest { Text = "slow" });
                });
                Assert.Equal(503, status);

                releaseTimeout.SetResult();
                await holdTask;
            }
        }

        [Fact]
        public async Task OpenAIAudioController_Speech_Returns429WithRetryAfter_And503OnTimeout()
        {
            using var res = new TempResources();

            // 1) Queue full -> 429 + Retry-After
            var entered1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var release1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var cfgFull = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxQueueDepth = 0,
                QueueRetryAfterSeconds = 2,
                QueueTimeoutMs = 15000,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using (var sdk = new AstraTtsSdk(cfgFull, _ => new GatedEngine(async text =>
            {
                if (text == "hold")
                {
                    entered1.TrySetResult();
                    await release1.Task;
                }
            })))
            {
                await sdk.InitializeAsync();
                var holdTask = sdk.PredictAsync("hold");
                await entered1.Task;

                var http = new DefaultHttpContext();
                var ctrl = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };

                var actionResult = await ctrl.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "wav" });
                var obj = Assert.IsType<ObjectResult>(actionResult);
                Assert.Equal(429, obj.StatusCode);
                Assert.Equal("2", http.Response.Headers.RetryAfter.ToString());

                release1.SetResult();
                await holdTask;
            }

            // 2) Queue timeout -> 503
            var entered2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var release2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var cfgTimeout = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxQueueDepth = 4,
                QueueTimeoutMs = 60,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using (var sdk = new AstraTtsSdk(cfgTimeout, _ => new GatedEngine(async text =>
            {
                if (text == "hold")
                {
                    entered2.TrySetResult();
                    await release2.Task;
                }
            })))
            {
                await sdk.InitializeAsync();
                var holdTask = sdk.PredictAsync("hold");
                await entered2.Task;

                var http = new DefaultHttpContext();
                var ctrl = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };

                var actionResult = await ctrl.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "wav" });
                var obj = Assert.IsType<ObjectResult>(actionResult);
                Assert.Equal(503, obj.StatusCode);

                release2.SetResult();
                await holdTask;
            }
        }

        [Fact]
        public async Task OpenAIAudioController_Mp3_BoundsConcurrentFfmpegProcesses()
        {
            using var res = new TempResources();
            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 6,
                MaxConcurrentFfmpeg = 2,
                QueueTimeoutMs = 15000,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new GatedEngine());
            await sdk.InitializeAsync();
            using var limiter = new FfmpegProcessLimiter(cfg.MaxConcurrentFfmpeg);

            int peakActive = 0;
            using var monitorCts = new CancellationTokenSource();
            var monitorTask = Task.Run(async () =>
            {
                while (!monitorCts.IsCancellationRequested)
                {
                    int cur = limiter.ActiveCount;
                    int prev;
                    while (cur > (prev = Volatile.Read(ref peakActive)))
                        Interlocked.CompareExchange(ref peakActive, cur, prev);
                    await Task.Delay(5);
                }
            });

            ProcessStartInfo CreateFakeFfmpeg(int sampleRate, string format)
            {
                if (OperatingSystem.IsWindows())
                {
                    return new ProcessStartInfo
                    {
                        FileName = "cmd.exe",
                        Arguments = "/c \"ping -n 2 127.0.0.1 >nul & echo ID3FAKE\"",
                        RedirectStandardInput = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                }

                return new ProcessStartInfo
                {
                    FileName = "/bin/sh",
                    ArgumentList = { "-c", "cat >/dev/null; sleep 0.15; printf 'ID3FAKE'" },
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
            }

            var tasks = Enumerable.Range(0, 6).Select(_ => Task.Run(async () =>
            {
                var http = new DefaultHttpContext();
                var ctrl = new OpenAIAudioController(
                    sdk,
                    NullLogger<OpenAIAudioController>.Instance,
                    limiter,
                    CreateFakeFfmpeg)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };

                var result = await ctrl.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "mp3" });
                var file = Assert.IsType<FileContentResult>(result);
                Assert.Equal("audio/mpeg", file.ContentType);
                Assert.True(file.FileContents.Length > 0);
            })).ToArray();

            await Task.WhenAll(tasks);
            monitorCts.Cancel();
            await monitorTask;

            Assert.InRange(peakActive, 1, 2);
            Assert.Equal(0, limiter.ActiveCount);
        }

        [Fact]
        public async Task OpenAIAudioController_Mp3_TerminatesChildProcessCleanlyOnCancellation()
        {
            using var res = new TempResources();
            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 2,
                MaxConcurrentFfmpeg = 2,
                QueueTimeoutMs = 15000,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new GatedEngine());
            await sdk.InitializeAsync();
            using var limiter = new FfmpegProcessLimiter(cfg.MaxConcurrentFfmpeg);

            string pidFile = Path.Combine(res.Root, "child.pid");
            ProcessStartInfo CreateLongRunningFakeFfmpeg(int sampleRate, string format)
            {
                if (OperatingSystem.IsWindows())
                {
                    return new ProcessStartInfo
                    {
                        FileName = "powershell.exe",
                        ArgumentList = { "-NoProfile", "-Command", $"$PID | Set-Content -Path '{pidFile}'; Start-Sleep -Seconds 30" },
                        RedirectStandardInput = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                }

                return new ProcessStartInfo
                {
                    FileName = "/bin/sh",
                    ArgumentList = { "-c", $"echo $$ > '{pidFile}'; exec sleep 30" },
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
            }

            using var abortCts = new CancellationTokenSource();
            var http = new DefaultHttpContext { RequestAborted = abortCts.Token };
            var ctrl = new OpenAIAudioController(
                sdk,
                NullLogger<OpenAIAudioController>.Instance,
                limiter,
                CreateLongRunningFakeFfmpeg)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var speechTask = ctrl.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "mp3" });

            // Wait for the child process to write its PID file.
            var deadline = DateTime.UtcNow.AddSeconds(5);
            int childPid = -1;
            while (DateTime.UtcNow < deadline)
            {
                if (File.Exists(pidFile))
                {
                    string text = File.ReadAllText(pidFile).Trim();
                    if (int.TryParse(text, out childPid) && childPid > 0)
                        break;
                }
                await Task.Delay(10);
            }
            Assert.True(childPid > 0, "Child process did not start within timeout.");

            abortCts.Cancel();
            var result = await speechTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.IsType<EmptyResult>(result);
            Assert.Equal(499, http.Response.StatusCode);
            Assert.Equal(0, limiter.ActiveCount);

            // Verify child process is terminated.
            bool stillRunning = false;
            try
            {
                using var p = Process.GetProcessById(childPid);
                stillRunning = !p.HasExited;
            }
            catch (ArgumentException)
            {
                stillRunning = false;
            }
            Assert.False(stillRunning, $"Child process {childPid} should have been terminated on cancellation.");
        }

        [Fact]
        public async Task TtsController_PredictBatchStream_Returns429WithRetryAfterAndJson_WhenPoolSaturated()
        {
            using var res = new TempResources();
            var blockerEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseBlocker = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxQueueDepth = 0,
                QueueRetryAfterSeconds = 4,
                QueueTimeoutMs = 15000,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new GatedEngine(async text =>
            {
                if (text == "hold")
                {
                    blockerEntered.TrySetResult();
                    await releaseBlocker.Task;
                }
            }));
            await sdk.InitializeAsync();

            var holdTask = sdk.PredictAsync("hold");
            await blockerEntered.Task;

            var sessions = new StreamSessionManager();
            var (status, retryAfter, contentType, headers, body) = await InvokeThroughMiddlewareDetailedAsync(http =>
            {
                var ctrl = new TtsController(sdk, sessions) { ControllerContext = new ControllerContext { HttpContext = http } };
                return ctrl.PredictBatchStream(new TtsBatchRequest
                {
                    Items = new List<TtsBatchItemRequest>
                    {
                        new() { Id = "invalid", Text = "   " },
                        new() { Id = "valid", Text = "overflow" }
                    }
                });
            });

            Assert.Equal(429, status);
            Assert.Equal("4", retryAfter);
            Assert.Equal("application/json", contentType);
            Assert.False(headers.ContainsKey("X-Batch-Count"));
            using var doc = JsonDocument.Parse(body);
            Assert.False(doc.RootElement.GetProperty("success").GetBoolean());
            Assert.Equal(nameof(TtsQueueFullException), doc.RootElement.GetProperty("type").GetString());

            releaseBlocker.SetResult();
            await holdTask;
        }

        [Fact]
        public async Task TtsController_GetStream_ReturnsJsonErrorWithoutAudioHeaders_WhenPredictStreamFailsBeforeFirstChunk()
        {
            using var res = new TempResources();
            var blockerEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseBlocker = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxQueueDepth = 0,
                QueueRetryAfterSeconds = 3,
                QueueTimeoutMs = 15000,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new GatedEngine(async text =>
            {
                if (text == "hold")
                {
                    blockerEntered.TrySetResult();
                    await releaseBlocker.Task;
                }
            }));
            await sdk.InitializeAsync();

            var holdTask = sdk.PredictAsync("hold");
            await blockerEntered.Task;

            var sessions = new StreamSessionManager();
            var created = sessions.CreateSession(
                text: "stream-overflow",
                avatarId: "default",
                referenceId: null,
                speed: 1.0f,
                noiseScale: 0.5f,
                temperature: 1.0f,
                topK: 15,
                streamingChunkSize: 24,
                priorityMode: null,
                languages: null,
                sampleSteps: null,
                cfgRate: null);

            var (status, retryAfter, contentType, headers, body) = await InvokeThroughMiddlewareDetailedAsync(http =>
            {
                http.Request.Headers["X-Stream-Token"] = created.SessionToken;
                var ctrl = new TtsController(sdk, sessions) { ControllerContext = new ControllerContext { HttpContext = http } };
                return ctrl.GetStream(created.SessionId);
            });

            Assert.Equal(429, status);
            Assert.Equal("3", retryAfter);
            Assert.Equal("application/json", contentType);
            Assert.False(headers.ContainsKey("Content-Disposition"));
            Assert.DoesNotContain(headers.Keys, k => k.StartsWith("X-Audio-", StringComparison.OrdinalIgnoreCase));

            using var doc = JsonDocument.Parse(body);
            Assert.False(doc.RootElement.GetProperty("success").GetBoolean());
            Assert.Equal(nameof(TtsQueueFullException), doc.RootElement.GetProperty("type").GetString());

            releaseBlocker.SetResult();
            await holdTask;
        }

        [Fact]
        public async Task OpenAIAudioController_Speech_Returns503WithOpenAIError_WhenModelPoolCapacityReached()
        {
            using var res = new TempResources();
            Directory.CreateDirectory(Path.Combine(res.Root, "models_v2", "secondary"));

            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxLoadedModels = 1,
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "default", ModelId = "default", UseEngineV2 = true },
                    new Avatar { Id = "secondary", ModelId = "secondary", UseEngineV2 = true }
                }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new GatedEngine());
            await sdk.InitializeAsync();

            var http = new DefaultHttpContext();
            var ctrl = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var actionResult = await ctrl.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = "secondary",
                ResponseFormat = "wav"
            });

            var obj = Assert.IsType<ObjectResult>(actionResult);
            Assert.Equal(503, obj.StatusCode);

            string json = JsonSerializer.Serialize(obj.Value);
            using var doc = JsonDocument.Parse(json);
            var error = doc.RootElement.GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Contains("capacity limit", error.GetProperty("message").GetString(), StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task FfmpegProcessLimiter_EnforcesUpdatedLimit_AfterSdkConfigReload()
        {
            using var res = new TempResources();
            var initialCfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxConcurrentFfmpeg = 2,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(initialCfg, _ => new GatedEngine());
            await sdk.InitializeAsync();
            using var limiter = new FfmpegProcessLimiter(sdk);

            Assert.Equal(2, limiter.MaxConcurrency);

            // Acquire 2 slots while limit is 2.
            var lease1 = await limiter.AcquireAsync(timeoutMs: 1000, CancellationToken.None);
            var lease2 = await limiter.AcquireAsync(timeoutMs: 1000, CancellationToken.None);
            Assert.Equal(2, limiter.ActiveCount);

            // Reload config reducing MaxConcurrentFfmpeg from 2 -> 1.
            var reducedCfg = initialCfg.Clone();
            reducedCfg.MaxConcurrentFfmpeg = 1;
            await sdk.ApplyConfigAsync(reducedCfg);

            Assert.Equal(1, limiter.MaxConcurrency);
            // In-flight leases remain intact.
            Assert.Equal(2, limiter.ActiveCount);

            // Releasing 1 of 2 still leaves 1 active == new limit (1), so a new caller must time out.
            lease1.Dispose();
            Assert.Equal(1, limiter.ActiveCount);
            await Assert.ThrowsAsync<TtsQueueTimeoutException>(
                () => limiter.AcquireAsync(timeoutMs: 50, CancellationToken.None));

            // Releasing the 2nd brings active to 0; now 1 slot can be acquired, and a 2nd concurrent one times out.
            lease2.Dispose();
            Assert.Equal(0, limiter.ActiveCount);

            var lease3 = await limiter.AcquireAsync(timeoutMs: 1000, CancellationToken.None);
            Assert.Equal(1, limiter.ActiveCount);
            await Assert.ThrowsAsync<TtsQueueTimeoutException>(
                () => limiter.AcquireAsync(timeoutMs: 50, CancellationToken.None));

            // Queue two waiters, then reload config increasing MaxConcurrentFfmpeg from 1 -> 3;
            // both waiters must be woken immediately without releasing lease3.
            var waiter1 = limiter.AcquireAsync(timeoutMs: 5000, CancellationToken.None);
            var waiter2 = limiter.AcquireAsync(timeoutMs: 5000, CancellationToken.None);

            var expandedCfg = initialCfg.Clone();
            expandedCfg.MaxConcurrentFfmpeg = 3;
            await sdk.ApplyConfigAsync(expandedCfg);

            Assert.Equal(3, limiter.MaxConcurrency);
            using var lease4 = await waiter1.WaitAsync(TimeSpan.FromSeconds(5));
            using var lease5 = await waiter2.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal(3, limiter.ActiveCount);

            lease3.Dispose();
        }

        [Fact]
        public async Task FfmpegProcessLimiter_AcquireAsync_ThrowsQueueFull_WhenDepthReached_EvenWithoutTimeout()
        {
            using var limiter = new FfmpegProcessLimiter(maxConcurrency: 1, maxQueueDepth: 1, retryAfterSeconds: 7);

            using var lease1 = await limiter.AcquireAsync(timeoutMs: 0, CancellationToken.None);
            Assert.Equal(1, limiter.ActiveCount);
            Assert.Equal(0, limiter.QueuedCount);

            // First waiter fits within MaxQueueDepth = 1 even with timeoutMs <= 0.
            var waiter1 = limiter.AcquireAsync(timeoutMs: 0, CancellationToken.None);
            Assert.Equal(1, limiter.QueuedCount);

            // Subsequent callers exceed MaxQueueDepth = 1 and fail fast with TtsQueueFullException
            // even when QueueTimeoutMs is 0 or negative.
            var exZero = await Assert.ThrowsAsync<TtsQueueFullException>(
                () => limiter.AcquireAsync(timeoutMs: 0, CancellationToken.None));
            Assert.Equal(1, exZero.MaxQueueDepth);
            Assert.Equal(7, exZero.RetryAfterSeconds);
            Assert.Contains("ffmpeg", exZero.Message, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("Engine pool", exZero.Message, StringComparison.OrdinalIgnoreCase);

            var exNegative = await Assert.ThrowsAsync<TtsQueueFullException>(
                () => limiter.AcquireAsync(timeoutMs: -1, CancellationToken.None));
            Assert.Equal(1, exNegative.MaxQueueDepth);
            Assert.Equal(7, exNegative.RetryAfterSeconds);
            Assert.Equal(1, limiter.QueuedCount);

            lease1.Dispose();
            using var lease2 = await waiter1.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal(1, limiter.ActiveCount);
            Assert.Equal(0, limiter.QueuedCount);

            lease2.Dispose();
            Assert.Equal(0, limiter.ActiveCount);
            Assert.Equal(0, limiter.QueuedCount);
        }

        [Fact]
        public async Task FfmpegProcessLimiter_MaxQueueDepth_ZeroRejectsImmediately_NegativeIsUnbounded()
        {
            using (var zeroCap = new FfmpegProcessLimiter(maxConcurrency: 1, maxQueueDepth: 0, retryAfterSeconds: 4))
            {
                using var lease = await zeroCap.AcquireAsync(timeoutMs: 0, CancellationToken.None);

                var preEx = Assert.Throws<TtsQueueFullException>(() => zeroCap.ThrowIfQueueFull());
                Assert.Equal(0, preEx.MaxQueueDepth);
                Assert.Equal(4, preEx.RetryAfterSeconds);

                var acqEx = await Assert.ThrowsAsync<TtsQueueFullException>(
                    () => zeroCap.AcquireAsync(timeoutMs: 0, CancellationToken.None));
                Assert.Equal(0, acqEx.MaxQueueDepth);
                Assert.Equal(4, acqEx.RetryAfterSeconds);
                Assert.Equal(0, zeroCap.QueuedCount);
            }

            using (var unbounded = new FfmpegProcessLimiter(maxConcurrency: 1, maxQueueDepth: -1, retryAfterSeconds: 2))
            {
                var lease = await unbounded.AcquireAsync(timeoutMs: 0, CancellationToken.None);
                var w1 = unbounded.AcquireAsync(timeoutMs: 5000, CancellationToken.None);
                var w2 = unbounded.AcquireAsync(timeoutMs: 5000, CancellationToken.None);
                var w3 = unbounded.AcquireAsync(timeoutMs: 5000, CancellationToken.None);

                Assert.Equal(3, unbounded.QueuedCount);
                unbounded.ThrowIfQueueFull();

                lease.Dispose();
                using (await w1.WaitAsync(TimeSpan.FromSeconds(5))) { }
                using (await w2.WaitAsync(TimeSpan.FromSeconds(5))) { }
                using (await w3.WaitAsync(TimeSpan.FromSeconds(5))) { }

                Assert.Equal(0, unbounded.ActiveCount);
                Assert.Equal(0, unbounded.QueuedCount);
            }
        }

        [Fact]
        public async Task FfmpegProcessLimiter_EnforcesUpdatedQueueDepthAndRetryAfter_AfterSdkConfigReload()
        {
            using var res = new TempResources();
            var initialCfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxConcurrentFfmpeg = 1,
                MaxFfmpegQueueDepth = 2,
                QueueRetryAfterSeconds = 2,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(initialCfg, _ => new GatedEngine());
            await sdk.InitializeAsync();
            using var limiter = new FfmpegProcessLimiter(sdk);

            Assert.Equal(2, limiter.MaxQueueDepth);
            Assert.Equal(2, limiter.RetryAfterSeconds);

            var lease1 = await limiter.AcquireAsync(timeoutMs: 1000, CancellationToken.None);
            var waiter1 = limiter.AcquireAsync(timeoutMs: 5000, CancellationToken.None);
            Assert.Equal(1, limiter.ActiveCount);
            Assert.Equal(1, limiter.QueuedCount);

            // Reduce MaxFfmpegQueueDepth 2 -> 1 and update QueueRetryAfterSeconds 2 -> 5.
            // In-flight lease and already-queued waiter must remain intact.
            var tighterCfg = initialCfg.Clone();
            tighterCfg.MaxFfmpegQueueDepth = 1;
            tighterCfg.QueueRetryAfterSeconds = 5;
            await sdk.ApplyConfigAsync(tighterCfg);

            Assert.Equal(1, limiter.MaxQueueDepth);
            Assert.Equal(5, limiter.RetryAfterSeconds);
            Assert.Equal(1, limiter.ActiveCount);
            Assert.Equal(1, limiter.QueuedCount);

            var preEx = Assert.Throws<TtsQueueFullException>(() => limiter.ThrowIfQueueFull());
            Assert.Equal(1, preEx.MaxQueueDepth);
            Assert.Equal(5, preEx.RetryAfterSeconds);

            var acqEx = await Assert.ThrowsAsync<TtsQueueFullException>(
                () => limiter.AcquireAsync(timeoutMs: 0, CancellationToken.None));
            Assert.Equal(1, acqEx.MaxQueueDepth);
            Assert.Equal(5, acqEx.RetryAfterSeconds);

            // Expand MaxFfmpegQueueDepth 1 -> 2 and QueueRetryAfterSeconds 5 -> 9.
            var widerCfg = initialCfg.Clone();
            widerCfg.MaxFfmpegQueueDepth = 2;
            widerCfg.QueueRetryAfterSeconds = 9;
            await sdk.ApplyConfigAsync(widerCfg);

            Assert.Equal(2, limiter.MaxQueueDepth);
            Assert.Equal(9, limiter.RetryAfterSeconds);
            limiter.ThrowIfQueueFull();

            var waiter2 = limiter.AcquireAsync(timeoutMs: 5000, CancellationToken.None);
            Assert.Equal(2, limiter.QueuedCount);

            var overflowEx = await Assert.ThrowsAsync<TtsQueueFullException>(
                () => limiter.AcquireAsync(timeoutMs: 0, CancellationToken.None));
            Assert.Equal(2, overflowEx.MaxQueueDepth);
            Assert.Equal(9, overflowEx.RetryAfterSeconds);

            lease1.Dispose();
            using (await waiter1.WaitAsync(TimeSpan.FromSeconds(5))) { }
            using (await waiter2.WaitAsync(TimeSpan.FromSeconds(5))) { }
            Assert.Equal(0, limiter.ActiveCount);
            Assert.Equal(0, limiter.QueuedCount);
        }

        [Fact]
        public async Task OpenAIAudioController_Speech_PreSynthesisGuard_Returns429WithRetryAfter_WithoutInvokingPredict()
        {
            using var res = new TempResources();
            int predictCalls = 0;
            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 2,
                MaxConcurrentFfmpeg = 1,
                MaxFfmpegQueueDepth = 0,
                QueueRetryAfterSeconds = 6,
                QueueTimeoutMs = 0,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new GatedEngine(_ =>
            {
                Interlocked.Increment(ref predictCalls);
                return Task.CompletedTask;
            }));
            await sdk.InitializeAsync();
            using var limiter = new FfmpegProcessLimiter(sdk);

            // Occupy the single ffmpeg slot so the queue (depth 0) is already full.
            using var heldSlot = await limiter.AcquireAsync(timeoutMs: 1000, CancellationToken.None);

            foreach (var format in new[] { "mp3", "opus", "aac", "flac" })
            {
                var http = new DefaultHttpContext();
                var ctrl = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance, limiter)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };

                var actionResult = await ctrl.Speech(new OpenAISpeechRequest
                {
                    Input = "hello",
                    ResponseFormat = format
                });

                var obj = Assert.IsType<ObjectResult>(actionResult);
                Assert.Equal(429, obj.StatusCode);
                Assert.Equal("6", http.Response.Headers.RetryAfter.ToString());
                Assert.False(http.Response.Headers.ContainsKey("X-Synthesis-Time"));
                Assert.False(http.Response.Headers.ContainsKey("X-Audio-Duration"));

                using var doc = JsonDocument.Parse(JsonSerializer.Serialize(obj.Value));
                var error = doc.RootElement.GetProperty("error");
                Assert.Equal("rate_limit_error", error.GetProperty("type").GetString());
                Assert.Contains("ffmpeg", error.GetProperty("message").GetString(), StringComparison.OrdinalIgnoreCase);
            }

            Assert.Equal(0, Volatile.Read(ref predictCalls));

            // wav and pcm do not use FfmpegProcessLimiter and must still succeed.
            foreach (var format in new[] { "wav", "pcm" })
            {
                var http = new DefaultHttpContext();
                var ctrl = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance, limiter)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };

                var actionResult = await ctrl.Speech(new OpenAISpeechRequest
                {
                    Input = "hello",
                    ResponseFormat = format
                });

                Assert.IsType<FileContentResult>(actionResult);
                Assert.True(http.Response.Headers.ContainsKey("X-Synthesis-Time"));
                Assert.True(http.Response.Headers.ContainsKey("X-Audio-Duration"));
            }

            Assert.Equal(2, Volatile.Read(ref predictCalls));
        }

        [Fact]
        public async Task OpenAIAudioController_Speech_PostSynthesisRace_Returns429WithRetryAfter_AndOmitsAudioHeaders()
        {
            using var res = new TempResources();
            var enteredPredict = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var releasePredict = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 2,
                MaxConcurrentFfmpeg = 1,
                MaxFfmpegQueueDepth = 0,
                QueueRetryAfterSeconds = 5,
                QueueTimeoutMs = 0,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new GatedEngine(async _ =>
            {
                enteredPredict.TrySetResult();
                await releasePredict.Task;
            }));
            await sdk.InitializeAsync();
            using var limiter = new FfmpegProcessLimiter(sdk);

            static ProcessStartInfo CreateUnusedFakeFfmpeg(int sampleRate, string format) => new()
            {
                FileName = OperatingSystem.IsWindows() ? "cmd.exe" : "/bin/sh",
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            var http = new DefaultHttpContext();
            var ctrl = new OpenAIAudioController(
                sdk,
                NullLogger<OpenAIAudioController>.Instance,
                limiter,
                CreateUnusedFakeFfmpeg)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            // Start request while ffmpeg limiter is empty so pre-synthesis guard passes.
            var speechTask = ctrl.Speech(new OpenAISpeechRequest { Input = "race", ResponseFormat = "mp3" });
            await enteredPredict.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Saturate ffmpeg limiter before synthesis completes to trigger post-synthesis race.
            using var heldSlot = await limiter.AcquireAsync(timeoutMs: 1000, CancellationToken.None);
            releasePredict.SetResult();

            var actionResult = await speechTask.WaitAsync(TimeSpan.FromSeconds(5));
            var obj = Assert.IsType<ObjectResult>(actionResult);
            Assert.Equal(429, obj.StatusCode);
            Assert.Equal("5", http.Response.Headers.RetryAfter.ToString());
            Assert.False(http.Response.Headers.ContainsKey("X-Synthesis-Time"));
            Assert.False(http.Response.Headers.ContainsKey("X-Audio-Duration"));

            using var doc = JsonDocument.Parse(JsonSerializer.Serialize(obj.Value));
            var error = doc.RootElement.GetProperty("error");
            Assert.Equal("rate_limit_error", error.GetProperty("type").GetString());
            Assert.Contains("ffmpeg", error.GetProperty("message").GetString(), StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task OpenAIAudioController_Speech_OmitsAudioHeadersOnEncodingErrors_AndUsesInvariantCultureOnSuccess()
        {
            using var res = new TempResources();
            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 2,
                MaxConcurrentFfmpeg = 1,
                MaxFfmpegQueueDepth = 4,
                QueueTimeoutMs = 50,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new GatedEngine());
            await sdk.InitializeAsync();
            using var limiter = new FfmpegProcessLimiter(sdk);

            static ProcessStartInfo CreateFailingFakeFfmpeg(int sampleRate, string format) => OperatingSystem.IsWindows()
                ? new ProcessStartInfo
                {
                    FileName = "cmd.exe",
                    Arguments = "/c \"exit /b 1\"",
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                }
                : new ProcessStartInfo
                {
                    FileName = "/bin/sh",
                    ArgumentList = { "-c", "exit 1" },
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };

            static ProcessStartInfo CreateSlowFakeFfmpeg(int sampleRate, string format) => OperatingSystem.IsWindows()
                ? new ProcessStartInfo
                {
                    FileName = "powershell.exe",
                    ArgumentList = { "-NoProfile", "-Command", "Start-Sleep -Seconds 5" },
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                }
                : new ProcessStartInfo
                {
                    FileName = "/bin/sh",
                    ArgumentList = { "-c", "exec sleep 5" },
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };

            // 1. 503: ffmpeg queue timeout
            using (await limiter.AcquireAsync(timeoutMs: 1000, CancellationToken.None))
            {
                var http503 = new DefaultHttpContext();
                var ctrl503 = new OpenAIAudioController(
                    sdk, NullLogger<OpenAIAudioController>.Instance, limiter, CreateFailingFakeFfmpeg)
                {
                    ControllerContext = new ControllerContext { HttpContext = http503 }
                };
                var res503 = Assert.IsType<ObjectResult>(
                    await ctrl503.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "mp3" }));
                Assert.Equal(503, res503.StatusCode);
                Assert.False(http503.Response.Headers.ContainsKey("X-Synthesis-Time"));
                Assert.False(http503.Response.Headers.ContainsKey("X-Audio-Duration"));
            }

            // 2. 500: ffmpeg unavailable
            {
                var httpUnavail = new DefaultHttpContext();
                var ctrlUnavail = new OpenAIAudioController(
                    sdk, NullLogger<OpenAIAudioController>.Instance, findFfmpeg: () => null)
                {
                    ControllerContext = new ControllerContext { HttpContext = httpUnavail }
                };
                var resUnavail = Assert.IsType<ObjectResult>(
                    await ctrlUnavail.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "mp3" }));
                Assert.Equal(500, resUnavail.StatusCode);
                Assert.False(httpUnavail.Response.Headers.ContainsKey("X-Synthesis-Time"));
                Assert.False(httpUnavail.Response.Headers.ContainsKey("X-Audio-Duration"));
            }

            // 3. 504: ffmpeg process execution timeout
            {
                var http504 = new DefaultHttpContext();
                var ctrl504 = new OpenAIAudioController(
                    sdk, NullLogger<OpenAIAudioController>.Instance, limiter, CreateSlowFakeFfmpeg)
                {
                    ControllerContext = new ControllerContext { HttpContext = http504 },
                    FfmpegTimeout = TimeSpan.FromMilliseconds(100)
                };
                var res504 = Assert.IsType<ObjectResult>(
                    await ctrl504.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "mp3" }));
                Assert.Equal(504, res504.StatusCode);
                Assert.False(http504.Response.Headers.ContainsKey("X-Synthesis-Time"));
                Assert.False(http504.Response.Headers.ContainsKey("X-Audio-Duration"));
            }

            // 4. 500: ffmpeg non-zero exit
            {
                var http500 = new DefaultHttpContext();
                var ctrl500 = new OpenAIAudioController(
                    sdk, NullLogger<OpenAIAudioController>.Instance, limiter, CreateFailingFakeFfmpeg)
                {
                    ControllerContext = new ControllerContext { HttpContext = http500 }
                };
                var res500 = Assert.IsType<ObjectResult>(
                    await ctrl500.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "mp3" }));
                Assert.Equal(500, res500.StatusCode);
                Assert.False(http500.Response.Headers.ContainsKey("X-Synthesis-Time"));
                Assert.False(http500.Response.Headers.ContainsKey("X-Audio-Duration"));
            }

            // 5. Success under comma-decimal culture formats headers with CultureInfo.InvariantCulture.
            var previousCulture = CultureInfo.CurrentCulture;
            try
            {
                CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
                var httpOk = new DefaultHttpContext();
                var ctrlOk = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance, limiter)
                {
                    ControllerContext = new ControllerContext { HttpContext = httpOk }
                };

                var okResult = await ctrlOk.Speech(new OpenAISpeechRequest { Input = "hello", ResponseFormat = "wav" });
                Assert.IsType<FileContentResult>(okResult);

                string synthTime = httpOk.Response.Headers["X-Synthesis-Time"].ToString();
                string audioDur = httpOk.Response.Headers["X-Audio-Duration"].ToString();
                Assert.DoesNotContain(",", synthTime);
                Assert.DoesNotContain(",", audioDur);
                Assert.Contains(".", synthTime);
                Assert.Contains(".", audioDur);
                Assert.True(double.TryParse(synthTime, NumberStyles.Float, CultureInfo.InvariantCulture, out _));
                Assert.Equal("0.010", audioDur);
            }
            finally
            {
                CultureInfo.CurrentCulture = previousCulture;
            }
        }

        [Fact]
        public void TTSConfig_CloneAndCreatePoolConfig_PreserveMaxFfmpegQueueDepth()
        {
            var cfg = new TTSConfig();
            Assert.Equal(16, cfg.MaxFfmpegQueueDepth);

            cfg.MaxFfmpegQueueDepth = 7;
            var cloned = cfg.Clone();
            Assert.Equal(7, cloned.MaxFfmpegQueueDepth);

            var poolConfig = TtsModelPoolRouter.CreatePoolConfig(cfg, "default", useEngineV2: true);
            Assert.Equal(7, poolConfig.MaxFfmpegQueueDepth);
        }

        private static async Task<(int StatusCode, string RetryAfter, string Body)> InvokeThroughMiddlewareAsync(
            Func<HttpContext, Task> action)
        {
            var (status, retryAfter, _, _, body) = await InvokeThroughMiddlewareDetailedAsync(action);
            return (status, retryAfter, body);
        }

        private static async Task<(int StatusCode, string RetryAfter, string? ContentType, IHeaderDictionary Headers, string Body)>
            InvokeThroughMiddlewareDetailedAsync(Func<HttpContext, Task> action)
        {
            var middleware = new TtsExceptionMiddleware(
                async ctx => await action(ctx),
                NullLogger<TtsExceptionMiddleware>.Instance,
                new FakeHostEnvironment());

            var http = new DefaultHttpContext();
            var body = new MemoryStream();
            http.Response.Body = body;

            await middleware.InvokeAsync(http);

            body.Position = 0;
            return (
                http.Response.StatusCode,
                http.Response.Headers.RetryAfter.ToString(),
                http.Response.ContentType,
                http.Response.Headers,
                Encoding.UTF8.GetString(body.ToArray()));
        }
    }
}

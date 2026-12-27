using System.Diagnostics;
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

        private static async Task<(int StatusCode, string RetryAfter, string Body)> InvokeThroughMiddlewareAsync(
            Func<HttpContext, Task> action)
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
            return (http.Response.StatusCode, http.Response.Headers.RetryAfter.ToString(), Encoding.UTF8.GetString(body.ToArray()));
        }
    }
}

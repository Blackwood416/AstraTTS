using System.Diagnostics;
using System.IO.Pipelines;
using System.Reflection;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    [Collection(nameof(WebSharedStateCollection))]
    public class ConverterRunLifecycleTests
    {
        private sealed class FakeResponseBodyFeature : IHttpResponseBodyFeature
        {
            private readonly StreamResponseBodyFeature _inner;

            public FakeResponseBodyFeature(Stream stream)
            {
                _inner = new StreamResponseBodyFeature(stream);
            }

            public Stream Stream => _inner.Stream;
            public PipeWriter Writer => _inner.Writer;
            public bool DisableBufferingCalled { get; private set; }

            public void DisableBuffering()
            {
                DisableBufferingCalled = true;
                _inner.DisableBuffering();
            }

            public Task StartAsync(CancellationToken cancellationToken = default) => _inner.StartAsync(cancellationToken);
            public Task SendFileAsync(string path, long offset, long? count, CancellationToken cancellationToken = default) => _inner.SendFileAsync(path, offset, count, cancellationToken);
            public Task CompleteAsync() => _inner.CompleteAsync();
        }

        private sealed class ConcurrentWriteDetectingStream : Stream
        {
            private readonly MemoryStream _inner = new();
            private int _activeWriters;
            private int _overlapDetected;

            public bool OverlapDetected => Volatile.Read(ref _overlapDetected) > 0;

            public string GetWrittenText() => Encoding.UTF8.GetString(_inner.ToArray());

            public override bool CanRead => false;
            public override bool CanSeek => false;
            public override bool CanWrite => true;
            public override long Length => _inner.Length;
            public override long Position
            {
                get => _inner.Position;
                set => throw new NotSupportedException();
            }

            public override void Flush() => _inner.Flush();

            public override async Task FlushAsync(CancellationToken cancellationToken)
            {
                if (Interlocked.Increment(ref _activeWriters) > 1)
                    Interlocked.Increment(ref _overlapDetected);
                try
                {
                    await Task.Yield();
                    await _inner.FlushAsync(cancellationToken);
                }
                finally
                {
                    Interlocked.Decrement(ref _activeWriters);
                }
            }

            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();

            public override void Write(byte[] buffer, int offset, int count)
            {
                if (Interlocked.Increment(ref _activeWriters) > 1)
                    Interlocked.Increment(ref _overlapDetected);
                try
                {
                    _inner.Write(buffer, offset, count);
                }
                finally
                {
                    Interlocked.Decrement(ref _activeWriters);
                }
            }

            public override async ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
            {
                if (Interlocked.Increment(ref _activeWriters) > 1)
                    Interlocked.Increment(ref _overlapDetected);
                try
                {
                    await Task.Yield();
                    await _inner.WriteAsync(buffer, cancellationToken);
                }
                finally
                {
                    Interlocked.Decrement(ref _activeWriters);
                }
            }

            public override Task WriteAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
                => WriteAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();
        }

        private static void CreateMinimalV1ModelFiles(string resourcesDir, string avatarId)
        {
            var modelDir = Path.Combine(resourcesDir, "models_v1", avatarId);
            Directory.CreateDirectory(modelDir);
            foreach (var name in new[] { "t2s_encoder.onnx", "t2s_first_stage_decoder.onnx", "t2s_stage_decoder.onnx", "vits.onnx" })
                File.WriteAllText(Path.Combine(modelDir, name), "stub");
        }

        private sealed class ConverterTestEnv : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string ConverterDir { get; }
            public string CkptFile { get; }
            public string PthFile { get; }
            public string FakePython { get; }
            public string PidFile { get; }

            public ConverterTestEnv(Func<string, SubprocessStubOptions> buildStubOptions)
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-conv-test-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                ConverterDir = Path.Combine(Root, "tools", "converter");
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v1"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "avatars"));
                Directory.CreateDirectory(ConverterDir);

                File.WriteAllText(Path.Combine(ConverterDir, "v1_converter.py"), "# stub\n");
                CkptFile = Path.Combine(Root, "model.ckpt");
                PthFile = Path.Combine(Root, "model.pth");
                File.WriteAllText(CkptFile, "ckpt");
                File.WriteAllText(PthFile, "pth");
                PidFile = Path.Combine(Root, "child.pid");

                FakePython = SubprocessTestHarness.DeployStubExecutable(ConverterDir, buildStubOptions(PidFile));
            }

            public ConverterTestEnv(string scriptBodyUnix, string scriptBodyWindows)
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-conv-test-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                ConverterDir = Path.Combine(Root, "tools", "converter");
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v1"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "avatars"));
                Directory.CreateDirectory(ConverterDir);

                File.WriteAllText(Path.Combine(ConverterDir, "v1_converter.py"), "# stub\n");
                CkptFile = Path.Combine(Root, "model.ckpt");
                PthFile = Path.Combine(Root, "model.pth");
                File.WriteAllText(CkptFile, "ckpt");
                File.WriteAllText(PthFile, "pth");
                PidFile = Path.Combine(Root, "child.pid");

                if (OperatingSystem.IsWindows())
                {
                    FakePython = Path.Combine(ConverterDir, "fake_python.cmd");
                    File.WriteAllText(FakePython, scriptBodyWindows.Replace("{PID_FILE}", PidFile));
                }
                else
                {
                    FakePython = Path.Combine(ConverterDir, "fake_python.sh");
                    File.WriteAllText(FakePython, scriptBodyUnix.Replace("{PID_FILE}", PidFile));
                    File.SetUnixFileMode(
                        FakePython,
                        UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
                }
            }

            public (TtsController Controller, AstraTtsSdk Sdk, DefaultHttpContext Http, Stream Body, FakeResponseBodyFeature BodyFeature)
                CreateController(
                    Stream? customBody = null,
                    CancellationToken requestAborted = default,
                    ModelCatalogCache? catalogCache = null)
            {
                var config = new TTSConfig
                {
                    ResourcesDir = ResourcesDir,
                    ConverterPython = FakePython
                };
                var sdk = new AstraTtsSdk(config);
                var http = new DefaultHttpContext
                {
                    RequestAborted = requestAborted
                };
                var body = customBody ?? new MemoryStream();
                http.Response.Body = body;
                var bodyFeature = new FakeResponseBodyFeature(body);
                http.Features.Set<IHttpResponseBodyFeature>(bodyFeature);

                var controller = new TtsController(sdk, new StreamSessionManager(), catalogCache: catalogCache)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };
                return (controller, sdk, http, body, bodyFeature);
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root))
                        Directory.Delete(Root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        [Fact]
        public void ConverterRun_RequiresHttpPost_AndNotHttpGet()
        {
            var method = typeof(TtsController).GetMethod(nameof(TtsController.ConverterRun));
            Assert.NotNull(method);

            var postAttr = method!.GetCustomAttribute<HttpPostAttribute>();
            var getAttr = method.GetCustomAttribute<HttpGetAttribute>();

            Assert.NotNull(postAttr);
            Assert.Equal("converter/run", postAttr!.Template);
            Assert.Null(getAttr);
        }

        [Fact]
        public async Task ConverterRun_SetsSseHeaders_AndDisablesBuffering()
        {
            using var env = new ConverterTestEnv(
                "#!/bin/sh\necho ok\n",
                "@echo off\r\necho ok\r\n");

            var (controller, sdk, http, _, bodyFeature) = env.CreateController();
            using var _ = sdk;

            await controller.ConverterRun(env.CkptFile, env.PthFile, "test_avatar", format: "v1");

            Assert.Equal("text/event-stream", http.Response.ContentType);
            Assert.Equal("no-cache, no-transform", http.Response.Headers["Cache-Control"].ToString());
            Assert.Equal("no", http.Response.Headers["X-Accel-Buffering"].ToString());
            Assert.True(bodyFeature.DisableBufferingCalled);
        }

        [Fact]
        public async Task ConverterRun_WhenAlreadyRunning_Returns409Conflict()
        {
            using var env = new ConverterTestEnv(pidFile => new SubprocessStubOptions
            {
                PidFile = pidFile,
                SleepMs = 30_000
            });

            using var firstCts = new CancellationTokenSource();
            var (firstController, firstSdk, _, _, _) = env.CreateController(requestAborted: firstCts.Token);
            var (secondController, secondSdk, secondHttp, secondBody, _) = env.CreateController();
            using var _1 = firstSdk;
            using var _2 = secondSdk;

            int pid = 0;
            var firstTask = firstController.ConverterRun(env.CkptFile, env.PthFile, "test_avatar", format: "v1");

            try
            {
                pid = await SubprocessTestHarness.WaitForPidFileAsync(env.PidFile, TimeSpan.FromSeconds(10));

                await secondController.ConverterRun(env.CkptFile, env.PthFile, "test_avatar", format: "v1");

                Assert.Equal(StatusCodes.Status409Conflict, secondHttp.Response.StatusCode);
                secondBody.Position = 0;
                var conflictPayload = Encoding.UTF8.GetString(((MemoryStream)secondBody).ToArray());
                Assert.Contains("already in progress", conflictPayload, StringComparison.OrdinalIgnoreCase);

                firstCts.Cancel();
                await firstTask.WaitAsync(TimeSpan.FromSeconds(5));
                Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));
            }
            finally
            {
                if (!firstCts.IsCancellationRequested)
                    firstCts.Cancel();
                try
                {
                    await firstTask.WaitAsync(TimeSpan.FromSeconds(5));
                }
                catch
                {
                    // Ensure ConverterRunLock is released even if the test fails mid-way.
                }
                SubprocessTestHarness.TryKillProcessTree(pid);
            }

            // Verify lock was released so a subsequent conversion can run.
            using var thirdEnv = new ConverterTestEnv(_ => new SubprocessStubOptions
            {
                StdoutText = "done\n"
            });
            var (thirdController, thirdSdk, thirdHttp, _, _) = thirdEnv.CreateController();
            using var _3 = thirdSdk;
            await thirdController.ConverterRun(thirdEnv.CkptFile, thirdEnv.PthFile, "test_avatar", format: "v1");
            Assert.Equal("text/event-stream", thirdHttp.Response.ContentType);
        }

        [Fact]
        public async Task ConverterRun_ConcurrentStdoutAndStderr_SerializesSseWrites()
        {
            using var env = new ConverterTestEnv(_ => new SubprocessStubOptions
            {
                StdoutLines = 40,
                StderrLines = 40
            });

            using var cts = new CancellationTokenSource();
            var detectingStream = new ConcurrentWriteDetectingStream();
            var (controller, sdk, _, _, _) = env.CreateController(customBody: detectingStream, requestAborted: cts.Token);
            using var _ = sdk;

            var runTask = controller.ConverterRun(env.CkptFile, env.PthFile, "test_avatar", format: "v1");
            try
            {
                await runTask.WaitAsync(TimeSpan.FromSeconds(10));
            }
            finally
            {
                if (!runTask.IsCompleted)
                {
                    cts.Cancel();
                    try { await runTask.WaitAsync(TimeSpan.FromSeconds(5)); } catch { }
                }
            }

            Assert.False(detectingStream.OverlapDetected);

            var raw = detectingStream.GetWrittenText();
            var frames = raw.Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
            int logCount = 0;
            int warnCount = 0;
            foreach (var frame in frames)
            {
                Assert.StartsWith("data: ", frame, StringComparison.Ordinal);
                using var doc = JsonDocument.Parse(frame["data: ".Length..]);
                var type = doc.RootElement.GetProperty("type").GetString();
                if (type == "log") logCount++;
                else if (type == "warn") warnCount++;
            }

            Assert.Equal(40, logCount);
            Assert.Equal(40, warnCount);
        }

        [Fact]
        public async Task ConverterRun_WhenRequestAborted_KillsSubprocessAndStopsWritingSse()
        {
            using var env = new ConverterTestEnv(pidFile => new SubprocessStubOptions
            {
                PidFile = pidFile,
                SleepMs = 30_000
            });

            using var cts = new CancellationTokenSource();
            var (controller, sdk, _, _, _) = env.CreateController(requestAborted: cts.Token);
            using var _ = sdk;

            int pid = 0;
            var runTask = controller.ConverterRun(env.CkptFile, env.PthFile, "test_avatar", format: "v1");
            try
            {
                pid = await SubprocessTestHarness.WaitForPidFileAsync(env.PidFile, TimeSpan.FromSeconds(10));

                cts.Cancel();
                await runTask.WaitAsync(TimeSpan.FromSeconds(5));

                Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));
            }
            finally
            {
                if (!cts.IsCancellationRequested)
                    cts.Cancel();
                try
                {
                    await runTask.WaitAsync(TimeSpan.FromSeconds(5));
                }
                catch
                {
                    // Ensure ConverterRunLock is released even if the test fails mid-way.
                }
                SubprocessTestHarness.TryKillProcessTree(pid);
            }
        }

        [Fact]
        public async Task ConverterRun_WhenTimedOut_KillsSubprocessAndEmitsErrorAndDone()
        {
            using var env = new ConverterTestEnv(pidFile => new SubprocessStubOptions
            {
                PidFile = pidFile,
                SleepMs = 30_000
            });

            using var cts = new CancellationTokenSource();
            var (controller, sdk, _, body, _) = env.CreateController(requestAborted: cts.Token);
            controller.ConverterTimeout = TimeSpan.FromMilliseconds(750);
            using var _ = sdk;

            int pid = 0;
            var runTask = controller.ConverterRun(env.CkptFile, env.PthFile, "test_avatar", format: "v1");
            try
            {
                await runTask.WaitAsync(TimeSpan.FromSeconds(5));

                pid = await SubprocessTestHarness.WaitForPidFileAsync(env.PidFile, TimeSpan.FromSeconds(2));
                Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));

                var sseText = Encoding.UTF8.GetString(((MemoryStream)body).ToArray());
                Assert.Contains("\"type\":\"error\"", sseText, StringComparison.Ordinal);
                Assert.Contains("timed out", sseText, StringComparison.OrdinalIgnoreCase);
                Assert.Contains("\"type\":\"done\"", sseText, StringComparison.Ordinal);
            }
            finally
            {
                if (!cts.IsCancellationRequested)
                    cts.Cancel();
                try
                {
                    await runTask.WaitAsync(TimeSpan.FromSeconds(5));
                }
                catch
                {
                    // Ensure ConverterRunLock is released even if the test fails mid-way.
                }
                SubprocessTestHarness.TryKillProcessTree(pid);
            }
        }

        [Fact]
        public async Task ConverterRun_EmitsKeepaliveDuringSilentPhase_WithoutOverlappingOutputWrites()
        {
            using var env = new ConverterTestEnv(_ => new SubprocessStubOptions
            {
                PreSleepMs = 250,
                StdoutLines = 20,
                StderrLines = 20,
                SleepMs = 200
            });

            using var cts = new CancellationTokenSource();
            var detectingStream = new ConcurrentWriteDetectingStream();
            CreateMinimalV1ModelFiles(env.ResourcesDir, "test_avatar");
            var (controller, sdk, _, _, _) = env.CreateController(customBody: detectingStream, requestAborted: cts.Token);
            controller.ConverterKeepaliveInterval = TimeSpan.FromMilliseconds(50);
            using var _ = sdk;

            var runTask = controller.ConverterRun(env.CkptFile, env.PthFile, "test_avatar", format: "v1");
            try
            {
                await runTask.WaitAsync(TimeSpan.FromSeconds(10));
            }
            finally
            {
                if (!runTask.IsCompleted)
                {
                    cts.Cancel();
                    try { await runTask.WaitAsync(TimeSpan.FromSeconds(5)); } catch { }
                }
            }

            Assert.False(detectingStream.OverlapDetected);

            var raw = detectingStream.GetWrittenText();
            var frames = raw.Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
            int keepaliveCount = 0;
            int logCount = 0;
            int warnCount = 0;
            string? lastEventType = null;
            string? lastEventStatus = null;

            foreach (var frame in frames)
            {
                if (frame == ": keepalive")
                {
                    keepaliveCount++;
                    continue;
                }

                Assert.StartsWith("data: ", frame, StringComparison.Ordinal);
                using var doc = JsonDocument.Parse(frame["data: ".Length..]);
                var type = doc.RootElement.GetProperty("type").GetString();
                lastEventType = type;
                lastEventStatus = doc.RootElement.TryGetProperty("status", out var st) ? st.GetString() : null;
                if (type == "log") logCount++;
                else if (type == "warn") warnCount++;
            }

            Assert.True(keepaliveCount >= 1, $"Expected at least 1 keepalive frame, got {keepaliveCount}.");
            Assert.Equal(20, logCount);
            Assert.Equal(20, warnCount);
            Assert.Equal("done", lastEventType);
            Assert.Equal("success", lastEventStatus);
            Assert.StartsWith("data: ", frames[^1], StringComparison.Ordinal);
        }

        [Fact]
        public async Task ConverterRun_KeepaliveStopsCleanly_OnTimeoutAndAbort()
        {
            // 1. Timeout case: keepalive frames emitted during wait, then stopped cleanly before timeout error/done.
            using (var timeoutEnv = new ConverterTestEnv(pidFile => new SubprocessStubOptions
            {
                PidFile = pidFile,
                SleepMs = 30_000
            }))
            {
                using var cts = new CancellationTokenSource();
                var detectingStream = new ConcurrentWriteDetectingStream();
                var (controller, sdk, _, _, _) = timeoutEnv.CreateController(customBody: detectingStream, requestAborted: cts.Token);
                controller.ConverterKeepaliveInterval = TimeSpan.FromMilliseconds(40);
                controller.ConverterTimeout = TimeSpan.FromMilliseconds(600);
                using var _ = sdk;

                int pid = 0;
                var runTask = controller.ConverterRun(timeoutEnv.CkptFile, timeoutEnv.PthFile, "test_avatar", format: "v1");
                try
                {
                    await runTask.WaitAsync(TimeSpan.FromSeconds(5));

                    pid = await SubprocessTestHarness.WaitForPidFileAsync(timeoutEnv.PidFile, TimeSpan.FromSeconds(2));
                    Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));

                    Assert.False(detectingStream.OverlapDetected);
                    var frames = detectingStream.GetWrittenText().Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
                    Assert.Contains(": keepalive", frames);
                    Assert.StartsWith("data: ", frames[^1], StringComparison.Ordinal);
                    Assert.Contains("\"type\":\"done\"", frames[^1], StringComparison.Ordinal);
                }
                finally
                {
                    if (!cts.IsCancellationRequested)
                        cts.Cancel();
                    try
                    {
                        await runTask.WaitAsync(TimeSpan.FromSeconds(5));
                    }
                    catch
                    {
                        // Ensure ConverterRunLock is released even if the test fails mid-way.
                    }
                    SubprocessTestHarness.TryKillProcessTree(pid);
                }
            }

            // 2. Abort case: keepalive frames emitted during wait, then stopped cleanly without lingering writes.
            using (var abortEnv = new ConverterTestEnv(pidFile => new SubprocessStubOptions
            {
                PidFile = pidFile,
                SleepMs = 30_000
            }))
            {
                using var cts = new CancellationTokenSource();
                var detectingStream = new ConcurrentWriteDetectingStream();
                var (controller, sdk, _, _, _) = abortEnv.CreateController(customBody: detectingStream, requestAborted: cts.Token);
                controller.ConverterKeepaliveInterval = TimeSpan.FromMilliseconds(40);
                using var _ = sdk;

                int pid = 0;
                var runTask = controller.ConverterRun(abortEnv.CkptFile, abortEnv.PthFile, "test_avatar", format: "v1");
                try
                {
                    pid = await SubprocessTestHarness.WaitForPidFileAsync(abortEnv.PidFile, TimeSpan.FromSeconds(10));
                    await Task.Delay(150);

                    cts.Cancel();
                    await runTask.WaitAsync(TimeSpan.FromSeconds(5));
                    Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));

                    Assert.False(detectingStream.OverlapDetected);
                    var lengthAtExit = detectingStream.Length;
                    await Task.Delay(120);
                    Assert.Equal(lengthAtExit, detectingStream.Length);
                    Assert.Contains(": keepalive", detectingStream.GetWrittenText(), StringComparison.Ordinal);
                }
                finally
                {
                    if (!cts.IsCancellationRequested)
                        cts.Cancel();
                    try
                    {
                        await runTask.WaitAsync(TimeSpan.FromSeconds(5));
                    }
                    catch
                    {
                        // Ensure ConverterRunLock is released even if the test fails mid-way.
                    }
                    SubprocessTestHarness.TryKillProcessTree(pid);
                }
            }
        }

        [Theory]
        [InlineData("v2", "default")]
        [InlineData("v2", "Default")]
        [InlineData("v2", "DEFAULT")]
        [InlineData("v5", "default")]
        [InlineData("v5", "Default")]
        [InlineData("v5", "DEFAULT")]
        public async Task ConverterRun_RejectsDefaultAvatarIdForV2AndV5_WithoutLaunchingPython(string format, string avatarId)
        {
            using var env = new ConverterTestEnv(
                "#!/bin/sh\necho launched > \"{PID_FILE}\"\n",
                "@echo off\r\necho launched > \"{PID_FILE}\"\r\n");

            Directory.CreateDirectory(Path.Combine(env.ResourcesDir, "models_v2", "default"));
            File.WriteAllText(Path.Combine(env.ConverterDir, "v2_converter.py"), "# stub\n");
            var vocoderFile = Path.Combine(env.Root, "vocoder.pth");
            File.WriteAllText(vocoderFile, "vocoder");

            var (controller, sdk, _, body, _) = env.CreateController();
            using var _ = sdk;

            await controller.ConverterRun(
                env.CkptFile,
                env.PthFile,
                avatarId,
                format: format,
                vocoder: format == "v5" ? vocoderFile : null);

            Assert.False(File.Exists(env.PidFile), "Python subprocess must not be launched when targeting the shared template directory.");
            var sseText = Encoding.UTF8.GetString(((MemoryStream)body).ToArray());
            Assert.Contains("\"type\":\"error\"", sseText, StringComparison.Ordinal);
            Assert.Contains("default", sseText, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("\"type\":\"done\"", sseText, StringComparison.Ordinal);
            Assert.Contains("\"status\":\"error\"", sseText, StringComparison.Ordinal);
        }

        [SkippableTheory]
        [InlineData("v2")]
        [InlineData("v5")]
        public async Task ConverterRun_RejectsSymlinkPointingToTemplatesDir_ForV2AndV5(string format)
        {
            using var env = new ConverterTestEnv(
                "#!/bin/sh\necho launched > \"{PID_FILE}\"\n",
                "@echo off\r\necho launched > \"{PID_FILE}\"\r\n");

            var templatesDir = Path.Combine(env.ResourcesDir, "models_v2", "default");
            Directory.CreateDirectory(templatesDir);
            File.WriteAllText(Path.Combine(env.ConverterDir, "v2_converter.py"), "# stub\n");
            var vocoderFile = Path.Combine(env.Root, "vocoder.pth");
            File.WriteAllText(vocoderFile, "vocoder");

            var symlinkOut = Path.Combine(env.ResourcesDir, "models_v2", "alias_default");
            try
            {
                Directory.CreateSymbolicLink(symlinkOut, templatesDir);
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
            {
                Skip.If(true, $"无符号链接权限的环境跳过: {ex.Message}");
            }

            var (controller, sdk, _, body, _) = env.CreateController();
            using var _ = sdk;

            await controller.ConverterRun(
                env.CkptFile,
                env.PthFile,
                "alias_default",
                format: format,
                vocoder: format == "v5" ? vocoderFile : null);

            Assert.False(File.Exists(env.PidFile), "Python subprocess must not be launched when outDir symlinks to templatesDir.");
            var sseText = Encoding.UTF8.GetString(((MemoryStream)body).ToArray());
            Assert.Contains("\"type\":\"error\"", sseText, StringComparison.Ordinal);
            Assert.Contains("\"type\":\"done\"", sseText, StringComparison.Ordinal);
            Assert.Contains("\"status\":\"error\"", sseText, StringComparison.Ordinal);
        }

        [Fact]
        public async Task ConverterRun_StillAllowsDefaultAvatarIdForV1_AndNonDefaultForV2()
        {
            using var env = new ConverterTestEnv(
                "#!/bin/sh\necho launched > \"{PID_FILE}\"\necho ok\n",
                "@echo off\r\necho launched > \"{PID_FILE}\"\r\necho ok\r\n");

            Directory.CreateDirectory(Path.Combine(env.ResourcesDir, "models_v2", "default"));
            File.WriteAllText(Path.Combine(env.ConverterDir, "v2_converter.py"), "# stub\n");
            CreateMinimalV1ModelFiles(env.ResourcesDir, "default");

            var (v1Controller, v1Sdk, _, v1Body, _) = env.CreateController();
            using var _1 = v1Sdk;
            await v1Controller.ConverterRun(env.CkptFile, env.PthFile, "default", format: "v1");

            Assert.True(File.Exists(env.PidFile), "V1 conversion with avatarId='default' must still launch Python.");
            var v1Sse = Encoding.UTF8.GetString(((MemoryStream)v1Body).ToArray());
            Assert.DoesNotContain("\"status\":\"error\"", v1Sse, StringComparison.Ordinal);

            File.Delete(env.PidFile);

            var (v2Controller, v2Sdk, _, v2Body, _) = env.CreateController();
            using var _2 = v2Sdk;
            await v2Controller.ConverterRun(env.CkptFile, env.PthFile, "custom_voice", format: "v2", allowTemplateSvEmb: true);

            Assert.True(File.Exists(env.PidFile), "V2 conversion with non-default avatarId must still launch Python.");
            var v2Sse = Encoding.UTF8.GetString(((MemoryStream)v2Body).ToArray());
            Assert.Contains("\"type\":\"log\"", v2Sse, StringComparison.Ordinal);
            Assert.Contains("\"data\":\"ok\"", v2Sse, StringComparison.Ordinal);
            Assert.DoesNotContain("共享基础模型模板目录", v2Sse, StringComparison.Ordinal);
        }

        [Fact]
        public async Task ConverterRun_NonZeroExitTimeoutAndCancellation_InvalidateTargetModelCatalogCache()
        {
            static ModelCatalogCache SeedCache(string targetKey, string targetId, string otherKey, string otherId)
            {
                var cache = new ModelCatalogCache();
                var now = DateTimeOffset.UtcNow;
                cache.Entries[targetKey] = new ModelCatalogCache.CacheEntry(
                    new ModelCatalogEntry(targetId, "v1", "models_v1", true, true, null, Array.Empty<string>(), Array.Empty<string>(), new Dictionary<string, ModelFileSummary>(), now),
                    now.AddMinutes(5));
                cache.Entries[otherKey] = new ModelCatalogCache.CacheEntry(
                    new ModelCatalogEntry(otherId, "v1", "models_v1", true, true, null, Array.Empty<string>(), Array.Empty<string>(), new Dictionary<string, ModelFileSummary>(), now),
                    now.AddMinutes(5));
                return cache;
            }

            // 1. Non-zero exit code invalidates target model cache entry and forces re-verification on next GetModelAsync.
            using (var failEnv = new ConverterTestEnv(
                "#!/bin/sh\necho boom >&2\nexit 1\n",
                "@echo off\r\necho boom 1>&2\r\nexit /b 1\r\n"))
            {
                var modelDir = Path.Combine(failEnv.ResourcesDir, "models_v1", "reconv_fail");
                Directory.CreateDirectory(modelDir);
                var cache = SeedCache(Path.GetFullPath(modelDir), "reconv_fail", "other-key", "other_model");
                var (controller, sdk, _, _, _) = failEnv.CreateController(catalogCache: cache);
                using var _ = sdk;

                await controller.ConverterRun(failEnv.CkptFile, failEnv.PthFile, "reconv_fail", format: "v1");

                Assert.False(cache.Entries.ContainsKey(Path.GetFullPath(modelDir)));
                Assert.True(cache.Entries.ContainsKey("other-key"));

                var catalogService = new ModelCatalogService(sdk.Config, cache: cache);
                var rechecked = await catalogService.GetModelAsync("reconv_fail", refresh: false, CancellationToken.None);
                Assert.NotNull(rechecked);
                Assert.False(rechecked!.Valid);
            }

            // 2. Timeout invalidates target model cache entry.
            using (var timeoutEnv = new ConverterTestEnv(
                "#!/bin/sh\necho $$ > \"{PID_FILE}\"\nsleep 30\n",
                "@echo off\r\npowershell -NoProfile -Command \"$PID | Out-File -Encoding ascii '{PID_FILE}'; Start-Sleep -Seconds 30\"\r\n"))
            {
                var modelDir = Path.Combine(timeoutEnv.ResourcesDir, "models_v1", "reconv_timeout");
                Directory.CreateDirectory(modelDir);
                var cache = SeedCache(Path.GetFullPath(modelDir), "reconv_timeout", "other-key", "other_model");
                var (controller, sdk, _, _, _) = timeoutEnv.CreateController(catalogCache: cache);
                controller.ConverterTimeout = TimeSpan.FromMilliseconds(250);
                using var _ = sdk;

                await controller.ConverterRun(timeoutEnv.CkptFile, timeoutEnv.PthFile, "reconv_timeout", format: "v1")
                    .WaitAsync(TimeSpan.FromSeconds(5));

                if (File.Exists(timeoutEnv.PidFile) && int.TryParse((await File.ReadAllTextAsync(timeoutEnv.PidFile)).Trim(), out int pid))
                {
                    Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));
                }

                Assert.False(cache.Entries.ContainsKey(Path.GetFullPath(modelDir)));
                Assert.True(cache.Entries.ContainsKey("other-key"));
            }

            // 3. Client cancellation invalidates target model cache entry.
            using (var cancelEnv = new ConverterTestEnv(
                "#!/bin/sh\necho $$ > \"{PID_FILE}\"\nsleep 30\n",
                "@echo off\r\npowershell -NoProfile -Command \"$PID | Out-File -Encoding ascii '{PID_FILE}'; Start-Sleep -Seconds 30\"\r\n"))
            {
                var modelDir = Path.Combine(cancelEnv.ResourcesDir, "models_v1", "reconv_cancel");
                Directory.CreateDirectory(modelDir);
                var cache = SeedCache(Path.GetFullPath(modelDir), "reconv_cancel", "other-key", "other_model");
                using var cts = new CancellationTokenSource();
                var (controller, sdk, _, _, _) = cancelEnv.CreateController(requestAborted: cts.Token, catalogCache: cache);
                using var _ = sdk;

                var runTask = controller.ConverterRun(cancelEnv.CkptFile, cancelEnv.PthFile, "reconv_cancel", format: "v1");
                int pid = await SubprocessTestHarness.WaitForPidFileAsync(cancelEnv.PidFile, TimeSpan.FromSeconds(5));
                cts.Cancel();
                await runTask.WaitAsync(TimeSpan.FromSeconds(5));
                Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));

                Assert.False(cache.Entries.ContainsKey(Path.GetFullPath(modelDir)));
                Assert.True(cache.Entries.ContainsKey("other-key"));
            }
        }

        [Fact]
        public async Task ConverterRun_V1Conversion_EmitsVerificationSseEventWithV1FormatAndModelsV1Source()
        {
            using var env = new ConverterTestEnv(
                "#!/bin/sh\n" +
                "out_dir=\"\"\n" +
                "while [ $# -gt 0 ]; do\n" +
                "  if [ \"$1\" = \"--out\" ]; then shift; out_dir=\"$1\"; fi\n" +
                "  shift\n" +
                "done\n" +
                "mkdir -p \"$out_dir\"\n" +
                "for f in t2s_encoder.onnx t2s_first_stage_decoder.onnx t2s_stage_decoder.onnx vits.onnx; do\n" +
                "  : > \"$out_dir/$f\"\n" +
                "done\n",
                "@echo off\r\n" +
                "setlocal enabledelayedexpansion\r\n" +
                "set out_dir=\r\n" +
                ":loop\r\n" +
                "if \"%~1\"==\"\" goto done\r\n" +
                "if \"%~1\"==\"--out\" (set out_dir=%~2& shift)\r\n" +
                "shift\r\n" +
                "goto loop\r\n" +
                ":done\r\n" +
                "mkdir \"%out_dir%\" 2>nul\r\n" +
                "for %%f in (t2s_encoder.onnx t2s_first_stage_decoder.onnx t2s_stage_decoder.onnx vits.onnx) do type nul > \"%out_dir%\\%%f\"\r\n");

            // Even if a models_v2 directory with the same ID exists, V1 conversion must verify models_v1.
            Directory.CreateDirectory(Path.Combine(env.ResourcesDir, "models_v2", "v1_voice"));
            var cache = new ModelCatalogCache();
            var (controller, sdk, _, body, _) = env.CreateController(catalogCache: cache);
            using var _ = sdk;

            await controller.ConverterRun(env.CkptFile, env.PthFile, "v1_voice", format: "v1");

            var rawSse = Encoding.UTF8.GetString(((MemoryStream)body).ToArray()).Replace("\r\n", "\n");
            var verificationFrame = rawSse.Split("\n\n", StringSplitOptions.RemoveEmptyEntries)
                .FirstOrDefault(f => f.Contains("\"type\":\"verification\"", StringComparison.Ordinal));
            Assert.NotNull(verificationFrame);

            using var doc = JsonDocument.Parse(verificationFrame!["data: ".Length..]);
            var verification = doc.RootElement.GetProperty("verification");
            Assert.Equal("v1_voice", verification.GetProperty("id").GetString());
            Assert.Equal("v1", verification.GetProperty("format").GetString());
            Assert.Equal("models_v1", verification.GetProperty("source").GetString());
            Assert.True(verification.GetProperty("valid").GetBoolean());
            Assert.True(verification.GetProperty("validationAvailable").GetBoolean());
            Assert.Equal(0, verification.GetProperty("errorCount").GetInt32());
            Assert.Contains("\"type\":\"success\"", rawSse, StringComparison.Ordinal);
            Assert.Contains("\"status\":\"success\"", rawSse, StringComparison.Ordinal);
        }

        [Theory]
        [InlineData("v2")]
        [InlineData("v5")]
        public async Task ConverterRun_FallbackMode_AcceptsSharedBertAndEmitsWarning(string format)
        {
            var filesWithoutBert = format == "v2"
                ? "ssl.safetensors gpt_encoder.safetensors gpt_step.safetensors vq_encoder.safetensors sovits.safetensors sv_emb.npy"
                : "ssl.safetensors gpt_encoder.safetensors gpt_step.safetensors vq_encoder.safetensors v5_frontend.safetensors cfm_cond.safetensors cfm_step.safetensors v5_encp.safetensors vocoder.safetensors";

            using var env = new ConverterTestEnv(
                "#!/bin/sh\n" +
                "out_dir=\"\"\n" +
                "while [ $# -gt 0 ]; do\n" +
                "  if [ \"$1\" = \"--out\" ]; then shift; out_dir=\"$1\"; fi\n" +
                "  shift\n" +
                "done\n" +
                "mkdir -p \"$out_dir\"\n" +
                $"for f in {filesWithoutBert}; do\n" +
                "  : > \"$out_dir/$f\"\n" +
                "done\n",
                "@echo off\r\n" +
                "setlocal enabledelayedexpansion\r\n" +
                "set out_dir=\r\n" +
                ":loop\r\n" +
                "if \"%~1\"==\"\" goto done\r\n" +
                "if \"%~1\"==\"--out\" (set out_dir=%~2& shift)\r\n" +
                "shift\r\n" +
                "goto loop\r\n" +
                ":done\r\n" +
                "mkdir \"%out_dir%\" 2>nul\r\n" +
                $"for %%f in ({filesWithoutBert}) do type nul > \"%out_dir%\\%%f\"\r\n");

            Directory.CreateDirectory(Path.Combine(env.ResourcesDir, "models_v2", "default"));
            File.WriteAllText(Path.Combine(env.ConverterDir, "v2_converter.py"), "# stub\n");
            // Do NOT create verify_model_dir.py so ConverterRun enters verifier-unavailable fallback mode.
            var sharedBertDir = Path.Combine(env.ResourcesDir, "shared", "v1_extra", "bert");
            Directory.CreateDirectory(sharedBertDir);
            File.WriteAllText(Path.Combine(sharedBertDir, "bert.safetensors"), "shared-bert");
            var vocoderFile = Path.Combine(env.Root, "vocoder.pth");
            File.WriteAllText(vocoderFile, "vocoder");

            var (controller, sdk, _, body, _) = env.CreateController(catalogCache: new ModelCatalogCache());
            using var _ = sdk;

            await controller.ConverterRun(
                env.CkptFile,
                env.PthFile,
                $"shared_bert_{format}",
                format: format,
                vocoder: format == "v5" ? vocoderFile : null,
                allowTemplateSvEmb: format == "v2");

            var rawSse = Encoding.UTF8.GetString(((MemoryStream)body).ToArray()).Replace("\r\n", "\n");
            Assert.DoesNotContain("\"type\":\"error\"", rawSse, StringComparison.Ordinal);
            Assert.Contains("\"type\":\"success\"", rawSse, StringComparison.Ordinal);
            Assert.Contains("\"status\":\"success\"", rawSse, StringComparison.Ordinal);
            Assert.Contains("shared/v1_extra/bert/bert.safetensors", rawSse, StringComparison.Ordinal);

            var verificationFrame = rawSse.Split("\n\n", StringSplitOptions.RemoveEmptyEntries)
                .FirstOrDefault(f => f.Contains("\"type\":\"verification\"", StringComparison.Ordinal));
            Assert.NotNull(verificationFrame);
            Assert.DoesNotContain(env.Root, verificationFrame!, StringComparison.OrdinalIgnoreCase);
            using var doc = JsonDocument.Parse(verificationFrame!["data: ".Length..]);
            var verification = doc.RootElement.GetProperty("verification");
            Assert.Equal(1, verification.GetProperty("warningCount").GetInt32());
            Assert.Contains("shared BERT", verification.GetProperty("warnings")[0].GetString(), StringComparison.OrdinalIgnoreCase);
        }
    }
}

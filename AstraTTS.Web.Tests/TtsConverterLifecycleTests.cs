using System.Diagnostics;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    [Collection(nameof(WebSharedStateCollection))]
    public class TtsConverterLifecycleTests
    {
        private static readonly string[] V2RequiredSafetensors =
        {
            "ssl.safetensors",
            "bert.safetensors",
            "gpt_encoder.safetensors",
            "gpt_step.safetensors",
            "vq_encoder.safetensors",
            "sovits.safetensors"
        };

        private static readonly string[] V5RequiredSafetensors =
        {
            "ssl.safetensors",
            "bert.safetensors",
            "gpt_encoder.safetensors",
            "gpt_step.safetensors",
            "vq_encoder.safetensors",
            "v5_frontend.safetensors",
            "cfm_cond.safetensors",
            "cfm_step.safetensors",
            "v5_encp.safetensors",
            "vocoder.safetensors"
        };

        private sealed record SseEvent(string Type, string Data, string? Status);

        private sealed class ContentionDetectingStream : Stream
        {
            private readonly MemoryStream _inner = new();
            private int _activeWriters;
            public int ConcurrentWriteViolations => Volatile.Read(ref _concurrentWriteViolations);
            private int _concurrentWriteViolations;

            public string ReadAllUtf8() => Encoding.UTF8.GetString(_inner.ToArray());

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
            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();

            public override void Write(byte[] buffer, int offset, int count)
            {
                if (Interlocked.Increment(ref _activeWriters) > 1)
                {
                    Interlocked.Increment(ref _concurrentWriteViolations);
                    Interlocked.Decrement(ref _activeWriters);
                    throw new InvalidOperationException("Concurrent write detected on response stream.");
                }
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
                {
                    Interlocked.Increment(ref _concurrentWriteViolations);
                    Interlocked.Decrement(ref _activeWriters);
                    throw new InvalidOperationException("Concurrent WriteAsync detected on response stream.");
                }
                try
                {
                    await _inner.WriteAsync(buffer, cancellationToken);
                }
                finally
                {
                    Interlocked.Decrement(ref _activeWriters);
                }
            }

            public override async Task FlushAsync(CancellationToken cancellationToken)
            {
                if (Interlocked.Increment(ref _activeWriters) > 1)
                {
                    Interlocked.Increment(ref _concurrentWriteViolations);
                    Interlocked.Decrement(ref _activeWriters);
                    throw new InvalidOperationException("Concurrent FlushAsync detected on response stream.");
                }
                try
                {
                    await _inner.FlushAsync(cancellationToken);
                }
                finally
                {
                    Interlocked.Decrement(ref _activeWriters);
                }
            }
        }

        private sealed class ConverterTestFixture : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string ConverterDir { get; }
            public string CkptPath { get; }
            public string PthPath { get; }
            public string VocoderPath { get; }
            public string RefAudioPath { get; }
            public string SvEmbPath { get; }
            public string PythonExecutable { get; }
            public TTSConfig Config { get; }

            public ConverterTestFixture(string v2ScriptBody)
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-conv-lifecycle-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                ConverterDir = Path.Combine(Root, "tools", "converter");
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v2", "default"));
                Directory.CreateDirectory(ConverterDir);

                CkptPath = Path.Combine(Root, "gpt.ckpt");
                PthPath = Path.Combine(Root, "sovits.pth");
                VocoderPath = Path.Combine(Root, "vocoder.pth");
                RefAudioPath = Path.Combine(Root, "ref.wav");
                SvEmbPath = Path.Combine(Root, "sv_emb.npy");
                File.WriteAllText(CkptPath, "ckpt");
                File.WriteAllText(PthPath, "pth");
                File.WriteAllText(VocoderPath, "vocoder");
                File.WriteAllText(RefAudioPath, "wav");
                File.WriteAllText(SvEmbPath, "npy");

                File.WriteAllText(Path.Combine(ConverterDir, "v2_converter.py"), v2ScriptBody);

                PythonExecutable = ResolvePythonExecutable();
                Config = new TTSConfig
                {
                    ResourcesDir = ResourcesDir,
                    ConverterPython = PythonExecutable
                };
            }

            public void Dispose()
            {
                try { Directory.Delete(Root, recursive: true); } catch { /* ignore */ }
            }
        }

        private static string ResolvePythonExecutable()
        {
            var candidates = OperatingSystem.IsWindows()
                ? new[] { "python.exe", "python3.exe" }
                : new[] { "python3", "python" };

            var pathEnv = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
            foreach (var dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                foreach (var name in candidates)
                {
                    var full = Path.Combine(dir, name);
                    if (File.Exists(full))
                        return full;
                }
            }

            return OperatingSystem.IsWindows() ? "python" : "python3";
        }

        private static List<SseEvent> ParseSseEvents(string sseText)
        {
            var events = new List<SseEvent>();
            var normalized = sseText.Replace("\r\n", "\n");
            foreach (var block in normalized.Split("\n\n", StringSplitOptions.RemoveEmptyEntries))
            {
                var dataLine = block.Split('\n')
                    .FirstOrDefault(l => l.StartsWith("data:", StringComparison.Ordinal));
                if (dataLine == null) continue;
                var json = dataLine.Substring(5).TrimStart();
                using var doc = JsonDocument.Parse(json);
                var root = doc.RootElement;
                var type = root.GetProperty("type").GetString() ?? "";
                var data = root.GetProperty("data").GetString() ?? "";
                string? status = root.TryGetProperty("status", out var st) && st.ValueKind == JsonValueKind.String
                    ? st.GetString()
                    : null;
                events.Add(new SseEvent(type, data, status));
            }
            return events;
        }

        private static (TtsController Controller, ContentionDetectingStream Body) CreateController(
            AstraTtsSdk sdk,
            CancellationToken requestAborted = default,
            ModelCatalogCache? catalogCache = null)
        {
            var body = new ContentionDetectingStream();
            var httpContext = new DefaultHttpContext
            {
                RequestAborted = requestAborted
            };
            httpContext.Response.Body = body;

            var controller = new TtsController(
                sdk,
                new StreamSessionManager(),
                catalogCache: catalogCache ?? new ModelCatalogCache())
            {
                ControllerContext = new ControllerContext { HttpContext = httpContext }
            };
            return (controller, body);
        }

        [Fact]
        public async Task ConverterRun_HeavyInterleavedStdoutAndStderr_SerializesSseWritesWithoutContention()
        {
            var script = """
                import os, sys, threading

                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in ['ssl.safetensors','bert.safetensors','gpt_encoder.safetensors','gpt_step.safetensors','vq_encoder.safetensors','sovits.safetensors','sv_emb.npy']:
                    with open(os.path.join(out_dir, f), 'wb') as fh:
                        fh.write(b'ok')

                def emit(stream, prefix):
                    for i in range(150):
                        stream.write(f'{prefix}-{i}\n')
                        stream.flush()

                t1 = threading.Thread(target=emit, args=(sys.stdout, 'OUT'))
                t2 = threading.Thread(target=emit, args=(sys.stderr, 'ERR'))
                t1.start(); t2.start()
                t1.join(); t2.join()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            await controller.ConverterRun(
                ckpt: fixture.CkptPath,
                pth: fixture.PthPath,
                avatarId: "stress_avatar",
                format: "v2",
                allowTemplateSvEmb: true);

            Assert.Equal(0, body.ConcurrentWriteViolations);

            var events = ParseSseEvents(body.ReadAllUtf8());
            Assert.Equal(150, events.Count(e => e.Type == "log" && e.Data.StartsWith("OUT-")));
            Assert.Equal(150, events.Count(e => e.Type == "warn" && e.Data.StartsWith("ERR-")));
            Assert.Contains(events, e => e.Type == "success");
            Assert.Equal("done", events[^1].Type);
            Assert.Equal("success", events[^1].Status);
        }

        [Fact]
        public async Task ConverterRun_RequestAborted_KillsProcessTreeQuicklyAndReleasesDirectoryLock()
        {
            var childPidFile = Path.Combine(Path.GetTempPath(), "astratts-child-pid-" + Guid.NewGuid().ToString("N") + ".txt");
            var script = $$"""
                import os, subprocess, sys, time

                pid_file = {{JsonSerializer.Serialize(childPidFile)}}
                child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
                with open(pid_file, 'w') as fh:
                    fh.write(f'{os.getpid()},{child.pid}')
                print('READY', flush=True)
                time.sleep(60)
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            using var cts = new CancellationTokenSource();
            var (controller, _) = CreateController(sdk, cts.Token);

            try
            {
                var runTask = controller.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "cancel_avatar",
                    format: "v2",
                    allowTemplateSvEmb: true);

                // Wait until child process is spawned and PIDs are written (retry while the file is still open).
                var sw = Stopwatch.StartNew();
                string? pidsText = null;
                while (sw.Elapsed < TimeSpan.FromSeconds(10))
                {
                    if (File.Exists(childPidFile))
                    {
                        try
                        {
                            var text = File.ReadAllText(childPidFile).Trim();
                            if (text.Contains(',')) { pidsText = text; break; }
                        }
                        catch (IOException) { }
                    }
                    await Task.Delay(50);
                }
                Assert.True(pidsText != null, "Converter script did not write PID file in time.");

                var pids = pidsText!.Split(',');
                int parentPid = int.Parse(pids[0]);
                int childPid = int.Parse(pids[1]);

                var cancelWatch = Stopwatch.StartNew();
                cts.Cancel();

                // ConverterRun must finish cleanly (no unhandled OperationCanceledException/ObjectDisposedException)
                await runTask.WaitAsync(TimeSpan.FromSeconds(5));
                Assert.True(cancelWatch.Elapsed < TimeSpan.FromSeconds(5), $"Cancellation took too long: {cancelWatch.Elapsed}");

                // Verify both parent and child processes exited within 5 seconds
                bool IsAlive(int pid)
                {
                    try
                    {
                        using var p = Process.GetProcessById(pid);
                        return !p.HasExited;
                    }
                    catch (ArgumentException)
                    {
                        return false;
                    }
                }

                while ((IsAlive(parentPid) || IsAlive(childPid)) && cancelWatch.Elapsed < TimeSpan.FromSeconds(5))
                {
                    await Task.Delay(50);
                }

                Assert.False(IsAlive(parentPid), "Parent Python process was not terminated.");
                Assert.False(IsAlive(childPid), "Child Python process in process tree was not terminated.");

                // Verify the directory lock was released immediately by running a quick follow-up conversion
                File.WriteAllText(Path.Combine(fixture.ConverterDir, "v2_converter.py"), """
                    import os, sys
                    out_dir = sys.argv[sys.argv.index('--out') + 1]
                    os.makedirs(out_dir, exist_ok=True)
                    for f in ['ssl.safetensors','bert.safetensors','gpt_encoder.safetensors','gpt_step.safetensors','vq_encoder.safetensors','sovits.safetensors','sv_emb.npy']:
                        open(os.path.join(out_dir, f), 'wb').close()
                    """);

                var (controller2, body2) = CreateController(sdk);
                await controller2.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "cancel_avatar",
                    format: "v2",
                    allowTemplateSvEmb: true);

                var events2 = ParseSseEvents(body2.ReadAllUtf8());
                Assert.Contains(events2, e => e.Type == "success");
                Assert.Equal("success", events2[^1].Status);
            }
            finally
            {
                try { File.Delete(childPidFile); } catch { /* ignore */ }
            }
        }

        [Fact]
        public async Task ConverterRun_OverlappingRequestsForSameTargetDirectory_SecondFailsFastAndFirstCompletes()
        {
            var readyFile = Path.Combine(Path.GetTempPath(), "astratts-lock-ready-" + Guid.NewGuid().ToString("N"));
            var releaseFile = Path.Combine(Path.GetTempPath(), "astratts-lock-release-" + Guid.NewGuid().ToString("N"));
            var script = $$"""
                import os, sys, time

                ready = {{JsonSerializer.Serialize(readyFile)}}
                release = {{JsonSerializer.Serialize(releaseFile)}}
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                open(ready, 'w').close()
                deadline = time.time() + 15
                while not os.path.exists(release) and time.time() < deadline:
                    time.sleep(0.05)
                for f in ['ssl.safetensors','bert.safetensors','gpt_encoder.safetensors','gpt_step.safetensors','vq_encoder.safetensors','sovits.safetensors','sv_emb.npy']:
                    with open(os.path.join(out_dir, f), 'wb') as fh:
                        fh.write(b'ok')
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller1, body1) = CreateController(sdk);
            var (controller2, body2) = CreateController(sdk);

            try
            {
                var run1 = controller1.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "shared_avatar",
                    format: "v2",
                    allowTemplateSvEmb: true);

                var sw = Stopwatch.StartNew();
                while (!File.Exists(readyFile) && sw.Elapsed < TimeSpan.FromSeconds(10))
                {
                    await Task.Delay(50);
                }
                Assert.True(File.Exists(readyFile));

                // Second overlapping request must fail fast with 409 Conflict
                await controller2.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "shared_avatar",
                    format: "v2",
                    allowTemplateSvEmb: true);

                Assert.Equal(StatusCodes.Status409Conflict, controller2.HttpContext.Response.StatusCode);
                Assert.Contains("already in progress", body2.ReadAllUtf8(), StringComparison.OrdinalIgnoreCase);

                // Release first run and verify it completes cleanly
                File.WriteAllText(releaseFile, "go");
                await run1.WaitAsync(TimeSpan.FromSeconds(10));

                var events1 = ParseSseEvents(body1.ReadAllUtf8());
                Assert.Contains(events1, e => e.Type == "success");
                Assert.Equal("done", events1[^1].Type);
                Assert.Equal("success", events1[^1].Status);
            }
            finally
            {
                try { File.Delete(readyFile); } catch { /* ignore */ }
                try { File.Delete(releaseFile); } catch { /* ignore */ }
            }
        }

        [Fact]
        public async Task ConverterRun_V2MissingSafetensors_EmitsErrorWithoutSuccessRefsDirOrCacheInvalidation()
        {
            // Exit 0, but omit sovits.safetensors
            var script = """
                import os, sys
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in ['ssl.safetensors','bert.safetensors','gpt_encoder.safetensors','gpt_step.safetensors','vq_encoder.safetensors','sv_emb.npy']:
                    open(os.path.join(out_dir, f), 'wb').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var catalogCache = new ModelCatalogCache();
            var (controller, body) = CreateController(sdk, catalogCache: catalogCache);

            var sentinelKey = "sentinel-" + Guid.NewGuid().ToString("N");
            catalogCache.Entries[sentinelKey] = new ModelCatalogCache.CacheEntry(
                new ModelCatalogEntry("sentinel", "v2", "models_v2", true, true, null, Array.Empty<string>(), Array.Empty<string>(), new Dictionary<string, ModelFileSummary>(), DateTimeOffset.UtcNow),
                DateTimeOffset.UtcNow.AddMinutes(5));

            await controller.ConverterRun(
                ckpt: fixture.CkptPath,
                pth: fixture.PthPath,
                avatarId: "incomplete_v2",
                format: "v2",
                allowTemplateSvEmb: true);

            var events = ParseSseEvents(body.ReadAllUtf8());
            Assert.Contains(events, e => e.Type == "error" && e.Data.Contains("sovits.safetensors"));
            Assert.DoesNotContain(events, e => e.Type == "success");
            Assert.DoesNotContain(events, e => e.Type == "refs_dir");
            Assert.Equal("done", events[^1].Type);
            Assert.Equal("error", events[^1].Status);

            var refsDir = Path.Combine(fixture.Config.AvatarsDir, "incomplete_v2", "references");
            Assert.False(Directory.Exists(refsDir));
            Assert.True(catalogCache.Entries.ContainsKey(sentinelKey));
        }

        [Fact]
        public async Task ConverterRun_V2MissingSpeakerEmbeddingOptions_EmitsErrorBeforeStartingPython()
        {
            var markerFile = Path.Combine(Path.GetTempPath(), "astratts-v2-no-sv-" + Guid.NewGuid().ToString("N"));
            var script = $$"""
                open({{JsonSerializer.Serialize(markerFile)}}, 'w').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            try
            {
                await controller.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "v2_no_sv",
                    format: "v2");

                var events = ParseSseEvents(body.ReadAllUtf8());
                Assert.Contains(events, e => e.Type == "error" && e.Data.Contains("sv_emb.npy"));
                Assert.DoesNotContain(events, e => e.Type == "success");
                Assert.Equal("done", events[^1].Type);
                Assert.Equal("error", events[^1].Status);
                Assert.False(File.Exists(markerFile), "Python converter should not be started when speaker embedding options are missing.");
            }
            finally
            {
                try { File.Delete(markerFile); } catch { /* ignore */ }
            }
        }

        [Fact]
        public async Task ConverterRun_V2BothRefAudioAndSvEmb_EmitsErrorBeforeStartingPython()
        {
            var markerFile = Path.Combine(Path.GetTempPath(), "astratts-v2-both-sv-" + Guid.NewGuid().ToString("N"));
            var script = $$"""
                open({{JsonSerializer.Serialize(markerFile)}}, 'w').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            try
            {
                await controller.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "v2_both_sv",
                    format: "v2",
                    refAudio: fixture.RefAudioPath,
                    svEmb: fixture.SvEmbPath);

                var events = ParseSseEvents(body.ReadAllUtf8());
                Assert.Contains(events, e => e.Type == "error" && e.Data.Contains("refAudio") && e.Data.Contains("svEmb"));
                Assert.DoesNotContain(events, e => e.Type == "success");
                Assert.Equal("done", events[^1].Type);
                Assert.Equal("error", events[^1].Status);
                Assert.False(File.Exists(markerFile), "Python converter should not be started when both refAudio and svEmb are provided.");
            }
            finally
            {
                try { File.Delete(markerFile); } catch { /* ignore */ }
            }
        }

        [Fact]
        public async Task ConverterRun_V2WithRefAudio_ForwardsRefAudioFlagAndSucceeds()
        {
            var argsFile = Path.Combine(Path.GetTempPath(), "astratts-v2-args-ref-" + Guid.NewGuid().ToString("N") + ".json");
            var filesJson = JsonSerializer.Serialize(V2RequiredSafetensors.Append("sv_emb.npy").ToArray());
            var script = $$"""
                import json, os, sys
                with open({{JsonSerializer.Serialize(argsFile)}}, 'w') as fh:
                    json.dump(sys.argv[1:], fh)
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in json.loads({{JsonSerializer.Serialize(filesJson)}}):
                    open(os.path.join(out_dir, f), 'wb').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            try
            {
                await controller.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "v2_ref_audio",
                    format: "v2",
                    refAudio: fixture.RefAudioPath);

                var events = ParseSseEvents(body.ReadAllUtf8());
                Assert.Contains(events, e => e.Type == "success");
                Assert.Equal("done", events[^1].Type);
                Assert.Equal("success", events[^1].Status);

                var argv = JsonSerializer.Deserialize<List<string>>(File.ReadAllText(argsFile))!;
                int idx = argv.IndexOf("--ref_audio");
                Assert.True(idx >= 0 && idx + 1 < argv.Count, "Expected --ref_audio flag.");
                Assert.Equal(fixture.RefAudioPath, argv[idx + 1]);
                Assert.DoesNotContain("--sv_emb", argv);
                Assert.DoesNotContain("--allow_template_sv_emb", argv);
            }
            finally
            {
                try { File.Delete(argsFile); } catch { /* ignore */ }
            }
        }

        [Fact]
        public async Task ConverterRun_V2WithSvEmb_ForwardsSvEmbFlagAndSucceeds()
        {
            var argsFile = Path.Combine(Path.GetTempPath(), "astratts-v2-args-sv-" + Guid.NewGuid().ToString("N") + ".json");
            var filesJson = JsonSerializer.Serialize(V2RequiredSafetensors.Append("sv_emb.npy").ToArray());
            var script = $$"""
                import json, os, sys
                with open({{JsonSerializer.Serialize(argsFile)}}, 'w') as fh:
                    json.dump(sys.argv[1:], fh)
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in json.loads({{JsonSerializer.Serialize(filesJson)}}):
                    open(os.path.join(out_dir, f), 'wb').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            try
            {
                await controller.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "v2_sv_emb",
                    format: "v2",
                    svEmb: fixture.SvEmbPath);

                var events = ParseSseEvents(body.ReadAllUtf8());
                Assert.Contains(events, e => e.Type == "success");
                Assert.Equal("done", events[^1].Type);
                Assert.Equal("success", events[^1].Status);

                var argv = JsonSerializer.Deserialize<List<string>>(File.ReadAllText(argsFile))!;
                int idx = argv.IndexOf("--sv_emb");
                Assert.True(idx >= 0 && idx + 1 < argv.Count, "Expected --sv_emb flag.");
                Assert.Equal(fixture.SvEmbPath, argv[idx + 1]);
                Assert.DoesNotContain("--ref_audio", argv);
                Assert.DoesNotContain("--allow_template_sv_emb", argv);
            }
            finally
            {
                try { File.Delete(argsFile); } catch { /* ignore */ }
            }
        }

        [Fact]
        public async Task ConverterRun_V2WithAllowTemplateSvEmb_ForwardsFlagAndSucceeds()
        {
            var argsFile = Path.Combine(Path.GetTempPath(), "astratts-v2-args-tmpl-" + Guid.NewGuid().ToString("N") + ".json");
            var filesJson = JsonSerializer.Serialize(V2RequiredSafetensors.Append("sv_emb.npy").ToArray());
            var script = $$"""
                import json, os, sys
                with open({{JsonSerializer.Serialize(argsFile)}}, 'w') as fh:
                    json.dump(sys.argv[1:], fh)
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in json.loads({{JsonSerializer.Serialize(filesJson)}}):
                    open(os.path.join(out_dir, f), 'wb').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            try
            {
                await controller.ConverterRun(
                    ckpt: fixture.CkptPath,
                    pth: fixture.PthPath,
                    avatarId: "v2_allow_tmpl",
                    format: "v2",
                    allowTemplateSvEmb: true);

                var events = ParseSseEvents(body.ReadAllUtf8());
                Assert.Contains(events, e => e.Type == "success");
                Assert.Equal("done", events[^1].Type);
                Assert.Equal("success", events[^1].Status);

                var argv = JsonSerializer.Deserialize<List<string>>(File.ReadAllText(argsFile))!;
                Assert.Contains("--allow_template_sv_emb", argv);
                Assert.DoesNotContain("--ref_audio", argv);
                Assert.DoesNotContain("--sv_emb", argv);
            }
            finally
            {
                try { File.Delete(argsFile); } catch { /* ignore */ }
            }
        }

        [Fact]
        public async Task ConverterRun_V2MissingSvEmbOutput_EmitsErrorWithoutSuccessOrRefsDir()
        {
            var filesJson = JsonSerializer.Serialize(V2RequiredSafetensors);
            var script = $$"""
                import json, os, sys
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in json.loads({{JsonSerializer.Serialize(filesJson)}}):
                    open(os.path.join(out_dir, f), 'wb').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            await controller.ConverterRun(
                ckpt: fixture.CkptPath,
                pth: fixture.PthPath,
                avatarId: "missing_sv_emb_v2",
                format: "v2",
                allowTemplateSvEmb: true);

            var events = ParseSseEvents(body.ReadAllUtf8());
            Assert.Contains(events, e => e.Type == "error" && e.Data.Contains("sv_emb.npy"));
            Assert.DoesNotContain(events, e => e.Type == "success");
            Assert.DoesNotContain(events, e => e.Type == "refs_dir");
            Assert.Equal("done", events[^1].Type);
            Assert.Equal("error", events[^1].Status);

            var refsDir = Path.Combine(fixture.Config.AvatarsDir, "missing_sv_emb_v2", "references");
            Assert.False(Directory.Exists(refsDir));
        }

        [Fact]
        public async Task ConverterRun_V5MissingSvEmb_LogsOptionalInfoAndSucceeds()
        {
            // Exit 0 with all ten required v5 safetensors and no sv_emb.npy
            var filesJson = JsonSerializer.Serialize(V5RequiredSafetensors);
            var script = $$"""
                import json, os, sys
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in json.loads({{JsonSerializer.Serialize(filesJson)}}):
                    open(os.path.join(out_dir, f), 'wb').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var catalogCache = new ModelCatalogCache();
            var (controller, body) = CreateController(sdk, catalogCache: catalogCache);

            var sentinelKey = "sentinel-" + Guid.NewGuid().ToString("N");
            catalogCache.Entries[sentinelKey] = new ModelCatalogCache.CacheEntry(
                new ModelCatalogEntry("sentinel", "v5", "models_v2", true, true, null, Array.Empty<string>(), Array.Empty<string>(), new Dictionary<string, ModelFileSummary>(), DateTimeOffset.UtcNow),
                DateTimeOffset.UtcNow.AddMinutes(5));

            try
            {
                await controller.ConverterRun(
                    ckpt: null,
                    pth: fixture.PthPath,
                    avatarId: "missing_sv_emb_v5",
                    format: "v5",
                    vocoder: fixture.VocoderPath,
                    modelVersion: "v5turbo");

                var events = ParseSseEvents(body.ReadAllUtf8());
                Assert.Contains(events, e => e.Type == "info" && e.Data.Contains("sv_emb.npy"));
                Assert.DoesNotContain(events, e => e.Type == "error");
                Assert.Contains(events, e => e.Type == "success");
                Assert.Contains(events, e => e.Type == "refs_dir");
                Assert.Equal("done", events[^1].Type);
                Assert.Equal("success", events[^1].Status);

                var refsDir = Path.Combine(fixture.Config.AvatarsDir, "missing_sv_emb_v5", "references");
                Assert.True(Directory.Exists(refsDir));
                Assert.False(catalogCache.Entries.ContainsKey(sentinelKey));
            }
            finally
            {
                catalogCache.Entries.TryRemove(sentinelKey, out _);
            }
        }

        [Fact]
        public async Task ConverterRun_V5CompleteOutputs_VerifiesBeforeSuccessCreatesRefsDirAndInvalidatesCatalogCache()
        {
            var filesJson = JsonSerializer.Serialize(V5RequiredSafetensors.Append("sv_emb.npy").ToArray());
            var script = $$"""
                import json, os, sys
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in json.loads({{JsonSerializer.Serialize(filesJson)}}):
                    open(os.path.join(out_dir, f), 'wb').close()
                """;

            using var fixture = new ConverterTestFixture(script);
            using var sdk = new AstraTtsSdk(fixture.Config);
            var catalogCache = new ModelCatalogCache();
            var (controller, body) = CreateController(sdk, catalogCache: catalogCache);

            var sentinelKey = "sentinel-" + Guid.NewGuid().ToString("N");
            catalogCache.Entries[sentinelKey] = new ModelCatalogCache.CacheEntry(
                new ModelCatalogEntry("sentinel", "v5", "models_v2", true, true, null, Array.Empty<string>(), Array.Empty<string>(), new Dictionary<string, ModelFileSummary>(), DateTimeOffset.UtcNow),
                DateTimeOffset.UtcNow.AddMinutes(5));

            await controller.ConverterRun(
                ckpt: null,
                pth: fixture.PthPath,
                avatarId: "complete_v5",
                format: "v5",
                vocoder: fixture.VocoderPath,
                modelVersion: "v5turbo");

            var events = ParseSseEvents(body.ReadAllUtf8());
            int verifiedInfoIdx = events.FindIndex(e => e.Type == "info" && e.Data.Contains("校验通过"));
            int successIdx = events.FindIndex(e => e.Type == "success");
            int refsIdx = events.FindIndex(e => e.Type == "refs_dir");
            int doneIdx = events.FindIndex(e => e.Type == "done");

            Assert.True(verifiedInfoIdx >= 0, "Expected verification info event.");
            Assert.True(successIdx > verifiedInfoIdx, "Expected success event after verification info event.");
            Assert.True(refsIdx > successIdx, "Expected refs_dir event after success event.");
            Assert.Equal(events.Count - 1, doneIdx);
            Assert.Equal("success", events[doneIdx].Status);

            var refsDir = Path.Combine(fixture.Config.AvatarsDir, "complete_v5", "references");
            Assert.True(Directory.Exists(refsDir));
            Assert.False(catalogCache.Entries.ContainsKey(sentinelKey));
        }

        [Fact]
        public async Task ConverterRun_V2WithVerifierFailure_StreamsVerificationErrorsAndDoesNotEmitSuccess()
        {
            var script = """
                import os, sys
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                for f in ['ssl.safetensors','bert.safetensors','gpt_encoder.safetensors','gpt_step.safetensors','vq_encoder.safetensors','sovits.safetensors','sv_emb.npy']:
                    with open(os.path.join(out_dir, f), 'wb') as fh:
                        fh.write(b'corrupted')
                """;

            using var fixture = new ConverterTestFixture(script);
            File.WriteAllText(Path.Combine(fixture.ConverterDir, "verify_model_dir.py"), """
                import json, sys
                model_dir = sys.argv[1]
                report = {
                    "valid": False,
                    "format": "v2",
                    "errors": [f"{model_dir}/sovits.safetensors: invalid safetensors header"],
                    "warnings": ["sv_emb.npy: non-standard shape"],
                    "files": {}
                }
                print(json.dumps(report))
                sys.exit(1)
                """);

            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            await controller.ConverterRun(
                ckpt: fixture.CkptPath,
                pth: fixture.PthPath,
                avatarId: "corrupted_v2",
                format: "v2",
                allowTemplateSvEmb: true);

            var rawSse = body.ReadAllUtf8();
            var events = ParseSseEvents(rawSse);

            Assert.Contains(events, e => e.Type == "verification");
            Assert.Contains(events, e => e.Type == "warn" && e.Data.Contains("non-standard shape"));
            Assert.Contains(events, e => e.Type == "error" && e.Data.Contains("invalid safetensors header"));
            Assert.DoesNotContain(events, e => e.Type == "success");
            Assert.DoesNotContain(events, e => e.Type == "refs_dir");
            Assert.Equal("done", events[^1].Type);
            Assert.Equal("error", events[^1].Status);

            // Verify structured verification payload is sanitized (no server absolute paths)
            var verificationFrame = rawSse.Replace("\r\n", "\n")
                .Split("\n\n", StringSplitOptions.RemoveEmptyEntries)
                .Select(b => b.Split('\n').FirstOrDefault(l => l.StartsWith("data:", StringComparison.Ordinal)))
                .FirstOrDefault(l => l != null && l.Contains("\"type\":\"verification\"", StringComparison.Ordinal));
            Assert.NotNull(verificationFrame);
            using var doc = JsonDocument.Parse(verificationFrame!.Substring(5).TrimStart());
            var verification = doc.RootElement.GetProperty("verification");
            Assert.Equal("corrupted_v2", verification.GetProperty("id").GetString());
            Assert.Equal("v2", verification.GetProperty("format").GetString());
            Assert.False(verification.GetProperty("valid").GetBoolean());
            Assert.True(verification.GetProperty("validationAvailable").GetBoolean());
            Assert.Equal(1, verification.GetProperty("errorCount").GetInt32());
            Assert.Equal(1, verification.GetProperty("warningCount").GetInt32());
            var firstErr = verification.GetProperty("errors")[0].GetString() ?? "";
            Assert.Contains("models_v2/corrupted_v2/sovits.safetensors", firstErr);
            Assert.DoesNotContain(fixture.Root, firstErr, StringComparison.OrdinalIgnoreCase);

            var refsDir = Path.Combine(fixture.Config.AvatarsDir, "corrupted_v2", "references");
            Assert.False(Directory.Exists(refsDir));
        }

        [Fact]
        public async Task ConverterRun_V2CorruptedOutputs_WithRealVerifierScript_StreamsStructuredVerificationErrors()
        {
            var script = """
                import json, os, sys
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as fh:
                    json.dump({'data': {'sampling_rate': 32000}, 'model': {'version': 'v2ProPlus'}}, fh)
                for f in ['ssl.safetensors','bert.safetensors','gpt_encoder.safetensors','gpt_step.safetensors','vq_encoder.safetensors','sovits.safetensors']:
                    with open(os.path.join(out_dir, f), 'wb') as fh:
                        fh.write(b'corrupted-safetensors')
                with open(os.path.join(out_dir, 'sv_emb.npy'), 'wb') as fh:
                    fh.write(b'not-a-numpy-file')
                """;

            using var fixture = new ConverterTestFixture(script);

            // Copy the real repository tools/converter/verify_model_dir.py script (standard library only).
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            string? repoRoot = null;
            while (dir != null)
            {
                if (File.Exists(Path.Combine(dir.FullName, "AstraTTS.sln")))
                {
                    repoRoot = dir.FullName;
                    break;
                }
                dir = dir.Parent;
            }
            Assert.NotNull(repoRoot);
            File.Copy(
                Path.Combine(repoRoot!, "tools", "converter", "verify_model_dir.py"),
                Path.Combine(fixture.ConverterDir, "verify_model_dir.py"),
                overwrite: true);

            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            await controller.ConverterRun(
                ckpt: fixture.CkptPath,
                pth: fixture.PthPath,
                avatarId: "real_corrupted_v2",
                format: "v2",
                allowTemplateSvEmb: true);

            var rawSse = body.ReadAllUtf8();
            var events = ParseSseEvents(rawSse);

            Assert.Contains(events, e => e.Type == "verification");
            Assert.Contains(events, e => e.Type == "error" && e.Data.Contains("sovits.safetensors", StringComparison.Ordinal));
            Assert.DoesNotContain(events, e => e.Type == "success");
            Assert.DoesNotContain(events, e => e.Type == "refs_dir");
            Assert.Equal("done", events[^1].Type);
            Assert.Equal("error", events[^1].Status);

            var verificationFrame = rawSse.Replace("\r\n", "\n")
                .Split("\n\n", StringSplitOptions.RemoveEmptyEntries)
                .Select(b => b.Split('\n').FirstOrDefault(l => l.StartsWith("data:", StringComparison.Ordinal)))
                .FirstOrDefault(l => l != null && l.Contains("\"type\":\"verification\"", StringComparison.Ordinal));
            Assert.NotNull(verificationFrame);

            using var doc = JsonDocument.Parse(verificationFrame!.Substring(5).TrimStart());
            var verification = doc.RootElement.GetProperty("verification");
            Assert.Equal("real_corrupted_v2", verification.GetProperty("id").GetString());
            Assert.Equal("v2", verification.GetProperty("format").GetString());
            Assert.Equal("models_v2", verification.GetProperty("source").GetString());
            Assert.False(verification.GetProperty("valid").GetBoolean());
            Assert.True(verification.GetProperty("validationAvailable").GetBoolean());
            Assert.Equal(JsonValueKind.Null, verification.GetProperty("validationError").ValueKind);
            Assert.True(verification.GetProperty("errorCount").GetInt32() >= 2);
            Assert.True(verification.TryGetProperty("validatedAt", out _));

            var errors = verification.GetProperty("errors").EnumerateArray().Select(x => x.GetString() ?? "").ToArray();
            Assert.Contains(errors, e => e.Contains("sovits.safetensors", StringComparison.Ordinal));
            Assert.Contains(errors, e => e.Contains("sv_emb.npy", StringComparison.Ordinal));
            Assert.DoesNotContain(fixture.Root, string.Join("|", errors), StringComparison.OrdinalIgnoreCase);

            var refsDir = Path.Combine(fixture.Config.AvatarsDir, "real_corrupted_v2", "references");
            Assert.False(Directory.Exists(refsDir));
        }

        [Fact]
        public async Task ConverterRun_V5WithVerifierPassAndWarnings_StreamsVerificationBeforeSuccess()
        {
            var script = """
                import os, sys
                out_dir = sys.argv[sys.argv.index('--out') + 1]
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, 'config.json'), 'w') as fh:
                    fh.write('{"model":{"version":"v5turbo"}}')
                """;

            using var fixture = new ConverterTestFixture(script);
            File.WriteAllText(Path.Combine(fixture.ConverterDir, "verify_model_dir.py"), """
                import json, sys
                report = {
                    "valid": True,
                    "format": "v5",
                    "errors": [],
                    "warnings": ["fp32 weights increase memory usage"],
                    "files": {}
                }
                print(json.dumps(report))
                sys.exit(0)
                """);

            using var sdk = new AstraTtsSdk(fixture.Config);
            var (controller, body) = CreateController(sdk);

            await controller.ConverterRun(
                ckpt: null,
                pth: fixture.PthPath,
                avatarId: "verified_v5",
                format: "v5",
                vocoder: fixture.VocoderPath,
                modelVersion: "v5turbo");

            var events = ParseSseEvents(body.ReadAllUtf8());
            int verificationIdx = events.FindIndex(e => e.Type == "verification");
            int warnIdx = events.FindIndex(e => e.Type == "warn" && e.Data.Contains("fp32 weights increase memory usage"));
            int successIdx = events.FindIndex(e => e.Type == "success");
            int doneIdx = events.FindIndex(e => e.Type == "done");

            Assert.True(verificationIdx >= 0);
            Assert.True(warnIdx > verificationIdx);
            Assert.True(successIdx > warnIdx);
            Assert.Equal(events.Count - 1, doneIdx);
            Assert.Equal("success", events[doneIdx].Status);

            var refsDir = Path.Combine(fixture.Config.AvatarsDir, "verified_v5", "references");
            Assert.True(Directory.Exists(refsDir));
        }

        [Fact]
        public async Task ProbeConverterDeps_UsesCacheUntilRefreshTtlExpiryOrClear()
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-probe-cache-" + Guid.NewGuid().ToString("N"));
            var resourcesDir = Path.Combine(root, "resources");
            var converterDir = Path.Combine(root, "tools", "converter");
            Directory.CreateDirectory(resourcesDir);
            Directory.CreateDirectory(converterDir);

            var counterFile = Path.Combine(root, "probe_count.txt");
            var fakePython = OperatingSystem.IsWindows()
                ? Path.Combine(converterDir, "fake_python.cmd")
                : Path.Combine(converterDir, "fake_python.sh");

            if (OperatingSystem.IsWindows())
            {
                File.WriteAllText(fakePython, $$"""
                    @echo off
                    echo x>>"{{counterFile}}"
                    echo {"torch":true,"onnx":true,"onnxruntime":false,"numpy":true,"safetensors":true,"transformers":true,"librosa":true,"soundfile":true,"x_transformers":true}
                    """);
            }
            else
            {
                File.WriteAllText(fakePython, $$"""
                    #!/bin/sh
                    echo x >> "{{counterFile}}"
                    echo '{"torch":true,"onnx":true,"onnxruntime":false,"numpy":true,"safetensors":true,"transformers":true,"librosa":true,"soundfile":true,"x_transformers":true}'
                    """);
                File.SetUnixFileMode(fakePython,
                    UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute |
                    UnixFileMode.GroupRead | UnixFileMode.GroupExecute |
                    UnixFileMode.OtherRead | UnixFileMode.OtherExecute);
            }

            try
            {
                var config = new TTSConfig { ResourcesDir = resourcesDir, ConverterPython = fakePython };
                using var sdk = new AstraTtsSdk(config);
                var (controller, _) = CreateController(sdk);

                int ReadCount() => File.Exists(counterFile) ? File.ReadAllLines(counterFile).Length : 0;

                // 1st call probes
                var r1 = Assert.IsType<OkObjectResult>(await controller.ProbeConverterDeps());
                Assert.Equal(1, ReadCount());
                var json1 = JsonSerializer.Serialize(r1.Value);
                Assert.Contains("\"onnxruntime\":false", json1);

                // 2nd call hits cache
                _ = Assert.IsType<OkObjectResult>(await controller.ProbeConverterDeps());
                Assert.Equal(1, ReadCount());

                // refresh=true bypasses cache
                _ = Assert.IsType<OkObjectResult>(await controller.ProbeConverterDeps(refresh: true));
                Assert.Equal(2, ReadCount());

                // TTL expiration forces re-probe
                Assert.True(TtsController.TrySetConverterDepCacheExpiresAtForTest(fakePython, DateTimeOffset.UtcNow.AddSeconds(-1)));
                _ = Assert.IsType<OkObjectResult>(await controller.ProbeConverterDeps());
                Assert.Equal(3, ReadCount());

                // ClearConverterDepCache forces re-probe
                TtsController.ClearConverterDepCache();
                _ = Assert.IsType<OkObjectResult>(await controller.ProbeConverterDeps());
                Assert.Equal(4, ReadCount());
            }
            finally
            {
                try { Directory.Delete(root, recursive: true); } catch { /* ignore */ }
            }
        }
    }
}

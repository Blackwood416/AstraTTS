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
    [Collection("ConverterRun")]
    public class ConverterRunSecurityTests
    {
        private sealed record SseEvent(string Type, string Data, string? Status);

        private sealed class EnvVarScope : IDisposable
        {
            private readonly string _name;
            private readonly string? _prev;

            public EnvVarScope(string name, string? value)
            {
                _name = name;
                _prev = Environment.GetEnvironmentVariable(name);
                Environment.SetEnvironmentVariable(name, value);
            }

            public void Dispose() => Environment.SetEnvironmentVariable(_name, _prev);
        }

        private sealed class SecurityTestWorkspace : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string ConverterDir { get; }
            public string AllowedDir { get; }
            public string OutsideDir { get; }
            public string UpstreamDir { get; }
            public string AllowedCkpt { get; }
            public string AllowedPth { get; }
            public string AllowedVocoder { get; }
            public string OutsideExistingFile { get; }
            public string OutsideMissingFile { get; }
            public string FakePython { get; }
            public string CapturedArgsFile { get; }

            public SecurityTestWorkspace()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-conv-sec-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                ConverterDir = Path.Combine(Root, "tools", "converter");
                AllowedDir = Path.Combine(Root, "allowed");
                OutsideDir = Path.Combine(Root, "outside");
                UpstreamDir = Path.Combine(Root, "pinned-upstream");

                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v1"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v2", "default"));
                Directory.CreateDirectory(ConverterDir);
                Directory.CreateDirectory(AllowedDir);
                Directory.CreateDirectory(OutsideDir);
                Directory.CreateDirectory(UpstreamDir);

                File.WriteAllText(Path.Combine(ConverterDir, "v1_converter.py"), "# stub\n");
                File.WriteAllText(Path.Combine(ConverterDir, "v2_converter.py"), "# stub\n");

                AllowedCkpt = Path.Combine(AllowedDir, "gpt.ckpt");
                AllowedPth = Path.Combine(AllowedDir, "sovits.pth");
                AllowedVocoder = Path.Combine(AllowedDir, "vocoder.pth");
                OutsideExistingFile = Path.Combine(OutsideDir, "secret.pth");
                OutsideMissingFile = Path.Combine(OutsideDir, "does-not-exist.pth");
                CapturedArgsFile = Path.Combine(Root, "captured_args.txt");

                File.WriteAllText(AllowedCkpt, "ckpt");
                File.WriteAllText(AllowedPth, "pth");
                File.WriteAllText(AllowedVocoder, "vocoder");
                File.WriteAllText(OutsideExistingFile, "secret");

                if (OperatingSystem.IsWindows())
                {
                    FakePython = Path.Combine(ConverterDir, "fake_python.cmd");
                    File.WriteAllText(
                        FakePython,
                        $"@echo off\r\necho %* > \"{CapturedArgsFile}\"\r\necho ok\r\n");
                }
                else
                {
                    FakePython = Path.Combine(ConverterDir, "fake_python.sh");
                    File.WriteAllText(
                        FakePython,
                        $"#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{CapturedArgsFile}\"\necho ok\n");
                    File.SetUnixFileMode(
                        FakePython,
                        UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
                }
            }

            public (TtsController Controller, AstraTtsSdk Sdk, MemoryStream Body) CreateController(
                List<string>? allowedBrowseRoots,
                string? converterUpstream = null)
            {
                var config = new TTSConfig
                {
                    ResourcesDir = ResourcesDir,
                    ConverterPython = FakePython,
                    AllowedBrowseRoots = allowedBrowseRoots,
                    ConverterUpstream = converterUpstream
                };
                var sdk = new AstraTtsSdk(config);
                var body = new MemoryStream();
                var http = new DefaultHttpContext();
                http.Response.Body = body;
                var controller = new TtsController(sdk, new StreamSessionManager())
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };
                return (controller, sdk, body);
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

        private static List<SseEvent> ParseSseEvents(MemoryStream body)
        {
            var raw = Encoding.UTF8.GetString(body.ToArray());
            var events = new List<SseEvent>();
            foreach (var frame in raw.Split("\n\n", StringSplitOptions.RemoveEmptyEntries))
            {
                if (!frame.StartsWith("data: ", StringComparison.Ordinal)) continue;
                using var doc = JsonDocument.Parse(frame["data: ".Length..]);
                var root = doc.RootElement;
                events.Add(new SseEvent(
                    root.GetProperty("type").GetString() ?? string.Empty,
                    root.GetProperty("data").GetString() ?? string.Empty,
                    root.TryGetProperty("status", out var st) ? st.GetString() : null));
            }
            return events;
        }

        [Theory]
        [InlineData("ckpt")]
        [InlineData("pth")]
        [InlineData("vocoder")]
        public async Task ConverterRun_RejectsOutOfRootPathsBeforeCheckingExistence_AndDoesNotLeakPath(string targetField)
        {
            using var ws = new SecurityTestWorkspace();

            async Task<string> RunWithPath(string candidatePath)
            {
                var (controller, sdk, body) = ws.CreateController(new List<string> { ws.AllowedDir }, ws.UpstreamDir);
                using var _ = sdk;

                var ckpt = targetField == "ckpt" ? candidatePath : ws.AllowedCkpt;
                var pth = targetField == "pth" ? candidatePath : ws.AllowedPth;
                var vocoder = targetField == "vocoder" ? candidatePath : ws.AllowedVocoder;

                await controller.ConverterRun(
                    ckpt: ckpt,
                    pth: pth,
                    avatarId: "sec_test",
                    format: "v5",
                    vocoder: vocoder,
                    modelVersion: "v5turbo");

                var events = ParseSseEvents(body);
                var errorEvent = Assert.Single(events, e => e.Type == "error");
                var doneEvent = Assert.Single(events, e => e.Type == "done");
                Assert.Equal("error", doneEvent.Status);
                Assert.DoesNotContain(candidatePath, errorEvent.Data, StringComparison.Ordinal);
                Assert.DoesNotContain(ws.OutsideDir, errorEvent.Data, StringComparison.Ordinal);
                Assert.False(File.Exists(ws.CapturedArgsFile));
                return errorEvent.Data;
            }

            // Existing and non-existing outside paths must produce the exact same generic access-denied error
            // so callers cannot probe host filesystem existence.
            var existingErr = await RunWithPath(ws.OutsideExistingFile);
            var missingErr = await RunWithPath(ws.OutsideMissingFile);
            Assert.Equal(existingErr, missingErr);
            Assert.Contains("不在允许访问的目录范围内", existingErr);
        }

        [Fact]
        public async Task ConverterRun_RejectsSymlinkInsideAllowedRootPointingOutside()
        {
            using var ws = new SecurityTestWorkspace();
            var escapeLink = Path.Combine(ws.AllowedDir, "escape.pth");
            try
            {
                File.CreateSymbolicLink(escapeLink, ws.OutsideExistingFile);
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
            {
                return;
            }

            var (controller, sdk, body) = ws.CreateController(new List<string> { ws.AllowedDir });
            using var _ = sdk;

            await controller.ConverterRun(
                ckpt: ws.AllowedCkpt,
                pth: escapeLink,
                avatarId: "symlink_test",
                format: "v1");

            var events = ParseSseEvents(body);
            var errorEvent = Assert.Single(events, e => e.Type == "error");
            Assert.Contains("不在允许访问的目录范围内", errorEvent.Data);
            Assert.DoesNotContain(ws.OutsideExistingFile, errorEvent.Data, StringComparison.Ordinal);
            Assert.False(File.Exists(ws.CapturedArgsFile));
        }

        [Fact]
        public async Task ConverterRun_RejectsUnallowlistedUpstream_AndDoesNotLeakConfiguredUpstream()
        {
            using var ws = new SecurityTestWorkspace();
            var evilUpstream = Path.Combine(ws.Root, "evil-upstream");
            Directory.CreateDirectory(evilUpstream);

            using var envScope = new EnvVarScope(ConverterUpstreamPolicy.UpstreamEnvVar, null);
            var (controller, sdk, body) = ws.CreateController(new List<string> { ws.AllowedDir }, ws.UpstreamDir);
            using var _ = sdk;

            await controller.ConverterRun(
                ckpt: ws.AllowedCkpt,
                pth: ws.AllowedPth,
                avatarId: "upstream_reject",
                format: "v5",
                vocoder: ws.AllowedVocoder,
                modelVersion: "v5turbo",
                upstream: evilUpstream);

            var events = ParseSseEvents(body);
            var errorEvent = Assert.Single(events, e => e.Type == "error");
            Assert.Contains("不允许的上游源码目录", errorEvent.Data);
            Assert.DoesNotContain(ws.UpstreamDir, errorEvent.Data, StringComparison.Ordinal);
            Assert.DoesNotContain(evilUpstream, errorEvent.Data, StringComparison.Ordinal);
            Assert.False(File.Exists(ws.CapturedArgsFile));
        }

        [Fact]
        public async Task ConverterRun_V5WithConfiguredUpstream_PassesStrictUpstreamAndNeverPassesAllowUnsafePickle()
        {
            using var ws = new SecurityTestWorkspace();
            using var envScope = new EnvVarScope(ConverterUpstreamPolicy.UpstreamEnvVar, null);

            var (controller, sdk, _) = ws.CreateController(new List<string> { ws.AllowedDir }, ws.UpstreamDir);
            using var _ = sdk;

            await controller.ConverterRun(
                ckpt: ws.AllowedCkpt,
                pth: ws.AllowedPth,
                avatarId: "v5_pinned",
                format: "v5",
                vocoder: ws.AllowedVocoder,
                modelVersion: "v5turbo",
                upstream: ws.UpstreamDir);

            Assert.True(File.Exists(ws.CapturedArgsFile));
            var captured = await File.ReadAllTextAsync(ws.CapturedArgsFile);
            Assert.Contains("--strict-upstream", captured, StringComparison.Ordinal);
            Assert.Contains("--upstream", captured, StringComparison.Ordinal);
            Assert.Contains(Path.TrimEndingDirectorySeparator(Path.GetFullPath(ws.UpstreamDir)), captured, StringComparison.Ordinal);
            Assert.DoesNotContain("--allow-unsafe-pickle", captured, StringComparison.Ordinal);
        }

        [Fact]
        public async Task ConverterRun_V5AllowsEnvVarUpstreamWhenConfigUnset()
        {
            using var ws = new SecurityTestWorkspace();
            var envUpstream = Path.Combine(ws.Root, "env-upstream");
            Directory.CreateDirectory(envUpstream);

            using var envScope = new EnvVarScope(ConverterUpstreamPolicy.UpstreamEnvVar, envUpstream);
            var (controller, sdk, _) = ws.CreateController(new List<string> { ws.AllowedDir }, converterUpstream: null);
            using var _ = sdk;

            await controller.ConverterRun(
                ckpt: ws.AllowedCkpt,
                pth: ws.AllowedPth,
                avatarId: "v5_env_upstream",
                format: "v5",
                vocoder: ws.AllowedVocoder,
                modelVersion: "v5turbo",
                upstream: envUpstream);

            Assert.True(File.Exists(ws.CapturedArgsFile));
            var captured = await File.ReadAllTextAsync(ws.CapturedArgsFile);
            Assert.Contains("--strict-upstream", captured, StringComparison.Ordinal);
            Assert.Contains(Path.TrimEndingDirectorySeparator(Path.GetFullPath(envUpstream)), captured, StringComparison.Ordinal);
            Assert.DoesNotContain("--allow-unsafe-pickle", captured, StringComparison.Ordinal);
        }
    }
}

using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    public class TtsConverterStatusTests
    {
        private static readonly JsonSerializerOptions CamelCaseOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        private static (TTSConfig Config, string Root, string FakePython) CreateConfig(
            bool withVerifyScript,
            bool withConverterScripts = false,
            bool executablePython = true,
            string? overrideConverterPython = null,
            bool useDefaultPython = false)
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-converter-status-" + Guid.NewGuid().ToString("N"));
            var resourcesDir = Path.Combine(root, "resources");
            Directory.CreateDirectory(Path.Combine(resourcesDir, "models_v2", "default"));
            var converterDir = Path.Combine(root, "tools", "converter");
            Directory.CreateDirectory(converterDir);
            if (withVerifyScript)
                File.WriteAllText(Path.Combine(converterDir, "verify_model_dir.py"), "# stub");
            if (withConverterScripts)
            {
                Directory.CreateDirectory(Path.Combine(converterDir, "templates"));
                File.WriteAllText(Path.Combine(converterDir, "v1_converter.py"), "# stub");
                File.WriteAllText(Path.Combine(converterDir, "v2_converter.py"), "# stub");
                File.WriteAllText(Path.Combine(converterDir, "native_safetensors.py"), "# stub");
            }

            var fakePython = Path.Combine(converterDir, OperatingSystem.IsWindows() ? "python.exe" : "python3");
            File.WriteAllText(fakePython, "#!/bin/sh\n");
            SetUnixExecutable(fakePython, executablePython);

            var configuredPython = useDefaultPython ? null : (overrideConverterPython ?? fakePython);
            var config = new TTSConfig { ResourcesDir = resourcesDir, ConverterPython = configuredPython };
            return (config, root, fakePython);
        }

        private static void SetUnixExecutable(string filePath, bool executable)
        {
            if (OperatingSystem.IsWindows()) return;
            var mode = executable
                ? UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute |
                  UnixFileMode.GroupRead | UnixFileMode.GroupExecute |
                  UnixFileMode.OtherRead | UnixFileMode.OtherExecute
                : UnixFileMode.UserRead | UnixFileMode.UserWrite |
                  UnixFileMode.GroupRead | UnixFileMode.OtherRead;
            File.SetUnixFileMode(filePath, mode);
        }

        private static JsonElement SerializeStatus(TtsController controller)
        {
            var result = controller.GetConverterStatus();
            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            return doc.RootElement.Clone();
        }

        [Fact]
        public void GetConverterStatus_IncludesVerifyScriptAndVerifierAvailable_WithoutRemovingExistingFields()
        {
            var (config, root, fakePython) = CreateConfig(withVerifyScript: true);
            try
            {
                using var sdk = new AstraTtsSdk(config);
                var controller = new TtsController(sdk, new StreamSessionManager());

                var status = SerializeStatus(controller);

                Assert.Equal(fakePython, status.GetProperty("pythonPath").GetString());
                Assert.True(status.GetProperty("pythonAvailable").GetBoolean());
                Assert.True(status.TryGetProperty("available", out _));
                Assert.True(status.TryGetProperty("scriptPath", out _));
                Assert.True(status.TryGetProperty("shellsDir", out _));
                Assert.True(status.TryGetProperty("converterDir", out _));
                Assert.True(status.TryGetProperty("v1", out _));
                Assert.True(status.TryGetProperty("v2", out _));
                Assert.True(status.TryGetProperty("v5", out _));

                var verifyScript = status.GetProperty("verifyScript").GetString();
                Assert.EndsWith("verify_model_dir.py", verifyScript, StringComparison.OrdinalIgnoreCase);
                Assert.True(status.GetProperty("verifierAvailable").GetBoolean());
                Assert.True(status.TryGetProperty("verifierError", out var verifierErr));
                Assert.Equal(JsonValueKind.Null, verifierErr.ValueKind);
            }
            finally
            {
                try
                {
                    Directory.Delete(root, recursive: true);
                }
                catch
                {
                    // 临时目录清理失败不影响测试结果
                }
            }
        }

        [Fact]
        public void GetConverterStatus_WhenVerifyScriptMissing_ReportsVerifierUnavailable()
        {
            var (config, root, _) = CreateConfig(withVerifyScript: false);
            try
            {
                using var sdk = new AstraTtsSdk(config);
                var controller = new TtsController(sdk, new StreamSessionManager());

                var status = SerializeStatus(controller);

                Assert.EndsWith(
                    "verify_model_dir.py",
                    status.GetProperty("verifyScript").GetString(),
                    StringComparison.OrdinalIgnoreCase);
                Assert.False(status.GetProperty("verifierAvailable").GetBoolean());
                var verifierError = status.GetProperty("verifierError").GetString();
                Assert.False(string.IsNullOrWhiteSpace(verifierError));
                Assert.Contains("verify_model_dir.py", verifierError, StringComparison.OrdinalIgnoreCase);
            }
            finally
            {
                try
                {
                    Directory.Delete(root, recursive: true);
                }
                catch
                {
                    // 临时目录清理失败不影响测试结果
                }
            }
        }

        [Fact]
        public void GetConverterStatus_UnrootedCommand_WithEmptyPath_ReportsAllUnavailable()
        {
            var (config, root, _) = CreateConfig(
                withVerifyScript: true,
                withConverterScripts: true,
                overrideConverterPython: "python3");
            try
            {
                using var pathScope = ConverterPythonPolicy.OverridePathForTest(string.Empty);
                using var sdk = new AstraTtsSdk(config);
                var controller = new TtsController(sdk, new StreamSessionManager());

                var status = SerializeStatus(controller);

                Assert.Equal("python3", status.GetProperty("pythonPath").GetString());
                Assert.False(status.GetProperty("pythonAvailable").GetBoolean());
                Assert.False(status.GetProperty("available").GetBoolean());
                Assert.False(status.GetProperty("v1").GetProperty("available").GetBoolean());
                Assert.False(status.GetProperty("v2").GetProperty("available").GetBoolean());
                Assert.False(status.GetProperty("v5").GetProperty("available").GetBoolean());
                Assert.False(status.GetProperty("verifierAvailable").GetBoolean());
                Assert.False(string.IsNullOrWhiteSpace(status.GetProperty("verifierError").GetString()));
            }
            finally
            {
                try { Directory.Delete(root, recursive: true); } catch { /* ignore */ }
            }
        }

        [SkippableFact]
        public void GetConverterStatus_OnNonWindows_DefaultFallbackWithNonExecutablePythonOnPath_ReportsUnavailable()
        {
            Skip.If(OperatingSystem.IsWindows(), "Non-Windows-only test");
            Skip.If(File.Exists("/opt/venv/bin/python3"), "Host has /opt/venv/bin/python3");

            var (config, root, _) = CreateConfig(
                withVerifyScript: true,
                withConverterScripts: true,
                useDefaultPython: true);
            try
            {
                var pathDir = Path.Combine(root, "fake-path");
                Directory.CreateDirectory(pathDir);
                var nonExecPython = Path.Combine(pathDir, "python3");
                File.WriteAllText(nonExecPython, "#!/bin/sh\n");
                SetUnixExecutable(nonExecPython, executable: false);

                using var pathScope = ConverterPythonPolicy.OverridePathForTest(pathDir);
                using var sdk = new AstraTtsSdk(config);
                var controller = new TtsController(sdk, new StreamSessionManager());

                var status = SerializeStatus(controller);

                Assert.Equal("python3", status.GetProperty("pythonPath").GetString());
                Assert.False(status.GetProperty("pythonAvailable").GetBoolean());
                Assert.False(status.GetProperty("available").GetBoolean());
                Assert.False(status.GetProperty("v1").GetProperty("available").GetBoolean());
                Assert.False(status.GetProperty("v2").GetProperty("available").GetBoolean());
                Assert.False(status.GetProperty("v5").GetProperty("available").GetBoolean());
                Assert.False(status.GetProperty("verifierAvailable").GetBoolean());
            }
            finally
            {
                try { Directory.Delete(root, recursive: true); } catch { /* ignore */ }
            }
        }

        [Fact]
        public void GetConverterStatus_UnrootedCommand_WithExecutableOnPath_ReportsAllAvailable()
        {
            var (config, root, _) = CreateConfig(
                withVerifyScript: true,
                withConverterScripts: true,
                overrideConverterPython: "python3");
            try
            {
                var pathDir = Path.Combine(root, "fake-path");
                Directory.CreateDirectory(pathDir);
                var execPython = Path.Combine(pathDir, OperatingSystem.IsWindows() ? "python3.exe" : "python3");
                File.WriteAllText(execPython, "#!/bin/sh\n");
                SetUnixExecutable(execPython, executable: true);

                using var pathScope = ConverterPythonPolicy.OverridePathForTest(pathDir);
                using var sdk = new AstraTtsSdk(config);
                var controller = new TtsController(sdk, new StreamSessionManager());

                var status = SerializeStatus(controller);

                Assert.Equal("python3", status.GetProperty("pythonPath").GetString());
                Assert.True(status.GetProperty("pythonAvailable").GetBoolean());
                Assert.True(status.GetProperty("available").GetBoolean());
                Assert.True(status.GetProperty("v1").GetProperty("available").GetBoolean());
                Assert.True(status.GetProperty("v2").GetProperty("available").GetBoolean());
                Assert.True(status.GetProperty("v5").GetProperty("available").GetBoolean());
                Assert.True(status.GetProperty("verifierAvailable").GetBoolean());
                Assert.Equal(JsonValueKind.Null, status.GetProperty("verifierError").ValueKind);
            }
            finally
            {
                try { Directory.Delete(root, recursive: true); } catch { /* ignore */ }
            }
        }
    }
}

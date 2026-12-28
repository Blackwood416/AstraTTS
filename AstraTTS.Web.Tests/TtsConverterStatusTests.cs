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

        private static (TTSConfig Config, string Root, string FakePython) CreateConfig(bool withVerifyScript)
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-converter-status-" + Guid.NewGuid().ToString("N"));
            var resourcesDir = Path.Combine(root, "resources");
            Directory.CreateDirectory(Path.Combine(resourcesDir, "models_v2", "default"));
            var converterDir = Path.Combine(root, "tools", "converter");
            Directory.CreateDirectory(converterDir);
            if (withVerifyScript)
                File.WriteAllText(Path.Combine(converterDir, "verify_model_dir.py"), "# stub");

            var fakePython = Path.Combine(converterDir, "python.exe");
            File.WriteAllText(fakePython, string.Empty);
            var config = new TTSConfig { ResourcesDir = resourcesDir, ConverterPython = fakePython };
            return (config, root, fakePython);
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
    }
}

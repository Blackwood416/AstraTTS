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
    public class ConverterFallbackIntegrationTests
    {
        private static readonly JsonSerializerOptions CamelCaseOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        private sealed class ExternalResourcesEnv : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string AppBaseDir { get; }
            public string AppConverterDir { get; }
            public string TemplatesDir { get; }
            public string CkptFile { get; }
            public string PthFile { get; }

            public ExternalResourcesEnv()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-ext-conv-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "mnt", "external-models");
                AppBaseDir = Path.Combine(Root, "app");
                AppConverterDir = Path.Combine(AppBaseDir, "tools", "converter");
                TemplatesDir = Path.Combine(AppConverterDir, "templates");

                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v1"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v2", "default"));
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "avatars"));
                Directory.CreateDirectory(TemplatesDir);

                // Deliberately do NOT create <ResourcesDir>/../tools/converter.
                File.WriteAllText(Path.Combine(AppConverterDir, "v1_converter.py"), "# stub\n");
                File.WriteAllText(Path.Combine(AppConverterDir, "v2_converter.py"), "# stub\n");
                File.WriteAllText(Path.Combine(AppConverterDir, "native_safetensors.py"), "# stub\n");
                File.WriteAllText(Path.Combine(AppConverterDir, "verify_model_dir.py"), "# stub\n");

                CkptFile = Path.Combine(ResourcesDir, "model.ckpt");
                PthFile = Path.Combine(ResourcesDir, "model.pth");
                File.WriteAllText(CkptFile, "ckpt");
                File.WriteAllText(PthFile, "pth");
            }

            public string CreateFakePython(string name, string unixBody, string windowsBody)
            {
                if (OperatingSystem.IsWindows())
                {
                    var path = Path.Combine(AppConverterDir, name + ".cmd");
                    File.WriteAllText(path, windowsBody);
                    return path;
                }
                else
                {
                    var path = Path.Combine(AppConverterDir, name + ".sh");
                    File.WriteAllText(path, unixBody);
                    File.SetUnixFileMode(
                        path,
                        UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
                    return path;
                }
            }

            public string WriteV2Model(string id)
            {
                var dir = Path.Combine(ResourcesDir, "models_v2", id);
                Directory.CreateDirectory(dir);
                File.WriteAllText(
                    Path.Combine(dir, "config.json"),
                    """{"model":{"version":"v2ProPlus"},"data":{"sampling_rate":32000}}""");
                return dir;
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
                    // 临时目录清理失败不影响测试结果
                }
            }
        }

        [Fact]
        public void GetConverterStatus_WithExternalResourcesDir_FallsBackToAppBaseDirectory()
        {
            using var env = new ExternalResourcesEnv();
            var fakePython = env.CreateFakePython("python_stub", "#!/bin/sh\nexit 0\n", "@echo off\r\nexit /b 0\r\n");
            var config = new TTSConfig
            {
                ResourcesDir = env.ResourcesDir,
                ConverterPython = fakePython
            };

            using var sdk = new AstraTtsSdk(config);
            var controller = new TtsController(sdk, new StreamSessionManager())
            {
                ConverterBaseDirectory = env.AppBaseDir
            };

            var result = controller.GetConverterStatus();
            var ok = Assert.IsType<OkObjectResult>(result);
            using var doc = JsonDocument.Parse(JsonSerializer.Serialize(ok.Value, CamelCaseOptions));
            var status = doc.RootElement;

            Assert.Equal(Path.GetFullPath(env.AppConverterDir), status.GetProperty("converterDir").GetString());
            Assert.Equal(Path.Combine(env.AppConverterDir, "v1_converter.py"), status.GetProperty("scriptPath").GetString());
            Assert.Equal(env.TemplatesDir, status.GetProperty("shellsDir").GetString());
            Assert.Equal(Path.Combine(env.AppConverterDir, "verify_model_dir.py"), status.GetProperty("verifyScript").GetString());
            Assert.True(status.GetProperty("available").GetBoolean());
            Assert.True(status.GetProperty("v1").GetProperty("available").GetBoolean());
            Assert.True(status.GetProperty("v2").GetProperty("available").GetBoolean());
            Assert.True(status.GetProperty("v5").GetProperty("available").GetBoolean());
            Assert.True(status.GetProperty("verifierAvailable").GetBoolean());
            Assert.Equal(JsonValueKind.Null, status.GetProperty("verifierError").ValueKind);
        }

        [Fact]
        public async Task ProbeConverterDeps_WithExternalResourcesDir_UsesFallbackWorkingDirectoryAndEnforcesWhitelist()
        {
            TtsController.ClearConverterDepCache();
            using var env = new ExternalResourcesEnv();
            var expectedCwd = Path.GetFullPath(env.AppConverterDir);

            // Verify WorkingDirectory equals the fallback converterDir before returning probe JSON.
            var fakePython = env.CreateFakePython(
                "probe_python",
                $"#!/bin/sh\nif [ \"$(pwd -P)\" != \"$(cd \"{expectedCwd}\" && pwd -P)\" ]; then echo \"bad cwd: $(pwd -P)\" >&2; exit 2; fi\necho '{{\"torch\":true,\"numpy\":true}}'\n",
                $"@echo off\r\nif /I not \"%CD%\"==\"{expectedCwd}\" (echo bad cwd: %CD% 1>&2 & exit /b 2)\r\necho {{\"torch\":true,\"numpy\":true}}\r\n");

            var config = new TTSConfig
            {
                ResourcesDir = env.ResourcesDir,
                ConverterPython = fakePython
            };

            try
            {
                using var sdk = new AstraTtsSdk(config);
                var controller = new TtsController(sdk, new StreamSessionManager())
                {
                    ConverterBaseDirectory = env.AppBaseDir,
                    ControllerContext = new ControllerContext { HttpContext = new DefaultHttpContext() }
                };

                var okResult = Assert.IsType<OkObjectResult>(await controller.ProbeConverterDeps(refresh: true));
                using var doc = JsonDocument.Parse(JsonSerializer.Serialize(okResult.Value, CamelCaseOptions));
                var root = doc.RootElement;
                Assert.Equal(fakePython, root.GetProperty("pythonPath").GetString());
                var modules = root.GetProperty("modules");
                Assert.True(modules.GetProperty("torch").GetBoolean());
                Assert.True(modules.GetProperty("numpy").GetBoolean());

                // Whitelist must still reject arbitrary external Python paths.
                var rejected = await controller.ProbeConverterDeps(
                    python: Path.Combine(env.Root, "evil-python"),
                    refresh: true);
                Assert.IsType<BadRequestObjectResult>(rejected);
            }
            finally
            {
                TtsController.ClearConverterDepCache();
            }
        }

        [Fact]
        public async Task ConverterRun_WithExternalResourcesDir_UsesFallbackScriptsTemplatesAndWorkingDirectory()
        {
            using var env = new ExternalResourcesEnv();
            var expectedCwd = Path.GetFullPath(env.AppConverterDir);
            var expectedScript = Path.Combine(env.AppConverterDir, "v1_converter.py");
            var expectedShells = env.TemplatesDir;

            var fakePython = env.CreateFakePython(
                "run_python",
                $"""
                #!/bin/sh
                if [ "$(pwd -P)" != "$(cd "{expectedCwd}" && pwd -P)" ]; then
                  echo "wrong cwd: $(pwd -P)" >&2
                  exit 2
                fi
                if [ "$1" != "{expectedScript}" ]; then
                  echo "wrong script: $1" >&2
                  exit 3
                fi
                case "$*" in
                  *"--shells {expectedShells}"*) ;;
                  *) echo "wrong shells: $*" >&2; exit 4 ;;
                esac
                echo "converted ok"
                exit 0
                """,
                $"""
                @echo off
                if /I not "%CD%"=="{expectedCwd}" (
                  echo wrong cwd: %CD% 1>&2
                  exit /b 2
                )
                if /I not "%~1"=="{expectedScript}" (
                  echo wrong script: %~1 1>&2
                  exit /b 3
                )
                echo converted ok
                exit /b 0
                """);

            var config = new TTSConfig
            {
                ResourcesDir = env.ResourcesDir,
                ConverterPython = fakePython
            };

            using var sdk = new AstraTtsSdk(config);
            var body = new MemoryStream();
            var http = new DefaultHttpContext();
            http.Response.Body = body;

            var controller = new TtsController(sdk, new StreamSessionManager())
            {
                ConverterBaseDirectory = env.AppBaseDir,
                ControllerContext = new ControllerContext { HttpContext = http }
            };
            var fallbackModelDir = Path.Combine(env.ResourcesDir, "models_v1", "fallback_voice");
            Directory.CreateDirectory(fallbackModelDir);
            foreach (var name in new[] { "t2s_encoder.onnx", "t2s_first_stage_decoder.onnx", "t2s_stage_decoder.onnx", "vits.onnx" })
                File.WriteAllText(Path.Combine(fallbackModelDir, name), "stub");

            await controller.ConverterRun(
                ckpt: env.CkptFile,
                pth: env.PthFile,
                avatarId: "fallback_voice",
                format: "v1");

            var sse = Encoding.UTF8.GetString(body.ToArray());
            Assert.Contains("converted ok", sse, StringComparison.Ordinal);
            Assert.Contains("\"status\":\"success\"", sse, StringComparison.Ordinal);
            Assert.DoesNotContain("\"status\":\"error\"", sse, StringComparison.Ordinal);
        }

        [Fact]
        public async Task ModelCatalogService_WithExternalResourcesDir_GetVerifierStatusAndVerifyModelAsyncSucceed()
        {
            using var env = new ExternalResourcesEnv();
            env.WriteV2Model("m1");
            var expectedCwd = Path.GetFullPath(env.AppConverterDir);
            var expectedScript = Path.Combine(env.AppConverterDir, "verify_model_dir.py");

            const string reportJson = """{"valid":true,"format":"v2","format_source":"config","errors":[],"warnings":[],"files":{"config.json":{"kind":"config","exists":true,"optional":false,"shared":false,"size":64,"errors":[],"warnings":[]}}}""";
            var fakePython = env.CreateFakePython(
                "verify_python",
                $"""
                #!/bin/sh
                if [ "$(pwd -P)" != "$(cd "{expectedCwd}" && pwd -P)" ]; then
                  echo "wrong cwd: $(pwd -P)" >&2
                  exit 2
                fi
                if [ "$1" != "{expectedScript}" ]; then
                  echo "wrong script: $1" >&2
                  exit 3
                fi
                echo '{reportJson}'
                exit 0
                """,
                $"""
                @echo off
                if /I not "%CD%"=="{expectedCwd}" (
                  echo wrong cwd: %CD% 1>&2
                  exit /b 2
                )
                if /I not "%~1"=="{expectedScript}" (
                  echo wrong script: %~1 1>&2
                  exit /b 3
                )
                echo {reportJson}
                exit /b 0
                """);

            var config = new TTSConfig
            {
                ResourcesDir = env.ResourcesDir,
                ConverterPython = fakePython
            };

            var service = new ModelCatalogService(config, cache: new ModelCatalogCache())
            {
                ConverterBaseDirectory = env.AppBaseDir
            };

            var verifierStatus = service.GetVerifierStatus();
            Assert.True(verifierStatus.Available);
            Assert.Null(verifierStatus.Error);

            var entry = await service.GetModelAsync("m1", refresh: true, CancellationToken.None);
            Assert.NotNull(entry);
            Assert.True(entry!.ValidationAvailable);
            Assert.True(entry.Valid);
            Assert.Equal("v2", entry.Format);
            Assert.Null(entry.ValidationError);
        }

        [Fact]
        public async Task ModelCatalogService_SanitizeMessage_RedactsFallbackConverterPathToToolsConverter()
        {
            using var env = new ExternalResourcesEnv();
            env.WriteV2Model("broken");
            var fallbackScriptPath = Path.Combine(env.AppConverterDir, "verify_model_dir.py");

            var config = new TTSConfig { ResourcesDir = env.ResourcesDir };
            var service = new ModelCatalogService(
                config,
                verifier: (_, _) => Task.FromResult(new ModelVerificationResult
                {
                    Valid = false,
                    Format = "v2",
                    ValidationAvailable = true,
                    ValidationError = $"Runner failed in {fallbackScriptPath}",
                    Errors = new[] { $"Script {fallbackScriptPath} reported invalid header" },
                    Warnings = new[] { $"Loaded helper from {env.AppConverterDir}" }
                }),
                cache: new ModelCatalogCache())
            {
                ConverterBaseDirectory = env.AppBaseDir
            };

            var entry = await service.GetModelAsync("broken", refresh: true, CancellationToken.None);

            Assert.NotNull(entry);
            Assert.False(entry!.Valid);
            Assert.Equal("Runner failed in tools/converter/verify_model_dir.py", entry.ValidationError);
            Assert.Contains("Script tools/converter/verify_model_dir.py reported invalid header", entry.Errors);
            Assert.Contains("Loaded helper from tools/converter", entry.Warnings);

            var normalizedAppBase = env.AppBaseDir.Replace('\\', '/');
            Assert.DoesNotContain(normalizedAppBase, entry.ValidationError!, StringComparison.OrdinalIgnoreCase);
            Assert.All(entry.Errors, e => Assert.DoesNotContain(normalizedAppBase, e, StringComparison.OrdinalIgnoreCase));
            Assert.All(entry.Warnings, w => Assert.DoesNotContain(normalizedAppBase, w, StringComparison.OrdinalIgnoreCase));
        }
    }
}

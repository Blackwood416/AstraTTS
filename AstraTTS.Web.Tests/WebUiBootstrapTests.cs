using System.Diagnostics;
using System.Net;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class WebUiBootstrapTests
    {
        private static string FindRepoRoot()
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir != null)
            {
                if (File.Exists(Path.Combine(dir.FullName, "AstraTTS.sln")))
                {
                    return dir.FullName;
                }
                dir = dir.Parent;
            }

            throw new InvalidOperationException("Could not locate repository root containing AstraTTS.sln.");
        }

        private static bool IsNodeAvailable()
        {
            try
            {
                using var proc = Process.Start(new ProcessStartInfo
                {
                    FileName = "node",
                    Arguments = "--version",
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                });
                if (proc == null) return false;
                proc.WaitForExit(5000);
                return proc.ExitCode == 0;
            }
            catch
            {
                return false;
            }
        }

        private static AdminAuthorizationFailure GetGuardFailure(
            bool enableAdminEndpoints,
            string? adminApiKey,
            IPAddress? remoteIp = null,
            Action<HttpRequest>? configureRequest = null)
        {
            using var sdk = new AstraTtsSdk(new TTSConfig
            {
                EnableAdminEndpoints = enableAdminEndpoints,
                AdminApiKey = adminApiKey
            });
            var guard = new AdminEndpointGuard(sdk, NullLogger<AdminEndpointGuard>.Instance);
            var ctx = new DefaultHttpContext();
            ctx.Connection.RemoteIpAddress = remoteIp;
            configureRequest?.Invoke(ctx.Request);

            var failure = guard.Authorize(ctx);
            Assert.NotNull(failure);
            return failure!.Value;
        }

        [SkippableFact]
        public void WebUi_PublicBootstrap_And_Remote403Classification_PassInNode()
        {
            Skip.IfNot(IsNodeAvailable(), "Node.js is required to execute WebUI JavaScript regression tests.");

            var nonLoopback = GetGuardFailure(
                enableAdminEndpoints: true,
                adminApiKey: null,
                remoteIp: IPAddress.Parse("203.0.113.10"));
            Assert.Equal(StatusCodes.Status403Forbidden, nonLoopback.StatusCode);

            var disabled = GetGuardFailure(
                enableAdminEndpoints: false,
                adminApiKey: null,
                remoteIp: IPAddress.Loopback);
            Assert.Equal(StatusCodes.Status403Forbidden, disabled.StatusCode);

            var missingKey = GetGuardFailure(
                enableAdminEndpoints: true,
                adminApiKey: "secret",
                remoteIp: IPAddress.Loopback);
            Assert.Equal(StatusCodes.Status401Unauthorized, missingKey.StatusCode);

            var invalidKey = GetGuardFailure(
                enableAdminEndpoints: true,
                adminApiKey: "secret",
                remoteIp: IPAddress.Loopback,
                configureRequest: r => r.Headers["X-Admin-Key"] = "wrong");
            Assert.Equal(StatusCodes.Status403Forbidden, invalidKey.StatusCode);

            var repoRoot = FindRepoRoot();
            var jsDir = Path.Combine(repoRoot, "AstraTTS.Web", "wwwroot", "js");
            var scriptPath = Path.Combine(repoRoot, "AstraTTS.Web.Tests", "Scripts", "webui-bootstrap.test.mjs");
            Assert.True(File.Exists(scriptPath), $"Expected test script at {scriptPath}");

            var guardMessagesJson = JsonSerializer.Serialize(new
            {
                nonLoopback403 = nonLoopback.Message,
                disabled403 = disabled.Message,
                missingKey401 = missingKey.Message,
                invalidKey403 = invalidKey.Message
            });

            var psi = new ProcessStartInfo
            {
                FileName = "node",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            psi.ArgumentList.Add(scriptPath);
            psi.ArgumentList.Add(jsDir);
            psi.ArgumentList.Add(guardMessagesJson);

            using var proc = Process.Start(psi);
            Assert.NotNull(proc);
            var stdout = proc!.StandardOutput.ReadToEnd();
            var stderr = proc.StandardError.ReadToEnd();
            Assert.True(proc.WaitForExit(15000), "Node.js WebUI test script timed out.");
            Assert.True(
                proc.ExitCode == 0,
                $"Node.js WebUI test script failed (exit {proc.ExitCode}).\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}");
            Assert.Contains("ALL WEBUI BOOTSTRAP TESTS PASSED", stdout, StringComparison.Ordinal);
        }
    }
}

using System.Net;
using System.Text.RegularExpressions;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class WebUiSecurityTests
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

        [Theory]
        [InlineData("/")]
        [InlineData("/index.html")]
        [InlineData("/js/core.js")]
        [InlineData("/css/style.css")]
        [InlineData("/scalar-other")]
        public async Task CspMiddleware_SetsStrictPolicy_OnWebUiPaths(string path)
        {
            bool nextCalled = false;
            var middleware = new WebUiCspMiddleware(_ =>
            {
                nextCalled = true;
                return Task.CompletedTask;
            });

            var context = new DefaultHttpContext();
            context.Request.Path = path;

            await middleware.InvokeAsync(context);

            Assert.True(nextCalled);
            Assert.True(context.Response.Headers.TryGetValue(WebUiCspMiddleware.ContentSecurityPolicyHeader, out var headerValues));
            var csp = headerValues.ToString();
            Assert.Equal(WebUiCspMiddleware.Policy, csp);
            Assert.Contains("default-src 'self'", csp);
            Assert.Contains("script-src 'self'", csp);
            Assert.Contains("object-src 'none'", csp);
            Assert.Contains("base-uri 'self'", csp);
            Assert.Contains("frame-ancestors 'none'", csp);
            Assert.Contains("connect-src 'self'", csp);
            Assert.Contains("media-src 'self' blob:", csp);
            Assert.Contains("img-src 'self' data: blob:", csp);
            Assert.Contains("style-src 'self' 'unsafe-inline' https://fonts.googleapis.com", csp);
            Assert.Contains("font-src 'self' https://fonts.gstatic.com", csp);
        }

        [Theory]
        [InlineData("/scalar")]
        [InlineData("/scalar/")]
        [InlineData("/scalar/v1")]
        [InlineData("/SCALAR/v1")]
        public async Task CspMiddleware_SkipsScalarRoutes(string path)
        {
            bool nextCalled = false;
            var middleware = new WebUiCspMiddleware(_ =>
            {
                nextCalled = true;
                return Task.CompletedTask;
            });

            var context = new DefaultHttpContext();
            context.Request.Path = path;

            await middleware.InvokeAsync(context);

            Assert.True(nextCalled);
            Assert.False(context.Response.Headers.ContainsKey(WebUiCspMiddleware.ContentSecurityPolicyHeader));
        }

        [Fact]
        public void Program_RegistersCspMiddleware_BeforeStaticFiles()
        {
            var programPath = Path.Combine(FindRepoRoot(), "AstraTTS.Web", "Program.cs");
            var content = File.ReadAllText(programPath);

            var cspIdx = content.IndexOf("UseMiddleware<AstraTTS.Web.Middleware.WebUiCspMiddleware>", StringComparison.Ordinal);
            var defaultFilesIdx = content.IndexOf("app.UseDefaultFiles()", StringComparison.Ordinal);
            var staticFilesIdx = content.IndexOf("app.UseStaticFiles()", StringComparison.Ordinal);

            Assert.True(cspIdx >= 0, "Program.cs must register WebUiCspMiddleware.");
            Assert.True(defaultFilesIdx > cspIdx, "WebUiCspMiddleware must be registered before UseDefaultFiles().");
            Assert.True(staticFilesIdx > cspIdx, "WebUiCspMiddleware must be registered before UseStaticFiles().");
        }

        [Fact]
        public void WebUiScripts_DoNotUseInnerHtml()
        {
            var jsDir = Path.Combine(FindRepoRoot(), "AstraTTS.Web", "wwwroot", "js");
            Assert.True(Directory.Exists(jsDir), $"Expected WebUI js directory at {jsDir}");

            var jsFiles = Directory.GetFiles(jsDir, "*.js", SearchOption.AllDirectories);
            Assert.NotEmpty(jsFiles);

            var violations = new List<string>();
            foreach (var file in jsFiles)
            {
                var lines = File.ReadAllLines(file);
                for (int i = 0; i < lines.Length; i++)
                {
                    if (lines[i].Contains("innerHTML", StringComparison.Ordinal))
                    {
                        violations.Add($"{Path.GetFileName(file)}:{i + 1}: {lines[i].Trim()}");
                    }
                }
            }

            Assert.True(violations.Count == 0, "Found forbidden innerHTML usage in WebUI scripts:\n" + string.Join('\n', violations));
        }

        [Fact]
        public void WebUiIndexHtml_DoesNotContainInlineEventHandlers()
        {
            var indexPath = Path.Combine(FindRepoRoot(), "AstraTTS.Web", "wwwroot", "index.html");
            Assert.True(File.Exists(indexPath), $"Expected WebUI index.html at {indexPath}");

            var html = File.ReadAllText(indexPath);
            var inlineHandlerRegex = new Regex(@"<[^>]*\s(on[a-z]+\s*=)", RegexOptions.IgnoreCase);
            var matches = inlineHandlerRegex.Matches(html);

            Assert.True(
                matches.Count == 0,
                "Found forbidden inline event handler attribute(s) in index.html: " +
                string.Join(", ", matches.Select(m => m.Groups[1].Value)));
        }

        private static string? EvaluateClassifyAdminAuthFailure(int statusCode, string responseBody)
        {
            var coreJsPath = Path.Combine(FindRepoRoot(), "AstraTTS.Web", "wwwroot", "js", "core.js");
            Assert.True(File.Exists(coreJsPath), $"Expected WebUI core.js at {coreJsPath}");

            var content = File.ReadAllText(coreJsPath);
            var fnMatch = Regex.Match(
                content,
                @"async\s+classifyAdminAuthFailure\s*\(\s*response\s*\)\s*\{(?<body>.*?)\n\s*\},",
                RegexOptions.Singleline);
            Assert.True(fnMatch.Success, "Could not locate classifyAdminAuthFailure(response) in core.js.");

            var fnBody = fnMatch.Groups["body"].Value;

            if (statusCode == StatusCodes.Status401Unauthorized)
            {
                var m401 = Regex.Match(
                    fnBody,
                    @"if\s*\(\s*response\.status\s*===\s*401\s*\)\s*\{\s*return\s*'(?<msg>[^']+)'",
                    RegexOptions.Singleline);
                Assert.True(m401.Success, "Expected 401 branch in classifyAdminAuthFailure.");
                return m401.Groups["msg"].Value;
            }

            if (statusCode != StatusCodes.Status403Forbidden)
            {
                return null;
            }

            var branchMatches = Regex.Matches(
                fnBody,
                @"if\s*\((?<cond>[^\r\n]*\.test\(text\)[^\r\n]*)\)\s*\{\s*return\s*'(?<msg>[^']+)'",
                RegexOptions.Singleline);
            Assert.True(branchMatches.Count >= 3, "Expected at least 3 403 classification branches in classifyAdminAuthFailure.");

            foreach (Match branch in branchMatches)
            {
                var condition = branch.Groups["cond"].Value;
                var regexLiterals = Regex.Matches(condition, @"/(?<pattern>(?:\\/|[^/])+)/(?<flags>[a-z]*)\.test\(\s*text\s*\)");
                Assert.NotEmpty(regexLiterals);

                foreach (Match lit in regexLiterals)
                {
                    var options = lit.Groups["flags"].Value.Contains('i')
                        ? RegexOptions.IgnoreCase
                        : RegexOptions.None;
                    if (Regex.IsMatch(responseBody, lit.Groups["pattern"].Value, options))
                    {
                        return branch.Groups["msg"].Value;
                    }
                }
            }

            return null;
        }

        private static AdminAuthorizationFailure AuthorizeWithGuard(
            bool enableAdminEndpoints,
            string? adminApiKey,
            IPAddress? remoteIp = null,
            Action<HttpRequest>? configureRequest = null)
        {
            var config = new TTSConfig
            {
                EnableAdminEndpoints = enableAdminEndpoints,
                AdminApiKey = adminApiKey
            };
            using var sdk = new AstraTtsSdk(config);
            var guard = new AdminEndpointGuard(sdk, NullLogger<AdminEndpointGuard>.Instance);
            var context = new DefaultHttpContext();
            context.Connection.RemoteIpAddress = remoteIp;
            configureRequest?.Invoke(context.Request);

            var failure = guard.Authorize(context);
            Assert.NotNull(failure);
            return failure!.Value;
        }

        [Fact]
        public void ClassifyAdminAuthFailure_ClassifiesNonLoopbackAndProxy403_FromAdminEndpointGuard()
        {
            var nonLoopbackFailure = AuthorizeWithGuard(
                enableAdminEndpoints: true,
                adminApiKey: null,
                remoteIp: IPAddress.Parse("172.17.0.1"));
            Assert.Equal(StatusCodes.Status403Forbidden, nonLoopbackFailure.StatusCode);

            var nonLoopbackMessage = EvaluateClassifyAdminAuthFailure(
                nonLoopbackFailure.StatusCode,
                nonLoopbackFailure.Message);
            Assert.NotNull(nonLoopbackMessage);
            Assert.Contains("AdminApiKey", nonLoopbackMessage);
            Assert.Contains(TTSConfig.AdminApiKeyEnvVar, nonLoopbackMessage);

            var proxyFailure = AuthorizeWithGuard(
                enableAdminEndpoints: true,
                adminApiKey: null,
                remoteIp: IPAddress.Loopback,
                configureRequest: req => req.Headers["X-Forwarded-For"] = "192.168.1.50");
            Assert.Equal(StatusCodes.Status403Forbidden, proxyFailure.StatusCode);

            var proxyMessage = EvaluateClassifyAdminAuthFailure(
                proxyFailure.StatusCode,
                proxyFailure.Message);
            Assert.Equal(nonLoopbackMessage, proxyMessage);
        }

        [Fact]
        public void ClassifyAdminAuthFailure_Preserves401InvalidKeyAndDisabled403Handling()
        {
            var missingKeyFailure = AuthorizeWithGuard(
                enableAdminEndpoints: true,
                adminApiKey: "secret-key",
                remoteIp: IPAddress.Loopback);
            Assert.Equal(StatusCodes.Status401Unauthorized, missingKeyFailure.StatusCode);
            var missingKeyMessage = EvaluateClassifyAdminAuthFailure(
                missingKeyFailure.StatusCode,
                missingKeyFailure.Message);
            Assert.NotNull(missingKeyMessage);
            Assert.Contains("AdminApiKey", missingKeyMessage);

            var invalidKeyFailure = AuthorizeWithGuard(
                enableAdminEndpoints: true,
                adminApiKey: "secret-key",
                remoteIp: IPAddress.Loopback,
                configureRequest: req => req.Headers["X-Admin-Key"] = "wrong-key");
            Assert.Equal(StatusCodes.Status403Forbidden, invalidKeyFailure.StatusCode);
            var invalidKeyMessage = EvaluateClassifyAdminAuthFailure(
                invalidKeyFailure.StatusCode,
                invalidKeyFailure.Message);
            Assert.NotNull(invalidKeyMessage);
            Assert.Contains("无效", invalidKeyMessage);

            var disabledFailure = AuthorizeWithGuard(
                enableAdminEndpoints: false,
                adminApiKey: "secret-key",
                remoteIp: IPAddress.Loopback);
            Assert.Equal(StatusCodes.Status403Forbidden, disabledFailure.StatusCode);
            var disabledMessage = EvaluateClassifyAdminAuthFailure(
                disabledFailure.StatusCode,
                disabledFailure.Message);
            Assert.NotNull(disabledMessage);
            Assert.Contains("EnableAdminEndpoints=false", disabledMessage);
        }

        [Theory]
        [InlineData(StatusCodes.Status403Forbidden, "Path '/etc/passwd' is outside AllowedBrowseRoots.")]
        [InlineData(StatusCodes.Status403Forbidden, "Forbidden")]
        [InlineData(StatusCodes.Status500InternalServerError, "Internal Server Error")]
        public void ClassifyAdminAuthFailure_ReturnsNull_ForUnrelated403AndNonAuthErrors(int statusCode, string body)
        {
            var message = EvaluateClassifyAdminAuthFailure(statusCode, body);
            Assert.Null(message);
        }

        [Fact]
        public void ClassifyAdminAuthFailure_ClassifiesTtsApiKeyGuard_401AndNonLoopback403()
        {
            using var sdkWithKey = new AstraTtsSdk(new TTSConfig { TtsApiKey = "tts-secret" });
            var guardWithKey = new TtsApiKeyGuard(sdkWithKey, NullLogger<TtsApiKeyGuard>.Instance);
            var ctx401 = new DefaultHttpContext();
            ctx401.Connection.RemoteIpAddress = IPAddress.Loopback;
            var failure401 = guardWithKey.Authorize(ctx401);
            Assert.NotNull(failure401);
            Assert.Equal(StatusCodes.Status401Unauthorized, failure401!.Value.StatusCode);

            var msg401 = EvaluateClassifyAdminAuthFailure(failure401.Value.StatusCode, failure401.Value.Message);
            Assert.NotNull(msg401);
            Assert.Contains("API Key", msg401);
            Assert.Contains("TtsApiKey", msg401);

            using var sdkNoKey = new AstraTtsSdk(new TTSConfig());
            var guardNoKey = new TtsApiKeyGuard(sdkNoKey, NullLogger<TtsApiKeyGuard>.Instance);
            var ctx403 = new DefaultHttpContext();
            ctx403.Connection.RemoteIpAddress = IPAddress.Parse("203.0.113.10");
            var failure403 = guardNoKey.Authorize(ctx403);
            Assert.NotNull(failure403);
            Assert.Equal(StatusCodes.Status403Forbidden, failure403!.Value.StatusCode);

            var msg403 = EvaluateClassifyAdminAuthFailure(failure403.Value.StatusCode, failure403.Value.Message);
            Assert.NotNull(msg403);
            Assert.Contains("TtsApiKey", msg403);
        }
    }
}

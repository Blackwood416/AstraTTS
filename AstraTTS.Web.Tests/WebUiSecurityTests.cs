using System.Text.RegularExpressions;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.Http;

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
    }
}

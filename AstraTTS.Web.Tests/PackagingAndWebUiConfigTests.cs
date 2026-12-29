using System.Text.RegularExpressions;

namespace AstraTTS.Web.Tests
{
    public class PackagingAndWebUiConfigTests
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

        [Fact]
        public void PublishScripts_CopyOnlyConverterTools_AndExcludeSeedEval()
        {
            var root = FindRepoRoot();
            var publishPs1 = File.ReadAllText(Path.Combine(root, "publish.ps1"));

            Assert.Contains("tools/converter", publishPs1);
            Assert.Contains("seed_eval", publishPs1);
            Assert.DoesNotMatch(
                new Regex(@"Copy-Item\s+-Path\s+[""']?tools[""']?\s+-Destination", RegexOptions.IgnoreCase),
                publishPs1);
            Assert.DoesNotMatch(
                new Regex(@"Copy-Item[^\r\n]*-Path\s+[""']?tools[\\/]?[""']?[^\r\n]*-Recurse", RegexOptions.IgnoreCase),
                publishPs1);

            foreach (var scriptName in new[] { "publish-linux.sh", "publish-mac.sh" })
            {
                var scriptPath = Path.Combine(root, scriptName);
                Assert.True(File.Exists(scriptPath), $"Expected publish script at {scriptPath}");
                var content = File.ReadAllText(scriptPath);
                Assert.Contains("tools/converter", content);
                Assert.DoesNotMatch(
                    new Regex(@"cp\s+-r\s+[""']?tools[""']?(?:\s|$)", RegexOptions.Multiline),
                    content);
            }
        }

        [Fact]
        public void WebUiConfigHtml_HasAccurateOnnxTitle_AndV2AcceleratorControls()
        {
            var html = File.ReadAllText(Path.Combine(FindRepoRoot(), "AstraTTS.Web", "wwwroot", "index.html"));

            Assert.Contains("<h3>V1 兼容与线程优化（ONNX）</h3>", html);
            Assert.DoesNotContain("<h3>ONNX线程优化</h3>", html);

            var acceleratorSelect = Regex.Match(
                html,
                @"<select\s+name=""V2Accelerator"">(?<body>.*?)</select>",
                RegexOptions.Singleline);
            Assert.True(acceleratorSelect.Success, "Expected a <select name=\"V2Accelerator\"> control.");
            var acceleratorBody = acceleratorSelect.Groups["body"].Value;
            Assert.Contains("value=\"cpu\"", acceleratorBody);
            Assert.Contains("value=\"auto\"", acceleratorBody);
            Assert.Contains("value=\"vulkan\"", acceleratorBody);

            var precisionSelect = Regex.Match(
                html,
                @"<select\s+name=""VulkanPrecision"">(?<body>.*?)</select>",
                RegexOptions.Singleline);
            Assert.True(precisionSelect.Success, "Expected a <select name=\"VulkanPrecision\"> control.");
            var precisionBody = precisionSelect.Groups["body"].Value;
            Assert.Contains("value=\"f32\"", precisionBody);
            Assert.Contains("value=\"fp16\"", precisionBody);
            Assert.Contains("value=\"auto\"", precisionBody);

            Assert.Matches(
                new Regex(@"<input[^>]*name=""VulkanFallbackToCpu""[^>]*checked", RegexOptions.IgnoreCase),
                html);
            Assert.Contains("默认 cpu 保持兼容", html);
        }
    }
}

using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    public class BrowseFileSystemTests
    {
        private static readonly JsonSerializerOptions CamelCaseOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        private static JsonElement SerializeOk(IActionResult result)
        {
            var ok = Assert.IsType<OkObjectResult>(result);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            return doc.RootElement.Clone();
        }

        [Fact]
        public void BrowseFileSystem_WithAllowedBrowseRoots_ReturnsOnlyExistingRootsAsDrivesAndCanonicalFullPaths()
        {
            var tempBase = Path.Combine(Path.GetTempPath(), "astratts-browse-" + Guid.NewGuid().ToString("N"));
            var rootA = Path.Combine(tempBase, "rootA");
            var rootB = Path.Combine(tempBase, "rootB");
            var missingRoot = Path.Combine(tempBase, "missingRoot");
            var subDir = Path.Combine(rootA, "models");
            var modelFile = Path.Combine(subDir, "test.pth");
            var outsideDir = Path.Combine(tempBase, "outside");

            Directory.CreateDirectory(subDir);
            Directory.CreateDirectory(rootB);
            Directory.CreateDirectory(outsideDir);
            File.WriteAllText(modelFile, "weights");

            try
            {
                var config = new TTSConfig
                {
                    AllowedBrowseRoots = new List<string> { rootA, missingRoot, rootB }
                };
                using var sdk = new AstraTtsSdk(config);
                var controller = new TtsController(sdk, new StreamSessionManager());

                // 1. Default browse lands on first existing allowed root, parent is null, drives only list existing allowed roots.
                var rootData = SerializeOk(controller.BrowseFileSystem(path: null, pattern: null));
                var expectedRootA = Path.TrimEndingDirectorySeparator(Path.GetFullPath(rootA));
                var expectedRootB = Path.TrimEndingDirectorySeparator(Path.GetFullPath(rootB));

                Assert.Equal(expectedRootA, Path.TrimEndingDirectorySeparator(rootData.GetProperty("current").GetString()!));
                Assert.Equal(JsonValueKind.Null, rootData.GetProperty("parent").ValueKind);

                var drives = rootData.GetProperty("drives").EnumerateArray().Select(e => e.GetString()).ToArray();
                Assert.Equal(new[] { expectedRootA, expectedRootB }, drives);

                var rootEntries = rootData.GetProperty("entries").EnumerateArray().ToArray();
                var modelsEntry = Assert.Single(rootEntries);
                Assert.Equal("models", modelsEntry.GetProperty("name").GetString());
                Assert.True(modelsEntry.GetProperty("isDir").GetBoolean());
                Assert.Equal(Path.GetFullPath(subDir), modelsEntry.GetProperty("fullPath").GetString());

                // 2. Browsing into subdirectory sets parent to allowed root and returns canonical fullPath for file entries.
                var subData = SerializeOk(controller.BrowseFileSystem(path: subDir, pattern: "*.pth"));
                Assert.Equal(expectedRootA, Path.TrimEndingDirectorySeparator(subData.GetProperty("parent").GetString()!));

                var fileEntry = Assert.Single(subData.GetProperty("entries").EnumerateArray());
                Assert.Equal("test.pth", fileEntry.GetProperty("name").GetString());
                Assert.False(fileEntry.GetProperty("isDir").GetBoolean());
                Assert.Equal(Path.GetFullPath(modelFile), fileEntry.GetProperty("fullPath").GetString());

                // 3. Browsing outside allowed roots returns 403.
                var forbidden = Assert.IsType<ObjectResult>(controller.BrowseFileSystem(path: outsideDir, pattern: null));
                Assert.Equal(403, forbidden.StatusCode);
            }
            finally
            {
                try
                {
                    if (Directory.Exists(tempBase))
                        Directory.Delete(tempBase, recursive: true);
                }
                catch
                {
                    // best effort cleanup
                }
            }
        }

        [Fact]
        public void BrowseFileSystem_WithoutAllowedRoots_FiltersDrivesByPlatform()
        {
            var tempDir = Path.Combine(Path.GetTempPath(), "astratts-browse-open-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);

            try
            {
                var config = new TTSConfig { AllowedBrowseRoots = new List<string>() };
                using var sdk = new AstraTtsSdk(config);
                var controller = new TtsController(sdk, new StreamSessionManager());

                var data = SerializeOk(controller.BrowseFileSystem(path: tempDir, pattern: null));
                var drives = data.GetProperty("drives").EnumerateArray().Select(e => e.GetString()).ToArray();

                if (!OperatingSystem.IsWindows())
                {
                    Assert.Equal(new[] { "/" }, drives);
                }
                else
                {
                    Assert.NotEmpty(drives);
                    Assert.DoesNotContain(drives, d => string.IsNullOrWhiteSpace(d));
                }
            }
            finally
            {
                try
                {
                    if (Directory.Exists(tempDir))
                        Directory.Delete(tempDir, recursive: true);
                }
                catch
                {
                    // best effort cleanup
                }
            }
        }

        [Fact]
        public void BrowseFileSystem_NonExistentDirectory_ReturnsBadRequest()
        {
            var missingDir = Path.Combine(Path.GetTempPath(), "astratts-missing-" + Guid.NewGuid().ToString("N"));
            var config = new TTSConfig { AllowedBrowseRoots = new List<string>() };
            using var sdk = new AstraTtsSdk(config);
            var controller = new TtsController(sdk, new StreamSessionManager());

            var result = Assert.IsType<BadRequestObjectResult>(controller.BrowseFileSystem(path: missingDir, pattern: null));
            Assert.Equal(400, result.StatusCode);
        }
    }
}

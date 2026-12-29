using AstraTTS.Web.Services;

namespace AstraTTS.Web.Tests
{
    public class ConverterDirectoryResolverTests
    {
        private static string CreateTempDir(string prefix)
        {
            var dir = Path.Combine(Path.GetTempPath(), prefix + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(dir);
            return dir;
        }

        private static void TryDelete(string path)
        {
            try
            {
                if (Directory.Exists(path))
                    Directory.Delete(path, recursive: true);
            }
            catch
            {
                // 临时目录清理失败不影响测试结果
            }
        }

        [Fact]
        public void Resolve_WhenSiblingExists_PrefersSiblingOverBaseDirectory()
        {
            var root = CreateTempDir("astratts-resolver-sibling-");
            try
            {
                var resourcesDir = Path.Combine(root, "workspace", "resources");
                var siblingConverterDir = Path.Combine(root, "workspace", "tools", "converter");
                var appBaseDir = Path.Combine(root, "app");
                var appConverterDir = Path.Combine(appBaseDir, "tools", "converter");

                Directory.CreateDirectory(resourcesDir);
                Directory.CreateDirectory(siblingConverterDir);
                Directory.CreateDirectory(appConverterDir);

                var resolved = ConverterDirectoryResolver.Resolve(resourcesDir, appBaseDir);

                Assert.Equal(Path.GetFullPath(siblingConverterDir), resolved);
            }
            finally
            {
                TryDelete(root);
            }
        }

        [Fact]
        public void Resolve_WhenSiblingMissingAndBaseDirectoryExists_FallsBackToBaseDirectory()
        {
            var root = CreateTempDir("astratts-resolver-fallback-");
            try
            {
                var resourcesDir = Path.Combine(root, "mnt", "models");
                var appBaseDir = Path.Combine(root, "app");
                var appConverterDir = Path.Combine(appBaseDir, "tools", "converter");

                Directory.CreateDirectory(resourcesDir);
                Directory.CreateDirectory(appConverterDir);

                var resolved = ConverterDirectoryResolver.Resolve(resourcesDir, appBaseDir);

                Assert.Equal(Path.GetFullPath(appConverterDir), resolved);
            }
            finally
            {
                TryDelete(root);
            }
        }

        [Fact]
        public void Resolve_WhenNeitherDirectoryExists_ReturnsDeterministicSiblingPath()
        {
            var root = CreateTempDir("astratts-resolver-missing-");
            try
            {
                var resourcesDir = Path.Combine(root, "mnt", "models");
                var appBaseDir = Path.Combine(root, "app");
                Directory.CreateDirectory(resourcesDir);
                Directory.CreateDirectory(appBaseDir);

                var resolved = ConverterDirectoryResolver.Resolve(resourcesDir, appBaseDir);

                var expectedSibling = Path.GetFullPath(Path.Combine(resourcesDir, "..", "tools", "converter"));
                Assert.Equal(expectedSibling, resolved);
                Assert.False(Directory.Exists(resolved));
            }
            finally
            {
                TryDelete(root);
            }
        }

        [Fact]
        public void Resolve_WithTrailingSeparators_ResolvesSiblingAndFallbackCleanly()
        {
            var root = CreateTempDir("astratts-resolver-sep-");
            try
            {
                var resourcesDir = Path.Combine(root, "mnt", "models") + Path.DirectorySeparatorChar;
                var appBaseDir = Path.Combine(root, "app") + Path.DirectorySeparatorChar;
                var appConverterDir = Path.Combine(appBaseDir, "tools", "converter");

                Directory.CreateDirectory(resourcesDir);
                Directory.CreateDirectory(appConverterDir);

                var resolvedFallback = ConverterDirectoryResolver.Resolve(resourcesDir, appBaseDir);
                Assert.Equal(Path.GetFullPath(appConverterDir), resolvedFallback);

                var siblingConverterDir = Path.Combine(root, "mnt", "tools", "converter");
                Directory.CreateDirectory(siblingConverterDir);

                var resolvedSibling = ConverterDirectoryResolver.Resolve(resourcesDir, appBaseDir);
                Assert.Equal(Path.GetFullPath(siblingConverterDir), resolvedSibling);
            }
            finally
            {
                TryDelete(root);
            }
        }

        [Fact]
        public void Resolve_WhenResourcesDirIsEmpty_FallsBackToBaseDirectory()
        {
            var root = CreateTempDir("astratts-resolver-empty-");
            try
            {
                var appBaseDir = Path.Combine(root, "app");
                var appConverterDir = Path.Combine(appBaseDir, "tools", "converter");
                Directory.CreateDirectory(appConverterDir);

                var resolved = ConverterDirectoryResolver.Resolve(string.Empty, appBaseDir);

                Assert.Equal(Path.GetFullPath(appConverterDir), resolved);
            }
            finally
            {
                TryDelete(root);
            }
        }

        [Fact]
        public void Resolve_WhenBaseDirectoryOmitted_ReturnsFullPathEndingWithToolsConverter()
        {
            var root = CreateTempDir("astratts-resolver-default-");
            try
            {
                var resourcesDir = Path.Combine(root, "mnt", "models");
                Directory.CreateDirectory(resourcesDir);

                var resolved = ConverterDirectoryResolver.Resolve(resourcesDir);

                Assert.True(Path.IsPathRooted(resolved));
                var normalized = resolved.Replace('\\', '/');
                Assert.EndsWith("/tools/converter", normalized, StringComparison.Ordinal);
            }
            finally
            {
                TryDelete(root);
            }
        }
    }
}

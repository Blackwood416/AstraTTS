using AstraTTS.Web.Services;

namespace AstraTTS.Web.Tests
{
    public class WebInputValidationTests
    {
        [Theory]
        [InlineData("default")]
        [InlineData("abc_123-X.Y")]
        [InlineData("A")]
        [InlineData("avatar.1")]
        public void IsValidResourceId_AllowsSafeIds(string id)
        {
            Assert.True(WebInputValidation.IsValidResourceId(id));
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData(".")]
        [InlineData("..")]
        [InlineData("a..b")]
        [InlineData("../x")]
        [InlineData("a/b")]
        [InlineData("a\\b")]
        [InlineData("a b")]
        [InlineData("中文")]
        [InlineData("a\0b")]
        public void IsValidResourceId_RejectsUnsafeIds(string? id)
        {
            Assert.False(WebInputValidation.IsValidResourceId(id));
        }

        [Fact]
        public void IsValidResourceId_RejectsTooLongId()
        {
            var max = new string('a', WebInputValidation.MaxResourceIdLength);
            var tooLong = new string('a', WebInputValidation.MaxResourceIdLength + 1);

            Assert.True(WebInputValidation.IsValidResourceId(max));
            Assert.False(WebInputValidation.IsValidResourceId(tooLong));
        }

        [Fact]
        public void IsPathWithinRoot_AcceptsRootAndChildren()
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-web-tests-" + Guid.NewGuid().ToString("N"));
            var child = Path.Combine(root, "sub", "file.txt");

            Assert.True(WebInputValidation.IsPathWithinRoot(root, root));
            Assert.True(WebInputValidation.IsPathWithinRoot(child, root));
            Assert.True(WebInputValidation.IsPathWithinRoot(child, root + Path.DirectorySeparatorChar));
        }

        [Fact]
        public void IsPathWithinRoot_RejectsSiblingPrefixAndTraversal()
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-web-tests-" + Guid.NewGuid().ToString("N"));
            var sibling = root + "_evil";
            var siblingFile = Path.Combine(sibling, "file.txt");
            var traversal = Path.Combine(root, "..", "outside", "file.txt");

            Assert.False(WebInputValidation.IsPathWithinRoot(siblingFile, root));
            Assert.False(WebInputValidation.IsPathWithinRoot(traversal, root));
        }

        [SkippableFact]
        public void IsPathWithinRoot_RejectsSymlinkEscapingRoot()
        {
            var baseDir = Path.Combine(Path.GetTempPath(), "astratts-web-tests-" + Guid.NewGuid().ToString("N"));
            var root = Path.Combine(baseDir, "root");
            var outside = Path.Combine(baseDir, "outside");
            Directory.CreateDirectory(root);
            Directory.CreateDirectory(outside);
            File.WriteAllText(Path.Combine(outside, "secret.txt"), "x");
            string link = Path.Combine(root, "escape");
            try
            {
                try
                {
                    Directory.CreateSymbolicLink(link, outside);
                }
                catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
                {
                    Skip.If(true, $"无符号链接权限的环境跳过: {ex.Message}");
                }

                Assert.False(WebInputValidation.IsPathWithinRoot(Path.Combine(link, "secret.txt"), root));
                Assert.True(WebInputValidation.IsPathWithinRoot(Path.Combine(root, "ok.txt"), root));
            }
            finally
            {
                try
                {
                    if (Directory.Exists(link)) Directory.Delete(link);
                    if (Directory.Exists(baseDir)) Directory.Delete(baseDir, recursive: true);
                }
                catch
                {
                    // best effort cleanup
                }
            }
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   ")]
        public void IsPathWithinRoot_RejectsEmptyValues(string? value)
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-web-tests");
            Assert.False(WebInputValidation.IsPathWithinRoot(value, root));
            Assert.False(WebInputValidation.IsPathWithinRoot(root, value));
        }

        [Fact]
        public void IsSamePath_MatchesNormalizedAndRelativePaths_AndRejectsDifferentPaths()
        {
            var baseDir = Path.Combine(Path.GetTempPath(), "astratts-samepath-tests-" + Guid.NewGuid().ToString("N"));
            var target = Path.Combine(baseDir, "models_v2", "default");
            var withTrailing = target + Path.DirectorySeparatorChar;
            var withRelative = Path.Combine(baseDir, "models_v2", "other", "..", "default");
            var sibling = Path.Combine(baseDir, "models_v2", "default_copy");

            Assert.True(WebInputValidation.IsSamePath(target, target));
            Assert.True(WebInputValidation.IsSamePath(withTrailing, target));
            Assert.True(WebInputValidation.IsSamePath(withRelative, target));
            Assert.False(WebInputValidation.IsSamePath(sibling, target));
            Assert.False(WebInputValidation.IsSamePath(null, target));
            Assert.False(WebInputValidation.IsSamePath(target, ""));
            Assert.False(WebInputValidation.IsSamePath("   ", target));
        }

        [Fact]
        public void IsSamePath_RespectsIgnoreCaseFlag()
        {
            var baseDir = Path.Combine(Path.GetTempPath(), "astratts-samepath-case-" + Guid.NewGuid().ToString("N"));
            var lower = Path.Combine(baseDir, "models_v2", "default");
            var mixed = Path.Combine(baseDir, "models_v2", "Default");

            Assert.True(WebInputValidation.IsSamePath(mixed, lower, ignoreCase: true));
            Assert.False(WebInputValidation.IsSamePath(mixed, lower, ignoreCase: false));
        }

        [SkippableFact]
        public void IsSamePath_ResolvesSymlinkToTargetDirectory()
        {
            var baseDir = Path.Combine(Path.GetTempPath(), "astratts-samepath-sym-" + Guid.NewGuid().ToString("N"));
            var target = Path.Combine(baseDir, "models_v2", "default");
            var link = Path.Combine(baseDir, "models_v2", "alias_default");
            Directory.CreateDirectory(target);
            try
            {
                try
                {
                    Directory.CreateSymbolicLink(link, target);
                }
                catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
                {
                    Skip.If(true, $"无符号链接权限的环境跳过: {ex.Message}");
                }

                Assert.True(WebInputValidation.IsSamePath(link, target));
                Assert.True(WebInputValidation.IsSamePath(link + Path.DirectorySeparatorChar, target));
                Assert.False(WebInputValidation.IsSamePath(Path.Combine(baseDir, "models_v2", "other"), target));
            }
            finally
            {
                try
                {
                    if (Directory.Exists(link)) Directory.Delete(link);
                    if (Directory.Exists(baseDir)) Directory.Delete(baseDir, recursive: true);
                }
                catch
                {
                    // best effort cleanup
                }
            }
        }

        [Theory]
        [InlineData("a\0b", true)]
        [InlineData("abc", false)]
        [InlineData(null, false)]
        public void ContainsNullChar_DetectsNull(string? value, bool expected)
        {
            Assert.Equal(expected, WebInputValidation.ContainsNullChar(value));
        }

        [Theory]
        [InlineData("a/../b", true)]
        [InlineData("a\\..\\b", true)]
        [InlineData("..", true)]
        [InlineData("../x", true)]
        [InlineData("a/..b/c", false)]
        [InlineData("a/b/c", false)]
        [InlineData("a/./b", false)]
        [InlineData("", false)]
        [InlineData(null, false)]
        public void HasTraversalSegment_DetectsDotDotSegments(string? path, bool expected)
        {
            Assert.Equal(expected, WebInputValidation.HasTraversalSegment(path));
        }

        [Theory]
        [InlineData("*.ckpt")]
        [InlineData("*.pth")]
        [InlineData("foo?.wav")]
        [InlineData("*.wav")]
        public void IsValidBrowsePattern_AllowsWildcardsWithoutSeparators(string pattern)
        {
            Assert.True(WebInputValidation.IsValidBrowsePattern(pattern));
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("a/b")]
        [InlineData("a\\b")]
        [InlineData("a\0b")]
        public void IsValidBrowsePattern_RejectsSeparatorsAndNull(string? pattern)
        {
            Assert.False(WebInputValidation.IsValidBrowsePattern(pattern));
        }

        [Fact]
        public void IsValidBrowsePattern_EnforcesMaxLength()
        {
            var max = new string('a', 256);
            var tooLong = new string('a', 257);

            Assert.True(WebInputValidation.IsValidBrowsePattern(max));
            Assert.False(WebInputValidation.IsValidBrowsePattern(tooLong));
        }

        [Fact]
        public void NormalizeBrowseRoots_IgnoresEmptyNullAndInvalidEntries()
        {
            Assert.Empty(WebInputValidation.NormalizeBrowseRoots(null));
            Assert.Empty(WebInputValidation.NormalizeBrowseRoots(Array.Empty<string>()));
            Assert.Empty(WebInputValidation.NormalizeBrowseRoots(new[] { "", "   ", "bad\0root" }));
        }

        [Fact]
        public void NormalizeBrowseRoots_ResolvesRelativeAgainstBaseDirectoryAndDeduplicates()
        {
            var root = Path.Combine(Path.GetTempPath(), "astratts-web-tests-" + Guid.NewGuid().ToString("N"));
            var expectedRelative = Path.TrimEndingDirectorySeparator(
                Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "relative-root")));
            var expectedRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(root));

            var result = WebInputValidation.NormalizeBrowseRoots(new[]
            {
                "relative-root",
                root,
                root + Path.DirectorySeparatorChar
            });

            Assert.Equal(2, result.Count);
            Assert.Contains(expectedRelative, result);
            Assert.Contains(expectedRoot, result);
        }

        [Theory]
        [InlineData("C:", true, "C:\\")]
        [InlineData("d:", true, "d:\\")]
        [InlineData("Z:", true, "Z:\\")]
        [InlineData("C:\\", true, "C:\\")]
        [InlineData("C:\\models", true, "C:\\models")]
        [InlineData("C:/models", true, "C:/models")]
        [InlineData("C:", false, "C:")]
        [InlineData("/", false, "/")]
        [InlineData("/var/models", false, "/var/models")]
        public void NormalizeBrowsePath_NormalizesBareWindowsDriveOnlyOnWindows(
            string input, bool isWindows, string expected)
        {
            Assert.Equal(expected, WebInputValidation.NormalizeBrowsePath(input, isWindows));
        }

        [Fact]
        public void GetBrowseDrives_WithAllowedRoots_ReturnsOnlyExistingConfiguredRoots()
        {
            var roots = new[] { "/allowed/one", "/allowed/missing", "/allowed/two" };
            var hostDrives = new[]
            {
                ("C:\\", DriveType.Fixed, true),
                ("D:\\", DriveType.Fixed, true),
                ("/", DriveType.Fixed, true),
                ("/proc", DriveType.Ram, true)
            };

            var existingSet = new HashSet<string> { "/allowed/one", "/allowed/two" };
            var drives = WebInputValidation.GetBrowseDrives(
                roots,
                isWindows: true,
                directoryExists: existingSet.Contains,
                hostDrives: hostDrives);

            Assert.Equal(new[] { "/allowed/one", "/allowed/two" }, drives);
        }

        [Fact]
        public void GetBrowseDrives_WithoutAllowedRoots_OnWindows_ReturnsOnlyReadyFixedRemovableNetworkDrives()
        {
            var hostDrives = new[]
            {
                ("C:\\", DriveType.Fixed, true),
                ("D:\\", DriveType.Removable, true),
                ("Z:\\", DriveType.Network, true),
                ("E:\\", DriveType.CDRom, true),
                ("R:\\", DriveType.Ram, true),
                ("U:\\", DriveType.Unknown, true),
                ("N:\\", DriveType.NoRootDirectory, true),
                ("F:\\", DriveType.Fixed, false),
                ("G:\\", DriveType.Removable, false),
                ("Y:\\", DriveType.Network, false)
            };

            var drives = WebInputValidation.GetBrowseDrives(
                Array.Empty<string>(),
                isWindows: true,
                hostDrives: hostDrives);

            Assert.Equal(new[] { "C:\\", "D:\\", "Z:\\" }, drives);
        }

        [Fact]
        public void GetBrowseDrives_WithoutAllowedRoots_OnNonWindows_ReturnsOnlyRootSlash()
        {
            var hostDrives = new[]
            {
                ("/", DriveType.Fixed, true),
                ("/dev", DriveType.Ram, true),
                ("/proc", DriveType.Ram, true),
                ("/mnt/data", DriveType.Fixed, true)
            };

            var drives = WebInputValidation.GetBrowseDrives(
                Array.Empty<string>(),
                isWindows: false,
                hostDrives: hostDrives);

            Assert.Equal(new[] { "/" }, drives);
        }
    }
}

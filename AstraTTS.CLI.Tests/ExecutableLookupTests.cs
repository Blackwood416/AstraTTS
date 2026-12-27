using AstraTTS.Core.Utils;

namespace AstraTTS.CLI.Tests
{
    public class ExecutableLookupTests
    {
        [Fact]
        public void Find_Windows_AppendsExeAndSplitsBySemicolon()
        {
            var existing = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
            {
                @"C:\Tools\ffmpeg\bin\ffmpeg.exe"
            };

            string? found = ExecutableLookup.Find(
                "ffmpeg",
                pathEnv: @"C:\Windows\System32;""C:\Tools\ffmpeg\bin"";C:\Other",
                isWindows: true,
                isMacOS: false,
                extraSearchDirectories: null,
                fileExists: existing.Contains);

            Assert.Equal(@"C:\Tools\ffmpeg\bin\ffmpeg.exe", found);
        }

        [Fact]
        public void Find_Windows_DoesNotDoubleAppendExe()
        {
            var existing = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
            {
                @"C:\Tools\ffmpeg.exe"
            };

            string? found = ExecutableLookup.Find(
                "ffmpeg.exe",
                pathEnv: @"C:\Tools",
                isWindows: true,
                isMacOS: false,
                fileExists: existing.Contains);

            Assert.Equal(@"C:\Tools\ffmpeg.exe", found);
        }

        [Fact]
        public void Find_Windows_DoesNotSearchMacOsHomebrewDirectories()
        {
            var checkedPaths = new List<string>();
            string? found = ExecutableLookup.Find(
                "ffmpeg",
                pathEnv: @"C:\Windows\System32",
                isWindows: true,
                isMacOS: false,
                fileExists: p =>
                {
                    checkedPaths.Add(p);
                    return false;
                });

            Assert.Null(found);
            Assert.Single(checkedPaths);
            Assert.Equal(@"C:\Windows\System32\ffmpeg.exe", checkedPaths[0]);
        }

        [Fact]
        public void Find_Linux_SearchesPathThenExtraDirectories_WithoutHomebrew()
        {
            var checkedPaths = new List<string>();
            var existing = new HashSet<string>(StringComparer.Ordinal)
            {
                "/usr/bin/ffplay"
            };

            string? found = ExecutableLookup.Find(
                "ffplay",
                pathEnv: "/custom/bin:/opt/bin",
                isWindows: false,
                isMacOS: false,
                extraSearchDirectories: ExecutableLookup.UnixSystemDirectories,
                fileExists: p =>
                {
                    checkedPaths.Add(p);
                    return existing.Contains(p);
                });

            Assert.Equal("/usr/bin/ffplay", found);
            Assert.Equal(new[]
            {
                "/custom/bin/ffplay",
                "/opt/bin/ffplay",
                "/usr/bin/ffplay"
            }, checkedPaths);
        }

        [Fact]
        public void Find_MacOS_PrefersPathOverHomebrew()
        {
            var existing = new HashSet<string>(StringComparer.Ordinal)
            {
                "/custom/bin/ffmpeg",
                "/opt/homebrew/bin/ffmpeg",
                "/usr/local/bin/ffmpeg"
            };

            string? found = ExecutableLookup.Find(
                "ffmpeg",
                pathEnv: "/custom/bin:/usr/bin",
                isWindows: false,
                isMacOS: true,
                fileExists: existing.Contains);

            Assert.Equal("/custom/bin/ffmpeg", found);
        }

        [Fact]
        public void Find_MacOS_MinimalPath_FallsBackToAppleSiliconHomebrew()
        {
            var existing = new HashSet<string>(StringComparer.Ordinal)
            {
                "/opt/homebrew/bin/ffplay",
                "/usr/local/bin/ffplay"
            };

            string? found = ExecutableLookup.Find(
                "ffplay",
                pathEnv: "/usr/bin:/bin",
                isWindows: false,
                isMacOS: true,
                extraSearchDirectories: ExecutableLookup.UnixSystemDirectories,
                fileExists: existing.Contains);

            Assert.Equal("/opt/homebrew/bin/ffplay", found);
        }

        [Fact]
        public void Find_MacOS_EmptyPath_FallsBackToIntelHomebrewThenSystemDirs()
        {
            var checkedPaths = new List<string>();
            var existing = new HashSet<string>(StringComparer.Ordinal)
            {
                "/usr/local/bin/ffmpeg"
            };

            string? found = ExecutableLookup.Find(
                "ffmpeg",
                pathEnv: null,
                isWindows: false,
                isMacOS: true,
                extraSearchDirectories: ExecutableLookup.UnixSystemDirectories,
                fileExists: p =>
                {
                    checkedPaths.Add(p);
                    return existing.Contains(p);
                });

            Assert.Equal("/usr/local/bin/ffmpeg", found);
            Assert.Equal(new[]
            {
                "/opt/homebrew/bin/ffmpeg",
                "/usr/local/bin/ffmpeg"
            }, checkedPaths);
        }

        [Fact]
        public void Find_IgnoresMalformedPathEntriesAndContinues()
        {
            string? found = ExecutableLookup.Find(
                "ffplay",
                pathEnv: "/bad/dir:/good/dir",
                isWindows: false,
                isMacOS: false,
                fileExists: p =>
                {
                    if (p.StartsWith("/bad/dir", StringComparison.Ordinal))
                        throw new ArgumentException("malformed path");
                    return p == "/good/dir/ffplay";
                });

            Assert.Equal("/good/dir/ffplay", found);
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   ")]
        public void Find_EmptyCommand_ReturnsNull(string? command)
        {
            string? found = ExecutableLookup.Find(
                command!,
                pathEnv: "/usr/bin",
                isWindows: false,
                isMacOS: false,
                fileExists: _ => true);

            Assert.Null(found);
        }

        [Fact]
        public void Find_HandlesTrailingDirectorySeparatorsWithoutDuplicating()
        {
            var existing = new HashSet<string>(StringComparer.Ordinal)
            {
                "/opt/bin/ffplay"
            };

            string? found = ExecutableLookup.Find(
                "ffplay",
                pathEnv: "/opt/bin/",
                isWindows: false,
                isMacOS: false,
                fileExists: existing.Contains);

            Assert.Equal("/opt/bin/ffplay", found);
        }
    }
}

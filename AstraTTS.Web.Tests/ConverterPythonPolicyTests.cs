using AstraTTS.Web.Services;

namespace AstraTTS.Web.Tests
{
    public class ConverterPythonPolicyTests
    {
        private static string NewConverterDir() =>
            Path.Combine(Path.GetTempPath(), "astratts-converter-" + Guid.NewGuid().ToString("N"));

        [Fact]
        public void ResolveDefaultPython_PrefersConfiguredValue()
        {
            var dir = NewConverterDir();
            Assert.Equal("/opt/custom/python3", ConverterPythonPolicy.ResolveDefaultPython(dir, "  /opt/custom/python3  "));
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   ")]
        public void ResolveDefaultPython_FallsBackToBundledPython(string? configured)
        {
            var dir = NewConverterDir();
            Assert.Equal(
                ConverterPythonPolicy.ResolveBundledPython(dir),
                ConverterPythonPolicy.ResolveDefaultPython(dir, configured));
        }

        [SkippableFact]
        public void ResolveBundledPython_OnWindows_UsesEmbeddedRuntime()
        {
            Skip.If(!OperatingSystem.IsWindows(), "Windows-only test");

            var dir = NewConverterDir();
            Assert.Equal(Path.Combine(dir, "runtime", "python.exe"), ConverterPythonPolicy.ResolveBundledPython(dir));
        }

        [SkippableFact]
        public void ResolveBundledPython_OnNonWindows_PrefersLocalVenv()
        {
            Skip.If(OperatingSystem.IsWindows(), "Non-Windows-only test");

            var dir = NewConverterDir();
            var venvPython = Path.Combine(dir, ".venv", "bin", "python3");
            Directory.CreateDirectory(Path.GetDirectoryName(venvPython)!);
            File.WriteAllText(venvPython, string.Empty);
            try
            {
                Assert.Equal(venvPython, ConverterPythonPolicy.ResolveBundledPython(dir));
            }
            finally
            {
                Directory.Delete(dir, recursive: true);
            }
        }

        [Fact]
        public void GetAllowedCandidates_ContainsBundledAndConfiguredWithoutDuplicates()
        {
            var dir = NewConverterDir();
            var bundled = ConverterPythonPolicy.ResolveBundledPython(dir);
            var configured = Path.Combine(dir, "custom", "python.exe");

            var candidates = ConverterPythonPolicy.GetAllowedCandidates(dir, configured);

            Assert.Contains(bundled, candidates);
            Assert.Contains(configured, candidates);
            if (OperatingSystem.IsWindows())
            {
                Assert.DoesNotContain("python3", candidates);
                Assert.DoesNotContain("python", candidates);
            }
            else
            {
                Assert.Contains("python3", candidates);
                Assert.Contains("python", candidates);
            }
            Assert.Equal(candidates.Count, candidates.Distinct(StringComparer.Ordinal).Count());
        }

        [Fact]
        public void GetAllowedCandidates_DeduplicatesConfiguredEqualToBundled()
        {
            var dir = NewConverterDir();
            var bundled = ConverterPythonPolicy.ResolveBundledPython(dir);

            var candidates = ConverterPythonPolicy.GetAllowedCandidates(dir, bundled);

            Assert.Equal(1, candidates.Count(c => string.Equals(c, bundled, StringComparison.Ordinal)));
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   ")]
        public void TryResolveAllowedPython_EmptyRequestUsesDefault(string? requested)
        {
            var dir = NewConverterDir();
            var configured = Path.Combine(dir, "custom", "python.exe");

            Assert.True(ConverterPythonPolicy.TryResolveAllowedPython(
                requested, dir, configured, out var resolved, out var error));
            Assert.Null(error);
            Assert.Equal(ConverterPythonPolicy.ResolveDefaultPython(dir, configured), resolved);
        }

        [Fact]
        public void TryResolveAllowedPython_AllowsConfiguredAndBundledCandidates()
        {
            var dir = NewConverterDir();
            var bundled = ConverterPythonPolicy.ResolveBundledPython(dir);
            var configured = Path.Combine(dir, "custom", "python.exe");

            Assert.True(ConverterPythonPolicy.TryResolveAllowedPython(
                configured, dir, configured, out var resolvedConfigured, out var error1));
            Assert.Null(error1);
            Assert.Equal(Path.GetFullPath(configured), resolvedConfigured);

            Assert.True(ConverterPythonPolicy.TryResolveAllowedPython(
                bundled, dir, configured, out var resolvedBundled, out var error2));
            Assert.Null(error2);
            Assert.Equal(bundled, resolvedBundled);
        }

        [Fact]
        public void TryResolveAllowedPython_AllowsEquivalentRootedPath()
        {
            var dir = NewConverterDir();
            var configured = Path.Combine(dir, "custom", "python.exe");
            var equivalent = Path.Combine(dir, "sub", "..", "custom", "python.exe");

            Assert.True(ConverterPythonPolicy.TryResolveAllowedPython(
                equivalent, dir, configured, out var resolved, out var error));
            Assert.Null(error);
            Assert.Equal(Path.GetFullPath(configured), resolved);
        }

        [Fact]
        public void TryResolveAllowedPython_RejectsArbitraryExecutable()
        {
            var dir = NewConverterDir();
            var arbitrary = OperatingSystem.IsWindows()
                ? @"C:\Windows\System32\cmd.exe"
                : "/bin/sh";

            Assert.False(ConverterPythonPolicy.TryResolveAllowedPython(
                arbitrary, dir, null, out var resolved, out var error));
            Assert.Equal(string.Empty, resolved);
            Assert.NotNull(error);
            Assert.Contains("不允许", error);
        }

        [Fact]
        public void TryResolveAllowedPython_RejectsNullCharacter()
        {
            var dir = NewConverterDir();

            Assert.False(ConverterPythonPolicy.TryResolveAllowedPython(
                "python3\0", dir, null, out _, out var error));
            Assert.NotNull(error);
            Assert.Contains("非法字符", error);
        }

        [Fact]
        public void TryResolveAllowedPython_SystemPythonNamesOnlyAllowedOnNonWindows()
        {
            var dir = NewConverterDir();

            if (OperatingSystem.IsWindows())
            {
                Assert.False(ConverterPythonPolicy.TryResolveAllowedPython(
                    "python3", dir, null, out _, out var error));
                Assert.NotNull(error);
            }
            else
            {
                Assert.True(ConverterPythonPolicy.TryResolveAllowedPython(
                    "python3", dir, null, out var resolved3, out var error3));
                Assert.Null(error3);
                Assert.Equal("python3", resolved3);

                Assert.True(ConverterPythonPolicy.TryResolveAllowedPython(
                    "python", dir, null, out var resolved, out var error));
                Assert.Null(error);
                Assert.Equal("python", resolved);
            }
        }

        [SkippableFact]
        public void TryResolveAllowedPython_OnWindows_PathComparisonIsCaseInsensitive()
        {
            Skip.If(!OperatingSystem.IsWindows(), "Windows-only test");

            var dir = NewConverterDir();
            var configured = Path.Combine(dir, "Custom-Python.EXE");

            Assert.True(ConverterPythonPolicy.TryResolveAllowedPython(
                configured.ToUpperInvariant(), dir, configured, out var resolved, out var error));
            Assert.Null(error);
            Assert.Equal(Path.GetFullPath(configured), resolved);
        }
    }
}

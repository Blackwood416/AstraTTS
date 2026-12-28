using AstraTTS.Web.Services;

namespace AstraTTS.Web.Tests
{
    public class ConverterUpstreamPolicyTests
    {
        private static string NewUpstreamDir(string suffix) =>
            Path.Combine(Path.GetTempPath(), "astratts-upstream-" + suffix + "-" + Guid.NewGuid().ToString("N"));

        [Fact]
        public void ResolveDefaultUpstream_PrefersConfiguredOverEnv()
        {
            var configured = NewUpstreamDir("cfg");
            var envDir = NewUpstreamDir("env");

            var resolved = ConverterUpstreamPolicy.ResolveDefaultUpstream(
                $"  {configured}  ",
                name => name == ConverterUpstreamPolicy.UpstreamEnvVar ? envDir : null);

            Assert.Equal(Path.TrimEndingDirectorySeparator(Path.GetFullPath(configured)), resolved);
        }

        [Fact]
        public void ResolveDefaultUpstream_FallsBackToEnvVar()
        {
            var envDir = NewUpstreamDir("env");

            var resolved = ConverterUpstreamPolicy.ResolveDefaultUpstream(
                null,
                name => name == ConverterUpstreamPolicy.UpstreamEnvVar ? $"  {envDir}  " : null);

            Assert.Equal(Path.TrimEndingDirectorySeparator(Path.GetFullPath(envDir)), resolved);
        }

        [Fact]
        public void ResolveDefaultUpstream_ReturnsNullWhenUnconfigured()
        {
            var resolved = ConverterUpstreamPolicy.ResolveDefaultUpstream(null, _ => null);
            Assert.Null(resolved);
        }

        [Fact]
        public void GetAllowedCandidates_DeduplicatesConfiguredAndEnv()
        {
            var dir = NewUpstreamDir("same");
            var candidates = ConverterUpstreamPolicy.GetAllowedCandidates(
                dir,
                name => name == ConverterUpstreamPolicy.UpstreamEnvVar ? dir : null);

            Assert.Single(candidates);
            Assert.Equal(dir, candidates[0]);
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   ")]
        public void TryResolveAllowedUpstream_EmptyRequestUsesDefault(string? requested)
        {
            var configured = NewUpstreamDir("cfg");

            Assert.True(ConverterUpstreamPolicy.TryResolveAllowedUpstream(
                requested, configured, out var resolved, out var error, _ => null));
            Assert.Null(error);
            Assert.Equal(Path.TrimEndingDirectorySeparator(Path.GetFullPath(configured)), resolved);
        }

        [Fact]
        public void TryResolveAllowedUpstream_AllowsConfiguredAndEnvAndEquivalentRootedPath()
        {
            var configured = NewUpstreamDir("cfg");
            var envDir = NewUpstreamDir("env");
            var equivalent = Path.Combine(configured, "sub", "..");

            Assert.True(ConverterUpstreamPolicy.TryResolveAllowedUpstream(
                configured, configured, out var r1, out var e1,
                name => name == ConverterUpstreamPolicy.UpstreamEnvVar ? envDir : null));
            Assert.Null(e1);
            Assert.Equal(Path.TrimEndingDirectorySeparator(Path.GetFullPath(configured)), r1);

            Assert.True(ConverterUpstreamPolicy.TryResolveAllowedUpstream(
                envDir, configured, out var r2, out var e2,
                name => name == ConverterUpstreamPolicy.UpstreamEnvVar ? envDir : null));
            Assert.Null(e2);
            Assert.Equal(Path.TrimEndingDirectorySeparator(Path.GetFullPath(envDir)), r2);

            Assert.True(ConverterUpstreamPolicy.TryResolveAllowedUpstream(
                equivalent, configured, out var r3, out var e3, _ => null));
            Assert.Null(e3);
            Assert.Equal(Path.TrimEndingDirectorySeparator(Path.GetFullPath(configured)), r3);
        }

        [Fact]
        public void TryResolveAllowedUpstream_RejectsArbitraryDirectoryWithoutLeakingConfiguredPath()
        {
            var configured = NewUpstreamDir("pinned-secret-upstream");
            var arbitrary = NewUpstreamDir("attacker-upstream");

            Assert.False(ConverterUpstreamPolicy.TryResolveAllowedUpstream(
                arbitrary, configured, out var resolved, out var error, _ => null));
            Assert.Null(resolved);
            Assert.NotNull(error);
            Assert.DoesNotContain(configured, error!, StringComparison.Ordinal);
            Assert.DoesNotContain(arbitrary, error!, StringComparison.Ordinal);
        }

        [Fact]
        public void TryResolveAllowedUpstream_RejectsNullCharacter()
        {
            Assert.False(ConverterUpstreamPolicy.TryResolveAllowedUpstream(
                "/tmp/evil\0dir", "/tmp/allowed", out _, out var error, _ => null));
            Assert.NotNull(error);
            Assert.Contains("非法字符", error);
        }
    }
}

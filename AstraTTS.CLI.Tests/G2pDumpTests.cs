using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AstraTTS.Core.Frontend.G2P.Common;
using Xunit;

namespace AstraTTS.CLI.Tests
{
    public class G2pDumpTests
    {
        private static readonly string ProjectDir =
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        private static bool IsStrictMode =>
            IsTruthy(Environment.GetEnvironmentVariable("CI")) ||
            IsTruthy(Environment.GetEnvironmentVariable("ASTRATTS_REQUIRE_G2P_RESOURCES"));

        private static bool IsTruthy(string? value)
        {
            if (string.IsNullOrWhiteSpace(value)) return false;
            string v = value.Trim();
            return v.Equals("1", StringComparison.OrdinalIgnoreCase) ||
                   v.Equals("true", StringComparison.OrdinalIgnoreCase) ||
                   v.Equals("yes", StringComparison.OrdinalIgnoreCase);
        }

        private static string ResolveSharedDir()
        {
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR");
            if (!string.IsNullOrWhiteSpace(env))
                return Path.GetFullPath(env);
            return Path.Combine(ProjectDir, "resources", "shared");
        }

        private static void EnsureG2pResources()
        {
            string sharedDir = ResolveSharedDir();
            bool missing = !File.Exists(Path.Combine(sharedDir, "g2p", "dicts", "chinese", "opencpop-strict.txt")) ||
                           !File.Exists(Path.Combine(sharedDir, "g2p", "dicts", "english", "cmudict.dict"));
            if (!missing) return;

            if (IsStrictMode)
            {
                Assert.Fail($"[Strict G2P CI Mode] G2P resources unavailable under '{sharedDir}'.");
            }
            Skip.If(true, $"G2P resources unavailable under '{sharedDir}'.");
        }

        [Fact]
        public async Task RunAsync_G2pDump_MissingInput_ReturnsErrorWithUsage()
        {
            using var stdout = new StringWriter();
            using var stderr = new StringWriter();

            int exitCode = await Program.RunAsync(new[] { "--g2p-dump" }, stdout, stderr, TextReader.Null);

            Assert.Equal(Program.ExitError, exitCode);
            Assert.Contains("No input text provided for --g2p-dump.", stderr.ToString());
            Assert.Contains("Usage: AstraTTS.CLI [options] [text]", stderr.ToString());
        }

        [SkippableFact]
        public async Task RunAsync_G2pDump_TextOutput_PrintsDiagnosticFields()
        {
            EnsureG2pResources();

            using var stdout = new StringWriter();
            using var stderr = new StringWriter();

            int exitCode = await Program.RunAsync(
                new[] { "--g2p-dump", "便宜了20%。" },
                stdout,
                stderr,
                TextReader.Null);

            Assert.Equal(Program.ExitSuccess, exitCode);
            string output = stdout.ToString();
            Assert.Contains("Input:", output);
            Assert.Contains("NormalizedText:", output);
            Assert.Contains("百分之二十", output);
            Assert.Contains("Phones (", output);
            Assert.Contains("PhoneIds (", output);
            Assert.Contains("Word2Ph (", output);
            Assert.Contains("Segments (", output);
            Assert.Equal(string.Empty, stderr.ToString());
        }

        [SkippableFact]
        public async Task RunAsync_G2pDump_JsonOutput_MatchesExpectedSchemaAndAlignment()
        {
            EnsureG2pResources();

            using var stdout = new StringWriter();
            using var stderr = new StringWriter();

            const string inputText = "请于2024-10-01 10:30到A座3楼。";
            int exitCode = await Program.RunAsync(
                new[] { "--g2p-dump", "--json", inputText },
                stdout,
                stderr,
                TextReader.Null);

            Assert.Equal(Program.ExitSuccess, exitCode);
            Assert.Equal(string.Empty, stderr.ToString());

            string jsonText = stdout.ToString().Trim();
            Assert.DoesNotContain("AstraTTS CLI Tool", jsonText);

            using var doc = JsonDocument.Parse(jsonText);
            var root = doc.RootElement;

            Assert.Equal(inputText, root.GetProperty("input").GetString());
            string normalizedText = root.GetProperty("normalizedText").GetString() ?? "";
            Assert.Contains("二零二四年十月一日", normalizedText);
            Assert.Contains("十点三十分", normalizedText);

            var phones = root.GetProperty("phones").EnumerateArray().Select(e => e.GetString()!).ToArray();
            var phoneIds = root.GetProperty("phoneIds").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            var word2Ph = root.GetProperty("word2Ph").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var languageTags = root.GetProperty("languageTags").EnumerateArray().Select(e => e.GetString()!).ToArray();
            var segments = root.GetProperty("segments").EnumerateArray().ToArray();

            Assert.NotEmpty(phones);
            Assert.Equal(phones.Length, phoneIds.Length);
            Assert.Equal(phones.Length, languageTags.Length);
            Assert.Equal(phones.Length, word2Ph.Sum());
            Assert.NotEmpty(segments);

            long unkId = Symbols.GetId("UNK");
            Assert.DoesNotContain(unkId, phoneIds);
            Assert.DoesNotContain("UNK", phones);

            foreach (var seg in segments)
            {
                Assert.True(seg.TryGetProperty("text", out _));
                Assert.True(seg.TryGetProperty("language", out _));
                int start = seg.GetProperty("startPhoneIndex").GetInt32();
                int count = seg.GetProperty("phoneCount").GetInt32();
                var segW2p = seg.GetProperty("word2Ph").EnumerateArray().Select(e => e.GetInt32()).ToArray();
                Assert.True(start >= 0 && start + count <= phones.Length);
                Assert.Equal(count, segW2p.Sum());
            }
        }

        [SkippableFact]
        public async Task RunAsync_G2pDump_ExplicitJapaneseLang_ProducesJapaneseSegment()
        {
            EnsureG2pResources();

            using var stdout = new StringWriter();
            using var stderr = new StringWriter();

            int exitCode = await Program.RunAsync(
                new[] { "--g2p-dump", "--json", "--lang", "ja", "東京の天気は晴れです。" },
                stdout,
                stderr,
                TextReader.Null);

            Assert.Equal(Program.ExitSuccess, exitCode);
            using var doc = JsonDocument.Parse(stdout.ToString().Trim());
            var segments = doc.RootElement.GetProperty("segments").EnumerateArray().ToArray();
            Assert.Contains(segments, s => s.GetProperty("language").GetString() == "Japanese");
        }
    }
}

namespace AstraTTS.CLI.Tests
{
    public class CliArgumentParserTests
    {
        [Fact]
        public void Parse_ValidFlagsAndRemainingText_PopulatesOptions()
        {
            var result = CliArgumentParser.Parse(new[]
            {
                "-c", "custom.yaml",
                "-O", "\"out/speech.wav\"",
                "-s",
                "--stream-file=stream.wav",
                "-p", "2",
                "-L", "zh, en ,ja",
                "--debug",
                "--avatar=v5opt",
                "--ref", "normal",
                "--speed", "1.25",
                "--noise=0.5",
                "--temperature", "0.8",
                "--top-k=20",
                "--repetition-penalty", "1.45",
                "--top-p=0.92",
                "--chunk-size", "32",
                "--sample-steps=16",
                "--cfg", "1.5",
                "Hello", "world"
            });

            Assert.True(result.Success, result.ErrorMessage);
            var opts = result.Options;
            Assert.Equal("custom.yaml", opts.ConfigPath);
            Assert.Equal("out/speech.wav", opts.OutputPath);
            Assert.True(opts.StreamingPlayback);
            Assert.Equal("stream.wav", opts.StreamFilePath);
            Assert.Equal(2, opts.PriorityMode);
            Assert.Equal(new[] { "zh", "en", "ja" }, opts.LangsOverride);
            Assert.True(opts.ForceDebug);
            Assert.Equal("v5opt", opts.AvatarOverride);
            Assert.Equal("normal", opts.RefOverride);
            Assert.Equal(1.25f, opts.SpeedOverride);
            Assert.Equal(0.5f, opts.NoiseOverride);
            Assert.Equal(0.8f, opts.TemperatureOverride);
            Assert.Equal(20, opts.TopKOverride);
            Assert.Equal(1.45f, opts.RepetitionPenaltyOverride);
            Assert.Equal(0.92f, opts.TopPOverride);
            Assert.Equal(32, opts.ChunkSizeOverride);
            Assert.Equal(16, opts.SampleStepsOverride);
            Assert.Equal(1.5f, opts.CfgOverride);
            Assert.Equal(new[] { "Hello", "world" }, opts.RemainingArgs);

            var ttsOptions = opts.ToTtsOptions();
            Assert.Equal(2, ttsOptions.G2PPriorityMode);
            Assert.Equal(1.25f, ttsOptions.Speed);
            Assert.Equal(0.5f, ttsOptions.NoiseScale);
            Assert.Equal(0.8f, ttsOptions.Temperature);
            Assert.Equal(20, ttsOptions.TopK);
            Assert.Equal(1.45f, ttsOptions.RepetitionPenalty);
            Assert.Equal(0.92f, ttsOptions.TopP);
            Assert.Equal(32, ttsOptions.StreamingChunkSize);
            Assert.Equal(16, ttsOptions.SampleSteps);
            Assert.Equal(1.5f, ttsOptions.CfgRate);
        }

        [Fact]
        public void Parse_DoubleDash_TreatsFollowingTokensAsText()
        {
            var result = CliArgumentParser.Parse(new[] { "--speed=1.0", "--", "--not-a-flag", "-x" });

            Assert.True(result.Success, result.ErrorMessage);
            Assert.Equal(1.0f, result.Options.SpeedOverride);
            Assert.Equal(new[] { "--not-a-flag", "-x" }, result.Options.RemainingArgs);
        }

        [Fact]
        public void Parse_BenchAndBenchJson_HandlesOptionalArguments()
        {
            var result1 = CliArgumentParser.Parse(new[] { "--bench", "5", "--bench-json", "out/report.json", "hello" });
            Assert.True(result1.Success, result1.ErrorMessage);
            Assert.True(result1.Options.Bench);
            Assert.Equal(5, result1.Options.BenchRuns);
            Assert.True(result1.Options.JsonOutput);
            Assert.Equal("out/report.json", result1.Options.BenchJsonPath);
            Assert.Equal(new[] { "hello" }, result1.Options.RemainingArgs);

            var result2 = CliArgumentParser.Parse(new[] { "--bench=2", "--bench-json", "plain text" });
            Assert.True(result2.Success, result2.ErrorMessage);
            Assert.Equal(2, result2.Options.BenchRuns);
            Assert.True(result2.Options.JsonOutput);
            Assert.Null(result2.Options.BenchJsonPath);
            Assert.Equal(new[] { "plain text" }, result2.Options.RemainingArgs);
        }

        [Theory]
        [InlineData("-h")]
        [InlineData("--help")]
        [InlineData("/?")]
        public void Parse_HelpFlags_SetsHelpRequested(string flag)
        {
            var result = CliArgumentParser.Parse(new[] { flag });

            Assert.True(result.Success, result.ErrorMessage);
            Assert.True(result.Options.HelpRequested);
        }

        [Theory]
        [InlineData(new[] { "--unknown-flag" }, "Unknown flag")]
        [InlineData(new[] { "-c" }, "Missing value")]
        [InlineData(new[] { "--priority", "3" }, "out of range")]
        [InlineData(new[] { "--priority", "-1" }, "Missing value")]
        [InlineData(new[] { "--priority=-1" }, "out of range")]
        [InlineData(new[] { "--langs", " , , " }, "Invalid value")]
        [InlineData(new[] { "--bench=0" }, "out of range")]
        [InlineData(new[] { "--bench", "0" }, "out of range")]
        [InlineData(new[] { "--bench-json=" }, "Missing value")]
        [InlineData(new[] { "--avatar=" }, "Missing value")]
        [InlineData(new[] { "--ref=" }, "Missing value")]
        [InlineData(new[] { "--speed", "0.4" }, "out of range")]
        [InlineData(new[] { "--speed", "2.1" }, "out of range")]
        [InlineData(new[] { "--speed", "NaN" }, "Invalid value")]
        [InlineData(new[] { "--noise", "2.5" }, "out of range")]
        [InlineData(new[] { "--temperature", "0" }, "out of range")]
        [InlineData(new[] { "--temperature", "2.1" }, "out of range")]
        [InlineData(new[] { "--top-k", "0" }, "out of range")]
        [InlineData(new[] { "--top-k", "51" }, "out of range")]
        [InlineData(new[] { "--repetition-penalty", "0.9" }, "out of range")]
        [InlineData(new[] { "--repetition-penalty", "3.1" }, "out of range")]
        [InlineData(new[] { "--repetition-penalty", "NaN" }, "Invalid value")]
        [InlineData(new[] { "--top-p", "0" }, "out of range")]
        [InlineData(new[] { "--top-p", "1.1" }, "out of range")]
        [InlineData(new[] { "--chunk-size", "0" }, "out of range")]
        [InlineData(new[] { "--chunk-size", "257" }, "out of range")]
        [InlineData(new[] { "--sample-steps", "12" }, "must be one of 4, 8, 16, 32")]
        [InlineData(new[] { "--sample-steps", "2" }, "out of range")]
        [InlineData(new[] { "--cfg", "2.5" }, "out of range")]
        public void Parse_InvalidArguments_ReturnsFailureWithMessage(string[] args, string expectedSubstring)
        {
            var result = CliArgumentParser.Parse(args);

            Assert.False(result.Success);
            Assert.True(result.ShowUsage);
            Assert.Contains(expectedSubstring, result.ErrorMessage, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task RunAsync_HelpFlag_PrintsUsageToStdoutAndReturnsZero()
        {
            using var stdout = new StringWriter();
            using var stderr = new StringWriter();

            int exitCode = await Program.RunAsync(new[] { "--help" }, stdout, stderr);

            Assert.Equal(Program.ExitSuccess, exitCode);
            Assert.Contains("AstraTTS CLI Tool", stdout.ToString());
            Assert.Contains("Usage: AstraTTS.CLI [options] [text]", stdout.ToString());
            Assert.Contains("--sample-steps", stdout.ToString());
            Assert.Contains("--g2p-dump <text>", stdout.ToString());
            Assert.Contains("positional text", stdout.ToString());
            Assert.Equal(string.Empty, stderr.ToString());
        }

        [Fact]
        public async Task RunAsync_UnknownFlag_WritesErrorAndUsageToStderrAndReturnsOne()
        {
            using var stdout = new StringWriter();
            using var stderr = new StringWriter();

            int exitCode = await Program.RunAsync(new[] { "--definitely-invalid" }, stdout, stderr);

            Assert.Equal(Program.ExitError, exitCode);
            Assert.Contains("Error: Unknown flag '--definitely-invalid'.", stderr.ToString());
            Assert.Contains("Usage: AstraTTS.CLI [options] [text]", stderr.ToString());
        }

        [Fact]
        public void IsJsonCandidate_DetectsJsonAndBenchJsonFlags()
        {
            Assert.True(CliArgumentParser.IsJsonCandidate(new[] { "--bench", "--json" }));
            Assert.True(CliArgumentParser.IsJsonCandidate(new[] { "--g2p-dump", "--json", "hello" }));
            Assert.True(CliArgumentParser.IsJsonCandidate(new[] { "--bench-json" }));
            Assert.True(CliArgumentParser.IsJsonCandidate(new[] { "--bench-json=out.json" }));
            Assert.False(CliArgumentParser.IsJsonCandidate(new[] { "--bench", "hello" }));
            Assert.False(CliArgumentParser.IsJsonCandidate(new[] { "--g2p-dump", "hello" }));
        }

        [Fact]
        public void Parse_G2pDumpFlags_PopulatesOptions()
        {
            var result = CliArgumentParser.Parse(new[] { "--g2p-dump", "--json", "--lang", "ja", "こんにちは" });
            Assert.True(result.Success, result.ErrorMessage);
            Assert.True(result.Options.G2pDump);
            Assert.True(result.Options.JsonOutput);
            Assert.Equal("ja", result.Options.ExplicitLanguage);
            Assert.Equal(new[] { "こんにちは" }, result.Options.RemainingArgs);

            var missingLang = CliArgumentParser.Parse(new[] { "--g2p-dump", "--lang" });
            Assert.False(missingLang.Success);
            Assert.Contains("Missing value", missingLang.ErrorMessage, StringComparison.OrdinalIgnoreCase);
        }
    }
}

using System.Text;

namespace AstraTTS.CLI.Tests
{
    public class UnixAudioPlayerTests
    {
        [Theory]
        [InlineData("ffplay", "/usr/bin/ffplay", "-f s16le -ar 32000 -ac 1 -nodisp -autoexit -loglevel quiet -i pipe:0")]
        [InlineData("play", "/usr/bin/play", "-q -t raw -r 32000 -e signed -b 16 -c 1 -")]
        [InlineData("pw-play", "/usr/bin/pw-play", "--format=s16 --rate=32000 --channels=1 -")]
        [InlineData("paplay", "/usr/bin/paplay", "--format=s16le --rate=32000 --channels=1 --raw")]
        [InlineData("aplay", "/usr/bin/aplay", "-q -f S16_LE -r 32000 -c 1")]
        public void Init_Linux_SelectsHighestPriorityAvailablePlayer(string expectedName, string expectedPath, string expectedArgs)
        {
            var available = new HashSet<string>(StringComparer.Ordinal) { expectedPath };
            using var player = new UnixAudioPlayer(
                isMacOS: false,
                pathEnv: "/usr/bin",
                fileExists: available.Contains);

            player.Init(32000);

            Assert.Equal(expectedName, player.CommandName);
            Assert.Equal(expectedPath, player.Command);
            Assert.Equal(expectedArgs, player.Arguments);
            Assert.False(player.UsesAfplayFallback);
        }

        [Fact]
        public void Init_Linux_PrefersFfplayOverLowerPriorityPlayers()
        {
            var available = new HashSet<string>(StringComparer.Ordinal)
            {
                "/usr/bin/aplay",
                "/usr/bin/paplay",
                "/usr/bin/pw-play",
                "/usr/bin/play",
                "/usr/local/bin/ffplay"
            };

            using var player = new UnixAudioPlayer(
                isMacOS: false,
                pathEnv: "/usr/local/bin:/usr/bin",
                fileExists: available.Contains);

            player.Init(48000);

            Assert.Equal("ffplay", player.CommandName);
            Assert.Equal("/usr/local/bin/ffplay", player.Command);
            Assert.Contains("-ar 48000", player.Arguments);
        }

        [Fact]
        public void Init_Linux_FallsBackToAplayWhenNoPlayerFound()
        {
            using var player = new UnixAudioPlayer(
                isMacOS: false,
                pathEnv: "/usr/bin",
                fileExists: _ => false);

            player.Init(32000);

            Assert.Equal("aplay", player.CommandName);
            Assert.Equal("aplay", player.Command);
            Assert.False(player.UsesAfplayFallback);
        }

        [Fact]
        public void Init_MacOS_FindsHomebrewFfplayWithMinimalFinderPath()
        {
            var available = new HashSet<string>(StringComparer.Ordinal)
            {
                "/opt/homebrew/bin/ffplay",
                "/usr/bin/afplay"
            };

            using var player = new UnixAudioPlayer(
                isMacOS: true,
                pathEnv: "/usr/bin:/bin",
                fileExists: available.Contains);

            player.Init(48000);

            Assert.Equal("ffplay", player.CommandName);
            Assert.Equal("/opt/homebrew/bin/ffplay", player.Command);
            Assert.False(player.UsesAfplayFallback);
        }

        [Fact]
        public void Init_MacOS_FindsIntelHomebrewPlayBeforeAfplay()
        {
            var available = new HashSet<string>(StringComparer.Ordinal)
            {
                "/usr/local/bin/play",
                "/usr/bin/afplay"
            };

            using var player = new UnixAudioPlayer(
                isMacOS: true,
                pathEnv: "",
                fileExists: available.Contains);

            player.Init(24000);

            Assert.Equal("play", player.CommandName);
            Assert.Equal("/usr/local/bin/play", player.Command);
            Assert.False(player.UsesAfplayFallback);
        }

        [Fact]
        public void Init_MacOS_IgnoresLinuxOnlyPlayersAndUsesAfplayFallback()
        {
            var available = new HashSet<string>(StringComparer.Ordinal)
            {
                "/usr/bin/pw-play",
                "/usr/bin/paplay",
                "/usr/bin/aplay",
                "/usr/bin/afplay"
            };

            using var player = new UnixAudioPlayer(
                isMacOS: true,
                pathEnv: "/usr/bin",
                fileExists: available.Contains);

            player.Init(32000);

            Assert.Equal("afplay", player.CommandName);
            Assert.Equal("/usr/bin/afplay", player.Command);
            Assert.True(player.UsesAfplayFallback);
            Assert.NotNull(player.TempWavPath);
        }

        [Fact]
        public void AfplayFallback_WritesValidWavHeaderAndPayload_AndCleansUpOnDispose()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts-unix-player-test-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            string? capturedCommand = null;
            string? capturedWavPath = null;
            byte[]? capturedWavBytes = null;

            try
            {
                var chunk1 = new byte[] { 0x01, 0x02, 0x03, 0x04 };
                var chunk2 = new byte[] { 0xFE, 0xFF, 0x10, 0x20, 0x30, 0x40 };
                const int sampleRate = 48000;

                string? tempWavPath;
                using (var player = new UnixAudioPlayer(
                    isMacOS: true,
                    pathEnv: "/usr/bin",
                    fileExists: p => p == "/usr/bin/afplay",
                    runAfplay: (cmd, wavPath) =>
                    {
                        capturedCommand = cmd;
                        capturedWavPath = wavPath;
                        Assert.True(File.Exists(wavPath));
                        capturedWavBytes = File.ReadAllBytes(wavPath);
                    },
                    tempDirectory: tempDir))
                {
                    player.Init(sampleRate);
                    tempWavPath = player.TempWavPath;

                    player.Play();
                    player.AddSamples(chunk1, 0, chunk1.Length);
                    player.AddSamples(chunk2, 0, chunk2.Length);
                    player.WaitForFinish();
                }

                Assert.Equal("/usr/bin/afplay", capturedCommand);
                Assert.Equal(tempWavPath, capturedWavPath);
                Assert.NotNull(capturedWavBytes);
                Assert.False(File.Exists(tempWavPath!));

                var expectedPcm = chunk1.Concat(chunk2).ToArray();
                Assert.Equal(44 + expectedPcm.Length, capturedWavBytes!.Length);

                using var ms = new MemoryStream(capturedWavBytes);
                using var br = new BinaryReader(ms, Encoding.ASCII);
                Assert.Equal("RIFF", new string(br.ReadChars(4)));
                Assert.Equal(36 + expectedPcm.Length, br.ReadInt32());
                Assert.Equal("WAVE", new string(br.ReadChars(4)));
                Assert.Equal("fmt ", new string(br.ReadChars(4)));
                Assert.Equal(16, br.ReadInt32());
                Assert.Equal((short)1, br.ReadInt16());           // PCM
                Assert.Equal((short)1, br.ReadInt16());           // mono
                Assert.Equal(sampleRate, br.ReadInt32());         // sample rate
                Assert.Equal(sampleRate * 2, br.ReadInt32());     // byte rate
                Assert.Equal((short)2, br.ReadInt16());           // block align
                Assert.Equal((short)16, br.ReadInt16());          // bits per sample
                Assert.Equal("data", new string(br.ReadChars(4)));
                Assert.Equal(expectedPcm.Length, br.ReadInt32());
                Assert.Equal(expectedPcm, br.ReadBytes(expectedPcm.Length));
            }
            finally
            {
                if (Directory.Exists(tempDir))
                    Directory.Delete(tempDir, recursive: true);
            }
        }
    }
}

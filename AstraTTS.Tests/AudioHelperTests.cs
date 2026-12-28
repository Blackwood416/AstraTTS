using System;
using System.IO;
using System.Linq;
using AstraTTS.Core.Utils;
using NAudio.Wave;
using Xunit;

namespace AstraTTS.Tests
{
    public class AudioHelperTests
    {
        [Fact]
        public void ReadWav_RoundTrip_PreservesMonoSamples()
        {
            string tempPath = Path.Combine(Path.GetTempPath(), $"astratts_roundtrip_{Guid.NewGuid():N}.wav");
            try
            {
                const int sampleRate = 16000;
                var expected = Enumerable.Range(0, 1600)
                    .Select(i => (float)Math.Sin(2.0 * Math.PI * 440.0 * i / sampleRate) * 0.5f)
                    .ToArray();

                AudioHelper.SaveWav(tempPath, expected, sampleRate);
                float[] actual = AudioHelper.ReadWav(tempPath, sampleRate);

                Assert.Equal(expected.Length, actual.Length);
                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.InRange(actual[i], expected[i] - 1e-5f, expected[i] + 1e-5f);
                }
            }
            finally
            {
                try { File.Delete(tempPath); } catch { }
            }
        }

        [Fact]
        public void ReadWav_DifferentTargetSampleRate_ResamplesAudio()
        {
            string tempPath = Path.Combine(Path.GetTempPath(), $"astratts_resample_{Guid.NewGuid():N}.wav");
            try
            {
                const int sourceRate = 32000;
                const int targetRate = 16000;
                const int sourceSamples = 8000; // 0.25s

                var source = Enumerable.Range(0, sourceSamples)
                    .Select(i => (float)Math.Sin(2.0 * Math.PI * 440.0 * i / sourceRate) * 0.5f)
                    .ToArray();

                AudioHelper.SaveWav(tempPath, source, sourceRate);
                float[] resampled = AudioHelper.ReadWav(tempPath, targetRate);

                int expectedLength = sourceSamples / 2;
                Assert.InRange(resampled.Length, expectedLength - 64, expectedLength + 64);

                float maxAbs = resampled.Max(s => Math.Abs(s));
                Assert.InRange(maxAbs, 0.35f, 0.65f);
            }
            finally
            {
                try { File.Delete(tempPath); } catch { }
            }
        }

        [Fact]
        public void ReadWav_StereoWav_DownmixesToMono()
        {
            string tempPath = Path.Combine(Path.GetTempPath(), $"astratts_stereo_{Guid.NewGuid():N}.wav");
            try
            {
                const int sampleRate = 16000;
                const int frames = 512;
                var format = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 2);

                using (var writer = new WaveFileWriter(tempPath, format))
                {
                    var interleaved = new float[frames * 2];
                    for (int i = 0; i < frames; i++)
                    {
                        interleaved[i * 2] = 0.25f;
                        interleaved[i * 2 + 1] = 0.75f;
                    }
                    writer.WriteSamples(interleaved, 0, interleaved.Length);
                }

                float[] mono = AudioHelper.ReadWav(tempPath, sampleRate);

                Assert.Equal(frames, mono.Length);
                foreach (float sample in mono)
                {
                    Assert.InRange(sample, 0.5f - 1e-5f, 0.5f + 1e-5f);
                }
            }
            finally
            {
                try { File.Delete(tempPath); } catch { }
            }
        }

        [Fact]
        public void ReadWav_MissingFile_ThrowsFileNotFoundException()
        {
            string missingPath = Path.Combine(Path.GetTempPath(), $"astratts_missing_{Guid.NewGuid():N}.wav");
            string missingDirPath = Path.Combine(Path.GetTempPath(), $"astratts_missing_dir_{Guid.NewGuid():N}", "ref.wav");

            Assert.Throws<FileNotFoundException>(() => AudioHelper.ReadWav(missingPath, 16000));
            Assert.Throws<FileNotFoundException>(() => AudioHelper.ReadWav(missingDirPath, 16000));
        }

        [Fact]
        public void ReadWav_NonWavWhenWindowsFallbackDisabled_ThrowsNotSupportedExceptionWithInnerException()
        {
            string tempPath = Path.Combine(Path.GetTempPath(), $"astratts_invalid_{Guid.NewGuid():N}.mp3");
            try
            {
                File.WriteAllText(tempPath, "not a valid wav or audio payload");

                var ex = Assert.Throws<NotSupportedException>(
                    () => AudioHelper.ReadWav(tempPath, 16000, allowWindowsFallback: false));

                Assert.NotNull(ex.InnerException);
                Assert.Contains("WAV", ex.Message, StringComparison.OrdinalIgnoreCase);
            }
            finally
            {
                try { File.Delete(tempPath); } catch { }
            }
        }

        [SkippableFact]
        public void ReadWav_NonWavOnNonWindows_ThrowsNotSupportedExceptionWithInnerException()
        {
            Skip.If(OperatingSystem.IsWindows(), "Non-Windows AudioFileReader guard only triggers on Linux/macOS.");

            string tempPath = Path.Combine(Path.GetTempPath(), $"astratts_nonwin_{Guid.NewGuid():N}.mp3");
            try
            {
                File.WriteAllText(tempPath, "not a valid wav payload");

                var ex = Assert.Throws<NotSupportedException>(() => AudioHelper.ReadWav(tempPath, 16000));

                Assert.NotNull(ex.InnerException);
                Assert.Contains("WAV", ex.Message, StringComparison.OrdinalIgnoreCase);
            }
            finally
            {
                try { File.Delete(tempPath); } catch { }
            }
        }
    }
}

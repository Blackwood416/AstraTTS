using System;
using System.IO;
using System.Linq;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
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

        private static float[] CreateSine(int sampleRate, int durationMs, float amplitude, double frequencyHz = 440.0)
        {
            int count = sampleRate * durationMs / 1000;
            var samples = new float[count];
            for (int i = 0; i < count; i++)
            {
                samples[i] = (float)Math.Sin(2.0 * Math.PI * frequencyHz * i / sampleRate) * amplitude;
            }
            return samples;
        }

        [Fact]
        public void PadTrailingSilenceAdaptive_TightlyTrimmedActiveSignal_AppendsFullTargetSilenceWithoutMutatingInput()
        {
            const int sampleRate = 16000;
            float[] input = CreateSine(sampleRate, durationMs: 500, amplitude: 0.3f); // 8000 active samples
            float[] snapshot = (float[])input.Clone();

            float[] padded = AudioHelper.PadTrailingSilenceAdaptive(
                input,
                sampleRate: sampleRate,
                targetSilenceMs: 600,
                silenceThresholdDb: -45f);

            Assert.NotSame(input, padded);
            Assert.Equal(snapshot, input);
            Assert.Equal(input.Length + 9600, padded.Length);
            for (int i = 0; i < input.Length; i++)
            {
                Assert.Equal(input[i], padded[i]);
            }
            for (int i = input.Length; i < padded.Length; i++)
            {
                Assert.Equal(0f, padded[i]);
            }
        }

        [Fact]
        public void PadTrailingSilenceAdaptive_PartialExistingTrailingSilence250Ms_AppendsOnly350MsDeficit()
        {
            const int sampleRate = 16000;
            float[] active = CreateSine(sampleRate, durationMs: 500, amplitude: 0.3f);
            int existingSilenceSamples = 4000; // 250ms @ 16kHz
            var input = new float[active.Length + existingSilenceSamples];
            Array.Copy(active, input, active.Length);

            float[] padded = AudioHelper.PadTrailingSilenceAdaptive(
                input,
                sampleRate: sampleRate,
                targetSilenceMs: 600,
                silenceThresholdDb: -45f);

            int expectedDeficit = 5600; // 350ms @ 16kHz
            Assert.Equal(input.Length + expectedDeficit, padded.Length);
            for (int i = input.Length; i < padded.Length; i++)
            {
                Assert.Equal(0f, padded[i]);
            }
        }

        [Fact]
        public void PadTrailingSilenceAdaptive_SufficientTrailingSilence700Ms_ReturnsOriginalArrayWithZeroAllocation()
        {
            const int sampleRate = 16000;
            float[] active = CreateSine(sampleRate, durationMs: 500, amplitude: 0.3f);
            int existingSilenceSamples = 11200; // 700ms @ 16kHz
            var input = new float[active.Length + existingSilenceSamples];
            Array.Copy(active, input, active.Length);

            float[] result = AudioHelper.PadTrailingSilenceAdaptive(
                input,
                sampleRate: sampleRate,
                targetSilenceMs: 600,
                silenceThresholdDb: -45f);

            // 已有静音 >= 600ms：不补齐且不裁剪，直接返回原数组引用
            Assert.Same(input, result);
            Assert.Equal(active.Length + existingSilenceSamples, result.Length);
        }

        [Fact]
        public void PadTrailingSilenceAdaptive_LowLevelNoiseBelowThreshold_TreatedAsExistingSilence()
        {
            const int sampleRate = 16000;
            float[] active = CreateSine(sampleRate, durationMs: 400, amplitude: 0.25f);
            // -60 dBFS 室温底噪（线性峰值 ~0.001，RMS ~0.000707 < -45 dBFS ≈ 0.00562）
            float[] roomTone = CreateSine(sampleRate, durationMs: 250, amplitude: 0.001f, frequencyHz: 1000.0);
            var input = new float[active.Length + roomTone.Length];
            Array.Copy(active, 0, input, 0, active.Length);
            Array.Copy(roomTone, 0, input, active.Length, roomTone.Length);

            float[] padded = AudioHelper.PadTrailingSilenceAdaptive(
                input,
                sampleRate: sampleRate,
                targetSilenceMs: 600,
                silenceThresholdDb: -45f);

            // 250ms 底噪识别为已有静音，仅追加 350ms (5600 samples)
            Assert.Equal(input.Length + 5600, padded.Length);
        }

        [Fact]
        public void PadTrailingSilenceAdaptive_SignalAboveThreshold_TreatedAsActiveSpeech()
        {
            const int sampleRate = 16000;
            float[] active = CreateSine(sampleRate, durationMs: 400, amplitude: 0.25f);
            // -20 dBFS 语音级信号（线性峰值 0.1，RMS ~0.0707 > -45 dBFS ≈ 0.00562）
            float[] quietSpeech = CreateSine(sampleRate, durationMs: 250, amplitude: 0.1f, frequencyHz: 300.0);
            var input = new float[active.Length + quietSpeech.Length];
            Array.Copy(active, 0, input, 0, active.Length);
            Array.Copy(quietSpeech, 0, input, active.Length, quietSpeech.Length);

            float[] padded = AudioHelper.PadTrailingSilenceAdaptive(
                input,
                sampleRate: sampleRate,
                targetSilenceMs: 600,
                silenceThresholdDb: -45f);

            // 尾部高于阈值：补满 600ms (9600 samples)
            Assert.Equal(input.Length + 9600, padded.Length);
        }

        [Fact]
        public void PadTrailingSilenceAdaptive_ZeroTargetMs_DisablesPaddingAndReturnsOriginalArray()
        {
            const int sampleRate = 16000;
            float[] input = CreateSine(sampleRate, durationMs: 300, amplitude: 0.3f);

            float[] result = AudioHelper.PadTrailingSilenceAdaptive(
                input,
                sampleRate: sampleRate,
                targetSilenceMs: 0,
                silenceThresholdDb: -45f);

            Assert.Same(input, result);
        }

        [Fact]
        public void PadTrailingSilenceAdaptive_EmptyArray_ReturnsOriginalArray()
        {
            float[] empty = Array.Empty<float>();
            float[] result = AudioHelper.PadTrailingSilenceAdaptive(empty, sampleRate: 16000, targetSilenceMs: 600);
            Assert.Same(empty, result);
        }

        [Fact]
        public void TTSConfig_ReferenceSslPaddingDefaults_CloneAndValidation()
        {
            var config = new TTSConfig();
            Assert.Equal(600, config.ReferenceSslTrailingSilenceMs);
            Assert.Equal(-45f, config.ReferenceSslSilenceThresholdDb);

            config.ReferenceSslTrailingSilenceMs = 450;
            config.ReferenceSslSilenceThresholdDb = -50f;

            var cloned = config.Clone();
            Assert.Equal(450, cloned.ReferenceSslTrailingSilenceMs);
            Assert.Equal(-50f, cloned.ReferenceSslSilenceThresholdDb);

            var poolConfig = TtsModelPoolRouter.CreatePoolConfig(config, "test_model", useEngineV2: true);
            Assert.Equal(450, poolConfig.ReferenceSslTrailingSilenceMs);
            Assert.Equal(-50f, poolConfig.ReferenceSslSilenceThresholdDb);

            Assert.Null(AudioHelper.ValidateReferenceSslPaddingSettings(0, -45f));
            Assert.Null(AudioHelper.ValidateReferenceSslPaddingSettings(600, -45f));
            Assert.NotNull(AudioHelper.ValidateReferenceSslPaddingSettings(-1, -45f));
            Assert.NotNull(AudioHelper.ValidateReferenceSslPaddingSettings(6000, -45f));
            Assert.NotNull(AudioHelper.ValidateReferenceSslPaddingSettings(600, 1f));
            Assert.NotNull(AudioHelper.ValidateReferenceSslPaddingSettings(600, -130f));
            Assert.NotNull(AudioHelper.ValidateReferenceSslPaddingSettings(600, float.NaN));
        }
    }
}

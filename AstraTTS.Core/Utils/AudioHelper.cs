using System;
using System.IO;
using System.Linq;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace AstraTTS.Core.Utils
{
    public static class AudioHelper
    {
        public static float[] ReadWav(string path, int targetSampleRate)
        {
            return ReadWav(path, targetSampleRate, OperatingSystem.IsWindows());
        }

        internal static float[] ReadWav(string path, int targetSampleRate, bool allowWindowsFallback)
        {
            if (!File.Exists(path))
            {
                throw new FileNotFoundException($"Audio file not found: {path}", path);
            }

            WaveStream waveStream;
            try
            {
                // 优先使用 WaveFileReader，它是全托管实现，在 Linux 上读取标准 WAV 更稳定
                waveStream = new WaveFileReader(path);
            }
            catch (Exception ex) when (ex is not FileNotFoundException and not DirectoryNotFoundException)
            {
                if (!allowWindowsFallback)
                {
                    throw new NotSupportedException(
                        $"Failed to read '{path}' as a standard WAV file. Non-WAV or non-standard audio formats require NAudio's Windows-only AudioFileReader fallback, which is not supported on this platform. Please convert the audio to a standard PCM/IEEE float WAV file.",
                        ex);
                }

                // 如果是其他格式（如 MP3）或非标准 WAV，尝试使用 AudioFileReader (Windows 依赖较重)
                waveStream = new AudioFileReader(path);
            }

            using (waveStream)
            {
                int sourceChannels = waveStream.WaveFormat.Channels;
                ISampleProvider provider = waveStream.ToSampleProvider();

                if (waveStream.WaveFormat.SampleRate != targetSampleRate)
                {
                    provider = new WdlResamplingSampleProvider(provider, targetSampleRate);
                }

                // Read all samples (Max 60s for long references)
                var read_buffer = new float[targetSampleRate * sourceChannels * 60];
                int read_count = provider.Read(read_buffer, 0, read_buffer.Length);

                if (sourceChannels == 1)
                {
                    return read_buffer.Take(read_count).ToArray();
                }

                // Downmix to mono
                int out_count = read_count / sourceChannels;
                var mono_buffer = new float[out_count];
                for (int i = 0; i < out_count; i++)
                {
                    float sum = 0;
                    for (int c = 0; c < sourceChannels; c++)
                    {
                        sum += read_buffer[i * sourceChannels + c];
                    }
                    mono_buffer[i] = sum / sourceChannels;
                }
                return mono_buffer;
            }
        }

        public const int DefaultReferenceSslTrailingSilenceMs = 600;
        public const int MaxReferenceSslTrailingSilenceMs = 5000;
        public const float DefaultReferenceSslSilenceThresholdDb = -45f;
        public const float MinReferenceSslSilenceThresholdDb = -120f;
        public const float MaxReferenceSslSilenceThresholdDb = 0f;
        public const int TrailingSilenceWindowMs = 10;

        public static string? ValidateReferenceSslPaddingSettings(int targetSilenceMs, float silenceThresholdDb)
        {
            if (targetSilenceMs < 0 || targetSilenceMs > MaxReferenceSslTrailingSilenceMs)
                return $"ReferenceSslTrailingSilenceMs must be between 0 and {MaxReferenceSslTrailingSilenceMs} ms.";
            if (!float.IsFinite(silenceThresholdDb)
                || silenceThresholdDb < MinReferenceSslSilenceThresholdDb
                || silenceThresholdDb > MaxReferenceSslSilenceThresholdDb)
                return $"ReferenceSslSilenceThresholdDb must be between {MinReferenceSslSilenceThresholdDb} and {MaxReferenceSslSilenceThresholdDb} dBFS.";
            return null;
        }

        /// <summary>
        /// 从波形末尾按固定 10ms 窗口（16kHz 下为 160 采样）向前扫描，统计 RMS 低于阈值的连续尾部静音采样数。
        /// 仅扫描尾部（最多扫描到 <paramref name="maxSamples"/>），扫描期间零堆分配。
        /// </summary>
        public static int MeasureTrailingSilenceSamples(
            ReadOnlySpan<float> audio,
            int sampleRate = 16000,
            float silenceThresholdDb = DefaultReferenceSslSilenceThresholdDb,
            int maxSamples = int.MaxValue)
        {
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate must be positive.");
            if (audio.Length == 0 || maxSamples <= 0)
                return 0;

            int windowSamples = Math.Max(1, (int)Math.Round(sampleRate * (TrailingSilenceWindowMs / 1000.0)));
            double thresholdLinear = Math.Pow(10.0, silenceThresholdDb / 20.0);
            double thresholdSq = thresholdLinear * thresholdLinear;

            int end = audio.Length;
            int trailingSilenceSamples = 0;

            while (end > 0 && trailingSilenceSamples < maxSamples)
            {
                int start = Math.Max(0, end - windowSamples);
                int count = end - start;
                double sumSq = 0.0;
                for (int i = start; i < end; i++)
                {
                    double sample = audio[i];
                    sumSq += sample * sample;
                }

                if (sumSq / count < thresholdSq)
                {
                    trailingSilenceSamples += count;
                    end = start;
                }
                else
                {
                    break;
                }
            }

            return trailingSilenceSamples;
        }

        /// <summary>
        /// 自适应补齐参考音频尾部静音，使送入 SSL (HuBERT) 的波形末尾至少包含 <paramref name="targetSilenceMs"/> 毫秒静音。
        /// 仅追加不足的差值（不裁剪已有静音，不原地修改输入数组）；当无需补齐或禁用（&lt;= 0 ms）时直接返回原数组（零堆分配）。
        /// </summary>
        public static float[] PadTrailingSilenceAdaptive(
            float[] audio,
            int sampleRate = 16000,
            int targetSilenceMs = DefaultReferenceSslTrailingSilenceMs,
            float silenceThresholdDb = DefaultReferenceSslSilenceThresholdDb)
        {
            ArgumentNullException.ThrowIfNull(audio);
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate must be positive.");

            if (audio.Length == 0 || targetSilenceMs <= 0)
                return audio;

            int targetSamples = (int)Math.Round(targetSilenceMs * (sampleRate / 1000.0));
            if (targetSamples <= 0)
                return audio;

            int existingSilenceSamples = MeasureTrailingSilenceSamples(
                audio,
                sampleRate,
                silenceThresholdDb,
                maxSamples: targetSamples);

            int deficitSamples = Math.Max(0, targetSamples - existingSilenceSamples);
            if (deficitSamples == 0)
                return audio;

            var padded = new float[audio.Length + deficitSamples];
            Array.Copy(audio, 0, padded, 0, audio.Length);
            return padded;
        }

        public static void SaveWav(string path, float[] samples, int sampleRate = 32000)
        {
            using var fs = File.Create(path);
            SaveWav(fs, samples, sampleRate);
        }

        public static void SaveWav(Stream stream, float[] samples, int sampleRate = 32000)
        {
            var format = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);
            using var writer = new WaveFileWriter(stream, format);
            writer.WriteSamples(samples, 0, samples.Length);
        }
    }
}

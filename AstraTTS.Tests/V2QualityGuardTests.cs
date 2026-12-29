using System;
using System.Collections.Generic;
using AstraTTS.Core.Core;
using Xunit;

namespace AstraTTS.Tests
{
    public class V2QualityGuardTests
    {
        // ============================================================
        // A. SemanticTokenGuard
        // ============================================================

        [Fact]
        public void SemanticGuard_ChangingTokens_DoesNotStopOrWarn()
        {
            var guard = new SemanticTokenGuard();
            var rng = new Random(42);
            long prev = -1;

            for (int i = 0; i < 500; i++)
            {
                long token;
                do
                {
                    token = rng.Next(0, 1000);
                } while (token == prev);
                prev = token;

                var decision = guard.Observe(token);
                Assert.False(decision.Stop);
                Assert.False(decision.Warn);
            }

            Assert.Equal(500, guard.Count);
            Assert.False(guard.IsStopped);
        }

        [Fact]
        public void SemanticGuard_IdenticalRun_WarnsAt38AndStopsAt63()
        {
            var guard = new SemanticTokenGuard();
            GuardDecision decision = default;

            for (int i = 1; i <= 63; i++)
            {
                decision = guard.Observe(7);

                if (i < 38)
                {
                    Assert.False(decision.Warn);
                    Assert.False(decision.Stop);
                }
                else if (i == 38)
                {
                    Assert.True(decision.Warn);
                    Assert.False(decision.Stop);
                    Assert.Equal(SemanticGuardReason.IdenticalRun, decision.Reason);
                    Assert.Equal(38, decision.RunLength);
                }
                else if (i < 63)
                {
                    Assert.False(decision.Stop);
                }
            }

            Assert.True(decision.Stop);
            Assert.Equal(SemanticGuardReason.IdenticalRun, decision.Reason);
            Assert.Equal(63, decision.RunLength);
            Assert.Equal(63, guard.Count);
            Assert.True(guard.IsStopped);

            // 停止锁存后不再累积、不重复触发 Stop。
            var after = guard.Observe(7);
            Assert.False(after.Stop);
            Assert.False(after.Warn);
            Assert.Equal(SemanticGuardReason.None, after.Reason);
            Assert.Equal(63, guard.Count);
        }

        [Fact]
        public void SemanticGuard_RepeatedFourTokenPattern_StopsAsLoopAtThirdCycle()
        {
            var pattern = new long[] { 1, 2, 3, 4 };
            var guard = new SemanticTokenGuard();
            GuardDecision decision = default;

            for (int i = 0; i < 12; i++)
            {
                decision = guard.Observe(pattern[i % pattern.Length]);
                if (i < 11)
                    Assert.False(decision.Stop);
            }

            Assert.True(decision.Stop);
            Assert.Equal(SemanticGuardReason.Loop, decision.Reason);
            Assert.Equal(4, decision.LoopPeriod);
            Assert.Equal(12, guard.Count);

            var after = guard.Observe(pattern[0]);
            Assert.False(after.Stop);
            Assert.Equal(12, guard.Count);
        }

        [Fact]
        public void SemanticGuard_LongerPatternRepeatedTwice_DoesNotStop_ThirdRepeatStops()
        {
            var pattern = new long[10];
            for (int i = 0; i < pattern.Length; i++)
                pattern[i] = 100 + i;

            var guard = new SemanticTokenGuard();

            for (int i = 0; i < 20; i++)
            {
                var decision = guard.Observe(pattern[i % pattern.Length]);
                Assert.False(decision.Stop);
            }

            GuardDecision last = default;
            for (int i = 0; i < 10; i++)
            {
                last = guard.Observe(pattern[i]);
                if (i < 9)
                    Assert.False(last.Stop);
            }

            Assert.True(last.Stop);
            Assert.Equal(SemanticGuardReason.Loop, last.Reason);
            Assert.Equal(10, last.LoopPeriod);
            Assert.Equal(30, guard.Count);
        }

        [Fact]
        public void SemanticGuard_LoopStopDisabled_WarnsWithoutStopping()
        {
            var pattern = new long[] { 1, 2, 3, 4 };
            var guard = new SemanticTokenGuard(loopStop: false);
            GuardDecision decision = default;

            for (int i = 0; i < 12; i++)
            {
                decision = guard.Observe(pattern[i % pattern.Length]);
                Assert.False(decision.Stop);
            }

            Assert.True(decision.Warn);
            Assert.Equal(SemanticGuardReason.Loop, decision.Reason);
            Assert.Equal(4, decision.LoopPeriod);

            // 同一循环继续时只告警一次。
            var next = guard.Observe(pattern[0]);
            Assert.False(next.Stop);
            Assert.False(next.Warn);
            Assert.Equal(SemanticGuardReason.Loop, next.Reason);
            Assert.Equal(13, guard.Count);
        }

        [Fact]
        public void SemanticGuard_TrimTrailingLoop_KeepsFirstCycle()
        {
            var tokens = new List<long> { 1, 2 };
            var pattern = new long[] { 10, 20, 30, 40 };
            for (int r = 0; r < 4; r++)
                tokens.AddRange(pattern);

            var trimmed = SemanticTokenGuard.TrimTrailingLoop(tokens);
            Assert.Equal(new long[] { 1, 2, 10, 20, 30, 40 }, trimmed);

            // 实例方法使用相同阈值，并支持按当前历史裁剪。
            var guard = new SemanticTokenGuard(loopStop: false);
            foreach (long t in tokens)
                guard.Observe(t);
            Assert.Equal(6, guard.GetTrimmedLength());
            Assert.Equal(trimmed, guard.GetTrimmedTokens());
        }

        [Fact]
        public void SemanticGuard_TrimTrailingLoop_ThreeCyclesTrimsToSingleCycle()
        {
            var tokens = new List<long>();
            var pattern = new long[] { 5, 6, 7, 8 };
            for (int r = 0; r < 3; r++)
                tokens.AddRange(pattern);

            var trimmed = SemanticTokenGuard.TrimTrailingLoop(tokens);
            Assert.Equal(pattern, trimmed);
        }

        [Fact]
        public void SemanticGuard_TrimTrailingLoop_NoLoopReturnsCopyUnchanged()
        {
            var input = new long[] { 1, 2, 3, 4, 5 };
            var trimmed = SemanticTokenGuard.TrimTrailingLoop(input);
            Assert.Equal(input, trimmed);
            Assert.NotSame(input, trimmed);
        }

        [Fact]
        public void SemanticGuard_Reset_ClearsHistoryAndLatch()
        {
            var guard = new SemanticTokenGuard();
            for (int i = 0; i < 20; i++)
                guard.Observe(5);
            Assert.Equal(20, guard.Count);

            guard.Reset();
            Assert.Equal(0, guard.Count);
            Assert.False(guard.IsStopped);

            var first = guard.Observe(5);
            Assert.False(first.Warn);
            Assert.False(first.Stop);
            Assert.Equal(1, first.RunLength);

            GuardDecision last = default;
            for (int i = 2; i <= 63; i++)
                last = guard.Observe(5);
            Assert.True(last.Stop);
            Assert.Equal(63, guard.Count);

            guard.Reset();
            Assert.Equal(0, guard.Count);
            Assert.False(guard.IsStopped);
            var reused = guard.Observe(9);
            Assert.False(reused.Stop);
            Assert.Equal(1, reused.RunLength);
        }

        // ============================================================
        // B. AudioQualityAnalyzer
        // ============================================================

        [Theory]
        [InlineData(32000, 440)]
        [InlineData(48000, 440)]
        [InlineData(32000, 1000)]
        [InlineData(48000, 1000)]
        public void Analyzer_PureSine_DoesNotFlagNoiseOrSibilance(int sampleRate, double frequency)
        {
            var audio = Sine(sampleRate, frequency, 0.1, 1.0);
            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);

            Assert.False(metrics.NoiseCollapseDetected);
            Assert.False(metrics.SibilanceDetected);
            Assert.False(metrics.ExcessiveSilenceDetected);
            Assert.True(metrics.MaxHighFreqRatio < 0.1, $"MaxHighFreqRatio={metrics.MaxHighFreqRatio}");
            Assert.True(metrics.MaxZcr < 0.1, $"MaxZcr={metrics.MaxZcr}");
            Assert.InRange(metrics.OverallRms, 0.06, 0.08);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Analyzer_WhiteNoise_DetectsNoiseCollapse(int sampleRate)
        {
            var audio = WhiteNoise(sampleRate, 1.0, 0.02, seed: 1234);
            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);

            Assert.True(metrics.NoiseCollapseDetected, $"NoiseCollapse=false, MaxRatio={metrics.MaxHighFreqRatio}");
            Assert.False(metrics.SibilanceDetected); // 噪声坍缩优先
            Assert.True(metrics.MaxHighFreqRatio >= 0.80, $"MaxHighFreqRatio={metrics.MaxHighFreqRatio}");
            Assert.True(metrics.MaxZcr > 0.4, $"MaxZcr={metrics.MaxZcr}");
            Assert.InRange(metrics.OverallRms, 0.018, 0.022);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Analyzer_BorderlineHighFreqNoise520ms_DetectsNoiseCollapse(int sampleRate)
        {
            // 模拟真实样本中 HF ratio 约 0.78 的 490 ms 擦音/气声拖尾：旧阈值 0.80 会漏检。
            var high = HighPassNoise(sampleRate, 0.52, 0.010, seed: 17);
            var low = Sine(sampleRate, 500.0, 0.0075, 0.52);
            var audio = new float[high.Length];
            for (int i = 0; i < audio.Length; i++)
                audio[i] = high[i] + low[i];

            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);
            Assert.True(metrics.NoiseCollapseDetected,
                $"NoiseCollapse=false, MaxRatio={metrics.MaxHighFreqRatio}, MaxHfRun={metrics.MaxHighFreqRunMs}");
            Assert.InRange(metrics.OverallRms, 0.010, 0.013);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Analyzer_HighPassNoise760ms_DetectsNoiseCollapse(int sampleRate)
        {
            var audio = HighPassNoise(sampleRate, 0.76, 0.01, seed: 42);
            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);

            Assert.True(metrics.NoiseCollapseDetected || metrics.SibilanceDetected);
            Assert.True(metrics.NoiseCollapseDetected);
            Assert.False(metrics.SibilanceDetected); // 噪声坍缩优先
            Assert.InRange(metrics.OverallRms, 0.009, 0.011);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Analyzer_MidLevelHighPassNoise760ms_DetectsSibilance(int sampleRate)
        {
            var audio = HighPassNoise(sampleRate, 0.76, 0.08, seed: 7);
            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);

            Assert.True(metrics.SibilanceDetected, $"MaxRatio={metrics.MaxHighFreqRatio}, MaxHfRun={metrics.MaxHighFreqRunMs}");
            Assert.False(metrics.NoiseCollapseDetected);
            Assert.InRange(metrics.OverallRms, 0.075, 0.085);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Analyzer_ShortClearSibilance200ms_DoesNotFlagSibilance(int sampleRate)
        {
            var audio = HighPassNoise(sampleRate, 0.2, 0.08, seed: 9);
            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);

            Assert.False(metrics.SibilanceDetected);
            Assert.False(metrics.NoiseCollapseDetected);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Analyzer_FiveSecondsSilence_ReportsExcessiveSilence(int sampleRate)
        {
            var audio = new float[sampleRate * 5];
            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);

            Assert.True(metrics.ExcessiveSilenceDetected);
            Assert.InRange(metrics.MaxSilenceMs, 4900, 5100);
            Assert.InRange(metrics.TrailingSilenceMs, 4900, 5100);
            Assert.Equal(0.0, metrics.OverallRms);
            Assert.False(metrics.NoiseCollapseDetected);
            Assert.False(metrics.SibilanceDetected);
        }

        [Fact]
        public void Analyzer_SilenceBelowMaxDuration_DoesNotFlagExcessiveSilence()
        {
            var audio = new float[48000 * 3 / 2]; // 1.5 s < 1.8 s
            var metrics = AudioQualityAnalyzer.Analyze(audio, 48000);

            Assert.False(metrics.ExcessiveSilenceDetected);
            Assert.InRange(metrics.MaxSilenceMs, 1450, 1550);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Analyzer_NormalSyntheticVoice_DoesNotFlag(int sampleRate)
        {
            var audio = SyntheticVoice(sampleRate, 1.5);
            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);

            Assert.False(metrics.NoiseCollapseDetected);
            Assert.False(metrics.SibilanceDetected);
            Assert.False(metrics.ExcessiveSilenceDetected);
            Assert.True(metrics.OverallRms > 0.02, $"OverallRms={metrics.OverallRms}");
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Analyzer_HighEnergyHighFrequencyTone_IsNotSibilance(int sampleRate)
        {
            var audio = Sine(sampleRate, 8000, 0.5, 1.0); // RMS ~0.354 > SibilanceMaxRms
            var metrics = AudioQualityAnalyzer.Analyze(audio, sampleRate);

            Assert.False(metrics.SibilanceDetected);
            Assert.False(metrics.NoiseCollapseDetected);
            Assert.True(metrics.MaxHighFreqRatio >= 0.8, $"MaxHighFreqRatio={metrics.MaxHighFreqRatio}");
        }

        [Fact]
        public void Analyzer_ReportsTrailingSilenceAfterSpeech()
        {
            var speech = Sine(48000, 440, 0.1, 1.0);
            var silence = new float[48000 * 3 / 2]; // 1.5 s
            var audio = new float[speech.Length + silence.Length];
            Array.Copy(speech, 0, audio, 0, speech.Length);

            var metrics = AudioQualityAnalyzer.Analyze(audio, 48000);
            Assert.InRange(metrics.TrailingSilenceMs, 1450, 1550);
            Assert.False(metrics.ExcessiveSilenceDetected);
        }

        // ============================================================
        // C. AudioQualityGate
        // ============================================================

        [Fact]
        public void Gate_NormalChunk_ReturnsSamplesUnchanged()
        {
            var gate = new AudioQualityGate(48000);
            var chunk = Sine(48000, 440, 0.1, 0.5);

            var output = gate.Process(chunk);

            Assert.Equal(chunk.Length, output.Length);
            Assert.Equal(chunk, output);
            Assert.False(gate.ShouldStop);
            var metrics = gate.GetMetrics();
            Assert.False(metrics.NoiseCollapseDetected);
            Assert.False(metrics.SibilanceDetected);
            Assert.False(metrics.ExcessiveSilenceDetected);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Gate_FiveSecondsSilence_TrimsToMaxSilence(int sampleRate)
        {
            var gate = new AudioQualityGate(sampleRate);
            var silence = new float[sampleRate * 5];

            var output = gate.Process(silence);

            int expected = sampleRate * gate.Thresholds.MaxSilenceMs / 1000;
            Assert.Equal(expected, output.Length);
            Assert.All(output, s => Assert.Equal(0f, s));

            var metrics = gate.GetMetrics();
            Assert.True(metrics.ExcessiveSilenceDetected);
            Assert.InRange(metrics.MaxSilenceMs, 4900, 5100);
            Assert.False(gate.ShouldStop);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Gate_AccumulatesSilenceAcrossChunks(int sampleRate)
        {
            var gate = new AudioQualityGate(sampleRate);
            int chunkSamples = sampleRate / 20; // 50 ms
            var chunk = new float[chunkSamples];
            long totalOut = 0;

            for (int i = 0; i < 100; i++) // 5 s
                totalOut += gate.Process(chunk).Length;

            int expected = sampleRate * gate.Thresholds.MaxSilenceMs / 1000;
            Assert.Equal(expected, totalOut);
            Assert.True(gate.GetMetrics().ExcessiveSilenceDetected);
        }

        [Fact]
        public void Gate_ChunkedNormalAudio_PreservesAllSamples()
        {
            var gate = new AudioQualityGate(48000);
            var original = SyntheticVoice(48000, 1.5);
            var output = new List<float>(original.Length);
            int[] chunkSizes = { 123, 480, 1000, 777, 2400 };

            int offset = 0;
            int sizeIndex = 0;
            while (offset < original.Length)
            {
                int size = Math.Min(chunkSizes[sizeIndex % chunkSizes.Length], original.Length - offset);
                var chunk = new float[size];
                Array.Copy(original, offset, chunk, 0, size);
                output.AddRange(gate.Process(chunk));
                offset += size;
                sizeIndex++;
            }

            Assert.Equal(original, output.ToArray());
            Assert.False(gate.ShouldStop);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Gate_SustainedWhiteNoise_SetsShouldStop(int sampleRate)
        {
            var gate = new AudioQualityGate(sampleRate);
            var audio = WhiteNoise(sampleRate, 1.0, 0.02, seed: 1234);
            int chunkSamples = sampleRate / 10; // 100 ms

            // 前 200 ms 不应触发停止。
            var first = new float[chunkSamples];
            Array.Copy(audio, 0, first, 0, chunkSamples);
            gate.Process(first);
            var second = new float[chunkSamples];
            Array.Copy(audio, chunkSamples, second, 0, chunkSamples);
            gate.Process(second);
            Assert.False(gate.ShouldStop);

            for (int offset = chunkSamples * 2; offset < audio.Length; offset += chunkSamples)
            {
                int size = Math.Min(chunkSamples, audio.Length - offset);
                var chunk = new float[size];
                Array.Copy(audio, offset, chunk, 0, size);
                gate.Process(chunk);
            }

            Assert.True(gate.ShouldStop);
            Assert.True(gate.GetMetrics().NoiseCollapseDetected);
        }

        [Theory]
        [InlineData(32000)]
        [InlineData(48000)]
        public void Gate_SustainedSibilance_SetsShouldStop(int sampleRate)
        {
            var gate = new AudioQualityGate(sampleRate);
            var audio = HighPassNoise(sampleRate, 0.76, 0.08, seed: 7);
            int chunkSamples = sampleRate / 20; // 50 ms

            for (int offset = 0; offset < audio.Length; offset += chunkSamples)
            {
                int size = Math.Min(chunkSamples, audio.Length - offset);
                var chunk = new float[size];
                Array.Copy(audio, offset, chunk, 0, size);
                gate.Process(chunk);
            }

            Assert.True(gate.ShouldStop);
            var metrics = gate.GetMetrics();
            Assert.True(metrics.SibilanceDetected);
            Assert.False(metrics.NoiseCollapseDetected);
        }

        [Fact]
        public void Gate_ShortSibilance200ms_DoesNotStop()
        {
            var gate = new AudioQualityGate(48000);
            var audio = HighPassNoise(48000, 0.2, 0.08, seed: 9);

            gate.Process(audio);

            Assert.False(gate.ShouldStop);
            Assert.False(gate.GetMetrics().SibilanceDetected);
        }

        [Fact]
        public void Gate_Reset_ClearsStateMetricsAndSilenceCounter()
        {
            var gate = new AudioQualityGate(48000);
            var noise = WhiteNoise(48000, 1.0, 0.02, seed: 1234);
            gate.Process(noise);
            Assert.True(gate.ShouldStop);

            gate.Reset();
            Assert.False(gate.ShouldStop);
            var metrics = gate.GetMetrics();
            Assert.Equal(0, metrics.FrameCount);
            Assert.Equal(0.0, metrics.MaxSilenceMs);
            Assert.Equal(0.0, metrics.OverallRms);
            Assert.False(metrics.NoiseCollapseDetected);
            Assert.False(metrics.SibilanceDetected);
            Assert.False(metrics.ExcessiveSilenceDetected);

            var normal = Sine(48000, 440, 0.1, 0.5);
            var output = gate.Process(normal);
            Assert.Equal(normal, output);

            // 静音累计状态也应被 Reset 清零：重置后 1 s 静音不应被裁剪。
            var silence5s = new float[48000 * 5];
            gate.Process(silence5s);
            gate.Reset();
            var oneSecondSilence = new float[48000];
            var silenceOutput = gate.Process(oneSecondSilence);
            Assert.Equal(48000, silenceOutput.Length);
        }

        // ============================================================
        // Signal generation helpers
        // ============================================================

        private static float[] Sine(int sampleRate, double frequency, double amplitude, double seconds)
        {
            int n = (int)(sampleRate * seconds);
            var x = new float[n];
            for (int i = 0; i < n; i++)
                x[i] = (float)(amplitude * Math.Sin(2.0 * Math.PI * frequency * i / sampleRate));
            return x;
        }

        private static float[] WhiteNoise(int sampleRate, double seconds, double rms, int seed)
        {
            int n = (int)(sampleRate * seconds);
            var rng = new Random(seed);
            var x = new double[n];
            double sum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = rng.NextDouble();
                double g = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                x[i] = g;
                sum += g;
            }

            double mean = sum / n;
            double sumSq = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = x[i] - mean;
                sumSq += d * d;
            }
            double scale = rms / Math.Sqrt(sumSq / n);
            var result = new float[n];
            for (int i = 0; i < n; i++)
                result[i] = (float)((x[i] - mean) * scale);
            return result;
        }

        private static float[] HighPassNoise(int sampleRate, double seconds, double rms, int seed)
        {
            var noise = WhiteNoise(sampleRate, seconds, 1.0, seed);
            var filtered = HighPassFilter(noise, sampleRate, 3000.0);
            return NormalizeRms(filtered, rms);
        }

        private static float[] HighPassFilter(float[] input, int sampleRate, double cutoffHz)
        {
            double w0 = 2.0 * Math.PI * cutoffHz / sampleRate;
            double cosW0 = Math.Cos(w0);
            double sinW0 = Math.Sin(w0);
            double alpha = sinW0 / (2.0 * 0.7071067811865476);
            double a0 = 1.0 + alpha;
            double b0 = ((1.0 + cosW0) / 2.0) / a0;
            double b1 = -(1.0 + cosW0) / a0;
            double b2 = ((1.0 + cosW0) / 2.0) / a0;
            double a1 = -2.0 * cosW0 / a0;
            double a2 = (1.0 - alpha) / a0;

            var output = new float[input.Length];
            double z1 = 0.0, z2 = 0.0;
            for (int i = 0; i < input.Length; i++)
            {
                double x = input[i];
                double y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                output[i] = (float)y;
            }
            return output;
        }

        private static float[] NormalizeRms(float[] input, double targetRms)
        {
            double sumSq = 0.0;
            for (int i = 0; i < input.Length; i++)
                sumSq += (double)input[i] * input[i];
            double current = Math.Sqrt(sumSq / input.Length);
            double scale = current > 0 ? targetRms / current : 0.0;
            var output = new float[input.Length];
            for (int i = 0; i < input.Length; i++)
                output[i] = (float)(input[i] * scale);
            return output;
        }

        private static float[] SyntheticVoice(int sampleRate, double seconds)
        {
            int n = (int)(sampleRate * seconds);
            var x = new float[n];
            for (int i = 0; i < n; i++)
            {
                double t = (double)i / sampleRate;
                double f0 = 140.0 + 15.0 * Math.Sin(2.0 * Math.PI * 2.0 * t);
                double phase = 2.0 * Math.PI * f0 * t;
                double sample = 0.09 * Math.Sin(phase)
                    + 0.05 * Math.Sin(2.0 * phase)
                    + 0.03 * Math.Sin(3.0 * phase)
                    + 0.02 * Math.Sin(2.0 * Math.PI * 440.0 * t)
                    + 0.01 * Math.Sin(2.0 * Math.PI * 1000.0 * t);
                double envelope = 0.55 + 0.45 * Math.Sin(2.0 * Math.PI * 3.0 * t);
                x[i] = (float)(sample * envelope);
            }
            return x;
        }
    }
}

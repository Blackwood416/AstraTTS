using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using Xunit;

namespace AstraTTS.Tests
{
    public class AudioBoundaryStitcherTests
    {
        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Private field not found: {name}");
            field.SetValue(target, value);
        }

        // ============================================================
        // 1. Sample rate scaling & validation
        // ============================================================

        [Theory]
        [InlineData(32000, 200, 10, 6400, 320)]
        [InlineData(48000, 200, 10, 9600, 480)]
        [InlineData(32000, 0, 0, 0, 0)]
        [InlineData(48000, 150, 20, 7200, 960)]
        public void Stitcher_ComputesSampleCountsFromSamplingRate(
            int sampleRate, int pauseMs, int fadeMs, int expectedPauseSamples, int expectedFadeSamples)
        {
            var stitcher = new AudioBoundaryStitcher(sampleRate, pauseMs, fadeMs);
            Assert.Equal(expectedPauseSamples, stitcher.PauseSamples);
            Assert.Equal(expectedFadeSamples, stitcher.FadeSamples);
            Assert.Equal(pauseMs == 0 && fadeMs == 0, stitcher.IsPassthrough);
        }

        [Theory]
        [InlineData(-1, 10)]
        [InlineData(5001, 10)]
        [InlineData(200, -1)]
        [InlineData(200, 201)]
        public void Stitcher_RejectsOutOfRangeSettings(int pauseMs, int fadeMs)
        {
            Assert.NotNull(AudioBoundaryStitcher.ValidateSettings(pauseMs, fadeMs));
            Assert.Throws<ArgumentOutOfRangeException>(() => new AudioBoundaryStitcher(32000, pauseMs, fadeMs));
            Assert.Throws<ArgumentOutOfRangeException>(() => AudioBoundaryStitcher.ResolveSettings(
                new TtsOptions { SentencePauseMs = pauseMs, BoundaryFadeMs = fadeMs },
                new TTSConfig()));
        }

        // ============================================================
        // 2. Sentence boundaries, SubChunk crossfade, Passthrough
        // ============================================================

        [Fact]
        public void StitchBatch_SentenceBoundary_AppliesFadeAndSilenceWithNoTrailingSilence()
        {
            const int sampleRate = 32000;
            const int pauseMs = 100; // 3200 samples
            const int fadeMs = 10;   // 320 samples

            float[] s1 = Enumerable.Repeat(1.0f, 1000).ToArray();
            float[] s2 = Enumerable.Repeat(0.5f, 1000).ToArray();

            var units = new List<(float[] Audio, AudioBoundaryKind BoundaryBefore)>
            {
                (s1, AudioBoundaryKind.None),
                (s2, AudioBoundaryKind.Sentence)
            };

            float[] stitched = AudioBoundaryStitcher.StitchBatch(units, sampleRate, pauseMs, fadeMs);

            // Total = 1000 + 3200 + 1000 = 5200 (no trailing silence after final sentence)
            Assert.Equal(5200, stitched.Length);

            // Start of first sentence untouched
            Assert.Equal(1.0f, stitched[0]);
            Assert.Equal(1.0f, stitched[679]);

            // Fade-out of first sentence monotonically decreases to exact 0 at sample 999
            Assert.True(stitched[680] < 1.0f && stitched[680] > 0.9f);
            Assert.Equal(0.0f, stitched[999], precision: 5);

            // Exact silence region [1000 .. 4200)
            for (int i = 1000; i < 4200; i++)
                Assert.Equal(0.0f, stitched[i]);

            // Fade-in of second sentence starts at 0 and ramps up smoothly to 0.5
            Assert.Equal(0.0f, stitched[4200], precision: 5);
            Assert.True(stitched[4360] > 0.1f && stitched[4360] < 0.4f);

            // End of final sentence untouched (no trailing silence or forced fade)
            Assert.Equal(0.5f, stitched[^1]);
        }

        [Fact]
        public void StitchBatch_SubChunkBoundary_AppliesConstantGainCrossfadeWithoutSentencePause()
        {
            const int sampleRate = 48000;
            const int pauseMs = 250; // 12000 samples (must NOT be inserted)
            const int fadeMs = 10;   // 480 samples

            float[] sub1 = Enumerable.Repeat(0.75f, 2000).ToArray();
            float[] sub2 = Enumerable.Repeat(0.75f, 2000).ToArray();

            var units = new List<(float[] Audio, AudioBoundaryKind BoundaryBefore)>
            {
                (sub1, AudioBoundaryKind.None),
                (sub2, AudioBoundaryKind.SubChunk)
            };

            float[] stitched = AudioBoundaryStitcher.StitchBatch(units, sampleRate, pauseMs, fadeMs);

            // Overlap crossfade removes 480 samples and adds 0 silence
            Assert.Equal(2000 + 2000 - 480, stitched.Length);

            // Constant-gain property: (1 - w) * c + w * c == c across the entire seam
            for (int i = 0; i < stitched.Length; i++)
                Assert.Equal(0.75f, stitched[i], precision: 5);
        }

        [Fact]
        public void StitchBatch_SubChunkBoundary_BlendsDifferentLevelsSmoothly()
        {
            const int sampleRate = 32000;
            const int fadeMs = 10; // 320 samples

            float[] sub1 = Enumerable.Repeat(1.0f, 1000).ToArray();
            float[] sub2 = Enumerable.Repeat(-1.0f, 1000).ToArray();

            float[] stitched = AudioBoundaryStitcher.StitchBatch(
                new[] { (sub1, AudioBoundaryKind.None), (sub2, AudioBoundaryKind.SubChunk) },
                sampleRate, sentencePauseMs: 200, boundaryFadeMs: fadeMs);

            Assert.Equal(1000 + 1000 - 320, stitched.Length);
            Assert.Equal(1.0f, stitched[679]);
            Assert.Equal(-1.0f, stitched[1000]);

            // Check no step discontinuity across the crossfade region [680 .. 1000)
            float maxStep = 0f;
            for (int i = 679; i < 1001; i++)
            {
                float step = MathF.Abs(stitched[i + 1] - stitched[i]);
                if (step > maxStep) maxStep = step;
            }
            Assert.True(maxStep < 0.02f, $"Expected smooth crossfade ramp, max sample step was {maxStep}");
        }

        [Fact]
        public void StitchBatch_ZeroPauseAndFade_IsExactSampleForSampleConcatenation()
        {
            float[] a = { 0.1f, 0.2f, 0.3f, 0.4f };
            float[] b = { -0.5f, -0.6f, -0.7f };
            float[] c = { 0.9f, 0.8f };

            float[] stitched = AudioBoundaryStitcher.StitchBatch(
                new[]
                {
                    (a, AudioBoundaryKind.None),
                    (b, AudioBoundaryKind.Sentence),
                    (c, AudioBoundaryKind.SubChunk)
                },
                sampleRate: 32000, sentencePauseMs: 0, boundaryFadeMs: 0);

            Assert.Equal(a.Concat(b).Concat(c).ToArray(), stitched);
        }

        [Fact]
        public void StreamingStitcher_MatchesBatchBitForBit_AcrossMixedBoundariesAndChunkSizes()
        {
            const int sampleRate = 48000;
            const int pauseMs = 150;
            const int fadeMs = 15; // 720 samples

            float[] u0 = Enumerable.Range(0, 1500).Select(i => MathF.Sin(i * 0.03f)).ToArray();
            float[] u1 = Enumerable.Range(0, 1800).Select(i => MathF.Cos(i * 0.05f)).ToArray();
            float[] u2 = Enumerable.Range(0, 300).Select(i => 0.4f).ToArray(); // shorter than FadeSamples (720)
            float[] u3 = Enumerable.Range(0, 1200).Select(i => -0.3f).ToArray();

            var units = new List<(float[] Audio, AudioBoundaryKind BoundaryBefore)>
            {
                (u0, AudioBoundaryKind.None),
                (u1, AudioBoundaryKind.SubChunk),
                (u2, AudioBoundaryKind.Sentence),
                (u3, AudioBoundaryKind.Sentence)
            };

            float[] batch = AudioBoundaryStitcher.StitchBatch(units, sampleRate, pauseMs, fadeMs);

            // Stream the same units in small arbitrary slices (e.g., 250 samples per piece)
            var stitcher = new AudioBoundaryStitcher(sampleRate, pauseMs, fadeMs);
            var streamed = new List<float>();

            for (int u = 0; u < units.Count; u++)
            {
                AudioBoundaryKind outgoing = u + 1 < units.Count ? units[u + 1].BoundaryBefore : AudioBoundaryKind.None;
                bool holdBack = outgoing != AudioBoundaryKind.None;
                float[] src = units[u].Audio;

                for (int offset = 0; offset < src.Length; offset += 250)
                {
                    int len = Math.Min(250, src.Length - offset);
                    float[] ready = stitcher.WriteChunk(src.AsSpan(offset, len), holdBack);
                    streamed.AddRange(ready);
                }

                float[] boundary = stitcher.CompleteUnit(outgoing);
                streamed.AddRange(boundary);
            }

            Assert.Equal(batch.Length, streamed.Count);
            for (int i = 0; i < batch.Length; i++)
                Assert.Equal(batch[i], streamed[i]);
        }

        [Fact]
        public void StreamingStitcher_FirstChunkEmitsImmediatelyWithoutTtfaDelay()
        {
            var stitcher = new AudioBoundaryStitcher(sampleRate: 48000, sentencePauseMs: 200, boundaryFadeMs: 10);
            float[] firstChunk = Enumerable.Repeat(0.5f, 4800).ToArray(); // 100ms chunk

            // Even with holdBackTail=true (multi-sentence), first chunk emits 4800 - 480 = 4320 samples immediately!
            float[] emitted = stitcher.WriteChunk(firstChunk, holdBackTail: true);
            Assert.Equal(4320, emitted.Length);
        }

        // ============================================================
        // 3. TtsEngineV1 batch & streaming boundary integration
        // ============================================================

        private sealed class FakeInferenceEngineV1 : InferenceEngineV1
        {
            private int _sentenceCounter;
            private readonly int _samplesPerSentence;

            public FakeInferenceEngineV1(int samplesPerSentence = 1000)
            {
                _samplesPerSentence = samplesPerSentence;
            }

            public override long[] RunT2S(long[] textSeq, float[,] textBert, long[] refSeq, float[,] refBert,
                float[] sslContent, PhoneLanguage[]? languageTags = null, TtsOptions? options = null)
            {
                int tag = System.Threading.Interlocked.Increment(ref _sentenceCounter);
                return new long[] { tag, tag + 100 };
            }

            public override void RunT2SStreamingTokens(
                long[] textSeq, float[,] textBert,
                long[] refSeq, float[,] refBert, float[] sslContent,
                int chunkSize,
                Action<long[], bool> onTokenChunk,
                Action? onRetry = null,
                PhoneLanguage[]? languageTags = null,
                TtsOptions? options = null)
            {
                int tag = System.Threading.Interlocked.Increment(ref _sentenceCounter);
                // Emit in two streaming pieces to exercise incremental watermarking + boundary stitching
                onTokenChunk(new long[] { tag }, false);
                onTokenChunk(new long[] { tag, tag + 100 }, true);
            }

            public override float[] RunVocoder(long[] textSeq, long[] predSemantic, float[] refAudio32k,
                out int audioLength, float[]? ge = null, float[]? geAdvanced = null, float speed = 1.0f)
            {
                int tag = (int)predSemantic[0];
                audioLength = predSemantic.Length == 1 ? _samplesPerSentence / 2 : _samplesPerSentence;
                float[] buf = ArrayPool<float>.Shared.Rent(audioLength);
                Array.Fill(buf, tag * 0.1f, 0, audioLength);
                return buf;
            }

            public override void ReturnAudioBuffer(float[] buffer)
            {
                if (buffer != null) ArrayPool<float>.Shared.Return(buffer);
            }
        }

        private static TtsEngineV1 CreateFakeV1Engine(string tempDir, TTSConfig config, int samplesPerSentence = 1000)
        {
            Directory.CreateDirectory(tempDir);
            string jiebaDir = Path.Combine(tempDir, "jieba");
            Directory.CreateDirectory(jiebaDir);
            File.WriteAllText(Path.Combine(jiebaDir, "dict.txt"), "你 100 r\n好 100 a\n世 100 n\n界 100 n\n");
            File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_start.json"), "{\"S-n\": -1.0}");
            File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_trans.json"), "{\"S-n\": {\"S-n\": -1.0}}");
            File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_emit.json"), "{\"S-n\": {}}");
            File.WriteAllText(Path.Combine(jiebaDir, "char_state_tab.json"), "{}");
            File.WriteAllText(Path.Combine(jiebaDir, "prob_trans.json"),
                "{\"B\": {\"E\": -0.5, \"M\": -0.5}, \"E\": {\"B\": -0.5, \"S\": -0.5}, \"M\": {\"E\": -0.5, \"M\": -0.5}, \"S\": {\"B\": -0.5, \"S\": -0.5}}");
            File.WriteAllText(Path.Combine(jiebaDir, "prob_emit.json"), "{\"B\": {}, \"E\": {}, \"M\": {}, \"S\": {}}");

            string vocabPath = Path.Combine(tempDir, "vocab.txt");
            File.WriteAllText(vocabPath, "ni\tn i\nhao\th ao\nshi\tsh ir\njie\tj ie\n");
            string pinyinPath = Path.Combine(tempDir, "pinyin.dict");
            File.WriteAllText(pinyinPath, "你\tni3\n好\thao3\n世\tshi4\n界\tjie4\n");
            string polyPath = Path.Combine(tempDir, "polyphonic.json");
            File.WriteAllText(polyPath, "{}");
            string cmuPath = Path.Combine(tempDir, "cmudict.dict");
            File.WriteAllText(cmuPath, "hello HH AH0 L OW1\n");

            var zh = new ChineseG2P(vocabPath, pinyinPath, "", polyPath, jiebaDir);
            var en = new EnglishG2P(cmuPath);
            var mixed = new MixedLanguageG2P(zh, en, null, new[] { "zh", "en" });

            var fakeInfer = new FakeInferenceEngineV1(samplesPerSentence);
            var v1 = new TtsEngineV1(fakeInfer);
            SetPrivateField(v1, "_config", config);
            SetPrivateField(v1, "_chineseG2p", zh);
            SetPrivateField(v1, "_englishG2p", en);
            SetPrivateField(v1, "_mixedG2p", mixed);
            SetPrivateField(v1, "_currentAvatarId", "default");
            SetPrivateField(v1, "_currentReferenceId", "default");
            return v1;
        }

        [Fact]
        public async Task TtsEngineV1_MultiSentence_BatchAndStreamApplyConfiguredPauseAndFadeWithNoHardcodedTailPadding()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v1_stitch_{Guid.NewGuid():N}");
            try
            {
                var config = new TTSConfig
                {
                    DefaultAvatarId = "default",
                    SentencePauseMs = 50, // 1600 samples @ 32 kHz (distinct from old hardcoded 6400)
                    BoundaryFadeMs = 10   // 320 samples @ 32 kHz
                };
                config.Avatars.Add(new Avatar
                {
                    Id = "default",
                    DefaultReferenceId = "default",
                    References = new List<ReferenceAudio>
                    {
                        new ReferenceAudio { Id = "default", AudioPath = "ref.wav", Text = "你好", Language = "zh" }
                    }
                });

                const int samplesPerSentence = 1000;
                const int expectedPauseSamples = 1600; // 50 ms @ 32 kHz
                string text = "你好世界。你好世界。你好世界。";

                using var v1Batch = CreateFakeV1Engine(tempDir, config, samplesPerSentence);
                using var v1Stream = CreateFakeV1Engine(tempDir, config, samplesPerSentence);

                var options = new TtsOptions { Speed = 1.0f, StreamingChunkSize = 1 };

                var batchResult = await v1Batch.PredictAsync(text, options);
                var streamSamples = new List<float>();
                await foreach (var chunk in v1Stream.PredictStreamAsync(text, options))
                    streamSamples.AddRange(chunk);

                // 3 sentences * 1000 + 2 pauses * 1600 = 6200 (NO trailing silence after 3rd sentence, NO 6400 tail padding)
                int expectedTotal = 3 * samplesPerSentence + 2 * expectedPauseSamples;
                Assert.Equal(expectedTotal, batchResult.Audio.Length);
                Assert.Equal(expectedTotal, streamSamples.Count);

                // Bit-for-bit parity between V1 batch and V1 streaming
                for (int i = 0; i < expectedTotal; i++)
                    Assert.Equal(batchResult.Audio[i], streamSamples[i]);

                // Verify silence regions between sentence 1->2 and sentence 2->3
                for (int i = 1000; i < 1000 + expectedPauseSamples; i++)
                    Assert.Equal(0f, batchResult.Audio[i]);
                for (int i = 3600; i < 3600 + expectedPauseSamples; i++)
                    Assert.Equal(0f, batchResult.Audio[i]);

                // Verify final sentence ends with its non-zero waveform (no trailing silence)
                Assert.Equal(0.3f, batchResult.Audio[^1], precision: 5);
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task TtsEngineV1_ZeroPauseAndFade_ProducesExactRawConcatenation()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v1_raw_{Guid.NewGuid():N}");
            try
            {
                var config = new TTSConfig { DefaultAvatarId = "default" };
                config.Avatars.Add(new Avatar
                {
                    Id = "default",
                    DefaultReferenceId = "default",
                    References = new List<ReferenceAudio>
                    {
                        new ReferenceAudio { Id = "default", AudioPath = "ref.wav", Text = "你好", Language = "zh" }
                    }
                });

                const int samplesPerSentence = 800;
                string text = "你好世界。你好世界。";
                var options = new TtsOptions
                {
                    Speed = 1.0f,
                    StreamingChunkSize = 1,
                    SentencePauseMs = 0,
                    BoundaryFadeMs = 0
                };

                using var v1Batch = CreateFakeV1Engine(tempDir, config, samplesPerSentence);
                using var v1Stream = CreateFakeV1Engine(tempDir, config, samplesPerSentence);

                var batchResult = await v1Batch.PredictAsync(text, options);
                var streamSamples = new List<float>();
                await foreach (var chunk in v1Stream.PredictStreamAsync(text, options))
                    streamSamples.AddRange(chunk);

                Assert.Equal(2 * samplesPerSentence, batchResult.Audio.Length);
                Assert.Equal(2 * samplesPerSentence, streamSamples.Count);
                Assert.Equal(0.1f, batchResult.Audio[0], precision: 5);
                Assert.Equal(0.1f, batchResult.Audio[samplesPerSentence - 1], precision: 5);
                Assert.Equal(0.2f, batchResult.Audio[samplesPerSentence], precision: 5);
                Assert.Equal(0.2f, batchResult.Audio[^1], precision: 5);
                Assert.Equal(batchResult.Audio, streamSamples.ToArray());
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }
    }
}

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Utils;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// 验证 TtsEngineV2（V2 与 V5 模式）和 TtsEngineV1 在加载参考音频时，
    /// 仅对送入 SSL (HuBERT) 的 16 kHz 缓冲执行自适应 RMS 尾部静音补齐，
    /// 同时保持 V2 referSpec、V5 32 kHz 前端/ReferMelFrames、V1 说话人嵌入与 V1 prompt 嵌入完全不补齐。
    /// </summary>
    public class ReferenceSslPaddingTests
    {
        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            field.SetValue(target, value);
        }

        private static T GetPrivateField<T>(object target, string name)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            return (T)field.GetValue(target)!;
        }

        private sealed class RecordingSslEncoder : ISslEncoder
        {
            public string ComputeBackend => "MockSsl";
            public float[]? LastAudio16k { get; private set; }

            public float[] Extract(float[] audio16k)
            {
                LastAudio16k = (float[])audio16k.Clone();
                int frames = Math.Max(1, (audio16k.Length - 80) / 320);
                return new float[768 * frames];
            }
        }

        private sealed class RecordingVqEncoder : IVqEncoder
        {
            public string ComputeBackend => "MockVq";
            public int LastSslFrames { get; private set; }

            public long[] Encode(float[] sslContent)
            {
                LastSslFrames = sslContent.Length / 768;
                int codes = Math.Max(1, LastSslFrames / 2);
                return Enumerable.Range(1, codes).Select(i => (long)i).ToArray();
            }
        }

        private sealed class RecordingV5Frontend : IV5Frontend
        {
            public string ComputeBackend => "MockV5Frontend";
            public float[]? LastAudio32k { get; private set; }

            public (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k)
            {
                LastAudio32k = (float[])audio32k.Clone();
                // 模拟 32kHz 100Hz mel 网格 (hop=320) 与 50Hz spec 网格 (hop=640)
                int melLen = Math.Max(1, audio32k.Length / 320);
                int specLen = Math.Max(1, audio32k.Length / 640);
                return (new float[1025 * specLen], specLen, new float[100 * melLen], melLen);
            }
        }

        private sealed class RecordingInferenceEngineV1 : InferenceEngineV1
        {
            public float[]? LastHubertAudio16k { get; private set; }
            public float[]? LastSpeakerAudio16k { get; private set; }
            public float[]? LastPromptAudio32k { get; private set; }

            public override float[] GetHubertContent(float[] audio16k)
            {
                LastHubertAudio16k = (float[])audio16k.Clone();
                return new float[768 * 4];
            }

            public override float[] GetSpeakerEmbedding(float[] audio16k)
            {
                LastSpeakerAudio16k = (float[])audio16k.Clone();
                return new float[20480];
            }

            public override (float[] ge, float[] ge_advanced) GetPromptEmbedding(float[] audio32k, float[] svEmb)
            {
                LastPromptAudio32k = (float[])audio32k.Clone();
                return (new float[512], new float[512]);
            }
        }

        private static (ChineseG2P Zh, EnglishG2P En) CreateMinimalG2P(string tempDir)
        {
            Directory.CreateDirectory(tempDir);

            string vocabPath = Path.Combine(tempDir, "vocab.txt");
            File.WriteAllText(vocabPath, "ni\tn i\nhao\th ao\n");

            string pinyinPath = Path.Combine(tempDir, "pinyin.dict");
            File.WriteAllText(pinyinPath, "你\tni3\n好\thao3\n");

            string polyPath = Path.Combine(tempDir, "polyphonic.json");
            File.WriteAllText(polyPath, "{}");

            string cmuPath = Path.Combine(tempDir, "cmudict.dict");
            File.WriteAllText(cmuPath, "hello HH AH0 L OW1\n");

            var zh = new ChineseG2P(vocabPath, pinyinPath, "", polyPath, TestJiebaResources.ResolveJiebaDir());
            var en = new EnglishG2P(cmuPath);
            return (zh, en);
        }

        private static float[] CreateActiveWithTrailingSilence(int sampleRate, int activeMs, int trailingSilenceMs, float amplitude = 0.25f)
        {
            int activeSamples = sampleRate * activeMs / 1000;
            int silenceSamples = sampleRate * trailingSilenceMs / 1000;
            var samples = new float[activeSamples + silenceSamples];
            for (int i = 0; i < activeSamples; i++)
            {
                samples[i] = (float)Math.Sin(2.0 * Math.PI * 440.0 * i / sampleRate) * amplitude;
            }
            return samples;
        }

        private static TTSConfig CreateRefConfig(string tempDir, string wavFileName, int targetSilenceMs = 600, float thresholdDb = -45f)
        {
            var config = new TTSConfig
            {
                ResourcesDir = tempDir,
                DefaultAvatarId = "default",
                ReferenceSslTrailingSilenceMs = targetSilenceMs,
                ReferenceSslSilenceThresholdDb = thresholdDb
            };
            config.Avatars.Add(new Avatar
            {
                Id = "default",
                DefaultReferenceId = "ref",
                References = new List<ReferenceAudio>
                {
                    new ReferenceAudio
                    {
                        Id = "ref",
                        AudioPath = wavFileName,
                        Text = "你好",
                        Language = "zh"
                    }
                }
            });
            return config;
        }

        [Theory]
        [InlineData(0, 600, 9600)]     // 紧凑裁剪：补满 600ms (9600 samples)
        [InlineData(250, 600, 5600)]   // 已有 250ms 静音：仅补 350ms (5600 samples)
        [InlineData(700, 600, 0)]      // 已有 700ms 静音：不补齐
        [InlineData(0, 0, 0)]          // 0ms 禁用：不补齐
        public void TtsEngineV2_PrepareReferenceState_PadsOnlySslInput_AndKeepsReferSpecUnpadded(
            int existingSilenceMs,
            int targetSilenceMs,
            int expectedAddedSamples)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_sslpad_v2_{Guid.NewGuid():N}");
            try
            {
                var (zh, en) = CreateMinimalG2P(tempDir);
                string wavPath = Path.Combine(tempDir, "avatars", "default", "references", "ref.wav");
                Directory.CreateDirectory(Path.GetDirectoryName(wavPath)!);

                // 保存 32kHz WAV，以便验证 16kHz SSL 补齐与 32kHz referSpec 不补齐
                float[] raw32k = CreateActiveWithTrailingSilence(32000, activeMs: 500, trailingSilenceMs: existingSilenceMs);
                AudioHelper.SaveWav(wavPath, raw32k, 32000);

                float[] unpadded16k = AudioHelper.ReadWav(wavPath, 16000);
                var config = CreateRefConfig(tempDir, "ref.wav", targetSilenceMs);

                using var tts = new TtsEngineV2();
                var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
                var ssl = new RecordingSslEncoder();
                var vq = new RecordingVqEncoder();
                SetPrivateField(inner, "_sslBackend", (ISslEncoder)ssl);
                SetPrivateField(inner, "_vqEncoderBackend", (IVqEncoder)vq);
                SetPrivateField(tts, "_config", config);
                SetPrivateField(tts, "_chineseG2p", zh);
                SetPrivateField(tts, "_englishG2p", en);
                SetPrivateField(tts, "_mixedG2p", new MixedLanguageG2P(zh, en, null, new[] { "zh", "en" }));

                var state = tts.EnsureReference(null, null);

                Assert.NotNull(ssl.LastAudio16k);
                Assert.Equal(unpadded16k.Length + expectedAddedSamples, ssl.LastAudio16k!.Length);
                for (int i = unpadded16k.Length; i < ssl.LastAudio16k.Length; i++)
                {
                    Assert.Equal(0f, ssl.LastAudio16k[i]);
                }

                // 验证 V2 referSpec 使用的是未补齐的 32kHz 音频（pad=(2048-640)/2，帧数 = raw32k.Length / 640）
                int expectedSpecFrames = raw32k.Length / 640;
                Assert.Equal(expectedSpecFrames, state.ReferSpec.GetLength(1));
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void TtsEngineV2_PrepareReferenceState_V5_PadsOnlySslInput_AndKeepsReferMelFramesUnpadded()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_sslpad_v5_{Guid.NewGuid():N}");
            try
            {
                var (zh, en) = CreateMinimalG2P(tempDir);
                string wavPath = Path.Combine(tempDir, "avatars", "default", "references", "ref.wav");
                Directory.CreateDirectory(Path.GetDirectoryName(wavPath)!);

                // 500ms 紧凑裁剪 32kHz 参考音频
                float[] raw32k = CreateActiveWithTrailingSilence(32000, activeMs: 500, trailingSilenceMs: 0);
                AudioHelper.SaveWav(wavPath, raw32k, 32000);
                float[] unpadded16k = AudioHelper.ReadWav(wavPath, 16000);

                var config = CreateRefConfig(tempDir, "ref.wav", targetSilenceMs: 600);

                using var tts = new TtsEngineV2();
                var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
                var ssl = new RecordingSslEncoder();
                var vq = new RecordingVqEncoder();
                var v5Frontend = new RecordingV5Frontend();
                SetPrivateField(inner, "_isV5", true);
                SetPrivateField(inner, "_sslBackend", (ISslEncoder)ssl);
                SetPrivateField(inner, "_vqEncoderBackend", (IVqEncoder)vq);
                SetPrivateField(inner, "_v5FrontendBackend", (IV5Frontend)v5Frontend);
                SetPrivateField(tts, "_config", config);
                SetPrivateField(tts, "_chineseG2p", zh);
                SetPrivateField(tts, "_englishG2p", en);
                SetPrivateField(tts, "_mixedG2p", new MixedLanguageG2P(zh, en, null, new[] { "zh", "en" }));

                var state = tts.EnsureReference(null, null);

                // 16kHz SSL 输入获得 600ms (9600 samples) 尾部静音补齐
                Assert.NotNull(ssl.LastAudio16k);
                Assert.Equal(unpadded16k.Length + 9600, ssl.LastAudio16k!.Length);

                // V5 32kHz 前端输入与 ReferMelFrames 保持完全未补齐
                Assert.NotNull(v5Frontend.LastAudio32k);
                Assert.Equal(raw32k.Length, v5Frontend.LastAudio32k!.Length);
                Assert.NotNull(state.V5Prompt);
                Assert.Equal(raw32k.Length / 320, state.V5Prompt!.ReferMelFrames);
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void TtsEngineV1_PrepareReference_PadsOnlyHubertInput_AndKeepsSpeakerAndPromptEmbeddingsUnpadded()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_sslpad_v1_{Guid.NewGuid():N}");
            try
            {
                var (zh, en) = CreateMinimalG2P(tempDir);
                string wavPath = Path.Combine(tempDir, "avatars", "default", "references", "ref.wav");
                Directory.CreateDirectory(Path.GetDirectoryName(wavPath)!);

                // 500ms 紧凑裁剪 32kHz 参考音频
                float[] raw32k = CreateActiveWithTrailingSilence(32000, activeMs: 500, trailingSilenceMs: 0);
                AudioHelper.SaveWav(wavPath, raw32k, 32000);
                float[] unpadded16k = AudioHelper.ReadWav(wavPath, 16000);

                var config = CreateRefConfig(tempDir, "ref.wav", targetSilenceMs: 600);
                var fakeEngine = new RecordingInferenceEngineV1();

                using var v1 = new TtsEngineV1(fakeEngine);
                SetPrivateField(v1, "_config", config);
                SetPrivateField(v1, "_chineseG2p", zh);
                SetPrivateField(v1, "_englishG2p", en);
                SetPrivateField(v1, "_mixedG2p", new MixedLanguageG2P(zh, en, null, new[] { "zh", "en" }));

                var prepareMethod = typeof(TtsEngineV1).GetMethod(
                    "PrepareReference",
                    BindingFlags.Instance | BindingFlags.NonPublic,
                    binder: null,
                    types: new[] { typeof(string), typeof(string) },
                    modifiers: null)!;
                prepareMethod.Invoke(v1, new object?[] { null, null });

                // HuBERT SSL 收到补齐 600ms (9600 samples) 后的独立缓冲
                Assert.NotNull(fakeEngine.LastHubertAudio16k);
                Assert.Equal(unpadded16k.Length + 9600, fakeEngine.LastHubertAudio16k!.Length);
                for (int i = unpadded16k.Length; i < fakeEngine.LastHubertAudio16k.Length; i++)
                {
                    Assert.Equal(0f, fakeEngine.LastHubertAudio16k[i]);
                }

                // 说话人嵌入收到未补齐且未被原地修改的 16kHz 音频
                Assert.NotNull(fakeEngine.LastSpeakerAudio16k);
                Assert.Equal(unpadded16k.Length, fakeEngine.LastSpeakerAudio16k!.Length);
                var storedRef16k = GetPrivateField<float[]>(v1, "_refAudio16k");
                Assert.Equal(unpadded16k.Length, storedRef16k.Length);

                // Prompt 嵌入收到未补齐的 32kHz 音频
                Assert.NotNull(fakeEngine.LastPromptAudio32k);
                Assert.Equal(raw32k.Length, fakeEngine.LastPromptAudio32k!.Length);
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }
    }
}

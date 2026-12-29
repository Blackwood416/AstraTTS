using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.BERT;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.TextNorm;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// V2 分句/预算切分与严格参考音频准备的纯逻辑及假后端端到端测试。
    /// 不依赖外部模型权重，在 CI 环境下可直接完整执行。
    /// </summary>
    public class V2SentenceChunkingAndReferenceTests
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

        private static readonly string SharedJiebaDir = TestJiebaResources.ResolveJiebaDir();

        /// <summary>创建仅包含少量常用词条的临时 G2P 词典，避免依赖外部 resources/shared/g2p。</summary>
        private static (ChineseG2P Zh, EnglishG2P En, MixedLanguageG2P Mixed) CreateMinimalG2P(
            string tempDir, IEnumerable<string>? languages = null)
        {
            Directory.CreateDirectory(tempDir);
            string vocabPath = Path.Combine(tempDir, "vocab.txt");
            File.WriteAllText(vocabPath,
                "ni\tn i\n" +
                "hao\th ao\n" +
                "shi\tsh ir\n" +
                "jie\tj ie\n" +
                "ce\tc e\n" +
                "yi\ty i\n" +
                "er\ter\n" +
                "san\ts an\n" +
                "ta\tt a\n" +
                "shuo\tsh uo\n" +
                "zhong\tzh ong\n" +
                "wen\tw en\n");

            string pinyinPath = Path.Combine(tempDir, "pinyin.dict");
            File.WriteAllText(pinyinPath,
                "你\tni3\n" +
                "好\thao3\n" +
                "世\tshi4\n" +
                "界\tjie4\n" +
                "测\tce4\n" +
                "试\tshi4\n" +
                "一\tyi1\n" +
                "二\ter4\n" +
                "三\tsan1\n" +
                "他\tta1\n" +
                "说\tshuo1\n" +
                "中\tzhong1\n" +
                "文\twen2\n");

            string polyPath = Path.Combine(tempDir, "polyphonic.json");
            File.WriteAllText(polyPath, "{}");

            string cmuPath = Path.Combine(tempDir, "cmudict.dict");
            File.WriteAllText(cmuPath,
                "hello HH AH0 L OW1\n" +
                "world W ER1 L D\n" +
                "test T EH1 S T\n" +
                "sentence S EH1 N T AH0 N S\n" +
                "chunk CH AH1 NG K\n" +
                "alpha AE1 L F AH0\n" +
                "beta B EY1 T AH0\n" +
                "gamma G AE1 M AH0\n" +
                "delta D EH1 L T AH0\n" +
                "word W ER1 D\n");

            var zh = new ChineseG2P(vocabPath, pinyinPath, "", polyPath, SharedJiebaDir);
            var en = new EnglishG2P(cmuPath);
            var mixed = new MixedLanguageG2P(zh, en, null, languages ?? new[] { "zh", "en" });
            return (zh, en, mixed);
        }

        private static void WriteMinimalWav(string path, int sampleRate = 16000, int samples = 1600)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            using var fs = File.Create(path);
            using var bw = new BinaryWriter(fs);
            int byteRate = sampleRate * 2;
            int dataSize = samples * 2;
            bw.Write(Encoding.ASCII.GetBytes("RIFF"));
            bw.Write(36 + dataSize);
            bw.Write(Encoding.ASCII.GetBytes("WAVE"));
            bw.Write(Encoding.ASCII.GetBytes("fmt "));
            bw.Write(16);
            bw.Write((short)1); // PCM
            bw.Write((short)1); // Mono
            bw.Write(sampleRate);
            bw.Write(byteRate);
            bw.Write((short)2); // BlockAlign
            bw.Write((short)16); // BitsPerSample
            bw.Write(Encoding.ASCII.GetBytes("data"));
            bw.Write(dataSize);
            for (int i = 0; i < samples; i++)
                bw.Write((short)(Math.Sin(2 * Math.PI * 440.0 * i / sampleRate) * 1000));
        }

        private static void WriteNpyFloat32(string path, float[] data)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            string dict = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({data.Length},), }}";
            int preambleLen = 10; // 6 magic + 2 version + 2 headerLen
            int padLen = 16 - ((preambleLen + dict.Length + 1) % 16);
            if (padLen == 16) padLen = 0;
            string header = dict + new string(' ', padLen) + "\n";
            byte[] headerBytes = Encoding.ASCII.GetBytes(header);

            using var fs = File.Create(path);
            using var bw = new BinaryWriter(fs);
            bw.Write(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y' });
            bw.Write((byte)1);
            bw.Write((byte)0);
            bw.Write((ushort)headerBytes.Length);
            bw.Write(headerBytes);
            foreach (float v in data) bw.Write(v);
        }

        private sealed class FakeSslEncoder : ISslEncoder
        {
            public string ComputeBackend => "fake";
            public float[] Extract(float[] audio16k) => new float[768 * 4];
        }

        private sealed class FakeVqEncoder : IVqEncoder
        {
            public string ComputeBackend => "fake";
            public long[] PromptCodes { get; set; } = Enumerable.Range(1, 20).Select(i => (long)i).ToArray();
            public long[] Encode(float[] sslContent) => (long[])PromptCodes.Clone();
        }

        private sealed class RecordingGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";
            public readonly List<int> RecordedTextLengths = new();
            public readonly List<int> RecordedPromptLengths = new();

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
            {
                RecordedTextLengths.Add(phonemeIds.Length);
                RecordedPromptLengths.Add(prompts.Length);

                var topkVals = new float[50];
                Array.Fill(topkVals, -1e9f);
                var topkIdx = new long[50];
                topkVals[0] = 10.0f;
                topkIdx[0] = 10; // first semantic token

                return new GptEncoderOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KCache = new float[24 * 1024 * 512],
                    VCache = new float[24 * 1024 * 512],
                    XLen = new long[] { phonemeIds.Length },
                    YLen = new long[] { prompts.Length }
                };
            }
        }

        private sealed class DeterministicGptStep : IGptStep
        {
            public string ComputeBackend => "fake";
            public int TokensPerChunk { get; set; } = 12;

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
            {
                var topkVals = new float[50];
                Array.Fill(topkVals, -1e9f);
                var topkIdx = new long[50];
                topkVals[0] = 10.0f;
                // 在达到 TokensPerChunk - 1 步后输出 EOS (1024)
                topkIdx[0] = (idx + 1 >= TokensPerChunk) ? 1024 : (10 + idx + 1);
                return new GptStepOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KNew = new float[24 * 512],
                    VNew = new float[24 * 512],
                    WriteIdx = xLen + yLen + idx
                };
            }
        }

        internal sealed class RecordingSovits : ISovits
        {
            public string ComputeBackend => "fake";
            public int CallCount { get; private set; }
            public readonly List<int> TextLengths = new();
            public Func<long[], float[]>? SynthesizeAudioFactory { get; set; }
            public Func<long[], bool, float[]>? StreamAudioFactory { get; set; }

            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen,
                float[]? svEmb, float noiseScale)
            {
                CallCount++;
                TextLengths.Add(textSeq.Length);
                if (SynthesizeAudioFactory != null)
                    return SynthesizeAudioFactory(codes);
                int tag = CallCount;
                var pcm = new float[codes.Length * 4];
                Array.Fill(pcm, tag);
                return pcm;
            }

            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen,
                float[]? svEmb, float noiseScale)
            {
                CallCount++;
                TextLengths.Add(textSeq.Length);
                return new RecordingVitsStream(CallCount, StreamAudioFactory);
            }

            private sealed class RecordingVitsStream : IVitsStream
            {
                private readonly int _tag;
                private readonly Func<long[], bool, float[]>? _factory;
                public RecordingVitsStream(int tag, Func<long[], bool, float[]>? factory)
                {
                    _tag = tag;
                    _factory = factory;
                }
                public float[] Push(long[] newCodes, bool isFinal)
                {
                    if (_factory != null)
                        return _factory(newCodes, isFinal);
                    if (newCodes.Length == 0) return Array.Empty<float>();
                    var pcm = new float[newCodes.Length * 4];
                    Array.Fill(pcm, _tag);
                    return pcm;
                }
                public void Dispose() { }
            }
        }

        private static (TtsEngineV2 Tts, RecordingGptEncoder GptEnc, RecordingSovits Sovits) CreateFakePipelineEngine(
            string tempDir, int refPhoneLen = 10, int promptCodeLen = 20, int tokensPerChunk = 12)
        {
            var (zh, en, mixed) = CreateMinimalG2P(tempDir);
            var config = new TTSConfig
            {
                ResourcesDir = tempDir,
                DefaultAvatarId = "default",
                StreamPipeline = false
            };
            config.Inference.MaxRetries = 1;
            config.Inference.MinTokenMultiplierChinese = 0.1f;
            config.Inference.MinTokenMultiplierEnglish = 0.1f;
            config.Inference.MinTokenMultiplierJapanese = 0.1f;
            config.Inference.MinTokenMultiplierOther = 0.1f;
            config.Avatars.Add(new Avatar
            {
                Id = "default",
                DefaultReferenceId = "default",
                References = new List<ReferenceAudio>
                {
                    new ReferenceAudio { Id = "default", AudioPath = "ref.wav", Text = "你好世界", Language = "zh" }
                }
            });

            var tts = new TtsEngineV2();
            var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
            var gptEnc = new RecordingGptEncoder();
            var gptStep = new DeterministicGptStep { TokensPerChunk = tokensPerChunk };
            var sovits = new RecordingSovits();

            SetPrivateField(inner, "_config", config);
            SetPrivateField(inner, "_gptEncoderBackend", (IGptEncoder)gptEnc);
            SetPrivateField(inner, "_gptStepBackend", (IGptStep)gptStep);
            SetPrivateField(inner, "_sovitsBackend", (ISovits)sovits);

            SetPrivateField(tts, "_config", config);
            SetPrivateField(tts, "_chineseG2p", zh);
            SetPrivateField(tts, "_englishG2p", en);
            SetPrivateField(tts, "_mixedG2p", mixed);

            var refState = new ReferenceState(
                "default", "default",
                Enumerable.Range(1, refPhoneLen).Select(i => (long)i).ToArray(),
                new float[refPhoneLen, 1024],
                Enumerable.Range(1, promptCodeLen).Select(i => (long)i).ToArray(),
                new float[1025, 4],
                null,
                null);
            GetPrivateField<ReferenceCache>(tts, "_referenceCache").Add("default", "default", refState);

            return (tts, gptEnc, sovits);
        }

        // ============================================================
        // 1. V2 多句分句与流式/非流式端到端测试 (Requirements 1, 2, 3)
        // ============================================================

        [Fact]
        public async Task PredictAsync_TenSentences_SynthesizesAllChunksInOrderAndAccumulatesStats()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_10s_{Guid.NewGuid():N}");
            try
            {
                var (tts, gptEnc, sovits) = CreateFakePipelineEngine(tempDir, refPhoneLen: 10, promptCodeLen: 20, tokensPerChunk: 12);
                using (tts)
                {
                    string tenSentences = string.Join("", Enumerable.Range(1, 10).Select(i => "你好世界。"));
                    var options = new TtsOptions { Speed = 1.0f };

                    var result = await tts.PredictAsync(tenSentences, options);

                    int expectedPauseSamples = AudioBoundaryStitcher.MsToSamples(
                        tts.SamplingRate, AudioBoundaryStitcher.DefaultSentencePauseMs);
                    int expectedTotalSamples = 10 * 12 * 4 + 9 * expectedPauseSamples;

                    Assert.Equal(10, gptEnc.RecordedTextLengths.Count);
                    Assert.Equal(10, sovits.CallCount);
                    Assert.Equal(10 * 12, result.TokenCount);
                    Assert.Equal(expectedTotalSamples, result.Audio.Length);

                    // 验证第 1 句到第 2 句之间存在准确长度的静音停顿，且末句后无尾随静音
                    int firstPauseStart = 12 * 4;
                    Assert.Equal(0f, result.Audio[firstPauseStart - 1], precision: 5);
                    for (int i = firstPauseStart; i < firstPauseStart + expectedPauseSamples; i++)
                        Assert.Equal(0f, result.Audio[i]);
                    Assert.True(result.Audio[0] > 0f && result.Audio[0] <= 1f);
                    Assert.True(result.Audio[^1] > 0f && result.Audio[^1] <= 10f);

                    Assert.NotNull(result.Stats);
                    Assert.Equal(result.Audio.Length, result.Stats!.AudioSamples);
                    Assert.Equal(10, result.Stats.SovitsCalls);
                    Assert.True(result.Stats.GptSteps >= 10 * 11);
                    Assert.True(result.Stats.TotalMs >= 0);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task PredictStreamAsync_TenSentences_YieldsContinuouslyAndHonorsCancellation()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_stream_{Guid.NewGuid():N}");
            try
            {
                var (tts, gptEnc, sovits) = CreateFakePipelineEngine(tempDir, refPhoneLen: 10, promptCodeLen: 20, tokensPerChunk: 12);
                using (tts)
                {
                    string tenSentences = string.Join("", Enumerable.Range(1, 10).Select(i => "你好世界！"));
                    var options = new TtsOptions { Speed = 1.0f, StreamingChunkSize = 24 };

                    var received = new List<float[]>();
                    await foreach (var chunk in tts.PredictStreamAsync(tenSentences, options))
                    {
                        received.Add(chunk);
                    }

                    int expectedPauseSamples = AudioBoundaryStitcher.MsToSamples(
                        tts.SamplingRate, AudioBoundaryStitcher.DefaultSentencePauseMs);
                    int expectedTotalSamples = 10 * 12 * 4 + 9 * expectedPauseSamples;

                    Assert.Equal(10, gptEnc.RecordedTextLengths.Count);
                    Assert.Equal(10, sovits.CallCount);
                    Assert.Equal(expectedTotalSamples, received.Sum(c => c.Length));
                    float[] flattened = received.SelectMany(c => c).ToArray();
                    Assert.True(flattened[0] > 0f && flattened[0] <= 1f);
                    Assert.True(flattened[^1] > 0f && flattened[^1] <= 10f);

                    // 验证 CancellationToken 生效（收到第一句后取消，不应继续合成后续句子）
                    using var cts = new CancellationTokenSource();
                    int beforeCancel = gptEnc.RecordedTextLengths.Count;
                    int chunksBeforeCancel = 0;
                    await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
                    {
                        await foreach (var _ in tts.PredictStreamAsync(tenSentences, options, cts.Token))
                        {
                            chunksBeforeCancel++;
                            cts.Cancel();
                        }
                    });
                    Assert.Equal(1, chunksBeforeCancel);
                    Assert.True(gptEnc.RecordedTextLengths.Count - beforeCancel < 10);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task PredictAsyncAndStream_ZeroPauseAndFade_ReproducesExactRawConcatenation()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_raw_{Guid.NewGuid():N}");
            try
            {
                var (tts, _, _) = CreateFakePipelineEngine(tempDir, refPhoneLen: 10, promptCodeLen: 20, tokensPerChunk: 12);
                using (tts)
                {
                    string tenSentences = string.Join("", Enumerable.Range(1, 10).Select(i => "你好世界。"));
                    var options = new TtsOptions
                    {
                        Speed = 1.0f,
                        StreamingChunkSize = 24,
                        SentencePauseMs = 0,
                        BoundaryFadeMs = 0
                    };

                    var batch = await tts.PredictAsync(tenSentences, options);
                    Assert.Equal(10 * 12 * 4, batch.Audio.Length);
                    Assert.Equal(1f, batch.Audio[0]);
                    Assert.Equal(10f, batch.Audio[^1]);

                    var streamChunks = new List<float[]>();
                    await foreach (var c in tts.PredictStreamAsync(tenSentences, options))
                        streamChunks.Add(c);

                    float[] streamed = streamChunks.SelectMany(c => c).ToArray();
                    Assert.Equal(batch.Audio.Length, streamed.Length);
                    Assert.Equal(11f, streamed[0]);
                    Assert.Equal(20f, streamed[^1]);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task PredictAsync_SingleOversizedSentence_TriggersSecondaryChunkingAndCompletes()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_long_{Guid.NewGuid():N}");
            try
            {
                // 大 promptCodeLen=850 使剩余预算 = 1024 - 10 - 850 - 8 = 156，maxTargetPhones = 31
                var (tts, gptEnc, sovits) = CreateFakePipelineEngine(tempDir, refPhoneLen: 10, promptCodeLen: 850, tokensPerChunk: 10);
                using (tts)
                {
                    // 单句无句号，仅含逗号，音素总数远超 maxTargetPhones (31)
                    string longSentence = string.Join("，", Enumerable.Repeat("你好世界测试中文", 8));
                    // 显式指定较大的句间停顿 (500ms = 16000 样本) 与短交叉淡入淡出 (1ms = 32 样本)，
                    // 验证超长单句次级切分仅做短交叉淡入淡出，绝不插入整句静音停顿。
                    var options = new TtsOptions { Speed = 1.0f, SentencePauseMs = 500, BoundaryFadeMs = 1 };

                    var result = await tts.PredictAsync(longSentence, options);

                    int subChunks = gptEnc.RecordedTextLengths.Count;
                    Assert.True(subChunks > 1, "单句超长时应触发次级切分");
                    Assert.All(gptEnc.RecordedTextLengths, totalTextLen =>
                    {
                        // totalTextLen = refPhoneLen (10) + chunkPhoneLen
                        int chunkPhoneLen = totalTextLen - 10;
                        Assert.True(chunkPhoneLen <= 31, $"切分后的块音素数 {chunkPhoneLen} 超过预算 31");
                    });
                    Assert.Equal(subChunks * 10, result.TokenCount);
                    Assert.NotEmpty(result.Audio);

                    int fadeSamples = AudioBoundaryStitcher.MsToSamples(tts.SamplingRate, 1); // 32
                    int expectedCrossfadedLen = subChunks * (10 * 4) - (subChunks - 1) * fadeSamples;
                    Assert.Equal(expectedCrossfadedLen, result.Audio.Length);

                    // 同样验证 PredictStreamAsync 与批处理长度完全一致
                    var streamChunks = new List<float[]>();
                    await foreach (var c in tts.PredictStreamAsync(longSentence, options))
                        streamChunks.Add(c);
                    Assert.Equal(result.Audio.Length, streamChunks.Sum(c => c.Length));
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task PredictAsyncAndStream_48kHzSamplingRate_ScalesPauseSamplesCorrectly()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_48k_{Guid.NewGuid():N}");
            try
            {
                var (tts, _, _) = CreateFakePipelineEngine(tempDir, refPhoneLen: 10, promptCodeLen: 20, tokensPerChunk: 12);
                using (tts)
                {
                    var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
                    SetPrivateField(inner, "_modelConfig", new V2ModelConfig
                    {
                        Data = new DataConfig { SamplingRate = 48000 }
                    });

                    string twoSentences = "你好世界。你好世界。";
                    var options = new TtsOptions { Speed = 1.0f, SentencePauseMs = 100, BoundaryFadeMs = 0 };

                    Assert.Equal(48000, tts.SamplingRate);
                    var batch = await tts.PredictAsync(twoSentences, options);
                    var streamChunks = new List<float[]>();
                    await foreach (var c in tts.PredictStreamAsync(twoSentences, options))
                        streamChunks.Add(c);

                    // 100ms @ 48 kHz = 4800 silence samples
                    int expectedLen = 2 * (12 * 4) + 4800;
                    Assert.Equal(48000, batch.SampleRate);
                    Assert.Equal(expectedLen, batch.Audio.Length);
                    Assert.Equal(expectedLen, streamChunks.Sum(c => c.Length));
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void TrySplitOversizedChunk_SplitsOnSecondaryPunctuationWhitespaceAndMidpointWithoutBreakingTags()
        {
            // 1. 次级标点优先
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("alpha beta, gamma delta, epsilon", out var l1, out var r1));
            Assert.EndsWith(",", l1);
            Assert.False(string.IsNullOrWhiteSpace(r1));

            // 2. 无次级标点时按空白切分
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("alpha beta gamma delta", out var l2, out var r2));
            Assert.Equal("alpha beta", l2);
            Assert.Equal("gamma delta", r2);

            // 3. 无标点无空格时按中点切分
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("你好世界测试中文", out var l3, out var r3));
            Assert.Equal("你好世界", l3);
            Assert.Equal("测试中文", r3);

            // 4. 不破坏 {...} 标签
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("你好{zh 5.3}世界", out var l4, out var r4));
            Assert.DoesNotContain("{", l4.Replace("{zh 5.3}", ""));
            Assert.DoesNotContain("}", r4.Replace("{zh 5.3}", ""));

            // 5. 单个超长 {ja ...} 标签按次级标点切分并保留标签
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{ja こんにちは、世界、テストです}", out var l5, out var r5));
            Assert.StartsWith("{ja ", l5);
            Assert.EndsWith("}", l5);
            Assert.StartsWith("{ja ", r5);
            Assert.EndsWith("}", r5);
            Assert.Equal("{ja こんにちは、}", l5);
            Assert.Equal("{ja 世界、テストです}", r5);

            // 6. 单个超长无标点 {zh ...} 标签按中点切分并保留标签
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{zh 你好世界测试中文}", out var l6, out var r6));
            Assert.Equal("{zh 你好世界}", l6);
            Assert.Equal("{zh 测试中文}", r6);

            // 7. 单个超长 {en ...} 标签按空白切分并保留标签
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{en alpha beta gamma delta}", out var l7, out var r7));
            Assert.Equal("{en alpha beta}", l7);
            Assert.Equal("{en gamma delta}", r7);
        }

        [Fact]
        public void TrySplitOversizedChunk_PreservesNumericSeparatorsAndPairedPunctuation()
        {
            // 1. 千分位逗号（1,000,000）位于中点附近时，不拆开数字，回退到空白或子句逗号
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("The total is 1,000,000 today", out var lNumWs, out var rNumWs));
            Assert.Equal("The total is", lNumWs);
            Assert.Equal("1,000,000 today", rNumWs);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("Total 1,000,000, tax 200", out var lNumClause, out var rNumClause));
            Assert.Equal("Total 1,000,000,", lNumClause);
            Assert.Equal("tax 200", rNumClause);

            // 2. 时间与比例（10:30、10：30、16:9）位于中点附近时，不在数字间冒号处切分
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("Meet at 10:30 sharp", out var lTimeAscii, out var rTimeAscii));
            Assert.Equal("Meet at", lTimeAscii);
            Assert.Equal("10:30 sharp", rTimeAscii);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("会议时间 10：30 开始", out var lTimeFullWidth, out var rTimeFullWidth));
            Assert.Equal("会议时间", lTimeFullWidth);
            Assert.Equal("10：30 开始", rTimeFullWidth);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("Screen 16:9 ratio", out var lRatio, out var rRatio));
            Assert.Equal("Screen", lRatio);
            Assert.Equal("16:9 ratio", rRatio);

            // 3. 成对破折号（——）与省略号（……）仅在完整成对标点后切分
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("这件事——我还没想好", out var lDash, out var rDash));
            Assert.Equal("这件事——", lDash);
            Assert.Equal("我还没想好", rDash);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("等等……我再想想吧", out var lEllipsis, out var rEllipsis));
            Assert.Equal("等等……", lEllipsis);
            Assert.Equal("我再想想吧", rEllipsis);

            // 4. 非数字间冒号仍正常作为次级标点切分
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("Note: check the list", out var lColon, out var rColon));
            Assert.Equal("Note:", lColon);
            Assert.Equal("check the list", rColon);

            // 5. {...} 语言标签内部同样保护数字分隔符、成对标点及连续句末标点
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{en Total is 1,000,000 today}", out var lTagNum, out var rTagNum));
            Assert.Equal("{en Total is}", lTagNum);
            Assert.Equal("{en 1,000,000 today}", rTagNum);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{zh 会议时间10：30，请准时参加}", out var lTagTime, out var rTagTime));
            Assert.Equal("{zh 会议时间10：30，}", lTagTime);
            Assert.Equal("{zh 请准时参加}", rTagTime);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{en Ratio 16:9 screen}", out var lTagRatio, out var rTagRatio));
            Assert.Equal("{en Ratio 16:9}", lTagRatio);
            Assert.Equal("{en screen}", rTagRatio);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{zh 这件事——我还没想好}", out var lTagDash, out var rTagDash));
            Assert.Equal("{zh 这件事——}", lTagDash);
            Assert.Equal("{zh 我还没想好}", rTagDash);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{zh 等等……我再想想吧}", out var lTagEllipsis, out var rTagEllipsis));
            Assert.Equal("{zh 等等……}", lTagEllipsis);
            Assert.Equal("{zh 我再想想吧}", rTagEllipsis);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{zh 真的吗？！我觉得很好}", out var lTagSentenceZh, out var rTagSentenceZh));
            Assert.Equal("{zh 真的吗？！}", lTagSentenceZh);
            Assert.Equal("{zh 我觉得很好}", rTagSentenceZh);

            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{en Really?! I think so}", out var lTagSentenceEn, out var rTagSentenceEn));
            Assert.Equal("{en Really?!}", lTagSentenceEn);
            Assert.Equal("{en I think so}", rTagSentenceEn);

            // 6. 仅有数字分隔符且无空白时，仍由中点兜底切分以保证终止
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("1,000,000", out var lFallback, out var rFallback));
            Assert.False(string.IsNullOrEmpty(lFallback));
            Assert.False(string.IsNullOrEmpty(rFallback));
            Assert.Equal("1,000,000", lFallback + rFallback);
        }

        [Fact]
        public async Task PredictAsync_PunctuationOnlyAndQuotedInputs_DropPunctuationOnlyChunks()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_punc_drop_{Guid.NewGuid():N}");
            try
            {
                var (tts, gptEnc, sovits) = CreateFakePipelineEngine(tempDir, refPhoneLen: 10, promptCodeLen: 20, tokensPerChunk: 8);
                using (tts)
                {
                    // 纯标点输入应被 CollectBudgetedChunks 跳过，不触发任何推理调用
                    var puncResult = await tts.PredictAsync("...！？「」", new TtsOptions { Speed = 1.0f });
                    Assert.Empty(puncResult.Audio);
                    Assert.Equal(0, puncResult.TokenCount);
                    Assert.Empty(gptEnc.RecordedTextLengths);
                    Assert.Equal(0, sovits.CallCount);

                    // 带引号对话不应产生额外的纯标点静音块
                    var dialogueResult = await tts.PredictAsync("他说：“你好！”", new TtsOptions { Speed = 1.0f });
                    Assert.Single(gptEnc.RecordedTextLengths);
                    Assert.Equal(1, sovits.CallCount);
                    Assert.NotEmpty(dialogueResult.Audio);

                    // 流式路径同样跳过纯标点输入
                    var streamChunks = new List<float[]>();
                    await foreach (var c in tts.PredictStreamAsync("...！？", new TtsOptions { Speed = 1.0f }))
                        streamChunks.Add(c);
                    Assert.Empty(streamChunks);
                    Assert.Single(gptEnc.RecordedTextLengths);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task PredictAsync_OversizedSingleLanguageTag_SplitsCleanlyWithinBudget()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_tag_split_{Guid.NewGuid():N}");
            try
            {
                // maxTargetPhones = (1024 - 10 - 850 - 8) / 5 = 31
                var (tts, gptEnc, sovits) = CreateFakePipelineEngine(tempDir, refPhoneLen: 10, promptCodeLen: 850, tokensPerChunk: 8);
                using (tts)
                {
                    string longTagged = "{zh " + string.Join("，", Enumerable.Repeat("你好世界测试中文", 6)) + "}";
                    var result = await tts.PredictAsync(longTagged, new TtsOptions { Speed = 1.0f });

                    Assert.True(gptEnc.RecordedTextLengths.Count > 1, "超长单标签块应被拆分为多个带标签子块");
                    Assert.All(gptEnc.RecordedTextLengths, totalTextLen =>
                    {
                        int chunkPhoneLen = totalTextLen - 10;
                        Assert.True(chunkPhoneLen <= 31, $"拆分后的标签子块音素数 {chunkPhoneLen} 超过预算 31");
                    });
                    Assert.Equal(gptEnc.RecordedTextLengths.Count, sovits.CallCount);
                    Assert.NotEmpty(result.Audio);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void ComputeMaxTargetPhones_LeavesSafeAutoregressiveHeadroom()
        {
            // 1024 - 40 - 150 - 8 = 826 -> 826 / 6 = 137（/6 预留约 17% 自回归余量，避免撞到 KV Cache 上限）
            Assert.Equal(137, TtsEngineV2.ComputeMaxTargetPhones(1024, 40, 150));

            // 极限预算 1024 - 10 - 990 - 8 = 16 -> 不足以留出 16 步余量 + 至少 1 音素
            Assert.Throws<InvalidOperationException>(() => TtsEngineV2.ComputeMaxTargetPhones(1024, 10, 990));
        }

        private static float[] MakeSinePcm(int sampleRate, double seconds, double frequency = 440, double amplitude = 0.2)
        {
            int count = (int)(sampleRate * seconds);
            var pcm = new float[count];
            for (int i = 0; i < count; i++)
                pcm[i] = (float)(amplitude * Math.Sin(2 * Math.PI * frequency * i / sampleRate));
            return pcm;
        }

        private static float[] MakeNoiseCollapsePcm(int sampleRate, double seconds, int seed = 123)
        {
            int count = (int)(sampleRate * seconds);
            var pcm = new float[count];
            var rng = new Random(seed);
            for (int i = 0; i < count; i++)
                pcm[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.03);
            return pcm;
        }

        [Fact]
        public async Task PredictAsync_ExcessiveSilenceInChunk_IsCappedByQualityGate()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts-v2-qg-silence-" + Guid.NewGuid().ToString("N"));
            try
            {
                var (tts, _, sovits) = CreateFakePipelineEngine(tempDir, tokensPerChunk: 12);
                using (tts)
                {
                    var speech = MakeSinePcm(32000, 1.0);
                    var silence = new float[32000 * 6];
                    var raw = speech.Concat(silence).ToArray();
                    sovits.SynthesizeAudioFactory = _ => raw;

                    var result = await tts.PredictAsync("你好", new TtsOptions { Speed = 1.0f });

                    // Default MaxSilenceMs=2000 -> 1s speech + 2s capped silence = ~3s, not 7s.
                    Assert.InRange(result.Audio.Length, 32000 * 2 + 1000, 32000 * 3 + 2000);
                    Assert.True(result.Audio.Length < raw.Length - 32000 * 2,
                        $"Expected excessive silence to be trimmed, raw={raw.Length}, gated={result.Audio.Length}");
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task PredictAsync_NoiseCollapse_RetriesWithAdjustedParams_WhenAutoRetryEnabled()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts-v2-qg-retry-" + Guid.NewGuid().ToString("N"));
            try
            {
                var (tts, _, sovits) = CreateFakePipelineEngine(tempDir, tokensPerChunk: 12);
                using (tts)
                {
                    var config = GetPrivateField<TTSConfig>(tts, "_config");
                    config.Inference.EnableQualityGuards = true;
                    config.Inference.QualityGuardAutoRetry = true;
                    config.Inference.QualityGuardMaxRetries = 1;

                    var noisy = MakeNoiseCollapsePcm(32000, 1.0);
                    var clean = MakeSinePcm(32000, 1.0);
                    int calls = 0;
                    sovits.SynthesizeAudioFactory = _ => Interlocked.Increment(ref calls) == 1 ? noisy : clean;

                    var result = await tts.PredictAsync("你好", new TtsOptions { Speed = 1.0f, Temperature = 0.5f, TopK = 6 });

                    Assert.Equal(2, Volatile.Read(ref calls));
                    Assert.Equal(clean.Length, result.Audio.Length);
                    Assert.True(result.Audio.Length > 0);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task PredictStreamAsync_ExcessiveSilenceInStream_IsTrimmedByQualityGate()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts-v2-qg-stream-" + Guid.NewGuid().ToString("N"));
            try
            {
                var (tts, _, sovits) = CreateFakePipelineEngine(tempDir, tokensPerChunk: 12);
                using (tts)
                {
                    var speech = MakeSinePcm(32000, 1.0);
                    var silence = new float[32000 * 5];
                    var raw = speech.Concat(silence).ToArray();
                    int pushes = 0;
                    sovits.StreamAudioFactory = (_, _) => Interlocked.Increment(ref pushes) == 1 ? raw : Array.Empty<float>();

                    int total = 0;
                    await foreach (var chunk in tts.PredictStreamAsync("你好", new TtsOptions { Speed = 1.0f }))
                        total += chunk.Length;

                    Assert.True(total > 32000, $"Expected speech to remain, total={total}");
                    Assert.True(total < 32000 * 4, $"Expected excessive stream silence to be trimmed, total={total}");
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        // ============================================================
        // 2. MixedLanguageG2P 可选禁用 SP 填充 (Requirement 5)
        // ============================================================

        [Fact]
        public void MixedLanguageG2P_PadShortInputFlag_ControlsLeadingSpPadding()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_g2p_pad_{Guid.NewGuid():N}");
            try
            {
                var (_, _, mixed) = CreateMinimalG2P(tempDir);

                // 默认（目标文本）：短输入补齐至 MIN_PHONES = 6，句首添加 SP
                var padded = mixed.Process("你");
                Assert.True(padded.Phones.Count >= 6);
                Assert.Equal("SP", padded.Phones[0]);

                // 禁用填充（参考文本）：不添加句首 SP
                var unpadded = mixed.Process("你", null, null, padShortInput: false);
                Assert.True(unpadded.Phones.Count < 6);
                Assert.DoesNotContain("SP", unpadded.Phones);

                // 纯标点禁用填充：不产生语音音素
                var puncOnly = mixed.Process("。。。", null, null, padShortInput: false);
                Assert.DoesNotContain("SP", puncOnly.Phones);
                Assert.False(TtsEngineV2.HasSpeechPhonemes(puncOnly));
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        // ============================================================
        // 3. PrepareReferenceState 校验、标点归一化与语种检测 (Requirements 4, 5, 6, 7)
        // ============================================================

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   \t\n  ")]
        public void PrepareReferenceState_NullEmptyOrWhitespaceRefText_ThrowsTtsValidationException(string? badText)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_empty_{Guid.NewGuid():N}");
            try
            {
                var config = new TTSConfig { ResourcesDir = tempDir, DefaultAvatarId = "default" };
                config.Avatars.Add(new Avatar
                {
                    Id = "default",
                    DefaultReferenceId = "default",
                    References = new List<ReferenceAudio>
                    {
                        new ReferenceAudio { Id = "default", AudioPath = "ref.wav", Text = badText! }
                    }
                });

                using var engine = new TtsEngineV2();
                SetPrivateField(engine, "_config", config);

                Assert.Throws<TtsValidationException>(() => engine.EnsureReference(null, null));
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void PrepareReferenceState_PunctuationOnlyRefText_ThrowsTtsValidationExceptionInsteadOfPaddingSp()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_punc_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, mixed) = CreateMinimalG2P(tempDir);
                string wavPath = Path.Combine(tempDir, "avatars", "default", "references", "ref.wav");
                WriteMinimalWav(wavPath);

                var config = new TTSConfig { ResourcesDir = tempDir, DefaultAvatarId = "default" };
                config.Avatars.Add(new Avatar
                {
                    Id = "default",
                    DefaultReferenceId = "default",
                    References = new List<ReferenceAudio>
                    {
                        new ReferenceAudio { Id = "default", AudioPath = "ref.wav", Text = "，。！？" }
                    }
                });

                using var tts = new TtsEngineV2();
                var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
                SetPrivateField(inner, "_sslBackend", (ISslEncoder)new FakeSslEncoder());
                SetPrivateField(inner, "_vqEncoderBackend", (IVqEncoder)new FakeVqEncoder());
                SetPrivateField(tts, "_config", config);
                SetPrivateField(tts, "_chineseG2p", zh);
                SetPrivateField(tts, "_englishG2p", en);
                SetPrivateField(tts, "_mixedG2p", mixed);

                Assert.Throws<TtsValidationException>(() => tts.EnsureReference(null, null));
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void NormalizeAndDetectReferenceLanguage_CornerQuotesDoNotForceJapanese_AndPunctuationNormalized()
        {
            // 中文包含直角引号「」且未指定 Language -> 不得判为日语
            var (normZh, langZh) = TtsEngineV2.NormalizeAndDetectReferenceLanguage("他说：「你好，世界！」", null);
            Assert.Null(langZh);
            Assert.Equal(LanguageDetector.NormalizePunctuation("他说：「你好，世界！」"), normZh);
            Assert.Contains(",", normZh);
            Assert.Contains("!", normZh);

            // 包含日语假名 -> 自动检测为 ja
            var (_, langJa) = TtsEngineV2.NormalizeAndDetectReferenceLanguage("こんにちは世界", null);
            Assert.Equal("ja", langJa);

            // 包含长音符号 ー (0x30FC) 或叠字符 々 (0x3005) -> 自动检测为 ja
            var (_, langJaHint) = TtsEngineV2.NormalizeAndDetectReferenceLanguage("人々", null);
            Assert.Equal("ja", langJaHint);

            // 显式指定语言保持不变
            var (_, explicitLang) = TtsEngineV2.NormalizeAndDetectReferenceLanguage("你好", "zh");
            Assert.Equal("zh", explicitLang);
        }

        [Fact]
        public void PrepareReferenceState_ChineseWithCornerQuotes_UsesChineseG2PNotJapanese()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_quote_{Guid.NewGuid():N}");
            try
            {
                // 只允许 zh/en 且 _japaneseG2p = null；若误判为 ja 会输出 fallback 警告或报错
                var (zh, en, mixed) = CreateMinimalG2P(tempDir, new[] { "zh", "en" });
                string wavPath = Path.Combine(tempDir, "avatars", "default", "references", "quote.wav");
                WriteMinimalWav(wavPath);

                var config = new TTSConfig { ResourcesDir = tempDir, DefaultAvatarId = "default" };
                config.Avatars.Add(new Avatar
                {
                    Id = "default",
                    DefaultReferenceId = "quote",
                    References = new List<ReferenceAudio>
                    {
                        new ReferenceAudio
                        {
                            Id = "quote",
                            AudioPath = "quote.wav",
                            Text = "他说：「你好，世界！」",
                            Language = null
                        }
                    }
                });

                using var tts = new TtsEngineV2();
                var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
                SetPrivateField(inner, "_sslBackend", (ISslEncoder)new FakeSslEncoder());
                SetPrivateField(inner, "_vqEncoderBackend", (IVqEncoder)new FakeVqEncoder());
                SetPrivateField(tts, "_config", config);
                SetPrivateField(tts, "_chineseG2p", zh);
                SetPrivateField(tts, "_englishG2p", en);
                SetPrivateField(tts, "_mixedG2p", mixed);

                var state = tts.EnsureReference(null, null);

                // 与直接对归一化文本调用中文 G2P（禁用 SP 填充）生成的音素 ID 完全一致
                var expectedG2p = mixed.Process(LanguageDetector.NormalizePunctuation("他说：「你好，世界！」"), null, null, padShortInput: false);
                var expectedIds = tts.ResolvePhoneIds(expectedG2p.Phones);
                Assert.Equal(expectedIds, state.RefPhoneIds);
                Assert.DoesNotContain("SP", expectedG2p.Phones);
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        // ============================================================
        // 4. Pro 模型 sv_emb.npy 四级优先级解析与多音色切换 (Requirement 8)
        // ============================================================

        [Fact]
        public void ResolveSpeakerEmbeddingPath_FollowsExactPriorityOrder()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_sv_prio_{Guid.NewGuid():N}");
            try
            {
                var config = new TTSConfig { ResourcesDir = tempDir, DefaultAvatarId = "default" };
                var avatar = new Avatar { Id = "alice" };
                string refPath = Path.Combine(config.AvatarsDir, "alice", "references", "happy.wav");
                Directory.CreateDirectory(Path.GetDirectoryName(refPath)!);

                string p1RefAdj = Path.Combine(config.AvatarsDir, "alice", "references", "happy.sv_emb.npy");
                string p2AvatarDir = Path.Combine(config.AvatarsDir, "alice", "sv_emb.npy");
                string p3AvatarModel = Path.Combine(config.GetModelsV2Dir("alice"), "sv_emb.npy");
                string p4DefaultModel = Path.Combine(config.ModelsV2Dir, "sv_emb.npy");

                // 全部缺失 -> FileNotFoundException
                Assert.Throws<FileNotFoundException>(() => TtsEngineV2.ResolveSpeakerEmbeddingPath(config, avatar, refPath));

                // 仅默认目录存在 -> 回退命中并标记 UsedDefaultFallback = true
                Directory.CreateDirectory(Path.GetDirectoryName(p4DefaultModel)!);
                File.WriteAllBytes(p4DefaultModel, new byte[] { 1 });
                var r4 = TtsEngineV2.ResolveSpeakerEmbeddingPath(config, avatar, refPath);
                Assert.Equal(p4DefaultModel, r4.Path);
                Assert.True(r4.UsedDefaultFallback);

                // 音色模型目录存在 -> 优先于默认目录，UsedDefaultFallback = false
                Directory.CreateDirectory(Path.GetDirectoryName(p3AvatarModel)!);
                File.WriteAllBytes(p3AvatarModel, new byte[] { 2 });
                var r3 = TtsEngineV2.ResolveSpeakerEmbeddingPath(config, avatar, refPath);
                Assert.Equal(p3AvatarModel, r3.Path);
                Assert.False(r3.UsedDefaultFallback);

                // 音色目录存在 -> 优先于音色模型目录
                Directory.CreateDirectory(Path.GetDirectoryName(p2AvatarDir)!);
                File.WriteAllBytes(p2AvatarDir, new byte[] { 3 });
                var r2 = TtsEngineV2.ResolveSpeakerEmbeddingPath(config, avatar, refPath);
                Assert.Equal(p2AvatarDir, r2.Path);
                Assert.False(r2.UsedDefaultFallback);

                // 参考音频同目录 <ref_stem>.sv_emb.npy -> 最高优先级
                File.WriteAllBytes(p1RefAdj, new byte[] { 4 });
                var r1 = TtsEngineV2.ResolveSpeakerEmbeddingPath(config, avatar, refPath);
                Assert.Equal(p1RefAdj, r1.Path);
                Assert.False(r1.UsedDefaultFallback);
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void EnsureReference_SwitchingTwoAvatarsOnV2ProPlus_LoadsDistinctSvEmbAndCachesDistinctStates()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_sv_switch_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, mixed) = CreateMinimalG2P(tempDir);
                var config = new TTSConfig { ResourcesDir = tempDir, DefaultAvatarId = "alice" };
                config.Avatars.Add(new Avatar
                {
                    Id = "alice",
                    DefaultReferenceId = "calm",
                    References = new List<ReferenceAudio>
                    {
                        new ReferenceAudio { Id = "calm", AudioPath = "calm.wav", Text = "你好世界", Language = "zh" }
                    }
                });
                config.Avatars.Add(new Avatar
                {
                    Id = "bob",
                    DefaultReferenceId = "bright",
                    References = new List<ReferenceAudio>
                    {
                        new ReferenceAudio { Id = "bright", AudioPath = "bright.wav", Text = "测试中文", Language = "zh" }
                    }
                });

                string aliceWav = Path.Combine(config.AvatarsDir, "alice", "references", "calm.wav");
                string bobWav = Path.Combine(config.AvatarsDir, "bob", "references", "bright.wav");
                WriteMinimalWav(aliceWav);
                WriteMinimalWav(bobWav);

                // alice 使用参考相邻的 calm.sv_emb.npy (值 1.25f)
                var aliceVec = new float[20480];
                Array.Fill(aliceVec, 1.25f);
                WriteNpyFloat32(Path.Combine(config.AvatarsDir, "alice", "references", "calm.sv_emb.npy"), aliceVec);

                // bob 使用音色目录 avatars/bob/sv_emb.npy (值 2.75f)
                var bobVec = new float[20480];
                Array.Fill(bobVec, 2.75f);
                WriteNpyFloat32(Path.Combine(config.AvatarsDir, "bob", "sv_emb.npy"), bobVec);

                // 全局 models_v2/alice/sv_emb.npy 放另一个值 (9.99f)，验证不会被错误复用
                var globalVec = new float[20480];
                Array.Fill(globalVec, 9.99f);
                WriteNpyFloat32(Path.Combine(config.ModelsV2Dir, "sv_emb.npy"), globalVec);

                using var tts = new TtsEngineV2();
                var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
                SetPrivateField(inner, "_isV5", false);
                SetPrivateField(inner, "_modelVersion", "v2ProPlus");
                SetPrivateField(inner, "_sslBackend", (ISslEncoder)new FakeSslEncoder());
                SetPrivateField(inner, "_vqEncoderBackend", (IVqEncoder)new FakeVqEncoder());
                SetPrivateField(tts, "_config", config);
                SetPrivateField(tts, "_chineseG2p", zh);
                SetPrivateField(tts, "_englishG2p", en);
                SetPrivateField(tts, "_mixedG2p", mixed);

                var stateAlice = tts.EnsureReference("alice", "calm");
                var stateBob = tts.EnsureReference("bob", "bright");

                Assert.NotSame(stateAlice, stateBob);
                Assert.NotNull(stateAlice.SvEmb);
                Assert.NotNull(stateBob.SvEmb);
                Assert.Equal(1.25f, stateAlice.SvEmb![0]);
                Assert.Equal(2.75f, stateBob.SvEmb![0]);

                // 再次请求命中缓存，返回各自独立快照
                Assert.Same(stateAlice, tts.EnsureReference("alice", "calm"));
                Assert.Same(stateBob, tts.EnsureReference("bob", "bright"));
                Assert.Equal(2, GetPrivateField<ReferenceCache>(tts, "_referenceCache").Count);
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        // ============================================================
        // 4. Lazy oversized-chunk splitting & one-step lookahead streaming tests
        // ============================================================

        private static string WriteMinimalTestTokenizer(string tempDir)
        {
            string path = Path.Combine(tempDir, "tokenizer.json");
            const string json = """
            {
              "version": "1.0",
              "truncation": null,
              "padding": null,
              "added_tokens": [
                { "id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 101, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 102, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
              ],
              "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
              },
              "pre_tokenizer": { "type": "BertPreTokenizer" },
              "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                  { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                  { "Sequence": { "id": "A", "type_id": 0 } },
                  { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }
                ],
                "pair": [
                  { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                  { "Sequence": { "id": "A", "type_id": 0 } },
                  { "SpecialToken": { "id": "[SEP]", "type_id": 0 } },
                  { "Sequence": { "id": "B", "type_id": 1 } },
                  { "SpecialToken": { "id": "[SEP]", "type_id": 1 } }
                ],
                "special_tokens": {
                  "[CLS]": { "id": "[CLS]", "ids": [101], "tokens": ["[CLS]"] },
                  "[SEP]": { "id": "[SEP]", "ids": [102], "tokens": ["[SEP]"] }
                }
              },
              "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
              "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                  "[UNK]": 0, "[CLS]": 101, "[SEP]": 102,
                  "你": 1001, "好": 1002, "世": 1003, "界": 1004,
                  "测": 1005, "试": 1006, "中": 1007, "文": 1008,
                  "，": 1009, "。": 1010, "！": 1011, ",": 1012
                }
              }
            }
            """;
            File.WriteAllText(path, json, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
            return path;
        }

        internal sealed class HookableBertEncoder : IBertEncoder
        {
            private readonly Action<int>? _onCall;
            private int _callCount;
            public int CallCount => Volatile.Read(ref _callCount);
            public string ComputeBackend => "fake-hookable-bert";

            public HookableBertEncoder(Action<int>? onCall = null) => _onCall = onCall;

            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
            {
                int idx = Interlocked.Increment(ref _callCount);
                _onCall?.Invoke(idx);
                return new float[inputIds.Length * 1024];
            }

            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
            {
                int idx = Interlocked.Increment(ref _callCount);
                _onCall?.Invoke(idx);
                long total = repeats.Sum();
                return new float[total * 1024];
            }
        }

        internal sealed class HookableGptEncoder : IGptEncoder
        {
            private readonly Action<int>? _onEncode;
            private int _callCount;
            public int CallCount => Volatile.Read(ref _callCount);
            public readonly List<int> RecordedTextLengths = new();
            public string ComputeBackend => "fake-hookable-gpt";

            public HookableGptEncoder(Action<int>? onEncode = null) => _onEncode = onEncode;

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
            {
                int idx = Interlocked.Increment(ref _callCount);
                RecordedTextLengths.Add(phonemeIds.Length);
                _onEncode?.Invoke(idx);

                var topkVals = new float[50];
                Array.Fill(topkVals, -1e9f);
                var topkIdx = new long[50];
                topkVals[0] = 10.0f;
                topkIdx[0] = 10;

                return new GptEncoderOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KCache = new float[24 * 1024 * 512],
                    VCache = new float[24 * 1024 * 512],
                    XLen = new long[] { phonemeIds.Length },
                    YLen = new long[] { prompts.Length }
                };
            }
        }

        internal static (TtsEngineV2 Tts, BertBatcher Batcher, RecordingSovits Sovits) CreatePipelineWithBert(
            string tempDir,
            IBertEncoder bertEncoder,
            IGptEncoder gptEncoder,
            int refPhoneLen = 10,
            int promptCodeLen = 20,
            int tokensPerChunk = 12,
            double batchWaitMs = 20.0)
        {
            var (tts, _, sovits) = CreateFakePipelineEngine(tempDir, refPhoneLen, promptCodeLen, tokensPerChunk);
            var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
            SetPrivateField(inner, "_gptEncoderBackend", gptEncoder);

            string tokenizerPath = WriteMinimalTestTokenizer(tempDir);
            var batcher = new BertBatcher(bertEncoder, maxBatchSize: 4, batchWaitMs: batchWaitMs, maxBatchTokens: 256);
            var bert = new RobertaFeatureExtractor("unused.onnx", tokenizerPath, null, bertEncoder, batcher);

            SetPrivateField(tts, "_bertBatcher", batcher);
            SetPrivateField(tts, "_bert", bert);
            SetPrivateField(tts, "_frontendResources", new SharedFrontendResources(bert, batcher));
            SetPrivateField(tts, "_ownsFrontendResources", true);

            return (tts, batcher, sovits);
        }

        [Fact]
        public async Task PredictStreamAsync_OversizedSentence_StartsInferStreamForSubChunk0BeforeEncodingSubChunk1()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_lazy_split_{Guid.NewGuid():N}");
            try
            {
                using var releaseSubChunk1Bert = new ManualResetEventSlim(false);
                int bertCallsAtFirstAudio = -1;
                int gptCallsAtFirstAudio = -1;

                var bertEncoder = new HookableBertEncoder(idx =>
                {
                    if (idx == 2)
                    {
                        // Gate sub-chunk 1's BERT completion until sub-chunk 0 has already entered
                        // InferStream and yielded audio. Eager up-front encoding would deadlock here.
                        releaseSubChunk1Bert.Wait(TimeSpan.FromSeconds(15));
                    }
                });
                var gptEncoder = new HookableGptEncoder();

                // promptCodeLen=850 -> maxTargetPhones = 31; oversized sentence splits into >= 4 sub-chunks.
                var (tts, batcher, sovits) = CreatePipelineWithBert(
                    tempDir, bertEncoder, gptEncoder, refPhoneLen: 10, promptCodeLen: 850, tokensPerChunk: 10);

                try
                {
                    using (tts)
                    {
                        string longSentence = string.Join("，", Enumerable.Repeat("你好世界测试中文", 8));
                        var options = new TtsOptions { Speed = 1.0f, StreamingChunkSize = 24, SentencePauseMs = 0, BoundaryFadeMs = 0 };

                        var streamChunks = new List<float[]>();
                        await foreach (var c in tts.PredictStreamAsync(longSentence, options))
                        {
                            streamChunks.Add(c);
                            if (streamChunks.Count == 1)
                            {
                                gptCallsAtFirstAudio = gptEncoder.CallCount;
                                bertCallsAtFirstAudio = bertEncoder.CallCount;
                                releaseSubChunk1Bert.Set();
                            }
                        }

                        Assert.True(gptEncoder.CallCount >= 4, $"Expected oversized sentence to split into >= 4 sub-chunks, got {gptEncoder.CallCount}");
                        Assert.Equal(gptEncoder.CallCount, bertEncoder.CallCount);
                        Assert.Equal(1, gptCallsAtFirstAudio);
                        // At first audio, only sub-chunk 0 (and at most 1 background lookahead for sub-chunk 1) may have touched BERT.
                        Assert.InRange(bertCallsAtFirstAudio, 1, 2);
                        Assert.Equal(0, batcher.ActiveFrontendCalls);
                        Assert.Equal(gptEncoder.CallCount * 10 * 4, streamChunks.Sum(c => c.Length));
                        // Verify chunk order is strictly preserved (1f .. N)
                        Assert.Equal(1f, streamChunks.First()[0]);
                        Assert.Equal((float)sovits.CallCount, streamChunks.Last()[^1]);
                    }
                }
                finally
                {
                    releaseSubChunk1Bert.Set();
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public async Task PredictStreamAsync_MultiSentence_OverlapsNextSentenceFrontendWithCurrentInferStreamAndPreservesOrder()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_overlap_{Guid.NewGuid():N}");
            try
            {
                using var bert2Started = new ManualResetEventSlim(false);
                bool overlapped = false;

                var bertEncoder = new HookableBertEncoder(idx =>
                {
                    if (idx == 2)
                        bert2Started.Set();
                });

                var gptEncoder = new HookableGptEncoder(idx =>
                {
                    if (idx == 1)
                    {
                        // While InferStream for sentence 0 is still inside GptEncoder.Encode,
                        // wait for the background lookahead task to invoke BERT for sentence 1.
                        overlapped = bert2Started.Wait(TimeSpan.FromSeconds(15));
                    }
                });

                var (tts, batcher, sovits) = CreatePipelineWithBert(
                    tempDir, bertEncoder, gptEncoder, refPhoneLen: 10, promptCodeLen: 20, tokensPerChunk: 12);

                using (tts)
                {
                    string text = "你好世界。测试中文。你好世界。";
                    var options = new TtsOptions { Speed = 1.0f, StreamingChunkSize = 24, SentencePauseMs = 0, BoundaryFadeMs = 0 };

                    var chunks = new List<float[]>();
                    await foreach (var c in tts.PredictStreamAsync(text, options))
                        chunks.Add(c);

                    Assert.True(overlapped, "Expected BERT for sentence 1 to run while InferStream for sentence 0 was active");
                    Assert.Equal(3, gptEncoder.CallCount);
                    Assert.Equal(3, bertEncoder.CallCount);
                    Assert.Equal(3, sovits.CallCount);
                    Assert.Equal(0, batcher.ActiveFrontendCalls);

                    // Verify exact sentence ordering: 1f, 2f, 3f
                    var distinctTags = chunks.Select(c => c[0]).Distinct().ToArray();
                    Assert.Equal(new[] { 1f, 2f, 3f }, distinctTags);

                    var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
                    Assert.True(inner.Stats.FrontendMs > 0, $"Expected FrontendMs > 0, got {inner.Stats.FrontendMs}");
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }
    }

    [CollectionDefinition("UnobservedTaskException", DisableParallelization = true)]
    public sealed class UnobservedTaskExceptionCollectionDefinition { }

    [Collection("UnobservedTaskException")]
    public class V2SentenceChunkingUnobservedExceptionTests
    {
        [Fact]
        public async Task PredictStreamAsync_CancelledMidStream_CancelsLookaheadAndLeavesFrontendScopeBalanced()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v2_cancel_lookahead_{Guid.NewGuid():N}");
            try
            {
                using var lookaheadEntered = new ManualResetEventSlim(false);
                using var releaseLookahead = new ManualResetEventSlim(false);

                var bertEncoder = new V2SentenceChunkingAndReferenceTests.HookableBertEncoder(idx =>
                {
                    if (idx == 2)
                    {
                        lookaheadEntered.Set();
                        releaseLookahead.Wait(TimeSpan.FromSeconds(15));
                    }
                });
                var gptEncoder = new V2SentenceChunkingAndReferenceTests.HookableGptEncoder();

                var (tts, batcher, _) = V2SentenceChunkingAndReferenceTests.CreatePipelineWithBert(
                    tempDir, bertEncoder, gptEncoder, refPhoneLen: 10, promptCodeLen: 20, tokensPerChunk: 12);

                var unobservedExceptions = new ConcurrentQueue<Exception>();
                EventHandler<UnobservedTaskExceptionEventArgs> handler = (_, e) =>
                {
                    unobservedExceptions.Enqueue(e.Exception);
                    e.SetObserved();
                };
                TaskScheduler.UnobservedTaskException += handler;

                try
                {
                    using (tts)
                    {
                        string text = "你好世界。测试中文。你好世界。测试中文。";
                        var options = new TtsOptions { Speed = 1.0f, StreamingChunkSize = 24 };

                        using var cts = new CancellationTokenSource();
                        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
                        {
                            await foreach (var _ in tts.PredictStreamAsync(text, options, cts.Token))
                            {
                                // Wait until the lookahead task for sentence 1 has entered BERT, then cancel mid-stream.
                                Assert.True(lookaheadEntered.Wait(TimeSpan.FromSeconds(15)));
                                cts.Cancel();
                                releaseLookahead.Set();
                            }
                        });

                        // By the time PredictStreamAsync unwinds, the lookahead task must have completed
                        // and exited its frontend scope cleanly.
                        Assert.Equal(0, batcher.ActiveFrontendCalls);
                        Assert.Equal(0, batcher.QueuedCount);

                        // Also test early break out of await foreach (DisposeAsync path).
                        lookaheadEntered.Reset();
                        releaseLookahead.Set();
                        int seen = 0;
                        await foreach (var _ in tts.PredictStreamAsync(text, options))
                        {
                            seen++;
                            break;
                        }
                        Assert.Equal(1, seen);
                        Assert.Equal(0, batcher.ActiveFrontendCalls);
                        Assert.Equal(0, batcher.QueuedCount);
                    }

                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                    Assert.Empty(unobservedExceptions);
                }
                finally
                {
                    releaseLookahead.Set();
                    TaskScheduler.UnobservedTaskException -= handler;
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }
    }
}

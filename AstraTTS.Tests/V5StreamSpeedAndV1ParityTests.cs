using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.BERT;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Unit tests for:
    /// 1) V5 streaming speed handling in InferenceEngineV2.InferStream (both unit and non-unit speeds use
    ///    CreateV5Streaming, feeding incrementally stretched semantic tokens for non-unit speeds).
    /// 2) TtsEngineV1 parity: BERT alignment across spaces via PhoneSpans, corner-quote reference language
    ///    detection, and padShortInput: false for short reference prompts.
    /// </summary>
    public class V5StreamSpeedAndV1ParityTests
    {
        private const int BertHidden = 1024;
        private const int IdUnk = 0;
        private const int IdCls = 101;
        private const int IdSep = 102;
        private const int IdNi = 1001;
        private const int IdHao = 1002;
        private const int IdShi = 1003;
        private const int IdJie = 1004;

        private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Private field not found: {name}");
            field.SetValue(target, value);
        }

        // ============================================================
        // 1. V5 streaming speed fallback tests
        // ============================================================

        private sealed class FakeGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
            {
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

        private sealed class FakeGptStep : IGptStep
        {
            public string ComputeBackend => "fake";
            public int ValidTokenCount { get; set; } = 20;

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
            {
                var topkVals = new float[50];
                Array.Fill(topkVals, -1e9f);
                var topkIdx = new long[50];
                topkVals[0] = 10.0f;
                // Initial token from GptEncoder is token #1; emit ValidTokenCount - 1 more before EOS (1024).
                topkIdx[0] = (idx + 1 >= ValidTokenCount) ? 1024 : (11 + idx);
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

        private sealed class RecordingV5Encp : IV5Encp
        {
            public string ComputeBackend => "fake";
            public readonly List<(long[] TargetSemantic, long[] TargetPhones)> Calls = new();

            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen)
            {
                Calls.Add(((long[])targetSemantic.Clone(), (long[])targetPhones.Clone()));
                int refFrames = promptSemantic.Length * 4;
                int todoFrames = targetSemantic.Length * 4;
                return (new float[512 * refFrames], refFrames, new float[512 * todoFrames], todoFrames, new float[512]);
            }
        }

        private sealed class FakeV5CfmCondition : IV5CfmCondition
        {
            public string ComputeBackend => "fake";
            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
                => (new float[frames * 1024], new float[frames * 1024]);
        }

        private sealed class FakeV5CfmStep : IV5CfmStep
        {
            public string ComputeBackend => "fake";
            public float[] Step(float[] x, int frames, float t, float[] staticCond)
                => new float[100 * frames];
        }

        private sealed class FakeV5Frontend : IV5Frontend
        {
            public string ComputeBackend => "fake";
            public (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k)
                => (new float[1025 * 8], 8, new float[100 * 16], 16);
        }

        private sealed class FakeV5Vocoder : IV5Vocoder
        {
            public string ComputeBackend => "fake";
            public float[] Synthesize(float[] deNormalizedMel, int frames)
            {
                var pcm = new float[frames * 480];
                Array.Fill(pcm, 0.25f);
                return pcm;
            }
        }

        private static (InferenceEngineV2 Engine, RecordingV5Encp Encp, V5PromptState Prompt) CreateFakeV5Engine(int validTokens = 20)
        {
            var config = new TTSConfig { StreamPipeline = false };
            config.Inference.MaxRetries = 1;
            config.Inference.MinTokenMultiplierChinese = 0.1f;
            config.Inference.MinTokenMultiplierEnglish = 0.1f;
            config.Inference.MinTokenMultiplierJapanese = 0.1f;
            config.Inference.MinTokenMultiplierOther = 0.1f;

            var engine = new InferenceEngineV2();
            var encp = new RecordingV5Encp();

            SetPrivateField(engine, "_config", config);
            SetPrivateField(engine, "_isV5", true);
            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)new FakeGptEncoder());
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)new FakeGptStep { ValidTokenCount = validTokens });
            SetPrivateField(engine, "_v5FrontendBackend", (IV5Frontend)new FakeV5Frontend());
            SetPrivateField(engine, "_v5EncpBackend", (IV5Encp)encp);
            SetPrivateField(engine, "_cfmCondBackend", (IV5CfmCondition)new FakeV5CfmCondition());
            SetPrivateField(engine, "_v5CfmStepBackend", (IV5CfmStep)new FakeV5CfmStep());
            SetPrivateField(engine, "_v5VocoderBackend", (IV5Vocoder)new FakeV5Vocoder());

            long[] promptSemantic = Enumerable.Range(1, 10).Select(i => (long)i).ToArray();
            long[] promptPhones = Enumerable.Range(100, 6).Select(i => (long)i).ToArray();
            int refMelFrames = promptSemantic.Length * 4;
            var prompt = new V5PromptState(
                promptSemantic,
                promptPhones,
                new float[1025 * 8],
                8,
                new float[100 * refMelFrames],
                refMelFrames);

            return (engine, encp, prompt);
        }

        [Theory]
        [InlineData(0.5f, 40, false)]  // Math.Round(20 / 0.5) = 40
        [InlineData(0.8f, 25, false)]  // Math.Round(20 / 0.8) = 25
        [InlineData(1.25f, 16, false)] // Math.Round(20 / 1.25) = 16
        [InlineData(2.0f, 10, false)]  // Math.Round(20 / 2.0) = 10
        [InlineData(0.8f, 25, true)]   // pipelined V5 native stream
        [InlineData(1.25f, 16, true)]  // pipelined V5 native stream
        public async Task InferStream_V5NonUnitSpeed_UsesCreateV5StreamingAndMatchesRunSoVITSDuration(
            float speed, int expectedStretchedTokens, bool streamPipeline)
        {
            var (engine, encp, prompt) = CreateFakeV5Engine(validTokens: 20);
            if (streamPipeline)
            {
                var cfg = new TTSConfig { StreamPipeline = true };
                cfg.Inference.MaxRetries = 1;
                cfg.Inference.MinTokenMultiplierChinese = 0.1f;
                cfg.Inference.MinTokenMultiplierEnglish = 0.1f;
                cfg.Inference.MinTokenMultiplierJapanese = 0.1f;
                cfg.Inference.MinTokenMultiplierOther = 0.1f;
                SetPrivateField(engine, "_config", cfg);
            }
            using (engine)
            {
                long[] targetPhones = new long[] { 1, 2, 3, 4, 5, 6, 7, 8 };
                var refBert = new float[1024, prompt.PromptPhones.Length];
                var targetBert = new float[1024, targetPhones.Length];
                var langTags = Enumerable.Repeat(PhoneLanguage.Chinese, targetPhones.Length).ToArray();
                var options = new TtsOptions { Speed = speed, MaxRetries = 1, SampleSteps = 4, CfgRate = 0f };

                var streamedChunks = new List<float[]>();
                await foreach (var chunk in engine.InferStream(
                    prompt.PromptPhones, refBert,
                    targetPhones, targetBert,
                    prompt.PromptSemantic, new float[1025, 4], null,
                    langTags, options, speed: speed, chunkSize: 24, v5Prompt: prompt))
                {
                    streamedChunks.Add(chunk);
                }

                // CreateV5Streaming immediately invokes RunV5Encp with promptPhones as targetPhones;
                // non-unit speed must stay on native V5 streaming.
                Assert.Contains(encp.Calls, c => c.TargetPhones.SequenceEqual(prompt.PromptPhones));
                var targetCalls = encp.Calls.Where(c => c.TargetPhones.SequenceEqual(targetPhones)).ToList();
                Assert.NotEmpty(targetCalls);

                long[] rawTokens = Enumerable.Range(10, 20).Select(i => (long)i).ToArray();
                long[] expectedStretched = InferenceEngineV2.StretchSemanticTokens(rawTokens, speed);
                Assert.Equal(expectedStretchedTokens, expectedStretched.Length);

                // Every target call must be a monotonically growing immutable prefix of expectedStretched.
                int prevLen = 0;
                foreach (var call in targetCalls)
                {
                    Assert.True(call.TargetSemantic.Length >= prevLen, "Target semantic prefix must not shrink.");
                    Assert.True(call.TargetSemantic.Length <= expectedStretched.Length);
                    for (int i = 0; i < call.TargetSemantic.Length; i++)
                    {
                        Assert.Equal(expectedStretched[i], call.TargetSemantic[i]);
                    }
                    prevLen = call.TargetSemantic.Length;
                }
                Assert.Equal(expectedStretched, targetCalls[^1].TargetSemantic);

                // Duration (total PCM samples) must match non-streaming RunSoVITS at the same speed.
                float[] nonStreamAudio = engine.RunSoVITS(
                    rawTokens, targetPhones, new float[1025, 4], null,
                    speed: speed, sampleSteps: 4, cfgRate: 0f, v5Prompt: prompt);
                Assert.Equal(nonStreamAudio.Length, streamedChunks.Sum(c => c.Length));
            }
        }

        [Fact]
        public async Task InferStream_V5UnitSpeed_KeepsCreateV5StreamingWithoutStretching()
        {
            var (engine, encp, prompt) = CreateFakeV5Engine(validTokens: 20);
            using (engine)
            {
                long[] targetPhones = new long[] { 1, 2, 3, 4, 5, 6, 7, 8 };
                var refBert = new float[1024, prompt.PromptPhones.Length];
                var targetBert = new float[1024, targetPhones.Length];
                var langTags = Enumerable.Repeat(PhoneLanguage.Chinese, targetPhones.Length).ToArray();
                var options = new TtsOptions { Speed = 1.0f, MaxRetries = 1, SampleSteps = 4, CfgRate = 0f };

                var streamedChunks = new List<float[]>();
                await foreach (var chunk in engine.InferStream(
                    prompt.PromptPhones, refBert,
                    targetPhones, targetBert,
                    prompt.PromptSemantic, new float[1025, 4], null,
                    langTags, options, speed: 1.0f, chunkSize: 24, v5Prompt: prompt))
                {
                    streamedChunks.Add(chunk);
                }

                // CreateV5Streaming performs the initial prompt-only RunV5Encp call (targetPhones == promptPhones).
                Assert.Contains(encp.Calls, c => c.TargetPhones.SequenceEqual(prompt.PromptPhones));
                // Target synthesis uses unstretched token length (20).
                Assert.Equal(20, encp.Calls[^1].TargetSemantic.Length);
                Assert.Equal(20 * 4 * 480, streamedChunks.Sum(c => c.Length));
            }
        }

        // ============================================================
        // 2. TtsEngineV1 parity tests
        // ============================================================

        private sealed class TokenIdEchoBertEncoder : IBertEncoder
        {
            public string ComputeBackend => "MockEcho";

            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
            {
                var hidden = new float[inputIds.Length * BertHidden];
                for (int i = 0; i < inputIds.Length; i++)
                {
                    hidden[i * BertHidden] = inputIds[i];
                    hidden[i * BertHidden + 1] = i + 1;
                }
                return hidden;
            }

            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
            {
                var hidden = Encode(inputIds, attentionMask, new long[inputIds.Length]);
                int total = (int)repeats.Sum();
                var result = new float[total * BertHidden];
                int dst = 0;
                for (int i = 0; i < repeats.Length; i++)
                {
                    for (int r = 0; r < repeats[i]; r++)
                    {
                        Array.Copy(hidden, (i + 1) * BertHidden, result, dst * BertHidden, BertHidden);
                        dst++;
                    }
                }
                return result;
            }
        }

        private static string BuildMinimalTokenizerJson() => $$"""
        {
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            { "id": {{IdUnk}}, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": {{IdCls}}, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": {{IdSep}}, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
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
              "[CLS]": { "id": "[CLS]", "ids": [{{IdCls}}], "tokens": ["[CLS]"] },
              "[SEP]": { "id": "[SEP]", "ids": [{{IdSep}}], "tokens": ["[SEP]"] }
            }
          },
          "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
          "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
              "[UNK]": {{IdUnk}},
              "[CLS]": {{IdCls}},
              "[SEP]": {{IdSep}},
              "你": {{IdNi}},
              "好": {{IdHao}},
              "世": {{IdShi}},
              "界": {{IdJie}}
            }
          }
        }
        """;

        [Fact]
        public void TtsEngineV1_ExtractMixedBertOptimal_KeepsChineseVectorsAlignedAcrossSpaces()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v1_bert_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            try
            {
                string tokenizerPath = Path.Combine(tempDir, "tokenizer.json");
                File.WriteAllText(tokenizerPath, BuildMinimalTokenizerJson(), Utf8NoBom);

                using var extractor = new RobertaFeatureExtractor("unused.onnx", tokenizerPath, null, new TokenIdEchoBertEncoder());
                using var v1 = new TtsEngineV1();
                SetPrivateField(v1, "_bert", extractor);

                // "你好 世界" -> 9 phones: [n, i2, h, ao3, SP, sh, ir4, j, ie4]
                var spans = new PhoneSpan[]
                {
                    new(0, 1, 0, 2, ZeroBert: false),
                    new(1, 2, 2, 2, ZeroBert: false),
                    new(2, 3, 4, 1, ZeroBert: true),  // space -> SP
                    new(3, 4, 5, 2, ZeroBert: false),
                    new(4, 5, 7, 2, ZeroBert: false),
                };
                var res = new G2PResult
                {
                    Phones = new List<string> { "n", "i2", "h", "ao3", "SP", "sh", "ir4", "j", "ie4" },
                    PhoneIds = new long[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 },
                    Word2Ph = new[] { 2, 2, 1, 2, 2 },
                    NormalizedText = "你好 世界",
                    Segments = new List<LanguageSegment>
                    {
                        new LanguageSegment
                        {
                            Language = PhoneLanguage.Chinese,
                            Text = "你好 世界",
                            StartPhoneIndex = 0,
                            PhoneCount = 9,
                            Word2Ph = new[] { 2, 2, 1, 2, 2 },
                            PhoneSpans = spans
                        }
                    }
                };

                float[] pooled = v1.ExtractMixedBertOptimal(res);
                try
                {
                    Assert.Equal(IdNi, pooled[0 * BertHidden]);
                    Assert.Equal(IdNi, pooled[1 * BertHidden]);
                    Assert.Equal(IdHao, pooled[2 * BertHidden]);
                    Assert.Equal(IdHao, pooled[3 * BertHidden]);
                    // Row 4 is SP for the space — must stay zero rather than receiving left-shifted "世".
                    for (int c = 0; c < BertHidden; c++)
                        Assert.Equal(0f, pooled[4 * BertHidden + c]);
                    Assert.Equal(IdShi, pooled[5 * BertHidden]);
                    Assert.Equal(IdShi, pooled[6 * BertHidden]);
                    Assert.Equal(IdJie, pooled[7 * BertHidden]);
                    Assert.Equal(IdJie, pooled[8 * BertHidden]);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(pooled);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void TtsEngineV1_DetectReferenceLanguage_DoesNotClassifyCornerQuotesAsJapanese()
        {
            Assert.Null(TtsEngineV1.DetectReferenceLanguage("「你好」", null));
            Assert.Null(TtsEngineV1.DetectReferenceLanguage("他说：「你好，世界！」", null));
            Assert.Equal("ja", TtsEngineV1.DetectReferenceLanguage("こんにちは", null));
            Assert.Equal("ja", TtsEngineV1.DetectReferenceLanguage("人々", null));
            Assert.Equal("zh", TtsEngineV1.DetectReferenceLanguage("こんにちは", "zh"));
        }

        [Fact]
        public void TtsEngineV1_ProcessReferenceG2P_DisablesShortInputSpPadding()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_v1_refpad_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            try
            {
                string jiebaDir = Path.Combine(tempDir, "jieba");
                Directory.CreateDirectory(jiebaDir);
                File.WriteAllText(Path.Combine(jiebaDir, "dict.txt"), "你 100 r\n好 100 a\n");
                File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_start.json"), "{\"S-n\": -1.0}");
                File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_trans.json"), "{\"S-n\": {\"S-n\": -1.0}}");
                File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_emit.json"), "{\"S-n\": {}}");
                File.WriteAllText(Path.Combine(jiebaDir, "char_state_tab.json"), "{}");
                File.WriteAllText(Path.Combine(jiebaDir, "prob_trans.json"), "{\"B\": {\"E\": -0.5, \"M\": -0.5}, \"E\": {\"B\": -0.5, \"S\": -0.5}, \"M\": {\"E\": -0.5, \"M\": -0.5}, \"S\": {\"B\": -0.5, \"S\": -0.5}}");
                File.WriteAllText(Path.Combine(jiebaDir, "prob_emit.json"), "{\"B\": {}, \"E\": {}, \"M\": {}, \"S\": {}}");

                string vocabPath = Path.Combine(tempDir, "vocab.txt");
                File.WriteAllText(vocabPath, "ni\tn i\nhao\th ao\n");
                string pinyinPath = Path.Combine(tempDir, "pinyin.dict");
                File.WriteAllText(pinyinPath, "你\tni3\n好\thao3\n");
                string polyPath = Path.Combine(tempDir, "polyphonic.json");
                File.WriteAllText(polyPath, "{}");
                string cmuPath = Path.Combine(tempDir, "cmudict.dict");
                File.WriteAllText(cmuPath, "hello HH AH0 L OW1\n");

                var zh = new ChineseG2P(vocabPath, pinyinPath, "", polyPath, jiebaDir);
                var en = new EnglishG2P(cmuPath);
                var mixed = new MixedLanguageG2P(zh, en, null, new[] { "zh", "en" });

                using var v1 = new TtsEngineV1();
                SetPrivateField(v1, "_config", new TTSConfig());
                SetPrivateField(v1, "_chineseG2p", zh);
                SetPrivateField(v1, "_englishG2p", en);
                SetPrivateField(v1, "_mixedG2p", mixed);

                var shortRef = v1.ProcessReferenceG2P("「你」", null);
                Assert.True(shortRef.Phones.Count < 6, "Short reference prompt must not be padded to 6 phones");
                Assert.DoesNotContain("SP", shortRef.Phones);
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }
    }
}

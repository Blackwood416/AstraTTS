using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.BERT;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Core.Frontend.TextNorm;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// 验证共享参考音频 G2P 预处理器将参考文本的标点归一化、语言路由和允许语种集合
    /// 与目标合成的 config.G2P.Languages / TtsOptions.Languages 解耦，并保持 V1/V2 行为一致。
    /// </summary>
    public class ReferenceG2PPreprocessorTests
    {
        private const int BertHidden = 1024;
        private const int IdUnk = 100;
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
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            field.SetValue(target, value);
        }

        private static T GetPrivateField<T>(object target, string name)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            return (T)field.GetValue(target)!;
        }

        private sealed class FakeSslEncoder : ISslEncoder
        {
            public string ComputeBackend => "MockSsl";
            public float[] Extract(float[] audio16k) => new float[768 * 4];
        }

        private sealed class FakeVqEncoder : IVqEncoder
        {
            public string ComputeBackend => "MockVq";
            public long[] Encode(float[] sslContent) => new long[] { 1, 2, 3, 4 };
        }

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

        private static (ChineseG2P Zh, EnglishG2P En, JapaneseG2P Ja, RobertaFeatureExtractor Bert) CreateMinimalFrontends(string tempDir)
        {
            Directory.CreateDirectory(tempDir);

            string jiebaDir = Path.Combine(tempDir, "jieba");
            Directory.CreateDirectory(jiebaDir);
            File.WriteAllText(Path.Combine(jiebaDir, "dict.txt"),
                "你好 100 n\n世界 100 n\n他说 100 v\n");
            File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_start.json"), "{\"S-n\": -1.0}");
            File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_trans.json"), "{\"S-n\": {\"S-n\": -1.0}}");
            File.WriteAllText(Path.Combine(jiebaDir, "pos_prob_emit.json"), "{\"S-n\": {}}");
            File.WriteAllText(Path.Combine(jiebaDir, "char_state_tab.json"), "{}");
            File.WriteAllText(Path.Combine(jiebaDir, "prob_trans.json"),
                "{\"B\": {\"E\": -0.5, \"M\": -0.5}, \"E\": {\"B\": -0.5, \"S\": -0.5}, \"M\": {\"E\": -0.5, \"M\": -0.5}, \"S\": {\"B\": -0.5, \"S\": -0.5}}");
            File.WriteAllText(Path.Combine(jiebaDir, "prob_emit.json"), "{\"B\": {}, \"E\": {}, \"M\": {}, \"S\": {}}");

            string vocabPath = Path.Combine(tempDir, "vocab.txt");
            File.WriteAllText(vocabPath,
                "ni\tn i\n" +
                "hao\th ao\n" +
                "shi\tsh ir\n" +
                "jie\tj ie\n" +
                "ta\tt a\n" +
                "shuo\tsh uo\n");

            string pinyinPath = Path.Combine(tempDir, "pinyin.dict");
            File.WriteAllText(pinyinPath,
                "你\tni3\n" +
                "好\thao3\n" +
                "世\tshi4\n" +
                "界\tjie4\n" +
                "他\tta1\n" +
                "说\tshuo1\n");

            string polyPath = Path.Combine(tempDir, "polyphonic.json");
            File.WriteAllText(polyPath, "{}");

            string cmuPath = Path.Combine(tempDir, "cmudict.dict");
            File.WriteAllText(cmuPath,
                "hello HH AH0 L OW1\n" +
                "world W ER1 L D\n");

            string jaDictDir = Path.Combine(tempDir, "openjtalk_stub");
            Directory.CreateDirectory(jaDictDir);

            string tokenizerPath = Path.Combine(tempDir, "tokenizer.json");
            File.WriteAllText(tokenizerPath, BuildMinimalTokenizerJson(), Utf8NoBom);

            var zh = new ChineseG2P(vocabPath, pinyinPath, "", polyPath, jiebaDir);
            var en = new EnglishG2P(cmuPath);
            var ja = new JapaneseG2P(
                jaDictDir,
                null,
                _ => (null, true, seg => new[]
                {
                    "xx^xx-k+o=N/A:0",
                    "xx^k-o+N=n/A:0",
                    "k^o-N+n=i/A:0"
                }));
            var bert = new RobertaFeatureExtractor("unused.onnx", tokenizerPath, null, new TokenIdEchoBertEncoder());
            return (zh, en, ja, bert);
        }

        private static void WriteMinimalWav(string path, int sampleRate = 16000, int samples = 1600)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            using var fs = File.Create(path);
            using var bw = new BinaryWriter(fs);
            int dataBytes = samples * 2;
            bw.Write(Encoding.ASCII.GetBytes("RIFF"));
            bw.Write(36 + dataBytes);
            bw.Write(Encoding.ASCII.GetBytes("WAVE"));
            bw.Write(Encoding.ASCII.GetBytes("fmt "));
            bw.Write(16);
            bw.Write((short)1);
            bw.Write((short)1);
            bw.Write(sampleRate);
            bw.Write(sampleRate * 2);
            bw.Write((short)2);
            bw.Write((short)16);
            bw.Write(Encoding.ASCII.GetBytes("data"));
            bw.Write(dataBytes);
            for (int i = 0; i < samples; i++)
                bw.Write((short)0);
        }

        private static bool HasNonZeroBert(float[,] bert)
        {
            for (int r = 0; r < bert.GetLength(0); r++)
            {
                for (int c = 0; c < bert.GetLength(1); c++)
                {
                    if (bert[r, c] != 0f) return true;
                }
            }
            return false;
        }

        private static TtsEngineV2 CreateV2Engine(
            string tempDir,
            string[] targetLanguages,
            string refText,
            string? refLanguage,
            ChineseG2P zh,
            EnglishG2P en,
            JapaneseG2P? ja,
            RobertaFeatureExtractor? bert)
        {
            string wavPath = Path.Combine(tempDir, "avatars", "default", "references", "ref.wav");
            if (!File.Exists(wavPath))
                WriteMinimalWav(wavPath);

            var config = new TTSConfig
            {
                ResourcesDir = tempDir,
                DefaultAvatarId = "default"
            };
            config.G2P.Languages = new List<string>(targetLanguages);
            config.Avatars.Add(new Avatar
            {
                Id = "default",
                DefaultReferenceId = "ref",
                References = new List<ReferenceAudio>
                {
                    new ReferenceAudio
                    {
                        Id = "ref",
                        AudioPath = "ref.wav",
                        Text = refText,
                        Language = refLanguage
                    }
                }
            });

            var tts = new TtsEngineV2();
            var inner = GetPrivateField<InferenceEngineV2>(tts, "_engine");
            SetPrivateField(inner, "_sslBackend", (ISslEncoder)new FakeSslEncoder());
            SetPrivateField(inner, "_vqEncoderBackend", (IVqEncoder)new FakeVqEncoder());
            SetPrivateField(tts, "_config", config);
            SetPrivateField(tts, "_chineseG2p", zh);
            SetPrivateField(tts, "_englishG2p", en);
            SetPrivateField(tts, "_japaneseG2p", ja);
            SetPrivateField(tts, "_mixedG2p", new MixedLanguageG2P(zh, en, ja, targetLanguages));
            SetPrivateField(tts, "_bert", bert);
            return tts;
        }

        [Fact]
        public void LanguageHintNormalization_AndDetection_MatchesV1AndV2Parity()
        {
            // Explicit hints: jp -> ja, chs -> zh, case-insensitive and trimmed
            Assert.Equal("ja", ReferenceG2PPreprocessor.NormalizeLanguageHint("jp"));
            Assert.Equal("ja", ReferenceG2PPreprocessor.NormalizeLanguageHint(" JP "));
            Assert.Equal("zh", ReferenceG2PPreprocessor.NormalizeLanguageHint("chs"));
            Assert.Equal("zh", ReferenceG2PPreprocessor.NormalizeLanguageHint(" CHS "));
            Assert.Equal("en", ReferenceG2PPreprocessor.NormalizeLanguageHint("EN"));
            Assert.Null(ReferenceG2PPreprocessor.NormalizeLanguageHint("   "));

            // Middle dot (U+30FB) and corner quotes (U+300C/U+300D) must NOT force Japanese in either V1 or V2
            foreach (string text in new[] { "「你好」", "他说：「你好，世界！」", "你好・世界" })
            {
                var (_, v2Lang) = TtsEngineV2.NormalizeAndDetectReferenceLanguage(text, null);
                var v1Lang = TtsEngineV1.DetectReferenceLanguage(text, null);
                Assert.Null(v2Lang);
                Assert.Null(v1Lang);
            }

            // Japanese hints: kana, U+30FC, U+3005
            foreach (string jaText in new[] { "こんにちは世界", "カタカナ", "コーヒー", "人々" })
            {
                var (_, v2Lang) = TtsEngineV2.NormalizeAndDetectReferenceLanguage(jaText, null);
                var v1Lang = TtsEngineV1.DetectReferenceLanguage(jaText, null);
                Assert.Equal("ja", v2Lang);
                Assert.Equal("ja", v1Lang);
            }

            // Explicit normalization parity
            Assert.Equal("ja", TtsEngineV2.NormalizeAndDetectReferenceLanguage("世界", "jp").ResolvedLanguage);
            Assert.Equal("ja", TtsEngineV1.DetectReferenceLanguage("世界", "jp"));
            Assert.Equal("zh", TtsEngineV2.NormalizeAndDetectReferenceLanguage("こんにちは", "chs").ResolvedLanguage);
            Assert.Equal("zh", TtsEngineV1.DetectReferenceLanguage("こんにちは", "chs"));
        }

        [Theory]
        [InlineData("ja")]
        [InlineData("zh")]
        [InlineData("en")]
        public void TtsEngineV2_PrepareReferenceState_UnlabeledChinese_ProducesChinesePhonesAndNonZeroBert(string targetLang)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_v2_zh_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, ja, bert) = CreateMinimalFrontends(tempDir);
                using (ja)
                using (bert)
                using (var tts = CreateV2Engine(tempDir, new[] { targetLang }, "你好，世界！", null, zh, en, ja, bert))
                {
                    var state = tts.EnsureReference(null, null);

                    var expectedG2p = new MixedLanguageG2P(zh, en, ja, new[] { "zh", "en", "ja" })
                        .Process(LanguageDetector.NormalizePunctuation("你好，世界！"), null, null, padShortInput: false);
                    Assert.Equal(tts.ResolvePhoneIds(expectedG2p.Phones), state.RefPhoneIds);
                    Assert.All(expectedG2p.Segments!, s => Assert.Equal(PhoneLanguage.Chinese, s.Language));
                    Assert.True(HasNonZeroBert(state.RefBert), "Chinese reference must produce non-zero BERT features even when target lang is restricted.");
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Theory]
        [InlineData("ja")]
        [InlineData("zh")]
        [InlineData("en")]
        public void TtsEngineV2_PrepareReferenceState_UnlabeledEnglish_SucceedsWithoutValidationException(string targetLang)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_v2_en_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, ja, bert) = CreateMinimalFrontends(tempDir);
                using (ja)
                using (bert)
                using (var tts = CreateV2Engine(tempDir, new[] { targetLang }, "Hello world.", null, zh, en, ja, bert))
                {
                    var state = tts.EnsureReference(null, null);

                    var expectedG2p = new MixedLanguageG2P(zh, en, ja, new[] { "zh", "en", "ja" })
                        .Process("Hello world.", null, null, padShortInput: false);
                    Assert.Equal(tts.ResolvePhoneIds(expectedG2p.Phones), state.RefPhoneIds);
                    Assert.False(HasNonZeroBert(state.RefBert), "English-only reference should have zeroed BERT features.");
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Theory]
        [InlineData("ja")]
        [InlineData("zh")]
        [InlineData("en")]
        public void TtsEngineV2_PrepareReferenceState_UnlabeledMixedZhEn_RoutesBothSegmentsWithAlignedBert(string targetLang)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_v2_zhen_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, ja, bert) = CreateMinimalFrontends(tempDir);
                using (ja)
                using (bert)
                using (var tts = CreateV2Engine(tempDir, new[] { targetLang }, "你好 Hello 世界", null, zh, en, ja, bert))
                {
                    var state = tts.EnsureReference(null, null);

                    var expectedG2p = new MixedLanguageG2P(zh, en, ja, new[] { "zh", "en", "ja" })
                        .Process("你好 Hello 世界", null, null, padShortInput: false);
                    Assert.Equal(tts.ResolvePhoneIds(expectedG2p.Phones), state.RefPhoneIds);
                    Assert.Contains(expectedG2p.Segments!, s => s.Language == PhoneLanguage.Chinese);
                    Assert.Contains(expectedG2p.Segments!, s => s.Language == PhoneLanguage.English);
                    Assert.True(HasNonZeroBert(state.RefBert));

                    // English segment rows must remain zero while Chinese speech phone rows are populated
                    foreach (var seg in expectedG2p.Segments!)
                    {
                        if (seg.Language == PhoneLanguage.English)
                        {
                            for (int p = seg.StartPhoneIndex; p < seg.StartPhoneIndex + seg.PhoneCount; p++)
                                Assert.Equal(0f, state.RefBert[p, 0]);
                        }
                        else if (seg.Language == PhoneLanguage.Chinese)
                        {
                            bool foundNonZero = false;
                            for (int p = seg.StartPhoneIndex; p < seg.StartPhoneIndex + seg.PhoneCount; p++)
                            {
                                if (expectedG2p.Phones[p] != "SP" && state.RefBert[p, 0] != 0f)
                                    foundNonZero = true;
                            }
                            Assert.True(foundNonZero, $"Expected non-zero BERT features in Chinese segment '{seg.Text}'.");
                        }
                    }
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Theory]
        [InlineData("ja")]
        [InlineData("zh")]
        [InlineData("en")]
        public void TtsEngineV2_PrepareReferenceState_JapaneseKanaAndExplicitKanji_RouteToJapaneseG2P(string targetLang)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_v2_ja_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, ja, bert) = CreateMinimalFrontends(tempDir);
                using (ja)
                using (bert)
                {
                    // Unlabeled Japanese with kana -> JapaneseG2P
                    using (var tts = CreateV2Engine(tempDir, new[] { targetLang }, "こんにちは", null, zh, en, ja, bert))
                    {
                        var state = tts.EnsureReference(null, null);
                        Assert.Equal(tts.ResolvePhoneIds(new[] { "k", "o", "N", "." }), state.RefPhoneIds);
                        Assert.False(HasNonZeroBert(state.RefBert));
                    }

                    // Pure-kanji Japanese with explicit "jp" -> normalized to "ja" -> JapaneseG2P
                    using (var tts = CreateV2Engine(tempDir, new[] { targetLang }, "世界", "jp", zh, en, ja, bert))
                    {
                        var state = tts.EnsureReference(null, null);
                        Assert.Equal(tts.ResolvePhoneIds(new[] { "k", "o", "N", "." }), state.RefPhoneIds);
                        Assert.False(HasNonZeroBert(state.RefBert));
                    }
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Theory]
        [InlineData("ja")]
        [InlineData("zh")]
        [InlineData("en")]
        public void TtsEngineV1_ProcessReferenceG2P_HandlesAllReferenceLanguagesAndNormalizesPunctuation(string targetLang)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_v1_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, ja, bert) = CreateMinimalFrontends(tempDir);
                using (ja)
                using (bert)
                using (var v1 = new TtsEngineV1())
                {
                    var config = new TTSConfig();
                    config.G2P.Languages = new List<string> { targetLang };
                    SetPrivateField(v1, "_config", config);
                    SetPrivateField(v1, "_chineseG2p", zh);
                    SetPrivateField(v1, "_englishG2p", en);
                    SetPrivateField(v1, "_japaneseG2p", ja);
                    SetPrivateField(v1, "_mixedG2p", new MixedLanguageG2P(zh, en, ja, config.G2P.Languages));

                    // 1. Unlabeled Chinese with full-width punctuation
                    var zhRes = v1.ProcessReferenceG2P("他说：「你好，世界！」", null);
                    Assert.All(zhRes.Segments!, s => Assert.Equal(PhoneLanguage.Chinese, s.Language));
                    Assert.Contains(",", zhRes.Phones);
                    Assert.Contains("!", zhRes.Phones);
                    Assert.DoesNotContain("SP", zhRes.Phones);

                    // 2. Explicit "chs" Chinese
                    var chsRes = v1.ProcessReferenceG2P("你好，世界！", "chs");
                    Assert.All(chsRes.Segments!, s => Assert.Equal(PhoneLanguage.Chinese, s.Language));

                    // 3. Unlabeled English
                    var enRes = v1.ProcessReferenceG2P("Hello world.", null);
                    Assert.All(enRes.Segments!, s => Assert.Equal(PhoneLanguage.English, s.Language));

                    // 4. Unlabeled mixed zh+en
                    var mixedRes = v1.ProcessReferenceG2P("你好 Hello 世界", null);
                    Assert.Contains(mixedRes.Segments!, s => s.Language == PhoneLanguage.Chinese);
                    Assert.Contains(mixedRes.Segments!, s => s.Language == PhoneLanguage.English);

                    // 5. Unlabeled Japanese (kana) and explicit pure-kanji Japanese ("jp")
                    var jaRes = v1.ProcessReferenceG2P("こんにちは", null);
                    Assert.Equal(new[] { "k", "o", "N", "." }, jaRes.Phones);
                    Assert.All(jaRes.Segments!, s => Assert.Equal(PhoneLanguage.Japanese, s.Language));

                    var jpKanjiRes = v1.ProcessReferenceG2P("世界", "jp");
                    Assert.Equal(new[] { "k", "o", "N", "." }, jpKanjiRes.Phones);
                    Assert.All(jpKanjiRes.Segments!, s => Assert.Equal(PhoneLanguage.Japanese, s.Language));
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void V1AndV2_ProduceIdenticalNormalizedTextAndPhones_ForSameReferenceInputs()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_parity_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, ja, bert) = CreateMinimalFrontends(tempDir);
                using (ja)
                using (bert)
                {
                    var cases = new (string Text, string? Lang)[]
                    {
                        ("他说：「你好，世界！」", null),
                        ("你好 Hello 世界！", null),
                        ("Hello world.", null),
                        ("こんにちは", null),
                        ("世界", "jp"),
                        ("你好", "chs")
                    };

                    foreach (var (text, lang) in cases)
                    {
                        using var v1 = new TtsEngineV1();
                        var config = new TTSConfig();
                        config.G2P.Languages = new List<string> { "ja" };
                        SetPrivateField(v1, "_config", config);
                        SetPrivateField(v1, "_chineseG2p", zh);
                        SetPrivateField(v1, "_englishG2p", en);
                        SetPrivateField(v1, "_japaneseG2p", ja);
                        SetPrivateField(v1, "_mixedG2p", new MixedLanguageG2P(zh, en, ja, config.G2P.Languages));

                        var v1Res = v1.ProcessReferenceG2P(text, lang);

                        using var v2 = CreateV2Engine(tempDir, new[] { "ja" }, text, lang, zh, en, ja, bert);
                        var v2State = v2.EnsureReference(null, null);

                        Assert.Equal(v2.ResolvePhoneIds(v1Res.Phones), v2State.RefPhoneIds);
                    }
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void ReferenceG2P_WithoutJapaneseFrontend_DoesNotAddJapaneseToAllowedSet()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_ref_noja_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, ja, bert) = CreateMinimalFrontends(tempDir);
                using (ja)
                using (bert)
                {
                    var refG2p = ReferenceG2PPreprocessor.CreateReferenceG2P(zh, en, japaneseG2p: null);
                    var allowed = ((System.Collections.IEnumerable)GetPrivateField<object>(refG2p, "_allowedLanguages"))
                        .Cast<object>()
                        .Select(x => x.ToString())
                        .ToHashSet();

                    Assert.Contains("Chinese", allowed);
                    Assert.Contains("English", allowed);
                    Assert.DoesNotContain("Japanese", allowed);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }

        [Fact]
        public void TargetSynthesis_StillEnforcesConfigAndRequestLanguageRestrictions()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_target_guard_{Guid.NewGuid():N}");
            try
            {
                var (zh, en, ja, bert) = CreateMinimalFrontends(tempDir);
                using (ja)
                using (bert)
                {
                    // V2 target frontend must still reject Chinese when config.G2P.Languages = ["en"]
                    using var v2 = CreateV2Engine(tempDir, new[] { "en" }, "你好，世界！", null, zh, en, ja, bert);
                    var refState = v2.EnsureReference(null, null);
                    Assert.NotEmpty(refState.RefPhoneIds);

                    var prepareMethod = typeof(TtsEngineV2).GetMethod(
                        "PrepareFrontendUnencoded",
                        BindingFlags.Instance | BindingFlags.NonPublic)!;

                    var v2ConfigEx = Assert.Throws<TargetInvocationException>(() =>
                        prepareMethod.Invoke(v2, new object?[] { "你好世界", new TtsOptions(), null, CancellationToken.None }));
                    Assert.IsType<TtsValidationException>(v2ConfigEx.InnerException);

                    var v2OptEx = Assert.Throws<TargetInvocationException>(() =>
                        prepareMethod.Invoke(v2, new object?[]
                        {
                            "Hello world",
                            new TtsOptions { Languages = new List<string> { "zh" } },
                            null,
                            CancellationToken.None
                        }));
                    Assert.IsType<TtsValidationException>(v2OptEx.InnerException);

                    // V1 target frontend must still reject Chinese when config.G2P.Languages = ["en"]
                    using var v1 = new TtsEngineV1();
                    var v1Config = new TTSConfig();
                    v1Config.G2P.Languages = new List<string> { "en" };
                    SetPrivateField(v1, "_config", v1Config);
                    SetPrivateField(v1, "_chineseG2p", zh);
                    SetPrivateField(v1, "_englishG2p", en);
                    SetPrivateField(v1, "_japaneseG2p", ja);
                    SetPrivateField(v1, "_mixedG2p", new MixedLanguageG2P(zh, en, ja, v1Config.G2P.Languages));

                    // Reference still succeeds
                    var v1Ref = v1.ProcessReferenceG2P("你好，世界！", null);
                    Assert.NotEmpty(v1Ref.Phones);

                    var v1TargetMethod = typeof(TtsEngineV1).GetMethod(
                        "ProcessFrontendOptimal",
                        BindingFlags.Instance | BindingFlags.NonPublic)!;

                    var v1ConfigEx = Assert.Throws<TargetInvocationException>(() =>
                        v1TargetMethod.Invoke(v1, new object?[] { "你好世界", new TtsOptions(), null }));
                    Assert.IsType<TtsValidationException>(v1ConfigEx.InnerException);

                    var v1OptEx = Assert.Throws<TargetInvocationException>(() =>
                        v1TargetMethod.Invoke(v1, new object?[]
                        {
                            "Hello world",
                            new TtsOptions { Languages = new List<string> { "zh" } },
                            null
                        }));
                    Assert.IsType<TtsValidationException>(v1OptEx.InnerException);
                }
            }
            finally
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
        }
    }
}

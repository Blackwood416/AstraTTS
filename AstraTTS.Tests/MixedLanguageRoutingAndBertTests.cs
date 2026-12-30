using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.Json;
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
    /// Self-contained frontend and engine-level regression tests for mixed Chinese-Japanese routing,
    /// katakana-adjacent kanji compounds, and per-segment Chinese BERT gating in TtsEngineV2 and TtsEngineV1.
    /// Does not require external model weights or downloaded G2P archives.
    /// </summary>
    public class MixedLanguageRoutingAndBertTests : IDisposable
    {
        private readonly string _tempDir;
        private readonly ChineseG2P _chinese;
        private readonly EnglishG2P _english;
        private readonly JapaneseG2P _japanese;
        private readonly string _tokenizerJsonPath;

        public MixedLanguageRoutingAndBertTests()
        {
            _tempDir = Path.Combine(Path.GetTempPath(), $"astratts_routing_bert_{Guid.NewGuid():N}");
            Directory.CreateDirectory(_tempDir);

            // Minimal Chinese G2P dictionaries covering the test characters
            string vocabPath = Path.Combine(_tempDir, "opencpop-strict.txt");
            File.WriteAllText(vocabPath, string.Join("\n", new[]
            {
                "jin\tj in",
                "tian\tt ian",
                "qi\tq i",
                "zhen\tzh en",
                "hao\th ao",
                "wo\tw o",
                "men\tm en",
                "qu\tq v",
                "chi\tch ir",
                "ba\tb a",
                "le\tl e",
                "hen\th en",
                "piao\tp iao",
                "liang\tl iang",
                "dong\td ong",
                "jing\tj ing"
            }));

            string pinyinDictPath = Path.Combine(_tempDir, "mandarin_pinyin.dict");
            File.WriteAllText(pinyinDictPath, string.Join("\n", new[]
            {
                "今\tjin1",
                "天\ttian1",
                "气\tqi4",
                "真\tzhen1",
                "好\thao3",
                "我\two3",
                "们\tmen5",
                "去\tqu4",
                "吃\tchi1",
                "吧\tba5",
                "了\tle5",
                "很\then3",
                "漂\tpiao4",
                "亮\tliang4",
                "東\tdong1",
                "京\tjing1"
            }));

            string polyPath = Path.Combine(_tempDir, "polyphonic.json");
            File.WriteAllText(polyPath, "{}");

            string customDictPath = Path.Combine(_tempDir, "custom_dict.txt");
            File.WriteAllText(customDictPath, string.Join("\n", new[]
            {
                "ラーメン\tr a m e N",
                "東京タワー\tt o k y o t a w a",
                "ラーメン屋\tr a m e N y a",
                "タワー\tt a w a",
                "今天天气真好\tk y o w a"
            }));

            string jpEmptyDictDir = Path.Combine(_tempDir, "jp_dict");
            Directory.CreateDirectory(jpEmptyDictDir);

            string jiebaDir = TestJiebaResources.ResolveJiebaDir();

            _chinese = new ChineseG2P(vocabPath, pinyinDictPath, "", polyPath, jiebaDir);
            _english = new EnglishG2P("");
            _japanese = new JapaneseG2P(jpEmptyDictDir, customDictPath);

            _tokenizerJsonPath = Path.Combine(_tempDir, "tokenizer.json");
            WriteMinimalBertTokenizerJson(_tokenizerJsonPath);
        }


        private static void WriteMinimalBertTokenizerJson(string path)
        {
            var vocab = new Dictionary<string, int>
            {
                ["[UNK]"] = 0,
                ["[CLS]"] = 1,
                ["[SEP]"] = 2,
                ["今"] = 3,
                ["天"] = 4,
                ["气"] = 5,
                ["真"] = 6,
                ["好"] = 7,
                ["我"] = 8,
                ["们"] = 9,
                ["去"] = 10,
                ["吃"] = 11,
                ["吧"] = 12,
                ["了"] = 13,
                ["很"] = 14,
                ["漂"] = 15,
                ["亮"] = 16,
                ["東"] = 17,
                ["京"] = 18
            };

            var tokenizerObj = new
            {
                version = "1.0",
                truncation = (object?)null,
                padding = (object?)null,
                added_tokens = new object[]
                {
                    new { id = 0, content = "[UNK]", single_word = false, lstrip = false, rstrip = false, normalized = false, special = true },
                    new { id = 1, content = "[CLS]", single_word = false, lstrip = false, rstrip = false, normalized = false, special = true },
                    new { id = 2, content = "[SEP]", single_word = false, lstrip = false, rstrip = false, normalized = false, special = true }
                },
                normalizer = new
                {
                    type = "BertNormalizer",
                    clean_text = true,
                    handle_chinese_chars = true,
                    strip_accents = (bool?)null,
                    lowercase = true
                },
                pre_tokenizer = new { type = "BertPreTokenizer" },
                post_processor = new
                {
                    type = "TemplateProcessing",
                    single = new object[]
                    {
                        new { SpecialToken = new { id = "[CLS]", type_id = 0 } },
                        new { Sequence = new { id = "A", type_id = 0 } },
                        new { SpecialToken = new { id = "[SEP]", type_id = 0 } }
                    },
                    pair = new object[]
                    {
                        new { SpecialToken = new { id = "[CLS]", type_id = 0 } },
                        new { Sequence = new { id = "A", type_id = 0 } },
                        new { SpecialToken = new { id = "[SEP]", type_id = 0 } },
                        new { Sequence = new { id = "B", type_id = 1 } },
                        new { SpecialToken = new { id = "[SEP]", type_id = 1 } }
                    },
                    special_tokens = new Dictionary<string, object>
                    {
                        ["[CLS]"] = new { id = "[CLS]", ids = new[] { 1 }, tokens = new[] { "[CLS]" } },
                        ["[SEP]"] = new { id = "[SEP]", ids = new[] { 2 }, tokens = new[] { "[SEP]" } }
                    }
                },
                decoder = new { type = "WordPiece", prefix = "##", cleanup = true },
                model = new
                {
                    type = "WordPiece",
                    unk_token = "[UNK]",
                    continuing_subword_prefix = "##",
                    max_input_chars_per_word = 100,
                    vocab
                }
            };

            File.WriteAllText(path, JsonSerializer.Serialize(tokenizerObj), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        }

        private sealed class RecordingFakeBertEncoder : IBertEncoder
        {
            public int CallCount { get; private set; }
            public List<long[]> RecordedRepeats { get; } = new();
            public string ComputeBackend => "fake";

            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
                => Array.Empty<float>();

            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
            {
                CallCount++;
                RecordedRepeats.Add(repeats.ToArray());
                int totalPhones = (int)repeats.Sum();
                float[] data = new float[totalPhones * 1024];
                // Fill with deterministic non-zero marker values
                for (int i = 0; i < data.Length; i++)
                {
                    data[i] = 0.5f;
                }
                return data;
            }
        }

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Private field not found: {target.GetType().Name}.{name}");
            field.SetValue(target, value);
        }

        private static bool RowIsAllZero(float[,] matrix, int row)
        {
            int cols = matrix.GetLength(1);
            for (int c = 0; c < cols; c++)
            {
                if (matrix[row, c] != 0f) return false;
            }
            return true;
        }

        private static bool RowIsAllZeroFlat(float[] flat, int row, int cols = 1024)
        {
            int offset = row * cols;
            for (int c = 0; c < cols; c++)
            {
                if (flat[offset + c] != 0f) return false;
            }
            return true;
        }

        [Fact]
        public void TtsEngineV2_ProcessFrontend_MixedZhJa_RoutesPerSegmentAndPopulatesChineseBertOnly()
        {
            using var engine = new TtsEngineV2();
            var fakeBert = new RecordingFakeBertEncoder();
            using var bert = new RobertaFeatureExtractor("unused.onnx", _tokenizerJsonPath, null, fakeBert);
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "ja" });

            SetPrivateField(engine, "_chineseG2p", _chinese);
            SetPrivateField(engine, "_englishG2p", _english);
            SetPrivateField(engine, "_japaneseG2p", _japanese);
            SetPrivateField(engine, "_mixedG2p", mixed);
            SetPrivateField(engine, "_bert", bert);

            var options = new TtsOptions { Languages = new List<string> { "zh", "ja" } };
            var processFrontend = typeof(TtsEngineV2).GetMethod("ProcessFrontend", BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException("ProcessFrontend not found");

            var rawResult = processFrontend.Invoke(engine, new object?[] { "今天天气真好，我们去吃ラーメン吧。", options, null });
            var (res, _, bertFeat) = ((G2PResult, long[], float[,]))rawResult!;

            var segments = res.Segments ?? new List<LanguageSegment>();
            Assert.Contains(segments, s => s.Text.Contains("今天天气真好") && s.Language == PhoneLanguage.Chinese);
            Assert.Contains(segments, s => s.Text.Contains("我们去吃") && s.Language == PhoneLanguage.Chinese);
            Assert.Contains(segments, s => s.Text.Contains("ラーメン") && s.Language == PhoneLanguage.Japanese);
            Assert.Contains(segments, s => s.Text.Contains("吧") && s.Language == PhoneLanguage.Chinese);

            // BERT must have been invoked for the 2 Chinese segments ("今天天气真好，我们去吃" and "吧。")
            Assert.Equal(2, fakeBert.CallCount);

            foreach (var seg in segments)
            {
                for (int r = seg.StartPhoneIndex; r < seg.StartPhoneIndex + seg.PhoneCount; r++)
                {
                    if (seg.Language == PhoneLanguage.Chinese)
                    {
                        Assert.False(RowIsAllZero(bertFeat, r),
                            $"Expected non-zero BERT features for Chinese segment '{seg.Text}' at phone row {r}");
                    }
                    else if (seg.Language == PhoneLanguage.Japanese)
                    {
                        Assert.True(RowIsAllZero(bertFeat, r),
                            $"Expected zero BERT features for Japanese segment '{seg.Text}' at phone row {r}");
                    }
                }
            }
        }

        [Fact]
        public void TtsEngineV1_ProcessFrontendOptimal_MixedZhJa_RoutesPerSegmentAndPopulatesChineseBertOnly()
        {
            using var engine = new TtsEngineV1();
            var fakeBert = new RecordingFakeBertEncoder();
            using var bert = new RobertaFeatureExtractor("unused.onnx", _tokenizerJsonPath, null, fakeBert);
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "ja" });

            SetPrivateField(engine, "_chineseG2p", _chinese);
            SetPrivateField(engine, "_englishG2p", _english);
            SetPrivateField(engine, "_japaneseG2p", _japanese);
            SetPrivateField(engine, "_mixedG2p", mixed);
            SetPrivateField(engine, "_bert", bert);

            var options = new TtsOptions { Languages = new List<string> { "zh", "ja" } };
            var processFrontend = typeof(TtsEngineV1).GetMethod("ProcessFrontendOptimal", BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException("ProcessFrontendOptimal not found");

            var rawResult = processFrontend.Invoke(engine, new object?[] { "今天天气真好，我们去吃ラーメン吧。", options, null });
            var (res, bertFeat) = ((G2PResult, float[]))rawResult!;

            try
            {
                var segments = res.Segments ?? new List<LanguageSegment>();
                Assert.Contains(segments, s => s.Text.Contains("今天天气真好") && s.Language == PhoneLanguage.Chinese);
                Assert.Contains(segments, s => s.Text.Contains("我们去吃") && s.Language == PhoneLanguage.Chinese);
                Assert.Contains(segments, s => s.Text.Contains("ラーメン") && s.Language == PhoneLanguage.Japanese);
                Assert.Contains(segments, s => s.Text.Contains("吧") && s.Language == PhoneLanguage.Chinese);

                Assert.Equal(2, fakeBert.CallCount);

                foreach (var seg in segments)
                {
                    for (int r = seg.StartPhoneIndex; r < seg.StartPhoneIndex + seg.PhoneCount; r++)
                    {
                        if (seg.Language == PhoneLanguage.Chinese)
                        {
                            Assert.False(RowIsAllZeroFlat(bertFeat, r),
                                $"Expected non-zero BERT features for Chinese segment '{seg.Text}' at phone row {r}");
                        }
                        else if (seg.Language == PhoneLanguage.Japanese)
                        {
                            Assert.True(RowIsAllZeroFlat(bertFeat, r),
                                $"Expected zero BERT features for Japanese segment '{seg.Text}' at phone row {r}");
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(bertFeat);
            }
        }

        [Fact]
        public void MixedLanguageG2P_KanjiKatakanaCompound_RoutesToJapaneseWithoutPullingChineseClauses()
        {
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "ja" });

            // Standalone kanji-katakana compound without hiragana
            var compoundRes = mixed.Process("東京タワー");
            var compoundSegs = compoundRes.Segments ?? new List<LanguageSegment>();
            Assert.Single(compoundSegs);
            Assert.Equal(PhoneLanguage.Japanese, compoundSegs[0].Language);
            Assert.Equal("東京タワー", compoundSegs[0].Text);

            // Katakana-kanji suffix compound
            var suffixRes = mixed.Process("ラーメン屋");
            var suffixSegs = suffixRes.Segments ?? new List<LanguageSegment>();
            Assert.Single(suffixSegs);
            Assert.Equal(PhoneLanguage.Japanese, suffixSegs[0].Language);
            Assert.Equal("ラーメン屋", suffixSegs[0].Text);

            // Mixed sentence containing 東京タワー alongside Chinese clauses
            var mixedRes = mixed.Process("今天去了，東京タワー很漂亮。");
            var mixedSegs = mixedRes.Segments ?? new List<LanguageSegment>();
            Assert.Contains(mixedSegs, s => s.Text.Contains("今天去了") && s.Language == PhoneLanguage.Chinese);
            Assert.Contains(mixedSegs, s => s.Text.Contains("東京タワー") && s.Language == PhoneLanguage.Japanese);
            Assert.Contains(mixedSegs, s => s.Text.Contains("很漂亮") && s.Language == PhoneLanguage.Chinese);
        }

        [Fact]
        public void MixedLanguageG2P_ExplicitLanguageAndInlineTags_StillForceRequestedLanguage()
        {
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "ja" });

            var inlineJa = mixed.Process("{ja 今天天气真好}");
            Assert.NotEmpty(inlineJa.Segments!);
            Assert.All(inlineJa.Segments!, s => Assert.Equal(PhoneLanguage.Japanese, s.Language));

            var inlineZh = mixed.Process("{zh 東京}");
            Assert.NotEmpty(inlineZh.Segments!);
            Assert.All(inlineZh.Segments!, s => Assert.Equal(PhoneLanguage.Chinese, s.Language));

            var explicitJa = mixed.Process("今天天气真好", explicitLanguage: "ja");
            Assert.NotEmpty(explicitJa.Segments!);
            Assert.All(explicitJa.Segments!, s => Assert.Equal(PhoneLanguage.Japanese, s.Language));
        }

        [Fact]
        public void LanguageDetector_DetectMode_SignatureAndBehaviorUnchanged()
        {
            Assert.Equal(LanguageDetector.LanguageMode.Japanese, LanguageDetector.DetectMode("今天天气真好，我们去吃ラーメン吧。"));
            Assert.Equal(LanguageDetector.LanguageMode.Chinese, LanguageDetector.DetectMode("今天天气真好。"));
            Assert.Equal(LanguageDetector.LanguageMode.Mixed, LanguageDetector.DetectMode("今天测试 Hello。"));
        }

        [Fact]
        public void TtsEngineV2_ProcessFrontend_PunctuatedMonolingualChinese_SingleSegmentAndSingleBertPrepare()
        {
            using var engine = new TtsEngineV2();
            var fakeBert = new RecordingFakeBertEncoder();
            using var bert = new RobertaFeatureExtractor("unused.onnx", _tokenizerJsonPath, null, fakeBert);
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en" });

            SetPrivateField(engine, "_chineseG2p", _chinese);
            SetPrivateField(engine, "_englishG2p", _english);
            SetPrivateField(engine, "_japaneseG2p", _japanese);
            SetPrivateField(engine, "_mixedG2p", mixed);
            SetPrivateField(engine, "_bert", bert);

            var options = new TtsOptions { Languages = new List<string> { "zh", "en" } };
            var processFrontend = typeof(TtsEngineV2).GetMethod("ProcessFrontend", BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException("ProcessFrontend not found");

            var rawResult = processFrontend.Invoke(engine, new object?[] { "今天天气真好，（我们）去吃—很漂亮。", options, null });
            var (res, _, bertFeat) = ((G2PResult, long[], float[,]))rawResult!;

            var segments = res.Segments ?? new List<LanguageSegment>();
            Assert.Single(segments);
            Assert.Equal(PhoneLanguage.Chinese, segments[0].Language);
            Assert.Equal(1, fakeBert.CallCount);

            // Verify PhoneSpans cover every phoneme in the Chinese segment without gaps or out-of-range indices
            var spans = segments[0].PhoneSpans;
            Assert.NotNull(spans);
            Assert.NotEmpty(spans!);
            Assert.Equal(segments[0].PhoneCount, spans!.Sum(s => s.PhoneCount));
            int expectedPhoneCursor = 0;
            foreach (var span in spans!)
            {
                Assert.Equal(expectedPhoneCursor, span.PhoneStart);
                Assert.True(span.PhoneCount > 0);
                Assert.True(span.CharStart >= 0 && span.CharEnd <= segments[0].Text.Length);
                expectedPhoneCursor += span.PhoneCount;
            }

            // No duplicate terminal period
            Assert.Equal(".", res.Phones[^1]);
            Assert.NotEqual(".", res.Phones[^2]);

            // Every phoneme row in the Chinese segment receives non-zero BERT features
            for (int r = segments[0].StartPhoneIndex; r < segments[0].StartPhoneIndex + segments[0].PhoneCount; r++)
            {
                Assert.False(RowIsAllZero(bertFeat, r),
                    $"Expected non-zero BERT features at phone row {r}");
            }
        }

        [Theory]
        [InlineData("注意：東京です")]
        [InlineData("注意；東京です")]
        [InlineData("注意:東京です")]
        [InlineData("注意;東京です")]
        [InlineData("人々は幸せです")]
        [InlineData("東京〜大阪です")]
        [InlineData("人々")]
        public void MixedLanguageG2P_JapaneseWithColonSemicolonIterationMarkAndWaveDash_RoutesAsSingleJapaneseSegment(string input)
        {
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en", "ja" });

            var res = mixed.Process(input);
            var segments = res.Segments ?? new List<LanguageSegment>();

            Assert.Single(segments);
            Assert.Equal(PhoneLanguage.Japanese, segments[0].Language);
            Assert.DoesNotContain("UNK", res.Phones);
        }

        [Theory]
        [InlineData("注意：APIです")]
        [InlineData("注意；APIです")]
        [InlineData("注意:APIです")]
        [InlineData("注意;APIです")]
        [InlineData("人々はOKです")]
        [InlineData("東京〜OKです")]
        public void MixedLanguageG2P_MixedJapaneseEnglishWithPunctuationAndIterationMark_DoesNotTriggerThreeLanguageError(string input)
        {
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en", "ja" });

            var res = mixed.Process(input);
            var segments = res.Segments ?? new List<LanguageSegment>();

            Assert.NotEmpty(segments);
            Assert.Contains(segments, s => s.Language == PhoneLanguage.Japanese);
            Assert.Contains(segments, s => s.Language == PhoneLanguage.English);
            Assert.DoesNotContain(segments, s => s.Language == PhoneLanguage.Chinese);
            Assert.DoesNotContain("UNK", res.Phones);
        }

        [Fact]
        public void MixedLanguageG2P_CrossLanguageWaveDash_MapsToValidCommaPhoneme()
        {
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en", "ja" });

            var split = mixed.SplitByLanguage("東京〜OKです");
            Assert.Contains(split, s => s.segment == "〜" && s.lang == MixedLanguageG2P.Language.Punctuation);
            Assert.DoesNotContain(split, s => s.lang == MixedLanguageG2P.Language.Chinese);

            var res = mixed.Process("東京〜OKです");
            Assert.Contains(",", res.Phones);
            Assert.DoesNotContain("〜", res.Phones);
            Assert.DoesNotContain("UNK", res.Phones);
        }

        [Fact]
        public void MixedLanguageG2P_ChineseWithWaveDash_RoutesAsChineseWithoutFalseJapaneseDetection()
        {
            const string input = "今天天气真好〜很漂亮";

            var zhEnOnly = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en" });
            var resZhEn = zhEnOnly.Process(input);
            var segsZhEn = resZhEn.Segments ?? new List<LanguageSegment>();
            Assert.Single(segsZhEn);
            Assert.Equal(PhoneLanguage.Chinese, segsZhEn[0].Language);
            Assert.DoesNotContain("UNK", resZhEn.Phones);

            var allLangs = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en", "ja" });
            var resAll = allLangs.Process(input);
            var segsAll = resAll.Segments ?? new List<LanguageSegment>();
            Assert.Single(segsAll);
            Assert.Equal(PhoneLanguage.Chinese, segsAll[0].Language);
            Assert.DoesNotContain("UNK", resAll.Phones);
        }

        [Theory]
        [InlineData("会議は10:30からです")]
        [InlineData("注意： 10:30です")]
        [InlineData("10:30に東京です")]
        public void MixedLanguageG2P_JapaneseTimeString_KeepsColonIntactForJapaneseTextNormalizer(string input)
        {
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en", "ja" });

            var res = mixed.Process(input);
            var segments = res.Segments ?? new List<LanguageSegment>();

            Assert.Single(segments);
            Assert.Equal(PhoneLanguage.Japanese, segments[0].Language);
            Assert.Contains("10時30分", segments[0].Text);
            Assert.DoesNotContain("UNK", res.Phones);
        }

        [Fact]
        public void TaggedTextParser_Parse_WhitelistsLanguageTagsAndRecognizesSpaceSeparatedNativeBlocks()
        {
            // Valid language tags (case-insensitive whitelist)
            var zhDecimal = TaggedTextParser.Parse("GPT{zh 5.3}-Codex");
            Assert.Equal(3, zhDecimal.Count);
            Assert.Equal(("GPT", (string?)null, TextSegmentType.Normal), (zhDecimal[0].Text, zhDecimal[0].Language, zhDecimal[0].Type));
            Assert.Equal(("5.3", "zh", TextSegmentType.Normal), (zhDecimal[1].Text, zhDecimal[1].Language, zhDecimal[1].Type));
            Assert.Equal(("-Codex", (string?)null, TextSegmentType.Normal), (zhDecimal[2].Text, zhDecimal[2].Language, zhDecimal[2].Type));

            var enNum = TaggedTextParser.Parse("{en 123}");
            Assert.Single(enNum);
            Assert.Equal(("123", "en", TextSegmentType.Normal), (enNum[0].Text, enNum[0].Language, enNum[0].Type));

            var jaKana = TaggedTextParser.Parse("{ja さくら}");
            Assert.Single(jaKana);
            Assert.Equal(("さくら", "ja", TextSegmentType.Normal), (jaKana[0].Text, jaKana[0].Language, jaKana[0].Type));

            foreach (string tag in new[] { "zh", "chs", "en", "ja", "jp", "jpn", "ZH", "EN", "JA" })
            {
                Assert.True(TaggedTextParser.IsSupportedLanguageTag(tag));
                var parsed = TaggedTextParser.Parse($"{{{tag} 测试}}");
                Assert.Single(parsed);
                Assert.Equal(TextSegmentType.Normal, parsed[0].Type);
                Assert.Equal(tag, parsed[0].Language);
                Assert.Equal("测试", parsed[0].Text);
            }

            // Disambiguate {zh a} (language override) vs {zh ong4} (native Chinese phoneme sequence)
            var zhSingleLetter = TaggedTextParser.Parse("{zh a}");
            Assert.Single(zhSingleLetter);
            Assert.Equal(("a", "zh", TextSegmentType.Normal), (zhSingleLetter[0].Text, zhSingleLetter[0].Language, zhSingleLetter[0].Type));

            // Space-separated and single-token native phoneme/pinyin blocks
            foreach (string block in new[]
            {
                "{zh ong4}",
                "{ch ong2}",
                "{sh i4}",
                "{hh ah0 l ow1}",
                "{n i3 h ao3}",
                "{ni3}",
                "{SH}"
            })
            {
                var parsed = TaggedTextParser.Parse(block);
                Assert.Single(parsed);
                Assert.Equal(TextSegmentType.Native, parsed[0].Type);
                Assert.Null(parsed[0].Language);
                Assert.Equal(block, parsed[0].Text);
            }

            // Adjacent single-token native blocks
            var adjacent = TaggedTextParser.Parse("你好 {ni3}{hao3}");
            Assert.Equal(3, adjacent.Count);
            Assert.Equal(TextSegmentType.Normal, adjacent[0].Type);
            Assert.Equal(TextSegmentType.Native, adjacent[1].Type);
            Assert.Equal("{ni3}", adjacent[1].Text);
            Assert.Equal(TextSegmentType.Native, adjacent[2].Type);
            Assert.Equal("{hao3}", adjacent[2].Text);

            // Arbitrary braced prose stays Normal without fragmenting
            var prose = TaggedTextParser.Parse("Say {hello world} please");
            Assert.Single(prose);
            Assert.Equal(TextSegmentType.Normal, prose[0].Type);
            Assert.Null(prose[0].Language);
            Assert.Equal("Say {hello world} please", prose[0].Text);
        }

        [Fact]
        public void TtsEngineV2_TrySplitOversizedChunk_DoesNotTreatPhonemeBlocksAsLanguageTags()
        {
            Assert.False(TtsEngineV2.TrySplitOversizedChunk("{ch ong2 sh i4 hh ah0 l ow1}", out _, out _));
            Assert.False(TtsEngineV2.TrySplitOversizedChunk("{zh ong4 g uo2 sh i4}", out _, out _));
            Assert.False(TtsEngineV2.TrySplitOversizedChunk("{hh ah0 l ow1 w er1 l d}", out _, out _));

            // Valid language tags still split properly
            Assert.True(TtsEngineV2.TrySplitOversizedChunk("{zh 你好世界测试中文}", out var lZh, out var rZh));
            Assert.StartsWith("{zh ", lZh);
            Assert.StartsWith("{zh ", rZh);
        }

        [Fact]
        public void MixedLanguageG2P_NativePhonemeBlocks_HandledDirectlyWithAlignedZeroBertSpans()
        {
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en", "ja" });
            long unkId = Symbols.GetId("UNK");

            // Digitless native tag after English text must NOT be routed through EnglishG2P (which would spell S H)
            var helloSh = mixed.Process("Hello {SH}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            var shSeg = Assert.Single(helloSh.Segments!, s => s.Text == "{SH}");
            Assert.Equal(PhoneLanguage.English, shSeg.Language);
            Assert.Equal(1, shSeg.PhoneCount);
            Assert.Equal("SH", helloSh.Phones[shSeg.StartPhoneIndex]);
            Assert.Equal(new[] { 1 }, shSeg.Word2Ph);
            Assert.NotNull(shSeg.PhoneSpans);
            Assert.All(shSeg.PhoneSpans!, span => Assert.True(span.ZeroBert));
            Assert.DoesNotContain(unkId, helloSh.PhoneIds);
            Assert.DoesNotContain("SP", helloSh.Phones);

            // Digitless native tag after Japanese text must NOT be routed through JapaneseG2P or insert cross-language SP
            var jaSh = mixed.Process("ラーメン {SH}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            var jaSeg = Assert.Single(jaSh.Segments!, s => s.Language == PhoneLanguage.Japanese);
            var jaShSeg = Assert.Single(jaSh.Segments!, s => s.Text == "{SH}");
            Assert.Equal(jaSeg.StartPhoneIndex + jaSeg.PhoneCount, jaShSeg.StartPhoneIndex);
            Assert.Equal("SH", jaSh.Phones[jaShSeg.StartPhoneIndex]);
            Assert.NotNull(jaShSeg.PhoneSpans);
            Assert.All(jaShSeg.PhoneSpans!, span => Assert.True(span.ZeroBert));
            Assert.DoesNotContain(unkId, jaSh.PhoneIds);

            // Space-separated Chinese phoneme blocks preserve exact lowercase symbols
            var zhOng = mixed.Process("{zh ong4}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "zh", "ong4", "." }, zhOng.Phones);
            Assert.DoesNotContain(unkId, zhOng.PhoneIds);
            Assert.All(zhOng.Segments![0].PhoneSpans!, span => Assert.True(span.ZeroBert));

            var chOng = mixed.Process("{ch ong2}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "ch", "ong2", "." }, chOng.Phones);
            Assert.DoesNotContain(unkId, chOng.PhoneIds);

            var shI4 = mixed.Process("{sh i4}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "sh", "i4", "." }, shI4.Phones);
            Assert.DoesNotContain(unkId, shI4.PhoneIds);

            // Lowercase ARPAbet tokens fall back to uppercase only when exact token maps to UNK (preserving lowercase 'l')
            var lowerArpa = mixed.Process("{hh ah0 l ow1}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "HH", "AH0", "l", "OW1", "." }, lowerArpa.Phones);
            Assert.DoesNotContain(unkId, lowerArpa.PhoneIds);
            Assert.Equal(PhoneLanguage.English, lowerArpa.Segments![0].Language);
            Assert.Equal(new[] { 1, 1, 1, 1 }, lowerArpa.Segments[0].Word2Ph);
            Assert.All(lowerArpa.Segments[0].PhoneSpans!, span => Assert.True(span.ZeroBert));

            // Uppercase ARPAbet tokens stay exact
            var upperArpa = mixed.Process("{HH AH0 L OW1}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "HH", "AH0", "L", "OW1", "." }, upperArpa.Phones);
            Assert.DoesNotContain(unkId, upperArpa.PhoneIds);
        }

        [Fact]
        public void TtsEngineV2_ProcessFrontend_NativePhonemeBlock_ReceivesZeroBertFeatures()
        {
            using var engine = new TtsEngineV2();
            var fakeBert = new RecordingFakeBertEncoder();
            using var bert = new RobertaFeatureExtractor("unused.onnx", _tokenizerJsonPath, null, fakeBert);
            var mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en" });

            SetPrivateField(engine, "_chineseG2p", _chinese);
            SetPrivateField(engine, "_englishG2p", _english);
            SetPrivateField(engine, "_japaneseG2p", _japanese);
            SetPrivateField(engine, "_mixedG2p", mixed);
            SetPrivateField(engine, "_bert", bert);

            var options = new TtsOptions { Languages = new List<string> { "zh", "en" } };
            var processFrontend = typeof(TtsEngineV2).GetMethod("ProcessFrontend", BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException("ProcessFrontend not found");

            var rawResult = processFrontend.Invoke(engine, new object?[] { "今天 {zh ong4} {hh ah0 l ow1}", options, null });
            var (res, _, bertFeat) = ((G2PResult, long[], float[,]))rawResult!;

            // Only the real Chinese text segment "今天" triggers BERT encoding; native blocks are ZeroBert
            Assert.Equal(1, fakeBert.CallCount);

            var zhTextSeg = Assert.Single(res.Segments!, s => s.Text.Contains("今天"));
            for (int r = zhTextSeg.StartPhoneIndex; r < zhTextSeg.StartPhoneIndex + zhTextSeg.PhoneCount; r++)
            {
                Assert.False(RowIsAllZero(bertFeat, r), $"Expected non-zero BERT at row {r} for Chinese text");
            }

            foreach (var nativeSeg in res.Segments!.Where(s => s.Text.StartsWith("{")))
            {
                Assert.NotNull(nativeSeg.PhoneSpans);
                Assert.All(nativeSeg.PhoneSpans!, span => Assert.True(span.ZeroBert));
                for (int r = nativeSeg.StartPhoneIndex; r < nativeSeg.StartPhoneIndex + nativeSeg.PhoneCount; r++)
                {
                    Assert.True(RowIsAllZero(bertFeat, r), $"Expected zero BERT at row {r} for native block '{nativeSeg.Text}'");
                }
            }
        }

        public void Dispose()
        {
            _japanese.Dispose();
            try
            {
                if (Directory.Exists(_tempDir)) Directory.Delete(_tempDir, recursive: true);
            }
            catch { }
        }
    }
}

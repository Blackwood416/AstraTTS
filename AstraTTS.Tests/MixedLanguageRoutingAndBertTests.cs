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

            string jiebaDir = EnsureJiebaDictDir();

            _chinese = new ChineseG2P(vocabPath, pinyinDictPath, "", polyPath, jiebaDir);
            _english = new EnglishG2P("");
            _japanese = new JapaneseG2P(jpEmptyDictDir, customDictPath);

            _tokenizerJsonPath = Path.Combine(_tempDir, "tokenizer.json");
            WriteMinimalBertTokenizerJson(_tokenizerJsonPath);
        }

        private static readonly object JiebaInitLock = new();
        private static string? _sharedJiebaDir;

        private static string EnsureJiebaDictDir()
        {
            lock (JiebaInitLock)
            {
                if (_sharedJiebaDir != null && Directory.Exists(_sharedJiebaDir))
                    return _sharedJiebaDir;

                string projectDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));
                string repoJieba = Path.Combine(projectDir, "resources", "shared", "g2p", "dicts", "chinese", "jieba");
                if (Directory.Exists(repoJieba) && File.Exists(Path.Combine(repoJieba, "pos_prob_start.json")))
                {
                    _sharedJiebaDir = repoJieba;
                    return _sharedJiebaDir;
                }

                string nugetRoot = Environment.GetEnvironmentVariable("NUGET_PACKAGES")
                    ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".nuget", "packages");
                string jiebaPkgRoot = Path.Combine(nugetRoot, "jieba.net");
                if (Directory.Exists(jiebaPkgRoot))
                {
                    foreach (var verDir in Directory.GetDirectories(jiebaPkgRoot).OrderByDescending(d => d))
                    {
                        string resDir = Path.Combine(verDir, "Resources");
                        if (File.Exists(Path.Combine(resDir, "pos_prob_start.json")))
                        {
                            _sharedJiebaDir = resDir;
                            return _sharedJiebaDir;
                        }
                    }
                }

                // Process-scoped minimal jieba dictionary so PosSegmenter static initialization succeeds
                // even when external resources/shared/g2p archives are not downloaded.
                string dir = Path.Combine(Path.GetTempPath(), $"astratts_test_jieba_{Environment.ProcessId}");
                Directory.CreateDirectory(dir);

                File.WriteAllText(Path.Combine(dir, "dict.txt"), string.Join("\n", new[]
                {
                    "今天 100 t",
                    "天气 100 n",
                    "真好 100 a",
                    "我们 100 r",
                    "去 100 v",
                    "吃 100 v",
                    "吧 100 y",
                    "了 100 u",
                    "很 100 d",
                    "漂亮 100 a",
                    "東 100 n",
                    "京 100 n"
                }), Encoding.UTF8);

                File.WriteAllText(Path.Combine(dir, "pos_prob_start.json"), "{\"S-n\": -1.0}", Encoding.UTF8);
                File.WriteAllText(Path.Combine(dir, "pos_prob_trans.json"), "{\"S-n\": {\"S-n\": -1.0}}", Encoding.UTF8);
                File.WriteAllText(Path.Combine(dir, "pos_prob_emit.json"), "{\"S-n\": {\"今\": -1.0}}", Encoding.UTF8);
                File.WriteAllText(Path.Combine(dir, "char_state_tab.json"), "{}", Encoding.UTF8);
                File.WriteAllText(Path.Combine(dir, "prob_trans.json"),
                    "{\"B\": {\"E\": -0.5, \"M\": -0.5}, \"E\": {\"B\": -0.5, \"S\": -0.5}, \"M\": {\"E\": -0.5, \"M\": -0.5}, \"S\": {\"B\": -0.5, \"S\": -0.5}}",
                    Encoding.UTF8);
                File.WriteAllText(Path.Combine(dir, "prob_emit.json"),
                    "{\"B\": {}, \"E\": {}, \"M\": {}, \"S\": {}}",
                    Encoding.UTF8);

                _sharedJiebaDir = dir;
                return _sharedJiebaDir;
            }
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

            // BERT must have been invoked for the 3 Chinese segments (not skipped due to kana presence)
            Assert.Equal(3, fakeBert.CallCount);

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

                Assert.Equal(3, fakeBert.CallCount);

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

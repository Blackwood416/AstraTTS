using Xunit;
using Xunit.Abstractions;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Core.Frontend.TextNorm;
using System;
using System.IO;
using System.Linq;

namespace AstraTTS.Tests
{
    /// <summary>
    /// 日语 G2P 单元测试
    /// </summary>
    public class JapaneseG2PTests : IDisposable
    {
        private readonly ITestOutputHelper _output;
        private readonly JapaneseG2P? _g2p;

        private static string GetDictPath()
        {
            string sharedDir = G2PTestResources.ResolveSharedDir();
            string resolved = Path.Combine(sharedDir, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");
            if (Directory.Exists(resolved))
                return resolved;

            string cwdPath = Path.GetFullPath(Path.Combine(Directory.GetCurrentDirectory(),
                "resources", "shared", "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11"));
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR")) && Directory.Exists(cwdPath))
                return cwdPath;

            return resolved;
        }

        public JapaneseG2PTests(ITestOutputHelper output)
        {
            _output = output;
            string dictPath = GetDictPath();

            if (Directory.Exists(dictPath))
            {
                _g2p = new JapaneseG2P(dictPath);
                _output.WriteLine($"[Setup] Loaded dictionary from: {dictPath}");
            }
            else
            {
                _output.WriteLine($"[Setup] Dictionary not found at: {dictPath}");
            }
        }

        private void EnsureResources()
        {
            G2PTestResources.RequireOrSkip(_g2p == null, "Japanese G2P dictionary unavailable (resources/shared/g2p)");
        }

        public void Dispose()
        {
            _g2p?.Dispose();
        }

        [SkippableFact]
        public void JapaneseG2P_Hiragana_ReturnsPhonemes()
        {
            EnsureResources();

            // 测试平假名
            var result = _g2p!.Process("こんにちは");

            _output.WriteLine($"Input: こんにちは");
            _output.WriteLine($"Phones: {string.Join(", ", result.Phones)}");
            _output.WriteLine($"PhoneIds: {string.Join(", ", result.PhoneIds)}");

            Assert.NotEmpty(result.Phones);
            Assert.True(result.Phones.Count > 1, "Should produce multiple phonemes");

            // こんにちは -> k, o, N, n, i, ch, i, w, a (大约 9 个音素)
            Assert.Contains("k", result.Phones);
            Assert.Contains("o", result.Phones);
        }

        [SkippableFact]
        public void JapaneseG2P_Katakana_ReturnsPhonemes()
        {
            EnsureResources();

            // 测试片假名
            var result = _g2p!.Process("コンニチハ");

            _output.WriteLine($"Input: コンニチハ");
            _output.WriteLine($"Phones: {string.Join(", ", result.Phones)}");

            Assert.NotEmpty(result.Phones);
            Assert.True(result.Phones.Count > 1, "Should produce multiple phonemes");
        }

        [SkippableFact]
        public void JapaneseG2P_Kanji_ReturnsPhonemes()
        {
            EnsureResources();

            // 测试汉字（日语读音）
            var result = _g2p!.Process("今日");

            _output.WriteLine($"Input: 今日");
            _output.WriteLine($"Phones: {string.Join(", ", result.Phones)}");

            Assert.NotEmpty(result.Phones);
            // 今日 -> きょう (kyou) 或 こんにち (konnichi)
        }

        [SkippableFact]
        public void JapaneseG2P_MixedText_ReturnsPhonemes()
        {
            EnsureResources();

            // 测试混合文本
            var result = _g2p!.Process("今日は良い天気です。");

            _output.WriteLine($"Input: 今日は良い天気です。");
            _output.WriteLine($"Phones: {string.Join(", ", result.Phones)}");
            _output.WriteLine($"Word2Ph: {string.Join(", ", result.Word2Ph)}");

            Assert.NotEmpty(result.Phones);
        }

        [SkippableFact]
        public void JapaneseG2P_EmptyInput_ReturnsDefault()
        {
            EnsureResources();

            var result = _g2p!.Process("");

            Assert.NotEmpty(result.Phones);
            Assert.Contains("SP", result.Phones);
        }

        [SkippableTheory]
        [InlineData("あ", "a")]  // 单个平假名
        [InlineData("い", "i")]
        [InlineData("う", "u")]
        [InlineData("え", "e")]
        [InlineData("お", "o")]
        public void JapaneseG2P_SingleVowel_ReturnsCorrectPhoneme(string input, string expectedPhoneme)
        {
            EnsureResources();

            var result = _g2p!.Process(input);

            _output.WriteLine($"Input: {input}");
            _output.WriteLine($"Phones: {string.Join(", ", result.Phones)}");

            Assert.Contains(expectedPhoneme, result.Phones);
        }
    }

    /// <summary>
    /// 日语文本规范化单元测试
    /// </summary>
    public class JapaneseTextNormalizerTests
    {
        [SkippableFact]
        public void Normalize_FullWidthPunctuation_StaysFullWidth()
        {
            var input = "こんにちは。这是、测试です！";
            var result = JapaneseTextNormalizer.Normalize(input);

            Assert.Contains("。", result);
            Assert.Contains("、", result);
            Assert.Contains("！", result);
        }

        [SkippableFact]
        public void Normalize_HalfWidthPunctuation_ConvertsToFullWidth()
        {
            var input = "こんにちは. 这是, 测试です!";
            var result = JapaneseTextNormalizer.Normalize(input);

            Assert.Contains("。", result);
            Assert.Contains("、", result);
            Assert.Contains("！", result);
            Assert.DoesNotContain(".", result);
        }

        [SkippableFact]
        public void Normalize_PercentSymbol_ConvertsToJapanese()
        {
            var input = "100%の確率";
            var result = JapaneseTextNormalizer.Normalize(input);

            Assert.Contains("パーセント", result);
            Assert.DoesNotContain("%", result);
        }

        [SkippableFact]
        public void Normalize_ConsecutivePunctuation_MergesIntoOne()
        {
            var input = "なに！！！";
            var result = JapaneseTextNormalizer.Normalize(input);

            // 连续的 ！ 应该合并为一个
            Assert.Equal(1, result.Count(c => c == '！'));
        }

        [SkippableFact]
        public void PostReplacePunctuation_JapanesePunctuation_ReturnsEnglish()
        {
            Assert.Equal(".", JapaneseTextNormalizer.PostReplacePunctuation("。"));
            Assert.Equal(",", JapaneseTextNormalizer.PostReplacePunctuation("、"));
            Assert.Equal("!", JapaneseTextNormalizer.PostReplacePunctuation("！"));
            Assert.Equal("?", JapaneseTextNormalizer.PostReplacePunctuation("？"));
        }
    }

    /// <summary>
    /// 混合语言 G2P 日语检测与路由测试（直接调用生产 LanguageDetector 与 MixedLanguageG2P）
    /// </summary>
    public class MixedLanguageG2PJapaneseTests : IDisposable
    {
        private readonly JapaneseG2P? _japanese;
        private readonly MixedLanguageG2P? _mixed;

        public MixedLanguageG2PJapaneseTests()
        {
            string shared = G2PTestResources.ResolveSharedDir();
            string dictDir = Path.Combine(shared, "g2p", "dicts", "chinese");
            string vocab = Path.Combine(dictDir, "opencpop-strict.txt");
            string dict = Path.Combine(dictDir, "mandarin_pinyin.dict");
            string poly = Path.Combine(dictDir, "polyphonic.json");
            string jieba = Path.Combine(dictDir, "jieba");
            string customDict = Path.Combine(shared, "custom_dict.txt");

            string cmu = Path.Combine(shared, "g2p", "dicts", "english", "cmudict.dict");
            string g2pBase = Path.Combine(shared, "g2p", "models", "english");
            string? g2pModel = G2PTestResources.ResolveNeuralG2PModelPath(shared);
            string posDir = Path.Combine(g2pBase, "taggers", "averaged_perceptron_tagger_eng");
            string segDir = Path.Combine(g2pBase, "wordsegment");
            string special = Path.Combine(shared, "g2p", "dicts", "english", "en_special_words.txt");
            string jpDictDir = Path.Combine(shared, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");

            if (!File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) || !Directory.Exists(jieba) ||
                !File.Exists(cmu) || !File.Exists(special) || g2pModel == null ||
                !Directory.Exists(posDir) || !Directory.Exists(segDir) || !Directory.Exists(jpDictDir))
                return;

            var chinese = new ChineseG2P(vocab, dict, customDict, poly, jieba);
            var english = new EnglishG2P(cmu, g2pModel, customDict, posDir, segDir, special);
            _japanese = new JapaneseG2P(jpDictDir, customDict);
            _mixed = new MixedLanguageG2P(chinese, english, _japanese, new[] { "zh", "en", "ja" });
        }

        public void Dispose()
        {
            _japanese?.Dispose();
        }

        private void EnsureResources()
        {
            G2PTestResources.RequireOrSkip(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
        }

        [Fact]
        public void LanguageDetector_HiraganaAndKatakana_DetectedAsJapanese()
        {
            Assert.Equal(LanguageDetector.LanguageMode.Japanese, LanguageDetector.DetectMode("こんにちは"));
            Assert.Equal(LanguageDetector.LanguageMode.Japanese, LanguageDetector.DetectMode("コンニチハ"));
            Assert.Equal(LanguageDetector.LanguageMode.Japanese, LanguageDetector.DetectMode("この場合"));
        }

        [Fact]
        public void LanguageDetector_PureKanji_DetectedAsChineseByDefault()
        {
            Assert.Equal(LanguageDetector.LanguageMode.Chinese, LanguageDetector.DetectMode("今日"));
        }

        [SkippableFact]
        public void MixedG2P_HiraganaAndKatakana_RoutedToJapanese()
        {
            EnsureResources();

            var hiragana = _mixed!.Process("こんにちは");
            Assert.NotNull(hiragana.Segments);
            Assert.Contains(hiragana.Segments!, s => s.Language == PhoneLanguage.Japanese);
            Assert.DoesNotContain(hiragana.Segments!, s => s.Language == PhoneLanguage.Chinese);

            var katakana = _mixed.Process("コンニチハ");
            Assert.NotNull(katakana.Segments);
            Assert.Contains(katakana.Segments!, s => s.Language == PhoneLanguage.Japanese);
            Assert.DoesNotContain(katakana.Segments!, s => s.Language == PhoneLanguage.Chinese);
        }

        [SkippableFact]
        public void MixedG2P_PureKanji_DefaultsToChinese_AndRespectsExplicitJapanese()
        {
            EnsureResources();

            var autoResult = _mixed!.Process("今日");
            Assert.NotNull(autoResult.Segments);
            Assert.Contains(autoResult.Segments!, s => s.Language == PhoneLanguage.Chinese);

            var explicitJa = _mixed.Process("今日", explicitLanguage: "ja");
            Assert.NotNull(explicitJa.Segments);
            Assert.Contains(explicitJa.Segments!, s => s.Language == PhoneLanguage.Japanese);
            Assert.DoesNotContain(explicitJa.Segments!, s => s.Language == PhoneLanguage.Chinese);
        }

        [SkippableFact]
        public void MixedG2P_KanjiWithHiraganaContext_RoutedToJapanese()
        {
            EnsureResources();

            var res = _mixed!.Process("この場合");
            Assert.NotNull(res.Segments);
            Assert.Contains(res.Segments!, s => s.Language == PhoneLanguage.Japanese);
            Assert.DoesNotContain(res.Segments!, s => s.Language == PhoneLanguage.Chinese);
            Assert.NotEmpty(res.Phones);
        }
    }
}

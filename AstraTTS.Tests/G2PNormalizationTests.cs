using System;
using System.IO;
using System.Linq;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Core.Frontend.TextNorm;
using Xunit;

namespace AstraTTS.Tests
{
    public class ChineseTextNormalizerTests
    {
        [Theory]
        [InlineData("2024-10-01 10:30", "二零二四年十月一日 十点三十分")]
        [InlineData("2023年5月20日", "二零二三年五月二十日")]
        [InlineData("20%", "百分之二十")]
        [InlineData("3.5%", "百分之三点五")]
        [InlineData("￥8999", "八千九百九十九元")]
        [InlineData("3kg", "三公斤")]
        [InlineData("100km/h", "一百公里每小时")]
        [InlineData("-5℃", "负五摄氏度")]
        [InlineData("1/2 + 3.14 = 3.64", "二分之一 加 三点一四 等于 三点六四")]
        [InlineData("2个", "两个")]
        [InlineData("2年", "两年")]
        [InlineData("2月", "二月")]
        [InlineData("200", "两百")]
        [InlineData("10001", "一万零一")]
        [InlineData("12万", "十二万")]
        [InlineData("138" + "0013" + "8000", "一三八零零一三八零零零")]
        public void Normalize_HandlesStructuredChineseText(string input, string expected)
        {
            Assert.Equal(expected, ChineseTextNormalizer.Normalize(input));
        }
    }

    public class G2PNormalizationTests
    {
        private readonly MixedLanguageG2P? _mixed;
        private MixedLanguageG2P Mixed => _mixed ?? throw new InvalidOperationException("G2P resources unavailable");

        private static readonly string ProjectDir =
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        public G2PNormalizationTests()
        {
            string shared = Path.Combine(ProjectDir, "resources", "shared");
            string dictDir = Path.Combine(shared, "g2p", "dicts", "chinese");
            string vocab = Path.Combine(dictDir, "opencpop-strict.txt");
            string dict = Path.Combine(dictDir, "mandarin_pinyin.dict");
            string poly = Path.Combine(dictDir, "polyphonic.json");
            string jieba = Path.Combine(dictDir, "jieba");
            string customDict = Path.Combine(shared, "custom_dict.txt");

            string cmu = Path.Combine(shared, "g2p", "dicts", "english", "cmudict.dict");
            string g2pBase = Path.Combine(shared, "g2p", "models", "english");
            string g2pModel = Path.Combine(g2pBase, "checkpoint20.npz");
            string posDir = Path.Combine(g2pBase, "taggers", "averaged_perceptron_tagger_eng");
            string segDir = Path.Combine(g2pBase, "wordsegment");
            string special = Path.Combine(shared, "g2p", "dicts", "english", "en_special_words.txt");
            if (!File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) || !Directory.Exists(jieba) ||
                !File.Exists(cmu) || !File.Exists(special) || !File.Exists(g2pModel) ||
                !Directory.Exists(posDir) || !Directory.Exists(segDir))
                return;
            var chinese = new ChineseG2P(vocab, dict, customDict, poly, jieba);
            var english = new EnglishG2P(cmu, g2pModel, customDict, posDir, segDir, special);

            string jpDictDir = Path.Combine(shared, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");
            JapaneseG2P? japanese = Directory.Exists(jpDictDir) ? new JapaneseG2P(jpDictDir, customDict) : null;
            _mixed = new MixedLanguageG2P(chinese, english, japanese, new[] { "zh", "en", "ja" });
        }

        [SkippableFact]
        public void ChinesePercent_IsSpokenInChinese_NotEnglishPercent()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("便宜了20%。");
            Assert.Contains("百分之二十", res.NormalizedText);
            Assert.DoesNotContain("percent", res.NormalizedText, StringComparison.OrdinalIgnoreCase);
            // percent 的英文音素 P ER0 S EH1 N T 不应出现
            Assert.DoesNotContain("P", res.Phones);
            Assert.DoesNotContain("ER0", res.Phones);
            Assert.Contains("b", res.Phones);
            Assert.Contains("ai3", res.Phones);
            Assert.Contains("zh", res.Phones);
            Assert.Contains("ir1", res.Phones);
        }

        [SkippableFact]
        public void ChineseDateAndTime_AreNormalizedWithoutRawSymbolPhones()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("请于2024-10-01 10:30到A座3楼。");
            Assert.Contains("二零二四年十月一日", res.NormalizedText);
            Assert.Contains("十点三十分", res.NormalizedText);
            Assert.Contains("A座", res.NormalizedText);
            Assert.Contains("EY1", res.Phones.Select(p => p.ToUpperInvariant()));
            Assert.DoesNotContain(":", res.Phones);
            Assert.DoesNotContain("-", res.Phones);
            Assert.DoesNotContain("\"", res.Phones);
        }

        [SkippableFact]
        public void Quotes_AreStrippedAndDoNotBecomePhones()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("“你好，”他说，“今天天气不错。”");
            Assert.DoesNotContain("“", res.NormalizedText);
            Assert.DoesNotContain("”", res.NormalizedText);
            Assert.DoesNotContain("“", res.Phones);
            Assert.DoesNotContain("”", res.Phones);
            Assert.Equal(".", res.Phones[^1]);
        }

        [SkippableFact]
        public void ChineseUnit_IsNormalizedInChineseContext()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("他买了3kg苹果。");
            Assert.Contains("三公斤", res.NormalizedText);
            Assert.DoesNotContain("kg", res.NormalizedText, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("g ong1", string.Join(" ", res.Phones));
        }

        [SkippableFact]
        public void CurrencyYen_IsSpokenInChinese()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("售价￥8999。");
            Assert.Contains("八千九百九十九元", res.NormalizedText);
            Assert.DoesNotContain("￥", res.NormalizedText);
        }

        [SkippableFact]
        public void EnglishWords_DoNotInsertInterWordSpacePhoneme()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // Seed-TTS-Eval A/B 表明模型训练时英文词间是连续音素；插入 SP 会明显抬高 WER。
            var res = Mixed.Process("Hello World");
            Assert.DoesNotContain("SP", res.Phones);
            Assert.Contains("HH", res.Phones);
            Assert.Contains("W", res.Phones);
        }

        [SkippableFact]
        public void FullWidthLatinLetters_ArePronouncedAsEnglishLetters()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("建议您更换四Ｇ网络。");
            Assert.Contains("四G网络", res.NormalizedText);
            Assert.Contains("JH", res.Phones);
            Assert.Contains("IY1", res.Phones);
            Assert.DoesNotContain("SP", res.Phones.Take(2));
        }

        [SkippableFact]
        public void NasalInterjection_UsesEnSymbols_NotUnknown()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("嗯，我知道了。");
            Assert.Contains("En2", res.Phones);
            Assert.DoesNotContain("n2", res.Phones);
            Assert.All(res.Phones, p => Assert.NotEqual(0, p.Length));
        }

        [SkippableFact]
        public void EnglishArticleA_RemainsSchwa_WhileLetterAInChineseIsLetterName()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var article = Mixed.Process("a live show");
            Assert.Contains("AH0", article.Phones);

            var letter = Mixed.Process("A座");
            Assert.Contains("EY1", letter.Phones.Select(p => p.ToUpperInvariant()));
        }
    }
}

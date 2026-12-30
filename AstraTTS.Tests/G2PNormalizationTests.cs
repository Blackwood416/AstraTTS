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
        // 五位/六位基数词与内部一十/零规则
        [InlineData("11000", "一万一千")]
        [InlineData("10100", "一万零一百")]
        [InlineData("10010", "一万零一十")]
        [InlineData("110", "一百一十")]
        [InlineData("120000", "十二万")]
        [InlineData("123456", "十二万三千四百五十六")]
        [InlineData("100,010,000", "一亿零一万")]
        // 千分位逗号与非千分位逗号
        [InlineData("1,000,000", "一百万")]
        [InlineData("￥12,800", "一万两千八百元")]
        [InlineData("123,456.78", "十二万三千四百五十六点七八")]
        [InlineData("1,2,3", "一,二,三")]
        // 长小数与百万级货币/百分比/单位（不被 7+ 位数字规则破坏）
        [InlineData("3.1415926", "三点一四一五九二六")]
        [InlineData("￥1000000", "一百万元")]
        [InlineData("1000000%", "百分之一百万")]
        [InlineData("1000000Hz", "一百万赫兹")]
        [InlineData("12345678", "一二三四五六七八")]
        // 负百分比/千分比/货币/分数
        [InlineData("-5%", "负百分之五")]
        [InlineData("-3.5%", "负百分之三点五")]
        [InlineData("-5‰", "负千分之五")]
        [InlineData("-￥100", "负一百元")]
        [InlineData("-1/2", "负二分之一")]
        // 带单位/百分比/温度的范围
        [InlineData("10-20%", "百分之十到百分之二十")]
        [InlineData("10~20℃", "十到二十摄氏度")]
        [InlineData("3-5kg", "三到五公斤")]
        [InlineData("100-200km/h", "一百到两百公里每小时")]
        // 序数词不误改为“两”
        [InlineData("第2个", "第二个")]
        [InlineData("第2名", "第二名")]
        // 减法与中文连字符
        [InlineData("5 - 3 = 2", "五 减 三 等于 二")]
        [InlineData("步骤-1", "步骤-一")]
        // YYYY-MM 日期与三段式热线
        [InlineData("2024-10", "二零二四年十月")]
        [InlineData("400-800-1234", "四零零 八零零 一二三四")]
        // 时间边界与零秒处理
        [InlineData("10:00:00", "十点")]
        [InlineData("10:00:05", "十点零五秒")]
        [InlineData("10:30:05", "十点三十分零五秒")]
        [InlineData("98:85", "九十八:八十五")]
        // 版本号与 IP 地址（不残留原始点号）
        [InlineData("v2.1.0", "v二点一点零")]
        [InlineData("192.168.1.1", "一百九十二点一百六十八点一点一")]
        // 座机区号（须以 0 开头且不带单位后缀）与金额范围区分
        [InlineData("010-12345678", "零一零 一二三四五六七八")]
        [InlineData("0755-87654321", "零七五五 八七六五四三二一")]
        [InlineData("1000-1000000元", "一千到一百万元")]
        [InlineData("010-12345678kg", "十到一千两百三十四万五千六百七十八公斤")]
        // 日期分隔符一致性、必填日/号与保留号字
        [InlineData("2023年5月20号", "二零二三年五月二十号")]
        [InlineData("5月20号", "五月二十号")]
        [InlineData("5月20日", "五月二十日")]
        [InlineData("2023年5月20个苹果", "二零二三年五月二十个苹果")]
        [InlineData("1000-12.5", "一千到十二点五")]
        [InlineData("2024/10/01", "二零二四年十月一日")]
        [InlineData("2024.10.01", "二零二四年十月一日")]
        // 带空格与重复单位/货币符号的范围，以及不匹配单位不合并
        [InlineData("10 - 20%", "百分之十到百分之二十")]
        [InlineData("10% - 20%", "百分之十到百分之二十")]
        [InlineData("10℃~20℃", "十到二十摄氏度")]
        [InlineData("10℃ - 20℃", "十到二十摄氏度")]
        [InlineData("10℉~20℉", "十到二十华氏度")]
        [InlineData("10cm~20cm", "十到二十厘米")]
        [InlineData("10m~20m", "十到二十米")]
        [InlineData("10L~20L", "十到二十升")]
        [InlineData("¥10~¥20", "十到二十元")]
        [InlineData("￥100 - ￥200", "一百到两百元")]
        [InlineData("10cm~20kg", "十厘米~二十公斤")]
        [InlineData("10L~20m", "十升~二十米")]
        // 中文上下文负数与标签前缀区分
        [InlineData("最低-5度", "最低负五度")]
        [InlineData("气温-10.5度", "气温负十点五度")]
        [InlineData("图-1", "图-一")]
        [InlineData("编号-2", "编号-二")]
        // 中文单位范围与负数豁免
        [InlineData("10月-12月", "十月到十二月")]
        [InlineData("100元-200元", "一百元到两百元")]
        [InlineData("3岁-6岁", "三岁到六岁")]
        [InlineData("50万-100万", "五十万到一百万")]
        [InlineData("2月-6月", "二月到六月")]
        [InlineData("2岁-6岁", "两岁到六岁")]
        [InlineData("10月-20日", "十月-二十日")]
        // 分数边界保护（多段斜杠与小数分母不误判，保留末尾句点）
        [InlineData("2024/13/45", "两千零二十四/十三/四十五")]
        [InlineData("1/2/3", "一/二/三")]
        [InlineData("1/2.5", "一/二点五")]
        [InlineData("1/2.", "二分之一.")]
        // 人民币符号后可选“元”不重复
        [InlineData("￥100元", "一百元")]
        [InlineData("￥100-￥200元", "一百到两百元")]
        [InlineData("￥100元-￥200元", "一百到两百元")]
        // 单字母单位大小写对齐（M->兆、m->米、L/l->升）且不与多字母单位冲突
        [InlineData("100M", "一百兆")]
        [InlineData("2l", "二升")]
        [InlineData("10M-20M", "十到二十兆")]
        [InlineData("10l-20l", "十到二十升")]
        [InlineData("10M~20m", "十兆~二十米")]
        [InlineData("2.4MHz", "二点四兆赫兹")]
        [InlineData("500mg", "五百毫克")]
        // 日期/时间/中文单位范围展开（Steps 2/3 之后、Step 4 之前）
        [InlineData("10:30-12:00", "十点三十分到十二点")]
        [InlineData("10:30~12:00", "十点三十分到十二点")]
        [InlineData("10:30-12点", "十点三十分到十二点")]
        [InlineData("2024年1月-2024年3月", "二零二四年一月到二零二四年三月")]
        [InlineData("2024年1月~2024年3月", "二零二四年一月到二零二四年三月")]
        [InlineData("3月1日-5日", "三月一日到五日")]
        [InlineData("2024年10月-12月", "二零二四年十月到十二月")]
        [InlineData("2024-10-01-7日", "二零二四年十月一日到七日")]
        [InlineData("十元-20元", "十元到二十元")]
        // 右侧单位范围（左侧单位可省略），2 在量词前读“两”
        [InlineData("10 - 20天", "十到二十天")]
        [InlineData("3 - 5个", "三到五个")]
        [InlineData("10 - 20分钟", "十到二十分钟")]
        [InlineData("10 - 20元", "十到二十元")]
        [InlineData("5 - 10米", "五到十米")]
        [InlineData("1-2个", "一到两个")]
        [InlineData("1-2天", "一到两天")]
        // 对照：负数、减法、标签与不匹配单位保持原语义
        [InlineData("今天-5度", "今天负五度")]
        [InlineData("10 - 3 = 7", "十 减 三 等于 七")]
        public void Normalize_HandlesStructuredChineseText(string input, string expected)
        {
            Assert.Equal(expected, ChineseTextNormalizer.Normalize(input));
        }

        [Fact]
        public void ConvertCardinal_ExceedingSixteenDigits_DoesNotThrow()
        {
            Assert.Equal("一零零零零零零零零零零零零零零零零",
                ChineseTextNormalizer.ConvertCardinal("10000000000000000"));
        }

        [Fact]
        public void Normalize_CoversAllMixedLanguageNumericUnitSuffixes_WithoutRawLetters()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });
            string[] suffixes =
            {
                "kg", "KG", "mg", "MG", "km", "KM", "cm", "CM", "mm", "MM",
                "ml", "mL", "ML", "L", "l", "m", "M",
                "GHz", "ghz", "MHz", "mhz", "Hz", "hz", "kW", "KW"
            };

            foreach (string suffix in suffixes)
            {
                string input = $"数值10{suffix}";
                var segments = router.SplitByLanguage(input);
                Assert.Single(segments);
                Assert.Equal(MixedLanguageG2P.Language.Chinese, segments[0].lang);

                string normalized = ChineseTextNormalizer.Normalize(segments[0].segment);
                Assert.DoesNotContain(normalized, char.IsAsciiLetter);
            }

            // End-to-end routing + normalization for M / l single-letter units and ranges
            var broadband = router.SplitByLanguage("宽带速度是100M");
            Assert.Single(broadband);
            Assert.Equal("宽带速度是一百兆", ChineseTextNormalizer.Normalize(broadband[0].segment));

            var cola = router.SplitByLanguage("买了2l可乐");
            Assert.Single(cola);
            Assert.Equal("买了二升可乐", ChineseTextNormalizer.Normalize(cola[0].segment));

            var traffic = router.SplitByLanguage("流量10M-20M");
            Assert.Single(traffic);
            Assert.Equal("流量十到二十兆", ChineseTextNormalizer.Normalize(traffic[0].segment));
        }
    }

    public class G2PNormalizationTests
    {
        private readonly MixedLanguageG2P? _mixed;
        private MixedLanguageG2P Mixed => _mixed ?? throw new InvalidOperationException("G2P resources unavailable");

        public G2PNormalizationTests()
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
            if (!File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) || !Directory.Exists(jieba) ||
                !File.Exists(cmu) || !File.Exists(special) || g2pModel == null ||
                !Directory.Exists(posDir) || !Directory.Exists(segDir))
                return;
            var chinese = new ChineseG2P(vocab, dict, customDict, poly, jieba);
            var english = new EnglishG2P(cmu, g2pModel, customDict, posDir, segDir, special);

            string jpDictDir = Path.Combine(shared, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");
            JapaneseG2P? japanese = Directory.Exists(jpDictDir) ? new JapaneseG2P(jpDictDir, customDict) : null;
            _mixed = new MixedLanguageG2P(chinese, english, japanese, new[] { "zh", "en", "ja" });
        }

        private void EnsureResources()
        {
            G2PTestResources.RequireOrSkip(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
        }

        [SkippableFact]
        public void ChinesePercent_IsSpokenInChinese_NotEnglishPercent()
        {
            EnsureResources();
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
            EnsureResources();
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
            EnsureResources();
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
            EnsureResources();
            var res = Mixed.Process("他买了3kg苹果。");
            Assert.Contains("三公斤", res.NormalizedText);
            Assert.DoesNotContain("kg", res.NormalizedText, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("g ong1", string.Join(" ", res.Phones));
        }

        [SkippableFact]
        public void CurrencyYen_IsSpokenInChinese()
        {
            EnsureResources();
            var res = Mixed.Process("售价￥8999。");
            Assert.Contains("八千九百九十九元", res.NormalizedText);
            Assert.DoesNotContain("￥", res.NormalizedText);
        }

        [SkippableFact]
        public void EnglishWords_DoNotInsertInterWordSpacePhoneme()
        {
            EnsureResources();
            // Seed-TTS-Eval A/B 表明模型训练时英文词间是连续音素；插入 SP 会明显抬高 WER。
            var res = Mixed.Process("Hello World");
            Assert.DoesNotContain("SP", res.Phones);
            Assert.Contains("HH", res.Phones);
            Assert.Contains("W", res.Phones);
        }

        [SkippableFact]
        public void FullWidthLatinLetters_ArePronouncedAsEnglishLetters()
        {
            EnsureResources();
            var res = Mixed.Process("建议您更换四Ｇ网络。");
            Assert.Contains("四G网络", res.NormalizedText);
            Assert.Contains("JH", res.Phones);
            Assert.Contains("IY1", res.Phones);
            Assert.DoesNotContain("SP", res.Phones.Take(2));
        }

        [SkippableFact]
        public void NasalInterjection_UsesEnSymbols_NotUnknown()
        {
            EnsureResources();
            var res = Mixed.Process("嗯，我知道了。");
            Assert.Contains("En2", res.Phones);
            Assert.DoesNotContain("n2", res.Phones);
            Assert.All(res.Phones, p => Assert.NotEqual(0, p.Length));
        }

        [SkippableFact]
        public void EnglishArticleA_RemainsSchwa_WhileLetterAInChineseIsLetterName()
        {
            EnsureResources();
            var article = Mixed.Process("a live show");
            Assert.Contains("AH0", article.Phones);

            var letter = Mixed.Process("A座");
            Assert.Contains("EY1", letter.Phones.Select(p => p.ToUpperInvariant()));
        }

        [SkippableFact]
        public void GroupedNumbersRangesAndSpacedUnits_NormalizeEndToEnd()
        {
            EnsureResources();

            var zhCurrency = Mixed.Process("售价￥12,800");
            Assert.Contains("一万两千八百元", zhCurrency.NormalizedText);

            var enCurrency = Mixed.Process("Price is $1,000");
            Assert.Contains("one thousand dollars", enCurrency.NormalizedText, StringComparison.OrdinalIgnoreCase);

            var tempRange = Mixed.Process("今天10—20℃");
            Assert.Contains("十到二十摄氏度", tempRange.NormalizedText);

            var spacedSpeed = Mixed.Process("限速100 km/h");
            Assert.Contains("一百公里每小时", spacedSpeed.NormalizedText);

            var spacedWeight = Mixed.Process("他买了5 kg苹果");
            Assert.Contains("五公斤", spacedWeight.NormalizedText);
        }

        [SkippableFact]
        public void CjkSingleLetterList_UsesLetterNameForAllLetters()
        {
            EnsureResources();

            var res = Mixed.Process("我买了B、A、C三个");
            var upperPhones = res.Phones.Select(p => p.ToUpperInvariant()).ToList();

            Assert.Contains("EY1", upperPhones);
            Assert.DoesNotContain("AH0", upperPhones);
        }

        [SkippableFact]
        public void SingleQuotedEnglishAndPossessives_ResolveEndToEnd()
        {
            EnsureResources();

            // Pure English quoted words & homographs through MixedLanguageG2P
            var unquotedCmd = Mixed.Process("Use the hello command");
            var curlyQuotedCmd = Mixed.Process("Use the ‘hello’ command");
            var asciiQuotedCmd = Mixed.Process("Use the 'hello' command");
            Assert.Equal(unquotedCmd.Phones, curlyQuotedCmd.Phones);
            Assert.Equal(unquotedCmd.Phones, asciiQuotedCmd.Phones);

            var unquotedRead = Mixed.Process("I read it yesterday");
            var quotedRead = Mixed.Process("I 'read' it yesterday");
            Assert.Equal(unquotedRead.Phones, quotedRead.Phones);

            // Mixed-language quoted English
            var mixedUnquoted = Mixed.Process("请使用hello命令");
            var mixedCurly = Mixed.Process("请使用‘hello’命令");
            var mixedAscii = Mixed.Process("请使用'hello'命令");
            Assert.Equal(mixedUnquoted.Phones, mixedCurly.Phones);
            Assert.Equal(mixedUnquoted.Phones, mixedAscii.Phones);
            Assert.DoesNotContain("'", mixedCurly.NormalizedText);
            Assert.DoesNotContain("'", mixedAscii.NormalizedText);

            var cjkSingleLetterUnquoted = Mixed.Process("这是A");
            var cjkSingleLetterQuoted = Mixed.Process("这是‘A’");
            Assert.Equal(cjkSingleLetterUnquoted.Phones, cjkSingleLetterQuoted.Phones);

            // Plural possessives
            Assert.Equal(Mixed.Process("students books").Phones, Mixed.Process("students' books").Phones);
            Assert.Equal(Mixed.Process("James car").Phones, Mixed.Process("James' car").Phones);

            // Uppercase & CamelCase possessives
            var amSchedule = Mixed.Process("AM's schedule");
            Assert.Equal(new[] { "EY1", "EH1", "M", "Z" }, amSchedule.Phones.Take(4).ToArray());

            var pmSchedule = Mixed.Process("PM's schedule");
            Assert.Equal(new[] { "P", "IY1", "EH1", "M", "Z" }, pmSchedule.Phones.Take(5).ToArray());

            var asAndBs = Mixed.Process("A's and B's");
            Assert.Equal(new[] { "EY1", "Z" }, asAndBs.Phones.Take(2).ToArray());

            var openAiModel = Mixed.Process("OpenAI's model");
            Assert.Contains("OW1", openAiModel.Phones);
            Assert.Contains("AY1", openAiModel.Phones);
            Assert.Contains("Z", openAiModel.Phones);

            // Standard contractions and dictionary-backed elisions remain intact
            var contractions = Mixed.Process("I don't think it's 'tis");
            Assert.DoesNotContain("UNK", contractions.Phones);
            Assert.Contains("OW1", contractions.Phones);
        }
    }
}

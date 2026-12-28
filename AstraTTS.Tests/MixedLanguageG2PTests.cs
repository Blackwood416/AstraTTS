using System;
using System.IO;
using System.Linq;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Core.Frontend.TextNorm;
using Xunit;

namespace AstraTTS.Tests
{
    public class MixedLanguageG2PTests
    {
        private readonly ChineseG2P _chinese = null!;
        private readonly EnglishG2P _english = null!;
        private readonly JapaneseG2P? _japanese;
        private readonly MixedLanguageG2P? _mixed;
        private readonly string? _jpDictDir;
        private MixedLanguageG2P Mixed => _mixed ?? throw new InvalidOperationException("G2P resources unavailable");

        private static readonly string BaseDir = AppDomain.CurrentDomain.BaseDirectory;
        private static readonly string ProjectDir = Path.GetFullPath(Path.Combine(BaseDir, "..", "..", "..", ".."));
        private static readonly string DictDir = Path.Combine(ProjectDir, "resources", "shared", "g2p", "dicts", "chinese");
        private static readonly string EngDictDir = Path.Combine(ProjectDir, "AstraTTS.Core");
        private static readonly string EngModelDir = Path.Combine(ProjectDir, "AstraTTS.Core", "models");

        public MixedLanguageG2PTests()
        {
            string vocab = Path.Combine(DictDir, "opencpop-strict.txt");
            string dict = Path.Combine(DictDir, "mandarin_pinyin.dict");
            string poly = Path.Combine(DictDir, "polyphonic.json");
            string jieba = Path.Combine(DictDir, "jieba");
            string customDict = Path.Combine(ProjectDir, "resources", "shared", "custom_dict.txt");

            string cmu = Path.Combine(ProjectDir, "resources", "shared", "g2p", "dicts", "english", "cmudict.dict");
            string g2pBase = Path.Combine(ProjectDir, "resources", "shared", "g2p", "models", "english");
            string g2pModel = Path.Combine(g2pBase, "checkpoint20.npz");

            string posDir = Path.Combine(g2pBase, "taggers", "averaged_perceptron_tagger_eng");
            string segDir = Path.Combine(g2pBase, "wordsegment");

            string special = Path.Combine(ProjectDir, "resources", "shared", "g2p", "dicts", "english", "en_special_words.txt");
            if (!File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) || !Directory.Exists(jieba) ||
                !File.Exists(cmu) || !File.Exists(special) || !File.Exists(g2pModel) ||
                !Directory.Exists(posDir) || !Directory.Exists(segDir))
                return;

            _chinese = new ChineseG2P(vocab, dict, customDict, poly, jieba);
            _english = new EnglishG2P(cmu, g2pModel, customDict, posDir, segDir, special);

            string jpDictDir = Path.Combine(ProjectDir, "resources", "shared", "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");
            if (Directory.Exists(jpDictDir))
            {
                _jpDictDir = jpDictDir;
                _japanese = new JapaneseG2P(jpDictDir, customDict);
            }

            _mixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en", "ja" });

            // Verify components are loaded
            Assert.True(_english.HasPosTagger, "EnglishPosTagger failed to load.");
            Assert.True(_english.HasWordSegmenter, "EnglishWordSegmenter failed to load.");
        }

        [SkippableFact]
        public void TestNumericRoutingInheritance()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // Case 1: Numbers following Chinese
            var res1 = Mixed.Process("你好123");
            Assert.Contains(res1.Segments ?? new System.Collections.Generic.List<LanguageSegment>(),
                s => s.Text.Contains("一百二十三") && s.Language == PhoneLanguage.Chinese);

            // Case 2: Numbers following English
            var res2 = Mixed.Process("Apple 123");
            Assert.Contains(res2.Segments ?? new System.Collections.Generic.List<LanguageSegment>(),
                s => s.Text.ToLower().Contains("one hundred twenty three") && s.Language == PhoneLanguage.English);
        }

        [SkippableFact]
        public void TestLanguageTag()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("{en 123}");
            Assert.Contains(res.Segments ?? new System.Collections.Generic.List<LanguageSegment>(),
                s => s.Text.ToLower().Contains("one hundred twenty three") && s.Language == PhoneLanguage.English);
        }
        [SkippableFact]
        public void TestReportedIssue()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // GPT{zh 5.3}-Codex should not be split inside the tag
            var res = Mixed.Process("GPT{zh 5.3}-Codex");
            var segments = res.Segments ?? new System.Collections.Generic.List<LanguageSegment>();



            // Check that 5.3 is in a Chinese segment (it should be normalized to 五点三)
            Assert.Contains(segments, s => s.Text.Contains("五点三") && s.Language == PhoneLanguage.Chinese);
            // Check that GPT is in an English segment (it will be expanded to G P T)
            Assert.Contains(segments, s => s.Text.Replace(" ", "").Contains("GPT") && s.Language == PhoneLanguage.English);
            // Check that Codex is in an English segment
            Assert.Contains(segments, s => s.Text.Contains("Codex") && s.Language == PhoneLanguage.English);
        }

        [SkippableFact]
        public void TestNumericDominantLanguage()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // Case 1: 主体为中文的句子，数字应被正规化为中文
            var res1 = Mixed.Process("GPT 5.3 Codex 刚刚发布");
            var seg1 = res1.Segments ?? new System.Collections.Generic.List<LanguageSegment>();
            string debug1 = string.Join(" | ", seg1.Select(s => $"{s.Text} ({s.Language})"));
            Assert.True(seg1.Any(s => s.Text.Contains("五点三") && s.Language == PhoneLanguage.Chinese),
                $"Expected '五点三' in Chinese segment, but got: {debug1}");

            // Case 2: 纯英文句子，数字仍正规化为英文
            var res2 = Mixed.Process("GPT 5.3 Codex just released");
            var seg2 = res2.Segments ?? new System.Collections.Generic.List<LanguageSegment>();
            string debug2 = string.Join(" | ", seg2.Select(s => $"{s.Text} ({s.Language})"));
            Assert.True(seg2.Any(s => s.Language == PhoneLanguage.English && s.Text.ToLower().Contains("five point three")),
                $"Expected 'five point three' in English segment, but got: {debug2}");
        }

        [SkippableFact]
        public void TestLanguageRestriction()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // 默认构造，仅允许 zh, en
            var restrictedMixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en" });

            // Case 1: 包含不允许的语种 (ja) -> 抛出异常
            Assert.ThrowsAny<InvalidOperationException>(() => restrictedMixed.Process("さくら"));

            // Case 2: 包含超过两种语种 -> 抛出异常
            var triMixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "en", "ja" });
            Assert.ThrowsAny<InvalidOperationException>(() => triMixed.Process("GPT さくら 刚刚发布"));
        }

        [SkippableFact]
        public void TestNativeModeTag()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            var res = Mixed.Process("你好 {ni3}{hao3}");
            Assert.Contains("n", res.Phones);
            Assert.Contains("i3", res.Phones);
        }

        [SkippableFact]
        public void TestComplexEnglish()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // Test Currency
            var res1 = Mixed.Process("$5.20");
            string s1 = string.Join(" | ", (res1.Segments ?? new System.Collections.Generic.List<LanguageSegment>()).Select(s => $"{s.Text} ({s.Language})"));
            Assert.True((res1.Segments ?? new System.Collections.Generic.List<LanguageSegment>()).Any(s => s.Text.ToLower().Contains("five dollars and twenty cents")),
                $"Expected 'five dollars and twenty cents', but got: {s1}");

            // Test Date
            var res2 = Mixed.Process("10/1/2023");
            string s2 = string.Join(" | ", (res2.Segments ?? new System.Collections.Generic.List<LanguageSegment>()).Select(s => $"{s.Text} ({s.Language})"));
            Assert.True((res2.Segments ?? new System.Collections.Generic.List<LanguageSegment>()).Any(s => s.Text.ToLower().Contains("october first, twenty twenty three")),
                $"Expected 'october first, twenty twenty three', but got: {s2}");

            // Test Possessive
            var res3 = Mixed.Process("Apple's price");
            // Apple -> AE1 P AH0 L -> ends with L -> + Z
            Assert.Contains("z", res3.Phones.Select(p => p.ToLower()));

            // Test Mixed Currency
            var res4 = Mixed.Process("价格为$5.20");
            string s4 = string.Join(" | ", (res4.Segments ?? new List<LanguageSegment>()).Select(s => $"{s.Text} ({s.Language})"));
            Assert.True((res4.Segments ?? new List<LanguageSegment>()).Any(s => s.Language == PhoneLanguage.Chinese && s.Text.Contains("价格为")),
                $"Expected Chinese '价格为', but got: {s4}");
            Assert.True((res4.Segments ?? new List<LanguageSegment>()).Any(s => s.Language == PhoneLanguage.English && s.Text.ToLower().Contains("five dollars and twenty cents")),
                $"Expected English 'five dollars and twenty cents', but got: {s4}");
        }


        [SkippableFact]
        public void TestSpecialDictCase()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // "OpenAI" should match "openai" in specialDict despite camelCase splitting
            var res = Mixed.Process("OpenAI");
            // openai in special dict is: OW1 P AH0 N EY0 AY1
            // If split into "Open AI", it becomes: OW1 P AH0 N [SP] EY1 AY1
            Assert.Contains("ey0", res.Phones.Select(p => p.ToLower()));
            Assert.DoesNotContain("sp", res.Phones.Select(p => p.ToLower())); // Should not be split with a space/SP
        }

        [SkippableFact]
        public void TestAcronymsAndAlphanumeric()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // AI should match specialDict and NOT be split into A I
            var resAI = Mixed.Process("AI is helpful");
            Assert.Contains("ey1", resAI.Phones.Select(p => p.ToLower()));
            Assert.Contains("ay1", resAI.Phones.Select(p => p.ToLower()));
            // If it was split into "A I", it would contain "ah0" (from A)
            Assert.DoesNotContain("ah0", resAI.Phones.Select(p => p.ToLower()).Take(1));

            // GPT4 should become GPT 4 and match GPT in specialDict
            var resGPT4 = Mixed.Process("GPT4");
            // GPT in specialDict: JH IY1 P IY1 T IY1
            Assert.Contains("jh", resGPT4.Phones.Select(p => p.ToLower()));
            // 4 should be normalized to "four": F AO1 R
            Assert.Contains("f", resGPT4.Phones.Select(p => p.ToLower()));
            Assert.Contains("ao1", resGPT4.Phones.Select(p => p.ToLower()));
        }

        [SkippableFact]
        public void TestHomographs()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // Test "read"
            // "I will read" -> read (VB) -> /riːd/ (IY1)
            var res1 = Mixed.Process("I will read it");
            Assert.Contains("iy1", res1.Phones.Select(p => p.ToLower()));

            // "I read it yesterday" -> read (VBD) -> /rɛd/ (EH1)
            var res2 = Mixed.Process("I read it yesterday");
            string phones2 = string.Join(" ", res2.Phones);
            Assert.True(res2.Phones.Any(p => p.Equals("eh1", StringComparison.OrdinalIgnoreCase)),
                $"Expected 'eh1' for 'read' (VBD) in 'I read it yesterday', but got: {phones2}");
            Assert.False(res2.Phones.Any(p => p.Equals("iy1", StringComparison.OrdinalIgnoreCase)),
                $"Expected NOT to have 'iy1' for 'read' (VBD) in 'I read it yesterday', but got: {phones2}");

            // "I have read this" -> read (VBN) -> /rɛd/ (EH1)
            var res2b = Mixed.Process("I have read this yesterday");
            string phones2b = string.Join(" ", res2b.Phones);
            Assert.True(res2b.Phones.Any(p => p.Equals("eh1", StringComparison.OrdinalIgnoreCase)),
                $"Expected 'eh1' for 'read' (VBN) in 'I have read this yesterday', but got: {phones2b}");
            Assert.False(res2b.Phones.Any(p => p.Equals("iy1", StringComparison.OrdinalIgnoreCase)),
                $"Expected NOT to have 'iy1' for 'read' (VBN) in 'I have read this yesterday', but got: {phones2b}");

            // Test "lead"
            // "lead pipe" -> lead (NN) -> /lɛd/ (EH1)
            var res3 = Mixed.Process("lead pipe");
            Assert.Contains("eh1", res3.Phones.Select(p => p.ToLower()));
            Assert.DoesNotContain("iy1", res3.Phones.Select(p => p.ToLower()));

            // "they lead the way" -> lead (VB/VBP) -> /liːd/ (IY1)
            var res4 = Mixed.Process("they lead the way");
            Assert.Contains("iy1", res4.Phones.Select(p => p.ToLower()));

            // Test "present"
            // "they present the award" -> present (VB) -> /prɪˈzɛnt/ (IY0 Z EH1 N T)
            var res5 = Mixed.Process("they present the award");
            Assert.Contains("z", res5.Phones.Select(p => p.ToLower()));

            // "a birthday present" -> present (NN) -> /ˈprɛzənt/ (EH1 Z AH0 N T)
            var res6 = Mixed.Process("a birthday present");
            // actually "present" as NN has [P R EH1 Z AH0 N T] as well in some dicts, 
            // but the main difference is stress and phonemes in some cases.
            // My implementation: VB -> IY0 Z EH1 N T, NN -> EH1 Z AH0 N T
            Assert.Contains("iy0", res5.Phones.Select(p => p.ToLower()));
            Assert.DoesNotContain("iy0", res6.Phones.Select(p => p.ToLower()));

            // Test "live"
            // "They live here" -> live (VBP) -> /lɪv/ (IH1)
            var res7 = Mixed.Process("They live here");
            Assert.Contains("ih1", res7.Phones.Select(p => p.ToLower()));
            Assert.DoesNotContain("ay1", res7.Phones.Select(p => p.ToLower()));

            // "a live show" -> live (JJ) -> /laɪv/ (AY1)
            var res8 = Mixed.Process("a live show");
            Assert.Contains("ay1", res8.Phones.Select(p => p.ToLower()));
            Assert.DoesNotContain("ih1", res8.Phones.Select(p => p.ToLower()));

            // Test "record"
            // "record a song" -> record (VB) -> /rɪˈkɔːrd/ (IH0)
            var res9 = Mixed.Process("I record a song");
            Assert.Contains("ih0", res9.Phones.Select(p => p.ToLower()));
            Assert.DoesNotContain("eh1", res9.Phones.Select(p => p.ToLower()));

            // "a new record" -> record (NN) -> /ˈrɛkərd/ (EH1)
            var res10 = Mixed.Process("a new record");
            Assert.Contains("eh1", res10.Phones.Select(p => p.ToLower()));
            Assert.DoesNotContain("ih0", res10.Phones.Select(p => p.ToLower()));

            // Test "object"
            // "I object" -> object (VBP) -> /əbˈdʒɛkt/ (AH0)
            var res11 = Mixed.Process("I object");
            Assert.Contains("ah0", res11.Phones.Select(p => p.ToLower()));

            // "a flying object" -> object (NN) -> /ˈɒbdʒɪkt/ (AA1)
            var res12 = Mixed.Process("a flying object");
            Assert.Contains("aa1", res12.Phones.Select(p => p.ToLower()));

            // Test "desert"
            // "do not desert me" -> desert (VB) -> /dɪˈzɜːrt/ (IH0 Z ER1 T)
            var res13 = Mixed.Process("do not desert me");
            Assert.Contains("er1", res13.Phones.Select(p => p.ToLower()));

            // "a hot desert" -> desert (NN) -> /ˈdɛzərt/ (EH1 Z ER0 T)
            var res14 = Mixed.Process("a hot desert");
            Assert.Contains("eh1", res14.Phones.Select(p => p.ToLower()));
        }

        [SkippableFact]
        public void TestCompoundWords()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // "overload" -> over + load
            var res1 = Mixed.Process("overload");
            // "over" -> OW1 V ER0, "load" -> L OW1 D
            Assert.Contains("v", res1.Phones.Select(p => p.ToLower()));
            Assert.Contains("l", res1.Phones.Select(p => p.ToLower()));

            // "waterfall" -> water + fall
            var res2 = Mixed.Process("waterfall");
            Assert.Contains("w", res2.Phones.Select(p => p.ToLower()));
            Assert.Contains("f", res2.Phones.Select(p => p.ToLower()));
        }

        [SkippableFact]
        public void TestJapaneseCustomDict()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            Skip.If(_japanese == null || _jpDictDir == null, "Japanese dictionary unavailable");

            // Use a self-contained test dictionary instead of relying on optional entries
            // in resources/shared/custom_dict.txt (the shipped minimal resources may comment them out).
            string tempDict = Path.Combine(Path.GetTempPath(), $"astratts_jp_custom_{Guid.NewGuid():N}.txt");
            try
            {
                File.WriteAllText(tempDict, "TEST_JP\tv i d e o\nこんにちは\ta k i b a r a\n");
                using var jp = new JapaneseG2P(_jpDictDir, tempDict);
                var mixed = new MixedLanguageG2P(_chinese, _english, jp, new[] { "zh", "en", "ja" });

                // "TEST_JP" is ASCII, so force Japanese routing to exercise the Japanese custom dict.
                var res = mixed.Process("{ja TEST_JP}");
                Assert.Contains("v", res.Phones);
                Assert.Contains("i", res.Phones);
                Assert.Contains("d", res.Phones);
                Assert.Contains("e", res.Phones);
                Assert.Contains("o", res.Phones);

                // "こんにちは" is in the test custom dict as "a k i b a r a"
                var res2 = mixed.Process("こんにちは");
                Assert.Contains("k", res2.Phones);
                Assert.Contains("b", res2.Phones);
            }
            finally
            {
                try { File.Delete(tempDict); } catch { }
            }
        }

        [SkippableFact]
        public void TestJapaneseLanguageSwitching()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            // "我刚才在听《さくら》，旋律非常优美。"
            // Expected Segments:
            // 1. "我刚才在听" (ZH)
            // 2. "《" (Other/Symbol -> processed separately)
            // 3. "さくら" (JP)
            // 4. "》，" (Other/Symbol+Punc -> separate or handled)
            // 5. "旋律非常优美" (ZH)

            var res = Mixed.Process("我刚才在听《さくら》，旋律非常优美。");
            var segments = res.Segments ?? new System.Collections.Generic.List<LanguageSegment>();

            // Check segments
            Assert.Contains(segments, s => s.Text.Contains("我刚才在听") && s.Language == PhoneLanguage.Chinese);
            Assert.Contains(segments, s => s.Text.Contains("さくら") && s.Language == PhoneLanguage.Japanese);
            Assert.Contains(segments, s => s.Text.Contains("旋律非常优美") && s.Language == PhoneLanguage.Chinese);

            // Check if punctuation phones are present
            // ， was mapped to , in Process loop
            Assert.Contains(",", res.Phones);

            // Book titles should NOT be in the phones (mapped to " " which doesn't add a phone)
            // but punctuation should.
            Assert.Contains(".", res.Phones); // Ending period
        }
        [SkippableFact]
        public void TestIssue5_ChineseJapaneseMixedWithKanaDoesNotTurnWholeSentenceToJapanese()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            Skip.If(_japanese == null, "Japanese dictionary unavailable");

            var res = Mixed.Process("今天天气真好，我们去吃ラーメン吧。");
            var segments = res.Segments ?? new System.Collections.Generic.List<LanguageSegment>();

            Assert.Contains(segments, s => s.Text.Contains("今天天气真好") && s.Language == PhoneLanguage.Chinese);
            Assert.Contains(segments, s => s.Text.Contains("ラーメン") && s.Language == PhoneLanguage.Japanese);
            Assert.Contains(segments, s => s.Text.Contains("吧") && s.Language == PhoneLanguage.Chinese);

            Assert.NotNull(res.LanguageTags);
            Assert.Contains(PhoneLanguage.Chinese, res.LanguageTags!);
            Assert.Contains(PhoneLanguage.Japanese, res.LanguageTags!);
        }

        [Fact]
        public void SplitByLanguage_AsciiPeriod_OnlyNumericBetweenAsciiDigits()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // Sentence-ending period after English / Chinese / digits is Punctuation
            var enPeriod = router.SplitByLanguage("Hello world.");
            Assert.Equal(2, enPeriod.Count);
            Assert.Equal(("Hello world", MixedLanguageG2P.Language.English), enPeriod[0]);
            Assert.Equal((".", MixedLanguageG2P.Language.Punctuation), enPeriod[1]);

            var zhPeriod = router.SplitByLanguage("你好.");
            Assert.Equal(2, zhPeriod.Count);
            Assert.Equal(("你好", MixedLanguageG2P.Language.Chinese), zhPeriod[0]);
            Assert.Equal((".", MixedLanguageG2P.Language.Punctuation), zhPeriod[1]);

            var trailingDigitPeriod = router.SplitByLanguage("100.");
            Assert.Equal(2, trailingDigitPeriod.Count);
            Assert.Equal((".", MixedLanguageG2P.Language.Punctuation), trailingDigitPeriod[1]);

            // Abbreviations like "10 a.m." do not spawn extra dominant-language segments for '.'
            var amSegs = router.SplitByLanguage("上午10 a.m.开会");
            Assert.Equal(2, amSegs.Count(s => s.segment == "." && s.lang == MixedLanguageG2P.Language.Punctuation));
            Assert.DoesNotContain(amSegs, s => s.segment == "." && s.lang == MixedLanguageG2P.Language.Chinese);

            // Decimal between ASCII digits remains Numeric and inherits dominant language
            var decimalSegs = router.SplitByLanguage("版本5.3发布");
            Assert.Single(decimalSegs);
            Assert.Equal(("版本5.3发布", MixedLanguageG2P.Language.Chinese), decimalSegs[0]);
        }

        [Fact]
        public void SplitByLanguage_MergesCompoundAndExtendedNumericUnits()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // 100km/h must merge as a single numeric unit rather than matching km first
            var speed = router.SplitByLanguage("限速100km/h。");
            Assert.Equal(2, speed.Count);
            Assert.Equal(("限速100km/h", MixedLanguageG2P.Language.Chinese), speed[0]);
            Assert.Equal(("。", MixedLanguageG2P.Language.Punctuation), speed[1]);

            // Frequency and power units: GHz, MHz, Hz, kW
            var freqPower = router.SplitByLanguage("主频2.4GHz，带宽100MHz，刷新60Hz，功率5kW。");
            Assert.DoesNotContain(freqPower, s => s.lang == MixedLanguageG2P.Language.English);
            Assert.Contains(freqPower, s => s.segment == "主频2.4GHz" && s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Contains(freqPower, s => s.segment == "带宽100MHz" && s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Contains(freqPower, s => s.segment == "刷新60Hz" && s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Contains(freqPower, s => s.segment == "功率5kW" && s.lang == MixedLanguageG2P.Language.Chinese);

            // Temperature units: °C, °F, ℃, ℉
            var tempsZh = router.SplitByLanguage("今天25°C，明天77°F，后天25℃。");
            Assert.DoesNotContain(tempsZh, s => s.lang == MixedLanguageG2P.Language.English);
            Assert.Contains(tempsZh, s => s.segment == "今天25°C" && s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Contains(tempsZh, s => s.segment == "明天77°F" && s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Contains(tempsZh, s => s.segment == "后天25℃" && s.lang == MixedLanguageG2P.Language.Chinese);

            // ℃ followed by space in English context
            var tempsEn = router.SplitByLanguage("It is 25℃ today.");
            Assert.Equal(2, tempsEn.Count);
            Assert.Equal(("It is 25℃ today", MixedLanguageG2P.Language.English), tempsEn[0]);
            Assert.Equal((".", MixedLanguageG2P.Language.Punctuation), tempsEn[1]);
        }

        [Fact]
        public void SplitByLanguage_YenInheritsDominantLanguageAndRespectsAllowedLanguages()
        {
            var routerAll = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // Japanese text with ¥ routes to Japanese, not hardcoded Chinese
            var jaYen = routerAll.SplitByLanguage("価格は¥1000です。");
            Assert.Equal(2, jaYen.Count);
            Assert.Equal(("価格は¥1000です", MixedLanguageG2P.Language.Japanese), jaYen[0]);
            Assert.Equal(("。", MixedLanguageG2P.Language.Punctuation), jaYen[1]);

            // Chinese text with ￥ still routes to Chinese
            var zhYen = routerAll.SplitByLanguage("售价￥8999。");
            Assert.Equal(2, zhYen.Count);
            Assert.Equal(("售价￥8999", MixedLanguageG2P.Language.Chinese), zhYen[0]);
            Assert.Equal(("。", MixedLanguageG2P.Language.Punctuation), zhYen[1]);

            // Japanese-only allowedLanguages must not throw TtsValidationException for ¥1000
            var routerJaOnly = new MixedLanguageG2P(null!, null!, null, new[] { "ja" });
            var jaOnlyYen = routerJaOnly.SplitByLanguage("¥1000");
            Assert.Single(jaOnlyYen);
            Assert.Equal(("¥1000", MixedLanguageG2P.Language.Japanese), jaOnlyYen[0]);

            // Dollar/Euro/Pound English routing remains intact
            var mixedUsd = routerAll.SplitByLanguage("价格为$5.20");
            Assert.Equal(2, mixedUsd.Count);
            Assert.Equal(("价格为", MixedLanguageG2P.Language.Chinese), mixedUsd[0]);
            Assert.Equal(("$5.20", MixedLanguageG2P.Language.English), mixedUsd[1]);
        }

        [Fact]
        public void NormalizePunctuationAndSplitByLanguage_PreservesBookTitlesWithoutSp()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            string normalizedMixed = LanguageDetector.NormalizePunctuation("我刚才在听《さくら》。");
            Assert.Equal("我刚才在听《さくら》.", normalizedMixed);

            var mixedSegs = router.SplitByLanguage(normalizedMixed);
            Assert.Equal(5, mixedSegs.Count);
            Assert.Equal(("我刚才在听", MixedLanguageG2P.Language.Chinese), mixedSegs[0]);
            Assert.Equal(("《", MixedLanguageG2P.Language.Symbol), mixedSegs[1]);
            Assert.Equal(("さくら", MixedLanguageG2P.Language.Japanese), mixedSegs[2]);
            Assert.Equal(("》", MixedLanguageG2P.Language.Symbol), mixedSegs[3]);
            Assert.Equal((".", MixedLanguageG2P.Language.Punctuation), mixedSegs[4]);

            string normalizedJa = LanguageDetector.NormalizePunctuation("《さくら》。");
            Assert.Equal("《さくら》.", normalizedJa);

            var jaSegs = router.SplitByLanguage(normalizedJa);
            Assert.Equal(4, jaSegs.Count);
            Assert.Equal(("《", MixedLanguageG2P.Language.Symbol), jaSegs[0]);
            Assert.Equal(("さくら", MixedLanguageG2P.Language.Japanese), jaSegs[1]);
            Assert.Equal(("》", MixedLanguageG2P.Language.Symbol), jaSegs[2]);
            Assert.Equal((".", MixedLanguageG2P.Language.Punctuation), jaSegs[3]);
        }

        [SkippableFact]
        public void TestKatakanaAdjacentKanjiCompoundRoutesToJapanese()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            Skip.If(_japanese == null, "Japanese dictionary unavailable");

            var zhJaMixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "ja" });
            var res = zhJaMixed.Process("東京タワー");
            var segments = res.Segments ?? new System.Collections.Generic.List<LanguageSegment>();

            Assert.Single(segments);
            Assert.Equal(PhoneLanguage.Japanese, segments[0].Language);
            Assert.Contains("東京タワー", segments[0].Text);
        }

        [SkippableFact]
        public void TestExplicitLanguageAndInlineTagsStillOverride()
        {
            Skip.If(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
            Skip.If(_japanese == null, "Japanese dictionary unavailable");

            var zhJaMixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "ja" });

            var inlineJa = zhJaMixed.Process("{ja 今天天气真好}");
            Assert.All(inlineJa.Segments ?? new System.Collections.Generic.List<LanguageSegment>(),
                s => Assert.Equal(PhoneLanguage.Japanese, s.Language));

            var explicitJa = zhJaMixed.Process("今天天气真好", explicitLanguage: "ja");
            Assert.All(explicitJa.Segments ?? new System.Collections.Generic.List<LanguageSegment>(),
                s => Assert.Equal(PhoneLanguage.Japanese, s.Language));
        }
    }
}

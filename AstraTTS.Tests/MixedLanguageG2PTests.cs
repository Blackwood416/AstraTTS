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

        public MixedLanguageG2PTests()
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

            _chinese = new ChineseG2P(vocab, dict, customDict, poly, jieba);
            _english = new EnglishG2P(cmu, g2pModel, customDict, posDir, segDir, special);

            string jpDictDir = Path.Combine(shared, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");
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

        private void EnsureResources()
        {
            G2PTestResources.RequireOrSkip(_mixed == null, "G2P resources unavailable (resources/shared/g2p)");
        }

        private void EnsureJapaneseResources()
        {
            EnsureResources();
            G2PTestResources.RequireOrSkip(_japanese == null || _jpDictDir == null, "Japanese dictionary unavailable (resources/shared/g2p)");
        }

        [SkippableFact]
        public void TestNumericRoutingInheritance()
        {
            EnsureResources();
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
            EnsureResources();
            var res = Mixed.Process("{en 123}");
            Assert.Contains(res.Segments ?? new System.Collections.Generic.List<LanguageSegment>(),
                s => s.Text.ToLower().Contains("one hundred twenty three") && s.Language == PhoneLanguage.English);
        }
        [SkippableFact]
        public void TestReportedIssue()
        {
            EnsureResources();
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
            EnsureResources();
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
            EnsureResources();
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
            EnsureResources();
            var res = Mixed.Process("你好 {ni3}{hao3}");
            Assert.Contains("n", res.Phones);
            Assert.Contains("i3", res.Phones);
        }

        [SkippableFact]
        public void TestComplexEnglish()
        {
            EnsureResources();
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
            EnsureResources();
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
            EnsureResources();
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
            EnsureResources();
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
            EnsureResources();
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
            EnsureJapaneseResources();

            // Use a self-contained test dictionary instead of relying on optional entries
            // in resources/shared/custom_dict.txt (the shipped minimal resources may comment them out).
            string tempDict = Path.Combine(Path.GetTempPath(), $"astratts_jp_custom_{Guid.NewGuid():N}.txt");
            try
            {
                File.WriteAllText(tempDict, "TEST_JP\tv i d e o\nこんにちは\ta k i b a r a\n");
                using var jp = new JapaneseG2P(_jpDictDir!, tempDict);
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
            EnsureJapaneseResources();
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
            EnsureJapaneseResources();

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

            // Trailing sentence-ending period is absorbed into monolingual spans
            var enPeriod = router.SplitByLanguage("Hello world.");
            Assert.Single(enPeriod);
            Assert.Equal(("Hello world.", MixedLanguageG2P.Language.English), enPeriod[0]);

            var zhPeriod = router.SplitByLanguage("你好.");
            Assert.Single(zhPeriod);
            Assert.Equal(("你好.", MixedLanguageG2P.Language.Chinese), zhPeriod[0]);

            var trailingDigitPeriod = router.SplitByLanguage("100.");
            Assert.Single(trailingDigitPeriod);
            Assert.Equal(("100.", MixedLanguageG2P.Language.English), trailingDigitPeriod[0]);

            // Abbreviations like "10 a.m." do not spawn extra dominant-language segments for '.'
            // Internal '.' in a.m. is absorbed into English; boundary '.' before Chinese stays Punctuation
            var amSegs = router.SplitByLanguage("上午10 a.m.开会");
            Assert.Contains(amSegs, s => s.segment == "a.m" && s.lang == MixedLanguageG2P.Language.English);
            Assert.Contains(amSegs, s => s.segment == "." && s.lang == MixedLanguageG2P.Language.Punctuation);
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
            Assert.Single(speed);
            Assert.Equal(("限速100km/h。", MixedLanguageG2P.Language.Chinese), speed[0]);

            // Frequency and power units: GHz, MHz, Hz, kW (single Chinese segment with absorbed punctuation)
            var freqPower = router.SplitByLanguage("主频2.4GHz，带宽100MHz，刷新60Hz，功率5kW。");
            Assert.DoesNotContain(freqPower, s => s.lang == MixedLanguageG2P.Language.English);
            Assert.Single(freqPower);
            Assert.Equal(("主频2.4GHz，带宽100MHz，刷新60Hz，功率5kW。", MixedLanguageG2P.Language.Chinese), freqPower[0]);

            // Temperature units: °C, °F, ℃, ℉
            var tempsZh = router.SplitByLanguage("今天25°C，明天77°F，后天25℃。");
            Assert.DoesNotContain(tempsZh, s => s.lang == MixedLanguageG2P.Language.English);
            Assert.Single(tempsZh);
            Assert.Equal(("今天25°C，明天77°F，后天25℃。", MixedLanguageG2P.Language.Chinese), tempsZh[0]);

            // ℃ followed by space in English context
            var tempsEn = router.SplitByLanguage("It is 25℃ today.");
            Assert.Single(tempsEn);
            Assert.Equal(("It is 25℃ today.", MixedLanguageG2P.Language.English), tempsEn[0]);
        }

        [Fact]
        public void SplitByLanguage_YenInheritsDominantLanguageAndRespectsAllowedLanguages()
        {
            var routerAll = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // Japanese text with ¥ routes to Japanese, not hardcoded Chinese
            var jaYen = routerAll.SplitByLanguage("価格は¥1000です。");
            Assert.Single(jaYen);
            Assert.Equal(("価格は¥1000です。", MixedLanguageG2P.Language.Japanese), jaYen[0]);

            // Chinese text with ￥ still routes to Chinese
            var zhYen = routerAll.SplitByLanguage("售价￥8999。");
            Assert.Single(zhYen);
            Assert.Equal(("售价￥8999。", MixedLanguageG2P.Language.Chinese), zhYen[0]);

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

            // Boundary 《 between Chinese and Japanese stays standalone Symbol; trailing 》. is absorbed into Japanese
            var mixedSegs = router.SplitByLanguage(normalizedMixed);
            Assert.Equal(3, mixedSegs.Count);
            Assert.Equal(("我刚才在听", MixedLanguageG2P.Language.Chinese), mixedSegs[0]);
            Assert.Equal(("《", MixedLanguageG2P.Language.Symbol), mixedSegs[1]);
            Assert.Equal(("さくら》.", MixedLanguageG2P.Language.Japanese), mixedSegs[2]);

            string normalizedJa = LanguageDetector.NormalizePunctuation("《さくら》。");
            Assert.Equal("《さくら》.", normalizedJa);

            var jaSegs = router.SplitByLanguage(normalizedJa);
            Assert.Single(jaSegs);
            Assert.Equal(("《さくら》.", MixedLanguageG2P.Language.Japanese), jaSegs[0]);
        }

        [SkippableFact]
        public void TestKatakanaAdjacentKanjiCompoundRoutesToJapanese()
        {
            EnsureJapaneseResources();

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
            EnsureJapaneseResources();

            var zhJaMixed = new MixedLanguageG2P(_chinese, _english, _japanese, new[] { "zh", "ja" });

            var inlineJa = zhJaMixed.Process("{ja 今天天气真好}");
            Assert.All(inlineJa.Segments ?? new System.Collections.Generic.List<LanguageSegment>(),
                s => Assert.Equal(PhoneLanguage.Japanese, s.Language));

            var explicitJa = zhJaMixed.Process("今天天气真好", explicitLanguage: "ja");
            Assert.All(explicitJa.Segments ?? new System.Collections.Generic.List<LanguageSegment>(),
                s => Assert.Equal(PhoneLanguage.Japanese, s.Language));
        }

        [Fact]
        public void SplitByLanguage_ThousandsCommasStayIntact_WhileNonThousandsListsSplit()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // Grouped numbers stay intact in Chinese, English, Japanese, and standalone contexts
            var standalone = router.SplitByLanguage("1,000");
            Assert.Single(standalone);
            Assert.Equal(("1,000", MixedLanguageG2P.Language.English), standalone[0]);

            var zhYen = router.SplitByLanguage("售价￥12,800");
            Assert.Single(zhYen);
            Assert.Equal(("售价￥12,800", MixedLanguageG2P.Language.Chinese), zhYen[0]);

            var enUsd = router.SplitByLanguage("Price is $1,000");
            Assert.Single(enUsd);
            Assert.Equal(("Price is $1,000", MixedLanguageG2P.Language.English), enUsd[0]);

            var mixedUsd = router.SplitByLanguage("价格为$1,000");
            Assert.Equal(2, mixedUsd.Count);
            Assert.Equal(("价格为", MixedLanguageG2P.Language.Chinese), mixedUsd[0]);
            Assert.Equal(("$1,000", MixedLanguageG2P.Language.English), mixedUsd[1]);

            var jaYen = router.SplitByLanguage("価格は¥12,800です。");
            Assert.Single(jaYen);
            Assert.Equal(("価格は¥12,800です。", MixedLanguageG2P.Language.Japanese), jaYen[0]);

            var multiGroup = router.SplitByLanguage("总计1,000,000.50元");
            Assert.Single(multiGroup);
            Assert.Equal(("总计1,000,000.50元", MixedLanguageG2P.Language.Chinese), multiGroup[0]);

            // Monolingual comma lists absorb commas into the surrounding language while normalizers still keep non-thousands commas separate
            var commaList = router.SplitByLanguage("1,2,3");
            Assert.Single(commaList);
            Assert.Equal(("1,2,3", MixedLanguageG2P.Language.English), commaList[0]);
            Assert.Equal("one , two , three", EnglishTextNormalizer.Normalize(commaList[0].segment));

            // Cross-language comma between English and Chinese still splits at boundary
            var crossBoundary = router.SplitByLanguage("Hello,你好");
            Assert.Contains(crossBoundary, s => s.segment == "," && s.lang == MixedLanguageG2P.Language.Punctuation);
        }

        [Fact]
        public void SplitByLanguage_BridgesOptionalWhitespaceBeforeUnits_AndMergesNumericRanges()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // Spaced units in Chinese and English
            var speedZh = router.SplitByLanguage("限速100 km/h。");
            Assert.Single(speedZh);
            Assert.Equal(("限速100 km/h。", MixedLanguageG2P.Language.Chinese), speedZh[0]);

            var weightZh = router.SplitByLanguage("他买了5 kg苹果。");
            Assert.Single(weightZh);
            Assert.Equal(("他买了5 kg苹果。", MixedLanguageG2P.Language.Chinese), weightZh[0]);

            var tempSpacedZh = router.SplitByLanguage("今天25 °C，明天25 ℃。");
            Assert.DoesNotContain(tempSpacedZh, s => s.lang == MixedLanguageG2P.Language.English);
            Assert.Single(tempSpacedZh);
            Assert.Equal(("今天25 °C，明天25 ℃。", MixedLanguageG2P.Language.Chinese), tempSpacedZh[0]);

            var speedEn = router.SplitByLanguage("Speed is 100 km/h.");
            Assert.Single(speedEn);
            Assert.Equal(("Speed is 100 km/h.", MixedLanguageG2P.Language.English), speedEn[0]);

            var weightEn = router.SplitByLanguage("Weight is 5 kg.");
            Assert.Single(weightEn);
            Assert.Equal(("Weight is 5 kg.", MixedLanguageG2P.Language.English), weightEn[0]);

            var tempSpacedEn = router.SplitByLanguage("It is 25 ℃ today.");
            Assert.Single(tempSpacedEn);
            Assert.Equal(("It is 25 ℃ today.", MixedLanguageG2P.Language.English), tempSpacedEn[0]);

            // Numeric ranges with — / ~ / ～ / – / -
            var emDashRange = router.SplitByLanguage("气温10—20℃。");
            Assert.Single(emDashRange);
            Assert.Equal(("气温10—20℃。", MixedLanguageG2P.Language.Chinese), emDashRange[0]);

            var tildeRange = router.SplitByLanguage("气温10~20℃。");
            Assert.Single(tildeRange);
            Assert.Equal(("气温10~20℃。", MixedLanguageG2P.Language.Chinese), tildeRange[0]);

            var fullTildeRange = router.SplitByLanguage("气温10～20℃。");
            Assert.Single(fullTildeRange);
            Assert.Equal(("气温10～20℃。", MixedLanguageG2P.Language.Chinese), fullTildeRange[0]);

            var enDashRange = router.SplitByLanguage("气温10–20℃。");
            Assert.Single(enDashRange);
            Assert.Equal(("气温10–20℃。", MixedLanguageG2P.Language.Chinese), enDashRange[0]);

            var hyphenSpeedRange = router.SplitByLanguage("限速100-200 km/h。");
            Assert.Single(hyphenSpeedRange);
            Assert.Equal(("限速100-200 km/h。", MixedLanguageG2P.Language.Chinese), hyphenSpeedRange[0]);

            // Regressions: arithmetic subtraction and English word spacing remain intact
            var subtraction = router.SplitByLanguage("计算5 - 3 = 2");
            Assert.Single(subtraction);
            Assert.Equal(("计算5 - 3 = 2", MixedLanguageG2P.Language.Chinese), subtraction[0]);
            Assert.Equal("计算五 减 三 等于 二", ChineseTextNormalizer.Normalize(subtraction[0].segment));

            var enWords = router.SplitByLanguage("Hello World");
            Assert.Single(enWords);
            Assert.Equal(("Hello World", MixedLanguageG2P.Language.English), enWords[0]);
        }

        [Fact]
        public void SplitByLanguage_TwoPassJapaneseRouting_AndRegressionGuards()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // Leading number before Japanese kanji + hiragana routes completely to Japanese
            var leadingNumJa = router.SplitByLanguage("2026年東京の夏");
            Assert.Single(leadingNumJa);
            Assert.Equal(("2026年東京の夏", MixedLanguageG2P.Language.Japanese), leadingNumJa[0]);

            // Punctuation-separated Japanese kanji routes completely to Japanese as a single segment without Chinese fallback
            var commaJa = router.SplitByLanguage("東京、大阪へ行きます");
            Assert.DoesNotContain(commaJa, s => s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Single(commaJa);
            Assert.Equal(("東京、大阪へ行きます", MixedLanguageG2P.Language.Japanese), commaJa[0]);

            // Brackets between kana and kanji keep entire Japanese sentence in Japanese
            var bracketJa1 = router.SplitByLanguage("東京（とうきょう）へ行きます。");
            Assert.DoesNotContain(bracketJa1, s => s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Single(bracketJa1);
            Assert.Equal(("東京（とうきょう）へ行きます。", MixedLanguageG2P.Language.Japanese), bracketJa1[0]);

            var bracketJa2 = router.SplitByLanguage("これは（東京）です。");
            Assert.DoesNotContain(bracketJa2, s => s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Single(bracketJa2);
            Assert.Equal(("これは（東京）です。", MixedLanguageG2P.Language.Japanese), bracketJa2[0]);

            // Japanese kanji + punctuation + English + Hiragana routes to Japanese & English only (no 3-lang exception)
            var jaEn = router.SplitByLanguage("東京、Appleへ行きます");
            Assert.DoesNotContain(jaEn, s => s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Contains(jaEn, s => s.segment == "東京" && s.lang == MixedLanguageG2P.Language.Japanese);
            Assert.Contains(jaEn, s => s.segment == "Apple" && s.lang == MixedLanguageG2P.Language.English);
            Assert.Contains(jaEn, s => s.segment == "へ行きます" && s.lang == MixedLanguageG2P.Language.Japanese);

            // Regression: Chinese sentence with borrowed katakana keeps Chinese clauses in Chinese
            var zhWithKatakana = router.SplitByLanguage("今天天气真好，我们去吃ラーメン吧。");
            Assert.Contains(zhWithKatakana, s => s.segment == "今天天气真好，我们去吃" && s.lang == MixedLanguageG2P.Language.Chinese);
            Assert.Contains(zhWithKatakana, s => s.segment == "ラーメン" && s.lang == MixedLanguageG2P.Language.Japanese);
            Assert.Contains(zhWithKatakana, s => s.segment == "吧。" && s.lang == MixedLanguageG2P.Language.Chinese);

            // Regression: True 3-language input still throws TtsValidationException
            Assert.Throws<AstraTTS.Core.Core.TtsValidationException>(() => router.SplitByLanguage("GPT さくら 刚刚发布"));
        }

        [Fact]
        public void IsSingleLetterInCjkContext_ScansAcrossPunctuationAndSingleLetterLists()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // Middle, leading, and trailing letters in CJK punctuation list
            var listSegs = router.SplitByLanguage("我买了B、A、C三个");
            int idxB = listSegs.FindIndex(s => s.segment == "B");
            int idxA = listSegs.FindIndex(s => s.segment == "A");
            int idxC = listSegs.FindIndex(s => s.segment == "C");

            Assert.True(idxB >= 0 && idxA >= 0 && idxC >= 0);
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(listSegs, idxB, null));
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(listSegs, idxA, MixedLanguageG2P.Language.English));
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(listSegs, idxC, MixedLanguageG2P.Language.English));

            // Leading list (CJK only after) and trailing list (CJK only before)
            var leadingList = router.SplitByLanguage("B、A、C三个");
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(leadingList, leadingList.FindIndex(s => s.segment == "B"), null));
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(leadingList, leadingList.FindIndex(s => s.segment == "A"), MixedLanguageG2P.Language.English));

            var trailingList = router.SplitByLanguage("我买了B、A、C");
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(trailingList, trailingList.FindIndex(s => s.segment == "A"), MixedLanguageG2P.Language.English));
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(trailingList, trailingList.FindIndex(s => s.segment == "C"), MixedLanguageG2P.Language.English));

            // ASCII comma + space list in CJK context
            var asciiCommaList = router.SplitByLanguage("我买了B, A, C三个");
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(asciiCommaList, asciiCommaList.FindIndex(s => s.segment.Trim() == "A"), MixedLanguageG2P.Language.English));

            // Japanese context single-letter list
            var jaList = router.SplitByLanguage("東京のB、A、Cです");
            Assert.True(MixedLanguageG2P.IsSingleLetterInCjkContext(jaList, jaList.FindIndex(s => s.segment == "A"), MixedLanguageG2P.Language.English));

            // Pure English list absorbs commas into one English segment and is NOT treated as CJK context
            var enListSegs = router.SplitByLanguage("A, B, C are letters");
            Assert.Single(enListSegs);
            Assert.Equal(("A, B, C are letters", MixedLanguageG2P.Language.English), enListSegs[0]);
            Assert.False(MixedLanguageG2P.IsSingleLetterInCjkContext(enListSegs, 0, null));

            // English article "a live show" is multi-letter and not CJK
            var enArticle = router.SplitByLanguage("a live show");
            Assert.False(MixedLanguageG2P.IsSingleLetterInCjkContext(enArticle, 0, null));
        }

        [SkippableFact]
        public void Process_SingleLettersInCjkPunctuationList_UseProcessSingleLetter()
        {
            EnsureResources();

            var res = Mixed.Process("我买了B、A、C三个");
            var upperPhones = res.Phones.Select(p => p.ToUpperInvariant()).ToList();

            // 'A' must be pronounced as letter name EY1 (via ProcessSingleLetter), NOT English article AH0
            Assert.Contains("EY1", upperPhones);
            Assert.DoesNotContain("AH0", upperPhones);
            Assert.Contains("B", upperPhones);
            Assert.Contains("S", upperPhones);
        }

        [SkippableFact]
        public void Process_EnglishAbbreviationsAndDottedTimes_ExpandCleanly()
        {
            EnsureResources();

            var cases = new (string Input, string ExpectedExpandedWord)[]
            {
                ("Mr. Smith", "Mister"),
                ("Mrs. Brown", "Missus"),
                ("Dr. Jones", "Doctor"),
                ("Prof. Lee", "Professor"),
                ("Main St.", "Street"),
                ("Acme Co.", "Company"),
                ("Acme Ltd.", "Limited"),
                ("e.g. apples", "for example"),
                ("i.e. fruit", "that is"),
                ("at 9:30 a.m.", "AM"),
                ("at 10:30 p.m.", "PM"),
            };

            foreach (var (input, expectedWord) in cases)
            {
                var res = Mixed.Process(input);
                Assert.Single(res.Segments!);
                Assert.Equal(PhoneLanguage.English, res.Segments![0].Language);
                Assert.Contains(expectedWord, res.NormalizedText, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("UNK", res.Phones);
            }

            // Dotted time suffix phonemes for a.m. (EY1 EH1 M) and p.m. (P IY1 EH1 M)
            var amRes = Mixed.Process("Meet at 9:30 a.m.");
            Assert.Contains("EY1", amRes.Phones);
            Assert.Contains("EH1", amRes.Phones);
            Assert.Contains("M", amRes.Phones);

            var pmRes = Mixed.Process("Dr. Smith arrived at 10:30 p.m.");
            Assert.Contains("P", pmRes.Phones);
            Assert.Contains("IY1", pmRes.Phones);
            Assert.Contains("EH1", pmRes.Phones);
            Assert.Contains("M", pmRes.Phones);
            Assert.DoesNotContain("SP", pmRes.Phones);
        }

        [SkippableFact]
        public void Process_CrossCommaHomographAndShortClauses_NoMidSentenceSp()
        {
            EnsureResources();

            // "Yesterday, I read the book." -> cross-comma past marker tags "read" as VBD (R EH1 D)
            var readRes = Mixed.Process("Yesterday, I read the book.");
            Assert.Single(readRes.Segments!);
            Assert.Contains("EH1", readRes.Phones);
            Assert.DoesNotContain("IY1", readRes.Phones);
            Assert.DoesNotContain("SP", readRes.Phones);

            // "Hi, I am ok." -> short comma-separated words emit zero mid-sentence SP tokens
            var shortRes = Mixed.Process("Hi, I am ok.");
            Assert.Single(shortRes.Segments!);
            Assert.DoesNotContain("SP", shortRes.Phones);
            Assert.Contains(",", shortRes.Phones);
            Assert.Equal(".", shortRes.Phones[^1]);
            Assert.NotEqual(".", shortRes.Phones[^2]);
        }

        [Theory]
        [InlineData("...", "…")]
        [InlineData("……", "…")]
        [InlineData("..", ".")]
        [InlineData("——", ",")]
        [InlineData("--", ",")]
        [InlineData("––", ",")]
        [InlineData("?!", "?")]
        [InlineData("!?", "?")]
        [InlineData("？！", "?")]
        [InlineData("!!", "!")]
        [InlineData("??", "?")]
        [InlineData("（？！）", "?")]
        [InlineData("（）", "")]
        [InlineData("《》", "")]
        [InlineData("\"\"", "")]
        public void MapPunctuationSegment_MultiCharacterClusters_MapByPriority(string input, string expected)
        {
            Assert.Equal(expected, MixedLanguageG2P.MapPunctuationSegment(input));
        }

        [SkippableFact]
        public void Process_MultiCharacterPunctuation_PreservesProsodyAndAlignment()
        {
            EnsureResources();

            foreach (string input in new[] { "Wait?! 你好", "你好?! OK", "你好... Hello", "你好——Hello" })
            {
                var res = Mixed.Process(input);
                AssertNoAdjacentSpAndAligned(res);
                Assert.DoesNotContain("UNK", res.Phones);
            }

            Assert.Contains("?", Mixed.Process("Wait?! 你好").Phones);
            Assert.Contains("…", Mixed.Process("你好... Hello").Phones);
            Assert.Contains(",", Mixed.Process("你好——Hello").Phones);
        }

        [Fact]
        public void SplitByLanguage_BoundaryAndPunctuationOnlyTokensRemainStandalone()
        {
            var router = new MixedLanguageG2P(null!, null!, null, new[] { "zh", "en", "ja" });

            // Punctuation-only text remains standalone
            var puncOnly = router.SplitByLanguage("？！");
            Assert.Single(puncOnly);
            Assert.Equal(("？！", MixedLanguageG2P.Language.Punctuation), puncOnly[0]);

            // Leading symbol before a non-dominant language stays standalone (Chinese dominant: 4*3=12 > Japanese 3*3=9)
            var leadingBeforeOther = router.SplitByLanguage("《さくら》非常好听");
            Assert.Equal(("《", MixedLanguageG2P.Language.Symbol), leadingBeforeOther[0]);
            Assert.Equal(("さくら", MixedLanguageG2P.Language.Japanese), leadingBeforeOther[1]);
            Assert.Equal(("》", MixedLanguageG2P.Language.Symbol), leadingBeforeOther[2]);
            Assert.Equal(("非常好听", MixedLanguageG2P.Language.Chinese), leadingBeforeOther[3]);

            // Punctuation between Chinese and English stays standalone
            var mixedZhEn = router.SplitByLanguage("你好，Hello");
            Assert.Equal(3, mixedZhEn.Count);
            Assert.Equal(("你好", MixedLanguageG2P.Language.Chinese), mixedZhEn[0]);
            Assert.Equal(("，", MixedLanguageG2P.Language.Punctuation), mixedZhEn[1]);
            Assert.Equal(("Hello", MixedLanguageG2P.Language.English), mixedZhEn[2]);
        }

        [SkippableFact]
        public void Process_JapaneseWithEnumerationCommaAndBrackets_RoutesSingleJapaneseSegment()
        {
            EnsureJapaneseResources();

            var res = Mixed.Process("東京（とうきょう）、大阪へ行きます。");
            var segments = res.Segments ?? new System.Collections.Generic.List<LanguageSegment>();
            Assert.Single(segments);
            Assert.Equal(PhoneLanguage.Japanese, segments[0].Language);
            Assert.DoesNotContain(PhoneLanguage.Chinese, res.LanguageTags!);
            Assert.DoesNotContain("UNK", res.Phones);
            Assert.Contains(",", res.Phones);
            Assert.Equal(".", res.Phones[^1]);
            Assert.NotEqual(".", res.Phones[^2]);
        }

        private static void AssertNoAdjacentSpAndAligned(G2PResult res)
        {
            Assert.Equal(res.Phones.Count, res.PhoneIds.Length);
            Assert.Equal(res.Phones.Count, res.LanguageTags!.Length);
            Assert.Equal(res.Phones.Count, res.Word2Ph.Sum());

            long spId = Symbols.GetId("SP");
            for (int i = 1; i < res.PhoneIds.Length; i++)
            {
                Assert.False(res.PhoneIds[i - 1] == spId && res.PhoneIds[i] == spId,
                    $"Adjacent SP phones at {i - 1},{i} for: {res.NormalizedText}");
            }

            var segments = res.Segments ?? new System.Collections.Generic.List<LanguageSegment>();
            Assert.NotEmpty(segments);
            foreach (var seg in segments)
            {
                Assert.True(seg.StartPhoneIndex >= 0 && seg.StartPhoneIndex + seg.PhoneCount <= res.Phones.Count,
                    $"Segment '{seg.Text}' range [{seg.StartPhoneIndex}..{seg.StartPhoneIndex + seg.PhoneCount}) out of bounds ({res.Phones.Count})");
                Assert.Equal(seg.PhoneCount, seg.Word2Ph.Sum());
                if (seg.PhoneSpans == null) continue;
                foreach (var span in seg.PhoneSpans)
                {
                    Assert.True(span.PhoneStart >= 0 && span.PhoneCount >= 0 && span.PhoneStart + span.PhoneCount <= seg.PhoneCount,
                        $"PhoneSpan [{span.PhoneStart}..{span.PhoneStart + span.PhoneCount}) out of segment '{seg.Text}' bounds ({seg.PhoneCount})");
                }
                Assert.Equal(seg.PhoneCount, seg.PhoneSpans.Sum(s => s.PhoneCount));
            }
        }

        [SkippableFact]
        public void Process_MixedZhEnSpacesAndAdjacentAcronyms_NoAdjacentSpAndAlignedSegments()
        {
            EnsureResources();

            foreach (string input in new[]
            {
                "使用 Vulkan 后端和 ORT CPU 对比",
                "使用Vulkan后端和ORT的CPU版对比"
            })
            {
                var res = Mixed.Process(input);
                AssertNoAdjacentSpAndAligned(res);
                Assert.Contains("SP", res.Phones);
            }
        }

        [SkippableFact]
        public void Process_ZhSpaceJaBoundary_NoAdjacentSpAndAlignedSegments()
        {
            EnsureJapaneseResources();

            foreach (string input in new[]
            {
                "使用 はっぴょう",
                "我们今天学习 はっぴょう"
            })
            {
                var res = Mixed.Process(input);
                AssertNoAdjacentSpAndAligned(res);
            }

            // Chinese segment with trailing space followed by a Japanese segment must not emit SP SP.
            var zhJa = Mixed.Process("我们今天学习 はっぴょう");
            Assert.Contains(zhJa.Segments!, s => s.Language == PhoneLanguage.Chinese);
            Assert.Contains(zhJa.Segments!, s => s.Language == PhoneLanguage.Japanese);
        }

        [SkippableFact]
        public void Process_ZhEnBoundarySpaces_PhonesMatchUnspacedLayout()
        {
            EnsureResources();

            var spaced = Mixed.Process("使用 Vulkan 后端");
            var unspaced = Mixed.Process("使用Vulkan后端");

            AssertNoAdjacentSpAndAligned(spaced);
            Assert.Equal(unspaced.Phones, spaced.Phones);
            Assert.Equal(unspaced.PhoneIds, spaced.PhoneIds);
            Assert.DoesNotContain(spaced.Segments!, s => s.Text.StartsWith(" ") || s.Text.EndsWith(" "));
        }

        [Fact]
        public void TaggedTextParser_WhitelistsLanguageTagsAndParsesNativePhonemeBlocks()
        {
            var zhTag = TaggedTextParser.Parse("{zh 5.3}");
            Assert.Single(zhTag);
            Assert.Equal(("5.3", "zh", TextSegmentType.Normal), (zhTag[0].Text, zhTag[0].Language, zhTag[0].Type));

            var enTag = TaggedTextParser.Parse("{en 123}");
            Assert.Single(enTag);
            Assert.Equal(("123", "en", TextSegmentType.Normal), (enTag[0].Text, enTag[0].Language, enTag[0].Type));

            var jaTag = TaggedTextParser.Parse("{ja さくら}");
            Assert.Single(jaTag);
            Assert.Equal(("さくら", "ja", TextSegmentType.Normal), (jaTag[0].Text, jaTag[0].Language, jaTag[0].Type));

            foreach (string nativeBlock in new[] { "{zh ong4}", "{ch ong2}", "{sh i4}", "{hh ah0 l ow1}", "{n i3 h ao3}" })
            {
                var parsed = TaggedTextParser.Parse(nativeBlock);
                Assert.Single(parsed);
                Assert.Equal((nativeBlock, (string?)null, TextSegmentType.Native), (parsed[0].Text, parsed[0].Language, parsed[0].Type));
            }
        }

        [SkippableFact]
        public void Process_SpaceSeparatedAndDigitlessNativeTags_PreservePhonemesAndZeroBertAlignment()
        {
            EnsureResources();
            long unkId = Symbols.GetId("UNK");

            // Digitless native phoneme after English text must emit SH directly with ZeroBert spans
            var helloSh = Mixed.Process("Hello {SH}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            AssertNoAdjacentSpAndAligned(helloSh);
            var shSeg = Assert.Single(helloSh.Segments!, s => s.Text == "{SH}");
            Assert.Equal(1, shSeg.PhoneCount);
            Assert.Equal("SH", helloSh.Phones[shSeg.StartPhoneIndex]);
            Assert.NotNull(shSeg.PhoneSpans);
            Assert.All(shSeg.PhoneSpans!, span => Assert.True(span.ZeroBert));
            Assert.DoesNotContain(unkId, helloSh.PhoneIds);
            Assert.DoesNotContain("SP", helloSh.Phones);

            // Space-separated native phoneme blocks with 2-letter initials and lowercase ARPAbet
            var zhOng = Mixed.Process("{zh ong4}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            AssertNoAdjacentSpAndAligned(zhOng);
            Assert.Equal(new[] { "zh", "ong4", "." }, zhOng.Phones);
            Assert.DoesNotContain(unkId, zhOng.PhoneIds);

            var chOng = Mixed.Process("{ch ong2}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            AssertNoAdjacentSpAndAligned(chOng);
            Assert.Equal(new[] { "ch", "ong2", "." }, chOng.Phones);
            Assert.DoesNotContain(unkId, chOng.PhoneIds);

            var shI4 = Mixed.Process("{sh i4}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            AssertNoAdjacentSpAndAligned(shI4);
            Assert.Equal(new[] { "sh", "i4", "." }, shI4.Phones);
            Assert.DoesNotContain(unkId, shI4.PhoneIds);

            var lowerArpa = Mixed.Process("{hh ah0 l ow1}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            AssertNoAdjacentSpAndAligned(lowerArpa);
            Assert.Equal(new[] { "HH", "AH0", "l", "OW1", "." }, lowerArpa.Phones);
            Assert.DoesNotContain(unkId, lowerArpa.PhoneIds);

            var pinyinSpaced = Mixed.Process("{n i3 h ao3}", explicitLanguage: null, priorityMode: null, padShortInput: false);
            AssertNoAdjacentSpAndAligned(pinyinSpaced);
            Assert.Contains("n", pinyinSpaced.Phones);
            Assert.Contains("i3", pinyinSpaced.Phones);
            Assert.Contains("h", pinyinSpaced.Phones);
            Assert.Contains("ao3", pinyinSpaced.Phones);
            Assert.DoesNotContain(unkId, pinyinSpaced.PhoneIds);
        }
    }
}

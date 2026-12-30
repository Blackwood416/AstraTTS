using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.Chinese;
using Xunit;

namespace AstraTTS.Tests
{
    public class ChineseG2PTests
    {
        private readonly ChineseG2P? _g2p;
        private ChineseG2P G2P => _g2p ?? throw new InvalidOperationException("Chinese G2P resources unavailable");

        public ChineseG2PTests()
        {
            string sharedDir = G2PTestResources.ResolveSharedDir();
            string dictDir = Path.Combine(sharedDir, "g2p", "dicts", "chinese");
            string vocab = Path.Combine(dictDir, "opencpop-strict.txt");
            string dict = Path.Combine(dictDir, "mandarin_pinyin.dict");
            string poly = Path.Combine(dictDir, "polyphonic.json");
            string jieba = Path.Combine(dictDir, "jieba");
            if (!File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) || !Directory.Exists(jieba))
                return;
            _g2p = new ChineseG2P(vocab, dict, "", poly, jieba);
        }

        private void EnsureResources()
        {
            G2PTestResources.RequireOrSkip(_g2p == null, "Chinese G2P resources unavailable (resources/shared/g2p)");
        }

        [SkippableFact]
        public void TestBasicG2P()
        {
            EnsureResources();
            var res = G2P.Process("你好");
            Assert.NotEmpty(res.Phones);
            // "你好" 触发三声变调: ni3 -> ni2
            Assert.Contains("n", res.Phones);
            Assert.Contains("i2", res.Phones);
            Assert.Contains("h", res.Phones);
            Assert.Contains("ao3", res.Phones);
        }

        [SkippableFact]
        public void TestToneSandhiIntegrate()
        {
            EnsureResources();
            // "一二三" 是数字序列，"一" 保持一声 (yi1)
            var digits = G2P.Process("一二三");
            Assert.Equal("i1", digits.Phones[1]); // Opencpop 'yi' -> 'i'

            // "一万" 中的 "万" 为四声且非序列数字，"一" 变二声 (yi2)
            var tenThousand = G2P.Process("一万");
            Assert.Equal("i2", tenThousand.Phones[1]);
        }

        [Fact]
        public void TestProcess_SelfContained_ToneSandhiGuardsAndPreMergeOrder()
        {
            using var fixture = new MinimalChineseG2PFixture();
            var g2p = fixture.CreateG2P(
                customEntries: new[] { "银行\tyin2 hang2", "不去\tbu4 qu4" },
                polyphonicJson: "{\"重要\":[\"zhong4\",\"yao4\"]}");

            // Multi-character words ending in particle characters preserve lexical tones
            Assert.Equal(new[] { "t", "u3", "d", "i4" }, g2p.Process("土地").Phones);
            Assert.Equal(new[] { "h", "uo4", "d", "e2" }, g2p.Process("获得").Phones);
            Assert.Equal(new[] { "j", "in1", "e2" }, g2p.Process("金额").Phones);
            Assert.Equal(new[] { "w", "ang3", "b", "a1" }, g2p.Process("网吧").Phones);
            Assert.Equal(new[] { "h", "a1", "h", "a1" }, g2p.Process("哈哈").Phones);
            Assert.Equal(new[] { "l", "uo4", "d", "i4" }, g2p.Process("落地").Phones);

            // Serial digits keep yi1, while 一百 / 一万 undergo YiSandhi
            Assert.Equal(new[] { "y", "i1", "s", "an1", "b", "a1" }, g2p.Process("一三八").Phones);
            Assert.Equal(new[] { "y", "i1", "er4", "s", "an1" }, g2p.Process("一二三").Phones);
            Assert.Equal(new[] { "y", "i4", "b", "ai3" }, g2p.Process("一百").Phones);
            Assert.Equal(new[] { "y", "i2", "w", "an4" }, g2p.Process("一万").Phones);

            // Chinese numeral + 个 neutralizes 个
            Assert.Equal(new[] { "s", "an1", "g", "e5" }, g2p.Process("三个").Phones);

            // Punctuation boundary prevents merging 不 with comma
            var puncRes = g2p.Process("不，去");
            Assert.Equal(new[] { "b", "u4", ",", "q", "v4" }, puncRes.Phones);
            Assert.DoesNotContain("SP", puncRes.Phones);

            // Custom dictionary override bypasses tone sandhi (不去 stays bu4 qu4 instead of bu2 qu4)
            Assert.Equal(new[] { "b", "u4", "q", "v4" }, g2p.Process("不去").Phones);

            // Raw custom segment is not merged with adjacent 不 (不银行 keeps custom 银行 pronunciation)
            Assert.Equal(new[] { "b", "u4", "y", "in2", "h", "ang2" }, g2p.Process("不银行").Phones);

            // Polyphone correction runs before pre-merge (不 + 重要 -> bu2 zhong4 yao4, not chong2)
            Assert.Equal(new[] { "b", "u2", "zh", "ong4", "y", "ao4" }, g2p.Process("不重要").Phones);

            // Cross-word consecutive third tones undergo ThreeSandhi
            Assert.Equal(new[] { "w", "o2", "h", "en2", "h", "ao3" }, g2p.Process("我很好").Phones);

            // Partially unknown multi-character word ("你好": "你" is OOV in fixture, "好" is known)
            // preserves known syllables instead of silencing the whole word.
            var partialOov = g2p.Process("你好");
            Assert.Equal(new[] { "SP", "h", "ao3" }, partialOov.Phones);
            Assert.Equal(new[] { 1, 2 }, partialOov.Word2Ph);
            Assert.NotNull(partialOov.PhoneSpans);
            Assert.Equal(2, partialOov.PhoneSpans!.Length);
            Assert.True(partialOov.PhoneSpans[0].ZeroBert);
            Assert.False(partialOov.PhoneSpans[1].ZeroBert);

            // Fully unknown multi-character word ("今天": neither char is in fixture) still emits SP per char.
            var fullOov = g2p.Process("今天");
            Assert.Equal(new[] { "SP", "SP" }, fullOov.Phones);
            Assert.Equal(new[] { 1, 1 }, fullOov.Word2Ph);
            Assert.NotNull(fullOov.PhoneSpans);
            Assert.All(fullOov.PhoneSpans!, span => Assert.True(span.ZeroBert));
        }

        [Fact]
        public void TestProcess_SelfContained_CompoundNumeralsAndOrdinalDates_PreserveYi1()
        {
            using var fixture = new MinimalChineseG2PFixture(
                extraVocab: new[]
                {
                    "shi\tsh ir",
                    "dian\td ian",
                    "sui\ts ui",
                    "lou\tl ou",
                    "yue\ty ve",
                    "ri\tr ir",
                    "hao\th ao",
                    "ci\tc i0",
                    "ling\tl ing",
                    "nian\tn ian",
                    "qi\tq i",
                    "ding\td ing",
                    "tian\tt ian",
                },
                extraDict: new[]
                {
                    "十\tshi2",
                    "点\tdian3",
                    "岁\tsui4",
                    "楼\tlou2",
                    "月\tyue4",
                    "日\tri4",
                    "号\thao4",
                    "次\tci4",
                    "零\tling2",
                    "年\tnian2",
                    "起\tqi3",
                    "定\tding4",
                    "天\ttian1",
                });

            var g2p = fixture.CreateG2P();

            // End-to-end normalization + Jieba segmentation + PreMergeForModify + YiSandhi
            Assert.Equal(new[] { "sh", "ir2", "y", "i1", "d", "ian3" }, g2p.Process("11点").Phones);
            Assert.Equal(new[] { "er4", "sh", "ir2", "y", "i1", "s", "ui4" }, g2p.Process("21岁").Phones);
            Assert.Equal(new[] { "sh", "ir2", "y", "i1", "l", "ou2" }, g2p.Process("11楼").Phones);
            Assert.Equal(new[] { "sh", "ir2", "y", "i1", "g", "e5" }, g2p.Process("十一个").Phones);
            Assert.Equal(new[] { "y", "i1", "y", "ve4", "y", "i1", "r", "ir4" }, g2p.Process("1月1日").Phones);
            Assert.Equal(new[] { "y", "i1", "h", "ao4" }, g2p.Process("一号").Phones);
            Assert.Equal(new[] { "er4", "sh", "ir2", "y", "i1", "c", "i04" }, g2p.Process("二十一次").Phones);
            Assert.Equal(new[] { "y", "i4", "b", "ai3", "l", "ing2", "y", "i1", "s", "ui4" }, g2p.Process("一百零一岁").Phones);
            Assert.Equal(new[] { "er4", "l", "ing2", "er4", "y", "i1", "n", "ian2" }, g2p.Process("二零二一年").Phones);

            // Non-exempt words still undergo standard YiSandhi
            Assert.Equal(new[] { "y", "i4", "n", "ian2" }, g2p.Process("一年").Phones);
            Assert.Equal(new[] { "y", "i4", "t", "ian1" }, g2p.Process("一天").Phones);
            Assert.Equal(new[] { "y", "i2", "g", "e5" }, g2p.Process("一个").Phones);
            Assert.Equal(new[] { "y", "i4", "q", "i3" }, g2p.Process("一起").Phones);
            Assert.Equal(new[] { "y", "i2", "d", "ing4" }, g2p.Process("一定").Phones);
        }

        [Fact]
        public void TestProcess_SelfContained_MultiCharacterPunctuationMapping()
        {
            using var fixture = new MinimalChineseG2PFixture();
            var g2p = fixture.CreateG2P();

            foreach (var (input, expected) in new[] { ("你好...", "…"), ("你好……", "…") })
            {
                var res = g2p.Process(input);
                Assert.Equal(expected, res.Phones[^1]);
                Assert.Equal(res.Phones.Count, res.Word2Ph.Sum());
                Assert.NotNull(res.PhoneSpans);
                Assert.False(res.PhoneSpans![^1].ZeroBert);
            }

            var question = g2p.Process("你好?!");
            Assert.DoesNotContain("UNK", question.Phones);
            Assert.Contains("?", question.Phones);
            Assert.Equal(question.Phones.Count, question.Word2Ph.Sum());
            Assert.NotNull(question.PhoneSpans);
            Assert.False(question.PhoneSpans![^1].ZeroBert);
        }

        [Fact]
        public void TestCustomDict_MultiCharPlaceNames_RegistersWithJiebaAndOverridesSplitReadings()
        {
            using var fixture = new MinimalChineseG2PFixture(
                extraVocab: new[]
                {
                    "dan\td an",
                    "shan\tsh an",
                    "xian\tx ian",
                    "hui\th ui",
                    "kuai\tk uai",
                    "ji\tj i",
                    "zai\tz ai",
                },
                extraDict: new[]
                {
                    "单\tdan1",
                    "县\txian4",
                    "会\thui4",
                    "稽\tji1",
                    "山\tshan1",
                    "在\tzai4",
                });

            // Without custom overrides, 单县 / 会稽山 read with default character pronunciations
            var baselineG2p = fixture.CreateG2P();
            Assert.Equal(new[] { "d", "an1", "x", "ian4" }, baselineG2p.Process("单县").Phones);
            Assert.Equal(new[] { "h", "ui4", "j", "i1", "sh", "an1" }, baselineG2p.Process("会稽山").Phones);

            // With shared custom_dict.txt containing Chinese place names plus English and Japanese entries
            var customG2p = fixture.CreateG2P(customEntries: new[]
            {
                "单县\tshan4 xian4",
                "会稽山\tkuai4 ji1 shan1",
                "AI\tEY1 AY1",
                "アストラ\ta s u",
                "青\ta o",
            });

            Assert.Equal(new[] { "sh", "an4", "x", "ian4" }, customG2p.Process("单县").Phones);
            Assert.Equal(new[] { "w", "o3", "z", "ai4", "sh", "an4", "x", "ian4" }, customG2p.Process("我在单县").Phones);
            Assert.Equal(new[] { "k", "uai4", "j", "i1", "sh", "an1" }, customG2p.Process("会稽山").Phones);
            Assert.Equal(new[] { "w", "o3", "q", "v4", "k", "uai4", "j", "i1", "sh", "an1" }, customG2p.Process("我去会稽山").Phones);
        }

        [Fact]
        public void TestCustomDict_SupportsExplicitLanguagePrefixAndSectionMarkers()
        {
            using var fixture = new MinimalChineseG2PFixture(
                extraVocab: new[] { "shan\tsh an", "xian\tx ian", "dan\td an" },
                extraDict: new[] { "单\tdan1", "县\txian4" });

            var g2p = fixture.CreateG2P(customEntries: new[]
            {
                "zh\t单县\tshan4 xian4",
                "ja\t银行\tyin2 hang2",
                "# [en]",
                "不去\tbu4 qu4",
                "# [zh]",
                "土地\ttu1 di1",
            });

            // Explicit zh 3-column row and # [zh] section apply
            Assert.Equal(new[] { "sh", "an4", "x", "ian4" }, g2p.Process("单县").Phones);
            Assert.Equal(new[] { "t", "u1", "d", "i1" }, g2p.Process("土地").Phones);

            // Entry under # [en] is ignored, so 不去 undergoes normal BuSandhi (bu2 qu4)
            Assert.Equal(new[] { "b", "u2", "q", "v4" }, g2p.Process("不去").Phones);
        }

        [Fact]
        public void TestExtraSpacesInDictionaries_AndSinglePhonemeNativeMode_DoNotThrow()
        {
            using var fixture = new MinimalChineseG2PFixture(
                extraVocab: new[]
                {
                    "ni\tn  i ",
                    "shan\tsh  an  ",
                    "xian\t x  ian ",
                },
                extraDict: new[]
                {
                    "你\t ni3  ",
                    "单县\t shan4   xian4  ",
                });

            var g2p = fixture.CreateG2P(customEntries: new[]
            {
                "单县\t shan4   xian4  ",
                "银行\tyin2  hang2 ",
            });

            // Extra/trailing spaces in vocab, dict, and custom dict must not cause IndexOutOfRangeException
            Assert.Equal(new[] { "sh", "an4", "x", "ian4" }, g2p.Process("单县").Phones);
            Assert.Equal(new[] { "y", "in2", "h", "ang2" }, g2p.Process("银行").Phones);
            Assert.Equal(new[] { "n", "i3" }, g2p.Process("你").Phones);

            // Single-phoneme native mode syllables {e2} and {er2} must not throw IndexOutOfRangeException
            long unkId = Symbols.GetId("UNK");

            var e2 = g2p.Process("{e2}");
            Assert.Equal(new[] { "e2" }, e2.Phones);
            Assert.Equal(new[] { 1 }, e2.Word2Ph);
            Assert.All(e2.PhoneIds, id => Assert.NotEqual(unkId, id));

            var er2 = g2p.Process("{er2}");
            Assert.Equal(new[] { "er2" }, er2.Phones);
            Assert.Equal(new[] { 1 }, er2.Word2Ph);
            Assert.All(er2.PhoneIds, id => Assert.NotEqual(unkId, id));

            var combined = g2p.Process("{e2}{er2}{ni3}");
            Assert.Equal(new[] { "e2", "er2", "n", "i3" }, combined.Phones);
            Assert.Equal(new[] { 1, 1, 2 }, combined.Word2Ph);
            Assert.All(combined.PhoneIds, id => Assert.NotEqual(unkId, id));
        }

        private sealed class MinimalChineseG2PFixture : IDisposable
        {
            private readonly string _tempDir;
            private readonly string _vocabPath;
            private readonly string _dictPath;

            public MinimalChineseG2PFixture(IEnumerable<string>? extraVocab = null, IEnumerable<string>? extraDict = null)
            {
                _tempDir = Path.Combine(Path.GetTempPath(), "astratts_g2p_test_" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(_tempDir);

                _vocabPath = Path.Combine(_tempDir, "opencpop-strict.txt");
                var vocabLines = new List<string>
                {
                    "tu\tt u",
                    "di\td i",
                    "huo\th uo",
                    "de\td e",
                    "jin\tj in",
                    "e\te",
                    "wang\tw ang",
                    "ba\tb a",
                    "ha\th a",
                    "luo\tl uo",
                    "yi\ty i",
                    "san\ts an",
                    "er\ter",
                    "bai\tb ai",
                    "wan\tw an",
                    "ge\tg e",
                    "bu\tb u",
                    "qu\tq v",
                    "zhong\tzh ong",
                    "chong\tch ong",
                    "yao\ty ao",
                    "wo\tw o",
                    "hen\th en",
                    "hao\th ao",
                    "yin\ty in",
                    "hang\th ang",
                };
                if (extraVocab != null) vocabLines.AddRange(extraVocab);
                File.WriteAllLines(_vocabPath, vocabLines);

                _dictPath = Path.Combine(_tempDir, "mandarin_pinyin.dict");
                var dictLines = new List<string>
                {
                    "土\ttu3",
                    "地\tdi4",
                    "土地\ttu3 di4",
                    "获\thuo4",
                    "得\tde2",
                    "获得\thuo4 de2",
                    "金\tjin1",
                    "额\te2",
                    "金额\tjin1 e2",
                    "网\twang3",
                    "吧\tba1",
                    "网吧\twang3 ba1",
                    "哈\tha1",
                    "哈哈\tha1 ha1",
                    "落\tluo4",
                    "落地\tluo4 di4",
                    "一\tyi1",
                    "二\ter4",
                    "三\tsan1",
                    "八\tba1",
                    "百\tbai3",
                    "万\twan4",
                    "个\tge4",
                    "三个\tsan1 ge4",
                    "不\tbu4",
                    "去\tqu4",
                    "重\tchong2",
                    "要\tyao4",
                    "重要\tchong2 yao4",
                    "我\two3",
                    "很\then3",
                    "好\thao3",
                    "银\tyin2",
                    "行\thang2",
                };
                if (extraDict != null) dictLines.AddRange(extraDict);
                File.WriteAllLines(_dictPath, dictLines);
            }

            public ChineseG2P CreateG2P(IEnumerable<string>? customEntries = null, string polyphonicJson = "{}")
            {
                string customPath = Path.Combine(_tempDir, "custom_" + Guid.NewGuid().ToString("N") + ".txt");
                File.WriteAllLines(customPath, customEntries ?? Array.Empty<string>());

                string polyPath = Path.Combine(_tempDir, "poly_" + Guid.NewGuid().ToString("N") + ".json");
                File.WriteAllText(polyPath, polyphonicJson);

                return new ChineseG2P(_vocabPath, _dictPath, customPath, polyPath, TestJiebaResources.ResolveJiebaDir());
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(_tempDir))
                        Directory.Delete(_tempDir, recursive: true);
                }
                catch
                {
                    // Best-effort cleanup
                }
            }
        }

        [SkippableFact]
        public void TestPolyphonicCorrect()
        {
            EnsureResources();
            // "湖泊" -> "hu2 po1" (In dictionary)
            var res = G2P.Process("湖泊");
            Assert.Equal("hu2", GetPinyin(res, 0));
            Assert.Equal("po1", GetPinyin(res, 1));
        }

        [SkippableFact]
        public void TestErhuaIntegrate()
        {
            EnsureResources();
            // "小院儿" -> "xiao3 yuan4 er5" -> merged: "xiao3 yanr4" or something
            // In ErhuaProcessor: "er2"/"er5" merged with previous final.
            var res = G2P.Process("小院儿");
            // yuan4 + er5 -> yanr4 (usually)
            Assert.Contains(res.Phones, p => p.Contains("er"));
        }

        [SkippableFact]
        public void TestNativeMode()
        {
            EnsureResources();
            // Input: {ni3}{hao3}
            var res = G2P.Process("{ni3}{hao3}");
            Assert.Equal(4, res.Phones.Count);
            Assert.Equal("n", res.Phones[0]);
            Assert.Equal("i3", res.Phones[1]);
            Assert.Equal("h", res.Phones[2]);
            Assert.Equal("ao3", res.Phones[3]);
        }

        private string GetPinyin(G2PResult res, int charIdx)
        {
            // Simple helper to reconstruct pinyin from phones based on Word2Ph
            int start = 0;
            for (int i = 0; i < charIdx; i++) start += res.Word2Ph[i];
            int count = res.Word2Ph[charIdx];
            var slice = res.Phones.GetRange(start, count);
            return string.Join("", slice);
        }
    }
}

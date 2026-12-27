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
        private static readonly string BaseDir = AppDomain.CurrentDomain.BaseDirectory;
        private static readonly string ProjectDir = Path.GetFullPath(Path.Combine(BaseDir, "..", "..", "..", ".."));
        private static readonly string DictDir = Path.Combine(ProjectDir, "resources", "shared", "g2p", "dicts", "chinese");

        public ChineseG2PTests()
        {
            string vocab = Path.Combine(DictDir, "opencpop-strict.txt");
            string dict = Path.Combine(DictDir, "mandarin_pinyin.dict");
            string poly = Path.Combine(DictDir, "polyphonic.json");
            string jieba = Path.Combine(DictDir, "jieba");
            if (!File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) || !Directory.Exists(jieba))
                return;
            _g2p = new ChineseG2P(vocab, dict, "", poly, jieba);
        }

        [SkippableFact]
        public void TestBasicG2P()
        {
            Skip.If(_g2p == null, "Chinese G2P resources unavailable (resources/shared/g2p)");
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
            Skip.If(_g2p == null, "Chinese G2P resources unavailable (resources/shared/g2p)");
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
        }

        private sealed class MinimalChineseG2PFixture : IDisposable
        {
            private readonly string _tempDir;
            private readonly string _vocabPath;
            private readonly string _dictPath;

            public MinimalChineseG2PFixture()
            {
                _tempDir = Path.Combine(Path.GetTempPath(), "astratts_g2p_test_" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(_tempDir);

                _vocabPath = Path.Combine(_tempDir, "opencpop-strict.txt");
                File.WriteAllLines(_vocabPath, new[]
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
                });

                _dictPath = Path.Combine(_tempDir, "mandarin_pinyin.dict");
                File.WriteAllLines(_dictPath, new[]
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
                });
            }

            public ChineseG2P CreateG2P(IEnumerable<string>? customEntries = null, string polyphonicJson = "{}")
            {
                string customPath = Path.Combine(_tempDir, "custom_" + Guid.NewGuid().ToString("N") + ".txt");
                File.WriteAllLines(customPath, customEntries ?? Array.Empty<string>());

                string polyPath = Path.Combine(_tempDir, "poly_" + Guid.NewGuid().ToString("N") + ".json");
                File.WriteAllText(polyPath, polyphonicJson);

                return new ChineseG2P(_vocabPath, _dictPath, customPath, polyPath, ResolveJiebaDir());
            }

            private string ResolveJiebaDir()
            {
                string repoJieba = Path.Combine(DictDir, "jieba");
                if (Directory.Exists(repoJieba) && File.Exists(Path.Combine(repoJieba, "pos_prob_start.json")))
                    return repoJieba;

                string nugetRoot = Environment.GetEnvironmentVariable("NUGET_PACKAGES")
                    ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".nuget", "packages");
                string jiebaPkgRoot = Path.Combine(nugetRoot, "jieba.net");
                if (Directory.Exists(jiebaPkgRoot))
                {
                    foreach (var verDir in Directory.GetDirectories(jiebaPkgRoot).OrderByDescending(d => d))
                    {
                        string resDir = Path.Combine(verDir, "Resources");
                        if (File.Exists(Path.Combine(resDir, "pos_prob_start.json")))
                            return resDir;
                    }
                }

                string minimalJieba = Path.Combine(_tempDir, "jieba");
                Directory.CreateDirectory(minimalJieba);
                File.WriteAllLines(Path.Combine(minimalJieba, "dict.txt"), new[]
                {
                    "土地 100 n", "获得 100 v", "金额 100 n", "网吧 100 n", "哈哈 100 o", "落地 100 v",
                    "一三八 100 m", "一二三 100 m", "一百 100 m", "一万 100 m", "三个 100 m",
                    "不 100 d", "去 100 v", "不去 100 v", "重要 100 a", "我 100 r", "很 100 d", "好 100 a",
                    "银行 100 n",
                });
                File.WriteAllText(Path.Combine(minimalJieba, "prob_trans.json"), "{\"B\":{\"E\":0,\"M\":0},\"E\":{\"B\":0,\"S\":0},\"M\":{\"E\":0,\"M\":0},\"S\":{\"B\":0,\"S\":0}}");
                File.WriteAllText(Path.Combine(minimalJieba, "prob_emit.json"), "{\"B\":{},\"E\":{},\"M\":{},\"S\":{}}");
                File.WriteAllText(Path.Combine(minimalJieba, "pos_prob_start.json"), "{\"S-n\":0}");
                File.WriteAllText(Path.Combine(minimalJieba, "pos_prob_trans.json"), "{\"S-n\":{\"S-n\":0}}");
                File.WriteAllText(Path.Combine(minimalJieba, "pos_prob_emit.json"), "{\"S-n\":{}}");
                File.WriteAllText(Path.Combine(minimalJieba, "char_state_tab.json"), "{}");
                return minimalJieba;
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
            Skip.If(_g2p == null, "Chinese G2P resources unavailable (resources/shared/g2p)");
            // "湖泊" -> "hu2 po1" (In dictionary)
            var res = G2P.Process("湖泊");
            Assert.Equal("hu2", GetPinyin(res, 0));
            Assert.Equal("po1", GetPinyin(res, 1));
        }

        [SkippableFact]
        public void TestErhuaIntegrate()
        {
            Skip.If(_g2p == null, "Chinese G2P resources unavailable (resources/shared/g2p)");
            // "小院儿" -> "xiao3 yuan4 er5" -> merged: "xiao3 yanr4" or something
            // In ErhuaProcessor: "er2"/"er5" merged with previous final.
            var res = G2P.Process("小院儿");
            // yuan4 + er5 -> yanr4 (usually)
            Assert.Contains(res.Phones, p => p.Contains("er"));
        }

        [SkippableFact]
        public void TestNativeMode()
        {
            Skip.If(_g2p == null, "Chinese G2P resources unavailable (resources/shared/g2p)");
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

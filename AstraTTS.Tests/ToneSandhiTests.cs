using System;
using System.Collections.Generic;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.Chinese;
using Xunit;

namespace AstraTTS.Tests
{
    public class ToneSandhiTests
    {
        private readonly ToneSandhi _sandhi = new ToneSandhi();

        [Theory]
        [InlineData("不怕", "n", "bu4 pa4", "bu2 pa4")]
        [InlineData("看不懂", "v", "kan4 bu4 dong3", "kan4 bu5 dong3")]
        [InlineData("一段", "m", "yi1 duan4", "yi2 duan4")]
        [InlineData("一天", "m", "yi1 tian1", "yi4 tian1")]
        [InlineData("看一看", "v", "kan4 yi1 kan4", "kan4 yi5 kan4")]
        [InlineData("你好", "l", "ni3 hao3", "ni2 hao3")]
        [InlineData("妈妈", "n", "ma1 ma1", "ma1 ma5")]
        [InlineData("什么", "r", "shen2 me5", "shen2 me5")]
        [InlineData("孩子", "n", "hai2 zi3", "hai2 zi5")]
        // Multi-character words ending in particle characters must preserve lexical tones
        [InlineData("土地", "n", "tu3 di4", "tu3 di4")]
        [InlineData("获得", "v", "huo4 de2", "huo4 de2")]
        [InlineData("金额", "n", "jin1 e2", "jin1 e2")]
        [InlineData("网吧", "n", "wang3 ba1", "wang3 ba1")]
        // MustNotNeuralToneWords exclusions
        [InlineData("哈哈", "o", "ha1 ha1", "ha1 ha1")]
        [InlineData("哈哈", "n", "ha1 ha1", "ha1 ha1")]
        [InlineData("落地", "v", "luo4 di4", "luo4 di4")]
        [InlineData("留得", "v", "liu2 de2", "liu2 de2")]
        [InlineData("以下", "f", "yi3 xia4", "yi3 xia4")]
        // Single-character particles neutralize only with particle POS
        [InlineData("吧", "y", "ba1", "ba5")]
        [InlineData("呢", "y", "ne2", "ne5")]
        [InlineData("的", "uj", "de2", "de5")]
        [InlineData("地", "uv", "di4", "di5")]
        [InlineData("得", "ud", "de2", "de5")]
        [InlineData("地", "n", "di4", "di4")]
        [InlineData("得", "v", "de2", "de2")]
        [InlineData("额", "n", "e2", "e2")]
        // Chinese numeral + 个 neutralization
        [InlineData("三个", "m", "san1 ge4", "san1 ge5")]
        [InlineData("十个", "m", "shi2 ge4", "shi2 ge5")]
        [InlineData("一个", "m", "yi1 ge4", "yi2 ge5")]
        [InlineData("个人", "n", "ge4 ren2", "ge4 ren2")]
        // Serial digit sequences keep yi1, while place-value multipliers still undergo YiSandhi
        [InlineData("一三八", "m", "yi1 san1 ba1", "yi1 san1 ba1")]
        [InlineData("一二三", "m", "yi1 er4 san1", "yi1 er4 san1")]
        [InlineData("一百", "m", "yi1 bai3", "yi4 bai3")]
        [InlineData("一千", "m", "yi1 qian1", "yi4 qian1")]
        [InlineData("一万", "m", "yi1 wan4", "yi2 wan4")]
        [InlineData("一亿", "m", "yi1 yi4", "yi2 yi4")]
        // Serial-digit years and compound date numerals keep yi1, while 一年 undergoes YiSandhi
        [InlineData("二零二一年", "t", "er4 ling2 er4 yi1 nian2", "er4 ling2 er4 yi1 nian2")]
        [InlineData("十一月", "t", "shi2 yi1 yue4", "shi2 yi1 yue4")]
        [InlineData("二十一日", "t", "er4 shi2 yi1 ri4", "er4 shi2 yi1 ri4")]
        [InlineData("二十一号", "t", "er4 shi2 yi1 hao4", "er4 shi2 yi1 hao4")]
        [InlineData("一年", "m", "yi1 nian2", "yi4 nian2")]
        // 4-char idioms with middle (1, 2) third-tone pair and 4-char all-third-tone
        [InlineData("一举两得", "i", "yi1 ju3 liang3 de2", "yi4 ju2 liang3 de2")]
        [InlineData("不可理喻", "i", "bu4 ke3 li3 yu4", "bu4 ke2 li3 yu4")]
        [InlineData("无理取闹", "i", "wu2 li3 qu3 nao4", "wu2 li2 qu3 nao4")]
        [InlineData("永远美好", "a", "yong3 yuan3 mei3 hao3", "yong2 yuan3 mei2 hao3")]
        // 5+ character words undergo pairwise ThreeSandhi
        [InlineData("不可理喻的", "n", "bu4 ke3 li3 yu4 de5", "bu4 ke2 li3 yu4 de5")]
        [InlineData("非常好管理", "n", "fei1 chang2 hao3 guan3 li3", "fei1 chang2 hao2 guan2 li3")]
        // SP entries remain unchanged by ReplaceTone
        [InlineData("好好", "a", "hao3 SP", "hao3 SP")]
        public void TestModifyTones(string word, string pos, string inputFinals, string expectedFinals)
        {
            var inputList = new List<string>(inputFinals.Split(' '));
            var expectedList = new List<string>(expectedFinals.Split(' '));

            var result = _sandhi.ModifyTones(word, pos, inputList);

            Assert.Equal(expectedList, result);
        }

        [Fact]
        public void TestThreeToneSandhi_ThreeWord_21()
        {
            // 蒙古包 (2+1 structure) -> 2 2 3
            var input = new List<string> { "meng3", "gu3", "bao3" };
            var expected = new List<string> { "meng2", "gu2", "bao3" };
            var result = _sandhi.ModifyTones("蒙古包", "n", input);
            Assert.Equal(expected, result);
        }

        [Fact]
        public void TestPreMerge()
        {
            var segments = new List<(string word, string pos)>
            {
                ("不", "d"), ("怕", "v"),
                ("看", "v"), ("一", "m"), ("看", "v"),
                ("好", "a"), ("好", "a"),
                ("小", "a"), ("院", "n"), ("儿", "n")
            };

            var merged = _sandhi.PreMergeForModify(segments);

            // "不"+"怕" -> "不怕"
            // "看"+"一"+"看" -> "看一看"
            // "好"+"好" -> "好好"
            // "小"+"院"+"儿" -> "小院儿" (MergeEr: "院" + "儿" -> "院儿")

            Assert.Contains(merged, s => s.word == "不怕");
            Assert.Contains(merged, s => s.word == "看一看");
            Assert.Contains(merged, s => s.word == "好好");
            Assert.Contains(merged, s => s.word == "院儿");
        }

        [Fact]
        public void TestPreMerge_RespectsPunctuationBoundaries()
        {
            var segments = new List<(string word, string pos)>
            {
                ("不", "d"), (",", "x"), ("去", "v"),
                ("一", "m"), (",", "x"), ("个", "q"),
                (",", "x"), (",", "x"),
                ("儿", "n")
            };

            var merged = _sandhi.PreMergeForModify(segments);

            Assert.DoesNotContain(merged, s => s.word.Contains("不,"));
            Assert.DoesNotContain(merged, s => s.word.Contains("一,"));
            Assert.DoesNotContain(merged, s => s.word == ",,");
            Assert.DoesNotContain(merged, s => s.word == ",儿");
            Assert.Equal(9, merged.Count);
        }

        [Fact]
        public void TestPreMerge_MergesContinuousThreeTones_AndRespectsBoundaries()
        {
            var segments = new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("我", "r", new List<string> { "wo3" }),
                new ToneSandhiSegment("很", "d", new List<string> { "hen3" }),
                new ToneSandhiSegment("好", "a", new List<string> { "hao3" }),
                new ToneSandhiSegment(",", "x", new List<string>(), isPunctuation: true),
                new ToneSandhiSegment("你", "r", new List<string> { "ni3" }),
                new ToneSandhiSegment("好", "a", new List<string> { "hao3" }),
            };

            var merged = _sandhi.PreMergeForModify(segments);

            Assert.Equal(3, merged.Count);
            Assert.Equal("我很好", merged[0].Word);
            Assert.Equal(new[] { "wo2", "hen2", "hao3" }, _sandhi.ModifyTones(merged[0].Word, merged[0].Pos, merged[0].Pinyins));
            Assert.Equal(",", merged[1].Word);
            Assert.Equal("你好", merged[2].Word);
            Assert.Equal(new[] { "ni2", "hao3" }, _sandhi.ModifyTones(merged[2].Word, merged[2].Pos, merged[2].Pinyins));
        }

        [Fact]
        public void TestPreMerge_SplitsLongThreeToneChain_ForThreeSandhi()
        {
            // 5 consecutive single-char third tones -> split into 3 + 2 (both supported by ThreeSandhi)
            var segments = new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("我", "r", new List<string> { "wo3" }),
                new ToneSandhiSegment("也", "d", new List<string> { "ye3" }),
                new ToneSandhiSegment("很", "d", new List<string> { "hen3" }),
                new ToneSandhiSegment("想", "v", new List<string> { "xiang3" }),
                new ToneSandhiSegment("买", "v", new List<string> { "mai3" }),
            };

            var merged = _sandhi.PreMergeForModify(segments);

            Assert.Equal(2, merged.Count);
            Assert.Equal("我也很", merged[0].Word);
            Assert.Equal("想买", merged[1].Word);
            Assert.Equal(new[] { "wo2", "ye2", "hen3" }, _sandhi.ModifyTones(merged[0].Word, merged[0].Pos, merged[0].Pinyins));
            Assert.Equal(new[] { "xiang2", "mai3" }, _sandhi.ModifyTones(merged[1].Word, merged[1].Pos, merged[1].Pinyins));
        }

        [Fact]
        public void TestPreMerge_SkipsCustomDictionarySegments()
        {
            var segments = new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("怕", "v", new List<string> { "pa4" }, isCustom: true),
                new ToneSandhiSegment("我", "r", new List<string> { "wo3" }, isCustom: true),
                new ToneSandhiSegment("想", "v", new List<string> { "xiang3" }),
            };

            var merged = _sandhi.PreMergeForModify(segments);

            Assert.Equal(4, merged.Count);
            Assert.Equal("不", merged[0].Word);
            Assert.Equal("怕", merged[1].Word);
            Assert.True(merged[1].IsCustom);
            Assert.Equal("我", merged[2].Word);
            Assert.True(merged[2].IsCustom);
            Assert.Equal("想", merged[3].Word);
        }

        [Fact]
        public void TestPreMerge_SplitOrdinalDiYi_MergesLeftwardAndPreservesYi1()
        {
            var segments = new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("第", "m", new List<string> { "di4" }),
                new ToneSandhiSegment("一", "m", new List<string> { "yi1" }),
                new ToneSandhiSegment("天", "q", new List<string> { "tian1" }),
            };

            var merged = _sandhi.PreMergeForModify(segments);

            Assert.Equal(2, merged.Count);
            Assert.Equal("第一", merged[0].Word);
            Assert.Equal("天", merged[1].Word);
            Assert.Equal(new[] { "di4", "yi1" }, _sandhi.ModifyTones(merged[0].Word, merged[0].Pos, merged[0].Pinyins));
            Assert.Equal(new[] { "tian1" }, _sandhi.ModifyTones(merged[1].Word, merged[1].Pos, merged[1].Pinyins));
        }
    }
}

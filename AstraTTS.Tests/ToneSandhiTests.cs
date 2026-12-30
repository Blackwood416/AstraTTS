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
        // Compound numerals before non-date units keep yi1 (while place-value multipliers still undergo YiSandhi)
        [InlineData("十一点", "t", "shi2 yi1 dian3", "shi2 yi1 dian3")]
        [InlineData("二十一岁", "m", "er4 shi2 yi1 sui4", "er4 shi2 yi1 sui4")]
        [InlineData("十一楼", "n", "shi2 yi1 lou2", "shi2 yi1 lou2")]
        [InlineData("十一个", "m", "shi2 yi1 ge4", "shi2 yi1 ge5")]
        [InlineData("二十一世纪", "t", "er4 shi2 yi1 shi4 ji4", "er4 shi2 yi1 shi4 ji4")]
        [InlineData("二十一次", "m", "er4 shi2 yi1 ci4", "er4 shi2 yi1 ci4")]
        [InlineData("一百零一岁", "m", "yi1 bai3 ling2 yi1 sui4", "yi4 bai3 ling2 yi1 sui4")]
        [InlineData("一百零一个", "m", "yi1 bai3 ling2 yi1 ge4", "yi4 bai3 ling2 yi1 ge5")]
        [InlineData("一万零一百", "m", "yi1 wan4 ling2 yi1 bai3", "yi2 wan4 ling2 yi4 bai3")]
        // Ordinal month/day tokens keep yi1, while non-ordinal words still undergo YiSandhi
        [InlineData("一月", "t", "yi1 yue4", "yi1 yue4")]
        [InlineData("一月份", "t", "yi1 yue4 fen4", "yi1 yue4 fen4")]
        [InlineData("一日", "t", "yi1 ri4", "yi1 ri4")]
        [InlineData("一号", "t", "yi1 hao4", "yi1 hao4")]
        [InlineData("一起", "d", "yi1 qi3", "yi4 qi3")]
        [InlineData("一定", "d", "yi1 ding4", "yi2 ding4")]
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

        [Fact]
        public void TestPreMerge_SplitCompoundNumeralsAndSerialYear_MergesLeftwardAndPreservesYi1()
        {
            // 二十 | 一次 -> 二十一次 (er4 shi2 yi1 ci4)
            var twentyOneTimes = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("二十", "m", new List<string> { "er4", "shi2" }),
                new ToneSandhiSegment("一次", "m", new List<string> { "yi1", "ci4" }),
            });
            Assert.Single(twentyOneTimes);
            Assert.Equal("二十一次", twentyOneTimes[0].Word);
            Assert.Equal(
                new[] { "er4", "shi2", "yi1", "ci4" },
                _sandhi.ModifyTones(twentyOneTimes[0].Word, twentyOneTimes[0].Pos, twentyOneTimes[0].Pinyins));

            // 一百 | 零 | 一岁 -> 一百 + 零一岁 (yi4 bai3, ling2 yi1 sui4)
            var hundredOneYearsOld = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("一百", "m", new List<string> { "yi1", "bai3" }),
                new ToneSandhiSegment("零", "m", new List<string> { "ling2" }),
                new ToneSandhiSegment("一岁", "m", new List<string> { "yi1", "sui4" }),
            });
            Assert.Equal(2, hundredOneYearsOld.Count);
            Assert.Equal("一百", hundredOneYearsOld[0].Word);
            Assert.Equal("零一岁", hundredOneYearsOld[1].Word);
            Assert.Equal(
                new[] { "yi4", "bai3" },
                _sandhi.ModifyTones(hundredOneYearsOld[0].Word, hundredOneYearsOld[0].Pos, hundredOneYearsOld[0].Pinyins));
            Assert.Equal(
                new[] { "ling2", "yi1", "sui4" },
                _sandhi.ModifyTones(hundredOneYearsOld[1].Word, hundredOneYearsOld[1].Pos, hundredOneYearsOld[1].Pinyins));

            // 一百 | 零 | 一个 -> 一百 + 零一个 (yi4 bai3, ling2 yi1 ge5)
            var hundredOneGe = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("一百", "m", new List<string> { "yi1", "bai3" }),
                new ToneSandhiSegment("零", "m", new List<string> { "ling2" }),
                new ToneSandhiSegment("一个", "m", new List<string> { "yi1", "ge4" }),
            });
            Assert.Equal(2, hundredOneGe.Count);
            Assert.Equal("一百", hundredOneGe[0].Word);
            Assert.Equal("零一个", hundredOneGe[1].Word);
            Assert.Equal(
                new[] { "yi4", "bai3" },
                _sandhi.ModifyTones(hundredOneGe[0].Word, hundredOneGe[0].Pos, hundredOneGe[0].Pinyins));
            Assert.Equal(
                new[] { "ling2", "yi1", "ge5" },
                _sandhi.ModifyTones(hundredOneGe[1].Word, hundredOneGe[1].Pos, hundredOneGe[1].Pinyins));

            // 二零二 | 一年 -> 二零二一年 (er4 ling2 er4 yi1 nian2)
            var year2021 = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("二零二", "m", new List<string> { "er4", "ling2", "er4" }),
                new ToneSandhiSegment("一年", "t", new List<string> { "yi1", "nian2" }),
            });
            Assert.Single(year2021);
            Assert.Equal("二零二一年", year2021[0].Word);
            Assert.Equal(
                new[] { "er4", "ling2", "er4", "yi1", "nian2" },
                _sandhi.ModifyTones(year2021[0].Word, year2021[0].Pos, year2021[0].Pinyins));
        }

        [Fact]
        public void TestPreMerge_DoesNotMergeNonNumeralOrPlaceValueOrBoundaryBeforeYi()
        {
            // Non-numeral ending in digit: 星期二 | 一起 must stay split
            var tuesdayTogether = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("星期二", "t", new List<string> { "xing1", "qi1", "er4" }),
                new ToneSandhiSegment("一起", "d", new List<string> { "yi1", "qi3" }),
            });
            Assert.Equal(2, tuesdayTogether.Count);
            Assert.Equal("星期二", tuesdayTogether[0].Word);
            Assert.Equal("一起", tuesdayTogether[1].Word);
            Assert.Equal(
                new[] { "yi4", "qi3" },
                _sandhi.ModifyTones(tuesdayTogether[1].Word, tuesdayTogether[1].Pos, tuesdayTogether[1].Pinyins));

            // Place-value multipliers: 一百 | 一千 and 一万 | 一千 must stay split
            var placeValues = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("一百", "m", new List<string> { "yi1", "bai3" }),
                new ToneSandhiSegment("一千", "m", new List<string> { "yi1", "qian1" }),
                new ToneSandhiSegment("一万", "m", new List<string> { "yi1", "wan4" }),
                new ToneSandhiSegment("一千", "m", new List<string> { "yi1", "qian1" }),
            });
            Assert.Equal(4, placeValues.Count);
            Assert.Equal(new[] { "yi4", "bai3" }, _sandhi.ModifyTones(placeValues[0].Word, placeValues[0].Pos, placeValues[0].Pinyins));
            Assert.Equal(new[] { "yi4", "qian1" }, _sandhi.ModifyTones(placeValues[1].Word, placeValues[1].Pos, placeValues[1].Pinyins));
            Assert.Equal(new[] { "yi2", "wan4" }, _sandhi.ModifyTones(placeValues[2].Word, placeValues[2].Pos, placeValues[2].Pinyins));
            Assert.Equal(new[] { "yi4", "qian1" }, _sandhi.ModifyTones(placeValues[3].Word, placeValues[3].Pos, placeValues[3].Pinyins));

            // Punctuation and custom dictionary boundaries prevent merging
            var boundaries = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("二十", "m", new List<string> { "er4", "shi2" }),
                new ToneSandhiSegment(",", "x", new List<string>(), isPunctuation: true),
                new ToneSandhiSegment("一次", "m", new List<string> { "yi1", "ci4" }),
                new ToneSandhiSegment("二十", "m", new List<string> { "er4", "shi2" }, isCustom: true),
                new ToneSandhiSegment("一次", "m", new List<string> { "yi1", "ci4" }),
            });
            Assert.Equal(5, boundaries.Count);
            Assert.Equal("二十", boundaries[0].Word);
            Assert.Equal(",", boundaries[1].Word);
            Assert.Equal("一次", boundaries[2].Word);
            Assert.Equal("二十", boundaries[3].Word);
            Assert.True(boundaries[3].IsCustom);
            Assert.Equal("一次", boundaries[4].Word);
        }

        [Theory]
        [InlineData("吃", "v", "chi1", "吃不吃", "chi1 bu5 chi1")]
        [InlineData("买", "v", "mai3", "买不买", "mai3 bu5 mai3")]
        [InlineData("用", "v", "yong4", "用不用", "yong4 bu5 yong4")]
        [InlineData("走", "v", "zou3", "走不走", "zou3 bu5 zou3")]
        [InlineData("好", "a", "hao3", "好不好", "hao3 bu5 hao3")]
        public void TestPreMerge_MergesThreeTokenANotA_AndAppliesBu5(
            string token,
            string pos,
            string tokenPinyin,
            string expectedWord,
            string expectedFinals)
        {
            var tupleMerged = _sandhi.PreMergeForModify(new List<(string word, string pos)>
            {
                (token, pos),
                ("不", "d"),
                (token, pos),
            });
            Assert.Single(tupleMerged);
            Assert.Equal(expectedWord, tupleMerged[0].word);
            Assert.Equal(pos, tupleMerged[0].pos);

            var segmentMerged = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment(token, pos, new List<string> { tokenPinyin }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment(token, pos, new List<string> { tokenPinyin }),
            });
            Assert.Single(segmentMerged);
            Assert.Equal(expectedWord, segmentMerged[0].Word);
            Assert.Equal(pos, segmentMerged[0].Pos);
            Assert.Equal(
                expectedFinals.Split(' '),
                _sandhi.ModifyTones(segmentMerged[0].Word, segmentMerged[0].Pos, segmentMerged[0].Pinyins));
        }

        [Fact]
        public void TestPreMerge_BuControlCases_PreservesTwoTokenSandhi()
        {
            // 不 + 怕 -> 不怕 (bu2 pa4)
            var buPa = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("怕", "v", new List<string> { "pa4" }),
            });
            Assert.Single(buPa);
            Assert.Equal("不怕", buPa[0].Word);
            Assert.Equal(new[] { "bu2", "pa4" }, _sandhi.ModifyTones(buPa[0].Word, buPa[0].Pos, buPa[0].Pinyins));

            // 不 + 是 -> 不是 (bu2 shi4)
            var buShi = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("是", "v", new List<string> { "shi4" }),
            });
            Assert.Single(buShi);
            Assert.Equal("不是", buShi[0].Word);
            Assert.Equal(new[] { "bu2", "shi4" }, _sandhi.ModifyTones(buShi[0].Word, buShi[0].Pos, buShi[0].Pinyins));

            // 不 + 错 -> 不错 (bu2 cuo4)
            var buCuo = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("错", "a", new List<string> { "cuo4" }),
            });
            Assert.Single(buCuo);
            Assert.Equal("不错", buCuo[0].Word);
            Assert.Equal(new[] { "bu2", "cuo4" }, _sandhi.ModifyTones(buCuo[0].Word, buCuo[0].Pos, buCuo[0].Pinyins));

            // 我 | 不 | 知道 -> 我 + 不知道 (wo3, bu4 zhi1 dao4)
            var woBuZhiDao = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("我", "r", new List<string> { "wo3" }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("知道", "v", new List<string> { "zhi1", "dao4" }),
            });
            Assert.Equal(2, woBuZhiDao.Count);
            Assert.Equal("我", woBuZhiDao[0].Word);
            Assert.Equal("不知道", woBuZhiDao[1].Word);
            Assert.Equal(new[] { "wo3" }, _sandhi.ModifyTones(woBuZhiDao[0].Word, woBuZhiDao[0].Pos, woBuZhiDao[0].Pinyins));
            Assert.Equal(new[] { "bu4", "zhi1", "dao4" }, _sandhi.ModifyTones(woBuZhiDao[1].Word, woBuZhiDao[1].Pos, woBuZhiDao[1].Pinyins));
        }

        [Fact]
        public void TestPreMerge_BuThreeTokenGuards_SkipsMultiCharNonVerbAdjCustomAndBoundaries()
        {
            // Multi-character flanking tokens: 喜欢 | 不 | 喜欢 -> 喜欢 + 不喜欢
            var xiHuan = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("喜欢", "v", new List<string> { "xi3", "huan1" }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("喜欢", "v", new List<string> { "xi3", "huan1" }),
            });
            Assert.Equal(2, xiHuan.Count);
            Assert.Equal("喜欢", xiHuan[0].Word);
            Assert.Equal("不喜欢", xiHuan[1].Word);
            Assert.Equal(new[] { "xi3", "huan5" }, _sandhi.ModifyTones(xiHuan[0].Word, xiHuan[0].Pos, xiHuan[0].Pinyins));
            Assert.Equal(new[] { "bu4", "xi3", "huan5" }, _sandhi.ModifyTones(xiHuan[1].Word, xiHuan[1].Pos, xiHuan[1].Pinyins));

            // Non-verb/adjective flanking tokens: 人 | 不 | 人 -> 人 + 不人
            var nonVerbAdj = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("人", "n", new List<string> { "ren2" }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("人", "n", new List<string> { "ren2" }),
            });
            Assert.Equal(2, nonVerbAdj.Count);
            Assert.Equal("人", nonVerbAdj[0].Word);
            Assert.Equal("不人", nonVerbAdj[1].Word);

            // Repeated 不 tokens never 3-token merge
            var repeatedBu = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("不", "v", new List<string> { "bu4" }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("不", "v", new List<string> { "bu4" }),
            });
            Assert.DoesNotContain(repeatedBu, s => s.Word == "不不不");

            // Custom dictionary segments on any of the 3 positions block 3-token merge
            var customFirst = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }, isCustom: true),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
            });
            Assert.Equal(2, customFirst.Count);
            Assert.Equal("吃", customFirst[0].Word);
            Assert.True(customFirst[0].IsCustom);
            Assert.Equal("不吃", customFirst[1].Word);

            var customMiddle = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }, isCustom: true),
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
            });
            Assert.Equal(3, customMiddle.Count);
            Assert.Equal("吃", customMiddle[0].Word);
            Assert.Equal("不", customMiddle[1].Word);
            Assert.True(customMiddle[1].IsCustom);
            Assert.Equal("吃", customMiddle[2].Word);

            var customThird = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }, isCustom: true),
            });
            Assert.Equal(3, customThird.Count);
            Assert.Equal("吃", customThird[0].Word);
            Assert.Equal("不", customThird[1].Word);
            Assert.Equal("吃", customThird[2].Word);
            Assert.True(customThird[2].IsCustom);

            // Punctuation boundaries block 3-token merge
            var puncBeforeBu = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
                new ToneSandhiSegment(",", "x", new List<string>(), isPunctuation: true),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
            });
            Assert.Equal(3, puncBeforeBu.Count);
            Assert.Equal("吃", puncBeforeBu[0].Word);
            Assert.Equal(",", puncBeforeBu[1].Word);
            Assert.Equal("不吃", puncBeforeBu[2].Word);

            var puncAfterBu = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment(",", "x", new List<string>(), isPunctuation: true),
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
            });
            Assert.Equal(4, puncAfterBu.Count);
            Assert.Equal("吃", puncAfterBu[0].Word);
            Assert.Equal("不", puncAfterBu[1].Word);
            Assert.Equal(",", puncAfterBu[2].Word);
            Assert.Equal("吃", puncAfterBu[3].Word);

            // SP pinyin boundary blocks 3-token merge
            var spBoundary = _sandhi.PreMergeForModify(new List<ToneSandhiSegment>
            {
                new ToneSandhiSegment("吃", "v", new List<string> { "SP" }),
                new ToneSandhiSegment("不", "d", new List<string> { "bu4" }),
                new ToneSandhiSegment("吃", "v", new List<string> { "chi1" }),
            });
            Assert.Equal(2, spBoundary.Count);
            Assert.Equal("吃", spBoundary[0].Word);
            Assert.Equal("不吃", spBoundary[1].Word);
        }
    }
}

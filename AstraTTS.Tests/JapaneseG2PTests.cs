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
            Assert.Equal("…", JapaneseTextNormalizer.PostReplacePunctuation("…"));
        }

        [Theory]
        [InlineData("3.14", "3点14")]
        [InlineData("50.5%", "50点5パーセント")]
        [InlineData("1,000円", "1000円")]
        [InlineData("12,345,678", "12345678")]
        [InlineData("￥1,000", "1000円")]
        [InlineData("¥500", "500円")]
        [InlineData("￥1,000円", "1000円")]
        [InlineData("$12.50", "12点50ドル")]
        [InlineData("10:30", "10時30分")]
        [InlineData("09:05", "9時5分")]
        [InlineData("10:00", "10時")]
        [InlineData("10:30:15", "10時30分15秒")]
        [InlineData("-5℃", "マイナス5度")]
        [InlineData("気温は-3.5℃です。", "気温はマイナス3点5度です。")]
        public void Normalize_NumericCurrencyTimeAndTemperature_FormatsCorrectly(string input, string expected)
        {
            var result = JapaneseTextNormalizer.Normalize(input);
            Assert.Equal(expected, result);
        }

        [Theory]
        [InlineData("v1.2.3", "v1.2.3")]
        [InlineData("1.2.3", "1.2.3")]
        [InlineData("99:99", "99:99")]
        [InlineData("10:30:45:99", "10:30:45:99")]
        [InlineData("1,23", "1,23")]
        [InlineData("GPT-4", "GPT-4")]
        [InlineData("03-1234-5678", "03-1234-5678")]
        [InlineData("v1-2", "v1-2")]
        [InlineData("2024/13/45", "2024/13/45")]
        [InlineData("2024/00/10", "2024/00/10")]
        [InlineData("2024/02/32", "2024/02/32")]
        [InlineData("1/0", "1/0")]
        [InlineData("3/00", "3/00")]
        public void Normalize_VersionStringsMalformedColonsAndDigitPunctuation_PreservedWithoutFullWidthPauses(string input, string expected)
        {
            var result = JapaneseTextNormalizer.Normalize(input);
            Assert.Equal(expected, result);
            Assert.DoesNotContain("。", result);
            Assert.DoesNotContain("、", result);
            Assert.DoesNotContain("：", result);
        }

        [Theory]
        [InlineData("10:00-12:00", "10時から12時")]
        [InlineData("10:30-12:45", "10時30分から12時45分")]
        [InlineData("10℃-20℃", "10度から20度")]
        [InlineData("-5℃-10℃", "マイナス5度から10度")]
        [InlineData("-5.5℃-10.5℃", "マイナス5点5度から10点5度")]
        [InlineData("32℉-68℉", "華氏32度から華氏68度")]
        [InlineData("-4℉-32℉", "華氏マイナス4度から華氏32度")]
        [InlineData("¥100-¥500", "100円から500円")]
        [InlineData("￥1,000-￥5,000", "1000円から5000円")]
        [InlineData("$10-$20", "10ドルから20ドル")]
        [InlineData("10%-20%", "10パーセントから20パーセント")]
        [InlineData("10％-20％", "10パーセントから20パーセント")]
        [InlineData("10月-12月", "10月から12月")]
        [InlineData("10-20", "10から20")]
        [InlineData("10−20", "10から20")]
        [InlineData("10－20", "10から20")]
        [InlineData("-5-10", "マイナス5から10")]
        [InlineData("2024/01/01-2024/01/31", "2024年1月1日から2024年1月31日")]
        [InlineData("2024/01-2024/03", "2024年1月から2024年3月")]
        [InlineData("1/2-3/4", "2分の1から4分の3")]
        public void Normalize_NumericAndUnitRanges_ConvertsHyphenToKaraWithoutMinus(string input, string expected)
        {
            var result = JapaneseTextNormalizer.Normalize(input);
            Assert.Equal(expected, result);
        }

        [Theory]
        [InlineData("32℉", "華氏32度")]
        [InlineData("98.6°F", "華氏98点6度")]
        [InlineData("-4℉", "華氏マイナス4度")]
        [InlineData("-4.5°f", "華氏マイナス4点5度")]
        [InlineData("気温は-4℉です。", "気温は華氏マイナス4度です。")]
        public void Normalize_Fahrenheit_FormatsJapaneseWordOrder(string input, string expected)
        {
            var result = JapaneseTextNormalizer.Normalize(input);
            Assert.Equal(expected, result);
        }

        [Theory]
        [InlineData("2024/10/01", "2024年10月1日")]
        [InlineData("2024/01/05", "2024年1月5日")]
        [InlineData("2024/05", "2024年5月")]
        [InlineData("2024/12", "2024年12月")]
        [InlineData("2024-10-01", "2024年10月1日")]
        [InlineData("2024-05", "2024年5月")]
        [InlineData("1/2", "2分の1")]
        [InlineData("-3/4", "マイナス4分の3")]
        [InlineData("答えは-3/4です。", "答えはマイナス4分の3です。")]
        public void Normalize_SlashDatesAndFractions_FormatsCorrectly(string input, string expected)
        {
            var result = JapaneseTextNormalizer.Normalize(input);
            Assert.Equal(expected, result);
        }

        [Theory]
        [InlineData("-5℃", "マイナス5度")]
        [InlineData("気温は-3.5℃です。", "気温はマイナス3点5度です。")]
        [InlineData("3日は-2℃でした。", "3日はマイナス2度でした。")]
        [InlineData("1月の気温は-3.5℃です。", "1月の気温はマイナス3点5度です。")]
        [InlineData("(-10)", "(マイナス10)")]
        public void Normalize_NegativeNumbersAfterParticlesAndBoundaries_Preserved(string input, string expected)
        {
            var result = JapaneseTextNormalizer.Normalize(input);
            Assert.Equal(expected, result);
        }

        [Theory]
        [InlineData("5kg", "5キログラム")]
        [InlineData("10 km/h", "10キロメートル毎時")]
        [InlineData("2M", "2メガ")]
        [InlineData("2m", "2メートル")]
        [InlineData("2L", "2リットル")]
        [InlineData("2l", "2リットル")]
        [InlineData("10MHz", "10メガヘルツ")]
        [InlineData("5kW", "5キロワット")]
        [InlineData("2min", "2min")]
        [InlineData("10kg-20kg", "10キログラムから20キログラム")]
        [InlineData("そう...", "そう…")]
        [InlineData("そう...ね", "そう…ね")]
        public void Normalize_AsciiUnitsAndEllipses_ExpandedToJapanese(string input, string expected)
        {
            var result = JapaneseTextNormalizer.Normalize(input);
            Assert.Equal(expected, result);
        }

        [Fact]
        public void Normalize_InvalidIsoDate_DoesNotPartiallyConvertYearMonth()
        {
            var result = JapaneseTextNormalizer.Normalize("2024-02-32");
            Assert.DoesNotContain("2024年2月", result);
        }
    }

    /// <summary>
    /// 日语 G2P 确定性单元测试（不依赖外部 OpenJTalk 词典文件）
    /// </summary>
    public class JapaneseG2PLifecycleAndPhoneticsTests
    {
        private static string[] MakeLabels(params string[] phonemes)
        {
            var labels = new System.Collections.Generic.List<string>(phonemes.Length + 2)
            {
                "xx^xx-sil+a=i/A:xx"
            };
            foreach (var p in phonemes)
            {
                labels.Add($"xx^xx-{p}+a=i/A:xx");
            }
            labels.Add("xx^xx-sil+xx=xx/A:xx");
            return labels.ToArray();
        }

        [Fact]
        public void Process_PreservesSentencePunctuationProsody()
        {
            using var g2p = new JapaneseG2P(clause => clause switch
            {
                "元気ですか" => MakeLabels("g", "e", "N", "k", "i", "d", "e", "s", "U", "k", "a"),
                "はい" => MakeLabels("h", "a", "i"),
                "本当" => MakeLabels("h", "o", "N", "t", "o", "o"),
                _ => MakeLabels("a")
            });

            var result = g2p.Process("元気ですか？はい、本当…！");

            Assert.Contains("?", result.Phones);
            Assert.Contains(",", result.Phones);
            Assert.Contains("…", result.Phones);
            Assert.Contains("!", result.Phones);
            Assert.Equal("!", result.Phones[^1]);
            Assert.Equal(result.Phones.Count, result.PhoneIds.Length);
            Assert.Equal(result.Phones.Count, result.Word2Ph.Length);
            Assert.DoesNotContain((long)Symbols.GetId("UNK"), result.PhoneIds);
        }

        [Fact]
        public void Process_PunctuationFreeSegment_DoesNotEmitExtraPunctuation()
        {
            // MixedLanguageG2P routes punctuation segments separately; JapaneseG2P must not emit extra punctuation for plain text
            using var g2p = new JapaneseG2P(_ => MakeLabels("k", "o", "N", "n", "i", "ch", "i", "w", "a"));

            var result = g2p.Process("こんにちは");

            Assert.Equal(new[] { "k", "o", "N", "n", "i", "ch", "i", "w", "a" }, result.Phones);
            Assert.DoesNotContain(".", result.Phones);
            Assert.DoesNotContain(",", result.Phones);
            Assert.DoesNotContain("!", result.Phones);
            Assert.DoesNotContain("?", result.Phones);
        }

        [Fact]
        public void Process_ExpandsLoanwordPalatalizedPhonemes_TyFyVy_ToValidSymbols()
        {
            // Simulate OpenJTalk labels for loanwords containing ty (パーティー), fy (フュージョン), vy (ヴュ)
            using var g2p = new JapaneseG2P(_ => MakeLabels("p", "a", "a", "ty", "i", "i", "fy", "u", "vy", "u"));

            var result = g2p.Process("パーティーフュヴュ");

            Assert.Equal(new[] { "p", "a", "a", "t", "y", "i", "i", "f", "y", "u", "v", "y", "u" }, result.Phones);
            Assert.DoesNotContain("ty", result.Phones);
            Assert.DoesNotContain("fy", result.Phones);
            Assert.DoesNotContain("vy", result.Phones);

            long unkId = Symbols.GetId("UNK");
            Assert.All(result.PhoneIds, id => Assert.NotEqual(unkId, id));
        }

        [Fact]
        public void Process_InSentenceCustomDict_UsesLongestMatchAndSplicesWithOpenJTalk()
        {
            string tempDict = Path.Combine(Path.GetTempPath(), $"astratts_jp_longest_{Guid.NewGuid():N}.txt");
            try
            {
                File.WriteAllText(tempDict, "アストラ\ta s u\nアストラTTS\ta s u t i i\n");
                using var g2p = new JapaneseG2P(clause => clause switch
                {
                    "今日は" => MakeLabels("k", "y", "o", "o", "w", "a"),
                    "と" => MakeLabels("t", "o"),
                    "を使います" => MakeLabels("o", "ts", "u", "k", "a", "i", "m", "a", "s", "u"),
                    _ => MakeLabels("a")
                }, tempDict);

                var result = g2p.Process("今日はアストラTTSとアストラを使います！");

                Assert.Equal(
                    new[] { "k", "y", "o", "o", "w", "a", "a", "s", "u", "t", "i", "i", "t", "o", "a", "s", "u", "o", "ts", "u", "k", "a", "i", "m", "a", "s", "u", "!" },
                    result.Phones);
            }
            finally
            {
                try { File.Delete(tempDict); } catch { }
            }
        }

        [Fact]
        public void Process_InstanceCache_IsIsolatedBetweenInstancesAndReturnsFreshCopies()
        {
            int callsA = 0;
            int callsB = 0;

            using var g2pA = new JapaneseG2P(_ => { callsA++; return MakeLabels("a", "i"); });
            using var g2pB = new JapaneseG2P(_ => { callsB++; return MakeLabels("u", "e"); });

            var firstA = g2pA.Process("あい");
            var firstB = g2pB.Process("あい");

            // Instances must not share cache entries
            Assert.Equal(new[] { "a", "i" }, firstA.Phones);
            Assert.Equal(new[] { "u", "e" }, firstB.Phones);
            Assert.Equal(1, callsA);
            Assert.Equal(1, callsB);

            // Mutating returned collections must not corrupt cached entries
            firstA.Phones.Add("z");
            firstA.PhoneIds[0] = -999;
            firstA.Word2Ph[0] = 999;

            var secondA = g2pA.Process("あい");
            Assert.Equal(1, callsA); // served from instance cache
            Assert.Equal(new[] { "a", "i" }, secondA.Phones);
            Assert.NotEqual(-999, secondA.PhoneIds[0]);
            Assert.Equal(1, secondA.Word2Ph[0]);
            Assert.NotSame(firstA.Phones, secondA.Phones);
            Assert.NotSame(firstA.PhoneIds, secondA.PhoneIds);
            Assert.NotSame(firstA.Word2Ph, secondA.Word2Ph);
        }

        [Fact]
        public void Process_UninitializedOrDisposed_ReturnsFallbackSP()
        {
            // Uninitialized instance via internal constructor
            using var uninitialized = new JapaneseG2P(_ => MakeLabels("a"), initialized: false);
            var uninitResult = uninitialized.Process("こんにちは");
            Assert.Equal(new[] { "SP" }, uninitResult.Phones);

            // Uninitialized instance via missing dictionary path
            using var missingDict = new JapaneseG2P(Path.Combine(Path.GetTempPath(), $"nonexistent_dic_{Guid.NewGuid():N}"));
            var missingResult = missingDict.Process("こんにちは");
            Assert.Equal(new[] { "SP" }, missingResult.Phones);

            // Post-dispose fallback even after warming cache
            var g2p = new JapaneseG2P(_ => MakeLabels("k", "o", "N"));
            var beforeDispose = g2p.Process("こん");
            Assert.Equal(new[] { "k", "o", "N" }, beforeDispose.Phones);

            g2p.Dispose();
            var afterDispose = g2p.Process("こん");
            Assert.Equal(new[] { "SP" }, afterDispose.Phones);
        }

        [Fact]
        public void Process_SharedCustomDict_SkipsNonJapaneseEntries_ZeroUnk_AndEnforcesAsciiWordBoundaries()
        {
            string tempDict = Path.Combine(Path.GetTempPath(), $"astratts_jp_shared_{Guid.NewGuid():N}.txt");
            try
            {
                // Shared custom_dict.txt containing Chinese Pinyin (for shared kanji), English ARPAbet, and Japanese entries
                File.WriteAllText(tempDict, string.Join("\n", new[]
                {
                    "今日\tjin1 ri4",
                    "单县\tshan4 xian4",
                    "会稽山\tkuai4 ji1 shan1",
                    "AI\tEY1 AY1",
                    "アストラ\ta s u",
                }));

                var observedClauses = new System.Collections.Generic.List<string>();
                using var g2p = new JapaneseG2P(clause =>
                {
                    observedClauses.Add(clause);
                    return clause switch
                    {
                        "今日" => MakeLabels("k", "y", "o", "o"),
                        "mailを送る" => MakeLabels("m", "e", "e", "r", "u", "o", "o", "k", "u", "r", "u"),
                        _ => MakeLabels("a")
                    };
                }, tempDict);

                long unkId = Symbols.GetId("UNK");

                // Chinese Pinyin entry for shared kanji "今日" must be skipped; OpenJTalk produces valid Japanese phones
                var kanjiResult = g2p.Process("今日");
                Assert.Equal(new[] { "k", "y", "o", "o" }, kanjiResult.Phones);
                Assert.All(kanjiResult.PhoneIds, id => Assert.NotEqual(unkId, id));

                // English ARPAbet entry "AI" must be skipped; "mailを送る" is never sliced
                var mailResult = g2p.Process("mailを送る");
                Assert.Contains("mailを送る", observedClauses);
                Assert.All(mailResult.PhoneIds, id => Assert.NotEqual(unkId, id));

                // Valid Japanese custom entry still works
                var jpCustomResult = g2p.Process("アストラ");
                Assert.Equal(new[] { "a", "s", "u" }, jpCustomResult.Phones);
                Assert.All(jpCustomResult.PhoneIds, id => Assert.NotEqual(unkId, id));
            }
            finally
            {
                try { File.Delete(tempDict); } catch { }
            }
        }

        [Fact]
        public void Process_AsciiCustomKey_RequiresAlphanumericWordBoundaries()
        {
            string tempDict = Path.Combine(Path.GetTempPath(), $"astratts_jp_boundary_{Guid.NewGuid():N}.txt");
            try
            {
                // Even when "AI" has valid Japanese phonemes, it must not slice "mail"
                File.WriteAllText(tempDict, "AI\te e a i\n");

                var observedClauses = new System.Collections.Generic.List<string>();
                using var g2p = new JapaneseG2P(clause =>
                {
                    observedClauses.Add(clause);
                    return clause switch
                    {
                        "mailを送る" => MakeLabels("m", "e", "e", "r", "u", "o", "o", "k", "u", "r", "u"),
                        "を使う" => MakeLabels("o", "ts", "u", "k", "a", "u"),
                        "生成" => MakeLabels("s", "e", "e", "s", "e", "e"),
                        "です" => MakeLabels("d", "e", "s", "u"),
                        _ => MakeLabels("a")
                    };
                }, tempDict);

                // "mailを送る" must not be sliced by "AI"
                var mailResult = g2p.Process("mailを送る");
                Assert.Contains("mailを送る", observedClauses);
                Assert.Equal(new[] { "m", "e", "e", "r", "u", "o", "o", "k", "u", "r", "u" }, mailResult.Phones);

                // Standalone "AIを使う" and kanji-bounded "生成AIです" must match "AI"
                var standaloneResult = g2p.Process("AIを使う");
                Assert.Equal(new[] { "e", "e", "a", "i", "o", "ts", "u", "k", "a", "u" }, standaloneResult.Phones);

                var kanjiBoundedResult = g2p.Process("生成AIです");
                Assert.Equal(new[] { "s", "e", "e", "s", "e", "e", "e", "e", "a", "i", "d", "e", "s", "u" }, kanjiBoundedResult.Phones);
            }
            finally
            {
                try { File.Delete(tempDict); } catch { }
            }
        }

        [Fact]
        public void Process_CustomDict_SupportsExplicitLanguagePrefixAndSectionMarkers()
        {
            string tempDict = Path.Combine(Path.GetTempPath(), $"astratts_jp_langtag_{Guid.NewGuid():N}.txt");
            try
            {
                File.WriteAllText(tempDict, string.Join("\n", new[]
                {
                    "ja\tアストラ\ta s u",
                    "zh\t青\ta o",
                    "# [en]",
                    "AI\te e a i",
                    "# [ja]",
                    "桜\ts a k u r a",
                }));

                using var g2p = new JapaneseG2P(clause => clause switch
                {
                    "青" => MakeLabels("a", "o", "i"),
                    "AI" => MakeLabels("a", "i"),
                    _ => MakeLabels("a")
                }, tempDict);

                Assert.Equal(new[] { "a", "s", "u" }, g2p.Process("アストラ").Phones);
                Assert.Equal(new[] { "s", "a", "k", "u", "r", "a" }, g2p.Process("桜").Phones);
                // Explicitly tagged zh / en entries must be ignored even if tokens happen to look like Japanese phonemes
                Assert.Equal(new[] { "a", "o", "i" }, g2p.Process("青").Phones);
                Assert.Equal(new[] { "a", "i" }, g2p.Process("AI").Phones);
            }
            finally
            {
                try { File.Delete(tempDict); } catch { }
            }
        }

        [Fact]
        public void Constructor_MissingDictionary_SkipsNativeInitializerAndReturnsFallbackSP()
        {
            string missingDir = Path.Combine(Path.GetTempPath(), $"nonexistent_dic_{Guid.NewGuid():N}");
            int initializerCalls = 0;

            using var g2p = new JapaneseG2P(
                missingDir,
                customDictPath: null,
                openJTalkInitializer: _ =>
                {
                    initializerCalls++;
                    throw new DllNotFoundException("Should not be called when dictionary is missing");
                });

            Assert.Equal(0, initializerCalls);
            Assert.Equal(new[] { "SP" }, g2p.Process("こんにちは").Phones);
            g2p.Dispose();
            Assert.Equal(new[] { "SP" }, g2p.Process("こんにちは").Phones);
        }

        [Theory]
        [InlineData("DllNotFoundException")]
        [InlineData("BadImageFormatException")]
        [InlineData("EntryPointNotFoundException")]
        [InlineData("TypeInitializationException_DllNotFound")]
        [InlineData("TypeInitializationException_BadImageFormat")]
        public void Constructor_NativeLoadException_DegradesToFallbackSPAndDisposesSafely(string exceptionKind)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_jp_dict_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            try
            {
                Exception toThrow = exceptionKind switch
                {
                    "DllNotFoundException" => new DllNotFoundException("Unable to load shared library 'openjtalk-lang'"),
                    "BadImageFormatException" => new BadImageFormatException("An attempt was made to load a program with an incorrect format."),
                    "EntryPointNotFoundException" => new EntryPointNotFoundException("Unable to find an entry point named 'OpenJTalk_initialize'."),
                    "TypeInitializationException_DllNotFound" => new TypeInitializationException(
                        "SharpOpenJTalk.Lang.OpenJTalkAPI",
                        new DllNotFoundException("Unable to load shared library 'openjtalk-lang'")),
                    "TypeInitializationException_BadImageFormat" => new TypeInitializationException(
                        "SharpOpenJTalk.Lang.OpenJTalkAPI",
                        new BadImageFormatException("Wrong architecture")),
                    _ => throw new ArgumentOutOfRangeException(nameof(exceptionKind))
                };

                var g2p = new JapaneseG2P(
                    tempDir,
                    customDictPath: null,
                    openJTalkInitializer: _ => throw toThrow);

                var result = g2p.Process("こんにちは");
                Assert.Equal(new[] { "SP" }, result.Phones);

                // Ensure repeated disposal is safe when native API was never initialized
                g2p.Dispose();
                g2p.Dispose();

                var afterDispose = g2p.Process("こんにちは");
                Assert.Equal(new[] { "SP" }, afterDispose.Phones);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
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

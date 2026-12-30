using AstraTTS.Core.Frontend.TextNorm;
using Xunit;

namespace AstraTTS.Tests
{
    public class LanguageDetectorTests
    {
        [Theory]
        [InlineData("你好世界", LanguageDetector.LanguageMode.Chinese)]
        [InlineData("今天天气不错。", LanguageDetector.LanguageMode.Chinese)]
        [InlineData("Hello world", LanguageDetector.LanguageMode.English)]
        [InlineData("Hello 你好", LanguageDetector.LanguageMode.Mixed)]
        [InlineData("GPT 5.3 刚刚发布", LanguageDetector.LanguageMode.Mixed)]
        [InlineData("こんにちは", LanguageDetector.LanguageMode.Japanese)]
        [InlineData("コンニチハ", LanguageDetector.LanguageMode.Japanese)]
        [InlineData("この場合", LanguageDetector.LanguageMode.Japanese)]
        [InlineData("今天去吃ラーメン吧", LanguageDetector.LanguageMode.Japanese)]
        [InlineData("Hello こんにちは", LanguageDetector.LanguageMode.Japanese)]
        [InlineData("", LanguageDetector.LanguageMode.English)]
        [InlineData("   ", LanguageDetector.LanguageMode.English)]
        [InlineData("123456", LanguageDetector.LanguageMode.English)]
        [InlineData("!?.,", LanguageDetector.LanguageMode.English)]
        public void DetectMode_ReturnsExpectedLanguageMode(string input, LanguageDetector.LanguageMode expected)
        {
            Assert.Equal(expected, LanguageDetector.DetectMode(input));
        }

        [Fact]
        public void NormalizePunctuation_ConvertsFullWidthToHalfWidth()
        {
            string input = "你好，世界。真的吗？！测试：结果；“引用”‘单引’（括号）【方括】《书名》";
            string expected = "你好,世界.真的吗?!测试:结果;\"引用\"'单引'(括号)[方括]《书名》";
            Assert.Equal(expected, LanguageDetector.NormalizePunctuation(input));
        }

        [Theory]
        [InlineData("", "")]
        [InlineData("plain, text.", "plain, text.")]
        public void NormalizePunctuation_HandlesEmptyAndHalfWidth(string input, string expected)
        {
            Assert.Equal(expected, LanguageDetector.NormalizePunctuation(input));
        }

        [Fact]
        public void SplitSentences_SplitsChineseAndEnglishPunctuationAndNewlines()
        {
            var result = LanguageDetector.SplitSentences("第一句。第二句！第三句？Hello world. Next!\nLast line");
            Assert.Equal(
                new[] { "第一句。", "第二句！", "第三句？", "Hello world.", "Next!", "Last line" },
                result);
        }

        [Fact]
        public void SplitSentences_DoesNotSplitDecimalNumbers()
        {
            var result = LanguageDetector.SplitSentences("圆周率约等于3.14。Version 2.5 is out.");
            Assert.Equal(
                new[] { "圆周率约等于3.14。", "Version 2.5 is out." },
                result);
        }

        [Fact]
        public void SplitSentences_DoesNotSplitInsideCurlyTags()
        {
            var result = LanguageDetector.SplitSentences("请看{en Dr. Smith!}的演讲。下一句。");
            Assert.Equal(
                new[] { "请看{en Dr. Smith!}的演讲。", "下一句。" },
                result);
        }

        [Theory]
        [InlineData("")]
        [InlineData("   \t\r\n  ")]
        public void SplitSentences_ReturnsEmptyForWhitespace(string input)
        {
            Assert.Empty(LanguageDetector.SplitSentences(input));
        }

        [Fact]
        public void SplitSentences_KeepsClosingQuotesAndGroupsEllipsesWithoutPunctuationOnlyChunks()
        {
            Assert.Equal(
                new[] { "他说：“你好！”" },
                LanguageDetector.SplitSentences("他说：“你好！”"));

            Assert.Equal(
                new[] { "他说:\"你好!\"" },
                LanguageDetector.SplitSentences(LanguageDetector.NormalizePunctuation("他说：“你好！”")));

            Assert.Equal(
                new[] { "Wait...", "what?" },
                LanguageDetector.SplitSentences("Wait... what?"));

            Assert.Equal(
                new[] { "Really?!" },
                LanguageDetector.SplitSentences("Really?!"));

            Assert.Equal(
                new[] { "等等……", "真的吗？" },
                LanguageDetector.SplitSentences("等等……真的吗？"));

            Assert.Equal(
                new[] { "他说：「你好！」", "(真的吗？！)", "下一句。" },
                LanguageDetector.SplitSentences("他说：「你好！」(真的吗？！) 下一句。"));

            Assert.Equal(
                new[] { "第一行", "\"第二行\"" },
                LanguageDetector.SplitSentences("第一行\n\"第二行\""));
        }

        [Fact]
        public void SplitSentences_PreservesEnglishAbbreviationsAndDottedTimes()
        {
            // Acceptance criterion: Dr. and 10:30 p.m. do not cause 5 fragments; splits into 2 sentences
            Assert.Equal(
                new[] { "Dr. Smith arrived at 10:30 p.m.", "He left early." },
                LanguageDetector.SplitSentences("Dr. Smith arrived at 10:30 p.m. He left early."));

            // Mid-sentence a.m./p.m. followed by lowercase or punctuation does not split
            Assert.Equal(
                new[] { "Meet at 9:30 a.m. in room two." },
                LanguageDetector.SplitSentences("Meet at 9:30 a.m. in room two."));

            Assert.Equal(
                new[] { "At 10:30 p.m., we left." },
                LanguageDetector.SplitSentences("At 10:30 p.m., we left."));

            // All AbbreviationMap entries (Mr., Mrs., Dr., Prof., St., Co., Ltd., e.g., i.e.)
            Assert.Equal(
                new[] { "Mr. and Mrs. Smith met Prof. Lee on Main St. at Acme Co. Ltd. office." },
                LanguageDetector.SplitSentences("Mr. and Mrs. Smith met Prof. Lee on Main St. at Acme Co. Ltd. office."));

            Assert.Equal(
                new[] { "Fruits, e.g. apples, i.e. red ones." },
                LanguageDetector.SplitSentences("Fruits, e.g. apples, i.e. red ones."));

            // Standard sentences ending in periods still split properly (including words ending in abbreviation letters)
            Assert.Equal(
                new[] { "She is smart.", "He said no.", "Call him." },
                LanguageDetector.SplitSentences("She is smart. He said no. Call him."));
        }

        [Fact]
        public void SplitSentences_PreservesUrlsDomainsEmailsFilenamesAndDottedIdentifiers()
        {
            // URLs with multiple intra-token dots
            Assert.Equal(
                new[] { "Visit https://example.com/a.b.c for details.", "Next sentence." },
                LanguageDetector.SplitSentences("Visit https://example.com/a.b.c for details. Next sentence."));

            // Domains in mixed CJK/English text (raw and punctuation-normalized)
            Assert.Equal(
                new[] { "请访问 example.com 查看详情。", "下一句。" },
                LanguageDetector.SplitSentences("请访问 example.com 查看详情。下一句。"));

            Assert.Equal(
                new[] { "请访问 example.com 查看详情.", "下一句." },
                LanguageDetector.SplitSentences(LanguageDetector.NormalizePunctuation("请访问 example.com 查看详情。下一句。")));

            // Dotted technical names / identifiers
            Assert.Equal(
                new[] { "We use Node.js and ASP.NET in production.", "It works well." },
                LanguageDetector.SplitSentences("We use Node.js and ASP.NET in production. It works well."));

            Assert.Equal(
                new[] { "使用 AstraTTS.Core 进行合成。", "完成。" },
                LanguageDetector.SplitSentences("使用 AstraTTS.Core 进行合成。完成。"));

            // Email addresses
            Assert.Equal(
                new[] { "Contact support@example.com for help.", "Thank you." },
                LanguageDetector.SplitSentences("Contact support@example.com for help. Thank you."));

            // Filenames
            Assert.Equal(
                new[] { "Edit config.yaml and restart the service." },
                LanguageDetector.SplitSentences("Edit config.yaml and restart the service."));

            Assert.Equal(
                new[] { "The file is test.wav, not test.mp3." },
                LanguageDetector.SplitSentences("The file is test.wav, not test.mp3."));
        }

        [Fact]
        public void SplitSentences_PreservesDottedInitialismsAndHandlesSentenceBoundaries()
        {
            // Mid-sentence multi-letter dotted initialisms do not split
            Assert.Equal(
                new[] { "He moved to the U.S.A. last year." },
                LanguageDetector.SplitSentences("He moved to the U.S.A. last year."));

            Assert.Equal(
                new[] { "She earned a Ph.D. in linguistics." },
                LanguageDetector.SplitSentences("She earned a Ph.D. in linguistics."));

            Assert.Equal(
                new[] { "She visited the U.K. last summer." },
                LanguageDetector.SplitSentences("She visited the U.K. last summer."));

            // Sentence-final dotted initialisms still split before a new capitalized sentence
            Assert.Equal(
                new[] { "He lives in the U.S.A.", "Next year he moves." },
                LanguageDetector.SplitSentences("He lives in the U.S.A. Next year he moves."));

            Assert.Equal(
                new[] { "She earned a Ph.D.", "She teaches now." },
                LanguageDetector.SplitSentences("She earned a Ph.D. She teaches now."));

            Assert.Equal(
                new[] { "She visited the U.K.", "It rained." },
                LanguageDetector.SplitSentences("She visited the U.K. It rained."));

            // e.g. and i.e. never split even before capitalized words
            Assert.Equal(
                new[] { "Examples, e.g. Apple and Google, i.e. Tech giants." },
                LanguageDetector.SplitSentences("Examples, e.g. Apple and Google, i.e. Tech giants."));

            // Normalized CJK-to-English and English-to-CJK boundaries still split
            Assert.Equal(
                new[] { "你好.", "Hello" },
                LanguageDetector.SplitSentences(LanguageDetector.NormalizePunctuation("你好。Hello")));

            Assert.Equal(
                new[] { "Hello.", "你好" },
                LanguageDetector.SplitSentences(LanguageDetector.NormalizePunctuation("Hello。你好")));

            // Sentence-final domains still split before the next sentence
            Assert.Equal(
                new[] { "Visit example.com.", "Next sentence." },
                LanguageDetector.SplitSentences("Visit example.com. Next sentence."));

            // Ellipsis before an ASCII letter still splits
            Assert.Equal(
                new[] { "Wait...", "Next" },
                LanguageDetector.SplitSentences("Wait...Next"));
        }

        [Fact]
        public void SplitSentences_NormalizedFullWidthPeriodAndWordDotUppercase_StillSplitSentences()
        {
            Assert.Equal(
                new[] { "访问 example.com.", "Next" },
                LanguageDetector.SplitSentences(LanguageDetector.NormalizePunctuation("访问 example.com。Next")));

            Assert.Equal(
                new[] { "Hello.", "World" },
                LanguageDetector.SplitSentences("Hello.World"));

            Assert.Equal(
                new[] { "1.", "Next" },
                LanguageDetector.SplitSentences(LanguageDetector.NormalizePunctuation("1。Next")));

            // Dotted initialism with a two-letter final segment
            Assert.Equal(
                new[] { "He has an M.Sc. in CS." },
                LanguageDetector.SplitSentences("He has an M.Sc. in CS."));

            // Closing quote after sentence-final initialism still permits splitting
            Assert.Equal(
                new[] { "He said \"I live in the U.S.\"", "Then he left." },
                LanguageDetector.SplitSentences("He said \"I live in the U.S.\" Then he left."));
        }
    }
}

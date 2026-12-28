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
    }
}

using System;
using System.IO;
using System.Text;
using Xunit;

namespace AstraTTS.Tests
{
    public class SeedEvalMetaParsingTests
    {
        private static string WriteTempMeta(string content)
        {
            string path = Path.Combine(Path.GetTempPath(), $"astratts_seed_meta_{Guid.NewGuid():N}.lst");
            File.WriteAllText(path, content, new UTF8Encoding(false));
            return path;
        }

        [Fact]
        public void LoadMetaEntries_ParsesFourColumnOfficialSeedTtsFormat()
        {
            string path = WriteTempMeta(
                "zh_0001|参考文本一|prompt_0001.wav|便宜了20%，只要3.14元。\n" +
                "en_0002 | Prompt text | prompt_0002.wav | A well-known benchmark. \n");
            try
            {
                var entries = SeedEval.Program.LoadMetaEntries(path);
                Assert.Equal(2, entries.Count);
                Assert.Equal("zh_0001", entries[0].Id);
                Assert.Equal("便宜了20%，只要3.14元。", entries[0].Text);
                Assert.Equal("en_0002", entries[1].Id);
                Assert.Equal("A well-known benchmark.", entries[1].Text);
            }
            finally
            {
                File.Delete(path);
            }
        }

        [Fact]
        public void LoadMetaEntries_ParsesTwoAndThreeColumnPipeFormats()
        {
            string path = WriteTempMeta(
                "id_2col|两列目标文本\n" +
                "id_3col|ignored_middle|三列目标文本\n");
            try
            {
                var entries = SeedEval.Program.LoadMetaEntries(path);
                Assert.Equal(2, entries.Count);
                Assert.Equal("id_2col", entries[0].Id);
                Assert.Equal("两列目标文本", entries[0].Text);
                Assert.Equal("id_3col", entries[1].Id);
                Assert.Equal("三列目标文本", entries[1].Text);
            }
            finally
            {
                File.Delete(path);
            }
        }

        [Fact]
        public void LoadMetaEntries_ParsesTabSeparatedAndPlainLines_AndSkipsCommentsAndBlanks()
        {
            string path = WriteTempMeta(
                "# comment line\n" +
                "\n" +
                "   \n" +
                "tsv_01\t東京の図書館へ行きます。\n" +
                "纯文本单行示例\n");
            try
            {
                var entries = SeedEval.Program.LoadMetaEntries(path);
                Assert.Equal(2, entries.Count);
                Assert.Equal("tsv_01", entries[0].Id);
                Assert.Equal("東京の図書館へ行きます。", entries[0].Text);
                Assert.Equal("utt_00005", entries[1].Id);
                Assert.Equal("纯文本单行示例", entries[1].Text);
            }
            finally
            {
                File.Delete(path);
            }
        }
    }
}

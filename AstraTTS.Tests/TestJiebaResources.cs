using System;
using System.IO;
using System.Linq;
using System.Text;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Resolves a single process-wide Jieba dictionary directory for self-contained unit tests.
    /// JiebaNet's <c>WordDictionary.Instance</c> is a process-wide lazy singleton initialized from
    /// <c>ConfigManager.ConfigFileBaseDir</c> on first use, so all test classes must agree on a
    /// consistent dictionary before constructing <c>ChineseG2P</c>.
    /// </summary>
    internal static class TestJiebaResources
    {
        private static readonly object InitLock = new();
        private static readonly UTF8Encoding Utf8NoBom = new(false);
        private static string? _resolvedDir;

        public static string ResolveDictDir()
        {
            lock (InitLock)
            {
                if (_resolvedDir != null && File.Exists(Path.Combine(_resolvedDir, "pos_prob_start.json")))
                    return _resolvedDir;

                string projectDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));
                string repoJieba = Path.Combine(projectDir, "resources", "shared", "g2p", "dicts", "chinese", "jieba");
                if (Directory.Exists(repoJieba) && File.Exists(Path.Combine(repoJieba, "pos_prob_start.json")))
                {
                    _resolvedDir = repoJieba;
                    return _resolvedDir;
                }

                string nugetRoot = Environment.GetEnvironmentVariable("NUGET_PACKAGES")
                    ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".nuget", "packages");
                string jiebaPkgRoot = Path.Combine(nugetRoot, "jieba.net");
                if (Directory.Exists(jiebaPkgRoot))
                {
                    foreach (var verDir in Directory.GetDirectories(jiebaPkgRoot).OrderByDescending(d => d, StringComparer.OrdinalIgnoreCase))
                    {
                        string resDir = Path.Combine(verDir, "Resources");
                        if (File.Exists(Path.Combine(resDir, "pos_prob_start.json")))
                        {
                            _resolvedDir = resDir;
                            return _resolvedDir;
                        }
                    }
                }

                string dir = Path.Combine(Path.GetTempPath(), $"astratts_test_jieba_{Environment.ProcessId}");
                Directory.CreateDirectory(dir);

                File.WriteAllText(Path.Combine(dir, "dict.txt"), string.Join("\n", new[]
                {
                    // MixedLanguageRoutingAndBertTests
                    "今天 100 t",
                    "天气 100 n",
                    "真好 100 a",
                    "我们 100 r",
                    "去 100 v",
                    "吃 100 v",
                    "吧 100 y",
                    "了 100 u",
                    "很 100 d",
                    "漂亮 100 a",
                    "東 100 n",
                    "京 100 n",
                    // ChineseG2PTests
                    "土地 100 n",
                    "获得 100 v",
                    "金额 100 n",
                    "网吧 100 n",
                    "哈哈 100 o",
                    "落地 100 v",
                    "一三八 100 m",
                    "一二三 100 m",
                    "一百 100 m",
                    "一万 100 m",
                    "三个 100 m",
                    "不 100 d",
                    "不去 100 v",
                    "重要 100 a",
                    "我 100 r",
                    "好 100 a",
                    "银行 100 n",
                    // RobertaAlignmentAndChunkingTests
                    "你好 100 l",
                    "世界 100 n",
                    "你 50 r",
                    "世 50 n",
                    "界 50 n",
                }), Utf8NoBom);

                File.WriteAllText(Path.Combine(dir, "pos_prob_start.json"), "{\"S-n\": -1.0}", Utf8NoBom);
                File.WriteAllText(Path.Combine(dir, "pos_prob_trans.json"), "{\"S-n\": {\"S-n\": -1.0}}", Utf8NoBom);
                File.WriteAllText(Path.Combine(dir, "pos_prob_emit.json"), "{\"S-n\": {\"今\": -1.0}}", Utf8NoBom);
                File.WriteAllText(Path.Combine(dir, "char_state_tab.json"), "{}", Utf8NoBom);
                File.WriteAllText(Path.Combine(dir, "prob_trans.json"),
                    "{\"B\": {\"E\": -0.5, \"M\": -0.5}, \"E\": {\"B\": -0.5, \"S\": -0.5}, \"M\": {\"E\": -0.5, \"M\": -0.5}, \"S\": {\"B\": -0.5, \"S\": -0.5}}",
                    Utf8NoBom);
                File.WriteAllText(Path.Combine(dir, "prob_emit.json"),
                    "{\"B\": {}, \"E\": {}, \"M\": {}, \"S\": {}}",
                    Utf8NoBom);

                _resolvedDir = dir;
                return _resolvedDir;
            }
        }
    }
}

using System;
using System.IO;
using System.Linq;
using System.Text;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Resolves a single consistent Jieba resource directory for all self-contained Chinese G2P tests
    /// in the test process. JiebaNet stores <c>ConfigManager.ConfigFileBaseDir</c>, <c>WordDictionary</c>,
    /// and POS HMM tables in process-wide statics, so parallel test classes must not point it at
    /// incompatible minimal dictionaries.
    /// </summary>
    internal static class TestJiebaResources
    {
        private static readonly object InitLock = new();
        private static readonly Encoding Utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        private static string? _resolvedDir;

        public static string ResolveDir()
        {
            lock (InitLock)
            {
                if (_resolvedDir != null && Directory.Exists(_resolvedDir))
                    return _resolvedDir;

                string projectDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));
                string repoJieba = Path.Combine(projectDir, "resources", "shared", "g2p", "dicts", "chinese", "jieba");
                if (IsValidJiebaDir(repoJieba))
                {
                    _resolvedDir = repoJieba;
                    return _resolvedDir;
                }

                string nugetRoot = Environment.GetEnvironmentVariable("NUGET_PACKAGES")
                    ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".nuget", "packages");
                string jiebaPkgRoot = Path.Combine(nugetRoot, "jieba.net");
                if (Directory.Exists(jiebaPkgRoot))
                {
                    foreach (var verDir in Directory.GetDirectories(jiebaPkgRoot).OrderByDescending(d => d, StringComparer.Ordinal))
                    {
                        string resDir = Path.Combine(verDir, "Resources");
                        if (IsValidJiebaDir(resDir))
                        {
                            _resolvedDir = resDir;
                            return _resolvedDir;
                        }
                    }
                }

                string minimalDir = Path.Combine(Path.GetTempPath(), $"astratts_test_jieba_{Environment.ProcessId}");
                Directory.CreateDirectory(minimalDir);
                File.WriteAllLines(Path.Combine(minimalDir, "dict.txt"), new[]
                {
                    "土地 100 n", "获得 100 v", "金额 100 n", "网吧 100 n", "哈哈 100 o", "落地 100 v",
                    "一三八 100 m", "一二三 100 m", "一百 100 m", "一万 100 m", "三个 100 m",
                    "不 100 d", "去 100 v", "不去 100 v", "重要 100 a", "我 100 r", "很 100 d", "好 100 a",
                    "银行 100 n", "今天 100 t", "天气 100 n", "真好 100 a", "我们 100 r", "吃 100 v",
                    "吧 100 y", "了 100 u", "漂亮 100 a", "東 100 n", "京 100 n",
                    "你好 100 l", "世界 100 n", "你 50 r", "世 50 n", "界 50 n",
                }, Utf8NoBom);
                File.WriteAllText(Path.Combine(minimalDir, "prob_trans.json"), "{\"B\":{\"E\":0,\"M\":0},\"E\":{\"B\":0,\"S\":0},\"M\":{\"E\":0,\"M\":0},\"S\":{\"B\":0,\"S\":0}}", Utf8NoBom);
                File.WriteAllText(Path.Combine(minimalDir, "prob_emit.json"), "{\"B\":{},\"E\":{},\"M\":{},\"S\":{}}", Utf8NoBom);
                File.WriteAllText(Path.Combine(minimalDir, "pos_prob_start.json"), "{\"S-n\":0}", Utf8NoBom);
                File.WriteAllText(Path.Combine(minimalDir, "pos_prob_trans.json"), "{\"S-n\":{\"S-n\":0}}", Utf8NoBom);
                File.WriteAllText(Path.Combine(minimalDir, "pos_prob_emit.json"), "{\"S-n\":{}}", Utf8NoBom);
                File.WriteAllText(Path.Combine(minimalDir, "char_state_tab.json"), "{}", Utf8NoBom);

                _resolvedDir = minimalDir;
                return _resolvedDir;
            }
        }

        private static bool IsValidJiebaDir(string dir)
        {
            return Directory.Exists(dir)
                && File.Exists(Path.Combine(dir, "dict.txt"))
                && File.Exists(Path.Combine(dir, "pos_prob_start.json"));
        }
    }
}

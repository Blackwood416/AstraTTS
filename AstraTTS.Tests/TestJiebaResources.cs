using System;
using System.IO;
using System.Linq;
using System.Text;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Resolves a single process-wide Jieba dictionary directory for self-contained tests.
    /// Jieba.NET stores <c>ConfigManager.ConfigFileBaseDir</c> and <c>WordDictionary.Instance</c>
    /// in process-wide statics, so test classes that run concurrently in the same xUnit process
    /// must agree on the same dictionary directory rather than racing with incompatible stub dicts.
    /// </summary>
    internal static class TestJiebaResources
    {
        private static readonly object InitLock = new();
        private static string? _resolvedDir;

        public static string ResolveDictDir() => ResolveJiebaDir();
        public static string ResolveDir() => ResolveJiebaDir();

        public static string ResolveJiebaDir()
        {
            lock (InitLock)
            {
                if (_resolvedDir != null && Directory.Exists(_resolvedDir))
                    return _resolvedDir;

                string? sharedEnv = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR");
                if (!string.IsNullOrWhiteSpace(sharedEnv))
                {
                    string envJieba = Path.Combine(
                        Path.GetFullPath(sharedEnv), "g2p", "dicts", "chinese", "jieba");
                    if (Directory.Exists(envJieba) && File.Exists(Path.Combine(envJieba, "pos_prob_start.json")))
                    {
                        _resolvedDir = envJieba;
                        return _resolvedDir;
                    }
                }

                string projectDir = Path.GetFullPath(
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));
                string repoJieba = Path.Combine(
                    projectDir, "resources", "shared", "g2p", "dicts", "chinese", "jieba");
                if (Directory.Exists(repoJieba) && File.Exists(Path.Combine(repoJieba, "pos_prob_start.json")))
                {
                    _resolvedDir = repoJieba;
                    return _resolvedDir;
                }

                string nugetRoot = Environment.GetEnvironmentVariable("NUGET_PACKAGES")
                    ?? Path.Combine(
                        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                        ".nuget",
                        "packages");
                string jiebaPkgRoot = Path.Combine(nugetRoot, "jieba.net");
                if (Directory.Exists(jiebaPkgRoot))
                {
                    foreach (var verDir in Directory.GetDirectories(jiebaPkgRoot).OrderByDescending(d => d))
                    {
                        string resDir = Path.Combine(verDir, "Resources");
                        if (File.Exists(Path.Combine(resDir, "pos_prob_start.json")))
                        {
                            _resolvedDir = resDir;
                            return _resolvedDir;
                        }
                    }
                }

                // Process-scoped minimal jieba dictionary fallback containing the union of words
                // needed by self-contained ChineseG2P, MixedLanguageRoutingAndBert, AudioBoundaryStitcher,
                // ReferenceG2PPreprocessor, V1 parity, and V2 chunking tests.
                string dir = Path.Combine(Path.GetTempPath(), $"astratts_test_jieba_{Environment.ProcessId}");
                Directory.CreateDirectory(dir);

                File.WriteAllLines(Path.Combine(dir, "dict.txt"), new[]
                {
                    "土地 100 n", "获得 100 v", "金额 100 n", "网吧 100 n", "哈哈 100 o", "落地 100 v",
                    "一三八 100 m", "一二三 100 m", "一百 100 m", "一万 100 m", "三个 100 m",
                    "不 100 d", "去 100 v", "不去 100 v", "重要 100 a", "我 100 r", "很 100 d", "好 100 a",
                    "你 100 r", "你好 100 n", "世 100 n", "界 100 n", "世界 100 n",
                    "测试 100 n", "中文 100 n", "他说 100 v",
                    "一 100 m", "二 100 m", "三 100 m",
                    "银行 100 n",
                    "今天 100 t", "天气 100 n", "真好 100 a", "我们 100 r", "吃 100 v",
                    "吧 100 y", "了 100 u", "漂亮 100 a", "東 100 n", "京 100 n",
                }, Encoding.UTF8);

                File.WriteAllText(Path.Combine(dir, "pos_prob_start.json"), "{\"S-n\": -1.0}", Encoding.UTF8);
                File.WriteAllText(Path.Combine(dir, "pos_prob_trans.json"), "{\"S-n\": {\"S-n\": -1.0}}", Encoding.UTF8);
                File.WriteAllText(Path.Combine(dir, "pos_prob_emit.json"), "{\"S-n\": {\"今\": -1.0}}", Encoding.UTF8);
                File.WriteAllText(Path.Combine(dir, "char_state_tab.json"), "{}", Encoding.UTF8);
                File.WriteAllText(
                    Path.Combine(dir, "prob_trans.json"),
                    "{\"B\": {\"E\": -0.5, \"M\": -0.5}, \"E\": {\"B\": -0.5, \"S\": -0.5}, \"M\": {\"E\": -0.5, \"M\": -0.5}, \"S\": {\"B\": -0.5, \"S\": -0.5}}",
                    Encoding.UTF8);
                File.WriteAllText(
                    Path.Combine(dir, "prob_emit.json"),
                    "{\"B\": {}, \"E\": {}, \"M\": {}, \"S\": {}}",
                    Encoding.UTF8);

                _resolvedDir = dir;
                return _resolvedDir;
            }
        }
    }
}

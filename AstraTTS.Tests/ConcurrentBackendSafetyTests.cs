using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// 共享 CPU CFM 后端 per-call workspace 与共享 G2P 前端锁的并发安全测试。
    /// 结构测试不依赖模型权重；真实权重并发/一致性测试通过 ASTRATTS_V5_MODELS 开启，
    /// G2P 并发测试通过 ASTRATTS_SHARED_DIR 或仓库 resources/shared 提供词典。
    /// </summary>
    public class ConcurrentBackendSafetyTests
    {
        private static readonly string ProjectDir =
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            field.SetValue(target, value);
        }

        private static T GetPrivateField<T>(object target, string name)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            return (T)field.GetValue(target)!;
        }

        private static string? ResolveV5ModelsDir()
        {
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_V5_MODELS");
            if (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env)) return env;
            string fallback = Path.Combine(ProjectDir, "resources", "models_v2", "v5opt");
            return Directory.Exists(fallback) ? fallback : null;
        }

        private static string? ResolveSharedDir()
        {
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR");
            if (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env)) return env;
            string fallback = Path.Combine(ProjectDir, "resources", "shared");
            return Directory.Exists(fallback) ? fallback : null;
        }

        private static float[] Rand(int n, int seed)
        {
            var rng = new Random(seed);
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
            return a;
        }

        private static double AssertClose(float[] expected, float[] actual, string label, float tolerance = 1e-6f)
        {
            Assert.Equal(expected.Length, actual.Length);
            double maxAbs = 0;
            int differing = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"{label}: non-finite at {i}");
                double d = Math.Abs((double)actual[i] - expected[i]);
                if (d > 0)
                {
                    differing++;
                    if (d > maxAbs) maxAbs = d;
                }
            }
            Console.WriteLine($"[ConcurrentBackend] {label}: len={expected.Length} differing={differing} maxAbs={maxAbs:E3}");
            Assert.True(maxAbs <= tolerance, $"{label}: maxAbs={maxAbs:E3} exceeds tolerance {tolerance:E3}");
            return maxAbs;
        }

        [Fact]
        public void CfmBackends_UsePerCallWorkspacePoolWithoutInstanceLock()
        {
            foreach (var type in new[] { typeof(SafetensorsV5CfmStep), typeof(SafetensorsV5CfmCondition) })
            {
                Assert.Null(type.GetField("_sync", BindingFlags.Instance | BindingFlags.NonPublic));
                Assert.Null(type.GetField("_workspace", BindingFlags.Instance | BindingFlags.NonPublic));
                Assert.Null(type.GetField("_attnWorkspace", BindingFlags.Instance | BindingFlags.NonPublic));
                Assert.Null(type.GetField("_wsFrames", BindingFlags.Instance | BindingFlags.NonPublic));
                Assert.Null(type.GetField("_wsX", BindingFlags.Instance | BindingFlags.NonPublic));

                var poolField = type.GetField("_workspacePool", BindingFlags.Instance | BindingFlags.NonPublic);
                Assert.NotNull(poolField);
                Assert.True(poolField!.FieldType.IsGenericType, $"{type.Name}._workspacePool 应为泛型 ConcurrentBag");
                Assert.Equal(typeof(ConcurrentBag<>), poolField.FieldType.GetGenericTypeDefinition());
            }
        }

        [SkippableFact]
        public void CfmBackends_CapPooledWorkspaces()
        {
            string? modelsDir = ResolveV5ModelsDir();
            string stepPath = modelsDir == null ? "" : Path.Combine(modelsDir, "cfm_step.safetensors");
            string condPath = modelsDir == null ? "" : Path.Combine(modelsDir, "cfm_cond.safetensors");
            Skip.If(modelsDir == null || !File.Exists(stepPath) || !File.Exists(condPath), "cfm weights unavailable");

            var step = SafetensorsV5CfmStep.Load(stepPath);
            for (int i = 0; i < 20; i++) step.Warmup(2);
            Assert.InRange(step.PooledWorkspaceCount, 1, SafetensorsV5CfmStep.MaxPooledWorkspaces);

            var cond = SafetensorsV5CfmCondition.Load(condPath);
            for (int i = 0; i < 20; i++) cond.Warmup(2);
            Assert.InRange(cond.PooledWorkspaceCount, 1, SafetensorsV5CfmCondition.MaxPooledWorkspaces);
        }

        [Fact]
        public void ShareResourcesFrom_SharesFrontendProcessLock()
        {
            var template = new TtsEngineV2();
            var follower = new TtsEngineV2();
            try
            {
                SetPrivateField(template, "_config", new TTSConfig());
                follower.ShareResourcesFrom(template);

                Assert.Same(
                    GetPrivateField<object>(template, "_frontendProcessLock"),
                    GetPrivateField<object>(follower, "_frontendProcessLock"));
            }
            finally
            {
                follower.Dispose();
                template.Dispose();
            }
        }

        private sealed class StepCase
        {
            public required int Frames;
            public required float Time;
            public required float[] X;
            public required float[] Cond;
        }

        [SkippableFact]
        public void CfmStep_ConcurrentCalls_MatchSerialBaseline()
        {
            string? modelsDir = ResolveV5ModelsDir();
            string path = modelsDir == null ? "" : Path.Combine(modelsDir, "cfm_step.safetensors");
            Skip.If(modelsDir == null || !File.Exists(path), "cfm_step weights unavailable");

            var step = SafetensorsV5CfmStep.Load(path);
            step.Warmup(73);

            var cases = new[]
            {
                new StepCase { Frames = 37, Time = 0.25f, X = Rand(100 * 37, 11), Cond = Rand(37 * 1024, 12) },
                new StepCase { Frames = 73, Time = 0.60f, X = Rand(100 * 73, 21), Cond = Rand(73 * 1024, 22) },
            };
            var baseline = new float[cases.Length][];
            for (int i = 0; i < cases.Length; i++)
                baseline[i] = step.Step(cases[i].X, cases[i].Frames, cases[i].Time, cases[i].Cond);

            const int workers = 3;
            const int iterations = 2;
            var results = new ConcurrentBag<(int CaseIndex, float[] Velocity)>();
            var tasks = Enumerable.Range(0, workers).Select(w => Task.Run(() =>
            {
                for (int iter = 0; iter < iterations; iter++)
                {
                    for (int k = 0; k < cases.Length; k++)
                    {
                        int idx = (k + w) % cases.Length;
                        var vel = step.Step(cases[idx].X, cases[idx].Frames, cases[idx].Time, cases[idx].Cond);
                        results.Add((idx, vel));
                    }
                }
            })).ToArray();
            // Warmup 与并发 Step 同时执行，验证 ConcurrentBag 租用/归还/预热无竞争。
            var warmTask = Task.Run(() =>
            {
                for (int i = 0; i < 2; i++)
                {
                    step.Warmup(37);
                    step.Warmup(73);
                }
            });

            Task.WaitAll(tasks.Append(warmTask).ToArray());

            Assert.Equal(workers * iterations * cases.Length, results.Count);
            foreach (var (caseIndex, velocity) in results)
                AssertClose(baseline[caseIndex], velocity, $"cfm_step case {caseIndex} T={cases[caseIndex].Frames}");
        }

        private sealed class ConditionCase
        {
            public required int Frames;
            public required float[] PromptX;
            public required float[] Condition;
        }

        [SkippableFact]
        public void CfmCondition_ConcurrentCalls_MatchSerialBaseline()
        {
            string? modelsDir = ResolveV5ModelsDir();
            string path = modelsDir == null ? "" : Path.Combine(modelsDir, "cfm_cond.safetensors");
            Skip.If(modelsDir == null || !File.Exists(path), "cfm_cond weights unavailable");

            var cond = SafetensorsV5CfmCondition.Load(path);
            cond.Warmup(73);

            var cases = new[]
            {
                new ConditionCase { Frames = 37, PromptX = Rand(100 * 37, 31), Condition = Rand(37 * 512, 32) },
                new ConditionCase { Frames = 73, PromptX = Rand(100 * 73, 41), Condition = Rand(73 * 512, 42) },
            };
            var baseline = new (float[] Static, float[] NegativeStatic)[cases.Length];
            for (int i = 0; i < cases.Length; i++)
                baseline[i] = cond.Compute(cases[i].PromptX, cases[i].Frames, cases[i].Condition);

            const int workers = 3;
            const int iterations = 2;
            var results = new ConcurrentBag<(int CaseIndex, float[] Static, float[] NegativeStatic)>();
            var tasks = Enumerable.Range(0, workers).Select(w => Task.Run(() =>
            {
                for (int iter = 0; iter < iterations; iter++)
                {
                    for (int k = 0; k < cases.Length; k++)
                    {
                        int idx = (k + w) % cases.Length;
                        var (stat, neg) = cond.Compute(cases[idx].PromptX, cases[idx].Frames, cases[idx].Condition);
                        results.Add((idx, stat, neg));
                    }
                }
            })).ToArray();
            var warmTask = Task.Run(() =>
            {
                for (int i = 0; i < 2; i++)
                {
                    cond.Warmup(37);
                    cond.Warmup(73);
                }
            });

            Task.WaitAll(tasks.Append(warmTask).ToArray());

            Assert.Equal(workers * iterations * cases.Length, results.Count);
            foreach (var (caseIndex, stat, neg) in results)
            {
                AssertClose(baseline[caseIndex].Static, stat, $"cfm_cond static case {caseIndex} T={cases[caseIndex].Frames}");
                AssertClose(baseline[caseIndex].NegativeStatic, neg, $"cfm_cond negative case {caseIndex} T={cases[caseIndex].Frames}");
            }
        }

        private static readonly string[] SharedG2PTexts =
        {
            "你好，今天天气怎么样？",
            "Hello world, 这是一个 mixed language 测试 123。",
            "小明和小红在公园里玩，They are happy!",
            "一二三四五六七八九十，北京市朝阳区。",
        };

        [SkippableFact]
        public void SharedG2P_ConcurrentProcessFrontend_MatchesSerialBaseline()
        {
            string? sharedDir = ResolveSharedDir();
            string dictDir = sharedDir == null ? "" : Path.Combine(sharedDir, "g2p", "dicts", "chinese");
            string vocab = Path.Combine(dictDir, "opencpop-strict.txt");
            string dict = Path.Combine(dictDir, "mandarin_pinyin.dict");
            string poly = Path.Combine(dictDir, "polyphonic.json");
            string jieba = Path.Combine(dictDir, "jieba");
            string cmu = sharedDir == null ? "" : Path.Combine(sharedDir, "g2p", "dicts", "english", "cmudict.dict");
            string special = sharedDir == null ? "" : Path.Combine(sharedDir, "g2p", "dicts", "english", "en_special_words.txt");
            string g2pBase = sharedDir == null ? "" : Path.Combine(sharedDir, "g2p", "models", "english");
            string posDir = Path.Combine(g2pBase, "taggers", "averaged_perceptron_tagger_eng");
            string segDir = Path.Combine(g2pBase, "wordsegment");
            string g2pModel = Path.Combine(g2pBase, "checkpoint20.npz");
            string jpDictDir = sharedDir == null ? "" : Path.Combine(sharedDir, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");

            Skip.If(sharedDir == null || !File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) ||
                    !Directory.Exists(jieba) || !File.Exists(cmu) || !File.Exists(special) ||
                    !Directory.Exists(posDir) || !Directory.Exists(segDir),
                "shared G2P resources unavailable");

            JapaneseG2P? japanese = Directory.Exists(jpDictDir) ? new JapaneseG2P(jpDictDir) : null;
            var template = new TtsEngineV2();
            var follower = new TtsEngineV2();
            try
            {
                var chinese = new ChineseG2P(vocab, dict, "", poly, jieba);
                var english = new EnglishG2P(cmu, File.Exists(g2pModel) ? g2pModel : null, null, posDir, segDir, special);
                var mixed = new MixedLanguageG2P(chinese, english, japanese, new[] { "zh", "en", "ja" });

                SetPrivateField(template, "_config", new TTSConfig { DebugMode = false });
                SetPrivateField(template, "_chineseG2p", chinese);
                SetPrivateField(template, "_englishG2p", english);
                SetPrivateField(template, "_japaneseG2p", japanese);
                SetPrivateField(template, "_mixedG2p", mixed);
                follower.ShareResourcesFrom(template);

                var method = typeof(TtsEngineV2).GetMethod("ProcessFrontend", BindingFlags.Instance | BindingFlags.NonPublic)
                    ?? throw new InvalidOperationException("找不到 ProcessFrontend");
                (G2PResult Res, long[] PhoneIds, float[,] Bert) Invoke(TtsEngineV2 engine, string text)
                {
                    var result = method.Invoke(engine, new object?[] { text, new TtsOptions(), null });
                    return ((G2PResult, long[], float[,]))result!;
                }

                var baseline = SharedG2PTexts.Select(t => Invoke(template, t)).ToArray();

                const int workers = 4;
                const int iterations = 3;
                var results = new ConcurrentBag<(int TextIndex, G2PResult Res, long[] PhoneIds)>();
                var tasks = Enumerable.Range(0, workers).Select(w => Task.Run(() =>
                {
                    var engine = w % 2 == 0 ? template : follower;
                    for (int iter = 0; iter < iterations; iter++)
                    {
                        for (int k = 0; k < SharedG2PTexts.Length; k++)
                        {
                            int idx = (k + w) % SharedG2PTexts.Length;
                            var (res, ids, _) = Invoke(engine, SharedG2PTexts[idx]);
                            results.Add((idx, res, ids));
                        }
                    }
                })).ToArray();

                Task.WaitAll(tasks);

                Assert.Equal(workers * iterations * SharedG2PTexts.Length, results.Count);
                foreach (var (idx, res, ids) in results)
                {
                    var expected = baseline[idx];
                    Assert.Equal(expected.Res.NormalizedText, res.NormalizedText);
                    Assert.Equal(expected.Res.Phones.ToArray(), res.Phones.ToArray());
                    Assert.Equal(expected.Res.Word2Ph, res.Word2Ph);
                    Assert.Equal(expected.PhoneIds, ids);
                }
            }
            finally
            {
                follower.Dispose();
                template.Dispose();
                japanese?.Dispose();
            }
        }
    }
}

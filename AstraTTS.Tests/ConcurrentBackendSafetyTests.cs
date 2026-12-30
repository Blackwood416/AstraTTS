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
    [Collection("SyntheticSafetensors")]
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
            string sharedDir = G2PTestResources.ResolveSharedDir();
            string dictDir = Path.Combine(sharedDir, "g2p", "dicts", "chinese");
            string vocab = Path.Combine(dictDir, "opencpop-strict.txt");
            string dict = Path.Combine(dictDir, "mandarin_pinyin.dict");
            string poly = Path.Combine(dictDir, "polyphonic.json");
            string jieba = Path.Combine(dictDir, "jieba");
            string cmu = Path.Combine(sharedDir, "g2p", "dicts", "english", "cmudict.dict");
            string special = Path.Combine(sharedDir, "g2p", "dicts", "english", "en_special_words.txt");
            string g2pBase = Path.Combine(sharedDir, "g2p", "models", "english");
            string posDir = Path.Combine(g2pBase, "taggers", "averaged_perceptron_tagger_eng");
            string segDir = Path.Combine(g2pBase, "wordsegment");
            string? g2pModel = G2PTestResources.ResolveNeuralG2PModelPath(sharedDir);
            string jpDictDir = Path.Combine(sharedDir, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");

            G2PTestResources.RequireOrSkip(
                !Directory.Exists(sharedDir) || !File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) ||
                !Directory.Exists(jieba) || !File.Exists(cmu) || !File.Exists(special) ||
                !Directory.Exists(posDir) || !Directory.Exists(segDir),
                "shared G2P resources unavailable (resources/shared/g2p)");

            JapaneseG2P? japanese = Directory.Exists(jpDictDir) ? new JapaneseG2P(jpDictDir) : null;
            var template = new TtsEngineV2();
            var follower = new TtsEngineV2();
            try
            {
                var chinese = new ChineseG2P(vocab, dict, "", poly, jieba);
                var english = new EnglishG2P(cmu, g2pModel, null, posDir, segDir, special);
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

        private static Dictionary<string, SafeTensor> BuildSyntheticGptStepInt8Tensors()
        {
            const int layers = 24, hidden = 512, ffn = 2048;
            static float[] RandScale(int n, int seed, float scale)
            {
                var rng = new Random(seed);
                var a = new float[n];
                for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
                return a;
            }
            static sbyte[] RandI8(int n, int seed)
            {
                var rng = new Random(seed);
                var a = new sbyte[n];
                for (int i = 0; i < n; i++) a[i] = (sbyte)rng.Next(-64, 65);
                return a;
            }

            var t = new Dictionary<string, SafeTensor>(389);
            void AddF32(string name, int[] shape, float[] data) => t[name] = new SafeTensor(name, shape, data);
            void AddQuant(string prefix, int outDim, int inDim, sbyte[] w, float[] scale)
            {
                t[prefix + ".weight"] = new SafeTensor(prefix + ".weight", new[] { outDim, inDim }, Array.Empty<float>(), w);
                t[prefix + ".scale"] = new SafeTensor(prefix + ".scale", new[] { outDim }, scale);
            }

            AddF32("position_table", new[] { 4000, hidden }, RandScale(4000 * hidden, 21, 0.05f));
            AddF32("audio_alpha", new[] { 1 }, new[] { 0.5f });
            AddF32("audio_embedding", new[] { 1025, hidden }, RandScale(1025 * hidden, 22, 0.05f));
            AddQuant("predict", 1025, hidden, RandI8(1025 * hidden, 23), RandScale(1025, 24, 0.01f));

            var inProjW = RandI8(3 * hidden * hidden, 30);
            var inProjS = RandScale(3 * hidden, 31, 0.01f);
            var inProjB = RandScale(3 * hidden, 32, 0.05f);
            var outProjW = RandI8(hidden * hidden, 33);
            var outProjS = RandScale(hidden, 34, 0.01f);
            var outProjB = RandScale(hidden, 35, 0.05f);
            var lin1W = RandI8(ffn * hidden, 36);
            var lin1S = RandScale(ffn, 37, 0.01f);
            var lin1B = RandScale(ffn, 38, 0.05f);
            var lin2W = RandI8(hidden * ffn, 39);
            var lin2S = RandScale(hidden, 40, 0.01f);
            var lin2B = RandScale(hidden, 41, 0.05f);
            var normW = Enumerable.Repeat(1f, hidden).ToArray();
            var normB = new float[hidden];

            for (int n = 0; n < layers; n++)
            {
                string p = $"layers.{n}.";
                AddQuant(p + "in_proj", 3 * hidden, hidden, inProjW, inProjS);
                AddF32(p + "in_proj.bias", new[] { 3 * hidden }, inProjB);
                AddQuant(p + "out_proj", hidden, hidden, outProjW, outProjS);
                AddF32(p + "out_proj.bias", new[] { hidden }, outProjB);
                AddQuant(p + "linear1", ffn, hidden, lin1W, lin1S);
                AddF32(p + "linear1.bias", new[] { ffn }, lin1B);
                AddQuant(p + "linear2", hidden, ffn, lin2W, lin2S);
                AddF32(p + "linear2.bias", new[] { hidden }, lin2B);
                AddF32(p + "norm1.weight", new[] { hidden }, normW);
                AddF32(p + "norm1.bias", new[] { hidden }, normB);
                AddF32(p + "norm2.weight", new[] { hidden }, normW);
                AddF32(p + "norm2.bias", new[] { hidden }, normB);
            }
            return t;
        }

        private static Dictionary<string, SafeTensor> BuildSyntheticGptStepF32Tensors()
        {
            const int layers = 24, hidden = 512, ffn = 2048;
            static float[] RandScale(int n, int seed, float scale)
            {
                var rng = new Random(seed);
                var a = new float[n];
                for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
                return a;
            }

            var t = new Dictionary<string, SafeTensor>(292);
            void Add(string name, int[] shape, float[] data) => t[name] = new SafeTensor(name, shape, data);

            Add("position_table", new[] { 4000, hidden }, RandScale(4000 * hidden, 51, 0.05f));
            Add("audio_alpha", new[] { 1 }, new[] { 0.5f });
            Add("audio_embedding", new[] { 1025, hidden }, RandScale(1025 * hidden, 52, 0.05f));
            Add("predict.weight", new[] { 1025, hidden }, RandScale(1025 * hidden, 53, 0.05f));

            var inProjW = RandScale(3 * hidden * hidden, 60, 0.05f);
            var inProjB = RandScale(3 * hidden, 61, 0.05f);
            var outProjW = RandScale(hidden * hidden, 62, 0.05f);
            var outProjB = RandScale(hidden, 63, 0.05f);
            var lin1W = RandScale(ffn * hidden, 64, 0.05f);
            var lin1B = RandScale(ffn, 65, 0.05f);
            var lin2W = RandScale(hidden * ffn, 66, 0.05f);
            var lin2B = RandScale(hidden, 67, 0.05f);
            var normW = Enumerable.Repeat(1f, hidden).ToArray();
            var normB = new float[hidden];

            for (int n = 0; n < layers; n++)
            {
                string p = $"layers.{n}.";
                Add(p + "in_proj.weight", new[] { 3 * hidden, hidden }, inProjW);
                Add(p + "in_proj.bias", new[] { 3 * hidden }, inProjB);
                Add(p + "out_proj.weight", new[] { hidden, hidden }, outProjW);
                Add(p + "out_proj.bias", new[] { hidden }, outProjB);
                Add(p + "linear1.weight", new[] { ffn, hidden }, lin1W);
                Add(p + "linear1.bias", new[] { ffn }, lin1B);
                Add(p + "linear2.weight", new[] { hidden, ffn }, lin2W);
                Add(p + "linear2.bias", new[] { hidden }, lin2B);
                Add(p + "norm1.weight", new[] { hidden }, normW);
                Add(p + "norm1.bias", new[] { hidden }, normB);
                Add(p + "norm2.weight", new[] { hidden }, normW);
                Add(p + "norm2.bias", new[] { hidden }, normB);
            }
            return t;
        }

        private static (float[] KCache, float[] VCache) MakePopulatedKvCache(int validRows, int seed)
        {
            const int layers = 24, cacheSeq = 1024, hidden = 512;
            var k = new float[layers * cacheSeq * hidden];
            var v = new float[layers * cacheSeq * hidden];
            var rng = new Random(seed);
            for (int layer = 0; layer < layers; layer++)
            {
                int layerBase = layer * cacheSeq * hidden;
                for (int r = 0; r < validRows; r++)
                {
                    int rowBase = layerBase + r * hidden;
                    for (int c = 0; c < hidden; c++)
                    {
                        k[rowBase + c] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.1f;
                        v[rowBase + c] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.1f;
                    }
                }
            }
            return (k, v);
        }

        [Fact]
        public async Task SafetensorsGptStep_RespectsNativeBlasThreadCap_DuringConcurrentExecutionWithoutDrift()
        {
            NativeBlas.Initialize();
            var tensors = BuildSyntheticGptStepInt8Tensors();
            using var single = new SafetensorsGptStep(tensors, batchSize: 1);
            using var batched = new SafetensorsGptStep(tensors, batchSize: 4);

            var (k0, v0) = MakePopulatedKvCache(16, 301);
            var (k1, v1) = MakePopulatedKvCache(24, 302);

            var base0 = single.Step(12, k0, v0, 6, 10, 0);
            var base1 = single.Step(27, k1, v1, 8, 16, 0);

            // Verify single-slot respects thread caps of 1 and 2 and restores cleanly to full pool size.
            using (NativeBlas.BeginThreadCap(1))
            {
                var out0 = single.Step(12, k0, v0, 6, 10, 0);
                Assert.Equal(1, single.LastStepThreads);
                Assert.Equal(base0.TopkIndices, out0.TopkIndices);
                AssertClose(base0.TopkValues, out0.TopkValues, "gpt_step int8 cap=1 topk", 1e-6f);
                AssertClose(base0.KNew, out0.KNew, "gpt_step int8 cap=1 kNew", 1e-6f);
                AssertClose(base0.VNew, out0.VNew, "gpt_step int8 cap=1 vNew", 1e-6f);
            }

            using (NativeBlas.BeginThreadCap(2))
            {
                var out1 = single.Step(27, k1, v1, 8, 16, 0);
                Assert.Equal(Math.Min(single.StepThreads, Math.Min(NativeBlas.ConfiguredThreads, 2)), single.LastStepThreads);
                Assert.Equal(base1.TopkIndices, out1.TopkIndices);
                AssertClose(base1.TopkValues, out1.TopkValues, "gpt_step int8 cap=2 topk", 1e-6f);
            }

            // Concurrent capped calls on both single and batched backends must not deadlock or drift.
            // Use LongRunning threads so synchronous blocking batched.Step calls do not starve the
            // shared .NET ThreadPool during parallel xUnit execution on 4-vCPU runners.
            var caps = new[] { 1, 2, 1, 2 };
            var tasks = Enumerable.Range(0, 4).Select(w => Task.Factory.StartNew(() =>
            {
                using var _ = NativeBlas.BeginThreadCap(caps[w]);
                for (int iter = 0; iter < 3; iter++)
                {
                    bool first = (w + iter) % 2 == 0;
                    var res = first
                        ? batched.Step(12, k0, v0, 6, 10, 0)
                        : batched.Step(27, k1, v1, 8, 16, 0);
                    Assert.InRange(batched.LastStepThreads, 1, Math.Min(batched.StepThreads, 2));
                    var expected = first ? base0 : base1;
                    Assert.Equal(expected.TopkIndices, res.TopkIndices);
                    AssertClose(expected.TopkValues, res.TopkValues, $"gpt_step int8 concurrent w={w} iter={iter}", 1e-6f);
                    AssertClose(expected.KNew, res.KNew, $"gpt_step int8 concurrent kNew w={w} iter={iter}", 1e-6f);
                    AssertClose(expected.VNew, res.VNew, $"gpt_step int8 concurrent vNew w={w} iter={iter}", 1e-6f);
                }
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();

            await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(30));

            // After caps exit, uncapped call uses full pool threads again.
            var after = single.Step(12, k0, v0, 6, 10, 0);
            Assert.Equal(Math.Min(single.StepThreads, NativeBlas.Threads), single.LastStepThreads);
            Assert.Equal(base0.TopkIndices, after.TopkIndices);
        }

        [Fact]
        public async Task SafetensorsGptStepF32_RespectsNativeBlasThreadCap_DuringConcurrentExecutionWithoutDrift()
        {
            NativeBlas.Initialize();
            var tensors = BuildSyntheticGptStepF32Tensors();
            using var single = new SafetensorsGptStepF32(tensors, gptStepBatchSize: 1);
            using var batched = new SafetensorsGptStepF32(tensors, gptStepBatchSize: 4);

            var (k0, v0) = MakePopulatedKvCache(16, 401);
            var (k1, v1) = MakePopulatedKvCache(72, 402); // >= 64 exercises parallel QK/PV reduction paths

            var base0 = single.Step(14, k0, v0, 6, 10, 0);
            var base1 = single.Step(29, k1, v1, 32, 40, 0);

            using (NativeBlas.BeginThreadCap(1))
            {
                var out0 = single.Step(14, k0, v0, 6, 10, 0);
                Assert.Equal(1, single.LastStepThreads);
                Assert.Equal(base0.TopkIndices, out0.TopkIndices);
                AssertClose(base0.TopkValues, out0.TopkValues, "gpt_step f32 cap=1 short topk", 1e-5f);

                var out1 = single.Step(29, k1, v1, 32, 40, 0);
                Assert.Equal(1, single.LastStepThreads);
                Assert.Equal(base1.TopkIndices, out1.TopkIndices);
                AssertClose(base1.TopkValues, out1.TopkValues, "gpt_step f32 cap=1 long topk", 1e-5f);
                AssertClose(base1.KNew, out1.KNew, "gpt_step f32 cap=1 long kNew", 1e-5f);
                AssertClose(base1.VNew, out1.VNew, "gpt_step f32 cap=1 long vNew", 1e-5f);
            }

            using (NativeBlas.BeginThreadCap(2))
            {
                var out1 = single.Step(29, k1, v1, 32, 40, 0);
                Assert.Equal(Math.Min(single.StepThreads, Math.Min(NativeBlas.ConfiguredThreads, 2)), single.LastStepThreads);
                Assert.Equal(base1.TopkIndices, out1.TopkIndices);
                AssertClose(base1.TopkValues, out1.TopkValues, "gpt_step f32 cap=2 long topk", 1e-5f);
            }

            var caps = new[] { 1, 2, 1, 2 };
            var tasks = Enumerable.Range(0, 4).Select(w => Task.Factory.StartNew(() =>
            {
                using var _ = NativeBlas.BeginThreadCap(caps[w]);
                for (int iter = 0; iter < 3; iter++)
                {
                    bool first = (w + iter) % 2 == 0;
                    var res = first
                        ? batched.Step(14, k0, v0, 6, 10, 0)
                        : batched.Step(29, k1, v1, 32, 40, 0);
                    Assert.InRange(batched.LastStepThreads, 1, Math.Min(batched.StepThreads, 2));
                    var expected = first ? base0 : base1;
                    Assert.Equal(expected.TopkIndices, res.TopkIndices);
                    AssertClose(expected.TopkValues, res.TopkValues, $"gpt_step f32 concurrent w={w} iter={iter}", 1e-5f);
                    AssertClose(expected.KNew, res.KNew, $"gpt_step f32 concurrent kNew w={w} iter={iter}", 1e-5f);
                    AssertClose(expected.VNew, res.VNew, $"gpt_step f32 concurrent vNew w={w} iter={iter}", 1e-5f);
                }
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();

            await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(30));

            var after = single.Step(14, k0, v0, 6, 10, 0);
            Assert.Equal(Math.Min(single.StepThreads, NativeBlas.Threads), single.LastStepThreads);
            Assert.Equal(base0.TopkIndices, after.TopkIndices);
        }
    }
}

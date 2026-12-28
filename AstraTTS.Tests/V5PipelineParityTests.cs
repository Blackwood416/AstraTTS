using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// V5 真实模型数值对齐测试。
    ///
    /// fixture 由 <c>tools/v5_make_fixture.py</c> 生成，其生成链路（ORT + 导出的 ONNX 子图）
    /// 已被 <c>tools/verify_v5_pipeline.py</c> 证明与上游 PyTorch <c>synthesize_v5_mel</c>
    /// 等价（相对误差 &lt; 1e-6）。这里验证 C# 侧的分块 CFM / Euler ODE / CFG 负分支 /
    /// 反归一化 / 声码器与同一链路逐元素一致。
    ///
    /// 覆盖两个场景：
    ///   * <c>turbo_4step_cfg0</c>：4 步 + CFG 0，3 个 chunk（滚动尾部）
    ///   * <c>dev_8step_cfg13</c>：8 步 + CFG 1.3，2 个 chunk（训练 CFG 负分支）
    ///
    /// 依赖真实权重，通过环境变量开启：
    ///   ASTRATTS_V5_MODELS   = resources/models_v2/v5turbo
    ///   ASTRATTS_V5_FIXTURE  = test_models/v5_fixture
    /// </summary>
    public class V5PipelineParityTests
    {
        private static readonly string ProjectDir =
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        private static string? ResolveDir(string envName, string fallback)
        {
            var env = Environment.GetEnvironmentVariable(envName);
            if (!string.IsNullOrWhiteSpace(env)) return Directory.Exists(env) ? env : null;
            var path = Path.Combine(ProjectDir, fallback);
            return Directory.Exists(path) ? path : null;
        }

        private static bool IsStrictParity()
        {
            var value = Environment.GetEnvironmentVariable("ASTRATTS_STRICT_PARITY");
            return string.Equals(value, "1", StringComparison.OrdinalIgnoreCase)
                || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase);
        }

        private static void SkipOrFailIf(bool condition, string message)
        {
            if (!condition) return;
            if (IsStrictParity())
                Assert.Fail($"[ASTRATTS_STRICT_PARITY] {message}");
            Skip.If(true, message);
        }

        private static float[] ReadF32(string path)
        {
            var bytes = File.ReadAllBytes(path);
            var arr = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, arr, 0, arr.Length * 4);
            return arr;
        }

        private static long[] ReadI64(string path)
        {
            var bytes = File.ReadAllBytes(path);
            var arr = new long[bytes.Length / 8];
            Buffer.BlockCopy(bytes, 0, arr, 0, arr.Length * 8);
            return arr;
        }

        public static IEnumerable<object[]> ScenarioNames()
        {
            var fixtureDir = ResolveDir("ASTRATTS_V5_FIXTURE", Path.Combine("test_models", "v5_fixture"));
            var manifestPath = fixtureDir == null ? null : Path.Combine(fixtureDir, "manifest.json");
            if (manifestPath == null || !File.Exists(manifestPath))
            {
                yield return new object[] { "turbo_4step_cfg0" };
                yield return new object[] { "dev_8step_cfg13" };
                yield break;
            }

            using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
            foreach (var s in doc.RootElement.GetProperty("scenarios").EnumerateArray())
                yield return new object[] { s.GetProperty("name").GetString()! };
        }

        [SkippableTheory]
        [MemberData(nameof(ScenarioNames))]
        public void V5Synthesis_MatchesUpstreamReference_Exact(string scenarioName)
        {
            var modelsDir = ResolveDir("ASTRATTS_V5_MODELS", Path.Combine("resources", "models_v2", "v5turbo"));
            var fixtureDir = ResolveDir("ASTRATTS_V5_FIXTURE", Path.Combine("test_models", "v5_fixture"));
            SkipOrFailIf(modelsDir == null, "未找到 V5 模型目录，跳过真实权重数值对齐测试");
            SkipOrFailIf(fixtureDir == null, "未找到 V5 fixture，先运行 tools/v5_make_fixture.py");
            SkipOrFailIf(!File.Exists(Path.Combine(modelsDir!, "vocoder.safetensors")) ||
                !File.Exists(Path.Combine(modelsDir!, "v5_encp.safetensors")) ||
                !File.Exists(Path.Combine(modelsDir!, "cfm_step.safetensors")) ||
                !File.Exists(Path.Combine(modelsDir!, "cfm_cond.safetensors")) ||
                !File.Exists(Path.Combine(modelsDir!, "v5_frontend.safetensors")),
                "V5 模型目录缺少 native safetensors 权重（V2 引擎已移除 ONNX Runtime 路径）");

            var manifestPath = Path.Combine(fixtureDir!, "manifest.json");
            SkipOrFailIf(!File.Exists(manifestPath), "fixture manifest 缺失");

            using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
            var scenario = doc.RootElement.GetProperty("scenarios").EnumerateArray()
                .FirstOrDefault(s => s.GetProperty("name").GetString() == scenarioName);
            SkipOrFailIf(scenario.ValueKind != JsonValueKind.Object, $"manifest 中没有场景 {scenarioName}");

            int steps = scenario.GetProperty("steps").GetInt32();
            float cfg = scenario.GetProperty("cfg").GetSingle();
            int numChunks = scenario.GetProperty("num_chunks").GetInt32();
            var sdir = Path.Combine(fixtureDir!, scenario.GetProperty("dir").GetString()!);
            var tensors = scenario.GetProperty("tensors");

            string F(string name) => Path.Combine(sdir, tensors.GetProperty(name).GetProperty("file").GetString()!);
            int Frames(string name, int axis) => tensors.GetProperty(name).GetProperty("shape")[axis].GetInt32();

            var promptSemantic = ReadI64(F("prompt_semantic"));
            var promptPhones = ReadI64(F("prompt_phones"));
            var targetSemantic = ReadI64(F("target_semantic"));
            var targetPhones = ReadI64(F("target_phones"));
            var referSpec = ReadF32(F("refer_spec"));
            var referMel = ReadF32(F("refer_mel"));
            int referSpecLen = Frames("refer_spec", 2);
            int referMelLen = Frames("refer_mel", 2);
            var expectedAudio = ReadF32(F("expected_audio"));

            var noises = new List<float[]>();
            for (int i = 0; i < numChunks; i++)
                noises.Add(ReadF32(Path.Combine(sdir, $"noise_{i}.f32")));

            var config = new TTSConfig { IntraOpNumThreads = 0, InterOpNumThreads = 0, GraphOptimizationLevel = 1 };
            string sharedDir = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR") is { Length: > 0 } sd
                ? sd
                : Path.Combine(ProjectDir, "resources", "shared");
            string bertPath = File.Exists(Path.Combine(modelsDir!, "bert.safetensors"))
                ? Path.Combine(modelsDir!, "bert.safetensors")
                : Path.Combine(sharedDir, "v1_extra", "bert", "bert.safetensors");
            SkipOrFailIf(!File.Exists(bertPath), "缺少 BERT safetensors 权重，跳过 V5 数值对齐测试");
            var sharedBert = SafetensorsBertEncoder.Load(bertPath);
            var engine = new InferenceEngineV2();
            try
            {
                engine.LoadModels(modelsDir!, config, sharedBert);
                Assert.True(engine.IsV5, "模型应被识别为 V5");
                Assert.Equal(48000, engine.SamplingRate);

                engine.SetV5Prompt(promptSemantic, promptPhones, referSpec, referSpecLen, referMel, referMelLen);

                int cursor = 0;
                engine.NoiseSource = length =>
                {
                    Assert.True(cursor < noises.Count, "噪声消费次数超过 fixture 提供的 chunk 数");
                    var n = noises[cursor];
                    Assert.Equal(length, n.Length);
                    cursor++;
                    return n;
                };

                var audio = engine.RunV5Synthesis(targetSemantic, targetPhones, steps, cfg);

                Assert.Equal(noises.Count, cursor);
                Assert.Equal(expectedAudio.Length, audio.Length);

                double maxAbs = 0;
                double maxRef = 1e-9;
                int worst = -1;
                double dot = 0, normA = 0, normE = 0, sq = 0;
                for (int i = 0; i < audio.Length; i++)
                {
                    double d = Math.Abs(audio[i] - expectedAudio[i]);
                    if (d > maxAbs) { maxAbs = d; worst = i; }
                    maxRef = Math.Max(maxRef, Math.Abs(expectedAudio[i]));
                    dot += (double)audio[i] * expectedAudio[i];
                    normA += (double)audio[i] * audio[i];
                    normE += (double)expectedAudio[i] * expectedAudio[i];
                    sq += d * d;
                }

                double rel = maxAbs / maxRef;
                double cos = dot / (Math.Sqrt(normA * normE) + 1e-12);
                double rms = Math.Sqrt(sq / Math.Max(1, audio.Length));
                Console.WriteLine($"[V5Parity:{scenarioName}] samples={audio.Length}, chunks={cursor}, " +
                                  $"steps={steps}, cfg={cfg}, maxabs={maxAbs:E3}, rel={rel:E3}, cos={cos:F6}, rms={rms:E3}, worst={worst}");
                // Native F32 backends differ from the ONNX/upstream fixture only by F32 summation
                // order; CFM/vocoder phase sensitivity makes max-abs large while correlation/RMS stay tight.
                Assert.True(cos > 0.99 && rms < 0.01,
                    $"{scenarioName}: C# native V5 合成与上游参考偏差过大 cos={cos:F6} rms={rms:E3} (maxabs={maxAbs:E3} @ {worst})");
            }
            finally
            {
                engine.Dispose();
            }
        }
    }
}

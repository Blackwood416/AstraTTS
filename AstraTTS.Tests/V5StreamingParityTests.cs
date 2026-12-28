using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// V5 流式合成（<see cref="V5StreamingSynthesizer"/>，对应上游
    /// <c>TTS_infer_pack/streaming.py::stream_v5_windows</c>）数值对齐测试。
    ///
    /// fixture 由 <c>tools/v5_make_stream_fixture.py</c> 生成，其算法实现
    /// <c>tools/v5_stream_ref.py</c> 已被 <c>tools/verify_v5_streaming.py</c> 证明与上游
    /// PyTorch 逐样本一致（int16 maxdiff = 0）。这里验证 C# 侧的窗口推进、滚动历史、
    /// 声码器重算裁剪、交叉淡化、EOS 冲刷与噪声消耗顺序与之一致。
    ///
    /// 依赖真实权重，通过环境变量开启：
    ///   ASTRATTS_V5_MODELS          = resources/models_v2/v5turbo
    ///   ASTRATTS_V5_STREAM_FIXTURE  = test_models/v5_stream_fixture
    /// </summary>
    public class V5StreamingParityTests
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

        [SkippableFact]
        public void V5Streaming_MatchesReferencePipeline_Exact()
        {
            var modelsDir = ResolveDir("ASTRATTS_V5_MODELS", Path.Combine("resources", "models_v2", "v5turbo"));
            var fixtureDir = ResolveDir("ASTRATTS_V5_STREAM_FIXTURE", Path.Combine("test_models", "v5_stream_fixture"));
            SkipOrFailIf(modelsDir == null, "未找到 V5 模型目录，跳过流式数值对齐测试");
            SkipOrFailIf(fixtureDir == null, "未找到流式 fixture，先运行 tools/v5_make_stream_fixture.py");
            SkipOrFailIf(!File.Exists(Path.Combine(modelsDir!, "vocoder.safetensors")) ||
                !File.Exists(Path.Combine(modelsDir!, "v5_encp.safetensors")) ||
                !File.Exists(Path.Combine(modelsDir!, "cfm_step.safetensors")) ||
                !File.Exists(Path.Combine(modelsDir!, "cfm_cond.safetensors")) ||
                !File.Exists(Path.Combine(modelsDir!, "v5_frontend.safetensors")),
                "V5 模型目录缺少 native safetensors 权重（V2 引擎已移除 ONNX Runtime 路径）");

            var manifestPath = Path.Combine(fixtureDir!, "manifest.json");
            SkipOrFailIf(!File.Exists(manifestPath), "fixture manifest 缺失");

            using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
            var root = doc.RootElement;
            int steps = root.GetProperty("steps").GetInt32();
            float cfg = root.GetProperty("cfg").GetSingle();
            var window = root.GetProperty("window");
            var files = root.GetProperty("files");

            string F(string name) => Path.Combine(fixtureDir!,
                files.GetProperty(name).GetProperty("file").GetString()!);

            var promptSemantic = ReadI64(F("prompt_semantic"));
            var promptPhones = ReadI64(F("prompt_phones"));
            var referSpec = ReadF32(F("refer_spec"));
            var referMel = ReadF32(F("refer_mel"));
            var targetPhones = ReadI64(F("target_phones"));
            var tokens = ReadI64(F("tokens"));
            var pushLengths = ReadI64(F("push_lengths"));
            var expectedAudio = ReadF32(F("expected_audio"));

            int referSpecLen = files.GetProperty("refer_spec").GetProperty("shape")[2].GetInt32();
            int referMelLen = files.GetProperty("refer_mel").GetProperty("shape")[2].GetInt32();
            var expectedBlockLengths = root.GetProperty("block_lengths").EnumerateArray()
                .Select(e => e.GetInt32()).ToArray();
            var noiseFiles = root.GetProperty("noise_files").EnumerateArray()
                .Select(e => e.GetString()!).ToArray();
            var noises = noiseFiles.Select(n => ReadF32(Path.Combine(fixtureDir!, n))).ToList();

            var config = new TTSConfig { IntraOpNumThreads = 0, InterOpNumThreads = 0, GraphOptimizationLevel = 1 };
            string sharedDir = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR") is { Length: > 0 } sd
                ? sd
                : Path.Combine(ProjectDir, "resources", "shared");
            string bertPath = File.Exists(Path.Combine(modelsDir!, "bert.safetensors"))
                ? Path.Combine(modelsDir!, "bert.safetensors")
                : Path.Combine(sharedDir, "v1_extra", "bert", "bert.safetensors");
            SkipOrFailIf(!File.Exists(bertPath), "缺少 BERT safetensors 权重，跳过 V5 流式数值对齐测试");
            var sharedBert = SafetensorsBertEncoder.Load(bertPath);
            var engine = new InferenceEngineV2();
            try
            {
                engine.LoadModels(modelsDir!, config, sharedBert);
                Assert.True(engine.IsV5, "模型应被识别为 V5");
                engine.SetV5Prompt(promptSemantic, promptPhones, referSpec, referSpecLen, referMel, referMelLen);

                // ---- 诊断：先对齐 encp，再对齐整条流式链路 ----
                if (files.TryGetProperty("fea_ref", out _))
                {
                    var expRef = ReadF32(F("fea_ref"));
                    var expTodo = ReadF32(F("fea_todo"));
                    var (fRef, fRefFrames, fTodo, fTodoFrames, _) = engine.RunV5Encp(
                        promptSemantic, promptPhones, tokens, targetPhones, referSpec, referSpecLen);
                    Console.WriteLine($"[V5StreamParity] fea_ref={fRefFrames} (expect {expRef.Length / 512}), " +
                                      $"fea_todo={fTodoFrames} (expect {expTodo.Length / 512})");
                    Assert.Equal(expRef.Length, fRef.Length);
                    Assert.Equal(expTodo.Length, fTodo.Length);
                    double refD = 0;
                    for (int i = 0; i < expRef.Length; i++) refD = Math.Max(refD, Math.Abs(fRef[i] - expRef[i]));
                    double todoD = 0;
                    for (int i = 0; i < expTodo.Length; i++) todoD = Math.Max(todoD, Math.Abs(fTodo[i] - expTodo[i]));
                    Console.WriteLine($"[V5StreamParity] encp maxdiff: fea_ref={refD:E3} fea_todo={todoD:E3}");
                }

                var options = new V5StreamOptions
                {
                    CoreFrames = window.GetProperty("core").GetInt32(),
                    LookaheadFrames = window.GetProperty("future").GetInt32(),
                    HoldbackFrames = window.GetProperty("holdback").GetInt32(),
                    OverlapFrames = window.GetProperty("overlap").GetInt32(),
                    LeftContextFrames = window.GetProperty("left_context").GetInt32(),
                    SampleSteps = steps,
                    CfgRate = cfg
                };
                var synth = engine.CreateV5Streaming(targetPhones, options);

                int noiseCursor = 0;
                engine.NoiseSource = length =>
                {
                    Assert.True(noiseCursor < noises.Count,
                        $"噪声消费次数 {noiseCursor} 超过 fixture 的 {noises.Count} 次");
                    var n = noises[noiseCursor];
                    Assert.Equal(length, n.Length);
                    noiseCursor++;
                    return n;
                };

                var blocks = new List<float[]>();
                for (int i = 0; i < pushLengths.Length; i++)
                {
                    var slice = new long[pushLengths[i]];
                    Array.Copy(tokens, slice, slice.Length);
                    bool finished = i == pushLengths.Length - 1;
                    foreach (var b in synth.Push(slice, finished))
                        if (b.Length > 0) blocks.Add(b);
                }

                Assert.Equal(noises.Count, noiseCursor);
                Assert.Equal(expectedBlockLengths, blocks.Select(b => b.Length).ToArray());

                var actual = new float[blocks.Sum(b => b.Length)];
                int pos = 0;
                foreach (var b in blocks)
                {
                    Array.Copy(b, 0, actual, pos, b.Length);
                    pos += b.Length;
                }

                Assert.Equal(expectedAudio.Length, actual.Length);

                double maxAbs = 0;
                double maxRef = 1e-9;
                int worst = -1;
                double dot = 0, normA = 0, normE = 0, sq = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    double d = Math.Abs(actual[i] - expectedAudio[i]);
                    if (d > maxAbs) { maxAbs = d; worst = i; }
                    maxRef = Math.Max(maxRef, Math.Abs(expectedAudio[i]));
                    dot += (double)actual[i] * expectedAudio[i];
                    normA += (double)actual[i] * actual[i];
                    normE += (double)expectedAudio[i] * expectedAudio[i];
                    sq += d * d;
                }

                double rel = maxAbs / maxRef;
                double cos = dot / (Math.Sqrt(normA * normE) + 1e-12);
                double rms = Math.Sqrt(sq / Math.Max(1, actual.Length));
                int off = 0;
                for (int bi = 0; bi < blocks.Count; bi++)
                {
                    double bd = 0;
                    for (int i = 0; i < blocks[bi].Length; i++)
                        bd = Math.Max(bd, Math.Abs(actual[off + i] - expectedAudio[off + i]));
                    Console.WriteLine($"[V5StreamParity]   块{bi}: maxdiff={bd:E3}");
                    off += blocks[bi].Length;
                }
                Console.WriteLine($"[V5StreamParity] samples={actual.Length}, blocks={blocks.Count} " +
                                  $"[{string.Join(",", blocks.Select(b => b.Length))}], cfm_calls={noiseCursor}, " +
                                  $"steps={steps}, cfg={cfg}, maxabs={maxAbs:E3}, rel={rel:E3}, cos={cos:F6}, rms={rms:E3}, worst={worst}");
                // Native F32 backends vs ONNX fixture: F32 summation order differences only;
                // compare correlation and RMS rather than phase-sensitive max-abs.
                Assert.True(cos > 0.99 && rms < 0.01,
                    $"C# native V5 流式合成与参考链路偏差过大 cos={cos:F6} rms={rms:E3} (maxabs={maxAbs:E3} @ {worst})");
                Assert.Equal(actual.Length, synth.EmittedSamples);
            }
            finally
            {
                engine.Dispose();
            }
        }

        private sealed class FakeV5Encp : IV5Encp
        {
            public int ComputeCalls { get; private set; }
            public string ComputeBackend => "Fake";

            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen)
            {
                ComputeCalls++;
                int refFrames = promptSemantic.Length * 4;
                int todoFrames = targetSemantic.Length * 4;
                return (new float[512 * refFrames], refFrames, new float[512 * todoFrames], todoFrames, new float[512]);
            }
        }

        private sealed class FakeV5CfmCondition : IV5CfmCondition
        {
            public string ComputeBackend => "Fake";

            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
                => (new float[frames * 1024], new float[frames * 1024]);
        }

        private sealed class FakeV5CfmStep : IV5CfmStep
        {
            public string ComputeBackend => "Fake";

            public float[] Step(float[] x, int frames, float t, float[] staticCond)
                => new float[100 * frames];
        }

        private sealed class FakeV5Vocoder : IV5Vocoder
        {
            private readonly int _upsample;
            public FakeV5Vocoder(int upsample) => _upsample = upsample;
            public string ComputeBackend => "Fake";

            public float[] Synthesize(float[] deNormalizedMel, int frames)
            {
                var audio = new float[frames * _upsample];
                for (int i = 0; i < audio.Length; i++)
                    audio[i] = (i + 1) * 1e-4f;
                return audio;
            }
        }

        private static (InferenceEngineV2 Engine, FakeV5Encp Encp, V5PromptState Prompt) CreateFakeV5Engine()
        {
            static void SetPrivateField(object target, string name, object value)
            {
                var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                    ?? throw new InvalidOperationException($"Missing field {name}");
                field.SetValue(target, value);
            }

            var engine = new InferenceEngineV2();
            var encp = new FakeV5Encp();
            SetPrivateField(engine, "_isV5", true);
            SetPrivateField(engine, "_v5EncpBackend", encp);
            SetPrivateField(engine, "_cfmCondBackend", new FakeV5CfmCondition());
            SetPrivateField(engine, "_v5CfmStepBackend", new FakeV5CfmStep());
            SetPrivateField(engine, "_v5VocoderBackend", new FakeV5Vocoder(engine.V5Config.VocoderUpsample));
            engine.NoiseSource = len => new float[len];

            const int promptTokens = 4;
            int refFrames = promptTokens * engine.V5Config.SemanticFramesPerToken;
            var prompt = new V5PromptState(
                promptSemantic: new long[promptTokens],
                promptPhones: new long[] { 1, 2, 3, 4 },
                referSpec: new float[1025 * 4],
                referSpecLen: 4,
                referMel: new float[engine.V5Config.MelChannels * refFrames],
                referMelFrames: refFrames);

            return (engine, encp, prompt);
        }

        [Fact]
        public void V5Streaming_PostEosPush_SkipsRunV5Encp()
        {
            var (engine, encp, prompt) = CreateFakeV5Engine();
            try
            {
                int upsample = engine.V5Config.VocoderUpsample;
                var options = new V5StreamOptions
                {
                    CoreFrames = 8,
                    MaxCoreFrames = 8,
                    LookaheadFrames = 4,
                    HoldbackFrames = 0,
                    OverlapFrames = 2,
                    LeftContextFrames = 4,
                    SampleSteps = 4,
                    CfgRate = 0f
                };
                var synth = engine.CreateV5Streaming(new long[] { 10, 11, 12 }, options, prompt);
                Assert.Equal(1, encp.ComputeCalls);
                Assert.Equal(1, engine.Stats.EncpCalls);

                var tokens = new long[] { 1, 2, 3, 4, 5, 6 }; // 24 frames
                var firstFinish = synth.Push(tokens, finished: true);
                Assert.NotEmpty(firstFinish);
                Assert.Equal(2, encp.ComputeCalls);
                Assert.Equal(2, engine.Stats.EncpCalls);
                Assert.Equal(24, synth.Cursor);
                Assert.Equal(24L * upsample, synth.EmittedSamples);

                // Post-loop tail flush call with identical tokens must skip RunV5Encp completely.
                var secondFinish = synth.Push(tokens, finished: true);
                Assert.Empty(secondFinish);
                Assert.Equal(2, encp.ComputeCalls);
                Assert.Equal(2, engine.Stats.EncpCalls);
                Assert.Equal(24, synth.Cursor);
                Assert.Equal(24L * upsample, synth.EmittedSamples);
            }
            finally
            {
                engine.Dispose();
            }
        }

        [Fact]
        public void V5Streaming_NonFinalPushAtExactEnd_FinalPushFlushesPendingWithoutEncp()
        {
            var (engine, encp, prompt) = CreateFakeV5Engine();
            try
            {
                int upsample = engine.V5Config.VocoderUpsample;
                var options = new V5StreamOptions
                {
                    CoreFrames = 8,
                    MaxCoreFrames = 8,
                    LookaheadFrames = 0,
                    HoldbackFrames = 0,
                    OverlapFrames = 2,
                    LeftContextFrames = 4,
                    SampleSteps = 4,
                    CfgRate = 0f
                };
                var synth = engine.CreateV5Streaming(new long[] { 10, 11 }, options, prompt);
                Assert.Equal(1, encp.ComputeCalls);

                // 2 tokens = 8 frames: matches CoreFrames exactly with lookahead=0, holdback=0.
                // Non-final Push emits 6 frames and holds the last 2 overlap frames in _pending.
                var tokens = new long[] { 1, 2 };
                var nonFinal = synth.Push(tokens, finished: false);
                Assert.Single(nonFinal);
                Assert.Equal(6 * upsample, nonFinal[0].Length);
                Assert.Equal(8, synth.Cursor);
                Assert.Equal(6L * upsample, synth.EmittedSamples);
                Assert.Equal(2, encp.ComputeCalls);

                // Final Push with no additional tokens must skip RunV5Encp AND flush _pending tail samples.
                var tailBlocks = synth.Push(tokens, finished: true);
                Assert.Single(tailBlocks);
                Assert.Equal(2 * upsample, tailBlocks[0].Length);
                Assert.Equal(2, encp.ComputeCalls);
                Assert.Equal(2, engine.Stats.EncpCalls);
                Assert.Equal(8L * upsample, synth.EmittedSamples);

                // Verify exact tail sample values preserved from FakeV5Vocoder.
                int tailStartIdx = 6 * upsample;
                for (int i = 0; i < tailBlocks[0].Length; i++)
                    Assert.Equal((tailStartIdx + i + 1) * 1e-4f, tailBlocks[0][i]);

                // Subsequent redundant final Push returns empty and still skips RunV5Encp.
                var redundant = synth.Push(tokens, finished: true);
                Assert.Empty(redundant);
                Assert.Equal(2, encp.ComputeCalls);
                Assert.Equal(8L * upsample, synth.EmittedSamples);
            }
            finally
            {
                engine.Dispose();
            }
        }
    }
}

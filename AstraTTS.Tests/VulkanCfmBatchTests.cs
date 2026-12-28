using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>Ragged cross-request batching parity tests for VulkanV5CfmStep (skippable without Vulkan or weights).</summary>
    [Collection("Vulkan")]
    public class VulkanCfmBatchTests
    {
        private static string ProjectDir =>
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        private static string? ResolveModelsDir()
        {
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_V5_MODELS");
            if (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env)) return env;
            string fallback = Path.Combine(ProjectDir, "resources", "models_v2", "v5opt");
            return Directory.Exists(fallback) ? fallback : null;
        }

        private static VulkanRuntime? TryCreateRuntime()
        {
            try
            {
                bool validation = Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION") == "1";
                return VulkanRuntime.Create(0, validation);
            }
            catch (Exception ex) when (ex is VulkanException || ex is DllNotFoundException || ex is TypeInitializationException)
            {
                Skip.If(true, "Vulkan runtime unavailable: " + ex.Message);
                return null;
            }
        }

        private static float[] RandomArray(int count, int seed)
        {
            var rng = new Random(seed);
            var arr = new float[count];
            for (int i = 0; i < count; i++) arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return arr;
        }

        private static (double MaxAbs, double RelL2, double Cos) Compare(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            double maxAbs = 0, sumDiff = 0, sumRef = 0, sumAct = 0, dot = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"non-finite at {i}: {actual[i]}");
                double e = expected[i], a = actual[i], d = a - e;
                maxAbs = Math.Max(maxAbs, Math.Abs(d));
                sumDiff += d * d; sumRef += e * e; sumAct += a * a; dot += e * a;
            }
            double rel = Math.Sqrt(sumDiff / Math.Max(1e-30, sumRef));
            double cos = dot / Math.Max(1e-30, Math.Sqrt(sumRef * sumAct));
            return (maxAbs, rel, cos);
        }

        [SkippableFact]
        public void VulkanCfmStepBatch_F32_MatchesSequential_VariableFramesAndTimes()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "cfm_step.safetensors")), "cfm_step weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "cfm_step.safetensors");
            using var vk = VulkanV5CfmStep.Load(path, runtime, "f32");

            // Case 1: B=2 same t (CFG positive/negative style), variable frames (checks isolation + deduped time_mlp/attn_norm).
            var b2Same = new[]
            {
                new V5CfmStepInput(RandomArray(100 * 173, 101), 173, 0.25f, RandomArray(1024 * 173, 102)),
                new V5CfmStepInput(RandomArray(100 * 65, 103), 65, 0.25f, RandomArray(1024 * 65, 104)),
            };
            var gotB2 = vk.StepBatch(b2Same);
            for (int i = 0; i < b2Same.Length; i++)
            {
                var exp = vk.Step(b2Same[i].X, b2Same[i].Frames, b2Same[i].T, b2Same[i].StaticCond);
                var cmp = Compare(exp, gotB2[i]);
                Console.WriteLine($"[VulkanCfmBatch F32 B=2 same-t] item={i} T={b2Same[i].Frames} max={cmp.MaxAbs:E3} rel={cmp.RelL2:E3} cos={cmp.Cos:F8}");
                Assert.True(cmp.MaxAbs <= 1e-5 && cmp.RelL2 <= 2e-5 && cmp.Cos > 0.999999,
                    $"B=2 same-t item {i} failed: max={cmp.MaxAbs:E3} rel={cmp.RelL2:E3} cos={cmp.Cos:F8}");
            }

            // Case 2: B=4 all distinct t (including T=0/-0edge via distinct floats) and ragged frames (1, 17, 173, 311).
            var b4Ragged = new[]
            {
                new V5CfmStepInput(RandomArray(100 * 1, 201), 1, 0.0f, RandomArray(1024 * 1, 202)),
                new V5CfmStepInput(RandomArray(100 * 17, 203), 17, 0.25f, RandomArray(1024 * 17, 204)),
                new V5CfmStepInput(RandomArray(100 * 173, 205), 173, 0.5f, RandomArray(1024 * 173, 206)),
                new V5CfmStepInput(RandomArray(100 * 311, 207), 311, 0.75f, RandomArray(1024 * 311, 208)),
            };
            var gotB4 = vk.StepBatch(b4Ragged);
            for (int i = 0; i < b4Ragged.Length; i++)
            {
                var exp = vk.Step(b4Ragged[i].X, b4Ragged[i].Frames, b4Ragged[i].T, b4Ragged[i].StaticCond);
                var cmp = Compare(exp, gotB4[i]);
                Console.WriteLine($"[VulkanCfmBatch F32 B=4 diff-t] item={i} T={b4Ragged[i].Frames} t={b4Ragged[i].T} max={cmp.MaxAbs:E3} rel={cmp.RelL2:E3} cos={cmp.Cos:F8}");
                Assert.True(cmp.MaxAbs <= 1e-5 && cmp.RelL2 <= 2e-5 && cmp.Cos > 0.999999,
                    $"B=4 diff-t item {i} failed: max={cmp.MaxAbs:E3} rel={cmp.RelL2:E3} cos={cmp.Cos:F8}");
            }

            // Case 3: B=1 delegates to Step cleanly.
            var b1 = new[] { b4Ragged[2] };
            var gotB1 = vk.StepBatch(b1);
            var expB1 = vk.Step(b1[0].X, b1[0].Frames, b1[0].T, b1[0].StaticCond);
            Assert.Equal(expB1, gotB1[0]);

            // Case 4: B=3 partial duplicate t (2 distinct t slots) and cross-sample isolation sanity check:
            // changing item 0 must NOT alter item 1 or item 2.
            var b3 = new[]
            {
                new V5CfmStepInput(RandomArray(100 * 48, 301), 48, 0.125f, RandomArray(1024 * 48, 302)),
                new V5CfmStepInput(RandomArray(100 * 64, 303), 64, 0.375f, RandomArray(1024 * 64, 304)),
                new V5CfmStepInput(RandomArray(100 * 37, 305), 37, 0.125f, RandomArray(1024 * 37, 306)),
            };
            var gotB3A = vk.StepBatch(b3);
            var perturbed = new[]
            {
                new V5CfmStepInput(RandomArray(100 * 48, 999), 48, 0.125f, RandomArray(1024 * 48, 998)),
                b3[1],
                b3[2],
            };
            var gotB3B = vk.StepBatch(perturbed);
            for (int i = 1; i < 3; i++)
            {
                var cmpIso = Compare(gotB3A[i], gotB3B[i]);
                Console.WriteLine($"[VulkanCfmBatch F32 isolation] item={i} max={cmpIso.MaxAbs:E3} rel={cmpIso.RelL2:E3}");
                Assert.True(cmpIso.MaxAbs == 0.0, $"Cross-sample leakage detected on item {i}: max={cmpIso.MaxAbs:E3}");
            }
        }

        [SkippableFact]
        public void VulkanCfmStepPair_F32_MatchesSequential_AcrossEulerStepsWithCachedStaticCond()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "cfm_step.safetensors")), "cfm_step weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "cfm_step.safetensors");
            using var vk = VulkanV5CfmStep.Load(path, runtime, "f32");

            const int frames = 96;
            const int steps = 4;
            float stepSize = 1.0f / steps;
            var stat = RandomArray(1024 * frames, 401);
            var neg = RandomArray(1024 * frames, 402);

            // Run multiple Euler steps with identical (stat, neg) references to exercise
            // both the initial _bStatic upload and subsequent cache hits.
            for (int step = 0; step < steps; step++)
            {
                float t = step * stepSize;
                var x = RandomArray(100 * frames, 500 + step);
                var (gotPos, gotNeg) = vk.StepPair(x, frames, t, stat, neg);

                var expPos = vk.Step(x, frames, t, stat);
                var expNeg = vk.Step(x, frames, t, neg);

                var cmpPos = Compare(expPos, gotPos);
                var cmpNeg = Compare(expNeg, gotNeg);
                Console.WriteLine($"[VulkanCfmStepPair F32 step={step}] pos max={cmpPos.MaxAbs:E3} cos={cmpPos.Cos:F8} | neg max={cmpNeg.MaxAbs:E3} cos={cmpNeg.Cos:F8}");
                Assert.True(cmpPos.MaxAbs <= 1e-5 && cmpPos.RelL2 <= 2e-5 && cmpPos.Cos > 0.999999,
                    $"StepPair step {step} positive mismatch: max={cmpPos.MaxAbs:E3} rel={cmpPos.RelL2:E3} cos={cmpPos.Cos:F8}");
                Assert.True(cmpNeg.MaxAbs <= 1e-5 && cmpNeg.RelL2 <= 2e-5 && cmpNeg.Cos > 0.999999,
                    $"StepPair step {step} negative mismatch: max={cmpNeg.MaxAbs:E3} rel={cmpNeg.RelL2:E3} cos={cmpNeg.Cos:F8}");
            }

            // Grow _batchWorkspace with a larger frame count to verify cache invalidation on resize.
            const int largerFrames = 144;
            var statLarge = RandomArray(1024 * largerFrames, 601);
            var negLarge = RandomArray(1024 * largerFrames, 602);
            var xLarge = RandomArray(100 * largerFrames, 603);
            var (gotLargePos, gotLargeNeg) = vk.StepPair(xLarge, largerFrames, 0.5f, statLarge, negLarge);
            var expLargePos = vk.Step(xLarge, largerFrames, 0.5f, statLarge);
            var expLargeNeg = vk.Step(xLarge, largerFrames, 0.5f, negLarge);
            var cmpLargePos = Compare(expLargePos, gotLargePos);
            var cmpLargeNeg = Compare(expLargeNeg, gotLargeNeg);
            Assert.True(cmpLargePos.MaxAbs <= 1e-5 && cmpLargePos.RelL2 <= 2e-5 && cmpLargePos.Cos > 0.999999,
                $"StepPair resized positive mismatch: max={cmpLargePos.MaxAbs:E3} rel={cmpLargePos.RelL2:E3}");
            Assert.True(cmpLargeNeg.MaxAbs <= 1e-5 && cmpLargeNeg.RelL2 <= 2e-5 && cmpLargeNeg.Cos > 0.999999,
                $"StepPair resized negative mismatch: max={cmpLargeNeg.MaxAbs:E3} rel={cmpLargeNeg.RelL2:E3}");
        }

        [SkippableFact]
        public void VulkanCfmStepBatch_Fp16Mixed_MatchesSequential_Non64AlignedFrames()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "cfm_step.safetensors")), "cfm_step weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;
            Skip.If(!VulkanV5CfmStep.SupportsFp16Mixed(runtime.Context.DeviceInfo),
                "FP16 8x8x16 cooperative matrix (subgroupSize=32) unavailable");

            string path = Path.Combine(models!, "cfm_step.safetensors");
            var cpu = SafetensorsV5CfmStep.Load(path);
            using var vk = VulkanV5CfmStep.Load(path, runtime, "fp16");
            Assert.Equal("Vulkan FP16-mixed", vk.ComputeBackend);

            // Ragged non-64-aligned batch (sumFrames = 173 + 65 = 238 -> tPad = 256) exercises tail padding rows.
            var b2 = new[]
            {
                new V5CfmStepInput(RandomArray(100 * 173, 801), 173, 0.25f, RandomArray(1024 * 173, 802)),
                new V5CfmStepInput(RandomArray(100 * 65, 803), 65, 0.25f, RandomArray(1024 * 65, 804)),
            };
            var gotB2 = vk.StepBatch(b2);
            for (int i = 0; i < b2.Length; i++)
            {
                var seq = vk.Step(b2[i].X, b2[i].Frames, b2[i].T, b2[i].StaticCond);
                var cmpSeq = Compare(seq, gotB2[i]);
                Console.WriteLine($"[VulkanCfmBatch FP16 vs seq] item={i} T={b2[i].Frames} max={cmpSeq.MaxAbs:E3} rel={cmpSeq.RelL2:E3} cos={cmpSeq.Cos:F8}");
                Assert.True(cmpSeq.RelL2 < 5e-5 && cmpSeq.Cos > 0.999999,
                    $"FP16 batch vs seq item {i} failed: max={cmpSeq.MaxAbs:E3} rel={cmpSeq.RelL2:E3} cos={cmpSeq.Cos:F8}");

                var cpuVel = cpu.Step(b2[i].X, b2[i].Frames, b2[i].T, b2[i].StaticCond);
                var cmpCpu = Compare(cpuVel, gotB2[i]);
                Console.WriteLine($"[VulkanCfmBatch FP16 vs CPU] item={i} T={b2[i].Frames} max={cmpCpu.MaxAbs:E3} rel={cmpCpu.RelL2:E3} cos={cmpCpu.Cos:F8}");
                Assert.True(cmpCpu.RelL2 < 2e-4 && cmpCpu.Cos > 0.999999,
                    $"FP16 batch vs CPU item {i} failed: max={cmpCpu.MaxAbs:E3} rel={cmpCpu.RelL2:E3} cos={cmpCpu.Cos:F8}");
            }

            // Cross-sample isolation check with non-64-aligned sumFrames = 17 + 65 + 37 = 119 -> tPad = 128.
            var b3 = new[]
            {
                new V5CfmStepInput(RandomArray(100 * 17, 901), 17, 0.125f, RandomArray(1024 * 17, 902)),
                new V5CfmStepInput(RandomArray(100 * 65, 903), 65, 0.375f, RandomArray(1024 * 65, 904)),
                new V5CfmStepInput(RandomArray(100 * 37, 905), 37, 0.125f, RandomArray(1024 * 37, 906)),
            };
            var gotB3A = vk.StepBatch(b3);
            var perturbed = new[]
            {
                new V5CfmStepInput(RandomArray(100 * 17, 999), 17, 0.125f, RandomArray(1024 * 17, 998)),
                b3[1],
                b3[2],
            };
            var gotB3B = vk.StepBatch(perturbed);
            for (int i = 1; i < 3; i++)
            {
                var cmpIso = Compare(gotB3A[i], gotB3B[i]);
                Assert.True(cmpIso.MaxAbs == 0.0, $"FP16 cross-sample leakage on item {i}: max={cmpIso.MaxAbs:E3}");
            }
        }

        private sealed class RecordingCfmStep : IV5CfmStep
        {
            public string ComputeBackend => "recording-fake";
            public readonly List<(int Frames, float T, float[] StaticCond)> StepCalls = new();
            public readonly List<(int Frames, float T, float[] PositiveCond, float[] NegativeCond)> StepPairCalls = new();

            public float[] Step(float[] x, int frames, float t, float[] staticCond)
            {
                StepCalls.Add((frames, t, staticCond));
                return ComputeVelocity(x, t, staticCond);
            }

            public (float[] Positive, float[] Negative) StepPair(
                float[] x, int frames, float t, float[] positiveCond, float[] negativeCond)
            {
                StepPairCalls.Add((frames, t, positiveCond, negativeCond));
                return (ComputeVelocity(x, t, positiveCond), ComputeVelocity(x, t, negativeCond));
            }

            private static float[] ComputeVelocity(float[] x, float t, float[] cond)
            {
                var v = new float[x.Length];
                float bias = cond.Length > 0 ? cond[0] : 0f;
                for (int i = 0; i < x.Length; i++)
                    v[i] = 0.25f * x[i] + bias + 0.1f * t;
                return v;
            }
        }

        private sealed class DefaultPairCfmStep : IV5CfmStep
        {
            public string ComputeBackend => "default-pair-fake";
            public readonly List<(int Frames, float T, float[] StaticCond)> StepCalls = new();

            public float[] Step(float[] x, int frames, float t, float[] staticCond)
            {
                StepCalls.Add((frames, t, staticCond));
                var v = new float[x.Length];
                float bias = staticCond.Length > 0 ? staticCond[0] : 0f;
                for (int i = 0; i < x.Length; i++)
                    v[i] = 0.25f * x[i] + bias + 0.1f * t;
                return v;
            }
        }

        private static void SetCfmStepBackend(InferenceEngineV2 engine, IV5CfmStep backend)
        {
            var field = typeof(InferenceEngineV2).GetField("_v5CfmStepBackend", BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(field);
            field!.SetValue(engine, backend);
        }

        [Fact]
        public void RunV5CfmInferenceStatic_RoutesCfgToStepPair_AndNonCfgToStep()
        {
            const int melCh = 100;
            const int frames = 12;
            const int promptLen = 4;
            const int steps = 4;
            float stepSize = 1.0f / steps;

            var stat = new float[frames * 1024];
            stat[0] = 0.7f;
            var neg = new float[frames * 1024];
            neg[0] = -0.2f;

            // 1. CFG > 1e-5f must route to StepPair once per Euler step.
            var cfgRecorder = new RecordingCfmStep();
            using var cfgEngine = new InferenceEngineV2 { NoiseSource = len => RandomArray(len, 777) };
            SetCfmStepBackend(cfgEngine, cfgRecorder);
            var cfgOut = cfgEngine.RunV5CfmInferenceStatic(stat, neg, frames, promptLen, steps, cfg: 1.3f, melCh, stepSize);

            Assert.Empty(cfgRecorder.StepCalls);
            Assert.Equal(steps, cfgRecorder.StepPairCalls.Count);
            Assert.Equal(steps, cfgEngine.Stats.CfmStepCalls);
            for (int i = 0; i < steps; i++)
            {
                Assert.Equal(frames, cfgRecorder.StepPairCalls[i].Frames);
                Assert.Equal(i * stepSize, cfgRecorder.StepPairCalls[i].T);
                Assert.Same(stat, cfgRecorder.StepPairCalls[i].PositiveCond);
                Assert.Same(neg, cfgRecorder.StepPairCalls[i].NegativeCond);
            }

            // Default IV5CfmStep.StepPair fallback must produce identical trajectory via 2*steps Step calls.
            var defaultBackend = new DefaultPairCfmStep();
            using var defaultEngine = new InferenceEngineV2 { NoiseSource = len => RandomArray(len, 777) };
            SetCfmStepBackend(defaultEngine, defaultBackend);
            var defaultOut = defaultEngine.RunV5CfmInferenceStatic(stat, neg, frames, promptLen, steps, cfg: 1.3f, melCh, stepSize);

            Assert.Equal(steps * 2, defaultBackend.StepCalls.Count);
            Assert.Equal(steps, defaultEngine.Stats.CfmStepCalls);
            Assert.Equal(defaultOut, cfgOut);

            // 2. CFG <= 1e-5f must fall back to single-item Step once per Euler step.
            var nonCfgRecorder = new RecordingCfmStep();
            using var nonCfgEngine = new InferenceEngineV2 { NoiseSource = len => RandomArray(len, 777) };
            SetCfmStepBackend(nonCfgEngine, nonCfgRecorder);
            nonCfgEngine.RunV5CfmInferenceStatic(stat, neg, frames, promptLen, steps, cfg: 0f, melCh, stepSize);

            Assert.Empty(nonCfgRecorder.StepPairCalls);
            Assert.Equal(steps, nonCfgRecorder.StepCalls.Count);
            Assert.Equal(steps, nonCfgEngine.Stats.CfmStepCalls);
            for (int i = 0; i < steps; i++)
            {
                Assert.Equal(frames, nonCfgRecorder.StepCalls[i].Frames);
                Assert.Equal(i * stepSize, nonCfgRecorder.StepCalls[i].T);
                Assert.Same(stat, nonCfgRecorder.StepCalls[i].StaticCond);
            }
        }
    }
}

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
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
                Assert.True(cmpSeq.RelL2 < 1e-4 && cmpSeq.Cos > 0.999999,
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

        private static V5CfmStepInput MakeCfmInput(int frames, float t)
            => new V5CfmStepInput(new float[100 * frames], frames, t, new float[1024 * frames]);

        private static float[] MakeTaggedVelocity(V5CfmStepInput input)
        {
            var res = new float[100 * input.Frames];
            res[0] = input.T;
            return res;
        }

        private static bool SpinUntilCount(Func<int> getter, int target, int timeoutMs = 5000)
            => SpinWait.SpinUntil(() => getter() >= target, timeoutMs);

        [Fact]
        public void CfmBatcher_DefaultsAndEnvOverride_MatchF32AndFp16Budgets()
        {
            string? prevEnv = Environment.GetEnvironmentVariable("ASTRATTS_CFM_MAX_BATCH_FRAMES");
            try
            {
                Environment.SetEnvironmentVariable("ASTRATTS_CFM_MAX_BATCH_FRAMES", null);
                using var f32 = VulkanV5CfmStep.CreateForBatcherTesting(
                    MakeTaggedVelocity,
                    inputs => inputs.Select(MakeTaggedVelocity).ToArray(),
                    useFp16: false);
                using var fp16 = VulkanV5CfmStep.CreateForBatcherTesting(
                    MakeTaggedVelocity,
                    inputs => inputs.Select(MakeTaggedVelocity).ToArray(),
                    useFp16: true);
                Assert.Equal(1536, f32.MaxBatchFrames);
                Assert.Equal(2560, fp16.MaxBatchFrames);

                Environment.SetEnvironmentVariable("ASTRATTS_CFM_MAX_BATCH_FRAMES", "1920");
                using var envOverride = VulkanV5CfmStep.CreateForBatcherTesting(
                    MakeTaggedVelocity,
                    inputs => inputs.Select(MakeTaggedVelocity).ToArray(),
                    useFp16: false);
                Assert.Equal(1920, envOverride.MaxBatchFrames);
            }
            finally
            {
                Environment.SetEnvironmentVariable("ASTRATTS_CFM_MAX_BATCH_FRAMES", prevEnv);
            }
        }

        [Fact]
        public void CfmBatcher_FrameBudget_NeverExceedsMaxBatchFrames_AndAllowsOversizedSingleItem()
        {
            var observedBatches = new ConcurrentQueue<int[]>();
            using var firstEntered = new ManualResetEventSlim(false);
            using var releaseFirst = new ManualResetEventSlim(false);
            int callIndex = 0;

            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    observedBatches.Enqueue(new[] { inp.Frames });
                    if (Interlocked.Increment(ref callIndex) == 1)
                    {
                        firstEntered.Set();
                        releaseFirst.Wait(5000);
                    }
                    return MakeTaggedVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    observedBatches.Enqueue(inputs.Select(x => x.Frames).ToArray());
                    return inputs.Select(MakeTaggedVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 1000,
                batchWaitMs: 20.0);

            // 1. Block leader on a 10-frame call, then enqueue two 600-frame calls (combined 1200 > 1000).
            var blocker = MakeCfmInput(10, 0.1f);
            var itemA = MakeCfmInput(600, 0.2f);
            var itemB = MakeCfmInput(600, 0.3f);

            float[]? resBlocker = null, resA = null, resB = null;
            var tBlocker = new Thread(() => resBlocker = cfm.Step(blocker.X, blocker.Frames, blocker.T, blocker.StaticCond));
            tBlocker.Start();
            Assert.True(firstEntered.Wait(5000));

            var tA = new Thread(() => resA = cfm.Step(itemA.X, itemA.Frames, itemA.T, itemA.StaticCond));
            var tB = new Thread(() => resB = cfm.Step(itemB.X, itemB.Frames, itemB.T, itemB.StaticCond));
            tA.Start();
            tB.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 2));

            releaseFirst.Set();
            tBlocker.Join();
            tA.Join();
            tB.Join();

            Assert.Equal(0.1f, resBlocker![0]);
            Assert.Equal(0.2f, resA![0]);
            Assert.Equal(0.3f, resB![0]);

            // Neither 600-frame call may be coalesced together because 600 + 600 = 1200 > 1000.
            var batches = observedBatches.ToArray();
            Assert.All(batches, b =>
            {
                if (b.Length > 1)
                    Assert.True(b.Sum() <= 1000, $"Coalesced batch exceeded MaxBatchFrames: [{string.Join(",", b)}]");
            });
            Assert.Equal(3, batches.Length);

            // 2. A single call larger than MaxBatchFrames (1500 > 1000) must still run alone.
            var oversized = MakeCfmInput(1500, 0.75f);
            var resOver = cfm.Step(oversized.X, oversized.Frames, oversized.T, oversized.StaticCond);
            Assert.Equal(0.75f, resOver[0]);
            Assert.Equal(new[] { 1500 }, observedBatches.Last());
        }

        [Fact]
        public void CfmBatcher_LoneStreamingCallAfterMultiBatch_DispatchesWithZeroWaitAndZeroSpins()
        {
            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: MakeTaggedVelocity,
                batchExecutor: inputs => inputs.Select(MakeTaggedVelocity).ToArray(),
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 30.0);

            var inpA = MakeCfmInput(64, 0.25f);
            var inpB = MakeCfmInput(64, 0.5f);

            // Run a concurrent multi-item batch first (previously triggered 250 ms recentlyMulti spin).
            cfm.BeginCfmSession();
            cfm.BeginCfmSession();
            Assert.Equal(2, cfm.ActiveCfmSessions);
            using (var start = new ManualResetEventSlim(false))
            {
                var t1 = new Thread(() => { start.Wait(); cfm.Step(inpA.X, inpA.Frames, inpA.T, inpA.StaticCond, default, BatchPriority.High); });
                var t2 = new Thread(() => { start.Wait(); cfm.Step(inpB.X, inpB.Frames, inpB.T, inpB.StaticCond, default, BatchPriority.Normal); });
                t1.Start();
                t2.Start();
                start.Set();
                t1.Join();
                t2.Join();
            }

            // Peer session ends; only one streaming session remains.
            cfm.EndCfmSession();
            Assert.Equal(1, cfm.ActiveCfmSessions);

            var solo = cfm.Step(inpA.X, inpA.Frames, inpA.T, inpA.StaticCond, default, BatchPriority.High);
            Assert.Equal(0.25f, solo[0]);
            Assert.Equal(1, cfm.LastLeaderTarget);
            Assert.Equal(0, cfm.LastLeaderWaitCount);
            Assert.Equal(0.0, cfm.LastLeaderWaitMs);
            Assert.Equal(0L, cfm.BatchWaitSpins);

            // Unbalanced EndCfmSession must clamp at 0.
            cfm.EndCfmSession();
            cfm.EndCfmSession();
            Assert.Equal(0, cfm.ActiveCfmSessions);
        }

        [Fact]
        public void CfmBatcher_QueuedCancellation_RemovesBeforeRun_AndCompletesPeersNormally()
        {
            var executedT = new ConcurrentQueue<float>();
            using var firstEntered = new ManualResetEventSlim(false);
            using var releaseFirst = new ManualResetEventSlim(false);
            int callIndex = 0;

            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    executedT.Enqueue(inp.T);
                    if (Interlocked.Increment(ref callIndex) == 1)
                    {
                        firstEntered.Set();
                        releaseFirst.Wait(5000);
                    }
                    return MakeTaggedVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    foreach (var inp in inputs) executedT.Enqueue(inp.T);
                    return inputs.Select(MakeTaggedVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 10.0);

            var blocker = MakeCfmInput(32, 0.1f);
            var cancelled = MakeCfmInput(32, 0.2f);
            var peer = MakeCfmInput(32, 0.3f);

            var tBlocker = new Thread(() => cfm.Step(blocker.X, blocker.Frames, blocker.T, blocker.StaticCond));
            tBlocker.Start();
            Assert.True(firstEntered.Wait(5000));

            using var cts = new CancellationTokenSource();
            Exception? cancelEx = null;
            float[]? peerOut = null;

            var tCancel = new Thread(() =>
            {
                try { cfm.Step(cancelled.X, cancelled.Frames, cancelled.T, cancelled.StaticCond, cts.Token, BatchPriority.Normal); }
                catch (Exception ex) { cancelEx = ex; }
            });
            var tPeer = new Thread(() =>
                peerOut = cfm.Step(peer.X, peer.Frames, peer.T, peer.StaticCond, default, BatchPriority.Normal));

            tCancel.Start();
            tPeer.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 2));

            // Cancel while queued; caller must exit with OperationCanceledException before blocker releases.
            cts.Cancel();
            Assert.True(tCancel.Join(5000));
            Assert.IsAssignableFrom<OperationCanceledException>(cancelEx);
            Assert.Equal(1L, cfm.CancelledBeforeRun);
            Assert.Equal(1, cfm.QueuedCount);

            releaseFirst.Set();
            tBlocker.Join();
            tPeer.Join();

            Assert.NotNull(peerOut);
            Assert.Equal(0.3f, peerOut![0]);
            Assert.DoesNotContain(0.2f, executedT);
            Assert.Contains(0.3f, executedT);
        }

        [Fact]
        public void CfmBatcher_RunningCancellation_LetsPassCompleteWithoutFailingPeers()
        {
            using var entered = new ManualResetEventSlim(false);
            using var release = new ManualResetEventSlim(false);

            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    entered.Set();
                    release.Wait(5000);
                    return MakeTaggedVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    entered.Set();
                    release.Wait(5000);
                    return inputs.Select(MakeTaggedVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 0.0);

            using var cts = new CancellationTokenSource();
            var inp = MakeCfmInput(32, 0.4f);
            float[]? result = null;
            Exception? error = null;

            var t = new Thread(() =>
            {
                try { result = cfm.Step(inp.X, inp.Frames, inp.T, inp.StaticCond, cts.Token, BatchPriority.High); }
                catch (Exception ex) { error = ex; }
            });
            t.Start();
            Assert.True(entered.Wait(5000));

            // Cancel while already Running: pass completes cleanly without incrementing CancelledBeforeRun.
            cts.Cancel();
            release.Set();
            t.Join();

            Assert.Null(error);
            Assert.NotNull(result);
            Assert.Equal(0.4f, result![0]);
            Assert.Equal(0L, cfm.CancelledBeforeRun);
        }

        [Fact]
        public void CfmBatcher_HighPriorityDequeuesAheadOfNormal_AndAntiStarvationRunsNormalAfterCap()
        {
            var batchOrder = new ConcurrentQueue<float[]>();
            using var blockerEntered = new ManualResetEventSlim(false);
            using var releaseBlocker = new ManualResetEventSlim(false);
            int execCount = 0;

            // MaxBatchFrames=100 with 100-frame items ensures 1 item per batch so execution order is exact.
            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    batchOrder.Enqueue(new[] { inp.T });
                    if (Interlocked.Increment(ref execCount) == 1)
                    {
                        blockerEntered.Set();
                        releaseBlocker.Wait(5000);
                    }
                    return MakeTaggedVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    batchOrder.Enqueue(inputs.Select(x => x.T).ToArray());
                    return inputs.Select(MakeTaggedVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 100,
                batchWaitMs: 0.0,
                maxConsecutiveHighBatches: 2);

            var blocker = MakeCfmInput(100, 0.0f);
            var tBlocker = new Thread(() => cfm.Step(blocker.X, blocker.Frames, blocker.T, blocker.StaticCond));
            tBlocker.Start();
            Assert.True(blockerEntered.Wait(5000));

            // Enqueue 1 Normal item first, then 3 High items while blocker is running.
            var normal1 = MakeCfmInput(100, 10.0f);
            var high1 = MakeCfmInput(100, 1.0f);
            var high2 = MakeCfmInput(100, 2.0f);
            var high3 = MakeCfmInput(100, 3.0f);

            var tN1 = new Thread(() => cfm.Step(normal1.X, normal1.Frames, normal1.T, normal1.StaticCond, default, BatchPriority.Normal));
            tN1.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 1));

            var tH1 = new Thread(() => cfm.Step(high1.X, high1.Frames, high1.T, high1.StaticCond, default, BatchPriority.High));
            tH1.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 2));

            var tH2 = new Thread(() => cfm.Step(high2.X, high2.Frames, high2.T, high2.StaticCond, default, BatchPriority.High));
            tH2.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 3));

            var tH3 = new Thread(() => cfm.Step(high3.X, high3.Frames, high3.T, high3.StaticCond, default, BatchPriority.High));
            tH3.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 4));

            releaseBlocker.Set();
            tBlocker.Join();
            tN1.Join();
            tH1.Join();
            tH2.Join();
            tH3.Join();

            // Expected order: blocker (0.0), High (1.0), High (2.0), anti-starvation Normal (10.0), High (3.0).
            var order = batchOrder.SelectMany(x => x).ToArray();
            Assert.Equal(new[] { 0.0f, 1.0f, 2.0f, 10.0f, 3.0f }, order);
        }

        [Fact]
        public void CfmBatcher_ValidationFailure_IsolatedOnCallerThread()
        {
            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: MakeTaggedVelocity,
                batchExecutor: inputs => inputs.Select(MakeTaggedVelocity).ToArray(),
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 0.0);

            Assert.Throws<ArgumentException>(() => cfm.Step(new float[10], 32, 0.5f, new float[1024 * 32]));
            var valid = MakeCfmInput(32, 0.5f);
            var ok = cfm.Step(valid.X, valid.Frames, valid.T, valid.StaticCond);
            Assert.Equal(0.5f, ok[0]);
        }

        private sealed class PriorityTrackingCfmStep : IV5CfmStep
        {
            public string ComputeBackend => "priority-tracking-fake";
            public int BeginCount;
            public int EndCount;
            public readonly List<(BatchPriority Priority, CancellationToken Token)> Observed = new();

            public void BeginCfmSession() => BeginCount++;
            public void EndCfmSession() => EndCount++;

            public float[] Step(float[] x, int frames, float t, float[] staticCond)
                => Step(x, frames, t, staticCond, default, BatchPriority.Normal);

            public float[] Step(float[] x, int frames, float t, float[] staticCond,
                CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Observed.Add((priority, cancellationToken));
                return new float[x.Length];
            }
        }

        [Fact]
        public void RunV5CfmInferenceStatic_ForwardsSessionScopePriorityAndCancellation()
        {
            const int melCh = 100;
            const int frames = 8;
            const int promptLen = 2;
            const int steps = 4;
            var stat = new float[frames * 1024];
            var neg = new float[frames * 1024];

            var tracker = new PriorityTrackingCfmStep();
            using var engine = new InferenceEngineV2 { NoiseSource = len => new float[len] };
            SetCfmStepBackend(engine, tracker);

            using var cts = new CancellationTokenSource();
            engine.RunV5CfmInferenceStatic(stat, neg, frames, promptLen, steps, cfg: 0f, melCh, 1.0f / steps,
                cts.Token, BatchPriority.High);

            Assert.Equal(1, tracker.BeginCount);
            Assert.Equal(1, tracker.EndCount);
            Assert.Equal(steps, tracker.Observed.Count);
            Assert.All(tracker.Observed, o =>
            {
                Assert.Equal(BatchPriority.High, o.Priority);
                Assert.Equal(cts.Token, o.Token);
            });

            cts.Cancel();
            Assert.Throws<OperationCanceledException>(() =>
                engine.RunV5CfmInferenceStatic(stat, neg, frames, promptLen, steps, cfg: 0f, melCh, 1.0f / steps,
                    cts.Token, BatchPriority.High));
            Assert.Equal(tracker.BeginCount, tracker.EndCount);
        }

        private static float[] FakeCfmVelocity(V5CfmStepInput input)
        {
            var res = new float[100 * input.Frames];
            float bias = input.StaticCond.Length > 0 ? input.StaticCond[0] : 0f;
            for (int i = 0; i < res.Length; i++)
                res[i] = 0.25f * input.X[i] + bias + 0.1f * input.T;
            return res;
        }

        private static V5CfmStepInput MakeTaggedCondInput(int frames, float t, float condTag)
        {
            var x = RandomArray(100 * frames, (int)(condTag * 1000) + frames);
            var cond = new float[1024 * frames];
            cond[0] = condTag;
            return new V5CfmStepInput(x, frames, t, cond);
        }

        [Fact]
        public async Task CfmBatcher_TwoConcurrentStepPairsWithinFrameBudget_CoalesceIntoB4()
        {
            var batchSizes = new ConcurrentQueue<int>();
            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: FakeCfmVelocity,
                batchExecutor: inputs =>
                {
                    batchSizes.Enqueue(inputs.Count);
                    Thread.Sleep(4);
                    return inputs.Select(FakeCfmVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 25.0);

            const int framesA = 48, framesB = 64;
            var posA = RandomArray(1024 * framesA, 1001); posA[0] = 0.3f;
            var negA = RandomArray(1024 * framesA, 1002); negA[0] = -0.3f;
            var posB = RandomArray(1024 * framesB, 1003); posB[0] = 0.6f;
            var negB = RandomArray(1024 * framesB, 1004); negB[0] = -0.6f;

            using var startBarrier = new Barrier(2);
            cfm.BeginCfmSession();
            cfm.BeginCfmSession();
            try
            {
                var taskA = Task.Factory.StartNew(() =>
                {
                    Assert.True(startBarrier.SignalAndWait(TimeSpan.FromSeconds(10)));
                    for (int step = 0; step < 4; step++)
                    {
                        var x = RandomArray(100 * framesA, 1100 + step);
                        float t = step * 0.25f;
                        var (gotPos, gotNeg) = cfm.StepPair(x, framesA, t, posA, negA, default, BatchPriority.Normal);
                        Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, framesA, t, posA)), gotPos);
                        Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, framesA, t, negA)), gotNeg);
                    }
                }, TaskCreationOptions.LongRunning);

                var taskB = Task.Factory.StartNew(() =>
                {
                    Assert.True(startBarrier.SignalAndWait(TimeSpan.FromSeconds(10)));
                    for (int step = 0; step < 4; step++)
                    {
                        var x = RandomArray(100 * framesB, 1200 + step);
                        float t = step * 0.25f;
                        var (gotPos, gotNeg) = cfm.StepPair(x, framesB, t, posB, negB, default, BatchPriority.Normal);
                        Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, framesB, t, posB)), gotPos);
                        Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, framesB, t, negB)), gotNeg);
                    }
                }, TaskCreationOptions.LongRunning);

                await Task.WhenAll(taskA, taskB);
            }
            finally
            {
                cfm.EndCfmSession();
                cfm.EndCfmSession();
            }

            Assert.Contains(4, batchSizes);
        }

        [Fact]
        public void CfmBatcher_SoloStepPair_CompletesWithZeroLeaderWait()
        {
            var batchSizes = new List<int>();
            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    batchSizes.Add(1);
                    return FakeCfmVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    batchSizes.Add(inputs.Count);
                    return inputs.Select(FakeCfmVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 50.0);

            const int frames = 16;
            var pos = RandomArray(1024 * frames, 2001); pos[0] = 0.5f;
            var neg = RandomArray(1024 * frames, 2002); neg[0] = -0.5f;

            cfm.BeginCfmSession();
            try
            {
                for (int step = 0; step < 4; step++)
                {
                    var x = RandomArray(100 * frames, 2100 + step);
                    float t = step * 0.25f;
                    var (gotPos, gotNeg) = cfm.StepPair(x, frames, t, pos, neg, default, BatchPriority.High);
                    Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, t, pos)), gotPos);
                    Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, t, neg)), gotNeg);
                    Assert.Equal(2, cfm.LastLeaderTarget);
                    Assert.Equal(0, cfm.LastLeaderWaitCount);
                    Assert.Equal(0.0, cfm.LastLeaderWaitMs);
                }
            }
            finally
            {
                cfm.EndCfmSession();
            }

            Assert.Equal(4, batchSizes.Count);
            Assert.All(batchSizes, s => Assert.Equal(2, s));
        }

        [Fact]
        public void CfmBatcher_StepPair_FrameBudget_SplitsPairsAtomically_AndAllowsOversizedSinglePair()
        {
            var observedBatches = new ConcurrentQueue<int[]>();
            using var firstEntered = new ManualResetEventSlim(false);
            using var releaseFirst = new ManualResetEventSlim(false);
            int callIndex = 0;

            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    observedBatches.Enqueue(new[] { inp.Frames });
                    if (Interlocked.Increment(ref callIndex) == 1)
                    {
                        firstEntered.Set();
                        releaseFirst.Wait(5000);
                    }
                    return MakeTaggedVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    observedBatches.Enqueue(inputs.Select(x => x.Frames).ToArray());
                    return inputs.Select(MakeTaggedVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 500,
                batchWaitMs: 20.0);

            // 1. Hold leader, enqueue two 200-frame pairs (each pair = 400 frames; combined = 800 > 500).
            var blocker = MakeCfmInput(10, 0.1f);
            var tBlocker = new Thread(() => cfm.Step(blocker.X, blocker.Frames, blocker.T, blocker.StaticCond));
            tBlocker.Start();
            Assert.True(firstEntered.Wait(5000));

            var xA = new float[100 * 200];
            var posA = new float[1024 * 200];
            var negA = new float[1024 * 200];
            var xB = new float[100 * 200];
            var posB = new float[1024 * 200];
            var negB = new float[1024 * 200];

            (float[] Pos, float[] Neg) resA = default, resB = default;
            var tA = new Thread(() => resA = cfm.StepPair(xA, 200, 0.2f, posA, negA));
            var tB = new Thread(() => resB = cfm.StepPair(xB, 200, 0.3f, posB, negB));
            tA.Start();
            tB.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 2));

            releaseFirst.Set();
            tBlocker.Join();
            tA.Join();
            tB.Join();

            Assert.Equal(0.2f, resA.Pos![0]);
            Assert.Equal(0.2f, resA.Neg![0]);
            Assert.Equal(0.3f, resB.Pos![0]);
            Assert.Equal(0.3f, resB.Neg![0]);

            var batches = observedBatches.ToArray();
            Assert.Equal(3, batches.Length);
            Assert.Equal(new[] { 10 }, batches[0]);
            // Each pair stayed atomic (B=2) and never exceeded MaxBatchFrames (500).
            Assert.Equal(new[] { 200, 200 }, batches[1]);
            Assert.Equal(new[] { 200, 200 }, batches[2]);

            // 2. A single StepPair whose 2-slot frame sum (2 * 400 = 800 > 500) exceeds MaxBatchFrames
            // must still execute cleanly as one atomic B=2 submission without deadlock.
            var xOver = new float[100 * 400];
            var posOver = new float[1024 * 400];
            var negOver = new float[1024 * 400];
            var (overPos, overNeg) = cfm.StepPair(xOver, 400, 0.75f, posOver, negOver);
            Assert.Equal(0.75f, overPos[0]);
            Assert.Equal(0.75f, overNeg[0]);
            Assert.Equal(new[] { 400, 400 }, observedBatches.Last());
        }

        [Fact]
        public async Task CfmBatcher_MixedStepAndStepPair_PacksWithoutSplittingOrStarvation()
        {
            using var firstBatchEntered = new ManualResetEventSlim(false);
            using var releaseFirstBatch = new ManualResetEventSlim(false);
            int batchCallIndex = 0;
            var recordedBatches = new ConcurrentQueue<V5CfmStepInput[]>();

            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: input =>
                {
                    int idx = Interlocked.Increment(ref batchCallIndex);
                    recordedBatches.Enqueue(new[] { input });
                    if (idx == 1)
                    {
                        firstBatchEntered.Set();
                        releaseFirstBatch.Wait(TimeSpan.FromSeconds(5));
                    }
                    return FakeCfmVelocity(input);
                },
                batchExecutor: inputs =>
                {
                    Interlocked.Increment(ref batchCallIndex);
                    recordedBatches.Enqueue(inputs.ToArray());
                    return inputs.Select(FakeCfmVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 2.0);

            const int frames = 4;
            var gateIn = MakeTaggedCondInput(frames, 0.1f, 0.1f);
            var step1In = MakeTaggedCondInput(frames, 0.25f, 1.0f);
            var pair1Pos = MakeTaggedCondInput(frames, 0.25f, 2.1f);
            var pair1Neg = new V5CfmStepInput(pair1Pos.X, frames, 0.25f, MakeTaggedCondInput(frames, 0.25f, 2.2f).StaticCond);
            var pair2Pos = MakeTaggedCondInput(frames, 0.25f, 3.1f);
            var pair2Neg = new V5CfmStepInput(pair2Pos.X, frames, 0.25f, MakeTaggedCondInput(frames, 0.25f, 3.2f).StaticCond);

            var gateTask = Task.Factory.StartNew(() => cfm.Step(gateIn.X, frames, gateIn.T, gateIn.StaticCond), TaskCreationOptions.LongRunning);
            Assert.True(firstBatchEntered.Wait(TimeSpan.FromSeconds(5)));

            var tStep1 = Task.Factory.StartNew(() => cfm.Step(step1In.X, frames, step1In.T, step1In.StaticCond), TaskCreationOptions.LongRunning);
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 1));
            var tPair1 = Task.Factory.StartNew(() => cfm.StepPair(pair1Pos.X, frames, pair1Pos.T, pair1Pos.StaticCond, pair1Neg.StaticCond), TaskCreationOptions.LongRunning);
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 2));
            var tPair2 = Task.Factory.StartNew(() => cfm.StepPair(pair2Pos.X, frames, pair2Pos.T, pair2Pos.StaticCond, pair2Neg.StaticCond), TaskCreationOptions.LongRunning);
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 3));

            releaseFirstBatch.Set();

            await gateTask;
            Assert.Equal(FakeCfmVelocity(step1In), await tStep1);
            var rPair1 = await tPair1;
            Assert.Equal(FakeCfmVelocity(pair1Pos), rPair1.Positive);
            Assert.Equal(FakeCfmVelocity(pair1Neg), rPair1.Negative);
            var rPair2 = await tPair2;
            Assert.Equal(FakeCfmVelocity(pair2Pos), rPair2.Positive);
            Assert.Equal(FakeCfmVelocity(pair2Neg), rPair2.Negative);

            var batches = recordedBatches.ToArray();
            Assert.Equal(3, batches.Length);
            Assert.Single(batches[0]);
            // Second batch packs Step(1) + Pair1(2) = 3 slots and leaves Pair2(2) queued for batch 3!
            Assert.Equal(3, batches[1].Length);
            Assert.Same(step1In.StaticCond, batches[1][0].StaticCond);
            Assert.Same(pair1Pos.StaticCond, batches[1][1].StaticCond);
            Assert.Same(pair1Neg.StaticCond, batches[1][2].StaticCond);
            // Third batch executes Pair2(2) atomically.
            Assert.Equal(2, batches[2].Length);
            Assert.Same(pair2Pos.StaticCond, batches[2][0].StaticCond);
            Assert.Same(pair2Neg.StaticCond, batches[2][1].StaticCond);
        }

        [Fact]
        public async Task CfmBatcher_MixedCfgAndNonCfgSessions_CoalesceWithoutSpuriousLeaderTimeout()
        {
            var observedBatchSizes = new ConcurrentQueue<int>();
            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    observedBatchSizes.Enqueue(1);
                    return FakeCfmVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    observedBatchSizes.Enqueue(inputs.Count);
                    return inputs.Select(FakeCfmVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 50.0);

            const int frames = 16;
            var pos = RandomArray(1024 * frames, 2501); pos[0] = 0.4f;
            var neg = RandomArray(1024 * frames, 2502); neg[0] = -0.4f;
            var singleCond = RandomArray(1024 * frames, 2503); singleCond[0] = 0.9f;
            var xCfg = RandomArray(100 * frames, 2504);
            var xNonCfg = RandomArray(100 * frames, 2505);

            // Warm up JIT.
            cfm.Step(xNonCfg, frames, 0f, singleCond);
            while (observedBatchSizes.TryDequeue(out _)) { }

            cfm.BeginCfmSession();
            cfm.BeginCfmSession();
            var sw = Stopwatch.StartNew();
            try
            {
                using var barrier = new Barrier(2);
                var cfgTask = Task.Factory.StartNew(() =>
                {
                    for (int s = 0; s < 4; s++)
                    {
                        barrier.SignalAndWait();
                        cfm.StepPair(xCfg, frames, s * 0.25f, pos, neg);
                    }
                }, TaskCreationOptions.LongRunning);

                var nonCfgTask = Task.Factory.StartNew(() =>
                {
                    for (int s = 0; s < 4; s++)
                    {
                        barrier.SignalAndWait();
                        cfm.Step(xNonCfg, frames, s * 0.25f, singleCond);
                    }
                }, TaskCreationOptions.LongRunning);

                await Task.WhenAll(cfgTask, nonCfgTask);
            }
            finally
            {
                cfm.EndCfmSession();
            }
            sw.Stop();

            // With batchWaitMs=50ms and 4 steps, phantom leader timeouts would take >= 200ms.
            // Because StepPair enters the same coalescer, both sessions coalesce into B=3 immediately.
            Assert.Contains(3, observedBatchSizes);
            Assert.True(sw.ElapsedMilliseconds < 150, $"Mixed CFG + non-CFG waited unexpectedly: {sw.ElapsedMilliseconds}ms");

            // After CFG session ends, solo non-CFG session dispatches with zero wait.
            cfm.Step(xNonCfg, frames, 0.5f, singleCond);
            Assert.Equal(1, cfm.LastLeaderTarget);
            Assert.Equal(0, cfm.LastLeaderWaitCount);
            Assert.Equal(0.0, cfm.LastLeaderWaitMs);
            cfm.EndCfmSession();
        }

        [Fact]
        public void CfmBatcher_StepPair_HighPriorityPreemptsNormal_AndAntiStarvationRunsNormalAfterCap()
        {
            var batchOrder = new ConcurrentQueue<float[]>();
            using var blockerEntered = new ManualResetEventSlim(false);
            using var releaseBlocker = new ManualResetEventSlim(false);
            int execCount = 0;

            // MaxBatchFrames=100 with 60-frame pairs (120 frames/pair) ensures 1 pair per batch.
            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    batchOrder.Enqueue(new[] { inp.T });
                    if (Interlocked.Increment(ref execCount) == 1)
                    {
                        blockerEntered.Set();
                        releaseBlocker.Wait(5000);
                    }
                    return MakeTaggedVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    batchOrder.Enqueue(new[] { inputs[0].T });
                    return inputs.Select(MakeTaggedVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 100,
                batchWaitMs: 0.0,
                maxConsecutiveHighBatches: 2);

            var blocker = MakeCfmInput(100, 0.0f);
            var tBlocker = new Thread(() => cfm.Step(blocker.X, blocker.Frames, blocker.T, blocker.StaticCond));
            tBlocker.Start();
            Assert.True(blockerEntered.Wait(5000));

            var x = new float[100 * 60];
            var pos = new float[1024 * 60];
            var neg = new float[1024 * 60];

            var tN1 = new Thread(() => cfm.StepPair(x, 60, 10.0f, pos, neg, default, BatchPriority.Normal));
            tN1.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 1));

            var tH1 = new Thread(() => cfm.StepPair(x, 60, 1.0f, pos, neg, default, BatchPriority.High));
            tH1.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 2));

            var tH2 = new Thread(() => cfm.StepPair(x, 60, 2.0f, pos, neg, default, BatchPriority.High));
            tH2.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 3));

            var tH3 = new Thread(() => cfm.StepPair(x, 60, 3.0f, pos, neg, default, BatchPriority.High));
            tH3.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 4));

            releaseBlocker.Set();
            tBlocker.Join();
            tN1.Join();
            tH1.Join();
            tH2.Join();
            tH3.Join();

            var order = batchOrder.SelectMany(a => a).ToArray();
            Assert.Equal(new[] { 0.0f, 1.0f, 2.0f, 10.0f, 3.0f }, order);
        }

        [Fact]
        public void CfmBatcher_StepPair_QueuedCancellation_RemovesInO1BeforeRun_AndCompletesPeer()
        {
            var executedT = new ConcurrentQueue<float>();
            using var firstEntered = new ManualResetEventSlim(false);
            using var releaseFirst = new ManualResetEventSlim(false);
            int callIndex = 0;

            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    executedT.Enqueue(inp.T);
                    if (Interlocked.Increment(ref callIndex) == 1)
                    {
                        firstEntered.Set();
                        releaseFirst.Wait(5000);
                    }
                    return MakeTaggedVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    foreach (var inp in inputs) executedT.Enqueue(inp.T);
                    return inputs.Select(MakeTaggedVelocity).ToArray();
                },
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 10.0);

            var blocker = MakeCfmInput(32, 0.1f);
            var tBlocker = new Thread(() => cfm.Step(blocker.X, blocker.Frames, blocker.T, blocker.StaticCond));
            tBlocker.Start();
            Assert.True(firstEntered.Wait(5000));

            using var cts = new CancellationTokenSource();
            Exception? cancelEx = null;
            (float[] Pos, float[] Neg) peerOut = default;

            var x = new float[100 * 32];
            var pos = new float[1024 * 32];
            var neg = new float[1024 * 32];

            var tCancel = new Thread(() =>
            {
                try { cfm.StepPair(x, 32, 0.2f, pos, neg, cts.Token, BatchPriority.Normal); }
                catch (Exception ex) { cancelEx = ex; }
            });
            var tPeer = new Thread(() =>
                peerOut = cfm.StepPair(x, 32, 0.3f, pos, neg, default, BatchPriority.Normal));

            tCancel.Start();
            tPeer.Start();
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 2));

            cts.Cancel();
            Assert.True(tCancel.Join(5000));
            Assert.IsAssignableFrom<OperationCanceledException>(cancelEx);
            Assert.Equal(1L, cfm.CancelledBeforeRun);
            Assert.Equal(1, cfm.QueuedCount);

            releaseFirst.Set();
            tBlocker.Join();
            tPeer.Join();

            Assert.NotNull(peerOut.Pos);
            Assert.NotNull(peerOut.Neg);
            Assert.Equal(0.3f, peerOut.Pos[0]);
            Assert.Equal(0.3f, peerOut.Neg[0]);
            Assert.DoesNotContain(0.2f, executedT);
            Assert.Contains(0.3f, executedT);
        }

        [Fact]
        public void CfmBatcher_StepPair_BatchSize1_FallsBackDirectly_AndHonorsCancellationAndValidation()
        {
            int singleCalls = 0;
            int batchCalls = 0;
            int lastBatchSize = 0;
            using var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: inp =>
                {
                    singleCalls++;
                    return FakeCfmVelocity(inp);
                },
                batchExecutor: inputs =>
                {
                    batchCalls++;
                    lastBatchSize = inputs.Count;
                    return inputs.Select(FakeCfmVelocity).ToArray();
                },
                batchSize: 1,
                maxBatchFrames: 1536,
                batchWaitMs: 5.0);

            const int frames = 4;
            var x = RandomArray(100 * frames, 3001);
            var pos = RandomArray(1024 * frames, 3002);
            var neg = RandomArray(1024 * frames, 3003);

            var singleOut = cfm.Step(x, frames, 0.5f, pos);
            Assert.Equal(1, singleCalls);
            Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, 0.5f, pos)), singleOut);

            var pairOut = cfm.StepPair(x, frames, 0.5f, pos, neg);
            Assert.Equal(1, batchCalls);
            Assert.Equal(2, lastBatchSize);
            Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, 0.5f, pos)), pairOut.Positive);
            Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, 0.5f, neg)), pairOut.Negative);

            using var cts = new CancellationTokenSource();
            cts.Cancel();
            Assert.Throws<OperationCanceledException>(() => cfm.StepPair(x, frames, 0.5f, pos, neg, cts.Token));
            Assert.Throws<ArgumentException>(() => cfm.StepPair(x, frames, 0.5f, pos, new float[10]));
        }

        [Fact]
        public async Task CfmBatcher_Dispose_WakesStepAndStepPairWaitersWithObjectDisposedException()
        {
            using var leaderEntered = new ManualResetEventSlim(false);
            using var releaseLeader = new ManualResetEventSlim(false);

            var cfm = VulkanV5CfmStep.CreateForBatcherTesting(
                singleExecutor: input =>
                {
                    leaderEntered.Set();
                    releaseLeader.Wait(TimeSpan.FromSeconds(5));
                    return FakeCfmVelocity(input);
                },
                batchExecutor: inputs => inputs.Select(FakeCfmVelocity).ToArray(),
                batchSize: 4,
                maxBatchFrames: 1536,
                batchWaitMs: 0.0);

            const int frames = 4;
            var x = RandomArray(100 * frames, 4001);
            var pos = RandomArray(1024 * frames, 4002);
            var neg = RandomArray(1024 * frames, 4003);

            var leaderTask = Task.Factory.StartNew(() => cfm.Step(x, frames, 0.1f, pos), TaskCreationOptions.LongRunning);
            Assert.True(leaderEntered.Wait(TimeSpan.FromSeconds(5)));

            var stepWaiter = Task.Factory.StartNew(() => cfm.Step(x, frames, 0.1f, pos), TaskCreationOptions.LongRunning);
            var pairWaiter = Task.Factory.StartNew(() => cfm.StepPair(x, frames, 0.1f, pos, neg), TaskCreationOptions.LongRunning);
            Assert.True(SpinUntilCount(() => cfm.QueuedCount, 2));

            cfm.Dispose();
            releaseLeader.Set();

            await leaderTask;
            await Assert.ThrowsAsync<ObjectDisposedException>(() => stepWaiter);
            await Assert.ThrowsAsync<ObjectDisposedException>(() => pairWaiter);
            Assert.Throws<ObjectDisposedException>(() => cfm.Step(x, frames, 0.1f, pos));
            Assert.Throws<ObjectDisposedException>(() => cfm.StepPair(x, frames, 0.1f, pos, neg));
        }

        private sealed class FakeDeviceBuffer : IDisposable
        {
            public FakeDeviceBuffer(ulong size) => Size = size;
            public ulong Size { get; }
            public bool Disposed { get; private set; }
            public void Dispose() => Disposed = true;
        }

        [Fact]
        public void StaticCondLruCache_ThreeAlternatingStepPairStreams_UploadsOncePerStreamAndDisposesCleanly()
        {
            var allocated = new List<FakeDeviceBuffer>();
            var cache = new StaticCondLruCache<FakeDeviceBuffer>(
                capacity: VulkanV5CfmStep.StaticCacheCapacity,
                maxBatchSize: VulkanV5CfmStep.MaxBatchSize,
                allocate: size =>
                {
                    var buf = new FakeDeviceBuffer(size);
                    allocated.Add(buf);
                    return buf;
                },
                getSize: buf => buf.Size);

            const ulong bytesPerFrame = 1024UL * 4UL;
            static ulong Align256(ulong v) => (v + 255UL) & ~255UL;

            // Three concurrent CFG streams (6 distinct staticCond arrays).
            var aPos = RandomArray(1024 * 64, 5001);
            var aNeg = RandomArray(1024 * 64, 5002);
            var bPos = RandomArray(1024 * 96, 5003);
            var bNeg = RandomArray(1024 * 96, 5004);
            var cPos = RandomArray(1024 * 128, 5005);
            var cNeg = RandomArray(1024 * 128, 5006);
            var x64 = new float[100 * 64];
            var x96 = new float[100 * 96];
            var x128 = new float[100 * 128];

            var batchAB = new[]
            {
                new V5CfmStepInput(x64, 64, 0f, aPos),
                new V5CfmStepInput(x64, 64, 0f, aNeg),
                new V5CfmStepInput(x96, 96, 0f, bPos),
                new V5CfmStepInput(x96, 96, 0f, bNeg),
            };
            var batchBC = new[]
            {
                new V5CfmStepInput(x96, 96, 0.25f, bPos),
                new V5CfmStepInput(x96, 96, 0.25f, bNeg),
                new V5CfmStepInput(x128, 128, 0f, cPos),
                new V5CfmStepInput(x128, 128, 0f, cNeg),
            };
            var batchCA = new[]
            {
                new V5CfmStepInput(x128, 128, 0.25f, cPos),
                new V5CfmStepInput(x128, 128, 0.25f, cNeg),
                new V5CfmStepInput(x64, 64, 0.25f, aPos),
                new V5CfmStepInput(x64, 64, 0.25f, aNeg),
            };

            // Step 0: A + B -> 4 H2D uploads.
            var plan1 = cache.PrepareBatch(batchAB, bytesPerFrame, Align256);
            Assert.False(plan1.ExactBStaticMatch);
            Assert.True(plan1.StagingBytes > 0);
            for (int i = 0; i < 4; i++)
                Assert.Equal(StaticSlotCopyAction.UploadToCacheAndBStatic, plan1.Slots[i].Action);
            cache.CommitBatch(batchAB, plan1);

            // Repeat exact same ordered batch A + B -> fast path (0 H2D, 0 D2D).
            var planExact = cache.PrepareBatch(batchAB, bytesPerFrame, Align256);
            Assert.True(planExact.ExactBStaticMatch);
            Assert.Equal(0UL, planExact.StagingBytes);
            cache.CommitBatch(batchAB, planExact);

            // Next batch: B + C -> B hits device-local cache (D2D), C uploads (H2D).
            var plan2 = cache.PrepareBatch(batchBC, bytesPerFrame, Align256);
            Assert.False(plan2.ExactBStaticMatch);
            Assert.Equal(StaticSlotCopyAction.CopyFromCacheToBStatic, plan2.Slots[0].Action);
            Assert.Equal(StaticSlotCopyAction.CopyFromCacheToBStatic, plan2.Slots[1].Action);
            Assert.Equal(StaticSlotCopyAction.UploadToCacheAndBStatic, plan2.Slots[2].Action);
            Assert.Equal(StaticSlotCopyAction.UploadToCacheAndBStatic, plan2.Slots[3].Action);
            cache.CommitBatch(batchBC, plan2);

            // Next batch: C + A -> ALL 4 hit device-local cache (D2D only, 0 staging bytes!).
            var plan3 = cache.PrepareBatch(batchCA, bytesPerFrame, Align256);
            Assert.False(plan3.ExactBStaticMatch);
            Assert.Equal(0UL, plan3.StagingBytes);
            for (int i = 0; i < 4; i++)
                Assert.Equal(StaticSlotCopyAction.CopyFromCacheToBStatic, plan3.Slots[i].Action);
            cache.CommitBatch(batchCA, plan3);

            // Next alternating batches (AB, BC, CA) -> ZERO H2D uploads!
            foreach (var batch in new[] { batchAB, batchBC, batchCA })
            {
                var plan = cache.PrepareBatch(batch, bytesPerFrame, Align256);
                Assert.False(plan.ExactBStaticMatch);
                Assert.Equal(0UL, plan.StagingBytes);
                for (int i = 0; i < 4; i++)
                    Assert.Equal(StaticSlotCopyAction.CopyFromCacheToBStatic, plan.Slots[i].Action);
                cache.CommitBatch(batch, plan);
            }

            // Simulating _batchWorkspace resize invalidates _bStatic layout but preserves device-local LRU entries.
            cache.InvalidateBStaticLayout();
            var planAfterResize = cache.PrepareBatch(batchCA, bytesPerFrame, Align256);
            Assert.False(planAfterResize.ExactBStaticMatch);
            Assert.Equal(0UL, planAfterResize.StagingBytes);
            for (int i = 0; i < 4; i++)
                Assert.Equal(StaticSlotCopyAction.CopyFromCacheToBStatic, planAfterResize.Slots[i].Action);
            cache.CommitBatch(batchCA, planAfterResize);

            Assert.Equal(6, allocated.Count);

            // Failed submission (no CommitBatch) must not mark new entry as cached.
            var dPos = RandomArray(1024 * 64, 5007);
            var dBatch = new[] { new V5CfmStepInput(x64, 64, 0f, dPos) };
            var failedPlan = cache.PrepareBatch(dBatch, bytesPerFrame, Align256);
            Assert.Equal(StaticSlotCopyAction.UploadToCacheAndBStatic, failedPlan.Slots[0].Action);
            // Do NOT call CommitBatch!
            var retryPlan = cache.PrepareBatch(dBatch, bytesPerFrame, Align256);
            Assert.Equal(StaticSlotCopyAction.UploadToCacheAndBStatic, retryPlan.Slots[0].Action);
            cache.CommitBatch(dBatch, retryPlan);

            // Dispose must release all allocated buffers.
            cache.Dispose();
            Assert.All(allocated, b => Assert.True(b.Disposed));
        }

        [Fact]
        public void StaticCondLruCache_EvictsDistinctVictimsForMultipleMissesInFullCache()
        {
            var allocated = new List<FakeDeviceBuffer>();
            using var cache = new StaticCondLruCache<FakeDeviceBuffer>(
                capacity: 4,
                maxBatchSize: 4,
                allocate: size =>
                {
                    var buf = new FakeDeviceBuffer(size);
                    allocated.Add(buf);
                    return buf;
                },
                getSize: buf => buf.Size);

            const ulong bytesPerFrame = 1024UL * 4UL;
            static ulong Align256(ulong v) => (v + 255UL) & ~255UL;
            var x = new float[100 * 16];

            // Fill all 4 cache slots.
            var first4 = Enumerable.Range(0, 4)
                .Select(i => new V5CfmStepInput(x, 16, 0f, RandomArray(1024 * 16, 6000 + i)))
                .ToArray();
            var p1 = cache.PrepareBatch(first4, bytesPerFrame, Align256);
            cache.CommitBatch(first4, p1);
            Assert.Equal(4, allocated.Count);

            // Now submit 2 hits (first4[2], first4[3]) + 2 misses (newA, newB) in one batch.
            // Must evict 2 DISTINCT slots (0 and 1), never colliding with each other or the 2 hits!
            var mixed = new[]
            {
                first4[2],
                new V5CfmStepInput(x, 16, 0.5f, RandomArray(1024 * 16, 6100)),
                first4[3],
                new V5CfmStepInput(x, 16, 0.5f, RandomArray(1024 * 16, 6101)),
            };
            var p2 = cache.PrepareBatch(mixed, bytesPerFrame, Align256);
            Assert.Equal(StaticSlotCopyAction.CopyFromCacheToBStatic, p2.Slots[0].Action);
            Assert.Equal(StaticSlotCopyAction.UploadToCacheAndBStatic, p2.Slots[1].Action);
            Assert.Equal(StaticSlotCopyAction.CopyFromCacheToBStatic, p2.Slots[2].Action);
            Assert.Equal(StaticSlotCopyAction.UploadToCacheAndBStatic, p2.Slots[3].Action);
            // All 4 slots must reference 4 distinct cache indices!
            var indices = new[] { p2.Slots[0].CacheIndex, p2.Slots[1].CacheIndex, p2.Slots[2].CacheIndex, p2.Slots[3].CacheIndex };
            Assert.Equal(4, indices.Distinct().Count());
            // Buffers were reused (same size 16 frames), so no new allocation needed.
            Assert.Equal(4, allocated.Count);
            cache.CommitBatch(mixed, p2);
        }

        [Fact]
        public void TransposeBatchInputs_DeduplicatesIdenticalXReferences_AndMatchesBaseline()
        {
            const int mel = 100;
            const int fA = 17, fB = 65;
            var xA = RandomArray(mel * fA, 7001);
            var xB = RandomArray(mel * fB, 7002);
            var cA1 = new float[1024 * fA];
            var cA2 = new float[1024 * fA];
            var cB1 = new float[1024 * fB];
            var cB2 = new float[1024 * fB];

            var inputs = new[]
            {
                new V5CfmStepInput(xA, fA, 0.25f, cA1),
                new V5CfmStepInput(xA, fA, 0.25f, cA2),
                new V5CfmStepInput(xB, fB, 0.50f, cB1),
                new V5CfmStepInput(xB, fB, 0.50f, cB2),
            };

            uint[] meta = new uint[inputs.Length * 4];
            int sumFrames = 0;
            for (int b = 0; b < inputs.Length; b++)
            {
                meta[b * 4 + 0] = (uint)sumFrames;
                meta[b * 4 + 1] = (uint)inputs[b].Frames;
                sumFrames += inputs[b].Frames;
            }

            var actual = new float[sumFrames * mel];
            int uniqueCount = VulkanV5CfmStep.TransposeBatchInputs(inputs, meta, actual);
            Assert.Equal(2, uniqueCount);

            var expected = new float[sumFrames * mel];
            for (int b = 0; b < inputs.Length; b++)
            {
                int baseT = (int)meta[b * 4 + 0];
                int f = inputs[b].Frames;
                for (int c = 0; c < mel; c++)
                {
                    int src = c * f;
                    for (int i = 0; i < f; i++)
                        expected[(baseT + i) * mel + c] = inputs[b].X[src + i];
                }
            }

            Assert.Equal(expected, actual);
        }

        [SkippableFact]
        public async Task VulkanCfmStepPair_ConcurrentCoalescing_F32_MatchesSequential()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "cfm_step.safetensors")), "cfm_step weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "cfm_step.safetensors");
            using var vk = VulkanV5CfmStep.Load(path, runtime, "f32", batchSize: 4);

            const int fA = 48, fB = 64, steps = 3;
            var posA = RandomArray(1024 * fA, 8001);
            var negA = RandomArray(1024 * fA, 8002);
            var posB = RandomArray(1024 * fB, 8003);
            var negB = RandomArray(1024 * fB, 8004);
            var xsA = Enumerable.Range(0, steps).Select(s => RandomArray(100 * fA, 8100 + s)).ToArray();
            var xsB = Enumerable.Range(0, steps).Select(s => RandomArray(100 * fB, 8200 + s)).ToArray();

            using var barrier = new Barrier(2);
            var resA = new (float[] Pos, float[] Neg)[steps];
            var resB = new (float[] Pos, float[] Neg)[steps];

            vk.BeginCfmSession();
            vk.BeginCfmSession();
            try
            {
                var tA = Task.Run(() =>
                {
                    for (int s = 0; s < steps; s++)
                    {
                        barrier.SignalAndWait();
                        resA[s] = vk.StepPair(xsA[s], fA, s * 0.25f, posA, negA);
                    }
                });
                var tB = Task.Run(() =>
                {
                    for (int s = 0; s < steps; s++)
                    {
                        barrier.SignalAndWait();
                        resB[s] = vk.StepPair(xsB[s], fB, s * 0.25f, posB, negB);
                    }
                });
                await Task.WhenAll(tA, tB);
            }
            finally
            {
                vk.EndCfmSession();
                vk.EndCfmSession();
            }

            for (int s = 0; s < steps; s++)
            {
                float t = s * 0.25f;
                var expPosA = vk.Step(xsA[s], fA, t, posA);
                var expNegA = vk.Step(xsA[s], fA, t, negA);
                var expPosB = vk.Step(xsB[s], fB, t, posB);
                var expNegB = vk.Step(xsB[s], fB, t, negB);

                var cmpPosA = Compare(expPosA, resA[s].Pos);
                var cmpNegA = Compare(expNegA, resA[s].Neg);
                var cmpPosB = Compare(expPosB, resB[s].Pos);
                var cmpNegB = Compare(expNegB, resB[s].Neg);

                Assert.True(cmpPosA.MaxAbs <= 1e-5 && cmpPosA.RelL2 <= 2e-5 && cmpPosA.Cos > 0.999999);
                Assert.True(cmpNegA.MaxAbs <= 1e-5 && cmpNegA.RelL2 <= 2e-5 && cmpNegA.Cos > 0.999999);
                Assert.True(cmpPosB.MaxAbs <= 1e-5 && cmpPosB.RelL2 <= 2e-5 && cmpPosB.Cos > 0.999999);
                Assert.True(cmpNegB.MaxAbs <= 1e-5 && cmpNegB.RelL2 <= 2e-5 && cmpNegB.Cos > 0.999999);
            }
        }
    }
}

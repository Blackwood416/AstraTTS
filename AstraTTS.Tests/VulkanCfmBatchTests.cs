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

        private static float[] FakeCfmVelocity(V5CfmStepInput input)
        {
            var output = new float[input.X.Length];
            float condTag = input.StaticCond[0];
            for (int i = 0; i < output.Length; i++)
                output[i] = input.X[i] * 0.5f + condTag + input.T * 0.25f + input.Frames * 0.001f;
            return output;
        }

        [Fact]
        public async Task CfmStepBatchCoalescer_TwoConcurrentStepPairs_CoalesceIntoSingleB4Batch()
        {
            var batchSizes = new ConcurrentBag<int>();
            using var coalescer = new CfmStepBatchCoalescer(
                maxStepBatchSize: 4,
                waitMs: 10.0,
                debug: false,
                executeSingle: input =>
                {
                    batchSizes.Add(1);
                    Thread.Sleep(5);
                    return FakeCfmVelocity(input);
                },
                executeBatch: inputs =>
                {
                    batchSizes.Add(inputs.Count);
                    Thread.Sleep(5);
                    var res = new float[inputs.Count][];
                    for (int i = 0; i < inputs.Count; i++) res[i] = FakeCfmVelocity(inputs[i]);
                    return res;
                });

            using var startBarrier = new Barrier(2);
            const int framesA = 8, framesB = 12;
            var posA = RandomArray(1024 * framesA, 1001); posA[0] = 1.1f;
            var negA = RandomArray(1024 * framesA, 1002); negA[0] = -1.1f;
            var posB = RandomArray(1024 * framesB, 1003); posB[0] = 2.2f;
            var negB = RandomArray(1024 * framesB, 1004); negB[0] = -2.2f;

            var taskA = Task.Factory.StartNew(() =>
            {
                Assert.True(startBarrier.SignalAndWait(TimeSpan.FromSeconds(10)));
                for (int step = 0; step < 4; step++)
                {
                    var x = RandomArray(100 * framesA, 1100 + step);
                    float t = step * 0.25f;
                    var (gotPos, gotNeg) = coalescer.StepPair(
                        new V5CfmStepInput(x, framesA, t, posA),
                        new V5CfmStepInput(x, framesA, t, negA));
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
                    var (gotPos, gotNeg) = coalescer.StepPair(
                        new V5CfmStepInput(x, framesB, t, posB),
                        new V5CfmStepInput(x, framesB, t, negB));
                    Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, framesB, t, posB)), gotPos);
                    Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, framesB, t, negB)), gotNeg);
                }
            }, TaskCreationOptions.LongRunning);

            await Task.WhenAll(taskA, taskB);
            Assert.Contains(4, batchSizes);
        }

        [Fact]
        public void CfmStepBatchCoalescer_SoloStepPair_CompletesWithoutWaitingForBatchWindow()
        {
            var batchSizes = new List<int>();
            using var coalescer = new CfmStepBatchCoalescer(
                maxStepBatchSize: 4,
                waitMs: 200.0,
                debug: false,
                executeSingle: input =>
                {
                    batchSizes.Add(1);
                    return FakeCfmVelocity(input);
                },
                executeBatch: inputs =>
                {
                    batchSizes.Add(inputs.Count);
                    var res = new float[inputs.Count][];
                    for (int i = 0; i < inputs.Count; i++) res[i] = FakeCfmVelocity(inputs[i]);
                    return res;
                });

            const int frames = 8;
            var pos = RandomArray(1024 * frames, 2001); pos[0] = 0.5f;
            var neg = RandomArray(1024 * frames, 2002); neg[0] = -0.5f;

            // Warm up JIT before measuring elapsed time.
            var warmupX = RandomArray(100 * frames, 2099);
            coalescer.StepPair(
                new V5CfmStepInput(warmupX, frames, 0.0f, pos),
                new V5CfmStepInput(warmupX, frames, 0.0f, neg));
            batchSizes.Clear();

            var sw = Stopwatch.StartNew();
            for (int step = 0; step < 6; step++)
            {
                var x = RandomArray(100 * frames, 2100 + step);
                float t = step * 0.125f;
                var (gotPos, gotNeg) = coalescer.StepPair(
                    new V5CfmStepInput(x, frames, t, pos),
                    new V5CfmStepInput(x, frames, t, neg));
                Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, t, pos)), gotPos);
                Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, t, neg)), gotNeg);
            }
            sw.Stop();

            Assert.Equal(6, batchSizes.Count);
            Assert.All(batchSizes, s => Assert.Equal(2, s));
            // If any step had waited for waitMs=200ms, 6 steps would take >= 200ms (or >= 1000ms).
            Assert.True(sw.ElapsedMilliseconds < 150, $"Solo StepPair waited unexpectedly: {sw.ElapsedMilliseconds}ms");
        }

        [Fact]
        public async Task CfmStepBatchCoalescer_MixedStepAndStepPair_PeeksWithoutSplittingOrStarvation()
        {
            using var firstBatchEntered = new ManualResetEventSlim(false);
            using var releaseFirstBatch = new ManualResetEventSlim(false);
            int batchCallIndex = 0;
            var recordedBatches = new ConcurrentQueue<V5CfmStepInput[]>();

            using var coalescer = new CfmStepBatchCoalescer(
                maxStepBatchSize: 4,
                waitMs: 2.0,
                debug: false,
                executeSingle: input =>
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
                executeBatch: inputs =>
                {
                    Interlocked.Increment(ref batchCallIndex);
                    recordedBatches.Enqueue(inputs.ToArray());
                    var res = new float[inputs.Count][];
                    for (int i = 0; i < inputs.Count; i++) res[i] = FakeCfmVelocity(inputs[i]);
                    return res;
                });

            const int frames = 4;
            V5CfmStepInput MakeInput(float tag)
            {
                var x = RandomArray(100 * frames, (int)(tag * 100));
                var c = new float[1024 * frames];
                c[0] = tag;
                return new V5CfmStepInput(x, frames, 0.25f, c);
            }

            // 1. Occupy the leader with a single Step so we can deterministically queue [Step(1), Pair(2), Pair(2)].
            static void WaitForSlots(CfmStepBatchCoalescer c, int expected)
            {
                var sw = Stopwatch.StartNew();
                while (c.ActiveStepSlots < expected && sw.ElapsedMilliseconds < 5000)
                    Thread.Sleep(1);
                Assert.Equal(expected, c.ActiveStepSlots);
            }

            var gateTask = Task.Factory.StartNew(() => coalescer.Step(MakeInput(0.1f)), TaskCreationOptions.LongRunning);
            Assert.True(firstBatchEntered.Wait(TimeSpan.FromSeconds(5)));

            var step1In = MakeInput(1.0f);
            var pair1Pos = MakeInput(2.1f);
            var pair1Neg = MakeInput(2.2f);
            var pair2Pos = MakeInput(3.1f);
            var pair2Neg = MakeInput(3.2f);

            var tStep1 = Task.Factory.StartNew(() => coalescer.Step(step1In), TaskCreationOptions.LongRunning);
            WaitForSlots(coalescer, 2);
            var tPair1 = Task.Factory.StartNew(() => coalescer.StepPair(pair1Pos, pair1Neg), TaskCreationOptions.LongRunning);
            WaitForSlots(coalescer, 4);
            var tPair2 = Task.Factory.StartNew(() => coalescer.StepPair(pair2Pos, pair2Neg), TaskCreationOptions.LongRunning);
            WaitForSlots(coalescer, 6);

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
        public void CfmStepBatchCoalescer_BatchSize1_FallsBackDirectly()
        {
            int singleCalls = 0;
            int batchCalls = 0;
            int lastBatchSize = 0;
            using var coalescer = new CfmStepBatchCoalescer(
                maxStepBatchSize: 1,
                waitMs: 5.0,
                debug: false,
                executeSingle: input =>
                {
                    singleCalls++;
                    return FakeCfmVelocity(input);
                },
                executeBatch: inputs =>
                {
                    batchCalls++;
                    lastBatchSize = inputs.Count;
                    var res = new float[inputs.Count][];
                    for (int i = 0; i < inputs.Count; i++) res[i] = FakeCfmVelocity(inputs[i]);
                    return res;
                });

            Assert.False(coalescer.StepBatchEnabled);
            const int frames = 4;
            var x = RandomArray(100 * frames, 3001);
            var pos = RandomArray(1024 * frames, 3002);
            var neg = RandomArray(1024 * frames, 3003);

            var singleOut = coalescer.Step(new V5CfmStepInput(x, frames, 0.5f, pos));
            Assert.Equal(1, singleCalls);
            Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, 0.5f, pos)), singleOut);

            var pairOut = coalescer.StepPair(
                new V5CfmStepInput(x, frames, 0.5f, pos),
                new V5CfmStepInput(x, frames, 0.5f, neg));
            Assert.Equal(1, batchCalls);
            Assert.Equal(2, lastBatchSize);
            Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, 0.5f, pos)), pairOut.Positive);
            Assert.Equal(FakeCfmVelocity(new V5CfmStepInput(x, frames, 0.5f, neg)), pairOut.Negative);
        }

        [Fact]
        public async Task CfmStepBatchCoalescer_Dispose_WakesStepAndStepPairWaitersWithObjectDisposedException()
        {
            using var leaderEntered = new ManualResetEventSlim(false);
            using var releaseLeader = new ManualResetEventSlim(false);

            var coalescer = new CfmStepBatchCoalescer(
                maxStepBatchSize: 4,
                waitMs: 0.0,
                debug: false,
                executeSingle: input =>
                {
                    leaderEntered.Set();
                    releaseLeader.Wait(TimeSpan.FromSeconds(5));
                    return FakeCfmVelocity(input);
                },
                executeBatch: inputs => inputs.Select(FakeCfmVelocity).ToArray());

            const int frames = 4;
            var x = RandomArray(100 * frames, 4001);
            var pos = RandomArray(1024 * frames, 4002);
            var neg = RandomArray(1024 * frames, 4003);
            var inpPos = new V5CfmStepInput(x, frames, 0.1f, pos);
            var inpNeg = new V5CfmStepInput(x, frames, 0.1f, neg);

            var leaderTask = Task.Factory.StartNew(() => coalescer.Step(inpPos), TaskCreationOptions.LongRunning);
            Assert.True(leaderEntered.Wait(TimeSpan.FromSeconds(5)));

            var stepWaiter = Task.Factory.StartNew(() => coalescer.Step(inpPos), TaskCreationOptions.LongRunning);
            var pairWaiter = Task.Factory.StartNew(() => coalescer.StepPair(inpPos, inpNeg), TaskCreationOptions.LongRunning);
            var sw = Stopwatch.StartNew();
            while (coalescer.ActiveStepSlots < 4 && sw.ElapsedMilliseconds < 5000)
                Thread.Sleep(1);
            Assert.Equal(4, coalescer.ActiveStepSlots);

            coalescer.Dispose();
            releaseLeader.Set();

            await leaderTask;
            await Assert.ThrowsAsync<ObjectDisposedException>(() => stepWaiter);
            await Assert.ThrowsAsync<ObjectDisposedException>(() => pairWaiter);
            Assert.Throws<ObjectDisposedException>(() => coalescer.Step(inpPos));
            Assert.Throws<ObjectDisposedException>(() => coalescer.StepPair(inpPos, inpNeg));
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

using System;
using System.IO;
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
    }
}

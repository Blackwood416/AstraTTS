using System;
using System.IO;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>M2 Vulkan cfm_cond / cfm_step parity tests (skippable without Vulkan or weights).</summary>
    [Collection("Vulkan")]
    public class VulkanCfmTests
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

        private static float[] Rand(int n, int seed)
        {
            var rng = new Random(seed);
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
            return a;
        }

        private static (double MaxAbs, double RelL2, double Cos) Compare(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            double maxAbs = 0, sumDiff = 0, sumRef = 0, sumAct = 0, dot = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"non-finite at {i}");
                double e = expected[i], a = actual[i], d = a - e;
                maxAbs = Math.Max(maxAbs, Math.Abs(d));
                sumDiff += d * d;
                sumRef += e * e;
                sumAct += a * a;
                dot += e * a;
            }
            double rel = Math.Sqrt(sumDiff / Math.Max(1e-30, sumRef));
            double cos = dot / Math.Max(1e-30, Math.Sqrt(sumRef * sumAct));
            return (maxAbs, rel, cos);
        }

        [SkippableFact]
        public void VulkanCfmCond_MatchesCpu()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "cfm_cond.safetensors")), "cfm_cond weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "cfm_cond.safetensors");
            var cpu = SafetensorsV5CfmCondition.Load(path);
            using var vk = VulkanV5CfmCondition.Load(path, runtime);
            const int T = 173;
            var promptX = Rand(100 * T, 11);
            var condition = Rand(T * 512, 12);
            var (cpuStatic, cpuNeg) = cpu.Compute(promptX, T, condition);
            var (vkStatic, vkNeg) = vk.Compute(promptX, T, condition);
            var c1 = Compare(cpuStatic, vkStatic);
            var c2 = Compare(cpuNeg, vkNeg);
            Console.WriteLine($"[VulkanCfmCond] T={T} static max={c1.MaxAbs:E3} rel={c1.RelL2:E3} cos={c1.Cos:F8} | neg max={c2.MaxAbs:E3} rel={c2.RelL2:E3} cos={c2.Cos:F8}");
            Assert.True(c1.RelL2 < 2e-4 && c1.Cos > 0.999999, $"static parity failed: rel={c1.RelL2:E3} max={c1.MaxAbs:E3} cos={c1.Cos:F8}");
            Assert.True(c2.RelL2 < 2e-4 && c2.Cos > 0.999999, $"negative parity failed: rel={c2.RelL2:E3} max={c2.MaxAbs:E3} cos={c2.Cos:F8}");
        }

        [SkippableFact]
        public void VulkanCfmStep_MatchesCpu()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "cfm_step.safetensors")), "cfm_step weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "cfm_step.safetensors");
            var cpu = SafetensorsV5CfmStep.Load(path);
            using var vk = VulkanV5CfmStep.Load(path, runtime);
            Assert.Equal("Vulkan F32", vk.ComputeBackend);
            const int T = 173;
            var x = Rand(100 * T, 21);
            var cond = Rand(T * 1024, 22);
            var cpuVel = cpu.Step(x, T, 0.25f, cond);
            var vkVel = vk.Step(x, T, 0.25f, cond);
            var c = Compare(cpuVel, vkVel);
            Console.WriteLine($"[VulkanCfmStep] T={T} velocity max={c.MaxAbs:E3} rel={c.RelL2:E3} cos={c.Cos:F8}");
            Assert.True(c.RelL2 < 1e-3 && c.Cos > 0.99999, $"velocity parity failed: rel={c.RelL2:E3} max={c.MaxAbs:E3} cos={c.Cos:F8}");
        }

        [SkippableFact]
        public void VulkanCfmStep_Fp16Mixed_MatchesCpu()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "cfm_step.safetensors")), "cfm_step weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;
            Skip.If(!VulkanV5CfmStep.SupportsFp16Mixed(runtime.Context.DeviceInfo), "FP16 8x8x16 cooperative matrix (subgroupSize=32) unavailable");

            string path = Path.Combine(models!, "cfm_step.safetensors");
            var cpu = SafetensorsV5CfmStep.Load(path);
            using var vk = VulkanV5CfmStep.Load(path, runtime, "fp16");
            Assert.Equal("Vulkan FP16-mixed", vk.ComputeBackend);

            foreach (int T in new[] { 173, 632 })
            {
                var x = Rand(100 * T, 21);
                var cond = Rand(T * 1024, 22);
                var cpuVel = cpu.Step(x, T, 0.25f, cond);
                var vkVel = vk.Step(x, T, 0.25f, cond);
                var c = Compare(cpuVel, vkVel);
                Console.WriteLine($"[VulkanCfmStep FP16-mixed] T={T} velocity max={c.MaxAbs:E3} rel={c.RelL2:E3} cos={c.Cos:F8}");
                Assert.True(c.RelL2 < 2e-4 && c.Cos > 0.999999,
                    $"FP16-mixed T={T} parity failed: rel={c.RelL2:E3} max={c.MaxAbs:E3} cos={c.Cos:F8}");
            }
        }
    }
}

using System;
using System.IO;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>M4 Vulkan v5_encp parity test (skippable without Vulkan or weights).</summary>
    [Collection("Vulkan")]
    public class VulkanEncpTests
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

        private static (double MaxAbs, double RelL2, double Cos) Compare(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            double maxAbs = 0, sumDiff = 0, sumRef = 0, sumAct = 0, dot = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"non-finite at {i}");
                double e = expected[i], a = actual[i], d = a - e;
                maxAbs = Math.Max(maxAbs, Math.Abs(d));
                sumDiff += d * d; sumRef += e * e; sumAct += a * a; dot += e * a;
            }
            double rel = Math.Sqrt(sumDiff / Math.Max(1e-30, sumRef));
            double cos = dot / Math.Max(1e-30, Math.Sqrt(sumRef * sumAct));
            return (maxAbs, rel, cos);
        }

        [SkippableFact]
        public void VulkanV5Encp_MatchesCpu()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "v5_encp.safetensors")), "v5_encp weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "v5_encp.safetensors");
            var cpu = SafetensorsV5Encp.Load(path);
            using var vk = VulkanV5Encp.Load(path, runtime);
            var rng = new Random(41);
            int tr = 210, tp = 105, tt = 116, pp = 18, pt = 36;
            var promptSem = new long[tp];
            var targetSem = new long[tt];
            var promptPh = new long[pp];
            var targetPh = new long[pt];
            for (int i = 0; i < tp; i++) promptSem[i] = rng.Next(1024);
            for (int i = 0; i < tt; i++) targetSem[i] = rng.Next(1024);
            for (int i = 0; i < pp; i++) promptPh[i] = rng.Next(732);
            for (int i = 0; i < pt; i++) targetPh[i] = rng.Next(732);
            var spec = new float[1025 * tr];
            for (int i = 0; i < spec.Length; i++) spec[i] = (float)(rng.NextDouble() * 2 - 1);

            // Mimic engine: first call with prompt as target (populates cache), second with different target.
            var c0 = cpu.Compute(promptSem, promptPh, promptSem, promptPh, spec, tr);
            var v0 = vk.Compute(promptSem, promptPh, promptSem, promptPh, spec, tr);
            var r0 = Compare(c0.FeaTodo, v0.FeaTodo);
            var c = cpu.Compute(promptSem, promptPh, targetSem, targetPh, spec, tr);
            var v = vk.Compute(promptSem, promptPh, targetSem, targetPh, spec, tr);
            var r1 = Compare(c.FeaRef, v.FeaRef);
            var r2 = Compare(c.FeaTodo, v.FeaTodo);
            var r3 = Compare(c.Ge, v.Ge);
            Console.WriteLine($"[VulkanV5Encp] call0 todo max={r0.MaxAbs:E3} rel={r0.RelL2:E3} cos={r0.Cos:F8} | feaRef max={r1.MaxAbs:E3} rel={r1.RelL2:E3} cos={r1.Cos:F8} | feaTodo max={r2.MaxAbs:E3} rel={r2.RelL2:E3} cos={r2.Cos:F8} | ge max={r3.MaxAbs:E3} rel={r3.RelL2:E3} cos={r3.Cos:F8}");
            Assert.Equal(c.FeaRefFrames, v.FeaRefFrames);
            Assert.Equal(c.FeaTodoFrames, v.FeaTodoFrames);
            Assert.True(r0.RelL2 < 2e-3 && r0.Cos > 0.99999, $"call0 todo parity failed: rel={r0.RelL2:E3} max={r0.MaxAbs:E3} cos={r0.Cos:F8}");
            Assert.True(r1.RelL2 < 2e-3 && r1.Cos > 0.99999, $"feaRef parity failed: rel={r1.RelL2:E3} max={r1.MaxAbs:E3} cos={r1.Cos:F8}");
            Assert.True(r2.RelL2 < 2e-3 && r2.Cos > 0.99999, $"feaTodo parity failed: rel={r2.RelL2:E3} max={r2.MaxAbs:E3} cos={r2.Cos:F8}");
            Assert.True(r3.RelL2 < 2e-3 && r3.Cos > 0.99999, $"ge parity failed: rel={r3.RelL2:E3} max={r3.MaxAbs:E3} cos={r3.Cos:F8}");
        }
    }
}

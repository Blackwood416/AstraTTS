using System;
using System.IO;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>M5 Vulkan gpt_encoder parity test (skippable without Vulkan or weights).</summary>
    [Collection("Vulkan")]
    public class VulkanGptEncoderTests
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

        private static (double MaxAbs, double RelL2, double Cos) CompareCache(float[] cpu, int cpuRows, float[] vk, int vkRows, int l)
        {
            // Both layouts are [24, 1, rows, 512]; compare the valid first l rows per layer.
            Assert.Equal(24 * cpuRows * 512, cpu.Length);
            Assert.Equal(24 * vkRows * 512, vk.Length);
            Assert.True(vkRows >= Math.Max(512, l));
            var refValid = new float[24 * l * 512];
            var actValid = new float[24 * l * 512];
            for (int layer = 0; layer < 24; layer++)
            {
                Array.Copy(cpu, (long)layer * cpuRows * 512, refValid, (long)layer * l * 512, (long)l * 512);
                Array.Copy(vk, (long)layer * vkRows * 512, actValid, (long)layer * l * 512, (long)l * 512);
            }
            // Padding rows beyond l must be zero in the Vulkan cache.
            for (int layer = 0; layer < 24; layer++)
                for (int r = l; r < vkRows; r++)
                    for (int c = 0; c < 512; c++)
                        Assert.Equal(0f, vk[(long)layer * vkRows * 512 + (long)r * 512 + c]);
            return Compare(refValid, actValid);
        }

        [SkippableFact]
        public void VulkanGptEncoder_MatchesCpu()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "gpt_encoder.safetensors")), "gpt_encoder weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "gpt_encoder.safetensors");
            var cpu = SafetensorsGptEncoder.Load(path);
            using var vk = VulkanGptEncoder.Load(path, runtime);

            foreach (var (t, p) in new[] { (12, 20), (105, 36) })
            {
                var rng = new Random(2027 + t);
                var phoneme = new long[t];
                var prompts = new long[p];
                for (int i = 0; i < t; i++) phoneme[i] = rng.Next(732);
                for (int i = 0; i < p; i++) prompts[i] = rng.Next(1025);
                var bert = new float[1024 * t];
                for (int i = 0; i < bert.Length; i++) bert[i] = (float)(rng.NextDouble() * 2 - 1);

                var c = cpu.Encode(phoneme, prompts, bert);
                var v = vk.Encode(phoneme, prompts, bert);

                int l = t + p;
                int vkRows = v.KCache.Length / (24 * 512);
                int cpuRows = c.KCache.Length / (24 * 512);
                var tv = Compare(c.TopkValues, v.TopkValues);
                var kc = CompareCache(c.KCache, cpuRows, v.KCache, vkRows, l);
                var vc = CompareCache(c.VCache, cpuRows, v.VCache, vkRows, l);
                int topIdxEqual = 0;
                for (int i = 0; i < c.TopkIndices.Length; i++)
                    if (c.TopkIndices[i] == v.TopkIndices[i]) topIdxEqual++;
                Console.WriteLine($"[VulkanGptEncoder] T={t} P={p} rows={vkRows} topk idx={topIdxEqual}/50 max={tv.MaxAbs:E3} rel={tv.RelL2:E3} | k max={kc.MaxAbs:E3} rel={kc.RelL2:E3} cos={kc.Cos:F8} | v max={vc.MaxAbs:E3} rel={vc.RelL2:E3} cos={vc.Cos:F8}");

                Assert.Equal(c.XLen, v.XLen);
                Assert.Equal(c.YLen, v.YLen);
                Assert.Equal(50, topIdxEqual);
                Assert.True(tv.RelL2 < 2e-3, $"topk values parity failed: rel={tv.RelL2:E3} max={tv.MaxAbs:E3}");
                Assert.True(kc.RelL2 < 2e-3 && kc.Cos > 0.99999, $"KCache parity failed: rel={kc.RelL2:E3} max={kc.MaxAbs:E3} cos={kc.Cos:F8}");
                Assert.True(vc.RelL2 < 2e-3 && vc.Cos > 0.99999, $"VCache parity failed: rel={vc.RelL2:E3} max={vc.MaxAbs:E3} cos={vc.Cos:F8}");
            }
        }
    }
}

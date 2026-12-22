using System;
using System.IO;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>M3 Vulkan V5 vocoder parity test (skippable without Vulkan or weights).</summary>
    [Collection("Vulkan")]
    public class VulkanVocoderTests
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

        [SkippableFact]
        public void VulkanV5Vocoder_MatchesCpu()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "vocoder.safetensors")), "vocoder weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "vocoder.safetensors");
            var cpu = SafetensorsV5Vocoder.Load(path);
            using var vk = VulkanV5Vocoder.Load(path, runtime);
            const int frames = 8;
            var rng = new Random(31);
            var mel = new float[100 * frames];
            for (int i = 0; i < mel.Length; i++) mel[i] = (float)(rng.NextDouble() * 2 - 1);
            var cpuOut = cpu.Synthesize(mel, frames);
            var vkOut = vk.Synthesize(mel, frames);
            Assert.Equal(cpuOut.Length, vkOut.Length);
            double maxAbs = 0, sumDiff = 0, sumRef = 0, sumAct = 0, dot = 0;
            for (int i = 0; i < cpuOut.Length; i++)
            {
                Assert.False(float.IsNaN(vkOut[i]) || float.IsInfinity(vkOut[i]), $"non-finite at {i}");
                double e = cpuOut[i], a = vkOut[i], d = a - e;
                maxAbs = Math.Max(maxAbs, Math.Abs(d));
                sumDiff += d * d; sumRef += e * e; sumAct += a * a; dot += e * a;
            }
            double rel = Math.Sqrt(sumDiff / Math.Max(1e-30, sumRef));
            double cos = dot / Math.Max(1e-30, Math.Sqrt(sumRef * sumAct));
            Console.WriteLine($"[VulkanV5Vocoder] frames={frames} out={cpuOut.Length} max={maxAbs:E3} rel={rel:E3} cos={cos:F8}");
            Assert.True(rel < 2e-4 && cos > 0.999999, $"vocoder parity failed: rel={rel:E3} max={maxAbs:E3} cos={cos:F8}");
        }
    }
}

using System;
using System.Collections.Generic;
using System.IO;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>M6 Vulkan SoVITS parity test (skippable without Vulkan or weights).</summary>
    [Collection("Vulkan")]
    public class VulkanSovitsTests
    {
        private static string ProjectDir =>
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        private static string? ResolveModelsDir()
        {
            foreach (var envName in new[] { "ASTRATTS_V2_MODELS", "ASTRATTS_SOVITS_MODELS" })
            {
                string? env = Environment.GetEnvironmentVariable(envName);
                if (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env)) return env;
            }
            string fallback = Path.Combine(ProjectDir, "resources", "models_v2", "default");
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
        public void VulkanSovits_MatchesCpu()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "sovits.safetensors")), "sovits weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "sovits.safetensors");
            var cpu = SafetensorsSovits.Load(path);
            using var vk = VulkanSovits.Load(path, runtime);

            var rng = new Random(303);
            int codeCount = 12, phoneCount = 8, refFrames = 32;
            var codes = new long[codeCount];
            var phones = new long[phoneCount];
            for (int i = 0; i < codeCount; i++) codes[i] = rng.Next(1024);
            for (int i = 0; i < phoneCount; i++) phones[i] = rng.Next(732);
            var spec = new float[1025 * refFrames];
            for (int i = 0; i < spec.Length; i++) spec[i] = (float)(rng.NextDouble() * 2 - 1);
            var sv = new float[20480];
            for (int i = 0; i < sv.Length; i++) sv[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

            var cpuAudio = cpu.Synthesize(codes, phones, spec, refFrames, sv, 0f);
            var vkAudio = vk.Synthesize(codes, phones, spec, refFrames, sv, 0f);
            var r = Compare(cpuAudio, vkAudio);
            Console.WriteLine($"[VulkanSovits] nonstream len={vkAudio.Length} max={r.MaxAbs:E3} rel={r.RelL2:E3} cos={r.Cos:F8}");
            Assert.Equal(codeCount * 1280, vkAudio.Length);
            Assert.True(r.RelL2 < 2e-3 && r.Cos > 0.99999, $"nonstream parity failed: rel={r.RelL2:E3} max={r.MaxAbs:E3} cos={r.Cos:F8}");

            // Streaming parity (noiseScale=0 => deterministic): two pushes with overlap crossfade.
            using var cpuStream = cpu.CreateStream(phones, spec, refFrames, sv, 0f);
            using var vkStream = vk.CreateStream(phones, spec, refFrames, sv, 0f);
            var cpuOut = new List<float>();
            var vkOut = new List<float>();
            var first = new long[codeCount / 2];
            Array.Copy(codes, 0, first, 0, first.Length);
            var second = new long[codeCount - first.Length];
            Array.Copy(codes, first.Length, second, 0, second.Length);
            cpuOut.AddRange(cpuStream.Push(first, false));
            vkOut.AddRange(vkStream.Push(first, false));
            cpuOut.AddRange(cpuStream.Push(second, true));
            vkOut.AddRange(vkStream.Push(second, true));
            var rs = Compare(cpuOut.ToArray(), vkOut.ToArray());
            Console.WriteLine($"[VulkanSovits] stream len={vkOut.Count} max={rs.MaxAbs:E3} rel={rs.RelL2:E3} cos={rs.Cos:F8}");
            Assert.Equal(codeCount * 1280, vkOut.Count);
            Assert.True(rs.RelL2 < 2e-3 && rs.Cos > 0.99999, $"stream parity failed: rel={rs.RelL2:E3} max={rs.MaxAbs:E3} cos={rs.Cos:F8}");
        }
    }
}

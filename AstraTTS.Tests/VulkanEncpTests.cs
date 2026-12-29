using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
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

        [Fact]
        public void SafetensorsV5Encp_DuplicateInput_ShortCircuitsWithoutDecodeAndClonesOutputs()
        {
            static void SetField(object target, string name, object? value)
            {
                var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                    ?? throw new InvalidOperationException($"Missing field {name}");
                field.SetValue(target, value);
            }

            // Uninitialized instance has null weights: any call to RefEncode or DecodeEncp will throw.
            var encp = (SafetensorsV5Encp)RuntimeHelpers.GetUninitializedObject(typeof(SafetensorsV5Encp));
            const int tr = 4, tp = 3;
            var spec = new float[1025 * tr];
            for (int i = 0; i < spec.Length; i++) spec[i] = (i % 17) * 0.1f;
            var promptSem = new long[] { 11, 22, 33 };
            var promptPh = new long[] { 5, 6, 7, 8 };
            var cachedGe = new float[512];
            for (int i = 0; i < cachedGe.Length; i++) cachedGe[i] = 0.25f + i * 1e-3f;
            var cachedFeaRef = new float[512 * tp * 4];
            for (int i = 0; i < cachedFeaRef.Length; i++) cachedFeaRef[i] = -1.5f + i * 1e-4f;

            var cache = new V5EncpCache();
            var promptKey = V5PromptKey.Compute(spec, tr, promptSem, promptPh);
            cache.SetPrompt(promptKey, cachedGe, cachedFeaRef);
            SetField(encp, "_cache", cache);

            // 1) Reference-equal duplicate inputs short-circuit DecodeEncp and return distinct clones.
            var rSameRef = encp.Compute(promptSem, promptPh, promptSem, promptPh, spec, tr);
            Assert.Equal(tp * 4, rSameRef.FeaRefFrames);
            Assert.Equal(tp * 4, rSameRef.FeaTodoFrames);
            Assert.Equal(cachedFeaRef, rSameRef.FeaRef);
            Assert.Equal(cachedFeaRef, rSameRef.FeaTodo);
            Assert.Equal(cachedGe, rSameRef.Ge);
            Assert.False(ReferenceEquals(rSameRef.FeaRef, rSameRef.FeaTodo));
            Assert.False(ReferenceEquals(rSameRef.FeaRef, cachedFeaRef));
            Assert.False(ReferenceEquals(rSameRef.FeaTodo, cachedFeaRef));
            Assert.False(ReferenceEquals(rSameRef.Ge, cachedGe));

            // Mutate returned arrays and verify cached values remain intact.
            rSameRef.FeaRef[0] = 999f;
            rSameRef.FeaTodo[0] = -999f;
            rSameRef.Ge[0] = 777f;

            // 2) Value-equal cloned arrays also short-circuit DecodeEncp and return uncorrupted clones.
            var rClone = encp.Compute(promptSem, promptPh, (long[])promptSem.Clone(), (long[])promptPh.Clone(), spec, tr);
            Assert.Equal(cachedFeaRef, rClone.FeaRef);
            Assert.Equal(cachedFeaRef, rClone.FeaTodo);
            Assert.Equal(cachedGe, rClone.Ge);
            Assert.False(ReferenceEquals(rClone.FeaRef, rClone.FeaTodo));

            // 3) Differing target phones must NOT short-circuit (attempts DecodeEncp on null weights).
            var diffPh = new long[] { 5, 6, 7, 9 };
            Assert.Throws<NullReferenceException>(() => encp.Compute(promptSem, promptPh, promptSem, diffPh, spec, tr));
        }

        [SkippableFact]
        public void VulkanV5Encp_DuplicateInput_MatchesCpuAndDoesNotAlias()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "v5_encp.safetensors")), "v5_encp weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "v5_encp.safetensors");
            var cpu = SafetensorsV5Encp.Load(path);
            using var vk = VulkanV5Encp.Load(path, runtime);
            var rng = new Random(73);
            int tr = 64, tp = 24, pp = 10;
            var promptSem = new long[tp];
            var promptPh = new long[pp];
            for (int i = 0; i < tp; i++) promptSem[i] = rng.Next(1024);
            for (int i = 0; i < pp; i++) promptPh[i] = rng.Next(732);
            var spec = new float[1025 * tr];
            for (int i = 0; i < spec.Length; i++) spec[i] = (float)(rng.NextDouble() * 2 - 1);

            var cRef = cpu.Compute(promptSem, promptPh, promptSem, promptPh, spec, tr);
            var vRef = vk.Compute(promptSem, promptPh, promptSem, promptPh, spec, tr);
            Assert.Equal(cRef.FeaRef, cRef.FeaTodo);
            Assert.Equal(vRef.FeaRef, vRef.FeaTodo);
            Assert.False(ReferenceEquals(cRef.FeaRef, cRef.FeaTodo));
            Assert.False(ReferenceEquals(vRef.FeaRef, vRef.FeaTodo));

            // Mutate returned arrays and verify cached values on a value-equal duplicate call.
            float expectedC0 = cRef.FeaRef[0];
            float expectedV0 = vRef.FeaRef[0];
            cRef.FeaRef[0] = float.NaN;
            cRef.FeaTodo[0] = float.NaN;
            vRef.FeaRef[0] = float.NaN;
            vRef.FeaTodo[0] = float.NaN;

            var cVal = cpu.Compute(promptSem, promptPh, (long[])promptSem.Clone(), (long[])promptPh.Clone(), spec, tr);
            var vVal = vk.Compute(promptSem, promptPh, (long[])promptSem.Clone(), (long[])promptPh.Clone(), spec, tr);
            Assert.Equal(expectedC0, cVal.FeaRef[0]);
            Assert.Equal(expectedC0, cVal.FeaTodo[0]);
            Assert.Equal(expectedV0, vVal.FeaRef[0]);
            Assert.Equal(expectedV0, vVal.FeaTodo[0]);
            Assert.Equal(cVal.FeaRef, cVal.FeaTodo);
            Assert.Equal(vVal.FeaRef, vVal.FeaTodo);
            Assert.False(ReferenceEquals(cVal.FeaRef, cVal.FeaTodo));
            Assert.False(ReferenceEquals(vVal.FeaRef, vVal.FeaTodo));

            var cmp = Compare(cVal.FeaTodo, vVal.FeaTodo);
            Assert.True(cmp.RelL2 < 2e-3 && cmp.Cos > 0.99999,
                $"duplicate-input parity failed: rel={cmp.RelL2:E3} max={cmp.MaxAbs:E3} cos={cmp.Cos:F8}");
        }

        [SkippableFact]
        public void VulkanV5Encp_Synthetic_MatchesCpu_FusesConformerFfn1()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_encp_syn_" + Guid.NewGuid().ToString("N"));
            try
            {
                string path = SyntheticSafetensorsBuilder.WriteV5Encp(tempDir, seed: 502);
                var cpu = SafetensorsV5Encp.Load(path);
                using var vk = VulkanV5Encp.Load(path, runtime);

                var recField = typeof(VulkanV5Encp).GetField("_recorder", BindingFlags.Instance | BindingFlags.NonPublic)!;
                var recorder = (VulkanGraphRecorder)recField.GetValue(vk)!;
                var shaders = new List<string>();
                recorder.DispatchObserver = s => shaders.Add(s);

                var rng = new Random(43);
                int tr = 16, tp = 8, tt = 10, pp = 6, pt = 8;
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

                var cpuRes = cpu.Compute(promptSem, promptPh, targetSem, targetPh, spec, tr);
                var vkRes = vk.Compute(promptSem, promptPh, targetSem, targetPh, spec, tr);
                recorder.DispatchObserver = null;

                // All 12 Conformer Ffn1 layers (across both prompt & target passes = 24 total) must use fused ConvGemm,
                // never falling back to PadTime + 3x GemmOffsetAcc + BiasAct.
                Assert.DoesNotContain("pad_time_f32", shaders);
                Assert.DoesNotContain("gemm_f32_offset_acc", shaders);
                Assert.True(shaders.Count(s => s == "conv1d_gemm_f32") >= 24,
                    $"Expected fused conv1d_gemm_f32 dispatches for Conformer Ffn1 layers, got {shaders.Count(s => s == "conv1d_gemm_f32")}");

                var rRef = Compare(cpuRes.FeaRef, vkRes.FeaRef);
                var rTodo = Compare(cpuRes.FeaTodo, vkRes.FeaTodo);
                var rGe = Compare(cpuRes.Ge, vkRes.Ge);
                Console.WriteLine($"[VulkanV5Encp.Synthetic] dispatches={shaders.Count} convGemm={shaders.Count(s => s == "conv1d_gemm_f32")} feaRef rel={rRef.RelL2:E3} feaTodo rel={rTodo.RelL2:E3} ge rel={rGe.RelL2:E3}");
                Assert.True(rRef.RelL2 < 2e-3 && rRef.Cos > 0.99999, $"feaRef parity failed: rel={rRef.RelL2:E3} cos={rRef.Cos:F8}");
                Assert.True(rTodo.RelL2 < 2e-3 && rTodo.Cos > 0.99999, $"feaTodo parity failed: rel={rTodo.RelL2:E3} cos={rTodo.Cos:F8}");
                Assert.True(rGe.RelL2 < 2e-3 && rGe.Cos > 0.99999, $"ge parity failed: rel={rGe.RelL2:E3} cos={rGe.Cos:F8}");
            }
            finally
            {
                try { Directory.Delete(tempDir, true); } catch { }
            }
        }
    }
}

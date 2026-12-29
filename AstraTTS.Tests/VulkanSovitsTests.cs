using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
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

        private static double CpuNextUnit(ref ulong state)
        {
            state += 0x9E3779B97F4A7C15UL;
            ulong z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;
            return ((z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        }

        private static float[] CpuGaussianNoise(int count, ulong seed)
        {
            var result = new float[count];
            ulong state = seed;
            int i = 0;
            while (i < count)
            {
                double u1 = CpuNextUnit(ref state);
                double u2 = CpuNextUnit(ref state);
                double r = Math.Sqrt(-2.0 * Math.Log(Math.Max(u1, 1e-12)));
                double theta = 2.0 * Math.PI * u2;
                result[i++] = (float)(r * Math.Cos(theta));
                if (i < count) result[i++] = (float)(r * Math.Sin(theta));
            }
            return result;
        }

        private static float[] CpuGaussianNoiseFrames(int frameStart, int frameCount, int channels)
        {
            var result = new float[checked(frameCount * channels)];
            int pos = 0;
            for (int f = 0; f < frameCount; f++)
            {
                ulong state = 0x5EED1234UL + (ulong)(frameStart + f) * 0x9E3779B97F4A7C15UL;
                for (int c = 0; c < channels; c += 2)
                {
                    double u1 = CpuNextUnit(ref state);
                    double u2 = CpuNextUnit(ref state);
                    double r = Math.Sqrt(-2.0 * Math.Log(Math.Max(u1, 1e-12)));
                    double theta = 2.0 * Math.PI * u2;
                    result[pos + c] = (float)(r * Math.Cos(theta));
                    if (c + 1 < channels) result[pos + c + 1] = (float)(r * Math.Sin(theta));
                }
                pos += channels;
            }
            return result;
        }

        private static float[] CpuSampleZ(float[] stats, int frames, int channels, float noiseScale, bool perFrameNoise, int frameOffset)
        {
            var z = new float[frames * channels];
            if (noiseScale == 0f)
            {
                for (int t = 0; t < frames; t++)
                    Array.Copy(stats, t * channels * 2, z, t * channels, channels);
                return z;
            }
            var noise = perFrameNoise
                ? CpuGaussianNoiseFrames(frameOffset, frames, channels)
                : CpuGaussianNoise(frames * channels, 0x5EED1234UL);
            for (int t = 0; t < frames; t++)
            {
                int sBase = t * channels * 2;
                int zBase = t * channels;
                for (int c = 0; c < channels; c++)
                {
                    float n = perFrameNoise ? noise[zBase + c] : noise[c * frames + t];
                    float logVar = stats[sBase + channels + c];
                    z[zBase + c] = stats[sBase + c] + n * MathF.Exp(logVar) * noiseScale;
                }
            }
            return z;
        }

        [SkippableFact]
        public void VulkanSovits_SampleZ_MatchesCpu()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            const int frames = 34;
            const int channels = 192;
            var rng = new Random(707);
            var stats = new float[frames * channels * 2];
            for (int t = 0; t < frames; t++)
            {
                int sBase = t * channels * 2;
                for (int c = 0; c < channels; c++)
                {
                    stats[sBase + c] = (float)(rng.NextDouble() * 4.0 - 2.0);
                    stats[sBase + channels + c] = (float)(rng.NextDouble() * 2.0 - 1.5);
                }
            }

            var ctx = runtime.Context;
            using var arena = new VulkanArena(ctx, "sample_z_test", preserveOnGrow: false);
            using var staging = new VulkanStaging(ctx);
            var rec = new VulkanGraphRecorder(ctx, runtime.Ops);
            var statsSlice = arena.Allocate((ulong)stats.Length * 4UL);
            var zSlice = arena.Allocate((ulong)(frames * channels) * 4UL);

            (float NoiseScale, bool PerFrame, int FrameOffset, string Label)[] cases =
            [
                (0f, false, 0, "zero-nonstream"),
                (0f, true, 5, "zero-stream"),
                (0.35f, true, 0, "stream-off0"),
                (0.35f, true, 17, "stream-off17"),
                (0.35f, false, 0, "nonstream"),
            ];

            foreach (var tc in cases)
            {
                var gpuZ = new float[frames * channels];
                lock (ctx.SyncRoot)
                {
                    rec.Begin();
                    staging.Begin((ulong)stats.Length * 4UL + 256UL, (ulong)gpuZ.Length * 4UL + 256UL);
                    staging.Upload(rec, statsSlice, MemoryMarshal.AsBytes(stats.AsSpan()));
                    VulkanSovitsOps.SampleZ(rec, statsSlice, zSlice, (uint)frames, (uint)channels,
                        tc.NoiseScale, tc.PerFrame, (uint)tc.FrameOffset);
                    staging.Download(rec, zSlice, gpuZ.Length * 4);
                    rec.EndAndWait();
                    staging.ReadDownload(MemoryMarshal.AsBytes(gpuZ.AsSpan()));
                }

                var cpuZ = CpuSampleZ(stats, frames, channels, tc.NoiseScale, tc.PerFrame, tc.FrameOffset);
                var cmp = Compare(cpuZ, gpuZ);
                Console.WriteLine($"[VulkanSovits.SampleZ] {tc.Label}: max={cmp.MaxAbs:E3} rel={cmp.RelL2:E3} cos={cmp.Cos:F8}");
                if (tc.NoiseScale == 0f)
                {
                    Assert.Equal(0.0, cmp.MaxAbs);
                }
                else
                {
                    Assert.True(cmp.RelL2 < 1e-5 && cmp.Cos > 0.999999,
                        $"SampleZ {tc.Label} parity failed: rel={cmp.RelL2:E3} max={cmp.MaxAbs:E3} cos={cmp.Cos:F8}");
                }
            }
        }

        [SkippableFact]
        public void VulkanSovits_MatchesCpu_WithNoise()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "sovits.safetensors")), "sovits weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "sovits.safetensors");
            var cpu = SafetensorsSovits.Load(path);
            using var vk = VulkanSovits.Load(path, runtime);

            var rng = new Random(404);
            int codeCount = 20, phoneCount = 8, refFrames = 32;
            var codes = new long[codeCount];
            var phones = new long[phoneCount];
            for (int i = 0; i < codeCount; i++) codes[i] = rng.Next(1024);
            for (int i = 0; i < phoneCount; i++) phones[i] = rng.Next(732);
            var spec = new float[1025 * refFrames];
            for (int i = 0; i < spec.Length; i++) spec[i] = (float)(rng.NextDouble() * 2 - 1);
            var sv = new float[20480];
            for (int i = 0; i < sv.Length; i++) sv[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

            const float noiseScale = 0.35f;
            var cpuAudio = cpu.Synthesize(codes, phones, spec, refFrames, sv, noiseScale);
            var vkAudio = vk.Synthesize(codes, phones, spec, refFrames, sv, noiseScale);
            var r = Compare(cpuAudio, vkAudio);
            Console.WriteLine($"[VulkanSovits noise=0.35] nonstream len={vkAudio.Length} max={r.MaxAbs:E3} rel={r.RelL2:E3} cos={r.Cos:F8}");
            Assert.Equal(codeCount * 1280, vkAudio.Length);
            Assert.True(r.RelL2 < 2e-3 && r.Cos > 0.99999, $"nonstream noise=0.35 parity failed: rel={r.RelL2:E3} max={r.MaxAbs:E3} cos={r.Cos:F8}");

            // 3 pushes (6, 8, 6) so the final chunk has S=14 > default context=12 (winStart > 0).
            using var cpuStream = cpu.CreateStream(phones, spec, refFrames, sv, noiseScale);
            using var vkStream = vk.CreateStream(phones, spec, refFrames, sv, noiseScale);
            var cpuOut = new List<float>();
            var vkOut = new List<float>();
            int[] chunkSizes = [6, 8, 6];
            int offset = 0;
            for (int c = 0; c < chunkSizes.Length; c++)
            {
                var chunk = new long[chunkSizes[c]];
                Array.Copy(codes, offset, chunk, 0, chunk.Length);
                offset += chunk.Length;
                bool isFinal = c == chunkSizes.Length - 1;
                cpuOut.AddRange(cpuStream.Push(chunk, isFinal));
                vkOut.AddRange(vkStream.Push(chunk, isFinal));
            }
            var rs = Compare(cpuOut.ToArray(), vkOut.ToArray());
            Console.WriteLine($"[VulkanSovits noise=0.35] stream len={vkOut.Count} max={rs.MaxAbs:E3} rel={rs.RelL2:E3} cos={rs.Cos:F8}");
            Assert.Equal(codeCount * 1280, vkOut.Count);
            Assert.True(rs.RelL2 < 2e-3 && rs.Cos > 0.99999, $"stream noise=0.35 parity failed: rel={rs.RelL2:E3} max={rs.MaxAbs:E3} cos={rs.Cos:F8}");
        }

        [SkippableFact]

        public void VulkanSovits_SpeakerCache_HitsEvictsAndInterleaves()
        {
            string? models = ResolveModelsDir();
            Skip.If(models == null || !File.Exists(Path.Combine(models, "sovits.safetensors")), "sovits weights unavailable");
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string path = Path.Combine(models!, "sovits.safetensors");
            using var vk = VulkanSovits.Load(path, runtime, speakerCacheCapacity: 2);
            Assert.Equal(2, vk.SpeakerCache.Capacity);

            static (float[] Spec, int Len, float[]? Sv) MakeRef(int seed, int refFrames, bool withSv)
            {
                var rng = new Random(seed);
                var spec = new float[1025 * refFrames];
                for (int i = 0; i < spec.Length; i++) spec[i] = (float)(rng.NextDouble() * 2 - 1);
                float[]? sv = null;
                if (withSv)
                {
                    sv = new float[20480];
                    for (int i = 0; i < sv.Length; i++) sv[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
                }
                return (spec, refFrames, sv);
            }

            long[] codes = [1, 3, 5, 7];
            long[] phones = [2, 4, 6, 8];
            var spkA = MakeRef(501, 16, withSv: true);
            var spkB = MakeRef(502, 20, withSv: false);
            var spkC = MakeRef(503, 16, withSv: true);

            var audioA1 = vk.Synthesize(codes, phones, spkA.Spec, spkA.Len, spkA.Sv, 0f);
            Assert.Equal(1, vk.SpeakerCache.Misses);
            Assert.Equal(0, vk.SpeakerCache.Hits);

            using (var sB = vk.CreateStream(phones, spkB.Spec, spkB.Len, spkB.Sv, 0f))
                Assert.Equal(codes.Length * 1280, sB.Push(codes, true).Length);
            Assert.Equal(2, vk.SpeakerCache.Misses);
            Assert.Equal(2, vk.SpeakerCache.Count);

            // Interleaved warm hit on Speaker A (zero recomputation, identical audio).
            var audioA2 = vk.Synthesize(codes, phones, spkA.Spec, spkA.Len, spkA.Sv, 0f);
            Assert.Equal(audioA1, audioA2);
            Assert.Equal(2, vk.SpeakerCache.Misses);
            Assert.Equal(1, vk.SpeakerCache.Hits);

            // Speaker C evicts LRU (Speaker B).
            using (var sC = vk.CreateStream(phones, spkC.Spec, spkC.Len, spkC.Sv, 0f))
                Assert.Equal(codes.Length * 1280, sC.Push(codes, true).Length);
            Assert.Equal(3, vk.SpeakerCache.Misses);
            Assert.Equal(1, vk.SpeakerCache.Evictions);
            Assert.Equal(2, vk.SpeakerCache.Count);

            // Speaker A still hits; Speaker B was evicted.
            using (var sA = vk.CreateStream(phones, spkA.Spec, spkA.Len, spkA.Sv, 0f))
                Assert.Equal(codes.Length * 1280, sA.Push(codes, true).Length);
            Assert.Equal(3, vk.SpeakerCache.Misses);
            Assert.Equal(2, vk.SpeakerCache.Hits);

            using (var sB2 = vk.CreateStream(phones, spkB.Spec, spkB.Len, spkB.Sv, 0f))
                Assert.Equal(codes.Length * 1280, sB2.Push(codes, true).Length);
            Assert.Equal(4, vk.SpeakerCache.Misses);
            Assert.Equal(2, vk.SpeakerCache.Evictions);
        }

        [SkippableFact]
        public void VulkanSovits_Synthetic_MatchesCpu_FusesConformerFfn1AndEliminatesCopies()
        {
            using var runtime = TryCreateRuntime();
            if (runtime == null) return;

            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_sovits_syn_" + Guid.NewGuid().ToString("N"));
            try
            {
                string path = SyntheticSafetensorsBuilder.WriteSovits(tempDir, seed: 503);
                var cpu = SafetensorsSovits.Load(path);
                using var vk = VulkanSovits.Load(path, runtime);

                var recField = typeof(VulkanSovits).GetField("_recorder", BindingFlags.Instance | BindingFlags.NonPublic)!;
                var recorder = (VulkanGraphRecorder)recField.GetValue(vk)!;
                var shaders = new List<string>();
                recorder.DispatchObserver = s => shaders.Add(s);

                var rng = new Random(307);
                int codeCount = 4, phoneCount = 6, refFrames = 12;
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
                recorder.DispatchObserver = null;

                // Verify all 12 Conformer Ffn1 layers use fused ConvGemm (no fallback) and 0 Copy dispatches occur.
                Assert.DoesNotContain("copy_f32", shaders);
                Assert.DoesNotContain("pad_time_f32", shaders);
                Assert.DoesNotContain("gemm_f32_offset_acc", shaders);
                Assert.True(shaders.Count(s => s == "conv1d_gemm_f32") >= 12,
                    $"Expected fused conv1d_gemm_f32 dispatches, got {shaders.Count(s => s == "conv1d_gemm_f32")}");

                var r = Compare(cpuAudio, vkAudio);
                Console.WriteLine($"[VulkanSovits.Synthetic] dispatches={shaders.Count} copies={shaders.Count(s => s == "copy_f32")} convGemm={shaders.Count(s => s == "conv1d_gemm_f32")} max={r.MaxAbs:E3} rel={r.RelL2:E3} cos={r.Cos:F8}");
                Assert.Equal(codeCount * 1280, vkAudio.Length);
                Assert.True(r.RelL2 < 2e-3 && r.Cos > 0.99999, $"synthetic sovits parity failed: rel={r.RelL2:E3} max={r.MaxAbs:E3} cos={r.Cos:F8}");
            }
            finally
            {
                try { Directory.Delete(tempDir, true); } catch { }
            }

        }
    }
}

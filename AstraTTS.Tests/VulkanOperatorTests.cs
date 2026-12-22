using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>M1 Vulkan infrastructure and common operator tests (skippable without a Vulkan device).</summary>
    [Collection("Vulkan")]
    public class VulkanOperatorTests
    {
        private static VulkanContext? TryCreateContext()
        {
            try { return VulkanContext.Create(0, Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION") == "1"); }
            catch (Exception ex) when (ex is VulkanException || ex is DllNotFoundException || ex is TypeInitializationException)
            {
                Skip.If(true, "Vulkan context unavailable: " + ex.Message);
                return null;
            }
        }

        private static VulkanBuffer UploadFloats(VulkanContext ctx, float[] data)
        {
            var b = ctx.CreateBuffer((ulong)data.Length * 4UL, Vortice.Vulkan.VkBufferUsageFlags.StorageBuffer, Vortice.Vulkan.VkMemoryPropertyFlags.DeviceLocal);
            b.Upload(MemoryMarshal.AsBytes(data.AsSpan()));
            return b;
        }

        private static VulkanBuffer UploadBytes(VulkanContext ctx, byte[] data)
        {
            var b = ctx.CreateBuffer((ulong)data.Length, Vortice.Vulkan.VkBufferUsageFlags.StorageBuffer, Vortice.Vulkan.VkMemoryPropertyFlags.DeviceLocal);
            b.Upload(data);
            return b;
        }

        private static VulkanBuffer AllocFloats(VulkanContext ctx, int count)
        {
            return ctx.CreateBuffer((ulong)count * 4UL, Vortice.Vulkan.VkBufferUsageFlags.StorageBuffer, Vortice.Vulkan.VkMemoryPropertyFlags.DeviceLocal);
        }

        private static float[] ReadFloats(VulkanBuffer b, int count)
        {
            var bytes = new byte[count * 4];
            b.Download(bytes);
            return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
        }

        private static float[] Rand(int n, int seed)
        {
            var rng = new Random(seed);
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
            return a;
        }

        private static void AssertRel(float[] expected, float[] actual, double relTol, double absTol, string what)
        {
            Assert.Equal(expected.Length, actual.Length);
            double maxAbs = 0, sumDiff = 0, sumRef = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"{what}: non-finite at {i}");
                double d = actual[i] - expected[i];
                maxAbs = Math.Max(maxAbs, Math.Abs(d));
                sumDiff += d * d;
                sumRef += (double)expected[i] * expected[i];
            }
            double rel = Math.Sqrt(sumDiff / Math.Max(1e-30, sumRef));
            Assert.True(rel < relTol || maxAbs < absTol, $"{what}: rel={rel:E3} maxAbs={maxAbs:E3} (relTol={relTol:E1}, absTol={absTol:E1})");
        }

        private static VulkanOperatorLibrary MakeOps(VulkanContext ctx, out VulkanPipelineCache cache, out string cachePath)
        {
            cachePath = Path.Combine(Path.GetTempPath(), $"astratts_vk_test_{Guid.NewGuid():N}.bin");
            cache = new VulkanPipelineCache(ctx, cachePath);
            return new VulkanOperatorLibrary(ctx, cache);
        }

        [SkippableFact]
        public void VulkanArena_AllocAlignGrowResetAndSliceDispatch()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            using var arena = new VulkanArena(ctx, "test", preserveOnGrow: true, initialCapacity: 1024);
            var s1 = arena.Allocate(64);
            var data1 = Rand(16, 1);
            arena.Upload(s1, MemoryMarshal.AsBytes(data1.AsSpan()));
            Assert.Equal(0UL, s1.Offset % 256);
            var s2 = arena.Allocate(3 * 1024 * 1024);
            Assert.Equal(0UL, s2.Offset % 256);
            Assert.True(arena.Capacity >= s2.Offset + s2.Size);
            // Old slice data must survive arena growth.
            var back = new byte[64];
            arena.Buffer!.Download(back, s1.Offset);
            Assert.Equal(data1, MemoryMarshal.Cast<byte, float>(back).ToArray());
            arena.Reset();
            Assert.Equal(0UL, arena.Used);
            var s3 = arena.Allocate(256);
            Assert.Equal(0UL, s3.Offset);
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                ops.Fill(s3, 64, 3.25f);
                var outBytes = new byte[256];
                arena.Buffer!.Download(outBytes, s3.Offset);
                var outF = MemoryMarshal.Cast<byte, float>(outBytes).ToArray();
                Assert.All(outF, v => Assert.Equal(3.25f, v));
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanPipelineCache_PersistsData()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            string path = Path.Combine(Path.GetTempPath(), $"astratts_vk_pc_{Guid.NewGuid():N}.bin");
            try
            {
                using (var cache = new VulkanPipelineCache(ctx, path))
                using (var ops = new VulkanOperatorLibrary(ctx, cache))
                {
                    var a = AllocFloats(ctx, 16);
                    ops.Fill(VulkanBufferSlice.Whole(a), 16, 1f);
                    cache.Save();
                    var data = cache.GetData();
                    Assert.True(data.Length > 0, "pipeline cache data is empty");
                    Assert.True(File.Exists(path), "pipeline cache file was not written");
                    a.Dispose();
                }
                using (var cache2 = new VulkanPipelineCache(ctx, path))
                {
                    Assert.False(cache2.Handle.IsNull);
                }
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanOps_FillCopyAxpyTransposeMatVec()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int n = 1000;
                var aData = Rand(n, 10);
                var bData = Rand(n, 11);
                using var a = UploadFloats(ctx, aData);
                using var b = UploadFloats(ctx, bData);
                using var outBuf = AllocFloats(ctx, n);
                using var fillBuf = AllocFloats(ctx, n);
                ops.Fill(VulkanBufferSlice.Whole(fillBuf), n, -2.5f);
                var fill = ReadFloats(fillBuf, n);
                Assert.All(fill, v => Assert.Equal(-2.5f, v));

                ops.Copy(VulkanBufferSlice.Whole(a), VulkanBufferSlice.Whole(outBuf), n);
                Assert.Equal(aData, ReadFloats(outBuf, n));

                ops.Axpy(VulkanBufferSlice.Whole(a), VulkanBufferSlice.Whole(b), VulkanBufferSlice.Whole(outBuf), n, 0.25f);
                var axpy = ReadFloats(outBuf, n);
                var axpyRef = new float[n];
                for (int i = 0; i < n; i++) axpyRef[i] = aData[i] + 0.25f * bData[i];
                AssertRel(axpyRef, axpy, 1e-5, 1e-6, "axpy");

                const int rows = 37, cols = 53;
                var srcData = Rand(rows * cols, 12);
                using var src = UploadFloats(ctx, srcData);
                using var dst = AllocFloats(ctx, rows * cols);
                ops.Transpose2D(VulkanBufferSlice.Whole(src), VulkanBufferSlice.Whole(dst), rows, cols);
                var dstF = ReadFloats(dst, rows * cols);
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < cols; c++)
                        Assert.Equal(srcData[r * cols + c], dstF[c * rows + r]);

                const int n2 = 37, k2 = 53;
                var wData = Rand(n2 * k2, 13);
                var xData = Rand(k2, 14);
                using var w = UploadFloats(ctx, wData);
                using var x = UploadFloats(ctx, xData);
                using var y = AllocFloats(ctx, n2);
                ops.MatVec(VulkanBufferSlice.Whole(w), VulkanBufferSlice.Whole(x), VulkanBufferSlice.Whole(y), n2, k2);
                var yGot = ReadFloats(y, n2);
                var yRef = new float[n2];
                for (int i = 0; i < n2; i++)
                {
                    double sum = 0;
                    for (int j = 0; j < k2; j++) sum += (double)wData[i * k2 + j] * xData[j];
                    yRef[i] = (float)sum;
                }
                AssertRel(yRef, yGot, 1e-5, 1e-6, "matvec");
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanOps_ConvertF32ToBf16AndFp16()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int count = 1001;
                var srcData = Rand(count, 21);
                using var src = UploadFloats(ctx, srcData);
                int bytesLen = ((count + 1) / 2) * 4;
                using var dstBf = UploadBytes(ctx, new byte[bytesLen]);
                using var dstFp = UploadBytes(ctx, new byte[bytesLen]);
                ops.ConvertF32ToBf16(VulkanBufferSlice.Whole(src), VulkanBufferSlice.Whole(dstBf), count);
                ops.ConvertF32ToFp16(VulkanBufferSlice.Whole(src), VulkanBufferSlice.Whole(dstFp), count);
                var bfBytes = new byte[bytesLen];
                var fpBytes = new byte[bytesLen];
                dstBf.Download(bfBytes);
                dstFp.Download(fpBytes);
                for (int i = 0; i < count; i++)
                {
                    ushort bfGot = (ushort)((bfBytes[(i / 2) * 4 + (i % 2) * 2]) | (bfBytes[(i / 2) * 4 + (i % 2) * 2 + 1] << 8));
                    ushort bfRef = FloatToBf16(srcData[i]);
                    Assert.Equal(bfRef, bfGot);
                    ushort fpHalf = (ushort)(fpBytes[(i / 2) * 4 + (i % 2) * 2] | (fpBytes[(i / 2) * 4 + (i % 2) * 2 + 1] << 8));
                    ushort fpRef = BitConverter.HalfToUInt16Bits((Half)srcData[i]);
                    Assert.Equal(fpRef, fpHalf);
                }
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanOps_DenormMelAndGemmF32Wrappers()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int n = 300;
                var mel = Rand(n, 41);
                using var melBuf = UploadFloats(ctx, mel);
                using var outMel = AllocFloats(ctx, n);
                ops.DenormMel(VulkanBufferSlice.Whole(melBuf), VulkanBufferSlice.Whole(outMel), n);
                var gotMel = ReadFloats(outMel, n);
                var refMel = new float[n];
                for (int i = 0; i < n; i++) refMel[i] = mel[i] * 7f - 5f;
                AssertRel(refMel, gotMel, 1e-5, 1e-6, "denorm_mel");

                const int m = 37, k = 53, cols = 19;
                var aData = Rand(m * k, 42);
                var bData = Rand(k * cols, 43);
                using var a = UploadFloats(ctx, aData);
                using var b = UploadFloats(ctx, bData);
                using var c = AllocFloats(ctx, m * cols);
                ops.GemmF32(VulkanBufferSlice.Whole(a), VulkanBufferSlice.Whole(b), VulkanBufferSlice.Whole(c), m, cols, k);
                var got = ReadFloats(c, m * cols);
                var expected = new float[m * cols];
                for (int r = 0; r < m; r++)
                    for (int col = 0; col < cols; col++)
                    {
                        double sum = 0;
                        for (int kk = 0; kk < k; kk++) sum += (double)aData[r * k + kk] * bData[kk * cols + col];
                        expected[r * cols + col] = (float)sum;
                    }
                AssertRel(expected, got, 1e-5, 1e-6, "gemm_f32 wrapper");
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanGraphRecorder_MultiDispatchSingleSubmit()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            Skip.If(!ctx.SupportsPushDescriptors, "VK_KHR_push_descriptor unavailable");
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const int n = 256;
                using var a = AllocFloats(ctx, n);
                using var b = AllocFloats(ctx, n);
                using var o = AllocFloats(ctx, n);
                var rec = new VulkanGraphRecorder(ctx, ops);
                rec.Begin();
                rec.Dispatch("fill_f32", 8, 1, new[] { VulkanBufferSlice.Whole(a) }, MakePush(n, BitConverter.SingleToUInt32Bits(1.0f)), 1);
                rec.Dispatch("fill_f32", 8, 1, new[] { VulkanBufferSlice.Whole(b) }, MakePush(n, BitConverter.SingleToUInt32Bits(2.0f)), 1);
                rec.Dispatch("axpy_f32", 8, 3, new[] { VulkanBufferSlice.Whole(a), VulkanBufferSlice.Whole(b), VulkanBufferSlice.Whole(o) },
                    MakePush(n, BitConverter.SingleToUInt32Bits(0.5f)), 1);
                rec.EndAndWait();
                Assert.Equal(3, rec.DispatchCount);
                var got = ReadFloats(o, n);
                Assert.All(got, v => Assert.Equal(2.0f, v));
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        private static byte[] MakePush(params uint[] words)
        {
            var bytes = new byte[words.Length * 4];
            for (int i = 0; i < words.Length; i++)
                BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(i * 4, 4), words[i]);
            return bytes;
        }

        [SkippableFact]
        public void VulkanOps_LayerNormModulateBiasAct()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                foreach (int cols in new[] { 37, 300 })
                {
                    int rows = 17;
                    var xData = Rand(rows * cols, 31 + cols);
                    var gamma = Rand(cols, 32);
                    var beta = Rand(cols, 33);
                    using var x = UploadFloats(ctx, xData);
                    using var g = UploadFloats(ctx, gamma);
                    using var b = UploadFloats(ctx, beta);
                    using var outBuf = AllocFloats(ctx, rows * cols);
                    const float eps = 1e-5f;
                    ops.LayerNorm(VulkanBufferSlice.Whole(x), VulkanBufferSlice.Whole(g), VulkanBufferSlice.Whole(b),
                        VulkanBufferSlice.Whole(outBuf), (uint)rows, (uint)cols, eps);
                    var got = ReadFloats(outBuf, rows * cols);
                    var expected = new float[rows * cols];
                    for (int r = 0; r < rows; r++)
                    {
                        double mean = 0;
                        for (int c = 0; c < cols; c++) mean += xData[r * cols + c];
                        mean /= cols;
                        double var = 0;
                        for (int c = 0; c < cols; c++) { double d = xData[r * cols + c] - mean; var += d * d; }
                        var /= cols;
                        double inv = 1.0 / Math.Sqrt(var + eps);
                        for (int c = 0; c < cols; c++)
                            expected[r * cols + c] = (float)((xData[r * cols + c] - mean) * inv * gamma[c] + beta[c]);
                    }
                    AssertRel(expected, got, 2e-4, 2e-4, $"layernorm cols={cols}");

                    var shift = Rand(cols, 34);
                    var scale = Rand(cols, 35);
                    using var sh = UploadFloats(ctx, shift);
                    using var sc = UploadFloats(ctx, scale);
                    ops.Modulate(VulkanBufferSlice.Whole(x), VulkanBufferSlice.Whole(sh), VulkanBufferSlice.Whole(sc),
                        VulkanBufferSlice.Whole(outBuf), (uint)rows, (uint)cols);
                    got = ReadFloats(outBuf, rows * cols);
                    for (int r = 0; r < rows; r++)
                        for (int c = 0; c < cols; c++)
                            expected[r * cols + c] = xData[r * cols + c] * (1f + scale[c]) + shift[c];
                    AssertRel(expected, got, 1e-5, 1e-6, $"modulate cols={cols}");

                    var bias = Rand(cols, 36);
                    using var biasBuf = UploadFloats(ctx, bias);
                    foreach (var act in new[]
                    {
                        VulkanActivation.None, VulkanActivation.GeluTanh, VulkanActivation.GeluErf,
                        VulkanActivation.Silu, VulkanActivation.LeakyRelu, VulkanActivation.Tanh, VulkanActivation.Sigmoid
                    })
                    {
                        float param = act == VulkanActivation.LeakyRelu ? 0.1f : 0f;
                        ops.BiasAct(VulkanBufferSlice.Whole(x), VulkanBufferSlice.Whole(biasBuf), VulkanBufferSlice.Whole(outBuf),
                            (uint)rows, (uint)cols, act, param);
                        got = ReadFloats(outBuf, rows * cols);
                        for (int r = 0; r < rows; r++)
                            for (int c = 0; c < cols; c++)
                                expected[r * cols + c] = RefAct(xData[r * cols + c] + bias[c], act, param);
                        AssertRel(expected, got, 2e-4, 2e-4, $"bias_act {act} cols={cols}");
                    }
                }
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        private static float RefAct(float v, VulkanActivation act, float param)
        {
            switch (act)
            {
                case VulkanActivation.None: return v;
                case VulkanActivation.GeluTanh:
                    return 0.5f * v * (1f + MathF.Tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                case VulkanActivation.GeluErf:
                    return 0.5f * v * (1f + ErfApprox(v * 0.7071067811865476f));
                case VulkanActivation.Silu: return v / (1f + MathF.Exp(-v));
                case VulkanActivation.LeakyRelu: return v >= 0 ? v : v * param;
                case VulkanActivation.Tanh: return MathF.Tanh(v);
                case VulkanActivation.Sigmoid: return 1f / (1f + MathF.Exp(-v));
                default: throw new ArgumentOutOfRangeException(nameof(act));
            }
        }

        private static float ErfApprox(float x)
        {
            float s = x < 0 ? -1f : 1f;
            float ax = MathF.Abs(x);
            float t = 1f / (1f + 0.3275911f * ax);
            float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
            return s * (1f - poly * MathF.Exp(-ax * ax));
        }

        private static ushort FloatToBf16(float v)
        {
            uint bits = BitConverter.SingleToUInt32Bits(v);
            if ((bits & 0x7F800000u) == 0x7F800000u) return (ushort)(bits >> 16);
            uint lsb = (bits >> 16) & 1u;
            bits += 0x7FFFu + lsb;
            return (ushort)(bits >> 16);
        }
    }
}

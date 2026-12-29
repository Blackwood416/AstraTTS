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

        private static float[] CpuConvT(float[] x, float[] w, float[] bias, int tIn, int tOut, int cIn, int cOut, int stride, int padding, int taps, float slope)
        {
            var y = new float[tOut * cOut];
            for (int t = 0; t < tOut; t++)
            {
                int phase = t % stride;
                int m = t / stride;
                int k0Phase = (phase + padding) % stride;
                int inOff = (phase + padding - k0Phase) / stride;
                for (int n = 0; n < cOut; n++)
                {
                    double acc = bias[n];
                    for (int j = 0; j < taps; j++)
                    {
                        int rawRow = m + inOff - j;
                        if (rawRow < 0 || rawRow >= tIn) continue;
                        int wBase = (phase * taps + j) * cIn * cOut + n;
                        int xBase = rawRow * cIn;
                        for (int k = 0; k < cIn; k++)
                        {
                            float xv = x[xBase + k];
                            if (xv < 0f) xv *= slope;
                            acc += (double)xv * w[wBase + k * cOut];
                        }
                    }
                    y[t * cOut + n] = (float)acc;
                }
            }
            return y;
        }

        private static float[] CpuConv1d(float[] x, float[] w, float[] bias, float[]? residual,
            int frames, int inC, int outC, int kernel, int dilation, int pad, int tapStrideFloats, bool addResidual, float slope)
        {
            var y = new float[frames * outC];
            for (int t = 0; t < frames; t++)
            {
                for (int n = 0; n < outC; n++)
                {
                    double acc = bias[n];
                    if (addResidual && residual != null) acc += residual[t * outC + n];
                    for (int tap = 0; tap < kernel; tap++)
                    {
                        int rawRow = t + tap * dilation - pad;
                        if (rawRow < 0 || rawRow >= frames) continue;
                        int wBase = tap * tapStrideFloats + n;
                        int xBase = rawRow * inC;
                        for (int c = 0; c < inC; c++)
                        {
                            float xv = x[xBase + c];
                            if (xv < 0f) xv *= slope;
                            acc += (double)xv * w[wBase + c * outC];
                        }
                    }
                    y[t * outC + n] = (float)acc;
                }
            }
            return y;
        }

        [SkippableFact]
        public void VulkanVocoderOps_ConvT_FusedParityAndDispatchCount()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            Skip.If(!ctx.SupportsPushDescriptors, "VK_KHR_push_descriptor unavailable");
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                const float slope = 0.1f;

                // 1) V5 Vocoder 5 upsampling stages: Rates=[10,6,2,2,2], Kernels=[20,12,4,4,4], Taps=[2,2,2,2,2]
                var v5Stages = new (int tIn, int cIn, int cOut, int stride, int padding, int taps)[]
                {
                    (7,  64, 32, 10, 5, 2),
                    (13, 64, 32, 6,  3, 2),
                    (67, 64, 32, 2,  1, 2),
                    (33, 32, 16, 2,  1, 2),
                    (19, 32, 16, 2,  1, 2),
                };
                var v5Disposables = new System.Collections.Generic.List<VulkanBuffer>();
                var v5Prepared = new System.Collections.Generic.List<(VulkanBuffer xBuf, VulkanBuffer wBuf, VulkanBuffer bBuf, VulkanBuffer yBuf, int tIn, int tOut, int cIn, int cOut, int stride, int padding, int taps, float[] expected, string label)>();
                try
                {
                    int seed = 100;
                    foreach (var s in v5Stages)
                    {
                        int tOut = s.tIn * s.stride;
                        var xData = Rand(s.tIn * s.cIn, seed++);
                        var wData = Rand(s.stride * s.taps * s.cIn * s.cOut, seed++);
                        var bData = Rand(s.cOut, seed++);
                        var xBuf = UploadFloats(ctx, xData);
                        var wBuf = UploadFloats(ctx, wData);
                        var bBuf = UploadFloats(ctx, bData);
                        var yBuf = AllocFloats(ctx, tOut * s.cOut);
                        v5Disposables.AddRange(new[] { xBuf, wBuf, bBuf, yBuf });
                        v5Prepared.Add((xBuf, wBuf, bBuf, yBuf, s.tIn, tOut, s.cIn, s.cOut, s.stride, s.padding, s.taps,
                            CpuConvT(xData, wData, bData, s.tIn, tOut, s.cIn, s.cOut, s.stride, s.padding, s.taps, slope),
                            $"v5 convt tIn={s.tIn} cIn={s.cIn} cOut={s.cOut} s={s.stride} taps={s.taps}"));
                    }
                    var rec = new VulkanGraphRecorder(ctx, ops);
                    rec.Begin();
                    foreach (var p in v5Prepared)
                    {
                        VulkanVocoderOps.ConvT(rec, VulkanBufferSlice.Whole(p.xBuf), VulkanBufferSlice.Whole(p.wBuf),
                            VulkanBufferSlice.Whole(p.bBuf), VulkanBufferSlice.Whole(p.yBuf),
                            (uint)p.tIn, (uint)p.tOut, (uint)p.cIn, (uint)p.cOut,
                            (uint)p.stride, (uint)p.padding, (uint)p.taps, slope);
                    }
                    rec.EndAndWait();
                    Assert.Equal(5, rec.DispatchCount);
                    foreach (var p in v5Prepared)
                        AssertRel(p.expected, ReadFloats(p.yBuf, p.expected.Length), 1e-5, 1e-5, p.label);
                }
                finally
                {
                    foreach (var b in v5Disposables) b.Dispose();
                }

                // 2) SoVITS 5 upsampling stages: Rates=[10,8,2,2,2], Kernels=[20,16,8,2,2], Taps=[2,2,4,1,1], including 48->24
                var sovitsStages = new (int tIn, int cIn, int cOut, int stride, int padding, int taps)[]
                {
                    (7,  96, 48, 10, 5, 2),
                    (9,  96, 48, 8,  4, 2),
                    (65, 48, 24, 2,  3, 4),
                    (31, 48, 24, 2,  0, 1),
                    (17, 48, 24, 2,  0, 1),
                };
                var svDisposables = new System.Collections.Generic.List<VulkanBuffer>();
                var svPrepared = new System.Collections.Generic.List<(VulkanBuffer xBuf, VulkanBuffer wBuf, VulkanBuffer bBuf, VulkanBuffer yBuf, int tIn, int tOut, int cIn, int cOut, int stride, int padding, int taps, float[] expected, string label)>();
                try
                {
                    int seed = 200;
                    foreach (var s in sovitsStages)
                    {
                        int tOut = s.tIn * s.stride;
                        var xData = Rand(s.tIn * s.cIn, seed++);
                        var wData = Rand(s.stride * s.taps * s.cIn * s.cOut, seed++);
                        var bData = Rand(s.cOut, seed++);
                        var xBuf = UploadFloats(ctx, xData);
                        var wBuf = UploadFloats(ctx, wData);
                        var bBuf = UploadFloats(ctx, bData);
                        var yBuf = AllocFloats(ctx, tOut * s.cOut);
                        svDisposables.AddRange(new[] { xBuf, wBuf, bBuf, yBuf });
                        svPrepared.Add((xBuf, wBuf, bBuf, yBuf, s.tIn, tOut, s.cIn, s.cOut, s.stride, s.padding, s.taps,
                            CpuConvT(xData, wData, bData, s.tIn, tOut, s.cIn, s.cOut, s.stride, s.padding, s.taps, slope),
                            $"sovits convt tIn={s.tIn} cIn={s.cIn} cOut={s.cOut} s={s.stride} taps={s.taps}"));
                    }
                    var rec = new VulkanGraphRecorder(ctx, ops);
                    rec.Begin();
                    foreach (var p in svPrepared)
                    {
                        VulkanVocoderOps.ConvT(rec, VulkanBufferSlice.Whole(p.xBuf), VulkanBufferSlice.Whole(p.wBuf),
                            VulkanBufferSlice.Whole(p.bBuf), VulkanBufferSlice.Whole(p.yBuf),
                            (uint)p.tIn, (uint)p.tOut, (uint)p.cIn, (uint)p.cOut,
                            (uint)p.stride, (uint)p.padding, (uint)p.taps, slope);
                    }
                    rec.EndAndWait();
                    Assert.Equal(5, rec.DispatchCount);
                    foreach (var p in svPrepared)
                        AssertRel(p.expected, ReadFloats(p.yBuf, p.expected.Length), 1e-5, 1e-5, p.label);
                }
                finally
                {
                    foreach (var b in svDisposables) b.Dispose();
                }

                // 3) Fallback cases: tOut != tIn * stride, and non-vec4-aligned channels (cIn=6, cOut=6)
                var fallbackCases = new (int tIn, int tOut, int cIn, int cOut, int stride, int padding, int taps, string label)[]
                {
                    (7, 15, 16, 16, 2, 1, 2, "fallback tOut!=tIn*stride"),
                    (9, 18, 6,  6,  2, 1, 2, "fallback unaligned cIn/cOut"),
                };
                foreach (var fc in fallbackCases)
                {
                    var xData = Rand(fc.tIn * fc.cIn, 301);
                    var wData = Rand(fc.stride * fc.taps * fc.cIn * fc.cOut, 302);
                    var bData = Rand(fc.cOut, 303);
                    using var xBuf = UploadFloats(ctx, xData);
                    using var wBuf = UploadFloats(ctx, wData);
                    using var bBuf = UploadFloats(ctx, bData);
                    using var yBuf = AllocFloats(ctx, fc.tOut * fc.cOut);
                    var rec = new VulkanGraphRecorder(ctx, ops);
                    rec.Begin();
                    VulkanVocoderOps.ConvT(rec, VulkanBufferSlice.Whole(xBuf), VulkanBufferSlice.Whole(wBuf),
                        VulkanBufferSlice.Whole(bBuf), VulkanBufferSlice.Whole(yBuf),
                        (uint)fc.tIn, (uint)fc.tOut, (uint)fc.cIn, (uint)fc.cOut,
                        (uint)fc.stride, (uint)fc.padding, (uint)fc.taps, slope);
                    rec.EndAndWait();
                    Assert.Equal(1, rec.DispatchCount);
                    var expected = CpuConvT(xData, wData, bData, fc.tIn, fc.tOut, fc.cIn, fc.cOut, fc.stride, fc.padding, fc.taps, slope);
                    AssertRel(expected, ReadFloats(yBuf, expected.Length), 1e-5, 1e-5, fc.label);
                }
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanVocoderOps_ConvGemm_Vec4Parity()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            Skip.If(!ctx.SupportsPushDescriptors, "VK_KHR_push_descriptor unavailable");
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                var cases = new (int frames, int inC, int outC, int kernel, int dilation, bool addRes, float slope)[]
                {
                    (17, 16, 24, 3, 1, false, 0.1f),
                    (73, 32, 48, 3, 3, true,  0.1f),
                    (64, 48, 64, 7, 5, true,  0.1f),
                    (29, 32, 96, 3, 1, false, 1.0f),
                };
                int seed = 400;
                foreach (var c in cases)
                {
                    int pad = (c.kernel * c.dilation - c.dilation) / 2;
                    int tapStride = c.inC * c.outC;
                    var xData = Rand(c.frames * c.inC, seed++);
                    var wData = Rand(c.kernel * tapStride, seed++);
                    var bData = Rand(c.outC, seed++);
                    var rData = Rand(c.frames * c.outC, seed++);
                    using var xBuf = UploadFloats(ctx, xData);
                    using var wBuf = UploadFloats(ctx, wData);
                    using var bBuf = UploadFloats(ctx, bData);
                    using var rBuf = UploadFloats(ctx, rData);
                    using var yBuf = AllocFloats(ctx, c.frames * c.outC);

                    var rec = new VulkanGraphRecorder(ctx, ops);
                    rec.Begin();
                    VulkanVocoderOps.ConvGemm(rec, VulkanBufferSlice.Whole(xBuf), VulkanBufferSlice.Whole(wBuf),
                        VulkanBufferSlice.Whole(bBuf), VulkanBufferSlice.Whole(rBuf), VulkanBufferSlice.Whole(yBuf),
                        (uint)c.frames, (uint)c.inC, (uint)c.outC, (uint)c.kernel, (uint)c.dilation, (uint)pad,
                        (uint)tapStride, c.addRes, c.slope);
                    rec.EndAndWait();
                    Assert.Equal(1, rec.DispatchCount);

                    var expected = CpuConv1d(xData, wData, bData, rData, c.frames, c.inC, c.outC, c.kernel, c.dilation, pad, tapStride, c.addRes, c.slope);
                    AssertRel(expected, ReadFloats(yBuf, expected.Length), 1e-5, 1e-5,
                        $"conv1d_gemm T={c.frames} C={c.inC}->{c.outC} k={c.kernel} d={c.dilation} res={c.addRes}");
                }
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanVocoderOps_ConvGemm_OutputActivationAndNonMod16InC_Parity()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            Skip.If(!ctx.SupportsPushDescriptors, "VK_KHR_push_descriptor unavailable");
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                var cases = new (int frames, int inC, int outC, int kernel, int dilation, bool addRes, float slope, VulkanActivation outAct, float outParam)[]
                {
                    // Conformer Ffn1 shape (ReLU = LeakyRelu with slope 0)
                    (71, 192, 768, 3, 1, false, 1.0f, VulkanActivation.LeakyRelu, 0.0f),
                    // LeakyRelu output activation with non-zero slope, with and without residual, tail rows/cols
                    (19, 32,  44,  3, 1, false, 1.0f, VulkanActivation.LeakyRelu, 0.1f),
                    (67, 48,  68,  3, 3, true,  0.1f, VulkanActivation.LeakyRelu, 0.2f),
                    // V5 vocoder conv_pre shape (inC=100, inC%16!=0, inC%4==0)
                    (13, 100, 512, 7, 1, false, 1.0f, VulkanActivation.None,      0.0f),
                    // Full 64-row tile + tail with inC%16!=0 and output ReLU
                    (64, 100, 128, 7, 1, false, 1.0f, VulkanActivation.LeakyRelu, 0.0f),
                    (23, 12,  20,  5, 2, true,  0.1f, VulkanActivation.LeakyRelu, 0.05f),
                };
                int seed = 450;
                foreach (var c in cases)
                {
                    int pad = (c.kernel * c.dilation - c.dilation) / 2;
                    int tapStride = ((c.inC * c.outC * 4 + 255) & ~255) / 4;
                    var xData = Rand(c.frames * c.inC, seed++);
                    var wData = Rand(c.kernel * tapStride, seed++);
                    var bData = Rand(c.outC, seed++);
                    var rData = Rand(c.frames * c.outC, seed++);
                    using var xBuf = UploadFloats(ctx, xData);
                    using var wBuf = UploadFloats(ctx, wData);
                    using var bBuf = UploadFloats(ctx, bData);
                    using var rBuf = UploadFloats(ctx, rData);
                    using var yBuf = AllocFloats(ctx, c.frames * c.outC);

                    var rec = new VulkanGraphRecorder(ctx, ops);
                    rec.Begin();
                    VulkanVocoderOps.ConvGemm(rec, VulkanBufferSlice.Whole(xBuf), VulkanBufferSlice.Whole(wBuf),
                        VulkanBufferSlice.Whole(bBuf), VulkanBufferSlice.Whole(rBuf), VulkanBufferSlice.Whole(yBuf),
                        (uint)c.frames, (uint)c.inC, (uint)c.outC, (uint)c.kernel, (uint)c.dilation, (uint)pad,
                        (uint)tapStride, c.addRes, c.slope, c.outAct, c.outParam);
                    rec.EndAndWait();
                    Assert.Equal(1, rec.DispatchCount);

                    var expected = CpuConv1d(xData, wData, bData, rData, c.frames, c.inC, c.outC, c.kernel, c.dilation, pad, tapStride, c.addRes, c.slope);
                    if (c.outAct == VulkanActivation.LeakyRelu)
                    {
                        for (int i = 0; i < expected.Length; i++)
                            if (expected[i] < 0f) expected[i] *= c.outParam;
                    }
                    AssertRel(expected, ReadFloats(yBuf, expected.Length), 1e-5, 1e-5,
                        $"conv1d_gemm T={c.frames} C={c.inC}->{c.outC} k={c.kernel} d={c.dilation} res={c.addRes} outAct={c.outAct}({c.outParam})");
                }

                // Unsupported output activation must be rejected.
                var dummyRec = new VulkanGraphRecorder(() => true, onBegin: () => { }, onEndAndWait: () => { });
                dummyRec.Begin();
                Assert.Throws<ArgumentException>(() =>
                    VulkanVocoderOps.ConvGemm(dummyRec, default, default, default, default, default,
                        16, 16, 16, 3, 1, 1, 256, false, 1f, VulkanActivation.GeluTanh, 0f));
                // Non-multiple-of-4 inC must be rejected.
                Assert.Throws<ArgumentException>(() =>
                    VulkanVocoderOps.ConvGemm(dummyRec, default, default, default, default, default,
                        16, 10, 16, 3, 1, 1, 160, false, 1f, VulkanActivation.None, 0f));
                dummyRec.EndAndWait();
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }

        [SkippableFact]
        public void VulkanCfmOps_MatVecBiasFp16W_SingleAndBatchParity()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            Skip.If(!ctx.SupportsPushDescriptors, "VK_KHR_push_descriptor unavailable");
            Skip.If(ctx.DeviceInfo.SubgroupSize < 8 || ctx.DeviceInfo.SubgroupSize > 64, $"SubgroupSize {ctx.DeviceInfo.SubgroupSize} outside [8, 64]");
            using var ops = MakeOps(ctx, out var cache, out var cachePath);
            try
            {
                var shapes = new (int n, int k)[] { (96, 128), (384, 256) };
                int seed = 500;
                foreach (var (n, k) in shapes)
                {
                    var wFloat = Rand(n * k, seed++);
                    var wHalfBytes = new byte[n * k * 2];
                    var wDequant = new float[n * k];
                    for (int i = 0; i < n * k; i++)
                    {
                        Half h = (Half)wFloat[i];
                        wDequant[i] = (float)h;
                        BinaryPrimitives.WriteUInt16LittleEndian(wHalfBytes.AsSpan(i * 2, 2), BitConverter.HalfToUInt16Bits(h));
                    }
                    var bData = Rand(n, seed++);
                    using var wBuf = UploadBytes(ctx, wHalfBytes);
                    using var bBuf = UploadFloats(ctx, bData);

                    foreach (bool applySilu in new[] { false, true })
                    {
                        // Single-vector shader: cfm_matvec_bias_fp16w_f32
                        var xSingle = Rand(k, seed++);
                        using var xBuf = UploadFloats(ctx, xSingle);
                        using var yBuf = AllocFloats(ctx, n);
                        var rec = new VulkanGraphRecorder(ctx, ops);
                        rec.Begin();
                        VulkanCfmOps.CfmMatVecBiasFp16W(rec, VulkanBufferSlice.Whole(wBuf), VulkanBufferSlice.Whole(xBuf),
                            VulkanBufferSlice.Whole(bBuf), VulkanBufferSlice.Whole(yBuf),
                            (uint)n, (uint)k, applySilu, ctx.DeviceInfo.SubgroupSize);
                        rec.EndAndWait();
                        Assert.Equal(1, rec.DispatchCount);

                        var expSingle = new float[n];
                        for (int r = 0; r < n; r++)
                        {
                            double acc = bData[r];
                            for (int c = 0; c < k; c++)
                                acc += (double)wDequant[r * k + c] * xSingle[c];
                            float v = (float)acc;
                            if (applySilu) v = v / (1f + MathF.Exp(-v));
                            expSingle[r] = v;
                        }
                        AssertRel(expSingle, ReadFloats(yBuf, n), 1e-5, 1e-5, $"matvec_fp16w N={n} K={k} silu={applySilu}");

                        // Batched shader: cfm_matvec_bias_batch_fp16w_f32 for U = 1..4
                        for (int uCount = 1; uCount <= 4; uCount++)
                        {
                            var xBatch = Rand(uCount * k, seed++);
                            using var xbBuf = UploadFloats(ctx, xBatch);
                            using var ybBuf = AllocFloats(ctx, uCount * n);
                            var recB = new VulkanGraphRecorder(ctx, ops);
                            recB.Begin();
                            VulkanCfmOps.CfmMatVecBiasBatchFp16W(recB, VulkanBufferSlice.Whole(wBuf), VulkanBufferSlice.Whole(xbBuf),
                                VulkanBufferSlice.Whole(bBuf), VulkanBufferSlice.Whole(ybBuf),
                                (uint)n, (uint)k, (uint)uCount, applySilu, ctx.DeviceInfo.SubgroupSize);
                            recB.EndAndWait();
                            Assert.Equal(1, recB.DispatchCount);

                            var expBatch = new float[uCount * n];
                            for (int u = 0; u < uCount; u++)
                            {
                                for (int r = 0; r < n; r++)
                                {
                                    double acc = bData[r];
                                    for (int c = 0; c < k; c++)
                                        acc += (double)wDequant[r * k + c] * xBatch[u * k + c];
                                    float v = (float)acc;
                                    if (applySilu) v = v / (1f + MathF.Exp(-v));
                                    expBatch[u * n + r] = v;
                                }
                            }
                            AssertRel(expBatch, ReadFloats(ybBuf, uCount * n), 1e-5, 1e-5,
                                $"matvec_batch_fp16w U={uCount} N={n} K={k} silu={applySilu}");
                        }
                    }
                }
            }
            finally
            {
                ops.Dispose(); cache.Dispose();
                try { File.Delete(cachePath); } catch { }
            }
        }
    }
}

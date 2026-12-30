using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    [Collection("SyntheticSafetensors")]
    [Trait("Category", "PortableCpu")]
    public class NativeInferenceKernelTests
    {
        private static float[] RandomArray(int count, int seed)
        {
            var rng = new Random(seed);
            var values = new float[count];
            for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return values;
        }

        private static void AssertClose(float[] expected, float[] actual, double relativeTolerance = 1e-4)
        {
            Assert.Equal(expected.Length, actual.Length);
            double maxAbs = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"non-finite output at {i}");
                maxAbs = Math.Max(maxAbs, Math.Abs(expected[i]));
            }
            double tolerance = Math.Max(1e-5, maxAbs * relativeTolerance);
            for (int i = 0; i < expected.Length; i++)
            {
                double diff = Math.Abs(expected[i] - actual[i]);
                Assert.True(diff <= tolerance, $"mismatch at {i}: expected={expected[i]}, actual={actual[i]}, diff={diff}, tol={tolerance}");
            }
        }

        [Theory]
        [InlineData(1, 1, 1, 0, false)]
        [InlineData(3, 7, 5, 0, false)]
        [InlineData(4, 16, 17, 0, false)]
        [InlineData(7, 15, 33, 0, false)]
        [InlineData(13, 17, 65, 0, false)]
        [InlineData(37, 53, 29, 0, false)]
        [InlineData(130, 40, 300, 0, false)]
        [InlineData(64, 256, 128, 0, true)]
        [InlineData(37, 53, 29, 3, false)]
        [InlineData(13, 600, 65, 0, false)]
        [InlineData(64, 512, 128, 0, true)]
        [InlineData(37, 300, 29, 5, true)]
        public void Sgemm_MatchesNaiveReference(int m, int n, int k, int bOffset, bool accumulate)
        {
            var a = RandomArray(m * k, 11 + m + n);
            var b = RandomArray(k * (n + bOffset), 17 + m + k);
            var c = accumulate ? RandomArray(m * n, 23 + n) : new float[m * n];
            var expected = (float[])c.Clone();
            if (!accumulate) Array.Clear(expected);

            for (int i = 0; i < m; i++)
                for (int r = 0; r < k; r++)
                {
                    float av = a[i * k + r];
                    for (int j = 0; j < n; j++)
                        expected[i * n + j] += av * b[r * (n + bOffset) + bOffset + j];
                }

            NativeBlas.Sgemm(m, n, k, a, k, b, n + bOffset, c, n, accumulate, bOffset);
            AssertClose(expected, c);
        }

        [Fact]
        public void Sgemm_NonAccumulate_ClearsOnlyOutputRegion()
        {
            const int m = 3, n = 17, k = 4;
            var a = RandomArray(m * k, 101);
            var b = RandomArray(k * n, 102);
            var c = new float[m * n + 7];
            for (int i = 0; i < c.Length; i++) c[i] = 12345f;
            NativeBlas.Sgemm(m, n, k, a, k, b, n, c, n, accumulate: false);
            for (int i = m * n; i < c.Length; i++)
                Assert.Equal(12345f, c[i]);
        }

        [Fact]
        public void SgemmPackedBTaps_OutOfRangeShifts_DoNotOverrunAndProduceZero()
        {
            const int m = 3, n = 16, k = 4;
            var x = RandomArray(m * k, 103);
            var w0 = RandomArray(k * n, 104);
            var w1 = RandomArray(k * n, 105);
            var packed = new[] { NativeBlas.PackWeightB(w0, k, n), NativeBlas.PackWeightB(w1, k, n) };
            // Both shifts point completely outside [0, m): previously the non-AVX2 fallback
            // cleared tmp beyond its rented length when tStart > m.
            var shifts = new[] { -10, 10 };
            var y = new float[m * n];
            for (int i = 0; i < y.Length; i++) y[i] = 999f;
            NativeBlas.SgemmPackedBTaps(m, n, k, x, packed, shifts, y);
            for (int i = 0; i < y.Length; i++)
                Assert.Equal(0f, y[i]);
        }

        private static (Dictionary<string, SafeTensor> Tensors, float[] Weight, float[] Bias) MakeConvTensors(
            int outChannels, int inChannels, int kernel, int seed)
        {
            var weight = RandomArray(outChannels * inChannels * kernel, seed);
            var bias = RandomArray(outChannels, seed + 1);
            var tensors = new Dictionary<string, SafeTensor>
            {
                ["test.weight"] = new SafeTensor("test.weight", new[] { outChannels, inChannels, kernel }, weight),
                ["test.bias"] = new SafeTensor("test.bias", new[] { outChannels }, bias),
            };
            return (tensors, weight, bias);
        }

        private static float[] NaiveConv1d(float[] x, int inChannels, int outChannels, int frames, int kernel, int dilation,
            int padding, float[] weight, float[] bias, float leakySlope)
        {
            var y = new float[outChannels * frames];
            for (int o = 0; o < outChannels; o++)
                for (int t = 0; t < frames; t++)
                {
                    float sum = bias[o];
                    for (int k = 0; k < kernel; k++)
                        for (int c = 0; c < inChannels; c++)
                        {
                            int source = t - padding + k * dilation;
                            if ((uint)source >= (uint)frames) continue;
                            float v = x[c * frames + source];
                            if (leakySlope != 0f && v < 0f) v *= leakySlope;
                            sum += v * weight[(o * inChannels + c) * kernel + k];
                        }
                    y[o * frames + t] = sum;
                }
            return y;
        }

        [Theory]
        [InlineData(8, 5, 1, 1, 25, 0.1f)]
        [InlineData(8, 5, 3, 1, 131, 0f)]
        [InlineData(8, 5, 7, 3, 131, 0.1f)]
        [InlineData(8, 5, 11, 5, 440, 0.1f)]
        [InlineData(16, 16, 3, 1, 300, 0.1f)]
        [InlineData(12, 3, 4, 1, 17, 0f)]
        [InlineData(1, 16, 7, 1, 1000, 0.01f)]
        [InlineData(3, 8, 5, 2, 250, 0.1f)]
        public void Conv1d_MatchesNaiveReference(int outChannels, int inChannels, int kernel, int dilation,
            int frames, float leakySlope)
        {
            int padding = ((kernel - 1) * dilation) / 2;
            var (tensors, weight, bias) = MakeConvTensors(outChannels, inChannels, kernel, 31 + frames);
            var conv = new Conv1d(tensors, "test", dilation, padding);
            var x = RandomArray(inChannels * frames, 37 + outChannels);
            var expected = NaiveConv1d(x, inChannels, outChannels, frames, kernel, dilation, padding, weight, bias, leakySlope);
            var actual = conv.Forward(x, frames, leakySlope);
            AssertClose(expected, actual);
        }

        [Theory]
        [InlineData(4, 3, 4, 2, 1, 25, 0f)]
        [InlineData(6, 4, 5, 2, 1, 40, 0f)]
        [InlineData(8, 6, 6, 3, 1, 33, 0f)]
        [InlineData(4, 4, 4, 2, 1, 17, 0f)]
        public void ConvTranspose1d_MatchesNaiveReference(int inChannels, int outChannels, int kernel, int stride,
            int padding, int frames, float _)
        {
            var weight = RandomArray(inChannels * outChannels * kernel, 41 + inChannels);
            var bias = RandomArray(outChannels, 43 + outChannels);
            var tensors = new Dictionary<string, SafeTensor>
            {
                ["test.weight"] = new SafeTensor("test.weight", new[] { inChannels, outChannels, kernel }, weight),
                ["test.bias"] = new SafeTensor("test.bias", new[] { outChannels }, bias),
            };
            var conv = new ConvTranspose1d(tensors, "test", stride, padding);
            var x = RandomArray(inChannels * frames, 47 + frames);
            int outFrames = (frames - 1) * stride - 2 * padding + kernel;
            var expected = new float[outChannels * outFrames];
            for (int o = 0; o < outChannels; o++)
                for (int t = 0; t < outFrames; t++) expected[o * outFrames + t] = bias[o];
            for (int c = 0; c < inChannels; c++)
                for (int t = 0; t < frames; t++)
                    for (int k = 0; k < kernel; k++)
                    {
                        int outT = t * stride - padding + k;
                        if ((uint)outT >= (uint)outFrames) continue;
                        float xv = x[c * frames + t];
                        for (int o = 0; o < outChannels; o++)
                            expected[o * outFrames + outT] += xv * weight[(c * outChannels + o) * kernel + k];
                    }
            var actual = conv.Forward(x, frames);
            AssertClose(expected, actual);
        }

        [Fact]
        public async Task NativeBlas_ThreadCap_ScopesNestedAndIsolatesConcurrentTasks()
        {
            NativeBlas.Initialize();
            int baseline = NativeBlas.Threads;
            Assert.True(baseline >= 1);

            // Non-positive cap is a no-op.
            using (NativeBlas.BeginThreadCap(0))
                Assert.Equal(baseline, NativeBlas.Threads);
            using (NativeBlas.BeginThreadCap(-4))
                Assert.Equal(baseline, NativeBlas.Threads);

            // Cap above baseline still respects baseline.
            using (NativeBlas.BeginThreadCap(baseline + 100))
                Assert.Equal(baseline, NativeBlas.Threads);

            // Scoped cap, nested intersection, and restoration on dispose.
            using (NativeBlas.BeginThreadCap(2))
            {
                Assert.Equal(Math.Min(baseline, 2), NativeBlas.Threads);
                using (NativeBlas.BeginThreadCap(1))
                    Assert.Equal(1, NativeBlas.Threads);
                Assert.Equal(Math.Min(baseline, 2), NativeBlas.Threads);

                // Wider nested cap does not loosen outer cap.
                using (NativeBlas.BeginThreadCap(baseline + 10))
                    Assert.Equal(Math.Min(baseline, 2), NativeBlas.Threads);
            }
            Assert.Equal(baseline, NativeBlas.Threads);

            // Overlapping capped task must not throttle a concurrent uncapped task.
            using var entered = new ManualResetEventSlim(false);
            using var release = new ManualResetEventSlim(false);
            int cappedObserved = -1;
            int uncappedObserved = -1;

            var cappedTask = Task.Run(() =>
            {
                using var _ = NativeBlas.BeginThreadCap(1);
                cappedObserved = NativeBlas.Threads;
                // Also verify SgemmPackedB executes cleanly under thread cap.
                var a = RandomArray(12 * 16, 201);
                var b = NativeBlas.PackWeightB(RandomArray(16 * 32, 202), 16, 32);
                var c = new float[12 * 32];
                NativeBlas.SgemmPackedB(12, 32, 16, a, 16, b, c, 32, maxThreads: 16);
                entered.Set();
                release.Wait(TimeSpan.FromSeconds(5));
            });

            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));
            var uncappedTask = Task.Run(() =>
            {
                uncappedObserved = NativeBlas.Threads;
            });
            await uncappedTask;
            release.Set();
            await cappedTask;

            Assert.Equal(1, cappedObserved);
            Assert.Equal(baseline, uncappedObserved);
            Assert.Equal(baseline, NativeBlas.Threads);
        }

        [Theory]
        [InlineData(64, 64)]
        [InlineData(33, 37)]
        [InlineData(128, 768)]
        [InlineData(64, 1024)]
        public void PackWeightBInto_DirectQkvPacking_MatchesSeparatePackAndConcat(int k, int n)
        {
            var wq = RandomArray(k * n, 301 + k);
            var wk = RandomArray(k * n, 302 + n);
            var wv = RandomArray(k * n, 303 + k + n);

            var qPacked = NativeBlas.PackWeightB(wq, k, n);
            var kPacked = NativeBlas.PackWeightB(wk, k, n);
            var vPacked = NativeBlas.PackWeightB(wv, k, n);
            var expected = new float[qPacked.Length + kPacked.Length + vPacked.Length];
            Array.Copy(qPacked, 0, expected, 0, qPacked.Length);
            Array.Copy(kPacked, 0, expected, qPacked.Length, kPacked.Length);
            Array.Copy(vPacked, 0, expected, qPacked.Length + kPacked.Length, vPacked.Length);

            int panelLen = NativeBlas.PackedWeightBLength(k, n);
            Assert.Equal(qPacked.Length, panelLen);
            var actual = new float[3 * panelLen];
            NativeBlas.PackWeightBInto(wq, k, n, actual, 0);
            NativeBlas.PackWeightBInto(wk, k, n, actual, panelLen);
            NativeBlas.PackWeightBInto(wv, k, n, actual, 2 * panelLen);

            Assert.Equal(expected, actual);
            Assert.Throws<ArgumentException>(() => NativeBlas.PackWeightBInto(wq, k, n, new float[panelLen - 1], 0));
            Assert.Throws<ArgumentException>(() => NativeBlas.PackWeightBInto(wq, k, n, actual, actual.Length - panelLen + 1));
        }

        [Theory]
        [InlineData(16, 8, 1)]
        [InlineData(23, 17, 1)]
        [InlineData(32, 24, 3)]
        [InlineData(29, 13, 5)]
        public void PackConv1dTapWeightB_MatchesTransposeAndPackWeightB(int outChannels, int inChannels, int kernel)
        {
            var weight = RandomArray(outChannels * inChannels * kernel, 401 + outChannels + kernel);
            for (int tap = 0; tap < kernel; tap++)
            {
                var wt = new float[inChannels * outChannels];
                for (int o = 0; o < outChannels; o++)
                {
                    int oBase = o * inChannels;
                    for (int c = 0; c < inChannels; c++)
                        wt[c * outChannels + o] = weight[(oBase + c) * kernel + tap];
                }
                var expected = NativeBlas.PackWeightB(wt, inChannels, outChannels);
                var actual = NativeBlas.PackConv1dTapWeightB(weight, outChannels, inChannels, kernel, tap);
                Assert.Equal(expected, actual);
            }

            var (tensors, _, _) = MakeConvTensors(outChannels, inChannels, kernel, 411 + outChannels);
            _ = new Conv1d(tensors, "test");
            Assert.False(tensors.ContainsKey("test.weight"));
            Assert.True(tensors.ContainsKey("test.bias"));
        }

        [Theory]
        [InlineData(8, 8, 4, 2, 1)]
        [InlineData(16, 8, 12, 6, 3)]
        [InlineData(16, 16, 20, 10, 5)]
        [InlineData(12, 24, 8, 4, 2)]
        public void PackConvTranspose1dWeightB_MatchesTransposeAndPackWeightB(
            int inChannels, int outChannels, int kernel, int stride, int padding)
        {
            var weight = RandomArray(inChannels * outChannels * kernel, 501 + inChannels + outChannels);
            int tapsPerPhase = kernel / stride;
            int totalN = tapsPerPhase * stride * outChannels;
            var wt = new float[inChannels * totalN];
            for (int phase = 0; phase < stride; phase++)
            {
                int r = (phase + padding) % stride;
                int k0 = r < 0 ? r + stride : r;
                for (int j = 0; j < tapsPerPhase; j++)
                {
                    int k = k0 + j * stride;
                    int dstBase = (j * stride + phase) * outChannels;
                    for (int c = 0; c < inChannels; c++)
                    {
                        int cRow = c * totalN + dstBase;
                        int wCBase = c * outChannels;
                        for (int o = 0; o < outChannels; o++)
                            wt[cRow + o] = weight[(wCBase + o) * kernel + k];
                    }
                }
            }
            var expected = NativeBlas.PackWeightB(wt, inChannels, totalN);
            var actual = NativeBlas.PackConvTranspose1dWeightB(weight, inChannels, outChannels, kernel, stride, padding);
            Assert.Equal(expected, actual);

            var bias = RandomArray(outChannels, 511 + outChannels);
            var tensors = new Dictionary<string, SafeTensor>
            {
                ["test.weight"] = new SafeTensor("test.weight", new[] { inChannels, outChannels, kernel }, weight),
                ["test.bias"] = new SafeTensor("test.bias", new[] { outChannels }, bias),
            };
            _ = new ConvTranspose1d(tensors, "test", stride, padding);
            Assert.False(tensors.ContainsKey("test.weight"));
            Assert.True(tensors.ContainsKey("test.bias"));
        }

        [Fact]
        public void SafeTensorFile_Load_DirectTypedRead_MatchesExactF32AndI8Values()
        {
            string tempPath = Path.Combine(Path.GetTempPath(), $"astratts-st-{Guid.NewGuid():N}.safetensors");
            try
            {
                float[] expectedF32 = [0f, -0f, 1.25f, -3.5f, float.Epsilon, 12345.678f, -9876.5f];
                sbyte[] expectedI8 = [sbyte.MinValue, -42, -1, 0, 1, 42, sbyte.MaxValue];

                int f32Bytes = expectedF32.Length * sizeof(float);
                int i8Bytes = expectedI8.Length * sizeof(sbyte);
                // Place I8 first in the payload but list F32 first in JSON to exercise non-sequential seeks.
                var headerObj = new Dictionary<string, object>
                {
                    ["__metadata__"] = new Dictionary<string, string>
                    {
                        ["schema"] = "test-schema-v1",
                        ["component"] = "test-comp",
                    },
                    ["weights.f32"] = new Dictionary<string, object>
                    {
                        ["dtype"] = "F32",
                        ["shape"] = new[] { expectedF32.Length },
                        ["data_offsets"] = new long[] { i8Bytes, i8Bytes + f32Bytes },
                    },
                    ["weights.i8"] = new Dictionary<string, object>
                    {
                        ["dtype"] = "I8",
                        ["shape"] = new[] { expectedI8.Length },
                        ["data_offsets"] = new long[] { 0, i8Bytes },
                    },
                    ["empty.f32"] = new Dictionary<string, object>
                    {
                        ["dtype"] = "F32",
                        ["shape"] = new[] { 0 },
                        ["data_offsets"] = new long[] { 0, 0 },
                    },
                };

                byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(headerObj));
                using (var fs = new FileStream(tempPath, FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    Span<byte> lenBuf = stackalloc byte[8];
                    BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
                    fs.Write(lenBuf);
                    fs.Write(headerBytes);
                    fs.Write(MemoryMarshal.AsBytes(expectedI8.AsSpan()));
                    fs.Write(MemoryMarshal.AsBytes(expectedF32.AsSpan()));
                }

                var loaded = SafeTensorFile.Load(tempPath, "test-schema-v1", "test-comp");
                Assert.Equal(3, loaded.Count);
                Assert.Equal(expectedF32, loaded["weights.f32"].Data);
                Assert.Null(loaded["weights.f32"].Int8);
                Assert.Equal(expectedI8, loaded["weights.i8"].Int8);
                Assert.Empty(loaded["weights.i8"].Data);
                Assert.Empty(loaded["empty.f32"].Data);
            }
            finally
            {
                try { File.Delete(tempPath); } catch { }
            }
        }
    }
}

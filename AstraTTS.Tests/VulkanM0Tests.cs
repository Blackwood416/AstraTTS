using System;
using System.Buffers.Binary;
using System.Reflection;
using System.Runtime.InteropServices;
using AstraTTS.Vulkan;
using Vortice.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// M0 Vulkan smoke tests. Every GPU test is skippable: machines without a usable Vulkan
    /// compute device (CI, containers) skip instead of failing.
    /// </summary>
    [Collection("Vulkan")]
    public class VulkanM0Tests
    {
        [Theory]
        [InlineData(1u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u)]
        [InlineData(1u, 0u, 0u, 1u, 1u, 0u, 1u, 0u, 0u)]
        [InlineData(1u, 1u, 0u, 1u, 0u, 0u, 1u, 0u, 0u)]
        [InlineData(1u, 0u, 0u, 1u, 3u, 0u, 1u, 0u, 0u)]
        [InlineData(1u, 3u, 0u, 1u, 0u, 0u, 1u, 0u, 0u)]
        [InlineData(1u, 1u, 0u, 1u, 2u, 0u, 1u, 1u, 0u)]
        [InlineData(1u, 2u, 0u, 1u, 1u, 0u, 1u, 1u, 0u)]
        [InlineData(1u, 1u, 0u, 1u, 3u, 0u, 1u, 1u, 0u)]
        [InlineData(1u, 3u, 0u, 1u, 1u, 0u, 1u, 1u, 0u)]
        [InlineData(1u, 2u, 0u, 1u, 3u, 0u, 1u, 2u, 0u)]
        [InlineData(1u, 3u, 0u, 1u, 2u, 0u, 1u, 2u, 0u)]
        [InlineData(1u, 3u, 0u, 1u, 3u, 0u, 1u, 3u, 0u)]
        [InlineData(1u, 2u, 150u, 1u, 2u, 100u, 1u, 2u, 100u)]
        [InlineData(1u, 2u, 100u, 1u, 2u, 150u, 1u, 2u, 100u)]
        public void VulkanLoader_MinVersion_ClampsAcrossApiVersionCombinations(
            uint aMaj, uint aMin, uint aPatch,
            uint bMaj, uint bMin, uint bPatch,
            uint expMaj, uint expMin, uint expPatch)
        {
            var a = new VkVersion(aMaj, aMin, aPatch);
            var b = new VkVersion(bMaj, bMin, bPatch);
            var expected = new VkVersion(expMaj, expMin, expPatch);

            Assert.Equal(expected, VulkanLoader.MinVersion(a, b));
        }

        [Fact]
        public void VulkanLoader_EffectiveVersion_ClampsLoaderAndDeviceVersions()
        {
            // 1.0 loader with 1.3 device must stay at 1.0 so 1.1+ entry points are skipped.
            var app10 = VulkanLoader.ClampApplicationApiVersion(new VkVersion(1, 0, 0));
            Assert.Equal(new VkVersion(1, 0, 0), VulkanLoader.MinVersion(new VkVersion(1, 3, 0), app10));

            // 1.4 loader clamps appApiVersion to 1.3; 1.2 device clamps effective version to 1.2.
            var app14 = VulkanLoader.ClampApplicationApiVersion(new VkVersion(1, 4, 0));
            Assert.Equal(new VkVersion(1, 3, 0), app14);
            Assert.Equal(new VkVersion(1, 2, 0), VulkanLoader.MinVersion(new VkVersion(1, 2, 0), app14));
            Assert.Equal(new VkVersion(1, 3, 0), VulkanLoader.MinVersion(new VkVersion(1, 4, 0), app14));
        }

        [Fact]
        public void VulkanContext_HasNoPublicConstructors()
        {
            var ctors = typeof(VulkanContext).GetConstructors(BindingFlags.Public | BindingFlags.Instance);
            Assert.Empty(ctors);
        }

        [Fact]
        public void VulkanContext_FindMemoryType_PrefersHostCachedWhenAvailable()
        {
            VkPhysicalDeviceMemoryProperties mem = default;
            mem.memoryTypeCount = 3;
            mem.memoryTypes[0] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.DeviceLocal };
            mem.memoryTypes[1] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent };
            mem.memoryTypes[2] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent | VkMemoryPropertyFlags.HostCached };

            uint selected = VulkanContext.FindMemoryType(
                in mem,
                typeBits: 0b111u,
                required: VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
                preferred: VkMemoryPropertyFlags.HostCached);

            Assert.Equal(2u, selected);
        }

        [Fact]
        public void VulkanContext_FindMemoryType_FallsBackToUncachedCoherentWhenHostCachedAbsent()
        {
            VkPhysicalDeviceMemoryProperties mem = default;
            mem.memoryTypeCount = 3;
            mem.memoryTypes[0] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.DeviceLocal };
            mem.memoryTypes[1] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent };
            mem.memoryTypes[2] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCached };

            uint selected = VulkanContext.FindMemoryType(
                in mem,
                typeBits: 0b111u,
                required: VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
                preferred: VkMemoryPropertyFlags.HostCached);

            Assert.Equal(1u, selected);

            // Also falls back when a cached-coherent heap exists but is excluded by typeBits.
            mem.memoryTypes[2] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent | VkMemoryPropertyFlags.HostCached };
            uint maskedSelected = VulkanContext.FindMemoryType(
                in mem,
                typeBits: 0b011u,
                required: VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
                preferred: VkMemoryPropertyFlags.HostCached);

            Assert.Equal(1u, maskedSelected);
        }

        [Fact]
        public void VulkanContext_FindMemoryType_ThrowsWhenRequiredFlagsUnavailable()
        {
            VkPhysicalDeviceMemoryProperties mem = default;
            mem.memoryTypeCount = 2;
            mem.memoryTypes[0] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.DeviceLocal };
            mem.memoryTypes[1] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCached };

            Assert.Throws<VulkanException>(() => VulkanContext.FindMemoryType(
                in mem,
                typeBits: 0b11u,
                required: VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
                preferred: VkMemoryPropertyFlags.HostCached));

            // Also throws when the only matching type is excluded by typeBits.
            mem.memoryTypes[1] = new VkMemoryType { propertyFlags = VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent };
            Assert.Throws<VulkanException>(() => VulkanContext.FindMemoryType(
                in mem,
                typeBits: 0b01u,
                required: VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent,
                preferred: VkMemoryPropertyFlags.HostCached));
        }

        [SkippableFact]
        public void VulkanBuffer_Download_RoundTripsData()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;

            var input = new byte[256];
            for (int i = 0; i < input.Length; i++)
                input[i] = (byte)((i * 37 + 13) & 0xFF);

            using var buf = ctx.CreateBuffer((ulong)input.Length, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            buf.Upload(input);

            var fullOut = new byte[input.Length];
            buf.Download(fullOut);
            Assert.Equal(input, fullOut);

            var sliceOut = new byte[64];
            buf.Download(sliceOut, srcOffset: 64);
            Assert.Equal(input.AsSpan(64, 64).ToArray(), sliceOut);
        }

        [SkippableFact]
        public void VulkanComputePipeline_FailedCreation_CleansUpPartialHandles()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;

            // bindingCount = -1 throws after vkCreateShaderModule succeeds, exercising catch -> Dispose().
            Assert.Throws<OverflowException>(() => new VulkanComputePipeline(ctx, "vec_add", 4, bindingCount: -1));

            // Context must remain healthy and able to create/dispose a valid pipeline afterward.
            using var validPipe = new VulkanComputePipeline(ctx, "vec_add", 4, bindingCount: 3);
            Assert.True(validPipe.Pipeline.IsNotNull);
        }

        [SkippableFact]
        public void VulkanProbe_ReportsDevicesOrSkips()
        {
            var probe = VulkanProbe.Probe();
            Skip.If(!probe.Available, "Vulkan unavailable: " + probe.Error);
            Assert.NotEmpty(probe.Devices);
            foreach (var d in probe.Devices)
            {
                Console.WriteLine($"[VulkanProbe] GPU{d.DeviceIndex} {d.Name} api={d.ApiVersion} type={d.DeviceType} " +
                                  $"coop={d.HasCooperativeMatrix} bf16={d.HasBfloat16CoopMat} subgroup={d.MinSubgroupSize}..{d.MaxSubgroupSize} default={d.SubgroupSize}");
                Assert.NotEmpty(d.QueueFamilies);
                Assert.NotEmpty(d.MemoryHeaps);
            }
        }

        [SkippableFact]
        public void VulkanVecAdd_MatchesCpu()
        {
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            const int n = 1024;
            var a = new float[n];
            var b = new float[n];
            var rng = new Random(123);
            for (int i = 0; i < n; i++) { a[i] = (float)(rng.NextDouble() * 2 - 1); b[i] = (float)(rng.NextDouble() * 2 - 1); }
            using var ba = ctx.CreateBuffer((ulong)(n * 4), VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            using var bb = ctx.CreateBuffer((ulong)(n * 4), VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            using var bc = ctx.CreateBuffer((ulong)(n * 4), VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            ba.Upload(MemoryMarshal.AsBytes(a.AsSpan()));
            bb.Upload(MemoryMarshal.AsBytes(b.AsSpan()));
            using var pipe = new VulkanComputePipeline(ctx, "vec_add", 4);
            pipe.SetBuffers(ba, bb, bc);
            var pc = new byte[4];
            BinaryPrimitives.WriteUInt32LittleEndian(pc, n);
            ctx.ResetCommandBuffer();
            ctx.BeginCommandBuffer();
            pipe.Record(ctx.CommandBuffer, (n + 255) / 256, 1, 1, pc);
            ctx.EndCommandBuffer();
            ctx.SubmitAndWait();
            var outBytes = new byte[n * 4];
            bc.Download(outBytes);
            var result = MemoryMarshal.Cast<byte, float>(outBytes);
            for (int i = 0; i < n; i++)
                Assert.True(MathF.Abs(result[i] - (a[i] + b[i])) < 1e-5f, $"vec_add mismatch at {i}");
        }

        [SkippableFact]
        public void VulkanGemm_F32_MatchesCpu()
        {
            RunSmallGemm(GemmPrecision.F32, "gemm_f32", 37, 53, 19);
        }

        [SkippableFact]
        public void VulkanGemm_Fp16CoopMat_MatchesCpu()
        {
            RunSmallGemm(GemmPrecision.Fp16, "gemm_fp16_cm", 37, 53, 19);
        }

        [SkippableFact]
        public void VulkanGemm_Bf16CoopMat_MatchesCpu()
        {
            RunSmallGemm(GemmPrecision.Bf16, "gemm_bf16_cm", 37, 53, 19);
        }

        private enum GemmPrecision { F32, Fp16, Bf16 }

        private static VulkanContext? TryCreateContext()
        {
            try
            {
                return VulkanContext.Create(0, Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION") == "1");
            }
            catch (Exception ex) when (ex is VulkanException || ex is DllNotFoundException || ex is TypeInitializationException)
            {
                Skip.If(true, "Vulkan context unavailable: " + ex.Message);
                return null;
            }
        }

        private static void RunSmallGemm(GemmPrecision p, string shader, int m, int n, int k)
        {
            var probe = VulkanProbe.Probe();
            Skip.If(!probe.Available, "Vulkan unavailable: " + probe.Error);
            using var ctx = TryCreateContext();
            if (ctx == null) return;
            bool cm = p != GemmPrecision.F32;
            if (cm)
            {
                Skip.If(!ctx.DeviceInfo.Extensions.Contains("VK_KHR_cooperative_matrix"), "VK_KHR_cooperative_matrix unavailable");
                Skip.If(ctx.DeviceInfo.SubgroupSize != 32, "M0 cooperative-matrix shaders require subgroupSize=32");
            }
            if (p == GemmPrecision.Fp16)
                Skip.If(!ctx.DeviceInfo.CooperativeMatrix.Any(c =>
                    c.M == 8 && c.N == 8 && c.K == 16 && c.AType == VkComponentTypeKHR.Float16 &&
                    c.BType == VkComponentTypeKHR.Float16 && c.CType == VkComponentTypeKHR.Float32 &&
                    c.ResultType == VkComponentTypeKHR.Float32 && c.Scope == VkScopeKHR.Subgroup),
                    "8x8x16 FP16 cooperative matrix unsupported");
            if (p == GemmPrecision.Bf16)
            {
                Skip.If(!ctx.DeviceInfo.HasBfloat16CoopMat, "shaderBFloat16CooperativeMatrix unsupported");
                Skip.If(!ctx.DeviceInfo.CooperativeMatrix.Any(c =>
                    c.M == 8 && c.N == 8 && c.K == 16 && c.AType == VkComponentTypeKHR.Bfloat16 &&
                    c.BType == VkComponentTypeKHR.Bfloat16 && c.CType == VkComponentTypeKHR.Float32 &&
                    c.ResultType == VkComponentTypeKHR.Float32 && c.Scope == VkScopeKHR.Subgroup),
                    "8x8x16 BF16 cooperative matrix unsupported");
            }

            int mp = cm ? ((m + 63) / 64) * 64 : m;
            int np = cm ? ((n + 63) / 64) * 64 : n;
            int kp = cm ? ((k + 15) / 16) * 16 : k;
            var rng = new Random(1234);
            var a = new float[m * k];
            var b = new float[k * n];
            for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() - 0.5);
            for (int i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() - 0.5);

            byte[] aBytes;
            byte[] bBytes;
            float[] aRef;
            float[] bRef;
            if (!cm)
            {
                aBytes = MemoryMarshal.AsBytes(a.AsSpan()).ToArray();
                bBytes = MemoryMarshal.AsBytes(b.AsSpan()).ToArray();
                aRef = a;
                bRef = b;
            }
            else
            {
                aRef = new float[mp * kp];
                bRef = new float[kp * np];
                if (p == GemmPrecision.Fp16)
                {
                    var ah = new Half[mp * kp];
                    var bh = new Half[kp * np];
                    for (int r = 0; r < m; r++)
                        for (int col = 0; col < k; col++) { ah[r * kp + col] = (Half)a[r * k + col]; aRef[r * kp + col] = (float)ah[r * kp + col]; }
                    for (int r = 0; r < k; r++)
                        for (int col = 0; col < n; col++) { bh[r * np + col] = (Half)b[r * n + col]; bRef[r * np + col] = (float)bh[r * np + col]; }
                    aBytes = MemoryMarshal.AsBytes(ah.AsSpan()).ToArray();
                    bBytes = MemoryMarshal.AsBytes(bh.AsSpan()).ToArray();
                }
                else
                {
                    var abits = new ushort[mp * kp];
                    var bbits = new ushort[kp * np];
                    for (int r = 0; r < m; r++)
                        for (int col = 0; col < k; col++) { abits[r * kp + col] = FloatToBf16(a[r * k + col]); aRef[r * kp + col] = Bf16ToFloat(abits[r * kp + col]); }
                    for (int r = 0; r < k; r++)
                        for (int col = 0; col < n; col++) { bbits[r * np + col] = FloatToBf16(b[r * n + col]); bRef[r * np + col] = Bf16ToFloat(bbits[r * np + col]); }
                    aBytes = MemoryMarshal.AsBytes(abits.AsSpan()).ToArray();
                    bBytes = MemoryMarshal.AsBytes(bbits.AsSpan()).ToArray();
                }
            }

            ulong cSize = (ulong)mp * (ulong)np * 4UL;
            using var ba = ctx.CreateBuffer((ulong)aBytes.Length, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            using var bb = ctx.CreateBuffer((ulong)bBytes.Length, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            using var bc = ctx.CreateBuffer(cSize, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
            ba.Upload(aBytes);
            bb.Upload(bBytes);
            using var pipe = new VulkanComputePipeline(ctx, shader, 12);
            pipe.SetBuffers(ba, bb, bc);
            var pc = new byte[12];
            BinaryPrimitives.WriteUInt32LittleEndian(pc.AsSpan(0), (uint)(cm ? mp : m));
            BinaryPrimitives.WriteUInt32LittleEndian(pc.AsSpan(4), (uint)(cm ? np : n));
            BinaryPrimitives.WriteUInt32LittleEndian(pc.AsSpan(8), (uint)(cm ? kp : k));
            uint gx = cm ? (uint)(np / 64) : (uint)((n + 63) / 64);
            uint gy = cm ? (uint)(mp / 64) : (uint)((m + 63) / 64);
            ctx.ResetCommandBuffer();
            ctx.BeginCommandBuffer();
            pipe.Record(ctx.CommandBuffer, gx, gy, 1, pc);
            ctx.EndCommandBuffer();
            ctx.SubmitAndWait();
            var outBytes = new byte[(int)cSize];
            bc.Download(outBytes);
            var outC = MemoryMarshal.Cast<byte, float>(outBytes);
            double maxAbs = 0, sumDiff2 = 0, sumRef2 = 0, dot = 0, normA = 0, normB = 0;
            for (int r = 0; r < m; r++)
            {
                for (int col = 0; col < n; col++)
                {
                    double sum = 0;
                    for (int kk = 0; kk < k; kk++)
                        sum += (double)aRef[(long)r * kp + kk] * bRef[(long)kk * np + col];
                    double got = outC[(int)((long)r * np + col)];
                    double diff = got - sum;
                    maxAbs = Math.Max(maxAbs, Math.Abs(diff));
                    sumDiff2 += diff * diff;
                    sumRef2 += sum * sum;
                    dot += got * sum;
                    normA += got * got;
                    normB += sum * sum;
                }
            }
            double relL2 = Math.Sqrt(sumDiff2 / Math.Max(1e-30, sumRef2));
            double cos = dot / (Math.Sqrt(normA * normB) + 1e-30);
            double relTol = p == GemmPrecision.F32 ? 1e-5 : 1e-4;
            Assert.True(relL2 < relTol, $"{p} GEMM relL2={relL2:E3} (maxAbs={maxAbs:E3}) exceeds {relTol:E1}");
            Assert.True(cos > 0.999999, $"{p} GEMM cos={cos:F6}");
        }

        private static ushort FloatToBf16(float v)
        {
            uint bits = BitConverter.SingleToUInt32Bits(v);
            if ((bits & 0x7F800000u) == 0x7F800000u) return (ushort)(bits >> 16);
            uint lsb = (bits >> 16) & 1u;
            bits += 0x7FFFu + lsb;
            return (ushort)(bits >> 16);
        }

        private static float Bf16ToFloat(ushort v) => BitConverter.UInt32BitsToSingle((uint)v << 16);
    }
}

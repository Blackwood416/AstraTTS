using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Vortice.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    [CollectionDefinition("Vulkan", DisableParallelization = true)]
    public sealed class VulkanCollectionDefinition { }

    [Collection("Vulkan")]
    public class VulkanPushDescriptorAndFallbackTests
    {
        private static VulkanDeviceInfo MakeDevice(
            int index,
            string name,
            VkPhysicalDeviceType type,
            bool hasCompute,
            bool hasPushDescriptors,
            ulong vramGb = 8,
            bool hasCoopMat = false,
            bool hasBf16CoopMat = false)
        {
            var info = new VulkanDeviceInfo
            {
                DeviceIndex = index,
                Name = name,
                DeviceType = type,
                HasCooperativeMatrix = hasCoopMat,
                HasBfloat16CoopMat = hasBf16CoopMat,
            };
            if (hasCompute)
            {
                info.QueueFamilies.Add(new VulkanQueueFamilyInfo
                {
                    Index = 0,
                    Flags = VkQueueFlags.Compute | VkQueueFlags.Graphics,
                    QueueCount = 1,
                });
            }
            if (vramGb > 0)
            {
                info.MemoryHeaps.Add(new VulkanMemoryHeapInfo
                {
                    Index = 0,
                    Size = vramGb * 1024UL * 1024UL * 1024UL,
                    Flags = VkMemoryHeapFlags.DeviceLocal,
                });
            }
            if (hasPushDescriptors)
                info.Extensions.Add(VulkanContext.PushDescriptorExtension);
            return info;
        }

        [Fact]
        public void SelectDeviceIndex_PrefersDeviceWithPushDescriptorsOverHigherScoringIncompatibleGpu()
        {
            var devices = new[]
            {
                MakeDevice(0, "Discrete-NoPush", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: false, vramGb: 24, hasCoopMat: true, hasBf16CoopMat: true),
                MakeDevice(1, "Integrated-WithPush", VkPhysicalDeviceType.IntegratedGpu, hasCompute: true, hasPushDescriptors: true, vramGb: 4),
            };

            int chosen = VulkanContext.SelectDeviceIndex(devices, requested: -1);
            Assert.Equal(1, chosen);
        }

        [Fact]
        public void SelectDeviceIndex_PicksHighestScoringAmongPushDescriptorDevices()
        {
            var devices = new[]
            {
                MakeDevice(0, "Integrated-WithPush", VkPhysicalDeviceType.IntegratedGpu, hasCompute: true, hasPushDescriptors: true, vramGb: 4),
                MakeDevice(1, "Discrete-WithPush", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: true, vramGb: 16, hasCoopMat: true),
                MakeDevice(2, "Discrete-NoPush", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: false, vramGb: 24, hasCoopMat: true, hasBf16CoopMat: true),
            };

            int chosen = VulkanContext.SelectDeviceIndex(devices, requested: -1);
            Assert.Equal(1, chosen);
        }

        [Fact]
        public void SelectDeviceIndex_RespectsExplicitRequestedDeviceIndex()
        {
            var devices = new[]
            {
                MakeDevice(0, "Discrete-NoPush", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: false),
                MakeDevice(1, "Discrete-WithPush", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: true),
            };

            Assert.Equal(0, VulkanContext.SelectDeviceIndex(devices, requested: 0));
            Assert.Equal(1, VulkanContext.SelectDeviceIndex(devices, requested: 1));
            Assert.Throws<VulkanException>(() => VulkanContext.SelectDeviceIndex(devices, requested: 2));
        }

        [Fact]
        public void SelectDeviceIndex_RejectsSoftwareOnlyDevices_WhenAutoSelectingWithoutOptIn()
        {
            var devices = new[]
            {
                MakeDevice(0, "llvmpipe (LLVM 15.0.7, 256 bits)", VkPhysicalDeviceType.Cpu, hasCompute: true, hasPushDescriptors: true, vramGb: 16),
                MakeDevice(1, "SwiftShader Device (Subzero)", VkPhysicalDeviceType.Cpu, hasCompute: true, hasPushDescriptors: true, vramGb: 8),
            };

            var ex = Assert.Throws<VulkanException>(() => VulkanContext.SelectDeviceIndex(devices, requested: -1, allowSoftwareDevice: false));
            Assert.Contains("llvmpipe", ex.Message);
            Assert.Contains("SwiftShader", ex.Message);
        }

        [Fact]
        public void SelectDeviceIndex_SelectsHardwareGpuOverSoftwareDriverWithPushDescriptors()
        {
            var devices = new[]
            {
                MakeDevice(0, "Hardware-Integrated-NoPush", VkPhysicalDeviceType.IntegratedGpu, hasCompute: true, hasPushDescriptors: false, vramGb: 4),
                MakeDevice(1, "llvmpipe", VkPhysicalDeviceType.Cpu, hasCompute: true, hasPushDescriptors: true, vramGb: 32, hasCoopMat: true, hasBf16CoopMat: true),
            };

            int chosen = VulkanContext.SelectDeviceIndex(devices, requested: -1);
            Assert.Equal(0, chosen);
        }

        [Fact]
        public void SelectDeviceIndex_AllowsSoftwareDevice_WhenOptedInOrExplicitlyIndexed()
        {
            var devices = new[]
            {
                MakeDevice(0, "llvmpipe", VkPhysicalDeviceType.Cpu, hasCompute: true, hasPushDescriptors: true, vramGb: 8),
            };

            Assert.Equal(0, VulkanContext.SelectDeviceIndex(devices, requested: -1, allowSoftwareDevice: true));
            Assert.Equal(0, VulkanContext.SelectDeviceIndex(devices, requested: 0, allowSoftwareDevice: false));
        }

        [Fact]
        public void BuildVulkan11And12Features_MapsUniformBufferBitsOnlyFromOwnQueriedFlags()
        {
            var storageOnly = new VulkanDeviceInfo
            {
                HasStorageBuffer16Bit = true,
                HasUniformAndStorageBuffer16Bit = false,
                HasStorageBuffer8Bit = true,
                HasUniformAndStorageBuffer8Bit = false,
                HasShaderFloat16 = true,
                HasShaderInt8 = true,
                HasVulkanMemoryModel = true,
            };

            var (f11, f12) = VulkanContext.BuildVulkan11And12Features(storageOnly, api12: true);
            Assert.True(f11.storageBuffer16BitAccess);
            Assert.False(f11.uniformAndStorageBuffer16BitAccess);
            Assert.True(f12.storageBuffer8BitAccess);
            Assert.False(f12.uniformAndStorageBuffer8BitAccess);
            Assert.True(f12.shaderFloat16);
            Assert.True(f12.shaderInt8);
            Assert.True(f12.vulkanMemoryModel);

            var fullSupport = new VulkanDeviceInfo
            {
                HasStorageBuffer16Bit = true,
                HasUniformAndStorageBuffer16Bit = true,
                HasStorageBuffer8Bit = true,
                HasUniformAndStorageBuffer8Bit = true,
            };

            var (f11Full, f12Full) = VulkanContext.BuildVulkan11And12Features(fullSupport, api12: true);
            Assert.True(f11Full.storageBuffer16BitAccess);
            Assert.True(f11Full.uniformAndStorageBuffer16BitAccess);
            Assert.True(f12Full.storageBuffer8BitAccess);
            Assert.True(f12Full.uniformAndStorageBuffer8BitAccess);

            var (f11NoApi12, f12NoApi12) = VulkanContext.BuildVulkan11And12Features(fullSupport, api12: false);
            Assert.False(f11NoApi12.storageBuffer16BitAccess);
            Assert.False(f11NoApi12.uniformAndStorageBuffer16BitAccess);
            Assert.False(f12NoApi12.storageBuffer8BitAccess);
            Assert.False(f12NoApi12.uniformAndStorageBuffer8BitAccess);
        }

        [Fact]
        public void TTSConfig_Clone_CopiesVulkanAllowSoftwareDevice()
        {
            var defaultCfg = new TTSConfig();
            Assert.False(defaultCfg.VulkanAllowSoftwareDevice);

            var enabledCfg = new TTSConfig { VulkanAllowSoftwareDevice = true };
            var cloned = enabledCfg.Clone();
            Assert.True(cloned.VulkanAllowSoftwareDevice);
        }

        [Fact]
        public void InferenceEngineV2_LoadModels_FallsBackToCpu_WhenAutoSelectRejectsSoftwareOnlyDevice()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_sw_fb_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            string? prevEnv = Environment.GetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE");
            try
            {
                Environment.SetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE", null);
                File.WriteAllText(Path.Combine(tempDir, "config.json"),
                    """{"model":{"version":"v2ProPlus"},"data":{"sampling_rate":32000}}""");

                bool? capturedAllowSoftware = null;
                var softwareOnly = new[]
                {
                    MakeDevice(0, "llvmpipe", VkPhysicalDeviceType.Cpu, hasCompute: true, hasPushDescriptors: true),
                };

                using var engine = new InferenceEngineV2
                {
                    VulkanRuntimeFactoryWithOptions = (deviceIndex, _, allowSoftware) =>
                    {
                        capturedAllowSoftware = allowSoftware;
                        VulkanContext.SelectDeviceIndex(softwareOnly, deviceIndex, allowSoftware);
                        throw new InvalidOperationException("Unreachable");
                    }
                };

                var cfg = new TTSConfig
                {
                    UseEngineV2 = true,
                    V2Accelerator = "auto",
                    VulkanDeviceIndex = -1,
                    VulkanAllowSoftwareDevice = false,
                    VulkanFallbackToCpu = true,
                };

                Assert.Throws<FileNotFoundException>(() => engine.LoadModels(tempDir, cfg));
                Assert.Equal(false, capturedAllowSoftware);
                Assert.False(engine.HasActiveVulkanBackend);
                Assert.Equal("CPU", engine.ActiveDevice);
            }
            finally
            {
                Environment.SetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE", prevEnv);
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [Fact]
        public void InferenceEngineV2_LoadModels_ThreadsAllowSoftwareOptIn_FromConfigAndEnvVar()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_sw_optin_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            string? prevEnv = Environment.GetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE");
            try
            {
                File.WriteAllText(Path.Combine(tempDir, "config.json"),
                    """{"model":{"version":"v2ProPlus"},"data":{"sampling_rate":32000}}""");

                // 1) Opt-in via TTSConfig.VulkanAllowSoftwareDevice
                Environment.SetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE", null);
                bool? capturedFromConfig = null;
                using (var engine = new InferenceEngineV2
                {
                    VulkanRuntimeFactoryWithOptions = (_, _, allowSoftware) =>
                    {
                        capturedFromConfig = allowSoftware;
                        throw new VulkanException("stop after capturing flag");
                    }
                })
                {
                    var cfg = new TTSConfig
                    {
                        UseEngineV2 = true,
                        V2Accelerator = "vulkan",
                        VulkanAllowSoftwareDevice = true,
                        VulkanFallbackToCpu = false,
                    };
                    Assert.Throws<VulkanException>(() => engine.LoadModels(tempDir, cfg));
                    Assert.Equal(true, capturedFromConfig);
                }

                // 2) Opt-in via ASTRATTS_VK_ALLOW_SOFTWARE=1
                Environment.SetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE", "1");
                bool? capturedFromEnv = null;
                using (var engine = new InferenceEngineV2
                {
                    VulkanRuntimeFactoryWithOptions = (_, _, allowSoftware) =>
                    {
                        capturedFromEnv = allowSoftware;
                        throw new VulkanException("stop after capturing flag");
                    }
                })
                {
                    var cfg = new TTSConfig
                    {
                        UseEngineV2 = true,
                        V2Accelerator = "vulkan",
                        VulkanAllowSoftwareDevice = false,
                        VulkanFallbackToCpu = false,
                    };
                    Assert.Throws<VulkanException>(() => engine.LoadModels(tempDir, cfg));
                    Assert.Equal(true, capturedFromEnv);
                }
            }
            finally
            {
                Environment.SetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE", prevEnv);
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [Fact]
        public async Task VulkanOperatorLibrary_GetPipeline_IsThreadSafeAndHoldsContextSyncRoot()
        {
            var device = MakeDevice(0, "TestGpu", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: true);
            using var ctx = VulkanContext.CreateForTest(device);
            var creationCounts = new ConcurrentDictionary<(string, uint, int), int>();
            bool allFactoriesHeldSyncRoot = true;

            using var ops = new VulkanOperatorLibrary(ctx, (shader, pushSize, bindings) =>
            {
                if (!Monitor.IsEntered(ctx.SyncRoot))
                    Volatile.Write(ref allFactoriesHeldSyncRoot, false);
                creationCounts.AddOrUpdate((shader, pushSize, bindings), 1, (_, c) => c + 1);
                Thread.SpinWait(50);
                return VulkanComputePipeline.CreateForTest(ctx, pushSize, bindings);
            });

            var keys = Enumerable.Range(0, 16)
                .Select(i => ($"shader_{i}", (uint)(4 * (i % 4 + 1)), (i % 3) + 1))
                .ToArray();

            var returned = new ConcurrentDictionary<(string, uint, int), ConcurrentBag<VulkanComputePipeline>>();
            var startGate = new ManualResetEventSlim(false);

            var tasks = Enumerable.Range(0, 8).Select(worker => Task.Run(() =>
            {
                startGate.Wait();
                for (int round = 0; round < 50; round++)
                {
                    var key = keys[(worker + round) % keys.Length];
                    var pipe = ops.GetPipeline(key.Item1, key.Item2, key.Item3);
                    returned.GetOrAdd(key, _ => new ConcurrentBag<VulkanComputePipeline>()).Add(pipe);
                }
            })).ToArray();

            startGate.Set();
            await Task.WhenAll(tasks);

            Assert.True(Volatile.Read(ref allFactoriesHeldSyncRoot));
            Assert.Equal(keys.Length, creationCounts.Count);
            foreach (var key in keys)
            {
                Assert.Equal(1, creationCounts[key]);
                var distinctInstances = returned[key].Distinct().ToList();
                Assert.Single(distinctInstances);
            }
        }

        [Fact]
        public async Task VulkanOperatorLibrary_Dispose_SynchronizesOnContextSyncRootAndRejectsSubsequentGetPipeline()
        {
            var device = MakeDevice(0, "TestGpu", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: true);
            using var ctx = VulkanContext.CreateForTest(device);
            var ops = new VulkanOperatorLibrary(ctx, (_, pushSize, bindings) =>
                VulkanComputePipeline.CreateForTest(ctx, pushSize, bindings));

            _ = ops.GetPipeline("fill_f32", 8, 1);

            var disposeStarted = new ManualResetEventSlim(false);
            Task disposeTask;
            lock (ctx.SyncRoot)
            {
                disposeTask = Task.Run(() =>
                {
                    disposeStarted.Set();
                    ops.Dispose();
                });
                Assert.True(disposeStarted.Wait(TimeSpan.FromSeconds(5)));
                // Dispose must wait while Context.SyncRoot is held.
                Thread.Sleep(50);
                Assert.False(disposeTask.IsCompleted);
            }

            await disposeTask;
            Assert.Throws<ObjectDisposedException>(() => ops.GetPipeline("fill_f32", 8, 1));
        }

        [Fact]
        public void EnsurePushDescriptorsSupported_ThrowsVulkanExceptionNamingExtension_WhenMissing()
        {
            var device = MakeDevice(0, "OldGpu", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: false);
            var ex = Assert.Throws<VulkanException>(() => VulkanContext.EnsurePushDescriptorsSupported(device));
            Assert.Contains(VulkanContext.PushDescriptorExtension, ex.Message);
            Assert.Contains("OldGpu", ex.Message);
        }

        [Fact]
        public void EnsurePushDescriptorsSupported_Succeeds_WhenPresent()
        {
            var device = MakeDevice(0, "ModernGpu", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: true);
            VulkanContext.EnsurePushDescriptorsSupported(device);
        }

        [Fact]
        public void VulkanGraphRecorder_ClearsRecordingState_WhenDispatchThrowsNotSupported()
        {
            int beginCount = 0;
            var recorder = new VulkanGraphRecorder(
                supportsPushDescriptors: () => false,
                onBegin: () => beginCount++,
                onDispatch: (_, _, _, _, _, _, _, _, _) => { },
                onEndAndWait: () => { });

            recorder.Begin();
            Assert.True(recorder.IsRecording);
            recorder.Dispatch("shader_a", 4, 1, Array.Empty<VulkanBufferSlice>(), new byte[4], 1);
            Assert.Equal(1, recorder.DispatchCount);

            Assert.Throws<NotSupportedException>(() =>
                recorder.Dispatch("shader_b", 4, 1, Array.Empty<VulkanBufferSlice>(), new byte[4], 1));
            Assert.False(recorder.IsRecording);

            // Subsequent Begin must succeed instead of throwing InvalidOperationException("Graph already recording").
            recorder.Begin();
            Assert.True(recorder.IsRecording);
            Assert.Equal(0, recorder.DispatchCount);
            Assert.Equal(2, beginCount);
            recorder.EndAndWait();
            Assert.False(recorder.IsRecording);
        }

        [Fact]
        public void VulkanGraphRecorder_ClearsRecordingState_WhenDispatchThrowsDuringRecording()
        {
            bool failNext = true;
            var recorder = new VulkanGraphRecorder(
                supportsPushDescriptors: () => true,
                onBegin: () => { },
                onDispatch: (_, _, _, _, _, _, _, _, _) =>
                {
                    if (failNext)
                    {
                        failNext = false;
                        throw new VulkanException("simulated driver dispatch failure");
                    }
                },
                onEndAndWait: () => { });

            recorder.Begin();
            Assert.Throws<VulkanException>(() =>
                recorder.Dispatch("shader_a", 4, 1, Array.Empty<VulkanBufferSlice>(), new byte[4], 1));
            Assert.False(recorder.IsRecording);

            recorder.Begin();
            recorder.Dispatch("shader_a", 4, 1, Array.Empty<VulkanBufferSlice>(), new byte[4], 1);
            recorder.EndAndWait();
            Assert.False(recorder.IsRecording);
            Assert.Equal(1, recorder.DispatchCount);
        }

        [Fact]
        public void VulkanGraphRecorder_ClearsRecordingState_WhenEndAndWaitThrows()
        {
            bool failSubmit = true;
            var recorder = new VulkanGraphRecorder(
                supportsPushDescriptors: () => true,
                onBegin: () => { },
                onDispatch: (_, _, _, _, _, _, _, _, _) => { },
                onEndAndWait: () =>
                {
                    if (failSubmit)
                    {
                        failSubmit = false;
                        throw new VulkanException("vkQueueSubmit failed: ErrorDeviceLost");
                    }
                });

            recorder.Begin();
            recorder.Dispatch("shader_a", 4, 1, Array.Empty<VulkanBufferSlice>(), new byte[4], 1);
            Assert.Throws<VulkanException>(() => recorder.EndAndWait());
            Assert.False(recorder.IsRecording);

            recorder.Begin();
            recorder.EndAndWait();
            Assert.False(recorder.IsRecording);
        }

        [Fact]
        public void VulkanGraphRecorder_Dispatch_ZeroHeapAllocations_AcrossAllOperatorHelpers()
        {
            int dispatches = 0;
            int totalBindings = 0;
            int totalPushBytes = 0;

            var recorder = new VulkanGraphRecorder(
                supportsPushDescriptors: () => true,
                onBegin: () => { },
                onEndAndWait: () => { },
                onDispatchSpan: (_, _, bindingCount, slices, pushConstants, _, _, _, _) =>
                {
                    dispatches++;
                    totalBindings += slices.Length;
                    totalPushBytes += pushConstants.Length;
                    if (slices.Length != bindingCount)
                        throw new InvalidOperationException("Slice count mismatch");
                });

            VulkanBufferSlice s0 = default, s1 = default, s2 = default, s3 = default;
            VulkanBufferSlice s4 = default, s5 = default, s6 = default, s7 = default;

            void RecordAllOps()
            {
                recorder.Begin();
                recorder.Dispatch("raw_shader", 8, 2, [s0, s1], VulkanCfmOps.AsPushBytes(stackalloc uint[] { 1u, 2u }), 1);
                VulkanCfmOps.GemmF32(recorder, s0, s1, s2, 64, 64, 64);
                VulkanCfmOps.CfmLayerNormModulateBatch(recorder, s0, s1, s2, s3, 32, 2, 6, 0, 1, 1e-5f);
                VulkanCfmOps.CfmBiasRopeBatch(recorder, s0, s1, s2, s3, s4, s5, s6, s7, 32, 2);
                VulkanCfmOps.CfmAttentionBatch(recorder, s0, s1, s2, s3, s4, 32, 2, useSubgroup32: true);
                VulkanGptOps.Embed(recorder, s0, s1, s2, s3, s4, s5, s6, 16, 8, 1.0f, 1.0f, 1);
                VulkanGptOps.Attention(recorder, s0, s1, 16, 24, 16, 32, 1536, 512, 0.1767767f);
                VulkanVocoderOps.ConvGemm(recorder, s0, s1, s2, s3, s4, 64, 32, 64, 3, 1, 1, 32, true, 0.1f);
                VulkanVocoderOps.ConvT(recorder, s0, s1, s2, s3, 16, 64, 32, 16, 4, 2, 2, 0.1f);
                VulkanEncpOps.Fill(recorder, s0, 256, 0.5f);
                VulkanEncpOps.MishBias(recorder, s0, s1, s2, 16, 64);
                VulkanSovitsOps.SampleZ(recorder, s0, s1, 32, 192, 0.667f, true, 4, 0x0123456789ABCDEFUL);
                recorder.EndAndWait();
            }

            // Warm up JIT and static initializers.
            RecordAllOps();

            dispatches = 0;
            totalBindings = 0;
            totalPushBytes = 0;

            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 10; i++)
                RecordAllOps();
            long after = GC.GetAllocatedBytesForCurrentThread();

            Assert.Equal(0L, after - before);
            Assert.Equal(120, dispatches);
            Assert.Equal((2 + 3 + 4 + 8 + 5 + 7 + 2 + 5 + 4 + 1 + 3 + 2) * 10, totalBindings);
            Assert.Equal((8 + 12 + 24 + 8 + 0 + 20 + 28 + 48 + 28 + 8 + 8 + 28) * 10, totalPushBytes);
        }

        [Fact]
        public void VulkanCfmOps_AsPushBytes_AndOperatorDispatches_ProduceByteExactLittleEndianPushConstants()
        {
            const ulong seed = 0x0123456789ABCDEFUL;
            uint[] words =
            {
                0u,
                1u,
                0xDEADBEEFu,
                VulkanCfmOps.F32Bits(0f),
                VulkanCfmOps.F32Bits(-1.5f),
                VulkanCfmOps.F32Bits(1e-5f),
                unchecked((uint)seed),
                unchecked((uint)(seed >> 32)),
            };

            byte[] expected = VulkanCfmOps.Push(words);
            Span<uint> stackWords = stackalloc uint[words.Length];
            words.CopyTo(stackWords);
            byte[] actual = VulkanCfmOps.AsPushBytes(stackWords).ToArray();
            Assert.Equal(expected, actual);

            // Verify end-to-end operator helpers emit exact push-constant bytes through VulkanGraphRecorder.
            var recorded = new List<(string Shader, int Bindings, byte[] PushConstants, uint Gx, uint Gy, uint Gz)>();
            var recorder = new VulkanGraphRecorder(
                supportsPushDescriptors: () => true,
                onBegin: () => { },
                onDispatch: (shader, _, bindingCount, _, pc, gx, gy, gz, _) =>
                    recorded.Add((shader, bindingCount, pc, gx, gy, gz)),
                onEndAndWait: () => { });

            VulkanBufferSlice s = default;
            recorder.Begin();
            VulkanCfmOps.CfmLayerNormModulate(recorder, s, s, s, s, rows: 128, eps: 1e-5f);
            VulkanGptOps.Attention(recorder, s, s, t: 10, l: 24, heads: 16, headDim: 32, stride: 1536, hidden: 512, scale: 0.1767767f);
            VulkanVocoderOps.ConvGemm(recorder, s, s, s, s, s, frames: 64, inC: 32, outC: 64, kernel: 3, dilation: 1, pad: 1, tapStrideFloats: 32, addResidual: true, slope: 0.1f);
            VulkanEncpOps.Fill(recorder, s, count: 512, value: -0.25f);
            VulkanSovitsOps.SampleZ(recorder, s, s, frames: 32, channels: 192, noiseScale: 0.667f, perFrameNoise: true, frameOffset: 7, seed: seed);
            recorder.EndAndWait();

            Assert.Equal(5, recorded.Count);

            Assert.Equal("cfm_layernorm_modulate_f32", recorded[0].Shader);
            Assert.Equal(4, recorded[0].Bindings);
            Assert.Equal(VulkanCfmOps.Push(128u, VulkanCfmOps.F32Bits(1e-5f)), recorded[0].PushConstants);
            Assert.Equal((128u, 1u, 1u), (recorded[0].Gx, recorded[0].Gy, recorded[0].Gz));

            Assert.Equal("gpt_attention_f32", recorded[1].Shader);
            Assert.Equal(2, recorded[1].Bindings);
            Assert.Equal(VulkanCfmOps.Push(10u, 24u, 16u, 32u, 1536u, 512u, VulkanCfmOps.F32Bits(0.1767767f)), recorded[1].PushConstants);
            Assert.Equal((3u, 16u, 1u), (recorded[1].Gx, recorded[1].Gy, recorded[1].Gz));

            Assert.Equal("conv1d_gemm_f32", recorded[2].Shader);
            Assert.Equal(5, recorded[2].Bindings);
            Assert.Equal(VulkanCfmOps.Push(64u, 64u, 96u, 32u, 3u, 1u, 1u, 32u, 1u, VulkanCfmOps.F32Bits(0.1f), 0u, VulkanCfmOps.F32Bits(0f)), recorded[2].PushConstants);
            Assert.Equal((1u, 1u, 1u), (recorded[2].Gx, recorded[2].Gy, recorded[2].Gz));

            Assert.Equal("fill_f32", recorded[3].Shader);
            Assert.Equal(1, recorded[3].Bindings);
            Assert.Equal(VulkanCfmOps.Push(512u, VulkanCfmOps.F32Bits(-0.25f)), recorded[3].PushConstants);
            Assert.Equal((2u, 1u, 1u), (recorded[3].Gx, recorded[3].Gy, recorded[3].Gz));

            Assert.Equal("sovits_sample_z_f32", recorded[4].Shader);
            Assert.Equal(2, recorded[4].Bindings);
            Assert.Equal(VulkanCfmOps.Push(32u, 192u, VulkanCfmOps.F32Bits(0.667f), 1u, 7u, unchecked((uint)seed), unchecked((uint)(seed >> 32))), recorded[4].PushConstants);
            Assert.Equal((24u, 1u, 1u), (recorded[4].Gx, recorded[4].Gy, recorded[4].Gz));
        }

        [Fact]
        public void InferenceEngineV2_LoadModels_FailsImmediatelyWithPushDescriptorMessage_WhenFallbackDisabled()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_gate_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            try
            {
                File.WriteAllText(Path.Combine(tempDir, "config.json"),
                    """{"model":{"version":"v2ProPlus"},"data":{"sampling_rate":32000}}""");

                using var engine = new InferenceEngineV2
                {
                    VulkanRuntimeFactory = (_, _) =>
                    {
                        var incompatible = MakeDevice(0, "NoPushGpu", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: false);
                        VulkanContext.EnsurePushDescriptorsSupported(incompatible);
                        throw new InvalidOperationException("Unreachable");
                    }
                };

                var cfg = new TTSConfig
                {
                    UseEngineV2 = true,
                    V2Accelerator = "vulkan",
                    VulkanFallbackToCpu = false,
                };

                var ex = Assert.Throws<VulkanException>(() => engine.LoadModels(tempDir, cfg));
                Assert.Contains(VulkanContext.PushDescriptorExtension, ex.Message);
                Assert.False(engine.HasActiveVulkanBackend);
                Assert.Equal("CPU", engine.ActiveDevice);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [Fact]
        public void InferenceEngineV2_LoadModels_FallsBackPastMissingPushDescriptor_WhenFallbackEnabled()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts_vk_fb_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            try
            {
                File.WriteAllText(Path.Combine(tempDir, "config.json"),
                    """{"model":{"version":"v2ProPlus"},"data":{"sampling_rate":32000}}""");

                bool factoryCalled = false;
                using var engine = new InferenceEngineV2
                {
                    VulkanRuntimeFactory = (_, _) =>
                    {
                        factoryCalled = true;
                        var incompatible = MakeDevice(0, "NoPushGpu", VkPhysicalDeviceType.DiscreteGpu, hasCompute: true, hasPushDescriptors: false);
                        VulkanContext.EnsurePushDescriptorsSupported(incompatible);
                        throw new InvalidOperationException("Unreachable");
                    }
                };

                var cfg = new TTSConfig
                {
                    UseEngineV2 = true,
                    V2Accelerator = "vulkan",
                    VulkanFallbackToCpu = true,
                };

                // VulkanRuntimeFactory throws VulkanException, which is caught by VulkanFallbackToCpu=true;
                // execution proceeds to CPU safetensors weight loading (which throws FileNotFoundException on empty tempDir).
                Assert.Throws<FileNotFoundException>(() => engine.LoadModels(tempDir, cfg));
                Assert.True(factoryCalled);
                Assert.False(engine.HasActiveVulkanBackend);
                Assert.Equal("CPU", engine.ActiveDevice);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [Fact]
        public void WarmUpNativeV2_DisposesFailedVulkanBackendsAndLoadsCpuReplacement_WhenFallbackEnabled()
        {
            var vkGpt = new FakeGptEncoder("Vulkan F32", throwOnEncode: true);
            var vkSovits = new FakeSovits("Vulkan F32", throwOnSynthesize: true);
            var cpuGpt = new FakeGptEncoder("CPU AVX2", throwOnEncode: false);
            var cpuSovits = new FakeSovits("CPU AVX2", throwOnSynthesize: false);

            using var engine = new InferenceEngineV2();
            engine.SetBackendsForTest(isV5: false, gptEncoder: vkGpt, sovits: vkSovits);
            Assert.True(engine.HasActiveVulkanBackend);
            Assert.Equal("Vulkan/CPU", engine.ActiveDevice);

            var loaders = new InferenceEngineV2.WarmupFallbackLoaders
            {
                LoadCpuGptEncoder = () => cpuGpt,
                LoadCpuSovits = () => cpuSovits,
            };

            engine.WarmUpNativeV2(sharedBert: true, vulkanFallbackToCpu: true, fallbackLoaders: loaders);

            Assert.True(vkGpt.Disposed);
            Assert.True(vkSovits.Disposed);
            Assert.True(cpuGpt.EncodeCalled);
            Assert.True(cpuSovits.SynthesizeCalled);
            Assert.False(engine.HasActiveVulkanBackend);
            Assert.Equal("CPU", engine.ActiveDevice);
        }

        [Fact]
        public void WarmUpNativeV2_ThrowsActionableError_WhenFallbackDisabled()
        {
            var vkSovits = new FakeSovits("Vulkan F32", throwOnSynthesize: true);
            using var engine = new InferenceEngineV2();
            engine.SetBackendsForTest(isV5: false, sovits: vkSovits);

            var ex = Assert.Throws<InvalidOperationException>(() =>
                engine.WarmUpNativeV2(sharedBert: true, vulkanFallbackToCpu: false));

            Assert.Contains("sovits", ex.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("VulkanFallbackToCpu", ex.Message);
            Assert.IsType<NotSupportedException>(ex.InnerException);
        }

        [Fact]
        public void WarmUpNativeV5_ReplacesOnlyFailedVulkanModule_AndKeepsActiveVulkanStatus()
        {
            var vkCond = new FakeCfmCondition("Vulkan F32", throwOnCompute: false);
            var vkStep = new FakeCfmStep("Vulkan FP16-mixed", throwOnStep: true);
            var vkEncp = new FakeEncp("Vulkan F32", throwOnCompute: false);
            var vkVocoder = new FakeVocoder("Vulkan F32", throwOnSynthesize: true);
            var cpuStep = new FakeCfmStep("CPU AVX2", throwOnStep: false);
            var cpuVocoder = new FakeVocoder("CPU AVX2", throwOnSynthesize: false);

            using var engine = new InferenceEngineV2();
            engine.SetBackendsForTest(isV5: true, cfmCond: vkCond, cfmStep: vkStep, encp: vkEncp, vocoder: vkVocoder);

            var loaders = new InferenceEngineV2.WarmupFallbackLoaders
            {
                LoadCpuCfmStep = () => cpuStep,
                LoadCpuVocoder = () => cpuVocoder,
            };

            engine.WarmUpNativeV5(sharedBert: true, vulkanFallbackToCpu: true, fallbackLoaders: loaders);

            Assert.False(vkCond.Disposed);
            Assert.False(vkEncp.Disposed);
            Assert.True(vkStep.Disposed);
            Assert.True(vkVocoder.Disposed);
            Assert.True(cpuStep.StepCalled);
            Assert.True(cpuVocoder.SynthesizeCalled);
            // cfm_cond and encp are still active on Vulkan.
            Assert.True(engine.HasActiveVulkanBackend);
            Assert.Equal("Vulkan/CPU", engine.ActiveDevice);
        }

        [Fact]
        public void WarmUpNativeV5_AllVulkanModulesFail_FallsBackFullyToCpu()
        {
            var vkGpt = new FakeGptEncoder("Vulkan F32", throwOnEncode: true);
            var vkCond = new FakeCfmCondition("Vulkan F32", throwOnCompute: true);
            var vkStep = new FakeCfmStep("Vulkan F32", throwOnStep: true);
            var vkEncp = new FakeEncp("Vulkan F32", throwOnCompute: true);
            var vkVocoder = new FakeVocoder("Vulkan F32", throwOnSynthesize: true);

            using var engine = new InferenceEngineV2();
            engine.SetBackendsForTest(isV5: true, gptEncoder: vkGpt, cfmCond: vkCond, cfmStep: vkStep, encp: vkEncp, vocoder: vkVocoder);

            var loaders = new InferenceEngineV2.WarmupFallbackLoaders
            {
                LoadCpuGptEncoder = () => new FakeGptEncoder("CPU", throwOnEncode: false),
                LoadCpuCfmCond = () => new FakeCfmCondition("CPU", throwOnCompute: false),
                LoadCpuCfmStep = () => new FakeCfmStep("CPU", throwOnStep: false),
                LoadCpuEncp = () => new FakeEncp("CPU", throwOnCompute: false),
                LoadCpuVocoder = () => new FakeVocoder("CPU", throwOnSynthesize: false),
            };

            engine.WarmUpNativeV5(sharedBert: true, vulkanFallbackToCpu: true, fallbackLoaders: loaders);

            Assert.True(vkGpt.Disposed);
            Assert.True(vkCond.Disposed);
            Assert.True(vkStep.Disposed);
            Assert.True(vkEncp.Disposed);
            Assert.True(vkVocoder.Disposed);
            Assert.False(engine.HasActiveVulkanBackend);
            Assert.Equal("CPU", engine.ActiveDevice);
        }

        [Fact]
        public void WarmUpNativeV5_ThrowsActionableError_WhenFallbackDisabled()
        {
            var vkVocoder = new FakeVocoder("Vulkan F32", throwOnSynthesize: true);
            using var engine = new InferenceEngineV2();
            engine.SetBackendsForTest(isV5: true, vocoder: vkVocoder);

            var ex = Assert.Throws<InvalidOperationException>(() =>
                engine.WarmUpNativeV5(sharedBert: true, vulkanFallbackToCpu: false));

            Assert.Contains("vocoder", ex.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("VulkanFallbackToCpu", ex.Message);
        }

        private sealed class FakeGptEncoder : IGptEncoder, IDisposable
        {
            private readonly bool _throwOnEncode;
            public string ComputeBackend { get; }
            public bool Disposed { get; private set; }
            public bool EncodeCalled { get; private set; }

            public FakeGptEncoder(string backend, bool throwOnEncode)
            {
                ComputeBackend = backend;
                _throwOnEncode = throwOnEncode;
            }

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
            {
                EncodeCalled = true;
                if (_throwOnEncode)
                    throw new NotSupportedException("Multi-dispatch graph requires VK_KHR_push_descriptor");
                return new GptEncoderOutput
                {
                    TopkValues = new float[50],
                    TopkIndices = new long[50],
                    KCache = Array.Empty<float>(),
                    VCache = Array.Empty<float>(),
                    XLen = new long[] { phonemeIds.Length },
                    YLen = new long[] { prompts.Length },
                };
            }

            public void Dispose() => Disposed = true;
        }

        private sealed class FakeSovits : ISovits, IDisposable
        {
            private readonly bool _throwOnSynthesize;
            public string ComputeBackend { get; }
            public bool Disposed { get; private set; }
            public bool SynthesizeCalled { get; private set; }

            public FakeSovits(string backend, bool throwOnSynthesize)
            {
                ComputeBackend = backend;
                _throwOnSynthesize = throwOnSynthesize;
            }

            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
            {
                SynthesizeCalled = true;
                if (_throwOnSynthesize)
                    throw new NotSupportedException("Multi-dispatch graph requires VK_KHR_push_descriptor");
                return Array.Empty<float>();
            }

            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => throw new NotImplementedException();

            public void Dispose() => Disposed = true;
        }

        private sealed class FakeCfmCondition : IV5CfmCondition, IDisposable
        {
            private readonly bool _throwOnCompute;
            public string ComputeBackend { get; }
            public bool Disposed { get; private set; }

            public FakeCfmCondition(string backend, bool throwOnCompute)
            {
                ComputeBackend = backend;
                _throwOnCompute = throwOnCompute;
            }

            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
            {
                if (_throwOnCompute)
                    throw new VulkanException("simulated cfm_cond failure");
                return (Array.Empty<float>(), Array.Empty<float>());
            }

            public void Dispose() => Disposed = true;
        }

        private sealed class FakeCfmStep : IV5CfmStep, IDisposable
        {
            private readonly bool _throwOnStep;
            public string ComputeBackend { get; }
            public bool Disposed { get; private set; }
            public bool StepCalled { get; private set; }

            public FakeCfmStep(string backend, bool throwOnStep)
            {
                ComputeBackend = backend;
                _throwOnStep = throwOnStep;
            }

            public float[] Step(float[] x, int frames, float t, float[] staticCond)
            {
                StepCalled = true;
                if (_throwOnStep)
                    throw new VulkanException("simulated cfm_step failure");
                return Array.Empty<float>();
            }

            public void Dispose() => Disposed = true;
        }

        private sealed class FakeEncp : IV5Encp, IDisposable
        {
            private readonly bool _throwOnCompute;
            public string ComputeBackend { get; }
            public bool Disposed { get; private set; }

            public FakeEncp(string backend, bool throwOnCompute)
            {
                ComputeBackend = backend;
                _throwOnCompute = throwOnCompute;
            }

            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen)
            {
                if (_throwOnCompute)
                    throw new VulkanException("simulated encp failure");
                return (Array.Empty<float>(), 0, Array.Empty<float>(), 0, Array.Empty<float>());
            }

            public void Dispose() => Disposed = true;
        }

        private sealed class FakeVocoder : IV5Vocoder, IDisposable
        {
            private readonly bool _throwOnSynthesize;
            public string ComputeBackend { get; }
            public bool Disposed { get; private set; }
            public bool SynthesizeCalled { get; private set; }

            public FakeVocoder(string backend, bool throwOnSynthesize)
            {
                ComputeBackend = backend;
                _throwOnSynthesize = throwOnSynthesize;
            }

            public float[] Synthesize(float[] deNormalizedMel, int frames)
            {
                SynthesizeCalled = true;
                if (_throwOnSynthesize)
                    throw new VulkanException("simulated vocoder failure");
                return Array.Empty<float>();
            }

            public void Dispose() => Disposed = true;
        }
    }
}

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Vortice.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    public class VulkanFallbackTests : IDisposable
    {
        private readonly string _tempRoot;
        private readonly string _v2Dir;
        private readonly string _v5Dir;

        public VulkanFallbackTests()
        {
            _tempRoot = Path.Combine(Path.GetTempPath(), "astratts-vk-fallback-" + Guid.NewGuid().ToString("N"));
            _v2Dir = Path.Combine(_tempRoot, "v2");
            _v5Dir = Path.Combine(_tempRoot, "v5");
            Directory.CreateDirectory(_v2Dir);
            Directory.CreateDirectory(_v5Dir);

            File.WriteAllText(Path.Combine(_v2Dir, "config.json"),
                """{"model":{"version":"v2ProPlus"},"data":{"sampling_rate":32000}}""");
            foreach (var f in new[] { "gpt_step.safetensors", "gpt_encoder.safetensors", "bert.safetensors", "ssl.safetensors", "vq_encoder.safetensors", "sovits.safetensors" })
                File.WriteAllBytes(Path.Combine(_v2Dir, f), Array.Empty<byte>());

            File.WriteAllText(Path.Combine(_v5Dir, "config.json"),
                """{"model":{"version":"v5turbo"},"data":{"sampling_rate":48000}}""");
            foreach (var f in new[] { "gpt_step.safetensors", "gpt_encoder.safetensors", "bert.safetensors", "ssl.safetensors", "vq_encoder.safetensors", "cfm_step.safetensors", "vocoder.safetensors", "v5_frontend.safetensors", "v5_encp.safetensors", "cfm_cond.safetensors" })
                File.WriteAllBytes(Path.Combine(_v5Dir, f), Array.Empty<byte>());
        }

        public void Dispose()
        {
            try { Directory.Delete(_tempRoot, recursive: true); } catch { }
        }

        private static VulkanRuntime CreateFakeRuntime(bool fp16Capable = false)
        {
            var info = new VulkanDeviceInfo
            {
                DeviceIndex = 0,
                Name = fp16Capable ? "Fake GPU (FP16)" : "Fake GPU (F32)",
                HasCooperativeMatrix = fp16Capable,
                HasShaderFloat16 = fp16Capable,
                HasStorageBuffer16Bit = fp16Capable,
                SubgroupSize = fp16Capable ? 32u : 64u,
            };
            if (fp16Capable)
            {
                info.CooperativeMatrix.Add(new VulkanCoopMatInfo
                {
                    M = 8,
                    N = 8,
                    K = 16,
                    AType = VkComponentTypeKHR.Float16,
                    BType = VkComponentTypeKHR.Float16,
                    ResultType = VkComponentTypeKHR.Float32,
                    Scope = VkScopeKHR.Subgroup,
                });
            }
            return VulkanRuntime.CreateForTest(info);
        }

        private static TTSConfig MakeVulkanConfig(bool fallbackToCpu, string precision = "f32", List<string>? modules = null)
        {
            return new TTSConfig
            {
                V2Accelerator = "vulkan",
                VulkanFallbackToCpu = fallbackToCpu,
                VulkanPrecision = precision,
                VulkanModules = modules,
            };
        }

        private static InferenceEngineV2.ModelLoaderSeams MakeDefaultSeams(
            Func<int, bool, VulkanRuntime>? createRuntime = null,
            Func<string, VulkanRuntime, IGptEncoder>? vkGptEncoder = null,
            Func<string, VulkanRuntime, ISovits>? vkSovits = null,
            Func<string, VulkanRuntime, string, int?, IV5CfmStep>? vkCfmStep = null,
            Func<string, VulkanRuntime, IV5Vocoder>? vkVocoder = null,
            Func<string, VulkanRuntime, IV5Encp>? vkEncp = null,
            Func<string, VulkanRuntime, IV5CfmCondition>? vkCfmCond = null)
        {
            return new InferenceEngineV2.ModelLoaderSeams
            {
                CreateVulkanRuntime = createRuntime ?? ((_, _) => CreateFakeRuntime()),
                LoadGptStep = (_, _) => new FakeGptStep("CPU GptStep"),
                LoadVulkanGptEncoder = vkGptEncoder ?? ((_, _) => new FakeGptEncoder("Vulkan GptEncoder")),
                LoadCpuGptEncoder = _ => new FakeGptEncoder("CPU GptEncoder"),
                LoadCpuBert = _ => new FakeBertEncoder("CPU Bert"),
                LoadCpuSsl = _ => new FakeSslEncoder("CPU Ssl"),
                LoadCpuVqEncoder = _ => new FakeVqEncoder("CPU Vq"),
                LoadVulkanSovits = vkSovits ?? ((_, _) => new FakeSovits("Vulkan Sovits")),
                LoadCpuSovits = (_, _) => new FakeSovits("CPU Sovits"),
                LoadVulkanV5CfmStep = vkCfmStep ?? ((_, _, prec, _) => new FakeV5CfmStep($"Vulkan CfmStep ({prec})")),
                LoadCpuV5CfmStep = _ => new FakeV5CfmStep("CPU CfmStep"),
                LoadVulkanV5Vocoder = vkVocoder ?? ((_, _) => new FakeV5Vocoder("Vulkan Vocoder")),
                LoadCpuV5Vocoder = (_, _) => new FakeV5Vocoder("CPU Vocoder"),
                LoadCpuV5Frontend = _ => new FakeV5Frontend("CPU Frontend"),
                LoadVulkanV5Encp = vkEncp ?? ((_, _) => new FakeV5Encp("Vulkan Encp")),
                LoadCpuV5Encp = _ => new FakeV5Encp("CPU Encp"),
                LoadVulkanV5CfmCondition = vkCfmCond ?? ((_, _) => new FakeV5CfmCondition("Vulkan CfmCond")),
                LoadCpuV5CfmCondition = _ => new FakeV5CfmCondition("CPU CfmCond"),
                SkipWarmup = true,
            };
        }

        // Branch 1: Invalid VulkanPrecision
        [Fact]
        public void InvalidVulkanPrecision_FallbackTrue_DisablesVulkanAndLoadsCpu()
        {
            bool runtimeCreateCalled = false;
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(createRuntime: (_, _) =>
                {
                    runtimeCreateCalled = true;
                    return CreateFakeRuntime();
                }),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true, precision: "bf16"));

            Assert.False(runtimeCreateCalled);
            Assert.Null(engine.VulkanRuntimeInstance);
            Assert.Equal("CPU GptEncoder", engine.GptEncoderBackend?.ComputeBackend);
            Assert.Equal("CPU CfmStep", engine.V5CfmStepBackend?.ComputeBackend);
            Assert.Equal("CPU Vocoder", engine.V5VocoderBackend?.ComputeBackend);
            Assert.Equal("CPU Encp", engine.V5EncpBackend?.ComputeBackend);
            Assert.Equal("CPU CfmCond", engine.CfmCondBackend?.ComputeBackend);
        }

        [Fact]
        public void InvalidVulkanPrecision_FallbackFalse_ThrowsInvalidDataException()
        {
            using var engine = new InferenceEngineV2 { TestSeams = MakeDefaultSeams() };
            Assert.Throws<InvalidDataException>(() =>
                engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: false, precision: "bf16")));
        }

        // Branch 2: VulkanRuntime.Create failure
        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void VulkanRuntimeCreateFailure_FallbackTrue_LoadsAllCpuBackends(bool isV5)
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(createRuntime: (_, _) => throw new VulkanException("no Vulkan loader")),
            };

            engine.LoadModels(isV5 ? _v5Dir : _v2Dir, MakeVulkanConfig(fallbackToCpu: true));

            Assert.Null(engine.VulkanRuntimeInstance);
            Assert.Equal("CPU GptEncoder", engine.GptEncoderBackend?.ComputeBackend);
            if (isV5)
            {
                Assert.Equal("CPU CfmStep", engine.V5CfmStepBackend?.ComputeBackend);
                Assert.Equal("CPU Vocoder", engine.V5VocoderBackend?.ComputeBackend);
                Assert.Equal("CPU Encp", engine.V5EncpBackend?.ComputeBackend);
                Assert.Equal("CPU CfmCond", engine.CfmCondBackend?.ComputeBackend);
            }
            else
            {
                Assert.Equal("CPU Sovits", engine.SovitsBackend?.ComputeBackend);
            }
        }

        [Fact]
        public void VulkanRuntimeCreateFailure_FallbackFalse_PropagatesVulkanException()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(createRuntime: (_, _) => throw new VulkanException("no Vulkan loader")),
            };

            var ex = Assert.Throws<VulkanException>(() =>
                engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: false)));
            Assert.Contains("no Vulkan loader", ex.Message);
        }

        // Branch 3: GPT Encoder
        [Fact]
        public void GptEncoderVulkanFailure_FallbackTrue_FallsBackToCpuWhileOthersStayVulkan()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkGptEncoder: (_, _) => throw new VulkanException("gpt_encoder vk fail")),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true));

            Assert.NotNull(engine.VulkanRuntimeInstance);
            Assert.Equal("CPU GptEncoder", engine.GptEncoderBackend?.ComputeBackend);
            Assert.Equal("Vulkan CfmStep (f32)", engine.V5CfmStepBackend?.ComputeBackend);
            Assert.Equal("Vulkan Vocoder", engine.V5VocoderBackend?.ComputeBackend);
        }

        [Fact]
        public void GptEncoderVulkanFailure_FallbackFalse_ThrowsAndRollsBack()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkGptEncoder: (_, _) => throw new VulkanException("gpt_encoder vk fail")),
            };

            var agg = Assert.Throws<AggregateException>(() =>
                engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: false)));
            Assert.Contains(agg.InnerExceptions, e => e is VulkanException && e.Message.Contains("gpt_encoder vk fail"));
            Assert.Null(engine.VulkanRuntimeInstance);
        }

        // Branch 4: SoVITS (V2)
        [Fact]
        public void SovitsVulkanFailure_FallbackTrue_FallsBackToCpu()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkSovits: (_, _) => throw new VulkanException("sovits vk fail")),
            };

            engine.LoadModels(_v2Dir, MakeVulkanConfig(fallbackToCpu: true));

            Assert.NotNull(engine.VulkanRuntimeInstance);
            Assert.Equal("CPU Sovits", engine.SovitsBackend?.ComputeBackend);
        }

        [Fact]
        public void SovitsVulkanFailure_FallbackFalse_Throws()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkSovits: (_, _) => throw new VulkanException("sovits vk fail")),
            };

            var agg = Assert.Throws<AggregateException>(() =>
                engine.LoadModels(_v2Dir, MakeVulkanConfig(fallbackToCpu: false)));
            Assert.Contains(agg.InnerExceptions, e => e is VulkanException && e.Message.Contains("sovits vk fail"));
            Assert.Null(engine.VulkanRuntimeInstance);
        }

        // Branch 5: V5 CFM DiT (f32 -> CPU, fp16 -> f32, fp16 -> f32 -> CPU, auto)
        [Fact]
        public void V5CfmStepF32Failure_FallbackTrue_FallsBackDirectlyToCpu()
        {
            var requestedPrecisions = new List<string>();
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(vkCfmStep: (_, _, prec, _) =>
                {
                    requestedPrecisions.Add(prec);
                    throw new VulkanException("cfm f32 fail");
                }),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true, precision: "f32"));

            Assert.Equal(new[] { "f32" }, requestedPrecisions);
            Assert.Equal("CPU CfmStep", engine.V5CfmStepBackend?.ComputeBackend);
        }

        [Fact]
        public void V5CfmStepFp16Failure_FallbackTrue_FallsBackToVulkanF32()
        {
            var requestedPrecisions = new List<string>();
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(vkCfmStep: (_, _, prec, _) =>
                {
                    requestedPrecisions.Add(prec);
                    if (prec == "fp16")
                        throw new NotSupportedException("fp16 unsupported");
                    return new FakeV5CfmStep($"Vulkan CfmStep ({prec})");
                }),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true, precision: "fp16"));

            Assert.Equal(new[] { "fp16", "f32" }, requestedPrecisions);
            Assert.Equal("Vulkan CfmStep (f32)", engine.V5CfmStepBackend?.ComputeBackend);
        }

        [Fact]
        public void V5CfmStepFp16AndF32Failure_FallbackTrue_FallsBackToCpu()
        {
            var requestedPrecisions = new List<string>();
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(vkCfmStep: (_, _, prec, _) =>
                {
                    requestedPrecisions.Add(prec);
                    throw new VulkanException($"cfm {prec} fail");
                }),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true, precision: "fp16"));

            Assert.Equal(new[] { "fp16", "f32" }, requestedPrecisions);
            Assert.Equal("CPU CfmStep", engine.V5CfmStepBackend?.ComputeBackend);
        }

        [Fact]
        public void V5CfmStepFp16Failure_FallbackFalse_ThrowsWithoutRetryingF32()
        {
            var requestedPrecisions = new List<string>();
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(vkCfmStep: (_, _, prec, _) =>
                {
                    requestedPrecisions.Add(prec);
                    throw new NotSupportedException("fp16 unsupported");
                }),
            };

            var agg = Assert.Throws<AggregateException>(() =>
                engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: false, precision: "fp16")));
            Assert.Equal(new[] { "fp16" }, requestedPrecisions);
            Assert.Contains(agg.InnerExceptions, e => e is NotSupportedException && e.Message.Contains("fp16 unsupported"));
        }

        [Theory]
        [InlineData(true, "fp16")]
        [InlineData(false, "f32")]
        public void V5CfmStepAutoPrecision_SelectsBasedOnDeviceCapabilities(bool fp16Capable, string expectedPrecision)
        {
            var requestedPrecisions = new List<string>();
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    createRuntime: (_, _) => CreateFakeRuntime(fp16Capable),
                    vkCfmStep: (_, _, prec, _) =>
                    {
                        requestedPrecisions.Add(prec);
                        return new FakeV5CfmStep($"Vulkan CfmStep ({prec})");
                    }),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true, precision: "auto"));

            Assert.Equal(new[] { expectedPrecision }, requestedPrecisions);
            Assert.Equal($"Vulkan CfmStep ({expectedPrecision})", engine.V5CfmStepBackend?.ComputeBackend);
        }

        // Branch 6: V5 Vocoder
        [Fact]
        public void V5VocoderVulkanFailure_FallbackTrue_FallsBackToCpu()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkVocoder: (_, _) => throw new VulkanException("vocoder vk fail")),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true));

            Assert.Equal("CPU Vocoder", engine.V5VocoderBackend?.ComputeBackend);
            Assert.Equal("Vulkan CfmStep (f32)", engine.V5CfmStepBackend?.ComputeBackend);
        }

        [Fact]
        public void V5VocoderVulkanFailure_FallbackFalse_Throws()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkVocoder: (_, _) => throw new VulkanException("vocoder vk fail")),
            };

            var agg = Assert.Throws<AggregateException>(() =>
                engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: false)));
            Assert.Contains(agg.InnerExceptions, e => e is VulkanException && e.Message.Contains("vocoder vk fail"));
        }

        // Branch 7: V5 Encp
        [Fact]
        public void V5EncpVulkanFailure_FallbackTrue_FallsBackToCpu()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkEncp: (_, _) => throw new VulkanException("encp vk fail")),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true));

            Assert.Equal("CPU Encp", engine.V5EncpBackend?.ComputeBackend);
            Assert.Equal("Vulkan Vocoder", engine.V5VocoderBackend?.ComputeBackend);
        }

        [Fact]
        public void V5EncpVulkanFailure_FallbackFalse_Throws()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkEncp: (_, _) => throw new VulkanException("encp vk fail")),
            };

            var agg = Assert.Throws<AggregateException>(() =>
                engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: false)));
            Assert.Contains(agg.InnerExceptions, e => e is VulkanException && e.Message.Contains("encp vk fail"));
        }

        // Branch 8: V5 CFM Cond
        [Fact]
        public void V5CfmCondVulkanFailure_FallbackTrue_FallsBackToCpu()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkCfmCond: (_, _) => throw new VulkanException("cfm_cond vk fail")),
            };

            engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: true));

            Assert.Equal("CPU CfmCond", engine.CfmCondBackend?.ComputeBackend);
            Assert.Equal("Vulkan Encp", engine.V5EncpBackend?.ComputeBackend);
        }

        [Fact]
        public void V5CfmCondVulkanFailure_FallbackFalse_Throws()
        {
            using var engine = new InferenceEngineV2
            {
                TestSeams = MakeDefaultSeams(
                    vkCfmCond: (_, _) => throw new VulkanException("cfm_cond vk fail")),
            };

            var agg = Assert.Throws<AggregateException>(() =>
                engine.LoadModels(_v5Dir, MakeVulkanConfig(fallbackToCpu: false)));
            Assert.Contains(agg.InnerExceptions, e => e is VulkanException && e.Message.Contains("cfm_cond vk fail"));
        }

        // Minimal fake backends for load-path verification
        private sealed class FakeGptStep(string backend) : IGptStep, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeGptEncoder(string backend) : IGptEncoder, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeBertEncoder(string backend) : IBertEncoder, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds) => throw new NotImplementedException();
            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeSslEncoder(string backend) : ISslEncoder, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public float[] Extract(float[] audio16k) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeVqEncoder(string backend) : IVqEncoder, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public long[] Encode(float[] sslContent) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeSovits(string backend) : ISovits, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale) => throw new NotImplementedException();
            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeV5CfmStep(string backend) : IV5CfmStep, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public float[] Step(float[] x, int frames, float t, float[] staticCond) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeV5Vocoder(string backend) : IV5Vocoder, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public float[] Synthesize(float[] deNormalizedMel, int frames) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeV5Frontend(string backend) : IV5Frontend, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeV5Encp(string backend) : IV5Encp, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(long[] promptSemantic, long[] promptPhones, long[] targetSemantic, long[] targetPhones, float[] referSpec, int referSpecLen) => throw new NotImplementedException();
            public void Dispose() { }
        }

        private sealed class FakeV5CfmCondition(string backend) : IV5CfmCondition, IDisposable
        {
            public string ComputeBackend { get; } = backend;
            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition) => throw new NotImplementedException();
            public void Dispose() { }
        }
    }
}

using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    public class TtsInfoDeviceTests
    {
        private sealed class FakeTtsEngine : ITtsEngine
        {
            public FakeTtsEngine(bool isVulkanActive, int samplingRate = 32000)
            {
                IsVulkanActive = isVulkanActive;
                SamplingRate = samplingRate;
            }

            public int SamplingRate { get; }
            public bool IsVulkanActive { get; }
            public string ActiveDevice => IsVulkanActive ? "Vulkan/CPU" : "CPU";

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = System.Array.Empty<float>(), SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.CompletedTask;
                yield break;
            }

            public void Dispose() { }
        }

        private static JsonElement SerializeOk(IActionResult actionResult)
        {
            var ok = Assert.IsType<OkObjectResult>(actionResult);
            var json = JsonSerializer.Serialize(ok.Value);
            return JsonDocument.Parse(json).RootElement.Clone();
        }

        [Fact]
        public async Task GetInfo_ReturnsCpu_WhenVulkanRequestedButFellBackToCpu()
        {
            var cfg = new TTSConfig
            {
                UseEngineV2 = true,
                V2Accelerator = "vulkan",
                VulkanFallbackToCpu = true,
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new FakeTtsEngine(isVulkanActive: false));
            await sdk.InitializeAsync();

            var controller = new TtsController(sdk, new StreamSessionManager());
            var root = SerializeOk(controller.GetInfo());

            Assert.Equal("CPU", root.GetProperty("Device").GetString());
            Assert.Equal("vulkan", root.GetProperty("Accelerator").GetString());
            Assert.Equal("V2 (GPT-SoVITS-based)", root.GetProperty("Engine").GetString());
            Assert.True(root.TryGetProperty("SamplingRate", out _));
            Assert.True(root.TryGetProperty("VulkanModules", out _));
            Assert.True(root.TryGetProperty("VulkanPrecision", out _));
            Assert.True(root.TryGetProperty("DefaultAvatarId", out _));
            Assert.True(root.TryGetProperty("Avatars", out _));
        }

        [Fact]
        public async Task GetInfo_ReturnsCpu_WhenAutoRequestedAndNotInitializedOrNoVulkanActive()
        {
            var cfg = new TTSConfig
            {
                UseEngineV2 = true,
                V2Accelerator = "auto",
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new FakeTtsEngine(isVulkanActive: false));

            var controller = new TtsController(sdk, new StreamSessionManager());
            var rootBeforeInit = SerializeOk(controller.GetInfo());
            Assert.Equal("CPU", rootBeforeInit.GetProperty("Device").GetString());

            await sdk.InitializeAsync();
            var rootAfterInit = SerializeOk(controller.GetInfo());
            Assert.Equal("CPU", rootAfterInit.GetProperty("Device").GetString());
        }

        [Fact]
        public async Task GetInfo_ReturnsVulkanCpu_OnlyWhenAtLeastOneVulkanBackendIsActive()
        {
            var cfg = new TTSConfig
            {
                UseEngineV2 = true,
                V2Accelerator = "auto",
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new FakeTtsEngine(isVulkanActive: true, samplingRate: 48000));
            await sdk.InitializeAsync();

            var controller = new TtsController(sdk, new StreamSessionManager());
            var root = SerializeOk(controller.GetInfo());

            Assert.Equal("Vulkan/CPU", root.GetProperty("Device").GetString());
            Assert.Equal(48000, root.GetProperty("SamplingRate").GetInt32());
            Assert.True(sdk.IsVulkanActive);
        }

        [Fact]
        public void GetInfo_ReturnsOnnxRuntime_WhenUsingV1Engine()
        {
            var cfg = new TTSConfig
            {
                UseEngineV2 = false,
                V2Accelerator = "vulkan",
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new FakeTtsEngine(isVulkanActive: false));

            var controller = new TtsController(sdk, new StreamSessionManager());
            var root = SerializeOk(controller.GetInfo());

            Assert.Equal("ONNX Runtime", root.GetProperty("Device").GetString());
            Assert.Equal("onnx", root.GetProperty("Accelerator").GetString());
            Assert.Equal("V1 (Genie-TTS)", root.GetProperty("Engine").GetString());
        }
    }
}

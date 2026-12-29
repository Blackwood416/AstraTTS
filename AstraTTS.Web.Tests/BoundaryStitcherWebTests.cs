using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Models;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;

namespace AstraTTS.Web.Tests
{
    [Collection(nameof(WebSharedStateCollection))]
    public class BoundaryStitcherWebTests
    {
        private sealed class CapturingFakeEngine : ITtsEngine
        {
            public TtsOptions? LastBatchOptions { get; private set; }
            public TtsOptions? LastStreamOptions { get; private set; }
            public int SamplingRate => 32000;

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                LastBatchOptions = options;
                return Task.FromResult(new TtsResult { Audio = new float[32], TokenCount = 1, SampleRate = SamplingRate });
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                LastStreamOptions = options;
                await Task.Yield();
                yield return new float[32];
            }

            public void Dispose() { }
        }

        private static (TtsController Controller, CapturingFakeEngine Engine, AstraTtsSdk Sdk, StreamSessionManager Sessions) CreateSetup(TTSConfig? config = null)
        {
            config ??= new TTSConfig { DefaultAvatarId = "default" };
            var engine = new CapturingFakeEngine();
            var sdk = new AstraTtsSdk(config, _ => engine);
            var sessions = new StreamSessionManager();
            var httpContext = new DefaultHttpContext();
            httpContext.Response.Body = new MemoryStream();
            var controller = new TtsController(sdk, sessions)
            {
                ControllerContext = new ControllerContext { HttpContext = httpContext }
            };
            return (controller, engine, sdk, sessions);
        }

        [Theory]
        [InlineData(-1, 10)]
        [InlineData(5001, 10)]
        [InlineData(200, -1)]
        [InlineData(200, 201)]
        public async Task Predict_RejectsInvalidPauseOrFadeWithBadRequest(int pauseMs, int fadeMs)
        {
            var (controller, _, sdk, _) = CreateSetup();
            using (sdk)
            {
                var result = await controller.Predict(new TtsRequest
                {
                    Text = "你好世界。",
                    SentencePauseMs = pauseMs,
                    BoundaryFadeMs = fadeMs
                });
                Assert.IsType<BadRequestObjectResult>(result);
            }
        }

        [Theory]
        [InlineData(-10, null)]
        [InlineData(6000, null)]
        [InlineData(null, -5)]
        [InlineData(null, 250)]
        public async Task PredictStream_RejectsInvalidPauseOrFadeWith400(int? pauseMs, int? fadeMs)
        {
            var (controller, _, sdk, _) = CreateSetup();
            using (sdk)
            {
                await controller.PredictStream(
                    text: "你好世界。",
                    sentencePauseMs: pauseMs,
                    boundaryFadeMs: fadeMs);
                Assert.Equal(400, controller.Response.StatusCode);
            }
        }

        [Fact]
        public async Task Predict_And_StreamSession_ForwardValidPauseAndFadeOverrides()
        {
            var (controller, engine, sdk, _) = CreateSetup();
            using (sdk)
            {
                var batchResult = await controller.Predict(new TtsRequest
                {
                    Text = "你好世界。",
                    SentencePauseMs = 0,
                    BoundaryFadeMs = 15
                });
                Assert.IsType<FileContentResult>(batchResult);
                Assert.NotNull(engine.LastBatchOptions);
                Assert.Equal(0, engine.LastBatchOptions!.SentencePauseMs);
                Assert.Equal(15, engine.LastBatchOptions.BoundaryFadeMs);

                var createResult = await controller.CreateStreamSession(new TtsRequest
                {
                    Text = "你好世界。",
                    SentencePauseMs = 350,
                    BoundaryFadeMs = 20
                });
                var ok = Assert.IsType<OkObjectResult>(createResult);
                var json = JsonSerializer.Serialize(ok.Value);
                using var doc = JsonDocument.Parse(json);
                string sessionId = doc.RootElement.GetProperty("sessionId").GetString()!;
                string sessionToken = doc.RootElement.GetProperty("sessionToken").GetString()!;

                controller.HttpContext.Request.Headers["X-Stream-Token"] = sessionToken;
                await controller.GetStream(sessionId);

                Assert.NotNull(engine.LastStreamOptions);
                Assert.Equal(350, engine.LastStreamOptions!.SentencePauseMs);
                Assert.Equal(20, engine.LastStreamOptions.BoundaryFadeMs);
            }
        }

        [Theory]
        [InlineData(-1, 10)]
        [InlineData(5001, 10)]
        [InlineData(200, -1)]
        [InlineData(200, 201)]
        public async Task UpdateConfig_RejectsInvalidPauseOrFadeWith400(int pauseMs, int fadeMs)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts-web-boundary-cfg-" + Guid.NewGuid().ToString("N"));
            string configPath = Path.Combine(tempDir, "config.yaml");
            string? previousLoadedPath = TTSConfig.LoadedPath;
            try
            {
                Directory.CreateDirectory(tempDir);
                var config = new TTSConfig { ResourcesDir = tempDir, DefaultAvatarId = "default" };
                config.Save(configPath);
                var loaded = TTSConfig.Load(configPath);

                var (controller, _, sdk, _) = CreateSetup(loaded);
                using (sdk)
                {
                    var payload = JsonSerializer.SerializeToElement(new
                    {
                        SentencePauseMs = pauseMs,
                        BoundaryFadeMs = fadeMs
                    });
                    var result = await controller.UpdateConfig(payload);
                    Assert.IsType<BadRequestObjectResult>(result);
                }
            }
            finally
            {
                if (!string.IsNullOrEmpty(previousLoadedPath) && File.Exists(previousLoadedPath))
                    TTSConfig.Load(previousLoadedPath);
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
            }
        }
    }
}

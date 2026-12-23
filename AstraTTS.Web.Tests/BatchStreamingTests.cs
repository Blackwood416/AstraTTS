using System.Text;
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
    public class BatchStreamingTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            public int SamplingRate => 32000;

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                if (string.IsNullOrWhiteSpace(text))
                    throw new ArgumentException("Text cannot be empty", nameof(text));
                return Task.FromResult(new TtsResult
                {
                    Audio = new float[32],
                    TokenCount = 1,
                    SampleRate = SamplingRate
                });
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new float[32];
            }

            public void Dispose() { }
        }

        private sealed class TempResources : IDisposable
        {
            public string Root { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-batch-stream-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "default"));
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        private static async Task<(TtsController Controller, AstraTtsSdk Sdk, TempResources Resources, DefaultHttpContext Http, MemoryStream Body)> CreateControllerAsync(string? query = null)
        {
            var res = new TempResources();
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            var sdk = new AstraTtsSdk(config, _ => new FakeEngine());
            await sdk.InitializeAsync();
            var http = new DefaultHttpContext();
            var body = new MemoryStream();
            http.Response.Body = body;
            if (query != null) http.Request.QueryString = new QueryString(query);
            var controller = new TtsController(sdk, new StreamSessionManager())
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };
            return (controller, sdk, res, http, body);
        }

        [Fact]
        public async Task PredictBatchStream_ReturnsNdjsonStartItemsAndDone()
        {
            var (controller, sdk, res, http, body) = await CreateControllerAsync();
            try
            {
                var request = new TtsBatchRequest
                {
                    Items = new List<TtsBatchItemRequest>
                    {
                        new() { Id = "a", Text = "first" },
                        new() { Id = "bad", Text = "   " },
                        new() { Id = "b", Text = "third" }
                    }
                };

                var result = await controller.PredictBatchStream(request);

                Assert.IsType<EmptyResult>(result);
                Assert.Equal("application/x-ndjson; charset=utf-8", http.Response.ContentType);
                Assert.Equal("3", http.Response.Headers["X-Batch-Count"].ToString());
                Assert.Equal("no-cache, no-transform", http.Response.Headers["Cache-Control"].ToString());

                body.Position = 0;
                string text = Encoding.UTF8.GetString(body.ToArray());
                var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries);
                Assert.True(lines.Length >= 5, text);

                var events = lines.Select(l => JsonDocument.Parse(l).RootElement.Clone()).ToList();
                Assert.Equal("start", events[0].GetProperty("type").GetString());
                Assert.Equal(3, events[0].GetProperty("count").GetInt32());

                var items = events.Where(e => e.GetProperty("type").GetString() == "item").ToList();
                Assert.Equal(3, items.Count);
                var bad = items.Single(e => e.GetProperty("index").GetInt32() == 1);
                Assert.False(bad.GetProperty("success").GetBoolean());
                Assert.Contains("empty", bad.GetProperty("error").GetString(), StringComparison.OrdinalIgnoreCase);
                var first = items.Single(e => e.GetProperty("index").GetInt32() == 0);
                Assert.True(first.GetProperty("success").GetBoolean());
                Assert.Equal("a", first.GetProperty("id").GetString());
                Assert.Equal(32000, first.GetProperty("sampleRate").GetInt32());
                byte[] wav = Convert.FromBase64String(first.GetProperty("wavBase64").GetString()!);
                Assert.StartsWith("RIFF", Encoding.ASCII.GetString(wav, 0, 4));

                var done = events[^1];
                Assert.Equal("done", done.GetProperty("type").GetString());
                Assert.Equal(3, done.GetProperty("count").GetInt32());
                Assert.Equal(2, done.GetProperty("succeeded").GetInt32());
                Assert.Equal(1, done.GetProperty("failed").GetInt32());
            }
            finally
            {
                sdk.Dispose();
                res.Dispose();
            }
        }

        [Fact]
        public async Task PredictBatch_ReturnsCompactJsonWithItemErrors()
        {
            var (controller, sdk, res, _, _) = await CreateControllerAsync();
            try
            {
                var request = new TtsBatchRequest
                {
                    Items = new List<TtsBatchItemRequest>
                    {
                        new() { Id = "a", Text = "hello" },
                        new() { Id = "bad", Text = "  " }
                    }
                };

                var result = await controller.PredictBatch(request);

                var file = Assert.IsType<FileContentResult>(result);
                Assert.StartsWith("application/json", file.ContentType, StringComparison.OrdinalIgnoreCase);
                string json = Encoding.UTF8.GetString(file.FileContents);
                Assert.DoesNotContain("\n", json);
                using var doc = JsonDocument.Parse(json);
                Assert.Equal(2, doc.RootElement.GetProperty("count").GetInt32());
                Assert.Equal(1, doc.RootElement.GetProperty("succeeded").GetInt32());
                Assert.Equal(1, doc.RootElement.GetProperty("failed").GetInt32());
                Assert.Equal(2, doc.RootElement.GetProperty("items").GetArrayLength());
            }
            finally
            {
                sdk.Dispose();
                res.Dispose();
            }
        }

        [Fact]
        public async Task PredictBatch_WithStreamQuery_ReturnsNdjson()
        {
            var (controller, sdk, res, http, body) = await CreateControllerAsync("?stream=true");
            try
            {
                var request = new TtsBatchRequest
                {
                    Items = new List<TtsBatchItemRequest> { new() { Text = "hello" } }
                };

                var result = await controller.PredictBatch(request);

                Assert.IsType<EmptyResult>(result);
                body.Position = 0;
                string text = Encoding.UTF8.GetString(body.ToArray());
                var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries);
                Assert.Contains(lines, l => l.Contains("\"type\":\"done\"", StringComparison.Ordinal));
                Assert.Equal("application/x-ndjson; charset=utf-8", http.Response.ContentType);
            }
            finally
            {
                sdk.Dispose();
                res.Dispose();
            }
        }

        [Fact]
        public async Task PredictBatchStream_RejectsEmptyEnvelope()
        {
            var (controller, sdk, res, _, _) = await CreateControllerAsync();
            try
            {
                var result = await controller.PredictBatchStream(new TtsBatchRequest());
                var bad = Assert.IsType<BadRequestObjectResult>(result);
                Assert.NotNull(bad.Value);
            }
            finally
            {
                sdk.Dispose();
                res.Dispose();
            }
        }
    }
}

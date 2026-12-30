using System.Net;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Utils;
using AstraTTS.Web.Configuration;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Models;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Hosting;
using NAudio.Wave;
using Microsoft.Extensions.Logging;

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
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("sampleRate").ValueKind);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("audioDurationSec").ValueKind);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("synthesisTimeMs").ValueKind);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("tokenCount").ValueKind);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("wavBase64").ValueKind);

                var first = items.Single(e => e.GetProperty("index").GetInt32() == 0);
                Assert.True(first.GetProperty("success").GetBoolean());
                Assert.Equal(JsonValueKind.Null, first.GetProperty("error").ValueKind);
                Assert.Equal("a", first.GetProperty("id").GetString());
                Assert.Equal(32000, first.GetProperty("sampleRate").GetInt32());
                byte[] wav = Convert.FromBase64String(first.GetProperty("wavBase64").GetString()!);
                AssertValidIeeeFloatWav(wav, expectedSampleRate: 32000, expectedSampleCount: 32);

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
            var (controller, sdk, res, http, body) = await CreateControllerAsync();
            try
            {
                var request = new TtsBatchRequest
                {
                    Items = new List<TtsBatchItemRequest>
                    {
                        new() { Id = "a", Text = "hello 你好" },
                        new() { Id = "bad", Text = "  " }
                    }
                };

                var result = await controller.PredictBatch(request);

                Assert.IsType<EmptyResult>(result);
                Assert.Equal(StatusCodes.Status200OK, http.Response.StatusCode);
                Assert.Equal("application/json; charset=utf-8", http.Response.ContentType);
                Assert.Equal("2", http.Response.Headers["X-Batch-Count"].ToString());
                Assert.Equal("1", http.Response.Headers["X-Batch-Succeeded"].ToString());
                Assert.Equal("1", http.Response.Headers["X-Batch-Failed"].ToString());
                Assert.False(string.IsNullOrWhiteSpace(http.Response.Headers["X-Synthesis-Time"].ToString()));

                body.Position = 0;
                string json = Encoding.UTF8.GetString(body.ToArray());
                Assert.DoesNotContain("\n", json);
                Assert.Contains("hello 你好", json, StringComparison.Ordinal);

                using var doc = JsonDocument.Parse(json);
                var root = doc.RootElement;
                Assert.Equal(2, root.GetProperty("count").GetInt32());
                Assert.Equal(1, root.GetProperty("succeeded").GetInt32());
                Assert.Equal(1, root.GetProperty("failed").GetInt32());
                var items = root.GetProperty("items");
                Assert.Equal(2, items.GetArrayLength());

                var ok = items[0];
                Assert.Equal(0, ok.GetProperty("index").GetInt32());
                Assert.Equal("a", ok.GetProperty("id").GetString());
                Assert.Equal("hello 你好", ok.GetProperty("text").GetString());
                Assert.True(ok.GetProperty("success").GetBoolean());
                Assert.Equal(JsonValueKind.Null, ok.GetProperty("error").ValueKind);
                Assert.Equal(32000, ok.GetProperty("sampleRate").GetInt32());
                Assert.Equal(1, ok.GetProperty("tokenCount").GetInt32());
                Assert.False(ok.TryGetProperty("type", out _));
                byte[] wav = Convert.FromBase64String(ok.GetProperty("wavBase64").GetString()!);
                AssertValidIeeeFloatWav(wav, expectedSampleRate: 32000, expectedSampleCount: 32);

                var bad = items[1];
                Assert.Equal(1, bad.GetProperty("index").GetInt32());
                Assert.Equal("bad", bad.GetProperty("id").GetString());
                Assert.False(bad.GetProperty("success").GetBoolean());
                Assert.Contains("empty", bad.GetProperty("error").GetString(), StringComparison.OrdinalIgnoreCase);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("sampleRate").ValueKind);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("audioDurationSec").ValueKind);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("synthesisTimeMs").ValueKind);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("tokenCount").ValueKind);
                Assert.Equal(JsonValueKind.Null, bad.GetProperty("wavBase64").ValueKind);
            }
            finally
            {
                sdk.Dispose();
                res.Dispose();
            }
        }

        private static void AssertValidIeeeFloatWav(byte[] wav, int expectedSampleRate, int expectedSampleCount)
        {
            Assert.True(wav.Length >= 44 + expectedSampleCount * 4, $"WAV too short: {wav.Length} bytes");
            Assert.Equal("RIFF", Encoding.ASCII.GetString(wav, 0, 4));
            Assert.Equal("WAVE", Encoding.ASCII.GetString(wav, 8, 4));

            using var ms = new MemoryStream(wav, writable: false);
            using var reader = new WaveFileReader(ms);
            Assert.Equal(expectedSampleRate, reader.WaveFormat.SampleRate);
            Assert.Equal(1, reader.WaveFormat.Channels);
            Assert.Equal(WaveFormatEncoding.IeeeFloat, reader.WaveFormat.Encoding);
            Assert.Equal(32, reader.WaveFormat.BitsPerSample);
            Assert.Equal(expectedSampleCount, reader.SampleCount);
        }

        [Fact]
        public void AudioHelper_SaveWav_TryGetBufferSucceedsWithoutResizingAfterDispose()
        {
            float[] samples = Enumerable.Range(0, 128).Select(i => (float)Math.Sin(i * 0.1)).ToArray();
            int expectedCapacity = 64 + samples.Length * 4;
            using var ms = new MemoryStream(expectedCapacity);
            AudioHelper.SaveWav(ms, samples, 48000);

            Assert.True(ms.TryGetBuffer(out var segment));
            Assert.Equal(expectedCapacity, segment.Array!.Length);
            byte[] copied = ms.ToArray();
            Assert.Equal(copied, segment.ToArray());
            AssertValidIeeeFloatWav(copied, expectedSampleRate: 48000, expectedSampleCount: samples.Length);

            using var readStream = new MemoryStream(copied, writable: false);
            using var reader = new WaveFileReader(readStream);
            var sp = reader.ToSampleProvider();
            var decoded = new float[samples.Length];
            int read = sp.Read(decoded, 0, decoded.Length);
            Assert.Equal(samples.Length, read);
            for (int i = 0; i < samples.Length; i++)
                Assert.Equal(samples[i], decoded[i], precision: 6);
        }

        private sealed class CancellingWriteStream : Stream
        {
            private readonly CancellationTokenSource _cts;

            public CancellingWriteStream(CancellationTokenSource cts) => _cts = cts;

            public override bool CanRead => false;
            public override bool CanSeek => false;
            public override bool CanWrite => true;
            public override long Length => 0;
            public override long Position { get => 0; set => throw new NotSupportedException(); }
            public override void Flush() => throw new OperationCanceledException(_cts.Token);
            public override Task FlushAsync(CancellationToken cancellationToken)
            {
                _cts.Cancel();
                return Task.FromCanceled(_cts.Token);
            }
            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();
            public override void Write(byte[] buffer, int offset, int count)
            {
                _cts.Cancel();
                throw new OperationCanceledException(_cts.Token);
            }
            public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
            {
                _cts.Cancel();
                return ValueTask.FromCanceled(_cts.Token);
            }
        }

        [Fact]
        public async Task PredictBatch_ClientDisconnectDuringStreaming_ReturnsEmptyResultCleanly()
        {
            var (controller, sdk, res, http, _) = await CreateControllerAsync();
            try
            {
                using var cts = new CancellationTokenSource();
                http.RequestAborted = cts.Token;
                http.Response.Body = new CancellingWriteStream(cts);

                var request = new TtsBatchRequest
                {
                    Items = new List<TtsBatchItemRequest>
                    {
                        new() { Id = "a", Text = "hello" },
                        new() { Id = "b", Text = "world" }
                    }
                };

                var result = await controller.PredictBatch(request);

                Assert.IsType<EmptyResult>(result);
                Assert.True(cts.IsCancellationRequested);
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

        private sealed class FakeResponseBodyFeature : IHttpResponseBodyFeature
        {
            private readonly StreamResponseBodyFeature _inner;

            public FakeResponseBodyFeature(Stream stream)
            {
                _inner = new StreamResponseBodyFeature(stream);
            }

            public Stream Stream => _inner.Stream;
            public System.IO.Pipelines.PipeWriter Writer => _inner.Writer;
            public bool DisableBufferingCalled { get; private set; }

            public void DisableBuffering()
            {
                DisableBufferingCalled = true;
                _inner.DisableBuffering();
            }

            public Task StartAsync(CancellationToken cancellationToken = default) => _inner.StartAsync(cancellationToken);
            public Task SendFileAsync(string path, long offset, long? count, CancellationToken cancellationToken = default) => _inner.SendFileAsync(path, offset, count, cancellationToken);
            public Task CompleteAsync() => _inner.CompleteAsync();
        }

        private sealed class DelayedFakeEngine : ITtsEngine
        {
            private readonly TaskCompletionSource _slowStarted = new(TaskCreationOptions.RunContinuationsAsynchronously);
            public int SamplingRate => 32000;
            public bool SlowItemCompleted { get; private set; }
            public Task SlowStarted => _slowStarted.Task;

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public async Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                if (text == "slow")
                {
                    _slowStarted.TrySetResult();
                    await Task.Delay(150);
                    SlowItemCompleted = true;
                }
                return new TtsResult
                {
                    Audio = new float[32],
                    TokenCount = 1,
                    SampleRate = SamplingRate
                };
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

        [Fact]
        public async Task PredictStream_SetsAntiBufferingHeaders_AndDisablesBuffering()
        {
            var (controller, sdk, res, http, body) = await CreateControllerAsync();
            var bodyFeature = new FakeResponseBodyFeature(body);
            http.Features.Set<Microsoft.AspNetCore.Http.Features.IHttpResponseBodyFeature>(bodyFeature);
            try
            {
                await controller.PredictStream("hello");

                Assert.Equal("audio/pcm", http.Response.ContentType);
                Assert.Equal("no-cache, no-transform", http.Response.Headers["Cache-Control"].ToString());
                Assert.Equal("no", http.Response.Headers["X-Accel-Buffering"].ToString());
                Assert.True(bodyFeature.DisableBufferingCalled);
                Assert.True(body.Length > 0);
            }
            finally
            {
                sdk.Dispose();
                res.Dispose();
            }
        }

        [Fact]
        public async Task GetStream_SetsAntiBufferingHeaders_AndDisablesBuffering()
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
            var sessionManager = new StreamSessionManager();
            var http = new DefaultHttpContext();
            var body = new MemoryStream();
            http.Response.Body = body;
            var bodyFeature = new FakeResponseBodyFeature(body);
            http.Features.Set<IHttpResponseBodyFeature>(bodyFeature);
            var controller = new TtsController(sdk, sessionManager)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };
            try
            {
                var created = sessionManager.CreateSession(
                    text: "hello",
                    avatarId: "default",
                    referenceId: null,
                    speed: 1.0f,
                    noiseScale: 0.5f,
                    temperature: 1.0f,
                    topK: 15,
                    streamingChunkSize: 24,
                    priorityMode: null,
                    languages: null,
                    sampleSteps: null,
                    cfgRate: null);

                http.Request.Headers["X-Stream-Token"] = created.SessionToken;
                await controller.GetStream(created.SessionId);

                Assert.Equal("audio/pcm", http.Response.ContentType);
                Assert.Equal("no-cache, no-transform", http.Response.Headers["Cache-Control"].ToString());
                Assert.Equal("no", http.Response.Headers["X-Accel-Buffering"].ToString());
                Assert.True(bodyFeature.DisableBufferingCalled);
                Assert.True(body.Length > 0);
            }
            finally
            {
                sdk.Dispose();
                res.Dispose();
            }
        }

        [Fact]
        public async Task PredictBatchStreamAsync_EarlyBreak_DrainsBackgroundTasksBeforeDisposingLinkedCts()
        {
            using var res = new TempResources();
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 2,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            var slowEngine = new DelayedFakeEngine();
            using var sdk = new AstraTtsSdk(config, _ => slowEngine);
            await sdk.InitializeAsync();

            var items = new List<TtsBatchRequestItem>
            {
                new("slow", new TtsOptions { AvatarId = "default" }, "default"),
                new("fast", new TtsOptions { AvatarId = "default" }, "default"),
                new("queued", new TtsOptions { AvatarId = "default" }, "default")
            };

            int received = 0;
            await foreach (var item in sdk.PredictBatchStreamAsync(items))
            {
                received++;
                // Wait briefly until the slow background task is definitely running, then break early.
                await slowEngine.SlowStarted.WaitAsync(TimeSpan.FromSeconds(5));
                break;
            }

            Assert.Equal(1, received);
            // PredictBatchStreamAsync must await Task.WhenAll(tasks) in finally before returning.
            Assert.True(slowEngine.SlowItemCompleted);
        }

        private sealed class BatchTestWebHost : IAsyncDisposable
        {
            private readonly WebApplication _app;
            private readonly AstraTtsSdk _sdk;
            private readonly TempResources _resources;
            public HttpClient Client { get; }

            private BatchTestWebHost(WebApplication app, AstraTtsSdk sdk, TempResources resources, Uri baseAddress)
            {
                _app = app;
                _sdk = sdk;
                _resources = resources;
                Client = new HttpClient { BaseAddress = baseAddress };
            }

            public static async Task<BatchTestWebHost> StartAsync()
            {
                var res = new TempResources();
                var config = new TTSConfig
                {
                    ResourcesDir = res.Root,
                    DefaultAvatarId = "default",
                    UseEngineV2 = true,
                    PoolCapacity = 2,
                    Avatars = new List<Avatar> { new Avatar { Id = "default" } }
                };
                var sdk = new AstraTtsSdk(config, _ => new FakeEngine());
                await sdk.InitializeAsync();

                var builder = WebApplication.CreateBuilder(new WebApplicationOptions
                {
                    EnvironmentName = Environments.Development,
                    ApplicationName = typeof(TtsController).Assembly.GetName().Name
                });
                builder.WebHost.UseUrls("http://127.0.0.1:0");
                builder.Configuration.AddInMemoryCollection(new Dictionary<string, string?>
                {
                    ["RateLimiting:Enabled"] = "false"
                });

                builder.Services.AddSingleton(sdk);
                builder.Services.AddSingleton<StreamSessionManager>();
                builder.Services.AddSingleton<AdminEndpointGuard>();
                builder.Services.AddSingleton<OpenAIApiKeyGuard>();
                builder.Services.AddSingleton<TtsApiKeyGuard>();
                builder.Services.AddControllers()
                    .AddApplicationPart(typeof(TtsController).Assembly)
                    .AddJsonOptions(options =>
                    {
                        options.JsonSerializerOptions.PropertyNamingPolicy = JsonNamingPolicy.CamelCase;
                        options.JsonSerializerOptions.WriteIndented = true;
                    });
                builder.Services.AddAstraRateLimiting(builder.Configuration);
                builder.Services.AddAstraApiDocs(builder.Environment, builder.Configuration);

                var app = builder.Build();
                app.UseMiddleware<TtsExceptionMiddleware>();
                app.UseRateLimiter();
                app.MapAstraApiDocs();
                app.MapControllers();

                await app.StartAsync();

                var server = app.Services.GetRequiredService<IServer>();
                var address = server.Features.Get<IServerAddressesFeature>()!.Addresses.First();
                return new BatchTestWebHost(app, sdk, res, new Uri(address));
            }

            public async ValueTask DisposeAsync()
            {
                Client.Dispose();
                await _app.StopAsync();
                await _app.DisposeAsync();
                _sdk.Dispose();
                _resources.Dispose();
            }
        }

        [Fact]
        public async Task HttpPipeline_PredictBatch_IsolatesEmptyWhitespaceNullAndMissingTextItems()
        {
            await using var host = await BatchTestWebHost.StartAsync();

            const string payload = """
            {
              "items": [
                { "id": "ok", "text": "hello" },
                { "id": "empty", "text": "" },
                { "id": "ws", "text": "   " },
                { "id": "null", "text": null },
                { "id": "missing" }
              ]
            }
            """;
            using var content = new StringContent(payload, Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync("/api/tts/batch", content);

            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            string body = await response.Content.ReadAsStringAsync();
            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;

            Assert.Equal(5, root.GetProperty("count").GetInt32());
            Assert.Equal(1, root.GetProperty("succeeded").GetInt32());
            Assert.Equal(4, root.GetProperty("failed").GetInt32());

            var items = root.GetProperty("items");
            Assert.Equal(5, items.GetArrayLength());

            Assert.True(items[0].GetProperty("success").GetBoolean());
            Assert.Equal("ok", items[0].GetProperty("id").GetString());
            Assert.Equal("hello", items[0].GetProperty("text").GetString());
            Assert.False(string.IsNullOrEmpty(items[0].GetProperty("wavBase64").GetString()));

            for (int i = 1; i < 5; i++)
            {
                Assert.False(items[i].GetProperty("success").GetBoolean());
                Assert.Contains("empty", items[i].GetProperty("error").GetString(), StringComparison.OrdinalIgnoreCase);
            }
        }

        [Fact]
        public async Task HttpPipeline_PredictBatchStream_IsolatesEmptyWhitespaceNullAndMissingTextItems()
        {
            await using var host = await BatchTestWebHost.StartAsync();

            const string payload = """
            {
              "items": [
                { "id": "ok", "text": "hello" },
                { "id": "empty", "text": "" },
                { "id": "ws", "text": "   " },
                { "id": "null", "text": null },
                { "id": "missing" }
              ]
            }
            """;
            using var content = new StringContent(payload, Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync("/api/tts/batch/stream", content);

            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            Assert.Equal("application/x-ndjson", response.Content.Headers.ContentType?.MediaType);

            string body = await response.Content.ReadAsStringAsync();
            var lines = body.Split('\n', StringSplitOptions.RemoveEmptyEntries);
            var events = lines.Select(l => JsonDocument.Parse(l).RootElement.Clone()).ToList();

            Assert.Equal("start", events[0].GetProperty("type").GetString());
            Assert.Equal(5, events[0].GetProperty("count").GetInt32());

            var itemEvents = events.Where(e => e.GetProperty("type").GetString() == "item").ToList();
            Assert.Equal(5, itemEvents.Count);

            var okItem = itemEvents.Single(e => e.GetProperty("index").GetInt32() == 0);
            Assert.True(okItem.GetProperty("success").GetBoolean());
            Assert.Equal("ok", okItem.GetProperty("id").GetString());
            Assert.False(string.IsNullOrEmpty(okItem.GetProperty("wavBase64").GetString()));

            for (int i = 1; i < 5; i++)
            {
                var failedItem = itemEvents.Single(e => e.GetProperty("index").GetInt32() == i);
                Assert.False(failedItem.GetProperty("success").GetBoolean());
                Assert.Contains("empty", failedItem.GetProperty("error").GetString(), StringComparison.OrdinalIgnoreCase);
            }

            var done = events[^1];
            Assert.Equal("done", done.GetProperty("type").GetString());
            Assert.Equal(5, done.GetProperty("count").GetInt32());
            Assert.Equal(1, done.GetProperty("succeeded").GetInt32());
            Assert.Equal(4, done.GetProperty("failed").GetInt32());
        }

        [Theory]
        [InlineData("/api/tts/batch")]
        [InlineData("/api/tts/batch/stream")]
        public async Task HttpPipeline_BatchEndpoints_HandleNullElementInsideItems(string route)
        {
            await using var host = await BatchTestWebHost.StartAsync();

            const string payload = """{"items":[null,{"id":"ok","text":"hello"}]}""";
            using var content = new StringContent(payload, Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync(route, content);

            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            string body = await response.Content.ReadAsStringAsync();

            if (route.EndsWith("/stream", StringComparison.Ordinal))
            {
                var events = body.Split('\n', StringSplitOptions.RemoveEmptyEntries)
                    .Select(l => JsonDocument.Parse(l).RootElement.Clone())
                    .ToList();
                var itemEvents = events.Where(e => e.GetProperty("type").GetString() == "item").ToList();
                Assert.Equal(2, itemEvents.Count);
                Assert.False(itemEvents.Single(e => e.GetProperty("index").GetInt32() == 0).GetProperty("success").GetBoolean());
                Assert.True(itemEvents.Single(e => e.GetProperty("index").GetInt32() == 1).GetProperty("success").GetBoolean());
                var done = events[^1];
                Assert.Equal(1, done.GetProperty("succeeded").GetInt32());
                Assert.Equal(1, done.GetProperty("failed").GetInt32());
            }
            else
            {
                using var doc = JsonDocument.Parse(body);
                var root = doc.RootElement;
                Assert.Equal(2, root.GetProperty("count").GetInt32());
                Assert.Equal(1, root.GetProperty("succeeded").GetInt32());
                Assert.Equal(1, root.GetProperty("failed").GetInt32());
                var items = root.GetProperty("items");
                Assert.False(items[0].GetProperty("success").GetBoolean());
                Assert.True(items[1].GetProperty("success").GetBoolean());
            }
        }

        [Theory]
        [InlineData("/api/tts/batch", "{}")]
        [InlineData("/api/tts/batch", """{"items":null}""")]
        [InlineData("/api/tts/batch/stream", "{}")]
        [InlineData("/api/tts/batch/stream", """{"items":null}""")]
        public async Task HttpPipeline_BatchEndpoints_MissingOrNullItems_ReturnController400(string route, string payload)
        {
            await using var host = await BatchTestWebHost.StartAsync();

            using var content = new StringContent(payload, Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync(route, content);

            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            string body = await response.Content.ReadAsStringAsync();
            using var doc = JsonDocument.Parse(body);
            Assert.Equal("items cannot be empty", doc.RootElement.GetProperty("error").GetString());
        }

        [Theory]
        [InlineData("/api/tts/batch")]
        [InlineData("/api/tts/batch/stream")]
        public async Task HttpPipeline_BatchEndpoints_AllEmptyItems_Return200WithZeroSucceeded(string route)
        {
            await using var host = await BatchTestWebHost.StartAsync();

            const string payload = """{"items":[{"id":"a","text":""},{"id":"b","text":"   "},{"id":"c"}]}""";
            using var content = new StringContent(payload, Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync(route, content);

            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            string body = await response.Content.ReadAsStringAsync();

            if (route.EndsWith("/stream", StringComparison.Ordinal))
            {
                var events = body.Split('\n', StringSplitOptions.RemoveEmptyEntries)
                    .Select(l => JsonDocument.Parse(l).RootElement.Clone())
                    .ToList();
                var done = events[^1];
                Assert.Equal("done", done.GetProperty("type").GetString());
                Assert.Equal(3, done.GetProperty("count").GetInt32());
                Assert.Equal(0, done.GetProperty("succeeded").GetInt32());
                Assert.Equal(3, done.GetProperty("failed").GetInt32());
            }
            else
            {
                using var doc = JsonDocument.Parse(body);
                var root = doc.RootElement;
                Assert.Equal(3, root.GetProperty("count").GetInt32());
                Assert.Equal(0, root.GetProperty("succeeded").GetInt32());
                Assert.Equal(3, root.GetProperty("failed").GetInt32());
            }
        }

        [Theory]
        [InlineData("/api/tts/predict", """{"text":""}""")]
        [InlineData("/api/tts/predict", """{"text":"   "}""")]
        [InlineData("/api/tts/predict", """{"text":null}""")]
        [InlineData("/api/tts/predict", "{}")]
        [InlineData("/api/tts/stream/create", """{"text":""}""")]
        [InlineData("/api/tts/stream/create", """{"text":"   "}""")]
        [InlineData("/api/tts/stream/create", """{"text":null}""")]
        [InlineData("/api/tts/stream/create", "{}")]
        public async Task HttpPipeline_SingleItemEndpoints_StillReturn400OnBlankText(string route, string payload)
        {
            await using var host = await BatchTestWebHost.StartAsync();

            using var content = new StringContent(payload, Encoding.UTF8, "application/json");
            var response = await host.Client.PostAsync(route, content);

            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        }

        [Fact]
        public async Task HttpPipeline_OpenApiSchema_GeneratesSuccessfullyWithNullableBatchProperties()
        {
            await using var host = await BatchTestWebHost.StartAsync();

            var response = await host.Client.GetAsync("/openapi/v1.json");
            Assert.Equal(HttpStatusCode.OK, response.StatusCode);

            string body = await response.Content.ReadAsStringAsync();
            using var doc = JsonDocument.Parse(body);
            var schemas = doc.RootElement.GetProperty("components").GetProperty("schemas");
            Assert.True(schemas.TryGetProperty("TtsRequest", out _));
            Assert.True(schemas.TryGetProperty("TtsBatchRequest", out _));
        }

        [Fact]
        public async Task PredictBatchStream_AllInvalidItems_EmitsStartItemsAndDone()
        {
            var (controller, sdk, res, http, body) = await CreateControllerAsync();
            try
            {
                var request = new TtsBatchRequest
                {
                    Items = new List<TtsBatchItemRequest>
                    {
                        new() { Id = "bad1", Text = "   " },
                        new() { Id = "bad2", Text = "" }
                    }
                };

                var result = await controller.PredictBatchStream(request);

                Assert.IsType<EmptyResult>(result);
                Assert.Equal(200, http.Response.StatusCode);
                Assert.Equal("application/x-ndjson; charset=utf-8", http.Response.ContentType);

                body.Position = 0;
                var lines = Encoding.UTF8.GetString(body.ToArray()).Split('\n', StringSplitOptions.RemoveEmptyEntries);
                var events = lines.Select(l => JsonDocument.Parse(l).RootElement.Clone()).ToList();

                Assert.Equal(4, events.Count);
                Assert.Equal("start", events[0].GetProperty("type").GetString());
                Assert.Equal("item", events[1].GetProperty("type").GetString());
                Assert.Equal("item", events[2].GetProperty("type").GetString());
                Assert.Equal("done", events[3].GetProperty("type").GetString());
                Assert.Equal(0, events[3].GetProperty("succeeded").GetInt32());
                Assert.Equal(2, events[3].GetProperty("failed").GetInt32());
            }
            finally
            {
                sdk.Dispose();
                res.Dispose();
            }
        }

        private sealed class FakeHostEnvironment : IHostEnvironment
        {
            public string EnvironmentName { get; set; } = Environments.Production;
            public string ApplicationName { get; set; } = "AstraTTS.Web.Tests";
            public string ContentRootPath { get; set; } = AppContext.BaseDirectory;
            public IFileProvider ContentRootFileProvider { get; set; } = new NullFileProvider();
        }

        private sealed class ThrowOnceOnWriteStream : MemoryStream
        {
            private readonly int _failOnWriteCall;
            private readonly string _errorMessage;
            private int _writeCalls;

            public ThrowOnceOnWriteStream(int failOnWriteCall, string errorMessage)
            {
                _failOnWriteCall = failOnWriteCall;
                _errorMessage = errorMessage;
            }

            public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
            {
                if (++_writeCalls == _failOnWriteCall)
                    throw new InvalidOperationException(_errorMessage);
                return base.WriteAsync(buffer, cancellationToken);
            }

            public override Task WriteAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
            {
                if (++_writeCalls == _failOnWriteCall)
                    throw new InvalidOperationException(_errorMessage);
                return base.WriteAsync(buffer, offset, count, cancellationToken);
            }
        }

        private sealed class RecordingLogger<T> : ILogger<T>
        {
            public List<(LogLevel Level, string Message, Exception? Exception)> Entries { get; } = new();

            public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
            public bool IsEnabled(LogLevel logLevel) => true;

            public void Log<TState>(
                LogLevel logLevel,
                EventId eventId,
                TState state,
                Exception? exception,
                Func<TState, Exception?, string> formatter)
            {
                Entries.Add((logLevel, formatter(state, exception), exception));
            }
        }

        [Theory]
        [InlineData("Production", false)]
        [InlineData(null, false)]
        [InlineData("Development", true)]
        public async Task PredictBatchStream_MidStreamException_RedactsErrorOutsideDevelopment(
            string? environmentName,
            bool expectRawMessage)
        {
            const string secretDetail = "Sensitive stream detail /etc/astratts/secret.key";
            using var res = new TempResources();
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(config, _ => new FakeEngine());
            await sdk.InitializeAsync();

            var http = new DefaultHttpContext();
            // Fail on the 2nd write (the first item event, after "start" has already started the stream),
            // allowing the catch block's 3rd write ("error" event) to succeed.
            var body = new ThrowOnceOnWriteStream(failOnWriteCall: 2, secretDetail);
            http.Response.Body = body;

            var logger = new RecordingLogger<TtsController>();
            IHostEnvironment? env = environmentName == null
                ? null
                : new FakeHostEnvironment { EnvironmentName = environmentName };

            var controller = new TtsController(sdk, new StreamSessionManager(), environment: env, logger: logger)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var request = new TtsBatchRequest
            {
                Items = new List<TtsBatchItemRequest> { new() { Id = "a", Text = "hello" } }
            };

            var result = await controller.PredictBatchStream(request);
            Assert.IsType<EmptyResult>(result);

            body.Position = 0;
            var lines = Encoding.UTF8.GetString(body.ToArray())
                .Split('\n', StringSplitOptions.RemoveEmptyEntries);
            var errorEvent = Assert.Single(lines.Select(l => JsonDocument.Parse(l).RootElement.Clone()),
                e => e.GetProperty("type").GetString() == "error");
            var errorMessage = errorEvent.GetProperty("error").GetString();

            Assert.NotNull(errorMessage);
            if (expectRawMessage)
            {
                Assert.Contains(secretDetail, errorMessage);
            }
            else
            {
                Assert.Equal("An internal server error occurred.", errorMessage);
                Assert.DoesNotContain(secretDetail, errorMessage);
            }

            Assert.Contains(logger.Entries, e => e.Level == LogLevel.Error && e.Exception?.Message == secretDetail);
        }

        private sealed class ModelAwareDelayedFakeEngine : ITtsEngine
        {
            private readonly int _delayMs;
            public int SamplingRate { get; }

            public ModelAwareDelayedFakeEngine(int samplingRate, int delayMs = 15)
            {
                SamplingRate = samplingRate;
                _delayMs = delayMs;
            }

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public async Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                await Task.Delay(_delayMs).ConfigureAwait(false);
                return new TtsResult
                {
                    Audio = new float[32],
                    TokenCount = 1,
                    SampleRate = SamplingRate
                };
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

        [Fact]
        public async Task PredictBatchStream_MixedModels_MaxLoadedModelsOne_StreamsAllItemsWithoutEvictionErrors()
        {
            using var res = new TempResources();
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 2,
                MaxBatchConcurrency = 4,
                MaxLoadedModels = 1,
                Avatars = new List<Avatar>
                {
                    new() { Id = "default" },
                    new() { Id = "m1", ModelId = "model1" },
                    new() { Id = "m2", ModelId = "model2" },
                }
            };

            using var sdk = new AstraTtsSdk(config, cfg => new ModelAwareDelayedFakeEngine(
                cfg.RuntimeModelId switch
                {
                    "model1" => 24000,
                    "model2" => 48000,
                    _ => 32000
                }));

            var http = new DefaultHttpContext();
            var body = new MemoryStream();
            http.Response.Body = body;
            var controller = new TtsController(sdk, new StreamSessionManager())
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var request = new TtsBatchRequest
            {
                Items = new List<TtsBatchItemRequest>
                {
                    new() { Id = "d1", Text = "def-short", AvatarId = "default" },
                    new() { Id = "a1", Text = "m1-short", AvatarId = "m1" },
                    new() { Id = "b1", Text = "m2-short", AvatarId = "m2" },
                    new() { Id = "a2", Text = "m1-much-longer-text", AvatarId = "m1" },
                    new() { Id = "d2", Text = "def-much-longer-text", AvatarId = "default" },
                    new() { Id = "b2", Text = "m2-much-longer-text", AvatarId = "m2" },
                }
            };

            var result = await controller.PredictBatchStream(request);
            Assert.IsType<EmptyResult>(result);
            Assert.Equal("application/x-ndjson; charset=utf-8", http.Response.ContentType);

            body.Position = 0;
            var events = Encoding.UTF8.GetString(body.ToArray())
                .Split('\n', StringSplitOptions.RemoveEmptyEntries)
                .Select(l => JsonDocument.Parse(l).RootElement.Clone())
                .ToList();

            Assert.Equal("start", events[0].GetProperty("type").GetString());
            Assert.Equal(6, events[0].GetProperty("count").GetInt32());

            var itemEvents = events
                .Where(e => e.GetProperty("type").GetString() == "item")
                .ToDictionary(e => e.GetProperty("index").GetInt32());
            Assert.Equal(6, itemEvents.Count);
            Assert.All(itemEvents.Values, e => Assert.True(e.GetProperty("success").GetBoolean(), e.GetRawText()));

            Assert.Equal("d1", itemEvents[0].GetProperty("id").GetString());
            Assert.Equal(32000, itemEvents[0].GetProperty("sampleRate").GetInt32());
            Assert.Equal("a1", itemEvents[1].GetProperty("id").GetString());
            Assert.Equal(24000, itemEvents[1].GetProperty("sampleRate").GetInt32());
            Assert.Equal("b1", itemEvents[2].GetProperty("id").GetString());
            Assert.Equal(48000, itemEvents[2].GetProperty("sampleRate").GetInt32());
            Assert.Equal("a2", itemEvents[3].GetProperty("id").GetString());
            Assert.Equal(24000, itemEvents[3].GetProperty("sampleRate").GetInt32());
            Assert.Equal("d2", itemEvents[4].GetProperty("id").GetString());
            Assert.Equal(32000, itemEvents[4].GetProperty("sampleRate").GetInt32());
            Assert.Equal("b2", itemEvents[5].GetProperty("id").GetString());
            Assert.Equal(48000, itemEvents[5].GetProperty("sampleRate").GetInt32());

            var done = events[^1];
            Assert.Equal("done", done.GetProperty("type").GetString());
            Assert.Equal(6, done.GetProperty("count").GetInt32());
            Assert.Equal(6, done.GetProperty("succeeded").GetInt32());
            Assert.Equal(0, done.GetProperty("failed").GetInt32());
            Assert.Single(sdk.GetModelPools());
        }
    }
}

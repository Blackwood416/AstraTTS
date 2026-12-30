using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class OpenAIAudioStreamingTests
    {
        private static readonly TimeSpan StreamWaitTimeout = TimeSpan.FromSeconds(30);

        private sealed class TempResources : IDisposable
        {
            public string Root { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-openai-stream-tests-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "default"));
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
                }
                catch { /* best effort */ }
            }
        }

        private sealed class StreamingFakeEngine : ITtsEngine
        {
            private readonly Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>> _streamFactory;
            public int SamplingRate { get; }

            public StreamingFakeEngine(
                int samplingRate,
                Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>> streamFactory)
            {
                SamplingRate = samplingRate;
                _streamFactory = streamFactory;
            }

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options) =>
                throw new InvalidOperationException("OpenAIAudioController should use PredictStreamAsync, not PredictAsync.");

            public IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                CancellationToken cancellationToken = default) =>
                _streamFactory(text, options, cancellationToken);

            public void Dispose() { }
        }

        /// <summary>
        /// Captures response body writes and signals when bytes are flushed so tests can verify
        /// incremental streaming before subsequent synthesis chunks are produced.
        /// </summary>
        private sealed class SignalingResponseStream : Stream
        {
            private readonly MemoryStream _inner = new();
            private readonly object _gate = new();
            private readonly Action<int>? _onFlush;

            public int FlushCount { get; private set; }

            public SignalingResponseStream(Action<int>? onFlush = null)
            {
                _onFlush = onFlush;
            }

            public byte[] GetWrittenBytes()
            {
                lock (_gate) return _inner.ToArray();
            }

            public override bool CanRead => false;
            public override bool CanSeek => false;
            public override bool CanWrite => true;
            public override long Length { get { lock (_gate) return _inner.Length; } }
            public override long Position { get => Length; set => throw new NotSupportedException(); }

            public override void Flush()
            {
                int len;
                lock (_gate)
                {
                    FlushCount++;
                    len = (int)_inner.Length;
                }
                _onFlush?.Invoke(len);
            }

            public override Task FlushAsync(CancellationToken cancellationToken)
            {
                Flush();
                return Task.CompletedTask;
            }

            public override void Write(byte[] buffer, int offset, int count)
            {
                lock (_gate) _inner.Write(buffer, offset, count);
            }

            public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
            {
                lock (_gate) _inner.Write(buffer.Span);
                return ValueTask.CompletedTask;
            }

            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();
        }

        private sealed class TrackingResponseBodyFeature : IHttpResponseBodyFeature
        {
            public Stream Stream { get; }
            public System.IO.Pipelines.PipeWriter Writer => throw new NotSupportedException();
            public bool BufferingDisabled { get; private set; }

            public TrackingResponseBodyFeature(Stream stream)
            {
                Stream = stream;
            }

            public void DisableBuffering() => BufferingDisabled = true;
            public Task StartAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
            public Task SendFileAsync(string path, long offset, long? count, CancellationToken cancellationToken = default) => Task.CompletedTask;
            public Task CompleteAsync() => Task.CompletedTask;
        }

        private static async Task<(OpenAIAudioController Controller, AstraTtsSdk Sdk, TempResources Resources, DefaultHttpContext Http, SignalingResponseStream Body, TrackingResponseBodyFeature BodyFeature)>
            CreateStreamingControllerAsync(
                int sampleRate,
                Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>> streamFactory,
                Action<int>? onFlush = null,
                FfmpegProcessLimiter? limiter = null,
                Func<int, string, ProcessStartInfo>? ffmpegFactory = null,
                CancellationToken requestAborted = default)
        {
            var res = new TempResources();
            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new() { Id = "default", Name = "Default" } }
            };
            var sdk = new AstraTtsSdk(cfg, _ => new StreamingFakeEngine(sampleRate, streamFactory));
            await sdk.InitializeAsync();

            var body = new SignalingResponseStream(onFlush);
            var bodyFeature = new TrackingResponseBodyFeature(body);
            var http = new DefaultHttpContext { RequestAborted = requestAborted };
            http.Response.Body = body;
            http.Features.Set<IHttpResponseBodyFeature>(bodyFeature);

            var controller = new OpenAIAudioController(
                sdk,
                NullLogger<OpenAIAudioController>.Instance,
                limiter,
                ffmpegFactory)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            return (controller, sdk, res, http, body, bodyFeature);
        }

        private static List<(string Type, string? AudioBase64)> ParseSseEvents(string sseText)
        {
            var events = new List<(string Type, string? AudioBase64)>();
            var blocks = sseText.Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
            foreach (var block in blocks)
            {
                Assert.StartsWith("data: ", block);
                string json = block["data: ".Length..];
                using var doc = JsonDocument.Parse(json);
                string type = doc.RootElement.GetProperty("type").GetString()!;
                string? audio = doc.RootElement.TryGetProperty("audio", out var audioProp)
                    ? audioProp.GetString()
                    : null;
                events.Add((type, audio));
            }
            return events;
        }

        // ---- StreamingResampler24k tests ----

        [Fact]
        public void StreamingResampler24k_PassThroughAt24kHz_ReturnsExactSamples()
        {
            var resampler = new StreamingResampler24k(24000);
            float[] input = { -1.0f, -0.25f, 0.0f, 0.5f, 1.0f };

            float[] output = resampler.Process(input);
            float[] tail = resampler.Flush();

            Assert.Equal(input, output);
            Assert.Empty(tail);
        }

        [Theory]
        [InlineData(48000, 4800, 320)]  // V5 48 kHz -> 24 kHz in 15 chunks
        [InlineData(32000, 3200, 256)]  // V2 32 kHz -> 24 kHz in 13 chunks
        [InlineData(16000, 1600, 160)]  // Upsampling 16 kHz -> 24 kHz in 10 chunks
        public void StreamingResampler24k_ChunkedVsOneShot_MatchesContinuouslyWithoutClicks(
            int sourceRate,
            int totalSamples,
            int chunkSize)
        {
            // Generate a smooth 440 Hz sine wave
            var fullInput = new float[totalSamples];
            for (int i = 0; i < totalSamples; i++)
                fullInput[i] = MathF.Sin(2f * MathF.PI * 440f * i / sourceRate) * 0.6f;

            // One-shot resample
            var oneShot = new StreamingResampler24k(sourceRate);
            var oneShotOut = new List<float>();
            oneShotOut.AddRange(oneShot.Process(fullInput));
            oneShotOut.AddRange(oneShot.Flush());

            // Chunked resample
            var chunked = new StreamingResampler24k(sourceRate);
            var chunkedOut = new List<float>();
            for (int offset = 0; offset < totalSamples; offset += chunkSize)
            {
                int len = Math.Min(chunkSize, totalSamples - offset);
                chunkedOut.AddRange(chunked.Process(fullInput.AsSpan(offset, len)));
            }
            chunkedOut.AddRange(chunked.Flush());

            int expectedSamples = (int)Math.Round(totalSamples * 24000.0 / sourceRate);
            Assert.Equal(expectedSamples, oneShotOut.Count);
            Assert.Equal(expectedSamples, chunkedOut.Count);

            // Chunked output must match one-shot sample-for-sample (zero boundary clicks)
            float maxDiff = 0f;
            for (int i = 0; i < expectedSamples; i++)
            {
                float diff = MathF.Abs(oneShotOut[i] - chunkedOut[i]);
                if (diff > maxDiff) maxDiff = diff;
            }
            Assert.True(maxDiff < 1e-4f, $"Chunked resampling diverged from one-shot by {maxDiff}");

            // Verify smooth sample-to-sample derivative (no clicks at chunk boundaries)
            float maxStep = 0f;
            for (int i = 1; i < chunkedOut.Count; i++)
            {
                float step = MathF.Abs(chunkedOut[i] - chunkedOut[i - 1]);
                if (step > maxStep) maxStep = step;
            }
            // Max theoretical step of 0.6 * sin(2*pi*440*t) at 24 kHz is ~0.07
            Assert.True(maxStep < 0.15f, $"Unexpected discontinuity/click detected: maxStep={maxStep}");
        }

        [Fact]
        public void StreamingResampler24k_EmptyInputAndFlush_ReturnsEmpty()
        {
            var resampler = new StreamingResampler24k(48000);
            Assert.Empty(resampler.Process(ReadOnlySpan<float>.Empty));
            Assert.Empty(resampler.Flush());
        }

        // ---- stream_format validation tests ----

        [Theory]
        [InlineData("json")]
        [InlineData("binary")]
        [InlineData("websocket")]
        public async Task Speech_InvalidStreamFormat_Returns400OpenAIError(string invalidStreamFormat)
        {
            static async IAsyncEnumerable<float[]> EmptyStream([EnumeratorCancellation] CancellationToken ct)
            {
                await Task.CompletedTask;
                yield break;
            }

            var (controller, sdk, res, _, _, _) = await CreateStreamingControllerAsync(24000, (_, _, ct) => EmptyStream(ct));
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = "pcm",
                StreamFormat = invalidStreamFormat
            }));

            Assert.Equal(StatusCodes.Status400BadRequest, result.StatusCode);
            using var doc = JsonDocument.Parse(JsonSerializer.Serialize(result.Value));
            var error = doc.RootElement.GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("stream_format", error.GetProperty("param").GetString());
        }

        // ---- Incremental native streaming tests (PCM & WAV) ----

        [Fact]
        public async Task Speech_Pcm_StreamsFirstChunkBeforeSecondChunkCompletes()
        {
            var firstChunkFlushed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var allowSecondChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            async IAsyncEnumerable<float[]> TwoChunkStream([EnumeratorCancellation] CancellationToken ct)
            {
                yield return new float[] { 0.25f, -0.25f, 0.5f, -0.5f };
                await allowSecondChunk.Task.WaitAsync(ct);
                yield return new float[] { 1.0f, -1.0f };
            }

            var (controller, sdk, res, http, body, bodyFeature) = await CreateStreamingControllerAsync(
                24000,
                (_, _, ct) => TwoChunkStream(ct),
                onFlush: len =>
                {
                    if (len >= 8) firstChunkFlushed.TrySetResult();
                });
            using var _1 = sdk;
            using var _2 = res;

            var speechTask = controller.Speech(new OpenAISpeechRequest
            {
                Input = "first sentence. second sentence.",
                ResponseFormat = "pcm",
                StreamFormat = "audio"
            });

            // Chunk 1 must be flushed BEFORE we release chunk 2
            await firstChunkFlushed.Task.WaitAsync(StreamWaitTimeout);
            Assert.False(speechTask.IsCompleted);
            Assert.True(bodyFeature.BufferingDisabled);
            Assert.Equal("audio/pcm", http.Response.ContentType);
            Assert.Equal(8, body.GetWrittenBytes().Length);

            allowSecondChunk.SetResult();
            Assert.IsType<EmptyResult>(await speechTask.WaitAsync(StreamWaitTimeout));

            byte[] allBytes = body.GetWrittenBytes();
            Assert.Equal(12, allBytes.Length);
        }

        [Fact]
        public async Task Speech_Wav_EmitsStreamingRiffHeaderAndResamplesMultiChunkAudio()
        {
            var chunk1 = Enumerable.Range(0, 480).Select(i => MathF.Sin(2f * MathF.PI * 440f * i / 48000f) * 0.5f).ToArray();
            var chunk2 = Enumerable.Range(480, 480).Select(i => MathF.Sin(2f * MathF.PI * 440f * i / 48000f) * 0.5f).ToArray();

            async IAsyncEnumerable<float[]> TwoChunk48k([EnumeratorCancellation] CancellationToken ct)
            {
                await Task.Yield();
                yield return chunk1;
                yield return chunk2;
            }

            var (controller, sdk, res, http, body, bodyFeature) = await CreateStreamingControllerAsync(
                48000,
                (_, _, ct) => TwoChunk48k(ct));
            using var _1 = sdk;
            using var _2 = res;

            Assert.IsType<EmptyResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "streaming wav test",
                ResponseFormat = "wav"
            }));

            Assert.True(bodyFeature.BufferingDisabled);
            Assert.Equal("audio/wav", http.Response.ContentType);

            byte[] bytes = body.GetWrittenBytes();
            // 44-byte header + 480 samples (960 bytes) from 960 samples @ 48 kHz -> 24 kHz
            Assert.Equal(44 + 480 * 2, bytes.Length);
            Assert.Equal("RIFF", Encoding.ASCII.GetString(bytes, 0, 4));
            Assert.Equal(0xFFFFFFFFu, BitConverter.ToUInt32(bytes, 4));
            Assert.Equal("WAVE", Encoding.ASCII.GetString(bytes, 8, 4));
            Assert.Equal(24000, BitConverter.ToInt32(bytes, 24));
            Assert.Equal("data", Encoding.ASCII.GetString(bytes, 36, 4));
            Assert.Equal(0xFFFFFFFFu, BitConverter.ToUInt32(bytes, 40));
        }

        // ---- Concurrent ffmpeg streaming pipe tests ----

        [Theory]
        [InlineData("mp3", "audio/mpeg")]
        [InlineData("opus", "audio/ogg")]
        [InlineData("aac", "audio/aac")]
        [InlineData("flac", "audio/flac")]
        public async Task Speech_FfmpegFormats_StreamIncrementallyWhileStdinIsStillOpen(string format, string expectedContentType)
        {
            var firstOutputFlushed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var allowSecondChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            async IAsyncEnumerable<float[]> TwoChunkStream([EnumeratorCancellation] CancellationToken ct)
            {
                yield return new float[256];
                await allowSecondChunk.Task.WaitAsync(ct);
                yield return new float[256];
            }

            // Streaming pass-through process that immediately echoes stdin chunks to stdout without waiting for EOF.
            static ProcessStartInfo CreateStreamingEchoProcess(int sampleRate, string fmt)
            {
                if (OperatingSystem.IsWindows())
                {
                    return new ProcessStartInfo
                    {
                        FileName = "powershell.exe",
                        ArgumentList =
                        {
                            "-NoProfile", "-Command",
                            "$in = [Console]::OpenStandardInput(); $out = [Console]::OpenStandardOutput(); " +
                            "$buf = New-Object byte[] 1024; " +
                            "while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) { $out.Write($buf, 0, $n); $out.Flush() }"
                        },
                        RedirectStandardInput = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                }

                return new ProcessStartInfo
                {
                    FileName = "/bin/cat",
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
            }

            using var limiter = new FfmpegProcessLimiter(2);
            var (controller, sdk, res, http, body, bodyFeature) = await CreateStreamingControllerAsync(
                24000,
                (_, _, ct) => TwoChunkStream(ct),
                onFlush: len =>
                {
                    if (len >= 256 * 4) firstOutputFlushed.TrySetResult();
                },
                limiter: limiter,
                ffmpegFactory: CreateStreamingEchoProcess);
            using var _1 = sdk;
            using var _2 = res;

            var speechTask = controller.Speech(new OpenAISpeechRequest
            {
                Input = "stream through ffmpeg pipe",
                ResponseFormat = format
            });

            // First encoded bytes must arrive BEFORE chunk 2 is released
            await firstOutputFlushed.Task.WaitAsync(StreamWaitTimeout);
            Assert.False(speechTask.IsCompleted);
            Assert.True(bodyFeature.BufferingDisabled);
            Assert.Equal(expectedContentType, http.Response.ContentType);

            allowSecondChunk.SetResult();
            Assert.IsType<EmptyResult>(await speechTask.WaitAsync(StreamWaitTimeout));

            // 512 float32 samples echoed = 2048 bytes
            Assert.Equal(512 * 4, body.GetWrittenBytes().Length);
            Assert.Equal(0, limiter.ActiveCount);
        }

        // ---- SSE framing tests ----

        [Fact]
        public async Task Speech_SseWithPcm_EmitsIncrementalDeltasAndDoneEvent()
        {
            var firstDeltaFlushed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var allowSecondChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            async IAsyncEnumerable<float[]> TwoChunkStream([EnumeratorCancellation] CancellationToken ct)
            {
                yield return new float[] { 0.0f, 1.0f };
                await allowSecondChunk.Task.WaitAsync(ct);
                yield return new float[] { -1.0f, 0.5f };
            }

            var (controller, sdk, res, http, body, bodyFeature) = await CreateStreamingControllerAsync(
                24000,
                (_, _, ct) => TwoChunkStream(ct),
                onFlush: len =>
                {
                    if (len > 0) firstDeltaFlushed.TrySetResult();
                });
            using var _1 = sdk;
            using var _2 = res;

            var speechTask = controller.Speech(new OpenAISpeechRequest
            {
                Input = "sse pcm test",
                ResponseFormat = "pcm",
                StreamFormat = "sse"
            });

            await firstDeltaFlushed.Task.WaitAsync(StreamWaitTimeout);
            Assert.False(speechTask.IsCompleted);
            Assert.True(bodyFeature.BufferingDisabled);
            Assert.Equal("text/event-stream", http.Response.ContentType);

            allowSecondChunk.SetResult();
            Assert.IsType<EmptyResult>(await speechTask.WaitAsync(StreamWaitTimeout));

            string sseText = Encoding.UTF8.GetString(body.GetWrittenBytes());
            var events = ParseSseEvents(sseText);

            Assert.Equal(3, events.Count);
            Assert.Equal("speech.audio.delta", events[0].Type);
            Assert.Equal("speech.audio.delta", events[1].Type);
            Assert.Equal("speech.audio.done", events[2].Type);
            Assert.Null(events[2].AudioBase64);

            byte[] decodedAll = Convert.FromBase64String(events[0].AudioBase64!)
                .Concat(Convert.FromBase64String(events[1].AudioBase64!))
                .ToArray();
            Assert.Equal(8, decodedAll.Length);
            Assert.Equal((short)0, BitConverter.ToInt16(decodedAll, 0));
            Assert.Equal((short)32767, BitConverter.ToInt16(decodedAll, 2));
            Assert.Equal((short)-32767, BitConverter.ToInt16(decodedAll, 4));
            Assert.Equal((short)16384, BitConverter.ToInt16(decodedAll, 6));
        }

        [Fact]
        public async Task Speech_SseWithWav_EmitsValidWavAcrossDeltasAndDoneEvent()
        {
            async IAsyncEnumerable<float[]> SingleChunk([EnumeratorCancellation] CancellationToken ct)
            {
                await Task.Yield();
                yield return new float[] { 0.0f, 0.5f, -0.5f };
            }

            var (controller, sdk, res, http, body, _) = await CreateStreamingControllerAsync(
                24000,
                (_, _, ct) => SingleChunk(ct));
            using var _1 = sdk;
            using var _2 = res;

            Assert.IsType<EmptyResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "sse wav test",
                ResponseFormat = "wav",
                StreamFormat = "SSE"
            }));

            Assert.Equal("text/event-stream", http.Response.ContentType);
            var events = ParseSseEvents(Encoding.UTF8.GetString(body.GetWrittenBytes()));
            Assert.True(events.Count >= 2);
            Assert.Equal("speech.audio.done", events[^1].Type);

            byte[] combined = events
                .Where(e => e.Type == "speech.audio.delta")
                .SelectMany(e => Convert.FromBase64String(e.AudioBase64!))
                .ToArray();

            Assert.Equal(44 + 6, combined.Length);
            Assert.Equal("RIFF", Encoding.ASCII.GetString(combined, 0, 4));
            Assert.Equal(0xFFFFFFFFu, BitConverter.ToUInt32(combined, 4));
        }

        [Fact]
        public async Task Speech_SseWithFfmpegFormat_EmitsEncodedDeltasAndDoneEvent()
        {
            async IAsyncEnumerable<float[]> SingleChunk([EnumeratorCancellation] CancellationToken ct)
            {
                await Task.Yield();
                yield return new float[] { 0.1f, 0.2f, 0.3f, 0.4f };
            }

            static ProcessStartInfo CreateFakeMp3Encoder(int sampleRate, string fmt)
            {
                if (OperatingSystem.IsWindows())
                {
                    return new ProcessStartInfo
                    {
                        FileName = "cmd.exe",
                        Arguments = "/c \"echo ID3CHUNK\"",
                        RedirectStandardInput = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                }

                return new ProcessStartInfo
                {
                    FileName = "/bin/sh",
                    ArgumentList = { "-c", "cat >/dev/null; printf 'ID3CHUNK'" },
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
            }

            var (controller, sdk, res, http, body, _) = await CreateStreamingControllerAsync(
                24000,
                (_, _, ct) => SingleChunk(ct),
                ffmpegFactory: CreateFakeMp3Encoder);
            using var _1 = sdk;
            using var _2 = res;

            Assert.IsType<EmptyResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "sse mp3 test",
                ResponseFormat = "mp3",
                StreamFormat = "sse"
            }));

            Assert.Equal("text/event-stream", http.Response.ContentType);
            var events = ParseSseEvents(Encoding.UTF8.GetString(body.GetWrittenBytes()));
            Assert.True(events.Count >= 2);
            Assert.Equal("speech.audio.done", events[^1].Type);

            byte[] decoded = events
                .Where(e => e.Type == "speech.audio.delta")
                .SelectMany(e => Convert.FromBase64String(e.AudioBase64!))
                .ToArray();
            Assert.Contains("ID3CHUNK", Encoding.ASCII.GetString(decoded));
        }

        // ---- Mid-stream cancellation tests ----

        [Fact]
        public async Task Speech_ClientCancellationMidStream_TerminatesPredictStreamAndKillsFfmpegWithZeroLeakedSlots()
        {
            var firstOutputFlushed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var waitingForSecondChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var streamCanceled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            using var abortCts = new CancellationTokenSource();

            async IAsyncEnumerable<float[]> SlowSecondChunkStream([EnumeratorCancellation] CancellationToken ct)
            {
                yield return new float[128];
                try
                {
                    waitingForSecondChunk.TrySetResult();
                    await Task.Delay(Timeout.Infinite, ct);
                }
                finally
                {
                    if (ct.IsCancellationRequested)
                        streamCanceled.TrySetResult();
                }
            }

            using var res = new TempResources();
            string pidFile = Path.Combine(res.Root, "midstream_ffmpeg.pid");

            ProcessStartInfo CreateMidStreamFfmpeg(int sampleRate, string fmt)
            {
                if (OperatingSystem.IsWindows())
                {
                    return new ProcessStartInfo
                    {
                        FileName = "powershell.exe",
                        ArgumentList =
                        {
                            "-NoProfile", "-Command",
                            $"$PID | Set-Content -Path '{pidFile}'; " +
                            "$out = [Console]::OpenStandardOutput(); " +
                            "$b = [System.Text.Encoding]::ASCII.GetBytes('CHUNK1'); " +
                            "$out.Write($b, 0, $b.Length); $out.Flush(); " +
                            "Start-Sleep -Seconds 30"
                        },
                        RedirectStandardInput = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                }

                return new ProcessStartInfo
                {
                    FileName = "/bin/sh",
                    ArgumentList = { "-c", $"echo $$ > '{pidFile}'; printf 'CHUNK1'; exec sleep 30" },
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
            }

            var cfg = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                MaxConcurrentFfmpeg = 2,
                Avatars = new List<Avatar> { new() { Id = "default", Name = "Default" } }
            };
            using var sdk = new AstraTtsSdk(cfg, _ => new StreamingFakeEngine(24000, (_, _, ct) => SlowSecondChunkStream(ct)));
            await sdk.InitializeAsync();
            using var limiter = new FfmpegProcessLimiter(2);

            var body = new SignalingResponseStream(len =>
            {
                if (len > 0) firstOutputFlushed.TrySetResult();
            });
            var http = new DefaultHttpContext { RequestAborted = abortCts.Token };
            http.Response.Body = body;

            var controller = new OpenAIAudioController(
                sdk,
                NullLogger<OpenAIAudioController>.Instance,
                limiter,
                CreateMidStreamFfmpeg)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            var speechTask = controller.Speech(new OpenAISpeechRequest
            {
                Input = "cancel mid stream",
                ResponseFormat = "mp3",
                StreamFormat = "sse"
            });

            // Wait until first SSE delta has already been flushed to the client and the writer
            // task has resumed PredictStreamAsync past chunk 1 into the second-chunk wait.
            await firstOutputFlushed.Task.WaitAsync(StreamWaitTimeout);
            await waitingForSecondChunk.Task.WaitAsync(StreamWaitTimeout);

            // Read child PID
            int childPid = -1;
            var deadline = DateTime.UtcNow.Add(StreamWaitTimeout);
            while (DateTime.UtcNow < deadline)
            {
                if (File.Exists(pidFile) && int.TryParse((await File.ReadAllTextAsync(pidFile)).Trim(), out childPid) && childPid > 0)
                    break;
                await Task.Delay(10);
            }
            Assert.True(childPid > 0);

            // Cancel mid-stream
            abortCts.Cancel();

            Assert.IsType<EmptyResult>(await speechTask.WaitAsync(StreamWaitTimeout));
            await streamCanceled.Task.WaitAsync(StreamWaitTimeout);
            Assert.Equal(0, limiter.ActiveCount);
            Assert.Equal(0, sdk.ActiveLeases);

            // Verify child process exited
            bool exited = false;
            var exitDeadline = DateTime.UtcNow.Add(StreamWaitTimeout);
            while (DateTime.UtcNow < exitDeadline)
            {
                try
                {
                    using var p = Process.GetProcessById(childPid);
                    if (p.HasExited) { exited = true; break; }
                }
                catch (ArgumentException)
                {
                    exited = true;
                    break;
                }
                await Task.Delay(20);
            }
            Assert.True(exited, $"ffmpeg child process {childPid} should be terminated on mid-stream cancellation");

            // Must NOT have emitted speech.audio.done after cancellation
            string sseText = Encoding.UTF8.GetString(body.GetWrittenBytes());
            Assert.Contains("speech.audio.delta", sseText);
            Assert.DoesNotContain("speech.audio.done", sseText);
        }
    }
}

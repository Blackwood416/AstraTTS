using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Serialization;
using AstraTTS.Core.Core;
using AstraTTS.Core.Utils;
using AstraTTS.Web.Configuration;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;

namespace AstraTTS.Web.Controllers
{
    public sealed class OpenAISpeechRequest
    {
        /// <summary>模型名（OpenAI 兼容字段；AstraTTS 接受任意非空值，默认 astra-tts）。</summary>
        public string? Model { get; set; }

        /// <summary>待合成文本。</summary>
        public string? Input { get; set; }

        /// <summary>音色：优先匹配配置中的 Avatar.Id；标准 OpenAI voice 名映射到默认音色。</summary>
        public string? Voice { get; set; }

        /// <summary>mp3（默认）| opus | aac | flac | wav | pcm。</summary>
        [JsonPropertyName("response_format")]
        public string? ResponseFormat { get; set; }

        /// <summary>语速 0.25–4.0（引擎实际支持 0.5–2.0，越界会 clamp）。</summary>
        public float? Speed { get; set; }

        /// <summary>OpenAI 兼容字段，当前忽略。</summary>
        public string? Instructions { get; set; }

        [JsonPropertyName("stream_format")]
        public string? StreamFormat { get; set; }
    }

    /// <summary>
    /// OpenAI Audio API 兼容端点：POST /v1/audio/speech、GET /v1/models 与 GET /v1/models/{model}。
    /// 便于现有 OpenAI SDK / 客户端直接接入 AstraTTS V2 引擎。
    /// </summary>
    [ApiController]
    [Route("v1")]
    [OpenAIApiKey]
    public class OpenAIAudioController : ControllerBase
    {
        internal static readonly TimeSpan DefaultFfmpegTimeout = TimeSpan.FromSeconds(120);

        private readonly AstraTtsSdk _sdk;
        private readonly ILogger<OpenAIAudioController> _logger;
        private readonly FfmpegProcessLimiter _ffmpegLimiter;
        private readonly Func<int, string, ProcessStartInfo>? _ffmpegProcessStartInfoFactory;
        private readonly IHostEnvironment? _environment;
        private readonly ShutdownCoordinator? _shutdownCoordinator;

        private static readonly ConditionalWeakTable<AstraTtsSdk, FfmpegProcessLimiter> FallbackLimiters = new();

        internal TimeSpan FfmpegTimeout { get; set; } = DefaultFfmpegTimeout;
        internal Func<string?> FfmpegLocator { get; set; } = FindFfmpeg;

        private static readonly HashSet<string> StandardVoices = new(StringComparer.OrdinalIgnoreCase)
        {
            "alloy", "echo", "fable", "onyx", "nova", "shimmer", "ash", "sage", "coral"
        };

        public OpenAIAudioController(
            AstraTtsSdk sdk,
            ILogger<OpenAIAudioController> logger,
            FfmpegProcessLimiter? ffmpegLimiter = null,
            ShutdownCoordinator? shutdownCoordinator = null,
            IHostEnvironment? environment = null)
            : this(sdk, logger, ffmpegLimiter, null, null, shutdownCoordinator, environment)
        {
        }

        internal OpenAIAudioController(
            AstraTtsSdk sdk,
            ILogger<OpenAIAudioController> logger,
            FfmpegProcessLimiter? ffmpegLimiter,
            Func<int, string, ProcessStartInfo>? ffmpegProcessStartInfoFactory,
            ShutdownCoordinator? shutdownCoordinator = null,
            IHostEnvironment? environment = null)
            : this(sdk, logger, ffmpegLimiter, ffmpegProcessStartInfoFactory, null, shutdownCoordinator, environment)
        {
        }

        internal OpenAIAudioController(
            AstraTtsSdk sdk,
            ILogger<OpenAIAudioController> logger,
            Func<string?>? findFfmpeg,
            IHostEnvironment? environment = null,
            ShutdownCoordinator? shutdownCoordinator = null)
            : this(sdk, logger, null, null, findFfmpeg, shutdownCoordinator, environment)
        {
        }

        private OpenAIAudioController(
            AstraTtsSdk sdk,
            ILogger<OpenAIAudioController> logger,
            FfmpegProcessLimiter? ffmpegLimiter,
            Func<int, string, ProcessStartInfo>? ffmpegProcessStartInfoFactory,
            Func<string?>? findFfmpeg,
            ShutdownCoordinator? shutdownCoordinator,
            IHostEnvironment? environment)
        {
            _sdk = sdk;
            _logger = logger;
            _ffmpegLimiter = ffmpegLimiter ?? FallbackLimiters.GetValue(sdk, s => new FfmpegProcessLimiter(s));
            _ffmpegProcessStartInfoFactory = ffmpegProcessStartInfoFactory;
            _environment = environment;
            FfmpegLocator = findFfmpeg ?? FindFfmpeg;
            _shutdownCoordinator = shutdownCoordinator;
        }

        private const string CanonicalModelId = "astra-tts";

        private static readonly object CanonicalModel = new
        {
            id = CanonicalModelId,
            @object = "model",
            created = 0,
            owned_by = "astratts"
        };

        [HttpGet("models")]
        public IActionResult ListModels()
        {
            return Ok(new
            {
                @object = "list",
                data = new[]
                {
                    CanonicalModel
                }
            });
        }


        private static readonly byte[] SseDoneEventBytes = Encoding.UTF8.GetBytes("data: {\"type\":\"speech.audio.done\"}\n\n");

        [HttpGet("models/{model}")]
        public IActionResult GetModel(string model)
        {
            if (string.Equals(model, CanonicalModelId, StringComparison.Ordinal))
            {
                return Ok(CanonicalModel);
            }

            return OpenAIError(
                StatusCodes.Status404NotFound,
                $"The model '{model}' does not exist",
                OpenAIErrorResponses.InvalidRequestError,
                param: "model",
                code: "model_not_found");
        }


        [HttpPost("audio/speech")]
        [EnableRateLimiting(RateLimitingPolicyNames.Synthesis)]
        public async Task<IActionResult> Speech([FromBody] OpenAISpeechRequest? request)
        {
            if (request == null || string.IsNullOrWhiteSpace(request.Input))
                return OpenAIError(400, "input is required", "invalid_request_error", "input");
            if (request.Input.Length > 5000)
                return OpenAIError(400, "input is too long (max 5000 characters)", "invalid_request_error", "input");

            string format = string.IsNullOrWhiteSpace(request.ResponseFormat)
                ? "mp3"
                : request.ResponseFormat.Trim().ToLowerInvariant();
            if (format is not ("mp3" or "opus" or "aac" or "flac" or "wav" or "pcm"))
                return OpenAIError(400, "response_format must be one of mp3, opus, aac, flac, wav, pcm",
                    "invalid_request_error", "response_format");

            string streamFormat = string.IsNullOrWhiteSpace(request.StreamFormat)
                ? "audio"
                : request.StreamFormat.Trim().ToLowerInvariant();
            if (streamFormat is not ("audio" or "sse"))
                return OpenAIError(400, "stream_format must be one of audio, sse",
                    "invalid_request_error", "stream_format");
            bool isSse = streamFormat == "sse";

            float speed = request.Speed ?? 1.0f;
            if (!float.IsFinite(speed) || speed < 0.25f || speed > 4.0f)
                return OpenAIError(400, "speed must be between 0.25 and 4.0", "invalid_request_error", "speed");
            // 引擎支持 0.5–2.0；兼容 OpenAI 更宽范围时做 clamp。
            speed = Math.Clamp(speed, 0.5f, 2.0f);

            var cfg = _sdk.Config;
            string? avatarId = ResolveVoice(request.Voice, cfg);
            if (avatarId == null)
                return OpenAIError(400, $"unknown voice '{request.Voice}'", "invalid_request_error", "voice");

            bool isNativeFormat = format is "wav" or "pcm";
            string contentType = format switch
            {
                "wav" => "audio/wav",
                "pcm" => "audio/pcm",
                "mp3" => "audio/mpeg",
                "opus" => "audio/ogg",
                "aac" => "audio/aac",
                "flac" => "audio/flac",
                _ => "application/octet-stream"
            };

            ProcessStartInfo? ffmpegPsi = null;
            if (!isNativeFormat)
            {
                try
                {
                    _ffmpegLimiter.ThrowIfQueueFull();
                    ffmpegPsi = _ffmpegProcessStartInfoFactory != null
                        ? _ffmpegProcessStartInfoFactory(StreamingResampler24k.TargetSampleRate, format)
                        : BuildFfmpegStartInfo(StreamingResampler24k.TargetSampleRate, format, FfmpegLocator);
                }
                catch (TtsQueueFullException ex)
                {
                    if (Response.HasStarted) return new EmptyResult();
                    Response.Headers.RetryAfter = ex.RetryAfterSeconds.ToString(CultureInfo.InvariantCulture);
                    return OpenAIError(429, ex.Message, "rate_limit_error", null);
                }
                catch (FfmpegUnavailableException ex)
                {
                    _logger.LogError(ex, "[OpenAI Audio] ffmpeg unavailable for format {Format}", format);
                    return OpenAIError(500, ex.Message, OpenAIErrorResponses.ServerError, "response_format");

                }
            }

            var options = new TtsOptions
            {
                Speed = speed,
                AvatarId = avatarId,
                NoiseScale = cfg.NoiseScale,
                Temperature = cfg.Temperature,
                TopK = cfg.TopK,
                RepetitionPenalty = cfg.RepetitionPenalty,
                TopP = cfg.TopP,
                Languages = cfg.G2P.Languages != null ? new List<string>(cfg.G2P.Languages) : null
            };

            var drainExpired = _shutdownCoordinator?.DrainExpiredToken ?? CancellationToken.None;
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, drainExpired);
            var ct = linkedCts.Token;
            using var synthesisCts = CancellationTokenSource.CreateLinkedTokenSource(ct);

            var sw = Stopwatch.StartNew();
            bool headersWritten = false;
            bool ResponseStarted() => headersWritten || Response.HasStarted;

            void EnsureStreamingHeaders()
            {
                if (headersWritten) return;
                headersWritten = true;
                Response.Headers["X-Synthesis-Time"] = sw.Elapsed.TotalMilliseconds.ToString("F2", CultureInfo.InvariantCulture);
                Response.Headers["Cache-Control"] = "no-cache, no-transform";
                Response.Headers["X-Accel-Buffering"] = "no";
                if (isSse)
                {
                    Response.ContentType = "text/event-stream";
                }
                else
                {
                    Response.ContentType = contentType;
                    Response.Headers["Content-Disposition"] = $"inline; filename=\"speech.{format}\"";
                }
                HttpContext.Features.Get<IHttpResponseBodyFeature>()?.DisableBuffering();
            }

            async Task WriteOutputChunkAsync(ReadOnlyMemory<byte> chunk, CancellationToken token)
            {
                if (chunk.IsEmpty) return;
                EnsureStreamingHeaders();
                if (isSse)
                {
                    await WriteSseAudioDeltaAsync(Response.Body, chunk, token).ConfigureAwait(false);
                }
                else
                {
                    await Response.Body.WriteAsync(chunk, token).ConfigureAwait(false);
                    await Response.Body.FlushAsync(token).ConfigureAwait(false);
                }
            }

            try
            {
                // Acquire the ffmpeg slot before starting synthesis so queued ffmpeg requests do not
                // hold a scarce TTS engine lease while waiting for an encoder slot.
                using IDisposable? ffmpegSlot = isNativeFormat
                    ? null
                    : await _ffmpegLimiter.AcquireAsync(_sdk.Config.QueueTimeoutMs, ct).ConfigureAwait(false);

                int sourceRate = await _sdk.GetSamplingRateAsync(avatarId, ct).ConfigureAwait(false);
                if (sourceRate <= 0)
                    sourceRate = _sdk.SamplingRate;
                if (sourceRate <= 0)
                    sourceRate = StreamingResampler24k.TargetSampleRate;

                var resampler = new StreamingResampler24k(sourceRate);
                var stream = _sdk.PredictStreamAsync(request.Input, options, avatarId, null, synthesisCts.Token);
                await using var enumerator = stream.GetAsyncEnumerator(synthesisCts.Token);

                // Advance until the first non-empty resampled chunk (or end-of-stream) before
                // committing HTTP 200 streaming headers, so pre-stream errors return JSON envelopes.
                float[]? firstChunk24k = null;
                bool streamHasMore = false;
                while (await enumerator.MoveNextAsync().ConfigureAwait(false))
                {
                    var current = enumerator.Current;
                    if (current == null || current.Length == 0)
                        continue;

                    var resampled = resampler.Process(current);
                    if (resampled.Length > 0)
                    {
                        firstChunk24k = resampled;
                        streamHasMore = true;
                        break;
                    }
                }

                if (firstChunk24k == null)
                {
                    var flushed = resampler.Flush();
                    if (flushed.Length > 0)
                        firstChunk24k = flushed;
                }

                if (isNativeFormat)
                {
                    EnsureStreamingHeaders();

                    if (format == "wav")
                    {
                        var wavHeader = BuildStreamingWavHeader(StreamingResampler24k.TargetSampleRate);
                        await WriteOutputChunkAsync(wavHeader, ct).ConfigureAwait(false);
                    }

                    if (firstChunk24k != null && firstChunk24k.Length > 0)
                    {
                        await WriteOutputChunkAsync(FloatToPcm16(firstChunk24k), ct).ConfigureAwait(false);
                    }

                    if (streamHasMore)
                    {
                        while (await enumerator.MoveNextAsync().ConfigureAwait(false))
                        {
                            var current = enumerator.Current;
                            if (current == null || current.Length == 0)
                                continue;

                            var resampled = resampler.Process(current);
                            if (resampled.Length > 0)
                            {
                                await WriteOutputChunkAsync(FloatToPcm16(resampled), ct).ConfigureAwait(false);
                            }
                        }

                        var tail = resampler.Flush();
                        if (tail.Length > 0)
                        {
                            await WriteOutputChunkAsync(FloatToPcm16(tail), ct).ConfigureAwait(false);
                        }
                    }

                    if (isSse)
                    {
                        await WriteSseDoneAsync(Response.Body, ct).ConfigureAwait(false);
                    }
                }
                else
                {
                    ct.ThrowIfCancellationRequested();

                    await StreamFfmpegProcessAsync(
                        ffmpegPsi!,
                        firstChunk24k,
                        streamHasMore ? enumerator : null,
                        resampler,
                        synthesisCts,
                        WriteOutputChunkAsync,
                        ct,
                        FfmpegTimeout).ConfigureAwait(false);

                    if (isSse)
                    {
                        EnsureStreamingHeaders();
                        await WriteSseDoneAsync(Response.Body, ct).ConfigureAwait(false);
                    }
                }

                return new EmptyResult();
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                if (!ResponseStarted())
                {
                    if (HttpContext.RequestAborted.IsCancellationRequested)
                        Response.StatusCode = 499;
                    else
                        return OpenAIError(StatusCodes.Status503ServiceUnavailable, "server is shutting down", "server_error", null);
                }
                return new EmptyResult();
            }
            catch (TtsQueueFullException ex)
            {
                if (ResponseStarted()) return new EmptyResult();
                Response.Headers.RetryAfter = ex.RetryAfterSeconds.ToString(CultureInfo.InvariantCulture);
                return OpenAIError(429, ex.Message, "rate_limit_error", null);
            }
            catch (TtsQueueTimeoutException ex)
            {
                if (ResponseStarted()) return new EmptyResult();
                return OpenAIError(503, ex.Message, "server_error", null);
            }
            catch (TtsValidationException ex)
            {
                if (ResponseStarted()) return new EmptyResult();
                return OpenAIError(400, ex.Message, "invalid_request_error", null);
            }
            catch (ArgumentException ex)
            {
                if (ResponseStarted()) return new EmptyResult();
                return OpenAIError(400, ex.Message, "invalid_request_error", null);
            }
            catch (FfmpegUnavailableException ex)
            {
                _logger.LogError(ex, "[OpenAI Audio] ffmpeg unavailable for format {Format}", format);
                if (ResponseStarted()) return new EmptyResult();
                return OpenAIError(500, ex.Message, OpenAIErrorResponses.ServerError, "response_format");
            }
            catch (FfmpegEncodingException ex)
            {
                _logger.LogError(ex, "[OpenAI Audio] encoding failed for format {Format}", format);
                if (ResponseStarted()) return new EmptyResult();
                string message = IsDevelopmentEnvironment()
                    ? ex.Message
                    : OpenAIErrorResponses.GenericServerErrorMessage;
                return OpenAIError(500, message, OpenAIErrorResponses.ServerError, "response_format");
            }
            catch (TimeoutException ex)
            {
                _logger.LogError(ex, "[OpenAI Audio] encoding timed out for format {Format}", format);
                if (ResponseStarted()) return new EmptyResult();
                return OpenAIError(504, ex.Message, OpenAIErrorResponses.ServerError, "response_format");
            }
            catch (InvalidOperationException ex)
            {
                if (ResponseStarted()) return new EmptyResult();
                _logger.LogWarning(ex, "[OpenAI Audio] engine or model pool capacity/state error");
                return OpenAIError(503, ex.Message, OpenAIErrorResponses.ServerError, null);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "[OpenAI Audio] speech synthesis failed");
                if (ResponseStarted()) return new EmptyResult();
                string message = IsDevelopmentEnvironment()
                    ? "speech synthesis failed: " + ex.Message
                    : OpenAIErrorResponses.GenericServerErrorMessage;
                return OpenAIError(500, message, OpenAIErrorResponses.ServerError, null);
            }


        }

        internal static string? ResolveVoice(string? voice, AstraTTS.Core.Config.TTSConfig cfg)
        {
            if (string.IsNullOrWhiteSpace(voice))
            {
                var defaultMatch = cfg.Avatars?.Find(a => string.Equals(a.Id, cfg.DefaultAvatarId, StringComparison.OrdinalIgnoreCase));
                return defaultMatch?.Id ?? cfg.GetDefaultAvatar()?.Id ?? cfg.DefaultAvatarId;
            }
            var match = cfg.Avatars?.Find(a => string.Equals(a.Id, voice, StringComparison.OrdinalIgnoreCase));
            if (match != null) return match.Id;
            if (StandardVoices.Contains(voice))
                return cfg.GetDefaultAvatar()?.Id ?? cfg.DefaultAvatarId;
            return null;
        }

        private static byte[] FloatToPcm16(float[] samples)
        {
            var bytes = new byte[samples.Length * 2];
            for (int i = 0; i < samples.Length; i++)
            {
                float v = Math.Clamp(samples[i], -1f, 1f);
                short s = (short)Math.Round(v * 32767f);
                bytes[i * 2] = (byte)(s & 0xFF);
                bytes[i * 2 + 1] = (byte)((s >> 8) & 0xFF);
            }
            return bytes;
        }

        /// <summary>
        /// Builds a 44-byte streaming RIFF/WAVE header for 16-bit mono PCM with unknown
        /// streaming chunk sizes (0xFFFFFFFF).
        /// </summary>
        internal static byte[] BuildStreamingWavHeader(int sampleRate)
        {
            var header = new byte[44];
            using var ms = new MemoryStream(header, writable: true);
            using var bw = new BinaryWriter(ms);
            bw.Write("RIFF"u8);
            bw.Write(unchecked((int)0xFFFFFFFF)); // unknown RIFF size for streaming WAV
            bw.Write("WAVE"u8);
            bw.Write("fmt "u8);
            bw.Write(16);
            bw.Write((short)1);                   // PCM
            bw.Write((short)1);                   // mono
            bw.Write(sampleRate);
            bw.Write(sampleRate * 2);             // byte rate
            bw.Write((short)2);                   // block align
            bw.Write((short)16);                  // bits per sample
            bw.Write("data"u8);
            bw.Write(unchecked((int)0xFFFFFFFF)); // unknown data size for streaming WAV
            bw.Flush();
            return header;
        }

        private static async Task WriteSseAudioDeltaAsync(Stream destination, ReadOnlyMemory<byte> audioChunk, CancellationToken cancellationToken)
        {
            string base64 = Convert.ToBase64String(audioChunk.Span);
            byte[] payload = Encoding.UTF8.GetBytes($"data: {{\"type\":\"speech.audio.delta\",\"audio\":\"{base64}\"}}\n\n");
            await destination.WriteAsync(payload, cancellationToken).ConfigureAwait(false);
            await destination.FlushAsync(cancellationToken).ConfigureAwait(false);
        }

        private static async Task WriteSseDoneAsync(Stream destination, CancellationToken cancellationToken)
        {
            await destination.WriteAsync(SseDoneEventBytes, cancellationToken).ConfigureAwait(false);
            await destination.FlushAsync(cancellationToken).ConfigureAwait(false);
        }

        internal static async Task<byte[]> EncodeWithFfmpegAsync(
            float[] samples,
            int sampleRate,
            string format,
            CancellationToken cancellationToken = default,
            TimeSpan? timeout = null,
            Func<string?>? ffmpegLocator = null)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var psi = BuildFfmpegStartInfo(sampleRate, format, ffmpegLocator);
            using var ms = new MemoryStream();
            try
            {
                await StreamFfmpegProcessAsync(
                    psi,
                    firstChunk24k: samples,
                    remainingChunks: null,
                    resampler: null,
                    synthesisCts: null,
                    onOutputChunk: async (chunk, ct) => await ms.WriteAsync(chunk, ct).ConfigureAwait(false),
                    cancellationToken: cancellationToken,
                    timeout: timeout).ConfigureAwait(false);
            }
            catch (FfmpegEncodingException ex)
            {
                throw new InvalidOperationException(ex.Message, ex);
            }
            return ms.ToArray();
        }

        private static ProcessStartInfo BuildFfmpegStartInfo(
            int sampleRate,
            string format,
            Func<string?>? ffmpegLocator = null)
        {
            string? ffmpeg = (ffmpegLocator ?? FindFfmpeg)();
            if (ffmpeg == null)
                throw new FfmpegUnavailableException(format);

            var args = new List<string>
            {
                "-hide_banner", "-loglevel", "error",
                "-f", "f32le", "-ar", sampleRate.ToString(CultureInfo.InvariantCulture), "-ac", "1", "-i", "pipe:0"
            };
            switch (format)
            {
                case "mp3":
                    args.AddRange(new[] { "-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3" });
                    break;
                case "opus":
                    args.AddRange(new[] { "-c:a", "libopus", "-b:a", "64k", "-f", "ogg" });
                    break;
                case "aac":
                    args.AddRange(new[] { "-c:a", "aac", "-b:a", "128k", "-f", "adts" });
                    break;
                case "flac":
                    args.AddRange(new[] { "-c:a", "flac", "-f", "flac" });
                    break;
                default:
                    throw new ArgumentException($"unsupported format: {format}");
            }
            args.AddRange(new[] { "-flush_packets", "1", "pipe:1" });

            var psi = new ProcessStartInfo
            {
                FileName = ffmpeg,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            foreach (var a in args) psi.ArgumentList.Add(a);
            return psi;
        }

        private static async Task StreamFfmpegProcessAsync(
            ProcessStartInfo psi,
            float[]? firstChunk24k,
            IAsyncEnumerator<float[]>? remainingChunks,
            StreamingResampler24k? resampler,
            CancellationTokenSource? synthesisCts,
            Func<ReadOnlyMemory<byte>, CancellationToken, Task> onOutputChunk,
            CancellationToken cancellationToken,
            TimeSpan? timeout)
        {
            var effectiveTimeout = timeout ?? DefaultFfmpegTimeout;
            using var proc = Process.Start(psi) ?? throw new FfmpegEncodingException("failed to start ffmpeg");
            using var timeoutCts = new CancellationTokenSource(effectiveTimeout);
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, timeoutCts.Token);
            var linkedToken = linkedCts.Token;
            using var killReg = linkedToken.Register(() =>
            {
                TryCancel(synthesisCts);
                TryKillProcessTree(proc);
            });

            var stderrTask = proc.StandardError.ReadToEndAsync(linkedToken);
            var writerTask = Task.Run(async () =>
            {
                byte[]? f32Buf = null;
                try
                {
                    async Task WriteFloatsAsync(float[]? samples)
                    {
                        if (samples == null || samples.Length == 0)
                            return;
                        int byteCount = samples.Length * 4;
                        if (f32Buf == null || f32Buf.Length < byteCount)
                        {
                            if (f32Buf != null)
                                ArrayPool<byte>.Shared.Return(f32Buf);
                            f32Buf = ArrayPool<byte>.Shared.Rent(byteCount);
                        }
                        Buffer.BlockCopy(samples, 0, f32Buf, 0, byteCount);
                        await proc.StandardInput.BaseStream.WriteAsync(f32Buf.AsMemory(0, byteCount), linkedToken).ConfigureAwait(false);
                        await proc.StandardInput.BaseStream.FlushAsync(linkedToken).ConfigureAwait(false);
                    }

                    await WriteFloatsAsync(firstChunk24k).ConfigureAwait(false);

                    if (remainingChunks != null)
                    {
                        while (await remainingChunks.MoveNextAsync().ConfigureAwait(false))
                        {
                            linkedToken.ThrowIfCancellationRequested();
                            var current = remainingChunks.Current;
                            if (current == null || current.Length == 0)
                                continue;
                            var resampled = resampler != null ? resampler.Process(current) : current;
                            await WriteFloatsAsync(resampled).ConfigureAwait(false);
                        }

                        if (resampler != null)
                        {
                            await WriteFloatsAsync(resampler.Flush()).ConfigureAwait(false);
                        }
                    }

                    proc.StandardInput.Close();
                }
                catch (OperationCanceledException) when (linkedToken.IsCancellationRequested)
                {
                    TryKillProcessTree(proc);
                    throw;
                }
                catch (IOException)
                {
                    // ffmpeg may close stdin early on error or broken pipe; let stdout/WaitForExit report stderr.
                    if (linkedToken.IsCancellationRequested)
                    {
                        TryKillProcessTree(proc);
                        throw new OperationCanceledException(linkedToken);
                    }
                }
                catch
                {
                    TryKillProcessTree(proc);
                    throw;
                }
                finally
                {
                    if (f32Buf != null)
                        ArrayPool<byte>.Shared.Return(f32Buf);
                    try { proc.StandardInput.Close(); } catch { /* best effort */ }
                }
            }, CancellationToken.None);

            byte[] outBuf = ArrayPool<byte>.Shared.Rent(8192);
            long totalBytes = 0;
            try
            {
                int bytesRead;
                while ((bytesRead = await proc.StandardOutput.BaseStream.ReadAsync(outBuf.AsMemory(0, outBuf.Length), linkedToken).ConfigureAwait(false)) > 0)
                {
                    totalBytes += bytesRead;
                    await onOutputChunk(outBuf.AsMemory(0, bytesRead), linkedToken).ConfigureAwait(false);
                }

                await writerTask.ConfigureAwait(false);
                await proc.WaitForExitAsync(linkedToken).ConfigureAwait(false);
                linkedToken.ThrowIfCancellationRequested();

                var stderr = await stderrTask.ConfigureAwait(false);
                if (proc.ExitCode != 0 || totalBytes == 0)
                    throw new FfmpegEncodingException(
                        $"ffmpeg failed ({proc.ExitCode}): {(stderr.Length > 300 ? stderr[..300] : stderr)}");
            }
            catch (Exception) when (timeoutCts.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
            {
                TryCancel(synthesisCts);
                TryKillProcessTree(proc);
                try { proc.WaitForExit(1000); } catch { /* best effort */ }
                throw new TimeoutException($"ffmpeg encoding timed out after {effectiveTimeout.TotalSeconds:F0}s");
            }
            catch (Exception) when (cancellationToken.IsCancellationRequested)
            {
                TryCancel(synthesisCts);
                TryKillProcessTree(proc);
                try { proc.WaitForExit(1000); } catch { /* best effort */ }
                throw new OperationCanceledException(cancellationToken);
            }
            catch
            {
                TryCancel(synthesisCts);
                TryKillProcessTree(proc);
                throw;
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(outBuf);
                // The writer may still be blocked in MoveNextAsync/WriteAsync when a cancellation,
                // timeout or output error unwinds; kill ffmpeg and await it before the caller disposes
                // the enumerator/process streams to avoid concurrent enumerator access.
                TryKillProcessTree(proc);
                try { await writerTask.ConfigureAwait(false); }
                catch { /* exception already observed by normal path or intentionally cancelled */ }
                ObserveIfFaulted(stderrTask);
            }
        }

        private static void TryCancel(CancellationTokenSource? cts)
        {
            if (cts == null) return;
            try
            {
                if (!cts.IsCancellationRequested)
                    cts.Cancel();
            }
            catch (ObjectDisposedException)
            {
                // Already disposed.
            }
        }

        private static void TryKillProcessTree(Process proc)
        {
            try
            {
                if (!proc.HasExited)
                    proc.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
                // Process already exited.
            }
            catch (System.ComponentModel.Win32Exception)
            {
                // Process exit race or access denied on exited process.
            }
            catch
            {
                // Best effort cleanup.
            }
        }

        private static void ObserveIfFaulted(Task task)
        {
            if (task.IsCompleted)
            {
                if (task.IsFaulted)
                    _ = task.Exception;
                return;
            }

            _ = task.ContinueWith(
                t => _ = t.Exception,
                CancellationToken.None,
                TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }

        internal static string? FindFfmpeg() =>
            FindFfmpeg(
                Environment.GetEnvironmentVariable("PATH"),
                OperatingSystem.IsWindows(),
                OperatingSystem.IsMacOS(),
                System.IO.File.Exists);

        internal static string? FindFfmpeg(
            string? pathEnv,
            bool isWindows,
            bool isMacOS,
            Func<string, bool>? fileExists = null)
        {
            return ExecutableLookup.Find(
                "ffmpeg",
                pathEnv,
                isWindows,
                isMacOS,
                extraSearchDirectories: null,
                fileExists: fileExists,
                appendExeOnWindows: true);
        }

        private bool IsDevelopmentEnvironment()
        {
            var env = _environment ?? HttpContext?.RequestServices?.GetService<IHostEnvironment>();
            return env?.IsDevelopment() == true;
        }

        private ObjectResult OpenAIError(int status, string message, string type, string? param, string? code = null)
        {
            return OpenAIErrorResponses.CreateResult(status, message, type, param, code);
        }

        private sealed class FfmpegUnavailableException : InvalidOperationException
        {
            public FfmpegUnavailableException(string format)
                : base($"response_format '{format}' requires ffmpeg (not found in PATH); use response_format=wav or pcm instead")
            {
            }
        }

        private sealed class FfmpegEncodingException : InvalidOperationException
        {
            public FfmpegEncodingException(string message)
                : base(message)
            {
            }
        }
    }
}

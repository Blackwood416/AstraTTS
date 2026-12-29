using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text.Json.Serialization;
using AstraTTS.Core.Core;
using AstraTTS.Core.Utils;
using AstraTTS.Web.Configuration;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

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
    /// OpenAI Audio API 兼容端点：POST /v1/audio/speech 与 GET /v1/models。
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

        [HttpGet("models")]
        public IActionResult ListModels()
        {
            return Ok(new
            {
                @object = "list",
                data = new[]
                {
                    new
                    {
                        id = "astra-tts",
                        @object = "model",
                        created = 0,
                        owned_by = "astratts"
                    }
                }
            });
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

            float speed = request.Speed ?? 1.0f;
            if (!float.IsFinite(speed) || speed < 0.25f || speed > 4.0f)
                return OpenAIError(400, "speed must be between 0.25 and 4.0", "invalid_request_error", "speed");
            // 引擎支持 0.5–2.0；兼容 OpenAI 更宽范围时做 clamp。
            speed = Math.Clamp(speed, 0.5f, 2.0f);

            var cfg = _sdk.Config;
            string? avatarId = ResolveVoice(request.Voice, cfg);
            if (avatarId == null)
                return OpenAIError(400, $"unknown voice '{request.Voice}'", "invalid_request_error", "voice");

            bool requiresFfmpeg = format is "mp3" or "opus" or "aac" or "flac";
            if (requiresFfmpeg)
            {
                try
                {
                    _ffmpegLimiter.ThrowIfQueueFull();
                }
                catch (TtsQueueFullException ex)
                {
                    if (Response.HasStarted) return new EmptyResult();
                    Response.Headers.RetryAfter = ex.RetryAfterSeconds.ToString(CultureInfo.InvariantCulture);
                    return OpenAIError(429, ex.Message, "rate_limit_error", null);
                }
            }

            var options = new TtsOptions
            {
                Speed = speed,
                AvatarId = avatarId,
                NoiseScale = cfg.NoiseScale,
                Temperature = cfg.Temperature,
                TopK = cfg.TopK,
                Languages = cfg.G2P.Languages != null ? new List<string>(cfg.G2P.Languages) : null
            };

            var drainExpired = _shutdownCoordinator?.DrainExpiredToken ?? CancellationToken.None;
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, drainExpired);
            var ct = linkedCts.Token;

            var sw = Stopwatch.StartNew();
            TtsResult result;
            try
            {
                result = await _sdk.PredictAsync(request.Input, options, avatarId, null, ct);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                if (!Response.HasStarted)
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
                if (Response.HasStarted) return new EmptyResult();
                Response.Headers.RetryAfter = ex.RetryAfterSeconds.ToString(CultureInfo.InvariantCulture);
                return OpenAIError(429, ex.Message, "rate_limit_error", null);
            }
            catch (TtsQueueTimeoutException ex)
            {
                if (Response.HasStarted) return new EmptyResult();
                return OpenAIError(503, ex.Message, "server_error", null);
            }
            catch (TtsValidationException ex)
            {
                return OpenAIError(400, ex.Message, "invalid_request_error", null);
            }
            catch (ArgumentException ex)
            {
                return OpenAIError(400, ex.Message, "invalid_request_error", null);
            }
            catch (InvalidOperationException ex)
            {
                if (Response.HasStarted) return new EmptyResult();
                _logger.LogWarning(ex, "[OpenAI Audio] engine or model pool capacity/state error");
                return OpenAIError(503, ex.Message, OpenAIErrorResponses.ServerError, null);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "[OpenAI Audio] speech synthesis failed");
                if (Response.HasStarted) return new EmptyResult();
                string message = IsDevelopmentEnvironment()
                    ? "speech synthesis failed: " + ex.Message
                    : OpenAIErrorResponses.GenericServerErrorMessage;
                return OpenAIError(500, message, OpenAIErrorResponses.ServerError, null);
            }
            sw.Stop();

            int sourceRate = result.SampleRate > 0 ? result.SampleRate : _sdk.SamplingRate;
            // OpenAI Audio 的 wav/pcm 约定为 24 kHz mono 16-bit；统一重采样到 24 kHz。
            float[] audio24k = ResampleTo24k(result.Audio, sourceRate);
            double audioDurationSeconds = audio24k.Length / 24000.0;
            if (!ReferenceEquals(audio24k, result.Audio))
            {
                result.Audio = Array.Empty<float>();
            }
            result = null!;

            byte[] payload;
            string contentType;
            string extension;
            try
            {
                switch (format)
                {
                    case "wav":
                        payload = BuildWav16(audio24k, 24000);
                        contentType = "audio/wav";
                        extension = "wav";
                        break;
                    case "pcm":
                        payload = FloatToPcm16(audio24k);
                        contentType = "audio/pcm";
                        extension = "pcm";
                        break;
                    default:
                        payload = await EncodeWithFfmpegLimitedAsync(audio24k, 24000, format, ct);
                        contentType = format switch
                        {
                            "mp3" => "audio/mpeg",
                            "opus" => "audio/ogg",
                            "aac" => "audio/aac",
                            "flac" => "audio/flac",
                            _ => "application/octet-stream"
                        };
                        extension = format;
                        break;
                }
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                if (!Response.HasStarted)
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
                if (Response.HasStarted) return new EmptyResult();
                Response.Headers.RetryAfter = ex.RetryAfterSeconds.ToString(CultureInfo.InvariantCulture);
                return OpenAIError(429, ex.Message, "rate_limit_error", null);
            }
            catch (TtsQueueTimeoutException ex)
            {
                if (Response.HasStarted) return new EmptyResult();
                return OpenAIError(503, ex.Message, "server_error", null);
            }
            catch (FfmpegUnavailableException ex)
            {
                _logger.LogError(ex, "[OpenAI Audio] ffmpeg unavailable for format {Format}", format);
                if (Response.HasStarted) return new EmptyResult();
                return OpenAIError(500, ex.Message, OpenAIErrorResponses.ServerError, "response_format");
            }
            catch (TimeoutException ex)
            {
                _logger.LogError(ex, "[OpenAI Audio] encoding timed out for format {Format}", format);
                if (Response.HasStarted) return new EmptyResult();
                return OpenAIError(504, ex.Message, OpenAIErrorResponses.ServerError, "response_format");
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "[OpenAI Audio] encoding failed for format {Format}", format);
                if (Response.HasStarted) return new EmptyResult();
                string message = IsDevelopmentEnvironment()
                    ? ex.Message
                    : OpenAIErrorResponses.GenericServerErrorMessage;
                return OpenAIError(500, message, OpenAIErrorResponses.ServerError, "response_format");
            }

            Response.Headers.Append(
                "X-Synthesis-Time",
                sw.Elapsed.TotalMilliseconds.ToString("F2", CultureInfo.InvariantCulture));
            Response.Headers.Append(
                "X-Audio-Duration",
                audioDurationSeconds.ToString("F3", CultureInfo.InvariantCulture));

            return File(payload, contentType, $"speech.{extension}");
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

        private static float[] ResampleTo24k(float[] samples, int sourceRate)
        {
            if (samples.Length == 0) return Array.Empty<float>();
            if (sourceRate == 24000) return samples;
            var src = new ArraySampleProvider(samples, sourceRate);
            var resampler = new WdlResamplingSampleProvider(src, 24000);
            var output = new List<float>((int)(samples.Length * 24000L / sourceRate) + 16);
            var buffer = new float[4096];
            int read;
            while ((read = resampler.Read(buffer, 0, buffer.Length)) > 0)
            {
                for (int i = 0; i < read; i++) output.Add(buffer[i]);
            }
            return output.ToArray();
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

        private static byte[] BuildWav16(float[] samples, int sampleRate)
        {
            var pcm = FloatToPcm16(samples);
            using var ms = new MemoryStream(44 + pcm.Length);
            using var bw = new BinaryWriter(ms);
            bw.Write("RIFF"u8);
            bw.Write(36 + pcm.Length);
            bw.Write("WAVE"u8);
            bw.Write("fmt "u8);
            bw.Write(16);
            bw.Write((short)1);              // PCM
            bw.Write((short)1);              // mono
            bw.Write(sampleRate);
            bw.Write(sampleRate * 2);        // byte rate
            bw.Write((short)2);              // block align
            bw.Write((short)16);             // bits per sample
            bw.Write("data"u8);
            bw.Write(pcm.Length);
            bw.Write(pcm);
            bw.Flush();
            return ms.ToArray();
        }

        private async Task<byte[]> EncodeWithFfmpegLimitedAsync(
            float[] samples,
            int sampleRate,
            string format,
            CancellationToken cancellationToken)
        {
            ProcessStartInfo psi = _ffmpegProcessStartInfoFactory != null
                ? _ffmpegProcessStartInfoFactory(sampleRate, format)
                : BuildFfmpegStartInfo(sampleRate, format, FfmpegLocator);

            using var slot = await _ffmpegLimiter.AcquireAsync(_sdk.Config.QueueTimeoutMs, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();

            return await RunFfmpegProcessAsync(psi, samples, cancellationToken, FfmpegTimeout).ConfigureAwait(false);
        }

        internal static Task<byte[]> EncodeWithFfmpegAsync(
            float[] samples,
            int sampleRate,
            string format,
            CancellationToken cancellationToken = default,
            TimeSpan? timeout = null,
            Func<string?>? ffmpegLocator = null)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var psi = BuildFfmpegStartInfo(sampleRate, format, ffmpegLocator);
            return RunFfmpegProcessAsync(psi, samples, cancellationToken, timeout);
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
                "-f", "f32le", "-ar", sampleRate.ToString(), "-ac", "1", "-i", "pipe:0"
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
            args.Add("pipe:1");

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

        private static async Task<byte[]> RunFfmpegProcessAsync(
            ProcessStartInfo psi,
            float[] samples,
            CancellationToken cancellationToken,
            TimeSpan? timeout)
        {
            var effectiveTimeout = timeout ?? DefaultFfmpegTimeout;
            using var proc = Process.Start(psi) ?? throw new InvalidOperationException("failed to start ffmpeg");
            using var timeoutCts = new CancellationTokenSource(effectiveTimeout);
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, timeoutCts.Token);
            var linkedToken = linkedCts.Token;
            using var killReg = linkedToken.Register(() => TryKillProcessTree(proc));

            // 输入 f32le：不能直接写 16-bit PCM，按 float32 LE 写入。
            var f32 = new byte[samples.Length * 4];
            Buffer.BlockCopy(samples, 0, f32, 0, f32.Length);

            var stdoutTask = Task.Run(async () =>
            {
                using var ms = new MemoryStream();
                await proc.StandardOutput.BaseStream.CopyToAsync(ms, linkedToken).ConfigureAwait(false);
                return ms.ToArray();
            }, CancellationToken.None);
            var stderrTask = proc.StandardError.ReadToEndAsync(linkedToken);

            try
            {
                try
                {
                    await proc.StandardInput.BaseStream.WriteAsync(f32, linkedToken).ConfigureAwait(false);
                    await proc.StandardInput.BaseStream.FlushAsync(linkedToken).ConfigureAwait(false);
                    proc.StandardInput.Close();
                }
                catch (OperationCanceledException) when (linkedToken.IsCancellationRequested)
                {
                    TryKillProcessTree(proc);
                    throw;
                }
                catch (IOException)
                {
                    // ffmpeg may close stdin early on error or broken pipe; ensure process tree is terminated if still running.
                    TryKillProcessTree(proc);
                    if (linkedToken.IsCancellationRequested)
                        throw new OperationCanceledException(linkedToken);
                }
                catch
                {
                    TryKillProcessTree(proc);
                    throw;
                }

                await proc.WaitForExitAsync(linkedToken).ConfigureAwait(false);
                linkedToken.ThrowIfCancellationRequested();

                var stderr = await stderrTask.ConfigureAwait(false);
                var output = await stdoutTask.ConfigureAwait(false);
                if (proc.ExitCode != 0 || output.Length == 0)
                    throw new InvalidOperationException(
                        $"ffmpeg failed ({proc.ExitCode}): {(stderr.Length > 300 ? stderr[..300] : stderr)}");
                return output;
            }
            catch (Exception) when (timeoutCts.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
            {
                TryKillProcessTree(proc);
                try { proc.WaitForExit(1000); } catch { /* best effort */ }
                throw new TimeoutException($"ffmpeg encoding timed out after {effectiveTimeout.TotalSeconds:F0}s");
            }
            catch (Exception) when (cancellationToken.IsCancellationRequested)
            {
                TryKillProcessTree(proc);
                try { proc.WaitForExit(1000); } catch { /* best effort */ }
                throw new OperationCanceledException(cancellationToken);
            }
            catch
            {
                TryKillProcessTree(proc);
                throw;
            }
            finally
            {
                ObserveIfFaulted(stdoutTask);
                ObserveIfFaulted(stderrTask);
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

        private sealed class ArraySampleProvider : ISampleProvider
        {
            private readonly float[] _samples;
            private int _position;
            public WaveFormat WaveFormat { get; }

            public ArraySampleProvider(float[] samples, int sampleRate)
            {
                _samples = samples;
                WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);
            }

            public int Read(float[] buffer, int offset, int count)
            {
                int available = Math.Min(count, _samples.Length - _position);
                if (available <= 0) return 0;
                Array.Copy(_samples, _position, buffer, offset, available);
                _position += available;
                return available;
            }
        }
    }
}

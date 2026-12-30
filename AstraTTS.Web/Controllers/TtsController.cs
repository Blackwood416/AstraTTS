using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;
using AstraTTS.Core.Core;
using AstraTTS.Core.Config;
using AstraTTS.Core.Utils;
using AstraTTS.Web.Configuration;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Models;
using AstraTTS.Web.Services;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Encodings.Web;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Controllers
{
    /// <summary>
    /// TTS 合成控制器
    /// </summary>
    [ApiController]
    [Route("api/tts")]
    public class TtsController : ControllerBase
    {
        private static readonly SemaphoreSlim _configMutationLock = new(1, 1);
        public const int MaxSynthesisTextLength = 20000;
        public const int MaxStreamTextLength = MaxSynthesisTextLength;
        private const string StreamRetryAfterSeconds = "5";
        private const string GenericInternalServerErrorMessage = "An internal server error occurred.";
        private static readonly SemaphoreSlim ConverterRunLock = new(1, 1);
        internal static readonly TimeSpan DefaultConverterTimeout = TimeSpan.FromMinutes(30);
        internal static readonly TimeSpan DefaultConverterKeepaliveInterval = TimeSpan.FromSeconds(15);

        private readonly AstraTtsSdk _sdk;
        private readonly StreamSessionManager _sessionManager;
        private readonly AdminEndpointGuard? _adminGuard;
        private readonly ShutdownCoordinator? _shutdownCoordinator;
        private readonly ModelCatalogCache? _catalogCache;
        private readonly IHostEnvironment? _environment;
        private readonly ILogger<TtsController>? _logger;

        internal TimeSpan ConverterTimeout { get; set; } = DefaultConverterTimeout;
        internal TimeSpan ConverterKeepaliveInterval { get; set; } = DefaultConverterKeepaliveInterval;
        internal string? ConverterBaseDirectory { get; set; }

        public TtsController(
            AstraTtsSdk sdk,
            StreamSessionManager sessionManager,
            AdminEndpointGuard? adminGuard = null,
            ShutdownCoordinator? shutdownCoordinator = null,
            ModelCatalogCache? catalogCache = null,
            IHostEnvironment? environment = null,
            ILogger<TtsController>? logger = null)
        {
            _sdk = sdk;
            _sessionManager = sessionManager;
            _adminGuard = adminGuard;
            _shutdownCoordinator = shutdownCoordinator;
            _catalogCache = catalogCache;
            _environment = environment;
            _logger = logger;
        }

        private bool IsShuttingDown => (_shutdownCoordinator?.IsShuttingDown ?? false) || _sessionManager.IsShuttingDown;

        private CancellationToken DrainExpiredToken => _shutdownCoordinator?.DrainExpiredToken ?? CancellationToken.None;

        private AdminEndpointGuard ResolveAdminGuard()
        {
            return _adminGuard
                ?? HttpContext?.RequestServices?.GetService<AdminEndpointGuard>()
                ?? new AdminEndpointGuard(_sdk, NullLogger<AdminEndpointGuard>.Instance);
        }

        private ModelCatalogCache ResolveCatalogCache()
        {
            return _catalogCache
                ?? HttpContext?.RequestServices?.GetService<ModelCatalogCache>()
                ?? ModelCatalogService.SharedCache;
        }


        private async Task<IActionResult?> TryAcquireBatchRateLimitAsync(int itemCount)
        {
            var httpContext = ControllerContext.HttpContext;
            var limiter = httpContext?.RequestServices?.GetService<SynthesisRateLimiter>();
            if (httpContext == null || limiter == null || !limiter.IsEnabled)
            {
                return null;
            }

            var (acquired, retryAfter) = await limiter.TryAcquireAdditionalForBatchAsync(
                httpContext,
                itemCount,
                httpContext.RequestAborted);
            if (acquired)
            {
                return null;
            }

            if (retryAfter.HasValue)
            {
                Response.Headers.RetryAfter =
                    Math.Ceiling(retryAfter.Value.TotalSeconds).ToString(CultureInfo.InvariantCulture);
            }

            return StatusCode(StatusCodes.Status429TooManyRequests, new
            {
                success = false,
                message = "Too many requests. Please try again later.",
                type = "RateLimitExceeded"
            });
        }

        private IHostEnvironment? ResolveHostEnvironment()
        {
            return _environment
                ?? HttpContext?.RequestServices?.GetService<IHostEnvironment>();
        }

        private ILogger<TtsController> ResolveLogger()
        {
            return _logger
                ?? HttpContext?.RequestServices?.GetService<ILogger<TtsController>>()
                ?? NullLogger<TtsController>.Instance;
        }

        private bool IsDevelopmentEnvironment()
        {
            return ResolveHostEnvironment()?.IsDevelopment() ?? false;
        }

        private string FormatPublicErrorMessage(
            Exception ex,
            string operation,
            string genericMessage = GenericInternalServerErrorMessage)
        {
            ResolveLogger().LogError(ex, "[AstraTTS.Web] {Operation} failed", operation);
            return IsDevelopmentEnvironment() ? ex.Message : genericMessage;

        }

        private static List<string> ExtractStreamTokens(HttpRequest request)
        {
            var tokens = new List<string>(2);

            var streamToken = request.Headers["X-Stream-Token"].ToString();
            if (!string.IsNullOrEmpty(streamToken))
            {
                var trimmed = streamToken.Trim();
                if (trimmed.Length > 0) tokens.Add(trimmed);
            }

            var authorization = request.Headers.Authorization.ToString();
            if (!string.IsNullOrEmpty(authorization)
                && authorization.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
            {
                var bearer = authorization.Substring("Bearer ".Length).Trim();
                if (bearer.Length > 0) tokens.Add(bearer);
            }

            return tokens;
        }

        /// <summary>
        /// 全量语音合成。返回 WAV 文件。
        /// </summary>
        /// <param name="request">合成请求</param>
        [HttpPost("predict")]
        [TtsApiKey]
        [EnableRateLimiting(RateLimitingPolicyNames.Synthesis)]
        public async Task<IActionResult> Predict([FromBody] TtsRequest request)
        {
            if (string.IsNullOrWhiteSpace(request.Text))
                return BadRequest("Text cannot be empty");

            if (request.Text.Length > MaxSynthesisTextLength)
                return BadRequest($"Text length too large (max {MaxSynthesisTextLength} characters)");

            if (ValidateRequestOptions(request) is { } validationError)
                return BadRequest(validationError);

            var options = new TtsOptions
            {
                Speed = request.Speed ?? _sdk.Config.Speed,
                NoiseScale = request.NoiseScale ?? _sdk.Config.NoiseScale,
                Temperature = request.Temperature ?? _sdk.Config.Temperature,
                TopK = request.TopK ?? _sdk.Config.TopK,
                RepetitionPenalty = request.RepetitionPenalty ?? _sdk.Config.RepetitionPenalty,
                TopP = request.TopP ?? _sdk.Config.TopP,
                G2PPriorityMode = request.G2PPriorityMode,
                Languages = request.Languages,
                SampleSteps = request.SampleSteps,
                CfgRate = request.CfgRate,
                SentencePauseMs = request.SentencePauseMs,
                BoundaryFadeMs = request.BoundaryFadeMs
            };

            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, DrainExpiredToken);
            var ct = linkedCts.Token;

            var sw = System.Diagnostics.Stopwatch.StartNew();
            TtsResult result;
            try
            {

                result = await _sdk.PredictAsync(request.Text, options, request.AvatarId, request.ReferenceId, ct);

            }
            catch (OperationCanceledException)
            {

                if (!Response.HasStarted)
                {
                    if (HttpContext.RequestAborted.IsCancellationRequested)
                    {
                        Response.StatusCode = 499;
                        return new EmptyResult();
                    }

                    return StatusCode(StatusCodes.Status503ServiceUnavailable, new
                    {
                        error = "Server is shutting down. Please retry on another instance."
                    });
                }
                return new EmptyResult();

            }
            sw.Stop();

            var elapsedMs = sw.Elapsed.TotalMilliseconds;
            int sampleRate = result.SampleRate > 0 ? result.SampleRate : _sdk.SamplingRate;
            var audioDurationSec = sampleRate > 0 ? (double)result.Audio.Length / sampleRate : 0;
            var rtf = audioDurationSec > 0 ? elapsedMs / 1000.0 / audioDurationSec : 0;

            Response.Headers.Append("X-Synthesis-Time", elapsedMs.ToString("F2"));
            Response.Headers.Append("X-Audio-Duration", audioDurationSec.ToString("F3"));
            Response.Headers.Append("X-RTF", rtf.ToString("F3"));
            Response.Headers.Append("X-Token-Count", result.TokenCount.ToString());

            using var ms = new MemoryStream();
            AudioHelper.SaveWav(ms, result.Audio, sampleRate);

            return File(ms.ToArray(), "audio/wav", "output.wav");
        }

        /// <summary>
        /// 批量语音合成：并发执行多项请求（受 PoolCapacity 限制），共享后端会自动批处理 gpt_step；
        /// 单项校验/推理失败不影响其他项，返回 JSON 含每项 WAV base64。
        /// </summary>
        [HttpPost("batch")]
        [TtsApiKey]
        [EnableRateLimiting(RateLimitingPolicyNames.Synthesis)]
        public async Task<IActionResult> PredictBatch([FromBody] TtsBatchRequest? request)
        {
            if (ControllerContext.HttpContext?.Request != null && IsBatchStreamRequested())
                return await PredictBatchStream(request);

            if (request?.Items == null || request.Items.Count == 0)
                return BadRequest(new { error = "items cannot be empty" });
            if (request.Items.Count > 32)
                return BadRequest(new { error = "too many items (max 32)" });
            int totalChars = request.Items.Sum(i => i?.Text?.Length ?? 0);
            if (totalChars > MaxSynthesisTextLength)
                return BadRequest(new { error = $"total text length too large (max {MaxSynthesisTextLength} characters)" });

            if (await TryAcquireBatchRateLimitAsync(request.Items.Count) is { } rateLimitResult)
                return rateLimitResult;

            var sw = System.Diagnostics.Stopwatch.StartNew();
            int count = request.Items.Count;
            var results = new TtsBatchItemResult?[count];
            var validIndices = new List<int>();
            var validItems = new List<TtsBatchRequestItem>();

            for (int i = 0; i < count; i++)
            {
                var item = request.Items[i];
                if (item == null || string.IsNullOrWhiteSpace(item.Text))
                {
                    results[i] = new TtsBatchItemResult(i, item?.Text ?? "", false, null, "Text cannot be empty");
                    continue;
                }
                if (ValidateRequestOptions(item) is { } validationError)
                {
                    results[i] = new TtsBatchItemResult(i, item.Text, false, null, validationError);
                    continue;
                }

                var options = new TtsOptions
                {
                    Speed = item.Speed ?? _sdk.Config.Speed,
                    NoiseScale = item.NoiseScale ?? _sdk.Config.NoiseScale,
                    Temperature = item.Temperature ?? _sdk.Config.Temperature,
                    TopK = item.TopK ?? _sdk.Config.TopK,
                    RepetitionPenalty = item.RepetitionPenalty ?? _sdk.Config.RepetitionPenalty,
                    TopP = item.TopP ?? _sdk.Config.TopP,
                    StreamingChunkSize = item.StreamingChunkSize ?? _sdk.Config.StreamingChunkSize,
                    G2PPriorityMode = item.G2PPriorityMode,
                    Languages = item.Languages,
                    SampleSteps = item.SampleSteps,
                    CfgRate = item.CfgRate,
                    SentencePauseMs = item.SentencePauseMs,
                    BoundaryFadeMs = item.BoundaryFadeMs
                };
                validIndices.Add(i);
                validItems.Add(new TtsBatchRequestItem(item.Text, options, item.AvatarId, item.ReferenceId));
            }

            if (validItems.Count > 0)
            {
                using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, DrainExpiredToken);
                try
                {
                    var batchResults = await _sdk.PredictBatchAsync(validItems, linkedCts.Token);

                    for (int j = 0; j < batchResults.Length; j++)
                    {
                        int originalIndex = validIndices[j];
                        var br = batchResults[j];
                        results[originalIndex] = br with { Index = originalIndex, Text = validItems[j].Text };
                    }
                }
                catch (OperationCanceledException)
                {

                    if (!Response.HasStarted)
                    {
                        if (HttpContext.RequestAborted.IsCancellationRequested)
                        {
                            Response.StatusCode = 499;
                            return new EmptyResult();
                        }

                        return StatusCode(StatusCodes.Status503ServiceUnavailable, new
                        {
                            error = "Server is shutting down. Please retry on another instance."
                        });
                    }
                    return new EmptyResult();

                }
            }

            int succeeded = 0;
            for (int i = 0; i < count; i++)
            {
                var r = results[i];
                if (r != null && r.Success && r.Result != null)
                    succeeded++;
            }

            sw.Stop();
            double totalMs = sw.Elapsed.TotalMilliseconds;
            Response.StatusCode = StatusCodes.Status200OK;
            Response.ContentType = "application/json; charset=utf-8";
            Response.Headers.Append("X-Batch-Count", count.ToString());
            Response.Headers.Append("X-Batch-Succeeded", succeeded.ToString());
            Response.Headers.Append("X-Batch-Failed", (count - succeeded).ToString());
            Response.Headers.Append("X-Synthesis-Time", totalMs.ToString("F2"));

            // Batch 响应包含大量 base64 WAV；直接流式写入 Response.Body，避免同时保留全部 float[]、
            // UTF-16 wavBase64 字符串和整包 UTF-8 byte[] 在 LOH 上。
            var ct = HttpContext.RequestAborted;
            try
            {
                await using var writer = new Utf8JsonWriter(Response.Body, StreamJsonWriterOptions);
                writer.WriteStartObject();
                writer.WriteNumber("count", count);
                writer.WriteNumber("succeeded", succeeded);
                writer.WriteNumber("failed", count - succeeded);
                writer.WriteNumber("totalMs", totalMs);
                writer.WriteStartArray("items");

                for (int i = 0; i < count; i++)
                {
                    var r = results[i]!;
                    WriteBatchItemJson(writer, i, request.Items[i]?.Id, r, _sdk.SamplingRate, includeType: false);
                    results[i] = null;
                    await writer.FlushAsync(ct);
                }

                writer.WriteEndArray();
                writer.WriteEndObject();
                await writer.FlushAsync(ct);
            }
            catch (OperationCanceledException)
            {
                if (!Response.HasStarted)
                    Response.StatusCode = 499;
            }

            return new EmptyResult();
        }

        /// <summary>
        /// 批量流式语音合成（NDJSON）：每项完成立即写出一个 JSON 行（type=item），
        /// 最后写出 type=done 汇总。事件顺序为完成顺序，index 保留输入下标。
        /// </summary>
        [HttpPost("batch/stream")]
        [TtsApiKey]
        [EnableRateLimiting(RateLimitingPolicyNames.Synthesis)]
        public async Task<IActionResult> PredictBatchStream([FromBody] TtsBatchRequest? request)
        {
            if (ValidateBatchEnvelope(request) is { } envelopeError)
                return BadRequest(new { error = envelopeError });

            if (await TryAcquireBatchRateLimitAsync(request!.Items!.Count) is { } rateLimitResult)
                return rateLimitResult;

            var sw = Stopwatch.StartNew();
            var items = request!.Items!;
            int count = items.Count;
            var prepared = PrepareBatch(request);
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, DrainExpiredToken);
            var ct = linkedCts.Token;
            bool streamStarted = false;

            async Task WriteEventAsync(object payload)
            {
                string json = JsonSerializer.Serialize(payload, StreamJsonOptions);
                await Response.WriteAsync(json + "\n", ct);
                await Response.Body.FlushAsync(ct);
            }

            async Task WriteItemEventAsync(int index, string? id, TtsBatchItemResult itemResult)
            {
                await using (var writer = new Utf8JsonWriter(Response.Body, StreamJsonWriterOptions))
                {
                    WriteBatchItemJson(writer, index, id, itemResult, _sdk.SamplingRate, includeType: true);
                    await writer.FlushAsync(ct);
                }
                await Response.Body.WriteAsync(NewlineBytes, ct);
                await Response.Body.FlushAsync(ct);
            }

            int succeeded = 0;
            int failed = 0;

            async Task EnsureStreamStartedAsync()
            {
                if (streamStarted) return;
                streamStarted = true;

                Response.StatusCode = 200;
                Response.ContentType = "application/x-ndjson; charset=utf-8";
                Response.Headers.Append("Cache-Control", "no-cache, no-transform");
                Response.Headers.Append("X-Accel-Buffering", "no");
                Response.Headers.Append("X-Batch-Count", count.ToString());
                HttpContext.Features.Get<IHttpResponseBodyFeature>()?.DisableBuffering();

                await WriteEventAsync(new { type = "start", count, totalMs = 0.0 });

                // 先输出校验失败的项，再按完成顺序流式输出有效项。
                for (int i = 0; i < count; i++)
                {
                    var invalid = prepared.Results[i];
                    if (invalid == null) continue;
                    if (invalid.Success) succeeded++; else failed++;
                    await WriteItemEventAsync(i, items[i]?.Id, invalid);
                    prepared.Results[i] = null;
                }
            }

            try
            {
                if (prepared.ValidItems.Count > 0)
                {
                    await foreach (var br in _sdk.PredictBatchStreamAsync(prepared.ValidItems, ct).ConfigureAwait(false))
                    {
                        await EnsureStreamStartedAsync();
                        int originalIndex = prepared.ValidIndices[br.Index];
                        var result = br with { Index = originalIndex, Text = prepared.ValidItems[br.Index].Text };
                        if (result.Success) succeeded++; else failed++;
                        await WriteItemEventAsync(originalIndex, items[originalIndex]?.Id, result);
                    }
                }

                await EnsureStreamStartedAsync();

                sw.Stop();
                await WriteEventAsync(new
                {
                    type = "done",
                    count,
                    succeeded,
                    failed,
                    totalMs = sw.Elapsed.TotalMilliseconds
                });
                return new EmptyResult();
            }
            catch (OperationCanceledException)
            {
                if (!streamStarted && !Response.HasStarted)
                {
                    Response.StatusCode = HttpContext.RequestAborted.IsCancellationRequested
                        ? 499
                        : StatusCodes.Status503ServiceUnavailable;
                }
                return new EmptyResult();
            }
            catch (Exception ex) when (streamStarted || Response.HasStarted)
            {
                var errorMessage = FormatPublicErrorMessage(ex, nameof(PredictBatchStream));
                try
                {
                    await WriteEventAsync(new
                    {
                        type = "error",
                        error = errorMessage,
                        totalMs = sw.Elapsed.TotalMilliseconds
                    });
                }
                catch
                {
                    // 客户端已断开或响应不可写
                }
                return new EmptyResult();
            }
        }

        private static readonly JsonSerializerOptions StreamJsonOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        };

        private static readonly JsonWriterOptions StreamJsonWriterOptions = new()
        {
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
            Indented = false
        };

        private static readonly byte[] NewlineBytes = "\n"u8.ToArray();

        private bool IsBatchStreamRequested()
        {
            if (Request.Query.TryGetValue("stream", out var streamValue))
            {
                string value = streamValue.ToString();
                if (value == "1" || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            string accept = Request.Headers.Accept.ToString();
            return accept.Contains("application/x-ndjson", StringComparison.OrdinalIgnoreCase);
        }

        private static string? ValidateBatchEnvelope(TtsBatchRequest? request)
        {
            if (request?.Items == null || request.Items.Count == 0)
                return "items cannot be empty";
            if (request.Items.Count > 32)
                return "too many items (max 32)";
            int totalChars = request.Items.Sum(i => i?.Text?.Length ?? 0);
            if (totalChars > MaxSynthesisTextLength)
                return $"total text length too large (max {MaxSynthesisTextLength} characters)";
            return null;
        }

        private (List<int> ValidIndices, List<TtsBatchRequestItem> ValidItems, TtsBatchItemResult?[] Results) PrepareBatch(TtsBatchRequest request)
        {
            var items = request.Items;
            if (items == null || items.Count == 0)
                return (new List<int>(), new List<TtsBatchRequestItem>(), Array.Empty<TtsBatchItemResult?>());

            int count = items.Count;
            var results = new TtsBatchItemResult?[count];
            var validIndices = new List<int>();
            var validItems = new List<TtsBatchRequestItem>();
            for (int i = 0; i < count; i++)
            {
                var item = items[i];
                if (item == null || string.IsNullOrWhiteSpace(item.Text))
                {
                    results[i] = new TtsBatchItemResult(i, item?.Text ?? "", false, null, "Text cannot be empty");
                    continue;
                }
                if (ValidateRequestOptions(item) is { } validationError)
                {
                    results[i] = new TtsBatchItemResult(i, item.Text, false, null, validationError);
                    continue;
                }
                var options = new TtsOptions
                {
                    Speed = item.Speed ?? _sdk.Config.Speed,
                    NoiseScale = item.NoiseScale ?? _sdk.Config.NoiseScale,
                    Temperature = item.Temperature ?? _sdk.Config.Temperature,
                    TopK = item.TopK ?? _sdk.Config.TopK,
                    RepetitionPenalty = item.RepetitionPenalty ?? _sdk.Config.RepetitionPenalty,
                    TopP = item.TopP ?? _sdk.Config.TopP,
                    StreamingChunkSize = item.StreamingChunkSize ?? _sdk.Config.StreamingChunkSize,
                    G2PPriorityMode = item.G2PPriorityMode,
                    Languages = item.Languages,
                    SampleSteps = item.SampleSteps,
                    CfgRate = item.CfgRate,
                    SentencePauseMs = item.SentencePauseMs,
                    BoundaryFadeMs = item.BoundaryFadeMs
                };
                validIndices.Add(i);
                validItems.Add(new TtsBatchRequestItem(item.Text, options, item.AvatarId, item.ReferenceId));
            }
            return (validIndices, validItems, results);
        }

        private string SanitizeBatchError(string? error)
        {
            if (string.IsNullOrEmpty(error)) return "synthesis failed";
            if (IsDevelopmentEnvironment()) return error;
            foreach (var root in new[]
            {
                _sdk.Config.ResourcesDir,
                _sdk.Config.AvatarsDir,
                Path.GetTempPath(),
                AppContext.BaseDirectory,
                Environment.CurrentDirectory
            })
            {
                if (!string.IsNullOrWhiteSpace(root)
                    && error.Contains(root, StringComparison.OrdinalIgnoreCase))
                {
                    return "Synthesis failed.";
                }
            }
            return error;
        }

        private void WriteBatchItemJson(
            Utf8JsonWriter writer,
            int index,
            string? id,
            TtsBatchItemResult r,
            int fallbackSampleRate,
            bool includeType)
        {
            writer.WriteStartObject();
            if (includeType)
                writer.WriteString("type", "item");
            writer.WriteNumber("index", index);
            writer.WriteString("id", id);
            writer.WriteString("text", r.Text);

            if (r.Success && r.Result != null)
            {
                int sampleRate = r.Result.SampleRate > 0 ? r.Result.SampleRate : fallbackSampleRate;
                double audioSeconds = sampleRate > 0 ? (double)r.Result.Audio.Length / sampleRate : 0;
                // 32-bit IEEE float WAV header is 58 bytes (RIFF + fmt + fact + data); reserve 64 bytes to avoid LOH resize.
                using var ms = new MemoryStream(64 + r.Result.Audio.Length * 4);
                AudioHelper.SaveWav(ms, r.Result.Audio, sampleRate);
                ReadOnlySpan<byte> wavBytes = ms.TryGetBuffer(out var wavSegment)
                    ? wavSegment.AsSpan()
                    : ms.ToArray();

                writer.WriteBoolean("success", true);
                writer.WriteNull("error");
                writer.WriteNumber("sampleRate", sampleRate);
                writer.WriteNumber("audioDurationSec", audioSeconds);
                if (r.Result.Stats is { } stats)
                    writer.WriteNumber("synthesisTimeMs", stats.TotalMs);
                else
                    writer.WriteNull("synthesisTimeMs");
                writer.WriteNumber("tokenCount", r.Result.TokenCount);
                writer.WriteBase64String("wavBase64", wavBytes);
            }
            else
            {
                writer.WriteBoolean("success", false);
                writer.WriteString("error", SanitizeBatchError(r.Error));
                writer.WriteNull("sampleRate");
                writer.WriteNull("audioDurationSec");
                writer.WriteNull("synthesisTimeMs");
                writer.WriteNull("tokenCount");
                writer.WriteNull("wavBase64");
            }

            writer.WriteEndObject();
        }

        /// <summary>
        /// 流式语音合成（GET 方法，支持 ffplay 直接读取）。返回音频流 (PCM Float32)。
        /// 使用示例: ffplay -f f32le -ar 44100 -ac 1 "http://localhost:5000/api/tts/predict-stream?text=你好世界"
        /// </summary>
        /// <param name="text">待合成的文本</param>
        /// <param name="avatarId">音色 ID（可选）</param>
        /// <param name="referenceId">参考音频 ID（可选）</param>
        /// <param name="speed">语速 0.5-2.0（可选）</param>
        /// <param name="noiseScale">噪声系数（可选）</param>
        /// <param name="temperature">采样温度（可选）</param>
        /// <param name="topK">Top-K 采样（可选）</param>
        /// <param name="chunkSize">流式分块大小（可选）</param>
        /// <param name="sampleSteps">V5 Euler 步数 4/8/16/32（可选）</param>
        /// <param name="cfgRate">V5 CFG 系数 0-2（可选）</param>
        [HttpGet("predict-stream")]
        [TtsApiKey]
        [EnableRateLimiting(RateLimitingPolicyNames.Synthesis)]
        public async Task PredictStream(
            [FromQuery] string text,
            [FromQuery] string? avatarId = null,
            [FromQuery] string? referenceId = null,
            [FromQuery] float? speed = null,
            [FromQuery] float? noiseScale = null,
            [FromQuery] float? temperature = null,
            [FromQuery] int? topK = null,
            [FromQuery] int? chunkSize = null,
            [FromQuery] int? sampleSteps = null,
            [FromQuery] float? cfgRate = null,
            [FromQuery] List<string>? languages = null,
            [FromQuery] int? g2pPriorityMode = null,
            [FromQuery] int? sentencePauseMs = null,
            [FromQuery] int? boundaryFadeMs = null,
            [FromQuery] float? repetitionPenalty = null,
            [FromQuery] float? topP = null)
        {
            if (string.IsNullOrWhiteSpace(text))
            {
                Response.StatusCode = 400;
                await Response.WriteAsync("text parameter is required");
                return;
            }

            if (text.Length > MaxSynthesisTextLength)
            {
                Response.StatusCode = 400;
                await Response.WriteAsync($"Text length too large (max {MaxSynthesisTextLength} characters)");
                return;
            }

            var validationError = ValidateOptionValues(
                speed, noiseScale, temperature, topK, chunkSize, sampleSteps, cfgRate, g2pPriorityMode,
                sentencePauseMs, boundaryFadeMs, repetitionPenalty, topP);
            if (validationError != null)
            {
                Response.StatusCode = 400;
                await Response.WriteAsync(validationError);
                return;
            }

            var options = new TtsOptions
            {
                Speed = speed ?? _sdk.Config.Speed,
                NoiseScale = noiseScale ?? _sdk.Config.NoiseScale,
                Temperature = temperature ?? _sdk.Config.Temperature,
                TopK = topK ?? _sdk.Config.TopK,
                RepetitionPenalty = repetitionPenalty ?? _sdk.Config.RepetitionPenalty,
                TopP = topP ?? _sdk.Config.TopP,
                StreamingChunkSize = chunkSize ?? _sdk.Config.StreamingChunkSize,
                G2PPriorityMode = g2pPriorityMode,
                Languages = (languages != null && languages.Count > 0) ? languages : null,
                SampleSteps = sampleSteps,
                CfgRate = cfgRate,
                SentencePauseMs = sentencePauseMs,
                BoundaryFadeMs = boundaryFadeMs
            };

            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, DrainExpiredToken);
            var streamToken = linkedCts.Token;
            int sampleRate;
            try
            {
                sampleRate = await _sdk.GetSamplingRateAsync(avatarId, streamToken);
            }
            catch (OperationCanceledException)
            {
                if (!Response.HasStarted)
                {
                    Response.StatusCode = HttpContext.RequestAborted.IsCancellationRequested
                        ? 499
                        : StatusCodes.Status503ServiceUnavailable;
                }
                return;
            }

            bool headersWritten = false;
            try
            {
                await foreach (var chunk in _sdk.PredictStreamAsync(text, options, avatarId, referenceId, streamToken))
                {
                    if (!headersWritten)
                    {
                        headersWritten = true;
                        Response.ContentType = "audio/pcm";
                        Response.Headers.Append("Content-Disposition", "inline; filename=\"stream.pcm\"");
                        Response.Headers.Append("Cache-Control", "no-cache, no-transform");
                        Response.Headers.Append("X-Accel-Buffering", "no");
                        Response.Headers.Append("X-Audio-Sample-Rate", sampleRate.ToString());
                        Response.Headers.Append("X-Audio-Channels", "1");
                        Response.Headers.Append("X-Audio-Format", "f32le");
                        HttpContext.Features.Get<IHttpResponseBodyFeature>()?.DisableBuffering();
                    }
                    byte[] bytes = new byte[chunk.Length * 4];
                    Buffer.BlockCopy(chunk, 0, bytes, 0, bytes.Length);
                    await Response.Body.WriteAsync(bytes, streamToken);
                    await Response.Body.FlushAsync(streamToken);
                }
            }
            catch (OperationCanceledException)
            {
                if (!Response.HasStarted)
                {
                    Response.StatusCode = HttpContext.RequestAborted.IsCancellationRequested
                        ? 499
                        : StatusCodes.Status503ServiceUnavailable;
                }
            }
        }

        /// <summary>
        /// 创建流式合成会话。返回会话 ID、一次性能力令牌和流式播放 URL。
        /// </summary>
        /// <param name="request">合成请求</param>
        [HttpPost("stream/create")]
        [TtsApiKey]
        [EnableRateLimiting(RateLimitingPolicyNames.Synthesis)]
        public async Task<IActionResult> CreateStreamSession([FromBody] TtsRequest? request)
        {
            if (IsShuttingDown)
            {
                Response.Headers.RetryAfter = StreamRetryAfterSeconds;
                return StatusCode(StatusCodes.Status503ServiceUnavailable, new
                {
                    error = "Server is shutting down. Please retry on another instance."
                });
            }

            if (request == null || string.IsNullOrWhiteSpace(request.Text))
                return BadRequest(new { error = "Text cannot be empty" });

            if (request.Text.Length > MaxStreamTextLength)
                return BadRequest(new { error = $"Text length too large (max {MaxStreamTextLength} characters)" });

            if (ValidateRequestOptions(request) is { } validationError)
                return BadRequest(new { error = validationError });

            if (HttpContext.RequestAborted.IsCancellationRequested)
            {
                Response.StatusCode = 499;
                return new EmptyResult();
            }

            // Reserve the stream slot before resolving sampling rate: resolving may cold-load a
            // model pool (and LRU-evict idle pools), which must not happen for requests that will
            // be rejected by capacity/shutdown admission.
            if (!_sessionManager.TryCreateSession(
                    request.Text,
                    request.AvatarId,
                    request.ReferenceId,
                    request.Speed ?? _sdk.Config.Speed,
                    request.NoiseScale ?? _sdk.Config.NoiseScale,
                    request.Temperature ?? _sdk.Config.Temperature,
                    request.TopK ?? _sdk.Config.TopK,
                    request.StreamingChunkSize ?? _sdk.Config.StreamingChunkSize,
                    request.G2PPriorityMode,
                    request.Languages,
                    out var created,
                    request.SampleSteps,
                    request.CfgRate,
                    request.SentencePauseMs,
                    request.BoundaryFadeMs,
                    request.RepetitionPenalty ?? _sdk.Config.RepetitionPenalty,
                    request.TopP ?? _sdk.Config.TopP))
            {
                Response.Headers.RetryAfter = StreamRetryAfterSeconds;
                if (IsShuttingDown)
                {
                    return StatusCode(StatusCodes.Status503ServiceUnavailable, new
                    {
                        error = "Server is shutting down. Please retry on another instance."
                    });
                }

                return StatusCode(StatusCodes.Status429TooManyRequests, new
                {
                    error = "Too many active stream sessions. Please retry later."
                });
            }

            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, DrainExpiredToken);

            var ct = linkedCts.Token;
            int sampleRate;
            try
            {
                sampleRate = await _sdk.GetSamplingRateAsync(request.AvatarId, ct);
            }
            catch (OperationCanceledException)
            {
                _sessionManager.RemoveSession(created.SessionId);
                if (!Response.HasStarted)
                {
                    if (HttpContext.RequestAborted.IsCancellationRequested)
                    {
                        Response.StatusCode = 499;
                        return new EmptyResult();
                    }

                    Response.Headers.RetryAfter = StreamRetryAfterSeconds;
                    return StatusCode(StatusCodes.Status503ServiceUnavailable, new
                    {
                        error = "Server is shutting down. Please retry on another instance."
                    });
                }
                return new EmptyResult();
            }
            catch
            {
                _sessionManager.RemoveSession(created.SessionId);
                throw;
            }

            var streamUrl = Url?.Action(nameof(GetStream), new { sessionId = created.SessionId })
                ?? $"/api/tts/stream/{created.SessionId}";

            return Ok(new
            {
                sessionId = created.SessionId,
                sessionToken = created.SessionToken,
                streamUrl,
                contentType = "audio/pcm",
                sampleRate,
                channels = 1,
                format = "f32le"
            });
        }


        /// <summary>
        /// 获取流式音频数据。返回 PCM Float32 音频流。
        /// 需要通过 Authorization: Bearer &lt;token&gt; 或 X-Stream-Token 请求头提供会话能力令牌。
        /// 同一会话只允许被原子启动一次；并发/重复请求返回 409 Conflict。
        /// </summary>
        /// <param name="sessionId">会话 ID</param>
        [HttpGet("stream/{sessionId}")]
        [EnableRateLimiting(RateLimitingPolicyNames.Synthesis)]
        public async Task GetStream(string sessionId)
        {
            var providedTokens = ExtractStreamTokens(Request);
            if (providedTokens.Count == 0)
            {
                Response.Headers.WWWAuthenticate = "Bearer";
                Response.StatusCode = StatusCodes.Status401Unauthorized;
                await Response.WriteAsJsonAsync(new
                {
                    error = "Stream session token is required. Provide Authorization: Bearer <token> or X-Stream-Token: <token>."
                });
                return;
            }

            var access = _sessionManager.TryStartSession(sessionId, providedTokens, out var session);
            if (access != StreamSessionAccessResult.Success || session == null)
            {
                if (access == StreamSessionAccessResult.Unauthorized)
                {
                    Response.StatusCode = StatusCodes.Status403Forbidden;
                    await Response.WriteAsJsonAsync(new { error = "Invalid stream session token." });
                }
                else if (access == StreamSessionAccessResult.AlreadyStarted)
                {
                    Response.StatusCode = StatusCodes.Status409Conflict;
                    await Response.WriteAsJsonAsync(new { error = "Stream session has already been started or completed." });
                }
                else
                {
                    Response.StatusCode = StatusCodes.Status404NotFound;
                }
                return;
            }

            CancellationToken sessionToken = CancellationToken.None;
            try
            {
                if (!session.TryGetCancellationToken(out sessionToken))
                {
                    Response.StatusCode = StatusCodes.Status409Conflict;
                    await Response.WriteAsJsonAsync(new { error = "Stream session is no longer active." });
                    return;
                }

                using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(sessionToken, HttpContext.RequestAborted, DrainExpiredToken);
                var streamToken = linkedCts.Token;
                int sampleRate = await _sdk.GetSamplingRateAsync(session.AvatarId, streamToken);

                var options = new TtsOptions
                {
                    Speed = session.Speed,
                    NoiseScale = session.NoiseScale,
                    Temperature = session.Temperature,
                    TopK = session.TopK,
                    RepetitionPenalty = session.RepetitionPenalty,
                    TopP = session.TopP,
                    StreamingChunkSize = session.StreamingChunkSize,
                    G2PPriorityMode = session.G2PPriorityMode,
                    Languages = session.Languages,
                    SampleSteps = session.SampleSteps,
                    CfgRate = session.CfgRate,
                    SentencePauseMs = session.SentencePauseMs,
                    BoundaryFadeMs = session.BoundaryFadeMs
                };

                bool headersWritten = false;
                await foreach (var chunk in _sdk.PredictStreamAsync(session.Text, options, session.AvatarId, session.ReferenceId, streamToken))
                {
                    if (!headersWritten)
                    {
                        headersWritten = true;
                        Response.ContentType = "audio/pcm";
                        Response.Headers.Append("Content-Disposition", $"inline; filename=\"{sessionId}.pcm\"");
                        Response.Headers.Append("Cache-Control", "no-cache, no-transform");
                        Response.Headers.Append("X-Accel-Buffering", "no");
                        Response.Headers.Append("X-Audio-Sample-Rate", sampleRate.ToString());
                        Response.Headers.Append("X-Audio-Channels", "1");
                        Response.Headers.Append("X-Audio-Format", "f32le");
                        HttpContext.Features.Get<IHttpResponseBodyFeature>()?.DisableBuffering();
                    }
                    _sessionManager.TouchSession(sessionId);
                    byte[] bytes = new byte[chunk.Length * 4];
                    Buffer.BlockCopy(chunk, 0, bytes, 0, bytes.Length);
                    await Response.Body.WriteAsync(bytes, streamToken);
                    await Response.Body.FlushAsync(streamToken);
                }

                _sessionManager.CompleteSession(sessionId);
            }
            catch (OperationCanceledException)
            {
                if (!Response.HasStarted)
                {
                    bool isClientOrSessionAbort = HttpContext.RequestAborted.IsCancellationRequested
                        || (sessionToken.IsCancellationRequested && !DrainExpiredToken.IsCancellationRequested);
                    if (isClientOrSessionAbort)
                    {
                        Response.StatusCode = 499;
                        await Response.WriteAsync("Stream cancelled by client");
                    }
                    else
                    {
                        Response.StatusCode = StatusCodes.Status503ServiceUnavailable;
                        await Response.WriteAsync(
                            DrainExpiredToken.IsCancellationRequested
                                ? "Stream cancelled due to server shutdown"
                                : "Stream cancelled by server");
                    }
                }
            }
            finally
            {
                _sessionManager.RemoveSession(sessionId);
                // 若清理/取消线程已将会话移出字典但未释放 CTS，在此幂等释放。
                session.DisposeCancellationTokenSource();
            }
        }

        /// <summary>
        /// 取消流式合成会话。需要匹配的会话能力令牌或有效的管理员凭据。
        /// 活跃流只发取消信号，由 GetStream 的 finally 移除并释放；
        /// 未启动/已完成的会话立即移除并释放。
        /// </summary>
        /// <param name="sessionId">会话 ID</param>
        [HttpDelete("stream/{sessionId}")]
        public IActionResult CancelStreamSession(string sessionId)
        {
            var adminGuard = ResolveAdminGuard();
            if (adminGuard.HasValidAdminCredentials(HttpContext))
            {
                if (!_sessionManager.CancelSession(sessionId))
                    return NotFound(new { error = "Session not found" });

                return Ok(new { message = "Session cancelled" });
            }

            var providedTokens = ExtractStreamTokens(Request);
            if (providedTokens.Count == 0)
            {
                if (!string.IsNullOrWhiteSpace(Request.Headers["X-Admin-Key"].ToString()))
                {
                    return StatusCode(StatusCodes.Status403Forbidden, new
                    {
                        error = "Invalid admin API key or admin endpoints are disabled."
                    });
                }

                Response.Headers.WWWAuthenticate = "Bearer";
                return Unauthorized(new
                {
                    error = "Stream session token or valid admin API key is required."
                });
            }

            var cancelResult = _sessionManager.TryCancelSession(sessionId, providedTokens);
            return cancelResult switch
            {
                StreamSessionAccessResult.Success => Ok(new { message = "Session cancelled" }),
                StreamSessionAccessResult.Unauthorized => StatusCode(StatusCodes.Status403Forbidden, new
                {
                    error = "Invalid stream session token."
                }),
                _ => NotFound(new { error = "Session not found" })
            };
        }

        /// <summary>
        /// 获取所有活动的流式会话（仅管理员可用）。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("stream/sessions")]
        public IActionResult GetStreamSessions()
        {
            var now = DateTime.UtcNow;
            var sessions = _sessionManager.GetAllSessions()
                .Select(s => new
                {
                    s.SessionId,
                    s.Text,
                    s.AvatarId,
                    s.ReferenceId,
                    s.Speed,
                    s.SampleSteps,
                    s.CfgRate,
                    s.CreatedAt,
                    s.IsCompleted,
                    s.IsStarted,
                    s.IsStreaming,
                    s.IsActive,
                    s.LastActivityAt,
                    Age = (now - s.CreatedAt).TotalSeconds,
                    IdleSeconds = (now - (s.LastActivityAt == default ? s.CreatedAt : s.LastActivityAt)).TotalSeconds
                });

            return Ok(sessions);
        }


        /// <summary>
        /// 获取所有可用的音色列表。
        /// </summary>
        [HttpGet("avatars")]
        [TtsApiKey]
        public IActionResult GetAvatars()
        {
            return Ok(_sdk.Avatars.Select(a => new { a.Id, a.Name, a.Description, ReferenceCount = a.References.Count }));
        }

        /// <summary>
        /// 获取指定音色的详细信息，包括所有参考音频。
        /// </summary>
        /// <param name="avatarId">音色 ID</param>
        [HttpGet("avatars/{avatarId}")]
        [TtsApiKey]
        public IActionResult GetAvatar(string avatarId)
        {
            var avatar = _sdk.GetAvatar(avatarId);
            if (avatar == null)
                return NotFound(new { error = $"Avatar '{avatarId}' not found." });

            return Ok(new
            {
                avatar.Id,
                avatar.Name,
                avatar.Description,
                avatar.DefaultReferenceId,
                References = avatar.References.Select(r => new
                {
                    r.Id,
                    r.Name,
                    r.Text,
                    r.Language
                })
            });
        }

        /// <summary>
        /// 获取指定音色的所有参考音频。
        /// </summary>
        /// <param name="avatarId">音色 ID</param>
        [HttpGet("avatars/{avatarId}/refs")]
        [TtsApiKey]
        public IActionResult GetAvatarReferences(string avatarId)
        {
            var avatar = _sdk.GetAvatar(avatarId);
            if (avatar == null)
                return NotFound(new { error = $"Avatar '{avatarId}' not found." });

            return Ok(avatar.References.Select(r => new
            {
                r.Id,
                r.Name,
                r.Text,
                r.Language
            }));
        }

        /// <summary>
        /// 热重载配置。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("reload")]
        public async Task<IActionResult> Reload()
        {
            await _configMutationLock.WaitAsync();
            try
            {
                await _sdk.ReloadConfigAsync();
                ResolveCatalogCache().Clear();
                ClearConverterDepCache();
                return Ok(new { success = true, message = "Configuration reloaded successfully." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { success = false, message = FormatPublicErrorMessage(ex, nameof(Reload)) });
            }
            finally
            {
                _configMutationLock.Release();
            }
        }

        /// <summary>
        /// 获取引擎信息。
        /// </summary>
        [HttpGet("info")]
        [TtsApiKey]
        public IActionResult GetInfo()
        {
            var cfg = _sdk.Config;
            return Ok(new
            {
                Engine = cfg.UseEngineV2 ? "V2 (GPT-SoVITS-based)" : "V1 (Genie-TTS)",
                SamplingRate = _sdk.SamplingRate,
                Device = _sdk.ActiveDevice,
                Accelerator = cfg.UseEngineV2 ? cfg.V2Accelerator : "onnx",
                VulkanModules = cfg.UseEngineV2 ? cfg.VulkanModules : null,
                VulkanPrecision = cfg.UseEngineV2 ? cfg.VulkanPrecision : null,
                DefaultAvatarId = cfg.DefaultAvatarId,
                Avatars = _sdk.Avatars.Select(a => new { a.Id, a.Name })
            });
        }

        /// <summary>
        /// 获取健康状态。
        /// </summary>
        [HttpGet("status")]
        [TtsApiKey]
        public IActionResult GetStatus()
        {
            var cfg = _sdk.Config;
            return Ok(new
            {
                Status = "Online",
                Timestamp = DateTime.UtcNow,
                Initialized = _sdk.IsInitialized,
                Engine = cfg.UseEngineV2 ? "v2" : "v1",
                Accelerator = cfg.UseEngineV2 ? cfg.V2Accelerator : "onnx",
                SamplingRate = _sdk.SamplingRate,
                PoolCapacity = _sdk.PoolCapacity,
                GptStepBatchSize = cfg.GptStepBatchSize,
                ActiveLeases = _sdk.ActiveLeases,
                AvailableEngines = _sdk.AvailableEngines,
                DefaultAvatarId = cfg.DefaultAvatarId,
                ModelVersion = cfg.UseEngineV2 ? "v2" : "v1",
                Models = _sdk.GetModelPools()
            });
        }

        private static readonly JsonSerializerOptions ConfigResponseJsonOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        private static readonly JsonSerializerOptions ConfigDeserializeJsonOptions = new()
        {
            PropertyNameCaseInsensitive = true
        };

        /// <summary>
        /// 获取脱敏后的配置（不返回明文 AdminApiKey / OpenAIApiKey，附带配置状态布尔值）。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("config")]
        public IActionResult GetConfig()
        {
            return Ok(BuildRedactedConfigResponse(_sdk.Config));
        }

        /// <summary>
        /// 更新并保存配置（冻结安全敏感字段，禁止通过 HTTP 修改）。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("config")]
        public async Task<IActionResult> UpdateConfig([FromBody] JsonElement payload)
        {
            await _configMutationLock.WaitAsync();
            try
            {
                if (string.IsNullOrEmpty(TTSConfig.LoadedPath))
                    return StatusCode(500, new { success = false, message = "No config file loaded to save to." });

                if (payload.ValueKind != JsonValueKind.Object)
                    return BadRequest(new { success = false, error = "Configuration payload must be a JSON object.", message = "Configuration payload must be a JSON object." });

                var current = _sdk.Config;
                if (!ValidateFrozenConfigFields(payload, current, out var statusCode, out var errorMessage))
                    return StatusCode(statusCode, new { success = false, error = errorMessage, message = errorMessage });

                TTSConfig? newConfig;
                try
                {
                    newConfig = payload.Deserialize<TTSConfig>(ConfigDeserializeJsonOptions);
                }
                catch (JsonException ex)
                {
                    var detail = FormatPublicErrorMessage(ex, nameof(UpdateConfig), "Invalid configuration payload.");
                    return BadRequest(new { success = false, error = detail, message = "Invalid configuration payload." });
                }

                if (newConfig == null)
                    return BadRequest(new { success = false, error = "Configuration payload is empty.", message = "Configuration payload is empty." });

                if (AudioBoundaryStitcher.ValidateSettings(newConfig.SentencePauseMs, newConfig.BoundaryFadeMs) is { } boundaryError)
                    return BadRequest(new { success = false, error = boundaryError, message = boundaryError });

                PreserveFrozenConfigFields(newConfig, current);
                newConfig.ApplyEnvironmentOverrides();

                if (!WebInputValidation.TryValidateConfigForMutation(newConfig, out var validationError))
                    return BadRequest(new { success = false, error = validationError, message = validationError });

                var previousConfig = current.Clone();
                var updatedConfig = newConfig.Clone();
                await ApplyAndSaveConfigAsync(updatedConfig, previousConfig, TTSConfig.LoadedPath);
                return Ok(new { success = true, message = "Configuration updated and saved successfully." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { success = false, message = FormatPublicErrorMessage(ex, nameof(UpdateConfig)) });
            }
            finally
            {
                _configMutationLock.Release();
            }
        }

        /// <summary>
        /// 解析 config.template.yaml 路径：优先查找当前配置所在目录，其次回退到程序根目录。
        /// </summary>
        public static string? ResolveConfigTemplatePath(string loadedConfigPath, string? baseDirectory = null)
        {
            var configDir = Path.GetDirectoryName(Path.GetFullPath(loadedConfigPath));
            var configDirTemplate = Path.Combine(configDir ?? "", "config.template.yaml");
            if (System.IO.File.Exists(configDirTemplate))
                return configDirTemplate;

            var appBaseDir = baseDirectory ?? AppDomain.CurrentDomain.BaseDirectory;
            var appDirTemplate = Path.Combine(appBaseDir, "config.template.yaml");
            if (System.IO.File.Exists(appDirTemplate))
                return appDirTemplate;

            return null;
        }

        /// <summary>
        /// 重置设置为默认配置（保留安全敏感字段与环境变量密钥覆盖）。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("config/reset")]
        public async Task<IActionResult> ResetConfig()
        {
            await _configMutationLock.WaitAsync();
            try
            {
                if (string.IsNullOrEmpty(TTSConfig.LoadedPath))
                    return StatusCode(500, new { success = false, message = "No config file loaded." });

                var templatePath = ResolveConfigTemplatePath(TTSConfig.LoadedPath);
                if (templatePath == null)
                {
                    var configDir = Path.GetDirectoryName(Path.GetFullPath(TTSConfig.LoadedPath));
                    var primaryPath = Path.Combine(configDir ?? "", "config.template.yaml");
                    var fallbackPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "config.template.yaml");
                    ResolveLogger().LogWarning(
                        "[AstraTTS.Web] config.template.yaml not found at {PrimaryPath} or {FallbackPath}.",
                        primaryPath,
                        fallbackPath);
                    return StatusCode(404, new { success = false, message = "Default configuration template (config.template.yaml) was not found." });
                }

                var previousConfig = _sdk.Config.Clone();
                var resetConfig = TTSConfig.DeserializeFile(templatePath);
                PreserveFrozenConfigFields(resetConfig, previousConfig);
                resetConfig.ApplyEnvironmentOverrides();
                await ApplyAndSaveConfigAsync(resetConfig, previousConfig, TTSConfig.LoadedPath);

                return Ok(new { success = true, message = "Configuration reset to default successfully." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { success = false, message = FormatPublicErrorMessage(ex, nameof(ResetConfig)) });
            }
            finally
            {
                _configMutationLock.Release();
            }
        }

        internal static JsonObject BuildRedactedConfigResponse(TTSConfig config)
        {
            var node = JsonSerializer.SerializeToNode(config, ConfigResponseJsonOptions)?.AsObject()
                ?? new JsonObject();

            var keysToRemove = node
                .Select(kvp => kvp.Key)
                .Where(k => string.Equals(k, nameof(TTSConfig.AdminApiKey), StringComparison.OrdinalIgnoreCase)
                         || string.Equals(k, nameof(TTSConfig.OpenAIApiKey), StringComparison.OrdinalIgnoreCase)
                         || string.Equals(k, nameof(TTSConfig.TtsApiKey), StringComparison.OrdinalIgnoreCase))
                .ToList();
            foreach (var key in keysToRemove)
            {
                node.Remove(key);
            }

            node["adminApiKeyConfigured"] = !string.IsNullOrEmpty(config.AdminApiKey);
            node["openAIApiKeyConfigured"] = !string.IsNullOrEmpty(config.OpenAIApiKey);
            node["ttsApiKeyConfigured"] = !string.IsNullOrEmpty(config.TtsApiKey);
            return node;
        }

        private static bool ValidateFrozenConfigFields(
            JsonElement payload,
            TTSConfig current,
            out int statusCode,
            out string errorMessage)
        {
            statusCode = StatusCodes.Status200OK;
            errorMessage = string.Empty;

            foreach (var prop in payload.EnumerateObject())
            {
                if (string.Equals(prop.Name, nameof(TTSConfig.AdminApiKey), StringComparison.OrdinalIgnoreCase))
                {
                    if (!IsUnchangedSecretField(prop.Value, current.AdminApiKey, current.PersistedAdminApiKey))
                    {
                        statusCode = StatusCodes.Status403Forbidden;
                        errorMessage = $"AdminApiKey cannot be modified via HTTP API. Edit config.yaml on disk or set {TTSConfig.AdminApiKeyEnvVar}.";
                        return false;
                    }
                }
                else if (string.Equals(prop.Name, nameof(TTSConfig.OpenAIApiKey), StringComparison.OrdinalIgnoreCase))
                {
                    if (!IsUnchangedSecretField(prop.Value, current.OpenAIApiKey, current.PersistedOpenAIApiKey))
                    {
                        statusCode = StatusCodes.Status403Forbidden;
                        errorMessage = $"OpenAIApiKey cannot be modified via HTTP API. Edit config.yaml on disk or set {TTSConfig.OpenAIApiKeyEnvVar}.";
                        return false;
                    }
                }
                else if (string.Equals(prop.Name, nameof(TTSConfig.TtsApiKey), StringComparison.OrdinalIgnoreCase))
                {
                    if (!IsUnchangedSecretField(prop.Value, current.TtsApiKey, current.PersistedTtsApiKey))
                    {
                        statusCode = StatusCodes.Status403Forbidden;
                        errorMessage = $"TtsApiKey cannot be modified via HTTP API. Edit config.yaml on disk or set {TTSConfig.TtsApiKeyEnvVar}.";
                        return false;
                    }
                }
                else if (string.Equals(prop.Name, nameof(TTSConfig.EnableAdminEndpoints), StringComparison.OrdinalIgnoreCase))
                {
                    if (prop.Value.ValueKind != JsonValueKind.True && prop.Value.ValueKind != JsonValueKind.False)
                    {
                        statusCode = StatusCodes.Status400BadRequest;
                        errorMessage = "EnableAdminEndpoints must be a boolean.";
                        return false;
                    }
                    if (prop.Value.GetBoolean() != current.EnableAdminEndpoints)
                    {
                        statusCode = StatusCodes.Status403Forbidden;
                        errorMessage = "EnableAdminEndpoints cannot be modified via HTTP API. Edit config.yaml on disk.";
                        return false;
                    }
                }
                else if (string.Equals(prop.Name, nameof(TTSConfig.ConverterPython), StringComparison.OrdinalIgnoreCase))
                {
                    if (prop.Value.ValueKind != JsonValueKind.Null && prop.Value.ValueKind != JsonValueKind.String)
                    {
                        statusCode = StatusCodes.Status400BadRequest;
                        errorMessage = "ConverterPython must be a string or null.";
                        return false;
                    }
                    var incoming = prop.Value.ValueKind == JsonValueKind.Null ? null : prop.Value.GetString();
                    if (!string.Equals(incoming, current.ConverterPython, StringComparison.Ordinal))
                    {
                        statusCode = StatusCodes.Status403Forbidden;
                        errorMessage = "ConverterPython cannot be modified via HTTP API. Edit config.yaml on disk.";
                        return false;
                    }
                }
                else if (string.Equals(prop.Name, nameof(TTSConfig.ConverterUpstream), StringComparison.OrdinalIgnoreCase))
                {
                    if (prop.Value.ValueKind != JsonValueKind.Null && prop.Value.ValueKind != JsonValueKind.String)
                    {
                        statusCode = StatusCodes.Status400BadRequest;
                        errorMessage = "ConverterUpstream must be a string or null.";
                        return false;
                    }
                    var incoming = prop.Value.ValueKind == JsonValueKind.Null ? null : prop.Value.GetString();
                    if (!string.Equals(incoming, current.ConverterUpstream, StringComparison.Ordinal))
                    {
                        statusCode = StatusCodes.Status403Forbidden;
                        errorMessage = "ConverterUpstream cannot be modified via HTTP API. Edit config.yaml on disk.";
                        return false;
                    }
                }
                else if (string.Equals(prop.Name, nameof(TTSConfig.ResourcesDir), StringComparison.OrdinalIgnoreCase))
                {
                    if (prop.Value.ValueKind != JsonValueKind.String)
                    {
                        statusCode = StatusCodes.Status400BadRequest;
                        errorMessage = "ResourcesDir must be a string.";
                        return false;
                    }
                    if (!string.Equals(prop.Value.GetString(), current.ResourcesDir, StringComparison.Ordinal))
                    {
                        statusCode = StatusCodes.Status403Forbidden;
                        errorMessage = "ResourcesDir cannot be modified via HTTP API. Edit config.yaml on disk.";
                        return false;
                    }
                }
                else if (string.Equals(prop.Name, nameof(TTSConfig.AllowedBrowseRoots), StringComparison.OrdinalIgnoreCase))
                {
                    if (prop.Value.ValueKind == JsonValueKind.Null)
                    {
                        if (current.AllowedBrowseRoots != null)
                        {
                            statusCode = StatusCodes.Status403Forbidden;
                            errorMessage = "AllowedBrowseRoots cannot be modified via HTTP API. Edit config.yaml on disk.";
                            return false;
                        }
                    }
                    else if (prop.Value.ValueKind == JsonValueKind.Array)
                    {
                        var incomingRoots = new List<string>();
                        foreach (var item in prop.Value.EnumerateArray())
                        {
                            if (item.ValueKind != JsonValueKind.String)
                            {
                                statusCode = StatusCodes.Status400BadRequest;
                                errorMessage = "AllowedBrowseRoots entries must be strings.";
                                return false;
                            }
                            incomingRoots.Add(item.GetString()!);
                        }

                        if (current.AllowedBrowseRoots == null
                            || !incomingRoots.SequenceEqual(current.AllowedBrowseRoots, StringComparer.Ordinal))
                        {
                            statusCode = StatusCodes.Status403Forbidden;
                            errorMessage = "AllowedBrowseRoots cannot be modified via HTTP API. Edit config.yaml on disk.";
                            return false;
                        }
                    }
                    else
                    {
                        statusCode = StatusCodes.Status400BadRequest;
                        errorMessage = "AllowedBrowseRoots must be an array of strings or null.";
                        return false;
                    }
                }
            }

            return true;
        }

        private static bool IsUnchangedSecretField(JsonElement value, string? effectiveKey, string? persistedKey)
        {
            // 若服务端已配置密钥（来自磁盘或环境变量），拒绝任何显式提交该字段的请求，避免覆盖或探测密钥。
            if (!string.IsNullOrEmpty(effectiveKey) || !string.IsNullOrEmpty(persistedKey))
                return false;

            if (value.ValueKind == JsonValueKind.Null)
                return persistedKey == null;

            if (value.ValueKind == JsonValueKind.String)
                return string.IsNullOrEmpty(value.GetString()) && persistedKey == "";

            return false;
        }

        private static void PreserveFrozenConfigFields(TTSConfig target, TTSConfig current)
        {
            target.EnableAdminEndpoints = current.EnableAdminEndpoints;
            target.AdminApiKey = current.PersistedAdminApiKey;
            target.OpenAIApiKey = current.PersistedOpenAIApiKey;
            target.TtsApiKey = current.PersistedTtsApiKey;
            target.ConverterPython = current.ConverterPython;
            target.ConverterUpstream = current.ConverterUpstream;
            target.ResourcesDir = current.ResourcesDir;
            target.AllowedBrowseRoots = current.AllowedBrowseRoots != null
                ? new List<string>(current.AllowedBrowseRoots)
                : null;
        }


        // ============================================================
        // Avatar 管理接口
        // ============================================================

        /// <summary>
        /// 添加或更新音色。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("avatars")]
        public async Task<IActionResult> AddOrUpdateAvatar([FromBody] Avatar avatar)
        {
            if (avatar is null)
                return BadRequest(new { success = false, error = "Avatar body is required.", message = "Avatar body is required." });

            await _configMutationLock.WaitAsync();
            try
            {
                var updatedConfig = _sdk.Config.Clone();
                avatar.ModelId = string.IsNullOrWhiteSpace(avatar.ModelId)
                    ? null
                    : avatar.ModelId.Trim();
                if (!WebInputValidation.TryValidateAvatarForMutation(avatar, updatedConfig, out var validationError))
                    return BadRequest(new { success = false, error = validationError, message = validationError });

                var existing = updatedConfig.Avatars.Find(a => a.Id == avatar.Id);
                if (existing != null)
                {
                    updatedConfig.Avatars.Remove(existing);
                }
                avatar.References ??= new List<ReferenceAudio>();
                updatedConfig.Avatars.Add(avatar);

                return await SaveAndApplyConfigAsync(updatedConfig);
            }
            finally
            {
                _configMutationLock.Release();
            }
        }

        /// <summary>
        /// 删除音色。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpDelete("avatars/{id}")]
        public async Task<IActionResult> DeleteAvatar(string id)
        {
            if (!WebInputValidation.IsValidResourceId(id))
                return BadRequest(new { error = "Invalid avatar ID.", message = "Invalid avatar ID." });

            await _configMutationLock.WaitAsync();
            try
            {
                var updatedConfig = _sdk.Config.Clone();
                var avatar = updatedConfig.Avatars.Find(a => a.Id == id);
                if (avatar == null) return NotFound($"Avatar '{id}' not found.");

                updatedConfig.Avatars.Remove(avatar);
                if (updatedConfig.DefaultAvatarId == id)
                {
                    updatedConfig.DefaultAvatarId = updatedConfig.Avatars.FirstOrDefault()?.Id ?? "";
                }

                return await SaveAndApplyConfigAsync(updatedConfig);
            }
            finally
            {
                _configMutationLock.Release();
            }
        }

        /// <summary>
        /// 为指定音色添加/更新参考音频。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("avatars/{avatarId}/references")]
        public async Task<IActionResult> AddReference(string avatarId, [FromBody] ReferenceAudio reference)
        {
            await _configMutationLock.WaitAsync();
            try
            {
                var updatedConfig = _sdk.Config.Clone();
                if (!WebInputValidation.TryValidateReferenceForMutation(avatarId, reference, updatedConfig, out var validationError))
                    return BadRequest(new { success = false, error = validationError, message = validationError });

                var avatar = updatedConfig.Avatars.Find(a => a.Id == avatarId);
                if (avatar == null) return NotFound($"Avatar '{avatarId}' not found.");

                var existing = avatar.References.Find(r => r.Id == reference.Id);
                if (existing != null)
                {
                    avatar.References.Remove(existing);
                }
                avatar.References.Add(reference);

                return await SaveAndApplyConfigAsync(updatedConfig);
            }
            finally
            {
                _configMutationLock.Release();
            }
        }

        /// <summary>
        /// 删除参考音频。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpDelete("avatars/{avatarId}/references/{refId}")]
        public async Task<IActionResult> DeleteReference(string avatarId, string refId)
        {
            if (!WebInputValidation.IsValidResourceId(avatarId) || !WebInputValidation.IsValidResourceId(refId))
                return BadRequest(new { error = "Invalid avatar or reference ID.", message = "Invalid avatar or reference ID." });

            await _configMutationLock.WaitAsync();
            try
            {
                var updatedConfig = _sdk.Config.Clone();
                var avatar = updatedConfig.Avatars.Find(a => a.Id == avatarId);
                if (avatar == null) return NotFound($"Avatar '{avatarId}' not found.");

                var reference = avatar.References.Find(r => r.Id == refId);
                if (reference == null) return NotFound($"Reference '{refId}' not found.");

                avatar.References.Remove(reference);
                return await SaveAndApplyConfigAsync(updatedConfig);
            }
            finally
            {
                _configMutationLock.Release();
            }
        }

        // ============================================================
        // 文件系统浏览接口
        // ============================================================

        /// <summary>
        /// 列出文件系统中可用的音色目录。
        /// 如果指定了 useV2 参数，会交叉验证 models_v1/models_v2 和 avatars 目录。
        /// </summary>
        /// <param name="useV2">null=返回所有avatars目录, true=交叉验证models_v2, false=交叉验证models_v1</param>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("fs/avatars")]
        public IActionResult ListAvatarDirectories([FromQuery] bool? useV2 = null)
        {
            var resourcesDir = _sdk.Config.ResourcesDir;
            var avatarsDir = _sdk.Config.AvatarsDir;

            // 如果没有指定引擎类型，返回 avatars 目录下所有子目录
            if (useV2 == null)
            {
                if (!Directory.Exists(avatarsDir))
                    return Ok(Array.Empty<object>());

                var all = Directory.GetDirectories(avatarsDir)
                    .Select(Path.GetFileName)
                    .Where(n => !string.IsNullOrEmpty(n))
                    .OrderBy(n => n)
                    .Select(n => new { id = n, hasModel = false, hasAvatar = true })
                    .ToArray();
                return Ok(all);
            }

            // 交叉验证：模型目录 + avatars 目录
            var modelsDir = Path.Combine(resourcesDir, useV2 == true ? "models_v2" : "models_v1");

            var modelIds = Directory.Exists(modelsDir)
                ? Directory.GetDirectories(modelsDir).Select(Path.GetFileName).Where(n => !string.IsNullOrEmpty(n)).Select(n => n!).ToHashSet()
                : new HashSet<string>();

            var avatarIds = Directory.Exists(avatarsDir)
                ? Directory.GetDirectories(avatarsDir).Select(Path.GetFileName).Where(n => !string.IsNullOrEmpty(n)).Select(n => n!).ToHashSet()
                : new HashSet<string>();

            // 合并所有发现的 ID
            var allIds = modelIds.Union(avatarIds).OrderBy(n => n);
            var result = allIds.Select(id => new
            {
                id,
                hasModel = modelIds.Contains(id),
                hasAvatar = avatarIds.Contains(id),
                valid = modelIds.Contains(id) && avatarIds.Contains(id)
            }).ToArray();

            return Ok(result);
        }

        /// <summary>
        /// 列出指定音色目录下 references/ 中的音频文件。
        /// </summary>
        /// <param name="avatarId">音色 ID / 目录名</param>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("fs/avatars/{avatarId}/references")]
        public IActionResult ListReferenceFiles(string avatarId)
        {
            if (!WebInputValidation.IsValidResourceId(avatarId))
                return BadRequest(new { error = "Invalid avatar ID.", message = "Invalid avatar ID." });

            var avatarsRoot = Path.GetFullPath(_sdk.Config.AvatarsDir);
            var refsDir = Path.GetFullPath(Path.Combine(avatarsRoot, avatarId, "references"));
            if (!WebInputValidation.IsPathWithinRoot(refsDir, avatarsRoot))
                return BadRequest(new { error = "Invalid avatar ID.", message = "Invalid avatar ID." });
            if (!Directory.Exists(refsDir))
                return Ok(Array.Empty<string>());

            var exts = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { ".wav", ".mp3", ".flac", ".ogg" };
            var files = Directory.GetFiles(refsDir)
                .Where(f => exts.Contains(Path.GetExtension(f)))
                .Select(Path.GetFileName)
                .OrderBy(n => n)
                .ToArray();

            return Ok(files);
        }

        private async Task<IActionResult> SaveAndApplyConfigAsync(TTSConfig updatedConfig)
        {
            try
            {
                if (string.IsNullOrEmpty(TTSConfig.LoadedPath))
                    return StatusCode(500, new { success = false, message = "Config path is null." });

                var previousConfig = _sdk.Config.Clone();
                await ApplyAndSaveConfigAsync(updatedConfig, previousConfig, TTSConfig.LoadedPath);
                return Ok(new { success = true, message = "Changes saved and reloaded." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { success = false, message = FormatPublicErrorMessage(ex, nameof(SaveAndApplyConfigAsync)) });
            }
        }

        private async Task ApplyAndSaveConfigAsync(TTSConfig updatedConfig, TTSConfig previousConfig, string configPath)
        {
            await _sdk.ApplyConfigAsync(updatedConfig);
            try
            {
                updatedConfig.Save(configPath);
            }
            catch
            {
                await TryRollbackConfigAsync(previousConfig);
                throw;
            }

            ResolveCatalogCache().Clear();
            ClearConverterDepCache();
        }

        private async Task TryRollbackConfigAsync(TTSConfig previousConfig)
        {
            try
            {
                await _sdk.ApplyConfigAsync(previousConfig);
            }
            catch
            {
                // Best-effort rollback: preserve the original disk-save exception for the caller.
            }
        }

        // =============================================================
        // Filesystem Browse & Converter Endpoints
        // =============================================================

        /// <summary>
        /// 浏览文件系统，列出文件和子目录。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("fs/browse")]
        public IActionResult BrowseFileSystem([FromQuery] string? path = null, [FromQuery] string? pattern = null)
        {
            try
            {
                if (WebInputValidation.ContainsNullChar(path))
                    return BadRequest(new { error = "Invalid path.", message = "Invalid path." });

                if (!string.IsNullOrWhiteSpace(pattern) && !WebInputValidation.IsValidBrowsePattern(pattern))
                    return BadRequest(new { error = "Invalid pattern.", message = "Invalid pattern." });

                var isWindows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows);
                var configuredRoots = _sdk.Config.AllowedBrowseRoots;
                var hasAllowListConfig = configuredRoots != null && configuredRoots.Any(r => !string.IsNullOrWhiteSpace(r));
                var allowedRoots = WebInputValidation.NormalizeBrowseRoots(configuredRoots);

                if (hasAllowListConfig && allowedRoots.Count == 0)
                    return StatusCode(403, new { error = "No valid allowed browse roots are configured.", message = "Browse is not permitted." });

                string dir;
                if (string.IsNullOrWhiteSpace(path))
                {
                    if (allowedRoots.Count > 0)
                    {
                        dir = allowedRoots.FirstOrDefault(Directory.Exists) ?? allowedRoots[0];
                    }
                    else
                    {
                        dir = isWindows ? Environment.GetFolderPath(Environment.SpecialFolder.Desktop) : "/";
                        // If default desktop doesn't exist (e.g., some Windows Server or headless), fallback to C: or /
                        if (!Directory.Exists(dir))
                            dir = isWindows ? "C:\\" : "/";
                    }
                }
                else
                {
                    dir = WebInputValidation.NormalizeBrowsePath(path!, isWindows);
                }

                string fullDir;
                try
                {
                    fullDir = Path.GetFullPath(dir);
                }
                catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
                {
                    return BadRequest(new { error = "Invalid path.", message = "Invalid path." });
                }

                if (allowedRoots.Count > 0
                    && !allowedRoots.Any(root => WebInputValidation.IsPathWithinRoot(fullDir, root)))
                {
                    return StatusCode(403, new { error = "Path is outside allowed browse roots.", message = "Path is outside allowed browse roots." });
                }

                if (!Directory.Exists(fullDir))
                    return BadRequest(new { error = "Directory does not exist", message = "Directory does not exist", path = fullDir });

                var dirInfo = new DirectoryInfo(fullDir);
                var entries = new List<object>();

                // Subdirectories
                foreach (var d in dirInfo.GetDirectories().OrderBy(d => d.Name))
                {
                    try { entries.Add(new { name = d.Name, fullPath = d.FullName, isDir = true, size = (long?)null }); }
                    catch { /* skip inaccessible */ }
                }

                // Files (optionally filtered)
                var files = string.IsNullOrWhiteSpace(pattern)
                    ? dirInfo.GetFiles()
                    : dirInfo.GetFiles(pattern);

                foreach (var f in files.OrderBy(f => f.Name))
                {
                    try { entries.Add(new { name = f.Name, fullPath = f.FullName, isDir = false, size = (long?)f.Length }); }
                    catch { /* skip inaccessible */ }
                }

                var parent = dirInfo.Parent?.FullName;
                if (parent != null && allowedRoots.Count > 0
                    && !allowedRoots.Any(root => WebInputValidation.IsPathWithinRoot(parent, root)))
                {
                    parent = null;
                }

                // Drive / root list for root navigation
                var drives = WebInputValidation.GetBrowseDrives(allowedRoots, isWindows);

                return Ok(new
                {
                    current = dirInfo.FullName,
                    parent,
                    drives,
                    entries
                });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { error = FormatPublicErrorMessage(ex, nameof(BrowseFileSystem)) });
            }
        }

        private static string? ValidateRequestOptions(TtsRequest request)
        {
            return ValidateOptionValues(
                request.Speed, request.NoiseScale, request.Temperature, request.TopK,
                request.StreamingChunkSize, request.SampleSteps, request.CfgRate, request.G2PPriorityMode,
                request.SentencePauseMs, request.BoundaryFadeMs,
                request.RepetitionPenalty, request.TopP);
        }

        private static string? ValidateOptionValues(
            float? speed, float? noiseScale, float? temperature, int? topK,
            int? chunkSize, int? sampleSteps, float? cfgRate, int? priorityMode,
            int? sentencePauseMs = null, int? boundaryFadeMs = null,
            float? repetitionPenalty = null, float? topP = null)
        {
            if (speed is float sp && (!float.IsFinite(sp) || sp < 0.5f || sp > 2.0f))
                return "speed must be a finite value between 0.5 and 2.0";
            if (noiseScale is float ns && (!float.IsFinite(ns) || ns < 0f || ns > 2f))
                return "noiseScale must be a finite value between 0 and 2";
            if (temperature is float tp && (!float.IsFinite(tp) || tp <= 0f || tp > 2f))
                return "temperature must be a finite value in (0, 2]";
            if (topK is int tk && (tk < 1 || tk > 50))
                return "topK must be between 1 and 50";
            if (chunkSize is int cs && (cs < 1 || cs > 256))
                return "chunkSize must be between 1 and 256";
            if (sampleSteps is int steps && steps != 4 && steps != 8 && steps != 16 && steps != 32)
                return "sampleSteps must be one of 4, 8, 16, 32";
            if (cfgRate is float rate && (!float.IsFinite(rate) || rate < 0f || rate > 2f))
                return "cfgRate must be a finite value between 0 and 2";
            if (priorityMode is int pm && (pm < 0 || pm > 2))
                return "g2pPriorityMode must be 0, 1 or 2";
            if (repetitionPenalty is float rp && (!float.IsFinite(rp) || rp < 1.0f || rp > 3.0f))
                return "repetitionPenalty must be a finite value between 1.0 and 3.0";
            if (topP is float p && (!float.IsFinite(p) || p <= 0f || p > 1.0f))
                return "topP must be a finite value in (0, 1]";
            if (AudioBoundaryStitcher.ValidateSettings(sentencePauseMs, boundaryFadeMs) is { } boundaryError)
                return boundaryError;
            return null;
        }

        // OpenFolder API has been removed as it is unnecessary for headless/remote server usage
        /// <summary>
        /// 获取模型转换器状态
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/status")]
        public IActionResult GetConverterStatus()
        {
            var converterDir = ConverterDirectoryResolver.Resolve(_sdk.Config.ResourcesDir, ConverterBaseDirectory);
            var pythonPath = ConverterPythonPolicy.ResolveDefaultPython(converterDir, _sdk.Config.ConverterPython);

            var v1Script = Path.Combine(converterDir, "v1_converter.py");
            var v2Script = Path.Combine(converterDir, "v2_converter.py");
            var nativeScript = Path.Combine(converterDir, "native_safetensors.py");
            var verifyScript = Path.Combine(converterDir, "verify_model_dir.py");
            var shellsDir = Path.Combine(converterDir, "templates");
            var templatesV2 = Path.Combine(_sdk.Config.ResourcesDir, "models_v2", "default");

            bool isPythonAvailable = ConverterPythonPolicy.IsExecutableAvailable(pythonPath);

            bool v1Available = isPythonAvailable && System.IO.File.Exists(v1Script) && Directory.Exists(shellsDir);
            bool v2Available = isPythonAvailable && System.IO.File.Exists(v2Script)
                && System.IO.File.Exists(nativeScript) && Directory.Exists(templatesV2);
            var verifierStatus = new ModelCatalogService(_sdk.Config, cache: ResolveCatalogCache())
            {
                ConverterBaseDirectory = ConverterBaseDirectory
            }.GetVerifierStatus();
            bool verifierAvailable = verifierStatus.Available;
            string? verifierError = verifierStatus.Error;

            return Ok(new
            {
                available = v1Available,
                pythonAvailable = isPythonAvailable,
                pythonPath,
                scriptPath = v1Script,
                shellsDir,
                converterDir,
                verifyScript,
                verifierAvailable,
                verifierError,
                v1 = new { script = v1Script, templates = shellsDir, available = v1Available },
                v2 = new { script = v2Script, nativeScript, templates = templatesV2, available = v2Available },
                v5 = new { script = v2Script, nativeScript, templates = templatesV2, available = v2Available }
            });
        }

        private sealed record ConverterDepCacheEntry(Dictionary<string, bool> Modules, DateTimeOffset ExpiresAt);

        private static readonly TimeSpan ConverterDepCacheTtl = TimeSpan.FromSeconds(60);

        private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, ConverterDepCacheEntry>
            _converterDepCache = new(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

        internal static void ClearConverterDepCache() => _converterDepCache.Clear();

        internal static bool TrySetConverterDepCacheExpiresAtForTest(string pythonPath, DateTimeOffset expiresAt)
        {
            if (!_converterDepCache.TryGetValue(pythonPath, out var entry))
                return false;
            _converterDepCache[pythonPath] = entry with { ExpiresAt = expiresAt };
            return true;
        }

        private static void TryKillProcessTree(Process? process)
        {
            if (process == null) return;
            try
            {
                if (!process.HasExited)
                    process.Kill(entireProcessTree: true);
            }
            catch (ObjectDisposedException) { /* process already disposed */ }
            catch (InvalidOperationException) { /* process already exited */ }
            catch (System.ComponentModel.Win32Exception) { /* access denied or terminating */ }
            catch { /* best effort cleanup */ }
        }

        /// <summary>
        /// 探测转换器 Python 环境的依赖（按解释器路径缓存，带 TTL：torch 等导入很慢）。
        /// v5 导出需要上游 GPT-SoVITS 的完整依赖链（transformers / librosa / x_transformers ...），
        /// 打包内置的 Python runtime 并不包含，所以允许调用方指定另一个解释器。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/probe")]
        public async Task<IActionResult> ProbeConverterDeps([FromQuery] string? python = null, [FromQuery] bool refresh = false)
        {
            var converterDir = ConverterDirectoryResolver.Resolve(_sdk.Config.ResourcesDir, ConverterBaseDirectory);
            var configuredPython = _sdk.Config.ConverterPython;
            var pythonPath = ConverterPythonPolicy.ResolveDefaultPython(converterDir, configuredPython);
            if (!string.IsNullOrWhiteSpace(python))
            {
                if (!ConverterPythonPolicy.TryResolveAllowedPython(python, converterDir, configuredPython, out var resolvedPython, out var pythonError))
                    return BadRequest(new { pythonPath = python, error = pythonError, message = pythonError });
                pythonPath = resolvedPython;
            }

            if (!refresh && _converterDepCache.TryGetValue(pythonPath, out var cached) && cached.ExpiresAt > DateTimeOffset.UtcNow)
                return Ok(new { pythonPath, modules = cached.Modules });

            const string code =
                "import importlib.util as u, json;" +
                "mods=['torch','onnx','onnxruntime','numpy','safetensors','transformers','librosa','soundfile','x_transformers'];" +
                "print(json.dumps({m: u.find_spec(m) is not None for m in mods}))";

            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = pythonPath,
                    WorkingDirectory = converterDir,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    StandardOutputEncoding = System.Text.Encoding.UTF8,
                    StandardErrorEncoding = System.Text.Encoding.UTF8
                };
                psi.ArgumentList.Add("-c");
                psi.ArgumentList.Add(code);
                psi.Environment["PYTHONIOENCODING"] = "utf-8";

                using var process = Process.Start(psi);
                if (process == null)
                    return Ok(new { pythonPath, modules = (Dictionary<string, bool>?)null, error = "无法启动 Python" });

                var requestAborted = HttpContext?.RequestAborted ?? CancellationToken.None;
                using var cts = CancellationTokenSource.CreateLinkedTokenSource(requestAborted);
                cts.CancelAfter(TimeSpan.FromSeconds(60));
                using var killReg = cts.Token.Register(() => TryKillProcessTree(process));

                var stdoutTask = process.StandardOutput.ReadToEndAsync(cts.Token);
                var stderrTask = process.StandardError.ReadToEndAsync(cts.Token);
                try
                {
                    await process.WaitForExitAsync(cts.Token);
                }
                catch (OperationCanceledException)
                {
                    TryKillProcessTree(process);
                    if (requestAborted.IsCancellationRequested)
                        return Ok(new { pythonPath, modules = (Dictionary<string, bool>?)null, error = "依赖探测已取消" });
                    return Ok(new { pythonPath, modules = (Dictionary<string, bool>?)null, error = "依赖探测超时" });
                }

                var stdout = await stdoutTask;
                _ = await stderrTask;

                var json = stdout.Trim();
                int start = json.IndexOf('{');
                if (start < 0)
                    return Ok(new { pythonPath, modules = (Dictionary<string, bool>?)null, error = "依赖探测无输出" });

                var modules = System.Text.Json.JsonSerializer.Deserialize<Dictionary<string, bool>>(json[start..])!
                              ?? new Dictionary<string, bool>();
                _converterDepCache[pythonPath] = new ConverterDepCacheEntry(modules, DateTimeOffset.UtcNow.Add(ConverterDepCacheTtl));
                return Ok(new { pythonPath, modules });
            }
            catch (OperationCanceledException)
            {
                return Ok(new { pythonPath, modules = (Dictionary<string, bool>?)null, error = "依赖探测已取消" });
            }
            catch (Exception ex)
            {
                return Ok(new { pythonPath, modules = (Dictionary<string, bool>?)null, error = FormatPublicErrorMessage(ex, nameof(ProbeConverterDeps), "依赖探测失败") });
            }
        }

        [AdminEndpoint]
        [HttpPost("fs/copy-file")]
        public IActionResult CopyFile([FromQuery] string sourcePath, [FromQuery] string targetDir)
        {
            try
            {
                if (string.IsNullOrWhiteSpace(sourcePath) || string.IsNullOrWhiteSpace(targetDir))
                    return BadRequest(new { error = "sourcePath and targetDir are required.", message = "sourcePath and targetDir are required." });
                if (WebInputValidation.ContainsNullChar(sourcePath) || WebInputValidation.ContainsNullChar(targetDir))
                    return BadRequest(new { error = "Invalid path.", message = "Invalid path." });
                if (WebInputValidation.HasTraversalSegment(targetDir))
                    return BadRequest(new { error = "targetDir must not contain '..' segments.", message = "Invalid targetDir." });

                var fullSourcePath = Path.GetFullPath(sourcePath);
                if (!WebInputValidation.TryValidateBrowseRoot(fullSourcePath, _sdk.Config.AllowedBrowseRoots, out var browseRootError))
                {
                    return StatusCode(403, new
                    {
                        error = browseRootError,
                        message = browseRootError
                    });
                }

                if (!System.IO.File.Exists(fullSourcePath))
                    return BadRequest(new { error = "Source file does not exist.", message = "Source file does not exist." });

                var resourcesRoot = Path.GetFullPath(_sdk.Config.ResourcesDir);
                string physicalTargetDir;
                if (!Path.IsPathRooted(targetDir))
                {
                    if (targetDir.Replace('\\', '/').StartsWith("resources/", StringComparison.OrdinalIgnoreCase))
                    {
                        // 保留既有 resources/ 相对映射：映射到 SDK 配置的物理 ResourcesDir
                        var relativeToResources = targetDir.Substring("resources/".Length).TrimStart('\\', '/');
                        physicalTargetDir = Path.GetFullPath(Path.Combine(resourcesRoot, relativeToResources));
                    }
                    else
                    {
                        // 其它相对路径默认相对于程序运行目录（保持既有语义，随后由白名单校验拦截越界）
                        physicalTargetDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, targetDir));
                    }
                }
                else
                {
                    physicalTargetDir = Path.GetFullPath(targetDir);
                }

                if (!WebInputValidation.IsPathWithinRoot(physicalTargetDir, resourcesRoot))
                {
                    return StatusCode(403, new
                    {
                        error = "targetDir must resolve inside ResourcesDir.",
                        message = "targetDir must resolve inside ResourcesDir."
                    });
                }

                var fileName = Path.GetFileName(fullSourcePath);
                if (string.IsNullOrEmpty(fileName))
                    return BadRequest(new { error = "Invalid source file name.", message = "Invalid source file name." });

                var destPath = Path.GetFullPath(Path.Combine(physicalTargetDir, fileName));
                if (!WebInputValidation.IsPathWithinRoot(destPath, resourcesRoot))
                    return StatusCode(403, new { error = "Destination path escapes ResourcesDir.", message = "Invalid destination path." });

                if (!Directory.Exists(physicalTargetDir))
                    Directory.CreateDirectory(physicalTargetDir);

                System.IO.File.Copy(fullSourcePath, destPath, true);

                return Ok(new { success = true, fileName, destPath });
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
            {
                return BadRequest(new { error = FormatPublicErrorMessage(ex, nameof(CopyFile), "Invalid path."), message = "Invalid path." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { error = FormatPublicErrorMessage(ex, nameof(CopyFile)) });
            }
        }


        /// <summary>
        /// 启动模型转换进程，通过 SSE 流式推送日志。
        /// </summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("converter/run")]
        public async Task ConverterRun(
            [FromQuery] string? ckpt,
            [FromQuery] string? pth,
            [FromQuery] string avatarId,
            [FromQuery] string format = "v1",
            [FromQuery] string? vocoder = null,
            [FromQuery] string? modelVersion = null,
            [FromQuery] string? precision = null,
            [FromQuery] string? upstream = null,
            [FromQuery] string? python = null,
            [FromQuery] bool simplify = false,
            [FromQuery] bool quantize = false,
            [FromQuery] bool clean = true,
            [FromQuery] string? refAudio = null,
            [FromQuery] string? svEmb = null,
            [FromQuery] bool allowTemplateSvEmb = false)
        {
            using var shutdownLinkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, DrainExpiredToken);
            var requestAborted = shutdownLinkedCts.Token;
            if (!await ConverterRunLock.WaitAsync(0))
            {
                Response.StatusCode = StatusCodes.Status409Conflict;
                Response.ContentType = "application/json; charset=utf-8";
                if (!requestAborted.IsCancellationRequested)
                {
                    await Response.WriteAsync(
                        JsonSerializer.Serialize(new { error = "A model conversion is already in progress." }),
                        requestAborted);
                }
                return;
            }

            using var sseWriteLock = new SemaphoreSlim(1, 1);

            async Task SendEvent(string type, string data, string? status = null, object? verification = null, CancellationToken cancellationToken = default)
            {
                var ct = cancellationToken == default ? requestAborted : cancellationToken;
                if (ct.IsCancellationRequested)
                    return;

                bool acquired = false;
                try
                {
                    await sseWriteLock.WaitAsync(ct);
                    acquired = true;
                    if (ct.IsCancellationRequested)
                        return;

                    string payload;
                    if (verification != null)
                    {
                        payload = status == null
                            ? System.Text.Json.JsonSerializer.Serialize(new { type, data, verification })
                            : System.Text.Json.JsonSerializer.Serialize(new { type, data, status, verification });
                    }
                    else
                    {
                        payload = status == null
                            ? System.Text.Json.JsonSerializer.Serialize(new { type, data })
                            : System.Text.Json.JsonSerializer.Serialize(new { type, data, status });
                    }
                    await Response.WriteAsync($"data: {payload}\n\n", ct);
                    await Response.Body.FlushAsync(ct);
                }
                catch (OperationCanceledException)
                {
                    // Client disconnected mid-stream; stop writing SSE events.
                }
                catch (ObjectDisposedException) when (ct.IsCancellationRequested)
                {
                    // Response stream disposed on disconnect.
                }
                finally
                {
                    if (acquired)
                        sseWriteLock.Release();
                }
            }

            async Task SendKeepalive(CancellationToken cancellationToken)
            {
                if (cancellationToken.IsCancellationRequested || requestAborted.IsCancellationRequested)
                    return;

                bool acquired = false;
                try
                {
                    await sseWriteLock.WaitAsync(cancellationToken);
                    acquired = true;
                    if (cancellationToken.IsCancellationRequested || requestAborted.IsCancellationRequested)
                        return;

                    // Use requestAborted for the actual write/flush so stopping keepalives on
                    // normal process exit never truncates an in-flight keepalive frame.
                    await Response.WriteAsync(": keepalive\n\n", requestAborted);
                    await Response.Body.FlushAsync(requestAborted);
                }
                catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested || requestAborted.IsCancellationRequested)
                {
                    // Keepalive stopped or client disconnected mid-stream.
                }
                catch (ObjectDisposedException) when (cancellationToken.IsCancellationRequested || requestAborted.IsCancellationRequested)
                {
                    // Response stream disposed on disconnect.
                }
                finally
                {
                    if (acquired)
                        sseWriteLock.Release();
                }
            }

            async Task TrySendTerminalError(string errorMessage)
            {
                if (requestAborted.IsCancellationRequested) return;
                try
                {
                    await SendEvent("error", errorMessage);
                    await SendEvent("done", "Process finished with error.", "error");
                }
                catch (OperationCanceledException) { }
                catch (ObjectDisposedException) { }
            }

            bool processStarted = false;
            try
            {
                Response.ContentType = "text/event-stream";
                Response.Headers.Append("Cache-Control", "no-cache, no-transform");
                Response.Headers.Append("X-Accel-Buffering", "no");
                HttpContext.Features.Get<IHttpResponseBodyFeature>()?.DisableBuffering();
                // Resolve paths
                var isWindows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows);
                var converterDir = ConverterDirectoryResolver.Resolve(_sdk.Config.ResourcesDir, ConverterBaseDirectory);
                var configuredPython = _sdk.Config.ConverterPython;
                string pythonPath;
                if (!string.IsNullOrWhiteSpace(python))
                {
                    if (!ConverterPythonPolicy.TryResolveAllowedPython(python, converterDir, configuredPython, out var resolvedPython, out var pythonError))
                    {
                        await SendEvent("error", pythonError ?? "不允许的 Python 解释器");
                        await SendEvent("done", "Process finished with error.", "error");
                        return;
                    }
                    pythonPath = resolvedPython;
                    if (Path.IsPathRooted(pythonPath) && !System.IO.File.Exists(pythonPath))
                    {
                        await SendEvent("error", $"指定的 Python 解释器不存在: {python}");
                        await SendEvent("done", "Process finished with error.", "error");
                        return;
                    }
                    await SendEvent("info", $"使用指定的 Python 解释器: {pythonPath}");
                }
                else
                {
                    pythonPath = ConverterPythonPolicy.ResolveDefaultPython(converterDir, configuredPython);
                }
                if (Path.IsPathRooted(pythonPath) && !System.IO.File.Exists(pythonPath))
                {
                    await SendEvent("error", isWindows
                        ? "Windows Python runtime not found: " + pythonPath
                        : "Python interpreter not found: " + pythonPath);
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }

                format = (format ?? "v1").Trim().ToLowerInvariant();
                if (format != "v1" && format != "v2" && format != "v5")
                {
                    await SendEvent("error", $"未知的转换目标 '{format}'，仅支持 v1 / v2 / v5");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }
                if (string.IsNullOrWhiteSpace(avatarId))
                {
                    await SendEvent("error", "请填写目标音色 ID");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }
                if (!WebInputValidation.IsValidResourceId(avatarId))
                {
                    await SendEvent("error", "音色 ID 只能包含字母、数字、下划线、连字符和点，且不能包含路径分隔符或 '..'");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }

                // 校验用户提供的权重路径：先做 NUL / AllowedBrowseRoots 白名单（含符号链接）校验，
                // 再检查文件是否存在，避免越界路径泄露宿主机目录或文件存在性。
                async Task<(bool Ok, string? FullPath)> ValidateFileInput(string? value, string label)
                {
                    if (string.IsNullOrWhiteSpace(value)) return (true, null);
                    if (WebInputValidation.ContainsNullChar(value))
                    {
                        await SendEvent("error", $"{label} 路径包含非法字符");
                        await SendEvent("done", "Process finished with error.", "error");
                        return (false, null);
                    }
                    string fullPath;
                    try
                    {
                        fullPath = Path.GetFullPath(value);
                    }
                    catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
                    {
                        await SendEvent("error", $"{label} 路径无效");
                        await SendEvent("done", "Process finished with error.", "error");
                        return (false, null);
                    }
                    if (!WebInputValidation.TryValidateBrowseRoot(fullPath, _sdk.Config.AllowedBrowseRoots, out _))
                    {
                        await SendEvent("error", $"{label} 路径不在允许访问的目录范围内");
                        await SendEvent("done", "Process finished with error.", "error");
                        return (false, null);
                    }
                    if (!System.IO.File.Exists(fullPath))
                    {
                        await SendEvent("error", $"{label} 文件不存在");
                        await SendEvent("done", "Process finished with error.", "error");
                        return (false, null);
                    }
                    return (true, fullPath);
                }

                var (ckptOk, resolvedCkpt) = await ValidateFileInput(ckpt, "GPT 权重 (.ckpt)");
                if (!ckptOk) return;
                var (pthOk, resolvedPth) = await ValidateFileInput(pth, "SoVITS 权重 (.pth)");
                if (!pthOk) return;
                var (vocoderOk, resolvedVocoder) = await ValidateFileInput(vocoder, "声码器权重 (.pth)");
                if (!vocoderOk) return;
                var (refAudioOk, resolvedRefAudio) = await ValidateFileInput(refAudio, "说话人参考音频 (.wav)");
                if (!refAudioOk) return;
                var (svEmbOk, resolvedSvEmb) = await ValidateFileInput(svEmb, "说话人嵌入文件 (.npy)");
                if (!svEmbOk) return;

                if (!ConverterUpstreamPolicy.TryResolveAllowedUpstream(
                    upstream, _sdk.Config.ConverterUpstream, out var resolvedUpstream, out var upstreamError))
                {
                    await SendEvent("error", upstreamError ?? "不允许的上游源码目录");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }
                if (!string.IsNullOrWhiteSpace(resolvedUpstream)
                    && (format == "v5" || !string.IsNullOrWhiteSpace(upstream))
                    && !System.IO.Directory.Exists(resolvedUpstream))
                {
                    await SendEvent("error", "配置的上游源码目录不存在");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }

                var scriptName = format == "v1" ? "v1_converter.py" : "v2_converter.py";
                var scriptPath = Path.Combine(converterDir, scriptName);
                if (!System.IO.File.Exists(scriptPath))
                {
                    await SendEvent("error", $"转换脚本不存在: {scriptPath}");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }

                // v1 产出 models_v1/{id}（vits.onnx）；v2/v5 产出 models_v2/{id}
                var modelRoot = format == "v1" ? "models_v1" : "models_v2";
                var modelRootDir = Path.GetFullPath(Path.Combine(_sdk.Config.ResourcesDir, modelRoot));
                var outDir = Path.GetFullPath(Path.Combine(modelRootDir, avatarId));
                if (!WebInputValidation.IsPathWithinRoot(outDir, modelRootDir))
                {
                    await SendEvent("error", "输出目录必须位于模型资源目录内");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }
                var args = new List<string> { scriptPath };

                if (format == "v1")
                {
                    if (string.IsNullOrWhiteSpace(ckpt) || string.IsNullOrWhiteSpace(pth))
                    {
                        await SendEvent("error", "V1 转换需要 GPT 权重 (.ckpt) 与 SoVITS 权重 (.pth)");
                        await SendEvent("done", "Process finished with error.", "error");
                        return;
                    }

                    args.AddRange(new[]
                    {
                        "--ckpt", resolvedCkpt!, "--pth", resolvedPth!,
                        "--shells", Path.Combine(converterDir, "templates"),
                        "--out", outDir
                    });
                    if (simplify) args.Add("--simplify");
                    if (quantize) args.Add("--quantize");
                    if (clean) args.Add("--clean");
                }
                else
                {
                    // v2ProPlus / v5 共用 v2_converter.py（单一入口）
                    var templatesDir = Path.GetFullPath(Path.Combine(_sdk.Config.ResourcesDir, "models_v2", "default"));
                    if (string.Equals(avatarId.Trim(), "default", StringComparison.OrdinalIgnoreCase)
                        || WebInputValidation.IsSamePath(outDir, templatesDir))
                    {
                        await SendEvent("error",
                            "音色 ID \"default\" 为共享基础模型模板目录（resources/models_v2/default）保留，不能作为 v2/v5 转换输出目标，请使用其他音色 ID。");
                        await SendEvent("done", "Process finished with error.", "error");
                        return;
                    }
                    if (!Directory.Exists(templatesDir))
                    {
                        await SendEvent("error",
                            $"缺少共享基础模型目录: {templatesDir}。v2/v5 模型需要其中的 bert / ssl / gpt_encoder / gpt_step 等子图。");
                        await SendEvent("done", "Process finished with error.", "error");
                        return;
                    }
                    if (string.IsNullOrWhiteSpace(pth))
                    {
                        await SendEvent("error", "请选择 SoVITS 权重 (.pth)");
                        await SendEvent("done", "Process finished with error.", "error");
                        return;
                    }

                    args.AddRange(new[] { "--sovits", resolvedPth!, "--templates", templatesDir, "--out", outDir });

                    if (format == "v2")
                    {
                        if (string.IsNullOrWhiteSpace(resolvedCkpt))
                        {
                            await SendEvent("error", "v2ProPlus 转换需要 GPT 权重 (.ckpt)");
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }

                        var hasRefAudio = !string.IsNullOrWhiteSpace(resolvedRefAudio);
                        var hasSvEmb = !string.IsNullOrWhiteSpace(resolvedSvEmb);
                        if (hasRefAudio && hasSvEmb)
                        {
                            await SendEvent("error", "不能同时指定说话人参考音频 (refAudio) 与预计算嵌入文件 (svEmb)，请仅选择其一");
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }
                        if ((hasRefAudio || hasSvEmb) && allowTemplateSvEmb)
                        {
                            await SendEvent("error", "不能在指定参考音频或预计算 sv_emb.npy 的同时启用模板嵌入回退 (allowTemplateSvEmb)");
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }
                        if (!hasRefAudio && !hasSvEmb && !allowTemplateSvEmb)
                        {
                            await SendEvent("error", "v2ProPlus 转换需要提供说话人参考音频 (refAudio)、预计算 sv_emb.npy (svEmb)，或显式启用模板嵌入回退 (allowTemplateSvEmb)");
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }

                        args.AddRange(new[] { "--gpt", resolvedCkpt! });
                        if (hasRefAudio)
                        {
                            args.AddRange(new[] { "--ref_audio", resolvedRefAudio! });
                        }
                        else if (hasSvEmb)
                        {
                            args.AddRange(new[] { "--sv_emb", resolvedSvEmb! });
                        }
                        else if (allowTemplateSvEmb)
                        {
                            args.Add("--allow_template_sv_emb");
                        }
                    }
                    else
                    {
                        if (string.IsNullOrWhiteSpace(resolvedVocoder))
                        {
                            await SendEvent("error", "v5 转换需要 48 kHz 声码器权重 (vocoder.pth)");
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }

                        var version = string.IsNullOrWhiteSpace(modelVersion) ? "v5turbo" : modelVersion!.Trim();
                        if (version != "v5turbo" && version != "v5dev")
                        {
                            await SendEvent("error", $"未知的 v5 版本 '{version}'，仅支持 v5turbo / v5dev");
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }

                        var prec = string.IsNullOrWhiteSpace(precision) ? "fp16-weights" : precision!.Trim();
                        if (prec != "fp32" && prec != "fp16-weights")
                        {
                            await SendEvent("error", $"未知的导出精度 '{prec}'，仅支持 fp32 / fp16-weights");
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }

                        // 显式声明版本，避免转换器靠 checkpoint 结构探测（探测阶段缺依赖会误判回 v2 分支）；
                        // 同时开启 --strict-upstream 禁用 TEMP/TMP/TMPDIR 与当前目录的自动探测。
                        args.AddRange(new[] { "--vocoder", resolvedVocoder!, "--model_version", version, "--precision", prec, "--strict-upstream" });
                        if (!string.IsNullOrWhiteSpace(resolvedCkpt)) args.AddRange(new[] { "--gpt", resolvedCkpt! });
                        if (!string.IsNullOrWhiteSpace(resolvedUpstream)) args.AddRange(new[] { "--upstream", resolvedUpstream! });
                    }
                }

                await SendEvent("info", $"转换目标: {format switch
                {
                    "v1" => "V1 引擎 (vits.onnx)",
                    "v2" => "V2 引擎 · v2ProPlus (ONNX + native safetensors, 32 kHz)",
                    _ => $"V2 引擎 · {(string.IsNullOrWhiteSpace(modelVersion) ? "v5turbo" : modelVersion)} (ONNX + native safetensors, CFM 48 kHz)"
                }}");
                await SendEvent("info", $"输出目录: {outDir}");
                await SendEvent("info", $"命令: {Path.GetFileName(pythonPath)} " +
                                        string.Join(" ", args.Skip(1).Select(a => a.Contains(' ') ? $"\"{a}\"" : a)));

                var psi = new ProcessStartInfo
                {
                    FileName = pythonPath,
                    WorkingDirectory = converterDir,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    StandardOutputEncoding = System.Text.Encoding.UTF8,
                    StandardErrorEncoding = System.Text.Encoding.UTF8
                };
                // 用 ArgumentList 而不是拼字符串：路径带空格/引号时不会被截断
                foreach (var arg in args)
                    psi.ArgumentList.Add(arg);
                // Ensure Python output is unbuffered and uses UTF-8
                psi.Environment["PYTHONUNBUFFERED"] = "1";
                psi.Environment["PYTHONIOENCODING"] = "utf-8";

                using var process = Process.Start(psi);
                if (process == null)
                {
                    await SendEvent("error", "Failed to start converter process.");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }
                processStarted = true;

                using var timeoutCts = new CancellationTokenSource(ConverterTimeout);
                using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(requestAborted, timeoutCts.Token);
                var processToken = linkedCts.Token;
                using var keepaliveCts = CancellationTokenSource.CreateLinkedTokenSource(processToken);
                var keepaliveToken = keepaliveCts.Token;
                using var killReg = processToken.Register(() => TryKillProcessTree(process));

                Task? stdoutTask = null;
                Task? stderrTask = null;
                Task? keepaliveTask = null;
                try
                {
                    if (ConverterKeepaliveInterval > TimeSpan.Zero)
                    {
                        var keepaliveInterval = ConverterKeepaliveInterval;
                        keepaliveTask = Task.Run(async () =>
                        {
                            using var timer = new PeriodicTimer(keepaliveInterval);
                            try
                            {
                                while (await timer.WaitForNextTickAsync(keepaliveToken))
                                {
                                    await SendKeepalive(keepaliveToken);
                                }
                            }
                            catch (OperationCanceledException) when (keepaliveToken.IsCancellationRequested)
                            {
                                // Process exited, timed out, or request aborted.
                            }
                        }, CancellationToken.None);
                    }

                    // Read stdout and stderr concurrently; SSE writes are serialized via sseWriteLock
                    stdoutTask = Task.Run(async () =>
                    {
                        try
                        {
                            while (await process.StandardOutput.ReadLineAsync(processToken) is { } line)
                            {
                                await SendEvent("log", line);
                            }
                        }
                        catch (OperationCanceledException) when (processToken.IsCancellationRequested)
                        {
                            // Cancellation/timeout handled after tasks drain.
                        }
                        catch
                        {
                            try { linkedCts.Cancel(); } catch { /* ignore */ }
                            throw;
                        }
                    }, CancellationToken.None);

                    stderrTask = Task.Run(async () =>
                    {
                        try
                        {
                            while (await process.StandardError.ReadLineAsync(processToken) is { } line)
                            {
                                await SendEvent("warn", line);
                            }
                        }
                        catch (OperationCanceledException) when (processToken.IsCancellationRequested)
                        {
                            // Cancellation/timeout handled after tasks drain.
                        }
                        catch
                        {
                            try { linkedCts.Cancel(); } catch { /* ignore */ }
                            throw;
                        }
                    }, CancellationToken.None);

                    await Task.WhenAll(stdoutTask, stderrTask);
                    await process.WaitForExitAsync(processToken);
                    processToken.ThrowIfCancellationRequested();
                }
                catch (OperationCanceledException) when (timeoutCts.IsCancellationRequested && !requestAborted.IsCancellationRequested)
                {
                    try { keepaliveCts.Cancel(); } catch { /* ignore */ }
                    TryKillProcessTree(process);
                    if (keepaliveTask != null)
                    {
                        try { await keepaliveTask; } catch { /* ignore */ }
                    }
                    await SendEvent("error", $"Conversion timed out after {ConverterTimeout.TotalSeconds:F0}s.");
                    await SendEvent("done", "Process finished with error.", "error");
                    return;
                }
                catch (OperationCanceledException) when (requestAborted.IsCancellationRequested)
                {
                    try { keepaliveCts.Cancel(); } catch { /* ignore */ }
                    TryKillProcessTree(process);
                    return;
                }
                finally
                {
                    try { keepaliveCts.Cancel(); } catch { /* ignore */ }
                    TryKillProcessTree(process);
                    if (stdoutTask != null || stderrTask != null || keepaliveTask != null)
                    {
                        try
                        {
                            var pending = new List<Task>(3);
                            if (stdoutTask != null) pending.Add(stdoutTask);
                            if (stderrTask != null) pending.Add(stderrTask);
                            if (keepaliveTask != null) pending.Add(keepaliveTask);
                            await Task.WhenAll(pending);
                        }
                        catch
                        {
                            // Already propagated by outer block or expected on cancellation
                        }
                    }
                }

                if (process.ExitCode == 0)
                {
                    var catalogService = new ModelCatalogService(_sdk.Config, cache: ResolveCatalogCache())
                    {
                        ConverterBaseDirectory = ConverterBaseDirectory
                    };
                    var verifierStatus = format == "v1"
                        ? new ModelVerifierStatus(true, null)
                        : catalogService.GetVerifierStatus();
                    ModelCatalogEntry? verifiedEntry = null;
                    if (format == "v1" || verifierStatus.Available)
                    {
                        var expectedSource = format == "v1" ? "models_v1" : "models_v2";
                        verifiedEntry = await catalogService.GetModelAsync(
                            avatarId,
                            refresh: true,
                            ModelVerificationOptions.Default,
                            requestAborted,
                            preferredSource: expectedSource);
                    }

                    if (verifiedEntry != null && verifiedEntry.ValidationAvailable)
                    {
                        var verificationPayload = new
                        {
                            id = verifiedEntry.Id,
                            format = verifiedEntry.Format,
                            source = verifiedEntry.Source,
                            valid = verifiedEntry.Valid,
                            validationAvailable = verifiedEntry.ValidationAvailable,
                            validationError = verifiedEntry.ValidationError,
                            errorCount = verifiedEntry.ErrorCount,
                            warningCount = verifiedEntry.WarningCount,
                            errors = verifiedEntry.Errors.Take(10).ToArray(),
                            warnings = verifiedEntry.Warnings.Take(10).ToArray(),
                            validatedAt = verifiedEntry.ValidatedAt
                        };

                        var summaryText = verifiedEntry.Valid
                            ? (verifiedEntry.WarningCount > 0
                                ? $"模型结构校验通过（{verifiedEntry.Format}，{verifiedEntry.WarningCount} 条警告）"
                                : $"模型结构校验通过（{verifiedEntry.Format}）")
                            : $"模型结构校验未通过（{verifiedEntry.Format}，{verifiedEntry.ErrorCount} 个错误）";

                        await SendEvent("verification", summaryText, verification: verificationPayload);

                        foreach (var warning in verifiedEntry.Warnings)
                        {
                            await SendEvent("warn", $"[校验警告] {warning}");
                        }

                        if (!verifiedEntry.Valid)
                        {
                            foreach (var error in verifiedEntry.Errors)
                            {
                                await SendEvent("error", $"[校验失败] {error}");
                            }
                            await SendEvent("error", $"模型结构校验未通过（{verifiedEntry.ErrorCount} 个错误）");
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }

                        var passInfo = format == "v1"
                            ? $"V1 ONNX 模型结构校验通过（{verifiedEntry.Format}）"
                            : $"native safetensors 结构校验通过（{verifiedEntry.Format}，no-ORT V2 引擎可直接加载）";
                        await SendEvent("info", passInfo);
                    }
                    else if (format == "v1")
                    {
                        var missingV1Msg = "V1 模型目录校验失败：未能找到或验证输出目录。";
                        var failedV1Payload = new
                        {
                            id = avatarId,
                            format = "v1",
                            source = "models_v1",
                            valid = false,
                            validationAvailable = true,
                            validationError = (string?)null,
                            errorCount = 1,
                            warningCount = 0,
                            errors = new[] { "model directory: missing or unreadable" },
                            warnings = Array.Empty<string>(),
                            validatedAt = DateTimeOffset.UtcNow
                        };
                        await SendEvent("verification", missingV1Msg, verification: failedV1Payload);
                        await SendEvent("error", missingV1Msg);
                        await SendEvent("done", "Process finished with error.", "error");
                        return;
                    }
                    else if (format != "v1")
                    {
                        // 校验器不可用时回退到基础文件名检查，避免无 Python/脚本环境被完全锁死，同时通过 verification 事件告知前端。
                        var required = format == "v2"
                            ? new[] { "ssl.safetensors", "bert.safetensors", "gpt_encoder.safetensors", "gpt_step.safetensors", "vq_encoder.safetensors", "sovits.safetensors" }
                            : new[] { "ssl.safetensors", "bert.safetensors", "gpt_encoder.safetensors", "gpt_step.safetensors", "vq_encoder.safetensors", "v5_frontend.safetensors", "cfm_cond.safetensors", "cfm_step.safetensors", "v5_encp.safetensors", "vocoder.safetensors" };
                        var sharedBertPath = Path.Combine(
                            Path.GetFullPath(_sdk.Config.ResourcesDir),
                            "shared",
                            "v1_extra",
                            "bert",
                            "bert.safetensors");
                        var usedSharedBert = false;
                        var missing = new List<string>();
                        foreach (var f in required)
                        {
                            if (System.IO.File.Exists(Path.Combine(outDir, f)))
                                continue;
                            if (f == "bert.safetensors" && System.IO.File.Exists(sharedBertPath))
                            {
                                usedSharedBert = true;
                                continue;
                            }
                            missing.Add(f);
                        }
                        if (missing.Count > 0)
                        {
                            var missingMsg = "native safetensors 输出不完整，缺少: " + string.Join(", ", missing);
                            var failedPayload = new
                            {
                                id = avatarId,
                                format,
                                source = "models_v2",
                                valid = false,
                                validationAvailable = true,
                                validationError = (string?)null,
                                errorCount = missing.Count,
                                warningCount = 0,
                                errors = missing.Select(f => $"{f}: missing required file").ToArray(),
                                warnings = Array.Empty<string>(),
                                validatedAt = DateTimeOffset.UtcNow
                            };
                            await SendEvent("verification", missingMsg, verification: failedPayload);
                            await SendEvent("error", missingMsg);
                            await SendEvent("done", "Process finished with error.", "error");
                            return;
                        }
                        if (!System.IO.File.Exists(Path.Combine(outDir, "sv_emb.npy")))
                        {
                            if (format == "v2")
                            {
                                const string missingSvMsg = "缺少 sv_emb.npy；请确认已提供说话人参考音频、sv_emb.npy 或模板嵌入文件";
                                var failedPayload = new
                                {
                                    id = avatarId,
                                    format,
                                    source = "models_v2",
                                    valid = false,
                                    validationAvailable = true,
                                    validationError = (string?)null,
                                    errorCount = 1,
                                    warningCount = 0,
                                    errors = new[] { "sv_emb.npy: missing required file" },
                                    warnings = Array.Empty<string>(),
                                    validatedAt = DateTimeOffset.UtcNow
                                };
                                await SendEvent("verification", missingSvMsg, verification: failedPayload);
                                await SendEvent("error", missingSvMsg);
                                await SendEvent("done", "Process finished with error.", "error");
                                return;
                            }
                            await SendEvent("info", "sv_emb.npy 不存在（V5 引擎可选，已跳过）");
                        }

                        var fallbackWarnings = usedSharedBert
                            ? new[] { "bert.safetensors: not in model directory; using shared BERT at resources/shared/v1_extra/bert/bert.safetensors" }
                            : Array.Empty<string>();
                        var unavailableReason = verifiedEntry?.ValidationError
                            ?? verifierStatus.Error
                            ?? "Model verifier is unavailable.";
                        var unavailablePayload = new
                        {
                            id = avatarId,
                            format = verifiedEntry?.Format ?? format,
                            source = "models_v2",
                            valid = false,
                            validationAvailable = false,
                            validationError = unavailableReason,
                            errorCount = 0,
                            warningCount = fallbackWarnings.Length,
                            errors = Array.Empty<string>(),
                            warnings = fallbackWarnings,
                            validatedAt = DateTimeOffset.UtcNow
                        };
                        await SendEvent("verification", $"未校验（校验器不可用）: {unavailableReason}", verification: unavailablePayload);
                        foreach (var warning in fallbackWarnings)
                        {
                            await SendEvent("warn", $"[校验警告] {warning}");
                        }
                        await SendEvent("warn", $"模型结构校验不可用，已跳过深度校验: {unavailableReason}");
                        await SendEvent("info", "native safetensors 校验通过（校验器不可用，仅完成基础文件检查）");
                    }

                    // Auto-create references directory and invalidate model catalog cache only after verification succeeds
                    var refsDir = Path.Combine(_sdk.Config.AvatarsDir, avatarId, "references");
                    Directory.CreateDirectory(refsDir);
                    ResolveCatalogCache().Clear();

                    await SendEvent("success", $"Conversion completed successfully! Exit code: {process.ExitCode}");
                    await SendEvent("refs_dir", refsDir);
                    await SendEvent("done", "Process finished.", "success");
                }
                else
                {
                    await SendEvent("error", $"Conversion failed with exit code: {process.ExitCode}");
                    await SendEvent("done", "Process finished with error.", "error");
                }
            }
            catch (OperationCanceledException) when (requestAborted.IsCancellationRequested)
            {
                // Client disconnected or cancelled request; process tree has been terminated in finally.
            }
            catch (ObjectDisposedException)
            {
                // Response stream disposed during client disconnect.
            }
            catch (Exception ex)
            {
                var errorMessage = FormatPublicErrorMessage(ex, nameof(ConverterRun));
                await TrySendTerminalError(IsDevelopmentEnvironment() ? $"Exception: {errorMessage}" : errorMessage);
            }
            finally
            {
                if (processStarted)
                {
                    ResolveCatalogCache().Invalidate(avatarId);
                }
                ConverterRunLock.Release();
            }
        }
    }

}

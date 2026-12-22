using Microsoft.AspNetCore.Mvc;
using AstraTTS.Core.Core;
using AstraTTS.Core.Config;
using AstraTTS.Core.Utils;
using AstraTTS.Web.Models;
using AstraTTS.Web.Services;
using System.Diagnostics;

namespace AstraTTS.Web.Controllers
{
    /// <summary>
    /// TTS 合成控制器
    /// </summary>
    [ApiController]
    [Route("api/tts")]
    public class TtsController : ControllerBase
    {
        private readonly AstraTtsSdk _sdk;
        private readonly StreamSessionManager _sessionManager;

        public TtsController(AstraTtsSdk sdk, StreamSessionManager sessionManager)
        {
            _sdk = sdk;
            _sessionManager = sessionManager;
        }

        /// <summary>
        /// 全量语音合成。返回 WAV 文件。
        /// </summary>
        /// <param name="request">合成请求</param>
        [HttpPost("predict")]
        public async Task<IActionResult> Predict([FromBody] TtsRequest request)
        {
            if (string.IsNullOrWhiteSpace(request.Text))
                return BadRequest("Text cannot be empty");

            if (ValidateRequestOptions(request) is { } validationError)
                return BadRequest(validationError);

            var options = new TtsOptions
            {
                Speed = request.Speed ?? _sdk.Config.Speed,
                NoiseScale = request.NoiseScale ?? _sdk.Config.NoiseScale,
                Temperature = request.Temperature ?? _sdk.Config.Temperature,
                TopK = request.TopK ?? _sdk.Config.TopK,
                G2PPriorityMode = request.G2PPriorityMode,
                Languages = request.Languages,
                SampleSteps = request.SampleSteps,
                CfgRate = request.CfgRate
            };

            var sw = System.Diagnostics.Stopwatch.StartNew();
            var result = await _sdk.PredictAsync(request.Text, options, request.AvatarId, request.ReferenceId);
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
            [FromQuery] int? g2pPriorityMode = null)
        {
            if (string.IsNullOrWhiteSpace(text))
            {
                Response.StatusCode = 400;
                await Response.WriteAsync("text parameter is required");
                return;
            }

            var validationError = ValidateOptionValues(
                speed, noiseScale, temperature, topK, chunkSize, sampleSteps, cfgRate, g2pPriorityMode);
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
                StreamingChunkSize = chunkSize ?? _sdk.Config.StreamingChunkSize,
                G2PPriorityMode = g2pPriorityMode,
                Languages = (languages != null && languages.Count > 0) ? languages : null,
                SampleSteps = sampleSteps,
                CfgRate = cfgRate
            };

            Response.ContentType = "audio/pcm";
            Response.Headers.Append("Content-Disposition", "inline; filename=\"stream.pcm\"");
            Response.Headers.Append("X-Audio-Sample-Rate", _sdk.SamplingRate.ToString());
            Response.Headers.Append("X-Audio-Channels", "1");
            Response.Headers.Append("X-Audio-Format", "f32le");

            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted);
            var streamToken = linkedCts.Token;
            try
            {
                await foreach (var chunk in _sdk.PredictStreamAsync(text, options, avatarId, referenceId, streamToken))
                {
                    byte[] bytes = new byte[chunk.Length * 4];
                    Buffer.BlockCopy(chunk, 0, bytes, 0, bytes.Length);
                    await Response.Body.WriteAsync(bytes, streamToken);
                    await Response.Body.FlushAsync(streamToken);
                }
            }
            catch (OperationCanceledException)
            {
                if (!Response.HasStarted)
                    Response.StatusCode = 499;
            }
        }

        /// <summary>
        /// 创建流式合成会话。返回会话 ID 和流式播放 URL。
        /// </summary>
        /// <param name="request">合成请求</param>
        [HttpPost("stream/create")]
        public Task<IActionResult> CreateStreamSession([FromBody] TtsRequest request)
        {
            if (string.IsNullOrWhiteSpace(request.Text))
                return Task.FromResult<IActionResult>(BadRequest(new { error = "Text cannot be empty" }));

            if (ValidateRequestOptions(request) is { } validationError)
                return Task.FromResult<IActionResult>(BadRequest(new { error = validationError }));

            var sessionId = _sessionManager.CreateSession(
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
                    request.SampleSteps,
                    request.CfgRate
                );

            var streamUrl = Url.Action(nameof(GetStream), new { sessionId = sessionId });

            return Task.FromResult<IActionResult>(Ok(new
            {
                sessionId,
                streamUrl,
                contentType = "audio/pcm",
                sampleRate = _sdk.SamplingRate,
                channels = 1,
                format = "f32le"
            }));
        }


        /// <summary>
        /// 获取流式音频数据。返回 PCM Float32 音频流。
        /// </summary>
        /// <param name="sessionId">会话 ID</param>
        [HttpGet("stream/{sessionId}")]
        public async Task GetStream(string sessionId)
        {
            var session = _sessionManager.GetSession(sessionId);
            if (session == null)
            {
                Response.StatusCode = 404;
                return;
            }

            Response.ContentType = "audio/pcm";
            Response.Headers.Append("Content-Disposition", $"inline; filename=\"{sessionId}.pcm\"");
            Response.Headers.Append("X-Audio-Sample-Rate", _sdk.SamplingRate.ToString());
            Response.Headers.Append("X-Audio-Channels", "1");
            Response.Headers.Append("X-Audio-Format", "f32le");

            var options = new TtsOptions
            {
                Speed = session.Speed,
                NoiseScale = session.NoiseScale,
                Temperature = session.Temperature,
                TopK = session.TopK,
                StreamingChunkSize = session.StreamingChunkSize,
                G2PPriorityMode = session.G2PPriorityMode,
                Languages = session.Languages,
                SampleSteps = session.SampleSteps,
                CfgRate = session.CfgRate
            };

            var cancellationToken = session.CancellationTokenSource.Token;
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, HttpContext.RequestAborted);
            var streamToken = linkedCts.Token;
            try
            {
                await foreach (var chunk in _sdk.PredictStreamAsync(session.Text, options, session.AvatarId, session.ReferenceId, streamToken))
                {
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
                    Response.StatusCode = 499;
                    await Response.WriteAsync("Stream cancelled by client");
                }
            }
            finally
            {
                _sessionManager.RemoveSession(sessionId);
            }
        }

        /// <summary>
        /// 取消流式合成会话。
        /// </summary>
        /// <param name="sessionId">会话 ID</param>
        [HttpDelete("stream/{sessionId}")]
        public IActionResult CancelStreamSession(string sessionId)
        {
            var session = _sessionManager.GetSession(sessionId);
            if (session == null)
                return NotFound(new { error = "Session not found" });

            _sessionManager.CancelSession(sessionId);
            _sessionManager.RemoveSession(sessionId);

            return Ok(new { message = "Session cancelled" });
        }

        /// <summary>
        /// 获取所有活动的流式会话。
        /// </summary>
        [HttpGet("stream/sessions")]
        public IActionResult GetStreamSessions()
        {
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
                    Age = (DateTime.UtcNow - s.CreatedAt).TotalSeconds
                });

            return Ok(sessions);
        }


        /// <summary>
        /// 获取所有可用的音色列表。
        /// </summary>
        [HttpGet("avatars")]
        public IActionResult GetAvatars()
        {
            return Ok(_sdk.Avatars.Select(a => new { a.Id, a.Name, a.Description, ReferenceCount = a.References.Count }));
        }

        /// <summary>
        /// 获取指定音色的详细信息，包括所有参考音频。
        /// </summary>
        /// <param name="avatarId">音色 ID</param>
        [HttpGet("avatars/{avatarId}")]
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
                    r.Language,
                    r.AudioPath
                })
            });
        }

        /// <summary>
        /// 获取指定音色的所有参考音频。
        /// </summary>
        /// <param name="avatarId">音色 ID</param>
        [HttpGet("avatars/{avatarId}/refs")]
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
                r.Language,
                r.AudioPath
            }));
        }

        /// <summary>
        /// 热重载配置。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("reload")]
        public async Task<IActionResult> Reload()
        {
            try
            {
                await _sdk.ReloadConfigAsync();
                return Ok(new { success = true, message = "Configuration reloaded successfully." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { success = false, message = ex.Message });
            }
        }

        /// <summary>
        /// 获取引擎信息。
        /// </summary>
        [HttpGet("info")]
        public IActionResult GetInfo()
        {
            var cfg = _sdk.Config;
            bool vulkanRequested = string.Equals(cfg.V2Accelerator, "vulkan", StringComparison.OrdinalIgnoreCase)
                || string.Equals(cfg.V2Accelerator, "auto", StringComparison.OrdinalIgnoreCase);
            return Ok(new
            {
                Engine = cfg.UseEngineV2 ? "V2 (GPT-SoVITS-based)" : "V1 (Genie-TTS)",
                SamplingRate = _sdk.SamplingRate,
                Device = cfg.UseEngineV2 ? (vulkanRequested ? "Vulkan/CPU" : "CPU") : "ONNX Runtime",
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
                ActiveLeases = _sdk.ActiveLeases,
                AvailableEngines = _sdk.AvailableEngines,
                DefaultAvatarId = cfg.DefaultAvatarId,
                ModelVersion = cfg.ModelsV2Dir
            });
        }

        /// <summary>
        /// 获取完整配置。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("config")]
        public IActionResult GetConfig()
        {
            return Ok(_sdk.Config);
        }

        /// <summary>
        /// 更新并保存配置。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("config")]
        public async Task<IActionResult> UpdateConfig([FromBody] TTSConfig newConfig)
        {
            try
            {
                if (string.IsNullOrEmpty(TTSConfig.LoadedPath))
                    return StatusCode(500, new { success = false, message = "No config file loaded to save to." });

                newConfig.Save(TTSConfig.LoadedPath);
                await _sdk.ReloadConfigAsync();
                return Ok(new { success = true, message = "Configuration updated and saved successfully." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { success = false, message = ex.Message });
            }
        }

        /// <summary>
        /// 重置设置为默认配置
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("config/reset")]
        public async Task<IActionResult> ResetConfig()
        {
            try
            {
                if (string.IsNullOrEmpty(TTSConfig.LoadedPath))
                    return StatusCode(500, new { success = false, message = "No config file loaded." });

                var configDir = Path.GetDirectoryName(Path.GetFullPath(TTSConfig.LoadedPath));
                var templatePath = Path.Combine(configDir ?? "", "config.template.yaml");

                if (!System.IO.File.Exists(templatePath))
                {
                    return StatusCode(404, new { success = false, message = $"config.template.yaml not found at {templatePath}." });
                }

                System.IO.File.Copy(templatePath, TTSConfig.LoadedPath, true);
                await _sdk.ReloadConfigAsync();

                return Ok(new { success = true, message = "Configuration reset to default successfully." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { success = false, message = ex.Message });
            }
        }


        // ============================================================
        // Avatar 管理接口
        // ============================================================

        /// <summary>
        /// 添加或更新音色。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("avatars")]
        public async Task<IActionResult> AddOrUpdateAvatar([FromBody] Avatar avatar)
        {
            if (string.IsNullOrEmpty(avatar.Id)) return BadRequest("Avatar ID is required.");

            var existing = _sdk.Config.Avatars.Find(a => a.Id == avatar.Id);
            if (existing != null)
            {
                _sdk.Config.Avatars.Remove(existing);
            }
            _sdk.Config.Avatars.Add(avatar);

            return await SaveAndReloadConfig();
        }

        /// <summary>
        /// 删除音色。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpDelete("avatars/{id}")]
        public async Task<IActionResult> DeleteAvatar(string id)
        {
            var avatar = _sdk.Config.Avatars.Find(a => a.Id == id);
            if (avatar == null) return NotFound($"Avatar '{id}' not found.");

            _sdk.Config.Avatars.Remove(avatar);
            if (_sdk.Config.DefaultAvatarId == id)
            {
                _sdk.Config.DefaultAvatarId = _sdk.Config.Avatars.FirstOrDefault()?.Id ?? "";
            }

            return await SaveAndReloadConfig();
        }

        /// <summary>
        /// 为指定音色添加/更新参考音频。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("avatars/{avatarId}/references")]
        public async Task<IActionResult> AddReference(string avatarId, [FromBody] ReferenceAudio reference)
        {
            var avatar = _sdk.Config.Avatars.Find(a => a.Id == avatarId);
            if (avatar == null) return NotFound($"Avatar '{avatarId}' not found.");

            var existing = avatar.References.Find(r => r.Id == reference.Id);
            if (existing != null)
            {
                avatar.References.Remove(existing);
            }
            avatar.References.Add(reference);

            return await SaveAndReloadConfig();
        }

        /// <summary>
        /// 删除参考音频。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpDelete("avatars/{avatarId}/references/{refId}")]
        public async Task<IActionResult> DeleteReference(string avatarId, string refId)
        {
            var avatar = _sdk.Config.Avatars.Find(a => a.Id == avatarId);
            if (avatar == null) return NotFound($"Avatar '{avatarId}' not found.");

            var reference = avatar.References.Find(r => r.Id == refId);
            if (reference == null) return NotFound($"Reference '{refId}' not found.");

            avatar.References.Remove(reference);
            return await SaveAndReloadConfig();
        }

        // ============================================================
        // 文件系统浏览接口
        // ============================================================

        /// <summary>
        /// 列出文件系统中可用的音色目录。
        /// 如果指定了 useV2 参数，会交叉验证 models_v1/models_v2 和 avatars 目录。
        /// </summary>
        /// <param name="useV2">null=返回所有avatars目录, true=交叉验证models_v2, false=交叉验证models_v1</param>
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
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("fs/avatars/{avatarId}/references")]
        public IActionResult ListReferenceFiles(string avatarId)
        {
            var refsDir = Path.Combine(_sdk.Config.AvatarsDir, avatarId, "references");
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

        private async Task<IActionResult> SaveAndReloadConfig()
        {
            try
            {
                if (string.IsNullOrEmpty(TTSConfig.LoadedPath))
                    return StatusCode(500, new { success = false, message = "Config path is null." });

                _sdk.Config.Save(TTSConfig.LoadedPath);
                await _sdk.ReloadConfigAsync();
                return Ok(new { success = true, message = "Changes saved and reloaded." });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { success = false, message = ex.Message });
            }
        }

        // =============================================================
        // Filesystem Browse & Converter Endpoints
        // =============================================================

        /// <summary>
        /// 浏览文件系统，列出文件和子目录。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("fs/browse")]
        public IActionResult BrowseFileSystem([FromQuery] string? path = null, [FromQuery] string? pattern = null)
        {
            try
            {
                var dir = string.IsNullOrWhiteSpace(path)
                    ? (System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows) ? Environment.GetFolderPath(Environment.SpecialFolder.Desktop) : "/")
                    : path;

                // If default desktop doesn't exist (e.g., some Windows Server or headless), fallback to C: or /
                if (!Directory.Exists(dir))
                {
                    dir = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows) ? "C:\\" : "/";
                }

                if (!Directory.Exists(dir))
                    return BadRequest(new { error = "Directory does not exist", path = dir });

                var dirInfo = new DirectoryInfo(dir);
                var entries = new List<object>();

                // Subdirectories
                foreach (var d in dirInfo.GetDirectories().OrderBy(d => d.Name))
                {
                    try { entries.Add(new { name = d.Name, isDir = true, size = (long?)null }); }
                    catch { /* skip inaccessible */ }
                }

                // Files (optionally filtered)
                var files = string.IsNullOrWhiteSpace(pattern)
                    ? dirInfo.GetFiles()
                    : dirInfo.GetFiles(pattern);

                foreach (var f in files.OrderBy(f => f.Name))
                {
                    try { entries.Add(new { name = f.Name, isDir = false, size = (long?)f.Length }); }
                    catch { /* skip inaccessible */ }
                }

                // Drive list for root navigation
                var drives = DriveInfo.GetDrives()
                    .Where(d => d.IsReady)
                    .Select(d => d.Name)
                    .ToArray();

                return Ok(new
                {
                    current = dirInfo.FullName,
                    parent = dirInfo.Parent?.FullName,
                    drives,
                    entries
                });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { error = ex.Message });
            }
        }

        private static string? ValidateRequestOptions(TtsRequest request)
        {
            return ValidateOptionValues(
                request.Speed, request.NoiseScale, request.Temperature, request.TopK,
                request.StreamingChunkSize, request.SampleSteps, request.CfgRate, request.G2PPriorityMode);
        }

        private static string? ValidateOptionValues(
            float? speed, float? noiseScale, float? temperature, int? topK,
            int? chunkSize, int? sampleSteps, float? cfgRate, int? priorityMode)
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
            return null;
        }

        // OpenFolder API has been removed as it is unnecessary for headless/remote server usage
        /// <summary>
        /// 获取模型转换器状态
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/status")]
        public IActionResult GetConverterStatus()
        {
            var converterDir = Path.GetFullPath(Path.Combine(_sdk.Config.ResourcesDir, "..", "tools", "converter"));
            var pythonPath = ResolveConverterPython(converterDir);

            var v1Script = Path.Combine(converterDir, "v1_converter.py");
            var v2Script = Path.Combine(converterDir, "v2_converter.py");
            var nativeScript = Path.Combine(converterDir, "native_safetensors.py");
            var shellsDir = Path.Combine(converterDir, "templates");
            var templatesV2 = Path.Combine(_sdk.Config.ResourcesDir, "models_v2", "default");

            bool isPythonAvailable = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows)
                ? System.IO.File.Exists(pythonPath)
                : (System.IO.File.Exists(pythonPath) || pythonPath == "python3"); // 如果是系统 python3，我们假设它存在，或者由调用方实际验证

            bool v1Available = isPythonAvailable && System.IO.File.Exists(v1Script) && Directory.Exists(shellsDir);
            bool v2Available = isPythonAvailable && System.IO.File.Exists(v2Script)
                && System.IO.File.Exists(nativeScript) && Directory.Exists(templatesV2);

            return Ok(new
            {
                available = v1Available,
                pythonPath,
                scriptPath = v1Script,
                shellsDir,
                converterDir,
                v1 = new { script = v1Script, templates = shellsDir, available = v1Available },
                v2 = new { script = v2Script, nativeScript, templates = templatesV2, available = v2Available },
                v5 = new { script = v2Script, nativeScript, templates = templatesV2, available = v2Available }
            });
        }

        private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, Dictionary<string, bool>>
            _converterDepCache = new();

        /// <summary>
        /// 探测转换器 Python 环境的依赖（按解释器路径缓存：torch 等导入很慢）。
        /// v5 导出需要上游 GPT-SoVITS 的完整依赖链（transformers / librosa / x_transformers ...），
        /// 打包内置的 Python runtime 并不包含，所以允许调用方指定另一个解释器。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/probe")]
        public async Task<IActionResult> ProbeConverterDeps([FromQuery] string? python = null)
        {
            var converterDir = Path.GetFullPath(Path.Combine(_sdk.Config.ResourcesDir, "..", "tools", "converter"));
            var pythonPath = string.IsNullOrWhiteSpace(python) ? ResolveConverterPython(converterDir) : python!;

            if (_converterDepCache.TryGetValue(pythonPath, out var cached))
                return Ok(new { pythonPath, modules = cached });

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

                var stdoutTask = process.StandardOutput.ReadToEndAsync();
                var stderrTask = process.StandardError.ReadToEndAsync();
                using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(60));
                try { await process.WaitForExitAsync(cts.Token); }
                catch (OperationCanceledException) { try { process.Kill(true); } catch { /* ignore */ } }
                var stdout = await stdoutTask;
                _ = await stderrTask;

                var json = stdout.Trim();
                int start = json.IndexOf('{');
                if (start < 0)
                    return Ok(new { pythonPath, modules = (Dictionary<string, bool>?)null, error = "依赖探测无输出" });

                var modules = System.Text.Json.JsonSerializer.Deserialize<Dictionary<string, bool>>(json[start..])!
                              ?? new Dictionary<string, bool>();
                _converterDepCache[pythonPath] = modules;
                return Ok(new { pythonPath, modules });
            }
            catch (Exception ex)
            {
                return Ok(new { pythonPath, modules = (Dictionary<string, bool>?)null, error = ex.Message });
            }
        }

        /// <summary>按平台解析转换器使用的 Python：Windows 用内嵌 runtime，其他平台优先 venv。</summary>
        private static string ResolveConverterPython(string converterDir)
        {
            if (System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows))
                return Path.Combine(converterDir, "runtime", "python.exe");

            var localVenv = Path.Combine(converterDir, ".venv", "bin", "python3");
            var dockerVenv = "/opt/venv/bin/python3";
            if (System.IO.File.Exists(localVenv)) return localVenv;
            if (System.IO.File.Exists(dockerVenv)) return dockerVenv;
            return "python3";
        }

        [HttpPost("fs/copy-file")]
        public IActionResult CopyFile([FromQuery] string sourcePath, [FromQuery] string targetDir)
        {
            try
            {
                if (!System.IO.File.Exists(sourcePath))
                    return BadRequest("Source file does not exist.");

                // 处理相对路径：如果以 resources/ 开头，则映射到 SDK 配置的物理目录
                string physicalTargetDir;
                if (!Path.IsPathRooted(targetDir))
                {
                    if (targetDir.Replace('\\', '/').StartsWith("resources/", StringComparison.OrdinalIgnoreCase))
                    {
                        // 去掉开头的 resources/，与 _sdk.Config.ResourcesDir 结合
                        var relativeToResources = targetDir.Substring("resources/".Length).TrimStart('\\', '/');
                        physicalTargetDir = Path.Combine(_sdk.Config.ResourcesDir, relativeToResources);
                    }
                    else
                    {
                        // 其它相对路径默认相对于程序运行目录的父级（如果是 bin/Debug/... 下运行）
                        physicalTargetDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, targetDir));
                    }
                }
                else
                {
                    physicalTargetDir = targetDir;
                }

                if (!Directory.Exists(physicalTargetDir))
                    Directory.CreateDirectory(physicalTargetDir);

                var fileName = Path.GetFileName(sourcePath);
                var destPath = Path.Combine(physicalTargetDir, fileName);

                System.IO.File.Copy(sourcePath, destPath, true);

                return Ok(new { success = true, fileName, destPath });
            }
            catch (Exception ex)
            {
                return StatusCode(500, new { error = ex.Message });
            }
        }


        /// <summary>
        /// 启动模型转换进程，通过 SSE 流式推送日志。
        /// </summary>
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/run")]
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
            [FromQuery] bool clean = true)
        {
            Response.ContentType = "text/event-stream";
            Response.Headers.Append("Cache-Control", "no-cache");
            Response.Headers.Append("X-Accel-Buffering", "no");

            async Task SendEvent(string type, string data)
            {
                await Response.WriteAsync($"data: {System.Text.Json.JsonSerializer.Serialize(new { type, data })}\n\n");
                await Response.Body.FlushAsync();
            }

            try
            {
                // Resolve paths
                var converterDir = Path.GetFullPath(Path.Combine(_sdk.Config.ResourcesDir, "..", "tools", "converter"));
                string pythonPath = ResolveConverterPython(converterDir);
                if (!string.IsNullOrWhiteSpace(python))
                {
                    if (!System.IO.File.Exists(python))
                    {
                        await SendEvent("error", $"指定的 Python 解释器不存在: {python}");
                        await SendEvent("done", "Process finished with error.");
                        return;
                    }
                    pythonPath = python!;
                    await SendEvent("info", $"使用指定的 Python 解释器: {pythonPath}");
                }
                if (System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows)
                    && !System.IO.File.Exists(pythonPath))
                {
                    await SendEvent("error", "Windows Python runtime not found: " + pythonPath);
                    await SendEvent("done", "Process finished with error.");
                    return;
                }

                format = (format ?? "v1").Trim().ToLowerInvariant();
                if (format != "v1" && format != "v2" && format != "v5")
                {
                    await SendEvent("error", $"未知的转换目标 '{format}'，仅支持 v1 / v2 / v5");
                    await SendEvent("done", "Process finished with error.");
                    return;
                }
                if (string.IsNullOrWhiteSpace(avatarId))
                {
                    await SendEvent("error", "请填写目标音色 ID");
                    await SendEvent("done", "Process finished with error.");
                    return;
                }

                var scriptName = format == "v1" ? "v1_converter.py" : "v2_converter.py";
                var scriptPath = Path.Combine(converterDir, scriptName);
                if (!System.IO.File.Exists(scriptPath))
                {
                    await SendEvent("error", $"转换脚本不存在: {scriptPath}");
                    await SendEvent("done", "Process finished with error.");
                    return;
                }

                // v1 产出 models_v1/{id}（vits.onnx）；v2/v5 产出 models_v2/{id}
                var modelRoot = format == "v1" ? "models_v1" : "models_v2";
                var outDir = Path.Combine(_sdk.Config.ResourcesDir, modelRoot, avatarId);
                var args = new List<string> { scriptPath };

                if (format == "v1")
                {
                    if (string.IsNullOrWhiteSpace(ckpt) || string.IsNullOrWhiteSpace(pth))
                    {
                        await SendEvent("error", "V1 转换需要 GPT 权重 (.ckpt) 与 SoVITS 权重 (.pth)");
                        await SendEvent("done", "Process finished with error.");
                        return;
                    }

                    args.AddRange(new[]
                    {
                        "--ckpt", ckpt!, "--pth", pth!,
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
                    var templatesDir = Path.Combine(_sdk.Config.ResourcesDir, "models_v2", "default");
                    if (!Directory.Exists(templatesDir))
                    {
                        await SendEvent("error",
                            $"缺少共享基础模型目录: {templatesDir}。v2/v5 模型需要其中的 bert / ssl / gpt_encoder / gpt_step 等子图。");
                        await SendEvent("done", "Process finished with error.");
                        return;
                    }
                    if (string.IsNullOrWhiteSpace(pth))
                    {
                        await SendEvent("error", "请选择 SoVITS 权重 (.pth)");
                        await SendEvent("done", "Process finished with error.");
                        return;
                    }

                    args.AddRange(new[] { "--sovits", pth!, "--templates", templatesDir, "--out", outDir });

                    if (format == "v2")
                    {
                        if (string.IsNullOrWhiteSpace(ckpt))
                        {
                            await SendEvent("error", "v2ProPlus 转换需要 GPT 权重 (.ckpt)");
                            await SendEvent("done", "Process finished with error.");
                            return;
                        }
                        args.AddRange(new[] { "--gpt", ckpt! });
                    }
                    else
                    {
                        if (string.IsNullOrWhiteSpace(vocoder))
                        {
                            await SendEvent("error", "v5 转换需要 48 kHz 声码器权重 (vocoder.pth)");
                            await SendEvent("done", "Process finished with error.");
                            return;
                        }

                        var version = string.IsNullOrWhiteSpace(modelVersion) ? "v5turbo" : modelVersion!.Trim();
                        if (version != "v5turbo" && version != "v5dev")
                        {
                            await SendEvent("error", $"未知的 v5 版本 '{version}'，仅支持 v5turbo / v5dev");
                            await SendEvent("done", "Process finished with error.");
                            return;
                        }

                        var prec = string.IsNullOrWhiteSpace(precision) ? "fp16-weights" : precision!.Trim();
                        if (prec != "fp32" && prec != "fp16-weights")
                        {
                            await SendEvent("error", $"未知的导出精度 '{prec}'，仅支持 fp32 / fp16-weights");
                            await SendEvent("done", "Process finished with error.");
                            return;
                        }

                        // 显式声明版本，避免转换器靠 checkpoint 结构探测（探测阶段缺依赖会误判回 v2 分支）
                        args.AddRange(new[] { "--vocoder", vocoder!, "--model_version", version, "--precision", prec });
                        if (!string.IsNullOrWhiteSpace(ckpt)) args.AddRange(new[] { "--gpt", ckpt! });
                        if (!string.IsNullOrWhiteSpace(upstream)) args.AddRange(new[] { "--upstream", upstream! });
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
                    return;
                }

                // Read stdout and stderr concurrently
                var stdoutTask = Task.Run(async () =>
                {
                    while (await process.StandardOutput.ReadLineAsync() is { } line)
                    {
                        await SendEvent("log", line);
                    }
                });

                var stderrTask = Task.Run(async () =>
                {
                    while (await process.StandardError.ReadLineAsync() is { } line)
                    {
                        await SendEvent("warn", line);
                    }
                });

                await Task.WhenAll(stdoutTask, stderrTask);
                await process.WaitForExitAsync();

                if (process.ExitCode == 0)
                {
                    // Auto-create references directory
                    var refsDir = Path.Combine(_sdk.Config.AvatarsDir, avatarId, "references");
                    Directory.CreateDirectory(refsDir);

                    await SendEvent("success", $"Conversion completed successfully! Exit code: {process.ExitCode}");
                    await SendEvent("refs_dir", refsDir);
                    if (format != "v1")
                    {
                        // 转换器默认会继续调用 native_safetensors.py；这里再校验一次，
                        // 避免只拿到 ONNX 的目录在 no-ORT V2 引擎里加载失败。
                        var required = format == "v2"
                            ? new[] { "ssl.safetensors", "bert.safetensors", "gpt_encoder.safetensors", "gpt_step.safetensors", "vq_encoder.safetensors", "sovits.safetensors" }
                            : new[] { "ssl.safetensors", "bert.safetensors", "gpt_encoder.safetensors", "gpt_step.safetensors", "vq_encoder.safetensors", "v5_frontend.safetensors", "cfm_cond.safetensors", "cfm_step.safetensors", "v5_encp.safetensors", "vocoder.safetensors" };
                        var missing = required.Where(f => !System.IO.File.Exists(Path.Combine(outDir, f))).ToList();
                        if (missing.Count > 0)
                        {
                            await SendEvent("error", "native safetensors 输出不完整，缺少: " + string.Join(", ", missing));
                            await SendEvent("done", "Process finished with error.");
                            return;
                        }
                        if (!System.IO.File.Exists(Path.Combine(outDir, "sv_emb.npy")))
                        {
                            await SendEvent("error", "缺少 sv_emb.npy；请确认共享模板目录包含该文件");
                            await SendEvent("done", "Process finished with error.");
                            return;
                        }
                        await SendEvent("info", "native safetensors 校验通过（no-ORT V2 引擎可直接加载）");
                    }
                }
                else
                {
                    await SendEvent("error", $"Conversion failed with exit code: {process.ExitCode}");
                }

                await SendEvent("done", "Process finished.");
            }
            catch (Exception ex)
            {
                await SendEvent("error", $"Exception: {ex.Message}");
                await SendEvent("done", "Process finished with error.");
            }
        }
    }

}

using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.DependencyInjection;

namespace AstraTTS.Web.Controllers
{
    /// <summary>
    /// 模型目录清单与校验接口（只读列表公开，强制重新校验仅管理员可用）。
    /// 与 TtsController 共享 api/tts 前缀，但不占用 TtsController 的既有路由。
    /// </summary>
    [ApiController]
    [Route("api/tts/models")]
    public class ModelsController : ControllerBase
    {
        private const int MaxListErrors = 5;
        private const int MaxListWarnings = 5;
        private const string InvalidModelIdMessage =
            "Model ID is required and may only contain letters, digits, '_', '-', '.' (no path separators or '..').";
        private const string InvalidSourceMessage =
            "Model source must be 'models_v2' or 'models_v1'.";

        private readonly AstraTtsSdk _sdk;
        private readonly ModelCatalogService _catalog;

        [ActivatorUtilitiesConstructor]
        public ModelsController(
            AstraTtsSdk sdk,
            ILogger<ModelsController> logger,
            ModelCatalogCache? catalogCache = null)
            : this(sdk, new ModelCatalogService(sdk.Config, logger, cache: catalogCache ?? ModelCatalogService.SharedCache))
        {
        }

        public ModelsController(AstraTtsSdk sdk, ModelCatalogService catalog)
        {
            _sdk = sdk;
            _catalog = catalog;
        }

        /// <summary>
        /// 列出模型目录及校验摘要（始终使用 TTL 缓存；强制重新校验请使用管理员 POST verify 接口）。
        /// 不返回绝对路径；列表中的 errors/warnings 截断为前 5 条，完整内容见详情接口。
        /// </summary>
        [HttpGet]
        [TtsApiKey]
        public async Task<IActionResult> GetModels(
            CancellationToken cancellationToken = default)
        {
            var catalog = await _catalog.GetCatalogAsync(refresh: false, cancellationToken);
            var models = catalog.Models.Select(entry => new
            {
                entry.Id,
                entry.Format,
                entry.Source,
                entry.Valid,
                entry.ValidationAvailable,
                entry.ValidationError,
                entry.ErrorCount,
                entry.WarningCount,
                entry.ValidatedAt,
                Errors = entry.Errors.Take(MaxListErrors).ToArray(),
                Warnings = entry.Warnings.Take(MaxListWarnings).ToArray()
            }).ToArray();

            return Ok(new
            {
                Models = models,
                Count = models.Length,
                catalog.VerifierAvailable,
                catalog.VerifierError,
                catalog.GeneratedAt
            });
        }

        /// <summary>获取单个模型的完整校验详情（始终使用 TTL 缓存；含 files 摘要与完整 errors/warnings）。</summary>
        [HttpGet("{modelId}")]
        [TtsApiKey]
        public async Task<IActionResult> GetModel(
            string modelId,
            CancellationToken cancellationToken = default,
            [FromQuery] string? source = null)
        {
            if (!ModelCatalogService.ValidateModelId(modelId))
                return BadRequest(new { error = InvalidModelIdMessage, message = InvalidModelIdMessage });
            if (source is not null && !ModelCatalogService.ValidateSource(source))
                return BadRequest(new { error = InvalidSourceMessage, message = InvalidSourceMessage });

            var entry = await _catalog.GetModelAsync(modelId, refresh: false, cancellationToken, source: source);
            if (entry == null)
            {
                var message = source is null
                    ? $"Model '{modelId}' not found."
                    : $"Model '{modelId}' not found in '{source}'.";
                return NotFound(new { error = message, message });
            }

            return Ok(entry);
        }

        /// <summary>管理员强制重新校验指定模型：POST /api/tts/models/verify?modelId=...</summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("verify")]
        public Task<IActionResult> VerifyModelFromQuery(
            [FromQuery] string? modelId,
            CancellationToken cancellationToken = default,
            [FromQuery] string? source = null,
            [FromQuery] bool strict = false,
            [FromQuery] bool checkValues = false)
            => VerifyModelCore(modelId, source, new ModelVerificationOptions(strict, checkValues), cancellationToken);

        /// <summary>管理员强制重新校验指定模型：POST /api/tts/models/{modelId}/verify</summary>
        [AdminEndpoint]
        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("{modelId}/verify")]
        public Task<IActionResult> VerifyModel(
            string modelId,
            CancellationToken cancellationToken = default,
            [FromQuery] string? source = null,
            [FromQuery] bool strict = false,
            [FromQuery] bool checkValues = false)
            => VerifyModelCore(modelId, source, new ModelVerificationOptions(strict, checkValues), cancellationToken);

        /// <summary>
        /// 当前配置的默认音色/模型目录校验摘要，便于服务端就绪检查。
        /// </summary>
        [HttpGet("current")]
        [TtsApiKey]
        public async Task<IActionResult> GetCurrent(CancellationToken cancellationToken = default)
        {
            var config = _sdk.Config;
            var defaultAvatarId = config.DefaultAvatarId;
            var defaultAvatar = config.Avatars != null ? config.GetDefaultAvatar() : null;
            var useEngineV2 = defaultAvatar?.UseEngineV2 ?? config.UseEngineV2;
            var expectedSource = useEngineV2 ? ModelCatalogService.SourceModelsV2 : ModelCatalogService.SourceModelsV1;
            var resolvedModelId = ResolveDefaultModelId(config, defaultAvatar, useEngineV2);

            ModelCatalogEntry? entry = null;
            if (ModelCatalogService.ValidateModelId(resolvedModelId))
            {
                entry = await _catalog.GetModelAsync(
                    resolvedModelId,
                    refresh: false,
                    cancellationToken,
                    source: expectedSource);
            }

            return Ok(new
            {
                DefaultAvatarId = defaultAvatarId,
                Engine = useEngineV2 ? "v2" : "v1",
                ExpectedSource = expectedSource,
                Found = entry != null,
                ModelId = entry?.Id ?? resolvedModelId,
                entry?.Format,
                entry?.Source,
                entry?.Valid,
                entry?.ValidationAvailable,
                entry?.ValidationError,
                entry?.ErrorCount,
                entry?.WarningCount,
                entry?.ValidatedAt
            });
        }

        private static string ResolveDefaultModelId(TTSConfig config, Avatar? defaultAvatar, bool useEngineV2)
        {
            if (defaultAvatar == null)
                return config.DefaultAvatarId;

            if (!string.IsNullOrWhiteSpace(defaultAvatar.ModelId))
                return defaultAvatar.ModelId.Trim();

            if (ModelCatalogService.ValidateModelId(defaultAvatar.Id))
            {
                var baseRoot = Path.GetFullPath(useEngineV2 ? config.ModelsV2BaseDir : config.ModelsV1BaseDir);
                var avatarModelDir = Path.GetFullPath(Path.Combine(baseRoot, defaultAvatar.Id));
                if (WebInputValidation.IsPathWithinRoot(avatarModelDir, baseRoot) && Directory.Exists(avatarModelDir))
                    return defaultAvatar.Id;
            }

            return config.DefaultAvatarId;
        }

        private async Task<IActionResult> VerifyModelCore(
            string? modelId,
            string? source,
            ModelVerificationOptions options,
            CancellationToken cancellationToken)
        {
            if (!ModelCatalogService.ValidateModelId(modelId))
                return BadRequest(new { error = InvalidModelIdMessage, message = InvalidModelIdMessage });
            if (source is not null && !ModelCatalogService.ValidateSource(source))
                return BadRequest(new { error = InvalidSourceMessage, message = InvalidSourceMessage });

            var entry = await _catalog.GetModelAsync(modelId!, refresh: true, options, cancellationToken, preferredSource: source);
            if (entry == null)
            {
                var message = source is null
                    ? $"Model '{modelId}' not found."
                    : $"Model '{modelId}' not found in '{source}'.";
                return NotFound(new { error = message, message });
            }

            return Ok(entry);
        }
    }
}

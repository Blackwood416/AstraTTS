using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using AstraTTS.Core.Config;
using Microsoft.Extensions.Logging;

namespace AstraTTS.Web.Services
{
    /// <summary>单个模型文件的摘要（不包含服务器绝对路径）。</summary>
    public sealed record ModelFileSummary(
        string Name,
        string Kind,
        bool Exists,
        bool Optional,
        bool Shared,
        long? Size,
        int ErrorCount,
        int WarningCount);

    /// <summary>模型目录校验结果。验证器不可用或失败时 ValidationAvailable=false。</summary>
    public sealed record ModelVerificationResult
    {
        public bool Valid { get; init; }
        public string? Format { get; init; }
        public string? FormatSource { get; init; }
        public IReadOnlyList<string> Errors { get; init; } = Array.Empty<string>();
        public IReadOnlyList<string> Warnings { get; init; } = Array.Empty<string>();
        public IReadOnlyDictionary<string, ModelFileSummary> Files { get; init; } =
            new Dictionary<string, ModelFileSummary>(StringComparer.Ordinal);
        public bool ValidationAvailable { get; init; } = true;
        public string? ValidationError { get; init; }

        public static ModelVerificationResult Unavailable(string error) => new()
        {
            Valid = false,
            ValidationAvailable = false,
            ValidationError = error
        };
    }

    /// <summary>目录中一个模型条目的校验与元数据摘要。</summary>
    public sealed record ModelCatalogEntry(
        string Id,
        string Format,
        string Source,
        bool Valid,
        bool ValidationAvailable,
        string? ValidationError,
        IReadOnlyList<string> Errors,
        IReadOnlyList<string> Warnings,
        IReadOnlyDictionary<string, ModelFileSummary> Files,
        DateTimeOffset ValidatedAt)
    {
        public int ErrorCount => Errors.Count;
        public int WarningCount => Warnings.Count;
    }

    /// <summary>模型目录列表响应。</summary>
    public sealed record ModelCatalogResponse(
        IReadOnlyList<ModelCatalogEntry> Models,
        int Count,
        bool VerifierAvailable,
        string? VerifierError,
        DateTimeOffset GeneratedAt);

    /// <summary>模型校验深度选项。</summary>
    public sealed record ModelVerificationOptions(bool Strict = false, bool CheckValues = false)
    {
        public static ModelVerificationOptions Default { get; } = new();
        public bool IsDefault => !Strict && !CheckValues;
    }

    /// <summary>验证脚本/Python 解释器是否可用于校验模型目录。</summary>
    public sealed record ModelVerifierStatus(bool Available, string? Error);

    /// <summary>
    /// 模型目录清单与校验缓存。在 DI 中注册为单例供控制器共享，
    /// 未注入时回退到静态 <see cref="ModelCatalogService.SharedCache"/> 以避免重复运行验证脚本。
    /// </summary>
    public sealed class ModelCatalogCache
    {
        private readonly object _versionLock = new();
        private long _globalVersion;
        private readonly Dictionary<string, long> _modelVersions = new(StringComparer.Ordinal);

        internal ConcurrentDictionary<string, CacheEntry> Entries { get; }
        internal ConcurrentDictionary<string, SemaphoreSlim> ModelLocks { get; }
        internal SemaphoreSlim ConcurrencyGate { get; }
        internal SemaphoreSlim DeepConcurrencyGate { get; }

        public ModelCatalogCache(int maxConcurrency = 4)
        {
            var comparer = OperatingSystem.IsWindows()
                ? StringComparer.OrdinalIgnoreCase
                : StringComparer.Ordinal;
            Entries = new ConcurrentDictionary<string, CacheEntry>(comparer);
            ModelLocks = new ConcurrentDictionary<string, SemaphoreSlim>(comparer);
            int gateSize = Math.Max(1, maxConcurrency);
            ConcurrencyGate = new SemaphoreSlim(gateSize, gateSize);
            // Deep (strict/check-values) verification is long-running (up to 120s) and bypasses the
            // default cache; keep it to a small dedicated lane so it cannot starve regular catalog
            // and post-conversion verification.
            int deepGateSize = Math.Min(2, gateSize);
            DeepConcurrencyGate = new SemaphoreSlim(deepGateSize, deepGateSize);
        }

        /// <summary>清空模型目录校验缓存条目。</summary>
        public void Clear()
        {
            lock (_versionLock)
            {
                _globalVersion++;
                _modelVersions.Clear();
                Entries.Clear();
            }
        }

        /// <summary>清除指定模型的缓存条目；modelId 为空时清空全部。</summary>
        public void Invalidate(string? modelId)
        {
            if (string.IsNullOrWhiteSpace(modelId))
            {
                Clear();
                return;
            }

            lock (_versionLock)
            {
                _modelVersions[modelId] = _modelVersions.GetValueOrDefault(modelId) + 1;
                foreach (var pair in Entries)
                {
                    if (string.Equals(pair.Value.Entry.Id, modelId, StringComparison.Ordinal))
                    {
                        Entries.TryRemove(pair.Key, out _);
                    }
                }
            }
        }

        internal CacheVersion CaptureVersion(string modelId)
        {
            lock (_versionLock)
            {
                return new CacheVersion(_globalVersion, _modelVersions.GetValueOrDefault(modelId));
            }
        }

        internal bool TryStore(string key, string modelId, CacheVersion expectedVersion, CacheEntry entry)
        {
            lock (_versionLock)
            {
                if (_globalVersion != expectedVersion.GlobalVersion
                    || _modelVersions.GetValueOrDefault(modelId) != expectedVersion.ModelVersion)
                {
                    return false;
                }

                Entries[key] = entry;
                return true;
            }
        }

        internal readonly record struct CacheVersion(long GlobalVersion, long ModelVersion);

        internal sealed record CacheEntry(ModelCatalogEntry Entry, DateTimeOffset ExpiresAt);
    }

    /// <summary>
    /// 枚举 resources/models_v2 与 resources/models_v1 下的模型目录，并通过
    /// tools/converter/verify_model_dir.py --json 校验目录结构。结果带 TTL 缓存，
    /// 验证器缺失/超时/异常时返回 validationAvailable=false 而不是抛出异常。
    /// </summary>
    public sealed class ModelCatalogService
    {
        public static ModelCatalogCache SharedCache { get; } = new();

        /// <summary>清空共享模型目录校验缓存（配置热重载后调用）。</summary>
        public static void InvalidateSharedCache() => SharedCache.Clear();

        private static readonly TimeSpan DefaultCacheTtl = TimeSpan.FromSeconds(30);
        private static readonly TimeSpan DefaultVerifyTimeout = TimeSpan.FromSeconds(30);
        private static readonly TimeSpan DefaultDeepVerifyTimeout = TimeSpan.FromSeconds(120);
        private static readonly string[] V5Markers =
        {
            "cfm_step.safetensors",
            "cfm_cond.safetensors",
            "v5_encp.safetensors",
            "v5_frontend.safetensors",
            "vocoder.safetensors"
        };
        private static readonly string[] V1RequiredFiles =
        {
            "t2s_encoder.onnx",
            "t2s_first_stage_decoder.onnx",
            "t2s_stage_decoder.onnx",
            "vits.onnx"
        };
        private static readonly string[] V1OptionalFiles = { "prompt_encoder.onnx" };

        private readonly TTSConfig _config;
        private readonly ILogger? _logger;
        private readonly Func<string, ModelVerificationOptions, CancellationToken, Task<ModelVerificationResult>> _verifier;
        private readonly TimeSpan _cacheTtl;
        private readonly TimeSpan _verifyTimeout;
        private readonly TimeSpan _deepVerifyTimeout;
        private readonly ModelCatalogCache _cache;
        private readonly TimeProvider _timeProvider;

        internal string? ConverterBaseDirectory { get; set; }

        /// <summary>
        /// <paramref name="verifier"/> 接收模型目录的绝对路径与取消令牌；默认调用 verify_model_dir.py。
        /// </summary>
        public ModelCatalogService(
            TTSConfig config,
            ILogger? logger = null,
            Func<string, CancellationToken, Task<ModelVerificationResult>>? verifier = null,
            TimeSpan? cacheTtl = null,
            TimeSpan? verifyTimeout = null,
            ModelCatalogCache? cache = null,
            TimeProvider? timeProvider = null,
            Func<string, ModelVerificationOptions, CancellationToken, Task<ModelVerificationResult>>? optionsVerifier = null,
            TimeSpan? deepVerifyTimeout = null)
        {
            _config = config ?? throw new ArgumentNullException(nameof(config));
            _logger = logger;
            _verifier = optionsVerifier
                ?? (verifier != null
                    ? (dir, _, ct) => verifier(dir, ct)
                    : RunVerifierProcessAsync);
            _cacheTtl = cacheTtl ?? DefaultCacheTtl;
            _verifyTimeout = verifyTimeout ?? DefaultVerifyTimeout;
            _deepVerifyTimeout = deepVerifyTimeout ?? DefaultDeepVerifyTimeout;
            _cache = cache ?? new ModelCatalogCache();
            _timeProvider = timeProvider ?? TimeProvider.System;
        }

        public const string SourceModelsV2 = "models_v2";
        public const string SourceModelsV1 = "models_v1";

        /// <summary>模型 ID 白名单：仅允许 [A-Za-z0-9_.-]+，拒绝路径分隔符与 ".."。</summary>
        public static bool ValidateModelId(string? modelId) => WebInputValidation.IsValidResourceId(modelId);

        /// <summary>模型来源白名单：仅允许 models_v2 或 models_v1。</summary>
        public static bool ValidateSource(string? source) =>
            string.Equals(source, SourceModelsV2, StringComparison.Ordinal)
            || string.Equals(source, SourceModelsV1, StringComparison.Ordinal);

        /// <summary>检查 verify_model_dir.py 与可用 Python 解释器是否就绪。</summary>
        public ModelVerifierStatus GetVerifierStatus()
        {
            var resourcesDir = Path.GetFullPath(_config.ResourcesDir);
            var converterDir = ConverterDirectoryResolver.Resolve(resourcesDir, ConverterBaseDirectory);
            var scriptPath = Path.Combine(converterDir, "verify_model_dir.py");
            if (!File.Exists(scriptPath))
                return new ModelVerifierStatus(false, "Model verifier script not found: tools/converter/verify_model_dir.py");

            if (!TryResolveVerifierPython(converterDir, _config.ConverterPython, out _, out var error))
                return new ModelVerifierStatus(false, error ?? "Python interpreter not available.");

            return new ModelVerifierStatus(true, null);
        }

        /// <summary>
        /// 解析用于运行验证脚本的 Python：配置项优先，其次内置 runtime/venv。
        /// Windows 未安装内置 runtime 且未显式配置时，回退到 PATH 中的 python/py
        /// （verify_model_dir.py 仅依赖标准库，只读模型目录）。
        /// </summary>
        public static bool TryResolveVerifierPython(
            string converterDir,
            string? configuredPython,
            out string pythonPath,
            out string? error)
        {
            pythonPath = ConverterPythonPolicy.ResolveDefaultPython(converterDir, configuredPython);
            error = null;

            if (ConverterPythonPolicy.IsExecutableAvailable(pythonPath))
                return true;

            if (!string.IsNullOrWhiteSpace(configuredPython))
            {
                error = "Configured Python interpreter for model verification was not found or is not executable.";
                return false;
            }

            if (OperatingSystem.IsWindows())
            {
                foreach (var candidate in new[] { "python", "py" })
                {
                    if (!ConverterPythonPolicy.IsExecutableAvailable(candidate)) continue;
                    pythonPath = candidate;
                    return true;
                }
                error = "Python interpreter for model verification was not found. Install the bundled converter runtime or set ConverterPython.";
                return false;
            }

            error = "Python interpreter (python3) for model verification was not found or is not executable. Install Python 3, use the full Docker image, or set ConverterPython.";
            return false;
        }

        /// <summary>列出所有模型目录的校验摘要；refresh=true 时跳过缓存重新校验。</summary>
        public async Task<ModelCatalogResponse> GetCatalogAsync(bool refresh, CancellationToken cancellationToken)
        {
            var descriptors = EnumerateModelDirectories();
            var tasks = descriptors
                .Select(d => GetOrValidateAsync(d.Id, d.Directory, d.Source, refresh, ModelVerificationOptions.Default, cancellationToken))
                .ToArray();
            var entries = await Task.WhenAll(tasks).ConfigureAwait(false);

            var ordered = entries
                .OrderBy(e => e.Source == "models_v2" ? 0 : 1)
                .ThenBy(e => e.Id, StringComparer.Ordinal)
                .ToArray();

            var verifier = GetVerifierStatus();
            return new ModelCatalogResponse(
                ordered,
                ordered.Length,
                verifier.Available,
                verifier.Error,
                _timeProvider.GetUtcNow());
        }

        /// <summary>按 ID（及可选来源）获取单个模型；ID/来源非法或目录不存在时返回 null。</summary>
        public Task<ModelCatalogEntry?> GetModelAsync(
            string modelId,
            bool refresh,
            CancellationToken cancellationToken,
            string? source = null)
            => GetModelAsync(modelId, refresh, ModelVerificationOptions.Default, cancellationToken, source);

        /// <summary>按 ID 获取单个模型，支持可选深度校验参数与来源目录限定；ID 非法或目录不存在时返回 null。</summary>
        public async Task<ModelCatalogEntry?> GetModelAsync(
            string modelId,
            bool refresh,
            ModelVerificationOptions? options,
            CancellationToken cancellationToken,
            string? preferredSource = null)
        {
            if (!ValidateModelId(modelId)) return null;
            if (preferredSource is not null && !ValidateSource(preferredSource)) return null;
            if (!TryResolveModelDirectory(modelId, preferredSource, out var modelDir, out var source)) return null;
            return await GetOrValidateAsync(
                modelId,
                modelDir,
                source,
                refresh,
                options ?? ModelVerificationOptions.Default,
                cancellationToken).ConfigureAwait(false);
        }

        /// <summary>清除缓存；modelId 为空时清除全部，否则仅清除该模型。</summary>
        public void Invalidate(string? modelId) => _cache.Invalidate(modelId);

        private List<ModelDirectoryDescriptor> EnumerateModelDirectories()
        {
            var result = new List<ModelDirectoryDescriptor>();
            var seenKeys = new HashSet<(string Source, string Id)>();
            AddDirectories(_config.ModelsV2BaseDir, SourceModelsV2, result, seenKeys);
            AddDirectories(_config.ModelsV1BaseDir, SourceModelsV1, result, seenKeys);
            return result;
        }

        private void AddDirectories(
            string baseDir,
            string source,
            List<ModelDirectoryDescriptor> result,
            HashSet<(string Source, string Id)> seenKeys)
        {
            try
            {
                if (!Directory.Exists(baseDir)) return;
                foreach (var dir in Directory.GetDirectories(baseDir))
                {
                    var id = Path.GetFileName(dir);
                    if (!ValidateModelId(id) || !seenKeys.Add((source, id!))) continue;
                    var fullDir = Path.GetFullPath(dir);
                    // Ignore symlinks/junctions that escape the configured model root.
                    if (!WebInputValidation.IsPathWithinRoot(fullDir, baseDir)) continue;
                    result.Add(new ModelDirectoryDescriptor(id!, fullDir, source));
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                _logger?.LogWarning(ex, "Failed to enumerate model directory {BaseDir}", source);
            }
        }

        private bool TryResolveModelDirectory(string modelId, string? preferredSource, out string modelDir, out string source)
        {
            modelDir = string.Empty;
            source = string.Empty;

            if (preferredSource is null || string.Equals(preferredSource, SourceModelsV2, StringComparison.Ordinal))
            {
                var v2Root = Path.GetFullPath(_config.ModelsV2BaseDir);
                var v2Dir = Path.GetFullPath(Path.Combine(v2Root, modelId));
                if (WebInputValidation.IsPathWithinRoot(v2Dir, v2Root) && Directory.Exists(v2Dir))
                {
                    modelDir = v2Dir;
                    source = SourceModelsV2;
                    return true;
                }
            }

            if (preferredSource is null || string.Equals(preferredSource, SourceModelsV1, StringComparison.Ordinal))
            {
                var v1Root = Path.GetFullPath(_config.ModelsV1BaseDir);
                var v1Dir = Path.GetFullPath(Path.Combine(v1Root, modelId));
                if (WebInputValidation.IsPathWithinRoot(v1Dir, v1Root) && Directory.Exists(v1Dir))
                {
                    modelDir = v1Dir;
                    source = SourceModelsV1;
                    return true;
                }
            }

            return false;
        }

        private async Task<ModelCatalogEntry> GetOrValidateAsync(
            string modelId,
            string modelDir,
            string source,
            bool refresh,
            ModelVerificationOptions options,
            CancellationToken cancellationToken)
        {
            if (!options.IsDefault)
            {
                // 严格/深度校验与默认目录缓存隔离：不读取浅层缓存，也不覆盖默认缓存条目。
                return await ValidateModelAsync(modelId, modelDir, source, options, cancellationToken).ConfigureAwait(false);
            }

            var key = modelDir;
            if (!refresh
                && _cache.Entries.TryGetValue(key, out var cached)
                && cached.ExpiresAt > _timeProvider.GetUtcNow())
            {
                return cached.Entry;
            }

            var modelLock = _cache.ModelLocks.GetOrAdd(key, _ => new SemaphoreSlim(1, 1));
            await modelLock.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                if (!refresh
                    && _cache.Entries.TryGetValue(key, out cached)
                    && cached.ExpiresAt > _timeProvider.GetUtcNow())
                {
                    return cached.Entry;
                }

                var version = _cache.CaptureVersion(modelId);
                var entry = await ValidateModelAsync(modelId, modelDir, source, options, cancellationToken).ConfigureAwait(false);
                _cache.TryStore(
                    key,
                    modelId,
                    version,
                    new ModelCatalogCache.CacheEntry(entry, _timeProvider.GetUtcNow() + _cacheTtl));
                return entry;
            }
            finally
            {
                modelLock.Release();
            }
        }

        private async Task<ModelCatalogEntry> ValidateModelAsync(
            string modelId,
            string modelDir,
            string source,
            ModelVerificationOptions options,
            CancellationToken cancellationToken)
        {
            var validatedAt = _timeProvider.GetUtcNow();
            var localFormat = DetectLocalFormat(modelDir, source);

            if (source == "models_v1")
                return ValidateV1Model(modelId, modelDir, validatedAt);

            var effectiveTimeout = options.CheckValues ? _deepVerifyTimeout : _verifyTimeout;
            ModelVerificationResult result;
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeoutCts.CancelAfter(effectiveTimeout);
            var gate = options.IsDefault ? _cache.ConcurrencyGate : _cache.DeepConcurrencyGate;
            try
            {
                await gate.WaitAsync(timeoutCts.Token).ConfigureAwait(false);
                try
                {
                    var raw = await _verifier(modelDir, options, timeoutCts.Token)
                        .WaitAsync(timeoutCts.Token)
                        .ConfigureAwait(false);
                    result = raw ?? ModelVerificationResult.Unavailable("Model verifier returned no result.");
                }
                finally
                {
                    gate.Release();
                }
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                result = ModelVerificationResult.Unavailable(
                    $"Model verification timed out after {Math.Max(1, (int)effectiveTimeout.TotalSeconds)}s.");
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _logger?.LogWarning(ex, "Model verification failed for {ModelId}", modelId);
                result = ModelVerificationResult.Unavailable("Model verification failed: " + ex.Message);
            }

            var resourcesDir = Path.GetFullPath(_config.ResourcesDir);
            var format = result.Format is "v2" or "v5" ? result.Format : localFormat;
            var errors = result.Errors
                .Select(e => SanitizeMessage(e, modelDir, source, modelId, resourcesDir, ConverterBaseDirectory))
                .ToList();
            var warnings = result.Warnings
                .Select(w => SanitizeMessage(w, modelDir, source, modelId, resourcesDir, ConverterBaseDirectory))
                .ToList();
            var files = new Dictionary<string, ModelFileSummary>(StringComparer.Ordinal);
            foreach (var pair in result.Files)
                files[pair.Key] = pair.Value;

            var validationError = result.ValidationError == null
                ? null
                : SanitizeMessage(result.ValidationError, modelDir, source, modelId, resourcesDir, ConverterBaseDirectory);

            return new ModelCatalogEntry(
                modelId,
                format,
                source,
                result.ValidationAvailable && result.Valid,
                result.ValidationAvailable,
                validationError,
                errors,
                warnings,
                files,
                validatedAt);
        }

        private static ModelCatalogEntry ValidateV1Model(string modelId, string modelDir, DateTimeOffset validatedAt)
        {
            var files = new Dictionary<string, ModelFileSummary>(StringComparer.Ordinal);
            var errors = new List<string>();
            var warnings = new List<string>();

            foreach (var name in V1RequiredFiles)
            {
                var path = Path.Combine(modelDir, name);
                var exists = File.Exists(path);
                if (!exists) errors.Add($"{name}: missing required file");
                files[name] = new ModelFileSummary(
                    name,
                    "onnx",
                    exists,
                    Optional: false,
                    Shared: false,
                    TryGetFileSize(path, exists),
                    ErrorCount: exists ? 0 : 1,
                    WarningCount: 0);
            }

            foreach (var name in V1OptionalFiles)
            {
                var path = Path.Combine(modelDir, name);
                var exists = File.Exists(path);
                files[name] = new ModelFileSummary(
                    name,
                    "onnx",
                    exists,
                    Optional: true,
                    Shared: false,
                    TryGetFileSize(path, exists),
                    ErrorCount: 0,
                    WarningCount: 0);
            }

            return new ModelCatalogEntry(
                modelId,
                "v1",
                "models_v1",
                errors.Count == 0,
                ValidationAvailable: true,
                ValidationError: null,
                errors,
                warnings,
                files,
                validatedAt);
        }

        private static string DetectLocalFormat(string modelDir, string source)
        {
            if (source == "models_v1") return "v1";

            var configPath = Path.Combine(modelDir, "config.json");
            if (File.Exists(configPath))
            {
                try
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(configPath));
                    var root = doc.RootElement;
                    if (root.ValueKind == JsonValueKind.Object)
                    {
                        string? version = null;
                        int? samplingRate = null;

                        if (root.TryGetProperty("model", out var model) && model.ValueKind == JsonValueKind.Object
                            && model.TryGetProperty("version", out var modelVersion) && modelVersion.ValueKind == JsonValueKind.String)
                        {
                            version = modelVersion.GetString();
                        }
                        else if (root.TryGetProperty("version", out var rootVersion) && rootVersion.ValueKind == JsonValueKind.String)
                        {
                            version = rootVersion.GetString();
                        }

                        if (string.IsNullOrEmpty(version)
                            && root.TryGetProperty("export_options", out var exportOptions)
                            && exportOptions.ValueKind == JsonValueKind.Object
                            && exportOptions.TryGetProperty("model_version", out var exportVersion)
                            && exportVersion.ValueKind == JsonValueKind.String)
                        {
                            version = exportVersion.GetString();
                        }

                        if (root.TryGetProperty("data", out var data) && data.ValueKind == JsonValueKind.Object
                            && data.TryGetProperty("sampling_rate", out var rateElement)
                            && rateElement.ValueKind == JsonValueKind.Number
                            && rateElement.TryGetInt32(out var rate))
                        {
                            samplingRate = rate;
                        }

                        if (!string.IsNullOrEmpty(version))
                        {
                            if (version.Contains("v5", StringComparison.OrdinalIgnoreCase)) return "v5";
                            if (version.Contains("v2", StringComparison.OrdinalIgnoreCase)) return "v2";
                        }

                        if (samplingRate == 48000) return "v5";
                        if (root.TryGetProperty("v5", out var v5) && v5.ValueKind == JsonValueKind.Object) return "v5";
                        if (version != null || samplingRate != null) return "v2";
                    }
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
                {
                    // 无法读取配置时继续按文件特征探测
                }
            }

            if (V5Markers.Any(name => File.Exists(Path.Combine(modelDir, name)))) return "v5";
            if (File.Exists(Path.Combine(modelDir, "sovits.safetensors"))) return "v2";
            return "v2";
        }

        private async Task<ModelVerificationResult> RunVerifierProcessAsync(
            string modelDir,
            ModelVerificationOptions options,
            CancellationToken cancellationToken)
        {
            var resourcesDir = Path.GetFullPath(_config.ResourcesDir);
            var converterDir = ConverterDirectoryResolver.Resolve(resourcesDir, ConverterBaseDirectory);
            var scriptPath = Path.Combine(converterDir, "verify_model_dir.py");
            if (!File.Exists(scriptPath))
                return ModelVerificationResult.Unavailable(
                    "Model verifier script not found: tools/converter/verify_model_dir.py");

            if (!TryResolveVerifierPython(converterDir, _config.ConverterPython, out var pythonPath, out var pythonError))
                return ModelVerificationResult.Unavailable(pythonError ?? "Python interpreter not available.");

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
            psi.ArgumentList.Add(scriptPath);
            psi.ArgumentList.Add(modelDir);
            psi.ArgumentList.Add("--json");

            var sharedBert = Path.Combine(resourcesDir, "shared", "v1_extra", "bert", "bert.safetensors");
            if (File.Exists(sharedBert))
            {
                psi.ArgumentList.Add("--shared-bert");
                psi.ArgumentList.Add(sharedBert);
            }
            if (options.Strict)
            {
                psi.ArgumentList.Add("--strict");
            }
            if (options.CheckValues)
            {
                psi.ArgumentList.Add("--check-values");
            }
            psi.Environment["PYTHONIOENCODING"] = "utf-8";

            Process? process;
            try
            {
                process = Process.Start(psi);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _logger?.LogWarning(ex, "Failed to start model verifier process");
                return ModelVerificationResult.Unavailable(
                    "Failed to start model verifier Python process (interpreter not found or not executable).");
            }

            if (process == null)
                return ModelVerificationResult.Unavailable("Failed to start model verifier Python process.");

            using (process)
            {
                var stdoutTask = process.StandardOutput.ReadToEndAsync();
                var stderrTask = process.StandardError.ReadToEndAsync();
                try
                {
                    await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    try
                    {
                        if (!process.HasExited) process.Kill(entireProcessTree: true);
                    }
                    catch
                    {
                        // 进程已退出或无法终止时忽略
                    }
                    throw;
                }

                var stdout = await stdoutTask.ConfigureAwait(false);
                var stderr = await stderrTask.ConfigureAwait(false);
                return ParseVerifierReport(stdout, stderr, process.ExitCode);
            }
        }

        private static ModelVerificationResult ParseVerifierReport(string stdout, string stderr, int exitCode)
        {
            var text = stdout.Trim();
            if (text.Length == 0)
            {
                var suffix = string.IsNullOrWhiteSpace(stderr)
                    ? string.Empty
                    : " " + Truncate(stderr.Trim(), 300);
                return ModelVerificationResult.Unavailable(
                    $"Model verifier produced no output (exit code {exitCode}).{suffix}");
            }

            var start = text.IndexOf('{');
            var end = text.LastIndexOf('}');
            if (start < 0 || end <= start)
                return ModelVerificationResult.Unavailable(
                    $"Model verifier returned invalid JSON (exit code {exitCode}).");

            try
            {
                using var doc = JsonDocument.Parse(text[start..(end + 1)]);
                var root = doc.RootElement;
                if (root.ValueKind != JsonValueKind.Object)
                    return ModelVerificationResult.Unavailable("Model verifier returned invalid JSON report.");

                var format = GetString(root, "format");
                if (format is not ("v2" or "v5")) format = null;

                var files = new Dictionary<string, ModelFileSummary>(StringComparer.Ordinal);
                if (root.TryGetProperty("files", out var filesElement) && filesElement.ValueKind == JsonValueKind.Object)
                {
                    foreach (var property in filesElement.EnumerateObject())
                    {
                        if (property.Value.ValueKind != JsonValueKind.Object) continue;
                        var entry = property.Value;
                        long? size = null;
                        if (entry.TryGetProperty("size", out var sizeElement)
                            && sizeElement.ValueKind == JsonValueKind.Number
                            && sizeElement.TryGetInt64(out var parsedSize))
                        {
                            size = parsedSize;
                        }

                        files[property.Name] = new ModelFileSummary(
                            property.Name,
                            GetString(entry, "kind") ?? string.Empty,
                            GetBool(entry, "exists"),
                            GetBool(entry, "optional"),
                            GetBool(entry, "shared"),
                            size,
                            GetArrayLength(entry, "errors"),
                            GetArrayLength(entry, "warnings"));
                    }
                }

                return new ModelVerificationResult
                {
                    Valid = GetBool(root, "valid"),
                    Format = format,
                    FormatSource = GetString(root, "format_source"),
                    Errors = ReadStringArray(root, "errors"),
                    Warnings = ReadStringArray(root, "warnings"),
                    Files = files,
                    ValidationAvailable = true
                };
            }
            catch (JsonException ex)
            {
                return ModelVerificationResult.Unavailable("Model verifier returned invalid JSON: " + ex.Message);
            }
        }

        private static string? GetString(JsonElement element, string property) =>
            element.TryGetProperty(property, out var value) && value.ValueKind == JsonValueKind.String
                ? value.GetString()
                : null;

        private static bool GetBool(JsonElement element, string property) =>
            element.TryGetProperty(property, out var value) && value.ValueKind == JsonValueKind.True;

        private static int GetArrayLength(JsonElement element, string property) =>
            element.TryGetProperty(property, out var value) && value.ValueKind == JsonValueKind.Array
                ? value.GetArrayLength()
                : 0;

        private static List<string> ReadStringArray(JsonElement element, string property)
        {
            var result = new List<string>();
            if (!element.TryGetProperty(property, out var value) || value.ValueKind != JsonValueKind.Array)
                return result;

            foreach (var item in value.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.String)
                    result.Add(item.GetString() ?? string.Empty);
            }
            return result;
        }

        private static string SanitizeMessage(
            string message,
            string modelDir,
            string source,
            string modelId,
            string resourcesDir,
            string? converterBaseDirectory = null)
        {
            if (string.IsNullOrEmpty(message)) return message;
            var result = message;
            result = ReplacePath(result, modelDir, source + "/" + modelId);
            var converterDir = ConverterDirectoryResolver.Resolve(resourcesDir, converterBaseDirectory);
            result = ReplacePath(result, converterDir, "tools/converter");
            result = ReplacePath(result, resourcesDir, "resources");
            return result.Replace('\\', '/');
        }

        private static string ReplacePath(string text, string path, string replacement)
        {
            if (string.IsNullOrEmpty(path)) return text;
            var trimmed = Path.TrimEndingDirectorySeparator(path);
            if (trimmed.Length == 0) return text;

            var comparison = OperatingSystem.IsWindows()
                ? StringComparison.OrdinalIgnoreCase
                : StringComparison.Ordinal;
            foreach (var variant in new[]
                     {
                         trimmed,
                         trimmed.Replace('\\', '/'),
                         trimmed.Replace('/', '\\')
                     }.Distinct(StringComparer.Ordinal))
            {
                text = text.Replace(variant, replacement, comparison);
            }
            return text;
        }

        private static long? TryGetFileSize(string path, bool exists)
        {
            if (!exists) return null;
            try
            {
                return new FileInfo(path).Length;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        }

        private static string Truncate(string value, int maxLength) =>
            value.Length <= maxLength ? value : value[..maxLength] + "...";

        private sealed record ModelDirectoryDescriptor(string Id, string Directory, string Source);
    }
}

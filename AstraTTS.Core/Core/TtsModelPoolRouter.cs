using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.ExceptionServices;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Inference;

namespace AstraTTS.Core.Core
{
    /// <summary>Batch 推理请求项。</summary>
    public sealed record TtsBatchRequestItem(
        string Text,
        TtsOptions? Options = null,
        string? AvatarId = null,
        string? ReferenceId = null);

    /// <summary>Batch 推理单项结果（成功或错误隔离）。</summary>
    public sealed record TtsBatchItemResult(
        int Index,
        string Text,
        bool Success,
        TtsResult? Result,
        string? Error);

    /// <summary>运行时单个模型池的状态快照（用于 /api/tts/status 与诊断）。</summary>
    public sealed record ModelPoolStatus(
        string Key,
        string ModelId,
        bool UseEngineV2,
        bool Initialized,
        int? SamplingRate,
        int ActiveLeases,
        int AvailableEngines,
        int Capacity,
        DateTimeOffset LastUsedUtc,
        int HighPriorityQueueDepth = 0,
        int NormalPriorityQueueDepth = 0,
        long DeviceWeightBytes = 0,
        long DeviceWorkspaceBytes = 0,
        long HostKvCacheBytes = 0);

    /// <summary>
    /// 按音色/请求路由到不同模型目录的引擎池路由器。
    /// 每个模型（引擎类型 + 模型 ID）拥有一个独立的 <see cref="TtsEnginePool"/>：
    /// 默认音色的池在 <see cref="InitializeAsync"/> 时初始化，其余模型在首次租借时惰性初始化。
    /// </summary>
    public class TtsModelPoolRouter : IDisposable
    {
        internal static readonly TimeSpan DefaultIdleTrimInterval = TimeSpan.FromSeconds(30);

        private readonly TTSConfig _config;
        private readonly Func<TTSConfig, ITtsEngine>? _engineFactory;
        private readonly Func<DateTime> _utcNow;
        private readonly SharedVulkanRuntimeRegistry _vulkanRegistry;
        private readonly SharedBertRegistry _bertRegistry;
        private readonly NativeBlas.ThreadBudgetCell _sharedCpuBudgetCell = new();
        private readonly AsyncDisposalQueue _disposalQueue;
        private readonly object _gate = new();
        private readonly Dictionary<string, PoolSlot> _pools = new(StringComparer.Ordinal);
        private readonly CancellationTokenSource _shutdownCts = new();
        private readonly SemaphoreSlim _coldLoadGate = new(1, 1);
        private int _activeTrims;
        private TaskCompletionSource? _trimsDrainedTcs;
        private int _activeColdLoadOps;
        private TaskCompletionSource? _coldLoadDrainedTcs;
        private bool _disposed;

        private bool HasMemoryBudget => _config.MaxVramBudgetBytes > 0 || _config.MaxKvCacheBudgetBytes > 0;

        internal TimeSpan IdleTrimThreshold { get; set; } = DefaultIdleTrimInterval;
        internal Func<(string Key, string ModelId, bool UseEngineV2), EngineMemoryUsage>? IncomingMemoryEstimator { get; set; }

        internal SharedVulkanRuntimeRegistry VulkanRegistry => _vulkanRegistry;
        internal SharedBertRegistry BertRegistry => _bertRegistry;
        internal int SharedCpuBudgetDivisor => _sharedCpuBudgetCell.Divisor;

        private sealed class PoolSlot
        {
            public PoolSlot(string key, string modelId, bool useEngineV2, TtsEnginePool pool, DateTime lastUsedUtc)
            {
                Key = key;
                ModelId = modelId;
                UseEngineV2 = useEngineV2;
                Pool = pool;
                LastUsedUtc = lastUsedUtc;
            }

            public string Key { get; }
            public string ModelId { get; }
            public bool UseEngineV2 { get; }
            public TtsEnginePool Pool { get; }
            public Task? InitTask;            // 受 _gate 保护：单飞共享初始化任务
            public bool Initializing;         // 受 _gate 保护：共享初始化任务是否仍在运行
            public volatile bool Initialized;
            public volatile Exception? InitError;
            public int InUse;                 // 受 _gate 保护：正在初始化/租借中的请求数
            public DateTime LastUsedUtc;      // 受 _gate 保护
            public bool Evicted;              // 受 _gate 保护
            public bool Trimming;             // 受 _gate 保护：正在执行 TrimIdleResources
        }

        /// <summary>
        /// 每个模型池的容量（与 config.PoolCapacity 一致，最小为 1）。
        /// 路由器中所有模型池使用相同容量；总并发容量为 Capacity * PoolCount。
        /// </summary>
        public int Capacity => Math.Max(1, _config.PoolCapacity);

        /// <summary>是否已完成默认模型池的初始化。</summary>
        public bool IsInitialized
        {
            get
            {
                string defaultKey = ResolveRoute(null).Key;
                lock (_gate)
                {
                    return _pools.TryGetValue(defaultKey, out var slot)
                           && slot.Initialized
                           && slot.Pool.IsInitialized;
                }
            }
        }

        /// <summary>当前已创建的模型池数量（包含正在初始化的池）。</summary>
        public int PoolCount
        {
            get { lock (_gate) return _pools.Count; }
        }

        /// <summary>当前已创建的模型池 key 快照（格式为 "v2:&lt;modelId&gt;" / "v1:&lt;modelId&gt;"）。</summary>
        public IReadOnlyList<string> ModelKeys
        {
            get { lock (_gate) return _pools.Keys.ToList(); }
        }

        /// <summary>
        /// 获取当前已加载（已创建且未驱逐）的模型池路由 key 集合快照。
        /// </summary>
        internal HashSet<string> GetLoadedRouteKeys()
        {
            lock (_gate)
            {
                var keys = new HashSet<string>(StringComparer.Ordinal);
                foreach (var pair in _pools)
                {
                    if (!pair.Value.Evicted)
                        keys.Add(pair.Key);
                }
                return keys;
            }
        }

        /// <summary>所有模型池当前已租出的引擎数量之和。</summary>
        public int ActiveLeases
        {
            get
            {
                List<TtsEnginePool> pools = SnapshotPools();
                int total = 0;
                foreach (var pool in pools) total += pool.ActiveLeases;
                return total;
            }
        }

        /// <summary>所有模型池当前空闲引擎数量之和。</summary>
        public int Available
        {
            get
            {
                List<TtsEnginePool> pools = SnapshotPools();
                int total = 0;
                foreach (var pool in pools) total += pool.Available;
                return total;
            }
        }

        /// <summary>所有已初始化模型池中是否至少有一个活跃的 Vulkan 后端。</summary>
        public bool IsVulkanActive
        {
            get
            {
                List<PoolSlot> slots;
                lock (_gate)
                {
                    slots = _pools.Values.ToList();
                }

                foreach (var slot in slots)
                {
                    if (slot.Initialized && slot.Pool.IsInitialized && slot.Pool.IsVulkanActive)
                        return true;
                }
                return false;
            }
        }

        /// <summary>
        /// 采样率。优先取默认模型池；默认池尚未初始化时取任意已初始化池；都没有时返回 32000。
        /// </summary>
        public int SamplingRate
        {
            get
            {
                string defaultKey = ResolveRoute(null).Key;
                List<PoolSlot> slots;
                lock (_gate)
                {
                    if (_pools.TryGetValue(defaultKey, out var defaultSlot)
                        && defaultSlot.Initialized
                        && defaultSlot.Pool.IsInitialized)
                    {
                        return defaultSlot.Pool.SamplingRate;
                    }
                    slots = _pools.Values.ToList();
                }

                foreach (var slot in slots)
                {
                    if (slot.Initialized && slot.Pool.IsInitialized)
                        return slot.Pool.SamplingRate;
                }
                return 32000;
            }
        }

        public TtsModelPoolRouter(TTSConfig config)
            : this(config, null, null)
        {
        }

        /// <summary>
        /// 可注入引擎工厂（供单元测试使用）。
        /// </summary>
        public TtsModelPoolRouter(TTSConfig config, Func<TTSConfig, ITtsEngine>? engineFactory)
            : this(config, engineFactory, null)
        {
        }

        internal TtsModelPoolRouter(
            TTSConfig config,
            Func<TTSConfig, ITtsEngine>? engineFactory,
            Func<DateTime>? utcNow,
            SharedVulkanRuntimeRegistry? vulkanRegistry = null,
            SharedBertRegistry? bertRegistry = null,
            int disposalQueueCapacity = AsyncDisposalQueue.DefaultCapacity,
            Action<Exception>? disposalErrorLogger = null)
        {
            _config = config ?? throw new ArgumentNullException(nameof(config));
            _engineFactory = engineFactory;
            _utcNow = utcNow ?? (() => DateTime.UtcNow);
            _vulkanRegistry = vulkanRegistry ?? new SharedVulkanRuntimeRegistry();
            _bertRegistry = bertRegistry ?? new SharedBertRegistry();
            _disposalQueue = new AsyncDisposalQueue(disposalQueueCapacity, disposalErrorLogger);
        }

        internal Task DrainBackgroundDisposalsAsync(CancellationToken cancellationToken = default)
            => _disposalQueue.WaitForIdleAsync(cancellationToken);

        private ITtsEngine CreateDefaultEngine(TTSConfig config)
            => config.UseEngineV2
                ? new TtsEngineV2(_vulkanRegistry, _bertRegistry)
                : new TtsEngineV1();

        /// <summary>
        /// 初始化默认音色对应的模型池（保持启动预热语义）。
        /// 其它模型池在首次 <see cref="LeaseAsync"/> 时惰性初始化。
        /// </summary>
        public async Task InitializeAsync(CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            var route = ResolveRoute(null);
            var slot = await AcquireAndEnsureInitializedSlotAsync(route, cancellationToken).ConfigureAwait(false);
            ReleaseSlot(slot);
        }

        /// <summary>
        /// 按音色 ID 租借对应模型池的引擎实例（默认 Normal 优先级）。使用完毕后需 Dispose 返回的 Lease。
        /// </summary>
        /// <param name="avatarId">
        /// 音色 ID（可选）。null/空白时使用 config.DefaultAvatarId。
        /// 显式传入未知音色时会立即抛出 <see cref="TtsValidationException"/>，避免触发无效模型池加载或驱逐。
        /// </param>
        public Task<EngineLease> LeaseAsync(string? avatarId = null, CancellationToken cancellationToken = default)
            => LeaseAsync(avatarId, EngineLeasePriority.Normal, cancellationToken);

        /// <summary>
        /// 按音色 ID 与优先级租借对应模型池的引擎实例。使用完毕后需 Dispose 返回的 Lease。
        /// </summary>
        public Task<EngineLease> LeaseAsync(
            string? avatarId,
            EngineLeasePriority priority,
            CancellationToken cancellationToken = default)
        {
            var deferredCap = AstraTTS.Inference.NativeBlas.BeginDeferredThreadCap();
            return LeaseWithDeferredCapAsync(avatarId, priority, deferredCap, cancellationToken);
        }

        private async Task<EngineLease> LeaseWithDeferredCapAsync(
            string? avatarId,
            EngineLeasePriority priority,
            AstraTTS.Inference.NativeBlas.DeferredThreadCap deferredCap,
            CancellationToken cancellationToken)
        {
            try
            {
                ThrowIfDisposed();
                cancellationToken.ThrowIfCancellationRequested();
                ValidateAvatarId(avatarId);
                try
                {
                    EvictIdlePools();
                }
                catch (ObjectDisposedException)
                {
                    // 忽略并发裁剪/销毁竞态；若当前路由器已销毁，后续 AcquireSlot 会抛出 ObjectDisposedException。
                }

                var route = ResolveRoute(avatarId);
                var slot = await AcquireAndEnsureInitializedSlotAsync(route, cancellationToken).ConfigureAwait(false);
                try
                {
                    return await slot.Pool.LeaseWithDeferredCapAsync(priority, deferredCap, cancellationToken).ConfigureAwait(false);
                }
                finally
                {
                    ReleaseSlot(slot);
                }
            }
            catch
            {
                deferredCap.Dispose();
                throw;
            }
        }

        /// <summary>
        /// 获取指定音色对应模型的实际采样率（必要时惰性初始化该模型池）。
        /// 用于流式响应头/CLI 输出在混合 V2(32k)/V5(48k) 模型场景下携带正确采样率。
        /// </summary>
        public async Task<int> GetSamplingRateAsync(string? avatarId = null, CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            ValidateAvatarId(avatarId);
            try
            {
                EvictIdlePools();
            }
            catch (ObjectDisposedException)
            {
                // 忽略并发裁剪/销毁竞态；若当前路由器已销毁，后续 AcquireSlot 会抛出 ObjectDisposedException。
            }
            var route = ResolveRoute(avatarId);
            var slot = await AcquireAndEnsureInitializedSlotAsync(route, cancellationToken).ConfigureAwait(false);
            try
            {
                return slot.Pool.SamplingRate;
            }
            finally
            {
                ReleaseSlot(slot);
            }
        }

        /// <summary>当前已创建模型池的状态快照（按 key 排序）。</summary>
        public IReadOnlyList<ModelPoolStatus> GetPoolStatuses()
        {
            lock (_gate)
            {
                return _pools.Values
                    .OrderBy(s => s.Key, StringComparer.Ordinal)
                    .Select(s =>
                    {
                        var metrics = s.Pool.GetMetricsSnapshot();
                        var memory = s.Initialized && s.Pool.IsInitialized ? s.Pool.GetMemoryUsage() : default;
                        return new ModelPoolStatus(
                            s.Key,
                            s.ModelId,
                            s.UseEngineV2,
                            s.Initialized && s.Pool.IsInitialized,
                            s.Initialized && s.Pool.IsInitialized ? s.Pool.SamplingRate : null,
                            metrics.ActiveLeases,
                            metrics.Available,
                            s.Pool.Capacity,
                            new DateTimeOffset(DateTime.SpecifyKind(s.LastUsedUtc, DateTimeKind.Utc)),
                            metrics.HighQueueDepth,
                            metrics.NormalQueueDepth,
                            memory.DeviceWeightBytes,
                            memory.DeviceWorkspaceBytes,
                            memory.HostKvCacheBytes);
                    })
                    .ToList();
            }
        }

        /// <summary>
        /// 回收空闲超过 <see cref="TTSConfig.ModelPoolIdleTimeoutSeconds"/> 的非默认模型池。
        /// 默认模型池始终固定在内存中不会被回收；非默认池仅在无活跃租约、无在途初始化/租借（InUse=0）时才会移除；
        /// 移除后旧池的 Dispose 在锁外执行，下一次请求会重建该模型池。
        /// </summary>
        public int EvictIdlePools() => EvictIdlePools(_utcNow());

        internal int EvictIdlePools(DateTime utcNow)
        {
            int timeoutSeconds = _config.ModelPoolIdleTimeoutSeconds;
            TimeSpan? timeout = timeoutSeconds > 0 ? TimeSpan.FromSeconds(timeoutSeconds) : null;
            TimeSpan trimThreshold = timeout.HasValue
                ? (timeout.Value < IdleTrimThreshold ? timeout.Value : IdleTrimThreshold)
                : IdleTrimThreshold;
            string defaultKey = ResolveRoute(null).Key;
            var toDispose = new List<TtsEnginePool>();
            var toTrim = new List<PoolSlot>();

            lock (_gate)
            {
                if (_disposed) return 0;
                foreach (var pair in _pools.ToList())
                {
                    var slot = pair.Value;
                    if (slot.Evicted || slot.InUse > 0 || slot.Initializing || slot.Trimming || !slot.Initialized) continue;
                    if (slot.Pool.ActiveLeases > 0) continue;

                    TimeSpan idleFor = utcNow - slot.LastUsedUtc;
                    bool isDefault = string.Equals(pair.Key, defaultKey, StringComparison.Ordinal);

                    if (!isDefault && timeout.HasValue && idleFor >= timeout.Value)
                    {
                        slot.Evicted = true;
                        _pools.Remove(pair.Key);
                        toDispose.Add(slot.Pool);
                        continue;
                    }

                    if (idleFor >= trimThreshold)
                    {
                        slot.Trimming = true;
                        toTrim.Add(slot);
                    }
                }

                if (toTrim.Count > 0)
                    _activeTrims++;
            }

            foreach (var pool in toDispose)
                _disposalQueue.Enqueue(pool);

            if (toTrim.Count > 0)
            {
                try
                {
                    foreach (var slot in toTrim)
                    {
                        try
                        {
                            slot.Pool.TrimIdleResources();
                        }
                        catch (ObjectDisposedException)
                        {
                            // 池或底层后端在并发销毁时抛出 ObjectDisposedException，安全忽略。
                        }
                        finally
                        {
                            lock (_gate)
                            {
                                slot.Trimming = false;
                            }
                        }
                    }
                }
                finally
                {
                    TaskCompletionSource? trimsDrainedToSignal = null;
                    lock (_gate)
                    {
                        foreach (var slot in toTrim)
                            slot.Trimming = false;
                        _activeTrims--;
                        if (_activeTrims == 0 && _trimsDrainedTcs != null)
                        {
                            trimsDrainedToSignal = _trimsDrainedTcs;
                            _trimsDrainedTcs = null;
                        }
                    }
                    trimsDrainedToSignal?.TrySetResult();
                }
            }
            return toDispose.Count;
        }

        private void ValidateAvatarId(string? avatarId)
        {
            if (string.IsNullOrWhiteSpace(avatarId))
                return;

            if (string.Equals(avatarId, _config.DefaultAvatarId, StringComparison.Ordinal))
                return;

            if (_config.Avatars != null && _config.Avatars.Any(a => a.Id == avatarId))
                return;

            throw new TtsValidationException(
                $"未找到音色 '{avatarId}'（DefaultAvatarId='{_config.DefaultAvatarId}'）。请检查配置中的 Avatars。");
        }

        /// <summary>
        /// 解析音色对应的模型路由（供诊断与测试使用）。
        /// </summary>
        internal (string Key, string ModelId, bool UseEngineV2) ResolveRoute(string? avatarId)
        {
            var defaultRoute = ResolveDefaultRoute();
            if (string.IsNullOrWhiteSpace(avatarId))
                return defaultRoute;

            Avatar? avatar = _config.Avatars?.FirstOrDefault(a => a.Id == avatarId);
            // 兼容旧配置：DefaultAvatarId 找不到条目时回退到 GetDefaultAvatar() 的语义（与 TtsEngineV2 一致）。
            if (avatar == null && avatarId == _config.DefaultAvatarId)
                return defaultRoute;

            if (avatar == null)
            {
                // 未知音色：回退到已解析的默认路由（LeaseAsync 会在 AcquireSlot 前拦截并抛出 TtsValidationException）。
                return defaultRoute;
            }

            if (!string.IsNullOrWhiteSpace(avatar.ModelId))
            {
                bool useV2 = avatar.UseEngineV2 ?? _config.UseEngineV2;
                string modelId = ValidateModelIdForEngine(avatar.ModelId!.Trim(), useV2);
                return (BuildRouteKey(useV2, modelId), modelId, useV2);
            }

            bool candidateUseV2 = avatar.UseEngineV2 ?? _config.UseEngineV2;
            string candidateBaseDir = candidateUseV2 ? _config.ModelsV2BaseDir : _config.ModelsV1BaseDir;
            if (!string.IsNullOrEmpty(avatar.Id))
            {
                if (!ResourcePathSecurity.IsValidResourceId(avatar.Id))
                    throw new TtsValidationException($"无效的音色 ID '{avatar.Id}'。");

                if (ResourcePathSecurity.TryResolveResourceDirectory(candidateBaseDir, avatar.Id, out var candidateDir, out _)
                    && Directory.Exists(candidateDir))
                {
                    return (BuildRouteKey(candidateUseV2, avatar.Id), avatar.Id, candidateUseV2);
                }
            }

            // 次级音色未设置 ModelId 且无专属模型目录：继承默认音色的路由（若未显式覆盖 UseEngineV2，一并继承其引擎版本）。
            bool resolvedUseV2 = avatar.UseEngineV2 ?? defaultRoute.UseEngineV2;
            string resolvedModelId = ValidateModelIdForEngine(defaultRoute.ModelId, resolvedUseV2);
            return (BuildRouteKey(resolvedUseV2, resolvedModelId), resolvedModelId, resolvedUseV2);
        }

        private (string Key, string ModelId, bool UseEngineV2) ResolveDefaultRoute()
        {
            Avatar? defaultAvatar = _config.Avatars != null ? _config.GetDefaultAvatar() : null;
            bool useV2 = defaultAvatar?.UseEngineV2 ?? _config.UseEngineV2;
            string modelId = defaultAvatar != null
                ? ResolveModelId(defaultAvatar, useV2, _config.DefaultAvatarId)
                : ValidateModelIdForEngine(_config.DefaultAvatarId, useV2);
            return (BuildRouteKey(useV2, modelId), modelId, useV2);
        }

        private string ResolveModelId(Avatar avatar, bool useV2, string fallbackModelId)
        {
            if (!string.IsNullOrWhiteSpace(avatar.ModelId))
                return ValidateModelIdForEngine(avatar.ModelId!.Trim(), useV2);

            string baseDir = useV2 ? _config.ModelsV2BaseDir : _config.ModelsV1BaseDir;
            if (!string.IsNullOrEmpty(avatar.Id))
            {
                if (!ResourcePathSecurity.IsValidResourceId(avatar.Id))
                    throw new TtsValidationException($"无效的音色 ID '{avatar.Id}'。");

                if (ResourcePathSecurity.TryResolveResourceDirectory(baseDir, avatar.Id, out var avatarDir, out _)
                    && Directory.Exists(avatarDir))
                    return avatar.Id;
            }

            return ValidateModelIdForEngine(fallbackModelId, useV2);
        }

        private string ValidateModelIdForEngine(string modelId, bool useV2)
        {
            string baseDir = useV2 ? _config.ModelsV2BaseDir : _config.ModelsV1BaseDir;
            if (!ResourcePathSecurity.TryResolveResourceDirectory(baseDir, modelId, out _, out var error))
                throw new TtsValidationException($"无效的模型目录 ID: {error}");
            return modelId;
        }

        private static string BuildRouteKey(bool useV2, string modelId)
            => $"{(useV2 ? "v2" : "v1")}:{modelId}";

        private bool TryAcquireWarmSlot(string routeKey, out PoolSlot? slot)
        {
            lock (_gate)
            {
                if (_disposed)
                    throw new ObjectDisposedException(nameof(TtsModelPoolRouter));

                if (_pools.TryGetValue(routeKey, out var existing)
                    && !existing.Evicted
                    && existing.Initialized
                    && existing.InitError == null
                    && existing.Pool.IsInitialized)
                {
                    existing.InUse++;
                    existing.LastUsedUtc = _utcNow();
                    slot = existing;
                    return true;
                }
            }

            slot = null;
            return false;
        }

        private async Task<PoolSlot> AcquireAndEnsureInitializedSlotAsync(
            (string Key, string ModelId, bool UseEngineV2) route,
            CancellationToken cancellationToken)
        {
            if (!HasMemoryBudget)
            {
                var unbudgetedSlot = AcquireSlot(route, out _);
                try
                {
                    await EnsureInitializedAsync(unbudgetedSlot, cancellationToken).ConfigureAwait(false);
                    return unbudgetedSlot;
                }
                catch
                {
                    ReleaseAndCleanupUnstartedSlot(unbudgetedSlot);
                    throw;
                }
            }

            // Warm hits bypass the cold-load admission gate completely so active inference is never blocked.
            if (TryAcquireWarmSlot(route.Key, out var warmSlot))
                return warmSlot!;

            lock (_gate)
            {
                if (_disposed)
                    throw new ObjectDisposedException(nameof(TtsModelPoolRouter));
                _activeColdLoadOps++;
            }

            try
            {
                using var linkedCts = cancellationToken.CanBeCanceled
                    ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _shutdownCts.Token)
                    : null;
                var waitToken = linkedCts?.Token ?? _shutdownCts.Token;

                bool gateAcquired = false;
                try
                {
                    try
                    {
                        await _coldLoadGate.WaitAsync(waitToken).ConfigureAwait(false);
                        gateAcquired = true;
                    }
                    catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested && _shutdownCts.IsCancellationRequested)
                    {
                        throw new ObjectDisposedException(nameof(TtsModelPoolRouter));
                    }

                    ThrowIfDisposed();
                    cancellationToken.ThrowIfCancellationRequested();

                    // Re-check _pools inside the gate: an earlier waiter may have already initialized this model.
                    if (TryAcquireWarmSlot(route.Key, out var existingWarmSlot))
                        return existingWarmSlot!;

                    // Wait for any lingering background initialization left behind by a previously canceled caller
                    // so budget accounting sees exact post-initialization GetMemoryUsage() values.
                    await WaitForInFlightInitializationsAsync(waitToken, cancellationToken).ConfigureAwait(false);

                    if (TryAcquireWarmSlot(route.Key, out existingWarmSlot))
                        return existingWarmSlot!;

                    // Drain any pending background disposals before budget evaluation.
                    await WaitForDisposalsAsync(waitToken, cancellationToken).ConfigureAwait(false);

                    var slot = AcquireSlot(route, out bool evictedAny);
                    try
                    {
                        // Synchronously drain any evicted victims (or concurrent idle evictions) before allocating new memory.
                        if (evictedAny || _disposalQueue.PendingCount > 0)
                            await WaitForDisposalsAsync(waitToken, cancellationToken).ConfigureAwait(false);

                        await EnsureInitializedAsync(slot, cancellationToken).ConfigureAwait(false);
                        return slot;
                    }
                    catch
                    {
                        ReleaseAndCleanupUnstartedSlot(slot);
                        throw;
                    }
                }
                finally
                {
                    if (gateAcquired)
                        _coldLoadGate.Release();
                }
            }
            finally
            {
                TaskCompletionSource? drainedToSignal = null;
                lock (_gate)
                {
                    _activeColdLoadOps--;
                    if (_activeColdLoadOps == 0 && _coldLoadDrainedTcs != null)
                    {
                        drainedToSignal = _coldLoadDrainedTcs;
                        _coldLoadDrainedTcs = null;
                    }
                }
                drainedToSignal?.TrySetResult();
            }
        }

        private async Task WaitForInFlightInitializationsAsync(CancellationToken waitToken, CancellationToken callerToken)
        {
            while (true)
            {
                List<Task>? inFlight = null;
                lock (_gate)
                {
                    if (_disposed)
                        throw new ObjectDisposedException(nameof(TtsModelPoolRouter));

                    foreach (var slot in _pools.Values)
                    {
                        if (slot.Initializing && slot.InitTask != null && !slot.InitTask.IsCompleted)
                        {
                            inFlight ??= new List<Task>();
                            inFlight.Add(slot.InitTask);
                        }
                    }
                }

                if (inFlight == null)
                    return;

                try
                {
                    await Task.WhenAll(inFlight).WaitAsync(waitToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (!callerToken.IsCancellationRequested && _shutdownCts.IsCancellationRequested)
                {
                    throw new ObjectDisposedException(nameof(TtsModelPoolRouter));
                }
            }
        }

        private async Task WaitForDisposalsAsync(CancellationToken waitToken, CancellationToken callerToken)
        {
            try
            {
                await _disposalQueue.WaitForIdleAsync(waitToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!callerToken.IsCancellationRequested && _shutdownCts.IsCancellationRequested)
            {
                throw new ObjectDisposedException(nameof(TtsModelPoolRouter));
            }
        }

        private PoolSlot AcquireSlot((string Key, string ModelId, bool UseEngineV2) route, out bool evictedAny)
        {
            string defaultKey = ResolveRoute(null).Key;
            List<TtsEnginePool>? toDispose = null;
            PoolSlot slot;

            lock (_gate)
            {
                if (_disposed)
                    throw new ObjectDisposedException(nameof(TtsModelPoolRouter));

                DateTime now = _utcNow();
                if (!_pools.TryGetValue(route.Key, out slot!))
                {
                    int maxLoadedModels = _config.MaxLoadedModels;
                    long maxVramBudgetBytes = _config.MaxVramBudgetBytes;
                    long maxKvCacheBudgetBytes = _config.MaxKvCacheBudgetBytes;

                    if (_pools.Count > 0 && (maxLoadedModels > 0 || maxVramBudgetBytes > 0 || maxKvCacheBudgetBytes > 0))
                    {
                        var usageByKey = new Dictionary<string, EngineMemoryUsage>(_pools.Count, StringComparer.Ordinal);
                        long totalVramBytes = 0;
                        long totalKvBytes = 0;
                        int vramPoolCount = 0;
                        int kvPoolCount = 0;

                        foreach (var kvp in _pools)
                        {
                            var u = kvp.Value.Initialized && kvp.Value.Pool.IsInitialized
                                ? kvp.Value.Pool.GetMemoryUsage()
                                : default;
                            usageByKey[kvp.Key] = u;
                            if (u.TotalDeviceBytes > 0)
                            {
                                totalVramBytes += u.TotalDeviceBytes;
                                vramPoolCount++;
                            }
                            if (u.HostKvCacheBytes > 0)
                            {
                                totalKvBytes += u.HostKvCacheBytes;
                                kvPoolCount++;
                            }
                        }

                        EngineMemoryUsage estimatedIncoming;
                        if (IncomingMemoryEstimator != null)
                        {
                            estimatedIncoming = IncomingMemoryEstimator(route);
                        }
                        else
                        {
                            long avgVram = vramPoolCount > 0 ? totalVramBytes / vramPoolCount : 0;
                            long avgKv = kvPoolCount > 0 ? totalKvBytes / kvPoolCount : 0;
                            estimatedIncoming = new EngineMemoryUsage(avgVram, 0, avgKv);
                        }

                        long estimatedVramBytes = estimatedIncoming.TotalDeviceBytes;
                        long estimatedKvBytes = estimatedIncoming.HostKvCacheBytes;

                        bool ExceedsCount(int count) => maxLoadedModels > 0 && count >= maxLoadedModels;
                        bool ExceedsVram(long vram) => maxVramBudgetBytes > 0 && (vram + estimatedVramBytes) > maxVramBudgetBytes;
                        bool ExceedsKv(long kv) => maxKvCacheBudgetBytes > 0 && (kv + estimatedKvBytes) > maxKvCacheBudgetBytes;

                        if (ExceedsCount(_pools.Count) || ExceedsVram(totalVramBytes) || ExceedsKv(totalKvBytes))
                        {
                            var candidates = _pools.Values
                                .Where(s => !string.Equals(s.Key, defaultKey, StringComparison.Ordinal)
                                            && !s.Evicted
                                            && s.InUse == 0
                                            && !s.Initializing
                                            && !s.Trimming
                                            && s.Pool.ActiveLeases == 0)
                                .OrderBy(s => s.LastUsedUtc)
                                .ThenBy(s => s.Key, StringComparer.Ordinal)
                                .ToList();

                            int remainingCount = _pools.Count;
                            long remainingVram = totalVramBytes;
                            long remainingKv = totalKvBytes;
                            var victims = new List<PoolSlot>();

                            for (int i = 0; i < candidates.Count
                                && (ExceedsCount(remainingCount) || ExceedsVram(remainingVram) || ExceedsKv(remainingKv)); i++)
                            {
                                var candidate = candidates[i];
                                var u = usageByKey[candidate.Key];
                                victims.Add(candidate);
                                remainingCount--;
                                remainingVram = Math.Max(0, remainingVram - u.TotalDeviceBytes);
                                remainingKv = Math.Max(0, remainingKv - u.HostKvCacheBytes);
                            }

                            if (ExceedsCount(remainingCount))
                            {
                                throw new InvalidOperationException(
                                    $"Model pool capacity limit ({maxLoadedModels}) reached; all loaded pools are either pinned or currently in use and cannot be evicted to load '{route.Key}'.");
                            }
                            if (ExceedsVram(remainingVram))
                            {
                                throw new InvalidOperationException(
                                    $"Model pool VRAM budget ({maxVramBudgetBytes} bytes) exceeded (remaining={remainingVram} bytes, estimatedIncoming={estimatedVramBytes} bytes); all loaded pools are either pinned or currently in use and cannot be evicted to load '{route.Key}'.");
                            }
                            if (ExceedsKv(remainingKv))
                            {
                                throw new InvalidOperationException(
                                    $"Model pool KV-cache budget ({maxKvCacheBudgetBytes} bytes) exceeded (remaining={remainingKv} bytes, estimatedIncoming={estimatedKvBytes} bytes); all loaded pools are either pinned or currently in use and cannot be evicted to load '{route.Key}'.");
                            }

                            if (victims.Count > 0)
                            {
                                toDispose = new List<TtsEnginePool>(victims.Count);
                                foreach (var victim in victims)
                                {
                                    victim.Evicted = true;
                                    _pools.Remove(victim.Key);
                                    toDispose.Add(victim.Pool);
                                }
                            }
                        }
                    }

                    var poolConfig = CreatePoolConfig(_config, route.ModelId, route.UseEngineV2);
                    PoolSlot? createdSlot = null;
                    var effectiveFactory = _engineFactory ?? CreateDefaultEngine;
                    var pool = new TtsEnginePool(poolConfig, effectiveFactory, () =>
                    {
                        var s = Volatile.Read(ref createdSlot);
                        if (s != null) TouchSlot(s);
                    }, _sharedCpuBudgetCell);
                    slot = new PoolSlot(route.Key, route.ModelId, route.UseEngineV2, pool, now);
                    Volatile.Write(ref createdSlot, slot);
                    _pools[route.Key] = slot;
                }

                slot.InUse++;
                slot.LastUsedUtc = now;
            }

            evictedAny = toDispose != null && toDispose.Count > 0;
            if (toDispose != null)
            {
                foreach (var pool in toDispose)
                    _disposalQueue.Enqueue(pool);
            }

            return slot;
        }

        private void TouchSlot(PoolSlot slot)
        {
            lock (_gate)
            {
                if (!_disposed && !slot.Evicted)
                    slot.LastUsedUtc = _utcNow();
            }
        }

        private void ReleaseSlot(PoolSlot slot)
        {
            lock (_gate)
            {
                if (slot.InUse > 0) slot.InUse--;
                if (!_disposed && !slot.Evicted)
                    slot.LastUsedUtc = _utcNow();
            }
        }

        private void ReleaseAndCleanupUnstartedSlot(PoolSlot slot)
        {
            bool shouldDispose = false;
            lock (_gate)
            {
                if (slot.InUse > 0) slot.InUse--;
                if (slot.InUse == 0 && !slot.Initialized && !slot.Initializing && slot.InitTask == null && !slot.Evicted)
                {
                    slot.Evicted = true;
                    if (_pools.TryGetValue(slot.Key, out var current) && ReferenceEquals(current, slot))
                        _pools.Remove(slot.Key);
                    shouldDispose = true;
                }
                else if (!_disposed && !slot.Evicted)
                {
                    slot.LastUsedUtc = _utcNow();
                }
            }

            if (shouldDispose)
            {
                try { slot.Pool.Dispose(); } catch { /* best effort */ }
            }
        }

        private async Task EnsureInitializedAsync(PoolSlot slot, CancellationToken cancellationToken)
        {
            if (slot.Initialized && slot.InitError == null)
                return;

            cancellationToken.ThrowIfCancellationRequested();

            Task initTask;
            lock (_gate)
            {
                if (slot.InitError != null)
                    ExceptionDispatchInfo.Capture(slot.InitError).Throw();
                if (slot.Initialized)
                    return;
                if (_disposed)
                    throw new ObjectDisposedException(nameof(TtsModelPoolRouter));

                initTask = slot.InitTask ??= StartSlotInitializationLocked(slot);
            }

            await initTask.WaitAsync(cancellationToken).ConfigureAwait(false);

            var error = slot.InitError;
            if (error != null)
                ExceptionDispatchInfo.Capture(error).Throw();
        }

        private Task StartSlotInitializationLocked(PoolSlot slot)
        {
            slot.Initializing = true;
            var shutdownToken = _shutdownCts.Token;
            return Task.Run(() => RunSlotInitializationAsync(slot, shutdownToken));
        }

        private async Task RunSlotInitializationAsync(PoolSlot slot, CancellationToken shutdownToken)
        {
            Exception? error = null;
            bool shouldDisposePool = false;

            try
            {
                await slot.Pool.InitializeAsync(shutdownToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                error = ex;
                shouldDisposePool = true;
            }

            lock (_gate)
            {
                slot.Initializing = false;
                if (error == null)
                {
                    if (_disposed || slot.Evicted)
                    {
                        error = new ObjectDisposedException(nameof(TtsModelPoolRouter));
                        slot.InitError = error;
                        shouldDisposePool = true;
                    }
                    else
                    {
                        slot.Initialized = true;
                        slot.LastUsedUtc = _utcNow();
                    }
                }
                else
                {
                    if (_disposed && error is OperationCanceledException && shutdownToken.IsCancellationRequested)
                    {
                        error = new ObjectDisposedException(nameof(TtsModelPoolRouter), error);
                    }

                    // 初始化失败或路由器已销毁：移除并销毁失败的池，避免污染路由缓存；下一次请求会重建并重试。
                    slot.InitError = error;
                    slot.Evicted = true;
                    if (_pools.TryGetValue(slot.Key, out var current) && ReferenceEquals(current, slot))
                        _pools.Remove(slot.Key);
                }
            }

            if (shouldDisposePool)
            {
                try { slot.Pool.Dispose(); } catch { /* best effort */ }
            }
        }

        private List<TtsEnginePool> SnapshotPools()
        {
            lock (_gate)
            {
                return _pools.Values.Select(s => s.Pool).ToList();
            }
        }

        private void ThrowIfDisposed()
        {
            lock (_gate)
            {
                if (_disposed)
                    throw new ObjectDisposedException(nameof(TtsModelPoolRouter));
            }
        }

        public void Dispose()
        {
            List<TtsEnginePool> pools;
            List<Task> pendingTeardown;
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                pools = _pools.Values.Select(s => s.Pool).ToList();
                pendingTeardown = _pools.Values
                    .Where(s => s.InitTask != null && !s.InitTask.IsCompleted)
                    .Select(s => s.InitTask!)
                    .ToList();
                if (_activeTrims > 0)
                {
                    _trimsDrainedTcs ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                    pendingTeardown.Add(_trimsDrainedTcs.Task);
                }
                if (_activeColdLoadOps > 0)
                {
                    _coldLoadDrainedTcs ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                    pendingTeardown.Add(_coldLoadDrainedTcs.Task);
                }
                foreach (var slot in _pools.Values)
                    slot.Evicted = true;
                _pools.Clear();
            }

            try { _shutdownCts.Cancel(); } catch { /* best effort */ }

            foreach (var pool in pools)
            {
                // 池自身会延迟销毁仍有在途租约或正在执行 TrimIdleResources 的引擎。
                pool.Dispose();
            }

            // 后台冷加载与空闲裁剪仍可能使用共享 BERT / Vulkan 注册表与 disposal 队列，必须在所有
            // in-flight 初始化与裁剪完成后再释放这些共享资源，避免 ObjectDisposedException / native UAF。
            void DisposeSharedResources()
            {
                try { _disposalQueue.Dispose(); } catch { /* best effort */ }
                try { _bertRegistry.Dispose(); } catch { /* best effort */ }
                try { _vulkanRegistry.Dispose(); } catch { /* best effort */ }
                try { _coldLoadGate.Dispose(); } catch { /* best effort */ }
                try { _shutdownCts.Dispose(); } catch { /* best effort */ }
            }

            if (pendingTeardown.Count == 0)
            {
                DisposeSharedResources();
            }
            else
            {
                _ = Task.WhenAll(pendingTeardown).ContinueWith(
                    static (_, state) => ((Action)state!)(),
                    (Action)DisposeSharedResources,
                    CancellationToken.None,
                    TaskContinuationOptions.ExecuteSynchronously,
                    TaskScheduler.Default);
            }
        }

        /// <summary>
        /// 为单个模型池克隆配置：设置运行时模型目录覆盖 RuntimeModelId（= modelId）与 UseEngineV2，
        /// 同时保留原始 DefaultAvatarId、其余设置与 Avatars 不变，且不修改原始配置。
        /// </summary>
        internal static TTSConfig CreatePoolConfig(TTSConfig source, string modelId, bool useEngineV2)
        {
            string baseDir = useEngineV2 ? source.ModelsV2BaseDir : source.ModelsV1BaseDir;
            if (!ResourcePathSecurity.TryResolveResourceDirectory(baseDir, modelId, out _, out var error))
                throw new TtsValidationException($"无效的模型目录 ID: {error}");

            return new TTSConfig
            {
                ResourcesDir = source.ResourcesDir,
                DefaultAvatarId = source.DefaultAvatarId,
                RuntimeModelId = modelId,
                Avatars = source.Avatars?.Select(CloneAvatar).ToList() ?? new List<Avatar>(),
                UseEngineV2 = useEngineV2,

                UseDirectML = source.UseDirectML,
                CfmBucketFrames = source.CfmBucketFrames,
                DirectMLWarmupFrames = source.DirectMLWarmupFrames != null
                    ? new List<int>(source.DirectMLWarmupFrames)
                    : null,
                VocoderBucketFrames = source.VocoderBucketFrames,
                V5VocoderBackend = source.V5VocoderBackend,
                V5FrontendBackend = source.V5FrontendBackend,
                VqEncoderBackend = source.VqEncoderBackend,
                V5CfmCondBackend = source.V5CfmCondBackend,
                SslBackend = source.SslBackend,
                BertBackend = source.BertBackend,
                GptEncoderBackend = source.GptEncoderBackend,
                GptStepBackend = source.GptStepBackend,
                SovitsBackend = source.SovitsBackend,
                V5CfmStepBackend = source.V5CfmStepBackend,
                V5EncpBackend = source.V5EncpBackend,
                StreamPipeline = source.StreamPipeline,
                IntraOpThreadsByGraph = source.IntraOpThreadsByGraph != null
                    ? new Dictionary<string, int>(source.IntraOpThreadsByGraph)
                    : null,
                IntraOpSpinningByGraph = source.IntraOpSpinningByGraph != null
                    ? new Dictionary<string, bool>(source.IntraOpSpinningByGraph)
                    : null,
                DirectMLSessions = source.DirectMLSessions != null
                    ? new List<string>(source.DirectMLSessions)
                    : null,
                V2Accelerator = source.V2Accelerator,
                VulkanDeviceIndex = source.VulkanDeviceIndex,
                VulkanAllowSoftwareDevice = source.VulkanAllowSoftwareDevice,
                VulkanValidation = source.VulkanValidation,
                VulkanModules = source.VulkanModules != null
                    ? new List<string>(source.VulkanModules)
                    : null,
                VulkanFallbackToCpu = source.VulkanFallbackToCpu,
                VulkanPrecision = source.VulkanPrecision,
                UseCoreML = source.UseCoreML,
                CoreMLFlags = source.CoreMLFlags,

                IntraOpNumThreads = source.IntraOpNumThreads,
                InterOpNumThreads = source.InterOpNumThreads,
                GraphOptimizationLevel = source.GraphOptimizationLevel,
                IntraOpAllowSpinning = source.IntraOpAllowSpinning,
                PoolCapacity = source.PoolCapacity,
                MaxQueueDepth = source.MaxQueueDepth,
                MaxHighQueueDepth = source.MaxHighQueueDepth,
                MaxNormalQueueDepth = source.MaxNormalQueueDepth,
                QueueTimeoutMs = source.QueueTimeoutMs,
                QueueRetryAfterSeconds = source.QueueRetryAfterSeconds,
                MaxConsecutiveHighPriorityLeases = source.MaxConsecutiveHighPriorityLeases,
                MaxBatchConcurrency = source.MaxBatchConcurrency,
                MaxConcurrentFfmpeg = source.MaxConcurrentFfmpeg,
                MaxFfmpegQueueDepth = source.MaxFfmpegQueueDepth,
                ReuseMemory = source.ReuseMemory,
                ModelPoolIdleTimeoutSeconds = source.ModelPoolIdleTimeoutSeconds,
                MaxLoadedModels = source.MaxLoadedModels,
                MaxVramBudgetBytes = source.MaxVramBudgetBytes,
                MaxKvCacheBudgetBytes = source.MaxKvCacheBudgetBytes,
                GptStepBatchSize = source.GptStepBatchSize,
                CfmStepBatchSize = source.CfmStepBatchSize,

                Speed = source.Speed,
                NoiseScale = source.NoiseScale,
                TopK = source.TopK,
                Temperature = source.Temperature,
                RepetitionPenalty = source.RepetitionPenalty,
                TopP = source.TopP,
                SentencePauseMs = source.SentencePauseMs,
                BoundaryFadeMs = source.BoundaryFadeMs,
                ReferenceSslTrailingSilenceMs = source.ReferenceSslTrailingSilenceMs,
                ReferenceSslSilenceThresholdDb = source.ReferenceSslSilenceThresholdDb,

                StreamingChunkSize = source.StreamingChunkSize,
                StreamingPreBufferChunks = source.StreamingPreBufferChunks,
                StreamingMode = source.StreamingMode,

                WasapiExclusiveMode = source.WasapiExclusiveMode,
                LockFreeBufferSize = source.LockFreeBufferSize,

                DebugMode = source.DebugMode,
                Inference = source.Inference?.Clone() ?? new TTSConfig.InferenceConfig(),
                G2P = CloneG2P(source.G2P),

                EnableAdminEndpoints = source.EnableAdminEndpoints,
                AdminApiKey = source.AdminApiKey,
                OpenAIApiKey = source.OpenAIApiKey,
                AllowedBrowseRoots = source.AllowedBrowseRoots != null
                    ? new List<string>(source.AllowedBrowseRoots)
                    : null,
                ConverterPython = source.ConverterPython,
            };
        }

        private static Avatar CloneAvatar(Avatar source)
        {
            return new Avatar
            {
                Id = source.Id,
                Name = source.Name,
                Description = source.Description,
                UseEngineV2 = source.UseEngineV2,
                ModelId = source.ModelId,
                DefaultReferenceId = source.DefaultReferenceId,
                References = source.References?.Select(r => new ReferenceAudio
                {
                    Id = r.Id,
                    Name = r.Name,
                    AudioPath = r.AudioPath,
                    Text = r.Text,
                    Language = r.Language,
                }).ToList() ?? new List<ReferenceAudio>(),
            };
        }

        private static TTSConfig.G2PConfig CloneG2P(TTSConfig.G2PConfig? source)
        {
            if (source == null) return new TTSConfig.G2PConfig();
            return new TTSConfig.G2PConfig
            {
                CustomDictPath = source.CustomDictPath,
                PriorityMode = source.PriorityMode,
                Languages = source.Languages != null
                    ? new List<string>(source.Languages)
                    : null!,
            };
        }
    }
}

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using AstraTTS.Core.Config;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// AstraTTS.Core SDK 核心类，提供高层级 API。
    /// </summary>
    public class AstraTtsSdk : IDisposable
    {
        private TtsModelPoolRouter? _router;
        private readonly Func<TTSConfig, ITtsEngine>? _engineFactory;
        private readonly Func<DateTime>? _utcNow;
        private TTSConfig _config;
        private readonly object _lock = new();
        private readonly SemaphoreSlim _reloadLock = new(1, 1);
        private bool _disposed;

        /// <summary>
        /// 配置通过 <see cref="ReloadConfigAsync"/> 或 <see cref="ApplyConfigAsync"/> 热更新成功后触发。
        /// </summary>
        public event Action<TTSConfig>? ConfigChanged;

        /// <summary>
        /// 获取采样率。
        /// </summary>
        public int SamplingRate
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _router!.SamplingRate;
                }
            }
        }

        /// <summary>
        /// 获取指定音色/模型实际使用的采样率（必要时惰性加载该模型池）。
        /// 多模型混合（V2 32 kHz / V5 48 kHz）时用于流式元数据与输出文件。
        /// </summary>
        public async Task<int> GetSamplingRateAsync(string? avatarId = null, CancellationToken cancellationToken = default)
        {
            TtsModelPoolRouter router;
            lock (_lock)
            {
                ThrowIfDisposed();
                router = _router!;
            }
            return await router.GetSamplingRateAsync(avatarId, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>
        /// 获取当前已创建模型池的运行时状态快照。
        /// </summary>
        public IReadOnlyList<ModelPoolStatus> GetModelPools()
        {
            TtsModelPoolRouter router;
            lock (_lock)
            {
                ThrowIfDisposed();
                router = _router!;
            }
            return router.GetPoolStatuses();
        }

        /// <summary>按配置的空闲超时回收空闲模型池，返回回收数量。</summary>
        public int EvictIdleModelPools()
        {
            TtsModelPoolRouter router;
            lock (_lock)
            {
                ThrowIfDisposed();
                router = _router!;
            }
            return router.EvictIdlePools();
        }

        /// <summary>
        /// 当前已初始化的模型池中是否至少有一个活跃的 Vulkan 后端。
        /// </summary>
        public bool IsVulkanActive
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _router!.IsVulkanActive;
                }
            }
        }

        /// <summary>
        /// 获取当前实际生效的执行设备名称（V1 为 "ONNX Runtime"，V2 仅在至少有一个活跃 Vulkan 后端时为 "Vulkan/CPU"，否则为 "CPU"）。
        /// </summary>
        public string ActiveDevice
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    if (!_config.UseEngineV2)
                        return "ONNX Runtime";
                    return _router!.IsVulkanActive ? "Vulkan/CPU" : "CPU";
                }
            }
        }

        /// <summary>
        /// 获取当前生效的配置。
        /// </summary>
        public TTSConfig Config
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _config;
                }
            }
        }

        /// <summary>
        /// 获取所有可用的音色。
        /// </summary>
        public IReadOnlyList<Avatar> Avatars
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _config.Avatars;
                }
            }
        }

        /// <summary>引擎池是否已初始化完成。</summary>
        public bool IsInitialized
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _router!.IsInitialized;
                }
            }
        }

        /// <summary>当前池容量。</summary>
        public int PoolCapacity
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _router!.Capacity;
                }
            }
        }

        /// <summary>当前正在处理的租约数。</summary>
        public int ActiveLeases
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _router!.ActiveLeases;
                }
            }
        }

        /// <summary>当前空闲引擎数。</summary>
        public int AvailableEngines
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _router!.Available;
                }
            }
        }

        /// <summary>
        /// 初始化 SDK。
        /// </summary>
        /// <param name="config">配置对象。如果为 null 则尝试加载默认配置。</param>
        public AstraTtsSdk(TTSConfig? config = null)
            : this(config, null)
        {
        }

        /// <summary>
        /// 可注入引擎工厂与时钟（供单元测试使用）。
        /// </summary>
        internal AstraTtsSdk(TTSConfig? config, Func<TTSConfig, ITtsEngine>? engineFactory, Func<DateTime>? utcNow = null)
        {
            _config = config ?? TTSConfig.Load();
            _engineFactory = engineFactory;
            _utcNow = utcNow;
            _router = new TtsModelPoolRouter(_config, _engineFactory, _utcNow);
        }

        /// <summary>
        /// 异步初始化引擎。可重复调用；并发调用只会初始化一次。
        /// </summary>
        public async Task InitializeAsync(CancellationToken cancellationToken = default)
        {
            TtsModelPoolRouter router;
            lock (_lock)
            {
                ThrowIfDisposed();
                router = _router!;
            }
            await router.InitializeAsync(cancellationToken).ConfigureAwait(false);
        }

        /// <summary>
        /// 重新加载配置并重新初始化引擎。
        /// </summary>
        public async Task ReloadConfigAsync()
        {
            ThrowIfDisposed();
            await _reloadLock.WaitAsync().ConfigureAwait(false);
            try
            {
                ThrowIfDisposed();
                var newConfig = TTSConfig.Reload();
                await ApplyConfigCoreAsync(newConfig).ConfigureAwait(false);
                Console.WriteLine("[AstraTTS] Configuration reloaded successfully.");
            }
            finally
            {
                _reloadLock.Release();
            }
        }

        /// <summary>
        /// 直接应用当前配置（或指定配置）到引擎。
        /// 不会从磁盘重新加载配置文件。
        /// </summary>
        public async Task ApplyConfigAsync(TTSConfig? config = null)
        {
            ThrowIfDisposed();
            await _reloadLock.WaitAsync().ConfigureAwait(false);
            try
            {
                await ApplyConfigCoreAsync(config).ConfigureAwait(false);
            }
            finally
            {
                _reloadLock.Release();
            }
        }

        private async Task ApplyConfigCoreAsync(TTSConfig? config)
        {
            TTSConfig targetConfig;
            lock (_lock)
            {
                ThrowIfDisposed();
                targetConfig = config ?? _config;
            }

            var newRouter = new TtsModelPoolRouter(targetConfig, _engineFactory, _utcNow);
            try
            {
                await newRouter.InitializeAsync().ConfigureAwait(false);
            }
            catch
            {
                newRouter.Dispose();
                throw;
            }

            TtsModelPoolRouter oldRouter;
            lock (_lock)
            {
                if (_disposed)
                {
                    newRouter.Dispose();
                    throw new ObjectDisposedException(nameof(AstraTtsSdk));
                }
                oldRouter = _router!;
                _router = newRouter;
                _config = targetConfig;
            }

            // 旧路由器立即标记 disposed；已租出的旧引擎在租约归还时释放，避免打断在途请求。
            oldRouter.Dispose();
            ConfigChanged?.Invoke(targetConfig);
        }

        /// <summary>
        /// 获取指定 ID 的音色。
        /// </summary>
        public Avatar? GetAvatar(string? avatarId)
        {
            TTSConfig config;
            lock (_lock)
            {
                ThrowIfDisposed();
                config = _config;
            }

            if (string.IsNullOrEmpty(avatarId))
                avatarId = config.DefaultAvatarId;

            return config.Avatars.Find(a => a.Id == avatarId);
        }

        /// <summary>
        /// 全量合成音频。
        /// </summary>
        /// <param name="text">待合成文本</param>
        /// <param name="options">推理选项。如果为 null 则使用配置中的默认值。</param>
        /// <param name="avatarId">音色 ID (可选)。</param>
        /// <param name="referenceId">参考音频 ID (可选)。</param>
        /// <returns>包含音频数据和元数据的 TtsResult</returns>
        public async Task<TtsResult> PredictAsync(string text, TtsOptions? options = null, string? avatarId = null, string? referenceId = null, CancellationToken cancellationToken = default)
        {
            if (string.IsNullOrWhiteSpace(text))
                throw new ArgumentException("Text cannot be empty.", nameof(text));

            TtsModelPoolRouter router;
            TTSConfig config;
            lock (_lock)
            {
                ThrowIfDisposed();
                router = _router!;
                config = _config;
            }

            var opt = PrepareOptions(options, config, avatarId, referenceId);
            using var lease = await router.LeaseAsync(opt.AvatarId, EngineLeasePriority.Normal, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            return await lease.Engine.PredictAsync(text, opt, cancellationToken).ConfigureAwait(false);
        }

        private readonly record struct BatchDispatchEntry(
            int OriginalIndex,
            TtsBatchRequestItem Item,
            int TextLength);

        private sealed class BatchDispatchGroup
        {
            public BatchDispatchGroup(string routeKey, bool isLoaded, int firstOrder)
            {
                RouteKey = routeKey;
                IsLoaded = isLoaded;
                FirstOrder = firstOrder;
            }

            public string RouteKey { get; }
            public bool IsLoaded { get; }
            public int FirstOrder { get; }
            public List<BatchDispatchEntry> Entries { get; } = new();
        }

        private readonly record struct BatchDispatchPlan(
            List<BatchDispatchGroup> Groups,
            bool RequiresGroupDrain);

        private static BatchDispatchPlan BuildBatchDispatchPlan(
            IReadOnlyList<TtsBatchRequestItem> items,
            TtsModelPoolRouter router,
            TTSConfig config)
        {
            var loadedRouteKeys = router.GetLoadedRouteKeys();
            var groupMap = new Dictionary<string, BatchDispatchGroup>(StringComparer.Ordinal);
            var groups = new List<BatchDispatchGroup>();

            for (int i = 0; i < items.Count; i++)
            {
                var item = items[i];
                string? effectiveAvatarId = item.AvatarId ?? item.Options?.AvatarId ?? config.DefaultAvatarId;
                string routeKey = router.ResolveRoute(effectiveAvatarId).Key;

                if (!groupMap.TryGetValue(routeKey, out var group))
                {
                    group = new BatchDispatchGroup(routeKey, loadedRouteKeys.Contains(routeKey), groups.Count);
                    groupMap[routeKey] = group;
                    groups.Add(group);
                }

                group.Entries.Add(new BatchDispatchEntry(i, item, item.Text?.Length ?? 0));
            }

            foreach (var group in groups)
            {
                group.Entries.Sort(static (a, b) =>
                {
                    int lenCmp = b.TextLength.CompareTo(a.TextLength);
                    return lenCmp != 0 ? lenCmp : a.OriginalIndex.CompareTo(b.OriginalIndex);
                });
            }

            int maxLoadedModels = config.MaxLoadedModels;
            string? unloadedDefaultKey = null;
            if (maxLoadedModels == 1)
            {
                string defaultKey = router.ResolveRoute(null).Key;
                if (!loadedRouteKeys.Contains(defaultKey))
                    unloadedDefaultKey = defaultKey;
            }

            groups.Sort((a, b) =>
            {
                // 已加载的模型池优先，减少冷启动和不必要的驱逐。
                int loadedCmp = b.IsLoaded.CompareTo(a.IsLoaded);
                if (loadedCmp != 0) return loadedCmp;

                // MaxLoadedModels == 1 且默认池尚未加载时，将默认池排在未加载组末尾，
                // 避免默认池提前固定占位导致后续非默认组无法驱逐。
                if (unloadedDefaultKey != null && !a.IsLoaded)
                {
                    bool aIsDefault = string.Equals(a.RouteKey, unloadedDefaultKey, StringComparison.Ordinal);
                    bool bIsDefault = string.Equals(b.RouteKey, unloadedDefaultKey, StringComparison.Ordinal);
                    if (aIsDefault != bIsDefault)
                        return aIsDefault ? 1 : -1;
                }

                return a.FirstOrder.CompareTo(b.FirstOrder);
            });

            int unloadedGroupCount = 0;
            for (int i = 0; i < groups.Count; i++)
            {
                if (!groups[i].IsLoaded)
                    unloadedGroupCount++;
            }

            bool requiresGroupDrain = maxLoadedModels > 0
                && groups.Count > 1
                && unloadedGroupCount > 0
                && (loadedRouteKeys.Count + unloadedGroupCount) > maxLoadedModels;

            return new BatchDispatchPlan(groups, requiresGroupDrain);
        }

        /// <summary>
        /// 并发执行多个请求并隔离单项失败。底层通过池容量并发，共享后端会自动批处理 gpt_step；
        /// 调度前按目标模型路由分组（已加载模型池优先），组内按文本长度降序分桶以最大化批处理合并；
        /// 启用 <see cref="TTSConfig.MaxLoadedModels"/> 且模型数超过槽位时，按组排空后再切换新模型以避免驱逐失败。
        /// 单次调用受 <see cref="TTSConfig.MaxBatchConcurrency"/>（默认 PoolCapacity）限制扇出，
        /// 避免大批量请求瞬间打满等待队列。结果顺序与输入 items 一致。
        /// </summary>
        public async Task<TtsBatchItemResult[]> PredictBatchAsync(
            IReadOnlyList<TtsBatchRequestItem> items,
            CancellationToken cancellationToken = default)
        {
            if (items == null) throw new ArgumentNullException(nameof(items));
            if (items.Count == 0) return Array.Empty<TtsBatchItemResult>();
            for (int i = 0; i < items.Count; i++)
            {
                if (items[i] == null)
                    throw new ArgumentNullException(nameof(items), "batch item is null");
            }

            TtsModelPoolRouter router;
            TTSConfig config;
            int maxConcurrency;
            lock (_lock)
            {
                ThrowIfDisposed();
                router = _router!;
                config = _config;
                maxConcurrency = config.MaxBatchConcurrency > 0
                    ? config.MaxBatchConcurrency
                    : Math.Max(1, router.Capacity);
            }

            var plan = BuildBatchDispatchPlan(items, router, config);
            var results = new TtsBatchItemResult[items.Count];
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var ct = linkedCts.Token;
            Exception? backpressureFailure = null;

            Task RunEntriesAsync(IReadOnlyList<BatchDispatchEntry> entries)
            {
                int workerCount = Math.Min(maxConcurrency, entries.Count);
                int nextIndex = -1;
                var workers = new Task[workerCount];
                for (int w = 0; w < workerCount; w++)
                {
                    workers[w] = Task.Run(async () =>
                    {
                        while (true)
                        {
                            int pos = Interlocked.Increment(ref nextIndex);
                            if (pos >= entries.Count) break;
                            var entry = entries[pos];
                            try
                            {
                                results[entry.OriginalIndex] = await RunBatchItemAsync(entry.OriginalIndex, entry.Item, ct)
                                    .ConfigureAwait(false);
                            }
                            catch (Exception ex) when (ex is TtsQueueFullException or TtsQueueTimeoutException)
                            {
                                Interlocked.CompareExchange(ref backpressureFailure, ex, null);
                                linkedCts.Cancel();
                                throw;
                            }
                        }
                    }, CancellationToken.None);
                }
                return Task.WhenAll(workers);
            }

            try
            {
                if (plan.RequiresGroupDrain)
                {
                    foreach (var group in plan.Groups)
                    {
                        await RunEntriesAsync(group.Entries).ConfigureAwait(false);
                    }
                }
                else
                {
                    var flattened = new List<BatchDispatchEntry>(items.Count);
                    foreach (var group in plan.Groups)
                        flattened.AddRange(group.Entries);

                    await RunEntriesAsync(flattened).ConfigureAwait(false);
                }
            }
            catch
            {
                if (backpressureFailure != null && !cancellationToken.IsCancellationRequested)
                    ExceptionDispatchInfo.Capture(backpressureFailure).Throw();
                throw;
            }

            return results;
        }

        /// <summary>
        /// 流式执行多项请求：每项完成立即产出（完成顺序，不保证输入顺序），单项失败以结果项隔离，
        /// 调度前按目标模型路由分组（已加载模型池优先），组内按文本长度降序分桶以最大化批处理合并；
        /// 启用 <see cref="TTSConfig.MaxLoadedModels"/> 且模型数超过槽位时，按组排空后再切换新模型以避免驱逐失败。
        /// 取消令牌会取消排队中的租约等待并终止枚举。
        /// 单次调用受 <see cref="TTSConfig.MaxBatchConcurrency"/>（默认 PoolCapacity）限制扇出。
        /// </summary>
        public async IAsyncEnumerable<TtsBatchItemResult> PredictBatchStreamAsync(
            IReadOnlyList<TtsBatchRequestItem> items,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            if (items == null) throw new ArgumentNullException(nameof(items));
            if (items.Count == 0) yield break;
            for (int i = 0; i < items.Count; i++)
            {
                if (items[i] == null)
                    throw new ArgumentNullException(nameof(items), "batch item is null");
            }

            TtsModelPoolRouter router;
            TTSConfig config;
            int maxConcurrency;
            lock (_lock)
            {
                ThrowIfDisposed();
                router = _router!;
                config = _config;
                maxConcurrency = config.MaxBatchConcurrency > 0
                    ? config.MaxBatchConcurrency
                    : Math.Max(1, router.Capacity);
            }

            var plan = BuildBatchDispatchPlan(items, router, config);
            var channel = Channel.CreateUnbounded<TtsBatchItemResult>(new UnboundedChannelOptions
            {
                SingleReader = true,
                SingleWriter = false
            });
            var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var ct = linkedCts.Token;
            Exception? backpressureFailure = null;

            Task RunEntriesToChannelAsync(IReadOnlyList<BatchDispatchEntry> entries)
            {
                int workerCount = Math.Min(maxConcurrency, entries.Count);
                int nextIndex = -1;
                var workers = new Task[workerCount];
                for (int w = 0; w < workerCount; w++)
                {
                    workers[w] = Task.Run(async () =>
                    {
                        while (!ct.IsCancellationRequested)
                        {
                            int pos = Interlocked.Increment(ref nextIndex);
                            if (pos >= entries.Count) break;
                            var entry = entries[pos];
                            try
                            {
                                await RunBatchItemToChannelAsync(entry.OriginalIndex, entry.Item, channel.Writer, ct)
                                    .ConfigureAwait(false);
                            }
                            catch (Exception ex) when (ex is TtsQueueFullException or TtsQueueTimeoutException)
                            {
                                Interlocked.CompareExchange(ref backpressureFailure, ex, null);
                                linkedCts.Cancel();
                                throw;
                            }
                        }
                    }, CancellationToken.None);
                }
                return Task.WhenAll(workers);
            }

            var producerTask = Task.Run(async () =>
            {
                if (plan.RequiresGroupDrain)
                {
                    foreach (var group in plan.Groups)
                    {
                        ct.ThrowIfCancellationRequested();
                        await RunEntriesToChannelAsync(group.Entries).ConfigureAwait(false);
                    }
                }
                else
                {
                    var flattened = new List<BatchDispatchEntry>(items.Count);
                    foreach (var group in plan.Groups)
                        flattened.AddRange(group.Entries);

                    ct.ThrowIfCancellationRequested();
                    await RunEntriesToChannelAsync(flattened).ConfigureAwait(false);
                }
            }, CancellationToken.None);

            var completionTask = producerTask.ContinueWith(t =>
            {
                var bp = Volatile.Read(ref backpressureFailure);
                if (bp != null && !cancellationToken.IsCancellationRequested)
                    channel.Writer.TryComplete(bp);
                else if (t.IsCanceled)
                    channel.Writer.TryComplete(new OperationCanceledException(ct));
                else if (t.IsFaulted)
                    channel.Writer.TryComplete(t.Exception!.GetBaseException());
                else
                    channel.Writer.TryComplete();
            }, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);

            try
            {
                await foreach (var result in channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                    yield return result;
            }
            finally
            {
                try
                {
                    linkedCts.Cancel();
                }
                catch (ObjectDisposedException)
                {
                    // best effort
                }

                try
                {
                    await producerTask.ConfigureAwait(false);
                }
                catch
                {
                    // Background cancellations/faults are isolated per item or propagated via channel.
                }

                try
                {
                    await completionTask.ConfigureAwait(false);
                }
                catch
                {
                    // Ensure continuation completes before disposing linkedCts.
                }

                linkedCts.Dispose();
            }
        }

        private async Task RunBatchItemToChannelAsync(
            int index,
            TtsBatchRequestItem item,
            ChannelWriter<TtsBatchItemResult> writer,
            CancellationToken ct)
        {
            try
            {
                var result = await RunBatchItemAsync(index, item, ct).ConfigureAwait(false);
                writer.TryWrite(result);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                // 取消由 Channel 完成状态传播给枚举方。
            }
            catch (Exception ex) when (ex is TtsQueueFullException or TtsQueueTimeoutException)
            {
                throw;
            }
            catch (Exception ex)
            {
                writer.TryWrite(new TtsBatchItemResult(index, item.Text, false, null, ex.Message));
            }
        }

        private async Task<TtsBatchItemResult> RunBatchItemAsync(int index, TtsBatchRequestItem item, CancellationToken ct)
        {
            try
            {
                ct.ThrowIfCancellationRequested();
                var result = await PredictAsync(item.Text, item.Options, item.AvatarId, item.ReferenceId, ct)
                    .ConfigureAwait(false);
                return new TtsBatchItemResult(index, item.Text, true, result, null);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch (TtsQueueFullException)
            {
                throw;
            }
            catch (TtsQueueTimeoutException)
            {
                throw;
            }
            catch (Exception ex)
            {
                return new TtsBatchItemResult(index, item.Text, false, null, ex.Message);
            }
        }

        /// <summary>
        /// 流式合成音频。
        /// </summary>
        /// <param name="text">待合成文本</param>
        /// <param name="options">推理选项。如果为 null 则使用配置中的默认值。</param>
        /// <param name="avatarId">音色 ID (可选)。</param>
        /// <param name="referenceId">参考音频 ID (可选)。</param>
        /// <param name="cancellationToken">取消令牌。</param>
        /// <returns>异步音频块流</returns>
        public async IAsyncEnumerable<float[]> PredictStreamAsync(string text, TtsOptions? options = null, string? avatarId = null, string? referenceId = null, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            if (string.IsNullOrWhiteSpace(text))
                throw new ArgumentException("Text cannot be empty.", nameof(text));

            TtsModelPoolRouter router;
            TTSConfig config;
            lock (_lock)
            {
                ThrowIfDisposed();
                router = _router!;
                config = _config;
            }

            var opt = PrepareOptions(options, config, avatarId, referenceId);
            using var lease = await router.LeaseAsync(opt.AvatarId, EngineLeasePriority.High, cancellationToken).ConfigureAwait(false);
            await foreach (var chunk in lease.Engine.PredictStreamAsync(text, opt, cancellationToken).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }

        private static TtsOptions PrepareOptions(TtsOptions? options, TTSConfig config, string? avatarId, string? referenceId)
        {
            // 复制调用方的 options，避免修改其对象（并发复用同一 options 时会产生竞态）。
            var opt = CloneOptions(options) ?? CreateDefaultOptions(config);
            opt.AvatarId = avatarId ?? opt.AvatarId ?? config.DefaultAvatarId;
            opt.ReferenceId = referenceId ?? opt.ReferenceId;
            opt.Languages ??= config.G2P.Languages != null ? new List<string>(config.G2P.Languages) : null;
            return opt;
        }

        internal static TtsOptions? CloneOptions(TtsOptions? source)
        {
            if (source == null) return null;
            return new TtsOptions
            {
                Speed = source.Speed,
                NoiseScale = source.NoiseScale,
                Temperature = source.Temperature,
                TopK = source.TopK,
                RepetitionPenalty = source.RepetitionPenalty,
                TopP = source.TopP,
                StreamingChunkSize = source.StreamingChunkSize,
                AvatarId = source.AvatarId,
                ReferenceId = source.ReferenceId,
                G2PPriorityMode = source.G2PPriorityMode,
                MaxRetries = source.MaxRetries,
                MinTokenMultiplierChinese = source.MinTokenMultiplierChinese,
                MinTokenMultiplierJapanese = source.MinTokenMultiplierJapanese,
                MinTokenMultiplierEnglish = source.MinTokenMultiplierEnglish,
                MinTokenMultiplierOther = source.MinTokenMultiplierOther,
                DebugMode = source.DebugMode,
                Languages = source.Languages != null ? new List<string>(source.Languages) : null,
                SampleSteps = source.SampleSteps,
                CfgRate = source.CfgRate,
                V5StreamCoreFrames = source.V5StreamCoreFrames,
                V5StreamCoreFramesMax = source.V5StreamCoreFramesMax,
                V5StreamReferenceFrames = source.V5StreamReferenceFrames,
                SentencePauseMs = source.SentencePauseMs,
                BoundaryFadeMs = source.BoundaryFadeMs,
            };
        }

        private static TtsOptions CreateDefaultOptions(TTSConfig config)
        {
            return new TtsOptions
            {
                Speed = config.Speed,
                NoiseScale = config.NoiseScale,
                Temperature = config.Temperature,
                TopK = config.TopK,
                RepetitionPenalty = config.RepetitionPenalty,
                TopP = config.TopP,
                StreamingChunkSize = config.StreamingChunkSize,
                Languages = config.G2P.Languages != null ? new List<string>(config.G2P.Languages) : null
            };
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(AstraTtsSdk));
        }

        public void Dispose()
        {
            TtsModelPoolRouter? router;
            lock (_lock)
            {
                if (_disposed) return;
                _disposed = true;
                router = _router;
                _router = null;
            }
            router?.Dispose();
        }
    }
}

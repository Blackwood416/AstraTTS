using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Inference;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// TTS 引擎池，管理并发推理实例。
    /// </summary>
    public class TtsEnginePool : IDisposable
    {
        private sealed class LeaseWaiter
        {
            public LeaseWaiter(EngineLeasePriority priority)
            {
                Priority = priority;
                Tcs = new TaskCompletionSource<(ITtsEngine Engine, bool IsCpuLease)>(TaskCreationOptions.RunContinuationsAsynchronously);
            }

            public EngineLeasePriority Priority { get; }
            public TaskCompletionSource<(ITtsEngine Engine, bool IsCpuLease)> Tcs { get; }
            public LinkedListNode<LeaseWaiter>? Node { get; set; }
            public bool Completed { get; set; }
            public CancellationTokenRegistration CancelRegistration { get; set; }
            public Timer? TimeoutTimer { get; set; }
        }

        private readonly TTSConfig _config;
        private readonly Func<TTSConfig, ITtsEngine> _engineFactory;
        private readonly Action? _onLeaseReturned;
        private readonly int _capacity;
        private readonly Stack<ITtsEngine> _pool = new();
        private readonly LinkedList<LeaseWaiter> _highQueue = new();
        private readonly LinkedList<LeaseWaiter> _normalQueue = new();
        private readonly SemaphoreSlim _initLock = new(1, 1);
        private readonly object _stateLock = new();
        private readonly object _trimLock = new();
        private readonly List<ITtsEngine> _retired = new();
        private readonly List<ITtsEngine> _allEngines = new();
        private ITtsEngine? _templateEngine;
        private volatile bool _isInitialized;
        private volatile bool _disposed;
        private int _activeLeases;
        private int _activeCpuLeases;
        private int _consecutiveHighGrants;
        private long _leaseGeneration;
        private readonly NativeBlas.ThreadBudgetCell _cpuBudgetCell;

        public TtsEnginePool(TTSConfig config)
            : this(config, null, null, null)
        {
        }

        /// <summary>
        /// 可注入引擎工厂（供单元测试使用）。
        /// </summary>
        public TtsEnginePool(TTSConfig config, Func<TTSConfig, ITtsEngine>? engineFactory)
            : this(config, engineFactory, null, null)
        {
        }

        internal TtsEnginePool(
            TTSConfig config,
            Func<TTSConfig, ITtsEngine>? engineFactory,
            Action? onLeaseReturned,
            NativeBlas.ThreadBudgetCell? sharedCpuBudgetCell = null)
        {
            _config = config ?? throw new ArgumentNullException(nameof(config));
            _engineFactory = engineFactory ?? CreateEngine;
            _onLeaseReturned = onLeaseReturned;
            _capacity = Math.Max(1, config.PoolCapacity);
            _cpuBudgetCell = sharedCpuBudgetCell ?? new NativeBlas.ThreadBudgetCell();
        }

        /// <summary>池容量。</summary>
        public int Capacity => _capacity;

        /// <summary>是否已完成初始化。</summary>
        public bool IsInitialized => _isInitialized;

        /// <summary>当前已租出的引擎数量。</summary>
        public int ActiveLeases
        {
            get { lock (_stateLock) return _activeLeases; }
        }

        /// <summary>当前已租出的包含 CPU 推理阶段的引擎数量。</summary>
        public int ActiveCpuLeases
        {
            get { lock (_stateLock) return _activeCpuLeases; }
        }

        private void IncrementCpuLeaseLocked()
        {
            _activeCpuLeases++;
            _cpuBudgetCell.IncrementDivisor();
        }

        private void DecrementCpuLeaseLocked()
        {
            if (_activeCpuLeases > 0)
            {
                _activeCpuLeases--;
                _cpuBudgetCell.DecrementDivisor();
            }
        }

        /// <summary>当前空闲引擎数量。</summary>
        public int Available
        {
            get { lock (_stateLock) return _pool.Count; }
        }

        /// <summary>当前 High 优先级等待队列长度。</summary>
        public int HighQueueDepth
        {
            get { lock (_stateLock) return _highQueue.Count; }
        }

        /// <summary>当前 Normal 优先级等待队列长度。</summary>
        public int NormalQueueDepth
        {
            get { lock (_stateLock) return _normalQueue.Count; }
        }

        /// <summary>当前等待队列总长度（High + Normal）。</summary>
        public int QueuedWaiters
        {
            get { lock (_stateLock) return _highQueue.Count + _normalQueue.Count; }
        }

        internal (int ActiveLeases, int Available, int HighQueueDepth, int NormalQueueDepth) GetMetricsSnapshot()
        {
            lock (_stateLock)
            {
                return (_activeLeases, _pool.Count, _highQueue.Count, _normalQueue.Count);
            }
        }

        /// <summary>
        /// 初始化池。加载第一个引擎作为模板。
        /// </summary>
        public async Task InitializeAsync(CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            if (_isInitialized) return;
            cancellationToken.ThrowIfCancellationRequested();

            await _initLock.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                ThrowIfDisposed();
                cancellationToken.ThrowIfCancellationRequested();
                if (_isInitialized) return;
                cancellationToken.ThrowIfCancellationRequested();

                var engines = new List<ITtsEngine>(_capacity);
                try
                {
                    // 创建并加载第一个引擎（模板）；先加入清理列表，LoadAsync 失败或取消时也能释放。
                    var template = _engineFactory(_config);
                    engines.Add(template);
                    await template.LoadAsync(_config, cancellationToken).ConfigureAwait(false);
                    cancellationToken.ThrowIfCancellationRequested();

                    // 如果容量 > 1，创建更多实例
                    for (int i = 1; i < _capacity; i++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        var engine = _engineFactory(_config);
                        engines.Add(engine);
                        if (_config.ReuseMemory)
                        {
                            // 复用模式：从模板引擎共享资源
                            ShareResources(engine, template);
                        }
                        else
                        {
                            // 独立模式：独立加载（消耗更多内存）
                            await engine.LoadAsync(_config, cancellationToken).ConfigureAwait(false);
                            cancellationToken.ThrowIfCancellationRequested();
                        }
                    }

                    cancellationToken.ThrowIfCancellationRequested();
                    lock (_stateLock)
                    {
                        if (_disposed)
                            throw new ObjectDisposedException(nameof(TtsEnginePool));
                        cancellationToken.ThrowIfCancellationRequested();

                        _templateEngine = template;
                        _allEngines.Clear();
                        foreach (var engine in engines)
                        {
                            _allEngines.Add(engine);
                            _pool.Push(engine);
                        }
                        engines.Clear();
                        _isInitialized = true;
                    }

                    Console.WriteLine($"[TtsEnginePool] Initialized with {_capacity} instances (ReuseMemory={_config.ReuseMemory})");
                }
                catch
                {
                    foreach (var engine in engines)
                    {
                        try { engine.Dispose(); } catch { /* best effort */ }
                    }
                    throw;
                }
            }
            finally
            {
                _initLock.Release();
            }
        }

        private static ITtsEngine CreateEngine(TTSConfig config)
        {
            return config.UseEngineV2 ? new TtsEngineV2() : new TtsEngineV1();
        }

        private static void ShareResources(ITtsEngine target, ITtsEngine source)
        {
            if (target is TtsEngineV1 v1Target && source is TtsEngineV1 v1Source)
            {
                v1Target.ShareResourcesFrom(v1Source);
            }
            else if (target is TtsEngineV2 v2Target && source is TtsEngineV2 v2Source)
            {
                v2Target.ShareResourcesFrom(v2Source);
            }
        }

        /// <summary>
        /// 租借一个引擎实例（默认 Normal 优先级）。使用完毕后需 Dispose 返回的 Lease。
        /// </summary>
        public Task<EngineLease> LeaseAsync(CancellationToken cancellationToken = default)
            => LeaseAsync(EngineLeasePriority.Normal, cancellationToken);

        /// <summary>
        /// 按指定优先级租借一个引擎实例。使用完毕后需 Dispose 返回的 Lease。
        /// 池空闲时零等待直通；池满时进入双优先级等待队列并受 MaxQueueDepth / QueueTimeoutMs 约束。
        /// </summary>
        public Task<EngineLease> LeaseAsync(EngineLeasePriority priority, CancellationToken cancellationToken = default)
        {
            if (_disposed)
                return Task.FromException<EngineLease>(new ObjectDisposedException(nameof(TtsEnginePool)));
            if (cancellationToken.IsCancellationRequested)
                return Task.FromCanceled<EngineLease>(cancellationToken);

            if (_isInitialized)
            {
                LeaseWaiter? waiter = null;
                ITtsEngine? immediateEngine = null;
                bool immediateIsCpu = false;
                lock (_stateLock)
                {
                    if (_disposed)
                        return Task.FromException<EngineLease>(new ObjectDisposedException(nameof(TtsEnginePool)));
                    if (cancellationToken.IsCancellationRequested)
                        return Task.FromCanceled<EngineLease>(cancellationToken);

                    if (_pool.Count > 0)
                    {
                        immediateEngine = _pool.Pop();
                        _activeLeases++;
                        _leaseGeneration++;
                        immediateIsCpu = immediateEngine.HasCpuInferenceStages;
                        if (immediateIsCpu)
                        {
                            IncrementCpuLeaseLocked();
                        }
                    }
                    else
                    {
                        var queue = priority == EngineLeasePriority.High ? _highQueue : _normalQueue;
                        int maxQueueDepth = ResolveLaneMaxQueueDepth(priority);
                        if (maxQueueDepth >= 0 && queue.Count >= maxQueueDepth)
                        {
                            return Task.FromException<EngineLease>(
                                new TtsQueueFullException(maxQueueDepth, _config.QueueRetryAfterSeconds, priority));
                        }

                        waiter = new LeaseWaiter(priority);
                        waiter.Node = queue.AddLast(waiter);
                    }
                }

                if (immediateEngine != null)
                {
                    NativeBlas.ThreadCapScope scope = immediateIsCpu
                        ? NativeBlas.BeginDynamicThreadCap(_cpuBudgetCell)
                        : default;
                    return Task.FromResult(new EngineLease(this, immediateEngine, immediateIsCpu, scope));
                }

                var deferredCap = NativeBlas.BeginDeferredThreadCap();
                return WaitForLeaseAsync(waiter!, deferredCap, cancellationToken);
            }

            var coldDeferredCap = NativeBlas.BeginDeferredThreadCap();
            return LeaseWithDeferredCapAsync(priority, coldDeferredCap, cancellationToken);
        }

        internal async Task<EngineLease> LeaseWithDeferredCapAsync(
            EngineLeasePriority priority,
            NativeBlas.DeferredThreadCap deferredCap,
            CancellationToken cancellationToken)
        {
            try
            {
                ThrowIfDisposed();
                cancellationToken.ThrowIfCancellationRequested();
                if (!_isInitialized) await InitializeAsync(cancellationToken).ConfigureAwait(false);
                ThrowIfDisposed();
                cancellationToken.ThrowIfCancellationRequested();

                LeaseWaiter? waiter = null;
                ITtsEngine? immediateEngine = null;
                bool immediateIsCpu = false;
                lock (_stateLock)
                {
                    ThrowIfDisposed();
                    cancellationToken.ThrowIfCancellationRequested();

                    if (_pool.Count > 0)
                    {
                        immediateEngine = _pool.Pop();
                        _activeLeases++;
                        _leaseGeneration++;
                        immediateIsCpu = immediateEngine.HasCpuInferenceStages;
                        if (immediateIsCpu)
                        {
                            IncrementCpuLeaseLocked();
                        }
                    }
                    else
                    {
                        var queue = priority == EngineLeasePriority.High ? _highQueue : _normalQueue;
                        int maxQueueDepth = ResolveLaneMaxQueueDepth(priority);
                        if (maxQueueDepth >= 0 && queue.Count >= maxQueueDepth)
                        {
                            throw new TtsQueueFullException(maxQueueDepth, _config.QueueRetryAfterSeconds, priority);
                        }

                        waiter = new LeaseWaiter(priority);
                        waiter.Node = queue.AddLast(waiter);
                    }
                }

                if (immediateEngine != null)
                {
                    NativeBlas.ThreadCapScope scope;
                    if (immediateIsCpu)
                    {
                        scope = deferredCap.Activate(_cpuBudgetCell);
                    }
                    else
                    {
                        deferredCap.Dispose();
                        scope = default;
                    }
                    return new EngineLease(this, immediateEngine, immediateIsCpu, scope);
                }

                return await WaitForLeaseAsync(waiter!, deferredCap, cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                deferredCap.Dispose();
                throw;
            }
        }

        private async Task<EngineLease> WaitForLeaseAsync(
            LeaseWaiter waiter,
            NativeBlas.DeferredThreadCap deferredCap,
            CancellationToken cancellationToken)
        {
            try
            {
                if (cancellationToken.CanBeCanceled)
                {
                    waiter.CancelRegistration = cancellationToken.Register(static state =>
                    {
                        var (pool, w, ct) = ((TtsEnginePool, LeaseWaiter, CancellationToken))state!;
                        pool.CancelWaiter(w, ct);
                    }, (this, waiter, cancellationToken));
                }

                int timeoutMs = _config.QueueTimeoutMs;
                if (timeoutMs > 0)
                {
                    waiter.TimeoutTimer = new Timer(static state =>
                    {
                        var (pool, w) = ((TtsEnginePool, LeaseWaiter))state!;
                        pool.TimeoutWaiter(w);
                    }, (this, waiter), timeoutMs, Timeout.Infinite);
                }

                var (engine, isCpu) = await waiter.Tcs.Task.ConfigureAwait(false);
                NativeBlas.ThreadCapScope scope;
                if (isCpu)
                {
                    scope = deferredCap.Activate(_cpuBudgetCell);
                }
                else
                {
                    deferredCap.Dispose();
                    scope = default;
                }
                return new EngineLease(this, engine, isCpu, scope);
            }
            catch
            {
                deferredCap.Dispose();
                throw;
            }
            finally
            {
                waiter.CancelRegistration.Dispose();
                waiter.TimeoutTimer?.Dispose();
            }
        }

        internal void Return(ITtsEngine engine, bool wasCpuLease)
        {
            // 在持锁递减 _activeLeases 之前刷新池的最近使用时间：
            // 1. 避免在持有 _stateLock 时反向获取路由器 _gate（消除锁序死锁）；
            // 2. 避免 _activeLeases 归零后、LastUsedUtc 刷新前的竞态窗口导致长合成刚结束就被误回收。
            try { _onLeaseReturned?.Invoke(); } catch { /* best effort */ }

            LeaseWaiter? nextWaiter = null;
            bool nextIsCpu = false;
            List<ITtsEngine>? toDispose = null;
            lock (_stateLock)
            {
                if (_disposed)
                {
                    if (_activeLeases > 0) _activeLeases--;
                    if (wasCpuLease)
                    {
                        DecrementCpuLeaseLocked();
                    }
                    // 池已销毁：不能立即释放模板（可能被其他共享租约使用），
                    // 等所有租约归还后一起释放。
                    _retired.Add(engine);
                    if (_activeLeases == 0 && _retired.Count > 0)
                    {
                        toDispose = new List<ITtsEngine>(_retired);
                        _retired.Clear();
                    }
                }
                else
                {
                    nextWaiter = TryDequeueNextWaiterLocked();
                    if (nextWaiter == null)
                    {
                        if (_activeLeases > 0) _activeLeases--;
                        if (wasCpuLease)
                        {
                            DecrementCpuLeaseLocked();
                        }
                        _pool.Push(engine);
                    }
                    else
                    {
                        // 直接移交给 nextWaiter 时 _activeLeases 保持不变（归还 -1，新租约 +1）。
                        _leaseGeneration++;
                        nextIsCpu = engine.HasCpuInferenceStages;
                        if (wasCpuLease != nextIsCpu)
                        {
                            if (wasCpuLease) DecrementCpuLeaseLocked();
                            else if (nextIsCpu) IncrementCpuLeaseLocked();
                        }
                    }
                }
            }

            if (toDispose != null)
            {
                lock (_trimLock)
                {
                    foreach (var item in toDispose)
                    {
                        try { item.Dispose(); } catch { /* best effort */ }
                    }
                }
            }
            else if (nextWaiter != null)
            {
                if (!nextWaiter.Tcs.TrySetResult((engine, nextIsCpu)))
                {
                    // 防御性分支：正常情况下 waiter.Completed 已在锁内标记，不会发生。
                    Return(engine, nextIsCpu);
                }
            }
        }

        private LeaseWaiter? TryDequeueNextWaiterLocked()
        {
            bool hasHigh = _highQueue.Count > 0;
            bool hasNormal = _normalQueue.Count > 0;
            if (!hasHigh && !hasNormal)
            {
                _consecutiveHighGrants = 0;
                return null;
            }

            int maxConsecutiveHigh = Math.Max(1, _config.MaxConsecutiveHighPriorityLeases);
            bool pickHigh;
            if (hasHigh && hasNormal)
            {
                pickHigh = _consecutiveHighGrants < maxConsecutiveHigh;
            }
            else
            {
                pickHigh = hasHigh;
            }

            var queue = pickHigh ? _highQueue : _normalQueue;
            var node = queue.First!;
            queue.RemoveFirst();
            var waiter = node.Value;
            waiter.Node = null;
            waiter.Completed = true;

            if (pickHigh)
                _consecutiveHighGrants = hasNormal ? _consecutiveHighGrants + 1 : 0;
            else
                _consecutiveHighGrants = 0;

            return waiter;
        }

        private void CancelWaiter(LeaseWaiter waiter, CancellationToken ct)
        {
            bool removed = false;
            lock (_stateLock)
            {
                if (!waiter.Completed)
                {
                    waiter.Completed = true;
                    RemoveWaiterLocked(waiter);
                    removed = true;
                }
            }

            if (removed)
                waiter.Tcs.TrySetCanceled(ct);
        }

        private void TimeoutWaiter(LeaseWaiter waiter)
        {
            bool removed = false;
            lock (_stateLock)
            {
                if (!waiter.Completed)
                {
                    waiter.Completed = true;
                    RemoveWaiterLocked(waiter);
                    removed = true;
                }
            }

            if (removed)
                waiter.Tcs.TrySetException(new TtsQueueTimeoutException(_config.QueueTimeoutMs));
        }

        private int ResolveLaneMaxQueueDepth(EngineLeasePriority priority)
        {
            if (priority == EngineLeasePriority.High)
            {
                if (_config.MaxHighQueueDepth.HasValue)
                    return _config.MaxHighQueueDepth.Value;

                int maxQueueDepth = _config.MaxQueueDepth;
                if (maxQueueDepth <= 0) return maxQueueDepth;
                if (maxQueueDepth == 1) return 1;
                return Math.Clamp(maxQueueDepth / 4, 1, maxQueueDepth - 1);
            }
            else
            {
                if (_config.MaxNormalQueueDepth.HasValue)
                    return _config.MaxNormalQueueDepth.Value;

                int maxQueueDepth = _config.MaxQueueDepth;
                if (maxQueueDepth <= 0) return maxQueueDepth;
                if (maxQueueDepth == 1) return 1;
                int highReserve = Math.Clamp(maxQueueDepth / 4, 1, maxQueueDepth - 1);
                return maxQueueDepth - highReserve;
            }
        }

        private void RemoveWaiterLocked(LeaseWaiter waiter)
        {
            var node = waiter.Node;
            if (node == null) return;
            var queue = waiter.Priority == EngineLeasePriority.High ? _highQueue : _normalQueue;
            if (node.List == queue)
                queue.Remove(node);
            waiter.Node = null;
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(TtsEnginePool));
        }

        public void Dispose()
        {
            List<ITtsEngine>? toDispose = null;
            List<LeaseWaiter>? abortedWaiters = null;
            lock (_stateLock)
            {
                if (_disposed) return;
                _disposed = true;
                _isInitialized = false;
                _templateEngine = null;
                _allEngines.Clear();

                if (_highQueue.Count > 0 || _normalQueue.Count > 0)
                {
                    abortedWaiters = new List<LeaseWaiter>(_highQueue.Count + _normalQueue.Count);
                    DrainQueueLocked(_highQueue, abortedWaiters);
                    DrainQueueLocked(_normalQueue, abortedWaiters);
                }

                while (_pool.Count > 0)
                    _retired.Add(_pool.Pop());

                if (_activeLeases == 0 && _retired.Count > 0)
                {
                    toDispose = new List<ITtsEngine>(_retired);
                    _retired.Clear();
                }
            }

            if (abortedWaiters != null)
            {
                foreach (var waiter in abortedWaiters)
                {
                    waiter.Tcs.TrySetException(new ObjectDisposedException(nameof(TtsEnginePool)));
                }
            }

            if (toDispose != null)
            {
                lock (_trimLock)
                {
                    foreach (var engine in toDispose)
                    {
                        try { engine.Dispose(); } catch { /* best effort */ }
                    }
                }
            }
        }

        private static void DrainQueueLocked(LinkedList<LeaseWaiter> queue, List<LeaseWaiter> target)
        {
            while (queue.First != null)
            {
                var node = queue.First;
                queue.RemoveFirst();
                var waiter = node.Value;
                waiter.Node = null;
                waiter.Completed = true;
                target.Add(waiter);
            }
        }

        public int SamplingRate => _templateEngine?.SamplingRate ?? 32000;
        public bool IsVulkanActive => _templateEngine?.IsVulkanActive ?? false;

        /// <summary>
        /// 返回当前模型池占用的设备显存（权重 + 工作区）与宿主 KV-Cache 内存快照。
        /// 复用内存模式下各引擎共享同一后端，只统计模板引擎；独立模式下累加所有引擎实例。
        /// </summary>
        public EngineMemoryUsage GetMemoryUsage()
        {
            List<ITtsEngine>? snapshot = null;
            ITtsEngine? template = null;
            lock (_stateLock)
            {
                if (_disposed || !_isInitialized)
                    return default;
                if (_config.ReuseMemory)
                    template = _templateEngine;
                else
                    snapshot = new List<ITtsEngine>(_allEngines);
            }

            if (template != null)
                return template.GetMemoryUsage();

            if (snapshot == null)
                return default;

            EngineMemoryUsage total = default;
            foreach (var engine in snapshot)
                total += engine.GetMemoryUsage();
            return total;
        }

        /// <summary>
        /// 仅在模型池无活跃租约时回收空闲工作区显存与宿主 KV-Cache 缓存。
        /// 使用租约代际校验与非阻塞防重入，避免在并发新请求到来时阻塞或误裁剪活跃模型。
        /// </summary>
        public bool TrimIdleResources()
        {
            if (!Monitor.TryEnter(_trimLock))
                return false;
            try
            {
                List<ITtsEngine>? snapshot = null;
                ITtsEngine? template = null;
                long generation;
                lock (_stateLock)
                {
                    if (_disposed || !_isInitialized || _activeLeases > 0)
                        return false;
                    generation = _leaseGeneration;
                    if (_config.ReuseMemory)
                        template = _templateEngine;
                    else
                        snapshot = new List<ITtsEngine>(_allEngines);
                }

                if (template != null)
                {
                    if (!IsIdleForTrim(generation))
                        return false;
                    return template.TrimIdleResources();
                }

                if (snapshot == null)
                    return false;

                bool trimmed = false;
                foreach (var engine in snapshot)
                {
                    if (!IsIdleForTrim(generation))
                        break;
                    if (engine.TrimIdleResources())
                        trimmed = true;
                }
                return trimmed;
            }
            finally
            {
                Monitor.Exit(_trimLock);
            }
        }

        private bool IsIdleForTrim(long expectedGeneration)
        {
            lock (_stateLock)
            {
                return !_disposed && _isInitialized && _activeLeases == 0 && _leaseGeneration == expectedGeneration;
            }
        }

    }

    /// <summary>
    /// 引擎租约，确保引擎在使用后归还到池中。
    /// </summary>
    public class EngineLease : IDisposable
    {
        private readonly TtsEnginePool _pool;
        private readonly bool _isCpuLease;
        private readonly NativeBlas.ThreadCapScope _threadCapScope;
        private ITtsEngine? _engine;

        public ITtsEngine Engine => _engine ?? throw new ObjectDisposedException(nameof(EngineLease));

        internal EngineLease(
            TtsEnginePool pool,
            ITtsEngine engine,
            bool isCpuLease,
            NativeBlas.ThreadCapScope threadCapScope)
        {
            _pool = pool;
            _engine = engine;
            _isCpuLease = isCpuLease;
            _threadCapScope = threadCapScope;
        }

        public void Dispose()
        {
            var engine = Interlocked.Exchange(ref _engine, null);
            if (engine != null)
            {
                try
                {
                    _threadCapScope.Dispose();
                }
                finally
                {
                    _pool.Return(engine, _isCpuLease);
                }
            }
        }
    }
}

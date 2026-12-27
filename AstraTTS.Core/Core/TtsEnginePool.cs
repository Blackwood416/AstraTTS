using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// TTS 引擎池，管理并发推理实例。
    /// </summary>
    public class TtsEnginePool : IDisposable
    {
        private readonly TTSConfig _config;
        private readonly Func<TTSConfig, ITtsEngine> _engineFactory;
        private readonly Action? _onLeaseReturned;
        private readonly int _capacity;
        private readonly ConcurrentStack<ITtsEngine> _pool = new();
        private readonly SemaphoreSlim _semaphore;
        private readonly SemaphoreSlim _initLock = new(1, 1);
        private readonly CancellationTokenSource _disposeCts = new();
        private readonly object _stateLock = new();
        private readonly List<ITtsEngine> _retired = new();
        private ITtsEngine? _templateEngine;
        private volatile bool _isInitialized;
        private volatile bool _disposed;
        private int _activeLeases;

        public TtsEnginePool(TTSConfig config)
            : this(config, null, null)
        {
        }

        /// <summary>
        /// 可注入引擎工厂（供单元测试使用）。
        /// </summary>
        public TtsEnginePool(TTSConfig config, Func<TTSConfig, ITtsEngine>? engineFactory)
            : this(config, engineFactory, null)
        {
        }

        internal TtsEnginePool(TTSConfig config, Func<TTSConfig, ITtsEngine>? engineFactory, Action? onLeaseReturned)
        {
            _config = config ?? throw new ArgumentNullException(nameof(config));
            _engineFactory = engineFactory ?? CreateEngine;
            _onLeaseReturned = onLeaseReturned;
            _capacity = Math.Max(1, config.PoolCapacity);
            _semaphore = new SemaphoreSlim(_capacity, _capacity);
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

        /// <summary>当前空闲引擎数量。</summary>
        public int Available
        {
            get { lock (_stateLock) return _pool.Count; }
        }

        /// <summary>
        /// 初始化池。加载第一个引擎作为模板。
        /// </summary>
        public async Task InitializeAsync()
        {
            ThrowIfDisposed();
            if (_isInitialized) return;

            await _initLock.WaitAsync().ConfigureAwait(false);
            try
            {
                ThrowIfDisposed();
                if (_isInitialized) return;

                var engines = new List<ITtsEngine>(_capacity);
                try
                {
                    // 创建并加载第一个引擎（模板）；先加入清理列表，LoadAsync 失败时也能释放。
                    var template = _engineFactory(_config);
                    engines.Add(template);
                    await template.LoadAsync(_config).ConfigureAwait(false);

                    // 如果容量 > 1，创建更多实例
                    for (int i = 1; i < _capacity; i++)
                    {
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
                            await engine.LoadAsync(_config).ConfigureAwait(false);
                        }
                    }

                    lock (_stateLock)
                    {
                        if (_disposed)
                            throw new ObjectDisposedException(nameof(TtsEnginePool));

                        _templateEngine = template;
                        foreach (var engine in engines)
                            _pool.Push(engine);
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
        /// 租借一个引擎实例。使用完毕后需 Dispose 返回的 Lease。
        /// </summary>
        public async Task<EngineLease> LeaseAsync(CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();
            if (!_isInitialized) await InitializeAsync().ConfigureAwait(false);
            ThrowIfDisposed();

            CancellationTokenSource? linkedCts = null;
            try
            {
                CancellationToken waitToken;
                if (cancellationToken.CanBeCanceled)
                {
                    linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _disposeCts.Token);
                    waitToken = linkedCts.Token;
                }
                else
                {
                    waitToken = _disposeCts.Token;
                }

                await _semaphore.WaitAsync(waitToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested && (_disposed || _disposeCts.IsCancellationRequested))
            {
                throw new ObjectDisposedException(nameof(TtsEnginePool));
            }
            catch (ObjectDisposedException) when (_disposed)
            {
                cancellationToken.ThrowIfCancellationRequested();
                throw new ObjectDisposedException(nameof(TtsEnginePool));
            }
            finally
            {
                linkedCts?.Dispose();
            }

            try
            {
                lock (_stateLock)
                {
                    ThrowIfDisposed();
                    if (_pool.TryPop(out var engine))
                    {
                        _activeLeases++;
                        return new EngineLease(this, engine);
                    }
                }

                // 理论上由于信号量控制，这里不应该发生
                throw new InvalidOperationException("池中无可用引擎且无法创建。");
            }
            catch
            {
                SafeRelease();
                throw;
            }
        }

        internal void Return(ITtsEngine engine)
        {
            // 在持锁递减 _activeLeases 之前刷新池的最近使用时间：
            // 1. 避免在持有 _stateLock 时反向获取路由器 _gate（消除锁序死锁）；
            // 2. 避免 _activeLeases 归零后、LastUsedUtc 刷新前的竞态窗口导致长合成刚结束就被误回收。
            try { _onLeaseReturned?.Invoke(); } catch { /* best effort */ }

            bool disposed;
            List<ITtsEngine>? toDispose = null;
            lock (_stateLock)
            {
                disposed = _disposed;
                if (_activeLeases > 0) _activeLeases--;
                if (disposed)
                {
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
                    _pool.Push(engine);
                }
            }

            if (toDispose != null)
            {
                foreach (var item in toDispose)
                {
                    try { item.Dispose(); } catch { /* best effort */ }
                }
            }
            else if (!disposed)
            {
                SafeRelease();
            }

            if (disposed && toDispose != null)
            {
                // 所有租约已归还：唤醒仍阻塞在 WaitAsync 上的调用方（它们会收到 ObjectDisposedException）。
                try { _semaphore.Dispose(); } catch (ObjectDisposedException) { }
            }
        }

        private void SafeRelease()
        {
            try { _semaphore.Release(); }
            catch (ObjectDisposedException) { /* pool disposed */ }
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(TtsEnginePool));
        }

        public void Dispose()
        {
            List<ITtsEngine>? toDispose = null;
            bool shouldDisposeSemaphore;
            lock (_stateLock)
            {
                if (_disposed) return;
                _disposed = true;
                _isInitialized = false;
                _templateEngine = null;

                while (_pool.TryPop(out var engine))
                    _retired.Add(engine);

                if (_activeLeases == 0 && _retired.Count > 0)
                {
                    toDispose = new List<ITtsEngine>(_retired);
                    _retired.Clear();
                }

                shouldDisposeSemaphore = _activeLeases == 0;
            }

            // 立即唤醒所有正在 WaitAsync 排队的调用方，即使仍有在途租约未归还。
            try { _disposeCts.Cancel(); } catch (ObjectDisposedException) { }

            if (toDispose != null)
            {
                foreach (var engine in toDispose)
                {
                    try { engine.Dispose(); } catch { /* best effort */ }
                }
            }

            // 有在途租约时不销毁信号量：归还路径在最后一个租约释放后再销毁。
            if (shouldDisposeSemaphore)
            {
                try { _semaphore.Dispose(); } catch (ObjectDisposedException) { }
            }
        }

        public int SamplingRate => _templateEngine?.SamplingRate ?? 32000;
    }

    /// <summary>
    /// 引擎租约，确保引擎在使用后归还到池中。
    /// </summary>
    public class EngineLease : IDisposable
    {
        private readonly TtsEnginePool _pool;
        private ITtsEngine? _engine;

        public ITtsEngine Engine => _engine ?? throw new ObjectDisposedException(nameof(EngineLease));

        internal EngineLease(TtsEnginePool pool, ITtsEngine engine)
        {
            _pool = pool;
            _engine = engine;
        }

        public void Dispose()
        {
            var engine = Interlocked.Exchange(ref _engine, null);
            if (engine != null)
                _pool.Return(engine);
        }
    }
}

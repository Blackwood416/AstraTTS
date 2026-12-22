using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// AstraTTS.Core SDK 核心类，提供高层级 API。
    /// </summary>
    public class AstraTtsSdk : IDisposable
    {
        private TtsEnginePool? _pool;
        private TTSConfig _config;
        private readonly object _lock = new();
        private bool _disposed;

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
                    return _pool!.SamplingRate;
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
                    return _pool!.IsInitialized;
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
                    return _pool!.Capacity;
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
                    return _pool!.ActiveLeases;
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
                    return _pool!.Available;
                }
            }
        }

        /// <summary>
        /// 初始化 SDK。
        /// </summary>
        /// <param name="config">配置对象。如果为 null 则尝试加载默认配置。</param>
        public AstraTtsSdk(TTSConfig? config = null)
        {
            _config = config ?? TTSConfig.Load();
            _pool = new TtsEnginePool(_config);
        }

        /// <summary>
        /// 异步初始化引擎。可重复调用；并发调用只会初始化一次。
        /// </summary>
        public async Task InitializeAsync()
        {
            TtsEnginePool pool;
            lock (_lock)
            {
                ThrowIfDisposed();
                pool = _pool!;
            }
            await pool.InitializeAsync().ConfigureAwait(false);
        }

        /// <summary>
        /// 重新加载配置并重新初始化引擎。
        /// </summary>
        public async Task ReloadConfigAsync()
        {
            ThrowIfDisposed();
            var newConfig = TTSConfig.Reload();
            await ApplyConfigAsync(newConfig).ConfigureAwait(false);
            Console.WriteLine("[AstraTTS] Configuration reloaded successfully.");
        }

        /// <summary>
        /// 直接应用当前配置（或指定配置）到引擎。
        /// 不会从磁盘重新加载配置文件。
        /// </summary>
        public async Task ApplyConfigAsync(TTSConfig? config = null)
        {
            TTSConfig targetConfig;
            lock (_lock)
            {
                ThrowIfDisposed();
                targetConfig = config ?? _config;
            }

            var newPool = new TtsEnginePool(targetConfig);
            try
            {
                await newPool.InitializeAsync().ConfigureAwait(false);
            }
            catch
            {
                newPool.Dispose();
                throw;
            }

            TtsEnginePool oldPool;
            lock (_lock)
            {
                if (_disposed)
                {
                    newPool.Dispose();
                    throw new ObjectDisposedException(nameof(AstraTtsSdk));
                }
                oldPool = _pool!;
                _pool = newPool;
                _config = targetConfig;
            }

            // 旧池立即标记 disposed；已租出的旧引擎在租约归还时释放，避免打断在途请求。
            oldPool.Dispose();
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
        public async Task<TtsResult> PredictAsync(string text, TtsOptions? options = null, string? avatarId = null, string? referenceId = null)
        {
            if (string.IsNullOrWhiteSpace(text))
                throw new ArgumentException("Text cannot be empty.", nameof(text));

            TtsEnginePool pool;
            TTSConfig config;
            lock (_lock)
            {
                ThrowIfDisposed();
                pool = _pool!;
                config = _config;
            }

            var opt = PrepareOptions(options, config, avatarId, referenceId);
            using var lease = await pool.LeaseAsync().ConfigureAwait(false);
            return await lease.Engine.PredictAsync(text, opt).ConfigureAwait(false);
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

            TtsEnginePool pool;
            TTSConfig config;
            lock (_lock)
            {
                ThrowIfDisposed();
                pool = _pool!;
                config = _config;
            }

            var opt = PrepareOptions(options, config, avatarId, referenceId);
            using var lease = await pool.LeaseAsync(cancellationToken).ConfigureAwait(false);
            await foreach (var chunk in lease.Engine.PredictStreamAsync(text, opt, cancellationToken).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }

        private static TtsOptions PrepareOptions(TtsOptions? options, TTSConfig config, string? avatarId, string? referenceId)
        {
            // 复制调用方的 options，避免修改其对象（并发复用同一 options 时会产生竞态）。
            var opt = CloneOptions(options) ?? CreateDefaultOptions(config);
            opt.AvatarId = avatarId ?? config.DefaultAvatarId;
            opt.ReferenceId = referenceId;
            opt.Languages ??= config.G2P.Languages != null ? new List<string>(config.G2P.Languages) : null;
            return opt;
        }

        private static TtsOptions? CloneOptions(TtsOptions? source)
        {
            if (source == null) return null;
            return new TtsOptions
            {
                Speed = source.Speed,
                NoiseScale = source.NoiseScale,
                Temperature = source.Temperature,
                TopK = source.TopK,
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
            TtsEnginePool? pool;
            lock (_lock)
            {
                if (_disposed) return;
                _disposed = true;
                pool = _pool;
                _pool = null;
            }
            pool?.Dispose();
        }
    }
}

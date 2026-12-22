using System.Collections.Concurrent;

namespace AstraTTS.Web.Services
{
    public class StreamSession
    {
        public string SessionId { get; set; } = string.Empty;
        public string Text { get; set; } = string.Empty;
        public string? AvatarId { get; set; }
        public string? ReferenceId { get; set; }
        public float Speed { get; set; }
        public float NoiseScale { get; set; }
        public float Temperature { get; set; }
        public int TopK { get; set; }
        public int StreamingChunkSize { get; set; }
        public int? G2PPriorityMode { get; set; }
        public List<string>? Languages { get; set; }

        /// <summary>V5 条件流匹配 Euler 步数（v1/v2 忽略）。</summary>
        public int? SampleSteps { get; set; }

        /// <summary>V5 CFG 系数（v1/v2 忽略）。</summary>
        public float? CfgRate { get; set; }
        public DateTime CreatedAt { get; set; }
        public DateTime LastActivityAt { get; set; }
        public bool IsCompleted { get; set; }

        /// <summary>是否已被 GetStream 原子占用（同一会话只允许启动一次）。</summary>
        public bool IsStarted { get; set; }

        /// <summary>当前是否正在向客户端流式输出。</summary>
        public bool IsStreaming { get; set; }

        /// <summary>活跃流式会话：已启动、尚未完成且仍在输出。</summary>
        public bool IsActive => IsStreaming && !IsCompleted;

        private CancellationTokenSource? _cts = new();

        /// <summary>
        /// 会话取消令牌源。释放后访问会抛出 ObjectDisposedException；请优先使用
        /// TryGetCancellationToken / CancelSafely / DisposeCancellationTokenSource。
        /// </summary>
        public CancellationTokenSource CancellationTokenSource
        {
            get => _cts ?? throw new ObjectDisposedException(nameof(CancellationTokenSource));
            set => _cts = value;
        }

        /// <summary>安全地获取取消令牌；CTS 已释放时返回 false。</summary>
        public bool TryGetCancellationToken(out CancellationToken token)
        {
            var cts = Volatile.Read(ref _cts);
            if (cts == null)
            {
                token = default;
                return false;
            }
            try
            {
                token = cts.Token;
                return true;
            }
            catch (ObjectDisposedException)
            {
                token = default;
                return false;
            }
        }

        /// <summary>仅发出取消信号，不释放 CTS；可重复调用。</summary>
        public void CancelSafely()
        {
            var cts = Volatile.Read(ref _cts);
            if (cts == null) return;
            try { cts.Cancel(); }
            catch (ObjectDisposedException) { /* 已释放 */ }
            catch (AggregateException) { /* 取消回调异常不应影响会话取消 */ }
        }

        /// <summary>幂等地取消并释放 CTS；多次调用只有第一次生效。</summary>
        public void DisposeCancellationTokenSource()
        {
            var cts = Interlocked.Exchange(ref _cts, null);
            if (cts == null) return;
            try { cts.Cancel(); }
            catch (ObjectDisposedException) { /* 已取消/已释放 */ }
            catch (AggregateException) { /* 取消回调异常不应阻止释放 */ }
            cts.Dispose();
        }
    }

    public class StreamSessionManager
    {
        public const int DefaultMaxSessions = 256;

        private readonly ConcurrentDictionary<string, StreamSession> _sessions = new();
        private readonly object _sync = new();
        private readonly int _maxSessions;
        private readonly TimeProvider _timeProvider;

        public StreamSessionManager() : this(DefaultMaxSessions, null)
        {
        }

        public StreamSessionManager(int maxSessions, TimeProvider? timeProvider = null)
        {
            _maxSessions = maxSessions > 0 ? maxSessions : DefaultMaxSessions;
            _timeProvider = timeProvider ?? TimeProvider.System;
        }

        private DateTime UtcNow => _timeProvider.GetUtcNow().UtcDateTime;

        public string CreateSession(string text, string? avatarId, string? referenceId,
            float speed, float noiseScale, float temperature, int topK,
            int streamingChunkSize, int? priorityMode, List<string>? languages,
            int? sampleSteps = null, float? cfgRate = null)
        {
            var now = UtcNow;
            var sessionId = Guid.NewGuid().ToString("N");
            var session = new StreamSession
            {
                SessionId = sessionId,
                Text = text,
                AvatarId = avatarId,
                ReferenceId = referenceId,
                Speed = speed,
                NoiseScale = noiseScale,
                Temperature = temperature,
                TopK = topK,
                StreamingChunkSize = streamingChunkSize,
                G2PPriorityMode = priorityMode,
                Languages = languages,
                SampleSteps = sampleSteps,
                CfgRate = cfgRate,
                CreatedAt = now,
                LastActivityAt = now,
                IsCompleted = false
            };

            var evictedDisposable = new List<StreamSession>();
            var evictedStreaming = new List<StreamSession>();

            lock (_sync)
            {
                // 达到上限时优先清理已完成/未开始/空闲最久的会话，避免会话表无限增长。
                while (_sessions.Count >= _maxSessions)
                {
                    var victim = _sessions.Values
                        .OrderBy(s => s.IsCompleted ? 0 : (s.IsStreaming ? 2 : 1))
                        .ThenBy(s => s.LastActivityAt == default ? s.CreatedAt : s.LastActivityAt)
                        .FirstOrDefault();
                    if (victim == null) break;

                    if (_sessions.TryRemove(victim.SessionId, out var removed))
                    {
                        if (removed.IsStreaming && !removed.IsCompleted)
                        {
                            // 活跃流只取消不释放 CTS，由 GetStream 的 finally 释放。
                            removed.IsCompleted = true;
                            removed.IsStreaming = false;
                            evictedStreaming.Add(removed);
                        }
                        else
                        {
                            removed.IsCompleted = true;
                            evictedDisposable.Add(removed);
                        }
                    }
                }

                _sessions[sessionId] = session;
            }

            foreach (var s in evictedDisposable) s.DisposeCancellationTokenSource();
            foreach (var s in evictedStreaming) s.CancelSafely();

            return sessionId;
        }

        public StreamSession? GetSession(string sessionId)
        {
            _sessions.TryGetValue(sessionId, out var session);
            return session;
        }

        /// <summary>
        /// 原子地占用一个尚未启动的会话：返回会话并标记 Started/Streaming。
        /// 已被启动、已完成或已移除时返回 null（并发 GET 只有一次成功）。
        /// </summary>
        public StreamSession? TryStartSession(string sessionId)
        {
            lock (_sync)
            {
                if (!_sessions.TryGetValue(sessionId, out var session)) return null;
                if (session.IsStarted || session.IsCompleted || session.IsStreaming) return null;
                if (!session.TryGetCancellationToken(out _)) return null;

                session.IsStarted = true;
                session.IsStreaming = true;
                session.LastActivityAt = UtcNow;
                return session;
            }
        }

        /// <summary>更新会话最后活动时间（流式输出每个音频块调用一次）。</summary>
        public void TouchSession(string sessionId)
        {
            lock (_sync)
            {
                if (_sessions.TryGetValue(sessionId, out var session))
                {
                    session.LastActivityAt = UtcNow;
                }
            }
        }

        public void CompleteSession(string sessionId)
        {
            lock (_sync)
            {
                if (_sessions.TryGetValue(sessionId, out var session))
                {
                    session.IsCompleted = true;
                    session.IsStreaming = false;
                    session.LastActivityAt = UtcNow;
                }
            }
        }

        /// <summary>
        /// 取消会话。活跃流只发出取消信号，由 GetStream 的 finally 移除并释放 CTS；
        /// 未启动或已完成的会话立即移除并释放。
        /// </summary>
        public bool CancelSession(string sessionId)
        {
            StreamSession? session;
            StreamSession? toDispose = null;

            lock (_sync)
            {
                if (!_sessions.TryGetValue(sessionId, out session)) return false;

                if (!session.IsStreaming)
                {
                    if (_sessions.TryRemove(sessionId, out var removed))
                    {
                        removed.IsCompleted = true;
                        removed.IsStarted = true;
                        toDispose = removed;
                    }
                }
            }

            session.CancelSafely();
            toDispose?.DisposeCancellationTokenSource();
            return true;
        }

        public void RemoveSession(string sessionId)
        {
            StreamSession? removed;
            lock (_sync)
            {
                _sessions.TryRemove(sessionId, out removed);
                if (removed != null)
                {
                    removed.IsStreaming = false;
                    removed.IsCompleted = true;
                }
            }
            removed?.DisposeCancellationTokenSource();
        }

        /// <summary>
        /// 清理已完成、未启动或空闲超过 maxAge 的会话。
        /// 活跃流式会话在持续输出（LastActivityAt 被刷新）时不会被移除；
        /// 若流式会话空闲超过 maxAge，则先取消并移除（CTS 由 GetStream finally 释放）。
        /// </summary>
        public int CleanupOldSessions(TimeSpan maxAge)
        {
            var cutoff = UtcNow - maxAge;
            var toCancelWithoutDispose = new List<StreamSession>();
            var toDispose = new List<StreamSession>();

            lock (_sync)
            {
                foreach (var pair in _sessions)
                {
                    var session = pair.Value;

                    if (session.IsCompleted)
                    {
                        if (_sessions.TryRemove(pair.Key, out var removed))
                        {
                            removed.IsStreaming = false;
                            toDispose.Add(removed);
                        }
                        continue;
                    }

                    var lastActivity = session.LastActivityAt == default ? session.CreatedAt : session.LastActivityAt;
                    if (lastActivity >= cutoff) continue;

                    if (session.IsStreaming)
                    {
                        // 流已停滞超过 maxAge：取消但不在清理线程释放 CTS，避免与 GetStream 竞态。
                        if (_sessions.TryRemove(pair.Key, out var removed))
                        {
                            removed.IsCompleted = true;
                            removed.IsStreaming = false;
                            toCancelWithoutDispose.Add(removed);
                        }
                    }
                    else
                    {
                        if (_sessions.TryRemove(pair.Key, out var removed))
                        {
                            removed.IsCompleted = true;
                            toDispose.Add(removed);
                        }
                    }
                }
            }

            foreach (var session in toCancelWithoutDispose) session.CancelSafely();
            foreach (var session in toDispose) session.DisposeCancellationTokenSource();
            return toCancelWithoutDispose.Count + toDispose.Count;
        }

        public IEnumerable<StreamSession> GetAllSessions()
        {
            return _sessions.Values.ToArray();
        }
    }
}

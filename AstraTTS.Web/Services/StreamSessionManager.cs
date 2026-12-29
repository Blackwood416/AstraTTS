using System.Buffers.Text;
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using Microsoft.Extensions.DependencyInjection;

namespace AstraTTS.Web.Services
{
    public readonly record struct CreatedStreamSession(string SessionId, string SessionToken);

    public enum StreamSessionAccessResult
    {
        Success,
        NotFound,
        Unauthorized,
        AlreadyStarted
    }

    public sealed class StreamSessionCapacityException : InvalidOperationException
    {
        public StreamSessionCapacityException(string message) : base(message)
        {
        }
    }

    public class StreamSession
    {
        public string SessionId { get; set; } = string.Empty;
        internal byte[] TokenHash { get; set; } = Array.Empty<byte>();
        public string Text { get; set; } = string.Empty;
        public string? AvatarId { get; set; }
        public string? ReferenceId { get; set; }
        public float Speed { get; set; }
        public float NoiseScale { get; set; }
        public float Temperature { get; set; }
        public int TopK { get; set; }
        public float RepetitionPenalty { get; set; } = 1.35f;
        public float TopP { get; set; } = 1.0f;
        public int StreamingChunkSize { get; set; }
        public int? G2PPriorityMode { get; set; }
        public List<string>? Languages { get; set; }

        /// <summary>V5 条件流匹配 Euler 步数（v1/v2 忽略）。</summary>
        public int? SampleSteps { get; set; }

        /// <summary>V5 CFG 系数（v1/v2 忽略）。</summary>
        public float? CfgRate { get; set; }

        /// <summary>句间静音停顿时长覆盖（毫秒）。</summary>
        public int? SentencePauseMs { get; set; }

        /// <summary>边界淡入淡出窗口覆盖（毫秒）。</summary>
        public int? BoundaryFadeMs { get; set; }
        public DateTime CreatedAt { get; set; }
        public DateTime LastActivityAt { get; set; }
        public bool IsCompleted { get; set; }

        /// <summary>是否已被 GetStream 原子占用（同一会话只允许启动一次）。</summary>
        public bool IsStarted { get; set; }

        /// <summary>当前是否正在向客户端流式输出。</summary>
        public bool IsStreaming { get; set; }

        /// <summary>活跃流式会话：已启动、尚未完成且仍在输出。</summary>
        public bool IsActive => IsStreaming && !IsCompleted;

        /// <summary>使用 SHA-256 哈希与常量时间比较校验能力令牌。</summary>
        public bool VerifyToken(string? providedToken)
        {
            if (string.IsNullOrWhiteSpace(providedToken) || TokenHash is not { Length: SHA256.HashSizeInBytes })
                return false;

            var providedHash = SHA256.HashData(Encoding.UTF8.GetBytes(providedToken.Trim()));
            return CryptographicOperations.FixedTimeEquals(providedHash, TokenHash);
        }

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

    public class StreamSessionManager : IDisposable
    {
        public const int DefaultMaxSessions = 256;

        private readonly ConcurrentDictionary<string, StreamSession> _sessions = new();
        private readonly object _sync = new();
        private readonly int _maxSessions;
        private readonly TimeProvider _timeProvider;
        private readonly ShutdownCoordinator? _shutdownCoordinator;
        private readonly CancellationTokenRegistration _drainExpiredRegistration;

        [ActivatorUtilitiesConstructor]
        public StreamSessionManager(ShutdownCoordinator? shutdownCoordinator = null)
            : this(DefaultMaxSessions, null, shutdownCoordinator)
        {
        }

        public StreamSessionManager(int maxSessions, TimeProvider? timeProvider = null, ShutdownCoordinator? shutdownCoordinator = null)
        {
            _maxSessions = maxSessions > 0 ? maxSessions : DefaultMaxSessions;
            _timeProvider = timeProvider ?? TimeProvider.System;
            _shutdownCoordinator = shutdownCoordinator;

            if (_shutdownCoordinator != null)
            {
                _drainExpiredRegistration = _shutdownCoordinator.DrainExpiredToken.Register(
                    static state => ((StreamSessionManager)state!).CancelAllSessions(),
                    this);
            }
        }

        public bool IsShuttingDown => _shutdownCoordinator?.IsShuttingDown ?? false;

        private DateTime UtcNow => _timeProvider.GetUtcNow().UtcDateTime;

        public CreatedStreamSession CreateSession(string text, string? avatarId, string? referenceId,
            float speed, float noiseScale, float temperature, int topK,
            int streamingChunkSize, int? priorityMode, List<string>? languages,
            int? sampleSteps = null, float? cfgRate = null,
            int? sentencePauseMs = null, int? boundaryFadeMs = null,
            float repetitionPenalty = 1.35f, float topP = 1.0f)
        {
            if (IsShuttingDown)
            {
                throw new InvalidOperationException("Server is shutting down.");
            }

            if (!TryCreateSession(text, avatarId, referenceId, speed, noiseScale, temperature, topK,
                    streamingChunkSize, priorityMode, languages, out var created, sampleSteps, cfgRate,
                    sentencePauseMs, boundaryFadeMs, repetitionPenalty, topP))
            {
                if (IsShuttingDown)
                {
                    throw new InvalidOperationException("Server is shutting down.");
                }
                throw new StreamSessionCapacityException("Maximum number of active stream sessions reached.");
            }

            return created;
        }

        public bool TryCreateSession(string text, string? avatarId, string? referenceId,
            float speed, float noiseScale, float temperature, int topK,
            int streamingChunkSize, int? priorityMode, List<string>? languages,
            out CreatedStreamSession created,
            int? sampleSteps = null, float? cfgRate = null,
            int? sentencePauseMs = null, int? boundaryFadeMs = null,
            float repetitionPenalty = 1.35f, float topP = 1.0f)
        {
            created = default;
            if (IsShuttingDown)
                return false;

            var now = UtcNow;
            var evictedDisposable = new List<StreamSession>();
            bool accepted = false;

            lock (_sync)
            {
                if (IsShuttingDown)
                    return false;
                // 达到上限时仅清理已完成或未开始的会话（优先清理已完成，再清理最久未开始的），绝不驱逐活跃流。
                while (_sessions.Count >= _maxSessions)
                {
                    var victim = _sessions.Values
                        .Where(s => s.IsCompleted || !s.IsStreaming)
                        .OrderBy(s => s.IsCompleted ? 0 : 1)
                        .ThenBy(s => s.LastActivityAt == default ? s.CreatedAt : s.LastActivityAt)
                        .FirstOrDefault();
                    if (victim == null) break;

                    if (_sessions.TryRemove(victim.SessionId, out var removed))
                    {
                        removed.IsCompleted = true;
                        evictedDisposable.Add(removed);
                    }
                }

                if (_sessions.Count < _maxSessions)
                {
                    var sessionId = Guid.NewGuid().ToString("N");
                    var sessionToken = GenerateCapabilityToken();
                    var tokenHash = SHA256.HashData(Encoding.UTF8.GetBytes(sessionToken));
                    var session = new StreamSession
                    {
                        SessionId = sessionId,
                        TokenHash = tokenHash,
                        Text = text,
                        AvatarId = avatarId,
                        ReferenceId = referenceId,
                        Speed = speed,
                        NoiseScale = noiseScale,
                        Temperature = temperature,
                        TopK = topK,
                        RepetitionPenalty = repetitionPenalty,
                        TopP = topP,
                        StreamingChunkSize = streamingChunkSize,
                        G2PPriorityMode = priorityMode,
                        Languages = languages,
                        SampleSteps = sampleSteps,
                        CfgRate = cfgRate,
                        SentencePauseMs = sentencePauseMs,
                        BoundaryFadeMs = boundaryFadeMs,
                        CreatedAt = now,
                        LastActivityAt = now,
                        IsCompleted = false
                    };

                    _sessions[sessionId] = session;
                    created = new CreatedStreamSession(sessionId, sessionToken);
                    accepted = true;
                }
            }

            foreach (var s in evictedDisposable) s.DisposeCancellationTokenSource();

            return accepted;
        }

        private static string GenerateCapabilityToken()
        {
            Span<byte> randomBytes = stackalloc byte[32];
            RandomNumberGenerator.Fill(randomBytes);
            return Base64Url.EncodeToString(randomBytes);
        }

        private static bool HasMatchingToken(StreamSession session, IReadOnlyCollection<string>? providedTokens)
        {
            if (providedTokens == null || providedTokens.Count == 0)
                return false;

            foreach (var token in providedTokens)
            {
                if (session.VerifyToken(token))
                    return true;
            }

            return false;
        }

        public StreamSession? GetSession(string sessionId)
        {
            _sessions.TryGetValue(sessionId, out var session);
            return session;
        }

        /// <summary>
        /// 校验能力令牌并原子地占用一个尚未启动的会话：返回 Success 并标记 Started/Streaming。
        /// 令牌校验在状态检查之前执行，避免未授权调用方探测会话状态。
        /// </summary>
        public StreamSessionAccessResult TryStartSession(string sessionId, string? providedToken, out StreamSession? session)
        {
            var tokens = string.IsNullOrWhiteSpace(providedToken)
                ? Array.Empty<string>()
                : new[] { providedToken };
            return TryStartSession(sessionId, tokens, out session);
        }

        /// <summary>
        /// 校验能力令牌集合并原子地占用一个尚未启动的会话：返回 Success 并标记 Started/Streaming。
        /// 已被启动、已完成或已移除时返回 AlreadyStarted（并发 GET 只有一次成功）。
        /// </summary>
        public StreamSessionAccessResult TryStartSession(
            string sessionId,
            IReadOnlyCollection<string>? providedTokens,
            out StreamSession? session)
        {
            lock (_sync)
            {
                if (!_sessions.TryGetValue(sessionId, out var existing))
                {
                    session = null;
                    return StreamSessionAccessResult.NotFound;
                }

                if (!HasMatchingToken(existing, providedTokens))
                {
                    session = null;
                    return StreamSessionAccessResult.Unauthorized;
                }

                if (existing.IsStarted || existing.IsCompleted || existing.IsStreaming)
                {
                    session = null;
                    return StreamSessionAccessResult.AlreadyStarted;
                }

                if (!existing.TryGetCancellationToken(out _))
                {
                    session = null;
                    return StreamSessionAccessResult.AlreadyStarted;
                }

                existing.IsStarted = true;
                existing.IsStreaming = true;
                existing.LastActivityAt = UtcNow;
                session = existing;
                return StreamSessionAccessResult.Success;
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
        /// 使用能力令牌取消会话。活跃流只发出取消信号，由 GetStream 的 finally 移除并释放 CTS；
        /// 未启动或已完成的会话立即移除并释放。
        /// </summary>
        public StreamSessionAccessResult TryCancelSession(string sessionId, string? providedToken)
        {
            var tokens = string.IsNullOrWhiteSpace(providedToken)
                ? Array.Empty<string>()
                : new[] { providedToken };
            return TryCancelSession(sessionId, tokens);
        }

        /// <summary>
        /// 使用能力令牌集合取消会话。
        /// </summary>
        public StreamSessionAccessResult TryCancelSession(string sessionId, IReadOnlyCollection<string>? providedTokens)
        {
            StreamSession? session;
            StreamSession? toDispose = null;

            lock (_sync)
            {
                if (!_sessions.TryGetValue(sessionId, out session))
                    return StreamSessionAccessResult.NotFound;

                if (!HasMatchingToken(session, providedTokens))
                    return StreamSessionAccessResult.Unauthorized;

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
            return StreamSessionAccessResult.Success;
        }

        /// <summary>
        /// 管理员取消会话（已由调用方完成管理员鉴权）。活跃流只发出取消信号，由 GetStream 的 finally 移除并释放 CTS；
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

        /// <summary>
        /// 取消所有会话（用于停机摘流宽限期到期时协同中止剩余活跃流）。
        /// 活跃流只发出取消信号，由 GetStream 的 finally 负责移除并释放 CTS；
        /// 未启动或已完成的会话立即移除并释放。
        /// </summary>
        public int CancelAllSessions()
        {
            var toCancelWithoutDispose = new List<StreamSession>();
            var toDispose = new List<StreamSession>();

            lock (_sync)
            {
                foreach (var pair in _sessions)
                {
                    var session = pair.Value;
                    if (session.IsStreaming)
                    {
                        toCancelWithoutDispose.Add(session);
                    }
                    else if (_sessions.TryRemove(pair.Key, out var removed))
                    {
                        removed.IsCompleted = true;
                        removed.IsStarted = true;
                        toDispose.Add(removed);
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

        public void Dispose()
        {
            _drainExpiredRegistration.Dispose();
        }
    }
}

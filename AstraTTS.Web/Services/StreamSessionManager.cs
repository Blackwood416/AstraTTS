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
        public bool IsCompleted { get; set; }
        public CancellationTokenSource CancellationTokenSource { get; set; } = new();
    }

    public class StreamSessionManager
    {
        private readonly ConcurrentDictionary<string, StreamSession> _sessions = new();

        public string CreateSession(string text, string? avatarId, string? referenceId,
            float speed, float noiseScale, float temperature, int topK,
            int streamingChunkSize, int? priorityMode, List<string>? languages,
            int? sampleSteps = null, float? cfgRate = null)
        {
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
                CreatedAt = DateTime.UtcNow,
                IsCompleted = false
            };

            _sessions.TryAdd(sessionId, session);
            return sessionId;
        }

        public StreamSession? GetSession(string sessionId)
        {
            _sessions.TryGetValue(sessionId, out var session);
            return session;
        }

        public void CompleteSession(string sessionId)
        {
            if (_sessions.TryGetValue(sessionId, out var session))
            {
                session.IsCompleted = true;
            }
        }

        public void CancelSession(string sessionId)
        {
            if (_sessions.TryGetValue(sessionId, out var session))
            {
                try { session.CancellationTokenSource.Cancel(); }
                catch (ObjectDisposedException) { /* session already removed */ }
            }
        }

        public void RemoveSession(string sessionId)
        {
            if (_sessions.TryRemove(sessionId, out var session))
            {
                try { session.CancellationTokenSource.Cancel(); }
                catch (ObjectDisposedException) { /* already disposed */ }
                session.CancellationTokenSource.Dispose();
            }
        }

        public void CleanupOldSessions(TimeSpan maxAge)
        {
            var cutoff = DateTime.UtcNow - maxAge;
            // 清理所有过期会话（包括客户端异常断开后未完成的会话），先取消再移除。
            var expiredSessions = _sessions.Where(s => s.Value.CreatedAt < cutoff).ToList();

            foreach (var expired in expiredSessions)
            {
                CancelSession(expired.Key);
                RemoveSession(expired.Key);
            }
        }

        public IEnumerable<StreamSession> GetAllSessions()
        {
            return _sessions.Values;
        }
    }
}

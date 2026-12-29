using AstraTTS.Web.Services;

namespace AstraTTS.Web.Tests
{
    public class StreamSessionManagerTests
    {
        private sealed class ManualTimeProvider : TimeProvider
        {
            private DateTimeOffset _now;

            public ManualTimeProvider(DateTimeOffset start) => _now = start;

            public override DateTimeOffset GetUtcNow() => _now;

            public void Advance(TimeSpan delta) => _now += delta;
        }

        private static CreatedStreamSession CreateTestSession(StreamSessionManager manager, string text = "hello")
        {
            return manager.CreateSession(text, null, null, 1.0f, 0.35f, 1.0f, 15, 22, null, null);
        }

        [Fact]
        public void CreateSession_GeneratesUniqueCapabilityToken_AndStoresOnlySha256Hash()
        {
            var manager = new StreamSessionManager();
            var first = CreateTestSession(manager, "one");
            var second = CreateTestSession(manager, "two");

            Assert.False(string.IsNullOrWhiteSpace(first.SessionToken));
            Assert.False(string.IsNullOrWhiteSpace(second.SessionToken));
            Assert.NotEqual(first.SessionToken, second.SessionToken);
            Assert.True(first.SessionToken.Length >= 32);

            var session = manager.GetSession(first.SessionId)!;
            Assert.True(session.VerifyToken(first.SessionToken));
            Assert.False(session.VerifyToken(second.SessionToken));
            Assert.False(session.VerifyToken(null));
            Assert.False(session.VerifyToken(""));
            Assert.False(session.VerifyToken("   "));

            // StreamSession 不保留原始令牌，仅保留 32 字节 SHA-256 哈希。
            var allStringValues = typeof(StreamSession)
                .GetProperties(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic)
                .Where(p => p.PropertyType == typeof(string))
                .Select(p => p.GetValue(session) as string);
            Assert.DoesNotContain(first.SessionToken, allStringValues);
            var tokenHashProp = typeof(StreamSession).GetProperty("TokenHash", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
            Assert.NotNull(tokenHashProp);
            var storedHash = Assert.IsType<byte[]>(tokenHashProp!.GetValue(session));
            Assert.Equal(System.Security.Cryptography.SHA256.HashSizeInBytes, storedHash.Length);
            Assert.Equal(
                System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(first.SessionToken)),
                storedHash);
        }

        [Fact]
        public void CreateSession_StoresRepetitionPenaltyAndTopP()
        {
            var manager = new StreamSessionManager();
            var created = manager.CreateSession("hello", null, null, 1.0f, 0.35f, 1.0f, 15, 22, null, null,
                sampleSteps: null, cfgRate: null, repetitionPenalty: 1.5f, topP: 0.85f);

            var session = manager.GetSession(created.SessionId)!;
            Assert.Equal(1.5f, session.RepetitionPenalty);
            Assert.Equal(0.85f, session.TopP);
        }

        [Fact]
        public async Task TryStartSession_ConcurrentCallers_OnlyOneWins()
        {
            var manager = new StreamSessionManager();
            var created = CreateTestSession(manager);
            using var startGate = new ManualResetEventSlim(false);

            var tasks = Enumerable.Range(0, 16)
                .Select(_ => Task.Run(() =>
                {
                    startGate.Wait();
                    var result = manager.TryStartSession(created.SessionId, created.SessionToken, out var session);
                    return (result, session);
                }))
                .ToArray();

            startGate.Set();
            var results = await Task.WhenAll(tasks);
            var winners = results.Where(r => r.result == StreamSessionAccessResult.Success && r.session != null).ToList();

            var winner = Assert.Single(winners).session!;
            Assert.True(winner.IsStarted);
            Assert.True(winner.IsStreaming);
            Assert.Equal(StreamSessionAccessResult.AlreadyStarted, manager.TryStartSession(created.SessionId, created.SessionToken, out var second));
            Assert.Null(second);
        }

        [Fact]
        public void TryStartSession_InvalidOrMissingToken_ReturnsUnauthorized_EvenAfterStarted()
        {
            var manager = new StreamSessionManager();
            var created = CreateTestSession(manager);

            Assert.Equal(StreamSessionAccessResult.Unauthorized, manager.TryStartSession(created.SessionId, (string?)null, out var s1));
            Assert.Null(s1);
            Assert.Equal(StreamSessionAccessResult.Unauthorized, manager.TryStartSession(created.SessionId, "wrong-token", out var s2));
            Assert.Null(s2);

            // 合法令牌仍可正常启动
            Assert.Equal(StreamSessionAccessResult.Success, manager.TryStartSession(created.SessionId, created.SessionToken, out var started));
            Assert.NotNull(started);

            // 已启动后错误令牌仍返回 Unauthorized，避免探测会话状态
            Assert.Equal(StreamSessionAccessResult.Unauthorized, manager.TryStartSession(created.SessionId, "wrong-token", out var s3));
            Assert.Null(s3);
        }

        [Fact]
        public void TryStartSession_UnknownSession_ReturnsNotFound()
        {
            var manager = new StreamSessionManager();
            Assert.Equal(StreamSessionAccessResult.NotFound, manager.TryStartSession("does-not-exist", "any-token", out var session));
            Assert.Null(session);
        }

        [Fact]
        public void TryCancelSession_RequiresValidToken()
        {
            var manager = new StreamSessionManager();
            var created = CreateTestSession(manager);

            Assert.Equal(StreamSessionAccessResult.Unauthorized, manager.TryCancelSession(created.SessionId, (string?)null));
            Assert.Equal(StreamSessionAccessResult.Unauthorized, manager.TryCancelSession(created.SessionId, "wrong-token"));
            Assert.NotNull(manager.GetSession(created.SessionId));

            Assert.Equal(StreamSessionAccessResult.Success, manager.TryCancelSession(created.SessionId, created.SessionToken));
            Assert.Null(manager.GetSession(created.SessionId));
            Assert.Equal(StreamSessionAccessResult.NotFound, manager.TryCancelSession(created.SessionId, created.SessionToken));
        }

        [Fact]
        public void CancelSession_ActiveStream_SignalsCancelWithoutRemovingOrDisposing()
        {
            var manager = new StreamSessionManager();
            var created = CreateTestSession(manager);
            Assert.Equal(StreamSessionAccessResult.Success, manager.TryStartSession(created.SessionId, created.SessionToken, out var session));
            Assert.NotNull(session);
            Assert.True(session!.TryGetCancellationToken(out var token));

            Assert.True(manager.CancelSession(created.SessionId));

            Assert.True(token.IsCancellationRequested);
            Assert.NotNull(manager.GetSession(created.SessionId));
            Assert.True(session.IsStreaming);
            Assert.False(session.IsCompleted);
            Assert.True(session.TryGetCancellationToken(out var token2));
            Assert.True(token2.IsCancellationRequested);

            manager.RemoveSession(created.SessionId);
            Assert.Null(manager.GetSession(created.SessionId));
            Assert.False(session.TryGetCancellationToken(out _));
        }

        [Fact]
        public void CancelSession_Unstarted_RemovesAndDisposes()
        {
            var manager = new StreamSessionManager();
            var created = CreateTestSession(manager);
            var session = manager.GetSession(created.SessionId)!;

            Assert.True(manager.CancelSession(created.SessionId));

            Assert.Null(manager.GetSession(created.SessionId));
            Assert.True(session.IsCompleted);
            Assert.True(session.IsStarted);
            Assert.False(session.TryGetCancellationToken(out _));
            Assert.False(manager.CancelSession(created.SessionId));
        }

        [Fact]
        public void CleanupOldSessions_SkipsActiveRefreshedSession_AndRemovesCompletedAndStale()
        {
            var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
            var manager = new StreamSessionManager(10, time);

            var activeCreated = CreateTestSession(manager, "active");
            Assert.Equal(StreamSessionAccessResult.Success, manager.TryStartSession(activeCreated.SessionId, activeCreated.SessionToken, out var active));
            Assert.NotNull(active);

            var completedCreated = CreateTestSession(manager, "completed");
            var completed = manager.GetSession(completedCreated.SessionId)!;
            manager.CompleteSession(completedCreated.SessionId);

            var staleCreated = CreateTestSession(manager, "stale");
            var stale = manager.GetSession(staleCreated.SessionId)!;

            time.Advance(TimeSpan.FromMinutes(10));
            manager.TouchSession(activeCreated.SessionId);
            time.Advance(TimeSpan.FromMinutes(1));

            var removed = manager.CleanupOldSessions(TimeSpan.FromMinutes(5));

            Assert.Equal(2, removed);
            Assert.NotNull(manager.GetSession(activeCreated.SessionId));
            Assert.True(active!.IsStreaming);
            Assert.False(active.IsCompleted);
            Assert.Null(manager.GetSession(completedCreated.SessionId));
            Assert.False(completed.TryGetCancellationToken(out _));
            Assert.Null(manager.GetSession(staleCreated.SessionId));
            Assert.False(stale.TryGetCancellationToken(out _));
        }

        [Fact]
        public void CleanupOldSessions_StaleActiveStream_CancelsAndRemovesWithoutDisposingCts()
        {
            var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
            var manager = new StreamSessionManager(10, time);
            var created = CreateTestSession(manager);
            Assert.Equal(StreamSessionAccessResult.Success, manager.TryStartSession(created.SessionId, created.SessionToken, out var session));
            Assert.NotNull(session);

            time.Advance(TimeSpan.FromMinutes(10));

            var removed = manager.CleanupOldSessions(TimeSpan.FromMinutes(5));

            Assert.Equal(1, removed);
            Assert.Null(manager.GetSession(created.SessionId));
            Assert.True(session!.IsCompleted);
            Assert.False(session.IsStreaming);
            Assert.True(session.TryGetCancellationToken(out var token));
            Assert.True(token.IsCancellationRequested);

            session.DisposeCancellationTokenSource();
            Assert.False(session.TryGetCancellationToken(out _));
        }

        [Fact]
        public void MaxSessions_EvictsCompletedFirstThenOldestUnstarted()
        {
            var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
            var manager = new StreamSessionManager(3, time);

            var activeCreated = CreateTestSession(manager, "active");
            Assert.Equal(StreamSessionAccessResult.Success, manager.TryStartSession(activeCreated.SessionId, activeCreated.SessionToken, out var active));
            Assert.NotNull(active);
            time.Advance(TimeSpan.FromSeconds(1));

            var completedCreated = CreateTestSession(manager, "completed");
            var completed = manager.GetSession(completedCreated.SessionId)!;
            manager.CompleteSession(completedCreated.SessionId);
            time.Advance(TimeSpan.FromSeconds(1));

            var oldestUnstartedCreated = CreateTestSession(manager, "old");
            var oldestUnstarted = manager.GetSession(oldestUnstartedCreated.SessionId)!;
            time.Advance(TimeSpan.FromSeconds(1));

            // 达到上限：创建新会话时先淘汰已完成会话。
            var newest = CreateTestSession(manager, "new");
            Assert.Null(manager.GetSession(completedCreated.SessionId));
            Assert.False(completed.TryGetCancellationToken(out _));
            Assert.NotNull(manager.GetSession(activeCreated.SessionId));
            Assert.NotNull(manager.GetSession(oldestUnstartedCreated.SessionId));
            Assert.NotNull(manager.GetSession(newest.SessionId));

            time.Advance(TimeSpan.FromSeconds(1));

            // 已完成已清空：淘汰最久未开始的会话，活跃流保留。
            var newest2 = CreateTestSession(manager, "new2");
            Assert.Null(manager.GetSession(oldestUnstartedCreated.SessionId));
            Assert.False(oldestUnstarted.TryGetCancellationToken(out _));
            Assert.NotNull(manager.GetSession(activeCreated.SessionId));
            Assert.NotNull(manager.GetSession(newest.SessionId));
            Assert.NotNull(manager.GetSession(newest2.SessionId));
            Assert.True(active!.IsStreaming);
        }

        [Fact]
        public void MaxSessions_WhenAllActive_RejectsNewSessionWithoutEvictingOrCancellingActiveStream()
        {
            var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
            var manager = new StreamSessionManager(1, time);

            var activeCreated = CreateTestSession(manager, "active");
            Assert.Equal(StreamSessionAccessResult.Success, manager.TryStartSession(activeCreated.SessionId, activeCreated.SessionToken, out var active));
            Assert.NotNull(active);
            time.Advance(TimeSpan.FromSeconds(1));

            bool created = manager.TryCreateSession(
                "new", null, null, 1.0f, 0.35f, 1.0f, 15, 22, null, null, out var rejected);

            Assert.False(created);
            Assert.Equal(default, rejected);
            Assert.Throws<StreamSessionCapacityException>(() => CreateTestSession(manager, "new2"));

            // 活跃流保持运行、未被取消、未被移除
            Assert.NotNull(manager.GetSession(activeCreated.SessionId));
            Assert.False(active!.IsCompleted);
            Assert.True(active.IsStreaming);
            Assert.True(active.IsActive);
            Assert.True(active.TryGetCancellationToken(out var token));
            Assert.False(token.IsCancellationRequested);
        }

        [Fact]
        public void DisposeCancellationTokenSource_IsIdempotent_AndCancelSafelyDoesNotThrow()
        {
            var session = new StreamSession();
            Assert.True(session.TryGetCancellationToken(out var token));

            session.CancelSafely();
            session.CancelSafely();
            Assert.True(token.IsCancellationRequested);

            session.DisposeCancellationTokenSource();
            session.DisposeCancellationTokenSource();

            Assert.False(session.TryGetCancellationToken(out _));
            session.CancelSafely();
            Assert.Throws<ObjectDisposedException>(() => _ = session.CancellationTokenSource);
        }

        [Fact]
        public void CompleteSession_MarksCompletedAndStreamingFalse()
        {
            var manager = new StreamSessionManager();
            var created = CreateTestSession(manager);
            Assert.Equal(StreamSessionAccessResult.Success, manager.TryStartSession(created.SessionId, created.SessionToken, out var session));
            Assert.NotNull(session);

            manager.CompleteSession(created.SessionId);

            Assert.True(session!.IsCompleted);
            Assert.False(session.IsStreaming);
            Assert.True(session.IsStarted);
        }
    }
}

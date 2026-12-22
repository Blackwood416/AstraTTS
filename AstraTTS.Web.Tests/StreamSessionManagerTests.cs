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

        private static string CreateTestSession(StreamSessionManager manager, string text = "hello")
        {
            return manager.CreateSession(text, null, null, 1.0f, 0.35f, 1.0f, 15, 22, null, null);
        }

        [Fact]
        public async Task TryStartSession_ConcurrentCallers_OnlyOneWins()
        {
            var manager = new StreamSessionManager();
            var sessionId = CreateTestSession(manager);
            using var startGate = new ManualResetEventSlim(false);

            var tasks = Enumerable.Range(0, 16)
                .Select(_ => Task.Run(() =>
                {
                    startGate.Wait();
                    return manager.TryStartSession(sessionId);
                }))
                .ToArray();

            startGate.Set();
            var results = await Task.WhenAll(tasks);
            var winners = results.Where(r => r != null).ToList();

            var winner = Assert.Single(winners);
            Assert.True(winner!.IsStarted);
            Assert.True(winner.IsStreaming);
            Assert.Null(manager.TryStartSession(sessionId));
        }

        [Fact]
        public void TryStartSession_UnknownSession_ReturnsNull()
        {
            var manager = new StreamSessionManager();
            Assert.Null(manager.TryStartSession("does-not-exist"));
        }

        [Fact]
        public void CancelSession_ActiveStream_SignalsCancelWithoutRemovingOrDisposing()
        {
            var manager = new StreamSessionManager();
            var sessionId = CreateTestSession(manager);
            var session = manager.TryStartSession(sessionId)!;
            Assert.True(session.TryGetCancellationToken(out var token));

            Assert.True(manager.CancelSession(sessionId));

            Assert.True(token.IsCancellationRequested);
            Assert.NotNull(manager.GetSession(sessionId));
            Assert.True(session.IsStreaming);
            Assert.False(session.IsCompleted);
            Assert.True(session.TryGetCancellationToken(out var token2));
            Assert.True(token2.IsCancellationRequested);

            manager.RemoveSession(sessionId);
            Assert.Null(manager.GetSession(sessionId));
            Assert.False(session.TryGetCancellationToken(out _));
        }

        [Fact]
        public void CancelSession_Unstarted_RemovesAndDisposes()
        {
            var manager = new StreamSessionManager();
            var sessionId = CreateTestSession(manager);
            var session = manager.GetSession(sessionId)!;

            Assert.True(manager.CancelSession(sessionId));

            Assert.Null(manager.GetSession(sessionId));
            Assert.True(session.IsCompleted);
            Assert.True(session.IsStarted);
            Assert.False(session.TryGetCancellationToken(out _));
            Assert.False(manager.CancelSession(sessionId));
        }

        [Fact]
        public void CleanupOldSessions_SkipsActiveRefreshedSession_AndRemovesCompletedAndStale()
        {
            var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
            var manager = new StreamSessionManager(10, time);

            var activeId = CreateTestSession(manager, "active");
            var active = manager.TryStartSession(activeId)!;

            var completedId = CreateTestSession(manager, "completed");
            var completed = manager.GetSession(completedId)!;
            manager.CompleteSession(completedId);

            var staleId = CreateTestSession(manager, "stale");
            var stale = manager.GetSession(staleId)!;

            time.Advance(TimeSpan.FromMinutes(10));
            manager.TouchSession(activeId);
            time.Advance(TimeSpan.FromMinutes(1));

            var removed = manager.CleanupOldSessions(TimeSpan.FromMinutes(5));

            Assert.Equal(2, removed);
            Assert.NotNull(manager.GetSession(activeId));
            Assert.True(active.IsStreaming);
            Assert.False(active.IsCompleted);
            Assert.Null(manager.GetSession(completedId));
            Assert.False(completed.TryGetCancellationToken(out _));
            Assert.Null(manager.GetSession(staleId));
            Assert.False(stale.TryGetCancellationToken(out _));
        }

        [Fact]
        public void CleanupOldSessions_StaleActiveStream_CancelsAndRemovesWithoutDisposingCts()
        {
            var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
            var manager = new StreamSessionManager(10, time);
            var sessionId = CreateTestSession(manager);
            var session = manager.TryStartSession(sessionId)!;

            time.Advance(TimeSpan.FromMinutes(10));

            var removed = manager.CleanupOldSessions(TimeSpan.FromMinutes(5));

            Assert.Equal(1, removed);
            Assert.Null(manager.GetSession(sessionId));
            Assert.True(session.IsCompleted);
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

            var activeId = CreateTestSession(manager, "active");
            var active = manager.TryStartSession(activeId)!;
            time.Advance(TimeSpan.FromSeconds(1));

            var completedId = CreateTestSession(manager, "completed");
            var completed = manager.GetSession(completedId)!;
            manager.CompleteSession(completedId);
            time.Advance(TimeSpan.FromSeconds(1));

            var oldestUnstartedId = CreateTestSession(manager, "old");
            var oldestUnstarted = manager.GetSession(oldestUnstartedId)!;
            time.Advance(TimeSpan.FromSeconds(1));

            // 达到上限：创建新会话时先淘汰已完成会话。
            var newestId = CreateTestSession(manager, "new");
            Assert.Null(manager.GetSession(completedId));
            Assert.False(completed.TryGetCancellationToken(out _));
            Assert.NotNull(manager.GetSession(activeId));
            Assert.NotNull(manager.GetSession(oldestUnstartedId));
            Assert.NotNull(manager.GetSession(newestId));

            time.Advance(TimeSpan.FromSeconds(1));

            // 已完成已清空：淘汰最久未开始的会话，活跃流保留。
            var newest2Id = CreateTestSession(manager, "new2");
            Assert.Null(manager.GetSession(oldestUnstartedId));
            Assert.False(oldestUnstarted.TryGetCancellationToken(out _));
            Assert.NotNull(manager.GetSession(activeId));
            Assert.NotNull(manager.GetSession(newestId));
            Assert.NotNull(manager.GetSession(newest2Id));
            Assert.True(active.IsStreaming);
        }

        [Fact]
        public void MaxSessions_WhenAllActive_EvictsActiveStreamWithCancelOnly()
        {
            var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
            var manager = new StreamSessionManager(1, time);

            var activeId = CreateTestSession(manager, "active");
            var active = manager.TryStartSession(activeId)!;
            time.Advance(TimeSpan.FromSeconds(1));

            var newId = CreateTestSession(manager, "new");

            Assert.Null(manager.GetSession(activeId));
            Assert.NotNull(manager.GetSession(newId));
            Assert.True(active.IsCompleted);
            Assert.False(active.IsStreaming);
            Assert.True(active.TryGetCancellationToken(out var token));
            Assert.True(token.IsCancellationRequested);

            active.DisposeCancellationTokenSource();
            Assert.False(active.TryGetCancellationToken(out _));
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
            var sessionId = CreateTestSession(manager);
            var session = manager.TryStartSession(sessionId)!;

            manager.CompleteSession(sessionId);

            Assert.True(session.IsCompleted);
            Assert.False(session.IsStreaming);
            Assert.True(session.IsStarted);
        }
    }
}

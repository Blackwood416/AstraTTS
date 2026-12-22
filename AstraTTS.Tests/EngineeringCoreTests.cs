using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using Xunit;

namespace AstraTTS.Tests
{
    public class EngineeringCoreTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            private readonly int _loadDelayMs;
            private readonly bool _failLoad;
            public int LoadCount;
            public int DisposeCount;
            public Action? OnDispose;
            public int SamplingRate => 32000;

            public FakeEngine(int loadDelayMs = 0, bool failLoad = false)
            {
                _loadDelayMs = loadDelayMs;
                _failLoad = failLoad;
            }

            public async Task LoadAsync(TTSConfig config)
            {
                Interlocked.Increment(ref LoadCount);
                if (_loadDelayMs > 0) await Task.Delay(_loadDelayMs);
                if (_failLoad) throw new InvalidOperationException("fake load failure");
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = 32000 });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text, TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new[] { 0.1f };
            }

            public void Dispose()
            {
                Interlocked.Increment(ref DisposeCount);
                OnDispose?.Invoke();
            }
        }

        [Fact]
        public async Task Pool_ConcurrentInitialize_LoadsTemplateOnce_AndLeasesCapacity()
        {
            var config = new TTSConfig { PoolCapacity = 2, ReuseMemory = true };
            var engines = new List<FakeEngine>();
            var pool = new TtsEnginePool(config, _ =>
            {
                var e = new FakeEngine(loadDelayMs: 30);
                lock (engines) engines.Add(e);
                return e;
            });

            try
            {
                await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => pool.InitializeAsync()));
                Assert.Equal(2, engines.Count);
                Assert.Equal(1, engines[0].LoadCount);
                Assert.Equal(0, engines[1].LoadCount);
                Assert.Equal(2, pool.Available);
                Assert.Equal(0, pool.ActiveLeases);

                using var lease1 = await pool.LeaseAsync();
                using var lease2 = await pool.LeaseAsync();
                Assert.Equal(2, pool.ActiveLeases);
                Assert.Equal(0, pool.Available);

                using var cts = new CancellationTokenSource(50);
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => pool.LeaseAsync(cts.Token));
            }
            finally
            {
                pool.Dispose();
            }
        }

        [Fact]
        public async Task Pool_ReuseMemory_Dispose_DisposesSharedCopiesBeforeTemplateOnce()
        {
            var engines = new List<FakeEngine>();
            var disposeOrder = new List<int>();
            var pool = new TtsEnginePool(new TTSConfig { PoolCapacity = 2, ReuseMemory = true }, _ =>
            {
                var e = new FakeEngine();
                lock (engines)
                {
                    int index = engines.Count;
                    engines.Add(e);
                    e.OnDispose = () => { lock (disposeOrder) disposeOrder.Add(index); };
                }
                return e;
            });

            await pool.InitializeAsync();
            Assert.Equal(2, engines.Count);
            Assert.Equal(1, engines[0].LoadCount);
            Assert.Equal(0, engines[1].LoadCount);

            pool.Dispose();
            Assert.Equal(new[] { 1, 0 }, disposeOrder);
            Assert.All(engines, e => Assert.Equal(1, e.DisposeCount));

            pool.Dispose();
            Assert.All(engines, e => Assert.Equal(1, e.DisposeCount));
        }

        [Fact]
        public async Task Pool_LoadFailure_DisposesPartiallyCreatedTemplate()
        {
            var engines = new List<FakeEngine>();
            var pool = new TtsEnginePool(new TTSConfig { PoolCapacity = 1 }, _ =>
            {
                var e = new FakeEngine(failLoad: true);
                engines.Add(e);
                return e;
            });

            await Assert.ThrowsAsync<InvalidOperationException>(() => pool.InitializeAsync());
            Assert.Single(engines);
            Assert.Equal(1, engines[0].LoadCount);
            Assert.Equal(1, engines[0].DisposeCount);
            pool.Dispose();
        }

        [Fact]
        public async Task Pool_DisposeWithOutstandingLease_DefersEngineDisposalUntilReturn()
        {
            FakeEngine? engine = null;
            var pool = new TtsEnginePool(new TTSConfig { PoolCapacity = 1 }, _ =>
            {
                engine = new FakeEngine();
                return engine;
            });

            await pool.InitializeAsync();
            var lease = await pool.LeaseAsync();
            pool.Dispose();

            Assert.NotNull(engine);
            Assert.Equal(0, engine!.DisposeCount);
            await Assert.ThrowsAsync<ObjectDisposedException>(() => pool.LeaseAsync());

            lease.Dispose();
            Assert.Equal(1, engine.DisposeCount);
            Assert.Equal(0, pool.ActiveLeases);
            lease.Dispose(); // idempotent
            Assert.Equal(1, engine.DisposeCount);
        }

        [Fact]
        public void Config_YamlSave_DoesNotSerializeDerivedPaths()
        {
            string temp = Path.Combine(Path.GetTempPath(), $"astratts_cfg_{Guid.NewGuid():N}.yaml");
            try
            {
                var cfg = new TTSConfig { ResourcesDir = "./resources", DefaultAvatarId = "default" };
                cfg.Save(temp);
                string yaml = File.ReadAllText(temp);
                Assert.Contains("ResourcesDir", yaml);
                Assert.DoesNotContain("SharedDir:", yaml);
                Assert.DoesNotContain("ModelsV1Dir:", yaml);
                Assert.DoesNotContain("ModelsV2Dir:", yaml);
                Assert.DoesNotContain("G2PModelsDir:", yaml);
                Assert.DoesNotContain("AvatarsDir:", yaml);
            }
            finally
            {
                if (File.Exists(temp)) File.Delete(temp);
            }
        }

        [Fact]
        public void InferenceStats_CloneIsIndependentSnapshot()
        {
            var stats = new InferenceStats { GptSteps = 3, TotalMs = 100, AudioSamples = 16000, SampleRate = 32000 };
            var snapshot = stats.Clone();
            stats.Reset();
            Assert.Equal(0, stats.GptSteps);
            Assert.Equal(3, snapshot.GptSteps);
            Assert.Equal(100, snapshot.TotalMs);
            Assert.Equal(0.5, snapshot.AudioSeconds, 3);
        }
    }
}

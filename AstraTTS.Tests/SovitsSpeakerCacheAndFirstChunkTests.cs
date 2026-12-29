using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    public class SovitsSpeakerCacheAndFirstChunkTests : IDisposable
    {
        private readonly string _tempDir;

        public SovitsSpeakerCacheAndFirstChunkTests()
        {
            _tempDir = Path.Combine(Path.GetTempPath(), "astratts_speaker_cache_tests_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(_tempDir);
        }

        public void Dispose()
        {
            try { Directory.Delete(_tempDir, recursive: true); } catch { }
        }

        private static float[] RandomArray(int len, int seed)
        {
            var rng = new Random(seed);
            var arr = new float[len];
            for (int i = 0; i < len; i++)
                arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return arr;
        }

        private static (float[] Spec, int Len, float[]? SvEmb) MakeSpeaker(int seed, int refLen = 6, bool withSv = true)
        {
            var spec = RandomArray(1025 * refLen, seed);
            var sv = withSv ? RandomArray(20480, seed + 1000) : null;
            return (spec, refLen, sv);
        }

        // ------------------------------------------------------------------
        // 1. SpeakerGeCacheKey & SpeakerGeCache unit tests
        // ------------------------------------------------------------------

        [Fact]
        public void SpeakerGeCacheKey_DistinguishesContentLengthAndSvPresence_IgnoresUnusedSpecChannels()
        {
            var (specA, lenA, svA) = MakeSpeaker(10, refLen: 5, withSv: true);
            var specCopy = (float[])specA.Clone();
            var svCopy = (float[])svA!.Clone();

            var k1 = SpeakerGeCacheKey.Compute(specA, lenA, svA);
            var k2 = SpeakerGeCacheKey.Compute(specCopy, lenA, svCopy);
            Assert.Equal(k1, k2);

            // Mutating unused channels [704..1024] must not change the key.
            var specUnusedModified = (float[])specA.Clone();
            specUnusedModified[704 * lenA] += 123.45f;
            specUnusedModified[1024 * lenA + (lenA - 1)] -= 99.0f;
            Assert.Equal(k1, SpeakerGeCacheKey.Compute(specUnusedModified, lenA, svA));

            // Mutating any active channel [0..703] must change the key.
            var specActiveModified = (float[])specA.Clone();
            specActiveModified[703 * lenA + (lenA - 1)] += 1e-4f;
            Assert.NotEqual(k1, SpeakerGeCacheKey.Compute(specActiveModified, lenA, svA));

            // Mutating any svEmb element must change the key.
            var svModified = (float[])svA.Clone();
            svModified[20479] += 1e-4f;
            Assert.NotEqual(k1, SpeakerGeCacheKey.Compute(specA, lenA, svModified));

            // Toggling svEmb presence must change the key.
            Assert.NotEqual(k1, SpeakerGeCacheKey.Compute(specA, lenA, null));

            // Different referSpecLen must change the key.
            var specShorter = RandomArray(1025 * 4, 10);
            Assert.NotEqual(k1, SpeakerGeCacheKey.Compute(specShorter, 4, svA));
        }

        [Fact]
        public void SpeakerGeCache_LruHitsEvictionAndDefensiveCopyIsolation()
        {
            var cache = new SpeakerGeCache(capacity: 2);
            var s1 = MakeSpeaker(101);
            var s2 = MakeSpeaker(102);
            var s3 = MakeSpeaker(103);
            var k1 = SpeakerGeCacheKey.Compute(s1.Spec, s1.Len, s1.SvEmb);
            var k2 = SpeakerGeCacheKey.Compute(s2.Spec, s2.Len, s2.SvEmb);
            var k3 = SpeakerGeCacheKey.Compute(s3.Spec, s3.Len, s3.SvEmb);

            int computeCalls = 0;
            (float[] Ge, float[] Ge512) ComputeFor(float tag)
            {
                computeCalls++;
                return (new float[] { tag, tag + 1f }, new float[] { tag + 2f });
            }

            // Miss k1 and k2.
            var r1 = cache.GetOrAdd(k1, () => ComputeFor(1f));
            var r2 = cache.GetOrAdd(k2, () => ComputeFor(2f));
            Assert.Equal(2, computeCalls);
            Assert.Equal(2, cache.Count);
            Assert.Equal(0, cache.Hits);
            Assert.Equal(2, cache.Misses);
            Assert.Equal(0, cache.Evictions);

            // Mutate returned arrays in place; cached copy must stay intact.
            r1.Ge[0] = -999f;
            r1.Ge512[0] = -888f;

            // Hit k1 (promotes k1 to MRU; k2 becomes LRU).
            var r1Hit = cache.GetOrAdd(k1, () => ComputeFor(111f));
            Assert.Equal(2, computeCalls);
            Assert.Equal(1f, r1Hit.Ge[0]);
            Assert.Equal(3f, r1Hit.Ge512[0]);
            Assert.Equal(1, cache.Hits);

            // Insert k3 => evicts LRU (k2), keeps k1 and k3.
            var r3 = cache.GetOrAdd(k3, () => ComputeFor(3f));
            Assert.Equal(3, computeCalls);
            Assert.Equal(2, cache.Count);
            Assert.Equal(1, cache.Evictions);
            Assert.Equal(3f, r3.Ge[0]);

            // k1 is still cached (hit).
            var r1Still = cache.GetOrAdd(k1, () => ComputeFor(999f));
            Assert.Equal(3, computeCalls);
            Assert.Equal(1f, r1Still.Ge[0]);
            Assert.Equal(2, cache.Hits);

            // k2 was evicted (miss).
            var r2Recomputed = cache.GetOrAdd(k2, () => ComputeFor(20f));
            Assert.Equal(4, computeCalls);
            Assert.Equal(20f, r2Recomputed.Ge[0]);
            Assert.Equal(2, cache.Evictions);
            Assert.Equal(2, cache.Count);
        }

        [Fact]
        public void SpeakerGeCache_CapacityConfigurationAndZeroDisablesCache()
        {
            Assert.Equal(SpeakerGeCache.DefaultCapacity, SpeakerGeCache.ResolveCapacity(null, envOverride: ""));
            Assert.Equal(SpeakerGeCache.DefaultCapacity, SpeakerGeCache.ResolveCapacity(null, envOverride: "invalid"));
            Assert.Equal(SpeakerGeCache.DefaultCapacity, SpeakerGeCache.ResolveCapacity(null, envOverride: "-5"));
            Assert.Equal(8, SpeakerGeCache.ResolveCapacity(null, envOverride: "8"));
            Assert.Equal(0, SpeakerGeCache.ResolveCapacity(null, envOverride: "0"));
            Assert.Equal(4, SpeakerGeCache.ResolveCapacity(4, envOverride: "8"));
            Assert.Throws<ArgumentOutOfRangeException>(() => SpeakerGeCache.ResolveCapacity(-1));
            Assert.Throws<ArgumentOutOfRangeException>(() => new SpeakerGeCache(-1));

            var disabled = new SpeakerGeCache(capacity: 0);
            var s = MakeSpeaker(201);
            var k = SpeakerGeCacheKey.Compute(s.Spec, s.Len, s.SvEmb);
            int calls = 0;
            disabled.GetOrAdd(k, () => { calls++; return (new float[] { 1f }, new float[] { 2f }); });
            disabled.GetOrAdd(k, () => { calls++; return (new float[] { 1f }, new float[] { 2f }); });
            Assert.Equal(2, calls);
            Assert.Equal(0, disabled.Count);
            Assert.Equal(0, disabled.Hits);
            Assert.Equal(2, disabled.Misses);
        }

        [Fact]
        public async Task SpeakerGeCache_ConcurrentInterleavedRequests_AreThreadSafeAndBounded()
        {
            const int capacity = 4;
            const int speakerCount = 8;
            var cache = new SpeakerGeCache(capacity);
            var keys = Enumerable.Range(0, speakerCount)
                .Select(i =>
                {
                    var s = MakeSpeaker(300 + i, refLen: 4 + (i % 3), withSv: (i % 2) == 0);
                    return SpeakerGeCacheKey.Compute(s.Spec, s.Len, s.SvEmb);
                })
                .ToArray();

            var exceptions = new ConcurrentQueue<Exception>();
            var tasks = Enumerable.Range(0, 8).Select(worker => Task.Run(() =>
            {
                try
                {
                    var rng = new Random(1000 + worker);
                    for (int iter = 0; iter < 200; iter++)
                    {
                        int idx = rng.Next(speakerCount);
                        var (ge, ge512) = cache.GetOrAdd(keys[idx], () =>
                        {
                            var g = new float[16];
                            var g512 = new float[8];
                            Array.Fill(g, idx + 0.5f);
                            Array.Fill(g512, idx + 0.25f);
                            return (g, g512);
                        });
                        Assert.Equal(idx + 0.5f, ge[0]);
                        Assert.Equal(idx + 0.25f, ge512[0]);
                        // Mutate returned copy to verify no shared mutation races.
                        ge[0] = -1f;
                        ge512[0] = -1f;
                        Assert.InRange(cache.Count, 0, capacity);
                    }
                }
                catch (Exception ex)
                {
                    exceptions.Enqueue(ex);
                }
            })).ToArray();

            await Task.WhenAll(tasks);
            Assert.Empty(exceptions);
            Assert.InRange(cache.Count, 1, capacity);
            Assert.True(cache.Hits > 0);
            Assert.True(cache.Evictions > 0);
        }

        // ------------------------------------------------------------------
        // 2. SafetensorsSovits integration tests (CPU LRU speaker cache)
        // ------------------------------------------------------------------

        [Fact]
        public void SafetensorsSovits_InterleavedSpeakers_HitCacheAndEvictAtCapacity()
        {
            string path = SyntheticSafetensorsBuilder.WriteSovits(_tempDir, seed: 410);
            try
            {
                var sovits = SafetensorsSovits.Load(path, blasThreads: 2, speakerCacheCapacity: 2);
                Assert.Equal(2, sovits.SpeakerCache.Capacity);

                long[] codes = [1, 3, 5];
                long[] textSeq = [2, 4, 6];
                var spkA = MakeSpeaker(411, refLen: 4, withSv: true);
                var spkB = MakeSpeaker(412, refLen: 5, withSv: false);
                var spkC = MakeSpeaker(413, refLen: 4, withSv: true);

                // Cold Synthesize for Speaker A -> miss.
                var audioA1 = sovits.Synthesize(codes, textSeq, spkA.Spec, spkA.Len, spkA.SvEmb, noiseScale: 0f);
                Assert.Equal(1, sovits.SpeakerCache.Misses);
                Assert.Equal(0, sovits.SpeakerCache.Hits);
                Assert.Equal(1, sovits.SpeakerCache.Count);

                // Cold CreateStream for Speaker B -> miss.
                using (var streamB1 = sovits.CreateStream(textSeq, spkB.Spec, spkB.Len, spkB.SvEmb, noiseScale: 0f))
                {
                    var outB1 = streamB1.Push(codes, isFinal: true);
                    Assert.Equal(codes.Length * 1280, outB1.Length);
                }
                Assert.Equal(2, sovits.SpeakerCache.Misses);
                Assert.Equal(0, sovits.SpeakerCache.Hits);
                Assert.Equal(2, sovits.SpeakerCache.Count);

                // Interleaved warm CreateStream + Synthesize for Speaker A -> zero recomputation (2 hits).
                using (var streamA = sovits.CreateStream(textSeq, spkA.Spec, spkA.Len, spkA.SvEmb, noiseScale: 0f))
                {
                    var outA = streamA.Push(codes, isFinal: true);
                    Assert.Equal(codes.Length * 1280, outA.Length);
                }
                var audioA2 = sovits.Synthesize(codes, textSeq, spkA.Spec, spkA.Len, spkA.SvEmb, noiseScale: 0f);
                Assert.Equal(audioA1, audioA2);
                Assert.Equal(2, sovits.SpeakerCache.Misses);
                Assert.Equal(2, sovits.SpeakerCache.Hits);

                // Speaker C exceeds capacity=2 -> evicts LRU (Speaker B), keeps A and C.
                using (var streamC = sovits.CreateStream(textSeq, spkC.Spec, spkC.Len, spkC.SvEmb, noiseScale: 0f))
                {
                    var outC = streamC.Push(codes, isFinal: true);
                    Assert.Equal(codes.Length * 1280, outC.Length);
                }
                Assert.Equal(3, sovits.SpeakerCache.Misses);
                Assert.Equal(1, sovits.SpeakerCache.Evictions);
                Assert.Equal(2, sovits.SpeakerCache.Count);

                // Speaker A is still hot (hit).
                using (var streamA2 = sovits.CreateStream(textSeq, spkA.Spec, spkA.Len, spkA.SvEmb, noiseScale: 0f))
                {
                    Assert.NotNull(streamA2);
                }
                Assert.Equal(3, sovits.SpeakerCache.Misses);
                Assert.Equal(3, sovits.SpeakerCache.Hits);

                // Speaker B was evicted (miss + eviction of C).
                using (var streamB2 = sovits.CreateStream(textSeq, spkB.Spec, spkB.Len, spkB.SvEmb, noiseScale: 0f))
                {
                    Assert.NotNull(streamB2);
                }
                Assert.Equal(4, sovits.SpeakerCache.Misses);
                Assert.Equal(2, sovits.SpeakerCache.Evictions);
                Assert.Equal(2, sovits.SpeakerCache.Count);
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [Fact]
        public async Task SafetensorsSovits_ConcurrentInterleavedStreams_ZeroRecomputeAfterWarmup()
        {
            string path = SyntheticSafetensorsBuilder.WriteSovits(_tempDir, seed: 420);
            try
            {
                var sovits = SafetensorsSovits.Load(path, blasThreads: 2, speakerCacheCapacity: 4);
                long[] textSeq = [2, 4, 6];
                var speakers = new[]
                {
                    MakeSpeaker(421, refLen: 4, withSv: true),
                    MakeSpeaker(422, refLen: 4, withSv: false),
                    MakeSpeaker(423, refLen: 5, withSv: true),
                };

                // Warm up all 3 speakers once.
                foreach (var spk in speakers)
                {
                    using var warm = sovits.CreateStream(textSeq, spk.Spec, spk.Len, spk.SvEmb, noiseScale: 0f);
                }
                Assert.Equal(3, sovits.SpeakerCache.Misses);
                Assert.Equal(0, sovits.SpeakerCache.Hits);

                // Concurrently create interleaved streams across the 3 cached speakers.
                var tasks = Enumerable.Range(0, 6).Select(worker => Task.Run(() =>
                {
                    for (int i = 0; i < 6; i++)
                    {
                        var spk = speakers[(worker + i) % speakers.Length];
                        using var stream = sovits.CreateStream(textSeq, spk.Spec, spk.Len, spk.SvEmb, noiseScale: 0f);
                        var pcm = stream.Push(new long[] { 1, 2 }, isFinal: true);
                        Assert.Equal(2 * 1280, pcm.Length);
                    }
                })).ToArray();

                await Task.WhenAll(tasks);

                Assert.Equal(3, sovits.SpeakerCache.Misses);
                Assert.Equal(36, sovits.SpeakerCache.Hits);
                Assert.Equal(0, sovits.SpeakerCache.Evictions);
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        // ------------------------------------------------------------------
        // 3. InferenceEngineV2 first-chunk threshold & synchronous Chunk 1 tests
        // ------------------------------------------------------------------

        [Fact]
        public void ResolveSovitsFirstChunk_UsesTunedDefaultAndHonorsEnvOverride()
        {
            Assert.Equal(16, InferenceEngineV2.DefaultSovitsFirstChunk);
            Assert.Equal(16, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 24, envOverride: null));
            Assert.Equal(16, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 24, envOverride: ""));
            Assert.Equal(16, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 24, envOverride: "0"));
            Assert.Equal(16, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 24, envOverride: "-4"));
            Assert.Equal(16, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 24, envOverride: "abc"));

            // Clamped when chunkSize < default.
            Assert.Equal(10, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 10, envOverride: null));

            // Explicit ASTRATTS_V2_FIRST_CHUNK override.
            Assert.Equal(24, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 24, envOverride: "24"));
            Assert.Equal(12, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 24, envOverride: "12"));
            Assert.Equal(20, InferenceEngineV2.ResolveSovitsFirstChunk(chunkSize: 20, envOverride: "24"));
        }

        [Fact]
        public async Task InferStream_DefaultFirstChunkIs16_AndChunk1RunsSynchronouslyWithFullThreads()
        {
            string? prevFirstChunk = Environment.GetEnvironmentVariable("ASTRATTS_V2_FIRST_CHUNK");
            Environment.SetEnvironmentVariable("ASTRATTS_V2_FIRST_CHUNK", null);
            try
            {
                using var engine = new InferenceEngineV2();
                var encoder = new FakeGptEncoder();
                var step = new FakeGptStep(totalTokensBeforeEos: 55);
                var sovits = new RecordingThreadedSovits();

                SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
                SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
                SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);
                SetPrivateField(engine, "_config", new TTSConfig { StreamPipeline = true });

                var refPhones = new long[] { 1, 2 };
                var tgtPhones = new long[] { 3, 4 };
                var refBert = new float[1024, 2];
                var tgtBert = new float[1024, 2];
                var prompts = new long[] { 5, 6 };
                var referSpec = new float[1025, 4];
                var opts = new TtsOptions { StreamingChunkSize = 24, MaxRetries = 1 };

                int callerThreadId = Environment.CurrentManagedThreadId;
                var emitted = new List<float[]>();
                await foreach (var chunk in engine.InferStream(
                    refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, svEmb: null,
                    options: opts, chunkSize: 24, cancellationToken: CancellationToken.None))
                {
                    emitted.Add(chunk);
                }

                Assert.True(sovits.PushRecords.Count >= 3, $"Expected at least 3 chunks, got {sovits.PushRecords.Count}");

                // Chunk 1: 16 tokens, full threads (MaxThreads == 0), executed synchronously before next GPT step.
                var first = sovits.PushRecords[0];
                Assert.Equal(16, first.CodeCount);
                Assert.Equal(0, first.MaxThreadsAtPush);
                Assert.False(first.IsFinal);
                Assert.Equal(callerThreadId, first.ThreadId);

                // Chunk 2: also 16 tokens (sovitsLocalCalls == 1), runs overlapped with capped threads.
                var second = sovits.PushRecords[1];
                Assert.Equal(16, second.CodeCount);
                Assert.False(second.IsFinal);

                // Chunk 3+: 24 tokens (full chunkSize) or final tail.
                Assert.Equal(24, sovits.PushRecords[2].CodeCount);
                Assert.Equal(56, sovits.PushRecords.Sum(r => r.CodeCount));
                Assert.NotEmpty(emitted);
            }
            finally
            {
                Environment.SetEnvironmentVariable("ASTRATTS_V2_FIRST_CHUNK", prevFirstChunk);
            }
        }

        private static void SetPrivateField(object target, string fieldName, object? value)
        {
            var fi = target.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(fi);
            fi!.SetValue(target, value);
        }

        private sealed class FakeGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "Fake";
            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeatures)
            {
                return new GptEncoderOutput
                {
                    TopkValues = new float[] { 10f },
                    TopkIndices = new long[] { 42L },
                    KCache = new float[24 * 1024 * 512],
                    VCache = new float[24 * 1024 * 512],
                    XLen = new long[] { phonemeIds.Length },
                    YLen = new long[] { prompts.Length }
                };
            }
        }

        private sealed class FakeGptStep : IGptStep
        {
            private readonly int _totalTokensBeforeEos;
            private int _calls;

            public FakeGptStep(int totalTokensBeforeEos) => _totalTokensBeforeEos = totalTokensBeforeEos;
            public string ComputeBackend => "Fake";

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
            {
                int c = Interlocked.Increment(ref _calls);
                long next = c <= _totalTokensBeforeEos ? 42L : 1024L;
                return new GptStepOutput
                {
                    TopkValues = new float[] { 10f },
                    TopkIndices = new long[] { next },
                    KNew = new float[24 * 512],
                    VNew = new float[24 * 512],
                    WriteIdx = xLen + yLen + idx
                };
            }
        }

        private sealed record PushRecord(int CodeCount, bool IsFinal, int MaxThreadsAtPush, int ThreadId);

        private sealed class RecordingThreadedSovits : ISovits
        {
            public string ComputeBackend => "Fake";
            public List<PushRecord> PushRecords { get; } = new();
            private readonly object _recLock = new();

            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => new float[codes.Length * 1280];

            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => new StreamImpl(this);

            private sealed class StreamImpl : IThreadedVitsStream
            {
                private readonly RecordingThreadedSovits _owner;
                public int MaxThreads { get; set; }
                public StreamImpl(RecordingThreadedSovits owner) => _owner = owner;

                public float[] Push(long[] newCodes, bool isFinal) => Push(newCodes, isFinal, CancellationToken.None);

                public float[] Push(long[] newCodes, bool isFinal, CancellationToken cancellationToken)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    lock (_owner._recLock)
                    {
                        _owner.PushRecords.Add(new PushRecord(newCodes.Length, isFinal, MaxThreads, Environment.CurrentManagedThreadId));
                    }
                    return new float[Math.Max(160, newCodes.Length * 160)];
                }

                public void Dispose() { }
            }
        }
    }
}

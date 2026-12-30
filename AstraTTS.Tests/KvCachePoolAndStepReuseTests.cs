using System;
using System.Collections.Generic;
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
    [Collection("SyntheticSafetensors")]
    public class KvCachePoolAndStepReuseTests
    {
        private const int Layers = 24;
        private const int CacheSeq = 1024;
        private const int Hidden = 512;
        private const int Ffn = 2048;
        private const int KvCacheLen = Layers * CacheSeq * Hidden;
        private const int StepSliceLen = Layers * Hidden;

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Missing private field {name}");
            field.SetValue(target, value);
        }

        private static T GetPrivateField<T>(object target, string name)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Missing private field {name}");
            return (T)field.GetValue(target)!;
        }

        private static float[] FillRandomFloat(int length, int seed, float scale = 0.05f)
        {
            var rng = new Random(seed);
            var arr = new float[length];
            for (int i = 0; i < length; i++)
                arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
            return arr;
        }

        private static sbyte[] FillRandomInt8(int length, int seed)
        {
            var rng = new Random(seed);
            var arr = new sbyte[length];
            for (int i = 0; i < length; i++)
                arr[i] = (sbyte)rng.Next(-64, 65);
            return arr;
        }

        // ============================================================
        // 1. KvCacheBufferPool bounding, reuse, concurrency, Dispose & SharedModelResources
        // ============================================================

        [Fact]
        public void KvCacheBufferPool_BoundsCapacity_ReusesBuffers_AndRejectsWrongLengths()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 2, arrayLength: 256);
            Assert.Equal(2, pool.MaxRetained);
            Assert.Equal(256, pool.ArrayLength);
            Assert.Equal(0, pool.Count);

            var a = pool.Rent();
            var b = pool.Rent();
            var c = pool.Rent();
            Assert.Equal(256, a.Length);
            Assert.Equal(256, b.Length);
            Assert.Equal(256, c.Length);

            pool.Return(null);
            pool.Return(new float[128]);
            pool.Return(new float[512]);
            Assert.Equal(0, pool.Count);

            pool.Return(a);
            pool.Return(b);
            pool.Return(c); // exceeds maxRetained=2, must be dropped
            Assert.Equal(2, pool.Count);

            var r1 = pool.Rent();
            var r2 = pool.Rent();
            Assert.Equal(0, pool.Count);
            Assert.Same(b, r1);
            Assert.Same(a, r2);
            Assert.NotSame(c, r1);
            Assert.NotSame(c, r2);
        }

        [Fact]
        public async Task KvCacheBufferPool_ConcurrentRentReturn_RespectsBound()
        {
            const int maxRetained = 4;
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained, arrayLength: 128);

            var tasks = Enumerable.Range(0, 8).Select(_ => Task.Run(() =>
            {
                for (int i = 0; i < 300; i++)
                {
                    var k = pool.Rent();
                    var v = pool.Rent();
                    Assert.Equal(128, k.Length);
                    Assert.Equal(128, v.Length);
                    pool.Return(k);
                    pool.Return(v);
                    Assert.True(pool.Count <= maxRetained, $"Pool count {pool.Count} exceeded bound {maxRetained}");
                }
            })).ToArray();

            await Task.WhenAll(tasks);
            Assert.True(pool.Count <= maxRetained);
        }

        [Fact]
        public void KvCacheBufferPool_DisposeClearsRetainedBuffers_AndPreventsFutureRetention()
        {
            var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: 64);
            var b1 = pool.Rent();
            var b2 = pool.Rent();
            pool.Return(b1);
            pool.Return(b2);
            Assert.Equal(2, pool.Count);

            pool.Dispose();
            Assert.Equal(0, pool.Count);

            // Idempotent double-dispose and post-dispose returns must not retain anything.
            pool.Dispose();
            pool.Return(b1);
            Assert.Equal(0, pool.Count);
        }

        [Fact]
        public void KvCacheBufferPool_Trim_ReleasesIdleArrays_AndDoesNotBreakActiveRetries()
        {
            const int arrayLen = 128;
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: arrayLen);

            var a = pool.Rent();
            var b = pool.Rent();
            var c = pool.Rent();
            pool.Return(a);
            pool.Return(b);
            pool.Return(c);

            Assert.Equal(3, pool.Count);
            Assert.Equal(3L * arrayLen * sizeof(float), pool.RetainedBytes);

            // Partial trim keeps 1 idle buffer.
            Assert.Equal(2, pool.Trim(keepCount: 1));
            Assert.Equal(1, pool.Count);
            Assert.Equal(1L * arrayLen * sizeof(float), pool.RetainedBytes);

            // Simulate an active retry loop (maxRetries > 1) holding rented working + pristine K/V arrays
            // while an idle trim runs concurrently.
            var kWork = pool.Rent();
            var vWork = pool.Rent();
            var kPristine = new float[arrayLen];
            var vPristine = new float[arrayLen];
            Array.Fill(kPristine, 1.25f);
            Array.Fill(vPristine, -2.5f);
            Array.Copy(kPristine, kWork, arrayLen);
            Array.Copy(vPristine, vWork, arrayLen);

            // Return an unrelated idle buffer, then trim pool to 0 while retry is in flight.
            var idle = pool.Rent();
            pool.Return(idle);
            Assert.Equal(1, pool.Count);
            Assert.Equal(1, pool.Trim(0));
            Assert.Equal(0, pool.Count);
            Assert.Equal(0L, pool.RetainedBytes);

            // Retry attempt 2 restores from pristine buffers and completes cleanly, then returns working buffers to pool.
            Array.Fill(kWork, 99f);
            Array.Fill(vWork, -99f);
            Array.Copy(kPristine, kWork, arrayLen);
            Array.Copy(vPristine, vWork, arrayLen);
            Assert.All(kWork, v => Assert.Equal(1.25f, v));
            Assert.All(vWork, v => Assert.Equal(-2.5f, v));

            pool.Return(kWork);
            pool.Return(vWork);
            Assert.Equal(2, pool.Count);
            Assert.Equal(2L * arrayLen * sizeof(float), pool.RetainedBytes);
        }

        [Fact]
        public void SharedModelResources_AndShareModelsFrom_ShareAndDisposeKvCachePoolOnce()
        {
            var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: 64);
            var b1 = pool.Rent();
            var b2 = pool.Rent();
            pool.Return(b1);
            pool.Return(b2);
            Assert.Equal(2, pool.Count);

            var template = new InferenceEngineV2();
            SetPrivateField(template, "_kvCachePool", pool);
            SetPrivateField(template, "_sharedResources", new InferenceEngineV2.SharedModelResources(pool));

            var follower = new InferenceEngineV2();
            follower.ShareModelsFrom(template);

            Assert.Same(pool, GetPrivateField<InferenceEngineV2.KvCacheBufferPool?>(follower, "_kvCachePool"));

            // Disposing template keeps pool alive while follower still holds a reference.
            template.Dispose();
            Assert.Equal(2, pool.Count);

            // Disposing follower releases the last reference and clears the pool.
            follower.Dispose();
            Assert.Equal(0, pool.Count);
        }

        // ============================================================
        // 2. GPT_KV_NativeSlotCache double-dispose, ownership, and step slice reuse
        // ============================================================

        private sealed class RecordingGptStep : IGptStep
        {
            public string ComputeBackend => "fake";
            public List<(float[]? KNewDest, float[]? VNewDest, float[]? LogitsDest)> Calls { get; } = new();
            public int ThrowOnCall { get; set; } = -1;
            public Func<int, long>? NextTokenSelector { get; set; }
            public Action? OnStep { get; set; }
            private int _callIndex;
            private int _activeSessions;
            private int _beginCount;
            private int _endCount;
            private int _pauseCount;
            private int _resumeCount;

            public int ActiveSessions => Volatile.Read(ref _activeSessions);
            public int BeginCount => Volatile.Read(ref _beginCount);
            public int EndCount => Volatile.Read(ref _endCount);
            public int PauseCount => Volatile.Read(ref _pauseCount);
            public int ResumeCount => Volatile.Read(ref _resumeCount);

            public void BeginDecodeSession()
            {
                Interlocked.Increment(ref _beginCount);
                Interlocked.Increment(ref _activeSessions);
            }

            public void EndDecodeSession()
            {
                Interlocked.Increment(ref _endCount);
                Interlocked.Decrement(ref _activeSessions);
            }

            public void PauseDecodeSession()
            {
                Interlocked.Increment(ref _pauseCount);
                Interlocked.Decrement(ref _activeSessions);
            }

            public void ResumeDecodeSession()
            {
                Interlocked.Increment(ref _resumeCount);
                Interlocked.Increment(ref _activeSessions);
            }

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
                => Step(token, kCache, vCache, xLen, yLen, idx, null, null, null, default, BatchPriority.Normal);

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
                float[]? kNewDest, float[]? vNewDest)
                => Step(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest, null, default, BatchPriority.Normal);

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
                float[]? kNewDest, float[]? vNewDest, float[]? logitsDest,
                CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal,
                bool computeTopK = true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                OnStep?.Invoke();
                int call = Interlocked.Increment(ref _callIndex);
                Calls.Add((kNewDest, vNewDest, logitsDest));
                if (ThrowOnCall == call)
                    throw new InvalidOperationException("simulated step failure");

                long nextTok = NextTokenSelector?.Invoke(call) ?? 1024;
                var topkVals = new float[50];
                var topkIdx = new long[50];
                topkVals[0] = 100f;
                topkIdx[0] = nextTok;
                for (int i = 1; i < 50; i++)
                {
                    topkVals[i] = -100f;
                    topkIdx[i] = i;
                }

                var kNew = kNewDest ?? new float[StepSliceLen];
                var vNew = vNewDest ?? new float[StepSliceLen];
                if (logitsDest != null)
                {
                    Array.Fill(logitsDest, -100f);
                    if ((ulong)nextTok < (ulong)logitsDest.Length)
                        logitsDest[nextTok] = 100f;
                }
                return new GptStepOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KNew = kNew,
                    VNew = vNew,
                    WriteIdx = xLen + yLen + idx,
                    Logits = logitsDest,
                };
            }
        }

        private sealed class RecordingGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";
            public int EncodeWithDestCalls { get; private set; }
            public int EncodeWithoutDestCalls { get; private set; }
            public float[]? LastKDest { get; private set; }
            public float[]? LastVDest { get; private set; }
            public bool ThrowInEncode { get; set; }
            public Action? OnAfterEncode { get; set; }

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
            {
                EncodeWithoutDestCalls++;
                if (ThrowInEncode) throw new InvalidOperationException("simulated encoder failure");
                int rows = Math.Max(CacheSeq, phonemeIds.Length + prompts.Length);
                var result = MakeOutput(phonemeIds.Length, prompts.Length, new float[Layers * rows * Hidden], new float[Layers * rows * Hidden]);
                OnAfterEncode?.Invoke();
                return result;
            }

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
                float[]? kCacheDest, float[]? vCacheDest)
            {
                EncodeWithDestCalls++;
                LastKDest = kCacheDest;
                LastVDest = vCacheDest;
                if (ThrowInEncode) throw new InvalidOperationException("simulated encoder failure");
                int rows = Math.Max(CacheSeq, phonemeIds.Length + prompts.Length);
                var k = kCacheDest ?? new float[Layers * rows * Hidden];
                var v = vCacheDest ?? new float[Layers * rows * Hidden];
                var result = MakeOutput(phonemeIds.Length, prompts.Length, k, v);
                OnAfterEncode?.Invoke();
                return result;
            }

            private static GptEncoderOutput MakeOutput(int xLen, int yLen, float[] k, float[] v)
            {
                var topkVals = new float[50];
                var topkIdx = new long[50];
                topkVals[0] = 100f;
                topkIdx[0] = 7;
                for (int i = 1; i < 50; i++)
                {
                    topkVals[i] = -100f;
                    topkIdx[i] = i;
                }
                return new GptEncoderOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KCache = k,
                    VCache = v,
                    XLen = new[] { (long)xLen },
                    YLen = new[] { (long)yLen },
                };
            }
        }

        private sealed class FakeSovits : ISovits
        {
            public Action<long[], bool>? OnPush { get; set; }
            public string ComputeBackend => "fake";
            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => Array.Empty<float>();
            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => new FakeVitsStream(OnPush);

            private sealed class FakeVitsStream : IVitsStream
            {
                private readonly Action<long[], bool>? _onPush;
                public FakeVitsStream(Action<long[], bool>? onPush) => _onPush = onPush;
                public float[] Push(long[] newCodes, bool isFinal)
                {
                    _onPush?.Invoke(newCodes, isFinal);
                    return new float[160];
                }
                public void Dispose() { }
            }
        }

        [Fact]
        public void GptKvNativeSlotCache_DoubleDispose_ReturnsBuffersOnce_AndReusesStepSlices()
        {
            // Use a compact shape [2, 1, 8, 4] so this test allocates only 64 floats per buffer.
            var shape = new[] { 2, 1, 8, 4 };
            int bufLen = 2 * 1 * 8 * 4;
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: bufLen);
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_kvCacheShape", shape);
            SetPrivateField(engine, "_kvCachePool", pool);

            var fakeStep = new RecordingGptStep();
            var k = pool.Rent();
            var v = pool.Rent();

            var cache = new InferenceEngineV2.GPT_KV_NativeSlotCache(engine, fakeStep, k, v, ownsBuffers: true);
            cache.Step(1, new[] { 2L }, new[] { 2L }, 0);
            cache.Step(2, new[] { 2L }, new[] { 2L }, 1);

            Assert.Equal(2, fakeStep.Calls.Count);
            Assert.NotNull(fakeStep.Calls[0].KNewDest);
            Assert.NotNull(fakeStep.Calls[0].VNewDest);
            Assert.NotNull(fakeStep.Calls[0].LogitsDest);
            Assert.Same(fakeStep.Calls[0].KNewDest, fakeStep.Calls[1].KNewDest);
            Assert.Same(fakeStep.Calls[0].VNewDest, fakeStep.Calls[1].VNewDest);
            Assert.Same(fakeStep.Calls[0].LogitsDest, fakeStep.Calls[1].LogitsDest);
            Assert.Equal(2 * 4, fakeStep.Calls[0].KNewDest!.Length);
            Assert.Equal(1025, fakeStep.Calls[0].LogitsDest!.Length);

            // Concurrent + repeated Dispose must return each buffer exactly once.
            Parallel.For(0, 8, _ => cache.Dispose());
            cache.Dispose();

            Assert.Equal(2, pool.Count);
            var r1 = pool.Rent();
            var r2 = pool.Rent();
            Assert.NotSame(r1, r2);
            Assert.True((ReferenceEquals(r1, k) && ReferenceEquals(r2, v)) ||
                        (ReferenceEquals(r1, v) && ReferenceEquals(r2, k)));
        }

        [Fact]
        public void GptKvNativeSlotCache_NonOwningDispose_DoesNotReturnBuffersToPool()
        {
            var shape = new[] { 2, 1, 8, 4 };
            int bufLen = 2 * 1 * 8 * 4;
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: bufLen);
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_kvCacheShape", shape);
            SetPrivateField(engine, "_kvCachePool", pool);

            var fakeStep = new RecordingGptStep();
            var k = pool.Rent();
            var v = pool.Rent();

            using (var cache = new InferenceEngineV2.GPT_KV_NativeSlotCache(engine, fakeStep, k, v, ownsBuffers: false))
            {
                cache.Step(1, new[] { 2L }, new[] { 2L }, 0);
            }

            Assert.Equal(0, pool.Count);
        }

        [Fact]
        public void InferTokens_RentsReturnsBuffers_AcrossRetries_Exceptions_AndOversizedBypass()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();
            var encoder = new RecordingGptEncoder();
            var step = new RecordingGptStep();
            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_kvCachePool", pool);
            SetPrivateField(engine, "_config", new TTSConfig());

            var refPhones = new long[] { 1, 2 };
            var tgtPhones = new long[] { 3, 4 };
            var refBert = new float[1024, 2];
            var tgtBert = new float[1024, 2];
            var prompts = new long[] { 5, 6 };

            // 1. Retry path: attempt 1 emits EOS immediately (1 token < minExpected=8), attempt 2 emits 9 tokens.
            int stepCall = 0;
            step.NextTokenSelector = _ =>
            {
                stepCall++;
                // Attempt 1: call 1 -> EOS (total 1 token). Attempt 2: calls 2..9 -> normal (total 9), call 10 -> EOS.
                return stepCall == 1 || stepCall == 10 ? 1024 : 42;
            };
            var opts = new TtsOptions { MaxRetries = 3, MinTokenMultiplierChinese = 1.0f };
            var tokens = engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, prompts, options: opts);
            Assert.True(tokens.Length >= 8);
            Assert.Equal(1, encoder.EncodeWithDestCalls);
            Assert.Equal(2, pool.Count);

            // 2. Early exception in Step must still return pooled buffers.
            step.ThrowOnCall = step.Calls.Count + 1;
            Assert.Throws<InvalidOperationException>(() =>
                engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, prompts, options: opts));
            Assert.Equal(2, pool.Count);

            // 3. Exception inside encoder must return rented buffers.
            step.ThrowOnCall = -1;
            encoder.ThrowInEncode = true;
            Assert.Throws<InvalidOperationException>(() =>
                engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, prompts, options: opts));
            Assert.Equal(2, pool.Count);
            encoder.ThrowInEncode = false;

            // 4. Oversized request (textLen + promptLen > 1024) must bypass the pool.
            // GetMaxArSteps throws InvalidOperationException when xLen + yLen >= 1024,
            // while still exercising oversized pool bypass and not returning oversized buffers.
            var bigPrompts = new long[1024]; // 4 + 1024 = 1028 > 1024
            var oversizedOpts = new TtsOptions { MaxRetries = 1, MinTokenMultiplierChinese = 1.0f };
            Assert.Throws<InvalidOperationException>(() =>
                engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, bigPrompts, options: oversizedOpts));
            Assert.Equal(1, encoder.EncodeWithoutDestCalls);
            Assert.Equal(2, pool.Count); // oversized arrays were NOT returned to the 1024-row pool
        }

        [Fact]
        public async Task InferStream_ReturnsPooledBuffers_OnEarlyCancel_AndDoesNotPoolClonedRetrySnapshots()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 8, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();
            var encoder = new RecordingGptEncoder();
            var step = new RecordingGptStep();
            var sovits = new FakeSovits();
            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);
            SetPrivateField(engine, "_kvCachePool", pool);
            SetPrivateField(engine, "_config", new TTSConfig { StreamPipeline = false });

            var refPhones = new long[] { 1, 2 };
            var tgtPhones = new long[] { 3, 4 };
            var refBert = new float[1024, 2];
            var tgtBert = new float[1024, 2];
            var prompts = new long[] { 5, 6 };
            var referSpec = new float[1025, 4];

            // 1. Early cancellation after RunGptEncoder (before GptStepCache creation) must return rented buffers via outer finally.
            using (var cts = new CancellationTokenSource())
            {
                encoder.OnAfterEncode = () => cts.Cancel();
                await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
                {
                    await foreach (var _ in engine.InferStream(
                        refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null,
                        options: new TtsOptions { MaxRetries = 1 }, cancellationToken: cts.Token))
                    {
                    }
                });
                encoder.OnAfterEncode = null;
            }
            Assert.Equal(1, encoder.EncodeWithDestCalls);
            Assert.Equal(2, pool.Count);

            // 2. Non-unit speed keeps native SoVITS streaming active (maxRetries=1, zero KV cache clones)
            // and returns the rented buffers cleanly to the pool.
            step.NextTokenSelector = _ => 1024;
            var nonUnitSpeedOpts = new TtsOptions { MaxRetries = 2, MinTokenMultiplierChinese = 5.0f, Speed = 1.2f };
            await foreach (var _ in engine.InferStream(
                refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null,
                options: nonUnitSpeedOpts, speed: 1.2f))
            {
            }
            // Pool bound is 8; rented buffers are returned once and no cloned retry snapshots exist.
            Assert.Equal(2, pool.Count);
        }

        // ============================================================
        // 3. SafetensorsGptEncoder 1024-row sizing and padding zeroing
        // ============================================================

        private static Dictionary<string, SafeTensor> BuildSyntheticGptEncoderTensors()
        {
            var t = new Dictionary<string, SafeTensor>(296);
            void Add(string name, int[] shape, float[] data) => t[name] = new SafeTensor(name, shape, data);

            Add("position_table", new[] { 4000, Hidden }, FillRandomFloat(4000 * Hidden, 1));
            Add("text_alpha", new[] { 1 }, new[] { 0.5f });
            Add("audio_alpha", new[] { 1 }, new[] { 0.5f });
            Add("text_embedding", new[] { 732, Hidden }, FillRandomFloat(732 * Hidden, 2));
            Add("audio_embedding", new[] { 1025, Hidden }, FillRandomFloat(1025 * Hidden, 3));
            Add("bert_proj.weight", new[] { 1024, Hidden }, FillRandomFloat(1024 * Hidden, 4));
            Add("bert_proj.bias", new[] { Hidden }, FillRandomFloat(Hidden, 5));
            Add("predict.weight", new[] { Hidden, 1025 }, FillRandomFloat(Hidden * 1025, 6));

            // Share weight arrays across layers to keep synthetic test setup fast and memory-light.
            var inProjW = FillRandomFloat(Hidden * 3 * Hidden, 10);
            var inProjB = FillRandomFloat(3 * Hidden, 11);
            var outProjW = FillRandomFloat(Hidden * Hidden, 12);
            var outProjB = FillRandomFloat(Hidden, 13);
            var lin1W = FillRandomFloat(Hidden * Ffn, 14);
            var lin1B = FillRandomFloat(Ffn, 15);
            var lin2W = FillRandomFloat(Ffn * Hidden, 16);
            var lin2B = FillRandomFloat(Hidden, 17);
            var normW = Enumerable.Repeat(1f, Hidden).ToArray();
            var normB = new float[Hidden];

            for (int n = 0; n < Layers; n++)
            {
                string p = $"layers.{n}.";
                Add(p + "in_proj.weight", new[] { Hidden, 3 * Hidden }, inProjW);
                Add(p + "in_proj.bias", new[] { 3 * Hidden }, inProjB);
                Add(p + "out_proj.weight", new[] { Hidden, Hidden }, outProjW);
                Add(p + "out_proj.bias", new[] { Hidden }, outProjB);
                Add(p + "linear1.weight", new[] { Hidden, Ffn }, lin1W);
                Add(p + "linear1.bias", new[] { Ffn }, lin1B);
                Add(p + "linear2.weight", new[] { Ffn, Hidden }, lin2W);
                Add(p + "linear2.bias", new[] { Hidden }, lin2B);
                Add(p + "norm1.weight", new[] { Hidden }, normW);
                Add(p + "norm1.bias", new[] { Hidden }, normB);
                Add(p + "norm2.weight", new[] { Hidden }, normW);
                Add(p + "norm2.bias", new[] { Hidden }, normB);
            }
            return t;
        }

        [Fact]
        public void SafetensorsGptEncoder_SizesTo1024Rows_AndZeroesPaddingOnReusedBuffers()
        {
            NativeBlas.Initialize();
            var encoder = new SafetensorsGptEncoder(BuildSyntheticGptEncoderTensors());

            var phonemes = new long[] { 1, 5, 9 };
            var prompts = new long[] { 2, 4, 6, 8 };
            var bert = FillRandomFloat(1024 * phonemes.Length, 99);
            int l = phonemes.Length + prompts.Length;

            // Default 3-arg call must allocate 1024 rows (not 2000).
            var fresh = encoder.Encode(phonemes, prompts, bert);
            Assert.Equal(KvCacheLen, fresh.KCache.Length);
            Assert.Equal(KvCacheLen, fresh.VCache.Length);

            // Reused buffers filled with non-zero sentinels must be returned as-is, match fresh output,
            // and have all padding rows [l, 1024) zeroed in every layer.
            var kDest = new float[KvCacheLen];
            var vDest = new float[KvCacheLen];
            Array.Fill(kDest, 999f);
            Array.Fill(vDest, -888f);

            var reused = encoder.Encode(phonemes, prompts, bert, kDest, vDest);
            Assert.Same(kDest, reused.KCache);
            Assert.Same(vDest, reused.VCache);
            Assert.Equal(fresh.TopkIndices, reused.TopkIndices);
            Assert.Equal(fresh.TopkValues, reused.TopkValues);
            Assert.Equal(fresh.KCache, reused.KCache);
            Assert.Equal(fresh.VCache, reused.VCache);

            for (int layer = 0; layer < Layers; layer++)
            {
                int layerBase = layer * CacheSeq * Hidden;
                for (int r = l; r < CacheSeq; r++)
                {
                    int rowBase = layerBase + r * Hidden;
                    for (int c = 0; c < Hidden; c++)
                    {
                        Assert.Equal(0f, kDest[rowBase + c]);
                        Assert.Equal(0f, vDest[rowBase + c]);
                    }
                }
            }

            // Wrong-length destination buffers must throw ArgumentException.
            Assert.Throws<ArgumentException>(() => encoder.Encode(phonemes, prompts, bert, new float[16], vDest));
            Assert.Throws<ArgumentException>(() => encoder.Encode(phonemes, prompts, bert, kDest, new float[16]));
        }

        // ============================================================
        // 4. SafetensorsGptStep & SafetensorsGptStepF32 caller-owned kNew/vNew bit-exact parity
        // ============================================================

        private static Dictionary<string, SafeTensor> BuildSyntheticGptStepInt8Tensors()
        {
            var t = new Dictionary<string, SafeTensor>(389);
            void AddF32(string name, int[] shape, float[] data) => t[name] = new SafeTensor(name, shape, data);
            void AddQuant(string prefix, int outDim, int inDim, sbyte[] w, float[] scale)
            {
                t[prefix + ".weight"] = new SafeTensor(prefix + ".weight", new[] { outDim, inDim }, Array.Empty<float>(), w);
                t[prefix + ".scale"] = new SafeTensor(prefix + ".scale", new[] { outDim }, scale);
            }

            AddF32("position_table", new[] { 4000, Hidden }, FillRandomFloat(4000 * Hidden, 21));
            AddF32("audio_alpha", new[] { 1 }, new[] { 0.5f });
            AddF32("audio_embedding", new[] { 1025, Hidden }, FillRandomFloat(1025 * Hidden, 22));
            AddQuant("predict", 1025, Hidden, FillRandomInt8(1025 * Hidden, 23), FillRandomFloat(1025, 24, 0.01f));

            var inProjW = FillRandomInt8(3 * Hidden * Hidden, 30);
            var inProjS = FillRandomFloat(3 * Hidden, 31, 0.01f);
            var inProjB = FillRandomFloat(3 * Hidden, 32);
            var outProjW = FillRandomInt8(Hidden * Hidden, 33);
            var outProjS = FillRandomFloat(Hidden, 34, 0.01f);
            var outProjB = FillRandomFloat(Hidden, 35);
            var lin1W = FillRandomInt8(Ffn * Hidden, 36);
            var lin1S = FillRandomFloat(Ffn, 37, 0.01f);
            var lin1B = FillRandomFloat(Ffn, 38);
            var lin2W = FillRandomInt8(Hidden * Ffn, 39);
            var lin2S = FillRandomFloat(Hidden, 40, 0.01f);
            var lin2B = FillRandomFloat(Hidden, 41);
            var normW = Enumerable.Repeat(1f, Hidden).ToArray();
            var normB = new float[Hidden];

            for (int n = 0; n < Layers; n++)
            {
                string p = $"layers.{n}.";
                AddQuant(p + "in_proj", 3 * Hidden, Hidden, inProjW, inProjS);
                AddF32(p + "in_proj.bias", new[] { 3 * Hidden }, inProjB);
                AddQuant(p + "out_proj", Hidden, Hidden, outProjW, outProjS);
                AddF32(p + "out_proj.bias", new[] { Hidden }, outProjB);
                AddQuant(p + "linear1", Ffn, Hidden, lin1W, lin1S);
                AddF32(p + "linear1.bias", new[] { Ffn }, lin1B);
                AddQuant(p + "linear2", Hidden, Ffn, lin2W, lin2S);
                AddF32(p + "linear2.bias", new[] { Hidden }, lin2B);
                AddF32(p + "norm1.weight", new[] { Hidden }, normW);
                AddF32(p + "norm1.bias", new[] { Hidden }, normB);
                AddF32(p + "norm2.weight", new[] { Hidden }, normW);
                AddF32(p + "norm2.bias", new[] { Hidden }, normB);
            }
            return t;
        }

        private static Dictionary<string, SafeTensor> BuildSyntheticGptStepF32Tensors()
        {
            var t = new Dictionary<string, SafeTensor>(292);
            void Add(string name, int[] shape, float[] data) => t[name] = new SafeTensor(name, shape, data);

            Add("position_table", new[] { 4000, Hidden }, FillRandomFloat(4000 * Hidden, 51));
            Add("audio_alpha", new[] { 1 }, new[] { 0.5f });
            Add("audio_embedding", new[] { 1025, Hidden }, FillRandomFloat(1025 * Hidden, 52));
            Add("predict.weight", new[] { 1025, Hidden }, FillRandomFloat(1025 * Hidden, 53));

            var inProjW = FillRandomFloat(3 * Hidden * Hidden, 60);
            var inProjB = FillRandomFloat(3 * Hidden, 61);
            var outProjW = FillRandomFloat(Hidden * Hidden, 62);
            var outProjB = FillRandomFloat(Hidden, 63);
            var lin1W = FillRandomFloat(Ffn * Hidden, 64);
            var lin1B = FillRandomFloat(Ffn, 65);
            var lin2W = FillRandomFloat(Hidden * Ffn, 66);
            var lin2B = FillRandomFloat(Hidden, 67);
            var normW = Enumerable.Repeat(1f, Hidden).ToArray();
            var normB = new float[Hidden];

            for (int n = 0; n < Layers; n++)
            {
                string p = $"layers.{n}.";
                Add(p + "in_proj.weight", new[] { 3 * Hidden, Hidden }, inProjW);
                Add(p + "in_proj.bias", new[] { 3 * Hidden }, inProjB);
                Add(p + "out_proj.weight", new[] { Hidden, Hidden }, outProjW);
                Add(p + "out_proj.bias", new[] { Hidden }, outProjB);
                Add(p + "linear1.weight", new[] { Ffn, Hidden }, lin1W);
                Add(p + "linear1.bias", new[] { Ffn }, lin1B);
                Add(p + "linear2.weight", new[] { Hidden, Ffn }, lin2W);
                Add(p + "linear2.bias", new[] { Hidden }, lin2B);
                Add(p + "norm1.weight", new[] { Hidden }, normW);
                Add(p + "norm1.bias", new[] { Hidden }, normB);
                Add(p + "norm2.weight", new[] { Hidden }, normW);
                Add(p + "norm2.bias", new[] { Hidden }, normB);
            }
            return t;
        }

        private static (float[] KCache, float[] VCache) MakeSmallPopulatedKvCache(int validRows, int seed)
        {
            var k = new float[KvCacheLen];
            var v = new float[KvCacheLen];
            var rng = new Random(seed);
            for (int layer = 0; layer < Layers; layer++)
            {
                int layerBase = layer * CacheSeq * Hidden;
                for (int r = 0; r < validRows; r++)
                {
                    int rowBase = layerBase + r * Hidden;
                    for (int c = 0; c < Hidden; c++)
                    {
                        k[rowBase + c] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.1f;
                        v[rowBase + c] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.1f;
                    }
                }
            }
            return (k, v);
        }

        [Fact]
        public void SafetensorsGptStep_CallerOwnedKNewVNew_MatchesDefaultBitExact_SingleAndBatch()
        {
            NativeBlas.Initialize();
            var tensors = BuildSyntheticGptStepInt8Tensors();
            using var single = new SafetensorsGptStep(tensors, batchSize: 1);
            using var batched = new SafetensorsGptStep(tensors, batchSize: 4);

            var (k0, v0) = MakeSmallPopulatedKvCache(12, 101);
            var (k1, v1) = MakeSmallPopulatedKvCache(20, 102);

            var base0 = single.Step(10, k0, v0, 4, 8, 0);
            var base1 = single.Step(25, k1, v1, 6, 14, 0);

            // Single-slot with pre-filled caller buffers
            var kNew0 = new float[StepSliceLen];
            var vNew0 = new float[StepSliceLen];
            Array.Fill(kNew0, 12345f);
            Array.Fill(vNew0, -54321f);
            var reused0 = single.Step(10, k0, v0, 4, 8, 0, kNew0, vNew0);
            Assert.Same(kNew0, reused0.KNew);
            Assert.Same(vNew0, reused0.VNew);
            Assert.Equal(base0.TopkIndices, reused0.TopkIndices);
            Assert.Equal(base0.TopkValues, reused0.TopkValues);
            Assert.Equal(base0.KNew, reused0.KNew);
            Assert.Equal(base0.VNew, reused0.VNew);
            Assert.Equal(base0.WriteIdx, reused0.WriteIdx);

            // Batched with caller-owned KNewDest / VNewDest
            var kNewB0 = new float[StepSliceLen];
            var vNewB0 = new float[StepSliceLen];
            var kNewB1 = new float[StepSliceLen];
            var vNewB1 = new float[StepSliceLen];
            Array.Fill(kNewB0, 99f);
            Array.Fill(vNewB0, -99f);
            Array.Fill(kNewB1, 77f);
            Array.Fill(vNewB1, -77f);

            var batchOut = batched.StepBatch(new[]
            {
                new GptStepInput(10, k0, v0, 4, 8, 0, kNewB0, vNewB0),
                new GptStepInput(25, k1, v1, 6, 14, 0, kNewB1, vNewB1),
            });

            Assert.Equal(2, batchOut.Length);
            Assert.Same(kNewB0, batchOut[0].KNew);
            Assert.Same(vNewB0, batchOut[0].VNew);
            Assert.Same(kNewB1, batchOut[1].KNew);
            Assert.Same(vNewB1, batchOut[1].VNew);
            Assert.Equal(base0.TopkIndices, batchOut[0].TopkIndices);
            Assert.Equal(base0.TopkValues, batchOut[0].TopkValues);
            Assert.Equal(base0.KNew, batchOut[0].KNew);
            Assert.Equal(base0.VNew, batchOut[0].VNew);
            Assert.Equal(base1.TopkIndices, batchOut[1].TopkIndices);
            Assert.Equal(base1.TopkValues, batchOut[1].TopkValues);
            Assert.Equal(base1.KNew, batchOut[1].KNew);
            Assert.Equal(base1.VNew, batchOut[1].VNew);

            // Validation rejects wrong-length caller buffers
            Assert.Throws<ArgumentException>(() => single.Step(10, k0, v0, 4, 8, 0, new float[10], vNew0));
            Assert.Throws<ArgumentException>(() => single.Step(10, k0, v0, 4, 8, 0, kNew0, new float[10]));
        }

        [Fact]
        public void SafetensorsGptStepF32_CallerOwnedKNewVNew_MatchesDefaultBitExact_SingleAndBatch()
        {
            NativeBlas.Initialize();
            var tensors = BuildSyntheticGptStepF32Tensors();
            using var single = new SafetensorsGptStepF32(tensors, gptStepBatchSize: 1);
            using var batched = new SafetensorsGptStepF32(tensors, gptStepBatchSize: 4);

            var (k0, v0) = MakeSmallPopulatedKvCache(12, 201);
            var (k1, v1) = MakeSmallPopulatedKvCache(20, 202);

            var base0 = single.Step(10, k0, v0, 4, 8, 0);
            var base1 = single.Step(25, k1, v1, 6, 14, 0);

            // Single-slot with pre-filled caller buffers
            var kNew0 = new float[StepSliceLen];
            var vNew0 = new float[StepSliceLen];
            Array.Fill(kNew0, 12345f);
            Array.Fill(vNew0, -54321f);
            var reused0 = single.Step(10, k0, v0, 4, 8, 0, kNew0, vNew0);
            Assert.Same(kNew0, reused0.KNew);
            Assert.Same(vNew0, reused0.VNew);
            Assert.Equal(base0.TopkIndices, reused0.TopkIndices);
            Assert.Equal(base0.TopkValues, reused0.TopkValues);
            Assert.Equal(base0.KNew, reused0.KNew);
            Assert.Equal(base0.VNew, reused0.VNew);
            Assert.Equal(base0.WriteIdx, reused0.WriteIdx);

            // Batched with caller-owned KNewDest / VNewDest
            var kNewB0 = new float[StepSliceLen];
            var vNewB0 = new float[StepSliceLen];
            var kNewB1 = new float[StepSliceLen];
            var vNewB1 = new float[StepSliceLen];
            Array.Fill(kNewB0, 99f);
            Array.Fill(vNewB0, -99f);
            Array.Fill(kNewB1, 77f);
            Array.Fill(vNewB1, -77f);

            var batchOut = batched.StepBatch(new[]
            {
                new GptStepInput(10, k0, v0, 4, 8, 0, kNewB0, vNewB0),
                new GptStepInput(25, k1, v1, 6, 14, 0, kNewB1, vNewB1),
            });

            Assert.Equal(2, batchOut.Length);
            Assert.Same(kNewB0, batchOut[0].KNew);
            Assert.Same(vNewB0, batchOut[0].VNew);
            Assert.Same(kNewB1, batchOut[1].KNew);
            Assert.Same(vNewB1, batchOut[1].VNew);
            Assert.Equal(base0.TopkIndices, batchOut[0].TopkIndices);
            Assert.Equal(base0.TopkValues, batchOut[0].TopkValues);
            Assert.Equal(base0.KNew, batchOut[0].KNew);
            Assert.Equal(base0.VNew, batchOut[0].VNew);
            Assert.Equal(base1.TopkIndices, batchOut[1].TopkIndices);
            Assert.Equal(base1.TopkValues, batchOut[1].TopkValues);
            Assert.Equal(base1.KNew, batchOut[1].KNew);
            Assert.Equal(base1.VNew, batchOut[1].VNew);

            // Validation rejects wrong-length caller buffers
            Assert.Throws<ArgumentException>(() => single.Step(10, k0, v0, 4, 8, 0, new float[10], vNew0));
            Assert.Throws<ArgumentException>(() => single.Step(10, k0, v0, 4, 8, 0, kNew0, new float[10]));
        }

        [Fact]
        public async Task InferStream_PausesDecodeSession_DuringSynchronousSovitsPush_AndBalancesOnEosAndException()
        {
            var refPhones = new long[] { 1, 2 };
            var tgtPhones = new long[] { 3, 4 };
            var refBert = new float[1024, 2];
            var tgtBert = new float[1024, 2];
            var prompts = new long[] { 5, 6 };
            var referSpec = new float[1025, 4];

            // 1. Non-pipelined synchronous sovitsStream.Push: paused during every Push, active during every Step,
            //    and EOS Push skips ResumeDecodeSession so Dispose skips EndDecodeSession.
            {
                using var engine = new InferenceEngineV2();
                var encoder = new RecordingGptEncoder();
                var step = new RecordingGptStep();
                var sovits = new FakeSovits();
                SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
                SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
                SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);
                SetPrivateField(engine, "_config", new TTSConfig { StreamPipeline = false });

                int call = 0;
                step.NextTokenSelector = _ => ++call >= 4 ? 1024 : 42;
                var sessionsDuringStep = new List<int>();
                var sessionsDuringPush = new List<(bool IsFinal, int ActiveSessions)>();
                step.OnStep = () => sessionsDuringStep.Add(step.ActiveSessions);
                sovits.OnPush = (_, isFinal) => sessionsDuringPush.Add((isFinal, step.ActiveSessions));

                var opts = new TtsOptions { MaxRetries = 1 };
                await foreach (var _ in engine.InferStream(refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null, options: opts, chunkSize: 2))
                {
                }

                Assert.NotEmpty(sessionsDuringStep);
                Assert.All(sessionsDuringStep, s => Assert.Equal(1, s));
                Assert.True(sessionsDuringPush.Count >= 2);
                Assert.All(sessionsDuringPush, p => Assert.Equal(0, p.ActiveSessions));
                Assert.True(sessionsDuringPush[^1].IsFinal);
                Assert.Equal(0, step.ActiveSessions);
                Assert.Equal(1, step.BeginCount);
                Assert.Equal(0, step.EndCount);
                Assert.Equal(step.PauseCount - 1, step.ResumeCount);
            }

            // 2. Pipelined first-chunk synchronous sovitsStream.Push: paused during chunk 1 Push and balanced on completion.
            {
                using var engine = new InferenceEngineV2();
                var encoder = new RecordingGptEncoder();
                var step = new RecordingGptStep();
                var sovits = new FakeSovits();
                SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
                SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
                SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);
                SetPrivateField(engine, "_config", new TTSConfig { StreamPipeline = true });

                int call = 0;
                step.NextTokenSelector = _ => ++call >= 4 ? 1024 : 42;
                int pushIndex = 0;
                int firstPushSessions = -1;
                sovits.OnPush = (_, _) =>
                {
                    if (Interlocked.Increment(ref pushIndex) == 1)
                        firstPushSessions = step.ActiveSessions;
                };

                var opts = new TtsOptions { MaxRetries = 1 };
                await foreach (var _ in engine.InferStream(refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null, options: opts, chunkSize: 2))
                {
                }

                Assert.Equal(0, firstPushSessions);
                Assert.Equal(0, step.ActiveSessions);
                Assert.True(step.PauseCount >= 1);
            }

            // 3. Exception / cancellation inside synchronous sovitsStream.Push leaves ActiveSessions balanced at 0.
            {
                using var engine = new InferenceEngineV2();
                var encoder = new RecordingGptEncoder();
                var step = new RecordingGptStep();
                var sovits = new FakeSovits();
                SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
                SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
                SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);
                SetPrivateField(engine, "_config", new TTSConfig { StreamPipeline = false });

                int call = 0;
                step.NextTokenSelector = _ => ++call >= 4 ? 1024 : 42;
                sovits.OnPush = (_, _) =>
                {
                    Assert.Equal(0, step.ActiveSessions);
                    throw new OperationCanceledException("simulated acoustic cancel");
                };

                var opts = new TtsOptions { MaxRetries = 1 };
                await Assert.ThrowsAsync<OperationCanceledException>(async () =>
                {
                    await foreach (var _ in engine.InferStream(refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null, options: opts, chunkSize: 2))
                    {
                    }
                });

                Assert.Equal(0, step.ActiveSessions);
            }
        }
    }
}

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
    public class V2ArDecoderTests
    {
        private const int Layers = 24;
        private const int CacheSeq = 1024;
        private const int Hidden = 512;
        private const int KvCacheLen = Layers * CacheSeq * Hidden;
        private const int StepSliceLen = Layers * Hidden;

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Missing private field {name}");
            field.SetValue(target, value);
        }

        private sealed class FakeGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";
            public Func<(float[] Values, long[] Indices)> TopKProvider { get; set; }

            public FakeGptEncoder(Func<(float[] Values, long[] Indices)> topKProvider)
            {
                TopKProvider = topKProvider;
            }

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
                => Encode(phonemeIds, prompts, bertFeature, null, null);

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
                float[]? kCacheDest, float[]? vCacheDest)
            {
                int rows = Math.Max(CacheSeq, phonemeIds.Length + prompts.Length);
                var k = kCacheDest ?? new float[Layers * rows * Hidden];
                var v = vCacheDest ?? new float[Layers * rows * Hidden];
                var (vals, idxs) = TopKProvider();
                return new GptEncoderOutput
                {
                    TopkValues = vals,
                    TopkIndices = idxs,
                    KCache = k,
                    VCache = v,
                    XLen = new[] { (long)phonemeIds.Length },
                    YLen = new[] { (long)prompts.Length },
                };
            }
        }

        private sealed class FakeGptStep : IGptStep
        {
            public string ComputeBackend => "fake";
            public List<long> ReceivedTokens { get; } = new();
            public Func<int, long, (float[] Values, long[] Indices)> StepProvider { get; set; }
            private int _callIndex;

            public FakeGptStep(Func<int, long, (float[] Values, long[] Indices)> stepProvider)
            {
                StepProvider = stepProvider;
            }

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
                => Step(token, kCache, vCache, xLen, yLen, idx, null, null);

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
                float[]? kNewDest, float[]? vNewDest)
            {
                int call = Interlocked.Increment(ref _callIndex);
                ReceivedTokens.Add(token);
                var (vals, idxs) = StepProvider(call, token);
                return new GptStepOutput
                {
                    TopkValues = vals,
                    TopkIndices = idxs,
                    KNew = kNewDest ?? new float[StepSliceLen],
                    VNew = vNewDest ?? new float[StepSliceLen],
                    WriteIdx = xLen + yLen + idx,
                };
            }
        }

        private sealed class RecordingSovits : ISovits
        {
            public string ComputeBackend => "fake";
            public List<(long[] Codes, bool IsFinal)> StreamPushes { get; } = new();
            public List<long[]> SynthesizeCalls { get; } = new();

            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
            {
                foreach (var c in codes)
                {
                    if (c < 0 || c >= 1024)
                        throw new ArgumentException($"semantic code out of range: {c}");
                }
                SynthesizeCalls.Add(codes.ToArray());
                return new float[160];
            }

            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => new RecordingVitsStream(StreamPushes);

            private sealed class RecordingVitsStream : IVitsStream
            {
                private readonly List<(long[] Codes, bool IsFinal)> _pushes;
                public RecordingVitsStream(List<(long[] Codes, bool IsFinal)> pushes) => _pushes = pushes;

                public float[] Push(long[] newCodes, bool isFinal)
                {
                    foreach (var c in newCodes)
                    {
                        if (c < 0 || c >= 1024)
                            throw new ArgumentException($"semantic code out of range: {c}");
                    }
                    _pushes.Add((newCodes.ToArray(), isFinal));
                    return newCodes.Length == 0 ? Array.Empty<float>() : new float[160];
                }

                public void Dispose() { }
            }
        }

        private static (float[] Values, long[] Indices) MakeDescendingTop50(long topToken, float topLogit = 10f, float restLogit = 9.9f)
        {
            var vals = new float[50];
            var idxs = new long[50];
            vals[0] = topLogit;
            idxs[0] = topToken;
            for (int i = 1; i < 50; i++)
            {
                vals[i] = restLogit - i * 0.001f;
                idxs[i] = (topToken + i) % 1024;
            }
            return (vals, idxs);
        }

        // ============================================================
        // 1. SampleTopK unit tests
        // ============================================================

        [Fact]
        public void SampleTopK_TopK1_IsDeterministicGreedy()
        {
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_random", new Random(12345));

            for (int trial = 0; trial < 200; trial++)
            {
                var vals = Enumerable.Repeat(1.0f, 50).ToArray();
                var idxs = Enumerable.Range(100, 50).Select(i => (long)i).ToArray();
                long sampled = engine.SampleTopK(vals, idxs, temperature: 1.5f, topK: 1);
                Assert.Equal(100L, sampled);
            }
        }

        [Fact]
        public void SampleTopK_NonPositiveTemperature_IsDeterministicGreedy()
        {
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_random", new Random(12345));

            foreach (float temp in new[] { 0f, -0.5f })
            {
                for (int trial = 0; trial < 50; trial++)
                {
                    var vals = Enumerable.Repeat(1.0f, 50).ToArray();
                    var idxs = Enumerable.Range(200, 50).Select(i => (long)i).ToArray();
                    long sampled = engine.SampleTopK(vals, idxs, temperature: temp, topK: 15);
                    Assert.Equal(200L, sampled);
                }
            }
        }

        [Fact]
        public void SampleTopK_TruncatesCandidatesToTopK_AndIgnoresOutOfBoundLogitsForMaxVal()
        {
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_random", new Random(42));

            const int k = 5;
            var seen = new HashSet<long>();
            for (int trial = 0; trial < 500; trial++)
            {
                var vals = new float[50];
                var idxs = new long[50];
                for (int i = 0; i < 50; i++)
                {
                    // Place an artificially huge logit beyond topK to verify maxVal is computed only over 0..k-1.
                    // If maxVal scanned the whole array, exp(1.0 - 1e6) would underflow to 0 for all 0..k-1.
                    vals[i] = i < k ? 1.0f : 1_000_000f;
                    idxs[i] = i;
                }

                long sampled = engine.SampleTopK(vals, idxs, temperature: 1.0f, topK: k);
                Assert.InRange(sampled, 0L, k - 1);
                seen.Add(sampled);
            }

            // With equal logits in 0..k-1 across 500 draws, all k candidates should be sampled.
            Assert.Equal(k, seen.Count);
        }

        [Fact]
        public void SampleTopK_HandlesEdgeCases_EmptyArrays_AndOutOfRangeTopK()
        {
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_random", new Random(7));

            // Empty arrays must not throw IndexOutOfRangeException.
            Assert.Equal(1024L, engine.SampleTopK(Array.Empty<float>(), Array.Empty<long>(), temperature: 1.0f, topK: 15));
            Assert.Equal(1024L, engine.SampleTopK(new[] { 1f }, Array.Empty<long>(), temperature: 1.0f, topK: 15));

            // topK > available clamps safely to available.
            var smallVals = new[] { 1f, 1f, 1f };
            var smallIdxs = new[] { 10L, 20L, 30L };
            long r1 = engine.SampleTopK((float[])smallVals.Clone(), smallIdxs, temperature: 1.0f, topK: 100);
            Assert.Contains(r1, smallIdxs);

            // Non-positive topK does not throw or index out of range.
            long r2 = engine.SampleTopK((float[])smallVals.Clone(), smallIdxs, temperature: 1.0f, topK: 0);
            Assert.Contains(r2, smallIdxs);
            long r3 = engine.SampleTopK((float[])smallVals.Clone(), smallIdxs, temperature: 1.0f, topK: -5);
            Assert.Contains(r3, smallIdxs);
        }

        // ============================================================
        // 2. InferTokens: step-0 EOS, topK enforcement, final token preservation
        // ============================================================

        [Fact]
        public void InferTokens_PreservesFinalSemanticToken_AndEnforcesTopK1()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_random", new Random(99));

            // Equal logits across all 50 candidates; with topK=1, must deterministically pick index 0 every step.
            var encoder = new FakeGptEncoder(() => MakeDescendingTop50(topToken: 11, topLogit: 5f, restLogit: 5f));
            long[] stepTokens = { 22, 33, 44, 55, 66, 77, 88, 99, 1024 };
            var step = new FakeGptStep((call, _) => MakeDescendingTop50(topToken: stepTokens[call - 1], topLogit: 5f, restLogit: 5f));

            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_kvCachePool", pool);
            SetPrivateField(engine, "_config", new TTSConfig());

            var refPhones = new long[] { 1, 2 };
            var tgtPhones = new long[] { 3, 4 };
            var refBert = new float[1024, 2];
            var tgtBert = new float[1024, 2];
            var prompts = new long[] { 5, 6 };

            var opts = new TtsOptions { MaxRetries = 1, MinTokenMultiplierChinese = 1.0f };
            var result = engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, prompts, options: opts, topK: 1, temperature: 1.0f);

            // Expect exact sequence [11, 22, 33, 44, 55, 66, 77, 88, 99] with final token 99 preserved (not zeroed).
            Assert.Equal(new long[] { 11, 22, 33, 44, 55, 66, 77, 88, 99 }, result);
            Assert.Equal(2, pool.Count);
        }

        [Fact]
        public void InferTokens_Step0Eos_NeverSteps1024_RetriesCleanly_AndReturnsBuffers()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();

            // Step 0 always returns EOS (1024) at top-1 with topK=1.
            var encoder = new FakeGptEncoder(() => MakeDescendingTop50(topToken: 1024, topLogit: 100f, restLogit: -100f));
            var step = new FakeGptStep((_, _) => MakeDescendingTop50(topToken: 42));

            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_kvCachePool", pool);
            SetPrivateField(engine, "_config", new TTSConfig());

            var refPhones = new long[] { 1, 2 };
            var tgtPhones = new long[] { 3, 4 };
            var refBert = new float[1024, 2];
            var tgtBert = new float[1024, 2];
            var prompts = new long[] { 5, 6 };

            var opts = new TtsOptions { MaxRetries = 3, MinTokenMultiplierChinese = 1.0f };
            Assert.Throws<Exception>(() =>
                engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, prompts, options: opts, topK: 1, temperature: 1.0f));

            // Step must NEVER have been called with 1024 (or at all).
            Assert.Empty(step.ReceivedTokens);
            // Pooled KV cache buffers must be returned.
            Assert.Equal(2, pool.Count);
        }

        [Fact]
        public void InferTokens_Step0EosOnFirstAttempt_SucceedsOnRetryWithoutLeaking1024()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();
            // Seed chosen so first draw picks index 0 (1024) and a subsequent draw picks index 1 (77).
            // With topK=2 and equal logits [0]=1024, [1]=77, we can verify retry succeeds without ever stepping 1024.
            SetPrivateField(engine, "_random", new Random(1));

            var encoder = new FakeGptEncoder(() =>
            {
                var vals = new float[50];
                var idxs = new long[50];
                vals[0] = 0f;
                idxs[0] = 1024;
                vals[1] = 0f;
                idxs[1] = 77;
                for (int i = 2; i < 50; i++)
                {
                    vals[i] = -100f;
                    idxs[i] = i;
                }
                return (vals, idxs);
            });

            int stepCountInAttempt = 0;
            var step = new FakeGptStep((_, tok) =>
            {
                stepCountInAttempt++;
                long next = stepCountInAttempt >= 8 ? 1024 : 50 + stepCountInAttempt;
                return MakeDescendingTop50(topToken: next, topLogit: 100f, restLogit: -100f);
            });

            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_kvCachePool", pool);
            SetPrivateField(engine, "_config", new TTSConfig());

            var refPhones = new long[] { 1, 2 };
            var tgtPhones = new long[] { 3, 4 };
            var refBert = new float[1024, 2];
            var tgtBert = new float[1024, 2];
            var prompts = new long[] { 5, 6 };

            var opts = new TtsOptions { MaxRetries = 20, MinTokenMultiplierChinese = 1.0f };
            var result = engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, prompts, options: opts, topK: 2, temperature: 1.0f);

            Assert.DoesNotContain(1024L, step.ReceivedTokens);
            Assert.DoesNotContain(1024L, result);
            Assert.Equal(77L, result[0]);
            Assert.Equal(57L, result[^1]); // final valid token preserved, not zeroed
            Assert.Equal(2, pool.Count);
        }

        // ============================================================
        // 3. InferStream: step-0 EOS, KV-cache buffer return, and topK
        // ============================================================

        [Fact]
        public async Task InferStream_NativeSovits_Step0Eos_SkipsStep_FinalizesSafely_AndReturnsBuffers()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();

            var encoder = new FakeGptEncoder(() => MakeDescendingTop50(topToken: 1024, topLogit: 100f, restLogit: -100f));
            var step = new FakeGptStep((_, _) => MakeDescendingTop50(topToken: 42));
            var sovits = new RecordingSovits();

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

            var chunks = new List<float[]>();
            await foreach (var chunk in engine.InferStream(
                refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null,
                options: new TtsOptions { MaxRetries = 1 }, topK: 1, temperature: 1.0f, speed: 1.0f))
            {
                chunks.Add(chunk);
            }

            // Step must never be called with 1024.
            Assert.Empty(step.ReceivedTokens);
            // Native SoVITS stream finalized with empty tokens and no 1024.
            Assert.Single(sovits.StreamPushes);
            Assert.Empty(sovits.StreamPushes[0].Codes);
            Assert.True(sovits.StreamPushes[0].IsFinal);
            Assert.Empty(chunks);
            // Pooled KV cache buffers returned.
            Assert.Equal(2, pool.Count);
        }

        [Fact]
        public async Task InferStream_NonUnitSpeed_Step0Eos_UsesNativeStream_SkipsStep_AndReturnsBuffersOnce()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 8, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();

            var encoder = new FakeGptEncoder(() => MakeDescendingTop50(topToken: 1024, topLogit: 100f, restLogit: -100f));
            var step = new FakeGptStep((_, _) => MakeDescendingTop50(topToken: 42));
            var sovits = new RecordingSovits();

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

            // speed != 1.0f now stays on native SoVITS streaming (single attempt, no legacy fallback).
            var chunks = new List<float[]>();
            await foreach (var chunk in engine.InferStream(
                refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null,
                options: new TtsOptions { MaxRetries = 3, Speed = 1.2f }, topK: 1, temperature: 1.0f, speed: 1.2f))
            {
                chunks.Add(chunk);
            }

            Assert.Empty(step.ReceivedTokens);
            Assert.Empty(sovits.SynthesizeCalls);
            Assert.Single(sovits.StreamPushes);
            Assert.Empty(sovits.StreamPushes[0].Codes);
            Assert.True(sovits.StreamPushes[0].IsFinal);
            Assert.Empty(chunks);
            Assert.Equal(2, pool.Count);
        }

        [Fact]
        public async Task InferStream_TopK1_PassesExpectedGreedyTokensToSovits()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_random", new Random(77));

            var encoder = new FakeGptEncoder(() => MakeDescendingTop50(topToken: 15, topLogit: 3f, restLogit: 3f));
            long[] stepTokens = { 25, 35, 1024 };
            var step = new FakeGptStep((call, _) => MakeDescendingTop50(topToken: stepTokens[call - 1], topLogit: 3f, restLogit: 3f));
            var sovits = new RecordingSovits();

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

            await foreach (var _ in engine.InferStream(
                refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null,
                options: new TtsOptions { MaxRetries = 1 }, topK: 1, temperature: 1.0f, speed: 1.0f, chunkSize: 10))
            {
            }

            Assert.Equal(new long[] { 15, 25, 35 }, step.ReceivedTokens);
            var pushedCodes = sovits.StreamPushes.SelectMany(p => p.Codes).ToArray();
            Assert.Equal(new long[] { 15, 25, 35 }, pushedCodes);
            Assert.Equal(2, pool.Count);
        }
    }
}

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

            // speed != 1.0f keeps native SoVITS stream active (maxRetries=1, no KV cache cloning).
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

        // ============================================================
        // 4. Repetition penalty, full logits, Top-P, EOS exemption, fallback & retry reset
        // ============================================================

        private sealed class FullLogitsGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";
            public Func<float[]> LogitsProvider { get; set; }

            public FullLogitsGptEncoder(Func<float[]> logitsProvider)
            {
                LogitsProvider = logitsProvider;
            }

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
                => Encode(phonemeIds, prompts, bertFeature, null, null);

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
                float[]? kCacheDest, float[]? vCacheDest)
            {
                int rows = Math.Max(CacheSeq, phonemeIds.Length + prompts.Length);
                var k = kCacheDest ?? new float[Layers * rows * Hidden];
                var v = vCacheDest ?? new float[Layers * rows * Hidden];
                var logits = LogitsProvider();
                var (vals, idxs) = ExtractTop50(logits);
                return new GptEncoderOutput
                {
                    TopkValues = vals,
                    TopkIndices = idxs,
                    Logits = logits,
                    KCache = k,
                    VCache = v,
                    XLen = new[] { (long)phonemeIds.Length },
                    YLen = new[] { (long)prompts.Length },
                };
            }
        }

        private sealed class FullLogitsGptStep : IGptStep
        {
            public string ComputeBackend => "fake";
            public List<long> ReceivedTokens { get; } = new();
            public List<bool> ReceivedComputeTopK { get; } = new();
            public Func<int, long, float[]> StepLogitsProvider { get; set; }
            private int _callIndex;

            public FullLogitsGptStep(Func<int, long, float[]> stepLogitsProvider)
            {
                StepLogitsProvider = stepLogitsProvider;
            }

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
                => Step(token, kCache, vCache, xLen, yLen, idx, null, null, null, default, BatchPriority.Normal, true);

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
                float[]? kNewDest, float[]? vNewDest, float[]? logitsDest,
                CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal,
                bool computeTopK = true)
            {
                int call = Interlocked.Increment(ref _callIndex);
                ReceivedTokens.Add(token);
                ReceivedComputeTopK.Add(computeTopK);
                var raw = StepLogitsProvider(call, token);
                var logits = logitsDest ?? new float[raw.Length];
                Array.Copy(raw, logits, raw.Length);
                var (vals, idxs) = computeTopK
                    ? ExtractTop50(raw)
                    : (Array.Empty<float>(), Array.Empty<long>());
                return new GptStepOutput
                {
                    TopkValues = vals,
                    TopkIndices = idxs,
                    Logits = logits,
                    KNew = kNewDest ?? new float[StepSliceLen],
                    VNew = vNewDest ?? new float[StepSliceLen],
                    WriteIdx = xLen + yLen + idx,
                };
            }
        }

        private static (float[] Values, long[] Indices) ExtractTop50(float[] logits)
        {
            var vals = new float[50];
            var idxs = new long[50];
            var used = new bool[logits.Length];
            for (int k = 0; k < 50; k++)
            {
                float best = float.NegativeInfinity;
                int bestIdx = 0;
                for (int j = 0; j < logits.Length; j++)
                {
                    if (used[j]) continue;
                    if (logits[j] > best)
                    {
                        best = logits[j];
                        bestIdx = j;
                    }
                }
                used[bestIdx] = true;
                vals[k] = best;
                idxs[k] = bestIdx;
            }
            return (vals, idxs);
        }

        [Fact]
        public void SampleTopK_RepetitionPenalty_SignAware_PositiveAndNegativeLogits_AndDeduplicatesHistory()
        {
            using var engine = new InferenceEngineV2();

            // Positive logit: 10.0 / 2.0 = 5.0 < 6.0 (unpenalized token 20 wins).
            var posLogits = Enumerable.Repeat(-10f, 1025).ToArray();
            posLogits[10] = 10.0f;
            posLogits[20] = 6.0f;
            var (posVals, posIdxs) = ExtractTop50(posLogits);
            long pickedPos = engine.SampleTopK(posVals, posIdxs, temperature: 1.0f, topK: 1,
                previousTokens: new long[] { 10 }, repetitionPenalty: 2.0f, fullLogits: posLogits);
            Assert.Equal(20L, pickedPos);

            // Negative logit: -2.0 * 2.0 = -4.0 < -3.0 (unpenalized token 21 wins).
            var negLogits = Enumerable.Repeat(-20f, 1025).ToArray();
            negLogits[11] = -2.0f;
            negLogits[21] = -3.0f;
            var (negVals, negIdxs) = ExtractTop50(negLogits);
            long pickedNeg = engine.SampleTopK(negVals, negIdxs, temperature: 1.0f, topK: 1,
                previousTokens: new long[] { 11 }, repetitionPenalty: 2.0f, fullLogits: negLogits);
            Assert.Equal(21L, pickedNeg);

            // Duplicate tokens in history are penalized once (10.0 / 2.0 = 5.0 > 4.5), NOT 10.0 / 2^3 = 1.25.
            var dupLogits = Enumerable.Repeat(-10f, 1025).ToArray();
            dupLogits[5] = 10.0f;
            dupLogits[6] = 4.5f;
            var (dupVals, dupIdxs) = ExtractTop50(dupLogits);
            long pickedDup = engine.SampleTopK(dupVals, dupIdxs, temperature: 1.0f, topK: 1,
                previousTokens: new long[] { 5, 5, 5 }, repetitionPenalty: 2.0f, fullLogits: dupLogits);
            Assert.Equal(5L, pickedDup);
        }

        [Fact]
        public void SampleTopK_RepetitionPenalty_FullLogits_PromotesTokenOutsideTop50IntoTopK_WithoutMutatingInput()
        {
            using var engine = new InferenceEngineV2();

            var fullLogits = Enumerable.Repeat(-10f, 1025).ToArray();
            // Fill the entire Top-50 with tokens 0..49 at logit 10.0.
            var history = new List<long>(50);
            for (int i = 0; i < 50; i++)
            {
                fullLogits[i] = 10.0f;
                history.Add(i);
            }
            // Place token 200 outside Top-50 at rank 51 with logit 8.0.
            fullLogits[200] = 8.0f;
            var snapshot = (float[])fullLogits.Clone();

            var (vals, idxs) = ExtractTop50(fullLogits);
            Assert.DoesNotContain(200L, idxs);

            // After dividing 0..49 by 2.0 -> 5.0, unpenalized token 200 (8.0) becomes rank 1.
            long picked = engine.SampleTopK(vals, idxs, temperature: 1.0f, topK: 1,
                previousTokens: history, repetitionPenalty: 2.0f, fullLogits: fullLogits);
            Assert.Equal(200L, picked);

            // Caller-owned fullLogits must remain unmodified.
            Assert.Equal(snapshot, fullLogits);
        }

        [Fact]
        public void SampleTopK_RepetitionPenalty_NeverPenalizesEosToken()
        {
            using var engine = new InferenceEngineV2();

            var fullLogits = Enumerable.Repeat(-10f, 1025).ToArray();
            fullLogits[1024] = 10.0f;
            fullLogits[5] = 9.0f;
            var (vals, idxs) = ExtractTop50(fullLogits);

            // Even if 1024 is present in previousTokens, EOS must never be penalized (full logits path).
            long pickedFull = engine.SampleTopK((float[])vals.Clone(), (long[])idxs.Clone(), temperature: 1.0f, topK: 1,
                previousTokens: new long[] { 1024 }, repetitionPenalty: 2.0f, fullLogits: fullLogits);
            Assert.Equal(1024L, pickedFull);

            // Fallback path (fullLogits == null) must also exempt EOS.
            long pickedFallback = engine.SampleTopK((float[])vals.Clone(), (long[])idxs.Clone(), temperature: 1.0f, topK: 1,
                previousTokens: new long[] { 1024 }, repetitionPenalty: 2.0f, fullLogits: null);
            Assert.Equal(1024L, pickedFallback);
        }

        [Fact]
        public void SampleTopK_RepetitionPenalty_NullFullLogits_FallsBackToTop50AndReranks()
        {
            using var engine = new InferenceEngineV2();

            // Positive logit fallback: token 42 (10.0 / 2.0 = 5.0) drops below token 99 (8.0).
            var (vals, idxs) = MakeDescendingTop50(topToken: 42, topLogit: 10.0f, restLogit: 8.0f);
            idxs[1] = 99;
            vals[1] = 8.0f;
            long pickedPos = engine.SampleTopK(vals, idxs, temperature: 1.0f, topK: 1,
                previousTokens: new long[] { 42 }, repetitionPenalty: 2.0f, fullLogits: null);
            Assert.Equal(99L, pickedPos);

            // Negative logit fallback: token 42 (-2.0 * 2.0 = -4.0) drops below token 99 (-3.0).
            var negVals = Enumerable.Repeat(-20f, 50).ToArray();
            var negIdxs = Enumerable.Range(0, 50).Select(i => (long)i).ToArray();
            negVals[0] = -2.0f;
            negIdxs[0] = 42;
            negVals[1] = -3.0f;
            negIdxs[1] = 99;
            long pickedNeg = engine.SampleTopK(negVals, negIdxs, temperature: 1.0f, topK: 1,
                previousTokens: new long[] { 42 }, repetitionPenalty: 2.0f, fullLogits: null);
            Assert.Equal(99L, pickedNeg);
        }

        [Fact]
        public void SampleTopK_RepetitionPenaltyOneOrLess_IsBitForBitNoOp()
        {
            using var baselineEngine = new InferenceEngineV2();
            using var penaltyOneEngine = new InferenceEngineV2();
            using var penaltyBelowOneEngine = new InferenceEngineV2();
            SetPrivateField(baselineEngine, "_random", new Random(2026));
            SetPrivateField(penaltyOneEngine, "_random", new Random(2026));
            SetPrivateField(penaltyBelowOneEngine, "_random", new Random(2026));

            var fullLogits = new float[1025];
            for (int i = 0; i < 1025; i++)
                fullLogits[i] = 5.0f - i * 0.01f;
            var (baseVals, baseIdxs) = ExtractTop50(fullLogits);
            var history = new long[] { 0, 1, 2, 3, 4, 5 };

            for (int trial = 0; trial < 100; trial++)
            {
                long a = baselineEngine.SampleTopK((float[])baseVals.Clone(), baseIdxs, temperature: 0.9f, topK: 15);
                long b = penaltyOneEngine.SampleTopK((float[])baseVals.Clone(), baseIdxs, temperature: 0.9f, topK: 15,
                    previousTokens: history, repetitionPenalty: 1.0f, fullLogits: fullLogits, topP: 1.0f);
                long c = penaltyBelowOneEngine.SampleTopK((float[])baseVals.Clone(), baseIdxs, temperature: 0.9f, topK: 15,
                    previousTokens: history, repetitionPenalty: 0.5f, fullLogits: fullLogits, topP: 1.0f);

                Assert.Equal(a, b);
                Assert.Equal(a, c);
            }
        }

        [Fact]
        public void SampleTopK_TopP_NucleusFiltering_RestrictsCandidates_AndTopPOneMatchesBaseline()
        {
            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_random", new Random(314));

            // After softmax (T=1): token 0 ~0.82, token 1 ~0.11, tokens 2..14 share ~0.07.
            // With topP = 0.90, cumulative reaches >= 0.90 at token 1, so only tokens 0 and 1 can be sampled.
            var fullLogits = Enumerable.Repeat(-10f, 1025).ToArray();
            fullLogits[0] = 4.0f;
            fullLogits[1] = 2.0f;
            for (int i = 2; i < 15; i++)
                fullLogits[i] = -1.0f;
            var (vals, idxs) = ExtractTop50(fullLogits);

            var seen = new HashSet<long>();
            for (int trial = 0; trial < 200; trial++)
            {
                long tok = engine.SampleTopK((float[])vals.Clone(), idxs, temperature: 1.0f, topK: 15,
                    previousTokens: null, repetitionPenalty: 1.0f, fullLogits: fullLogits, topP: 0.90f);
                Assert.True(tok == 0L || tok == 1L, $"Expected token in nucleus {{0, 1}}, got {tok}");
                seen.Add(tok);
            }
            Assert.Contains(0L, seen);
            Assert.Contains(1L, seen);
        }

        [Fact]
        public void InferTokens_RepetitionPenalty_BreaksLoop_AndResetsHistoryOnRetry()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();

            // Constant logits distribution: 7 (10f) > 8 (8f) > 9 (7f) > EOS 1024 (6f) > rest (-10f).
            // With penalty=2.0 and topK=1:
            //   step 0 -> 7 (10f)
            // Every step returns identical logits where tokens 10..17 are > 6f and EOS (1024) = 6f.
            // Without repetition penalty, greedy topK=1 would loop on token 10 forever.
            // With repetitionPenalty=2.0f, each emitted token drops below 6f (<= 11.7f / 2 = 5.85f),
            // progressing cleanly through [10, 11, 12, 13, 14, 15, 16, 17] (8 tokens >= minExpectedTokens=8) -> EOS 1024.
            float[] MakeLoopLogits()
            {
                var l = Enumerable.Repeat(-10f, 1025).ToArray();
                for (int i = 0; i < 8; i++)
                    l[10 + i] = 11.7f - i * 0.5f; // 11.7, 11.2, ..., 8.2 (all / 2 < 6.0)
                l[1024] = 6.0f;
                return l;
            }

            var encoder = new FullLogitsGptEncoder(MakeLoopLogits);
            int stepCall = 0;
            var step = new FullLogitsGptStep((call, _) =>
            {
                stepCall = call;
                // On attempt 1 (call 1), force immediate EOS so retry is triggered (only 1 token < minExpectedTokens=8).
                if (call == 1)
                {
                    var eos = Enumerable.Repeat(-10f, 1025).ToArray();
                    eos[1024] = 20f;
                    return eos;
                }
                return MakeLoopLogits();
            });

            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_kvCachePool", pool);
            SetPrivateField(engine, "_config", new TTSConfig());

            var refPhones = new long[] { 1, 2 };
            var tgtPhones = new long[] { 3, 4, 5 }; // CalculateMinExpectedTokens floor is 8
            var refBert = new float[1024, 2];
            var tgtBert = new float[1024, 3];
            var prompts = new long[] { 5, 6 };

            var opts = new TtsOptions { MaxRetries = 3, MinTokenMultiplierChinese = 1.0f, RepetitionPenalty = 2.0f };
            var result = engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, prompts, options: opts, topK: 1, temperature: 1.0f);

            // Attempt 1 emitted [10] then EOS (retried).
            // Attempt 2 reset history, so step 0 picked 10 again, then penalty broke the loop into [10..17] -> EOS.
            Assert.Equal(new long[] { 10, 11, 12, 13, 14, 15, 16, 17 }, result);
            Assert.True(stepCall >= 9);
            Assert.Equal(2, pool.Count);
        }

        [Fact]
        public async Task InferStream_RepetitionPenalty_BreaksLoop()
        {
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 8, arrayLength: KvCacheLen);
            using var engine = new InferenceEngineV2();

            float[] MakeLoopLogits()
            {
                var l = Enumerable.Repeat(-10f, 1025).ToArray();
                for (int i = 0; i < 8; i++)
                    l[20 + i] = 11.7f - i * 0.5f; // 11.7 .. 8.2 (all / 2 < 6.0)
                l[1024] = 6.0f;
                return l;
            }

            var encoder = new FullLogitsGptEncoder(MakeLoopLogits);
            var step = new FullLogitsGptStep((_, _) => MakeLoopLogits());
            var sovits = new SilentRetrySovits();

            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);
            SetPrivateField(engine, "_kvCachePool", pool);
            SetPrivateField(engine, "_config", new TTSConfig { StreamPipeline = false });

            var refPhones = new long[] { 1, 2 };
            var tgtPhones = new long[] { 3, 4, 5 };
            var refBert = new float[1024, 2];
            var tgtBert = new float[1024, 3];
            var prompts = new long[] { 5, 6 };
            var referSpec = new float[1025, 4];

            var opts = new TtsOptions { MaxRetries = 3, MinTokenMultiplierChinese = 1.0f, Speed = 1.2f, RepetitionPenalty = 2.0f };
            await foreach (var _ in engine.InferStream(
                refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null,
                options: opts, topK: 1, temperature: 1.0f, speed: 1.2f, chunkSize: 10))
            {
            }

            // Repetition penalty breaks the greedy loop cleanly through [20..27] before hitting EOS (1024).
            Assert.Equal(new long[] { 20, 21, 22, 23, 24, 25, 26, 27 }, step.ReceivedTokens);
            Assert.NotEmpty(step.ReceivedComputeTopK);
            Assert.All(step.ReceivedComputeTopK, flag => Assert.False(flag));
            Assert.Equal(2, pool.Count);
        }

        [Fact]
        public void InferTokens_PassesComputeTopKFlag_AccordingToPenaltyAndTopP()
        {
            static float[] MakeSequenceLogits(int call)
            {
                var l = Enumerable.Repeat(-10f, 1025).ToArray();
                if (call >= 8)
                    l[1024] = 20f;
                else
                    l[30 + call] = 20f;
                return l;
            }

            List<bool> RunWithOptions(TtsOptions opts)
            {
                using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
                using var engine = new InferenceEngineV2();
                var encoder = new FullLogitsGptEncoder(() => MakeSequenceLogits(0));
                var step = new FullLogitsGptStep((call, _) => MakeSequenceLogits(call));

                SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
                SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
                SetPrivateField(engine, "_kvCachePool", pool);
                SetPrivateField(engine, "_config", new TTSConfig());

                var refPhones = new long[] { 1, 2 };
                var tgtPhones = new long[] { 3, 4, 5 };
                var refBert = new float[1024, 2];
                var tgtBert = new float[1024, 3];
                var prompts = new long[] { 5, 6 };

                var tokens = engine.InferTokens(refPhones, refBert, tgtPhones, tgtBert, prompts, options: opts, topK: 1, temperature: 1.0f);
                Assert.Equal(8, tokens.Length);
                return step.ReceivedComputeTopK;
            }

            // Default repetition penalty (> 1.0f) skips Top-50 extraction on every gpt_step call.
            var penaltyFlags = RunWithOptions(new TtsOptions { MaxRetries = 1, MinTokenMultiplierChinese = 1.0f, RepetitionPenalty = 1.35f, TopP = 1.0f });
            Assert.NotEmpty(penaltyFlags);
            Assert.All(penaltyFlags, f => Assert.False(f));

            // Top-P in (0, 1) without repetition penalty also skips Top-50 extraction.
            var topPFlags = RunWithOptions(new TtsOptions { MaxRetries = 1, MinTokenMultiplierChinese = 1.0f, RepetitionPenalty = 1.0f, TopP = 0.9f });
            Assert.NotEmpty(topPFlags);
            Assert.All(topPFlags, f => Assert.False(f));

            // Neither penalty nor Top-P active: preserves Top-50 fast path.
            var fastPathFlags = RunWithOptions(new TtsOptions { MaxRetries = 1, MinTokenMultiplierChinese = 1.0f, RepetitionPenalty = 1.0f, TopP = 1.0f });
            Assert.NotEmpty(fastPathFlags);
            Assert.All(fastPathFlags, f => Assert.True(f));
        }

        [Fact]
        public void ApplySoftEosNudge_EmptyTopK_ChecksFullLogitsTop50WithExactTieBreaking()
        {
            // EOS at rank 49 (49 tokens strictly greater) -> nudged.
            var rank49 = Enumerable.Repeat(-10f, 1025).ToArray();
            for (int i = 0; i < 49; i++) rank49[i] = 5.0f;
            rank49[1024] = 1.0f;
            InferenceEngineV2.ApplySoftEosNudge(Array.Empty<float>(), Array.Empty<long>(),
                generatedCount: 160, minExpectedTokens: 20, softMaxTokens: 150, fullLogits: rank49);
            Assert.Equal(1.0f + 1.1f, rank49[1024], precision: 5);

            // EOS at rank 50 (49 tokens strictly greater + 1 equal token at lower index 49) -> NOT nudged.
            var rank50Tie = Enumerable.Repeat(-10f, 1025).ToArray();
            for (int i = 0; i < 49; i++) rank50Tie[i] = 5.0f;
            rank50Tie[49] = 1.0f;
            rank50Tie[1024] = 1.0f;
            InferenceEngineV2.ApplySoftEosNudge(Array.Empty<float>(), Array.Empty<long>(),
                generatedCount: 160, minExpectedTokens: 20, softMaxTokens: 150, fullLogits: rank50Tie);
            Assert.Equal(1.0f, rank50Tie[1024]);

            // EOS is NaN -> NOT nudged.
            var nanEos = Enumerable.Repeat(-10f, 1025).ToArray();
            nanEos[1024] = float.NaN;
            InferenceEngineV2.ApplySoftEosNudge(Array.Empty<float>(), Array.Empty<long>(),
                generatedCount: 160, minExpectedTokens: 20, softMaxTokens: 150, fullLogits: nanEos);
            Assert.True(float.IsNaN(nanEos[1024]));

            // Before softMaxTokens -> NOT nudged.
            var early = Enumerable.Repeat(-10f, 1025).ToArray();
            early[1024] = 10.0f;
            InferenceEngineV2.ApplySoftEosNudge(Array.Empty<float>(), Array.Empty<long>(),
                generatedCount: 149, minExpectedTokens: 20, softMaxTokens: 150, fullLogits: early);
            Assert.Equal(10.0f, early[1024]);
        }

        [Fact]
        public void SampleTopK_PureTopP_LargeK_MatchesExactTieBreakingAndHandlesNaN()
        {
            // 1. Equal logits with topK <= 0 and tiny topP must always pick the lowest token ID (ascending tie-break).
            using (var tieEngine = new InferenceEngineV2())
            {
                SetPrivateField(tieEngine, "_random", new Random(77));
                var tieLogits = Enumerable.Repeat(-50f, 1025).ToArray();
                tieLogits[300] = 5.0f;
                tieLogits[100] = 5.0f;
                tieLogits[200] = 5.0f;
                tieLogits[50] = float.NaN; // NaN must sort after finite values and not throw.

                for (int trial = 0; trial < 50; trial++)
                {
                    long tok = tieEngine.SampleTopK(Array.Empty<float>(), Array.Empty<long>(),
                        temperature: 1.0f, topK: 0, previousTokens: null, repetitionPenalty: 1.0f,
                        fullLogits: tieLogits, topP: 0.01f);
                    Assert.Equal(100L, tok);
                }
            }

            // 2. Compare full-vocabulary Top-P (topK = 0 -> k = 1025 > 64) against a reference O(V^2) scan
            //    with ties across 200 trials using identical RNG seeds.
            static long ReferenceFullVocabTopP(float[] fullLogits, float temperature, float topP, Random rng)
            {
                int vocab = fullLogits.Length;
                var vals = new float[vocab];
                var idxs = new long[vocab];
                var used = new bool[vocab];
                for (int i = 0; i < vocab; i++)
                {
                    float best = float.NegativeInfinity;
                    int bestIdx = -1;
                    for (int j = 0; j < vocab; j++)
                    {
                        if (used[j]) continue;
                        float v = fullLogits[j];
                        if (bestIdx < 0 || v > best)
                        {
                            best = v;
                            bestIdx = j;
                        }
                    }
                    used[bestIdx] = true;
                    vals[i] = best;
                    idxs[i] = bestIdx;
                }

                if (Math.Abs(temperature - 1.0f) > 0.001f)
                    for (int i = 0; i < vocab; i++) vals[i] /= temperature;
                float maxVal = vals[0];
                for (int i = 1; i < vocab; i++)
                    if (vals[i] > maxVal) maxVal = vals[i];
                float sum = 0f;
                for (int i = 0; i < vocab; i++)
                {
                    vals[i] = MathF.Exp(vals[i] - maxVal);
                    sum += vals[i];
                }
                for (int i = 0; i < vocab; i++) vals[i] /= sum;

                float cum = 0f;
                int sampleCount = 0;
                for (int i = 0; i < vocab; i++)
                {
                    cum += vals[i];
                    sampleCount = i + 1;
                    if (cum >= topP) break;
                }
                float r = (float)rng.NextDouble() * cum;
                float running = 0f;
                for (int i = 0; i < sampleCount; i++)
                {
                    running += vals[i];
                    if (r <= running) return idxs[i];
                }
                return idxs[sampleCount - 1];
            }

            var logits = new float[1025];
            for (int i = 0; i < 1025; i++)
                logits[i] = ((i * 37) % 19) * 0.25f - 2.0f; // Intentional repeated values for tie-breaking

            using var engine = new InferenceEngineV2();
            SetPrivateField(engine, "_random", new Random(202604));
            var refRng = new Random(202604);

            for (int trial = 0; trial < 200; trial++)
            {
                long actual = engine.SampleTopK(Array.Empty<float>(), Array.Empty<long>(),
                    temperature: 0.85f, topK: 0, previousTokens: null, repetitionPenalty: 1.0f,
                    fullLogits: logits, topP: 0.85f);
                long expected = ReferenceFullVocabTopP(logits, temperature: 0.85f, topP: 0.85f, refRng);
                Assert.Equal(expected, actual);
            }
        }

        private sealed class SilentRetrySovits : ISovits
        {
            public string ComputeBackend => "fake";
            public float[] Synthesize(long[] predSemantic, long[] textSeq, float[] referSpecFlat, int specLen, float[]? svEmb, float noiseScale)
                => Array.Empty<float>();
            public float[] Synthesize(long[] predSemantic, long[] textSeq, float[] referSpecFlat, int specLen, float[]? svEmb, float noiseScale, float speed)
                => Array.Empty<float>();
            public IVitsStream CreateStream(long[] textSeq, float[] referSpecFlat, int specLen, float[]? svEmb, float noiseScale)
                => new SilentVitsStream();

            private sealed class SilentVitsStream : IVitsStream
            {
                public float[] Push(long[] newCodes, bool isFinal) => Array.Empty<float>();
                public void Dispose() { }
            }
        }
    }
}

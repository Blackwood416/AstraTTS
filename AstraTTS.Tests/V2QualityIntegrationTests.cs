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
    public class V2QualityIntegrationTests
    {
        private const int Layers = 24;
        private const int Hidden = 512;
        private const int CacheSeq = 128;
        private static readonly int[] CompactShape = { Layers, 1, CacheSeq, Hidden };
        private static readonly int CacheLength = Layers * CacheSeq * Hidden;

        private static void SetPrivateField(object target, string name, object? value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(field);
            field!.SetValue(target, value);
        }

        private sealed class FakeEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";
            public long FirstToken { get; set; } = 7;

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
                => Build(phonemeIds.Length, prompts.Length, new float[CacheLength], new float[CacheLength]);

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
                float[]? kCacheDest, float[]? vCacheDest)
                => Build(phonemeIds.Length, prompts.Length,
                    kCacheDest ?? new float[CacheLength],
                    vCacheDest ?? new float[CacheLength]);

            private GptEncoderOutput Build(int xLen, int yLen, float[] k, float[] v)
            {
                var vals = new float[50];
                var idx = new long[50];
                vals[0] = 100f;
                idx[0] = FirstToken;
                for (int i = 1; i < 50; i++)
                {
                    vals[i] = -100f;
                    idx[i] = i;
                }
                return new GptEncoderOutput
                {
                    TopkValues = vals,
                    TopkIndices = idx,
                    KCache = k,
                    VCache = v,
                    XLen = new[] { (long)xLen },
                    YLen = new[] { (long)yLen },
                };
            }
        }

        private sealed class ScriptedStep : IGptStep
        {
            private readonly Func<int, long> _nextToken;
            private int _calls;
            public int Calls => Volatile.Read(ref _calls);

            public ScriptedStep(Func<int, long> nextToken) => _nextToken = nextToken;
            public string ComputeBackend => "fake";

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
                => Step(token, kCache, vCache, xLen, yLen, idx, null, null);

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
                float[]? kNewDest, float[]? vNewDest)
            {
                int call = Interlocked.Increment(ref _calls);
                long next = _nextToken(call);
                var vals = new float[50];
                var idxs = new long[50];
                vals[0] = 100f;
                idxs[0] = next;
                for (int i = 1; i < 50; i++)
                {
                    vals[i] = -100f;
                    idxs[i] = i;
                }
                return new GptStepOutput
                {
                    TopkValues = vals,
                    TopkIndices = idxs,
                    KNew = kNewDest ?? new float[Layers * Hidden],
                    VNew = vNewDest ?? new float[Layers * Hidden],
                    WriteIdx = xLen + yLen + idx,
                };
            }
        }

        private sealed class TinySovits : ISovits
        {
            public int CreateStreamCalls;
            public string ComputeBackend => "fake";

            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen,
                float[]? svEmb, float noiseScale)
                => Enumerable.Repeat(0.1f, 160).ToArray();

            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen,
                float[]? svEmb, float noiseScale)
            {
                Interlocked.Increment(ref CreateStreamCalls);
                return new StreamImpl();
            }

            private sealed class StreamImpl : IVitsStream
            {
                public float[] Push(long[] newCodes, bool isFinal)
                    => newCodes.Length == 0 ? Array.Empty<float>() : Enumerable.Repeat(0.1f, 160).ToArray();
                public void Dispose() { }
            }
        }

        private static (InferenceEngineV2 Engine, FakeEncoder Encoder, ScriptedStep Step, TinySovits Sovits) CreateEngine(
            Func<int, long> nextToken, TTSConfig? config = null)
        {
            var engine = new InferenceEngineV2();
            var encoder = new FakeEncoder();
            var step = new ScriptedStep(nextToken);
            var sovits = new TinySovits();
            SetPrivateField(engine, "_kvCacheShape", CompactShape);
            SetPrivateField(engine, "_maxKvLen", CacheSeq);
            SetPrivateField(engine, "_config", config ?? new TTSConfig { StreamPipeline = false });
            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);
            return (engine, encoder, step, sovits);
        }

        private static (long[] RefPhones, float[,] RefBert, long[] TargetPhones, float[,] TargetBert, long[] Prompts, float[,] ReferSpec) Inputs()
        {
            return (
                new long[] { 1, 2 },
                new float[1024, 2],
                new long[] { 3, 4 },
                new float[1024, 2],
                new long[] { 5, 6 },
                new float[1025, 4]);
        }

        [Fact]
        public void InferTokens_IdenticalTokenRun_TriggersQualityGuardAndTrimsTail()
        {
            var (engine, _, step, _) = CreateEngine(_ => 42L);
            using (engine)
            {
                var inp = Inputs();
                var opts = new TtsOptions { MaxRetries = 1, MinTokenMultiplierChinese = 0.1f };
                var tokens = engine.InferTokens(
                    inp.RefPhones, inp.RefBert, inp.TargetPhones, inp.TargetBert, inp.Prompts,
                    options: opts, topK: 1, temperature: 0.5f);

                Assert.True(tokens.Length > 0, $"Expected retained prefix tokens, got {tokens.Length}");
                Assert.True(tokens.Length <= 63, $"Identical token guard should stop by 63 tokens, got {tokens.Length}");
                Assert.True(tokens.Count(t => t == 42) <= 62, "Triggering token should not be appended.");
                Assert.True(step.Calls <= 63);
            }
        }

        [Fact]
        public void InferTokens_PeriodicLoop_TriggersQualityGuardAndTrimsRepeatedCycles()
        {
            long[] pattern = { 11, 12, 13, 14 };
            var (engine, _, step, _) = CreateEngine(call => pattern[(call - 1) % pattern.Length]);
            using (engine)
            {
                var inp = Inputs();
                var opts = new TtsOptions { MaxRetries = 1, MinTokenMultiplierChinese = 0.1f };
                var tokens = engine.InferTokens(
                    inp.RefPhones, inp.RefBert, inp.TargetPhones, inp.TargetBert, inp.Prompts,
                    options: opts, topK: 1, temperature: 0.5f);

                // First token from encoder is 7, then 4-token pattern repeats; guard stops at 3 cycles
                // and trimming keeps at most the first cycle of the loop.
                Assert.True(tokens.Length > 0 && tokens.Length <= 16,
                    $"Periodic loop should be stopped/trimmed early, got {tokens.Length}: [{string.Join(",", tokens)}]");
                Assert.True(step.Calls <= 16, $"Step calls should stop early, got {step.Calls}");
            }
        }

        [Fact]
        public void InferTokens_QualityGuardsDisabled_PreservesLegacyTokenCount()
        {
            var config = new TTSConfig { StreamPipeline = false };
            config.Inference.EnableQualityGuards = false;
            config.Inference.QualityGuardMaxIdenticalTokens = 16;
            var (engine, _, step, _) = CreateEngine(call => call >= 80 ? 1024L : 42L, config);
            using (engine)
            {
                var inp = Inputs();
                var opts = new TtsOptions { MaxRetries = 1, MinTokenMultiplierChinese = 0.1f };
                var tokens = engine.InferTokens(
                    inp.RefPhones, inp.RefBert, inp.TargetPhones, inp.TargetBert, inp.Prompts,
                    options: opts, topK: 1, temperature: 0.5f);

                Assert.Equal(80, tokens.Length);
                Assert.True(step.Calls >= 80);
            }
        }

        [Fact]
        public async Task InferStream_V2Native_QualityGuardRetriesBeforeFirstAudio_WhenAutoRetryEnabled()
        {
            var config = new TTSConfig { StreamPipeline = false };
            config.Inference.MaxRetries = 1;
            config.Inference.MinTokenMultiplierChinese = 0.1f;
            config.Inference.EnableQualityGuards = true;
            config.Inference.QualityGuardMaxIdenticalTokens = 16;
            config.Inference.QualityGuardAutoRetry = true;
            config.Inference.QualityGuardMaxRetries = 1;

            // Attempt 1: initial encoder token 7 + 16 loop tokens 42 -> guard stops when the
            // identical 42 run reaches 16 (< chunkSize 24, so no audio is emitted).
            // Attempt 2 (call > 16): unique tokens then EOS.
            var (engine, _, step, sovits) = CreateEngine(call =>
            {
                if (call <= 16) return 42L;
                int n = call - 16;
                return n >= 12 ? 1024L : (20L + n);
            }, config);

            using (engine)
            {
                var inp = Inputs();
                var opts = new TtsOptions { StreamingChunkSize = 24, MaxRetries = 1, MinTokenMultiplierChinese = 0.1f };
                var chunks = new List<float[]>();
                await foreach (var chunk in engine.InferStream(
                    inp.RefPhones, inp.RefBert, inp.TargetPhones, inp.TargetBert, inp.Prompts, inp.ReferSpec,
                    svEmb: null, options: opts, chunkSize: 24, cancellationToken: CancellationToken.None))
                {
                    chunks.Add(chunk);
                }

                Assert.NotEmpty(chunks);
                Assert.Equal(2, sovits.CreateStreamCalls);
                Assert.True(step.Calls > 16, $"Expected second attempt after early guard retry, calls={step.Calls}");
            }
        }
    }
}

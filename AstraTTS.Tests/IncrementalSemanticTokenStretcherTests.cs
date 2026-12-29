using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    public class IncrementalSemanticTokenStretcherTests
    {
        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Private field not found: {name}");
            field.SetValue(target, value);
        }

        // ============================================================
        // 1. IncrementalSemanticTokenStretcher exact parity & immutability
        // ============================================================

        [Theory]
        [InlineData(0.5f)]
        [InlineData(0.7f)]
        [InlineData(0.8f)]
        [InlineData(0.99f)]
        [InlineData(1.0f)]
        [InlineData(1.01f)]
        [InlineData(1.25f)]
        [InlineData(1.5f)]
        [InlineData(2.0f)]
        [InlineData(3.0f)]
        public void IncrementalStretcher_MatchesStretchSemanticTokens_AndNeverMutatesPrefix(float speed)
        {
            int[] lengths = { 0, 1, 2, 3, 4, 5, 17, 20, 24, 50, 100, 300 };
            foreach (int len in lengths)
            {
                long[] raw = Enumerable.Range(10, len).Select(i => (long)i).ToArray();
                long[] expected = InferenceEngineV2.StretchSemanticTokens(raw, speed);

                var stretcher = new IncrementalSemanticTokenStretcher(speed);
                var prevSnapshot = new List<long>();

                for (int i = 0; i < raw.Length; i++)
                {
                    stretcher.Append(raw[i]);
                    var current = stretcher.StretchedTokens;

                    // Monotonic growth and immutability of all previously emitted tokens.
                    Assert.True(current.Count >= prevSnapshot.Count);
                    Assert.True(current.Count <= expected.Length,
                        $"Emitted {current.Count} tokens before EOS, exceeding final expected length {expected.Length} (len={len}, speed={speed})");

                    for (int j = 0; j < prevSnapshot.Count; j++)
                        Assert.Equal(prevSnapshot[j], current[j]);

                    for (int j = 0; j < current.Count; j++)
                        Assert.Equal(expected[j], current[j]);

                    prevSnapshot = new List<long>(current);
                }

                stretcher.FinalizeStream();
                // Idempotent finalize
                stretcher.FinalizeStream();

                Assert.True(stretcher.IsFinalized);
                Assert.Equal(expected, stretcher.StretchedTokens.ToArray());
            }
        }

        [Fact]
        public void IncrementalStretcher_AppendAfterFinalize_Throws()
        {
            var stretcher = new IncrementalSemanticTokenStretcher(1.25f);
            stretcher.Append(42);
            stretcher.FinalizeStream();
            Assert.Throws<InvalidOperationException>(() => stretcher.Append(43));
        }

        [Theory]
        [InlineData(0f)]
        [InlineData(-0.5f)]
        [InlineData(-1f)]
        [InlineData(float.NaN)]
        [InlineData(float.PositiveInfinity)]
        [InlineData(float.NegativeInfinity)]
        [InlineData(1e-6f)]
        [InlineData(0.05f)]
        public void InvalidSpeed_ThrowsArgumentOutOfRangeException(float badSpeed)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new IncrementalSemanticTokenStretcher(badSpeed));
        }

        // ============================================================
        // 2. V2 native streaming with non-unit speeds
        // ============================================================

        private sealed class FakeGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
            {
                var topkVals = new float[50];
                Array.Fill(topkVals, -1e9f);
                var topkIdx = new long[50];
                topkVals[0] = 10.0f;
                topkIdx[0] = 10;

                return new GptEncoderOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KCache = new float[24 * 1024 * 512],
                    VCache = new float[24 * 1024 * 512],
                    XLen = new long[] { phonemeIds.Length },
                    YLen = new long[] { prompts.Length }
                };
            }
        }

        private sealed class FakeGptStep : IGptStep
        {
            public string ComputeBackend => "fake";
            public int ValidTokenCount { get; set; } = 60;

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
            {
                var topkVals = new float[50];
                Array.Fill(topkVals, -1e9f);
                var topkIdx = new long[50];
                topkVals[0] = 10.0f;
                topkIdx[0] = (idx + 1 >= ValidTokenCount) ? 1024 : (11 + idx);
                return new GptStepOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KNew = new float[24 * 512],
                    VNew = new float[24 * 512],
                    WriteIdx = xLen + yLen + idx
                };
            }
        }

        private sealed class RecordingV2Sovits : ISovits
        {
            public const int SamplesPerCode = 1280;
            public string ComputeBackend => "fake";
            public int CreateStreamCalls;
            public int SynthesizeCalls;
            public readonly List<(long[] Codes, bool IsFinal)> StreamPushes = new();
            public bool StreamDisposed;
            public Action<int>? OnPush;

            public float[] Synthesize(long[] semanticCodes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale = 0.35f)
            {
                Interlocked.Increment(ref SynthesizeCalls);
                var pcm = new float[semanticCodes.Length * SamplesPerCode];
                Array.Fill(pcm, 0.25f);
                return pcm;
            }

            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale = 0.35f)
            {
                Interlocked.Increment(ref CreateStreamCalls);
                return new RecordingStream(this);
            }

            private sealed class RecordingStream : IThreadedVitsStream
            {
                private readonly RecordingV2Sovits _owner;
                private int _pushCount;
                public int MaxThreads { get; set; }

                public RecordingStream(RecordingV2Sovits owner) => _owner = owner;

                public float[] Push(long[] newCodes, bool isFinal) => Push(newCodes, isFinal, CancellationToken.None);

                public float[] Push(long[] newCodes, bool isFinal, CancellationToken cancellationToken)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int call = Interlocked.Increment(ref _pushCount);
                    _owner.OnPush?.Invoke(call);
                    var copy = (long[])newCodes.Clone();
                    lock (_owner.StreamPushes)
                    {
                        _owner.StreamPushes.Add((copy, isFinal));
                    }
                    var pcm = new float[copy.Length * SamplesPerCode];
                    Array.Fill(pcm, 0.25f);
                    return pcm;
                }

                public void Dispose() => _owner.StreamDisposed = true;
            }
        }

        private static (InferenceEngineV2 Engine, RecordingV2Sovits Sovits) CreateFakeV2Engine(
            int validTokens = 60, bool streamPipeline = false)
        {
            var config = new TTSConfig { StreamPipeline = streamPipeline };
            config.Inference.MaxRetries = 1;
            config.Inference.MinTokenMultiplierChinese = 0.1f;
            config.Inference.MinTokenMultiplierEnglish = 0.1f;
            config.Inference.MinTokenMultiplierJapanese = 0.1f;
            config.Inference.MinTokenMultiplierOther = 0.1f;

            var engine = new InferenceEngineV2();
            var sovits = new RecordingV2Sovits();

            SetPrivateField(engine, "_config", config);
            SetPrivateField(engine, "_isV5", false);
            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)new FakeGptEncoder());
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)new FakeGptStep { ValidTokenCount = validTokens });
            SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);

            return (engine, sovits);
        }

        [Theory]
        [InlineData(0.5f, false)]
        [InlineData(0.8f, false)]
        [InlineData(1.25f, false)]
        [InlineData(2.0f, false)]
        [InlineData(0.5f, true)]
        [InlineData(0.8f, true)]
        [InlineData(1.25f, true)]
        [InlineData(2.0f, true)]
        public async Task InferStream_V2NonUnitSpeed_UsesCreateStreamWithStretchedDeltas_AndMatchesRunSoVITS(
            float speed, bool streamPipeline)
        {
            const int validTokens = 60;
            var (engine, sovits) = CreateFakeV2Engine(validTokens: validTokens, streamPipeline: streamPipeline);
            using (engine)
            {
                long[] refPhones = { 1, 2, 3, 4 };
                long[] targetPhones = { 5, 6, 7, 8 };
                var refBert = new float[1024, refPhones.Length];
                var targetBert = new float[1024, targetPhones.Length];
                long[] promptCodes = { 1, 2, 3 };
                var referSpec = new float[1025, 4];
                var langTags = Enumerable.Repeat(PhoneLanguage.Chinese, targetPhones.Length).ToArray();
                var options = new TtsOptions { Speed = speed, MaxRetries = 1 };

                var streamedChunks = new List<float[]>();
                await foreach (var chunk in engine.InferStream(
                    refPhones, refBert, targetPhones, targetBert,
                    promptCodes, referSpec, null,
                    langTags, options, speed: speed, chunkSize: 24))
                {
                    streamedChunks.Add(chunk);
                }

                // Must use native V2 CreateStream and never fall back to legacy RunSoVITS Synthesize.
                Assert.Equal(1, sovits.CreateStreamCalls);
                Assert.Equal(0, sovits.SynthesizeCalls);
                Assert.True(sovits.StreamDisposed);
                Assert.NotEmpty(sovits.StreamPushes);
                Assert.True(sovits.StreamPushes[^1].IsFinal);

                // Concatenated incremental deltas must exactly match StretchSemanticTokens(rawTokens, speed).
                long[] rawTokens = Enumerable.Range(10, validTokens).Select(i => (long)i).ToArray();
                long[] expectedStretched = InferenceEngineV2.StretchSemanticTokens(rawTokens, speed);
                long[] pushedCodes = sovits.StreamPushes.SelectMany(p => p.Codes).ToArray();
                Assert.Equal(expectedStretched, pushedCodes);

                // Total streamed PCM samples must match non-streaming RunSoVITS at the same speed.
                float[] nonStreamAudio = engine.RunSoVITS(rawTokens, targetPhones, referSpec, null, speed: speed);
                Assert.Equal(nonStreamAudio.Length, streamedChunks.Sum(c => c.Length));
            }
        }

        [Theory]
        [InlineData(0f)]
        [InlineData(-1f)]
        [InlineData(float.NaN)]
        [InlineData(float.PositiveInfinity)]
        [InlineData(1e-5f)]
        public async Task InferStream_InvalidSpeed_ThrowsArgumentOutOfRangeException(float badSpeed)
        {
            var (engine, sovits) = CreateFakeV2Engine(validTokens: 10, streamPipeline: false);
            using (engine)
            {
                await Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () =>
                {
                    await foreach (var _ in engine.InferStream(
                        new long[] { 1, 2 }, new float[1024, 2],
                        new long[] { 3, 4 }, new float[1024, 2],
                        new long[] { 5, 6 }, new float[1025, 4], null,
                        speed: badSpeed))
                    {
                    }
                });

                Assert.Equal(0, sovits.CreateStreamCalls);
                Assert.Equal(0, sovits.SynthesizeCalls);
            }
        }

        [Fact]
        public async Task InferStream_V2NonUnitSpeed_PipelinedCancellation_CleansUpStream()
        {
            var (engine, sovits) = CreateFakeV2Engine(validTokens: 120, streamPipeline: true);
            using (engine)
            using (var cts = new CancellationTokenSource())
            {
                sovits.OnPush = call =>
                {
                    if (call == 2) cts.Cancel();
                };

                await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
                {
                    await foreach (var _ in engine.InferStream(
                        new long[] { 1, 2 }, new float[1024, 2],
                        new long[] { 3, 4 }, new float[1024, 2],
                        new long[] { 5, 6 }, new float[1025, 4], null,
                        speed: 0.8f, chunkSize: 24, cancellationToken: cts.Token))
                    {
                    }
                });

                Assert.Equal(1, sovits.CreateStreamCalls);
                Assert.Equal(0, sovits.SynthesizeCalls);
                Assert.True(sovits.StreamDisposed);
            }
        }
    }
}

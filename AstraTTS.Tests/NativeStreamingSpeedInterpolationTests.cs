using System;
using System.Collections.Generic;
using System.IO;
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
    public class NativeStreamingSpeedInterpolationTests
    {
        private const int KvCacheLen = 24 * 1024 * 512;

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Private field not found: {name}");
            field.SetValue(target, value);
        }

        // ============================================================
        // 1. SemanticTokenResampler unit & parity tests
        // ============================================================

        [Theory]
        [InlineData(0.5f)]
        [InlineData(0.75f)]
        [InlineData(0.8f)]
        [InlineData(0.99f)]
        [InlineData(1.0f)]
        [InlineData(1.01f)]
        [InlineData(1.25f)]
        [InlineData(1.5f)]
        [InlineData(2.0f)]
        public void Resampler_IncrementalPush_MatchesOfflineStretch_AcrossAllChunkings(float speed)
        {
            int[] lengths = { 0, 1, 2, 3, 5, 17, 20, 48, 73, 120 };
            int[] chunkSizes = { 1, 2, 3, 7, 16, 24, 200 };

            foreach (int len in lengths)
            {
                long[] source = Enumerable.Range(0, len).Select(i => (long)(100 + i)).ToArray();
                long[] expected = SemanticTokenResampler.Stretch(source, speed);

                foreach (int chunk in chunkSizes)
                {
                    var resampler = new SemanticTokenResampler(speed);
                    var streamed = new List<long>();

                    if (len == 0)
                    {
                        streamed.AddRange(resampler.Push(ReadOnlySpan<long>.Empty, isFinal: true));
                    }
                    else
                    {
                        int pos = 0;
                        while (pos < len)
                        {
                            int take = Math.Min(chunk, len - pos);
                            bool isFinal = pos + take >= len;
                            streamed.AddRange(resampler.Push(source.AsSpan(pos, take), isFinal));
                            pos += take;
                        }
                    }

                    // Redundant empty final push must be idempotent.
                    Assert.Empty(resampler.Push(ReadOnlySpan<long>.Empty, isFinal: true));
                    Assert.Equal(expected, streamed.ToArray());
                    Assert.Equal(expected.Length, resampler.EmittedCount);
                }
            }
        }

        [Fact]
        public void Resampler_IncrementalPush_WithEmptyIntermediateChunksAndRandomBoundaries_MatchesOfflineStretch()
        {
            float[] speeds = { 0.6f, 0.75f, 0.8f, 1.15f, 1.25f, 1.5f, 1.85f };
            var rng = new Random(202604);
            long[] source = Enumerable.Range(0, 97).Select(i => (long)(i + 1)).ToArray();

            foreach (float speed in speeds)
            {
                long[] expected = SemanticTokenResampler.Stretch(source, speed);
                var resampler = new SemanticTokenResampler(speed);
                var streamed = new List<long>();

                int pos = 0;
                while (pos < source.Length)
                {
                    if (rng.Next(4) == 0)
                        streamed.AddRange(resampler.Push(ReadOnlySpan<long>.Empty, isFinal: false));

                    int take = Math.Min(rng.Next(1, 13), source.Length - pos);
                    streamed.AddRange(resampler.Push(source.AsSpan(pos, take), isFinal: false));
                    pos += take;
                }

                // Finalize with empty delta after all tokens arrived.
                streamed.AddRange(resampler.Push(ReadOnlySpan<long>.Empty, isFinal: true));
                Assert.Equal(expected, streamed.ToArray());
            }
        }

        [Theory]
        [InlineData(0.99f)]
        [InlineData(1.0f)]
        [InlineData(1.01f)]
        public void Resampler_UnitSpeedWithinTolerance_BypassesResampling(float speed)
        {
            var resampler = new SemanticTokenResampler(speed);
            Assert.True(resampler.IsBypassed);

            long[] input = { 5, 10, 15, 20, 25 };
            Assert.Same(input, SemanticTokenResampler.Stretch(input, speed));

            var p1 = resampler.Push(input.AsSpan(0, 2), isFinal: false);
            var p2 = resampler.Push(input.AsSpan(2, 3), isFinal: true);
            Assert.Equal(new long[] { 5, 10 }, p1);
            Assert.Equal(new long[] { 15, 20, 25 }, p2);
        }

        [Theory]
        [InlineData(0f)]
        [InlineData(-0.01f)]
        [InlineData(-1.5f)]
        [InlineData(float.NaN)]
        [InlineData(float.PositiveInfinity)]
        [InlineData(float.NegativeInfinity)]
        public async Task InvalidSpeed_FailsFastWithArgumentOutOfRangeException(float badSpeed)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new SemanticTokenResampler(badSpeed));
            Assert.Throws<ArgumentOutOfRangeException>(() => SemanticTokenResampler.Stretch(new long[] { 1, 2 }, badSpeed));

            var (v5Engine, _, _, _, _, prompt) = CreateFakeV5Engine(validTokens: 10);
            using (v5Engine)
            {
                Assert.Throws<ArgumentOutOfRangeException>(() =>
                    v5Engine.CreateV5Streaming(new long[] { 1, 2 }, new V5StreamOptions { Speed = badSpeed }, prompt));

                Assert.Throws<ArgumentOutOfRangeException>(() =>
                    v5Engine.RunSoVITS(new long[] { 1, 2 }, new long[] { 1, 2 }, new float[1025, 4], null, speed: badSpeed, v5Prompt: prompt));
            }

            // InferStream must validate speed before running GPT Encoder.
            var (v2Engine, encoder, _, _) = CreateFakeV2Engine(validTokens: 10, streamPipeline: true);
            using (v2Engine)
            {
                await Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () =>
                {
                    await foreach (var _ in v2Engine.InferStream(
                        new long[] { 1, 2 }, new float[1024, 2],
                        new long[] { 3, 4 }, new float[1024, 2],
                        new long[] { 5, 6 }, new float[1025, 4], null,
                        speed: badSpeed))
                    {
                    }
                });
                Assert.Equal(0, encoder.EncodeCalls);
            }
        }

        // ============================================================
        // 2. V2 native SoVITS streaming with speed interpolation
        // ============================================================

        private sealed class RecordingGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";
            public int EncodeCalls;
            public int EncodeWithDestCalls;

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
                => Encode(phonemeIds, prompts, bertFeature, null, null);

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
                float[]? kCacheDest, float[]? vCacheDest)
            {
                Interlocked.Increment(ref EncodeCalls);
                if (kCacheDest != null && vCacheDest != null)
                    Interlocked.Increment(ref EncodeWithDestCalls);

                var topkVals = new float[50];
                Array.Fill(topkVals, -1e9f);
                var topkIdx = new long[50];
                topkVals[0] = 10f;
                topkIdx[0] = 10;

                return new GptEncoderOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KCache = kCacheDest ?? new float[KvCacheLen],
                    VCache = vCacheDest ?? new float[KvCacheLen],
                    XLen = new[] { (long)phonemeIds.Length },
                    YLen = new[] { (long)prompts.Length }
                };
            }
        }

        private sealed class DeterministicGptStep : IGptStep
        {
            public string ComputeBackend => "fake";
            public int ValidTokenCount { get; set; }

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
                => Step(token, kCache, vCache, xLen, yLen, idx, null, null);

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
                float[]? kNewDest, float[]? vNewDest)
            {
                var topkVals = new float[50];
                Array.Fill(topkVals, -1e9f);
                var topkIdx = new long[50];
                topkVals[0] = 10f;
                topkIdx[0] = (idx + 1 >= ValidTokenCount) ? 1024 : (11 + idx);

                return new GptStepOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KNew = kNewDest ?? new float[24 * 512],
                    VNew = vNewDest ?? new float[24 * 512],
                    WriteIdx = xLen + yLen + idx
                };
            }
        }

        private sealed class RecordingSovits : ISovits
        {
            public string ComputeBackend => "fake";
            public int SynthesizeCalls;
            public int CreateStreamCalls;
            public readonly List<(long[] Codes, bool IsFinal)> StreamPushes = new();

            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
            {
                Interlocked.Increment(ref SynthesizeCalls);
                return new float[codes.Length * 1280];
            }

            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
            {
                Interlocked.Increment(ref CreateStreamCalls);
                return new StreamImpl(this);
            }

            private sealed class StreamImpl : IVitsStream
            {
                private readonly RecordingSovits _owner;
                public StreamImpl(RecordingSovits owner) => _owner = owner;

                public float[] Push(long[] newCodes, bool isFinal)
                {
                    _owner.StreamPushes.Add(((long[])newCodes.Clone(), isFinal));
                    return new float[newCodes.Length * 1280];
                }

                public void Dispose() { }
            }
        }

        private static (InferenceEngineV2 Engine, RecordingGptEncoder Encoder, RecordingSovits Sovits, InferenceEngineV2.KvCacheBufferPool Pool)
            CreateFakeV2Engine(int validTokens, bool streamPipeline)
        {
            var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            var engine = new InferenceEngineV2();
            var encoder = new RecordingGptEncoder();
            var step = new DeterministicGptStep { ValidTokenCount = validTokens };
            var sovits = new RecordingSovits();
            var config = new TTSConfig { StreamPipeline = streamPipeline };
            config.Inference.MaxRetries = 3;

            SetPrivateField(engine, "_config", config);
            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)step);
            SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);
            SetPrivateField(engine, "_kvCachePool", pool);

            return (engine, encoder, sovits, pool);
        }

        [Theory]
        [InlineData(0.75f, true)]
        [InlineData(0.75f, false)]
        [InlineData(1.0f, true)]
        [InlineData(1.0f, false)]
        [InlineData(1.25f, true)]
        [InlineData(1.25f, false)]
        [InlineData(1.5f, true)]
        [InlineData(1.5f, false)]
        public async Task InferStream_V2NativeSovits_StaysActiveAcrossSpeeds_MatchesStretchAndScalesLinearly(
            float speed, bool streamPipeline)
        {
            const int rawTokenCount = 96;
            const int chunkSize = 24;
            var (engine, encoder, sovits, pool) = CreateFakeV2Engine(rawTokenCount, streamPipeline);
            using (pool)
            using (engine)
            {
                var refPhones = new long[] { 1, 2 };
                var tgtPhones = new long[] { 3, 4, 5, 6 };
                var refBert = new float[1024, 2];
                var tgtBert = new float[1024, 4];
                var prompts = new long[] { 5, 6 };
                var referSpec = new float[1025, 4];
                var opts = new TtsOptions { MaxRetries = 3, Speed = speed, StreamingChunkSize = chunkSize };

                var chunks = new List<float[]>();
                await foreach (var chunk in engine.InferStream(
                    refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, null,
                    options: opts, topK: 1, temperature: 1.0f, speed: speed, chunkSize: chunkSize))
                {
                    chunks.Add(chunk);
                }

                // Native stream must be used; legacy full-prefix Synthesize must never be called.
                Assert.Equal(1, sovits.CreateStreamCalls);
                Assert.Equal(0, sovits.SynthesizeCalls);
                Assert.True(sovits.StreamPushes.Count >= 2, $"Expected multiple streamed chunks, got {sovits.StreamPushes.Count}");
                Assert.True(sovits.StreamPushes[^1].IsFinal);

                // Concatenated pushed codes must match StretchSemanticTokens(rawTokens, speed) exactly.
                long[] rawTokens = Enumerable.Range(10, rawTokenCount).Select(i => (long)i).ToArray();
                long[] expectedStretched = SemanticTokenResampler.Stretch(rawTokens, speed);
                long[] actualPushed = sovits.StreamPushes.SelectMany(p => p.Codes).ToArray();
                Assert.Equal(expectedStretched, actualPushed);
                Assert.Equal(expectedStretched.Length * 1280, chunks.Sum(c => c.Length));

                // Linear per-chunk delta sizing: no push receives the full utterance prefix.
                Assert.All(sovits.StreamPushes, p => Assert.True(p.Codes.Length < expectedStretched.Length));

                // Pooled KV cache returned cleanly with zero retry clones.
                Assert.Equal(1, encoder.EncodeWithDestCalls);
                Assert.Equal(2, pool.Count);
            }
        }

        [Theory]
        [InlineData(0.8f)]
        [InlineData(1.25f)]
        public async Task InferStream_V2SyntheticSafetensorsSovits_CrossfadesCleanlyAtNonUnitSpeed(float speed)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts-v2-speed-stream-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            try
            {
                string sovitsPath = SyntheticSafetensorsBuilder.WriteSovits(tempDir, seed: 419);
                var sovits = SafetensorsSovits.Load(sovitsPath);

                const int rawTokenCount = 40;
                using var engine = new InferenceEngineV2();
                var config = new TTSConfig { StreamPipeline = false };
                config.Inference.MaxRetries = 3;
                SetPrivateField(engine, "_config", config);
                SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)new RecordingGptEncoder());
                SetPrivateField(engine, "_gptStepBackend", (IGptStep)new DeterministicGptStep { ValidTokenCount = rawTokenCount });
                SetPrivateField(engine, "_sovitsBackend", (ISovits)sovits);

                var refPhones = new long[] { 1, 2 };
                var tgtPhones = new long[] { 3, 4, 5, 6 };
                var refBert = new float[1024, 2];
                var tgtBert = new float[1024, 4];
                var prompts = new long[] { 5, 6 };
                var referSpec = new float[1025, 4];
                var svEmb = new float[20480];

                var chunks = new List<float[]>();
                await foreach (var chunk in engine.InferStream(
                    refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, svEmb,
                    options: new TtsOptions { MaxRetries = 3, Speed = speed, StreamingChunkSize = 12 },
                    topK: 1, temperature: 1.0f, speed: speed, chunkSize: 12))
                {
                    chunks.Add(chunk);
                }

                Assert.True(chunks.Count >= 2, $"Expected multiple crossfaded chunks, got {chunks.Count}");
                int expectedTokens = SemanticTokenResampler.ComputeOutputLength(rawTokenCount, speed);
                int totalSamples = chunks.Sum(c => c.Length);
                Assert.Equal(expectedTokens * 1280, totalSamples);
                Assert.All(chunks, c => Assert.All(c, s => Assert.True(float.IsFinite(s))));
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        // ============================================================
        // 3. V5 native streaming with speed interpolation
        // ============================================================

        private sealed class RecordingV5Encp : IV5Encp
        {
            public string ComputeBackend => "fake";
            public readonly List<long[]> TargetSemantics = new();

            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen)
            {
                TargetSemantics.Add((long[])targetSemantic.Clone());
                int refFrames = promptSemantic.Length * 4;
                int todoFrames = targetSemantic.Length * 4;
                return (new float[512 * refFrames], refFrames, new float[512 * todoFrames], todoFrames, new float[512]);
            }
        }

        private sealed class RecordingV5CfmCondition : IV5CfmCondition
        {
            public string ComputeBackend => "fake";
            public readonly List<int> WindowFrames = new();

            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
            {
                WindowFrames.Add(frames);
                return (new float[frames * 1024], new float[frames * 1024]);
            }
        }

        private sealed class FakeV5CfmStep : IV5CfmStep
        {
            public string ComputeBackend => "fake";
            public float[] Step(float[] x, int frames, float t, float[] staticCond) => new float[100 * frames];
        }

        private sealed class FakeV5Frontend : IV5Frontend
        {
            public string ComputeBackend => "fake";
            public (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k)
                => (new float[1025 * 8], 8, new float[100 * 16], 16);
        }

        private sealed class ContinuousV5Vocoder : IV5Vocoder
        {
            public string ComputeBackend => "fake";
            public readonly List<int> WindowFrames = new();

            public float[] Synthesize(float[] deNormalizedMel, int frames)
            {
                WindowFrames.Add(frames);
                var pcm = new float[frames * 480];
                // Constant non-zero signal so crossfade blend preserves continuity without step clicks.
                Array.Fill(pcm, 0.25f);
                return pcm;
            }
        }

        private static (InferenceEngineV2 Engine, RecordingGptEncoder Encoder, RecordingV5Encp Encp, RecordingV5CfmCondition Cond, ContinuousV5Vocoder Voc, V5PromptState Prompt)
            CreateFakeV5Engine(int validTokens, bool streamPipeline = false)
        {
            var config = new TTSConfig { StreamPipeline = streamPipeline };
            config.Inference.MaxRetries = 3;
            config.Inference.MinTokenMultiplierChinese = 0.1f;
            config.Inference.MinTokenMultiplierEnglish = 0.1f;
            config.Inference.MinTokenMultiplierJapanese = 0.1f;
            config.Inference.MinTokenMultiplierOther = 0.1f;

            var engine = new InferenceEngineV2 { NoiseSource = len => new float[len] };
            var encoder = new RecordingGptEncoder();
            var encp = new RecordingV5Encp();
            var cond = new RecordingV5CfmCondition();
            var voc = new ContinuousV5Vocoder();

            SetPrivateField(engine, "_config", config);
            SetPrivateField(engine, "_isV5", true);
            SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
            SetPrivateField(engine, "_gptStepBackend", (IGptStep)new DeterministicGptStep { ValidTokenCount = validTokens });
            SetPrivateField(engine, "_v5FrontendBackend", (IV5Frontend)new FakeV5Frontend());
            SetPrivateField(engine, "_v5EncpBackend", (IV5Encp)encp);
            SetPrivateField(engine, "_cfmCondBackend", (IV5CfmCondition)cond);
            SetPrivateField(engine, "_v5CfmStepBackend", (IV5CfmStep)new FakeV5CfmStep());
            SetPrivateField(engine, "_v5VocoderBackend", (IV5Vocoder)voc);

            long[] promptSemantic = Enumerable.Range(1, 10).Select(i => (long)i).ToArray();
            long[] promptPhones = Enumerable.Range(100, 6).Select(i => (long)i).ToArray();
            int refMelFrames = promptSemantic.Length * 4;
            var prompt = new V5PromptState(
                promptSemantic, promptPhones,
                new float[1025 * 8], 8,
                new float[100 * refMelFrames], refMelFrames);

            return (engine, encoder, encp, cond, voc, prompt);
        }

        [Theory]
        [InlineData(0.75f, false)]
        [InlineData(0.75f, true)]
        [InlineData(0.8f, false)]
        [InlineData(1.0f, false)]
        [InlineData(1.25f, false)]
        [InlineData(1.25f, true)]
        [InlineData(1.5f, false)]
        [InlineData(1.5f, true)]
        public async Task InferStream_V5NativeStream_StaysActiveAcrossSpeeds_LinearWindowsAndExactDuration(
            float speed, bool streamPipeline)
        {
            const int rawTokenCount = 120;
            var (engine, _, encp, cond, voc, prompt) = CreateFakeV5Engine(rawTokenCount, streamPipeline);
            using var pool = new InferenceEngineV2.KvCacheBufferPool(maxRetained: 4, arrayLength: KvCacheLen);
            SetPrivateField(engine, "_kvCachePool", pool);

            using (engine)
            {
                long[] targetPhones = { 1, 2, 3, 4, 5, 6, 7, 8 };
                var refBert = new float[1024, prompt.PromptPhones.Length];
                var targetBert = new float[1024, targetPhones.Length];
                var langTags = Enumerable.Repeat(PhoneLanguage.Chinese, targetPhones.Length).ToArray();
                var options = new TtsOptions
                {
                    Speed = speed,
                    MaxRetries = 3,
                    SampleSteps = 4,
                    CfgRate = 0f,
                    V5StreamCoreFrames = 40,
                    V5StreamCoreFramesMax = 40
                };

                var chunks = new List<float[]>();
                await foreach (var chunk in engine.InferStream(
                    prompt.PromptPhones, refBert,
                    targetPhones, targetBert,
                    prompt.PromptSemantic, new float[1025, 4], null,
                    langTags, options, speed: speed, chunkSize: 24, v5Prompt: prompt))
                {
                    chunks.Add(chunk);
                }

                // Multi-window native streaming must emit multiple blocks.
                Assert.True(chunks.Count >= 2, $"Expected multiple V5 streamed blocks at speed={speed}, got {chunks.Count}");

                // Final encp call received the exact stretched semantic sequence.
                long[] rawTokens = Enumerable.Range(10, rawTokenCount).Select(i => (long)i).ToArray();
                long[] expectedStretched = SemanticTokenResampler.Stretch(rawTokens, speed);
                Assert.Equal(expectedStretched, encp.TargetSemantics[^1]);

                // CFM and Vocoder window sizes stay bounded (linear per-window work, never full-prefix O(N^2)).
                int maxCfmFrames = 40 + 40 + engine.V5Config.StreamLookaheadFrames; // ref(40) + core(40) + future
                Assert.NotEmpty(cond.WindowFrames);
                Assert.All(cond.WindowFrames, f => Assert.True(f <= maxCfmFrames, $"CFM window {f} exceeded bound {maxCfmFrames}"));
                Assert.True(voc.WindowFrames.Count >= 2);

                // Total audio length must match non-streaming RunSoVITS at the same speed.
                float[] nonStreamAudio = engine.RunSoVITS(
                    rawTokens, targetPhones, new float[1025, 4], null,
                    speed: speed, sampleSteps: 4, cfgRate: 0f, v5Prompt: prompt);
                int totalSamples = chunks.Sum(c => c.Length);
                Assert.Equal(nonStreamAudio.Length, totalSamples);

                // Crossfade continuity across chunk joins: all samples remain 0.25f with zero discontinuities.
                foreach (var chunk in chunks)
                {
                    foreach (float s in chunk)
                        Assert.InRange(s, 0.249f, 0.251f);
                }

                // KV cache returned cleanly with zero retry clones.
                Assert.Equal(2, pool.Count);
            }
        }

        [Theory]
        [InlineData(0.75f)]
        [InlineData(0.8f)]
        [InlineData(1.25f)]
        [InlineData(1.5f)]
        public void V5StreamingSynthesizer_PushIncrementalAndPostEos_FlushesTailCleanlyAndSkipsRedundantEncp(float speed)
        {
            var (engine, _, encp, _, _, prompt) = CreateFakeV5Engine(validTokens: 30);
            using (engine)
            {
                var options = new V5StreamOptions
                {
                    CoreFrames = 16,
                    MaxCoreFrames = 16,
                    LookaheadFrames = 4,
                    HoldbackFrames = 4,
                    OverlapFrames = 4,
                    LeftContextFrames = 8,
                    SampleSteps = 4,
                    CfgRate = 0f,
                    Speed = speed
                };

                var synth = engine.CreateV5Streaming(new long[] { 10, 11, 12 }, options, prompt);
                long[] rawTokens = Enumerable.Range(1, 30).Select(i => (long)i).ToArray();
                long[] expectedStretched = SemanticTokenResampler.Stretch(rawTokens, speed);

                var blocks = new List<float[]>();
                for (int len = 1; len <= rawTokens.Length; len++)
                {
                    bool finished = len == rawTokens.Length;
                    var prefix = rawTokens.Take(len).ToArray();
                    blocks.AddRange(synth.Push(prefix, finished));
                }

                int callsAfterFinish = encp.TargetSemantics.Count;
                Assert.Equal(expectedStretched.Length * 4, synth.Cursor);
                Assert.Equal((long)expectedStretched.Length * 4 * 480, synth.EmittedSamples);
                Assert.Equal(synth.EmittedSamples, blocks.Sum(b => (long)b.Length));
                Assert.Equal(expectedStretched, encp.TargetSemantics[^1]);

                // Redundant post-EOS push must return empty and skip RunV5Encp.
                var redundant = synth.Push(rawTokens, finished: true);
                Assert.Empty(redundant);
                Assert.Equal(callsAfterFinish, encp.TargetSemantics.Count);
            }
        }
    }
}

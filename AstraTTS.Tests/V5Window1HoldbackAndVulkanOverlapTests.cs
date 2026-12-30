using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Unit tests covering:
    /// 1) Window 1 holdback decoupling (default 0 for Window 1, steady-state StreamHoldbackFrames for Window 2+,
    ///    and explicit overrides).
    /// 2) Vulkan overlap dispatch on Window 1 via PushAsync without stalling gpt_step and without applying
    ///    NativeBlas.BeginThreadCap(v5OverlapThreads), vs CPU fallback synchronous Window 1.
    /// 3) Crossfade continuity across short and multi-window utterances.
    /// 4) Reference-only encp lookup (ComputeReference / RunV5EncpReference) avoiding unused feaTodo/ge clones.
    /// </summary>
    [Collection("SyntheticSafetensors")]
    public class V5Window1HoldbackAndVulkanOverlapTests : IDisposable
    {
        private readonly string _tempDir;

        public V5Window1HoldbackAndVulkanOverlapTests()
        {
            _tempDir = Path.Combine(Path.GetTempPath(), "astratts-v5-w1-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(_tempDir);
        }

        public void Dispose()
        {
            try { Directory.Delete(_tempDir, recursive: true); } catch { }
        }

        private static void SetPrivateField(object target, string name, object? value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Missing field {name} on {target.GetType().Name}");
            field.SetValue(target, value);
        }

        private static float[] MakeSpec(int frames, int seed)
        {
            var rng = new Random(seed);
            var spec = new float[1025 * frames];
            for (int i = 0; i < spec.Length; i++)
                spec[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return spec;
        }

        private sealed class RefTrackingV5Encp : IV5Encp
        {
            public string ComputeBackend { get; init; } = "Fake";
            public int FullComputeCalls { get; private set; }
            public int ReferenceOnlyCalls { get; private set; }
            public int TargetOnlyCalls { get; private set; }
            public List<int> TargetCallThreadCounts { get; } = new();
            public List<int> TargetCallThreadIds { get; } = new();
            public ManualResetEventSlim? Window1Started { get; set; }
            public ManualResetEventSlim? AllowWindow1Finish { get; set; }

            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen)
                => Compute(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, null);

            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen,
                V5PromptKey? cacheKey)
            {
                FullComputeCalls++;
                int refFrames = promptSemantic.Length * 4;
                int todoFrames = targetSemantic.Length * 4;
                return (new float[512 * refFrames], refFrames, BuildFea(todoFrames), todoFrames, new float[512]);
            }

            public (float[] FeaRef, int FeaRefFrames) ComputeReference(
                long[] promptSemantic, long[] promptPhones,
                float[] referSpec, int referSpecLen,
                V5PromptKey? cacheKey = null)
            {
                ReferenceOnlyCalls++;
                int refFrames = promptSemantic.Length * 4;
                return (new float[512 * refFrames], refFrames);
            }

            public (float[] FeaTodo, int FeaTodoFrames) ComputeTarget(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen,
                V5PromptKey? cacheKey = null)
            {
                int callIndex = TargetOnlyCalls++;
                TargetCallThreadCounts.Add(NativeBlas.Threads);
                TargetCallThreadIds.Add(Environment.CurrentManagedThreadId);
                if (callIndex == 0 && Window1Started != null && AllowWindow1Finish != null)
                {
                    Window1Started.Set();
                    Assert.True(AllowWindow1Finish.Wait(TimeSpan.FromSeconds(5)),
                        "Timed out waiting for gpt_step to continue concurrently with Vulkan Window 1");
                }
                return (BuildFea(targetSemantic.Length * 4), targetSemantic.Length * 4);
            }

            private static float[] BuildFea(int frames)
            {
                var fea = new float[512 * frames];
                for (int t = 0; t < frames; t++)
                    fea[t] = (t + 1) * 0.001f;
                return fea;
            }
        }

        private sealed class FakeGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "Fake";

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
            {
                int rows = Math.Max(1024, phonemeIds.Length + prompts.Length);
                return new GptEncoderOutput
                {
                    TopkValues = new float[] { 10f },
                    TopkIndices = new long[] { 1L },
                    KCache = new float[24 * rows * 512],
                    VCache = new float[24 * rows * 512],
                    XLen = new long[] { phonemeIds.Length },
                    YLen = new long[] { prompts.Length },
                };
            }
        }

        private sealed class CallbackGptStep : IGptStep
        {
            private readonly int _totalNonEosTokens;
            private readonly Action<int>? _onStep;
            public string ComputeBackend => "Fake";
            public int StepThreads { get; init; } = 8;

            public CallbackGptStep(int totalNonEosTokens, Action<int>? onStep = null)
            {
                _totalNonEosTokens = totalNonEosTokens;
                _onStep = onStep;
            }

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
            {
                _onStep?.Invoke(idx);
                long nextToken = (idx + 1) < _totalNonEosTokens ? ((idx + 2) % 100) + 1 : 1024L;
                return new GptStepOutput
                {
                    TopkValues = new float[] { 10f },
                    TopkIndices = new long[] { nextToken },
                    KNew = new float[24 * 512],
                    VNew = new float[24 * 512],
                    WriteIdx = (int)(xLen + yLen + idx),
                };
            }
        }

        private sealed class FakeV5Frontend : IV5Frontend
        {
            public string ComputeBackend => "Fake";
            public (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k)
                => (new float[1025 * 4], 4, new float[100 * 16], 16);
        }

        private sealed class FakeV5CfmCondition : IV5CfmCondition
        {
            public string ComputeBackend { get; init; } = "Fake";
            public List<int> RecordedFrames { get; } = new();
            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
            {
                lock (RecordedFrames) RecordedFrames.Add(frames);
                return (new float[frames * 1024], new float[frames * 1024]);
            }
        }

        private sealed class FakeV5CfmStep : IV5CfmStep
        {
            public string ComputeBackend { get; init; } = "Fake";
            public List<int> RecordedFrames { get; } = new();
            public float[] Step(float[] x, int frames, float t, float[] staticCond)
            {
                lock (RecordedFrames) RecordedFrames.Add(frames);
                return new float[100 * frames];
            }
        }

        private sealed class ContinuousRampV5Vocoder : IV5Vocoder
        {
            private readonly int _upsample;
            private readonly ManualResetEventSlim? _firstSynthesizeDone;
            private int _calls;
            public ContinuousRampV5Vocoder(int upsample, ManualResetEventSlim? firstSynthesizeDone = null)
            {
                _upsample = upsample;
                _firstSynthesizeDone = firstSynthesizeDone;
            }
            public string ComputeBackend { get; init; } = "Fake";

            public float[] Synthesize(float[] deNormalizedMel, int frames)
            {
                // Smooth deterministic waveform so overlap-add crossfading stays continuous.
                var audio = new float[frames * _upsample];
                for (int i = 0; i < audio.Length; i++)
                    audio[i] = 0.25f * MathF.Sin(i * 0.01f);
                if (Interlocked.Increment(ref _calls) == 1)
                    _firstSynthesizeDone?.Set();
                return audio;
            }
        }

        private static (InferenceEngineV2 Engine, RefTrackingV5Encp Encp, V5PromptState Prompt) CreateEngine(
            bool vulkanAcoustic,
            bool streamPipeline,
            int totalNonEosTokens,
            int? coreFrames = null,
            int? maxCoreFrames = null,
            int holdbackFrames = 50,
            int lookaheadFrames = 12,
            int overlapFrames = 4,
            int leftContextFrames = 24,
            Action<int>? onGptStep = null,
            ManualResetEventSlim? firstVocoderSynthesizeDone = null)
        {
            var engine = new InferenceEngineV2();
            string backendTag = vulkanAcoustic ? "Vulkan (Fake)" : "Fake";
            var encp = new RefTrackingV5Encp { ComputeBackend = backendTag };
            var config = new TTSConfig { StreamPipeline = streamPipeline };
            config.Inference.SampleSteps = 4;
            config.Inference.CfgRate = 0f;
            config.Inference.V5StreamCoreFrames = coreFrames;
            config.Inference.V5StreamCoreFramesMax = maxCoreFrames;

            SetPrivateField(engine, "_config", config);
            SetPrivateField(engine, "_isV5", true);
            SetPrivateField(engine, "_gptEncoderBackend", new FakeGptEncoder());
            SetPrivateField(engine, "_gptStepBackend", new CallbackGptStep(totalNonEosTokens, onGptStep));
            SetPrivateField(engine, "_v5FrontendBackend", new FakeV5Frontend());
            SetPrivateField(engine, "_v5EncpBackend", encp);
            SetPrivateField(engine, "_cfmCondBackend", new FakeV5CfmCondition { ComputeBackend = backendTag });
            SetPrivateField(engine, "_v5CfmStepBackend", new FakeV5CfmStep { ComputeBackend = backendTag });
            SetPrivateField(engine, "_v5VocoderBackend", new ContinuousRampV5Vocoder(
                engine.V5Config.VocoderUpsample, firstVocoderSynthesizeDone)
            {
                ComputeBackend = backendTag
            });
            engine.NoiseSource = len => new float[len];

            var v5Cfg = engine.V5Config;
            v5Cfg.StreamLookaheadFrames = lookaheadFrames;
            v5Cfg.StreamHoldbackFrames = holdbackFrames;
            v5Cfg.StreamOverlapFrames = overlapFrames;
            v5Cfg.StreamLeftContextFrames = leftContextFrames;

            const int promptTokens = 4;
            int refFrames = promptTokens * v5Cfg.SemanticFramesPerToken;
            var prompt = new V5PromptState(
                promptSemantic: new long[] { 1, 2, 3, 4 },
                promptPhones: new long[] { 10, 11, 12, 13 },
                referSpec: MakeSpec(4, seed: 1337),
                referSpecLen: 4,
                referMel: new float[v5Cfg.MelChannels * refFrames],
                referMelFrames: refFrames);

            return (engine, encp, prompt);
        }

        // ============================================================
        // 1. Window 1 token thresholds & decoupled holdback
        // ============================================================

        [Fact]
        public void Window1Holdback_DefaultsToZero_AndRetainsSteadyStateHoldbackForWindow2Plus()
        {
            // Vulkan default: unified Window 1 core=72, maxCore=568, lookahead=12, firstHoldback=0, steadyHoldback=50.
            var (vkEngine, vkEncp, vkPrompt) = CreateEngine(vulkanAcoustic: true, streamPipeline: true, totalNonEosTokens: 20);
            using (vkEngine)
            {
                var synth = vkEngine.CreateV5Streaming(new long[] { 20, 21, 22 }, promptState: vkPrompt);

                Assert.Equal(72, synth.EffectiveCoreFrames);
                Assert.Equal(568, synth.EffectiveMaxCoreFrames);
                Assert.Equal(0, synth.EffectiveFirstWindowHoldbackFrames);
                Assert.Equal(50, synth.EffectiveHoldbackFrames);
                // ceil((72 + 12 + 0) / 4) = 21 tokens (within 19..23 target)
                Assert.Equal(21, synth.MinimumTokensForFirstBlock);
                Assert.Equal(21, synth.TokensNeededToEmit);

                // 20 tokens (80 frames) is below 21 -> does not emit.
                Assert.Empty(synth.Push(Enumerable.Range(1, 20).Select(i => (long)i).ToArray(), finished: false));
                Assert.Equal(0, synth.Cursor);

                // 21 tokens (84 frames = 72 core + 12 lookahead) -> emits Window 1 immediately!
                var w1 = synth.Push(Enumerable.Range(1, 21).Select(i => (long)i).ToArray(), finished: false);
                Assert.Single(w1);
                Assert.Equal(72, synth.Cursor);

                // After Window 1, TokensNeededToEmit includes steady-state holdback=50:
                // ceil((72 + 568 + 12 + 50) / 4) = ceil(702 / 4) = 176 tokens.
                Assert.Equal(176, synth.TokensNeededToEmit);
                Assert.Equal(1, vkEncp.ReferenceOnlyCalls);
                Assert.Equal(0, vkEncp.FullComputeCalls);
            }

            // CPU default: unified Window 1 core=72, steady-state maxCore=200, lookahead=12, firstHoldback=0, steadyHoldback=50.
            var (cpuEngine, _, cpuPrompt) = CreateEngine(vulkanAcoustic: false, streamPipeline: true, totalNonEosTokens: 20);
            using (cpuEngine)
            {
                var synth = cpuEngine.CreateV5Streaming(new long[] { 20, 21, 22 }, promptState: cpuPrompt);

                Assert.Equal(72, synth.EffectiveCoreFrames);
                Assert.Equal(200, synth.EffectiveMaxCoreFrames);
                Assert.Equal(0, synth.EffectiveFirstWindowHoldbackFrames);
                Assert.Equal(50, synth.EffectiveHoldbackFrames);
                // ceil((72 + 12 + 0) / 4) = 21 tokens (down from 53 with core=200)
                Assert.Equal(21, synth.MinimumTokensForFirstBlock);
                Assert.Equal(21, synth.TokensNeededToEmit);

                var w1 = synth.Push(Enumerable.Range(1, 21).Select(i => (long)i).ToArray(), finished: false);
                Assert.Single(w1);
                Assert.Equal(72, synth.Cursor);
                // After Window 1 on CPU, Window 2+ retains steady-state core=200 + holdback=50:
                // ceil((72 + 200 + 12 + 50) / 4) = ceil(334 / 4) = 84 tokens.
                Assert.Equal(84, synth.TokensNeededToEmit);
            }
        }

        [Fact]
        public void StreamingReferenceCap_BoundsWindow1CfmBelow350Frames_WhileOfflineKeeps500Frames()
        {
            var (engine, _, _) = CreateEngine(vulkanAcoustic: true, streamPipeline: true, totalNonEosTokens: 30);
            using (engine)
            {
                var cfmCond = new FakeV5CfmCondition { ComputeBackend = "Vulkan (Fake)" };
                var cfmStep = new FakeV5CfmStep { ComputeBackend = "Vulkan (Fake)" };
                SetPrivateField(engine, "_cfmCondBackend", cfmCond);
                SetPrivateField(engine, "_v5CfmStepBackend", cfmStep);

                // 125 prompt tokens * 4 = 500 reference frames.
                const int promptTokens = 125;
                const int refFrames = promptTokens * 4;
                var longPrompt = new V5PromptState(
                    promptSemantic: Enumerable.Range(1, promptTokens).Select(i => (long)i).ToArray(),
                    promptPhones: new long[] { 10, 11, 12, 13 },
                    referSpec: MakeSpec(4, seed: 2026),
                    referSpecLen: 4,
                    referMel: new float[engine.V5Config.MelChannels * refFrames],
                    referMelFrames: refFrames);

                // 1) Default streaming cap: 240 ref frames + 72 core + 12 lookahead = 324 (< 350).
                var defaultSynth = engine.CreateV5Streaming(new long[] { 20, 21, 22 }, promptState: longPrompt);
                Assert.Equal(240, defaultSynth.EffectiveReferenceFrames);
                Assert.Equal(72, defaultSynth.EffectiveCoreFrames);
                var w1 = defaultSynth.Push(Enumerable.Range(1, 21).Select(i => (long)i).ToArray(), finished: false);
                Assert.Single(w1);
                Assert.Single(cfmCond.RecordedFrames);
                Assert.Equal(324, cfmCond.RecordedFrames[0]);
                Assert.True(cfmCond.RecordedFrames[0] < 350);
                Assert.All(cfmStep.RecordedFrames, f => Assert.Equal(324, f));

                // 2) Custom override: 500 ref frames -> 500 + 72 + 12 = 584.
                cfmCond.RecordedFrames.Clear();
                cfmStep.RecordedFrames.Clear();
                var fullRefSynth = engine.CreateV5Streaming(
                    new long[] { 20, 21, 22 },
                    new V5StreamOptions { V5StreamReferenceFrames = 500 },
                    longPrompt);
                Assert.Equal(500, fullRefSynth.EffectiveReferenceFrames);
                _ = fullRefSynth.Push(Enumerable.Range(1, 21).Select(i => (long)i).ToArray(), finished: false);
                Assert.Equal(584, cfmCond.RecordedFrames[0]);

                // 3) Below RollingTailFrames (32) -> clamped to 32.
                var minRefSynth = engine.CreateV5Streaming(
                    new long[] { 20, 21, 22 },
                    new V5StreamOptions { V5StreamReferenceFrames = 8 },
                    longPrompt);
                Assert.Equal(32, minRefSynth.EffectiveReferenceFrames);

                // 4) Offline synthesis still uses up to 500 reference frames.
                cfmCond.RecordedFrames.Clear();
                var offlineAudio = engine.RunSoVITS(
                    Enumerable.Range(1, 10).Select(i => (long)i).ToArray(),
                    new long[] { 20, 21, 22 },
                    new float[1025, 4],
                    svEmb: null,
                    v5Prompt: longPrompt);
                Assert.NotEmpty(offlineAudio);
                // 500 ref frames + 10*4 target frames = 540 frames.
                Assert.Single(cfmCond.RecordedFrames);
                Assert.Equal(540, cfmCond.RecordedFrames[0]);
            }
        }

        [Fact]
        public void Window1Holdback_ExplicitOverrides_RespectFirstWindowAndSharedHoldback()
        {
            var (engine, _, prompt) = CreateEngine(vulkanAcoustic: false, streamPipeline: false, totalNonEosTokens: 20);
            using (engine)
            {
                // Explicit HoldbackFrames without FirstWindowHoldbackFrames applies to both (preserves parity fixture behavior).
                var bothOverridden = engine.CreateV5Streaming(new long[] { 20, 21 }, new V5StreamOptions
                {
                    CoreFrames = 160,
                    LookaheadFrames = 12,
                    HoldbackFrames = 50,
                }, prompt);
                Assert.Equal(50, bothOverridden.EffectiveFirstWindowHoldbackFrames);
                Assert.Equal(50, bothOverridden.EffectiveHoldbackFrames);
                Assert.Equal(56, bothOverridden.MinimumTokensForFirstBlock);

                // Explicit FirstWindowHoldbackFrames decouples from explicit HoldbackFrames.
                var decoupled = engine.CreateV5Streaming(new long[] { 20, 21 }, new V5StreamOptions
                {
                    CoreFrames = 120,
                    LookaheadFrames = 12,
                    FirstWindowHoldbackFrames = 8,
                    HoldbackFrames = 50,
                }, prompt);
                Assert.Equal(8, decoupled.EffectiveFirstWindowHoldbackFrames);
                Assert.Equal(50, decoupled.EffectiveHoldbackFrames);
                Assert.Equal(35, decoupled.MinimumTokensForFirstBlock); // ceil((120 + 12 + 8) / 4) = 35
            }
        }

        [Fact]
        public void SinglePush_WithEnoughTokensForWindow1Only_DoesNotBypassWindow2Holdback()
        {
            var (engine, _, prompt) = CreateEngine(
                vulkanAcoustic: false,
                streamPipeline: false,
                totalNonEosTokens: 30,
                coreFrames: 8,
                maxCoreFrames: 8,
                holdbackFrames: 20,
                lookaheadFrames: 4,
                overlapFrames: 2,
                leftContextFrames: 4);
            using (engine)
            {
                var synth = engine.CreateV5Streaming(new long[] { 20, 21 }, promptState: prompt);
                // Window 1 needs 8 + 4 + 0 = 12 frames (3 tokens).
                // Window 2 needs cursor(8) + 8 + 4 + 20 = 40 frames (10 tokens).
                // Pushing 6 tokens (24 frames) must emit Window 1 (cursor -> 8) and NOT emit Window 2!
                var blocks = synth.Push(new long[] { 1, 2, 3, 4, 5, 6 }, finished: false);
                Assert.Single(blocks);
                Assert.Equal(8, synth.Cursor);
                Assert.Equal(10, synth.TokensNeededToEmit);
            }
        }

        // ============================================================
        // 2. Vulkan overlap dispatch & thread-cap bypass vs CPU fallback
        // ============================================================

        [Theory]
        [InlineData(true, 0, true, true)]    // Vulkan + pipeline + Window 1 -> async
        [InlineData(true, 120, true, true)]  // Vulkan + pipeline + Window 2+ -> async
        [InlineData(true, 0, false, false)]  // CPU + pipeline + Window 1 -> sync
        [InlineData(true, 200, false, true)] // CPU + pipeline + Window 2+ -> async
        [InlineData(false, 0, true, false)]  // Pipeline disabled -> sync
        [InlineData(false, 120, true, false)]
        public void ShouldDispatchV5WindowAsync_MatchesExpectedMatrix(
            bool streamPipeline, int cursor, bool vulkanActive, bool expectedAsync)
        {
            Assert.Equal(expectedAsync,
                InferenceEngineV2.ShouldDispatchV5WindowAsync(streamPipeline, cursor, vulkanActive));
        }

        [Theory]
        [InlineData(false, 2, true, 0)]  // Vulkan active -> never cap CPU BLAS threads
        [InlineData(true, 2, true, 0)]   // Vulkan active + EOS -> 0
        [InlineData(false, 2, false, 2)] // Pure CPU non-EOS -> cap to v5OverlapThreads
        [InlineData(true, 2, false, 0)]  // Pure CPU EOS -> uncapped
        public void ResolveV5OverlapMaxThreads_MatchesExpectedMatrix(
            bool isEos, int overlapThreads, bool vulkanActive, int expectedMaxThreads)
        {
            Assert.Equal(expectedMaxThreads,
                InferenceEngineV2.ResolveV5OverlapMaxThreads(isEos, overlapThreads, vulkanActive));
        }

        [Fact]
        public async Task InferStream_VulkanActive_Window1OverlapsGptStepWithoutThreadCap_AndMatchesSyncAudio()
        {
            using var blasScope = GlobalTestStateScope.SetNativeBlasThreads(4);
            int fullThreads = NativeBlas.Threads;
            Assert.True(fullThreads >= 2);
            using var envScope = GlobalTestStateScope.SetEnv("ASTRATTS_V5_OVERLAP_THREADS", "1");

            // 20 tokens = 80 frames; core=8, maxCore=8, lookahead=4, holdback=8 -> multiple windows.
                const int totalTokens = 20;
                using var window1Started = new ManualResetEventSlim(false);
                using var allowWindow1Finish = new ManualResetEventSlim(false);
                using var window1VocoderDone = new ManualResetEventSlim(false);
                int stepsWhileWindow1InFlight = 0;

                var (vkEngine, vkEncp, vkPrompt) = CreateEngine(
                    vulkanAcoustic: true,
                    streamPipeline: true,
                    totalNonEosTokens: totalTokens,
                    coreFrames: 8,
                    maxCoreFrames: 8,
                    holdbackFrames: 8,
                    lookaheadFrames: 4,
                    overlapFrames: 2,
                    leftContextFrames: 4,
                    onGptStep: idx =>
                    {
                        // Token 1 comes from GptEncoder; idx=0 -> token 2, idx=1 -> token 3 (triggers Window 1 PushAsync).
                        // Reaching idx=2 proves gpt_step did not stall for Window 1; wait for the background task to enter
                        // ComputeTarget, record overlap, and release Window 1 deterministically.
                        if (idx == 2)
                        {
                            Assert.True(window1Started.Wait(TimeSpan.FromSeconds(5)),
                                "Timed out waiting for Vulkan Window 1 PushAsync to start");
                            stepsWhileWindow1InFlight++;
                            allowWindow1Finish.Set();
                            // Wait until Window 1 has finished its vocoder work before continuing; otherwise on slow
                            // 2-core runners the synthetic AR loop can finish before Window 1 drains, leaving no
                            // second window to overlap.
                            Assert.True(window1VocoderDone.Wait(TimeSpan.FromSeconds(5)),
                                "Timed out waiting for Vulkan Window 1 vocoder to finish");
                        }
                    },
                    firstVocoderSynthesizeDone: window1VocoderDone);
                vkEncp.Window1Started = window1Started;
                vkEncp.AllowWindow1Finish = allowWindow1Finish;

                var refPhones = new long[] { 1, 2 };
                var targetPhones = new long[] { 3, 4, 5 };
                var bert = new float[1024, targetPhones.Length];
                var refBert = new float[1024, refPhones.Length];
                var referSpec2d = new float[1025, 4];
                var promptCodes = new long[] { 1, 2, 3, 4 };

                var vkChunks = new List<float[]>();
                int callerThreadId = Environment.CurrentManagedThreadId;
                using (vkEngine)
                {
                    await foreach (var chunk in vkEngine.InferStream(
                        targetPhones, bert, refPhones, refBert, promptCodes, referSpec2d, svEmb: null,
                        v5Prompt: vkPrompt))
                    {
                        vkChunks.Add(chunk);
                    }

                    Assert.NotEmpty(vkChunks);
                    Assert.True(vkEncp.TargetOnlyCalls >= 2, $"Expected >= 2 windows, got {vkEncp.TargetOnlyCalls}");
                    // Window 1 ran asynchronously via PushAsync, allowing gpt_step to advance concurrently!
                    Assert.True(window1Started.IsSet, "Window 1 should have started");
                    Assert.True(stepsWhileWindow1InFlight >= 1,
                        "gpt_step must continue advancing while Vulkan Window 1 executes in PushAsync");
                    Assert.NotEqual(callerThreadId, vkEncp.TargetCallThreadIds[0]);
                    // All overlapped windows (including Window 1 and Window 2+) must NOT apply v5OverlapThreads=1 cap.
                    Assert.All(vkEncp.TargetCallThreadCounts, t => Assert.Equal(fullThreads, t));
                    Assert.True(vkEngine.Stats.StreamOverlapWindows >= 2);
                }

                // Compare against synchronous baseline (streamPipeline=false) -> bit-identical audio.
                var (syncEngine, _, syncPrompt) = CreateEngine(
                    vulkanAcoustic: true,
                    streamPipeline: false,
                    totalNonEosTokens: totalTokens,
                    coreFrames: 8,
                    maxCoreFrames: 8,
                    holdbackFrames: 8,
                    lookaheadFrames: 4,
                    overlapFrames: 2,
                    leftContextFrames: 4);
                var syncChunks = new List<float[]>();
                using (syncEngine)
                {
                    await foreach (var chunk in syncEngine.InferStream(
                        targetPhones, bert, refPhones, refBert, promptCodes, referSpec2d, svEmb: null,
                        v5Prompt: syncPrompt))
                    {
                        syncChunks.Add(chunk);
                    }
                    Assert.Equal(0, syncEngine.Stats.StreamOverlapWindows);
                }

                float[] vkAudio = vkChunks.SelectMany(c => c).ToArray();
                float[] syncAudio = syncChunks.SelectMany(c => c).ToArray();
                Assert.Equal(totalTokens * 4 * 480, vkAudio.Length);
                Assert.Equal(syncAudio, vkAudio);
        }

        [Fact]
        public async Task InferStream_VulkanActive_CompletedWindow1YieldsBeforeBlockedNextGptStepReturns()
        {
            const int totalTokens = 20;
            using var nextGptStepEntered = new ManualResetEventSlim(false);
            using var allowNextGptStepReturn = new ManualResetEventSlim(false);
            int nextGptStepReturned = 0;

            var (vkEngine, _, vkPrompt) = CreateEngine(
                vulkanAcoustic: true,
                streamPipeline: true,
                totalNonEosTokens: totalTokens,
                coreFrames: 8,
                maxCoreFrames: 8,
                holdbackFrames: 8,
                lookaheadFrames: 4,
                overlapFrames: 2,
                leftContextFrames: 4,
                onGptStep: idx =>
                {
                    // Token 1 comes from GptEncoder; idx=0 -> token 2, idx=1 -> token 3 (dispatches Window 1 PushAsync).
                    // idx=2 is the active gpt_step right after Window 1 dispatch; block it until the consumer
                    // has actually received Window 1 audio from InferStream.
                    if (idx == 2)
                    {
                        nextGptStepEntered.Set();
                        Assert.True(allowNextGptStepReturn.Wait(TimeSpan.FromSeconds(5)),
                            "Timed out waiting for Window 1 to yield before blocked gpt_step returned");
                        Volatile.Write(ref nextGptStepReturned, 1);
                    }
                });

            var refPhones = new long[] { 1, 2 };
            var targetPhones = new long[] { 3, 4, 5 };
            var bert = new float[1024, targetPhones.Length];
            var refBert = new float[1024, refPhones.Length];
            var referSpec2d = new float[1025, 4];
            var promptCodes = new long[] { 1, 2, 3, 4 };

            var chunks = new List<float[]>();
            using (vkEngine)
            {
                await foreach (var chunk in vkEngine.InferStream(
                    targetPhones, bert, refPhones, refBert, promptCodes, referSpec2d, svEmb: null,
                    v5Prompt: vkPrompt))
                {
                    if (chunks.Count == 0)
                    {
                        // Consumer received Window 1 while idx=2 gpt_step is still blocked!
                        Assert.True(nextGptStepEntered.Wait(TimeSpan.FromSeconds(5)),
                            "Expected next gpt_step to be entered while Window 1 was dispatched");
                        Assert.Equal(0, Volatile.Read(ref nextGptStepReturned));
                        allowNextGptStepReturn.Set();
                    }
                    chunks.Add(chunk);
                }
            }

            Assert.Equal(1, Volatile.Read(ref nextGptStepReturned));
            Assert.NotEmpty(chunks);
            Assert.Equal(totalTokens * 4 * 480, chunks.Sum(c => c.Length));
        }

        [Fact]
        public async Task InferStream_V5_CancellationPropagatesAndStopsProducerCleanly()
        {
            const int totalTokens = 40;
            using var cts = new CancellationTokenSource();

            var (vkEngine, _, vkPrompt) = CreateEngine(
                vulkanAcoustic: true,
                streamPipeline: true,
                totalNonEosTokens: totalTokens,
                coreFrames: 8,
                maxCoreFrames: 8,
                holdbackFrames: 8,
                lookaheadFrames: 4,
                overlapFrames: 2,
                leftContextFrames: 4);

            var refPhones = new long[] { 1, 2 };
            var targetPhones = new long[] { 3, 4, 5 };
            var bert = new float[1024, targetPhones.Length];
            var refBert = new float[1024, refPhones.Length];
            var referSpec2d = new float[1025, 4];
            var promptCodes = new long[] { 1, 2, 3, 4 };

            int received = 0;
            using (vkEngine)
            {
                await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
                {
                    await foreach (var chunk in vkEngine.InferStream(
                        targetPhones, bert, refPhones, refBert, promptCodes, referSpec2d, svEmb: null,
                        cancellationToken: cts.Token,
                        v5Prompt: vkPrompt))
                    {
                        received++;
                        cts.Cancel();
                    }
                });
            }

            Assert.Equal(1, received);
        }

        [Fact]
        public async Task PushAsync_SkipsNativeBlasThreadCap_WhenVulkanAcousticModulesAreActive()
        {
            using var blasScope = GlobalTestStateScope.SetNativeBlasThreads(4);
            int fullThreads = NativeBlas.Threads;
            Assert.True(fullThreads >= 2);

            var (vkEngine, vkEncp, vkPrompt) = CreateEngine(
                vulkanAcoustic: true, streamPipeline: true, totalNonEosTokens: 10,
                coreFrames: 8, maxCoreFrames: 8, holdbackFrames: 0, lookaheadFrames: 4, overlapFrames: 2, leftContextFrames: 4);
            using (vkEngine)
            {
                var synth = vkEngine.CreateV5Streaming(new long[] { 20, 21 }, promptState: vkPrompt);
                var blocks = await synth.PushAsync(new long[] { 1, 2, 3 }, finished: false, maxThreads: 1);
                Assert.NotEmpty(blocks);
                Assert.Single(vkEncp.TargetCallThreadCounts);
                Assert.Equal(fullThreads, vkEncp.TargetCallThreadCounts[0]);
            }

            var (cpuEngine, cpuEncp, cpuPrompt) = CreateEngine(
                vulkanAcoustic: false, streamPipeline: true, totalNonEosTokens: 10,
                coreFrames: 8, maxCoreFrames: 8, holdbackFrames: 0, lookaheadFrames: 4, overlapFrames: 2, leftContextFrames: 4);
            using (cpuEngine)
            {
                var synth = cpuEngine.CreateV5Streaming(new long[] { 20, 21 }, promptState: cpuPrompt);
                var blocks = await synth.PushAsync(new long[] { 1, 2, 3 }, finished: false, maxThreads: 1);
                Assert.NotEmpty(blocks);
                Assert.Single(cpuEncp.TargetCallThreadCounts);
                Assert.Equal(1, cpuEncp.TargetCallThreadCounts[0]);
            }
        }

        // ============================================================
        // 3. Crossfade continuity across short and multi-window utterances
        // ============================================================

        [Theory]
        [InlineData(2)]  // Short single-window utterance (8 frames, flushed at EOS)
        [InlineData(25)] // Multi-window utterance (100 frames across Window 1 + Window 2+ + EOS)
        public void CrossfadeContinuity_ShortAndMultiWindowUtterances_ExactSampleCountAndNoDiscontinuity(int totalTokens)
        {
            var (engine, _, prompt) = CreateEngine(
                vulkanAcoustic: true,
                streamPipeline: false,
                totalNonEosTokens: totalTokens,
                coreFrames: 12,
                maxCoreFrames: 16,
                holdbackFrames: 20,
                lookaheadFrames: 4,
                overlapFrames: 4,
                leftContextFrames: 8);
            using (engine)
            {
                var synth = engine.CreateV5Streaming(new long[] { 20, 21, 22 }, promptState: prompt);
                var allBlocks = new List<float[]>();
                var tokens = new List<long>();

                for (int i = 1; i <= totalTokens; i++)
                {
                    tokens.Add(i);
                    bool finished = i == totalTokens;
                    foreach (var block in synth.Push(tokens, finished))
                    {
                        if (block.Length > 0) allBlocks.Add(block);
                    }
                }

                float[] pcm = allBlocks.SelectMany(b => b).ToArray();
                int expectedSamples = totalTokens * engine.V5Config.SemanticFramesPerToken * engine.V5Config.VocoderUpsample;
                Assert.Equal(expectedSamples, pcm.Length);
                Assert.Equal(expectedSamples, synth.EmittedSamples);
                Assert.Equal(totalTokens * engine.V5Config.SemanticFramesPerToken, synth.Cursor);

                // Verify smooth crossfade (no clicks / NaN / Inf).
                Assert.All(pcm, s => Assert.True(float.IsFinite(s)));
                for (int i = 1; i < pcm.Length; i++)
                {
                    float diff = MathF.Abs(pcm[i] - pcm[i - 1]);
                    Assert.True(diff < 0.05f, $"Unexpected discontinuity at sample {i}: diff={diff}");
                }
            }
        }

        // ============================================================
        // 4. Reference-only encp lookup (ComputeReference)
        // ============================================================

        [Fact]
        public void ComputeReference_SafetensorsAndVulkan_CacheHitReturnsSingleCloneWithoutUnusedFeaTodo()
        {
            var cpuEncp = (SafetensorsV5Encp)RuntimeHelpers.GetUninitializedObject(typeof(SafetensorsV5Encp));
            var vkEncp = (VulkanV5Encp)RuntimeHelpers.GetUninitializedObject(typeof(VulkanV5Encp));

            var cpuCache = new V5EncpCache();
            var vkCache = new V5EncpCache();
            SetPrivateField(cpuEncp, "_cache", cpuCache);
            SetPrivateField(vkEncp, "_cache", vkCache);

            const int tr = 4;
            const int tp = 32; // 128 frames -> feaRef = 512 * 128 * 4 bytes = 262,144 bytes
            var spec = MakeSpec(tr, seed: 9001);
            var promptSem = Enumerable.Range(1, tp).Select(i => (long)i).ToArray();
            var promptPhones = new long[] { 5, 6, 7, 8 };
            var key = V5PromptKey.Compute(spec, tr, promptSem, promptPhones);

            var cachedGe = new float[512];
            Array.Fill(cachedGe, 0.33f);
            var cachedFeaRef = new float[512 * tp * 4];
            for (int i = 0; i < cachedFeaRef.Length; i++)
                cachedFeaRef[i] = (i % 17) * 0.1f;

            cpuCache.SetPrompt(key, cachedGe, cachedFeaRef);
            vkCache.SetPrompt(key, cachedGe, cachedFeaRef);

            // Warm up JIT for both methods before measuring allocations.
            _ = cpuEncp.ComputeReference(promptSem, promptPhones, spec, tr, key);
            _ = vkEncp.ComputeReference(promptSem, promptPhones, spec, tr, key);

            int feaRefBytes = cachedFeaRef.Length * sizeof(float);

            long vkBefore = GC.GetAllocatedBytesForCurrentThread();
            var (vkRef, vkFrames) = vkEncp.ComputeReference(promptSem, promptPhones, spec, tr, key);
            long vkAlloc = GC.GetAllocatedBytesForCurrentThread() - vkBefore;

            long cpuBefore = GC.GetAllocatedBytesForCurrentThread();
            var (cpuRef, cpuFrames) = cpuEncp.ComputeReference(promptSem, promptPhones, spec, tr, key);
            long cpuAlloc = GC.GetAllocatedBytesForCurrentThread() - cpuBefore;

            Assert.Equal(tp * 4, vkFrames);
            Assert.Equal(tp * 4, cpuFrames);
            Assert.NotSame(cachedFeaRef, vkRef);
            Assert.NotSame(cachedFeaRef, cpuRef);
            Assert.Equal(cachedFeaRef, vkRef);
            Assert.Equal(cachedFeaRef, cpuRef);

            // Must allocate only ~1 feaRef clone (NOT 2x feaRef + ge like Compute with target==prompt).
            Assert.True(vkAlloc < feaRefBytes * 1.25,
                $"VulkanV5Encp.ComputeReference allocated {vkAlloc} bytes for {feaRefBytes}-byte feaRef (expected single clone)");
            Assert.True(cpuAlloc < feaRefBytes * 1.25,
                $"SafetensorsV5Encp.ComputeReference allocated {cpuAlloc} bytes for {feaRefBytes}-byte feaRef (expected single clone)");
        }

        [Fact]
        public void SafetensorsV5Encp_RealSyntheticModel_ComputeReferenceMatchesComputeFeaRef()
        {
            string encpPath = SyntheticSafetensorsBuilder.WriteV5Encp(_tempDir, seed: 303);
            var encp = SafetensorsV5Encp.Load(encpPath, blasThreads: 2);

            var promptSem = new long[] { 1, 2, 3, 4 };
            var promptPhones = new long[] { 10, 11, 12 };
            var spec = MakeSpec(4, seed: 777);
            var key = V5PromptKey.Compute(spec, 4, promptSem, promptPhones);

            var (refOnly, refOnlyFrames) = encp.ComputeReference(promptSem, promptPhones, spec, 4, key);
            var (fullRef, fullRefFrames, _, _, _) = encp.Compute(promptSem, promptPhones, promptSem, promptPhones, spec, 4, key);

            Assert.Equal(fullRefFrames, refOnlyFrames);
            Assert.Equal(fullRef, refOnly);
        }
    }
}

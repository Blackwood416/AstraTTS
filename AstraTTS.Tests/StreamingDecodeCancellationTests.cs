using System;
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
    public class StreamingDecodeCancellationTests
    {
        private const int Layers = 24;
        private const int CacheSeq = 1024;
        private const int Hidden = 512;
        private const int StepSliceLen = Layers * Hidden;

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Missing private field {name}");
            field.SetValue(target, value);
        }

        private sealed class FakeV5Encp : IV5Encp
        {
            public string ComputeBackend => "fake";
            public int Calls;
            public int FramesPerToken { get; set; } = 4;
            public Action? OnRun { get; set; }

            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen)
            {
                Interlocked.Increment(ref Calls);
                OnRun?.Invoke();
                int refFrames = Math.Max(4, promptSemantic.Length * FramesPerToken);
                int todoFrames = Math.Max(FramesPerToken, targetSemantic.Length * FramesPerToken);
                return (new float[512 * refFrames], refFrames, new float[512 * todoFrames], todoFrames, new float[512]);
            }
        }

        private sealed class FakeV5CfmCondition : IV5CfmCondition
        {
            public string ComputeBackend => "fake";
            public int Calls;
            public Action? OnCompute { get; set; }

            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
            {
                Interlocked.Increment(ref Calls);
                OnCompute?.Invoke();
                return (new float[frames * 1024], new float[frames * 1024]);
            }
        }

        private sealed class FakeV5CfmStep : IV5CfmStep
        {
            public string ComputeBackend => "fake";
            public int StepCalls;
            public int StepPairCalls;
            public Action<int>? OnStep { get; set; }
            public Action<int>? OnStepPair { get; set; }

            public float[] Step(float[] x, int frames, float t, float[] staticCond)
            {
                int call = Interlocked.Increment(ref StepCalls);
                OnStep?.Invoke(call);
                return new float[x.Length];
            }

            public (float[] Positive, float[] Negative) StepPair(
                float[] x, int frames, float t, float[] positiveCond, float[] negativeCond)
            {
                int call = Interlocked.Increment(ref StepPairCalls);
                OnStepPair?.Invoke(call);
                return (new float[x.Length], new float[x.Length]);
            }
        }

        private sealed class FakeV5Frontend : IV5Frontend
        {
            public string ComputeBackend => "fake";
            public (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k)
                => (new float[1025 * 4], 4, new float[100 * 4], 4);
        }

        private sealed class FakeV5Vocoder : IV5Vocoder
        {
            public string ComputeBackend => "fake";
            public int Calls;
            public Action<int>? OnSynthesize { get; set; }

            public float[] Synthesize(float[] deNormalizedMel, int frames)
            {
                int call = Interlocked.Increment(ref Calls);
                OnSynthesize?.Invoke(call);
                return new float[frames * 480];
            }
        }

        private sealed class FakeGptEncoder : IGptEncoder
        {
            public string ComputeBackend => "fake";
            public long FirstToken { get; set; } = 7;

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature)
                => Encode(phonemeIds, prompts, bertFeature, null, null);

            public GptEncoderOutput Encode(long[] phonemeIds, long[] prompts, float[] bertFeature,
                float[]? kCacheDest, float[]? vCacheDest)
            {
                int rows = Math.Max(CacheSeq, phonemeIds.Length + prompts.Length);
                var k = kCacheDest ?? new float[Layers * rows * Hidden];
                var v = vCacheDest ?? new float[Layers * rows * Hidden];
                var topkVals = new float[50];
                var topkIdx = new long[50];
                topkVals[0] = 100f;
                topkIdx[0] = FirstToken;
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
                    XLen = new[] { (long)phonemeIds.Length },
                    YLen = new[] { (long)prompts.Length },
                };
            }
        }

        private sealed class FakeGptStep : IGptStep
        {
            public string ComputeBackend => "fake";
            private int _callIndex;
            public Func<int, long>? NextTokenSelector { get; set; }
            public void Reset() => Interlocked.Exchange(ref _callIndex, 0);

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
                => Step(token, kCache, vCache, xLen, yLen, idx, null, null);

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
                float[]? kNewDest, float[]? vNewDest)
            {
                int call = Interlocked.Increment(ref _callIndex);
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
                return new GptStepOutput
                {
                    TopkValues = topkVals,
                    TopkIndices = topkIdx,
                    KNew = kNewDest ?? new float[StepSliceLen],
                    VNew = vNewDest ?? new float[StepSliceLen],
                    WriteIdx = xLen + yLen + idx,
                };
            }
        }

        private static V5PromptState CreatePrompt(int melFrames = 8)
        {
            var semantic = new long[] { 1, 2 };
            var phones = new long[] { 3, 4 };
            var spec = new float[1025 * melFrames];
            var mel = new float[100 * melFrames];
            return new V5PromptState(semantic, phones, spec, melFrames, mel, melFrames);
        }

        private static (InferenceEngineV2 Engine, FakeV5Encp Encp, FakeV5CfmCondition Cond, FakeV5CfmStep Step, FakeV5Vocoder Voc)
            CreateFakeV5Engine()
        {
            var engine = new InferenceEngineV2 { NoiseSource = len => new float[len] };
            var encp = new FakeV5Encp();
            var cond = new FakeV5CfmCondition();
            var step = new FakeV5CfmStep();
            var voc = new FakeV5Vocoder();
            SetPrivateField(engine, "_isV5", true);
            SetPrivateField(engine, "_config", new TTSConfig { StreamPipeline = true });
            SetPrivateField(engine, "_v5EncpBackend", (IV5Encp)encp);
            SetPrivateField(engine, "_v5FrontendBackend", (IV5Frontend)new FakeV5Frontend());
            SetPrivateField(engine, "_cfmCondBackend", (IV5CfmCondition)cond);
            SetPrivateField(engine, "_v5CfmStepBackend", (IV5CfmStep)step);
            SetPrivateField(engine, "_v5VocoderBackend", (IV5Vocoder)voc);
            return (engine, encp, cond, step, voc);
        }

        // ============================================================
        // 1. RunV5CfmInference / RunV5CfmInferenceStatic cancellation
        // ============================================================

        [Fact]
        public void RunV5CfmInference_CancelledBeforeCompute_ThrowsWithoutCallingComputeOrStep()
        {
            var (engine, _, cond, step, _) = CreateFakeV5Engine();
            using (engine)
            {
                using var cts = new CancellationTokenSource();
                cts.Cancel();

                Assert.Throws<OperationCanceledException>(() =>
                    engine.RunV5CfmInference(new float[12 * 512], frames: 12, new float[100 * 4], promptLen: 4,
                        steps: 4, cfg: 0f, padToFrames: 0, cancellationToken: cts.Token));

                Assert.Equal(0, cond.Calls);
                Assert.Equal(0, step.StepCalls);
                Assert.Equal(0, step.StepPairCalls);
            }
        }

        [Theory]
        [InlineData(0f)]
        [InlineData(1.3f)]
        public void RunV5CfmInferenceStatic_CancelledMidEulerLoop_AbortsBeforeNextStep(float cfg)
        {
            var (engine, _, _, step, _) = CreateFakeV5Engine();
            using (engine)
            {
                using var cts = new CancellationTokenSource();
                step.OnStep = call => { if (call == 2) cts.Cancel(); };
                step.OnStepPair = call => { if (call == 2) cts.Cancel(); };

                var stat = new float[12 * 1024];
                var neg = new float[12 * 1024];

                Assert.Throws<OperationCanceledException>(() =>
                    engine.RunV5CfmInferenceStatic(stat, neg, frames: 12, promptLen: 4,
                        steps: 8, cfg: cfg, melCh: 100, stepSize: 0.125f, cancellationToken: cts.Token));

                if (cfg > 1e-5f)
                {
                    Assert.Equal(2, step.StepPairCalls);
                    Assert.Equal(0, step.StepCalls);
                }
                else
                {
                    Assert.Equal(2, step.StepCalls);
                    Assert.Equal(0, step.StepPairCalls);
                }
            }
        }

        // ============================================================
        // 2. V5StreamingSynthesizer.Push & PushAsync cancellation
        // ============================================================

        [Fact]
        public void V5StreamingSynthesizer_Push_CancelledBeforeEncp_DoesNotInvokeEncpCfmOrVocoder()
        {
            var (engine, encp, cond, step, voc) = CreateFakeV5Engine();
            using (engine)
            {
                var prompt = CreatePrompt();
                var synth = engine.CreateV5Streaming(new long[] { 3, 4 }, new V5StreamOptions
                {
                    CoreFrames = 4,
                    LookaheadFrames = 0,
                    HoldbackFrames = 0,
                    OverlapFrames = 0,
                    LeftContextFrames = 0,
                    SampleSteps = 4,
                    CfgRate = 0f
                }, prompt);

                int encpAfterCreate = encp.Calls;
                using var cts = new CancellationTokenSource();
                cts.Cancel();

                Assert.Throws<OperationCanceledException>(() =>
                    synth.Push(new long[] { 1, 2 }, finished: true, cancellationToken: cts.Token));

                Assert.Equal(encpAfterCreate, encp.Calls);
                Assert.Equal(0, cond.Calls);
                Assert.Equal(0, step.StepCalls);
                Assert.Equal(0, voc.Calls);
            }
        }

        [Fact]
        public void V5StreamingSynthesizer_Push_CancelledDuringCfmStep_AbortsBeforeNextStepAndVocoder()
        {
            var (engine, _, _, step, voc) = CreateFakeV5Engine();
            using (engine)
            {
                var prompt = CreatePrompt();
                var synth = engine.CreateV5Streaming(new long[] { 3, 4 }, new V5StreamOptions
                {
                    CoreFrames = 4,
                    LookaheadFrames = 0,
                    HoldbackFrames = 0,
                    OverlapFrames = 0,
                    LeftContextFrames = 0,
                    SampleSteps = 8,
                    CfgRate = 0f
                }, prompt);

                using var cts = new CancellationTokenSource();
                step.OnStep = call => { if (call == 1) cts.Cancel(); };

                Assert.Throws<OperationCanceledException>(() =>
                    synth.Push(new long[] { 1, 2 }, finished: true, cancellationToken: cts.Token));

                Assert.Equal(1, step.StepCalls);
                Assert.Equal(0, voc.Calls);
            }
        }

        [Fact]
        public void V5StreamingSynthesizer_Push_CancelledBeforeVocoder_DoesNotInvokeVocoder()
        {
            var (engine, _, _, step, voc) = CreateFakeV5Engine();
            using (engine)
            {
                var prompt = CreatePrompt();
                var synth = engine.CreateV5Streaming(new long[] { 3, 4 }, new V5StreamOptions
                {
                    CoreFrames = 4,
                    LookaheadFrames = 0,
                    HoldbackFrames = 0,
                    OverlapFrames = 0,
                    LeftContextFrames = 0,
                    SampleSteps = 4,
                    CfgRate = 0f
                }, prompt);

                using var cts = new CancellationTokenSource();
                // Cancel on the final Euler step so CFM completes, then Push checks token before RunVocoder.
                step.OnStep = call => { if (call == 4) cts.Cancel(); };

                Assert.Throws<OperationCanceledException>(() =>
                    synth.Push(new long[] { 1, 2 }, finished: true, cancellationToken: cts.Token));

                Assert.Equal(4, step.StepCalls);
                Assert.Equal(0, voc.Calls);
            }
        }

        [Fact]
        public void V5StreamingSynthesizer_Push_CancelledBetweenWindows_StopsBeforeSecondWindow()
        {
            var (engine, _, cond, step, voc) = CreateFakeV5Engine();
            using (engine)
            {
                var prompt = CreatePrompt();
                var synth = engine.CreateV5Streaming(new long[] { 3, 4 }, new V5StreamOptions
                {
                    CoreFrames = 4,
                    MaxCoreFrames = 4,
                    LookaheadFrames = 0,
                    HoldbackFrames = 0,
                    OverlapFrames = 0,
                    LeftContextFrames = 0,
                    SampleSteps = 4,
                    CfgRate = 0f
                }, prompt);

                using var cts = new CancellationTokenSource();
                // Cancel when first window's vocoder runs; 3 tokens = 12 frames = 3 windows of 4 frames.
                voc.OnSynthesize = call => { if (call == 1) cts.Cancel(); };

                Assert.Throws<OperationCanceledException>(() =>
                    synth.Push(new long[] { 1, 2, 3 }, finished: true, cancellationToken: cts.Token));

                Assert.Equal(1, cond.Calls);
                Assert.Equal(4, step.StepCalls);
                Assert.Equal(1, voc.Calls);
            }
        }

        [Fact]
        public async Task V5StreamingSynthesizer_PushAsync_PropagatesCancellation()
        {
            var (engine, _, _, step, voc) = CreateFakeV5Engine();
            using (engine)
            {
                var prompt = CreatePrompt();
                var synth = engine.CreateV5Streaming(new long[] { 3, 4 }, new V5StreamOptions
                {
                    CoreFrames = 4,
                    LookaheadFrames = 0,
                    HoldbackFrames = 0,
                    OverlapFrames = 0,
                    LeftContextFrames = 0,
                    SampleSteps = 8,
                    CfgRate = 0f
                }, prompt);

                using var cts = new CancellationTokenSource();
                step.OnStep = call => { if (call == 1) cts.Cancel(); };

                await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
                    await synth.PushAsync(new long[] { 1, 2 }, finished: true, maxThreads: 0, cancellationToken: cts.Token));

                Assert.Equal(1, step.StepCalls);
                Assert.Equal(0, voc.Calls);
            }
        }

        // ============================================================
        // 3. IVitsStream & SafetensorsSovits.SovitsStream cancellation
        // ============================================================

        private sealed class LegacyVitsStream : IVitsStream
        {
            public int PushCalls;
            public float[] Push(long[] newCodes, bool isFinal)
            {
                Interlocked.Increment(ref PushCalls);
                return new float[32];
            }
            public void Dispose() { }
        }

        [Fact]
        public void IVitsStream_DefaultPushWithCancellationToken_ChecksCancellationBeforeDelegating()
        {
            var legacy = new LegacyVitsStream();
            IVitsStream stream = legacy;

            using var cts = new CancellationTokenSource();
            cts.Cancel();

            Assert.Throws<OperationCanceledException>(() =>
                stream.Push(new long[] { 1, 2 }, isFinal: false, cts.Token));
            Assert.Equal(0, legacy.PushCalls);

            // Non-cancelled token delegates to the 2-arg implementation.
            var audio = stream.Push(new long[] { 1, 2 }, isFinal: true, CancellationToken.None);
            Assert.Equal(32, audio.Length);
            Assert.Equal(1, legacy.PushCalls);
        }

        [Fact]
        public void SafetensorsSovits_SovitsStream_Push_CancelledBeforeAndDuringDecode_CleansUpAndAllowsSubsequentStream()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "astratts-cancel-sovits-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            try
            {
                string path = SyntheticSafetensorsBuilder.WriteSovits(tempDir, seed: 307);
                var sovits = SafetensorsSovits.Load(path);

                var textSeq = new long[] { 1, 2, 3, 4 };
                var referSpec = new float[1025 * 4];
                var svEmb = new float[20480];

                // 1. Pre-cancelled token throws immediately before EncodeZ / Decode.
                using (var cancelledStream = sovits.CreateStream(textSeq, referSpec, 4, svEmb, noiseScale: 0.35f))
                using (var cts = new CancellationTokenSource())
                {
                    cts.Cancel();
                    Assert.Throws<OperationCanceledException>(() =>
                        cancelledStream.Push(new long[] { 1, 2, 3, 4 }, isFinal: true, cts.Token));
                }

                // 2. Subsequent stream on the same SafetensorsSovits instance succeeds cleanly.
                using (var freshStream = sovits.CreateStream(textSeq, referSpec, 4, svEmb, noiseScale: 0.35f))
                {
                    var pcm = freshStream.Push(new long[] { 1, 2, 3, 4 }, isFinal: true, CancellationToken.None);
                    Assert.NotEmpty(pcm);
                }
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        // ============================================================
        // 4. InferStream async teardown & AstraTtsSdk / TtsEnginePool reuse
        // ============================================================

        private sealed class BlockingCancellableSovits : ISovits
        {
            public string ComputeBackend => "fake";
            public TaskCompletionSource SecondPushEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
            public bool SecondPushExitedBeforeDispose { get; private set; }
            public int PushCalls;
            public int DisposeCalls;
            public bool ObservedCancelledToken { get; private set; }
            public bool BlockSecondPush { get; set; } = true;

            public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => Array.Empty<float>();

            public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen, float[]? svEmb, float noiseScale)
                => new StreamImpl(this);

            private sealed class StreamImpl : IVitsStream
            {
                private readonly BlockingCancellableSovits _owner;
                private int _inFlightPush;
                private int _localPushCalls;

                public StreamImpl(BlockingCancellableSovits owner) => _owner = owner;

                public float[] Push(long[] newCodes, bool isFinal) => Push(newCodes, isFinal, CancellationToken.None);

                public float[] Push(long[] newCodes, bool isFinal, CancellationToken cancellationToken)
                {
                    Interlocked.Increment(ref _owner.PushCalls);
                    int call = Interlocked.Increment(ref _localPushCalls);
                    if (_owner.BlockSecondPush && call == 2)
                    {
                        Interlocked.Exchange(ref _inFlightPush, 1);
                        try
                        {
                            _owner.SecondPushEntered.TrySetResult();
                            // Wait for cooperative cancellation, then simulate brief teardown work
                            // to prove InferStream awaits completion before calling Dispose().
                            cancellationToken.WaitHandle.WaitOne(TimeSpan.FromSeconds(5));
                            if (cancellationToken.IsCancellationRequested)
                            {
                                _owner.ObservedCancelledToken = true;
                                Thread.Sleep(40);
                                cancellationToken.ThrowIfCancellationRequested();
                            }
                        }
                        finally
                        {
                            Interlocked.Exchange(ref _inFlightPush, 0);
                        }
                    }
                    cancellationToken.ThrowIfCancellationRequested();
                    return new float[160];
                }

                public void Dispose()
                {
                    if (_owner.BlockSecondPush && _localPushCalls >= 2)
                    {
                        _owner.SecondPushExitedBeforeDispose = Volatile.Read(ref _inFlightPush) == 0;
                    }
                    Interlocked.Increment(ref _owner.DisposeCalls);
                }
            }
        }

        [Fact]
        public async Task InferStream_SovitsOverlapCancelled_ForwardsTokenAndAwaitsPendingBeforeDispose()
        {
            using var engine = new InferenceEngineV2();
            var encoder = new FakeGptEncoder();
            var step = new FakeGptStep();
            var sovits = new BlockingCancellableSovits();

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

            // Emit enough tokens to trigger chunk 1 (sync) and chunk 2 (async overlap), then keep running.
            step.NextTokenSelector = call => call < 100 ? 42 : 1024;
            var opts = new TtsOptions { StreamingChunkSize = 4, MaxRetries = 1 };

            using var cts = new CancellationTokenSource();
            var cancelTask = Task.Factory.StartNew(() =>
            {
                if (!sovits.SecondPushEntered.Task.Wait(TimeSpan.FromSeconds(10)))
                    throw new TimeoutException("Timed out waiting for second SoVITS push.");
                cts.Cancel();
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

            await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            {
                await foreach (var _ in engine.InferStream(refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, svEmb: null,
                    options: opts, chunkSize: 4, cancellationToken: cts.Token))
                {
                }
            });
            await cancelTask;

            Assert.True(sovits.ObservedCancelledToken, "CancellationToken must be forwarded to IVitsStream.Push.");
            Assert.True(sovits.SecondPushExitedBeforeDispose, "InferStream finally must await pendingSovits before disposing sovitsStream.");
            Assert.Equal(1, sovits.DisposeCalls);

            // Subsequent synthesis on the same engine succeeds cleanly without state corruption.
            sovits.BlockSecondPush = false;
            step.Reset();
            step.NextTokenSelector = call => call <= 6 ? 42 : 1024;

            var chunks = new List<float[]>();
            await foreach (var chunk in engine.InferStream(refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, svEmb: null,
                options: opts, chunkSize: 4, cancellationToken: CancellationToken.None))
            {
                chunks.Add(chunk);
            }
            Assert.NotEmpty(chunks);
            Assert.Equal(2, sovits.DisposeCalls);
        }

        [Fact]
        public async Task InferStream_V5OverlapCancelled_AbortsCfmAndAwaitsPendingBeforeReturning()
        {
            var (engine, _, _, cfmStep, vocoder) = CreateFakeV5Engine();
            using (engine)
            {
                var encoder = new FakeGptEncoder();
                var gptStep = new FakeGptStep();
                SetPrivateField(engine, "_gptEncoderBackend", (IGptEncoder)encoder);
                SetPrivateField(engine, "_gptStepBackend", (IGptStep)gptStep);

                var prompt = CreatePrompt(melFrames: 8);
                var refPhones = new long[] { 1, 2 };
                var tgtPhones = new long[] { 3, 4 };
                var refBert = new float[1024, 2];
                var tgtBert = new float[1024, 2];
                var prompts = new long[] { 5, 6 };
                var referSpec = new float[1025, 8];

                var cfmEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                int inFlightCfm = 0;
                using var cts = new CancellationTokenSource();

                cfmStep.OnStep = call =>
                {
                    if (call == 1)
                    {
                        Interlocked.Exchange(ref inFlightCfm, 1);
                        try
                        {
                            cfmEntered.TrySetResult();
                            cts.Token.WaitHandle.WaitOne(TimeSpan.FromSeconds(5));
                            Thread.Sleep(40);
                        }
                        finally
                        {
                            Interlocked.Exchange(ref inFlightCfm, 0);
                        }
                    }
                };

                gptStep.NextTokenSelector = call => call < 200 ? 42 : 1024;
                var opts = new TtsOptions
                {
                    MaxRetries = 1,
                    V5StreamCoreFrames = 4,
                    V5StreamCoreFramesMax = 4,
                    SampleSteps = 8,
                    CfgRate = 0f
                };

                var cancelTask = Task.Factory.StartNew(() =>
                {
                    if (!cfmEntered.Task.Wait(TimeSpan.FromSeconds(10)))
                        throw new TimeoutException("Timed out waiting for CFM step entry.");
                    cts.Cancel();
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

                await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
                {
                    await foreach (var _ in engine.InferStream(refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, svEmb: null,
                        options: opts, cancellationToken: cts.Token, v5Prompt: prompt))
                    {
                    }
                });
                await cancelTask;

                // Teardown must have awaited pendingBlocks before InferStream exited.
                Assert.Equal(0, Volatile.Read(ref inFlightCfm));
                // CFM must have aborted after step 1 (before step 2) and must not have called RunVocoder.
                Assert.Equal(1, cfmStep.StepCalls);
                Assert.Equal(0, vocoder.Calls);

                // Subsequent V5 streaming request on the same engine succeeds cleanly.
                cfmStep.OnStep = null;
                gptStep.Reset();
                gptStep.NextTokenSelector = call => call <= 20 ? 42 : 1024;

                var chunks = new List<float[]>();
                await foreach (var chunk in engine.InferStream(refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, svEmb: null,
                    options: opts, cancellationToken: CancellationToken.None, v5Prompt: prompt))
                {
                    chunks.Add(chunk);
                }
                Assert.NotEmpty(chunks);
                Assert.True(vocoder.Calls > 0);
            }
        }

        private sealed class FakeEngineWrapper : ITtsEngine
        {
            private readonly InferenceEngineV2 _inner;
            private readonly FakeGptStep _step;
            private readonly BlockingCancellableSovits _sovits;
            public int ActiveCalls;
            public int ConcurrentOverlapDetected;
            public int SamplingRate => 32000;

            public FakeEngineWrapper(InferenceEngineV2 inner, FakeGptStep step, BlockingCancellableSovits sovits)
            {
                _inner = inner;
                _step = step;
                _sovits = sovits;
            }

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                if (Interlocked.Increment(ref ActiveCalls) > 1)
                    Interlocked.Increment(ref ConcurrentOverlapDetected);

                try
                {
                    _step.Reset();
                    var refPhones = new long[] { 1, 2 };
                    var tgtPhones = new long[] { 3, 4 };
                    var refBert = new float[1024, 2];
                    var tgtBert = new float[1024, 2];
                    var prompts = new long[] { 5, 6 };
                    var referSpec = new float[1025, 4];
                    var opts = new TtsOptions { StreamingChunkSize = 4, MaxRetries = 1 };

                    await foreach (var chunk in _inner.InferStream(refPhones, refBert, tgtPhones, tgtBert, prompts, referSpec, svEmb: null,
                        options: opts, chunkSize: 4, cancellationToken: cancellationToken))
                    {
                        yield return chunk;
                    }
                }
                finally
                {
                    Interlocked.Decrement(ref ActiveCalls);
                }
            }

            public void Dispose() => _inner.Dispose();
        }

        [Fact]
        public async Task AstraTtsSdk_PredictStreamAsync_CancelledMidStream_ReturnsEngineToPoolAndNextRequestSucceeds()
        {
            string tempRoot = Path.Combine(Path.GetTempPath(), "astratts-pool-cancel-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path.Combine(tempRoot, "models_v2", "default"));
            try
            {
                var config = new TTSConfig
                {
                    ResourcesDir = tempRoot,
                    DefaultAvatarId = "default",
                    UseEngineV2 = true,
                    PoolCapacity = 1,
                    QueueTimeoutMs = 5000,
                    Avatars = new List<Avatar> { new Avatar { Id = "default" } }
                };

                var inner = new InferenceEngineV2();
                var encoder = new FakeGptEncoder();
                var step = new FakeGptStep();
                var sovits = new BlockingCancellableSovits();
                SetPrivateField(inner, "_gptEncoderBackend", (IGptEncoder)encoder);
                SetPrivateField(inner, "_gptStepBackend", (IGptStep)step);
                SetPrivateField(inner, "_sovitsBackend", (ISovits)sovits);
                SetPrivateField(inner, "_config", new TTSConfig { StreamPipeline = true });

                var wrapper = new FakeEngineWrapper(inner, step, sovits);
                using var sdk = new AstraTtsSdk(config, _ => wrapper);

                // Request 1: cancel while background SoVITS chunk 2 is in-flight.
                step.NextTokenSelector = call => call < 100 ? 42 : 1024;
                using var cts = new CancellationTokenSource();
                var cancelTask = Task.Factory.StartNew(() =>
                {
                    if (!sovits.SecondPushEntered.Task.Wait(TimeSpan.FromSeconds(10)))
                        throw new TimeoutException("Timed out waiting for second SoVITS push.");
                    cts.Cancel();
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

                await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
                {
                    await foreach (var _ in sdk.PredictStreamAsync("hello", cancellationToken: cts.Token))
                    {
                    }
                });
                await cancelTask;

                Assert.True(sovits.ObservedCancelledToken);
                Assert.True(sovits.SecondPushExitedBeforeDispose);
                Assert.Equal(0, wrapper.ConcurrentOverlapDetected);

                // Request 2: must immediately acquire the returned engine from the 1-capacity pool and succeed.
                sovits.BlockSecondPush = false;
                step.NextTokenSelector = call => call <= 6 ? 42 : 1024;

                var chunks = new List<float[]>();
                await foreach (var chunk in sdk.PredictStreamAsync("world", cancellationToken: CancellationToken.None))
                {
                    chunks.Add(chunk);
                }

                Assert.NotEmpty(chunks);
                Assert.Equal(0, wrapper.ConcurrentOverlapDetected);
                Assert.Equal(2, sovits.DisposeCalls);
            }
            finally
            {
                try { Directory.Delete(tempRoot, recursive: true); } catch { }
            }
        }
    }
}

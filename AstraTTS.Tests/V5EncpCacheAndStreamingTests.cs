using System;
using System.Collections.Concurrent;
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
    [Collection("SyntheticSafetensors")]
    public class V5EncpCacheAndStreamingTests : IDisposable
    {
        private readonly string _tempDir;

        public V5EncpCacheAndStreamingTests()
        {
            _tempDir = Path.Combine(Path.GetTempPath(), "astratts-v5-lru-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(_tempDir);
        }

        public void Dispose()
        {
            try { Directory.Delete(_tempDir, recursive: true); } catch { }
        }

        private static float[] MakeSpec(int frames, int seed)
        {
            var rng = new Random(seed);
            var spec = new float[1025 * frames];
            for (int i = 0; i < spec.Length; i++)
                spec[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return spec;
        }

        private static void SetPrivateField(object target, string name, object? value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"Missing field {name} on {target.GetType().Name}");
            field.SetValue(target, value);
        }

        // ============================================================
        // 1. Bounded LRU eviction order
        // ============================================================

        [Fact]
        public void V5EncpCache_LruEvictionOrder_PromotesHitsAndEvictsLeastRecentlyUsed()
        {
            Assert.True(V5EncpCache.DefaultCapacity >= ReferenceCache.DefaultCapacity);
            var cache = new V5EncpCache(capacity: 4);

            var keys = new V5PromptKey[5];
            var ges = new float[5][];
            var feas = new float[5][];
            for (int i = 0; i < 5; i++)
            {
                var spec = MakeSpec(frames: 4, seed: 100 + i);
                keys[i] = V5PromptKey.Compute(spec, 4, new long[] { 10 + i, 20 + i }, new long[] { 1 + i, 2 + i });
                ges[i] = new float[] { i + 0.1f };
                feas[i] = new float[] { i + 0.5f };
            }

            // Fill 0, 1, 2, 3 (MRU -> LRU: 3, 2, 1, 0).
            for (int i = 0; i < 4; i++)
                cache.SetPrompt(keys[i], ges[i], feas[i]);

            Assert.Equal(4, cache.GeCount);
            Assert.Equal(4, cache.FeaRefCount);

            // Access 0 and 1 so 2 becomes the least recently used (MRU -> LRU: 1, 0, 3, 2).
            cache.TryGetPrompt(keys[0], out var g0, out var f0);
            Assert.Same(ges[0], g0);
            Assert.Same(feas[0], f0);

            cache.TryGetPrompt(keys[1], out var g1, out var f1);
            Assert.Same(ges[1], g1);
            Assert.Same(feas[1], f1);

            // Insert 4 -> must evict 2 (the LRU entry), keeping 4, 1, 0, 3.
            cache.SetPrompt(keys[4], ges[4], feas[4]);
            Assert.Equal(4, cache.GeCount);
            Assert.Equal(4, cache.FeaRefCount);

            cache.TryGetPrompt(keys[2], out var g2, out var f2);
            Assert.Null(g2);
            Assert.Null(f2);

            foreach (int alive in new[] { 0, 1, 3, 4 })
            {
                cache.TryGetPrompt(keys[alive], out var g, out var f);
                Assert.Same(ges[alive], g);
                Assert.Same(feas[alive], f);
            }
        }

        // ============================================================
        // 2. Collision-safe key matching
        // ============================================================

        [Fact]
        public void V5EncpCache_CollisionSafeKeys_DistinguishesSubtleInputDifferences()
        {
            var specA = MakeSpec(frames: 4, seed: 500);
            var specB = (float[])specA.Clone();
            specB[specB.Length - 1] += 1e-6f; // single float delta at tail

            var refKeyA = V5RefSpecKey.Compute(specA, 4);
            var refKeyB = V5RefSpecKey.Compute(specB, 4);
            var refKeyShorter = V5RefSpecKey.Compute(specA, 3);

            Assert.NotEqual(refKeyA, refKeyB);
            Assert.NotEqual(refKeyA, refKeyShorter);

            // Boundary split ambiguity check: [1, 2] + [3] vs [1] + [2, 3] must never collide.
            var promptSplit1 = V5PromptKey.Compute(refKeyA, new long[] { 1, 2 }, new long[] { 3 });
            var promptSplit2 = V5PromptKey.Compute(refKeyA, new long[] { 1 }, new long[] { 2, 3 });
            Assert.NotEqual(promptSplit1, promptSplit2);

            // Single token change in promptSemantic or promptPhones must not collide.
            var promptDiffSem = V5PromptKey.Compute(refKeyA, new long[] { 1, 3 }, new long[] { 3 });
            var promptDiffPh = V5PromptKey.Compute(refKeyA, new long[] { 1, 2 }, new long[] { 4 });
            Assert.NotEqual(promptSplit1, promptDiffSem);
            Assert.NotEqual(promptSplit1, promptDiffPh);

            // Same prompt tokens with different referSpec must not collide.
            var promptDiffRef = V5PromptKey.Compute(refKeyB, new long[] { 1, 2 }, new long[] { 3 });
            Assert.NotEqual(promptSplit1, promptDiffRef);

            // Dictionary lookup with identical 32-bit hash prefix (synthetic V5Digest256 differing in H3)
            // must still distinguish entries via full 256-bit equality.
            var cache = new V5EncpCache(capacity: 4);
            var synthKey1 = new V5RefSpecKey(new V5Digest256(1, 2, 3, 4), 4);
            var synthKey2 = new V5RefSpecKey(new V5Digest256(1, 2, 3, 5), 4);
            var ge1 = new float[] { 1f };
            var ge2 = new float[] { 2f };
            cache.SetGe(synthKey1, ge1);
            cache.SetGe(synthKey2, ge2);

            Assert.True(cache.TryGetGe(synthKey1, out var out1));
            Assert.True(cache.TryGetGe(synthKey2, out var out2));
            Assert.Same(ge1, out1);
            Assert.Same(ge2, out2);
        }

        // ============================================================
        // 3. Thread safety under concurrent lookups/updates/evictions
        // ============================================================

        [Fact]
        public void V5EncpCache_ConcurrentLookupsAndEvictions_AreThreadSafe()
        {
            var cache = new V5EncpCache(capacity: 4);
            const int totalRefs = 8;
            var keys = new V5PromptKey[totalRefs];
            var ges = new float[totalRefs][];
            var feas = new float[totalRefs][];
            for (int i = 0; i < totalRefs; i++)
            {
                var spec = MakeSpec(frames: 2, seed: 700 + i);
                keys[i] = V5PromptKey.Compute(spec, 2, new long[] { i, i + 1 }, new long[] { i + 10 });
                ges[i] = new float[] { i * 1.0f };
                feas[i] = new float[] { i * 10.0f };
            }

            var exceptions = new ConcurrentBag<Exception>();
            using var start = new ManualResetEventSlim(false);
            var threads = new Thread[8];
            for (int t = 0; t < threads.Length; t++)
            {
                int tid = t;
                threads[t] = new Thread(() =>
                {
                    try
                    {
                        start.Wait();
                        var rng = new Random(1000 + tid);
                        for (int iter = 0; iter < 500; iter++)
                        {
                            int idx = rng.Next(totalRefs);
                            if (iter % 3 == 0)
                            {
                                cache.SetPrompt(keys[idx], ges[idx], feas[idx]);
                            }
                            else if (iter % 3 == 1)
                            {
                                if (cache.TryGetGe(keys[idx].RefSpecKey, out var g) && g != null)
                                    Assert.Equal(idx * 1.0f, g[0]);
                            }
                            else
                            {
                                cache.TryGetPrompt(keys[idx], out var g, out var f);
                                if (g != null) Assert.Equal(idx * 1.0f, g[0]);
                                if (f != null) Assert.Equal(idx * 10.0f, f[0]);
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        exceptions.Add(ex);
                    }
                });
                threads[t].Start();
            }
            start.Set();
            foreach (var thread in threads) thread.Join();

            Assert.Empty(exceptions);
            Assert.InRange(cache.GeCount, 1, 4);
            Assert.InRange(cache.FeaRefCount, 1, 4);
        }

        // ============================================================
        // 4. Interleaved 4-reference LRU hits on BOTH SafetensorsV5Encp and VulkanV5Encp
        // ============================================================

        [Fact]
        public void SafetensorsV5Encp_And_VulkanV5Encp_FourInterleavedReferences_HitLruCacheWithoutRecomputing()
        {
            // Uninitialized instances have null weights: any cache miss invoking RefEncode or DecodeEncp
            // will immediately throw NullReferenceException.
            var cpuEncp = (SafetensorsV5Encp)RuntimeHelpers.GetUninitializedObject(typeof(SafetensorsV5Encp));
            var vkEncp = (VulkanV5Encp)RuntimeHelpers.GetUninitializedObject(typeof(VulkanV5Encp));

            var cpuCache = new V5EncpCache();
            var vkCache = new V5EncpCache();
            SetPrivateField(cpuEncp, "_cache", cpuCache);
            SetPrivateField(vkEncp, "_cache", vkCache);

            const int refCount = 4;
            const int tr = 3;
            const int tp = 2;
            var specs = new float[refCount][];
            var promptSems = new long[refCount][];
            var promptPhones = new long[refCount][];
            var promptKeys = new V5PromptKey[refCount];
            var expectedGe = new float[refCount][];
            var expectedFeaRef = new float[refCount][];

            for (int i = 0; i < refCount; i++)
            {
                specs[i] = MakeSpec(tr, seed: 2000 + i);
                promptSems[i] = new long[] { 10 + i, 20 + i };
                promptPhones[i] = new long[] { 3 + i, 4 + i, 5 + i };
                promptKeys[i] = V5PromptKey.Compute(specs[i], tr, promptSems[i], promptPhones[i]);
                expectedGe[i] = new float[512];
                Array.Fill(expectedGe[i], 0.1f * (i + 1));
                expectedFeaRef[i] = new float[512 * tp * 4];
                Array.Fill(expectedFeaRef[i], -0.25f * (i + 1));

                cpuCache.SetPrompt(promptKeys[i], expectedGe[i], expectedFeaRef[i]);
                vkCache.SetPrompt(promptKeys[i], expectedGe[i], expectedFeaRef[i]);
            }

            // Interleave all 4 references multiple times across both CPU and Vulkan backends.
            for (int round = 0; round < 3; round++)
            {
                for (int i = 0; i < refCount; i++)
                {
                    // Full Compute (with precomputed key) hits cache and short-circuits DecodeEncp.
                    var c = cpuEncp.Compute(promptSems[i], promptPhones[i], promptSems[i], promptPhones[i], specs[i], tr, promptKeys[i]);
                    var v = vkEncp.Compute(promptSems[i], promptPhones[i], promptSems[i], promptPhones[i], specs[i], tr, promptKeys[i]);

                    Assert.Equal(expectedFeaRef[i], c.FeaRef);
                    Assert.Equal(expectedFeaRef[i], c.FeaTodo);
                    Assert.Equal(expectedGe[i], c.Ge);
                    Assert.Equal(expectedFeaRef[i], v.FeaRef);
                    Assert.Equal(expectedFeaRef[i], v.FeaTodo);
                    Assert.Equal(expectedGe[i], v.Ge);

                    // ComputeTarget also hits cache without calling RefEncode or DecodeEncp.
                    var ct = cpuEncp.ComputeTarget(promptSems[i], promptPhones[i], promptSems[i], promptPhones[i], specs[i], tr, promptKeys[i]);
                    var vt = vkEncp.ComputeTarget(promptSems[i], promptPhones[i], promptSems[i], promptPhones[i], specs[i], tr, promptKeys[i]);
                    Assert.Equal(expectedFeaRef[i], ct.FeaTodo);
                    Assert.Equal(expectedFeaRef[i], vt.FeaTodo);
                    Assert.Equal(tp * 4, ct.FeaTodoFrames);
                    Assert.Equal(tp * 4, vt.FeaTodoFrames);
                }
            }
        }

        [Fact]
        public void SafetensorsV5Encp_RealSyntheticModel_ComputeTargetMatchesComputeAndCachesFourReferences()
        {
            string path = SyntheticSafetensorsBuilder.WriteV5Encp(_tempDir, seed: 303);
            var encp = SafetensorsV5Encp.Load(path, blasThreads: 2);
            var uncachedBaseline = SafetensorsV5Encp.Load(path, blasThreads: 2);

            const int tr = 4;
            var targetSem = new long[] { 5, 12, 27 };
            var targetPh = new long[] { 2, 4, 6, 8 };

            var prompts = new V5PromptState[4];
            var baselineResults = new (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge)[4];

            for (int i = 0; i < 4; i++)
            {
                var spec = MakeSpec(tr, seed: 3100 + i);
                var pSem = new long[] { 1 + i, 2 + i };
                var pPh = new long[] { 10 + i, 20 + i, 30 + i };
                prompts[i] = new V5PromptState(pSem, pPh, spec, tr, new float[100 * 8], 8);
                Assert.NotNull(prompts[i].EncpCacheKey);

                baselineResults[i] = uncachedBaseline.Compute(pSem, pPh, targetSem, targetPh, spec, tr);
                var first = encp.Compute(pSem, pPh, targetSem, targetPh, spec, tr, prompts[i].EncpCacheKey);
                Assert.Equal(baselineResults[i].FeaRef, first.FeaRef);
                Assert.Equal(baselineResults[i].FeaTodo, first.FeaTodo);
                Assert.Equal(baselineResults[i].Ge, first.Ge);
            }

            // All 4 references are now in the LRU cache; verify ComputeTarget matches exact numerical output.
            for (int i = 0; i < 4; i++)
            {
                var p = prompts[i];
                var (feaTodo, feaTodoFrames) = encp.ComputeTarget(
                    p.PromptSemantic, p.PromptPhones,
                    targetSem, targetPh,
                    p.ReferSpec, p.ReferSpecLen,
                    p.EncpCacheKey);

                Assert.Equal(baselineResults[i].FeaTodoFrames, feaTodoFrames);
                Assert.Equal(baselineResults[i].FeaTodo, feaTodo);
            }
        }

        // ============================================================
        // 5. V5StreamingSynthesizer.Push calls ComputeTarget (zero feaRef clones)
        // ============================================================

        private sealed class TrackingV5Encp : IV5Encp
        {
            public string ComputeBackend => "TrackingFake";
            public int FullComputeCalls { get; private set; }
            public int TargetOnlyCalls { get; private set; }
            public int FeaRefAllocations { get; private set; }
            public List<V5PromptKey?> SeenKeys { get; } = new();
            public List<int> TargetCallThreadCounts { get; } = new();
            public List<int> TargetCallThreadIds { get; } = new();
            public int TargetDelayMs { get; set; }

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
                FeaRefAllocations++;
                SeenKeys.Add(cacheKey);
                int refFrames = promptSemantic.Length * 4;
                int todoFrames = targetSemantic.Length * 4;
                return (new float[512 * refFrames], refFrames, BuildTargetFea(targetSemantic), todoFrames, new float[512]);
            }

            public (float[] FeaTodo, int FeaTodoFrames) ComputeTarget(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen,
                V5PromptKey? cacheKey = null)
            {
                if (TargetDelayMs > 0) Thread.Sleep(TargetDelayMs);
                TargetOnlyCalls++;
                SeenKeys.Add(cacheKey);
                TargetCallThreadCounts.Add(NativeBlas.Threads);
                TargetCallThreadIds.Add(Environment.CurrentManagedThreadId);
                return (BuildTargetFea(targetSemantic), targetSemantic.Length * 4);
            }

            private static float[] BuildTargetFea(long[] targetSemantic)
            {
                int frames = targetSemantic.Length * 4;
                var fea = new float[512 * frames];
                for (int t = 0; t < frames; t++)
                    fea[t] = (targetSemantic[t / 4] + 1) * 0.01f;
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

        private sealed class DeterministicGptStep : IGptStep
        {
            private readonly int _totalNonEosTokens;
            public string ComputeBackend => "Fake";
            public int StepThreads { get; init; } = 8;

            public DeterministicGptStep(int totalNonEosTokens)
            {
                _totalNonEosTokens = totalNonEosTokens;
            }

            public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
            {
                // Initial token is produced by GPT encoder (1 token); step idx produces token idx + 2.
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
            public string ComputeBackend => "Fake";
            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
                => (new float[frames * 1024], new float[frames * 1024]);
        }

        private sealed class FakeV5CfmStep : IV5CfmStep
        {
            public string ComputeBackend => "Fake";
            public float[] Step(float[] x, int frames, float t, float[] staticCond)
                => new float[100 * frames];
        }

        private sealed class DeterministicV5Vocoder : IV5Vocoder
        {
            private readonly int _upsample;
            public DeterministicV5Vocoder(int upsample) => _upsample = upsample;
            public string ComputeBackend => "Fake";

            public float[] Synthesize(float[] deNormalizedMel, int frames)
            {
                var audio = new float[frames * _upsample];
                for (int i = 0; i < audio.Length; i++)
                    audio[i] = ((i % 97) - 48) * 1e-3f;
                return audio;
            }
        }

        private static (InferenceEngineV2 Engine, TrackingV5Encp Encp, V5PromptState Prompt) CreateTrackingV5Engine(
            bool streamPipeline, int totalNonEosTokens, int stepThreads = 8)
        {
            var engine = new InferenceEngineV2();
            var encp = new TrackingV5Encp();
            var config = new TTSConfig
            {
                StreamPipeline = streamPipeline,
            };
            config.Inference.SampleSteps = 4;
            config.Inference.CfgRate = 0f;
            config.Inference.V5StreamCoreFrames = 8;
            config.Inference.V5StreamCoreFramesMax = 8;
            SetPrivateField(engine, "_config", config);
            SetPrivateField(engine, "_isV5", true);
            SetPrivateField(engine, "_gptEncoderBackend", new FakeGptEncoder());
            SetPrivateField(engine, "_gptStepBackend", new DeterministicGptStep(totalNonEosTokens) { StepThreads = stepThreads });
            SetPrivateField(engine, "_v5FrontendBackend", new FakeV5Frontend());
            SetPrivateField(engine, "_v5EncpBackend", encp);
            SetPrivateField(engine, "_cfmCondBackend", new FakeV5CfmCondition());
            SetPrivateField(engine, "_v5CfmStepBackend", new FakeV5CfmStep());
            SetPrivateField(engine, "_v5VocoderBackend", new DeterministicV5Vocoder(engine.V5Config.VocoderUpsample));
            engine.NoiseSource = len => new float[len];

            // Configure small stream window params so multiple windows emit within ~25 tokens.
            var v5Cfg = engine.V5Config;
            v5Cfg.StreamCoreFrames = 8;
            v5Cfg.StreamCoreFramesMax = 8;
            v5Cfg.StreamLookaheadFrames = 4;
            v5Cfg.StreamHoldbackFrames = 0;
            v5Cfg.StreamOverlapFrames = 2;
            v5Cfg.StreamLeftContextFrames = 4;

            const int promptTokens = 4;
            int refFrames = promptTokens * v5Cfg.SemanticFramesPerToken;
            var prompt = new V5PromptState(
                promptSemantic: new long[] { 1, 2, 3, 4 },
                promptPhones: new long[] { 10, 11, 12, 13 },
                referSpec: MakeSpec(4, seed: 4242),
                referSpecLen: 4,
                referMel: new float[v5Cfg.MelChannels * refFrames],
                referMelFrames: refFrames);

            return (engine, encp, prompt);
        }

        [Fact]
        public void V5StreamingSynthesizer_Push_UsesComputeTargetWithPrecomputedKeyAndZeroFeaRefAllocations()
        {
            var (engine, encp, prompt) = CreateTrackingV5Engine(streamPipeline: false, totalNonEosTokens: 12);
            try
            {
                var options = new V5StreamOptions
                {
                    CoreFrames = 8,
                    MaxCoreFrames = 8,
                    LookaheadFrames = 4,
                    HoldbackFrames = 0,
                    OverlapFrames = 2,
                    LeftContextFrames = 4,
                    SampleSteps = 4,
                    CfgRate = 0f,
                };
                var synth = engine.CreateV5Streaming(new long[] { 20, 21, 22 }, options, prompt);
                Assert.Equal(1, encp.FullComputeCalls);
                Assert.Equal(0, encp.TargetOnlyCalls);
                Assert.Equal(1, encp.FeaRefAllocations);
                Assert.Equal(prompt.EncpCacheKey, encp.SeenKeys[0]);

                // Push Window 1 (3 tokens = 12 frames = 8 core + 4 lookahead)
                var w1 = synth.Push(new long[] { 1, 2, 3 }, finished: false);
                Assert.NotEmpty(w1);
                // Push Window 2 (5 tokens = 20 frames)
                var w2 = synth.Push(new long[] { 1, 2, 3, 4, 5 }, finished: false);
                Assert.NotEmpty(w2);
                // Push EOS (6 tokens = 24 frames)
                var w3 = synth.Push(new long[] { 1, 2, 3, 4, 5, 6 }, finished: true);
                Assert.NotEmpty(w3);

                // Push must NEVER call Full Compute or allocate feaRef on any streaming window.
                Assert.Equal(1, encp.FullComputeCalls);
                Assert.Equal(1, encp.FeaRefAllocations);
                Assert.Equal(3, encp.TargetOnlyCalls);
                Assert.All(encp.SeenKeys, k => Assert.Equal(prompt.EncpCacheKey, k));
            }
            finally
            {
                engine.Dispose();
            }
        }

        // ============================================================
        // 6. InferStream: Window 1 sync at full threads, Window 2+ async at v5OverlapThreads, identical audio
        // ============================================================

        [Fact]
        public async Task InferStream_V5Window1RunsSynchronouslyAtFullThreads_SubsequentWindowsOverlapCapped_AudioIdentical()
        {
            string? prevOverlapEnv = Environment.GetEnvironmentVariable("ASTRATTS_V5_OVERLAP_THREADS");
            try
            {
                // Initialize NativeBlas with at least 4 threads so we can clearly observe uncapped vs capped (=1).
                NativeBlas.Initialize(4);
                int fullThreads = NativeBlas.Threads;
                Assert.True(fullThreads >= 2, $"Expected at least 2 NativeBlas threads, got {fullThreads}");
                Environment.SetEnvironmentVariable("ASTRATTS_V5_OVERLAP_THREADS", "1");

                const int totalTokens = 12; // 48 frames -> Window 1 (cursor 0->8), Window 2+ (cursor > 0), EOS
                var refPhones = new long[] { 1, 2 };
                var targetPhones = new long[] { 3, 4, 5 };
                var bert = new float[1024, targetPhones.Length];
                var refBert = new float[1024, refPhones.Length];
                var referSpec2d = new float[1025, 4];
                var promptCodes = new long[] { 1, 2, 3, 4 };

                // 1) Run with streamPipeline = true.
                var (pipeEngine, pipeEncp, pipePrompt) = CreateTrackingV5Engine(streamPipeline: true, totalNonEosTokens: totalTokens);
                var pipeChunks = new List<float[]>();
                int callerThreadId = Environment.CurrentManagedThreadId;
                try
                {
                    await foreach (var chunk in pipeEngine.InferStream(
                        targetPhones, bert, refPhones, refBert, promptCodes, referSpec2d, svEmb: null,
                        v5Prompt: pipePrompt))
                    {
                        pipeChunks.Add(chunk);
                    }

                    Assert.NotEmpty(pipeChunks);
                    Assert.True(pipeEncp.TargetOnlyCalls >= 2, $"Expected >= 2 streaming windows, got {pipeEncp.TargetOnlyCalls}");

                    // Window 1 (index 0): executed synchronously on caller thread at full threads (no BeginThreadCap(1)).
                    Assert.Equal(fullThreads, pipeEncp.TargetCallThreadCounts[0]);
                    Assert.Equal(callerThreadId, pipeEncp.TargetCallThreadIds[0]);

                    // At least one subsequent pre-EOS window (Cursor > 0) ran asynchronously with v5OverlapThreads=1.
                    Assert.True(pipeEngine.Stats.StreamOverlapWindows >= 1,
                        $"Expected >= 1 overlapped window after Window 1, got {pipeEngine.Stats.StreamOverlapWindows}");
                    Assert.Contains(1, pipeEncp.TargetCallThreadCounts.Skip(1));
                }
                finally
                {
                    pipeEngine.Dispose();
                }

                // 2) Run baseline with streamPipeline = false and verify identical audio output.
                var (syncEngine, _, syncPrompt) = CreateTrackingV5Engine(streamPipeline: false, totalNonEosTokens: totalTokens);
                var syncChunks = new List<float[]>();
                try
                {
                    await foreach (var chunk in syncEngine.InferStream(
                        targetPhones, bert, refPhones, refBert, promptCodes, referSpec2d, svEmb: null,
                        v5Prompt: syncPrompt))
                    {
                        syncChunks.Add(chunk);
                    }
                    Assert.Equal(0, syncEngine.Stats.StreamOverlapWindows);
                }
                finally
                {
                    syncEngine.Dispose();
                }

                float[] pipeAudio = pipeChunks.SelectMany(c => c).ToArray();
                float[] syncAudio = syncChunks.SelectMany(c => c).ToArray();
                Assert.Equal(syncAudio.Length, pipeAudio.Length);
                Assert.Equal(syncAudio, pipeAudio);
            }
            finally
            {
                Environment.SetEnvironmentVariable("ASTRATTS_V5_OVERLAP_THREADS", prevOverlapEnv);
            }
        }
    }
}

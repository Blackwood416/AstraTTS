using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// V2 按请求切换参考音频/参考文本，以及 V5 prompt 不可变快照的纯逻辑与并发测试。
    /// 不依赖 GPU 或模型权重：解析/缓存/锁共享直接验证，V5 推理通过注入假后端验证
    /// 每次调用都只使用自己的 V5PromptState。
    /// </summary>
    public class V2ReferenceSwitchingTests
    {
        private static TTSConfig CreateConfig(params Avatar[] avatars)
        {
            var config = new TTSConfig { DefaultAvatarId = "default" };
            config.Avatars.AddRange(avatars);
            return config;
        }

        private static Avatar CreateAvatar(string id, params (string Id, string AudioPath, string Text)[] references)
        {
            var avatar = new Avatar { Id = id, DefaultReferenceId = references.Length > 0 ? references[0].Id : "default" };
            foreach (var r in references)
            {
                avatar.References.Add(new ReferenceAudio
                {
                    Id = r.Id,
                    AudioPath = r.AudioPath,
                    Text = r.Text,
                    Language = "zh"
                });
            }
            return avatar;
        }

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            field.SetValue(target, value);
        }

        private static T GetPrivateField<T>(object target, string name)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            return (T)field.GetValue(target)!;
        }

        [Fact]
        public void ResolveReference_DefaultAvatarIdFallback_UsesFirstAvatarAndDefaultReference()
        {
            // 兼容 DefaultAvatarId=default 但 Avatars 只有 chenxing 的配置
            var config = CreateConfig(CreateAvatar("chenxing",
                ("default", "normal.wav", "良宵方始，不必心急。"),
                ("happy", "happy.wav", "今天真开心。")));

            var (avatar, reference) = TtsEngineV2.ResolveReference(config, null, null);

            Assert.Equal("chenxing", avatar.Id);
            Assert.Equal("default", reference.Id);
        }

        [Fact]
        public void ResolveReference_ExplicitAvatarAndReference_MatchesById()
        {
            var config = CreateConfig(
                CreateAvatar("chenxing", ("default", "normal.wav", "你好")),
                CreateAvatar("other", ("default", "other.wav", "你好"), ("angry", "angry.wav", "生气")));

            var (avatar, reference) = TtsEngineV2.ResolveReference(config, "other", "angry");

            Assert.Equal("other", avatar.Id);
            Assert.Equal("angry", reference.Id);
        }

        [Fact]
        public void ResolveReference_EmptyReferenceId_UsesAvatarDefaultReference()
        {
            var avatar = CreateAvatar("chenxing",
                ("first", "first.wav", "一"),
                ("second", "second.wav", "二"));
            avatar.DefaultReferenceId = "second";
            var config = CreateConfig(avatar);

            var (resolvedAvatar, reference) = TtsEngineV2.ResolveReference(config, "chenxing", "");

            Assert.Equal("chenxing", resolvedAvatar.Id);
            Assert.Equal("second", reference.Id);
        }

        [Fact]
        public void ResolveReference_UnknownExplicitAvatar_ThrowsValidationException()
        {
            var config = CreateConfig(CreateAvatar("chenxing", ("default", "normal.wav", "你好")));

            var ex = Assert.Throws<TtsValidationException>(() =>
                TtsEngineV2.ResolveReference(config, "ghost", null));
            Assert.Contains("ghost", ex.Message);
        }

        [Fact]
        public void ResolveReference_UnknownReferenceId_ThrowsValidationException()
        {
            var config = CreateConfig(CreateAvatar("chenxing", ("default", "normal.wav", "你好")));

            var ex = Assert.Throws<TtsValidationException>(() =>
                TtsEngineV2.ResolveReference(config, "chenxing", "missing"));
            Assert.Contains("missing", ex.Message);
        }

        [Fact]
        public void ResolveReference_AvatarWithoutReferences_ThrowsValidationException()
        {
            var config = CreateConfig(new Avatar { Id = "empty" });

            Assert.Throws<TtsValidationException>(() =>
                TtsEngineV2.ResolveReference(config, "empty", null));
        }

        [Fact]
        public void ResolveReferenceAudioPath_ValidatesFileExistence()
        {
            string tempRoot = Path.Combine(Path.GetTempPath(), $"astratts_ref_{Guid.NewGuid():N}");
            try
            {
                var avatar = CreateAvatar("chenxing", ("default", "ok.wav", "你好"));
                var config = new TTSConfig { ResourcesDir = tempRoot, DefaultAvatarId = "default" };
                config.Avatars.Add(avatar);

                string fullPath = Path.Combine(tempRoot, "avatars", "chenxing", "references", "ok.wav");
                Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
                File.WriteAllBytes(fullPath, new byte[] { 0 });

                string resolved = TtsEngineV2.ResolveReferenceAudioPath(config, avatar, avatar.References[0]);
                Assert.Equal(fullPath, resolved);

                var missing = new ReferenceAudio { Id = "missing", AudioPath = "missing.wav", Text = "你好" };
                var ex = Assert.Throws<TtsValidationException>(() =>
                    TtsEngineV2.ResolveReferenceAudioPath(config, avatar, missing));
                Assert.Contains("chenxing", ex.Message);
                Assert.Contains("missing", ex.Message);
                Assert.DoesNotContain(tempRoot, ex.Message, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("missing.wav", ex.Message, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("references", ex.Message, StringComparison.OrdinalIgnoreCase);
            }
            finally
            {
                if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, true);
            }
        }

        [Fact]
        public void ReferenceCache_ReusesHit_AndEvictsOldestAtCapacity()
        {
            var cache = new ReferenceCache(4);
            var states = new List<ReferenceState>();
            for (int i = 0; i < 4; i++)
            {
                var state = new ReferenceState("avatar", $"ref{i}",
                    new long[] { i }, new float[1, 1024], new long[] { i }, new float[0, 0], null, null);
                states.Add(state);
                cache.Add("avatar", $"ref{i}", state);
            }

            Assert.Equal(4, cache.Count);
            Assert.True(cache.TryGet("avatar", "ref0", out var hit));
            Assert.Same(states[0], hit);

            var fifth = new ReferenceState("avatar", "ref4",
                new long[] { 4 }, new float[1, 1024], new long[] { 4 }, new float[0, 0], null, null);
            cache.Add("avatar", "ref4", fifth);

            Assert.Equal(4, cache.Count);
            Assert.False(cache.TryGet("avatar", "ref0", out _));
            Assert.True(cache.TryGet("avatar", "ref4", out var fifthHit));
            Assert.Same(fifth, fifthHit);
        }

        [Fact]
        public void ReferenceCache_DistinguishesAvatarAndReferencePairs()
        {
            var cache = new ReferenceCache(4);
            var a = new ReferenceState("a", "default", new long[] { 1 }, new float[1, 1024], new long[] { 1 }, new float[0, 0], null, null);
            var b = new ReferenceState("b", "default", new long[] { 2 }, new float[1, 1024], new long[] { 2 }, new float[0, 0], null, null);
            cache.Add("a", "default", a);
            cache.Add("b", "default", b);

            Assert.True(cache.TryGet("a", "default", out var hitA));
            Assert.Same(a, hitA);
            Assert.True(cache.TryGet("b", "default", out var hitB));
            Assert.Same(b, hitB);
        }

        [Fact]
        public void ShareResourcesFrom_SharesReferenceLockAndCachedStates()
        {
            var config = CreateConfig(CreateAvatar("chenxing", ("default", "normal.wav", "你好")));
            var template = new TtsEngineV2();
            var follower = new TtsEngineV2();
            try
            {
                SetPrivateField(template, "_config", config);
                var state = new ReferenceState("chenxing", "default",
                    new long[] { 1, 2 }, new float[2, 1024], new long[] { 3, 4 }, new float[0, 0], null, null);
                GetPrivateField<ReferenceCache>(template, "_referenceCache").Add("chenxing", "default", state);

                follower.ShareResourcesFrom(template);

                Assert.Same(
                    GetPrivateField<object>(template, "_referenceLock"),
                    GetPrivateField<object>(follower, "_referenceLock"));

                var followerCache = GetPrivateField<ReferenceCache>(follower, "_referenceCache");
                Assert.True(followerCache.TryGet("chenxing", "default", out var shared));
                Assert.Same(state, shared);
            }
            finally
            {
                follower.Dispose();
                template.Dispose();
            }
        }

        [Fact]
        public void EnsureReference_UsesCachedState_WithoutTouchingEngineBackends()
        {
            var config = CreateConfig(CreateAvatar("chenxing", ("default", "normal.wav", "你好")));
            var state = new ReferenceState("chenxing", "default",
                new long[] { 1 }, new float[1, 1024], new long[] { 2 }, new float[0, 0], null, null);
            using var engine = new TtsEngineV2();
            SetPrivateField(engine, "_config", config);
            GetPrivateField<ReferenceCache>(engine, "_referenceCache").Add("chenxing", "default", state);

            // 命中缓存时即使模型未加载也应直接返回快照
            var actual = engine.EnsureReference(null, null);
            Assert.Same(state, actual);
        }

        [Fact]
        public void EnsureReference_InvalidSelection_ThrowsBeforeModelAccess()
        {
            var config = CreateConfig(CreateAvatar("chenxing", ("default", "normal.wav", "你好")));
            using var engine = new TtsEngineV2();
            SetPrivateField(engine, "_config", config);

            Assert.Throws<TtsValidationException>(() => engine.EnsureReference("ghost", null));
            Assert.Throws<TtsValidationException>(() => engine.EnsureReference(null, "ghost"));
        }

        [Fact]
        public void EnsureReference_MissingAudioFile_ThrowsValidationException()
        {
            string tempRoot = Path.Combine(Path.GetTempPath(), $"astratts_ref_{Guid.NewGuid():N}");
            try
            {
                var config = new TTSConfig { ResourcesDir = tempRoot, DefaultAvatarId = "default" };
                config.Avatars.Add(CreateAvatar("chenxing", ("default", "missing.wav", "你好")));
                using var engine = new TtsEngineV2();
                SetPrivateField(engine, "_config", config);

                var ex = Assert.Throws<TtsValidationException>(() => engine.EnsureReference(null, null));
                Assert.Contains("chenxing", ex.Message);
                Assert.Contains("default", ex.Message);
                Assert.DoesNotContain(tempRoot, ex.Message, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("missing.wav", ex.Message, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("references", ex.Message, StringComparison.OrdinalIgnoreCase);
            }
            finally
            {
                if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, true);
            }
        }

        // ============================================================
        // V5PromptState 快照隔离（假后端，不依赖真实权重）
        // ============================================================

        private sealed class RecordingV5Encp : IV5Encp
        {
            public string ComputeBackend => "fake";
            public readonly List<(long[] PromptSemantic, long[] PromptPhones, float[] ReferSpec, int ReferSpecLen, long[] TargetSemantic, long[] TargetPhones)> Calls = new();
            public int FeaRefFrames = 8;
            public int FeaTodoFrames = 8;

            public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
                long[] promptSemantic, long[] promptPhones,
                long[] targetSemantic, long[] targetPhones,
                float[] referSpec, int referSpecLen)
            {
                lock (Calls)
                {
                    Calls.Add((promptSemantic, promptPhones, referSpec, referSpecLen, targetSemantic, targetPhones));
                }
                return (new float[512 * FeaRefFrames], FeaRefFrames,
                        new float[512 * FeaTodoFrames], FeaTodoFrames,
                        new float[512]);
            }
        }

        private sealed class RecordingV5CfmCondition : IV5CfmCondition
        {
            public string ComputeBackend => "fake";
            public (float[] Static, float[] NegativeStatic) Compute(float[] promptX, int frames, float[] condition)
                => (new float[frames * 1024], new float[frames * 1024]);
        }

        private sealed class ZeroV5CfmStep : IV5CfmStep
        {
            public string ComputeBackend => "fake";
            public float[] Step(float[] x, int frames, float t, float[] staticCond) => new float[x.Length];
        }

        private sealed class ZeroV5Vocoder : IV5Vocoder
        {
            public string ComputeBackend => "fake";
            public float[] Synthesize(float[] deNormalizedMel, int frames) => new float[frames * 480];
        }

        private static (InferenceEngineV2 Engine, RecordingV5Encp Encp) CreateFakeV5Engine()
        {
            var engine = new InferenceEngineV2
            {
                NoiseSource = length => new float[length]
            };
            var encp = new RecordingV5Encp();
            SetPrivateField(engine, "_isV5", true);
            SetPrivateField(engine, "_v5EncpBackend", (IV5Encp)encp);
            SetPrivateField(engine, "_cfmCondBackend", (IV5CfmCondition)new RecordingV5CfmCondition());
            SetPrivateField(engine, "_v5CfmStepBackend", (IV5CfmStep)new ZeroV5CfmStep());
            SetPrivateField(engine, "_v5VocoderBackend", (IV5Vocoder)new ZeroV5Vocoder());
            return (engine, encp);
        }

        private static V5PromptState CreatePrompt(int seed, int melFrames = 8)
        {
            var semantic = Enumerable.Range(0, 2).Select(i => (long)(seed * 10 + i)).ToArray();
            var phones = Enumerable.Range(0, 2).Select(i => (long)(seed * 100 + i)).ToArray();
            var spec = new float[1025 * melFrames];
            Array.Fill(spec, seed + 0.5f);
            var mel = new float[100 * melFrames];
            Array.Fill(mel, seed + 0.25f);
            return new V5PromptState(semantic, phones, spec, melFrames, mel, melFrames);
        }

        [Fact]
        public void RunV5Synthesis_UsesExplicitPromptSnapshot_NotSharedEnginePrompt()
        {
            var (engine, encp) = CreateFakeV5Engine();
            try
            {
                var sharedPrompt = CreatePrompt(1);
                var requestPrompt = CreatePrompt(2);
                engine.SetV5Prompt(sharedPrompt.PromptSemantic, sharedPrompt.PromptPhones,
                    sharedPrompt.ReferSpec, sharedPrompt.ReferSpecLen, sharedPrompt.ReferMel, sharedPrompt.ReferMelFrames);

                var audio = engine.RunV5Synthesis(new long[] { 1, 2 }, new long[] { 3, 4 }, 4, 0f, requestPrompt);

                Assert.NotEmpty(audio);
                Assert.NotEmpty(encp.Calls);
                foreach (var call in encp.Calls)
                {
                    Assert.Same(requestPrompt.PromptSemantic, call.PromptSemantic);
                    Assert.Same(requestPrompt.PromptPhones, call.PromptPhones);
                    Assert.Same(requestPrompt.ReferSpec, call.ReferSpec);
                    Assert.Equal(requestPrompt.ReferSpecLen, call.ReferSpecLen);
                }

                // 未显式传快照时回退到共享状态（兼容 SetV5Prompt 调用方）
                encp.Calls.Clear();
                engine.RunV5Synthesis(new long[] { 1, 2 }, new long[] { 3, 4 }, 4, 0f);
                Assert.All(encp.Calls, call => Assert.Same(sharedPrompt.PromptSemantic, call.PromptSemantic));
            }
            finally
            {
                engine.Dispose();
            }
        }

        [Fact]
        public async Task RunV5Synthesis_ConcurrentRequests_KeepPromptSnapshotsIsolated()
        {
            var (engine, encp) = CreateFakeV5Engine();
            try
            {
                var promptA = CreatePrompt(1);
                var promptB = CreatePrompt(2);
                var promptC = CreatePrompt(3);
                engine.SetV5Prompt(promptC.PromptSemantic, promptC.PromptPhones,
                    promptC.ReferSpec, promptC.ReferSpecLen, promptC.ReferMel, promptC.ReferMelFrames);

                var targets = new Dictionary<long[], V5PromptState>
                {
                    [new long[] { 1001, 1002 }] = promptA,
                    [new long[] { 2001, 2002 }] = promptB
                };

                var calls = targets.Select(kv => Task.Run(() =>
                {
                    for (int i = 0; i < 4; i++)
                        engine.RunV5Synthesis(kv.Key, new long[] { 3, 4 }, 4, 0f, kv.Value);
                })).ToArray();
                var mutator = Task.Run(() =>
                {
                    for (int i = 0; i < 20; i++)
                        engine.SetV5Prompt(promptC.PromptSemantic, promptC.PromptPhones,
                            promptC.ReferSpec, promptC.ReferSpecLen, promptC.ReferMel, promptC.ReferMelFrames);
                });

                await Task.WhenAll(calls.Append(mutator));

                Assert.Equal(8, encp.Calls.Count);
                foreach (var call in encp.Calls)
                {
                    Assert.True(targets.TryGetValue(call.TargetSemantic, out var expected),
                        "encp 收到了未预期的目标 token 数组");
                    Assert.Same(expected.PromptSemantic, call.PromptSemantic);
                    Assert.Same(expected.PromptPhones, call.PromptPhones);
                    Assert.Same(expected.ReferSpec, call.ReferSpec);
                }
            }
            finally
            {
                engine.Dispose();
            }
        }

        [Fact]
        public void V5StreamingSynthesizer_UsesPromptSnapshot_WhenEnginePromptChanges()
        {
            var (engine, encp) = CreateFakeV5Engine();
            try
            {
                var promptA = CreatePrompt(1);
                var promptB = CreatePrompt(2);
                var promptC = CreatePrompt(3);
                engine.SetV5Prompt(promptB.PromptSemantic, promptB.PromptPhones,
                    promptB.ReferSpec, promptB.ReferSpecLen, promptB.ReferMel, promptB.ReferMelFrames);

                var options = new V5StreamOptions
                {
                    CoreFrames = 2,
                    LookaheadFrames = 0,
                    HoldbackFrames = 0,
                    OverlapFrames = 0,
                    LeftContextFrames = 0,
                    SampleSteps = 4,
                    CfgRate = 0f
                };
                var synth = engine.CreateV5Streaming(new long[] { 3, 4 }, options, promptA);

                // 合成器创建后共享引擎状态被其他请求改写，本请求仍必须使用 promptA
                engine.SetV5Prompt(promptC.PromptSemantic, promptC.PromptPhones,
                    promptC.ReferSpec, promptC.ReferSpecLen, promptC.ReferMel, promptC.ReferMelFrames);

                var blocks = synth.Push(new long[] { 1, 2 }, finished: true);

                Assert.NotEmpty(blocks);
                Assert.NotEmpty(encp.Calls);
                Assert.All(encp.Calls, call =>
                {
                    Assert.Same(promptA.PromptSemantic, call.PromptSemantic);
                    Assert.Same(promptA.PromptPhones, call.PromptPhones);
                    Assert.Same(promptA.ReferSpec, call.ReferSpec);
                });

                // 未显式传快照时仍兼容从 SetV5Prompt 状态创建
                encp.Calls.Clear();
                var fallbackSynth = engine.CreateV5Streaming(new long[] { 3, 4 }, options);
                fallbackSynth.Push(new long[] { 1, 2 }, finished: true);
                Assert.All(encp.Calls, call => Assert.Same(promptC.PromptSemantic, call.PromptSemantic));
            }
            finally
            {
                engine.Dispose();
            }
        }

        [Fact]
        public void V5PromptState_ExposesConstructorValues()
        {
            var semantic = new long[] { 1, 2, 3 };
            var phones = new long[] { 4, 5 };
            var spec = new float[] { 0.1f, 0.2f };
            var mel = new float[] { 0.3f, 0.4f };
            var state = new V5PromptState(semantic, phones, spec, 2, mel, 3);

            Assert.Same(semantic, state.PromptSemantic);
            Assert.Same(phones, state.PromptPhones);
            Assert.Same(spec, state.ReferSpec);
            Assert.Equal(2, state.ReferSpecLen);
            Assert.Same(mel, state.ReferMel);
            Assert.Equal(3, state.ReferMelFrames);
        }
    }
}

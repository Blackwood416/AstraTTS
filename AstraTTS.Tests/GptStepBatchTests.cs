using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// V5 quantized gpt_step batch parity tests (real weights; requires ASTRATTS_V5_MODELS or repo v5opt).
    /// </summary>
    [Collection("SyntheticSafetensors")]
    public class GptStepBatchTests
    {
        private static readonly string ProjectDir =
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        private static string? ResolveV5ModelsDir()
        {
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_V5_MODELS");
            if (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env)) return env;
            string fallback = Path.Combine(ProjectDir, "resources", "models_v2", "v5opt");
            return Directory.Exists(fallback) ? fallback : null;
        }

        private const int CacheLen = 24 * 1024 * 512;

        private static GptStepInput MakeInput(int index, int validLen)
        {
            var k = new float[CacheLen];
            var v = new float[CacheLen];
            for (int layer = 0; layer < 24; layer++)
            {
                long layerBase = (long)layer * 1024 * 512;
                for (int j = 0; j < validLen - 1; j++)
                {
                    int rowBase = (int)(layerBase + (long)j * 512);
                    for (int c = 0; c < 512; c++)
                    {
                        k[rowBase + c] = (((j * 31 + c * 17 + layer * 13 + index * 7) % 97) / 97f) - 0.5f;
                        v[rowBase + c] = (((j * 19 + c * 23 + layer * 11 + index * 5) % 89) / 89f) - 0.5f;
                    }
                }
            }
            return new GptStepInput(100 + index, k, v, 0, validLen - 1, 0);
        }

        [SkippableFact]
        public void StepBatch_MatchesSingleStep_Exactly_AndConcurrentStepBatches()
        {
            string? modelsDir = ResolveV5ModelsDir();
            string path = modelsDir == null ? "" : Path.Combine(modelsDir, "gpt_step.safetensors");
            Skip.If(modelsDir == null || !File.Exists(path), "gpt_step weights unavailable");

            using var single = SafetensorsGptStep.Load(path, 1);
            using var batched = SafetensorsGptStep.Load(path, 4);
            var inputs = new[]
            {
                MakeInput(0, 33),
                MakeInput(1, 129),
                MakeInput(2, 7),
                MakeInput(3, 64),
            };

            var baseline = new GptStepOutput[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
                baseline[i] = single.Step(inputs[i].Token, inputs[i].KCache, inputs[i].VCache, inputs[i].XLen, inputs[i].YLen, inputs[i].Idx);

            // Direct StepBatch
            var batch = batched.StepBatch(inputs);
            Assert.Equal(inputs.Length, batch.Length);
            for (int i = 0; i < inputs.Length; i++)
            {
                Assert.Equal(baseline[i].TopkIndices, batch[i].TopkIndices);
                Assert.Equal(baseline[i].TopkValues, batch[i].TopkValues);
                Assert.Equal(baseline[i].KNew, batch[i].KNew);
                Assert.Equal(baseline[i].VNew, batch[i].VNew);
                Assert.Equal(baseline[i].WriteIdx, batch[i].WriteIdx);
            }

            // Transparent concurrent Step calls on the shared batched backend.
            var concurrent = new GptStepOutput[inputs.Length];
            using var start = new ManualResetEventSlim(false);
            var threads = new Thread[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
            {
                int idx = i;
                threads[i] = new Thread(() =>
                {
                    start.Wait();
                    concurrent[idx] = batched.Step(inputs[idx].Token, inputs[idx].KCache,
                        inputs[idx].VCache, inputs[idx].XLen, inputs[idx].YLen, inputs[idx].Idx);
                });
                threads[i].Start();
            }
            start.Set();
            foreach (var t in threads) t.Join();

            for (int i = 0; i < inputs.Length; i++)
            {
                Assert.Equal(baseline[i].TopkIndices, concurrent[i].TopkIndices);
                Assert.Equal(baseline[i].KNew, concurrent[i].KNew);
                Assert.Equal(baseline[i].VNew, concurrent[i].VNew);
            }
        }

        private static Dictionary<string, SafeTensor> BuildSyntheticQuantizedTensors()
        {
            const int hidden = 512;
            const int ffn = 2048;
            const int layers = 24;
            const int vocab = 1025;
            const int maxPos = 4000;

            static float[] MakeF32(int len, int seed, float scale = 0.05f)
            {
                var arr = new float[len];
                for (int i = 0; i < len; i++)
                    arr[i] = (((i * 31 + seed * 17) % 101) / 101f - 0.5f) * scale;
                return arr;
            }

            static sbyte[] MakeI8(int len, int seed)
            {
                var arr = new sbyte[len];
                for (int i = 0; i < len; i++)
                    arr[i] = (sbyte)(((i * 13 + seed * 29) % 63) - 31);
                return arr;
            }

            var d = new Dictionary<string, SafeTensor>(389);
            void AddF32(string name, int[] shape, float[] data) => d[name] = new SafeTensor(name, shape, data);
            void AddQuant(string prefix, int outDim, int inDim, sbyte[] w, float[] s)
            {
                d[prefix + ".weight"] = new SafeTensor(prefix + ".weight", new[] { outDim, inDim }, Array.Empty<float>(), w);
                d[prefix + ".scale"] = new SafeTensor(prefix + ".scale", new[] { outDim }, s);
            }

            AddF32("position_table", new[] { maxPos, hidden }, MakeF32(maxPos * hidden, 1));
            AddF32("audio_alpha", new[] { 1 }, new[] { 0.75f });
            AddF32("audio_embedding", new[] { vocab, hidden }, MakeF32(vocab * hidden, 2));
            AddQuant("predict", vocab, hidden, MakeI8(vocab * hidden, 3), MakeF32(vocab, 4, 0.01f).Select(v => MathF.Abs(v) + 0.002f).ToArray());

            // Reuse deterministic layer weights across layers to keep test setup fast and memory-light.
            var inProjW = MakeI8(3 * hidden * hidden, 10);
            var inProjS = MakeF32(3 * hidden, 11, 0.01f).Select(v => MathF.Abs(v) + 0.002f).ToArray();
            var inProjB = MakeF32(3 * hidden, 12);
            var outProjW = MakeI8(hidden * hidden, 13);
            var outProjS = MakeF32(hidden, 14, 0.01f).Select(v => MathF.Abs(v) + 0.002f).ToArray();
            var outProjB = MakeF32(hidden, 15);
            var lin1W = MakeI8(ffn * hidden, 16);
            var lin1S = MakeF32(ffn, 17, 0.01f).Select(v => MathF.Abs(v) + 0.002f).ToArray();
            var lin1B = MakeF32(ffn, 18);
            var lin2W = MakeI8(hidden * ffn, 19);
            var lin2S = MakeF32(hidden, 20, 0.01f).Select(v => MathF.Abs(v) + 0.002f).ToArray();
            var lin2B = MakeF32(hidden, 21);
            var normW = Enumerable.Repeat(1f, hidden).ToArray();
            var normB = new float[hidden];

            for (int n = 0; n < layers; n++)
            {
                string p = $"layers.{n}.";
                AddQuant(p + "in_proj", 3 * hidden, hidden, inProjW, inProjS);
                AddF32(p + "in_proj.bias", new[] { 3 * hidden }, inProjB);
                AddQuant(p + "out_proj", hidden, hidden, outProjW, outProjS);
                AddF32(p + "out_proj.bias", new[] { hidden }, outProjB);
                AddQuant(p + "linear1", ffn, hidden, lin1W, lin1S);
                AddF32(p + "linear1.bias", new[] { ffn }, lin1B);
                AddQuant(p + "linear2", hidden, ffn, lin2W, lin2S);
                AddF32(p + "linear2.bias", new[] { hidden }, lin2B);
                AddF32(p + "norm1.weight", new[] { hidden }, normW);
                AddF32(p + "norm1.bias", new[] { hidden }, normB);
                AddF32(p + "norm2.weight", new[] { hidden }, normW);
                AddF32(p + "norm2.bias", new[] { hidden }, normB);
            }
            return d;
        }

        [Fact]
        public void Synthetic_StepBatch_MatchesSingleStep_Exactly_AndConcurrentStepBatches()
        {
            var tensors = BuildSyntheticQuantizedTensors();
            using var single = new SafetensorsGptStep(tensors, 1);
            using var batched = new SafetensorsGptStep(tensors, 4);

            // Covers validLen < 64, == 64, > 64, and non-multiples of 8 for AVX2 Exp256Neg softmax tail.
            var inputs = new[]
            {
                MakeInput(0, 7),
                MakeInput(1, 33),
                MakeInput(2, 64),
                MakeInput(3, 135),
            };

            var baseline = new GptStepOutput[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
                baseline[i] = single.Step(inputs[i].Token, inputs[i].KCache, inputs[i].VCache, inputs[i].XLen, inputs[i].YLen, inputs[i].Idx);

            // Direct StepBatch must be bit-exact with B=1 Step.
            var batch = batched.StepBatch(inputs);
            Assert.Equal(inputs.Length, batch.Length);
            for (int i = 0; i < inputs.Length; i++)
            {
                Assert.Equal(baseline[i].TopkIndices, batch[i].TopkIndices);
                Assert.Equal(baseline[i].TopkValues, batch[i].TopkValues);
                Assert.Equal(baseline[i].KNew, batch[i].KNew);
                Assert.Equal(baseline[i].VNew, batch[i].VNew);
                Assert.Equal(baseline[i].WriteIdx, batch[i].WriteIdx);
            }

            // Direct concurrent Step calls with zero registered sessions must still batch and stay bit-exact.
            Assert.Equal(0, batched.ActiveSessions);
            var concurrent = new GptStepOutput[inputs.Length];
            using var start = new ManualResetEventSlim(false);
            var threads = new Thread[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
            {
                int idx = i;
                threads[i] = new Thread(() =>
                {
                    start.Wait();
                    concurrent[idx] = batched.Step(inputs[idx].Token, inputs[idx].KCache,
                        inputs[idx].VCache, inputs[idx].XLen, inputs[idx].YLen, inputs[idx].Idx);
                });
                threads[i].Start();
            }
            start.Set();
            foreach (var t in threads) t.Join();

            for (int i = 0; i < inputs.Length; i++)
            {
                Assert.Equal(baseline[i].TopkIndices, concurrent[i].TopkIndices);
                Assert.Equal(baseline[i].TopkValues, concurrent[i].TopkValues);
                Assert.Equal(baseline[i].KNew, concurrent[i].KNew);
                Assert.Equal(baseline[i].VNew, concurrent[i].VNew);
            }
        }

        [Fact]
        public void Synthetic_SoloTail_DoesNotSpin_AfterPeerSessionEnds()
        {
            var tensors = BuildSyntheticQuantizedTensors();
            using var batched = new SafetensorsGptStep(tensors, 4);
            batched.BatchWaitMs = 20.0;

            var inputA = MakeInput(0, 17);
            var inputB = MakeInput(1, 25);

            // Two active sessions run concurrently (previously set recentlyMulti for 20 ms).
            batched.BeginDecodeSession();
            batched.BeginDecodeSession();
            Assert.Equal(2, batched.ActiveSessions);

            using (var start = new ManualResetEventSlim(false))
            {
                var t1 = new Thread(() => { start.Wait(); batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx); });
                var t2 = new Thread(() => { start.Wait(); batched.Step(inputB.Token, inputB.KCache, inputB.VCache, inputB.XLen, inputB.YLen, inputB.Idx); });
                t1.Start();
                t2.Start();
                start.Set();
                t1.Join();
                t2.Join();
            }

            // Peer session disposes; only one active session remains.
            batched.EndDecodeSession();
            Assert.Equal(1, batched.ActiveSessions);

            long spinsBefore = batched.BatchWaitSpins;
            batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx);
            long spinsAfter = batched.BatchWaitSpins;

            Assert.Equal(1, batched.LastLeaderTarget);
            Assert.Equal(spinsBefore, spinsAfter);

            // Ending final session and extra unbalanced EndDecodeSession must clamp at 0.
            batched.EndDecodeSession();
            batched.EndDecodeSession();
            Assert.Equal(0, batched.ActiveSessions);
        }

        [Fact]
        public void Synthetic_QueuedCancellation_RemovesBeforeRun_AndCompletesPeersNormally()
        {
            var tensors = BuildSyntheticQuantizedTensors();
            using var batched = new SafetensorsGptStep(tensors, 4);
            batched.BatchWaitMs = 0.0;

            var executedTokens = new ConcurrentQueue<long>();
            using var firstEntered = new ManualResetEventSlim(false);
            using var releaseFirst = new ManualResetEventSlim(false);
            int callIdx = 0;

            batched.OnBatchExecutingForTest = inputs =>
            {
                foreach (var inp in inputs) executedTokens.Enqueue(inp.Token);
                if (Interlocked.Increment(ref callIdx) == 1)
                {
                    firstEntered.Set();
                    releaseFirst.Wait(5000);
                }
            };

            var blocker = MakeInput(0, 17);   // token 100
            var cancelled = MakeInput(1, 17); // token 101
            var peer = MakeInput(2, 17);      // token 102

            var tBlocker = new Thread(() =>
                batched.Step(blocker.Token, blocker.KCache, blocker.VCache, blocker.XLen, blocker.YLen, blocker.Idx));
            tBlocker.Start();
            Assert.True(firstEntered.Wait(5000));

            using var cts = new CancellationTokenSource();
            Exception? cancelEx = null;
            GptStepOutput? peerOut = null;

            var tCancel = new Thread(() =>
            {
                try
                {
                    batched.Step(cancelled.Token, cancelled.KCache, cancelled.VCache,
                        cancelled.XLen, cancelled.YLen, cancelled.Idx, cts.Token, BatchPriority.Normal);
                }
                catch (Exception ex) { cancelEx = ex; }
            });
            var tPeer = new Thread(() =>
                peerOut = batched.Step(peer.Token, peer.KCache, peer.VCache,
                    peer.XLen, peer.YLen, peer.Idx, default, BatchPriority.Normal));

            tCancel.Start();
            tPeer.Start();
            Assert.True(SpinWait.SpinUntil(() => batched.QueuedCount >= 2, 5000));

            cts.Cancel();
            Assert.True(tCancel.Join(5000));
            Assert.IsAssignableFrom<OperationCanceledException>(cancelEx);
            Assert.Equal(1L, batched.CancelledBeforeRun);
            Assert.Equal(1, batched.QueuedCount);

            releaseFirst.Set();
            tBlocker.Join();
            tPeer.Join();

            Assert.NotNull(peerOut);
            Assert.DoesNotContain(cancelled.Token, executedTokens);
            Assert.Contains(peer.Token, executedTokens);
        }

        [Fact]
        public void Synthetic_HighPriorityDequeuesAheadOfNormal_AndAntiStarvationRunsNormalAfterCap()
        {
            var tensors = BuildSyntheticQuantizedTensors();
            using var batched = new SafetensorsGptStep(tensors, 2);
            batched.BatchWaitMs = 0.0;
            batched.MaxConsecutiveHighBatches = 2;

            var batchTokens = new ConcurrentQueue<long[]>();
            using var firstEntered = new ManualResetEventSlim(false);
            using var releaseFirst = new ManualResetEventSlim(false);
            int callIdx = 0;

            batched.OnBatchExecutingForTest = inputs =>
            {
                batchTokens.Enqueue(inputs.Select(x => x.Token).ToArray());
                if (Interlocked.Increment(ref callIdx) == 1)
                {
                    firstEntered.Set();
                    releaseFirst.Wait(5000);
                }
            };

            var blocker = MakeInput(0, 17); // 100
            var tBlocker = new Thread(() =>
                batched.Step(blocker.Token, blocker.KCache, blocker.VCache, blocker.XLen, blocker.YLen, blocker.Idx));
            tBlocker.Start();
            Assert.True(firstEntered.Wait(5000));

            // Queue 2 Normal (110, 111) then 6 High (120..125) with batchSize=2, MaxConsecutiveHighBatches=2.
            var normals = new[] { MakeInput(10, 17), MakeInput(11, 17) };
            var highs = Enumerable.Range(20, 6).Select(i => MakeInput(i, 17)).ToArray();

            var threads = new List<Thread>();
            int queued = 0;
            foreach (var n in normals)
            {
                var inp = n;
                var t = new Thread(() => batched.Step(inp.Token, inp.KCache, inp.VCache, inp.XLen, inp.YLen, inp.Idx, default, BatchPriority.Normal));
                t.Start();
                threads.Add(t);
                queued++;
                Assert.True(SpinWait.SpinUntil(() => batched.QueuedCount >= queued, 5000));
            }
            foreach (var h in highs)
            {
                var inp = h;
                var t = new Thread(() => batched.Step(inp.Token, inp.KCache, inp.VCache, inp.XLen, inp.YLen, inp.Idx, default, BatchPriority.High));
                t.Start();
                threads.Add(t);
                queued++;
                Assert.True(SpinWait.SpinUntil(() => batched.QueuedCount >= queued, 5000));
            }

            releaseFirst.Set();
            tBlocker.Join();
            foreach (var t in threads) t.Join();

            // Batches after blocker: [120,121] (High #1), [122,123] (High #2), [110,111] (Normal after cap), [124,125] (High).
            var batches = batchTokens.ToArray();
            Assert.Equal(5, batches.Length);
            Assert.Equal(new[] { 100L }, batches[0]);
            Assert.Equal(new[] { 120L, 121L }, batches[1]);
            Assert.Equal(new[] { 122L, 123L }, batches[2]);
            Assert.Equal(new[] { 110L, 111L }, batches[3]);
            Assert.Equal(new[] { 124L, 125L }, batches[4]);
        }

        [Fact]
        public void Synthetic_PauseDecodeSession_WakesWaitingLeaderImmediately_AndResumeRestoresBatching()
        {
            var tensors = BuildSyntheticQuantizedTensors();
            using var batched = new SafetensorsGptStep(tensors, 4);
            batched.BatchWaitMs = 5000.0;

            var inputA = MakeInput(0, 17);
            var inputB = MakeInput(1, 25);

            // Register two active sessions so a lone caller waits for its peer.
            batched.BeginDecodeSession();
            batched.BeginDecodeSession();
            Assert.Equal(2, batched.ActiveSessions);

            // Start one caller; it becomes leader and waits because ActiveSessions == 2.
            Exception? t1Error = null;
            var t1 = new Thread(() =>
            {
                try
                {
                    batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx);
                }
                catch (Exception ex)
                {
                    t1Error = ex;
                }
            });
            t1.Start();

            // Wait until caller 1 is queued as leader, then pause peer session to wake it immediately.
            Assert.True(SpinWait.SpinUntil(() => batched.QueuedCount == 1, 30000), $"t1Error={t1Error}");
            batched.PauseDecodeSession();
            Assert.True(t1.Join(30000), "t1 did not finish");
            Assert.Null(t1Error);

            Assert.Equal(1, batched.ActiveSessions);
            Assert.Equal(1, batched.LastLeaderTarget);

            // While peer remains paused, subsequent solo steps run with zero Monitor.Wait stalls.
            batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx);
            Assert.Equal(1, batched.LastLeaderTarget);
            Assert.Equal(0, batched.LastLeaderWaitCount);

            // Resuming restores multi-session batching so two callers coalesce into a batch of 2.
            batched.ResumeDecodeSession();
            Assert.Equal(2, batched.ActiveSessions);

            var batchSizes = new ConcurrentQueue<int>();
            batched.OnBatchExecutingForTest = inputs => batchSizes.Enqueue(inputs.Count);

            using var secondReady = new ManualResetEventSlim(false);
            using var releaseSecond = new ManualResetEventSlim(false);
            var tSecond = new Thread(() =>
            {
                secondReady.Set();
                releaseSecond.Wait();
                batched.Step(inputB.Token, inputB.KCache, inputB.VCache, inputB.XLen, inputB.YLen, inputB.Idx);
            });
            tSecond.Start();
            Assert.True(secondReady.Wait(30000), "tSecond did not become ready");

            var tFirst = new Thread(() =>
                batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx));
            tFirst.Start();
            Assert.True(SpinWait.SpinUntil(() => batched.QueuedCount == 1, 30000));

            releaseSecond.Set();

            Assert.True(tFirst.Join(30000), "tFirst did not finish");
            Assert.True(tSecond.Join(30000), "tSecond did not finish");

            Assert.Equal(2, batched.LastLeaderTarget);
            Assert.Contains(2, batchSizes);

            // Pausing when ActiveSessions is already zero must clamp safely at 0.
            batched.EndDecodeSession();
            batched.EndDecodeSession();
            Assert.Equal(0, batched.ActiveSessions);
            batched.PauseDecodeSession();
            Assert.Equal(0, batched.ActiveSessions);
        }

        [Fact]
        public void Synthetic_GptStepCache_PauseSession_HandlesDisposeWhilePaused_Eos_Exceptions_AndPostDispose()
        {
            var tensors = BuildSyntheticQuantizedTensors();
            using var batched = new SafetensorsGptStep(tensors, 4);

            var shape = new[] { 2, 1, 8, 4 };
            int bufLen = 2 * 1 * 8 * 4;
            using var engine = new InferenceEngineV2();
            typeof(InferenceEngineV2)
                .GetField("_kvCacheShape", BindingFlags.Instance | BindingFlags.NonPublic)!
                .SetValue(engine, shape);

            // Keep a peer session registered throughout so any double-decrement is detectable.
            batched.BeginDecodeSession();
            Assert.Equal(1, batched.ActiveSessions);

            // 1. Normal pause/resume and exception unwind keep ActiveSessions balanced.
            using (var cache = new InferenceEngineV2.GPT_KV_NativeSlotCache(engine, batched, new float[bufLen], new float[bufLen]))
            {
                Assert.Equal(2, batched.ActiveSessions);
                using (cache.PauseSession())
                {
                    Assert.Equal(1, batched.ActiveSessions);
                    // Nested pause while already paused is a safe no-op.
                    using (cache.PauseSession())
                    {
                        Assert.Equal(1, batched.ActiveSessions);
                    }
                    Assert.Equal(1, batched.ActiveSessions);
                }
                Assert.Equal(2, batched.ActiveSessions);

                Assert.Throws<OperationCanceledException>((Action)(() =>
                {
                    using (cache.PauseSession())
                    {
                        Assert.Equal(1, batched.ActiveSessions);
                        throw new OperationCanceledException();
                    }
                }));
                Assert.Equal(2, batched.ActiveSessions);
            }
            Assert.Equal(1, batched.ActiveSessions);

            // 2. EOS pause (resumeOnDispose: false) does not re-increment before Dispose, and Dispose skips EndDecodeSession.
            using (var eosCache = new InferenceEngineV2.GPT_KV_NativeSlotCache(engine, batched, new float[bufLen], new float[bufLen]))
            {
                Assert.Equal(2, batched.ActiveSessions);
                using (eosCache.PauseSession(resumeOnDispose: false))
                {
                    Assert.Equal(1, batched.ActiveSessions);
                }
                Assert.Equal(1, batched.ActiveSessions);
            }
            Assert.Equal(1, batched.ActiveSessions);

            // 3. Disposing while paused skips EndDecodeSession, and subsequent scope exit skips ResumeDecodeSession.
            var pausedCache = new InferenceEngineV2.GPT_KV_NativeSlotCache(engine, batched, new float[bufLen], new float[bufLen]);
            Assert.Equal(2, batched.ActiveSessions);
            var scope = pausedCache.PauseSession();
            Assert.Equal(1, batched.ActiveSessions);
            pausedCache.Dispose();
            Assert.Equal(1, batched.ActiveSessions);
            scope.Dispose();
            Assert.Equal(1, batched.ActiveSessions);

            // 4. Calling PauseSession after Dispose is a safe no-op.
            using (pausedCache.PauseSession())
            {
                Assert.Equal(1, batched.ActiveSessions);
            }
            Assert.Equal(1, batched.ActiveSessions);

            batched.EndDecodeSession();
            Assert.Equal(0, batched.ActiveSessions);
        }

        [Fact]
        public void Synthetic_StepBatch_UnderDynamicLeaseCap_UsesBatchWeightedThreads_AndRespectsFixedCap()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;

            var tensors = BuildSyntheticQuantizedTensors();
            using var batched = new SafetensorsGptStep(tensors, 4);

            var inputs = new[]
            {
                MakeInput(0, 16),
                MakeInput(1, 20),
                MakeInput(2, 12),
                MakeInput(3, 24),
            };

            const int divisor = 4;
            var budgetCell = new NativeBlas.ThreadBudgetCell { Divisor = divisor };
            using (NativeBlas.BeginDynamicThreadCap(budgetCell))
            {
                for (int b = 1; b <= 4; b++)
                {
                    batched.StepBatch(inputs.Take(b).ToArray());
                    int expected = Math.Clamp(Math.Clamp(configured * b / divisor, 1, configured), 1, batched.WorkerThreads);
                    Assert.Equal(expected, batched.LastStepThreads);
                }

                // Explicit fixed BeginThreadCap remains authoritative even for B = 4.
                using (NativeBlas.BeginThreadCap(1))
                {
                    batched.StepBatch(inputs);
                    Assert.Equal(1, batched.LastStepThreads);
                }
            }

            // Concurrent coalesced Step callers under the same dynamic budget cell recover batch-weighted threads.
            var observedBatchSizes = new ConcurrentQueue<int>();
            batched.OnBatchExecutingForTest = batch => observedBatchSizes.Enqueue(batch.Count);

            for (int i = 0; i < 4; i++) batched.BeginDecodeSession();
            try
            {
                using var barrier = new Barrier(4);
                var workers = new Thread[4];
                for (int i = 0; i < 4; i++)
                {
                    int idx = i;
                    workers[i] = new Thread(() =>
                    {
                        using var cap = NativeBlas.BeginDynamicThreadCap(budgetCell);
                        barrier.SignalAndWait(TimeSpan.FromSeconds(15));
                        batched.Step(inputs[idx].Token, inputs[idx].KCache, inputs[idx].VCache,
                            inputs[idx].XLen, inputs[idx].YLen, inputs[idx].Idx);
                    });
                    workers[i].Start();
                }
                foreach (var w in workers) Assert.True(w.Join(30000));
            }
            finally
            {
                for (int i = 0; i < 4; i++) batched.EndDecodeSession();
            }

            Assert.True(observedBatchSizes.TryDequeue(out int coalescedB));
            Assert.True(coalescedB >= 2, $"Expected coalesced batch >= 2, got {coalescedB}");
            int expectedCoalesced = Math.Clamp(Math.Clamp(configured * coalescedB / divisor, 1, configured), 1, batched.WorkerThreads);
            if (observedBatchSizes.IsEmpty)
                Assert.Equal(expectedCoalesced, batched.LastStepThreads);
        }

        [Fact]
        public void Synthetic_ComputeTopKFalse_ReturnsEmptyTopK_WithIdenticalLogits_SingleAndBatch()
        {
            var tensors = BuildSyntheticQuantizedTensors();
            using var single = new SafetensorsGptStep(tensors, 1);
            using var batched = new SafetensorsGptStep(tensors, 4);

            var inputs = new[]
            {
                MakeInput(0, 7),
                MakeInput(1, 33),
                MakeInput(2, 64),
                MakeInput(3, 135),
            };

            var baseline = new GptStepOutput[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
            {
                baseline[i] = single.Step(inputs[i].Token, inputs[i].KCache, inputs[i].VCache,
                    inputs[i].XLen, inputs[i].YLen, inputs[i].Idx);
                Assert.Equal(50, baseline[i].TopkValues.Length);
                Assert.Equal(50, baseline[i].TopkIndices.Length);
                Assert.NotNull(baseline[i].Logits);
            }

            // Single-step computeTopK: false
            var singleNoTopK = single.Step(inputs[0].Token, inputs[0].KCache, inputs[0].VCache,
                inputs[0].XLen, inputs[0].YLen, inputs[0].Idx,
                kNewDest: null, vNewDest: null, logitsDest: null, computeTopK: false);
            Assert.Empty(singleNoTopK.TopkValues);
            Assert.Empty(singleNoTopK.TopkIndices);
            Assert.Equal(baseline[0].Logits, singleNoTopK.Logits);
            Assert.Equal(baseline[0].KNew, singleNoTopK.KNew);
            Assert.Equal(baseline[0].VNew, singleNoTopK.VNew);
            Assert.Equal(baseline[0].WriteIdx, singleNoTopK.WriteIdx);

            // StepBatch with B=1 and ComputeTopK=false
            var batch1 = batched.StepBatch(new[] { inputs[0] with { ComputeTopK = false } });
            Assert.Single(batch1);
            Assert.Empty(batch1[0].TopkValues);
            Assert.Empty(batch1[0].TopkIndices);
            Assert.Equal(baseline[0].Logits, batch1[0].Logits);

            // StepBatch with mixed ComputeTopK slots (false, true, false, true)
            var mixedInputs = new[]
            {
                inputs[0] with { ComputeTopK = false },
                inputs[1] with { ComputeTopK = true },
                inputs[2] with { ComputeTopK = false },
                inputs[3] with { ComputeTopK = true },
            };
            var mixedOut = batched.StepBatch(mixedInputs);
            Assert.Equal(4, mixedOut.Length);
            for (int i = 0; i < 4; i++)
            {
                if (mixedInputs[i].ComputeTopK)
                {
                    Assert.Equal(baseline[i].TopkValues, mixedOut[i].TopkValues);
                    Assert.Equal(baseline[i].TopkIndices, mixedOut[i].TopkIndices);
                }
                else
                {
                    Assert.Empty(mixedOut[i].TopkValues);
                    Assert.Empty(mixedOut[i].TopkIndices);
                }
                Assert.Equal(baseline[i].Logits, mixedOut[i].Logits);
                Assert.Equal(baseline[i].KNew, mixedOut[i].KNew);
                Assert.Equal(baseline[i].VNew, mixedOut[i].VNew);
                Assert.Equal(baseline[i].WriteIdx, mixedOut[i].WriteIdx);
            }
        }
    }
}

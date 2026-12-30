using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// v2ProPlus dense F32 gpt_step batch parity tests (real weights; requires ASTRATTS_V2_MODELS or repo default model).
    /// </summary>
    [Collection("SyntheticSafetensors")]
    public class F32GptStepBatchTests
    {
        private static readonly string ProjectDir =
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        private static string? ResolveV2ModelsDir()
        {
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_V2_MODELS");
            if (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env)) return env;
            string fallback = Path.Combine(ProjectDir, "resources", "models_v2", "default");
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
            string? modelsDir = ResolveV2ModelsDir();
            string path = modelsDir == null ? "" : Path.Combine(modelsDir, "gpt_step.safetensors");
            Skip.If(modelsDir == null || !File.Exists(path), "v2ProPlus gpt_step weights unavailable");

            using var single = SafetensorsGptStepF32.Load(path, 1);
            using var batched = SafetensorsGptStepF32.Load(path, 4);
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

            // Direct B=4 batch (two pairs).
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

            // Direct B=3 batch (pair + single fallback).
            var batch3 = batched.StepBatch(inputs.Take(3).ToArray());
            Assert.Equal(3, batch3.Length);
            for (int i = 0; i < 3; i++)
            {
                Assert.Equal(baseline[i].TopkIndices, batch3[i].TopkIndices);
                Assert.Equal(baseline[i].TopkValues, batch3[i].TopkValues);
                Assert.Equal(baseline[i].KNew, batch3[i].KNew);
                Assert.Equal(baseline[i].VNew, batch3[i].VNew);
            }

            // Direct B=2 batch.
            var batch2 = batched.StepBatch(inputs.Take(2).ToArray());
            Assert.Equal(2, batch2.Length);
            for (int i = 0; i < 2; i++)
            {
                Assert.Equal(baseline[i].TopkIndices, batch2[i].TopkIndices);
                Assert.Equal(baseline[i].TopkValues, batch2[i].TopkValues);
                Assert.Equal(baseline[i].KNew, batch2[i].KNew);
                Assert.Equal(baseline[i].VNew, batch2[i].VNew);
                Assert.Equal(baseline[i].WriteIdx, batch2[i].WriteIdx);
            }

            // Segment boundary coverage: writePos == 63 (validLen == 64) vs writePos == 64 (validLen == 65)
            // mixed in the same batch.
            var boundaryInputs = new[]
            {
                MakeInput(4, 64), // writePos = 63 (< 64)
                MakeInput(5, 65), // writePos = 64 (>= 64 segment boundary)
            };
            var boundaryBaseline = new GptStepOutput[boundaryInputs.Length];
            for (int i = 0; i < boundaryInputs.Length; i++)
                boundaryBaseline[i] = single.Step(boundaryInputs[i].Token, boundaryInputs[i].KCache,
                    boundaryInputs[i].VCache, boundaryInputs[i].XLen, boundaryInputs[i].YLen, boundaryInputs[i].Idx);

            var boundaryBatch = batched.StepBatch(boundaryInputs);
            Assert.Equal(boundaryInputs.Length, boundaryBatch.Length);
            for (int i = 0; i < boundaryInputs.Length; i++)
            {
                Assert.Equal(boundaryBaseline[i].TopkIndices, boundaryBatch[i].TopkIndices);
                Assert.Equal(boundaryBaseline[i].TopkValues, boundaryBatch[i].TopkValues);
                Assert.Equal(boundaryBaseline[i].KNew, boundaryBatch[i].KNew);
                Assert.Equal(boundaryBaseline[i].VNew, boundaryBatch[i].VNew);
                Assert.Equal(boundaryBaseline[i].WriteIdx, boundaryBatch[i].WriteIdx);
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

        private static Dictionary<string, SafeTensor> BuildSyntheticF32Tensors()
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

            var d = new Dictionary<string, SafeTensor>(292);
            void Add(string name, int[] shape, float[] data) => d[name] = new SafeTensor(name, shape, data);

            Add("position_table", new[] { maxPos, hidden }, MakeF32(maxPos * hidden, 1));
            Add("audio_alpha", new[] { 1 }, new[] { 0.75f });
            Add("audio_embedding", new[] { vocab, hidden }, MakeF32(vocab * hidden, 2));
            Add("predict.weight", new[] { vocab, hidden }, MakeF32(vocab * hidden, 3, 0.02f));

            var inProjW = MakeF32(3 * hidden * hidden, 10, 0.02f);
            var inProjB = MakeF32(3 * hidden, 11);
            var outProjW = MakeF32(hidden * hidden, 12, 0.02f);
            var outProjB = MakeF32(hidden, 13);
            var lin1W = MakeF32(ffn * hidden, 14, 0.02f);
            var lin1B = MakeF32(ffn, 15);
            var lin2W = MakeF32(hidden * ffn, 16, 0.02f);
            var lin2B = MakeF32(hidden, 17);
            var normW = Enumerable.Repeat(1f, hidden).ToArray();
            var normB = new float[hidden];

            for (int n = 0; n < layers; n++)
            {
                string p = $"layers.{n}.";
                Add(p + "in_proj.weight", new[] { 3 * hidden, hidden }, inProjW);
                Add(p + "in_proj.bias", new[] { 3 * hidden }, inProjB);
                Add(p + "out_proj.weight", new[] { hidden, hidden }, outProjW);
                Add(p + "out_proj.bias", new[] { hidden }, outProjB);
                Add(p + "linear1.weight", new[] { ffn, hidden }, lin1W);
                Add(p + "linear1.bias", new[] { ffn }, lin1B);
                Add(p + "linear2.weight", new[] { hidden, ffn }, lin2W);
                Add(p + "linear2.bias", new[] { hidden }, lin2B);
                Add(p + "norm1.weight", new[] { hidden }, normW);
                Add(p + "norm1.bias", new[] { hidden }, normB);
                Add(p + "norm2.weight", new[] { hidden }, normW);
                Add(p + "norm2.bias", new[] { hidden }, normB);
            }
            return d;
        }

        [Fact]
        public void Synthetic_StepBatch_MatchesSingleStep_Exactly_AndConcurrentStepBatches()
        {
            var tensors = BuildSyntheticF32Tensors();
            using var single = new SafetensorsGptStepF32(tensors, 1);
            using var batched = new SafetensorsGptStepF32(tensors, 4);

            var inputs = new[]
            {
                MakeInput(0, 7),
                MakeInput(1, 33),
                MakeInput(2, 64),
                MakeInput(3, 129),
            };

            var baseline = new GptStepOutput[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
                baseline[i] = single.Step(inputs[i].Token, inputs[i].KCache, inputs[i].VCache, inputs[i].XLen, inputs[i].YLen, inputs[i].Idx);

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

            // Concurrent direct Step calls without registered sessions still batch and stay bit-exact.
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
            var tensors = BuildSyntheticF32Tensors();
            using var batched = new SafetensorsGptStepF32(tensors, 4);
            batched.BatchWaitMs = 20.0;

            var inputA = MakeInput(0, 17);
            var inputB = MakeInput(1, 25);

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

            batched.EndDecodeSession();
            Assert.Equal(1, batched.ActiveSessions);

            long spinsBefore = batched.BatchWaitSpins;
            batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx);
            long spinsAfter = batched.BatchWaitSpins;

            Assert.Equal(1, batched.LastLeaderTarget);
            Assert.Equal(spinsBefore, spinsAfter);

            batched.EndDecodeSession();
            batched.EndDecodeSession();
            Assert.Equal(0, batched.ActiveSessions);
        }

        [Fact]
        public void Synthetic_QueuedCancellation_RemovesBeforeRun_AndCompletesPeersNormally()
        {
            var tensors = BuildSyntheticF32Tensors();
            using var batched = new SafetensorsGptStepF32(tensors, 4);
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
            var tensors = BuildSyntheticF32Tensors();
            using var batched = new SafetensorsGptStepF32(tensors, 2);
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
            var tensors = BuildSyntheticF32Tensors();
            using var batched = new SafetensorsGptStepF32(tensors, 4);
            batched.BatchWaitMs = 5000.0;

            var inputA = MakeInput(0, 17);
            var inputB = MakeInput(1, 25);

            batched.BeginDecodeSession();
            batched.BeginDecodeSession();
            Assert.Equal(2, batched.ActiveSessions);

            var t1 = new Thread(() =>
                batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx));
            t1.Start();

            Assert.True(SpinWait.SpinUntil(() => batched.QueuedCount == 1, 30000));
            batched.PauseDecodeSession();
            Assert.True(t1.Join(30000));

            Assert.Equal(1, batched.ActiveSessions);
            Assert.Equal(1, batched.LastLeaderTarget);

            batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx);
            Assert.Equal(1, batched.LastLeaderTarget);
            Assert.Equal(0, batched.LastLeaderWaitCount);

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
            Assert.True(secondReady.Wait(30000));

            var tFirst = new Thread(() =>
                batched.Step(inputA.Token, inputA.KCache, inputA.VCache, inputA.XLen, inputA.YLen, inputA.Idx));
            tFirst.Start();
            Assert.True(SpinWait.SpinUntil(() => batched.QueuedCount == 1, 30000));

            releaseSecond.Set();

            Assert.True(tFirst.Join(30000));
            Assert.True(tSecond.Join(30000));

            Assert.Equal(2, batched.LastLeaderTarget);
            Assert.Contains(2, batchSizes);

            batched.EndDecodeSession();
            batched.EndDecodeSession();
            Assert.Equal(0, batched.ActiveSessions);
            batched.PauseDecodeSession();
            Assert.Equal(0, batched.ActiveSessions);
        }

        [Fact]
        public void Synthetic_GptStepCache_PauseSession_HandlesDisposeWhilePaused_Eos_Exceptions_AndPostDispose()
        {
            var tensors = BuildSyntheticF32Tensors();
            using var batched = new SafetensorsGptStepF32(tensors, 4);

            var shape = new[] { 2, 1, 8, 4 };
            int bufLen = 2 * 1 * 8 * 4;
            using var engine = new InferenceEngineV2();
            typeof(InferenceEngineV2)
                .GetField("_kvCacheShape", BindingFlags.Instance | BindingFlags.NonPublic)!
                .SetValue(engine, shape);

            batched.BeginDecodeSession();
            Assert.Equal(1, batched.ActiveSessions);

            using (var cache = new InferenceEngineV2.GPT_KV_NativeSlotCache(engine, batched, new float[bufLen], new float[bufLen]))
            {
                Assert.Equal(2, batched.ActiveSessions);
                using (cache.PauseSession())
                {
                    Assert.Equal(1, batched.ActiveSessions);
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

            var pausedCache = new InferenceEngineV2.GPT_KV_NativeSlotCache(engine, batched, new float[bufLen], new float[bufLen]);
            Assert.Equal(2, batched.ActiveSessions);
            var scope = pausedCache.PauseSession();
            Assert.Equal(1, batched.ActiveSessions);
            pausedCache.Dispose();
            Assert.Equal(1, batched.ActiveSessions);
            scope.Dispose();
            Assert.Equal(1, batched.ActiveSessions);

            using (pausedCache.PauseSession())
            {
                Assert.Equal(1, batched.ActiveSessions);
            }
            Assert.Equal(1, batched.ActiveSessions);

            batched.EndDecodeSession();
            Assert.Equal(0, batched.ActiveSessions);
        }

        [Fact]
        public void Synthetic_F32StepBatch_UnderDynamicLeaseCap_UsesBatchWeightedThreads_AndRespectsFixedCap()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;

            var tensors = BuildSyntheticF32Tensors();
            using var batched = new SafetensorsGptStepF32(tensors, 4);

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
        public void Synthetic_F32GptStep_InferenceEngineActiveState_AndResolveBertMaxThreads()
        {
            var tensors = BuildSyntheticF32Tensors();
            using var f32 = new SafetensorsGptStepF32(tensors, 4);
            using var ttsEngine = new TtsEngineV2();
            var inferenceEngine = ttsEngine.InferenceEngine;

            typeof(InferenceEngineV2)
                .GetField("_gptStepBackend", BindingFlags.Instance | BindingFlags.NonPublic)!
                .SetValue(inferenceEngine, f32);
            typeof(InferenceEngineV2)
                .GetField("_isV5", BindingFlags.Instance | BindingFlags.NonPublic)!
                .SetValue(inferenceEngine, false);

            Assert.False(f32.IsActive);
            Assert.False(inferenceEngine.IsGptStepActive);
            Assert.Equal(f32.WorkerThreads, inferenceEngine.GptStepWorkerThreads);
            Assert.True(f32.WorkerThreads >= 1);
            Assert.Equal(0, ttsEngine.ResolveBertMaxThreads());

            bool observedActive = false;
            int observedWorkerThreads = 0;
            int observedBertMaxThreads = 0;

            using var enteredStep = new ManualResetEventSlim(false);
            using var allowFinish = new ManualResetEventSlim(false);

            f32.OnBatchExecutingForTest = _ =>
            {
                enteredStep.Set();
                allowFinish.Wait(TimeSpan.FromSeconds(15));
            };

            var input = MakeInput(0, 16);
            var stepThread = new Thread(() =>
                f32.Step(input.Token, input.KCache, input.VCache, input.XLen, input.YLen, input.Idx));
            stepThread.Start();

            try
            {
                Assert.True(enteredStep.Wait(TimeSpan.FromSeconds(15)), "F32 Step did not reach execution hook");
                observedActive = inferenceEngine.IsGptStepActive;
                observedWorkerThreads = inferenceEngine.GptStepWorkerThreads;
                observedBertMaxThreads = ttsEngine.ResolveBertMaxThreads();
            }
            finally
            {
                allowFinish.Set();
                Assert.True(stepThread.Join(30000), "F32 Step thread did not exit");
            }

            int procs = Math.Max(1, Environment.ProcessorCount);
            int remaining = procs - f32.WorkerThreads;
            int expectedBertCap = remaining >= 2 ? remaining : Math.Max(1, procs / 2);

            Assert.True(observedActive);
            Assert.Equal(f32.WorkerThreads, observedWorkerThreads);
            Assert.Equal(expectedBertCap, observedBertMaxThreads);
            Assert.False(inferenceEngine.IsGptStepActive);
            Assert.Equal(0, ttsEngine.ResolveBertMaxThreads());
        }

        [Fact]
        public void Synthetic_ComputeTopKFalse_ReturnsEmptyTopK_WithIdenticalLogits_SingleAndBatch()
        {
            var tensors = BuildSyntheticF32Tensors();
            using var single = new SafetensorsGptStepF32(tensors, 1);
            using var batched = new SafetensorsGptStepF32(tensors, 4);

            var inputs = new[]
            {
                MakeInput(0, 7),
                MakeInput(1, 33),
                MakeInput(2, 64),
                MakeInput(3, 129),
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

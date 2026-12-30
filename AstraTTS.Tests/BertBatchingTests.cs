using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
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
    /// Unit, concurrency, cancellation, and error-isolation tests for ragged BERT batching
    /// and leader-follower coalescing. Runs without external 1.2 GB model weights.
    /// </summary>
    [Trait("Category", "PortableCpu")]
    public class BertBatchingTests
    {
        private static readonly Lazy<SafetensorsBertEncoder> SyntheticEncoder =
            new(() => SafetensorsBertEncoder.CreateForTesting(layerCount: 2, seed: 42));

        private static Task<T> RunOnDedicatedThread<T>(Func<T> func)
        {
            return Task.Factory.StartNew(
                func,
                CancellationToken.None,
                TaskCreationOptions.LongRunning,
                TaskScheduler.Default);
        }

        private static async Task<bool> WaitUntilAsync(Func<bool> condition, TimeSpan timeout)
        {
            var sw = Stopwatch.StartNew();
            while (!condition())
            {
                if (sw.Elapsed >= timeout)
                    return false;
                await Task.Delay(5);
            }
            return true;
        }

        private static BertEncodeInput MakeEncodeInput(int len, int seed, bool withMask = false, bool withTokenTypes = false)
        {
            var rng = new Random(seed);
            var ids = new long[len];
            var mask = new long[len];
            var types = new long[len];
            for (int i = 0; i < len; i++)
            {
                ids[i] = i == 0 ? 101 : (i == len - 1 ? 102 : rng.Next(103, 5000));
                mask[i] = (withMask && i >= len - 2 && i > 0) ? 0L : 1L;
                types[i] = (withTokenTypes && i > len / 2) ? 1L : 0L;
            }
            return new BertEncodeInput(ids, mask, types);
        }

        private static BertPhoneFeaturesInput MakePhoneInput(int len, int seed, bool withMask = false)
        {
            var enc = MakeEncodeInput(len, seed, withMask: withMask);
            int contentLen = Math.Max(0, len - 2);
            var rng = new Random(seed + 1000);
            var repeats = new long[contentLen];
            for (int i = 0; i < contentLen; i++)
                repeats[i] = rng.Next(0, 4); // exercises 0 (subword), 1, 2, 3 repeats
            if (contentLen > 0 && repeats.All(r => r == 0))
                repeats[0] = 2;
            return new BertPhoneFeaturesInput(enc.InputIds, enc.AttentionMask, repeats);
        }

        private static float MaxAbsDiff(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            float max = 0f;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"non-finite value at {i}");
                float diff = MathF.Abs(expected[i] - actual[i]);
                if (diff > max) max = diff;
            }
            return max;
        }

        [Fact]
        public void EncodeBatch_IdenticalAndMixedLengths_MatchesSingleSequenceWithin1e5()
        {
            var encoder = SyntheticEncoder.Value;

            // Identical lengths
            var identical = new[]
            {
                MakeEncodeInput(12, 1),
                MakeEncodeInput(12, 2),
                MakeEncodeInput(12, 3),
                MakeEncodeInput(12, 4),
            };
            var identicalBatch = encoder.EncodeBatch(identical);
            Assert.Equal(identical.Length, identicalBatch.Length);
            for (int i = 0; i < identical.Length; i++)
            {
                var single = encoder.Encode(identical[i].InputIds, identical[i].AttentionMask, identical[i].TokenTypeIds);
                float maxDiff = MaxAbsDiff(single, identicalBatch[i]);
                Assert.True(maxDiff < 1e-5f, $"identical[{i}] maxDiff={maxDiff}");
            }

            // Mixed lengths (exercises <8 tail, ==8 full AVX2 block, >8 non-multiple, masked keys, token types, empty)
            var mixed = new[]
            {
                MakeEncodeInput(3, 11, withTokenTypes: true),
                MakeEncodeInput(8, 12, withMask: true),
                MakeEncodeInput(0, 13),
                MakeEncodeInput(17, 14, withMask: true, withTokenTypes: true),
                MakeEncodeInput(35, 15),
            };
            var mixedBatch = encoder.EncodeBatch(mixed);
            Assert.Equal(mixed.Length, mixedBatch.Length);
            for (int i = 0; i < mixed.Length; i++)
            {
                var single = encoder.Encode(mixed[i].InputIds, mixed[i].AttentionMask, mixed[i].TokenTypeIds);
                float maxDiff = MaxAbsDiff(single, mixedBatch[i]);
                Assert.True(maxDiff < 1e-5f, $"mixed[{i}] (len={mixed[i].InputIds.Length}) maxDiff={maxDiff}");
            }
        }

        [Fact]
        public void EncodePhoneFeaturesBatch_VariableLengthsAndRepeats_MatchesSingleSequenceWithin1e5()
        {
            var encoder = SyntheticEncoder.Value;
            var inputs = new[]
            {
                MakePhoneInput(2, 21),                // [CLS][SEP] only -> empty output
                MakePhoneInput(5, 22),                // short
                MakePhoneInput(8, 23, withMask: true),// exact AttnQueryBlock
                MakePhoneInput(19, 24),               // medium
                MakePhoneInput(33, 25, withMask: true)// longer
            };

            var batched = encoder.EncodePhoneFeaturesBatch(inputs);
            Assert.Equal(inputs.Length, batched.Length);
            for (int i = 0; i < inputs.Length; i++)
            {
                var single = encoder.EncodePhoneFeatures(inputs[i].InputIds, inputs[i].AttentionMask, inputs[i].Repeats);
                float maxDiff = MaxAbsDiff(single, batched[i]);
                Assert.True(maxDiff < 1e-5f, $"phone[{i}] (len={inputs[i].InputIds.Length}) maxDiff={maxDiff}");
            }
        }

        [Fact]
        public void EncodeBatch_NoCrossSampleAttentionLeakage()
        {
            var encoder = SyntheticEncoder.Value;
            var sampleA = MakeEncodeInput(11, 101);
            var sampleB1 = MakeEncodeInput(9, 202);
            var sampleB2 = MakeEncodeInput(27, 303, withMask: true);

            var out1 = encoder.EncodeBatch(new[] { sampleA, sampleB1 });
            var out2 = encoder.EncodeBatch(new[] { sampleA, sampleB2 });

            float maxDiff = MaxAbsDiff(out1[0], out2[0]);
            Assert.True(maxDiff < 1e-5f, $"Cross-sample leakage detected: maxDiff={maxDiff}");
        }

        [Fact]
        public void BertBatcher_FourConcurrentCallers_CoalesceAndMatchSerialBaseline()
        {
            var encoder = SyntheticEncoder.Value;
            var inputs = new[]
            {
                MakePhoneInput(10, 31),
                MakePhoneInput(16, 32),
                MakePhoneInput(7, 33),
                MakePhoneInput(21, 34),
            };
            var baseline = inputs.Select(x => encoder.EncodePhoneFeatures(x.InputIds, x.AttentionMask, x.Repeats)).ToArray();

            using var batcher = new BertBatcher(encoder, maxBatchSize: 4, batchWaitMs: 10.0, maxBatchTokens: 256);
            var results = new float[inputs.Length][];
            using var ready = new Barrier(inputs.Length);

            var threads = new Thread[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
            {
                int idx = i;
                threads[i] = new Thread(() =>
                {
                    batcher.EnterFrontendScope();
                    try
                    {
                        ready.SignalAndWait();
                        results[idx] = batcher.EncodePhoneFeatures(
                            inputs[idx].InputIds, inputs[idx].AttentionMask, inputs[idx].Repeats);
                    }
                    finally
                    {
                        batcher.ExitFrontendScope();
                    }
                });
                threads[i].Start();
            }
            foreach (var t in threads) t.Join();

            Assert.True(batcher.CoalescedBatches >= 1, $"Expected coalesced batch, got TotalBatches={batcher.TotalBatches}, CoalescedBatches={batcher.CoalescedBatches}");
            Assert.True(batcher.TotalBatches < inputs.Length, $"Expected fewer than {inputs.Length} passes, got {batcher.TotalBatches}");
            Assert.Equal(inputs.Length, batcher.TotalItems);

            for (int i = 0; i < inputs.Length; i++)
            {
                float maxDiff = MaxAbsDiff(baseline[i], results[i]);
                Assert.True(maxDiff < 1e-5f, $"concurrent[{i}] maxDiff={maxDiff}");
            }
        }

        private sealed class RecordingFakeBertEncoder : IBertEncoder
        {
            public readonly ConcurrentQueue<int> ObservedBatchSizes = new();
            public readonly ConcurrentQueue<int> ObservedBatchTokens = new();
            public ManualResetEventSlim? FirstCallEntered;
            public ManualResetEventSlim? ReleaseFirstCall;
            public TimeSpan ReleaseTimeout { get; set; } = TimeSpan.FromSeconds(30);
            private int _callCount;

            public string ComputeBackend => "fake-recording";

            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
            {
                OnEnter(1, inputIds.Length);
                var res = new float[inputIds.Length * 1024];
                if (inputIds.Length > 0) res[0] = inputIds[0];
                return res;
            }

            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
            {
                OnEnter(1, inputIds.Length);
                long total = repeats.Sum();
                var res = new float[total * 1024];
                if (res.Length > 0 && inputIds.Length > 1) res[0] = inputIds[1];
                return res;
            }

            public float[][] EncodeBatch(IReadOnlyList<BertEncodeInput> inputs)
            {
                OnEnter(inputs.Count, inputs.Sum(x => x.InputIds.Length));
                var results = new float[inputs.Count][];
                for (int i = 0; i < inputs.Count; i++)
                {
                    var res = new float[inputs[i].InputIds.Length * 1024];
                    if (inputs[i].InputIds.Length > 0) res[0] = inputs[i].InputIds[0];
                    results[i] = res;
                }
                return results;
            }

            public float[][] EncodePhoneFeaturesBatch(IReadOnlyList<BertPhoneFeaturesInput> inputs)
            {
                OnEnter(inputs.Count, inputs.Sum(x => x.InputIds.Length));
                var results = new float[inputs.Count][];
                for (int i = 0; i < inputs.Count; i++)
                {
                    long total = inputs[i].Repeats.Sum();
                    var res = new float[total * 1024];
                    if (res.Length > 0 && inputs[i].InputIds.Length > 1) res[0] = inputs[i].InputIds[1];
                    results[i] = res;
                }
                return results;
            }

            private void OnEnter(int batchSize, int totalTokens)
            {
                ObservedBatchSizes.Enqueue(batchSize);
                ObservedBatchTokens.Enqueue(totalTokens);
                if (Interlocked.Increment(ref _callCount) == 1 && FirstCallEntered != null)
                {
                    FirstCallEntered.Set();
                    ReleaseFirstCall?.Wait(ReleaseTimeout);
                }
            }
        }

        private static Task<T> StartDedicatedTask<T>(Func<T> func) =>
            Task.Factory.StartNew(func, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        [Fact]
        public void BertBatcher_IdleSingleCaller_DispatchesImmediatelyWithoutWait()
        {
            var fake = new RecordingFakeBertEncoder();
            using var batcher = new BertBatcher(fake, maxBatchSize: 4, batchWaitMs: 20.0, maxBatchTokens: 256);
            var inp = MakePhoneInput(8, 50);

            // Warm up JIT
            batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats);

            var sw = Stopwatch.StartNew();
            batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats);
            sw.Stop();

            Assert.True(sw.Elapsed.TotalMilliseconds < 10.0,
                $"Idle B=1 dispatch waited {sw.Elapsed.TotalMilliseconds:F2} ms (expected ~0 ms, batchWaitMs=20)");
        }

        [Fact]
        public async Task BertBatcher_MaxBatchTokensBudget_SplitsBatchesAndAllowsSingleOversizedInput()
        {
            var fake = new RecordingFakeBertEncoder
            {
                FirstCallEntered = new ManualResetEventSlim(false),
                ReleaseFirstCall = new ManualResetEventSlim(false),
            };
            using var batcher = new BertBatcher(fake, maxBatchSize: 4, batchWaitMs: 10.0, maxBatchTokens: 32);

            try
            {
                // Hold first call so the next 4 requests queue up together.
                var blockerInput = MakePhoneInput(8, 60);
                var blockerTask = RunOnDedicatedThread(() => batcher.EncodePhoneFeatures(blockerInput.InputIds, blockerInput.AttentionMask, blockerInput.Repeats));
                Assert.True(await WaitUntilAsync(() => fake.FirstCallEntered.IsSet, TimeSpan.FromSeconds(15)));

                var queuedInputs = Enumerable.Range(0, 4).Select(i => MakePhoneInput(16, 61 + i)).ToArray();
                var tasks = queuedInputs.Select(x => RunOnDedicatedThread(() =>
                    batcher.EncodePhoneFeatures(x.InputIds, x.AttentionMask, x.Repeats))).ToArray();

                // Wait deterministically for all 4 tasks to enqueue.
                Assert.True(await WaitUntilAsync(() => batcher.QueuedCount == 4, TimeSpan.FromSeconds(15)));
                fake.ReleaseFirstCall.Set();

                await Task.WhenAll(new[] { blockerTask }.Concat(tasks));
            }
            finally
            {
                fake.ReleaseFirstCall.Set();
            }

            // Every batch after the initial blocker must respect maxBatchTokens=32 (at most 2 x 16 = 32 tokens).
            foreach (int tokens in fake.ObservedBatchTokens)
                Assert.True(tokens <= 32, $"Batch exceeded maxBatchTokens=32: observed {tokens}");

            // A single oversized sequence (48 > 32) must still succeed without deadlocking.
            var oversized = MakePhoneInput(48, 70);
            var outOver = batcher.EncodePhoneFeatures(oversized.InputIds, oversized.AttentionMask, oversized.Repeats);
            Assert.Equal(oversized.Repeats.Sum() * 1024, outOver.Length);
        }

        [Fact]
        public void BertBatcher_BatchSizeOneFallback_DisablesCoalescing()
        {
            var fake = new RecordingFakeBertEncoder();
            using var batcher = new BertBatcher(fake, maxBatchSize: 1, batchWaitMs: 10.0);
            Assert.False(batcher.BatchingEnabled);

            var inp = MakePhoneInput(8, 80);
            var res = batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats);
            Assert.Equal(inp.Repeats.Sum() * 1024, res.Length);
            Assert.Equal(0, batcher.CoalescedBatches);
            Assert.Equal(1, batcher.TotalBatches);

            using var cts = new CancellationTokenSource();
            cts.Cancel();
            Assert.Throws<OperationCanceledException>(() =>
                batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats, cancellationToken: cts.Token));
        }

        [Fact]
        public async Task BertBatcher_Cancellation_PreCancelledAndWaitingFollower_DoNotFailPeers()
        {
            var fake = new RecordingFakeBertEncoder
            {
                FirstCallEntered = new ManualResetEventSlim(false),
                ReleaseFirstCall = new ManualResetEventSlim(false),
            };
            using var batcher = new BertBatcher(fake, maxBatchSize: 4, batchWaitMs: 5.0, maxBatchTokens: 256);

            // 1. Pre-cancelled token exits immediately without calling encoder.
            var preInput = MakePhoneInput(8, 90);
            using (var preCts = new CancellationTokenSource())
            {
                preCts.Cancel();
                Assert.Throws<OperationCanceledException>(() =>
                    batcher.EncodePhoneFeatures(preInput.InputIds, preInput.AttentionMask, preInput.Repeats, cancellationToken: preCts.Token));
            }
            Assert.Empty(fake.ObservedBatchSizes);

            // 2. Start a blocking leader batch so subsequent callers wait in the queue.
            var leaderInput = MakePhoneInput(8, 91);
            var cancelledInput = MakePhoneInput(8, 92);
            var peer1Input = MakePhoneInput(9, 93);
            var peer2Input = MakePhoneInput(10, 94);

            float[] peer1Result;
            float[] peer2Result;
            try
            {
                var leaderTask = RunOnDedicatedThread(() => batcher.EncodePhoneFeatures(leaderInput.InputIds, leaderInput.AttentionMask, leaderInput.Repeats));
                Assert.True(await WaitUntilAsync(() => fake.FirstCallEntered.IsSet, TimeSpan.FromSeconds(15)));

                using var cancelCts = new CancellationTokenSource();
                var cancelledTask = RunOnDedicatedThread(() =>
                    batcher.EncodePhoneFeatures(cancelledInput.InputIds, cancelledInput.AttentionMask, cancelledInput.Repeats, cancellationToken: cancelCts.Token));
                var peer1Task = RunOnDedicatedThread(() =>
                    batcher.EncodePhoneFeatures(peer1Input.InputIds, peer1Input.AttentionMask, peer1Input.Repeats));
                var peer2Task = RunOnDedicatedThread(() =>
                    batcher.EncodePhoneFeatures(peer2Input.InputIds, peer2Input.AttentionMask, peer2Input.Repeats));

                // Wait deterministically for all 3 followers to enqueue behind the running leader.
                Assert.True(await WaitUntilAsync(() => batcher.QueuedCount == 3, TimeSpan.FromSeconds(15)));

                // Cancel the waiting follower before the leader finishes.
                cancelCts.Cancel();
                var cancelEx = await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelledTask);
                Assert.NotNull(cancelEx);
                Assert.True(batcher.CancelledBeforeRun >= 1, $"Expected CancelledBeforeRun >= 1, got {batcher.CancelledBeforeRun}");

                // Release the leader; the two remaining peers must succeed cleanly.
                fake.ReleaseFirstCall.Set();
                await Task.WhenAll(leaderTask, peer1Task, peer2Task);

                peer1Result = await peer1Task;
                peer2Result = await peer2Task;
            }
            finally
            {
                fake.ReleaseFirstCall.Set();
            }

            Assert.Equal(peer1Input.InputIds[1], peer1Result[0]);
            Assert.Equal(peer2Input.InputIds[1], peer2Result[0]);
            // Total items executed should be 3 (leader + 2 peers), NOT 4 (cancelled item never ran).
            Assert.Equal(3, batcher.TotalItems);
        }

        [Fact]
        public async Task BertBatcher_PerItemValidationError_IsolatedFromValidPeers()
        {
            var encoder = SyntheticEncoder.Value;
            using var batcher = new BertBatcher(encoder, maxBatchSize: 4, batchWaitMs: 5.0);

            var valid1 = MakePhoneInput(8, 111);
            var valid2 = MakePhoneInput(10, 112);
            var invalidTokenId = new BertPhoneFeaturesInput(
                new long[] { 101, 999999, 102 },
                new long[] { 1, 1, 1 },
                new long[] { 2 });

            var t1 = RunOnDedicatedThread(() => batcher.EncodePhoneFeatures(valid1.InputIds, valid1.AttentionMask, valid1.Repeats));
            var tBad = RunOnDedicatedThread(() => batcher.EncodePhoneFeatures(invalidTokenId.InputIds, invalidTokenId.AttentionMask, invalidTokenId.Repeats));
            var t2 = RunOnDedicatedThread(() => batcher.EncodePhoneFeatures(valid2.InputIds, valid2.AttentionMask, valid2.Repeats));

            await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => tBad);
            await Task.WhenAll(t1, t2);

            var r1 = await t1;
            var r2 = await t2;
            Assert.Equal(valid1.Repeats.Sum() * 1024, r1.Length);
            Assert.Equal(valid2.Repeats.Sum() * 1024, r2.Length);
        }

        [Fact]
        public void BertBatcher_MaxThreadsProvider_IsInvokedForExecution()
        {
            var encoder = SyntheticEncoder.Value;
            int providerCalls = 0;
            using var batcher = new BertBatcher(encoder, maxBatchSize: 4, maxThreadsProvider: () =>
            {
                Interlocked.Increment(ref providerCalls);
                return 2;
            });

            var inp = MakePhoneInput(8, 120);
            var res = batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats);
            Assert.Equal(inp.Repeats.Sum() * 1024, res.Length);
            Assert.True(providerCalls >= 1);
        }

        [Fact]
        public void TtsEngineV2_ShareResourcesFrom_SharesBertBatcherInstance()
        {
            var fake = new RecordingFakeBertEncoder();
            var batcher = new BertBatcher(fake, maxBatchSize: 4);
            var template = new TtsEngineV2();
            var shared = new TtsEngineV2();

            var batcherField = typeof(TtsEngineV2).GetField("_bertBatcher", BindingFlags.Instance | BindingFlags.NonPublic)!;
            var frontendField = typeof(TtsEngineV2).GetField("_frontendResources", BindingFlags.Instance | BindingFlags.NonPublic)!;

            batcherField.SetValue(template, batcher);
            frontendField.SetValue(template, new SharedFrontendResources(batcher));

            shared.ShareResourcesFrom(template);

            Assert.Same(batcher, batcherField.GetValue(shared));

            // Disposing template keeps batcher alive for shared instance.
            template.Dispose();
            var inp = MakePhoneInput(6, 130);
            var res = batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats);
            Assert.Equal(inp.Repeats.Sum() * 1024, res.Length);

            // Disposing the last owner disposes the shared batcher.
            shared.Dispose();
            Assert.Throws<ObjectDisposedException>(() =>
                batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats));
        }

        [Fact]
        public void BertBatcher_NestedEnterFrontendScope_CountsOnceAndDispatchesWithoutWait()
        {
            var fake = new RecordingFakeBertEncoder();
            using var batcher = new BertBatcher(fake, maxBatchSize: 4, batchWaitMs: 80.0, maxBatchTokens: 256);
            var inp = MakePhoneInput(8, 140);

            // Warm up JIT
            batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats);

            // Unbalanced exit at depth 0 is a safe no-op
            batcher.ExitFrontendScope();
            Assert.Equal(0, batcher.ActiveFrontendCalls);

            batcher.EnterFrontendScope();
            Assert.Equal(1, batcher.ActiveFrontendCalls);

            // Re-entering on the same execution flow must not increment _activeFrontendCalls
            batcher.EnterFrontendScope();
            Assert.Equal(1, batcher.ActiveFrontendCalls);

            var sw = Stopwatch.StartNew();
            batcher.EncodePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats);
            sw.Stop();

            Assert.True(sw.Elapsed.TotalMilliseconds < 40.0,
                $"Nested single-caller dispatch waited {sw.Elapsed.TotalMilliseconds:F2} ms (expected ~0 ms, batchWaitMs=80)");

            // Exiting inner scope keeps outer scope active
            batcher.ExitFrontendScope();
            Assert.Equal(1, batcher.ActiveFrontendCalls);

            // Exiting outer scope restores active count to 0
            batcher.ExitFrontendScope();
            Assert.Equal(0, batcher.ActiveFrontendCalls);
        }

        [Fact]
        public async Task BertBatcher_NestedScopeDoesNotAffectDistinctConcurrentFlows()
        {
            var encoder = SyntheticEncoder.Value;
            var inp1 = MakePhoneInput(10, 150);
            var inp2 = MakePhoneInput(12, 151);

            using var batcher = new BertBatcher(encoder, maxBatchSize: 4, batchWaitMs: 15.0, maxBatchTokens: 256);
            using var bothEntered = new Barrier(2);
            int observedWhileNested = 0;

            var t1 = StartDedicatedTask(() =>
            {
                batcher.EnterFrontendScope();
                batcher.EnterFrontendScope();
                try
                {
                    bothEntered.SignalAndWait(TimeSpan.FromSeconds(15));
                    Interlocked.Exchange(ref observedWhileNested, batcher.ActiveFrontendCalls);
                    return batcher.EncodePhoneFeatures(inp1.InputIds, inp1.AttentionMask, inp1.Repeats);
                }
                finally
                {
                    batcher.ExitFrontendScope();
                    batcher.ExitFrontendScope();
                }
            });

            var t2 = StartDedicatedTask(() =>
            {
                batcher.EnterFrontendScope();
                try
                {
                    bothEntered.SignalAndWait(TimeSpan.FromSeconds(15));
                    return batcher.EncodePhoneFeatures(inp2.InputIds, inp2.AttentionMask, inp2.Repeats);
                }
                finally
                {
                    batcher.ExitFrontendScope();
                }
            });

            var results = await Task.WhenAll(t1, t2);
            Assert.Equal(2, observedWhileNested);
            Assert.Equal(0, batcher.ActiveFrontendCalls);
            Assert.Equal(inp1.Repeats.Sum() * 1024, results[0].Length);
            Assert.Equal(inp2.Repeats.Sum() * 1024, results[1].Length);
        }

        [Fact]
        public async Task BertBatch_UnderDynamicLeaseCap_UsesBatchWeightedThreads_AndRespectsFixedCap()
        {
            NativeBlas.Initialize();
            int configured = NativeBlas.ConfiguredThreads;
            var encoder = SyntheticEncoder.Value;

            var encodeInputs = new[]
            {
                MakeEncodeInput(8, 201),
                MakeEncodeInput(10, 202),
                MakeEncodeInput(6, 203),
                MakeEncodeInput(12, 204),
            };

            const int divisor = 4;
            var budgetCell = new NativeBlas.ThreadBudgetCell { Divisor = divisor };
            using (NativeBlas.BeginDynamicThreadCap(budgetCell))
            {
                for (int b = 1; b <= 4; b++)
                {
                    encoder.EncodeBatch(encodeInputs.Take(b).ToArray());
                    int expected = Math.Clamp(configured * b / divisor, 1, configured);
                    Assert.Equal(expected, encoder.LastEncodeThreads);
                }

                // Explicit maxThreads parameter remains authoritative.
                encoder.EncodeBatch(encodeInputs, maxThreads: 1);
                Assert.Equal(1, encoder.LastEncodeThreads);

                // Explicit fixed BeginThreadCap remains authoritative.
                using (NativeBlas.BeginThreadCap(1))
                {
                    encoder.EncodeBatch(encodeInputs);
                    Assert.Equal(1, encoder.LastEncodeThreads);
                }
            }

            // Coalesced BertBatcher execution under a dynamic lease cap also scales threads by coalesced batch size.
            using var batcher = new BertBatcher(encoder, maxBatchSize: 4, batchWaitMs: 50.0, maxBatchTokens: 256);
            var inp1 = MakePhoneInput(8, 210);
            var inp2 = MakePhoneInput(10, 211);
            using var bothEntered = new Barrier(2);

            var t1 = StartDedicatedTask(() =>
            {
                using var cap = NativeBlas.BeginDynamicThreadCap(budgetCell);
                batcher.EnterFrontendScope();
                try
                {
                    bothEntered.SignalAndWait(TimeSpan.FromSeconds(15));
                    return batcher.EncodePhoneFeatures(inp1.InputIds, inp1.AttentionMask, inp1.Repeats);
                }
                finally
                {
                    batcher.ExitFrontendScope();
                }
            });

            var t2 = StartDedicatedTask(() =>
            {
                using var cap = NativeBlas.BeginDynamicThreadCap(budgetCell);
                batcher.EnterFrontendScope();
                try
                {
                    bothEntered.SignalAndWait(TimeSpan.FromSeconds(15));
                    return batcher.EncodePhoneFeatures(inp2.InputIds, inp2.AttentionMask, inp2.Repeats);
                }
                finally
                {
                    batcher.ExitFrontendScope();
                }
            });

            var results = await Task.WhenAll(t1, t2);
            Assert.Equal(inp1.Repeats.Sum() * 1024, results[0].Length);
            Assert.Equal(inp2.Repeats.Sum() * 1024, results[1].Length);
            Assert.Equal(Math.Clamp(configured * 2 / divisor, 1, configured), encoder.LastEncodeThreads);
        }
    }
}

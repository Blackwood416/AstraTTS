using System;
using System.Collections;
using System.Collections.Concurrent;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    public sealed class SyntheticCfmStepFixture : IDisposable
    {
        private readonly string _tempDir;
        public SafetensorsV5CfmStep? Model { get; private set; }

        public SyntheticCfmStepFixture()
        {
            _tempDir = Path.Combine(Path.GetTempPath(), "astratts-cfm-batch-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(_tempDir);
            string path = SyntheticSafetensorsBuilder.WriteV5CfmStep(_tempDir, seed: 401);
            Model = SafetensorsV5CfmStep.Load(path);
        }

        public void Dispose()
        {
            Model = null;
            try { Directory.Delete(_tempDir, recursive: true); } catch { }
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
        }
    }

    /// <summary>
    /// CPU CFG B=2 batching parity, isolation, validation, and workspace-sizing tests for
    /// <see cref="SafetensorsV5CfmStep.StepPair"/> using deterministic synthetic weights.
    /// Runs in standard CI (both AVX2/FMA and portable DOTNET_EnableHWIntrinsic=0 modes).
    /// </summary>
    [Collection("SyntheticSafetensors")]
    public class SafetensorsCfmBatchTests : IClassFixture<SyntheticCfmStepFixture>
    {
        private static readonly bool FastSimd = Avx2.IsSupported && Fma.IsSupported;
        private readonly SafetensorsV5CfmStep _cfm;

        public SafetensorsCfmBatchTests(SyntheticCfmStepFixture fixture)
        {
            _cfm = fixture.Model ?? throw new ObjectDisposedException(nameof(SyntheticCfmStepFixture));
        }

        private static float[] RandomArray(int count, int seed, float scale = 1.0f)
        {
            var rng = new Random(seed);
            var arr = new float[count];
            for (int i = 0; i < count; i++)
                arr[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return arr;
        }

        private static (double MaxAbs, double RelL2, double Cos) Compare(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            double maxAbs = 0, sumDiff = 0, sumRef = 0, sumAct = 0, dot = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"non-finite at {i}: {actual[i]}");
                double e = expected[i], a = actual[i], d = a - e;
                maxAbs = Math.Max(maxAbs, Math.Abs(d));
                sumDiff += d * d;
                sumRef += e * e;
                sumAct += a * a;
                dot += e * a;
            }
            double rel = Math.Sqrt(sumDiff / Math.Max(1e-30, sumRef));
            double cos = dot / Math.Max(1e-30, Math.Sqrt(sumRef * sumAct));
            return (maxAbs, rel, cos);
        }

        [Fact]
        public void StepPair_MatchesSequentialStep_AcrossEulerStepsAndResizedFrames()
        {
            // Multi-step Euler trajectory with fixed (posCond, negCond) and evolving x.
            int frames = FastSimd ? 9 : 4;
            int steps = FastSimd ? 3 : 2;
            float stepSize = 1.0f / steps;
            const float cfg = 1.3f;
            var posCond = RandomArray(1024 * frames, 411);
            var negCond = RandomArray(1024 * frames, 412);
            var xBatched = RandomArray(100 * frames, 413);
            var xSerial = (float[])xBatched.Clone();

            for (int step = 0; step < steps; step++)
            {
                float t = step * stepSize;
                var (gotPos, gotNeg) = _cfm.StepPair(xBatched, frames, t, posCond, negCond);
                var expPos = _cfm.Step(xSerial, frames, t, posCond);
                var expNeg = _cfm.Step(xSerial, frames, t, negCond);

                var cmpPos = Compare(expPos, gotPos);
                var cmpNeg = Compare(expNeg, gotNeg);
                Assert.True(cmpPos.RelL2 < 2e-5 && cmpPos.Cos > 0.999999,
                    $"Euler step {step} positive mismatch: max={cmpPos.MaxAbs:E3} rel={cmpPos.RelL2:E3} cos={cmpPos.Cos:F8}");
                Assert.True(cmpNeg.RelL2 < 2e-5 && cmpNeg.Cos > 0.999999,
                    $"Euler step {step} negative mismatch: max={cmpNeg.MaxAbs:E3} rel={cmpNeg.RelL2:E3} cos={cmpNeg.Cos:F8}");

                for (int i = 0; i < xBatched.Length; i++)
                {
                    xBatched[i] += stepSize * (gotPos[i] + cfg * (gotPos[i] - gotNeg[i]));
                    xSerial[i] += stepSize * (expPos[i] + cfg * (expPos[i] - expNeg[i]));
                }
            }

            var trajCmp = Compare(xSerial, xBatched);
            Assert.True(trajCmp.RelL2 < 2e-5 && trajCmp.Cos > 0.999999,
                $"Euler trajectory mismatch: max={trajCmp.MaxAbs:E3} rel={trajCmp.RelL2:E3} cos={trajCmp.Cos:F8}");

            // Exercise resized frame counts: grow, shrink, and edge case T=1.
            int[] resizedFrames = FastSimd ? [17, 5, 1] : [6, 1];
            for (int idx = 0; idx < resizedFrames.Length; idx++)
            {
                int f = resizedFrames[idx];
                var x = RandomArray(100 * f, 500 + idx * 10);
                var pos = RandomArray(1024 * f, 501 + idx * 10);
                var neg = RandomArray(1024 * f, 502 + idx * 10);
                float t = 0.2f * (idx + 1);

                var (gotPos, gotNeg) = _cfm.StepPair(x, f, t, pos, neg);
                var expPos = _cfm.Step(x, f, t, pos);
                var expNeg = _cfm.Step(x, f, t, neg);

                var cmpPos = Compare(expPos, gotPos);
                var cmpNeg = Compare(expNeg, gotNeg);
                Assert.True(cmpPos.RelL2 < 2e-5 && cmpPos.Cos > 0.999999,
                    $"Resized T={f} positive mismatch: max={cmpPos.MaxAbs:E3} rel={cmpPos.RelL2:E3}");
                Assert.True(cmpNeg.RelL2 < 2e-5 && cmpNeg.Cos > 0.999999,
                    $"Resized T={f} negative mismatch: max={cmpNeg.MaxAbs:E3} rel={cmpNeg.RelL2:E3}");
            }
        }

        [Fact]
        public void StepPair_ZeroCrossBranchLeakage_InConvPosAndAttention()
        {
            // In AVX2 mode, frames=33 exceeds ConvKernel (31) and spans 3 K^T panels;
            // in portable scalar mode, frames=4 still falls fully within the k=31 receptive field.
            int frames = FastSimd ? 33 : 4;
            var x = RandomArray(100 * frames, 601);
            var posA = RandomArray(1024 * frames, 602);
            var negA = RandomArray(1024 * frames, 603);
            var posB = RandomArray(1024 * frames, 604, scale: 5.0f);
            var negB = RandomArray(1024 * frames, 605, scale: 5.0f);

            var (basePos, baseNeg) = _cfm.StepPair(x, frames, 0.35f, posA, negA);

            // Perturbing negativeCond must NOT alter the Positive output.
            var (posWithPerturbedNeg, negPerturbed) = _cfm.StepPair(x, frames, 0.35f, posA, negB);
            var cmpPosIso = Compare(basePos, posWithPerturbedNeg);
            Assert.Equal(0.0, cmpPosIso.MaxAbs);
            Assert.True(Compare(baseNeg, negPerturbed).MaxAbs > 1e-4, "Expected perturbed negativeCond to change Negative output");

            // Perturbing positiveCond must NOT alter the Negative output.
            var (posPerturbed, negWithPerturbedPos) = _cfm.StepPair(x, frames, 0.35f, posB, negA);
            var cmpNegIso = Compare(baseNeg, negWithPerturbedPos);
            Assert.Equal(0.0, cmpNegIso.MaxAbs);
            Assert.True(Compare(basePos, posPerturbed).MaxAbs > 1e-4, "Expected perturbed positiveCond to change Positive output");
        }

        [Fact]
        public async Task StepPair_KeepsAttentionWorkspaceSizedForSingleBranch_AndIsThreadSafe()
        {
            // Largest frame count in this test class so workspace growth is deterministic regardless of test order.
            int frames = FastSimd ? 44 : 8;
            var x = RandomArray(100 * frames, 701);
            var pos = RandomArray(1024 * frames, 702);
            var neg = RandomArray(1024 * frames, 703);

            var (basePos, baseNeg) = _cfm.StepPair(x, frames, 0.4f, pos, neg);

            // Verify pooled AttentionWorkspace.Capacity is sized for frames, not 2 * frames.
            var poolField = typeof(SafetensorsV5CfmStep).GetField("_workspacePool", BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(poolField);
            var poolObj = poolField!.GetValue(_cfm);
            Assert.NotNull(poolObj);
            var workspaces = ((IEnumerable)poolObj!).Cast<object>().ToList();
            Assert.NotEmpty(workspaces);
            foreach (var ws in workspaces)
            {
                var attnWs = ws.GetType().GetField("Attn")!.GetValue(ws)!;
                int attnCap = (int)attnWs.GetType().GetProperty("Capacity")!.GetValue(attnWs)!;
                Assert.True(attnCap <= frames, $"AttentionWorkspace.Capacity={attnCap} exceeded single-branch frames={frames}");
            }
            Assert.Contains(workspaces, ws =>
            {
                var attnWs = ws.GetType().GetField("Attn")!.GetValue(ws)!;
                var cfmWs = ws.GetType().GetField("Cfm")!.GetValue(ws)!;
                int attnCap = (int)attnWs.GetType().GetProperty("Capacity")!.GetValue(attnWs)!;
                int rowCap = (int)cfmWs.GetType().GetField("RowCapacity")!.GetValue(cfmWs)!;
                return attnCap == frames && rowCap == 2 * frames;
            });

            // Also verify StepPair parity at the largest frame count (44 > AttnTileQ=42 in AVX2 mode).
            var expPos = _cfm.Step(x, frames, 0.4f, pos);
            var expNeg = _cfm.Step(x, frames, 0.4f, neg);
            Assert.True(Compare(expPos, basePos).RelL2 < 2e-5);
            Assert.True(Compare(expNeg, baseNeg).RelL2 < 2e-5);

            // Concurrent StepPair calls across threads must match the serial baseline and stay pool-bounded.
            int concFrames = FastSimd ? 5 : 2;
            var cx = RandomArray(100 * concFrames, 711);
            var cpos = RandomArray(1024 * concFrames, 712);
            var cneg = RandomArray(1024 * concFrames, 713);
            var (cBasePos, cBaseNeg) = _cfm.StepPair(cx, concFrames, 0.4f, cpos, cneg);

            var results = new ConcurrentBag<(float[] Pos, float[] Neg)>();
            var tasks = Enumerable.Range(0, 2).Select(_ => Task.Run(() =>
            {
                for (int i = 0; i < 2; i++)
                    results.Add(_cfm.StepPair(cx, concFrames, 0.4f, cpos, cneg));
            })).ToArray();
            await Task.WhenAll(tasks);

            Assert.Equal(4, results.Count);
            foreach (var (gotPos, gotNeg) in results)
            {
                Assert.True(Compare(cBasePos, gotPos).RelL2 < 2e-5);
                Assert.True(Compare(cBaseNeg, gotNeg).RelL2 < 2e-5);
            }
            Assert.InRange(_cfm.PooledWorkspaceCount, 1, SafetensorsV5CfmStep.MaxPooledWorkspaces);
        }

        [Fact]
        public void StepPair_ValidatesArguments()
        {
            var x = new float[100 * 4];
            var cond = new float[1024 * 4];

            Assert.Throws<ArgumentNullException>(() => _cfm.StepPair(null!, 4, 0.5f, cond, cond));
            Assert.Throws<ArgumentNullException>(() => _cfm.StepPair(x, 4, 0.5f, null!, cond));
            Assert.Throws<ArgumentNullException>(() => _cfm.StepPair(x, 4, 0.5f, cond, null!));
            Assert.Throws<ArgumentOutOfRangeException>(() => _cfm.StepPair(x, 0, 0.5f, cond, cond));
            Assert.Throws<ArgumentOutOfRangeException>(() => _cfm.StepPair(x, -2, 0.5f, cond, cond));
            Assert.Throws<ArgumentException>(() => _cfm.StepPair(new float[99], 4, 0.5f, cond, cond));
            Assert.Throws<ArgumentException>(() => _cfm.StepPair(x, 4, 0.5f, new float[1024], cond));
            Assert.Throws<ArgumentException>(() => _cfm.StepPair(x, 4, 0.5f, cond, new float[1024]));
        }
    }

    /// <summary>
    /// Isolated warmup and workspace non-reallocation tests for <see cref="SafetensorsV5CfmStep.Warmup(int, int)"/>.
    /// Uses its own fixture instance in the sequential SyntheticSafetensors collection so 1000-frame warmup
    /// workspaces do not affect <see cref="SafetensorsCfmBatchTests"/> pool-sizing assertions.
    /// </summary>
    [Collection("SyntheticSafetensors")]
    public class SafetensorsCfmWarmupTests : IClassFixture<SyntheticCfmStepFixture>
    {
        private static readonly bool FastSimd = Avx2.IsSupported && Fma.IsSupported;
        private readonly SafetensorsV5CfmStep _cfm;

        public SafetensorsCfmWarmupTests(SyntheticCfmStepFixture fixture)
        {
            _cfm = fixture.Model ?? throw new ObjectDisposedException(nameof(SyntheticCfmStepFixture));
        }

        private static object[] GetPooledWorkspaces(SafetensorsV5CfmStep cfm)
        {
            var poolField = typeof(SafetensorsV5CfmStep).GetField("_workspacePool", BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(poolField);
            var poolObj = poolField!.GetValue(cfm);
            Assert.NotNull(poolObj);
            return ((IEnumerable)poolObj!).Cast<object>().ToArray();
        }

        private static void ClearPooledWorkspaces(SafetensorsV5CfmStep cfm)
        {
            var poolField = typeof(SafetensorsV5CfmStep).GetField("_workspacePool", BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(poolField);
            var poolObj = poolField!.GetValue(cfm);
            Assert.NotNull(poolObj);
            var clearMethod = poolObj!.GetType().GetMethod("Clear");
            Assert.NotNull(clearMethod);
            clearMethod!.Invoke(poolObj, null);
        }

        [Fact]
        public void Warmup_ValidatesArguments()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => _cfm.Warmup(0));
            Assert.Throws<ArgumentOutOfRangeException>(() => _cfm.Warmup(-1));
            Assert.Throws<ArgumentOutOfRangeException>(() => _cfm.Warmup(16, batch: 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => _cfm.Warmup(16, batch: -2));
        }

        [Fact]
        public void Warmup_Batch2_AvoidsReallocationOnStepPair800Frames()
        {
            ClearPooledWorkspaces(_cfm);

            // Pre-warm for 1000 frames at batch = 2 (RowCapacity = 2000).
            _cfm.Warmup(1000, batch: 2);

            var workspaces = GetPooledWorkspaces(_cfm);
            var ws = Assert.Single(workspaces);
            var cfmWs = ws.GetType().GetField("Cfm")!.GetValue(ws)!;
            var attnWs = ws.GetType().GetField("Attn")!.GetValue(ws)!;
            var cfmType = cfmWs.GetType();
            var attnType = attnWs.GetType();

            Assert.Equal(1000, (int)cfmType.GetField("BranchFrames")!.GetValue(cfmWs)!);
            Assert.Equal(2000, (int)cfmType.GetField("RowCapacity")!.GetValue(cfmWs)!);
            Assert.Equal(1000, (int)attnType.GetProperty("Capacity")!.GetValue(attnWs)!);
            Assert.Equal(2, (int)attnType.GetProperty("BatchCapacity")!.GetValue(attnWs)!);

            string[] cfmArrayFields =
            [
                "XT", "Hidden", "ChannelMajor", "Conv1", "Conv2",
                "RopeCos", "RopeSin", "Norm", "Qkv", "AttnOut",
                "Proj", "Inter", "FfOut", "Mod", "ModNext", "ModOut", "VelT"
            ];
            var beforeCfmArrays = cfmArrayFields.ToDictionary(
                name => name,
                name => (float[])cfmType.GetField(name)!.GetValue(cfmWs)!);
            var beforeAttnQ = (float[][])attnType.GetField("Q")!.GetValue(attnWs)!;
            var beforeAttnQSlot31 = beforeAttnQ[31];
            Assert.Equal(32, beforeAttnQ.Length);

            // Run StepPair with frames = 800 in AVX2/FMA mode (smaller in portable scalar mode):
            // must reuse every pre-allocated array from Warmup(1000, batch: 2).
            int frames = FastSimd ? 800 : 8;
            var x = new float[100 * frames];
            var posCond = new float[1024 * frames];
            var negCond = new float[1024 * frames];
            for (int i = 0; i < x.Length; i++) x[i] = ((i % 17) - 8) * 0.01f;
            for (int i = 0; i < posCond.Length; i++)
            {
                posCond[i] = ((i % 23) - 11) * 0.01f;
                negCond[i] = ((i % 19) - 9) * 0.01f;
            }

            var (posOut, negOut) = _cfm.StepPair(x, frames, 0.5f, posCond, negCond);
            Assert.Equal(100 * frames, posOut.Length);
            Assert.Equal(100 * frames, negOut.Length);
            Assert.All(posOut, v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
            Assert.All(negOut, v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));

            var afterWorkspaces = GetPooledWorkspaces(_cfm);
            var afterWs = Assert.Single(afterWorkspaces);
            Assert.Same(ws, afterWs);
            Assert.Equal(1000, (int)cfmType.GetField("BranchFrames")!.GetValue(cfmWs)!);
            Assert.Equal(2000, (int)cfmType.GetField("RowCapacity")!.GetValue(cfmWs)!);
            Assert.Equal(1000, (int)attnType.GetProperty("Capacity")!.GetValue(attnWs)!);
            Assert.Equal(2, (int)attnType.GetProperty("BatchCapacity")!.GetValue(attnWs)!);

            foreach (var name in cfmArrayFields)
            {
                var afterArr = (float[])cfmType.GetField(name)!.GetValue(cfmWs)!;
                Assert.True(ReferenceEquals(beforeCfmArrays[name], afterArr),
                    $"CfmWorkspace.{name} was reallocated on StepPair(frames={frames}) after Warmup(1000, batch: 2)");
            }

            var afterAttnQ = (float[][])attnType.GetField("Q")!.GetValue(attnWs)!;
            Assert.Same(beforeAttnQ, afterAttnQ);
            Assert.Same(beforeAttnQSlot31, afterAttnQ[31]);
        }

        [Fact]
        public void Step_SingleBranch_WorksAfterWarmupBatch2_AndPreservesParity()
        {
            int frames = FastSimd ? 12 : 4;
            var rng = new Random(901);
            var x = new float[100 * frames];
            var cond = new float[1024 * frames];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < cond.Length; i++) cond[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            var single = _cfm.Step(x, frames, 0.25f, cond);
            var (pos, neg) = _cfm.StepPair(x, frames, 0.25f, cond, cond);

            for (int i = 0; i < single.Length; i++)
            {
                Assert.InRange(MathF.Abs(single[i] - pos[i]), 0f, 1e-4f);
                Assert.InRange(MathF.Abs(single[i] - neg[i]), 0f, 1e-4f);
            }
        }

        [Fact]
        public void Warmup_Batch1_GrowsCleanlyWhenSubsequentCallExceedsCapacity()
        {
            ClearPooledWorkspaces(_cfm);
            int warmFrames = FastSimd ? 8 : 3;
            _cfm.Warmup(warmFrames);

            var ws = Assert.Single(GetPooledWorkspaces(_cfm));
            var cfmWs = ws.GetType().GetField("Cfm")!.GetValue(ws)!;
            var attnWs = ws.GetType().GetField("Attn")!.GetValue(ws)!;
            Assert.Equal(warmFrames, (int)cfmWs.GetType().GetField("BranchFrames")!.GetValue(cfmWs)!);
            Assert.Equal(warmFrames, (int)cfmWs.GetType().GetField("RowCapacity")!.GetValue(cfmWs)!);
            Assert.Equal(warmFrames, (int)attnWs.GetType().GetProperty("Capacity")!.GetValue(attnWs)!);
            Assert.Equal(1, (int)attnWs.GetType().GetProperty("BatchCapacity")!.GetValue(attnWs)!);

            // Exceed warmed frames and batch: must grow cleanly and match sequential Step.
            int frames = FastSimd ? 14 : 5;
            var rng = new Random(902);
            var x = new float[100 * frames];
            var posCond = new float[1024 * frames];
            var negCond = new float[1024 * frames];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < posCond.Length; i++)
            {
                posCond[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                negCond[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }

            var (gotPos, gotNeg) = _cfm.StepPair(x, frames, 0.3f, posCond, negCond);
            var expPos = _cfm.Step(x, frames, 0.3f, posCond);
            var expNeg = _cfm.Step(x, frames, 0.3f, negCond);

            Assert.Equal(frames, (int)cfmWs.GetType().GetField("BranchFrames")!.GetValue(cfmWs)!);
            Assert.Equal(2 * frames, (int)cfmWs.GetType().GetField("RowCapacity")!.GetValue(cfmWs)!);
            Assert.Equal(frames, (int)attnWs.GetType().GetProperty("Capacity")!.GetValue(attnWs)!);
            Assert.Equal(2, (int)attnWs.GetType().GetProperty("BatchCapacity")!.GetValue(attnWs)!);

            for (int i = 0; i < expPos.Length; i++)
            {
                Assert.InRange(MathF.Abs(expPos[i] - gotPos[i]), 0f, 1e-4f);
                Assert.InRange(MathF.Abs(expNeg[i] - gotNeg[i]), 0f, 1e-4f);
            }
        }
    }
}

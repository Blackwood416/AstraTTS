using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// V5 quantized gpt_step batch parity tests (real weights; requires ASTRATTS_V5_MODELS or repo v5opt).
    /// </summary>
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
    }
}

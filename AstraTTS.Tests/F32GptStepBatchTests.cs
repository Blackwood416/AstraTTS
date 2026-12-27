using System;
using System.IO;
using System.Linq;
using System.Threading;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// v2ProPlus dense F32 gpt_step batch parity tests (real weights; requires ASTRATTS_V2_MODELS or repo default model).
    /// </summary>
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
    }
}

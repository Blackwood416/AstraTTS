using System;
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
    }
}

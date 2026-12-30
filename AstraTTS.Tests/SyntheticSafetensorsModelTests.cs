using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    [CollectionDefinition("SyntheticSafetensors", DisableParallelization = true)]
    public sealed class SyntheticSafetensorsCollection { }

    /// <summary>
    /// Synthetic safetensors model tests that run in standard CI (including portable CPU
    /// DOTNET_EnableHWIntrinsic=0 mode) without requiring real model downloads or GPUs.
    /// </summary>
    [Collection("SyntheticSafetensors")]
    [Trait("Category", "PortableCpu")]
    public class SyntheticSafetensorsModelTests : IDisposable
    {
        private const int GptCacheLen = 24 * 1024 * 512;
        private readonly string _tempDir;

        public SyntheticSafetensorsModelTests()
        {
            _tempDir = Path.Combine(Path.GetTempPath(), "astratts-synth-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(_tempDir);
        }

        public void Dispose()
        {
            try { Directory.Delete(_tempDir, recursive: true); } catch { }
        }

        private static float[] RandomArray(int count, int seed, float scale = 0.25f)
        {
            var rng = new Random(seed);
            var values = new float[count];
            for (int i = 0; i < values.Length; i++)
                values[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return values;
        }

        private static void AssertAllFinite(float[] values, string label)
        {
            Assert.NotEmpty(values);
            for (int i = 0; i < values.Length; i++)
                Assert.False(float.IsNaN(values[i]) || float.IsInfinity(values[i]), $"{label}: non-finite value at {i}");
        }

        private static void AssertClose(float[] expected, float[] actual, double relativeTolerance = 1e-4)
        {
            Assert.Equal(expected.Length, actual.Length);
            double maxAbs = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"non-finite output at {i}");
                maxAbs = Math.Max(maxAbs, Math.Abs(expected[i]));
            }
            double tolerance = Math.Max(1e-5, maxAbs * relativeTolerance);
            for (int i = 0; i < expected.Length; i++)
            {
                double diff = Math.Abs(expected[i] - actual[i]);
                Assert.True(diff <= tolerance, $"mismatch at {i}: expected={expected[i]}, actual={actual[i]}, diff={diff}, tol={tolerance}");
            }
        }

        private static GptStepInput MakeGptInput(int index, int validLen)
        {
            var k = new float[GptCacheLen];
            var v = new float[GptCacheLen];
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
            return new GptStepInput(10 + index, k, v, 0, validLen - 1, 0);
        }

        // ============================================================
        // Requirement 5: Low-thread ARM64-style batch parity for SafetensorsGptStep
        // ============================================================

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(3)]
        public void SafetensorsGptStep_StepBatch_LowThreadCount_MatchesSingleStepBitForBit(int stepThreads)
        {
            string path = SyntheticSafetensorsBuilder.WriteGptStep(_tempDir, seed: 200 + stepThreads);
            try
            {
                using var envScope = GlobalTestStateScope.SetEnv("ASTRATTS_GPT_STEP_THREADS", stepThreads.ToString());
                using var single = SafetensorsGptStep.Load(path, 1);
                using var batched = SafetensorsGptStep.Load(path, 4);

                var inputs = new[]
                {
                    MakeGptInput(0, 9),
                    MakeGptInput(1, 25),
                    MakeGptInput(2, 5),
                    MakeGptInput(3, 17),
                };

                var baseline = new GptStepOutput[inputs.Length];
                for (int i = 0; i < inputs.Length; i++)
                    baseline[i] = single.Step(inputs[i].Token, inputs[i].KCache, inputs[i].VCache,
                        inputs[i].XLen, inputs[i].YLen, inputs[i].Idx);

                var batch = batched.StepBatch(inputs);
                Assert.Equal(inputs.Length, batch.Length);
                for (int i = 0; i < inputs.Length; i++)
                {
                    Assert.NotNull(batch[i]);
                    AssertAllFinite(batch[i].TopkValues, $"gpt_step batch[{i}].TopkValues");
                    Assert.Equal(baseline[i].TopkIndices, batch[i].TopkIndices);
                    Assert.Equal(baseline[i].TopkValues, batch[i].TopkValues);
                    Assert.Equal(baseline[i].KNew, batch[i].KNew);
                    Assert.Equal(baseline[i].VNew, batch[i].VNew);
                    Assert.Equal(baseline[i].WriteIdx, batch[i].WriteIdx);
                }

                // Also verify concurrent Step() batching when threads < batch size.
                var concurrent = new GptStepOutput[inputs.Length];
                using var start = new ManualResetEventSlim(false);
                var workers = new Thread[inputs.Length];
                for (int i = 0; i < inputs.Length; i++)
                {
                    int idx = i;
                    workers[i] = new Thread(() =>
                    {
                        start.Wait();
                        concurrent[idx] = batched.Step(inputs[idx].Token, inputs[idx].KCache,
                            inputs[idx].VCache, inputs[idx].XLen, inputs[idx].YLen, inputs[idx].Idx);
                    });
                    workers[i].Start();
                }
                start.Set();
                foreach (var w in workers) w.Join();

                for (int i = 0; i < inputs.Length; i++)
                {
                    Assert.Equal(baseline[i].TopkIndices, concurrent[i].TopkIndices);
                    Assert.Equal(baseline[i].TopkValues, concurrent[i].TopkValues);
                    Assert.Equal(baseline[i].KNew, concurrent[i].KNew);
                    Assert.Equal(baseline[i].VNew, concurrent[i].VNew);
                }
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        // ============================================================
        // Requirement 4: Synthetic model tests for all 7 Safetensors* models + Layers
        // ============================================================

        [Fact]
        public void SafetensorsGptStepF32_StepAndBatch_MatchesSingleStep()
        {
            string path = SyntheticSafetensorsBuilder.WriteGptStepF32(_tempDir, seed: 210);
            try
            {
                using var envScope = GlobalTestStateScope.SetEnv("ASTRATTS_GPT_STEP_THREADS", "3");
                using var single = SafetensorsGptStepF32.Load(path, 1);
                using var batched = SafetensorsGptStepF32.Load(path, 4);

                var inputs = new[]
                {
                    MakeGptInput(0, 7),
                    MakeGptInput(1, 15),
                    MakeGptInput(2, 4),
                    MakeGptInput(3, 11),
                };

                var baseline = inputs.Select(inp => single.Step(inp.Token, inp.KCache, inp.VCache, inp.XLen, inp.YLen, inp.Idx)).ToArray();
                var batch4 = batched.StepBatch(inputs);
                var batch3 = batched.StepBatch(inputs.Take(3).ToArray());

                Assert.Equal(4, batch4.Length);
                Assert.Equal(3, batch3.Length);
                for (int i = 0; i < 4; i++)
                {
                    AssertAllFinite(batch4[i].TopkValues, $"f32 batch4[{i}]");
                    Assert.Equal(baseline[i].TopkIndices, batch4[i].TopkIndices);
                    Assert.Equal(baseline[i].TopkValues, batch4[i].TopkValues);
                    Assert.Equal(baseline[i].KNew, batch4[i].KNew);
                    Assert.Equal(baseline[i].VNew, batch4[i].VNew);
                }
                for (int i = 0; i < 3; i++)
                {
                    Assert.Equal(baseline[i].TopkIndices, batch3[i].TopkIndices);
                    Assert.Equal(baseline[i].TopkValues, batch3[i].TopkValues);
                }
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [Fact]
        public void SafetensorsV5CfmStep_Forward_ProducesFiniteVelocity()
        {
            string path = SyntheticSafetensorsBuilder.WriteV5CfmStep(_tempDir, seed: 220);
            try
            {
                var cfm = SafetensorsV5CfmStep.Load(path);
                const int frames = 4;
                var x = RandomArray(100 * frames, 221);
                var staticCond = RandomArray(1024 * frames, 222);

                var velocity = cfm.Step(x, frames, 0.25f, staticCond);
                Assert.Equal(100 * frames, velocity.Length);
                AssertAllFinite(velocity, "cfm_step velocity");
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [Fact]
        public void SafetensorsSovits_SynthesizeAndStream_ProduceFiniteAudio()
        {
            string path = SyntheticSafetensorsBuilder.WriteSovits(_tempDir, seed: 230);
            try
            {
                var sovits = SafetensorsSovits.Load(path, blasThreads: 2);
                long[] codes = [1, 5, 9];
                long[] textSeq = [2, 4, 6, 8];
                const int referSpecLen = 6;
                var referSpec = RandomArray(1025 * referSpecLen, 231);
                var svEmb = RandomArray(20480, 232);

                var audio = sovits.Synthesize(codes, textSeq, referSpec, referSpecLen, svEmb, noiseScale: 0.35f);
                AssertAllFinite(audio, "sovits audio");
                Assert.True(audio.Length > 0);

                using var stream = sovits.CreateStream(textSeq, referSpec, referSpecLen, svEmb, noiseScale: 0.35f);
                var chunk1 = stream.Push(new long[] { 1, 5 }, isFinal: false);
                var chunk2 = stream.Push(new long[] { 9 }, isFinal: true);
                Assert.True(chunk1.Length + chunk2.Length > 0);
                if (chunk1.Length > 0) AssertAllFinite(chunk1, "sovits stream chunk1");
                if (chunk2.Length > 0) AssertAllFinite(chunk2, "sovits stream chunk2");
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [Fact]
        public void SafetensorsBertEncoder_EncodeAndPhoneFeatures_ProduceFiniteHiddenStates()
        {
            string path = SyntheticSafetensorsBuilder.WriteBertEncoder(_tempDir, seed: 240);
            try
            {
                var bert = SafetensorsBertEncoder.Load(path);
                long[] inputIds = [101, 200, 300, 102];
                long[] attentionMask = [1, 1, 1, 0];
                long[] tokenTypeIds = [0, 0, 0, 0];

                var hidden = bert.Encode(inputIds, attentionMask, tokenTypeIds);
                Assert.Equal(inputIds.Length * 1024, hidden.Length);
                AssertAllFinite(hidden, "bert hidden");

                long[] repeats = [2, 1];
                var phoneFeatures = bert.EncodePhoneFeatures(inputIds, attentionMask, repeats);
                Assert.Equal(3 * 1024, phoneFeatures.Length);
                AssertAllFinite(phoneFeatures, "bert phoneFeatures");
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [Fact]
        public void SafetensorsV5Encp_ComputeAndCacheHit_ProduceMatchingFiniteFeatures()
        {
            string path = SyntheticSafetensorsBuilder.WriteV5Encp(_tempDir, seed: 250);
            try
            {
                var encp = SafetensorsV5Encp.Load(path, blasThreads: 2);
                long[] promptSem = [1, 2];
                long[] promptPhones = [3, 4, 5];
                long[] targetSem = [6, 7, 8];
                long[] targetPhones = [9, 10, 11];
                const int referSpecLen = 6;
                var referSpec = RandomArray(1025 * referSpecLen, 251);

                var first = encp.Compute(promptSem, promptPhones, targetSem, targetPhones, referSpec, referSpecLen);
                Assert.Equal(promptSem.Length * 4, first.FeaRefFrames);
                Assert.Equal(targetSem.Length * 4, first.FeaTodoFrames);
                Assert.Equal(512 * first.FeaRefFrames, first.FeaRef.Length);
                Assert.Equal(512 * first.FeaTodoFrames, first.FeaTodo.Length);
                Assert.Equal(512, first.Ge.Length);
                AssertAllFinite(first.FeaRef, "encp FeaRef");
                AssertAllFinite(first.FeaTodo, "encp FeaTodo");
                AssertAllFinite(first.Ge, "encp Ge");

                // Second call with identical prompt/ref exercises the cache-hit path.
                var second = encp.Compute(promptSem, promptPhones, targetSem, targetPhones, referSpec, referSpecLen);
                Assert.Equal(first.FeaRef, second.FeaRef);
                Assert.Equal(first.Ge, second.Ge);
                AssertAllFinite(second.FeaTodo, "encp FeaTodo (second)");
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static (SafetensorsV5Encp Model, WeakReference DictRef, WeakReference ConsumedWeightRef)
            CreateV5EncpWithWeakRefs(string path)
        {
            var tensors = SafeTensorFile.LoadV5Encp(path);
            var dictRef = new WeakReference(tensors);
            var consumedWeightRef = new WeakReference(tensors["wns1.enc.cond_layer.weight"].Data);
            var model = new SafetensorsV5Encp(tensors);
            Assert.False(tensors.ContainsKey("wns1.enc.cond_layer.weight"));
            Assert.False(tensors.ContainsKey("ref_enc.spectral.0.fc.weight"));
            Assert.True(tensors.ContainsKey("quantizer.vq.layers.0._codebook.embed"));
            return (model, dictRef, consumedWeightRef);
        }

        [Fact]
        public void SafetensorsV5Encp_DoesNotRetainRawTensorDictionary_AndReleasesConsumedWeights()
        {
            var tensorDictFields = typeof(SafetensorsV5Encp)
                .GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
                .Where(f => f.FieldType == typeof(Dictionary<string, SafeTensor>) ||
                            f.FieldType == typeof(SafeTensor))
                .ToArray();
            Assert.Empty(tensorDictFields);

            string path = SyntheticSafetensorsBuilder.WriteV5Encp(_tempDir, seed: 255);
            try
            {
                var (model, dictRef, consumedWeightRef) = CreateV5EncpWithWeakRefs(path);

                for (int i = 0; i < 3 && (dictRef.IsAlive || consumedWeightRef.IsAlive); i++)
                {
                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                    GC.Collect();
                }

                Assert.False(dictRef.IsAlive, "SafetensorsV5Encp must not retain a reference to the raw tensor dictionary.");
                Assert.False(consumedWeightRef.IsAlive, "Consumed packed raw weights must be eligible for GC after construction.");
                GC.KeepAlive(model);
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [Fact]
        public void SafetensorsV5Vocoder_Synthesize_Produces480SamplesPerFrame()
        {
            string path = SyntheticSafetensorsBuilder.WriteV5Vocoder(_tempDir, seed: 260);
            try
            {
                var vocoder = SafetensorsV5Vocoder.Load(path, blasThreads: 2);
                const int frames = 2;
                var mel = RandomArray(100 * frames, 261);

                var audio = vocoder.Synthesize(mel, frames);
                Assert.Equal(frames * 480, audio.Length);
                AssertAllFinite(audio, "v5 vocoder audio");
                foreach (float sample in audio)
                    Assert.InRange(sample, -1f, 1f);
            }
            finally
            {
                try { File.Delete(path); } catch { }
            }
        }

        [Fact]
        public void Layers_Conv1d_AllDispatchPathsAndForwardInto_MatchNaiveReference()
        {
            // Cover k=1 (packed), small output channels (<=4), dilated >= 16, and standard fused/tap paths.
            var cases = new[]
            {
                (OutC: 16, InC: 8, K: 1, Dil: 1, Frames: 1, Leaky: 0.1f),
                (OutC: 16, InC: 8, K: 1, Dil: 1, Frames: 19, Leaky: 0.1f),
                (OutC: 3, InC: 8, K: 3, Dil: 1, Frames: 17, Leaky: 0.05f),
                (OutC: 12, InC: 8, K: 3, Dil: 16, Frames: 25, Leaky: 0f),
                (OutC: 16, InC: 12, K: 5, Dil: 2, Frames: 23, Leaky: 0.1f),
            };

            int seed = 300;
            foreach (var c in cases)
            {
                int padding = ((c.K - 1) * c.Dil) / 2;
                var tensors = SyntheticSafetensorsBuilder.MakeConv1dTensors(c.OutC, c.InC, c.K, seed++);
                var weight = tensors["conv.weight"].Data;
                var bias = tensors["conv.bias"].Data;
                var conv = new Conv1d(tensors, "conv", c.Dil, padding);
                var x = RandomArray(c.InC * c.Frames, seed++);

                var expected = new float[c.OutC * c.Frames];
                for (int o = 0; o < c.OutC; o++)
                {
                    for (int t = 0; t < c.Frames; t++)
                    {
                        float sum = bias[o];
                        for (int k = 0; k < c.K; k++)
                        {
                            int srcT = t - padding + k * c.Dil;
                            if ((uint)srcT >= (uint)c.Frames) continue;
                            for (int ic = 0; ic < c.InC; ic++)
                            {
                                float v = x[ic * c.Frames + srcT];
                                if (c.Leaky != 0f && v < 0f) v *= c.Leaky;
                                sum += v * weight[(o * c.InC + ic) * c.K + k];
                            }
                        }
                        expected[o * c.Frames + t] = sum;
                    }
                }

                var actual = conv.Forward(x, c.Frames, c.Leaky);
                AssertClose(expected, actual);

                // ForwardInto (overwrite and accumulate)
                var intoOverwrite = new float[expected.Length];
                conv.ForwardInto(x, c.Frames, c.Leaky, intoOverwrite, accumulate: false);
                AssertClose(expected, intoOverwrite);

                var initial = RandomArray(expected.Length, seed++);
                var intoAccum = (float[])initial.Clone();
                conv.ForwardInto(x, c.Frames, c.Leaky, intoAccum, accumulate: true);
                var expectedAccum = new float[expected.Length];
                for (int i = 0; i < expected.Length; i++) expectedAccum[i] = initial[i] + expected[i];
                AssertClose(expectedAccum, intoAccum);

                // ForwardTimeMajor when supported (k=1 or packed taps)
                if (conv.SupportsTimeMajor && c.Leaky == 0f)
                {
                    var xTM = new float[c.Frames * c.InC];
                    for (int t = 0; t < c.Frames; t++)
                        for (int ic = 0; ic < c.InC; ic++)
                            xTM[t * c.InC + ic] = x[ic * c.Frames + t];
                    var yTM = new float[c.Frames * c.OutC];
                    conv.ForwardTimeMajor(xTM, c.Frames, yTM);
                    var yCM = new float[c.OutC * c.Frames];
                    for (int o = 0; o < c.OutC; o++)
                        for (int t = 0; t < c.Frames; t++)
                            yCM[o * c.Frames + t] = yTM[t * c.OutC + o];
                    AssertClose(expected, yCM);
                }
            }
        }

        [Fact]
        public void Layers_ConvTranspose1d_ForwardAndForwardInto_MatchNaiveReference()
        {
            var cases = new[]
            {
                (InC: 16, OutC: 8, K: 4, Stride: 2, Pad: 1, Frames: 11),
                (InC: 16, OutC: 16, K: 12, Stride: 6, Pad: 3, Frames: 7),
                (InC: 8, OutC: 5, K: 5, Stride: 2, Pad: 1, Frames: 9),
            };

            int seed = 400;
            foreach (var c in cases)
            {
                var tensors = SyntheticSafetensorsBuilder.MakeConvTranspose1dTensors(c.InC, c.OutC, c.K, seed++);
                var weight = tensors["deconv.weight"].Data;
                var bias = tensors["deconv.bias"].Data;
                var deconv = new ConvTranspose1d(tensors, "deconv", c.Stride, c.Pad);
                var x = RandomArray(c.InC * c.Frames, seed++);
                int outFrames = (c.Frames - 1) * c.Stride - 2 * c.Pad + c.K;

                var expected = new float[c.OutC * outFrames];
                for (int o = 0; o < c.OutC; o++)
                    for (int t = 0; t < outFrames; t++) expected[o * outFrames + t] = bias[o];
                for (int ic = 0; ic < c.InC; ic++)
                    for (int t = 0; t < c.Frames; t++)
                        for (int k = 0; k < c.K; k++)
                        {
                            int outT = t * c.Stride - c.Pad + k;
                            if ((uint)outT >= (uint)outFrames) continue;
                            float xv = x[ic * c.Frames + t];
                            for (int o = 0; o < c.OutC; o++)
                                expected[o * outFrames + outT] += xv * weight[(ic * c.OutC + o) * c.K + k];
                        }

                var actual = deconv.Forward(x, c.Frames);
                AssertClose(expected, actual);

                var into = new float[expected.Length];
                deconv.ForwardInto(x, c.Frames, into);
                AssertClose(expected, into);
            }
        }
    }
}

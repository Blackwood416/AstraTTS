using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AstraTTS.Core.Frontend.BERT;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Native RoBERTa encoder is called concurrently outside the frontend lock in TtsEngineV2.
    /// Verify that concurrent ExtractPrepared calls are deterministic and match the serial baseline.
    /// </summary>
    public class BertConcurrencyTests
    {
        private static readonly string ProjectDir =
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        private static string? ResolveSharedDir()
        {
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR");
            if (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env)) return env;
            string fallback = Path.Combine(ProjectDir, "resources", "shared");
            return Directory.Exists(fallback) ? fallback : null;
        }

        [SkippableFact]
        public void NativeBert_ConcurrentExtractPrepared_MatchesSerialBaseline()
        {
            string? shared = ResolveSharedDir();
            string weights = shared == null ? "" : Path.Combine(shared, "v1_extra", "bert", "bert.safetensors");
            string tokenizer = shared == null ? "" : Path.Combine(shared, "v1_extra", "bert", "tokenizer", "tokenizer.json");
            Skip.If(shared == null || !File.Exists(weights) || !File.Exists(tokenizer), "shared BERT resources unavailable");

            var native = SafetensorsBertEncoder.Load(weights);
            var extractor = new RobertaFeatureExtractor("unused.onnx", tokenizer, null, native);
            try
            {
                var input = extractor.Prepare("今天天气不错我们一起去公园散步吧", new[] { 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 });
                var baseline = extractor.ExtractPrepared(input, 0);
                var baselineBytes = new byte[baseline.Length * sizeof(float)];
                Buffer.BlockCopy(baseline, 0, baselineBytes, 0, baselineBytes.Length);

                var results = new float[4][,];
                Parallel.For(0, 4, i =>
                {
                    results[i] = extractor.ExtractPrepared(input, 4);
                });

                foreach (var r in results)
                {
                    Assert.Equal(baseline.GetLength(0), r.GetLength(0));
                    Assert.Equal(baseline.GetLength(1), r.GetLength(1));
                    var bytes = new byte[r.Length * sizeof(float)];
                    Buffer.BlockCopy(r, 0, bytes, 0, bytes.Length);
                    Assert.Equal(baselineBytes, bytes);
                }
            }
            finally
            {
                extractor.Dispose();
            }
        }

        [SkippableFact]
        public void NativeBert_EncodeBatchAndPhoneFeaturesBatch_MatchSingleSequence_IdenticalAndMixedLengths()
        {
            string? shared = ResolveSharedDir();
            string weights = shared == null ? "" : Path.Combine(shared, "v1_extra", "bert", "bert.safetensors");
            string tokenizer = shared == null ? "" : Path.Combine(shared, "v1_extra", "bert", "tokenizer", "tokenizer.json");
            Skip.If(shared == null || !File.Exists(weights) || !File.Exists(tokenizer), "shared BERT resources unavailable");

            var native = SafetensorsBertEncoder.Load(weights);
            using var extractor = new RobertaFeatureExtractor("unused.onnx", tokenizer, null, native);

            var seg1 = extractor.Prepare("你好世界", new[] { 2, 2, 2, 2 });
            var seg2 = extractor.Prepare("今天天气不错我们一起去公园散步吧", Enumerable.Repeat(2, 15).ToArray());
            var seg3 = extractor.Prepare("人工智能语音合成系统", Enumerable.Repeat(2, 10).ToArray());
            var seg4 = extractor.Prepare("早上好", new[] { 2, 2, 2 });

            var mixedPhoneInputs = new[]
            {
                new BertPhoneFeaturesInput(seg1.Ids, seg1.Mask, seg1.Repeats),
                new BertPhoneFeaturesInput(seg2.Ids, seg2.Mask, seg2.Repeats),
                new BertPhoneFeaturesInput(seg3.Ids, seg3.Mask, seg3.Repeats),
                new BertPhoneFeaturesInput(seg4.Ids, seg4.Mask, seg4.Repeats),
            };

            var batchedPhone = native.EncodePhoneFeaturesBatch(mixedPhoneInputs);
            for (int i = 0; i < mixedPhoneInputs.Length; i++)
            {
                var single = native.EncodePhoneFeatures(mixedPhoneInputs[i].InputIds, mixedPhoneInputs[i].AttentionMask, mixedPhoneInputs[i].Repeats);
                Assert.Equal(single.Length, batchedPhone[i].Length);
                float maxDiff = 0f;
                for (int j = 0; j < single.Length; j++)
                    maxDiff = MathF.Max(maxDiff, MathF.Abs(single[j] - batchedPhone[i][j]));
                Assert.True(maxDiff < 1e-5f, $"mixed phone[{i}] maxDiff={maxDiff}");
            }

            var encodeInputs = mixedPhoneInputs
                .Select(x => new BertEncodeInput(x.InputIds, x.AttentionMask, new long[x.InputIds.Length]))
                .ToArray();
            var batchedEncode = native.EncodeBatch(encodeInputs);
            for (int i = 0; i < encodeInputs.Length; i++)
            {
                var single = native.Encode(encodeInputs[i].InputIds, encodeInputs[i].AttentionMask, encodeInputs[i].TokenTypeIds);
                Assert.Equal(single.Length, batchedEncode[i].Length);
                float maxDiff = 0f;
                for (int j = 0; j < single.Length; j++)
                    maxDiff = MathF.Max(maxDiff, MathF.Abs(single[j] - batchedEncode[i][j]));
                Assert.True(maxDiff < 1e-5f, $"mixed encode[{i}] maxDiff={maxDiff}");
            }
        }
    }
}

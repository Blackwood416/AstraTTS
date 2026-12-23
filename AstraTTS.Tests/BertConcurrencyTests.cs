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
    }
}

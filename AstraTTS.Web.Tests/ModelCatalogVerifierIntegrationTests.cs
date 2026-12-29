using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Web.Services;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class ModelCatalogVerifierIntegrationTests
    {
        private sealed record ComponentSpec(
            string Schema,
            string Component,
            int TensorCount,
            (string Name, int[] Shape)[] KeyTensors);

        private static readonly IReadOnlyDictionary<string, ComponentSpec> ComponentSpecs =
            new Dictionary<string, ComponentSpec>(StringComparer.Ordinal)
            {
                ["ssl"] = new(
                    "astratts-ssl-inference-v1",
                    "ssl",
                    210,
                    new[]
                    {
                        ("feature_extractor.conv0.norm.weight", new[] { 512 }),
                        ("feature_extractor.conv0.norm.bias", new[] { 512 }),
                        ("encoder.layer_norm.weight", new[] { 768 }),
                        ("encoder.layer_norm.bias", new[] { 768 }),
                        ("feature_projection.projection.weight", new[] { 512, 768 })
                    }),
                ["bert"] = new(
                    "astratts-bert-inference-v1",
                    "bert",
                    357,
                    new[]
                    {
                        ("embeddings.layer_norm.weight", new[] { 1024 }),
                        ("embeddings.layer_norm.bias", new[] { 1024 }),
                        ("embeddings.position_embeddings.weight", new[] { 512, 1024 }),
                        ("embeddings.token_type_embeddings.weight", new[] { 2, 1024 }),
                        ("embeddings.word_embeddings.weight", new[] { 21128, 1024 })
                    }),
                ["vq_encoder"] = new(
                    "astratts-vq-encoder-inference-v1",
                    "vq_encoder",
                    3,
                    new[]
                    {
                        ("quantizer.codebook", new[] { 768, 1024 }),
                        ("ssl_proj.weight", new[] { 768, 768, 2 }),
                        ("ssl_proj.bias", new[] { 768 })
                    }),
                ["gpt_encoder"] = new(
                    "astratts-gpt-encoder-inference-v1",
                    "gpt_encoder",
                    296,
                    new[]
                    {
                        ("position_table", new[] { 4000, 512 }),
                        ("audio_embedding", new[] { 1025, 512 }),
                        ("audio_alpha", new[] { 1 }),
                        ("predict.weight", new[] { 512, 1025 }),
                        ("bert_proj.weight", new[] { 1024, 512 }),
                        ("bert_proj.bias", new[] { 512 })
                    }),
                ["gpt_step"] = new(
                    "astratts-gpt-step-f32-inference-v1",
                    "gpt_step",
                    292,
                    new[]
                    {
                        ("position_table", new[] { 4000, 512 }),
                        ("audio_embedding", new[] { 1025, 512 }),
                        ("audio_alpha", new[] { 1 }),
                        ("predict.weight", new[] { 1025, 512 })
                    }),
                ["sovits"] = new(
                    "astratts-sovits-v2-inference-v1",
                    "sovits",
                    543,
                    new[]
                    {
                        ("dec.conv_pre.weight", new[] { 768, 192, 7 }),
                        ("dec.conv_post.weight", new[] { 1, 24, 7 }),
                        ("enc_p.ssl_proj.weight", new[] { 192, 768, 1 }),
                        ("quantizer.vq.layers.0._codebook.embed", new[] { 1024, 768 })
                    }),
                ["v5_frontend"] = new(
                    "astratts-v5-frontend-inference-v1",
                    "v5_frontend",
                    3,
                    new[]
                    {
                        ("spec_window", new[] { 2048 }),
                        ("mel_window", new[] { 1280 }),
                        ("mel_filter", new[] { 100, 641 })
                    }),
                ["cfm_cond"] = new(
                    "astratts-cfm-cond-inference-v1",
                    "cfm_cond",
                    43,
                    new[]
                    {
                        ("pos_embed", new[] { 4096, 512 }),
                        ("input_embed.proj.weight", new[] { 1024, 712 }),
                        ("input_embed.proj.bias", new[] { 1024 })
                    }),
                ["cfm_step"] = new(
                    "astratts-cfm-step-inference-v1",
                    "cfm_step",
                    323,
                    new[]
                    {
                        ("time_freq", new[] { 128 }),
                        ("rope_freq", new[] { 32 }),
                        ("input_embed.proj.weight", new[] { 100, 1024 }),
                        ("proj_out.weight", new[] { 1024, 100 }),
                        ("proj_out.bias", new[] { 100 }),
                        ("time_mlp.0.weight", new[] { 1024, 256 })
                    }),
                ["v5_encp"] = new(
                    "astratts-v5-encp-inference-v1",
                    "v5_encp",
                    292,
                    new[]
                    {
                        ("enc_p.ssl_proj.weight", new[] { 192, 768, 1 }),
                        ("enc_p.ssl_proj.bias", new[] { 192 }),
                        ("bridge.0.weight", new[] { 512, 192, 1 }),
                        ("quantizer.vq.layers.0._codebook.embed", new[] { 1024, 768 })
                    }),
                ["vocoder"] = new(
                    "astratts-v5-vocoder-inference-v1",
                    "vocoder_48k",
                    194,
                    new[]
                    {
                        ("conv_pre.weight", new[] { 512, 100, 7 }),
                        ("conv_post.weight", new[] { 1, 16, 7 }),
                        ("conv_pre.bias", new[] { 512 }),
                        ("conv_post.bias", new[] { 1 })
                    })
            };

        private static readonly string[] V2Components = { "ssl", "vq_encoder", "gpt_encoder", "gpt_step", "sovits" };
        private static readonly string[] V5Components =
            { "ssl", "vq_encoder", "gpt_encoder", "gpt_step", "v5_frontend", "cfm_cond", "cfm_step", "v5_encp", "vocoder" };

        private static string FindRepoRoot()
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir != null)
            {
                if (File.Exists(Path.Combine(dir.FullName, "AstraTTS.sln")))
                    return dir.FullName;
                dir = dir.Parent;
            }

            throw new InvalidOperationException("Could not locate repository root containing AstraTTS.sln.");
        }

        private static void WriteSyntheticSafetensors(string path, string component)
        {
            var spec = ComponentSpecs[component];
            var header = new Dictionary<string, object>
            {
                ["__metadata__"] = new Dictionary<string, string>
                {
                    ["schema"] = spec.Schema,
                    ["component"] = spec.Component,
                    ["format"] = "test",
                    ["source_sha256"] = new string('0', 64)
                }
            };

            long offset = 0;
            foreach (var (name, shape) in spec.KeyTensors)
            {
                long elems = 1;
                foreach (var dim in shape) elems *= dim;
                long nbytes = elems * 4L;
                header[name] = new Dictionary<string, object>
                {
                    ["dtype"] = "F32",
                    ["shape"] = shape,
                    ["data_offsets"] = new[] { offset, offset + nbytes }
                };
                offset += nbytes;
            }

            int filler = 0;
            while (header.Count - 1 < spec.TensorCount)
            {
                header[$"filler.{filler++}"] = new Dictionary<string, object>
                {
                    ["dtype"] = "F32",
                    ["shape"] = new[] { 0 },
                    ["data_offsets"] = new[] { offset, offset }
                };
            }

            var rawHeader = JsonSerializer.SerializeToUtf8Bytes(header);
            int pad = (8 - (rawHeader.Length % 8)) % 8;
            var paddedHeader = new byte[rawHeader.Length + pad];
            Buffer.BlockCopy(rawHeader, 0, paddedHeader, 0, rawHeader.Length);
            for (int i = rawHeader.Length; i < paddedHeader.Length; i++)
                paddedHeader[i] = (byte)' ';

            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            var lenPrefix = new byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)paddedHeader.Length);

            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
            fs.Write(lenPrefix, 0, lenPrefix.Length);
            fs.Write(paddedHeader, 0, paddedHeader.Length);
            fs.SetLength(8L + paddedHeader.Length + offset);
        }

        private static void WriteSyntheticSvEmb(string path, int elements = 20480)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            var headerText = $"{{'descr': '<f4', 'fortran_order': False, 'shape': (1, {elements}), }}\n";
            var headerBytes = Encoding.Latin1.GetBytes(headerText);
            var magic = new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 0x01, 0x00 };
            var headerLen = new byte[2];
            BinaryPrimitives.WriteUInt16LittleEndian(headerLen, (ushort)headerBytes.Length);

            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
            fs.Write(magic, 0, magic.Length);
            fs.Write(headerLen, 0, headerLen.Length);
            fs.Write(headerBytes, 0, headerBytes.Length);
            fs.SetLength(magic.Length + headerLen.Length + headerBytes.Length + (elements * 4L));
        }

        private sealed class TempVerifierWorkspace : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string ConverterDir { get; }
            public TTSConfig Config { get; }

            public TempVerifierWorkspace(bool createSharedBert = true)
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-verifier-int-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                ConverterDir = Path.Combine(Root, "tools", "converter");
                Directory.CreateDirectory(ResourcesDir);
                Directory.CreateDirectory(ConverterDir);

                var realVerifier = Path.Combine(FindRepoRoot(), "tools", "converter", "verify_model_dir.py");
                File.Copy(realVerifier, Path.Combine(ConverterDir, "verify_model_dir.py"), overwrite: true);

                if (createSharedBert)
                {
                    var sharedBertPath = Path.Combine(ResourcesDir, "shared", "v1_extra", "bert", "bert.safetensors");
                    WriteSyntheticSafetensors(sharedBertPath, "bert");
                }

                // Leave ConverterPython null so ModelCatalogService.TryResolveVerifierPython resolves
                // Python from PATH on Linux, Windows, and macOS without hardcoded interpreter paths.
                Config = new TTSConfig { ResourcesDir = ResourcesDir };
            }

            public string CreateValidV2Model(string id, bool includeLocalBert = false)
            {
                var dir = Path.Combine(ResourcesDir, "models_v2", id);
                Directory.CreateDirectory(dir);
                File.WriteAllText(
                    Path.Combine(dir, "config.json"),
                    """{"data":{"sampling_rate":32000},"model":{"version":"v2ProPlus"}}""");
                foreach (var comp in V2Components)
                    WriteSyntheticSafetensors(Path.Combine(dir, comp + ".safetensors"), comp);
                if (includeLocalBert)
                    WriteSyntheticSafetensors(Path.Combine(dir, "bert.safetensors"), "bert");
                WriteSyntheticSvEmb(Path.Combine(dir, "sv_emb.npy"));
                return dir;
            }

            public string CreateValidV5Model(string id, string version = "v5dev", bool includeLocalBert = false)
            {
                var dir = Path.Combine(ResourcesDir, "models_v2", id);
                Directory.CreateDirectory(dir);
                var sampleSteps = version == "v5turbo" ? 4 : 32;
                var cfgRate = version == "v5turbo" ? 0.0 : 1.30;
                var config = new
                {
                    data = new { sampling_rate = 32000 },
                    model = new { version },
                    export_options = new { sample_steps = sampleSteps, cfg_rate = cfgRate },
                    v5 = new
                    {
                        output_sampling_rate = 48000,
                        refer_sampling_rate = 32000,
                        mel_channels = 100,
                        vocoder_upsample = 480,
                        spec_min = -12.0,
                        spec_max = 2.0
                    }
                };
                File.WriteAllText(Path.Combine(dir, "config.json"), JsonSerializer.Serialize(config));
                foreach (var comp in V5Components)
                    WriteSyntheticSafetensors(Path.Combine(dir, comp + ".safetensors"), comp);
                if (includeLocalBert)
                    WriteSyntheticSafetensors(Path.Combine(dir, "bert.safetensors"), "bert");
                return dir;
            }

            public void Dispose()
            {
                try { Directory.Delete(Root, recursive: true); } catch { /* ignore cleanup error */ }
            }
        }

        [Fact]
        public async Task GetCatalogAsync_WithRealPythonVerifier_ValidatesValidAndInvalidV2AndV5Directories()
        {
            using var workspace = new TempVerifierWorkspace(createSharedBert: true);
            Assert.True(
                ModelCatalogService.TryResolveVerifierPython(workspace.ConverterDir, null, out _, out var pyError),
                pyError ?? "Python interpreter must be resolvable via ModelCatalogService.TryResolveVerifierPython.");

            workspace.CreateValidV2Model("a_valid_v2");
            workspace.CreateValidV5Model("b_valid_v5dev", version: "v5dev");

            var invalidV2Dir = workspace.CreateValidV2Model("c_invalid_v2");
            File.WriteAllBytes(Path.Combine(invalidV2Dir, "sovits.safetensors"), Encoding.UTF8.GetBytes("corrupted-header"));
            File.Delete(Path.Combine(invalidV2Dir, "sv_emb.npy"));

            var invalidV5Dir = workspace.CreateValidV5Model("d_invalid_v5", version: "v5dev");
            File.Delete(Path.Combine(invalidV5Dir, "cfm_step.safetensors"));
            File.WriteAllText(
                Path.Combine(invalidV5Dir, "config.json"),
                """{"data":{"sampling_rate":32000},"model":{"version":"v5dev"},"export_options":{"sample_steps":0,"cfg_rate":-1.0},"v5":{"output_sampling_rate":44100}}""");

            // No mock verifier delegate: RunVerifierProcessAsync executes real tools/converter/verify_model_dir.py --json.
            var service = new ModelCatalogService(
                workspace.Config,
                NullLogger.Instance,
                cache: new ModelCatalogCache());

            var catalog = await service.GetCatalogAsync(refresh: true, CancellationToken.None);

            Assert.True(catalog.VerifierAvailable, catalog.VerifierError);
            Assert.Null(catalog.VerifierError);
            Assert.Equal(4, catalog.Count);

            var validV2 = catalog.Models.Single(m => m.Id == "a_valid_v2");
            Assert.Equal("v2", validV2.Format);
            Assert.Equal("models_v2", validV2.Source);
            Assert.True(validV2.ValidationAvailable, validV2.ValidationError);
            Assert.Null(validV2.ValidationError);
            Assert.True(validV2.Valid, string.Join("; ", validV2.Errors));
            Assert.Equal(0, validV2.ErrorCount);
            Assert.Equal("config", validV2.Files["config.json"].Kind);
            Assert.True(validV2.Files["sovits.safetensors"].Exists);
            Assert.Equal("safetensors", validV2.Files["sovits.safetensors"].Kind);
            Assert.True(validV2.Files["bert.safetensors"].Shared);
            Assert.True(validV2.Files["sv_emb.npy"].Exists);
            Assert.Equal("npy", validV2.Files["sv_emb.npy"].Kind);

            var validV5 = catalog.Models.Single(m => m.Id == "b_valid_v5dev");
            Assert.Equal("v5", validV5.Format);
            Assert.True(validV5.ValidationAvailable, validV5.ValidationError);
            Assert.Null(validV5.ValidationError);
            Assert.True(validV5.Valid, string.Join("; ", validV5.Errors));
            Assert.Equal(0, validV5.ErrorCount);
            Assert.True(validV5.Files["cfm_step.safetensors"].Exists);
            Assert.True(validV5.Files["vocoder.safetensors"].Exists);
            Assert.True(validV5.Files["bert.safetensors"].Shared);
            Assert.True(validV5.Files["sv_emb.npy"].Optional);
            Assert.False(validV5.Files["sv_emb.npy"].Exists);

            var invalidV2 = catalog.Models.Single(m => m.Id == "c_invalid_v2");
            Assert.Equal("v2", invalidV2.Format);
            Assert.True(invalidV2.ValidationAvailable, invalidV2.ValidationError);
            Assert.False(invalidV2.Valid);
            Assert.True(invalidV2.ErrorCount >= 2);
            Assert.True(invalidV2.Files["sovits.safetensors"].ErrorCount > 0);
            Assert.False(invalidV2.Files["sv_emb.npy"].Exists);
            Assert.True(invalidV2.Files["sv_emb.npy"].ErrorCount > 0);
            Assert.Contains(invalidV2.Errors, e => e.Contains("sovits.safetensors", StringComparison.Ordinal));
            Assert.Contains(invalidV2.Errors, e => e.Contains("sv_emb.npy", StringComparison.Ordinal));
            Assert.DoesNotContain(
                workspace.Root,
                string.Join("|", invalidV2.Errors.Concat(invalidV2.Warnings)),
                StringComparison.OrdinalIgnoreCase);

            var invalidV5 = catalog.Models.Single(m => m.Id == "d_invalid_v5");
            Assert.Equal("v5", invalidV5.Format);
            Assert.True(invalidV5.ValidationAvailable, invalidV5.ValidationError);
            Assert.False(invalidV5.Valid);
            Assert.True(invalidV5.ErrorCount >= 3);
            Assert.False(invalidV5.Files["cfm_step.safetensors"].Exists);
            Assert.True(invalidV5.Files["cfm_step.safetensors"].ErrorCount > 0);
            Assert.True(invalidV5.Files["config.json"].ErrorCount > 0);
            Assert.Contains(invalidV5.Errors, e => e.Contains("cfm_step.safetensors", StringComparison.Ordinal));
            Assert.Contains(invalidV5.Errors, e => e.Contains("v5.output_sampling_rate", StringComparison.Ordinal));
            Assert.DoesNotContain(
                workspace.Root,
                string.Join("|", invalidV5.Errors.Concat(invalidV5.Warnings)),
                StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task GetModelAsync_WithRealPythonVerifier_ValidatesSingleV5TurboWithLocalBert()
        {
            using var workspace = new TempVerifierWorkspace(createSharedBert: false);
            workspace.CreateValidV5Model("local_v5turbo", version: "v5turbo", includeLocalBert: true);

            var service = new ModelCatalogService(
                workspace.Config,
                NullLogger.Instance,
                cache: new ModelCatalogCache());

            var entry = await service.GetModelAsync("local_v5turbo", refresh: true, CancellationToken.None);

            Assert.NotNull(entry);
            Assert.Equal("v5", entry!.Format);
            Assert.True(entry.ValidationAvailable, entry.ValidationError);
            Assert.True(entry.Valid, string.Join("; ", entry.Errors));
            Assert.True(entry.Files["bert.safetensors"].Exists);
            Assert.False(entry.Files["bert.safetensors"].Shared);
            Assert.True(entry.Files["bert.safetensors"].Size > 0);
        }
    }
}

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using AstraTTS.Inference;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Writes valid, compact, deterministic synthetic safetensors fixtures for AstraTTS.Inference
    /// model loaders without downloading external weights. Repeated large tensors share overlapping
    /// slices of a bounded deterministic backing buffer so disk footprint stays small while every
    /// tensor still reads distinct finite values through <see cref="SafeTensorFile"/>.
    /// </summary>
    internal sealed class SyntheticSafetensorsBuilder
    {
        private readonly string _schema;
        private readonly string _component;
        private readonly List<(string Name, string Dtype, int[] Shape, long ByteCount, float[]? ExplicitF32)> _specs = new();

        public SyntheticSafetensorsBuilder(string schema, string component)
        {
            _schema = schema;
            _component = component;
        }

        public SyntheticSafetensorsBuilder AddF32(string name, params int[] shape)
        {
            long count = ElementCount(shape);
            _specs.Add((name, "F32", shape, checked(count * sizeof(float)), null));
            return this;
        }

        public SyntheticSafetensorsBuilder AddF32Values(string name, int[] shape, float[] values)
        {
            long count = ElementCount(shape);
            if (values.Length != count)
                throw new ArgumentException($"{name}: expected {count} values, got {values.Length}");
            _specs.Add((name, "F32", shape, checked(count * sizeof(float)), values));
            return this;
        }

        public SyntheticSafetensorsBuilder AddI8(string name, params int[] shape)
        {
            long count = ElementCount(shape);
            _specs.Add((name, "I8", shape, count, null));
            return this;
        }

        public SyntheticSafetensorsBuilder AddConv1d(string prefix, int outChannels, int inChannels, int kernel)
        {
            AddF32(prefix + ".weight", outChannels, inChannels, kernel);
            AddF32(prefix + ".bias", outChannels);
            return this;
        }

        public SyntheticSafetensorsBuilder AddConvTranspose1d(string prefix, int inChannels, int outChannels, int kernel)
        {
            AddF32(prefix + ".weight", inChannels, outChannels, kernel);
            AddF32(prefix + ".bias", outChannels);
            return this;
        }

        public void WriteToFile(string path, int seed = 42, float f32Scale = 0.02f)
        {
            long maxSharedF32Bytes = 0;
            long maxSharedI8Bytes = 0;
            long explicitBytes = 0;

            foreach (var s in _specs)
            {
                if (s.ExplicitF32 != null)
                    explicitBytes = checked(explicitBytes + s.ByteCount);
                else if (s.Dtype == "F32")
                    maxSharedF32Bytes = Math.Max(maxSharedF32Bytes, s.ByteCount);
                else
                    maxSharedI8Bytes = Math.Max(maxSharedI8Bytes, s.ByteCount);
            }

            // Add small extra headroom so tensors of the same size can start at different offsets.
            const long f32Headroom = 4096; // 1024 floats
            const long i8Headroom = 1024;  // 1024 sbytes

            long f32RegionOffset = 0;
            long f32RegionLen = maxSharedF32Bytes > 0 ? checked(maxSharedF32Bytes + f32Headroom) : 0;
            long i8RegionOffset = f32RegionLen;
            long i8RegionLen = maxSharedI8Bytes > 0 ? checked(maxSharedI8Bytes + i8Headroom) : 0;
            long explicitCursor = checked(i8RegionOffset + i8RegionLen);

            var explicitBlobs = new List<byte[]>();
            var header = new Dictionary<string, object>(_specs.Count + 1, StringComparer.Ordinal)
            {
                ["__metadata__"] = new Dictionary<string, string>
                {
                    ["schema"] = _schema,
                    ["component"] = _component,
                },
            };

            int f32Idx = 0;
            int i8Idx = 0;
            foreach (var s in _specs)
            {
                long start;
                long end;
                if (s.ExplicitF32 != null)
                {
                    start = explicitCursor;
                    end = checked(start + s.ByteCount);
                    explicitCursor = end;
                    var bytes = new byte[s.ByteCount];
                    Buffer.BlockCopy(s.ExplicitF32, 0, bytes, 0, bytes.Length);
                    explicitBlobs.Add(bytes);
                }
                else if (s.Dtype == "F32")
                {
                    long shift = ((long)(f32Idx++ * 17) % (f32Headroom / sizeof(float))) * sizeof(float);
                    start = checked(f32RegionOffset + shift);
                    end = checked(start + s.ByteCount);
                }
                else
                {
                    long shift = (long)(i8Idx++ * 13) % i8Headroom;
                    start = checked(i8RegionOffset + shift);
                    end = checked(start + s.ByteCount);
                }

                header[s.Name] = new
                {
                    dtype = s.Dtype,
                    shape = s.Shape,
                    data_offsets = new[] { start, end },
                };
            }

            byte[] headerBytes = JsonSerializer.SerializeToUtf8Bytes(header);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 65536);

            Span<byte> lenBuf = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
            fs.Write(lenBuf);
            fs.Write(headerBytes);

            var rng = new Random(seed);
            if (f32RegionLen > 0)
                WritePatternF32(fs, f32RegionLen / sizeof(float), rng, f32Scale);
            if (i8RegionLen > 0)
                WritePatternI8(fs, i8RegionLen, rng);
            foreach (var blob in explicitBlobs)
                fs.Write(blob);
        }

        private static void WritePatternF32(FileStream fs, long floatCount, Random rng, float scale)
        {
            const int chunkFloats = 16384;
            var floats = new float[chunkFloats];
            var bytes = new byte[chunkFloats * sizeof(float)];
            long remaining = floatCount;
            while (remaining > 0)
            {
                int n = (int)Math.Min(chunkFloats, remaining);
                for (int i = 0; i < n; i++)
                    floats[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
                Buffer.BlockCopy(floats, 0, bytes, 0, n * sizeof(float));
                fs.Write(bytes, 0, n * sizeof(float));
                remaining -= n;
            }
        }

        private static void WritePatternI8(FileStream fs, long byteCount, Random rng)
        {
            const int chunkBytes = 16384;
            var bytes = new byte[chunkBytes];
            long remaining = byteCount;
            while (remaining > 0)
            {
                int n = (int)Math.Min(chunkBytes, remaining);
                for (int i = 0; i < n; i++)
                    bytes[i] = unchecked((byte)(sbyte)rng.Next(-32, 33));
                fs.Write(bytes, 0, n);
                remaining -= n;
            }
        }

        private static long ElementCount(int[] shape)
        {
            long count = 1;
            foreach (int dim in shape) count = checked(count * dim);
            return count;
        }

        // ============================================================
        // Fixture builders for AstraTTS.Inference models
        // ============================================================

        public static string WriteGptStep(string dir, int seed = 101)
        {
            string path = Path.Combine(dir, "gpt_step_i8.safetensors");
            var b = new SyntheticSafetensorsBuilder("astratts-gpt-step-inference-v1", "gpt_step");
            b.AddF32("position_table", 4000, 512);
            b.AddF32Values("audio_alpha", new[] { 1 }, new[] { 0.5f });
            b.AddF32("audio_embedding", 1025, 512);
            b.AddI8("predict.weight", 1025, 512);
            b.AddF32("predict.scale", 1025);
            for (int n = 0; n < 24; n++)
            {
                string p = $"layers.{n}.";
                b.AddI8(p + "in_proj.weight", 1536, 512).AddF32(p + "in_proj.scale", 1536).AddF32(p + "in_proj.bias", 1536);
                b.AddI8(p + "out_proj.weight", 512, 512).AddF32(p + "out_proj.scale", 512).AddF32(p + "out_proj.bias", 512);
                b.AddI8(p + "linear1.weight", 2048, 512).AddF32(p + "linear1.scale", 2048).AddF32(p + "linear1.bias", 2048);
                b.AddI8(p + "linear2.weight", 512, 2048).AddF32(p + "linear2.scale", 512).AddF32(p + "linear2.bias", 512);
                b.AddF32(p + "norm1.weight", 512).AddF32(p + "norm1.bias", 512);
                b.AddF32(p + "norm2.weight", 512).AddF32(p + "norm2.bias", 512);
            }
            b.WriteToFile(path, seed, f32Scale: 0.01f);
            return path;
        }

        public static string WriteGptStepF32(string dir, int seed = 102)
        {
            string path = Path.Combine(dir, "gpt_step_f32.safetensors");
            var b = new SyntheticSafetensorsBuilder("astratts-gpt-step-f32-inference-v1", "gpt_step");
            b.AddF32("position_table", 4000, 512);
            b.AddF32Values("audio_alpha", new[] { 1 }, new[] { 0.5f });
            b.AddF32("audio_embedding", 1025, 512);
            b.AddF32("predict.weight", 1025, 512);
            for (int n = 0; n < 24; n++)
            {
                string p = $"layers.{n}.";
                b.AddF32(p + "in_proj.weight", 1536, 512).AddF32(p + "in_proj.bias", 1536);
                b.AddF32(p + "out_proj.weight", 512, 512).AddF32(p + "out_proj.bias", 512);
                b.AddF32(p + "linear1.weight", 2048, 512).AddF32(p + "linear1.bias", 2048);
                b.AddF32(p + "linear2.weight", 512, 2048).AddF32(p + "linear2.bias", 512);
                b.AddF32(p + "norm1.weight", 512).AddF32(p + "norm1.bias", 512);
                b.AddF32(p + "norm2.weight", 512).AddF32(p + "norm2.bias", 512);
            }
            b.WriteToFile(path, seed, f32Scale: 0.01f);
            return path;
        }

        public static string WriteV5CfmStep(string dir, int seed = 103)
        {
            string path = Path.Combine(dir, "cfm_step.safetensors");
            var b = new SyntheticSafetensorsBuilder("astratts-cfm-step-inference-v1", "cfm_step");
            b.AddF32("time_freq", 128);
            b.AddF32("rope_freq", 32);
            b.AddF32("time_mlp.0.weight", 1024, 256).AddF32("time_mlp.0.bias", 1024);
            b.AddF32("time_mlp.2.weight", 1024, 1024).AddF32("time_mlp.2.bias", 1024);
            b.AddF32("input_embed.proj.weight", 100, 1024);
            b.AddF32("conv_pos.0.weight", 1024, 64, 31).AddF32("conv_pos.0.bias", 1024);
            b.AddF32("conv_pos.2.weight", 1024, 64, 31).AddF32("conv_pos.2.bias", 1024);
            b.AddF32("norm_out.linear.weight", 2048, 1024).AddF32("norm_out.linear.bias", 2048);
            b.AddF32("proj_out.weight", 1024, 100).AddF32("proj_out.bias", 100);
            for (int n = 0; n < 22; n++)
            {
                string p = $"blocks.{n}.";
                b.AddF32(p + "attn_norm.weight", 6144, 1024).AddF32(p + "attn_norm.bias", 6144);
                b.AddF32(p + "to_q.weight", 1024, 1024).AddF32(p + "to_q.bias", 1024);
                b.AddF32(p + "to_k.weight", 1024, 1024).AddF32(p + "to_k.bias", 1024);
                b.AddF32(p + "to_v.weight", 1024, 1024).AddF32(p + "to_v.bias", 1024);
                b.AddF32(p + "to_out.weight", 1024, 1024).AddF32(p + "to_out.bias", 1024);
                b.AddF32(p + "ff1.weight", 1024, 2048).AddF32(p + "ff1.bias", 2048);
                b.AddF32(p + "ff2.weight", 2048, 1024).AddF32(p + "ff2.bias", 1024);
            }
            b.WriteToFile(path, seed, f32Scale: 0.005f);
            return path;
        }

        public static string WriteBertEncoder(string dir, int seed = 104)
        {
            string path = Path.Combine(dir, "bert.safetensors");
            var b = new SyntheticSafetensorsBuilder("astratts-bert-inference-v1", "bert");
            b.AddF32("embeddings.word_embeddings.weight", 21128, 1024);
            b.AddF32("embeddings.position_embeddings.weight", 512, 1024);
            b.AddF32("embeddings.token_type_embeddings.weight", 2, 1024);
            b.AddF32("embeddings.layer_norm.weight", 1024).AddF32("embeddings.layer_norm.bias", 1024);
            for (int n = 0; n < 22; n++)
            {
                string p = $"encoder.layer.{n}.";
                b.AddF32(p + "attention.self.query.weight", 1024, 1024).AddF32(p + "attention.self.query.bias", 1024);
                b.AddF32(p + "attention.self.key.weight", 1024, 1024).AddF32(p + "attention.self.key.bias", 1024);
                b.AddF32(p + "attention.self.value.weight", 1024, 1024).AddF32(p + "attention.self.value.bias", 1024);
                b.AddF32(p + "attention.output.dense.weight", 1024, 1024).AddF32(p + "attention.output.dense.bias", 1024);
                b.AddF32(p + "attention.output.layer_norm.weight", 1024).AddF32(p + "attention.output.layer_norm.bias", 1024);
                b.AddF32(p + "intermediate.dense.weight", 1024, 4096).AddF32(p + "intermediate.dense.bias", 4096);
                b.AddF32(p + "output.dense.weight", 4096, 1024).AddF32(p + "output.dense.bias", 1024);
                b.AddF32(p + "output.layer_norm.weight", 1024).AddF32(p + "output.layer_norm.bias", 1024);
            }
            b.WriteToFile(path, seed, f32Scale: 0.005f);
            return path;
        }

        public static string WriteV5Vocoder(string dir, int seed = 105)
        {
            string path = Path.Combine(dir, "vocoder.safetensors");
            var b = new SyntheticSafetensorsBuilder("astratts-v5-vocoder-inference-v1", "vocoder_48k");
            b.AddConv1d("conv_pre", 512, 100, 7);
            int[] upKernels = [20, 12, 4, 4, 4];
            for (int stage = 0; stage < 5; stage++)
            {
                int inC = 512 >> stage;
                int outC = 512 >> (stage + 1);
                b.AddConvTranspose1d($"ups.{stage}", inC, outC, upKernels[stage]);
                for (int branch = 0; branch < 3; branch++)
                {
                    string rp = $"resblocks.{stage * 3 + branch}";
                    for (int i = 0; i < 3; i++)
                    {
                        b.AddConv1d($"{rp}.convs1.{i}", outC, outC, 3);
                        b.AddConv1d($"{rp}.convs2.{i}", outC, outC, 3);
                    }
                }
            }
            b.AddConv1d("conv_post", 1, 16, 7);
            b.WriteToFile(path, seed, f32Scale: 0.01f);
            return path;
        }

        public static string WriteV5Encp(string dir, int seed = 106)
        {
            string path = Path.Combine(dir, "v5_encp.safetensors");
            var b = new SyntheticSafetensorsBuilder("astratts-v5-encp-inference-v1", "v5_encp");
            AddSharedEncpAndRefEnc(b, refStyleOutDim: 512);
            b.AddConv1d("bridge.0", 512, 192, 1);
            b.AddConv1d("wns1.pre", 512, 512, 1);
            b.AddConv1d("wns1.enc.cond_layer", 8192, 512, 1);
            for (int i = 0; i < 8; i++)
            {
                b.AddConv1d($"wns1.enc.in_layers.{i}", 1024, 512, 5);
                b.AddConv1d($"wns1.enc.res_skip_layers.{i}", i < 7 ? 1024 : 512, 512, 1);
            }
            b.AddConv1d("wns1.proj", 512, 512, 1);
            b.WriteToFile(path, seed, f32Scale: 0.01f);
            return path;
        }

        public static string WriteSovits(string dir, int seed = 107)
        {
            string path = Path.Combine(dir, "sovits.safetensors");
            var b = new SyntheticSafetensorsBuilder("astratts-sovits-v2-inference-v1", "sovits");
            AddSharedEncpAndRefEnc(b, refStyleOutDim: 1024);

            b.AddF32("sv_emb.weight", 1024, 20480).AddF32("sv_emb.bias", 1024);
            b.AddF32("prelu.weight", 1024, 1);
            b.AddF32("ge_to512.weight", 1024, 512).AddF32("ge_to512.bias", 512);
            b.AddConv1d("enc_p.proj", 384, 192, 1);

            for (int f = 0; f < 4; f++)
            {
                string p = $"flow.flows.{f * 2}";
                b.AddConv1d(p + ".pre", 192, 96, 1);
                b.AddConv1d(p + ".post", 96, 192, 1);
                b.AddConv1d(p + ".enc.cond_layer", 1536, 1024, 1);
                for (int i = 0; i < 4; i++)
                {
                    b.AddConv1d($"{p}.enc.in_layers.{i}", 384, 192, 5);
                    b.AddConv1d($"{p}.enc.res_skip_layers.{i}", i < 3 ? 384 : 192, 192, 1);
                }
            }

            b.AddConv1d("dec.conv_pre", 768, 192, 7);
            b.AddConv1d("dec.cond", 768, 1024, 1);
            int[] upKernels = [20, 16, 4, 4, 4];
            for (int stage = 0; stage < 5; stage++)
            {
                int inC = 768 >> stage;
                int outC = 768 >> (stage + 1);
                b.AddConvTranspose1d($"dec.ups.{stage}", inC, outC, upKernels[stage]);
                for (int branch = 0; branch < 3; branch++)
                {
                    string rp = $"dec.resblocks.{stage * 3 + branch}";
                    for (int i = 0; i < 3; i++)
                    {
                        b.AddConv1d($"{rp}.convs1.{i}", outC, outC, 3);
                        b.AddConv1d($"{rp}.convs2.{i}", outC, outC, 3);
                    }
                }
            }
            b.AddConv1d("dec.conv_post", 1, 24, 7);
            b.WriteToFile(path, seed, f32Scale: 0.01f);
            return path;
        }

        private static void AddSharedEncpAndRefEnc(SyntheticSafetensorsBuilder b, int refStyleOutDim)
        {
            b.AddF32("quantizer.vq.layers.0._codebook.embed", 1024, 768);
            b.AddF32("enc_p.text_embedding.weight", 732, 192);

            b.AddF32("ref_enc.spectral.0.fc.weight", 704, 128).AddF32("ref_enc.spectral.0.fc.bias", 128);
            b.AddF32("ref_enc.spectral.3.fc.weight", 128, 128).AddF32("ref_enc.spectral.3.fc.bias", 128);
            b.AddConv1d("ref_enc.temporal.0.conv1.conv", 256, 128, 3);
            b.AddConv1d("ref_enc.temporal.1.conv1.conv", 256, 128, 3);
            b.AddF32("ref_enc.slf_attn.w_qs.weight", 128, 128).AddF32("ref_enc.slf_attn.w_qs.bias", 128);
            b.AddF32("ref_enc.slf_attn.w_ks.weight", 128, 128).AddF32("ref_enc.slf_attn.w_ks.bias", 128);
            b.AddF32("ref_enc.slf_attn.w_vs.weight", 128, 128).AddF32("ref_enc.slf_attn.w_vs.bias", 128);
            b.AddF32("ref_enc.slf_attn.fc.weight", 128, 128).AddF32("ref_enc.slf_attn.fc.bias", 128);
            b.AddF32("ref_enc.fc.fc.weight", 128, refStyleOutDim).AddF32("ref_enc.fc.fc.bias", refStyleOutDim);

            b.AddConv1d("enc_p.ssl_proj", 192, 768, 1);
            AddConformer(b, "enc_p.encoder_ssl", 3);
            AddConformer(b, "enc_p.encoder_text", 6);
            AddConformer(b, "enc_p.encoder2", 3);

            b.AddConv1d("enc_p.mrte.c_pre", 512, 192, 1);
            b.AddConv1d("enc_p.mrte.text_pre", 512, 192, 1);
            b.AddConv1d("enc_p.mrte.cross_attention.conv_q", 512, 512, 1);
            b.AddConv1d("enc_p.mrte.cross_attention.conv_k", 512, 512, 1);
            b.AddConv1d("enc_p.mrte.cross_attention.conv_v", 512, 512, 1);
            b.AddConv1d("enc_p.mrte.cross_attention.conv_o", 512, 512, 1);
            b.AddConv1d("enc_p.mrte.c_post", 192, 512, 1);
        }

        private static void AddConformer(SyntheticSafetensorsBuilder b, string prefix, int layers)
        {
            for (int i = 0; i < layers; i++)
            {
                string a = $"{prefix}.attn_layers.{i}";
                b.AddConv1d($"{a}.conv_q", 192, 192, 1);
                b.AddConv1d($"{a}.conv_k", 192, 192, 1);
                b.AddConv1d($"{a}.conv_v", 192, 192, 1);
                b.AddConv1d($"{a}.conv_o", 192, 192, 1);
                b.AddF32($"{a}.emb_rel_k", 1, 9, 96);
                b.AddF32($"{a}.emb_rel_v", 1, 9, 96);
                b.AddF32($"{prefix}.norm_layers_1.{i}.gamma", 192);
                b.AddF32($"{prefix}.norm_layers_1.{i}.beta", 192);
                b.AddF32($"{prefix}.norm_layers_2.{i}.gamma", 192);
                b.AddF32($"{prefix}.norm_layers_2.{i}.beta", 192);
                b.AddConv1d($"{prefix}.ffn_layers.{i}.conv_1", 768, 192, 3);
                b.AddConv1d($"{prefix}.ffn_layers.{i}.conv_2", 192, 768, 3);
            }
        }

        public static Dictionary<string, SafeTensor> MakeConv1dTensors(
            int outChannels, int inChannels, int kernel, int seed, string prefix = "conv")
        {
            var rng = new Random(seed);
            var weight = new float[outChannels * inChannels * kernel];
            var bias = new float[outChannels];
            for (int i = 0; i < weight.Length; i++) weight[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return new Dictionary<string, SafeTensor>
            {
                [prefix + ".weight"] = new SafeTensor(prefix + ".weight", new[] { outChannels, inChannels, kernel }, weight),
                [prefix + ".bias"] = new SafeTensor(prefix + ".bias", new[] { outChannels }, bias),
            };
        }

        public static Dictionary<string, SafeTensor> MakeConvTranspose1dTensors(
            int inChannels, int outChannels, int kernel, int seed, string prefix = "deconv")
        {
            var rng = new Random(seed);
            var weight = new float[inChannels * outChannels * kernel];
            var bias = new float[outChannels];
            for (int i = 0; i < weight.Length; i++) weight[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return new Dictionary<string, SafeTensor>
            {
                [prefix + ".weight"] = new SafeTensor(prefix + ".weight", new[] { inChannels, outChannels, kernel }, weight),
                [prefix + ".bias"] = new SafeTensor(prefix + ".bias", new[] { outChannels }, bias),
            };
        }
    }
}

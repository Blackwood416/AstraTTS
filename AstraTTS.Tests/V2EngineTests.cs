using System;
using System.Collections.Generic;
using System.IO;
using AstraTTS.Core.Config;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    [CollectionDefinition("Symbols", DisableParallelization = true)]
    public class SymbolsCollectionDefinition
    {
    }

    [Collection("Symbols")]
    public class V2EngineTests
    {
        private static readonly string BaseDir = AppDomain.CurrentDomain.BaseDirectory;
        private static readonly string ProjectDir = Path.GetFullPath(Path.Combine(BaseDir, "..", "..", "..", ".."));

        [Fact]
        public void TestV2ModelConfig_Deserialization()
        {
            string sampleJson = @"
            {
                ""data"": {
                    ""sampling_rate"": 32000,
                    ""filter_length"": 2048,
                    ""hop_length"": 640,
                    ""win_length"": 2048,
                    ""n_speakers"": 300
                },
                ""model"": {
                    ""version"": ""v2ProPlus"",
                    ""semantic_frame_rate"": ""25hz""
                },
                ""export_options"": {
                    ""max_len"": 2000,
                    ""dynamic_axes"": true
                },
                ""symbol_to_id"": {
                    ""_"": 0,
                    ""SP"": 1,
                    ""a"": 2,
                    ""b"": 3
                }
            }";

            string tempFile = Path.GetTempFileName();
            try
            {
                File.WriteAllText(tempFile, sampleJson);
                var config = V2ModelConfig.Load(tempFile);

                Assert.NotNull(config.Data);
                Assert.Equal(32000, config.Data!.SamplingRate);
                Assert.Equal(640, config.Data!.HopLength);

                Assert.NotNull(config.Model);
                Assert.Equal("v2ProPlus", config.Model!.Version);
                Assert.Equal("25hz", config.Model!.SemanticFrameRate);

                Assert.NotNull(config.ExportOptions);
                Assert.Equal(2000, config.ExportOptions!.MaxLen);

                Assert.NotNull(config.SymbolToId);
                Assert.Equal(4, config.SymbolToId!.Count);
                Assert.Equal(1, config.SymbolToId["SP"]);
            }
            finally
            {
                if (File.Exists(tempFile)) File.Delete(tempFile);
            }
        }

        [Fact]
        public void TestSymbols_DynamicSymbolTable()
        {
            var previous = Symbols.SnapshotDynamicSymbols();
            try
            {
                var dynamicDict = new Dictionary<string, int>
                {
                    { "CUSTOM_PHONEME_X", 9999 },
                    { "CUSTOM_PHONEME_Y", 10000 }
                };

                Symbols.LoadDynamicSymbols(dynamicDict);

                Assert.True(Symbols.HasDynamicSymbols);
                Assert.Equal(9999, Symbols.GetIdV2("CUSTOM_PHONEME_X"));
                Assert.Equal(10000, Symbols.GetIdV2("CUSTOM_PHONEME_Y"));

                long[] ids = Symbols.GetIdsV2(new[] { "CUSTOM_PHONEME_X", "CUSTOM_PHONEME_Y" });
                Assert.Equal(new long[] { 9999, 10000 }, ids);

                Symbols.ResetDynamicSymbols();
                Assert.False(Symbols.HasDynamicSymbols);
            }
            finally
            {
                Symbols.RestoreDynamicSymbols(previous);
            }
        }

        [Fact]
        public void TestSymbols_GetIdV2_FallsBackToDynamicUnk()
        {
            var previous = Symbols.SnapshotDynamicSymbols();
            try
            {
                var dynamicWithUnk = new Dictionary<string, int>
                {
                    { "UNK", 777 },
                    { "a", 1 }
                };

                Symbols.LoadDynamicSymbols(dynamicWithUnk);

                Assert.Equal(1, Symbols.GetIdV2("a"));
                Assert.Equal(777, Symbols.GetIdV2("UNKNOWN_V2_PHONEME"));
                // Even if a symbol exists in static V1 _masterList ("SP"), a miss in a loaded V2 table with UNK must return V2 UNK
                Assert.Equal(777, Symbols.GetIdV2("SP"));
                Assert.Equal(new long[] { 1, 777, 777 }, Symbols.GetIdsV2(new[] { "a", "SP", "UNKNOWN_V2_PHONEME" }));

                // Per-map overload with UNK also returns that map's UNK on misses
                Assert.Equal(777, Symbols.GetIdV2("SP", dynamicWithUnk));
                Assert.Equal(new long[] { 1, 777, 777 }, Symbols.GetIdsV2(new[] { "a", "SP", "UNKNOWN_V2_PHONEME" }, dynamicWithUnk));

                // When dynamic table omits UNK, preserve fallback to static GetId(symbol)
                var dynamicWithoutUnk = new Dictionary<string, int>
                {
                    { "CUSTOM_ONLY", 42 }
                };
                Symbols.LoadDynamicSymbols(dynamicWithoutUnk);
                Assert.Equal(42, Symbols.GetIdV2("CUSTOM_ONLY"));
                Assert.Equal(Symbols.GetId("SP"), Symbols.GetIdV2("SP"));
            }
            finally
            {
                Symbols.RestoreDynamicSymbols(previous);
            }
        }

        [Fact]
        public void TestSymbols_PerMapOverload_UsesProvidedMap_AndFallsBackToStaticTable()
        {
            var customMap = new Dictionary<string, int>
            {
                { "CUSTOM_LOCAL_A", 7001 },
                { "CUSTOM_LOCAL_B", 7002 }
            };

            Assert.Equal(7001, Symbols.GetIdV2("CUSTOM_LOCAL_A", customMap));
            Assert.Equal(Symbols.GetId("SP"), Symbols.GetIdV2("SP", customMap));
            Assert.Equal(
                new long[] { 7001, 7002, Symbols.GetId("SP") },
                Symbols.GetIdsV2(new[] { "CUSTOM_LOCAL_A", "CUSTOM_LOCAL_B", "SP" }, customMap));

            // Null map falls back directly to static master table.
            Assert.Equal(Symbols.GetIds(new[] { "SP", "UNK" }), Symbols.GetIdsV2(new[] { "SP", "UNK" }, null));
        }

        [Fact]
        public async System.Threading.Tasks.Task TestTtsEngineV2_ConcurrentDistinctSymbolMaps_IsolatePhonemeIds()
        {
            string configA = Path.GetTempFileName();
            string configB = Path.GetTempFileName();
            try
            {
                File.WriteAllText(configA, @"
                {
                    ""symbol_to_id"": {
                        ""a"": 101,
                        ""b"": 102,
                        ""SP"": 103,
                        ""CUSTOM_SHARED"": 104
                    }
                }");
                File.WriteAllText(configB, @"
                {
                    ""symbol_to_id"": {
                        ""a"": 201,
                        ""b"": 202,
                        ""SP"": 203,
                        ""CUSTOM_SHARED"": 204
                    }
                }");

                using var engineA = new AstraTTS.Core.Core.TtsEngineV2();
                using var engineAClone = new AstraTTS.Core.Core.TtsEngineV2();
                using var engineB = new AstraTTS.Core.Core.TtsEngineV2();

                engineA.LoadModelConfig(configA);
                engineAClone.ShareResourcesFrom(engineA);
                engineB.LoadModelConfig(configB);

                string[] phones = { "a", "b", "SP", "CUSTOM_SHARED" };
                long[] expectedA = { 101, 102, 103, 104 };
                long[] expectedB = { 201, 202, 203, 204 };

                var tasks = new List<System.Threading.Tasks.Task>();
                for (int worker = 0; worker < 4; worker++)
                {
                    tasks.Add(System.Threading.Tasks.Task.Run(() =>
                    {
                        for (int i = 0; i < 500; i++)
                        {
                            Assert.Equal(expectedA, engineA.ResolvePhoneIds(phones));
                            Assert.Equal(expectedA, engineAClone.ResolvePhoneIds(phones));
                        }
                    }));
                    tasks.Add(System.Threading.Tasks.Task.Run(() =>
                    {
                        for (int i = 0; i < 500; i++)
                        {
                            Assert.Equal(expectedB, engineB.ResolvePhoneIds(phones));
                        }
                    }));
                }

                await System.Threading.Tasks.Task.WhenAll(tasks);
            }
            finally
            {
                if (File.Exists(configA)) File.Delete(configA);
                if (File.Exists(configB)) File.Delete(configB);
            }
        }

        [SkippableFact]
        public void TestV2ModelConfig_LoadsFromDefaultResources()
        {
            string configPath = Path.Combine(ProjectDir, "resources", "models_v2", "default", "config.json");
            Skip.If(!File.Exists(configPath), $"Default V2 model config not found: {configPath}");

            var config = V2ModelConfig.Load(configPath);
            Assert.NotNull(config.Model);
            Assert.Contains("v2ProPlus", config.Model!.Version, StringComparison.OrdinalIgnoreCase);

            Assert.NotNull(config.Data);
            Assert.Equal(32000, config.Data!.SamplingRate);

            Assert.NotNull(config.SymbolToId);
            Assert.True(config.SymbolToId!.Count >= 700, $"Expected >= 700 symbols, got {config.SymbolToId.Count}");
        }

        [Fact]
        public void TestV2ModelConfig_V5Deserialization()
        {
            string sampleJson = @"
            {
                ""data"": {
                    ""sampling_rate"": 48000,
                    ""filter_length"": 2048,
                    ""hop_length"": 512,
                    ""win_length"": 2048,
                    ""n_mel_channels"": 100,
                    ""n_speakers"": 300
                },
                ""model"": {
                    ""version"": ""v5"",
                    ""semantic_frame_rate"": ""25hz""
                },
                ""export_options"": {
                    ""max_len"": 2000,
                    ""sample_steps"": 4,
                    ""cfg_rate"": 0.0,
                    ""export_mode"": ""decoupled""
                },
                ""symbol_to_id"": {
                    ""_"": 0,
                    ""SP"": 1,
                    ""a"": 2
                }
            }";

            string tempFile = Path.GetTempFileName();
            try
            {
                File.WriteAllText(tempFile, sampleJson);
                var config = V2ModelConfig.Load(tempFile);

                Assert.NotNull(config.Data);
                Assert.Equal(48000, config.Data!.SamplingRate);
                Assert.Equal(512, config.Data!.HopLength);
                Assert.Equal(100, config.Data!.NMelChannels);

                Assert.NotNull(config.Model);
                Assert.Equal("v5", config.Model!.Version);

                Assert.NotNull(config.ExportOptions);
                Assert.Equal(4, config.ExportOptions!.SampleSteps);
                Assert.Equal(0.0f, config.ExportOptions!.CfgRate);
                Assert.Equal("decoupled", config.ExportOptions!.ExportMode);
            }
            finally
            {
                if (File.Exists(tempFile)) File.Delete(tempFile);
            }
        }

        [Fact]
        public void TestTtsOptions_V5FlowMatchingParameters()
        {
            var options = new AstraTTS.Core.Core.TtsOptions
            {
                SampleSteps = 8,
                CfgRate = 1.3f
            };

            Assert.Equal(8, options.SampleSteps);
            Assert.Equal(1.3f, options.CfgRate);

            var config = new TTSConfig();
            Assert.Equal(4, config.Inference.SampleSteps);
            Assert.Equal(0.0f, config.Inference.CfgRate);
        }

        [SkippableFact]
        public void TestInferenceEngineV2_LoadsV5Model()
        {
            string? v5ModelDir = Environment.GetEnvironmentVariable("ASTRATTS_V5_MODELS");
            if (string.IsNullOrWhiteSpace(v5ModelDir) || !Directory.Exists(v5ModelDir))
                v5ModelDir = Path.Combine(ProjectDir, "resources", "models_v2", "v5turbo");
            Skip.If(!Directory.Exists(v5ModelDir) || !File.Exists(Path.Combine(v5ModelDir, "config.json")) ||
                !File.Exists(Path.Combine(v5ModelDir, "vocoder.safetensors")) ||
                !File.Exists(Path.Combine(v5ModelDir, "v5_encp.safetensors")) ||
                !File.Exists(Path.Combine(v5ModelDir, "cfm_step.safetensors")) ||
                !File.Exists(Path.Combine(v5ModelDir, "cfm_cond.safetensors")) ||
                !File.Exists(Path.Combine(v5ModelDir, "v5_frontend.safetensors")),
                "未找到真实 V5 safetensors 模型目录，跳过加载测试");

            var ttsConfig = new TTSConfig();
            string sharedBertPath = Path.Combine(ProjectDir, "resources", "shared", "v1_extra", "bert", "bert.safetensors");
            string modelBertPath = Path.Combine(v5ModelDir!, "bert.safetensors");
            Skip.If(!File.Exists(sharedBertPath) && !File.Exists(modelBertPath),
                "缺少 BERT safetensors 权重，跳过加载测试");
            var bert = SafetensorsBertEncoder.Load(File.Exists(modelBertPath) ? modelBertPath : sharedBertPath);
            using var engine = new AstraTTS.Core.Core.InferenceEngineV2();
            engine.LoadModels(v5ModelDir!, ttsConfig, bert);

            Assert.True(engine.IsV5, "Engine should recognize V5 model version");
            Assert.Equal(48000, engine.SamplingRate);
            Assert.Contains("v5", engine.ModelVersion, StringComparison.OrdinalIgnoreCase);
            Assert.True(engine.IsLoaded, "V5 子图 (encp / cfm_step / vocoder_48k / frontend) 应全部加载");
        }

        [Fact]
        public void TestInferenceEngineV2_RejectsOnnxBackend()
        {
            using var engine = new AstraTTS.Core.Core.InferenceEngineV2();
            var config = new TTSConfig { SslBackend = "onnx" };
            var ex = Assert.Throws<InvalidDataException>(() => engine.LoadModels(ProjectDir, config));
            Assert.Contains("ONNX Runtime", ex.Message);
        }

        [Fact]
        public void TestInferenceEngineV2_V5Synthesis_RequiresPromptState()
        {
            // V5 合成依赖真实参考状态（参考语义码 / 参考音素 / 32kHz 参考谱与 mel）。
            // 未设置时不得静默生成噪声，必须显式报错。
            using var engine = new AstraTTS.Core.Core.InferenceEngineV2();
            Assert.Throws<InvalidOperationException>(() =>
                engine.RunV5Synthesis(new long[] { 1, 2, 3 }, new long[] { 1, 2, 3 }, 4, 0f));
        }

        [Fact]
        public void TestV5ModelConfig_ParsesV5SectionAndGraphs()
        {
            string json = @"
            {
                ""data"": { ""sampling_rate"": 32000, ""filter_length"": 2048, ""hop_length"": 640,
                            ""win_length"": 2048, ""n_mel_channels"": 128, ""n_speakers"": 300 },
                ""model"": { ""version"": ""v5turbo"", ""semantic_frame_rate"": ""25hz"" },
                ""export_options"": {
                    ""sample_steps"": 4, ""cfg_rate"": 0.0, ""max_len"": 2000,
                    ""graphs"": { ""frontend"": ""v5_frontend.onnx"", ""encp"": ""v5_encp.onnx"",
                                   ""cfm_step"": ""cfm_step.onnx"", ""vocoder"": ""vocoder_48k.onnx"" }
                },
                ""v5"": {
                    ""temperature"": 0.875, ""reference_frames"": 500, ""rolling_tail_frames"": 32,
                    ""max_target_chunk_frames"": 640, ""total_chunk_frames"": 1000,
                    ""semantic_frames_per_token"": 4, ""spec_min"": -12.0, ""spec_max"": 2.0,
                    ""refer_sampling_rate"": 32000, ""refer_spec_channels"": 1025,
                    ""refer_style_channels"": 704, ""mel_channels"": 100,
                    ""vocoder_upsample"": 480, ""output_sampling_rate"": 48000
                }
            }";

            string tempFile = Path.GetTempFileName();
            try
            {
                File.WriteAllText(tempFile, json);
                var config = V2ModelConfig.Load(tempFile);

                Assert.Equal("v5turbo", config.Model!.Version);
                Assert.NotNull(config.V5);
                Assert.Equal(0.875f, config.V5!.Temperature, 6);
                Assert.Equal(1000, config.V5.TotalChunkFrames);
                Assert.Equal(48000, config.V5.OutputSamplingRate);
                Assert.Equal("v5_encp.onnx", config.ExportOptions!.Graphs!.Encp);
                Assert.Equal("v5_frontend.onnx", config.ExportOptions.Graphs!.Frontend);
            }
            finally
            {
                if (File.Exists(tempFile)) File.Delete(tempFile);
            }
        }
    }
}

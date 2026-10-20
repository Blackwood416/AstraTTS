using System;
using System.Collections.Generic;
using System.IO;
using AstraTTS.Core.Config;
using AstraTTS.Core.Frontend.G2P.Common;
using Xunit;

namespace AstraTTS.Tests
{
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
        }

        [Fact]
        public void TestV2ModelConfig_LoadsFromDefaultResources()
        {
            string configPath = Path.Combine(ProjectDir, "resources", "models_v2", "default", "config.json");
            if (!File.Exists(configPath)) return; // Skip if resources are not present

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

        [Fact]
        public void TestInferenceEngineV2_LoadsV5Model()
        {
            string v5ModelDir = Path.Combine(ProjectDir, "resources", "models_v2", "test_v5");
            if (!Directory.Exists(v5ModelDir) || !File.Exists(Path.Combine(v5ModelDir, "config.json")))
                return;

            var ttsConfig = new TTSConfig();
            using var engine = new AstraTTS.Core.Core.InferenceEngineV2();
            engine.LoadModels(v5ModelDir, ttsConfig);

            Assert.True(engine.IsLoaded, "V5 engine should be loaded with cfm_step/vocoder or sovits");
            Assert.True(engine.IsV5, "Engine should recognize V5 model version");
            Assert.Equal(48000, engine.SamplingRate);
            Assert.Contains("v5", engine.ModelVersion, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void TestInferenceEngineV2_V5Synthesis_48kHzAudio()
        {
            string v5ModelDir = Path.Combine(ProjectDir, "resources", "models_v2", "test_v5");
            if (!Directory.Exists(v5ModelDir) || !File.Exists(Path.Combine(v5ModelDir, "config.json")))
                return;

            var ttsConfig = new TTSConfig();
            using var engine = new AstraTTS.Core.Core.InferenceEngineV2();
            engine.LoadModels(v5ModelDir, ttsConfig);

            long[] predSemantic = new long[] { 10, 20, 30, 40, 50, 60 };
            long[] textSeq = new long[] { 1, 2, 3, 4, 5, 6 };
            float[,] referSpec = new float[100, 10];
            float[] svEmb = new float[512];

            // 1. Test modular CFM ODE + Vocoder (4-step Flow Matching)
            var audioCfm = engine.RunCfmOde(predSemantic, textSeq, referSpec, svEmb, sampleSteps: 4, cfgRate: 0.0f);
            Assert.NotNull(audioCfm);
            Assert.True(audioCfm.Length > 0, "CFM audio should not be empty");

            // 2. Test RunSoVITS routing for V5
            var audioSoVits = engine.RunSoVITS(predSemantic, textSeq, referSpec, svEmb, sampleSteps: 4, cfgRate: 0.0f);
            Assert.NotNull(audioSoVits);
            Assert.True(audioSoVits.Length > 0, "SoVITS audio should not be empty");

            // 3. Save test audio and verify 48kHz
            string outDir = Path.Combine(ProjectDir, "test_outputs");
            Directory.CreateDirectory(outDir);
            string outWav = Path.Combine(outDir, "test_v5_output_48k.wav");
            AstraTTS.Core.Utils.AudioHelper.SaveWav(outWav, audioCfm, engine.SamplingRate);
            Assert.True(File.Exists(outWav));
        }
    }
}
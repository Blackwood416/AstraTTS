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
    }
}
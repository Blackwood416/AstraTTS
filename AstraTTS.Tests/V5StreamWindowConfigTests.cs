using System;
using System.IO;
using System.Reflection;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using Xunit;

namespace AstraTTS.Tests
{
    public class V5StreamWindowConfigTests
    {
        [Fact]
        public void Defaults_AreNull_InConfigAndOptions()
        {
            var config = new TTSConfig();
            Assert.Null(config.Inference.V5StreamCoreFrames);
            Assert.Null(config.Inference.V5StreamCoreFramesMax);
            Assert.Null(config.Inference.V5StreamReferenceFrames);

            var options = new TtsOptions();
            Assert.Null(options.V5StreamCoreFrames);
            Assert.Null(options.V5StreamCoreFramesMax);
            Assert.Null(options.V5StreamReferenceFrames);

            var v5 = new V5Config();
            Assert.Equal(500, v5.ReferenceFrames);
            Assert.Equal(32, v5.RollingTailFrames);
            Assert.Null(v5.StreamReferenceFrames);
        }

        [Fact]
        public void TTSConfig_YamlRoundTrip_PreservesV5StreamWindowFields()
        {
            var tempPath = Path.Combine(Path.GetTempPath(), $"astratts_v5win_{Guid.NewGuid():N}.yaml");
            try
            {
                var config = new TTSConfig();
                config.Inference.V5StreamCoreFrames = 160;
                config.Inference.V5StreamCoreFramesMax = 568;
                config.Inference.V5StreamReferenceFrames = 240;
                config.Save(tempPath);

                var loaded = TTSConfig.DeserializeFile(tempPath);
                Assert.Equal(160, loaded.Inference.V5StreamCoreFrames);
                Assert.Equal(568, loaded.Inference.V5StreamCoreFramesMax);
                Assert.Equal(240, loaded.Inference.V5StreamReferenceFrames);

                // Unset values should load back as null.
                var unsetConfig = new TTSConfig();
                unsetConfig.Save(tempPath);
                var loadedUnset = TTSConfig.DeserializeFile(tempPath);
                Assert.Null(loadedUnset.Inference.V5StreamCoreFrames);
                Assert.Null(loadedUnset.Inference.V5StreamCoreFramesMax);
                Assert.Null(loadedUnset.Inference.V5StreamReferenceFrames);
            }
            finally
            {
                if (File.Exists(tempPath)) File.Delete(tempPath);
            }
        }

        [Fact]
        public void AstraTtsSdk_CloneOptions_PreservesV5StreamWindowFields()
        {
            Assert.Null(AstraTtsSdk.CloneOptions(null));

            var source = new TtsOptions
            {
                SampleSteps = 8,
                CfgRate = 1.1f,
                V5StreamCoreFrames = 180,
                V5StreamCoreFramesMax = 520,
                V5StreamReferenceFrames = 300,
            };

            var clone = AstraTtsSdk.CloneOptions(source);
            Assert.NotNull(clone);
            Assert.NotSame(source, clone);
            Assert.Equal(180, clone!.V5StreamCoreFrames);
            Assert.Equal(520, clone.V5StreamCoreFramesMax);
            Assert.Equal(300, clone.V5StreamReferenceFrames);
        }

        [Fact]
        public void ApplyConfig_PropagatesAndPrioritizesTtsOptionsOverConfig()
        {
            using var engine = CreateEngineWithConfig(new TTSConfig
            {
                Inference = new TTSConfig.InferenceConfig
                {
                    V5StreamCoreFrames = 180,
                    V5StreamCoreFramesMax = 500,
                    V5StreamReferenceFrames = 220
                }
            });

            var fromConfig = engine.ApplyConfig(new TtsOptions());
            Assert.Equal(180, fromConfig.V5StreamCoreFrames);
            Assert.Equal(500, fromConfig.V5StreamCoreFramesMax);
            Assert.Equal(220, fromConfig.V5StreamReferenceFrames);

            var overridden = engine.ApplyConfig(new TtsOptions
            {
                V5StreamCoreFrames = 140,
                V5StreamCoreFramesMax = 420,
                V5StreamReferenceFrames = 360
            });
            Assert.Equal(140, overridden.V5StreamCoreFrames);
            Assert.Equal(420, overridden.V5StreamCoreFramesMax);
            Assert.Equal(360, overridden.V5StreamReferenceFrames);
        }

        [Fact]
        public void ApplyConfig_WhenInferenceConfigIsNull_FallsBackToDefaultsAndPreservesExplicitOptions()
        {
            var defaults = new TTSConfig.InferenceConfig();
            using var engine = CreateEngineWithConfig(new TTSConfig
            {
                DebugMode = true,
                Inference = null!
            });

            var resolvedDefaults = engine.ApplyConfig(new TtsOptions());
            Assert.True(resolvedDefaults.DebugMode);
            Assert.True(engine.DebugMode);
            Assert.Equal(defaults.MaxRetries, resolvedDefaults.MaxRetries);
            Assert.Equal(defaults.MinTokenMultiplierChinese, resolvedDefaults.MinTokenMultiplierChinese);
            Assert.Equal(defaults.MinTokenMultiplierJapanese, resolvedDefaults.MinTokenMultiplierJapanese);
            Assert.Equal(defaults.MinTokenMultiplierEnglish, resolvedDefaults.MinTokenMultiplierEnglish);
            Assert.Equal(defaults.MinTokenMultiplierOther, resolvedDefaults.MinTokenMultiplierOther);
            Assert.Null(resolvedDefaults.SampleSteps);
            Assert.Null(resolvedDefaults.CfgRate);
            Assert.Null(resolvedDefaults.V5StreamCoreFrames);
            Assert.Null(resolvedDefaults.V5StreamCoreFramesMax);
            Assert.Null(resolvedDefaults.V5StreamReferenceFrames);

            var overridden = engine.ApplyConfig(new TtsOptions
            {
                DebugMode = false,
                MaxRetries = 5,
                MinTokenMultiplierChinese = 1.5f,
                SampleSteps = 8,
                CfgRate = 0.7f,
                V5StreamCoreFrames = 140,
                V5StreamCoreFramesMax = 420,
                V5StreamReferenceFrames = 260
            });
            Assert.False(overridden.DebugMode);
            Assert.False(engine.DebugMode);
            Assert.Equal(5, overridden.MaxRetries);
            Assert.Equal(1.5f, overridden.MinTokenMultiplierChinese);
            Assert.Equal(defaults.MinTokenMultiplierJapanese, overridden.MinTokenMultiplierJapanese);
            Assert.Equal(defaults.MinTokenMultiplierEnglish, overridden.MinTokenMultiplierEnglish);
            Assert.Equal(defaults.MinTokenMultiplierOther, overridden.MinTokenMultiplierOther);
            Assert.Equal(8, overridden.SampleSteps);
            Assert.Equal(0.7f, overridden.CfgRate);
            Assert.Equal(140, overridden.V5StreamCoreFrames);
            Assert.Equal(420, overridden.V5StreamCoreFramesMax);
            Assert.Equal(260, overridden.V5StreamReferenceFrames);
        }

        [Theory]
        [InlineData(0, null, null)]
        [InlineData(-16, null, null)]
        [InlineData(null, 0, null)]
        [InlineData(null, -568, null)]
        [InlineData(null, null, 0)]
        [InlineData(null, null, -240)]
        public void ApplyConfig_NonPositiveTtsOptions_ThrowsArgumentOutOfRange(int? core, int? maxCore, int? refFrames)
        {
            using var engine = new InferenceEngineV2();
            var options = new TtsOptions
            {
                V5StreamCoreFrames = core,
                V5StreamCoreFramesMax = maxCore,
                V5StreamReferenceFrames = refFrames
            };

            Assert.Throws<ArgumentOutOfRangeException>(() => engine.ApplyConfig(options));
        }

        [Theory]
        [InlineData(0, null, null)]
        [InlineData(-1, null, null)]
        [InlineData(null, 0, null)]
        [InlineData(null, -10, null)]
        [InlineData(null, null, 0)]
        [InlineData(null, null, -32)]
        public void ApplyConfig_NonPositiveConfig_ThrowsArgumentOutOfRange(int? core, int? maxCore, int? refFrames)
        {
            using var engine = CreateEngineWithConfig(new TTSConfig
            {
                Inference = new TTSConfig.InferenceConfig
                {
                    V5StreamCoreFrames = core,
                    V5StreamCoreFramesMax = maxCore,
                    V5StreamReferenceFrames = refFrames
                }
            });

            Assert.Throws<ArgumentOutOfRangeException>(() => engine.ApplyConfig(new TtsOptions()));
        }

        [Fact]
        public void ResolveV5StreamWindowOptions_VulkanActive_AutoSelectsUnifiedWindow1And568_WhenUnset()
        {
            var (core, maxCore) = InferenceEngineV2.ResolveV5StreamWindowOptions(
                optionCoreFrames: null,
                optionMaxCoreFrames: null,
                configCoreFrames: null,
                configMaxCoreFrames: null,
                hasActiveVulkanV5AcousticModules: true);

            Assert.Equal(InferenceEngineV2.DefaultV5StreamCoreFrames, core);
            Assert.Equal(InferenceEngineV2.VulkanDefaultV5StreamCoreFrames, core);
            Assert.Equal(72, core);
            Assert.Equal(568, maxCore);
        }

        [Fact]
        public void ResolveV5StreamWindowOptions_CpuOnly_AutoSelectsUnifiedWindow1AndLeavesMaxForModelConfig()
        {
            var (core, maxCore) = InferenceEngineV2.ResolveV5StreamWindowOptions(
                optionCoreFrames: null,
                optionMaxCoreFrames: null,
                configCoreFrames: null,
                configMaxCoreFrames: null,
                hasActiveVulkanV5AcousticModules: false);

            Assert.Equal(InferenceEngineV2.DefaultV5StreamCoreFrames, core);
            Assert.Equal(72, core);
            Assert.Null(maxCore);
        }

        [Fact]
        public void ResolveV5StreamWindowOptions_StrictPrecedenceOrder()
        {
            // TTSConfig overrides Vulkan auto-selection.
            var fromConfig = InferenceEngineV2.ResolveV5StreamWindowOptions(
                optionCoreFrames: null,
                optionMaxCoreFrames: null,
                configCoreFrames: 220,
                configMaxCoreFrames: 480,
                hasActiveVulkanV5AcousticModules: true);
            Assert.Equal((220, 480), fromConfig);

            // Explicit V5StreamOptions / TtsOptions overrides TTSConfig and Vulkan auto-selection.
            var fromOptions = InferenceEngineV2.ResolveV5StreamWindowOptions(
                optionCoreFrames: 100,
                optionMaxCoreFrames: 360,
                configCoreFrames: 220,
                configMaxCoreFrames: 480,
                hasActiveVulkanV5AcousticModules: true);
            Assert.Equal((100, 360), fromOptions);

            // Partial override: option CoreFrames wins, MaxCoreFrames falls back to config, then Vulkan.
            var partialConfig = InferenceEngineV2.ResolveV5StreamWindowOptions(
                optionCoreFrames: 100,
                optionMaxCoreFrames: null,
                configCoreFrames: 220,
                configMaxCoreFrames: 480,
                hasActiveVulkanV5AcousticModules: true);
            Assert.Equal((100, 480), partialConfig);

            var partialVulkan = InferenceEngineV2.ResolveV5StreamWindowOptions(
                optionCoreFrames: 100,
                optionMaxCoreFrames: null,
                configCoreFrames: null,
                configMaxCoreFrames: null,
                hasActiveVulkanV5AcousticModules: true);
            Assert.Equal((100, 568), partialVulkan);
        }

        [Theory]
        [InlineData(0, null, null, null)]
        [InlineData(-5, null, null, null)]
        [InlineData(null, 0, null, null)]
        [InlineData(null, -5, null, null)]
        [InlineData(null, null, 0, null)]
        [InlineData(null, null, -5, null)]
        [InlineData(null, null, null, 0)]
        [InlineData(null, null, null, -5)]
        public void ResolveV5StreamWindowOptions_NonPositive_ThrowsArgumentOutOfRange(
            int? optCore, int? optMax, int? cfgCore, int? cfgMax)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                InferenceEngineV2.ResolveV5StreamWindowOptions(optCore, optMax, cfgCore, cfgMax, hasActiveVulkanV5AcousticModules: true));
        }

        [Fact]
        public void ClampV5StreamWindow_VulkanDefaultOnV5Opt_Uses72And568_WhenWithinContextLimit()
        {
            // v5opt ships stream_core_frames=568, total=1000, future=12; with ref=240, cap = 748.
            var (resolvedCore, resolvedMax) = InferenceEngineV2.ResolveV5StreamWindowOptions(
                null, null, null, null, hasActiveVulkanV5AcousticModules: true);

            var (core, maxCore) = InferenceEngineV2.ClampV5StreamWindow(
                resolvedCore, resolvedMax,
                modelCoreFrames: 568, modelMaxCoreFrames: null,
                totalChunkFrames: 1000, refCount: 240, futureFrames: 12);

            Assert.Equal(72, core);
            Assert.Equal(568, maxCore);
        }

        [Fact]
        public void ClampV5StreamWindow_CpuOnly_UsesUnifiedWindow1AndKeepsModelSteadyStateCore()
        {
            var (resolvedCore, resolvedMax) = InferenceEngineV2.ResolveV5StreamWindowOptions(
                null, null, null, null, hasActiveVulkanV5AcousticModules: false);

            var (coreV5Opt, maxCoreV5Opt) = InferenceEngineV2.ClampV5StreamWindow(
                resolvedCore, resolvedMax,
                modelCoreFrames: 568, modelMaxCoreFrames: null,
                totalChunkFrames: 1000, refCount: 240, futureFrames: 12);
            Assert.Equal(72, coreV5Opt);
            Assert.Equal(568, maxCoreV5Opt);

            var (coreStd, maxCoreStd) = InferenceEngineV2.ClampV5StreamWindow(
                resolvedCore, resolvedMax,
                modelCoreFrames: 200, modelMaxCoreFrames: null,
                totalChunkFrames: 1000, refCount: 240, futureFrames: 12);
            Assert.Equal(72, coreStd);
            Assert.Equal(200, maxCoreStd);
        }

        [Fact]
        public void ResolveV5StreamReferenceFrames_StrictPrecedenceAndDefault()
        {
            Assert.Equal(240, InferenceEngineV2.ResolveV5StreamReferenceFrames(null, null, null));
            Assert.Equal(300, InferenceEngineV2.ResolveV5StreamReferenceFrames(null, null, 300));
            Assert.Equal(260, InferenceEngineV2.ResolveV5StreamReferenceFrames(null, 260, 300));
            Assert.Equal(500, InferenceEngineV2.ResolveV5StreamReferenceFrames(500, 260, 300));
        }

        [Theory]
        [InlineData(0, null, null)]
        [InlineData(-10, null, null)]
        [InlineData(null, 0, null)]
        [InlineData(null, -10, null)]
        [InlineData(null, null, 0)]
        [InlineData(null, null, -10)]
        public void ResolveV5StreamReferenceFrames_NonPositive_ThrowsArgumentOutOfRange(
            int? optRef, int? cfgRef, int? modelRef)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                InferenceEngineV2.ResolveV5StreamReferenceFrames(optRef, cfgRef, modelRef));
        }

        [Fact]
        public void ClampV5StreamReferenceFrames_EnforcesRollingTailFloorAndContextCap()
        {
            // Default 240 with 500 available -> 240.
            Assert.Equal(240, InferenceEngineV2.ClampV5StreamReferenceFrames(
                requestedReferenceFrames: 240, availableRefFrames: 500, modelMaxReferenceFrames: 500,
                rollingTailFrames: 32, totalChunkFrames: 1000, futureFrames: 12));

            // Custom 500 with 500 available -> 500.
            Assert.Equal(500, InferenceEngineV2.ClampV5StreamReferenceFrames(
                requestedReferenceFrames: 500, availableRefFrames: 500, modelMaxReferenceFrames: 500,
                rollingTailFrames: 32, totalChunkFrames: 1000, futureFrames: 12));

            // Below RollingTailFrames (32) with enough available -> raised to 32.
            Assert.Equal(32, InferenceEngineV2.ClampV5StreamReferenceFrames(
                requestedReferenceFrames: 10, availableRefFrames: 400, modelMaxReferenceFrames: 500,
                rollingTailFrames: 32, totalChunkFrames: 1000, futureFrames: 12));

            // Short reference (< RollingTailFrames) -> capped at availableRefFrames.
            Assert.Equal(16, InferenceEngineV2.ClampV5StreamReferenceFrames(
                requestedReferenceFrames: 240, availableRefFrames: 16, modelMaxReferenceFrames: 500,
                rollingTailFrames: 32, totalChunkFrames: 1000, futureFrames: 12));

            // Tight TotalChunkFrames -> guarantees TotalChunkFrames - refCount - futureFrames >= 1.
            int tight = InferenceEngineV2.ClampV5StreamReferenceFrames(
                requestedReferenceFrames: 240, availableRefFrames: 500, modelMaxReferenceFrames: 500,
                rollingTailFrames: 32, totalChunkFrames: 200, futureFrames: 12);
            Assert.Equal(187, tight);
            Assert.True(200 - tight - 12 > 0);

            // Impossible context room -> throws InvalidOperationException.
            Assert.Throws<InvalidOperationException>(() =>
                InferenceEngineV2.ClampV5StreamReferenceFrames(
                    requestedReferenceFrames: 240, availableRefFrames: 500, modelMaxReferenceFrames: 500,
                    rollingTailFrames: 32, totalChunkFrames: 12, futureFrames: 12));
        }

        [Fact]
        public void ClampV5StreamWindow_ClampsBothToContextLimit_AndEnforcesMaxAtLeastCore()
        {
            // Context limit = 1000 - 500 - 12 = 488
            var (core1, max1) = InferenceEngineV2.ClampV5StreamWindow(
                resolvedCoreFrames: 160, resolvedMaxCoreFrames: 568,
                modelCoreFrames: 568, modelMaxCoreFrames: null,
                totalChunkFrames: 1000, refCount: 500, futureFrames: 12);
            Assert.Equal(160, core1);
            Assert.Equal(488, max1);

            // Both exceed context limit -> both clamp to 488
            var (core2, max2) = InferenceEngineV2.ClampV5StreamWindow(
                resolvedCoreFrames: 600, resolvedMaxCoreFrames: 700,
                modelCoreFrames: 200, modelMaxCoreFrames: null,
                totalChunkFrames: 1000, refCount: 500, futureFrames: 12);
            Assert.Equal(488, core2);
            Assert.Equal(488, max2);

            // Requested MaxCoreFrames < CoreFrames -> raised to CoreFrames
            var (core3, max3) = InferenceEngineV2.ClampV5StreamWindow(
                resolvedCoreFrames: 240, resolvedMaxCoreFrames: 120,
                modelCoreFrames: 200, modelMaxCoreFrames: null,
                totalChunkFrames: 1000, refCount: 400, futureFrames: 12);
            Assert.Equal(240, core3);
            Assert.Equal(240, max3);
        }

        [Fact]
        public void ClampV5StreamWindow_WhenNoContextRoomRemains_ThrowsInvalidOperation()
        {
            Assert.Throws<InvalidOperationException>(() =>
                InferenceEngineV2.ClampV5StreamWindow(
                    resolvedCoreFrames: 160, resolvedMaxCoreFrames: 568,
                    modelCoreFrames: 200, modelMaxCoreFrames: null,
                    totalChunkFrames: 512, refCount: 500, futureFrames: 12));
        }

        private static InferenceEngineV2 CreateEngineWithConfig(TTSConfig config)
        {
            var engine = new InferenceEngineV2();
            var field = typeof(InferenceEngineV2).GetField("_config", BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(field);
            field!.SetValue(engine, config);
            return engine;
        }
    }
}

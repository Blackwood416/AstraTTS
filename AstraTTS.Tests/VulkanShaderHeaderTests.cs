using System;
using System.Buffers.Binary;
using System.IO;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Validates embedded SPIR-V shader headers without requiring a Vulkan loader, GPU, or glslc.
    /// Shaders are compiled for Vulkan 1.3 / SPIR-V 1.6 because SPIR-V 1.5 subgroup codegen
    /// miscompiles CFM shaders on the Intel Windows Vulkan driver; MoltenVK/Vulkan 1.2 shader
    /// compatibility is tracked separately.
    /// </summary>
    public class VulkanShaderHeaderTests
    {
        private const uint SpirvMagic = 0x07230203u;
        private const uint MaxSpirvVersion = 0x00010600u; // SPIR-V 1.6 (Vulkan 1.3)
        private const int SpirvHeaderBytes = 20; // 5 x 32-bit words

        internal static void ValidateSpirvHeader(ReadOnlySpan<byte> bytes, string shaderName)
        {
            Assert.True(
                bytes.Length >= SpirvHeaderBytes && (bytes.Length & 3) == 0,
                $"Shader '{shaderName}' has invalid SPIR-V byte length {bytes.Length} (must be >= {SpirvHeaderBytes} and 4-byte aligned).");

            uint magic = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(0, 4));
            Assert.True(
                magic == SpirvMagic,
                $"Shader '{shaderName}' has invalid SPIR-V magic 0x{magic:X8} (expected 0x{SpirvMagic:X8}).");

            uint version = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(4, 4));
            Assert.True(
                version <= MaxSpirvVersion,
                $"Shader '{shaderName}' targets SPIR-V {(version >> 16) & 0xFF}.{(version >> 8) & 0xFF} (0x{version:X8}), " +
                $"which exceeds the Vulkan 1.3 ceiling SPIR-V 1.6 (0x{MaxSpirvVersion:X8}). " +
                "Recompile shaders with --target-env=vulkan1.3.");
        }

        [Fact]
        public void AllEmbeddedShaders_HaveValidSpirvHeaderAndVersionAtMost1_6()
        {
            string[] resources = VulkanShaderLibrary.ListEmbedded();
            Assert.NotEmpty(resources);

            var asm = typeof(VulkanShaderLibrary).Assembly;
            foreach (string resourceName in resources)
            {
                using Stream? stream = asm.GetManifestResourceStream(resourceName);
                Assert.NotNull(stream);

                using var ms = new MemoryStream();
                stream!.CopyTo(ms);

                ValidateSpirvHeader(ms.GetBuffer().AsSpan(0, (int)ms.Length), resourceName);
            }
        }

        [Theory]
        [InlineData(0x00010000u)] // SPIR-V 1.0
        [InlineData(0x00010300u)] // SPIR-V 1.3
        [InlineData(0x00010500u)] // SPIR-V 1.5
        [InlineData(0x00010600u)] // SPIR-V 1.6
        public void ValidateSpirvHeader_AcceptsValidMagicAndVersionAtMost1_6(uint version)
        {
            byte[] header = new byte[SpirvHeaderBytes];
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0, 4), SpirvMagic);
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(4, 4), version);

            ValidateSpirvHeader(header, "synthetic.spv");
        }

        [Fact]
        public void ValidateSpirvHeader_RejectsSpirv1_7()
        {
            byte[] header = new byte[SpirvHeaderBytes];
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0, 4), SpirvMagic);
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(4, 4), 0x00010700u);

            var ex = Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => ValidateSpirvHeader(header, "spirv17.spv"));
            Assert.Contains("0x00010700", ex.Message);
            Assert.Contains("0x00010600", ex.Message);
        }

        [Fact]
        public void ValidateSpirvHeader_RejectsInvalidMagic()
        {
            byte[] header = new byte[SpirvHeaderBytes];
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0, 4), 0xDEADBEEFu);
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(4, 4), MaxSpirvVersion);

            var ex = Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => ValidateSpirvHeader(header, "bad_magic.spv"));
            Assert.Contains("0xDEADBEEF", ex.Message);
        }

        [Theory]
        [InlineData(0)]
        [InlineData(7)]
        [InlineData(21)]
        public void ValidateSpirvHeader_RejectsInvalidLength(int length)
        {
            byte[] data = new byte[length];
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => ValidateSpirvHeader(data, "bad_len.spv"));
        }
    }
}

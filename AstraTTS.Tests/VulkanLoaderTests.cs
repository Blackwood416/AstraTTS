using System;
using System.Collections.Generic;
using AstraTTS.Vulkan;
using Vortice.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    public class VulkanLoaderTests
    {
        [Fact]
        public void CandidateLoaders_Windows_ReturnsVulkan1Dll()
        {
            var loaders = VulkanLoader.CandidateLoaders(isWindows: true, isMacOS: false);
            Assert.Equal(new[] { "vulkan-1.dll" }, loaders);
        }

        [Fact]
        public void CandidateLoaders_MacOS_ReturnsSystemAndHomebrewDylibsInOrder()
        {
            var loaders = VulkanLoader.CandidateLoaders(isWindows: false, isMacOS: true);
            Assert.Equal(new[]
            {
                "libvulkan.1.dylib",
                "libvulkan.dylib",
                "/opt/homebrew/lib/libvulkan.1.dylib",
                "/opt/homebrew/lib/libvulkan.dylib",
                "/usr/local/lib/libvulkan.1.dylib",
                "/usr/local/lib/libvulkan.dylib",
            }, loaders);
        }

        [Fact]
        public void CandidateLoaders_Linux_ReturnsSo1ThenSo()
        {
            var loaders = VulkanLoader.CandidateLoaders(isWindows: false, isMacOS: false);
            Assert.Equal(new[] { "libvulkan.so.1", "libvulkan.so" }, loaders);
        }

        [Fact]
        public void CandidateLoaders_CurrentPlatform_MatchesExpectedOsList()
        {
            var loaders = VulkanLoader.CandidateLoaders();
            var expected = VulkanLoader.CandidateLoaders(OperatingSystem.IsWindows(), OperatingSystem.IsMacOS());
            Assert.Equal(expected, loaders);
            Assert.NotEmpty(loaders);
        }

        [Fact]
        public void TryInitialize_FirstCandidateSucceeds_StopsImmediately()
        {
            var attempted = new List<string>();
            bool ok = VulkanLoader.TryInitialize(
                new[] { "loader-a", "loader-b" },
                name =>
                {
                    attempted.Add(name);
                    return VkResult.Success;
                },
                out string loader,
                out VkResult result);

            Assert.True(ok);
            Assert.Equal("loader-a", loader);
            Assert.Equal(VkResult.Success, result);
            Assert.Equal(new[] { "loader-a" }, attempted);
        }

        [Fact]
        public void TryInitialize_IteratesPastResultErrorAndExceptionUntilSuccess()
        {
            var attempted = new List<string>();
            bool ok = VulkanLoader.TryInitialize(
                new[] { "bad-result", "throws-dll-not-found", "good-loader", "never-reached" },
                name =>
                {
                    attempted.Add(name);
                    return name switch
                    {
                        "bad-result" => VkResult.ErrorIncompatibleDriver,
                        "throws-dll-not-found" => throw new DllNotFoundException(name),
                        "good-loader" => VkResult.Success,
                        _ => VkResult.ErrorInitializationFailed,
                    };
                },
                out string loader,
                out VkResult result);

            Assert.True(ok);
            Assert.Equal("good-loader", loader);
            Assert.Equal(VkResult.Success, result);
            Assert.Equal(new[] { "bad-result", "throws-dll-not-found", "good-loader" }, attempted);
        }

        [Fact]
        public void TryInitialize_AllCandidatesReturnError_ReturnsFalseWithLastResultAndFirstLoader()
        {
            var attempted = new List<string>();
            bool ok = VulkanLoader.TryInitialize(
                new[] { "first-loader", "second-loader" },
                name =>
                {
                    attempted.Add(name);
                    return name == "first-loader"
                        ? VkResult.ErrorInitializationFailed
                        : VkResult.ErrorIncompatibleDriver;
                },
                out string loader,
                out VkResult result);

            Assert.False(ok);
            Assert.Equal("first-loader", loader);
            Assert.Equal(VkResult.ErrorIncompatibleDriver, result);
            Assert.Equal(new[] { "first-loader", "second-loader" }, attempted);
        }

        [Fact]
        public void TryInitialize_AllCandidatesThrow_ReturnsFalseWithInitializationFailed()
        {
            var attempted = new List<string>();
            bool ok = VulkanLoader.TryInitialize(
                new[] { "missing-1", "missing-2" },
                name =>
                {
                    attempted.Add(name);
                    throw new DllNotFoundException(name);
                },
                out string loader,
                out VkResult result);

            Assert.False(ok);
            Assert.Equal("missing-1", loader);
            Assert.Equal(VkResult.ErrorInitializationFailed, result);
            Assert.Equal(new[] { "missing-1", "missing-2" }, attempted);
        }

        [Fact]
        public void TryInitialize_EmptyCandidates_ReturnsFalseSafely()
        {
            bool ok = VulkanLoader.TryInitialize(
                Array.Empty<string>(),
                _ => VkResult.Success,
                out string loader,
                out VkResult result);

            Assert.False(ok);
            Assert.Equal("", loader);
            Assert.Equal(VkResult.ErrorInitializationFailed, result);
        }

        [Theory]
        [InlineData(0u, 0u, 0u, 0u, 0u, 0u)]
        [InlineData(1u, 0u, 0u, 1u, 0u, 0u)]
        [InlineData(1u, 1u, 0u, 1u, 1u, 0u)]
        [InlineData(1u, 2u, 0u, 1u, 2u, 0u)]
        [InlineData(1u, 2u, 250u, 1u, 2u, 250u)]
        [InlineData(1u, 3u, 0u, 1u, 3u, 0u)]
        [InlineData(1u, 3u, 1u, 1u, 3u, 0u)]
        [InlineData(1u, 3u, 280u, 1u, 3u, 0u)]
        [InlineData(1u, 4u, 0u, 1u, 3u, 0u)]
        [InlineData(2u, 0u, 0u, 1u, 3u, 0u)]
        public void ClampApplicationApiVersion_RespectsVulkan13Ceiling(
            uint inMajor, uint inMinor, uint inPatch,
            uint expMajor, uint expMinor, uint expPatch)
        {
            var input = new VkVersion(inMajor, inMinor, inPatch);
            var expected = new VkVersion(expMajor, expMinor, expPatch);
            var actual = VulkanLoader.ClampApplicationApiVersion(input);
            Assert.Equal(expected, actual);
        }
    }
}

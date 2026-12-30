using System;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Disposable helper that captures and restores process-global test state
    /// (environment variables and <see cref="NativeBlas.ConfiguredThreads"/>).
    /// </summary>
    internal sealed class GlobalTestStateScope : IDisposable
    {
        private readonly Action _restore;
        private bool _disposed;

        private GlobalTestStateScope(Action restore)
        {
            _restore = restore;
        }

        public static GlobalTestStateScope SetEnv(string name, string? value)
        {
            if (string.IsNullOrEmpty(name))
                throw new ArgumentException("Environment variable name must not be empty.", nameof(name));

            string? previous = Environment.GetEnvironmentVariable(name);
            Environment.SetEnvironmentVariable(name, value);
            return new GlobalTestStateScope(() => Environment.SetEnvironmentVariable(name, previous));
        }

        public static GlobalTestStateScope SetNativeBlasThreads(int threads)
        {
            int previous = NativeBlas.ConfiguredThreads;
            NativeBlas.Initialize(threads);
            return new GlobalTestStateScope(() => NativeBlas.Initialize(previous));
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _restore();
        }
    }

    [Collection("SyntheticSafetensors")]
    public class GlobalTestStateScopeTests
    {
        [Fact]
        public void SetEnv_RestoresPreviousValueOnDispose_AndIsIdempotent()
        {
            const string varName = "ASTRATTS_TEST_SCOPE_TEMP_VAR";
            Assert.Null(Environment.GetEnvironmentVariable(varName));

            var scope = GlobalTestStateScope.SetEnv(varName, "outer");
            try
            {
                Assert.Equal("outer", Environment.GetEnvironmentVariable(varName));
                using (GlobalTestStateScope.SetEnv(varName, "inner"))
                {
                    Assert.Equal("inner", Environment.GetEnvironmentVariable(varName));
                }
                Assert.Equal("outer", Environment.GetEnvironmentVariable(varName));
            }
            finally
            {
                scope.Dispose();
                scope.Dispose();
            }

            Assert.Null(Environment.GetEnvironmentVariable(varName));
        }

        [Fact]
        public void SetNativeBlasThreads_RestoresConfiguredThreadsOnDispose_AndIsIdempotent()
        {
            int original = NativeBlas.ConfiguredThreads;
            int temporary = original == 2 ? 3 : 2;

            var scope = GlobalTestStateScope.SetNativeBlasThreads(temporary);
            try
            {
                Assert.Equal(temporary, NativeBlas.ConfiguredThreads);
            }
            finally
            {
                scope.Dispose();
                scope.Dispose();
            }

            Assert.Equal(original, NativeBlas.ConfiguredThreads);
        }
    }
}

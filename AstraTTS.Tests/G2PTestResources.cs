using System;
using System.IO;
using Xunit;

namespace AstraTTS.Tests
{
    internal static class G2PTestResources
    {
        public static readonly string ProjectDir =
            Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));

        public static bool IsStrictMode
        {
            get
            {
                return IsTruthy(Environment.GetEnvironmentVariable("CI")) ||
                       IsTruthy(Environment.GetEnvironmentVariable("ASTRATTS_REQUIRE_G2P_RESOURCES"));
            }
        }

        private static bool IsTruthy(string? value)
        {
            if (string.IsNullOrWhiteSpace(value)) return false;
            string v = value.Trim();
            return v.Equals("1", StringComparison.OrdinalIgnoreCase) ||
                   v.Equals("true", StringComparison.OrdinalIgnoreCase) ||
                   v.Equals("yes", StringComparison.OrdinalIgnoreCase);
        }

        public static string ResolveSharedDir()
        {
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR");
            if (!string.IsNullOrWhiteSpace(env))
                return Path.GetFullPath(env);
            return Path.Combine(ProjectDir, "resources", "shared");
        }

        public static string? ResolveNeuralG2PModelPath(string sharedDir)
        {
            string nested = Path.Combine(sharedDir, "g2p", "models", "english", "checkpoint20.npz");
            if (File.Exists(nested)) return nested;
            string root = Path.Combine(sharedDir, "g2p", "models", "checkpoint20.npz");
            if (File.Exists(root)) return root;
            return null;
        }

        public static void RequireOrSkip(bool missingCondition, string reason)
        {
            if (!missingCondition) return;

            if (IsStrictMode)
            {
                Assert.Fail(
                    $"[Strict G2P CI Mode] {reason}. " +
                    $"Resolved shared dir: '{ResolveSharedDir()}'. " +
                    "Ensure resources/shared/g2p/ is present or unset CI and ASTRATTS_REQUIRE_G2P_RESOURCES for local runs without G2P dictionaries.");
            }

            Skip.If(true, reason);
        }
    }
}

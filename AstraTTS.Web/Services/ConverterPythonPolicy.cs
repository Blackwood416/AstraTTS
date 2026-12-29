using System.Security;

namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 解析转换器可使用的 Python 解释器，并限制查询参数 python 只能选择白名单内的候选：
    /// 内置 runtime/venv 解析结果、配置项 ConverterPython，以及非 Windows 平台上的 python3/python。
    /// </summary>
    public static class ConverterPythonPolicy
    {
        private sealed record PathOverride(string? Value);

        private static readonly AsyncLocal<PathOverride?> TestPathOverride = new();

        internal static IDisposable OverridePathForTest(string? pathVariable)
        {
            var previous = TestPathOverride.Value;
            TestPathOverride.Value = new PathOverride(pathVariable);
            return new PathOverrideScope(previous);
        }

        private sealed class PathOverrideScope(PathOverride? previous) : IDisposable
        {
            private bool _disposed;

            public void Dispose()
            {
                if (_disposed) return;
                _disposed = true;
                TestPathOverride.Value = previous;
            }
        }

        private static string? GetEffectivePathVariable()
        {
            var overridden = TestPathOverride.Value;
            return overridden is not null
                ? overridden.Value
                : Environment.GetEnvironmentVariable("PATH");
        }

        /// <summary>按平台解析转换器默认使用的 Python：配置优先，其次内置 runtime/venv/python3。</summary>
        public static string ResolveDefaultPython(string converterDir, string? configuredPython)
        {
            if (!string.IsNullOrWhiteSpace(configuredPython)) return configuredPython.Trim();
            return ResolveBundledPython(converterDir);
        }

        /// <summary>Windows 用内嵌 runtime，其他平台优先 venv，最后回退 PATH 中的 python3。</summary>
        public static string ResolveBundledPython(string converterDir)
        {
            if (OperatingSystem.IsWindows())
                return Path.Combine(converterDir, "runtime", "python.exe");

            var localVenv = Path.Combine(converterDir, ".venv", "bin", "python3");
            var dockerVenv = "/opt/venv/bin/python3";
            if (File.Exists(localVenv)) return localVenv;
            if (File.Exists(dockerVenv)) return dockerVenv;
            return "python3";
        }

        /// <summary>
        /// 检查指定的 Python 路径或命令名在当前环境下是否可用（存在且在非 Windows 平台上具备可执行权限）。
        /// 不会启动外部进程，也不会因损坏符号链接、同名目录或不可读 PATH 条目抛出未处理异常。
        /// </summary>
        public static bool IsExecutableAvailable(string? pythonCommand) =>
            TryResolveExecutable(pythonCommand, GetEffectivePathVariable(), out _);

        /// <summary>
        /// 使用显式提供的 PATH 值检查指定的 Python 路径或命令名是否可用。
        /// </summary>
        public static bool IsExecutableAvailable(string? pythonCommand, string? pathVariable) =>
            TryResolveExecutable(pythonCommand, pathVariable, out _);

        /// <summary>
        /// 解析 Python 可执行文件路径（支持绝对路径、相对路径及未带目录分隔符的 PATH 命令名）。
        /// </summary>
        public static bool TryResolveExecutable(string? pythonCommand, out string? resolvedPath) =>
            TryResolveExecutable(pythonCommand, GetEffectivePathVariable(), out resolvedPath);

        /// <summary>
        /// 使用显式提供的 PATH 值解析 Python 可执行文件路径。
        /// </summary>
        public static bool TryResolveExecutable(string? pythonCommand, string? pathVariable, out string? resolvedPath)
        {
            resolvedPath = null;
            if (string.IsNullOrWhiteSpace(pythonCommand)) return false;

            var trimmed = pythonCommand.Trim();
            if (WebInputValidation.ContainsNullChar(trimmed)) return false;

            bool hasDirectorySeparator = trimmed.IndexOf(Path.DirectorySeparatorChar) >= 0
                || trimmed.IndexOf(Path.AltDirectorySeparatorChar) >= 0;

            if (Path.IsPathRooted(trimmed) || hasDirectorySeparator)
            {
                if (!IsExecutableFile(trimmed)) return false;
                resolvedPath = trimmed;
                return true;
            }

            if (string.IsNullOrWhiteSpace(pathVariable)) return false;

            var extensions = GetCommandExtensions(trimmed);
            foreach (var rawDir in pathVariable.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                var dir = rawDir.Trim().Trim('"');
                if (string.IsNullOrEmpty(dir)) continue;

                foreach (var extension in extensions)
                {
                    try
                    {
                        var candidate = Path.Combine(dir, trimmed + extension);
                        if (IsExecutableFile(candidate))
                        {
                            resolvedPath = candidate;
                            return true;
                        }
                    }
                    catch (Exception ex) when (ex is ArgumentException
                        or NotSupportedException
                        or PathTooLongException
                        or IOException
                        or UnauthorizedAccessException
                        or SecurityException)
                    {
                        // 忽略 PATH 中的非法或不可读条目
                    }
                }
            }

            return false;
        }

        private static string[] GetCommandExtensions(string command)
        {
            if (!OperatingSystem.IsWindows())
                return new[] { "" };

            return Path.HasExtension(command)
                ? new[] { "", ".exe", ".cmd", ".bat" }
                : new[] { ".exe", ".cmd", ".bat", "" };
        }

        private static bool IsExecutableFile(string path)
        {
            try
            {
                if (!File.Exists(path)) return false;

                if (OperatingSystem.IsWindows())
                    return true;

                var mode = File.GetUnixFileMode(path);
                const UnixFileMode executeBits =
                    UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute;
                return (mode & executeBits) != 0;
            }
            catch (Exception ex) when (ex is ArgumentException
                or NotSupportedException
                or PathTooLongException
                or IOException
                or UnauthorizedAccessException
                or SecurityException
                or PlatformNotSupportedException)
            {
                return false;
            }
        }

        /// <summary>返回允许的解释器候选列表（路径或可执行文件名）。</summary>
        public static IReadOnlyList<string> GetAllowedCandidates(string converterDir, string? configuredPython)
        {
            var candidates = new List<string>();
            void Add(string? value)
            {
                if (string.IsNullOrWhiteSpace(value)) return;
                var trimmed = value.Trim();
                if (!candidates.Any(c => string.Equals(c, trimmed, StringComparison.Ordinal)))
                    candidates.Add(trimmed);
            }

            Add(ResolveBundledPython(converterDir));
            Add(configuredPython);
            if (!OperatingSystem.IsWindows())
            {
                Add("python3");
                Add("python");
            }
            return candidates;
        }

        /// <summary>
        /// 校验请求指定的 python 参数。为空时返回默认解释器；
        /// 非空时必须与候选完全匹配（路径比较在 Windows 下大小写不敏感）或等于允许的可执行文件名。
        /// </summary>
        public static bool TryResolveAllowedPython(
            string? requestedPython,
            string converterDir,
            string? configuredPython,
            out string resolvedPython,
            out string? error)
        {
            resolvedPython = string.Empty;
            error = null;

            if (string.IsNullOrWhiteSpace(requestedPython))
            {
                resolvedPython = ResolveDefaultPython(converterDir, configuredPython);
                return true;
            }

            var requested = requestedPython.Trim();
            if (WebInputValidation.ContainsNullChar(requested))
            {
                error = "Python 解释器路径包含非法字符。";
                return false;
            }

            var comparison = OperatingSystem.IsWindows()
                ? StringComparison.OrdinalIgnoreCase
                : StringComparison.Ordinal;

            foreach (var candidate in GetAllowedCandidates(converterDir, configuredPython))
            {
                if (string.Equals(requested, candidate, comparison))
                {
                    resolvedPython = NormalizeCandidate(candidate);
                    return true;
                }

                if (Path.IsPathRooted(requested) && Path.IsPathRooted(candidate))
                {
                    try
                    {
                        var requestedFull = Path.TrimEndingDirectorySeparator(Path.GetFullPath(requested));
                        var candidateFull = Path.TrimEndingDirectorySeparator(Path.GetFullPath(candidate));
                        if (string.Equals(requestedFull, candidateFull, comparison))
                        {
                            resolvedPython = candidateFull;
                            return true;
                        }
                    }
                    catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
                    {
                        // 非法路径按不匹配处理
                    }
                }
            }

            error = $"不允许的 Python 解释器: {requested}。仅允许使用内置 runtime、配置项 ConverterPython 指定的解释器，或系统 python3/python。";
            return false;
        }

        private static string NormalizeCandidate(string candidate)
        {
            if (!Path.IsPathRooted(candidate)) return candidate;
            try
            {
                return Path.GetFullPath(candidate);
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
            {
                return candidate;
            }
        }
    }
}

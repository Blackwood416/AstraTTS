namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 解析转换器可使用的 Python 解释器，并限制查询参数 python 只能选择白名单内的候选：
    /// 内置 runtime/venv 解析结果、配置项 ConverterPython，以及非 Windows 平台上的 python3/python。
    /// </summary>
    public static class ConverterPythonPolicy
    {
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

namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 解析 V5 转换器可使用的 GPT-SoVITS 上游源码目录，并限制查询参数 upstream 只能选择服务端白名单：
    /// 磁盘配置项 ConverterUpstream 或服务端环境变量 GPT_SOVITS_UPSTREAM。
    /// </summary>
    public static class ConverterUpstreamPolicy
    {
        public const string UpstreamEnvVar = "GPT_SOVITS_UPSTREAM";

        /// <summary>解析默认上游目录：优先配置项 ConverterUpstream，其次环境变量 GPT_SOVITS_UPSTREAM。</summary>
        public static string? ResolveDefaultUpstream(
            string? configuredUpstream,
            Func<string, string?>? getEnvironmentVariable = null)
        {
            if (!string.IsNullOrWhiteSpace(configuredUpstream))
                return NormalizeCandidate(configuredUpstream.Trim());

            var getter = getEnvironmentVariable ?? Environment.GetEnvironmentVariable;
            var envUpstream = getter(UpstreamEnvVar);
            if (!string.IsNullOrWhiteSpace(envUpstream))
                return NormalizeCandidate(envUpstream.Trim());

            return null;
        }

        /// <summary>返回允许的上游目录白名单（来自 ConverterUpstream 与 GPT_SOVITS_UPSTREAM）。</summary>
        public static IReadOnlyList<string> GetAllowedCandidates(
            string? configuredUpstream,
            Func<string, string?>? getEnvironmentVariable = null)
        {
            var candidates = new List<string>();
            var comparison = OperatingSystem.IsWindows()
                ? StringComparison.OrdinalIgnoreCase
                : StringComparison.Ordinal;

            void Add(string? value)
            {
                if (string.IsNullOrWhiteSpace(value)) return;
                var trimmed = value.Trim();
                if (WebInputValidation.ContainsNullChar(trimmed)) return;
                if (!candidates.Any(c => string.Equals(c, trimmed, comparison)))
                    candidates.Add(trimmed);
            }

            Add(configuredUpstream);
            var getter = getEnvironmentVariable ?? Environment.GetEnvironmentVariable;
            Add(getter(UpstreamEnvVar));
            return candidates;
        }

        /// <summary>
        /// 校验请求指定的 upstream 参数。为空时返回服务端默认上游目录（可为 null）；
        /// 非空时必须与服务端白名单（ConverterUpstream 或 GPT_SOVITS_UPSTREAM）完全匹配。
        /// </summary>
        public static bool TryResolveAllowedUpstream(
            string? requestedUpstream,
            string? configuredUpstream,
            out string? resolvedUpstream,
            out string? error,
            Func<string, string?>? getEnvironmentVariable = null)
        {
            resolvedUpstream = null;
            error = null;

            if (string.IsNullOrWhiteSpace(requestedUpstream))
            {
                resolvedUpstream = ResolveDefaultUpstream(configuredUpstream, getEnvironmentVariable);
                return true;
            }

            var requested = requestedUpstream.Trim();
            if (WebInputValidation.ContainsNullChar(requested))
            {
                error = "上游目录路径包含非法字符。";
                return false;
            }

            var comparison = OperatingSystem.IsWindows()
                ? StringComparison.OrdinalIgnoreCase
                : StringComparison.Ordinal;

            foreach (var candidate in GetAllowedCandidates(configuredUpstream, getEnvironmentVariable))
            {
                if (string.Equals(requested, candidate, comparison))
                {
                    resolvedUpstream = NormalizeCandidate(candidate);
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
                            resolvedUpstream = candidateFull;
                            return true;
                        }
                    }
                    catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
                    {
                        // 非法路径按不匹配处理
                    }
                }
            }

            error = "不允许的上游源码目录。仅允许使用服务端 config.yaml 的 ConverterUpstream 或环境变量 GPT_SOVITS_UPSTREAM 指定的目录。";
            return false;
        }

        private static string NormalizeCandidate(string candidate)
        {
            if (!Path.IsPathRooted(candidate)) return candidate;
            try
            {
                return Path.TrimEndingDirectorySeparator(Path.GetFullPath(candidate));
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
            {
                return candidate;
            }
        }
    }
}

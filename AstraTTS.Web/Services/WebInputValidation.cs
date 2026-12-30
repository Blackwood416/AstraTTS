using AstraTTS.Core.Config;
using AstraTTS.Core.Core;

namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 管理端点的路径与标识符校验辅助方法。纯静态、无副作用，便于单元测试。
    /// 资源 ID 与符号链接感知的根目录约束委托给 <see cref="ResourcePathSecurity"/>。
    /// </summary>
    public static class WebInputValidation
    {
        public const int MaxResourceIdLength = ResourcePathSecurity.MaxResourceIdLength;

        /// <summary>
        /// 校验 avatarId / referenceId / modelId / 目标目录 ID：仅允许 [A-Za-z0-9_.-]+，
        /// 拒绝空值、路径分隔符、".." 以及单独的 "."。
        /// </summary>
        public static bool IsValidResourceId(string? id) => ResourcePathSecurity.IsValidResourceId(id);

        /// <summary>
        /// 判断已解析的路径是否位于根目录之内（含根目录本身，含符号链接解析）。
        /// </summary>
        public static bool IsPathWithinRoot(string? path, string? root) => ResourcePathSecurity.IsPathWithinRoot(path, root);

        /// <summary>
        /// 判断两个路径在规范化并解析符号链接后是否指向同一位置。
        /// Windows 与 macOS 下按大小写不敏感比较，其它平台大小写敏感。
        /// </summary>
        public static bool IsSamePath(string? pathA, string? pathB) => ResourcePathSecurity.IsSamePath(pathA, pathB);

        /// <summary>
        /// 判断两个路径在规范化并解析符号链接后是否指向同一位置（显式指定是否忽略大小写，便于跨平台单元测试）。
        /// </summary>
        public static bool IsSamePath(string? pathA, string? pathB, bool ignoreCase) =>
            ResourcePathSecurity.IsSamePath(pathA, pathB, ignoreCase);

        /// <summary>路径字符串是否包含 NUL 字符。</summary>
        public static bool ContainsNullChar(string? value) => ResourcePathSecurity.ContainsNullChar(value);

        /// <summary>
        /// 路径是否包含 ".." 段（同时识别 '/' 与 '\' 两种分隔符，跨平台安全）。
        /// </summary>
        public static bool HasTraversalSegment(string? path) => ResourcePathSecurity.HasTraversalSegment(path);

        /// <summary>
        /// 集中校验通过 HTTP 提交的完整配置中的资源 ID 与路径字段，确保所有路径严格约束在 ResourcesDir 之内。
        /// </summary>
        public static bool TryValidateConfigForMutation(TTSConfig? config, out string? error)
        {
            error = null;
            if (config == null)
            {
                error = "Configuration payload is empty.";
                return false;
            }

            if (!IsValidResourceId(config.DefaultAvatarId))
            {
                error = "DefaultAvatarId may only contain letters, digits, '_', '-', '.' (no path separators or '..').";
                return false;
            }

            if (!ResourcePathSecurity.TryResolveResourceDirectory(config.ModelsV1BaseDir, config.DefaultAvatarId, out _, out _)
                || !ResourcePathSecurity.TryResolveResourceDirectory(config.ModelsV2BaseDir, config.DefaultAvatarId, out _, out _))
            {
                error = "DefaultAvatarId resolves outside the configured model directory.";
                return false;
            }

            if (!string.IsNullOrWhiteSpace(config.G2P?.CustomDictPath))
            {
                if (!ResourcePathSecurity.TryResolveRelativePathWithinRoot(config.G2P!.CustomDictPath, config.SharedDir, out _, out var dictError))
                {
                    error = $"Invalid G2P.CustomDictPath: {dictError}";
                    return false;
                }
            }

            if (!string.IsNullOrWhiteSpace(config.V2Accelerator))
            {
                var accel = config.V2Accelerator.Trim().ToLowerInvariant();
                if (accel != "cpu" && accel != "auto" && accel != "vulkan")
                {
                    error = "V2Accelerator must be one of: cpu, auto, vulkan.";
                    return false;
                }
            }
            if (!string.IsNullOrWhiteSpace(config.VulkanPrecision))
            {
                var precision = config.VulkanPrecision.Trim().ToLowerInvariant();
                if (precision != "f32" && precision != "fp16" && precision != "auto")
                {
                    error = "VulkanPrecision must be one of: f32, fp16, auto.";
                    return false;
                }
            }

            if (AstraTTS.Core.Utils.AudioHelper.ValidateReferenceSslPaddingSettings(
                config.ReferenceSslTrailingSilenceMs,
                config.ReferenceSslSilenceThresholdDb) is { } sslPaddingError)
            {
                error = sslPaddingError;
                return false;
            }

            var inference = config.Inference ?? new TTSConfig.InferenceConfig();
            if (inference.QualityGuardMaxSilenceMs < 0 || inference.QualityGuardMaxSilenceMs > 30000)
            {
                error = "Inference.QualityGuardMaxSilenceMs must be between 0 and 30000.";
                return false;
            }
            if (inference.QualityGuardMaxIdenticalTokens < 0 || inference.QualityGuardMaxIdenticalTokens > 512)
            {
                error = "Inference.QualityGuardMaxIdenticalTokens must be between 0 and 512.";
                return false;
            }
            if (inference.QualityGuardNoiseCollapseMs < 0 || inference.QualityGuardNoiseCollapseMs > 10000
                || inference.QualityGuardSibilanceMs < 0 || inference.QualityGuardSibilanceMs > 10000)
            {
                error = "Inference quality guard anomaly durations must be between 0 and 10000 ms.";
                return false;
            }
            if (inference.QualityGuardMaxRetries < 0 || inference.QualityGuardMaxRetries > 5)
            {
                error = "Inference.QualityGuardMaxRetries must be between 0 and 5.";
                return false;
            }

            if (config.Avatars != null)
            {
                foreach (var avatar in config.Avatars)
                {
                    if (!TryValidateAvatarForMutation(avatar, config, out error))
                        return false;
                }
            }

            return true;
        }

        /// <summary>
        /// 集中校验通过 HTTP 添加/更新的 Avatar（含 Id、ModelId、DefaultReferenceId 与全部 References）。
        /// </summary>
        public static bool TryValidateAvatarForMutation(Avatar? avatar, TTSConfig config, out string? error)
        {
            error = null;
            if (avatar == null)
            {
                error = "Avatar body is required.";
                return false;
            }

            if (!IsValidResourceId(avatar.Id))
            {
                error = "Avatar ID is required and may only contain letters, digits, '_', '-', '.' (no path separators or '..').";
                return false;
            }

            if (!ResourcePathSecurity.TryResolveResourceDirectory(config.AvatarsDir, avatar.Id, out _, out _))
            {
                error = "Avatar directory resolves outside AvatarsDir.";
                return false;
            }

            if (!ResourcePathSecurity.TryResolveResourceDirectory(config.ModelsV1BaseDir, avatar.Id, out _, out _)
                || !ResourcePathSecurity.TryResolveResourceDirectory(config.ModelsV2BaseDir, avatar.Id, out _, out _))
            {
                error = "Avatar model directory resolves outside the configured model directory.";
                return false;
            }

            if (!string.IsNullOrWhiteSpace(avatar.ModelId))
            {
                var trimmedModelId = avatar.ModelId.Trim();
                if (!IsValidResourceId(trimmedModelId))
                {
                    error = "ModelId may only contain letters, digits, '_', '-', '.' (no path separators or '..').";
                    return false;
                }

                if (!ResourcePathSecurity.TryResolveResourceDirectory(config.ModelsV1BaseDir, trimmedModelId, out _, out _)
                    || !ResourcePathSecurity.TryResolveResourceDirectory(config.ModelsV2BaseDir, trimmedModelId, out _, out _))
                {
                    error = "ModelId resolves outside the configured model directory.";
                    return false;
                }
            }

            if (!string.IsNullOrWhiteSpace(avatar.DefaultReferenceId)
                && !IsValidResourceId(avatar.DefaultReferenceId))
            {
                error = "DefaultReferenceId may only contain letters, digits, '_', '-', '.' (no path separators or '..').";
                return false;
            }

            if (avatar.References != null)
            {
                foreach (var reference in avatar.References)
                {
                    if (!TryValidateReferenceForMutation(avatar.Id, reference, config, out error))
                        return false;
                }
            }

            return true;
        }

        /// <summary>
        /// 集中校验通过 HTTP 添加/更新的 ReferenceAudio（含 avatarId、reference.Id 与 AudioPath 相对路径约束）。
        /// </summary>
        public static bool TryValidateReferenceForMutation(string? avatarId, ReferenceAudio? reference, TTSConfig config, out string? error)
        {
            error = null;
            if (!IsValidResourceId(avatarId))
            {
                error = "Invalid avatar ID.";
                return false;
            }

            if (!ResourcePathSecurity.TryResolveResourceDirectory(config.AvatarsDir, avatarId, out _, out _))
            {
                error = "Avatar directory resolves outside AvatarsDir.";
                return false;
            }

            if (reference == null || !IsValidResourceId(reference.Id))
            {
                error = "Reference IDs may only contain letters, digits, '_', '-', '.' (no path separators or '..').";
                return false;
            }

            if (!string.IsNullOrWhiteSpace(reference.AudioPath))
            {
                if (!ResourcePathSecurity.TryResolveReferenceAudioPath(config.AvatarsDir, avatarId, reference.AudioPath, out _, out var audioError))
                {
                    error = $"Invalid reference AudioPath: {audioError}";
                    return false;
                }
            }

            return true;
        }

        /// <summary>
        /// 校验 fs/browse 的文件名匹配模式：拒绝路径分隔符、NUL 与非法文件名字符，
        /// 但允许通配符 '*' 与 '?'。
        /// </summary>
        public static bool IsValidBrowsePattern(string? pattern)
        {
            if (string.IsNullOrEmpty(pattern) || pattern.Length > 256) return false;
            var invalidChars = Path.GetInvalidFileNameChars();
            foreach (char c in pattern)
            {
                if (c == '*' || c == '?') continue;
                if (c == '/' || c == '\\' || c == '\0') return false;
                if (Array.IndexOf(invalidChars, c) >= 0) return false;
            }
            return true;
        }

        /// <summary>
        /// 归一化浏览路径：在 Windows 上将裸盘符（如 "C:"）规范化为根目录 "C:\"，
        /// 避免 Path.GetFullPath("C:") 按进程当前工作目录解析。
        /// </summary>
        public static string NormalizeBrowsePath(string path) =>
            NormalizeBrowsePath(path, OperatingSystem.IsWindows());

        /// <summary>
        /// 归一化浏览路径（显式指定是否为 Windows，便于跨平台单元测试）。
        /// </summary>
        public static string NormalizeBrowsePath(string path, bool isWindows)
        {
            if (isWindows
                && path.Length == 2
                && char.IsAsciiLetter(path[0])
                && path[1] == ':')
            {
                return path + "\\";
            }
            return path;
        }

        /// <summary>
        /// 计算 fs/browse 返回的根目录/驱动器导航列表：
        /// - 配置了 AllowedBrowseRoots 时，仅返回其中实际存在的白名单目录；
        /// - 未配置白名单时，Windows 仅返回就绪的本地/可移动/网络驱动器，非 Windows 仅返回 "/"。
        /// </summary>
        public static string[] GetBrowseDrives(
            IReadOnlyList<string> allowedRoots,
            bool isWindows,
            Func<string, bool>? directoryExists = null,
            IEnumerable<(string Name, DriveType DriveType, bool IsReady)>? hostDrives = null)
        {
            var exists = directoryExists ?? Directory.Exists;

            if (allowedRoots != null && allowedRoots.Count > 0)
            {
                return allowedRoots
                    .Where(root => !string.IsNullOrWhiteSpace(root) && exists(root))
                    .ToArray();
            }

            if (!isWindows)
            {
                return new[] { "/" };
            }

            IEnumerable<(string Name, DriveType DriveType, bool IsReady)> drives = hostDrives ?? EnumerateHostDrives();
            return drives
                .Where(d => d.IsReady && IsBrowsableWindowsDriveType(d.DriveType))
                .Select(d => d.Name)
                .ToArray();
        }

        private static bool IsBrowsableWindowsDriveType(DriveType driveType) =>
            driveType is DriveType.Fixed or DriveType.Removable or DriveType.Network;

        private static IEnumerable<(string Name, DriveType DriveType, bool IsReady)> EnumerateHostDrives()
        {
            DriveInfo[] allDrives;
            try
            {
                allDrives = DriveInfo.GetDrives();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                yield break;
            }

            foreach (var d in allDrives)
            {
                string name;
                DriveType driveType;
                bool isReady;
                try
                {
                    name = d.Name;
                    driveType = d.DriveType;
                    isReady = d.IsReady;
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    continue;
                }

                yield return (name, driveType, isReady);
            }
        }

        /// <summary>
        /// 将配置中的 AllowedBrowseRoots 归一化为绝对路径；相对路径按应用基目录解析，
        /// 无效项忽略。返回列表为空表示未配置有效白名单。
        /// </summary>
        public static List<string> NormalizeBrowseRoots(IEnumerable<string>? roots)
        {
            var result = new List<string>();
            if (roots == null) return result;
            foreach (var root in roots)
            {
                if (string.IsNullOrWhiteSpace(root) || ContainsNullChar(root)) continue;
                try
                {
                    var candidate = Path.IsPathRooted(root)
                        ? root
                        : Path.Combine(AppDomain.CurrentDomain.BaseDirectory, root);
                    var full = Path.TrimEndingDirectorySeparator(Path.GetFullPath(candidate));
                    if (!result.Contains(full, OperatingSystem.IsWindows()
                        ? StringComparer.OrdinalIgnoreCase
                        : StringComparer.Ordinal))
                    {
                        result.Add(full);
                    }
                }
                catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
                {
                    // 忽略无法解析的白名单条目
                }
            }
            return result;
        }

        /// <summary>
        /// 校验绝对路径是否满足 AllowedBrowseRoots 白名单（含符号链接解析）。
        /// 当未配置白名单时放行；当配置了非空白项但无有效路径，或目标路径位于白名单之外时返回 false。
        /// </summary>
        public static bool TryValidateBrowseRoot(
            string fullPath,
            IEnumerable<string>? configuredRoots,
            out string? error)
        {
            error = null;
            var hasAllowListConfig = configuredRoots != null && configuredRoots.Any(r => !string.IsNullOrWhiteSpace(r));
            var allowedRoots = NormalizeBrowseRoots(configuredRoots);

            if (hasAllowListConfig && allowedRoots.Count == 0)
            {
                error = "No valid allowed browse roots are configured.";
                return false;
            }

            if (allowedRoots.Count > 0
                && !allowedRoots.Any(root => IsPathWithinRoot(fullPath, root)))
            {
                error = "Path is outside allowed browse roots.";
                return false;
            }

            return true;
        }
    }
}

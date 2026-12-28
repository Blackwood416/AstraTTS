namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 管理端点的路径与标识符校验辅助方法。纯静态、无副作用，便于单元测试。
    /// </summary>
    public static class WebInputValidation
    {
        public const int MaxResourceIdLength = 128;

        /// <summary>
        /// 校验 avatarId / referenceId / 目标目录 ID：仅允许 [A-Za-z0-9_.-]+，
        /// 拒绝空值、路径分隔符、".." 以及单独的 "."。
        /// </summary>
        public static bool IsValidResourceId(string? id)
        {
            if (string.IsNullOrEmpty(id) || id.Length > MaxResourceIdLength) return false;
            if (id == "." || id == ".." || id.Contains("..", StringComparison.Ordinal)) return false;
            foreach (char c in id)
            {
                bool allowed = (c >= 'a' && c <= 'z')
                    || (c >= 'A' && c <= 'Z')
                    || (c >= '0' && c <= '9')
                    || c == '_' || c == '-' || c == '.';
                if (!allowed) return false;
            }
            return true;
        }

        /// <summary>
        /// 判断已解析的路径是否位于根目录之内（含根目录本身）。
        /// 比较前对两侧执行 Path.GetFullPath，解析已存在路径中的符号链接/目录联接（realpath），
        /// 并使用目录分隔符边界避免 "resources_evil" 误判。
        /// Windows 下大小写不敏感，其它平台大小写敏感。
        /// </summary>
        public static bool IsPathWithinRoot(string? path, string? root)
        {
            if (string.IsNullOrWhiteSpace(path) || string.IsNullOrWhiteSpace(root)) return false;
            try
            {
                var fullPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
                var fullRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(root));
                if (!IsLexicallyWithin(fullPath, fullRoot)) return false;

                // 词法检查通过后继续解析符号链接，防止 root 内的链接指向外部目录。
                var realPath = Path.TrimEndingDirectorySeparator(ResolveRealPath(fullPath, 0));
                var realRoot = Path.TrimEndingDirectorySeparator(ResolveRealPath(fullRoot, 0));
                return IsLexicallyWithin(realPath, realRoot);
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException
                                           or IOException or UnauthorizedAccessException)
            {
                return false;
            }
        }

        /// <summary>
        /// 判断两个路径在规范化并解析符号链接后是否指向同一位置。
        /// Windows 与 macOS 下按大小写不敏感比较，其它平台大小写敏感。
        /// </summary>
        public static bool IsSamePath(string? pathA, string? pathB) =>
            IsSamePath(pathA, pathB, OperatingSystem.IsWindows() || OperatingSystem.IsMacOS());

        /// <summary>
        /// 判断两个路径在规范化并解析符号链接后是否指向同一位置（显式指定是否忽略大小写，便于跨平台单元测试）。
        /// </summary>
        public static bool IsSamePath(string? pathA, string? pathB, bool ignoreCase)
        {
            if (string.IsNullOrWhiteSpace(pathA) || string.IsNullOrWhiteSpace(pathB)) return false;
            try
            {
                var comparison = ignoreCase
                    ? StringComparison.OrdinalIgnoreCase
                    : StringComparison.Ordinal;

                var fullA = Path.TrimEndingDirectorySeparator(Path.GetFullPath(pathA));
                var fullB = Path.TrimEndingDirectorySeparator(Path.GetFullPath(pathB));
                if (string.Equals(fullA, fullB, comparison)) return true;

                var realA = Path.TrimEndingDirectorySeparator(ResolveRealPath(fullA, 0));
                var realB = Path.TrimEndingDirectorySeparator(ResolveRealPath(fullB, 0));
                return string.Equals(realA, realB, comparison);
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException
                                           or IOException or UnauthorizedAccessException)
            {
                return false;
            }
        }

        private static bool IsLexicallyWithin(string fullPath, string fullRoot)
        {
            var comparison = OperatingSystem.IsWindows()
                ? StringComparison.OrdinalIgnoreCase
                : StringComparison.Ordinal;

            if (string.Equals(fullPath, fullRoot, comparison)) return true;

            // 根目录（如 "/" 或 "C:\"）保留尾部分隔符；其余补一个分隔符再比较前缀。
            var rootWithSeparator = fullRoot.EndsWith(Path.DirectorySeparatorChar)
                || fullRoot.EndsWith(Path.AltDirectorySeparatorChar)
                ? fullRoot
                : fullRoot + Path.DirectorySeparatorChar;

            return fullPath.StartsWith(rootWithSeparator, comparison);
        }

        /// <summary>
        /// 逐段解析绝对路径中的符号链接/目录联接（已存在段），不存在的尾部保持词法拼接。
        /// 最多跟随 32 层链接，超过则抛出 IOException 由调用方拒绝。
        /// </summary>
        private static string ResolveRealPath(string fullPath, int depth)
        {
            if (depth > 32) throw new IOException("Too many symbolic links in path.");

            string? pathRoot = Path.GetPathRoot(fullPath);
            if (string.IsNullOrEmpty(pathRoot)) return fullPath;

            string current = pathRoot;
            string remainder = fullPath.Substring(pathRoot.Length);
            var segments = remainder.Split(
                new[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar },
                StringSplitOptions.RemoveEmptyEntries);

            foreach (var segment in segments)
            {
                string next = Path.Combine(current, segment);
                string? linkTarget = TryGetLinkTarget(next);
                if (linkTarget != null)
                {
                    string targetFull = Path.IsPathRooted(linkTarget)
                        ? linkTarget
                        : Path.Combine(Path.GetDirectoryName(next) ?? current, linkTarget);
                    current = ResolveRealPath(Path.GetFullPath(targetFull), depth + 1);
                }
                else
                {
                    current = next;
                }
            }

            return Path.GetFullPath(current);
        }

        private static string? TryGetLinkTarget(string path)
        {
            FileSystemInfo? info = null;
            try
            {
                var attributes = File.GetAttributes(path);
                if ((attributes & FileAttributes.Directory) != 0)
                    info = new DirectoryInfo(path);
                else
                    info = new FileInfo(path);
            }
            catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException
                                           or IOException or UnauthorizedAccessException)
            {
                return null;
            }

            if (info.LinkTarget == null) return null;
            try
            {
                var final = info.ResolveLinkTarget(returnFinalTarget: true);
                return final?.FullName ?? info.LinkTarget;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // 损坏/悬空链接：仍返回其字面目标，交给上层按目标路径做包含判断。
                return info.LinkTarget;
            }
        }

        /// <summary>路径字符串是否包含 NUL 字符。</summary>
        public static bool ContainsNullChar(string? value) => value != null && value.Contains('\0');

        /// <summary>
        /// 路径是否包含 ".." 段（同时识别 '/' 与 '\' 两种分隔符，跨平台安全）。
        /// </summary>
        public static bool HasTraversalSegment(string? path)
        {
            if (string.IsNullOrEmpty(path)) return false;
            var segments = path.Split('/', '\\');
            foreach (var segment in segments)
            {
                if (segment == "..") return true;
            }
            return false;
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

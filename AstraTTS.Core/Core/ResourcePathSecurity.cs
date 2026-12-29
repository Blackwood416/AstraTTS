namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 共享的资源标识符校验与符号链接感知的根目录路径约束工具。
    /// 纯静态、无副作用，供 Core 路径解析与 Web 管理端点边界校验共同使用。
    /// </summary>
    public static class ResourcePathSecurity
    {
        public const int MaxResourceIdLength = 128;

        /// <summary>
        /// 校验资源 ID（avatarId / modelId / referenceId / 目录名）：仅允许 [A-Za-z0-9_.-]+，
        /// 拒绝空值、超长、路径分隔符、".." 以及单独的 "."。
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
        /// 判断路径是否为绝对路径、以路径分隔符开头，或包含 Windows 盘符前缀（如 "C:"、"C:\foo"），
        /// 跨平台一致拒绝。
        /// </summary>
        public static bool IsRootedOrDriveQualified(string? path)
        {
            if (string.IsNullOrEmpty(path)) return false;
            if (Path.IsPathRooted(path)) return true;
            if (path[0] == '/' || path[0] == '\\') return true;
            if (path.Length >= 2 && char.IsAsciiLetter(path[0]) && path[1] == ':') return true;
            return false;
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

        /// <summary>
        /// 校验资源 ID 并将其解析为 baseDir 下的直接子目录，同时验证符号链接未逃逸出 baseDir。
        /// </summary>
        public static bool TryResolveResourceDirectory(
            string? baseDir,
            string? resourceId,
            out string resolvedDir,
            out string? error)
        {
            resolvedDir = string.Empty;
            error = null;

            if (string.IsNullOrWhiteSpace(baseDir))
            {
                error = "Base directory is not configured.";
                return false;
            }

            if (!IsValidResourceId(resourceId))
            {
                error = "Resource ID may only contain letters, digits, '_', '-', '.' (no path separators or '..').";
                return false;
            }

            try
            {
                var candidate = Path.Combine(baseDir, resourceId!);
                if (!IsPathWithinRoot(candidate, baseDir))
                {
                    error = "Resource directory escapes its allowed root.";
                    return false;
                }

                resolvedDir = Path.GetFullPath(candidate);
                return true;
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException
                                           or IOException or UnauthorizedAccessException)
            {
                error = "Resource directory path is invalid.";
                return false;
            }
        }

        /// <summary>
        /// 校验相对路径并将其解析到 root 目录之内（拒绝 NUL、绝对路径、盘符前缀、".." 遍历以及符号链接逃逸）。
        /// </summary>
        public static bool TryResolveRelativePathWithinRoot(
            string? relativePath,
            string? root,
            out string resolvedPath,
            out string? error)
        {
            resolvedPath = string.Empty;
            error = null;

            if (string.IsNullOrWhiteSpace(root))
            {
                error = "Root directory is not configured.";
                return false;
            }

            if (string.IsNullOrWhiteSpace(relativePath))
            {
                error = "Path must not be empty.";
                return false;
            }

            if (ContainsNullChar(relativePath))
            {
                error = "Path must not contain NUL characters.";
                return false;
            }

            if (IsRootedOrDriveQualified(relativePath))
            {
                error = "Path must be relative and must not contain a root or drive prefix.";
                return false;
            }

            if (HasTraversalSegment(relativePath))
            {
                error = "Path must not contain '..' traversal segments.";
                return false;
            }

            try
            {
                var candidate = Path.Combine(root, relativePath);
                if (!IsPathWithinRoot(candidate, root))
                {
                    error = "Path resolves outside its allowed root directory.";
                    return false;
                }

                resolvedPath = Path.GetFullPath(candidate);
                return true;
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException
                                           or IOException or UnauthorizedAccessException)
            {
                error = "Path is invalid.";
                return false;
            }
        }

        /// <summary>
        /// 严格在 {avatarsDir}/{avatarId}/references 下解析参考音频相对路径，
        /// 校验 avatarId、references 目录以及音频文件本身均未通过词法或符号链接逃逸。
        /// </summary>
        public static bool TryResolveReferenceAudioPath(
            string? avatarsDir,
            string? avatarId,
            string? audioPath,
            out string resolvedPath,
            out string? error)
        {
            resolvedPath = string.Empty;
            error = null;

            if (!TryResolveResourceDirectory(avatarsDir, avatarId, out var avatarDir, out var avatarError))
            {
                error = avatarError ?? "Invalid avatar ID.";
                return false;
            }

            var refsDir = Path.Combine(avatarDir, "references");
            if (!IsPathWithinRoot(refsDir, avatarDir))
            {
                error = "Avatar references directory escapes its allowed root.";
                return false;
            }

            if (!TryResolveRelativePathWithinRoot(audioPath, refsDir, out resolvedPath, out var audioError))
            {
                error = audioError ?? "Invalid reference audio path.";
                return false;
            }

            if (!IsPathWithinRoot(resolvedPath, avatarsDir))
            {
                resolvedPath = string.Empty;
                error = "Reference audio path escapes the avatars root directory.";
                return false;
            }

            return true;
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
                // 悬空符号链接在 Linux 上会让 File.GetAttributes (stat) 抛出 FileNotFoundException；
                // 回退到 lstat 语义读取 LinkTarget，确保指向不存在外部目标的悬空链接同样被拒绝。
                try
                {
                    var fi = new FileInfo(path);
                    if (fi.LinkTarget != null)
                        return fi.LinkTarget;
                }
                catch (Exception linkEx) when (linkEx is IOException or UnauthorizedAccessException
                                                   or ArgumentException or NotSupportedException)
                {
                    // 忽略无法读取的链接
                }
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
    }
}

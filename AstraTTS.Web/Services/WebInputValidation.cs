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
        /// 比较前对两侧执行 Path.GetFullPath，并使用目录分隔符边界避免 "resources_evil" 误判。
        /// Windows 下大小写不敏感，其它平台大小写敏感。
        /// </summary>
        public static bool IsPathWithinRoot(string? path, string? root)
        {
            if (string.IsNullOrWhiteSpace(path) || string.IsNullOrWhiteSpace(root)) return false;
            try
            {
                var comparison = OperatingSystem.IsWindows()
                    ? StringComparison.OrdinalIgnoreCase
                    : StringComparison.Ordinal;

                var fullPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
                var fullRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(root));

                if (string.Equals(fullPath, fullRoot, comparison)) return true;

                // 根目录（如 "/" 或 "C:\"）保留尾部分隔符；其余补一个分隔符再比较前缀。
                var rootWithSeparator = fullRoot.EndsWith(Path.DirectorySeparatorChar)
                    || fullRoot.EndsWith(Path.AltDirectorySeparatorChar)
                    ? fullRoot
                    : fullRoot + Path.DirectorySeparatorChar;

                return fullPath.StartsWith(rootWithSeparator, comparison);
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
            {
                return false;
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
    }
}

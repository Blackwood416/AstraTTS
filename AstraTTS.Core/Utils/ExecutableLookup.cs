using System;
using System.Collections.Generic;
using System.IO;

namespace AstraTTS.Core.Utils
{
    /// <summary>
    /// 跨平台可执行文件查找工具：统一处理 PATH 拆分、Windows .exe 后缀、
    /// macOS Homebrew 目录回退（Finder 启动 .app 时 PATH 精简）及额外搜索目录。
    /// </summary>
    public static class ExecutableLookup
    {
        /// <summary>macOS Homebrew 默认安装目录（Apple Silicon 与 Intel）。</summary>
        public static readonly IReadOnlyList<string> MacOsHomebrewDirectories = new[]
        {
            "/opt/homebrew/bin",
            "/usr/local/bin"
        };

        /// <summary>常见 Unix 系统二进制目录。</summary>
        public static readonly IReadOnlyList<string> UnixSystemDirectories = new[]
        {
            "/usr/bin",
            "/bin"
        };

        /// <summary>
        /// 使用当前操作系统环境与文件系统查找可执行文件。
        /// </summary>
        public static string? Find(
            string commandName,
            bool appendExeOnWindows = true,
            IEnumerable<string>? extraSearchDirectories = null)
        {
            return Find(
                commandName,
                Environment.GetEnvironmentVariable("PATH"),
                OperatingSystem.IsWindows(),
                OperatingSystem.IsMacOS(),
                extraSearchDirectories,
                File.Exists,
                appendExeOnWindows);
        }

        /// <summary>
        /// 使用显式传入的 PATH、目标平台标志、额外目录与文件存在性判断函数查找可执行文件。
        /// 该重载不读取也不修改进程环境变量，便于跨平台并行单元测试。
        /// </summary>
        public static string? Find(
            string commandName,
            string? pathEnv,
            bool isWindows,
            bool isMacOS,
            IEnumerable<string>? extraSearchDirectories = null,
            Func<string, bool>? fileExists = null,
            bool appendExeOnWindows = true)
        {
            if (string.IsNullOrWhiteSpace(commandName))
                return null;

            string exe = commandName.Trim();
            if (isWindows && appendExeOnWindows && !exe.EndsWith(".exe", StringComparison.OrdinalIgnoreCase))
            {
                exe += ".exe";
            }

            char pathSeparator = isWindows ? ';' : ':';
            char dirSeparator = isWindows ? '\\' : '/';
            var exists = fileExists ?? File.Exists;
            var seenDirs = new HashSet<string>(isWindows ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
            var dirs = new List<string>();

            if (!string.IsNullOrEmpty(pathEnv))
            {
                foreach (var entry in pathEnv.Split(pathSeparator, StringSplitOptions.RemoveEmptyEntries))
                {
                    AddDirectory(dirs, seenDirs, entry, isWindows);
                }
            }

            if (isMacOS)
            {
                foreach (var dir in MacOsHomebrewDirectories)
                {
                    AddDirectory(dirs, seenDirs, dir, isWindows);
                }
            }

            if (extraSearchDirectories != null)
            {
                foreach (var dir in extraSearchDirectories)
                {
                    AddDirectory(dirs, seenDirs, dir, isWindows);
                }
            }

            foreach (var dir in dirs)
            {
                try
                {
                    string candidate = CombinePath(dir, exe, dirSeparator);
                    if (exists(candidate))
                        return candidate;
                }
                catch
                {
                    // Ignore malformed PATH entries
                }
            }

            return null;
        }

        private static void AddDirectory(List<string> dirs, HashSet<string> seen, string? rawDir, bool isWindows)
        {
            if (string.IsNullOrWhiteSpace(rawDir))
                return;

            string trimmed = isWindows ? rawDir.Trim().Trim('"') : rawDir.Trim();
            if (string.IsNullOrWhiteSpace(trimmed))
                return;

            if (seen.Add(trimmed))
            {
                dirs.Add(trimmed);
            }
        }

        private static string CombinePath(string dir, string fileName, char dirSeparator)
        {
            if (dir.EndsWith('/') || dir.EndsWith('\\'))
                return dir + fileName;

            return dir + dirSeparator + fileName;
        }
    }
}

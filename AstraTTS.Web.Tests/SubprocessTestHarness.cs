using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace AstraTTS.Web.Tests
{
    internal sealed class SubprocessStubOptions
    {
        public string? PidFile { get; init; }
        public bool DrainStdin { get; init; }
        public int PreSleepMs { get; init; }
        public int StdoutLines { get; init; }
        public int StderrLines { get; init; }
        public string? StdoutText { get; init; }
        public string? StderrText { get; init; }
        public int SleepMs { get; init; }
        public int ExitCode { get; init; }
    }

    internal static class SubprocessTestHarness
    {
        private const string StubBaseName = "AstraTTS.Web.Tests.Stub";
        private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
        private static readonly Lazy<string> StubExecutablePathLazy = new(ResolveStubExecutablePath);

        private static string ExecutableFileName =>
            OperatingSystem.IsWindows() ? $"{StubBaseName}.exe" : StubBaseName;

        public static string GetStubExecutablePath() => StubExecutablePathLazy.Value;

        public static ProcessStartInfo CreateDirectStartInfo(SubprocessStubOptions options, bool redirectStdin = true)
        {
            var psi = new ProcessStartInfo
            {
                FileName = GetStubExecutablePath(),
                RedirectStandardInput = redirectStdin,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            if (!string.IsNullOrWhiteSpace(options.PidFile))
            {
                psi.ArgumentList.Add("--pid-file");
                psi.ArgumentList.Add(options.PidFile);
            }

            if (options.DrainStdin)
                psi.ArgumentList.Add("--drain-stdin");

            if (options.PreSleepMs > 0)
            {
                psi.ArgumentList.Add("--pre-sleep-ms");
                psi.ArgumentList.Add(options.PreSleepMs.ToString(CultureInfo.InvariantCulture));
            }

            if (options.StdoutLines > 0)
            {
                psi.ArgumentList.Add("--stdout-lines");
                psi.ArgumentList.Add(options.StdoutLines.ToString(CultureInfo.InvariantCulture));
            }

            if (options.StderrLines > 0)
            {
                psi.ArgumentList.Add("--stderr-lines");
                psi.ArgumentList.Add(options.StderrLines.ToString(CultureInfo.InvariantCulture));
            }

            if (options.StdoutText != null)
            {
                psi.ArgumentList.Add("--stdout-text");
                psi.ArgumentList.Add(options.StdoutText);
            }

            if (options.StderrText != null)
            {
                psi.ArgumentList.Add("--stderr-text");
                psi.ArgumentList.Add(options.StderrText);
            }

            if (options.SleepMs > 0)
            {
                psi.ArgumentList.Add("--sleep-ms");
                psi.ArgumentList.Add(options.SleepMs.ToString(CultureInfo.InvariantCulture));
            }

            if (options.ExitCode != 0)
            {
                psi.ArgumentList.Add("--exit-code");
                psi.ArgumentList.Add(options.ExitCode.ToString(CultureInfo.InvariantCulture));
            }

            return psi;
        }

        public static string DeployStubExecutable(string targetDir, SubprocessStubOptions options)
        {
            Directory.CreateDirectory(targetDir);

            string sourceExe = GetStubExecutablePath();
            string sourceDir = Path.GetDirectoryName(sourceExe)!;

            string[] requiredFiles =
            {
                ExecutableFileName,
                $"{StubBaseName}.dll",
                $"{StubBaseName}.runtimeconfig.json"
            };

            foreach (var fileName in requiredFiles)
            {
                string src = Path.Combine(sourceDir, fileName);
                string dst = Path.Combine(targetDir, fileName);
                File.Copy(src, dst, overwrite: true);
            }

            string depsSrc = Path.Combine(sourceDir, $"{StubBaseName}.deps.json");
            if (File.Exists(depsSrc))
            {
                File.Copy(depsSrc, Path.Combine(targetDir, $"{StubBaseName}.deps.json"), overwrite: true);
            }

            string destExe = Path.Combine(targetDir, ExecutableFileName);
            EnsureExecutablePermissions(destExe);

            var lines = new List<string>();
            if (!string.IsNullOrWhiteSpace(options.PidFile))
                lines.Add($"pid_file={options.PidFile}");
            if (options.DrainStdin)
                lines.Add("drain_stdin=true");
            if (options.PreSleepMs > 0)
                lines.Add($"pre_sleep_ms={options.PreSleepMs.ToString(CultureInfo.InvariantCulture)}");
            if (options.StdoutLines > 0)
                lines.Add($"stdout_lines={options.StdoutLines.ToString(CultureInfo.InvariantCulture)}");
            if (options.StderrLines > 0)
                lines.Add($"stderr_lines={options.StderrLines.ToString(CultureInfo.InvariantCulture)}");
            if (options.StdoutText != null)
                lines.Add($"stdout_text={options.StdoutText}");
            if (options.StderrText != null)
                lines.Add($"stderr_text={options.StderrText}");
            if (options.SleepMs > 0)
                lines.Add($"sleep_ms={options.SleepMs.ToString(CultureInfo.InvariantCulture)}");
            if (options.ExitCode != 0)
                lines.Add($"exit_code={options.ExitCode.ToString(CultureInfo.InvariantCulture)}");

            File.WriteAllLines(Path.Combine(targetDir, "stub-config.cfg"), lines, Utf8NoBom);
            return destExe;
        }

        public static async Task<int> WaitForPidFileAsync(string pidFile, TimeSpan timeout)
        {
            var sw = Stopwatch.StartNew();
            while (sw.Elapsed < timeout)
            {
                if (File.Exists(pidFile))
                {
                    try
                    {
                        using var fs = new FileStream(
                            pidFile,
                            FileMode.Open,
                            FileAccess.Read,
                            FileShare.ReadWrite | FileShare.Delete);
                        using var reader = new StreamReader(fs, Utf8NoBom);
                        string text = (await reader.ReadToEndAsync().ConfigureAwait(false)).Trim();
                        if (int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int pid) && pid > 0)
                            return pid;
                    }
                    catch (IOException)
                    {
                        // Transient sharing violation or atomic rename race; retry until timeout.
                    }
                    catch (UnauthorizedAccessException)
                    {
                        // Transient Windows file lock during creation/rename; retry until timeout.
                    }
                }

                await Task.Delay(20).ConfigureAwait(false);
            }

            throw new TimeoutException($"Timed out waiting for PID file: {pidFile}");
        }

        public static async Task<bool> WaitForProcessExitAsync(int pid, TimeSpan timeout)
        {
            var sw = Stopwatch.StartNew();
            while (sw.Elapsed < timeout)
            {
                try
                {
                    using var process = Process.GetProcessById(pid);
                    if (process.HasExited)
                        return true;
                }
                catch (ArgumentException)
                {
                    return true;
                }
                catch (InvalidOperationException)
                {
                    return true;
                }
                catch (Win32Exception)
                {
                    // Process may be mid-termination on Windows; keep polling until it disappears or exits.
                }

                await Task.Delay(20).ConfigureAwait(false);
            }

            return false;
        }

        public static void TryKillProcessTree(int pid)
        {
            if (pid <= 0)
                return;

            try
            {
                using var process = Process.GetProcessById(pid);
                if (!process.HasExited)
                {
                    process.Kill(entireProcessTree: true);
                }
            }
            catch
            {
                // Best-effort cleanup in test finally blocks.
            }
        }

        private static string ResolveStubExecutablePath()
        {
            string exePath = Path.Combine(AppContext.BaseDirectory, "TestStub", ExecutableFileName);
            if (!File.Exists(exePath))
            {
                throw new FileNotFoundException(
                    $"Compiled test stub executable not found at '{exePath}'. Ensure AstraTTS.Web.Tests.Stub is built.",
                    exePath);
            }

            EnsureExecutablePermissions(exePath);
            return exePath;
        }

        private static void EnsureExecutablePermissions(string path)
        {
            if (OperatingSystem.IsWindows())
                return;

            File.SetUnixFileMode(
                path,
                UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        }
    }
}

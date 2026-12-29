using System.Globalization;
using System.Text;

namespace AstraTTS.Web.Tests.Stub
{
    internal static class Program
    {
        public static async Task<int> Main(string[] args)
        {
            var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            Console.OutputEncoding = utf8NoBom;

            string? pidFile = null;
            bool drainStdin = false;
            int preSleepMs = 0;
            int stdoutLines = 0;
            int stderrLines = 0;
            string? stdoutText = null;
            string? stderrText = null;
            int sleepMs = 0;
            int exitCode = 0;

            string configPath = Path.Combine(AppContext.BaseDirectory, "stub-config.cfg");
            if (File.Exists(configPath))
            {
                foreach (var rawLine in File.ReadAllLines(configPath, utf8NoBom))
                {
                    if (string.IsNullOrWhiteSpace(rawLine))
                        continue;

                    int eq = rawLine.IndexOf('=');
                    if (eq <= 0)
                        continue;

                    string key = rawLine[..eq].Trim();
                    string value = rawLine[(eq + 1)..];
                    switch (key)
                    {
                        case "pid_file":
                            pidFile = value;
                            break;
                        case "drain_stdin":
                            drainStdin = bool.TryParse(value.Trim(), out bool parsedDrain) && parsedDrain;
                            break;
                        case "pre_sleep_ms":
                            int.TryParse(value.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out preSleepMs);
                            break;
                        case "stdout_lines":
                            int.TryParse(value.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out stdoutLines);
                            break;
                        case "stderr_lines":
                            int.TryParse(value.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out stderrLines);
                            break;
                        case "stdout_text":
                            stdoutText = value;
                            break;
                        case "stderr_text":
                            stderrText = value;
                            break;
                        case "sleep_ms":
                            int.TryParse(value.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out sleepMs);
                            break;
                        case "exit_code":
                            int.TryParse(value.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out exitCode);
                            break;
                    }
                }
            }

            for (int i = 0; i < args.Length; i++)
            {
                switch (args[i])
                {
                    case "--pid-file" when i + 1 < args.Length:
                        pidFile = args[++i];
                        break;
                    case "--drain-stdin":
                        drainStdin = true;
                        break;
                    case "--pre-sleep-ms" when i + 1 < args.Length:
                        int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out preSleepMs);
                        break;
                    case "--stdout-lines" when i + 1 < args.Length:
                        int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out stdoutLines);
                        break;
                    case "--stderr-lines" when i + 1 < args.Length:
                        int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out stderrLines);
                        break;
                    case "--stdout-text" when i + 1 < args.Length:
                        stdoutText = args[++i];
                        break;
                    case "--stderr-text" when i + 1 < args.Length:
                        stderrText = args[++i];
                        break;
                    case "--sleep-ms" when i + 1 < args.Length:
                        int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out sleepMs);
                        break;
                    case "--exit-code" when i + 1 < args.Length:
                        int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out exitCode);
                        break;
                }
            }

            if (!string.IsNullOrWhiteSpace(pidFile))
            {
                WritePidFileAtomically(pidFile, Environment.ProcessId, utf8NoBom);
            }

            Task? drainTask = null;
            if (drainStdin)
            {
                drainTask = Task.Run(async () =>
                {
                    try
                    {
                        using var stdin = Console.OpenStandardInput();
                        var buffer = new byte[4096];
                        while (await stdin.ReadAsync(buffer).ConfigureAwait(false) > 0)
                        {
                        }
                    }
                    catch
                    {
                        // Ignore broken pipe / closed stdin during shutdown or cancellation.
                    }
                });
            }

            if (preSleepMs > 0)
            {
                await Task.Delay(preSleepMs).ConfigureAwait(false);
            }

            if (stdoutLines > 0 || stderrLines > 0)
            {
                var stdoutTask = Task.Run(() =>
                {
                    for (int i = 0; i < stdoutLines; i++)
                    {
                        Console.Out.WriteLine($"stdout-{i}");
                    }
                    Console.Out.Flush();
                });

                var stderrTask = Task.Run(() =>
                {
                    for (int i = 0; i < stderrLines; i++)
                    {
                        Console.Error.WriteLine($"stderr-{i}");
                    }
                    Console.Error.Flush();
                });

                await Task.WhenAll(stdoutTask, stderrTask).ConfigureAwait(false);
            }

            if (stdoutText != null)
            {
                Console.Out.Write(stdoutText);
                Console.Out.Flush();
            }

            if (stderrText != null)
            {
                Console.Error.Write(stderrText);
                Console.Error.Flush();
            }

            if (sleepMs > 0)
            {
                await Task.Delay(sleepMs).ConfigureAwait(false);
            }

            if (drainTask != null)
            {
                try
                {
                    await drainTask.WaitAsync(TimeSpan.FromMilliseconds(200)).ConfigureAwait(false);
                }
                catch
                {
                    // Best effort if stdin is not closed by caller.
                }
            }

            return exitCode;
        }

        private static void WritePidFileAtomically(string pidFile, int pid, Encoding encoding)
        {
            string? dir = Path.GetDirectoryName(pidFile);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            string tempPath = $"{pidFile}.{pid}.{Guid.NewGuid():N}.tmp";
            File.WriteAllText(tempPath, pid.ToString(CultureInfo.InvariantCulture), encoding);
            File.Move(tempPath, pidFile, overwrite: true);
        }
    }
}

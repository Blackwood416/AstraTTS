using System.Diagnostics;
using System.Text;

namespace AstraTTS.Web.Tests
{
    public class SubprocessTestHarnessTests
    {
        [Fact]
        public async Task WaitForPidFileAsync_RetriesTransientSharingViolation_AndReturnsPid()
        {
            string root = Path.Combine(Path.GetTempPath(), "astratts-harness-test-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            string pidFile = Path.Combine(root, "locked.pid");

            try
            {
                using var exclusiveHandle = new FileStream(pidFile, FileMode.Create, FileAccess.ReadWrite, FileShare.None);
                var bytes = Encoding.UTF8.GetBytes("42424\n");
                await exclusiveHandle.WriteAsync(bytes);
                await exclusiveHandle.FlushAsync();

                var releaseTask = Task.Run(async () =>
                {
                    await Task.Delay(120);
                    exclusiveHandle.Dispose();
                });

                int pid = await SubprocessTestHarness.WaitForPidFileAsync(pidFile, TimeSpan.FromSeconds(3));
                await releaseTask;

                Assert.Equal(42424, pid);
            }
            finally
            {
                try
                {
                    if (Directory.Exists(root))
                        Directory.Delete(root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        [Fact]
        public async Task CompiledStub_WritesPidAtomically_EmitsBursts_AndExitsCleanly()
        {
            string root = Path.Combine(Path.GetTempPath(), "astratts-stub-test-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            string pidFile = Path.Combine(root, "stub.pid");

            try
            {
                var psi = SubprocessTestHarness.CreateDirectStartInfo(new SubprocessStubOptions
                {
                    PidFile = pidFile,
                    StdoutLines = 5,
                    StderrLines = 5
                }, redirectStdin: false);

                using var proc = Process.Start(psi);
                Assert.NotNull(proc);

                var stdoutTask = proc!.StandardOutput.ReadToEndAsync();
                var stderrTask = proc.StandardError.ReadToEndAsync();

                int pid = await SubprocessTestHarness.WaitForPidFileAsync(pidFile, TimeSpan.FromSeconds(5));
                Assert.Equal(proc.Id, pid);

                await proc.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(5));
                Assert.Equal(0, proc.ExitCode);
                Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));

                string stdout = await stdoutTask;
                string stderr = await stderrTask;
                for (int i = 0; i < 5; i++)
                {
                    Assert.Contains($"stdout-{i}", stdout, StringComparison.Ordinal);
                    Assert.Contains($"stderr-{i}", stderr, StringComparison.Ordinal);
                }
            }
            finally
            {
                try
                {
                    if (Directory.Exists(root))
                        Directory.Delete(root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }
    }
}

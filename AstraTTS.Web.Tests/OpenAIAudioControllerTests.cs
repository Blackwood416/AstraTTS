using System.Diagnostics;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class OpenAIAudioControllerTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            public int SamplingRate => 24000;

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                return Task.FromResult(new TtsResult
                {
                    Audio = new float[2400],
                    TokenCount = 4,
                    SampleRate = SamplingRate
                });
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new float[2400];
            }

            public void Dispose() { }
        }

        private sealed class FakeFfmpegEnv : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string FakeFfmpegPath { get; }
            public string PidFile { get; }

            public FakeFfmpegEnv(string scriptBodyUnix, string scriptBodyWindows)
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-ffmpeg-test-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v2", "default"));
                PidFile = Path.Combine(Root, "ffmpeg.pid");

                if (OperatingSystem.IsWindows())
                {
                    FakeFfmpegPath = Path.Combine(Root, "fake_ffmpeg.cmd");
                    File.WriteAllText(FakeFfmpegPath, scriptBodyWindows.Replace("{PID_FILE}", PidFile));
                }
                else
                {
                    FakeFfmpegPath = Path.Combine(Root, "fake_ffmpeg.sh");
                    File.WriteAllText(FakeFfmpegPath, scriptBodyUnix.Replace("{PID_FILE}", PidFile));
                    File.SetUnixFileMode(
                        FakeFfmpegPath,
                        UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
                }
            }

            public async Task<(OpenAIAudioController Controller, AstraTtsSdk Sdk, DefaultHttpContext Http)>
                CreateControllerAsync(CancellationToken requestAborted = default, TimeSpan? timeout = null)
            {
                var config = new TTSConfig
                {
                    ResourcesDir = ResourcesDir,
                    DefaultAvatarId = "default",
                    UseEngineV2 = true,
                    PoolCapacity = 1,
                    Avatars = new List<Avatar> { new Avatar { Id = "default" } }
                };
                var sdk = new AstraTtsSdk(config, _ => new FakeEngine());
                await sdk.InitializeAsync();

                var http = new DefaultHttpContext { RequestAborted = requestAborted };
                var controller = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance)
                {
                    ControllerContext = new ControllerContext { HttpContext = http },
                    FfmpegLocator = () => FakeFfmpegPath,
                    FfmpegTimeout = timeout ?? OpenAIAudioController.DefaultFfmpegTimeout
                };
                return (controller, sdk, http);
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root))
                        Directory.Delete(Root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        private static async Task<int> WaitForPidFileAsync(string pidFile, TimeSpan timeout)
        {
            var deadline = DateTime.UtcNow + timeout;
            while (DateTime.UtcNow < deadline)
            {
                if (File.Exists(pidFile))
                {
                    var text = (await File.ReadAllTextAsync(pidFile)).Trim();
                    if (int.TryParse(text, out int pid) && pid > 0)
                        return pid;
                }
                await Task.Delay(25);
            }
            throw new TimeoutException($"Timed out waiting for PID file: {pidFile}");
        }

        private static async Task<bool> WaitForProcessExitAsync(int pid, TimeSpan timeout)
        {
            var deadline = DateTime.UtcNow + timeout;
            while (DateTime.UtcNow < deadline)
            {
                try
                {
                    using var p = Process.GetProcessById(pid);
                    if (p.HasExited) return true;
                }
                catch (ArgumentException)
                {
                    return true;
                }
                await Task.Delay(25);
            }
            return false;
        }

        [Fact]
        public async Task Speech_WhenRequestAbortedDuringFfmpeg_KillsSubprocessAndReturns499()
        {
            using var env = new FakeFfmpegEnv(
                "#!/bin/sh\necho $$ > \"{PID_FILE}\"\nsleep 30\n",
                "@echo off\r\npowershell -NoProfile -Command \"$PID | Out-File -Encoding ascii '{PID_FILE}'; Start-Sleep -Seconds 30\"\r\n");

            using var cts = new CancellationTokenSource();
            var (controller, sdk, http) = await env.CreateControllerAsync(requestAborted: cts.Token);
            using var _ = sdk;

            var speechTask = controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello world",
                Voice = "default",
                ResponseFormat = "mp3"
            });

            int pid = await WaitForPidFileAsync(env.PidFile, TimeSpan.FromSeconds(5));
            cts.Cancel();

            var result = await speechTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.IsType<EmptyResult>(result);
            Assert.Equal(499, http.Response.StatusCode);
            Assert.True(await WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));
        }

        [Fact]
        public async Task Speech_WhenFfmpegTimesOut_KillsSubprocessAndReturns504()
        {
            using var env = new FakeFfmpegEnv(
                "#!/bin/sh\necho $$ > \"{PID_FILE}\"\nsleep 30\n",
                "@echo off\r\npowershell -NoProfile -Command \"$PID | Out-File -Encoding ascii '{PID_FILE}'; Start-Sleep -Seconds 30\"\r\n");

            var (controller, sdk, _) = await env.CreateControllerAsync(timeout: TimeSpan.FromMilliseconds(300));
            using var _ = sdk;

            var result = await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello world",
                Voice = "default",
                ResponseFormat = "mp3"
            }).WaitAsync(TimeSpan.FromSeconds(5));

            var objectResult = Assert.IsType<ObjectResult>(result);
            Assert.Equal(504, objectResult.StatusCode);

            var json = JsonSerializer.Serialize(objectResult.Value);
            using var doc = JsonDocument.Parse(json);
            var error = doc.RootElement.GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal("response_format", error.GetProperty("param").GetString());
            Assert.Contains("timed out", error.GetProperty("message").GetString(), StringComparison.OrdinalIgnoreCase);

            if (File.Exists(env.PidFile) && int.TryParse((await File.ReadAllTextAsync(env.PidFile)).Trim(), out int pid))
            {
                Assert.True(await WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));
            }
        }

        [Fact]
        public async Task EncodeWithFfmpegAsync_WhenProcessExitsWithError_ThrowsWithStderr()
        {
            using var env = new FakeFfmpegEnv(
                "#!/bin/sh\necho 'simulated encoder failure' >&2\nexit 1\n",
                "@echo off\r\necho simulated encoder failure 1>&2\r\nexit /b 1\r\n");

            var ex = await Assert.ThrowsAsync<InvalidOperationException>(() =>
                OpenAIAudioController.EncodeWithFfmpegAsync(
                    new float[2400],
                    24000,
                    "mp3",
                    CancellationToken.None,
                    TimeSpan.FromSeconds(5),
                    () => env.FakeFfmpegPath));

            Assert.Contains("simulated encoder failure", ex.Message, StringComparison.OrdinalIgnoreCase);
        }
    }
}

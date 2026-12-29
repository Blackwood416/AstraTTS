using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class OpenAIAudioControllerTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            private readonly Func<string, TtsOptions, Task<TtsResult>> _predict;
            private readonly Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>>? _predictStream;
            public int SamplingRate { get; }
            public string? LastText { get; private set; }
            public TtsOptions? LastOptions { get; private set; }
            public int PredictStreamCallCount { get; private set; }

            public FakeEngine(
                int samplingRate = 24000,
                Func<string, TtsOptions, Task<TtsResult>>? predict = null,
                Func<string, TtsOptions, CancellationToken, IAsyncEnumerable<float[]>>? predictStream = null)
            {
                SamplingRate = samplingRate;
                _predictStream = predictStream;
                _predict = predict ?? ((text, options) => Task.FromResult(new TtsResult
                {
                    Audio = new[] { 0.0f, 0.5f, -0.5f, 1.5f, -1.5f },
                    TokenCount = 4,
                    SampleRate = SamplingRate
                }));
            }

            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            {
                LastText = text;
                LastOptions = options;
                return _predict(text, options);
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                PredictStreamCallCount++;
                LastText = text;
                LastOptions = options;
                if (_predictStream != null)
                {
                    await foreach (var chunk in _predictStream(text, options, cancellationToken).WithCancellation(cancellationToken))
                    {
                        yield return chunk;
                    }
                    yield break;
                }

                cancellationToken.ThrowIfCancellationRequested();
                var res = await _predict(text, options);
                if (res.Audio.Length > 0)
                    yield return res.Audio;
            }

            public void Dispose() { }
        }

        private sealed class TempResources : IDisposable
        {
            public string Root { get; }

            public TempResources()
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-openai-audio-tests-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "default"));
                Directory.CreateDirectory(Path.Combine(Root, "models_v2", "custom"));
            }

            public void Dispose()
            {
                try
                {
                    if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        private sealed class FakeFfmpegEnv : IDisposable
        {
            public string Root { get; }
            public string ResourcesDir { get; }
            public string FakeFfmpegPath { get; }
            public string PidFile { get; }

            public FakeFfmpegEnv(Func<string, SubprocessStubOptions> buildStubOptions)
            {
                Root = Path.Combine(Path.GetTempPath(), "astratts-ffmpeg-test-" + Guid.NewGuid().ToString("N"));
                ResourcesDir = Path.Combine(Root, "resources");
                Directory.CreateDirectory(Path.Combine(ResourcesDir, "models_v2", "default"));
                PidFile = Path.Combine(Root, "ffmpeg.pid");
                FakeFfmpegPath = SubprocessTestHarness.DeployStubExecutable(Root, buildStubOptions(PidFile));
            }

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
                var sdk = new AstraTtsSdk(config, _ => new FakeEngine(
                    samplingRate: 24000,
                    predict: (_, _) => Task.FromResult(new TtsResult
                    {
                        Audio = new float[2400],
                        TokenCount = 4,
                        SampleRate = 24000
                    })));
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

        private static async Task<(OpenAIAudioController Controller, AstraTtsSdk Sdk, FakeEngine Engine, TempResources Resources, DefaultHttpContext Http)>
            CreateControllerAsync(
                int sampleRate = 24000,
                Func<string, TtsOptions, Task<TtsResult>>? predict = null,
                Func<string?>? findFfmpeg = null,
                CancellationToken requestAborted = default)
        {
            var res = new TempResources();
            var engine = new FakeEngine(sampleRate, predict);
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar>
                {
                    new() { Id = "default", Name = "Default Voice" },
                    new() { Id = "CustomVoice", Name = "Custom Voice" }
                }
            };
            var sdk = new AstraTtsSdk(config, _ => engine);
            await sdk.InitializeAsync();

            var http = new DefaultHttpContext
            {
                RequestAborted = requestAborted
            };
            http.Response.Body = new MemoryStream();
            var controller = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance, findFfmpeg)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };
            return (controller, sdk, engine, res, http);
        }

        private static JsonElement SerializeResult(ObjectResult result)
        {
            var json = JsonSerializer.Serialize(result.Value);
            return JsonDocument.Parse(json).RootElement.Clone();
        }

        [Fact]
        public async Task ListModels_ReturnsAstraTtsModelList()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<OkObjectResult>(controller.ListModels());
            Assert.Equal(StatusCodes.Status200OK, result.StatusCode);

            var root = SerializeResult(result);
            Assert.Equal("list", root.GetProperty("object").GetString());
            var data = root.GetProperty("data");
            Assert.Equal(1, data.GetArrayLength());
            Assert.Equal("astra-tts", data[0].GetProperty("id").GetString());
            Assert.Equal("model", data[0].GetProperty("object").GetString());
            Assert.Equal(0, data[0].GetProperty("created").GetInt32());
            Assert.Equal("astratts", data[0].GetProperty("owned_by").GetString());
        }

        [Fact]
        public async Task Speech_NullOrWhitespaceInput_Returns400OpenAIError()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            foreach (var req in new OpenAISpeechRequest?[] { null, new() { Input = "" }, new() { Input = "   " } })
            {
                var result = Assert.IsType<ObjectResult>(await controller.Speech(req));
                Assert.Equal(StatusCodes.Status400BadRequest, result.StatusCode);
                var error = SerializeResult(result).GetProperty("error");
                Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
                Assert.Equal("input", error.GetProperty("param").GetString());
                Assert.Equal("input is required", error.GetProperty("message").GetString());
            }
        }

        [Fact]
        public async Task Speech_WhenRequestAbortedDuringFfmpeg_KillsSubprocessAndReturns499()
        {
            using var env = new FakeFfmpegEnv(pidFile => new SubprocessStubOptions
            {
                PidFile = pidFile,
                DrainStdin = true,
                SleepMs = 30_000
            });

            using var cts = new CancellationTokenSource();
            var (controller, sdk, http) = await env.CreateControllerAsync(requestAborted: cts.Token);
            using var _ = sdk;

            int pid = 0;
            var speechTask = controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello world",
                Voice = "default",
                ResponseFormat = "mp3"
            });

            try
            {
                pid = await SubprocessTestHarness.WaitForPidFileAsync(env.PidFile, TimeSpan.FromSeconds(10));
                cts.Cancel();

                var result = await speechTask.WaitAsync(TimeSpan.FromSeconds(5));
                Assert.IsType<EmptyResult>(result);
                Assert.Equal(499, http.Response.StatusCode);
                Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));
            }
            finally
            {
                if (!cts.IsCancellationRequested)
                    cts.Cancel();
                try
                {
                    await speechTask.WaitAsync(TimeSpan.FromSeconds(5));
                }
                catch
                {
                    // Best-effort drain on test failure.
                }
                SubprocessTestHarness.TryKillProcessTree(pid);
            }
        }

        [Fact]
        public async Task Speech_WhenFfmpegTimesOut_KillsSubprocessAndReturns504()
        {
            using var env = new FakeFfmpegEnv(pidFile => new SubprocessStubOptions
            {
                PidFile = pidFile,
                DrainStdin = true,
                SleepMs = 30_000
            });

            using var cts = new CancellationTokenSource();
            var (controller, sdk, _) = await env.CreateControllerAsync(
                requestAborted: cts.Token,
                timeout: TimeSpan.FromMilliseconds(750));
            using var _ = sdk;

            int pid = 0;
            var speechTask = controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello world",
                Voice = "default",
                ResponseFormat = "mp3"
            });

            try
            {
                var result = await speechTask.WaitAsync(TimeSpan.FromSeconds(5));

                var objectResult = Assert.IsType<ObjectResult>(result);
                Assert.Equal(504, objectResult.StatusCode);

                var json = JsonSerializer.Serialize(objectResult.Value);
                using var doc = JsonDocument.Parse(json);
                var error = doc.RootElement.GetProperty("error");
                Assert.Equal("server_error", error.GetProperty("type").GetString());
                Assert.Equal("response_format", error.GetProperty("param").GetString());
                Assert.Contains("timed out", error.GetProperty("message").GetString(), StringComparison.OrdinalIgnoreCase);

                pid = await SubprocessTestHarness.WaitForPidFileAsync(env.PidFile, TimeSpan.FromSeconds(2));
                Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));
            }
            finally
            {
                if (!cts.IsCancellationRequested)
                    cts.Cancel();
                try
                {
                    await speechTask.WaitAsync(TimeSpan.FromSeconds(5));
                }
                catch
                {
                    // Best-effort drain on test failure.
                }
                SubprocessTestHarness.TryKillProcessTree(pid);
            }
        }

        [Fact]
        public async Task Speech_InputExceedingMaxLength_Returns400()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = new string('a', 5001),
                ResponseFormat = "wav"
            }));

            Assert.Equal(StatusCodes.Status400BadRequest, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("input", error.GetProperty("param").GetString());
            Assert.Contains("5000", error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task Speech_InvalidResponseFormat_Returns400()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = "ogg"
            }));

            Assert.Equal(StatusCodes.Status400BadRequest, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("response_format", error.GetProperty("param").GetString());
        }

        [Theory]
        [InlineData(0.24f)]
        [InlineData(4.01f)]
        [InlineData(float.NaN)]
        [InlineData(float.PositiveInfinity)]
        public async Task Speech_InvalidSpeed_Returns400(float invalidSpeed)
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = "wav",
                Speed = invalidSpeed
            }));

            Assert.Equal(StatusCodes.Status400BadRequest, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("speed", error.GetProperty("param").GetString());
        }

        [Theory]
        [InlineData(0.25f, 0.5f)]
        [InlineData(1.25f, 1.25f)]
        [InlineData(4.0f, 2.0f)]
        public async Task Speech_ValidSpeed_ClampsToEngineRange(float requestedSpeed, float expectedSpeed)
        {
            var (controller, sdk, engine, res, http) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<EmptyResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = "pcm",
                Speed = requestedSpeed
            }));

            Assert.Equal("audio/pcm", http.Response.ContentType);
            Assert.NotNull(engine.LastOptions);
            Assert.Equal(expectedSpeed, engine.LastOptions!.Speed);
            Assert.True(engine.PredictStreamCallCount > 0);
        }

        [Theory]
        [InlineData(null, "default")]
        [InlineData("", "default")]
        [InlineData("alloy", "default")]
        [InlineData("NOVA", "default")]
        [InlineData("coral", "default")]
        [InlineData("customvoice", "CustomVoice")]
        [InlineData("CustomVoice", "CustomVoice")]
        public async Task Speech_ResolvesStandardAndCustomVoices(string? requestedVoice, string expectedAvatarId)
        {
            var (controller, sdk, engine, res, http) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<EmptyResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = requestedVoice,
                ResponseFormat = "pcm"
            }));

            Assert.Equal("audio/pcm", http.Response.ContentType);
            Assert.Equal(expectedAvatarId, engine.LastOptions!.AvatarId);
        }

        [Fact]
        public async Task Speech_UnknownVoice_Returns400()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = "nonexistent-voice",
                ResponseFormat = "wav"
            }));

            Assert.Equal(StatusCodes.Status400BadRequest, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("voice", error.GetProperty("param").GetString());
            Assert.Contains("nonexistent-voice", error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task Speech_WavFormat_Returns24kHzMono16BitWavWithHeaders()
        {
            // Engine outputs 48 kHz (480 samples = 10ms); controller must resample to 24 kHz (~240 samples)
            var samples48k = Enumerable.Range(0, 480).Select(i => MathF.Sin(2f * MathF.PI * 440f * i / 48000f) * 0.5f).ToArray();
            var (controller, sdk, _, res, http) = await CreateControllerAsync(
                sampleRate: 48000,
                predict: (_, _) => Task.FromResult(new TtsResult
                {
                    Audio = samples48k,
                    TokenCount = 5,
                    SampleRate = 48000
                }));
            using var _1 = sdk;
            using var _2 = res;

            Assert.IsType<EmptyResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello world",
                Voice = "alloy",
                ResponseFormat = "wav"
            }));

            Assert.Equal("audio/wav", http.Response.ContentType);
            Assert.Contains("speech.wav", http.Response.Headers["Content-Disposition"].ToString());
            Assert.True(http.Response.Headers.ContainsKey("X-Synthesis-Time"));
            Assert.False(http.Response.Headers.ContainsKey("X-Audio-Duration"));

            var bodyBytes = ((MemoryStream)http.Response.Body).ToArray();
            using var ms = new MemoryStream(bodyBytes);
            using var br = new BinaryReader(ms, Encoding.ASCII);
            Assert.Equal("RIFF", new string(br.ReadChars(4)));
            uint riffSize = br.ReadUInt32();
            Assert.Equal(0xFFFFFFFFu, riffSize);          // streaming WAV unknown RIFF size
            Assert.Equal("WAVE", new string(br.ReadChars(4)));
            Assert.Equal("fmt ", new string(br.ReadChars(4)));
            Assert.Equal(16, br.ReadInt32());
            Assert.Equal((short)1, br.ReadInt16());       // PCM
            Assert.Equal((short)1, br.ReadInt16());       // mono
            Assert.Equal(24000, br.ReadInt32());          // 24 kHz
            Assert.Equal(48000, br.ReadInt32());          // byte rate
            Assert.Equal((short)2, br.ReadInt16());       // block align
            Assert.Equal((short)16, br.ReadInt16());      // bits per sample
            Assert.Equal("data", new string(br.ReadChars(4)));
            uint dataSize = br.ReadUInt32();
            Assert.Equal(0xFFFFFFFFu, dataSize);          // streaming WAV unknown data size
            int pcmBytes = bodyBytes.Length - 44;
            Assert.True(pcmBytes > 0 && pcmBytes % 2 == 0);
        }

        [Fact]
        public async Task Speech_PcmFormat_ClampsAndEncodes16BitLittleEndian()
        {
            var (controller, sdk, _, res, http) = await CreateControllerAsync(
                sampleRate: 24000,
                predict: (_, _) => Task.FromResult(new TtsResult
                {
                    Audio = new[] { 0.0f, 1.0f, -1.0f, 2.0f, -2.0f },
                    TokenCount = 2,
                    SampleRate = 24000
                }));
            using var _1 = sdk;
            using var _2 = res;

            Assert.IsType<EmptyResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "pcm test",
                ResponseFormat = "pcm"
            }));

            Assert.Equal("audio/pcm", http.Response.ContentType);
            Assert.Contains("speech.pcm", http.Response.Headers["Content-Disposition"].ToString());

            var bodyBytes = ((MemoryStream)http.Response.Body).ToArray();
            Assert.Equal(10, bodyBytes.Length);

            short[] decoded = new short[5];
            for (int i = 0; i < 5; i++)
                decoded[i] = BitConverter.ToInt16(bodyBytes, i * 2);

            Assert.Equal(new short[] { 0, 32767, -32767, 32767, -32767 }, decoded);
        }

        [Theory]
        [InlineData("mp3")]
        [InlineData("opus")]
        [InlineData("aac")]
        [InlineData("flac")]
        public async Task Speech_CompressedFormatWithoutFfmpeg_Returns500WithHelpfulMessage(string format)
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync(findFfmpeg: () => null);
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = format
            }));

            Assert.Equal(StatusCodes.Status500InternalServerError, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal("response_format", error.GetProperty("param").GetString());
            Assert.Contains("ffmpeg", error.GetProperty("message").GetString());
            Assert.Contains("wav or pcm", error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task Speech_TtsValidationException_Returns400()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync(
                predict: (_, _) => throw new TtsValidationException("bad text"));
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = "wav"
            }));

            Assert.Equal(StatusCodes.Status400BadRequest, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("bad text", error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task Speech_CanceledRequest_Returns499EmptyResult()
        {
            using var cts = new CancellationTokenSource();
            cts.Cancel();

            var (controller, sdk, _, res, http) = await CreateControllerAsync(
                predict: (_, _) => throw new OperationCanceledException(cts.Token),
                requestAborted: cts.Token);
            using var _1 = sdk;
            using var _2 = res;

            var result = await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = "wav"
            });

            Assert.IsType<EmptyResult>(result);
            Assert.Equal(499, http.Response.StatusCode);
        }

        [Fact]
        public void FindFfmpeg_SimulatedWindows_ResolvesFfmpegExeFromPath()
        {
            var existing = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
            {
                @"C:\ffmpeg\bin\ffmpeg.exe"
            };

            string? path = OpenAIAudioController.FindFfmpeg(
                pathEnv: @"C:\Windows\System32;C:\ffmpeg\bin",
                isWindows: true,
                isMacOS: false,
                fileExists: existing.Contains);

            Assert.Equal(@"C:\ffmpeg\bin\ffmpeg.exe", path);
        }

        [Fact]
        public void FindFfmpeg_SimulatedLinux_ResolvesFromPathAndDoesNotCheckHomebrew()
        {
            var checkedPaths = new List<string>();
            string? path = OpenAIAudioController.FindFfmpeg(
                pathEnv: "/usr/local/sbin:/usr/bin",
                isWindows: false,
                isMacOS: false,
                fileExists: p =>
                {
                    checkedPaths.Add(p);
                    return p == "/opt/homebrew/bin/ffmpeg";
                });

            Assert.Null(path);
            Assert.DoesNotContain("/opt/homebrew/bin/ffmpeg", checkedPaths);
        }

        [Fact]
        public void FindFfmpeg_SimulatedMacOS_FallsBackToHomebrewDirectories()
        {
            string? appleSilicon = OpenAIAudioController.FindFfmpeg(
                pathEnv: "/usr/bin:/bin",
                isWindows: false,
                isMacOS: true,
                fileExists: p => p == "/opt/homebrew/bin/ffmpeg");
            Assert.Equal("/opt/homebrew/bin/ffmpeg", appleSilicon);

            string? intelMac = OpenAIAudioController.FindFfmpeg(
                pathEnv: "/usr/bin:/bin",
                isWindows: false,
                isMacOS: true,
                fileExists: p => p == "/usr/local/bin/ffmpeg");
            Assert.Equal("/usr/local/bin/ffmpeg", intelMac);

            string? fromPath = OpenAIAudioController.FindFfmpeg(
                pathEnv: "/custom/bin:/usr/bin",
                isWindows: false,
                isMacOS: true,
                fileExists: p => p is "/custom/bin/ffmpeg" or "/opt/homebrew/bin/ffmpeg");
            Assert.Equal("/custom/bin/ffmpeg", fromPath);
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

        private sealed class FakeHostEnvironment : IHostEnvironment
        {
            public string EnvironmentName { get; set; } = Environments.Production;
            public string ApplicationName { get; set; } = "AstraTTS.Web.Tests";
            public string ContentRootPath { get; set; } = AppContext.BaseDirectory;
            public IFileProvider ContentRootFileProvider { get; set; } = new NullFileProvider();
        }

        private sealed class RecordingLogger : ILogger<OpenAIAudioController>
        {
            public List<(LogLevel Level, string Message, Exception? Exception)> Entries { get; } = new();
            public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
            public bool IsEnabled(LogLevel logLevel) => true;

            public void Log<TState>(
                LogLevel logLevel,
                EventId eventId,
                TState state,
                Exception? exception,
                Func<TState, Exception?, string> formatter)
            {
                Entries.Add((logLevel, formatter(state, exception), exception));
            }
        }

        [Fact]
        public async Task Speech_UninitializedEngine_Returns503OpenAIError()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync(
                predict: (_, _) => throw new InvalidOperationException("TTS engine pool is not initialized"));
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = "wav"
            }));

            Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal(JsonValueKind.Null, error.GetProperty("param").ValueKind);
            Assert.Equal(JsonValueKind.Null, error.GetProperty("code").ValueKind);
            Assert.Equal("TTS engine pool is not initialized", error.GetProperty("message").GetString());
        }

        [Fact]
        public async Task Speech_FfmpegFailure_InProduction_RedactsStderrAndLogsFullException()
        {
            using var env = new FakeFfmpegEnv(
                "#!/bin/sh\necho 'ffmpeg internal error at /var/secret/codec.so' >&2\nexit 1\n",
                "@echo off\r\necho ffmpeg internal error at C:\\secret\\codec.dll 1>&2\r\nexit /b 1\r\n");

            var config = new TTSConfig
            {
                ResourcesDir = env.ResourcesDir,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new() { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(config, _ => new FakeEngine());
            await sdk.InitializeAsync();

            var logger = new RecordingLogger();
            var controller = new OpenAIAudioController(
                sdk,
                logger,
                () => env.FakeFfmpegPath,
                new FakeHostEnvironment { EnvironmentName = Environments.Production })
            {
                ControllerContext = new ControllerContext { HttpContext = new DefaultHttpContext() }
            };

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = "default",
                ResponseFormat = "mp3"
            }));

            Assert.Equal(StatusCodes.Status500InternalServerError, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal("response_format", error.GetProperty("param").GetString());
            Assert.Equal(OpenAIErrorResponses.GenericServerErrorMessage, error.GetProperty("message").GetString());
            Assert.DoesNotContain("secret", error.GetProperty("message").GetString()!, StringComparison.OrdinalIgnoreCase);

            var logged = Assert.Single(logger.Entries, e => e.Level == LogLevel.Error && e.Exception != null);
            Assert.Contains("secret", logged.Exception!.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task Speech_FfmpegFailure_InDevelopment_IncludesStderr()
        {
            using var env = new FakeFfmpegEnv(
                "#!/bin/sh\necho 'simulated dev ffmpeg stderr' >&2\nexit 1\n",
                "@echo off\r\necho simulated dev ffmpeg stderr 1>&2\r\nexit /b 1\r\n");

            var config = new TTSConfig
            {
                ResourcesDir = env.ResourcesDir,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new() { Id = "default" } }
            };
            using var sdk = new AstraTtsSdk(config, _ => new FakeEngine());
            await sdk.InitializeAsync();

            var controller = new OpenAIAudioController(
                sdk,
                NullLogger<OpenAIAudioController>.Instance,
                () => env.FakeFfmpegPath,
                new FakeHostEnvironment { EnvironmentName = Environments.Development })
            {
                ControllerContext = new ControllerContext { HttpContext = new DefaultHttpContext() }
            };

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = "default",
                ResponseFormat = "mp3"
            }));

            Assert.Equal(StatusCodes.Status500InternalServerError, result.StatusCode);
            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("server_error", error.GetProperty("type").GetString());
            Assert.Equal("response_format", error.GetProperty("param").GetString());
            Assert.Contains("simulated dev ffmpeg stderr", error.GetProperty("message").GetString()!, StringComparison.OrdinalIgnoreCase);
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   ")]
        public void ResolveVoice_LegacyConfig_NullOrEmptyVoice_FallsBackToGetDefaultAvatar(string? voice)
        {
            var cfg = new TTSConfig
            {
                DefaultAvatarId = "default",
                Avatars = new List<Avatar>
                {
                    new Avatar { Id = "chenxing", Name = "Chenxing" }
                }
            };

            string? resolved = OpenAIAudioController.ResolveVoice(voice, cfg);
            Assert.Equal("chenxing", resolved);
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        public async Task Speech_LegacyConfig_NullOrEmptyVoice_SynthesizesUsingResolvedDefaultAvatar(string? voice)
        {
            using var res = new TempResources();
            Directory.CreateDirectory(Path.Combine(res.Root, "models_v2", "chenxing"));
            var engine = new FakeEngine(24000);
            var config = new TTSConfig
            {
                ResourcesDir = res.Root,
                DefaultAvatarId = "default",
                UseEngineV2 = true,
                PoolCapacity = 1,
                Avatars = new List<Avatar>
                {
                    new() { Id = "chenxing", Name = "Chenxing" }
                }
            };

            using var sdk = new AstraTtsSdk(config, _ => engine);
            await sdk.InitializeAsync();

            var http = new DefaultHttpContext();
            http.Response.Body = new MemoryStream();
            var controller = new OpenAIAudioController(sdk, NullLogger<OpenAIAudioController>.Instance)
            {
                ControllerContext = new ControllerContext { HttpContext = http }
            };

            Assert.IsType<EmptyResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = voice,
                ResponseFormat = "pcm"
            }));

            Assert.Equal("audio/pcm", http.Response.ContentType);
            Assert.NotNull(engine.LastOptions);
            Assert.Equal("chenxing", engine.LastOptions!.AvatarId);
        }

        [Fact]
        public async Task GetModel_AstraTts_Returns200WithCanonicalMetadata()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<OkObjectResult>(controller.GetModel("astra-tts"));
            Assert.Equal(StatusCodes.Status200OK, result.StatusCode);

            var root = SerializeResult(result);
            Assert.Equal("astra-tts", root.GetProperty("id").GetString());
            Assert.Equal("model", root.GetProperty("object").GetString());
            Assert.Equal(0, root.GetProperty("created").GetInt32());
            Assert.Equal("astratts", root.GetProperty("owned_by").GetString());
        }

        [Fact]
        public async Task GetModel_UnknownModel_Returns404WithModelNotFoundError()
        {
            var (controller, sdk, _, res, _) = await CreateControllerAsync();
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(controller.GetModel("unknown-model"));
            Assert.Equal(StatusCodes.Status404NotFound, result.StatusCode);

            var error = SerializeResult(result).GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            Assert.Equal("model", error.GetProperty("param").GetString());
            Assert.Equal("model_not_found", error.GetProperty("code").GetString());
            Assert.Contains("unknown-model", error.GetProperty("message").GetString()!, StringComparison.Ordinal);
        }

        [Fact]
        public async Task Speech_UnderCommaDecimalCulture_FormatsTimingHeadersWithInvariantCulture()
        {
            var (controller, sdk, _, res, http) = await CreateControllerAsync(
                sampleRate: 24000,
                predict: (_, _) => Task.FromResult(new TtsResult
                {
                    Audio = new float[2400],
                    TokenCount = 4,
                    SampleRate = 24000
                }));
            using var _1 = sdk;
            using var _2 = res;

            var originalCulture = CultureInfo.CurrentCulture;
            var originalUiCulture = CultureInfo.CurrentUICulture;
            try
            {
                var commaCulture = CultureInfo.GetCultureInfo("de-DE");
                CultureInfo.CurrentCulture = commaCulture;
                CultureInfo.CurrentUICulture = commaCulture;

                var result = await controller.Speech(new OpenAISpeechRequest
                {
                    Input = "hello world",
                    Voice = "default",
                    ResponseFormat = "wav"
                });
                Assert.IsType<EmptyResult>(result);

                Assert.Equal("audio/wav", http.Response.ContentType);
                string synthTime = http.Response.Headers["X-Synthesis-Time"].ToString();
                Assert.False(http.Response.Headers.ContainsKey("X-Audio-Duration"));
                Assert.Contains(".", synthTime, StringComparison.Ordinal);
                Assert.DoesNotContain(",", synthTime, StringComparison.Ordinal);
                Assert.True(double.TryParse(synthTime, NumberStyles.Float, CultureInfo.InvariantCulture, out _));
                Assert.True(((MemoryStream)http.Response.Body!).Length > 44);
            }
            finally
            {
                CultureInfo.CurrentCulture = originalCulture;
                CultureInfo.CurrentUICulture = originalUiCulture;
            }
        }

        [Fact]
        public async Task Speech_WhenFfmpegUnavailable_OmitsTimingHeaders()
        {
            var (controller, sdk, _, res, http) = await CreateControllerAsync(findFfmpeg: () => null);
            using var _1 = sdk;
            using var _2 = res;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                ResponseFormat = "mp3"
            }));

            Assert.Equal(StatusCodes.Status500InternalServerError, result.StatusCode);
            Assert.False(http.Response.Headers.ContainsKey("X-Synthesis-Time"));
            Assert.False(http.Response.Headers.ContainsKey("X-Audio-Duration"));
        }

        [Fact]
        public async Task Speech_WhenFfmpegFails_OmitsTimingHeaders()
        {
            using var env = new FakeFfmpegEnv(
                "#!/bin/sh\necho 'encoder failure' >&2\nexit 1\n",
                "@echo off\r\necho encoder failure 1>&2\r\nexit /b 1\r\n");

            var (controller, sdk, http) = await env.CreateControllerAsync();
            using var _ = sdk;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = "default",
                ResponseFormat = "mp3"
            }));

            Assert.Equal(StatusCodes.Status500InternalServerError, result.StatusCode);
            Assert.False(http.Response.Headers.ContainsKey("X-Synthesis-Time"));
            Assert.False(http.Response.Headers.ContainsKey("X-Audio-Duration"));
        }

        [Fact]
        public async Task Speech_WhenFfmpegTimesOut_OmitsTimingHeaders()
        {
            using var env = new FakeFfmpegEnv(
                "#!/bin/sh\necho $$ > \"{PID_FILE}\"\nsleep 30\n",
                "@echo off\r\npowershell -NoProfile -Command \"$PID | Out-File -Encoding ascii '{PID_FILE}'; Start-Sleep -Seconds 30\"\r\n");

            var (controller, sdk, http) = await env.CreateControllerAsync(timeout: TimeSpan.FromMilliseconds(300));
            using var _ = sdk;

            var result = Assert.IsType<ObjectResult>(await controller.Speech(new OpenAISpeechRequest
            {
                Input = "hello",
                Voice = "default",
                ResponseFormat = "mp3"
            }).WaitAsync(TimeSpan.FromSeconds(5)));

            Assert.Equal(StatusCodes.Status504GatewayTimeout, result.StatusCode);
            Assert.False(http.Response.Headers.ContainsKey("X-Synthesis-Time"));
            Assert.False(http.Response.Headers.ContainsKey("X-Audio-Duration"));

            if (File.Exists(env.PidFile) && int.TryParse((await File.ReadAllTextAsync(env.PidFile)).Trim(), out int pid))
            {
                Assert.True(await SubprocessTestHarness.WaitForProcessExitAsync(pid, TimeSpan.FromSeconds(5)));
            }
        }
    }
}

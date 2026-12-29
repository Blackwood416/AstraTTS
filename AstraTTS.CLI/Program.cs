using AstraTTS.Core.Core;
using AstraTTS.Core.Config;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Core.Frontend.TextNorm;
using AstraTTS.Core.Utils;
using System.Diagnostics;
using System.Buffers;
using System.Globalization;
using System.Reflection;
using System.Text.Encodings.Web;
using System.Text.Json;
using NAudio.Wave;

namespace AstraTTS.CLI
{
    class Program
    {
        internal const int ExitSuccess = 0;
        internal const int ExitError = 1;

        private static string? _currentAvatarId;
        private static string? _currentReferenceId;
        private static CliOptions _options = new();
        private static WasapiLowLatencyHelper? _latencyHelper;

        private static readonly JsonSerializerOptions BenchJsonOptions = new()
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        };

        static Task<int> Main(string[] args) => RunAsync(args);

        internal static async Task<int> RunAsync(string[] args, TextWriter? stdout = null, TextWriter? stderr = null, TextReader? stdin = null)
        {
            bool useConsole = stdout == null && stderr == null;
            var outWriter = stdout ?? Console.Out;
            var errWriter = stderr ?? Console.Error;
            TextWriter? realOut = null;
            try
            {
                if (useConsole)
                {
                    // Set console encoding to UTF-8 to support Chinese and Japanese input/output
                    try
                    {
                        Console.InputEncoding = System.Text.Encoding.UTF8;
                        Console.OutputEncoding = System.Text.Encoding.UTF8;
                    }
                    catch (Exception)
                    {
                        // 重定向/无控制台环境下编码设置可能失败，不影响合成
                    }
                }

                // JSON bench 模式下 stdout 只输出 JSON，跳过 banner 与日志
                bool jsonCandidate = CliArgumentParser.IsJsonCandidate(args);
                bool bannerPrinted = false;
                if (!jsonCandidate)
                {
                    PrintBanner(outWriter, useConsole);
                    bannerPrinted = true;
                }

                var parseResult = CliArgumentParser.Parse(args);
                if (!parseResult.Success)
                    return Fail(parseResult.ErrorMessage!, showUsage: parseResult.ShowUsage, errWriter);

                var options = parseResult.Options;
                if (options.HelpRequested)
                {
                    if (!bannerPrinted) PrintBanner(outWriter, useConsole);
                    ShowUsage(outWriter);
                    return ExitSuccess;
                }

                _options = options;

                bool quietJson = (_options.Bench || _options.G2pDump) && _options.JsonOutput;
                if (quietJson)
                {
                    realOut = Console.Out;
                    Console.SetOut(TextWriter.Null);
                }
                else if (!bannerPrinted)
                {
                    PrintBanner(outWriter, useConsole);
                }

                TTSConfig config;
                string configLoadLog;
                var previousOut = Console.Out;
                using (var capture = new StringWriter())
                {
                    Console.SetOut(capture);
                    try
                    {
                        config = _options.ConfigPath != null ? TTSConfig.LoadOrCreate(_options.ConfigPath) : TTSConfig.Load();
                    }
                    catch (Exception ex)
                    {
                        return Fail($"Failed to load config: {ex.Message}", showUsage: false, errWriter);
                    }
                    finally
                    {
                        Console.SetOut(previousOut);
                    }
                    configLoadLog = capture.ToString();
                }

                // TTSConfig.Load 内部会吞掉解析异常并回退默认配置，这里通过其输出识别加载失败。
                if (configLoadLog.Contains("Error loading config from", StringComparison.Ordinal))
                    return Fail(configLoadLog.Trim(), showUsage: false, errWriter);
                if (configLoadLog.Length > 0 && !_options.G2pDump)
                    Console.Write(configLoadLog);

                if (_options.ForceDebug.HasValue) config.DebugMode = _options.ForceDebug.Value;
                if (_options.LangsOverride != null) config.G2P.Languages = _options.LangsOverride;

                if (_options.G2pDump)
                {
                    string dumpText = _options.RemainingArgs.Count > 0
                        ? string.Join(" ", _options.RemainingArgs)
                        : (stdin != null
                            ? stdin.ReadToEnd().Trim()
                            : (useConsole && Console.IsInputRedirected ? Console.In.ReadToEnd().Trim() : ""));
                    if (string.IsNullOrWhiteSpace(dumpText))
                        return Fail("No input text provided for --g2p-dump.", showUsage: true, errWriter);

                    var dumpOut = useConsole ? (realOut ?? Console.Out) : outWriter;
                    return RunG2PDump(config, dumpText, _options.ExplicitLanguage, _options.LangsOverride != null, _options.JsonOutput, dumpOut, errWriter);
                }
                Console.WriteLine($"Loading config from: {TTSConfig.LoadedPath}");

                // 如果命令行未强制开启 (-s)，则遵循配置文件
                if (!_options.StreamingPlayback)
                    _options.StreamingPlayback = config.StreamingMode;

                // 尝试启用低延迟模式 (仅 Windows)
                if (System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows))
                {
                    try
                    {
                        _latencyHelper = new WasapiLowLatencyHelper();
                        _latencyHelper.EnableLowLatency();
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"[Wasapi] 启用低延迟辅助失败: {ex.Message}");
                    }
                }

                using var sdk = new AstraTtsSdk(config);

                Console.WriteLine("Initializing SDK...");
                var sw = Stopwatch.StartNew();
                try
                {
                    await sdk.InitializeAsync();
                }
                catch (Exception ex)
                {
                    return Fail($"SDK initialization failed: {ex.Message}", showUsage: false, errWriter);
                }
                sw.Stop();
                Console.WriteLine($"SDK Initialized in {sw.ElapsedMilliseconds}ms.");
                Console.WriteLine($"Sampling Rate: {sdk.SamplingRate}Hz");
                Console.WriteLine($"Available Avatars: {sdk.Avatars.Count}");

                // Resolve avatar / reference (CLI overrides, else config defaults)
                _currentAvatarId = string.IsNullOrWhiteSpace(_options.AvatarOverride) ? config.DefaultAvatarId : _options.AvatarOverride;
                if (!string.IsNullOrWhiteSpace(_options.AvatarOverride) && sdk.GetAvatar(_currentAvatarId) == null)
                {
                    var available = sdk.Avatars.Count > 0
                        ? string.Join(", ", sdk.Avatars.Select(a => a.Id))
                        : "(none)";
                    return Fail($"Unknown avatar '{_options.AvatarOverride}'. Available avatars: {available}", showUsage: false, errWriter);
                }

                var resolvedAvatar = sdk.GetAvatar(_currentAvatarId) ?? config.GetDefaultAvatar();
                if (!string.IsNullOrWhiteSpace(_options.RefOverride))
                {
                    if (resolvedAvatar == null)
                        return Fail($"Unknown reference '{_options.RefOverride}': no avatar configured.", showUsage: false, errWriter);
                    if (resolvedAvatar.References.All(r => r.Id != _options.RefOverride))
                    {
                        var available = resolvedAvatar.References.Count > 0
                            ? string.Join(", ", resolvedAvatar.References.Select(r => r.Id))
                            : "(none)";
                        return Fail($"Unknown reference '{_options.RefOverride}' for avatar '{resolvedAvatar.Id}'. Available references: {available}", showUsage: false, errWriter);
                    }
                    _currentReferenceId = _options.RefOverride;
                }
                else
                {
                    _currentReferenceId = resolvedAvatar?.GetDefaultReference()?.Id;
                }

                if (_options.Bench)
                {
                    var benchText = _options.RemainingArgs.Count > 0
                        ? string.Join(" ", _options.RemainingArgs)
                        : "今天天气很不错，我们一起去公园散步吧。";
                    try
                    {
                        var json = await RunBenchmark(sdk, benchText, _options.BenchRuns);
                        if (json != null)
                        {
                            var jsonOutWriter = realOut ?? outWriter;
                            jsonOutWriter.WriteLine(json);
                            if (!string.IsNullOrWhiteSpace(_options.BenchJsonPath))
                            {
                                EnsureDirectoryExists(_options.BenchJsonPath);
                                File.WriteAllText(_options.BenchJsonPath, json);
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        return Fail($"Benchmark failed: {ex.Message}", showUsage: false, errWriter);
                    }
                    return ExitSuccess;
                }
                else if (_options.RemainingArgs.Count > 0)
                {
                    // Simple one-shot mode
                    string text = string.Join(" ", _options.RemainingArgs);
                    try
                    {
                        await RunOneShot(sdk, text);
                    }
                    catch (Exception ex)
                    {
                        return Fail($"Synthesis failed: {ex.Message}", showUsage: false, errWriter);
                    }
                    return ExitSuccess;
                }
                else
                {
                    ShowUsage(outWriter);
                    Console.WriteLine("\nEntering interactive mode...\n");
                    await RunInteractive(sdk);
                    return ExitSuccess;
                }
            }
            catch (Exception ex)
            {
                return Fail(ex is TtsValidationException
                    ? $"Validation error: {ex.Message}"
                    : $"Unexpected error: {ex.Message}", showUsage: false, errWriter);
            }
            finally
            {
                if (realOut != null)
                    Console.SetOut(realOut);
            }
        }

        static int Fail(string message, bool showUsage = false, TextWriter? errWriter = null)
        {
            var writer = errWriter ?? Console.Error;
            writer.WriteLine($"Error: {message}");
            if (showUsage)
                ShowUsage(writer);
            return ExitError;
        }

        static void PrintError(string message)
        {
            Console.Error.WriteLine($"[Error] {message}");
        }

        static TtsOptions BuildOptions() => _options.ToTtsOptions();

        static string GetDefaultOutputPath(string avatarId)
        {
            return $"{avatarId}_{DateTime.Now:yyyyMMdd_HHmmss}.wav";
        }

        static string GetEffectiveOutputPath(string? outputPath, string avatarId)
        {
            if (string.IsNullOrWhiteSpace(outputPath))
            {
                return Path.GetFullPath(GetDefaultOutputPath(avatarId));
            }

            string path = Path.GetFullPath(outputPath.Trim('\"'));

            // 智能判断是目录还是文件：
            // 1. 已经是一个存在的目录
            // 2. 路径以分隔符结尾 (e.g. "out/")
            // 3. 路径没有扩展名 (e.g. "results" -> 视为目录)
            bool isExplicitDir = Directory.Exists(path) ||
                                 path.EndsWith(Path.DirectorySeparatorChar.ToString()) ||
                                 path.EndsWith(Path.AltDirectorySeparatorChar.ToString());

            bool hasExtension = Path.HasExtension(path);

            if (isExplicitDir || !hasExtension)
            {
                // 视为目录，拼接带时间戳的文件名
                return Path.Combine(path, GetDefaultOutputPath(avatarId));
            }

            // 视为具体文件名
            return path;
        }

        static void EnsureDirectoryExists(string filePath)
        {
            string? dir = Path.GetDirectoryName(filePath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            {
                Directory.CreateDirectory(dir);
            }
        }

        /// <summary>
        /// 性能基准：冷启动 1 次 + N 次热跑，输出分阶段耗时与实时率。
        /// 用法：astra-cli --bench [N] -c config.yaml -- "文本"
        /// 指定 --json/--bench-json 时返回 JSON 字符串（不打印人类可读输出）。
        /// </summary>
        static async Task<string?> RunBenchmark(AstraTtsSdk sdk, string text, int runs)
        {
            bool json = _options.JsonOutput;
            var options = BuildOptions();
            int outputRate = await sdk.GetSamplingRateAsync(_currentAvatarId);
            if (!json)
            {
                Console.WriteLine($"\n[Bench] text: {text}");
                Console.WriteLine($"[Bench] runs: 1 warmup + {runs}");
                Console.WriteLine($"[Bench] threads: intra={Environment.ProcessorCount} config, provider={outputRate}Hz output\n");
            }

            var totals = new List<InferenceStats>();
            var records = new List<BenchRun>();
            for (int i = 0; i <= runs; i++)
            {
                var sw = Stopwatch.StartNew();
                var result = await sdk.PredictAsync(text, options, _currentAvatarId, _currentReferenceId);
                sw.Stop();

                var st = result.Stats;
                bool warmup = i == 0;
                if (!warmup && st != null) totals.Add(st);

                int runRate = result.SampleRate > 0 ? result.SampleRate : outputRate;
                double audioSecs = result.Audio.Length / (double)runRate;
                double wallMs = sw.Elapsed.TotalMilliseconds;
                double runRtf = st != null && st.Rtf > 0
                    ? st.Rtf
                    : (audioSecs > 0 ? wallMs / 1000.0 / audioSecs : 0);

                if (!json)
                {
                    Console.WriteLine($"[{(warmup ? "warmup" : "run " + i),-7}] wall={sw.ElapsedMilliseconds,6}ms " +
                                      $"tokens={result.TokenCount,4} audio={result.Audio.Length / (double)runRate:F2}s" +
                                      (st != null ? $" RTF={st.Rtf:F3}" : ""));
                    if (!warmup && st != null)
                        Console.WriteLine(st.ToDetailedString());
                }

                records.Add(new BenchRun
                {
                    Index = i,
                    Warmup = warmup,
                    WallMs = wallMs,
                    AudioSeconds = audioSecs,
                    Rtf = runRtf,
                    Tokens = result.TokenCount,
                    Breakdown = st != null ? ToBreakdown(st) : null
                });
            }

            BenchAverages? averages = null;
            BenchBreakdown? avgBreakdown = null;
            if (totals.Count > 0)
            {
                double avgRtf = totals.Average(s => s.Rtf);
                double avgMs = totals.Average(s => s.TotalMs);
                double avgAudio = totals.Average(s => s.AudioSeconds);
                double avgWall = records.Where(r => !r.Warmup).Select(r => r.WallMs).DefaultIfEmpty(0).Average();
                if (!json)
                {
                    Console.WriteLine($"\n[Bench] average over {totals.Count} runs: " +
                                      $"total={avgMs:F0}ms audio={avgAudio:F2}s RTF={avgRtf:F3}");
                    Console.WriteLine($"[Bench] breakdown (avg ms): frontend={totals.Average(s => s.FrontendMs):F0} " +
                                      $"gpt_enc={totals.Average(s => s.GptEncoderMs):F0} " +
                                      $"gpt_step={totals.Average(s => s.GptStepMs):F0} " +
                                      $"kv={totals.Average(s => s.KvUpdateMs):F0} " +
                                      $"encp={totals.Average(s => s.EncpMs):F0} " +
                                      $"cfm={totals.Average(s => s.CfmStepMs):F0} " +
                                      $"voc={totals.Average(s => s.VocoderMs):F0}");
                }

                avgBreakdown = new BenchBreakdown
                {
                    Frontend = totals.Average(s => s.FrontendMs),
                    GptEnc = totals.Average(s => s.GptEncoderMs),
                    GptStep = totals.Average(s => s.GptStepMs),
                    Kv = totals.Average(s => s.KvUpdateMs),
                    Encp = totals.Average(s => s.EncpMs),
                    Cfm = totals.Average(s => s.CfmStepMs),
                    Voc = totals.Average(s => s.VocoderMs)
                };
                averages = new BenchAverages
                {
                    Runs = totals.Count,
                    WallMs = avgWall,
                    TotalMs = avgMs,
                    AudioSeconds = avgAudio,
                    Rtf = avgRtf,
                    Breakdown = avgBreakdown
                };
            }

            if (!json) return null;

            var report = new BenchReport
            {
                Text = text,
                Runs = runs,
                Warmup = 1,
                Avatar = _currentAvatarId,
                Reference = _currentReferenceId,
                Config = TTSConfig.LoadedPath,
                SampleRate = outputRate,
                Samples = records,
                Averages = averages,
                Breakdown = avgBreakdown
            };
            return JsonSerializer.Serialize(report, BenchJsonOptions);
        }

        static BenchBreakdown ToBreakdown(InferenceStats stats) => new()
        {
            Frontend = stats.FrontendMs,
            GptEnc = stats.GptEncoderMs,
            GptStep = stats.GptStepMs,
            Kv = stats.KvUpdateMs,
            Encp = stats.EncpMs,
            Cfm = stats.CfmStepMs,
            Voc = stats.VocoderMs
        };

        static async Task RunOneShot(AstraTtsSdk sdk, string text)
        {
            Console.WriteLine($"Synthesizing: {text}");
            await SynthesizeAsync(sdk, text, interactive: false);
        }

        static async Task SynthesizeAsync(AstraTtsSdk sdk, string text, bool interactive)
        {
            if (_options.StreamFilePath != null)
            {
                await RunStreamingToFile(sdk, text, _options.StreamFilePath);
            }
            else if (_options.StreamingPlayback)
            {
                await RunStreamingPlayback(sdk, text);
            }
            else
            {
                var sw = Stopwatch.StartNew();
                var options = BuildOptions();
                var result = await sdk.PredictAsync(text, options, _currentAvatarId, _currentReferenceId);
                sw.Stop();

                string fileName = GetEffectiveOutputPath(_options.OutputPath, _currentAvatarId ?? "default");
                EnsureDirectoryExists(fileName);
                int outputRate = result.SampleRate > 0 ? result.SampleRate : sdk.SamplingRate;
                AudioHelper.SaveWav(fileName, result.Audio, outputRate);
                if (interactive)
                    Console.WriteLine($"Done in {sw.ElapsedMilliseconds}ms. Saved to {fileName}");
                else
                    Console.WriteLine($"Saved to {fileName} (Time: {sw.ElapsedMilliseconds}ms)");
            }
        }

        static async Task RunInteractive(AstraTtsSdk sdk)
        {
            while (true)
            {
                Console.Write("Input > ");
                string? line = Console.ReadLine();
                if (line == null) break; // EOF
                string input = line.Trim();
                if (string.IsNullOrWhiteSpace(input)) continue;

                if (input.StartsWith("/"))
                {
                    if (input.Equals("/exit", StringComparison.OrdinalIgnoreCase))
                        break;
                    try
                    {
                        await HandleCommand(sdk, input);
                    }
                    catch (Exception ex)
                    {
                        PrintError(ex.Message);
                    }
                    continue;
                }

                // Synthesize
                try
                {
                    await SynthesizeAsync(sdk, input, interactive: true);
                }
                catch (Exception ex)
                {
                    PrintError(ex.Message);
                }
            }
        }

        /// <summary>
        /// 无播放的流式合成：把块按顺序写成一个 wav，并打印首块延迟/总耗时/RTF，
        /// 用于不依赖声卡实时播放实测流式管线（与 GPU 声学窗口重叠）的真实速度。
        /// </summary>
        static async Task RunStreamingToFile(AstraTtsSdk sdk, string text, string path)
        {
            Console.WriteLine("🎵 Streaming to file...");
            var options = BuildOptions();
            int outputRate = await sdk.GetSamplingRateAsync(_currentAvatarId);
            var sw = Stopwatch.StartNew();
            var all = new List<float>();
            double firstChunkMs = -1;
            int chunks = 0;

            await foreach (var chunk in sdk.PredictStreamAsync(text, options, avatarId: _currentAvatarId, referenceId: _currentReferenceId))
            {
                chunks++;
                if (firstChunkMs < 0) firstChunkMs = sw.Elapsed.TotalMilliseconds;
                if (chunk.Length > 0) all.AddRange(chunk);
                Console.Write($"\r🔊 Chunk {chunks}: +{chunk.Length / (double)outputRate:F2}s " +
                              $"(累计 {all.Count / (double)outputRate:F2}s, {sw.ElapsedMilliseconds}ms)   ");
            }

            sw.Stop();
            Console.WriteLine();
            EnsureDirectoryExists(path);
            AudioHelper.SaveWav(path, all.ToArray(), outputRate);

            double audioSecs = all.Count / (double)outputRate;
            Console.WriteLine($"首块 {firstChunkMs:F0}ms | 总 {sw.ElapsedMilliseconds}ms | " +
                              $"{chunks} chunks | 音频 {audioSecs:F2}s | RTF {sw.ElapsedMilliseconds / 1000.0 / Math.Max(audioSecs, 1e-6):F3}");
            Console.WriteLine($"Saved to {path}");
        }

        static async Task RunStreamingPlayback(AstraTtsSdk sdk, string text)
        {
            Console.WriteLine("🎵 Streaming playback...");
            var sw = Stopwatch.StartNew();
            int outputRate = await sdk.GetSamplingRateAsync(_currentAvatarId);

            var ttsFormat = new WaveFormat(outputRate, 16, 1);
            var lockFreeProvider = new LockFreeWaveProvider(ttsFormat, sdk.Config.LockFreeBufferSize)
            {
                ReadFully = true
            };

            // Setup audio output
            bool isWindows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows);
            IDisposable? waveOut = null;
            UnixAudioPlayer? unixPlayer = null;

            if (isWindows)
            {
                var wo = new WasapiOut(
                    sdk.Config.WasapiExclusiveMode
                        ? NAudio.CoreAudioApi.AudioClientShareMode.Exclusive
                        : NAudio.CoreAudioApi.AudioClientShareMode.Shared,
                    50);

                IWaveProvider audioSource = lockFreeProvider;
                if (sdk.Config.WasapiExclusiveMode)
                {
                    var targetFormat = new WaveFormat(48000, 16, 2);
                    var resampler = new MediaFoundationResampler(lockFreeProvider, targetFormat) { ResamplerQuality = 1 };
                    audioSource = resampler;
                }
                wo.Init(audioSource);
                waveOut = wo;
            }
            else
            {
                unixPlayer = new UnixAudioPlayer();
                unixPlayer.Init(outputRate);
                waveOut = unixPlayer;
            }

            using var pipeline = new AudioPipeline(outputRate, 20, 20);
            var options = BuildOptions();

            int chunkCount = 0;
            bool playbackStarted = false;
            int preBufferChunks = sdk.Config.StreamingPreBufferChunks;
            var allAudio = new List<float>();

            await foreach (var chunk in sdk.PredictStreamAsync(text, options, avatarId: _currentAvatarId, referenceId: _currentReferenceId))
            {
                chunkCount++;
                int samples = chunk.Length;

                // 通过流水线处理增量 (CrossFade + HPF + PCM 转换)
                var (pcmBytes, pcmLen) = pipeline.ProcessChunk(chunk, samples, false);
                try
                {
                    if (isWindows)
                    {
                        lockFreeProvider.AddSamples(pcmBytes, 0, pcmLen);
                    }
                    else
                    {
                        unixPlayer?.AddSamples(pcmBytes, 0, pcmLen);
                    }
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(pcmBytes);
                }

                if (!playbackStarted && chunkCount >= preBufferChunks)
                {
                    if (isWindows) (waveOut as WasapiOut)?.Play();
                    else unixPlayer?.Play();
                    playbackStarted = true;
                }

                double bufSecs = isWindows ? lockFreeProvider.BufferedBytes / (double)(outputRate * 2) : 0;
                string bufInfo = isWindows ? $"(buf: {bufSecs:F1}s)" : "";
                Console.Write($"\r🔊 Chunk {chunkCount}: +{samples / (double)outputRate:F2}s {bufInfo}  ");

                allAudio.AddRange(chunk);
            }

            // 处理最后一块的淡出
            float[] silence = ArrayPool<float>.Shared.Rent(500);
            Array.Clear(silence, 0, 500);
            try
            {
                var (pcmBytes, pcmLen) = pipeline.ProcessChunk(silence, 500, true);
                try
                {
                    if (isWindows) lockFreeProvider.AddSamples(pcmBytes, 0, pcmLen);
                    else unixPlayer?.AddSamples(pcmBytes, 0, pcmLen);
                }
                finally { ArrayPool<byte>.Shared.Return(pcmBytes); }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(silence);
            }
            pipeline.Reset();

            if (!playbackStarted)
            {
                if (isWindows) (waveOut as WasapiOut)?.Play();
                else unixPlayer?.Play();
            }

            // Wait for playback to finish
            if (isWindows)
            {
                while (lockFreeProvider.BufferedBytes > 0) await Task.Delay(100);
            }
            else
            {
                unixPlayer?.WaitForFinish();
            }
            await Task.Delay(200);

            if (isWindows) (waveOut as WasapiOut)?.Stop();
            else unixPlayer?.Stop();

            waveOut?.Dispose();
            sw.Stop();

            Console.WriteLine();
            Console.WriteLine($"✅ Streaming complete | Chunks: {chunkCount} | Time: {sw.ElapsedMilliseconds}ms");

            string savePath = GetEffectiveOutputPath(_options.OutputPath, _currentAvatarId ?? "default");
            EnsureDirectoryExists(savePath);
            AudioHelper.SaveWav(savePath, allAudio.ToArray(), outputRate);
            Console.WriteLine($"Saved to {savePath}");
        }

        static async Task HandleCommand(AstraTtsSdk sdk, string input)
        {
            var parts = input.Split(' ', 2, StringSplitOptions.RemoveEmptyEntries);
            var rawCommand = parts[0].ToLower(); // e.g., "/out"
            var arg = parts.Length > 1 ? parts[1] : null;

            // 定义所有可用指令及其处理逻辑
            var commands = new (string Name, string Description, Func<Task> Handler)[]
            {
                ("/reload", "Reload configuration", async () => {
                    Console.WriteLine("Reloading configuration...");
                    var sw = Stopwatch.StartNew();
                    await sdk.ReloadConfigAsync();
                    sw.Stop();
                    // Sync CLI state with new config (keep explicit CLI overrides)
                    _currentAvatarId = string.IsNullOrWhiteSpace(_options.AvatarOverride) ? sdk.Config.DefaultAvatarId : _options.AvatarOverride;
                    var avatar = sdk.GetAvatar(_currentAvatarId);
                    if (avatar == null && string.IsNullOrWhiteSpace(_options.AvatarOverride))
                        avatar = sdk.Config.GetDefaultAvatar();
                    _currentReferenceId = !string.IsNullOrWhiteSpace(_options.RefOverride)
                        ? _options.RefOverride
                        : avatar?.GetDefaultReference()?.Id;

                    Console.WriteLine($"Configuration reloaded in {sw.ElapsedMilliseconds}ms.");
                    Console.WriteLine($"Current Avatar: {_currentAvatarId} (Synced)");
                    Console.WriteLine($"Available Avatars: {sdk.Avatars.Count}");
                }),
                ("/avatars", "List all available avatars", async () => {
                    if (sdk.Avatars.Count == 0) Console.WriteLine("No avatars configured.");
                    else {
                        Console.WriteLine("Available Avatars:");
                        foreach (var avatar in sdk.Avatars) {
                            var marker = avatar.Id == _currentAvatarId ? " [*]" : "";
                            Console.WriteLine($"  - {avatar.Id}: {avatar.Name}{marker}");
                        }
                    }
                    await Task.CompletedTask;
                }),
                ("/avatar", "<id> - Switch to avatar", async () => {
                    if (string.IsNullOrEmpty(arg)) Console.WriteLine("Usage: /avatar <avatarId>");
                    else {
                        var avatar = sdk.GetAvatar(arg);
                        if (avatar == null) Console.WriteLine($"Avatar '{arg}' not found.");
                        else {
                            _currentAvatarId = arg;
                            _currentReferenceId = avatar.GetDefaultReference()?.Id;
                            Console.WriteLine($"Switched to avatar: {avatar.Name} (ID: {avatar.Id})");
                        }
                    }
                    await Task.CompletedTask;
                }),
                ("/refs", "List references for current avatar", async () => {
                    var avatar = sdk.GetAvatar(_currentAvatarId);
                    if (avatar == null) {
                        Console.WriteLine($"Current avatar '{_currentAvatarId}' not found.");
                    } else if (avatar.References.Count == 0) {
                        Console.WriteLine($"No references configured for avatar '{avatar.Name}'.");
                    } else {
                        Console.WriteLine($"References for '{avatar.Name}':");
                        foreach (var r in avatar.References) {
                            var marker = r.Id == _currentReferenceId ? " [*]" : "";
                            Console.WriteLine($"  - {r.Id}: {r.Name ?? r.AudioPath}{marker}");
                        }
                    }
                    await Task.CompletedTask;
                }),
                ("/ref", "<id> - Switch reference audio", async () => {
                    if (string.IsNullOrEmpty(arg)) Console.WriteLine("Usage: /ref <referenceId>");
                    else {
                        _currentReferenceId = arg;
                        Console.WriteLine($"Reference audio set to: {arg}");
                    }
                    await Task.CompletedTask;
                }),
                ("/stream", "- Toggle streaming playback", async () => {
                    _options.StreamingPlayback = !_options.StreamingPlayback;
                    Console.WriteLine($"Streaming playback: {(_options.StreamingPlayback ? "ON" : "OFF")}");
                    await Task.CompletedTask;
                }),
                ("/output", "<path> - Set output file path", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current output path: {(_options.OutputPath ?? "(Default/Not Set)")}");
                        Console.WriteLine("Usage: /output <path> | off | clear");
                    } else if (arg.ToLower() is "off" or "clear" or "none" or "-") {
                        _options.OutputPath = null;
                        Console.WriteLine("Output path cleared. Will use default filename in current directory.");
                    } else {
                        _options.OutputPath = arg.Trim('\"');
                        string effective = GetEffectiveOutputPath(_options.OutputPath, _currentAvatarId ?? "default");
                        Console.WriteLine($"Output path base set to: {_options.OutputPath}");
                        Console.WriteLine($"Example full path: {effective}");
                    }
                    await Task.CompletedTask;
                }),

                ("/priority", "<mode> - Set G2P priority (0=DictFirst, 1=DictOnly, 2=ModelFirst)", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current G2P Priority: {(_options.PriorityMode?.ToString() ?? "Default (0)")}");
                        Console.WriteLine("Usage: /priority <0|1|2|default>");
                    } else if (arg.ToLower() == "default" || arg == "-1") {
                        _options.PriorityMode = null;
                        Console.WriteLine("G2P Priority set to: Default (from config)");
                    } else if (int.TryParse(arg, out int p)) {
                        _options.PriorityMode = p;
                        sdk.Config.G2P.PriorityMode = p; // 同步到 SDK 配置以便 Apply 时一致
                        await sdk.ApplyConfigAsync();
                        Console.WriteLine($"G2P Priority set to: {p}");
                    }
                    await Task.CompletedTask;
                }),
                ("/langs", "<l1,l2> - Set allowed languages (zh, en, ja)", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current Allowed Languages: {string.Join(", ", sdk.Config.G2P.Languages)}");
                        Console.WriteLine("Usage: /langs zh,en | zh,ja | en");
                    } else {
                        var newLangs = arg.Split(',').Select(s => s.Trim()).ToList();
                        sdk.Config.G2P.Languages = newLangs;
                        await sdk.ApplyConfigAsync(); // 重载以应用语言约束重选 MixedLanguageG2P
                        Console.WriteLine($"Allowed Languages set to: {string.Join(", ", newLangs)}");
                    }
                    await Task.CompletedTask;
                }),
                ("/help", "- Show this help", async () => {
                    Console.WriteLine("Commands:");
                    // 这里可以直接通过变量访问
                    await Task.CompletedTask; // 会在下面单独处理帮助输出显示
                })
            };

            if (rawCommand == "/help" || rawCommand == "/?")
            {
                ShowUsage();
                return;
            }

            // 优先精确匹配
            var exactMatch = commands.FirstOrDefault(c => c.Name.Equals(rawCommand, StringComparison.OrdinalIgnoreCase));
            if (exactMatch.Name != null)
            {
                await exactMatch.Handler();
                return;
            }

            // 模糊匹配 (前缀匹配)
            var matches = commands.Where(c => c.Name.StartsWith(rawCommand, StringComparison.OrdinalIgnoreCase)).ToList();

            if (matches.Count == 0)
            {
                Console.WriteLine($"Unknown command: {rawCommand}. Type /help for available commands.");
            }
            else if (matches.Count == 1)
            {
                var cmd = matches[0];
                Console.WriteLine($"[Fuzzy Match] Executing: {cmd.Name}");
                await cmd.Handler();
            }
            else
            {
                Console.WriteLine($"Ambiguous command '{rawCommand}'. Possible matches:");
                foreach (var m in matches)
                {
                    Console.WriteLine($"  {m.Name}");
                }
            }
        }
        static int RunG2PDump(
            TTSConfig config,
            string text,
            string? explicitLanguage,
            bool hasLangsOverride,
            bool jsonOutput,
            TextWriter outWriter,
            TextWriter errWriter)
        {
            string? sharedDir = ResolveG2PSharedDir(config);
            if (sharedDir == null)
            {
                return Fail(
                    "G2P resources not found. Expected 'resources/shared/g2p' in config ResourcesDir, " +
                    "ASTRATTS_SHARED_DIR, or current repository directory.",
                    showUsage: false,
                    errWriter);
            }

            string zhDir = Path.Combine(sharedDir, "g2p", "dicts", "chinese");
            string vocab = Path.Combine(zhDir, "opencpop-strict.txt");
            string pinyinDict = Path.Combine(zhDir, "mandarin_pinyin.dict");
            string polyJson = Path.Combine(zhDir, "polyphonic.json");
            string jiebaDir = Path.Combine(zhDir, "jieba");

            string enDictDir = Path.Combine(sharedDir, "g2p", "dicts", "english");
            string cmuDict = Path.Combine(enDictDir, "cmudict.dict");
            string enSpecial = Path.Combine(enDictDir, "en_special_words.txt");
            string enModelBase = Path.Combine(sharedDir, "g2p", "models", "english");
            string posDir = Path.Combine(enModelBase, "taggers", "averaged_perceptron_tagger_eng");
            string segDir = Path.Combine(enModelBase, "wordsegment");
            string? neuralModel = ResolveNeuralG2PModel(sharedDir);

            if (!File.Exists(vocab) || !File.Exists(pinyinDict) || !File.Exists(polyJson) || !Directory.Exists(jiebaDir) ||
                !File.Exists(cmuDict) || !File.Exists(enSpecial) || !Directory.Exists(posDir) || !Directory.Exists(segDir))
            {
                return Fail($"Incomplete G2P resources under '{sharedDir}'. Expected Chinese/English dictionaries and taggers.", showUsage: false, errWriter);
            }

            string customDict = "";
            if (!string.IsNullOrWhiteSpace(config.CustomDictFullPath) && File.Exists(config.CustomDictFullPath))
                customDict = config.CustomDictFullPath;
            else
            {
                string candidate = Path.Combine(sharedDir, "custom_dict.txt");
                if (File.Exists(candidate)) customDict = candidate;
            }

            string jpDictDir = Path.Combine(sharedDir, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");
            JapaneseG2P? japanese = null;
            try
            {
                var chinese = new ChineseG2P(vocab, pinyinDict, customDict, polyJson, jiebaDir);
                var english = new EnglishG2P(cmuDict, neuralModel, string.IsNullOrEmpty(customDict) ? null : customDict,
                    posDir, segDir, enSpecial, _options.PriorityMode ?? config.G2P.PriorityMode);
                english.DebugMode = config.DebugMode;

                if (Directory.Exists(jpDictDir))
                {
                    japanese = new JapaneseG2P(jpDictDir, string.IsNullOrEmpty(customDict) ? null : customDict);
                    japanese.DebugMode = config.DebugMode;
                }

                var allowedLangs = new List<string>(config.G2P.Languages ?? new List<string> { "zh", "en" });
                if (!hasLangsOverride && japanese != null && !allowedLangs.Contains("ja", StringComparer.OrdinalIgnoreCase))
                {
                    if (LanguageDetector.DetectMode(text) == LanguageDetector.LanguageMode.Japanese)
                        allowedLangs.Add("ja");
                }
                if (!string.IsNullOrWhiteSpace(explicitLanguage))
                {
                    string normLang = explicitLanguage.Equals("jp", StringComparison.OrdinalIgnoreCase) ? "ja" : explicitLanguage.ToLowerInvariant();
                    if (!allowedLangs.Contains(normLang, StringComparer.OrdinalIgnoreCase))
                        allowedLangs.Add(normLang);
                }

                var mixed = new MixedLanguageG2P(chinese, english, japanese, allowedLangs);
                mixed.DebugMode = config.DebugMode;

                string preprocessed = LanguageDetector.NormalizePunctuation(text);
                var res = mixed.Process(preprocessed, explicitLanguage, _options.PriorityMode ?? config.G2P.PriorityMode);
                long[] phoneIds = res.PhoneIds is { Length: > 0 } ? res.PhoneIds : Symbols.GetIds(res.Phones);
                var segments = res.Segments ?? new List<LanguageSegment>();
                var langTags = (res.LanguageTags ?? Array.Empty<PhoneLanguage>()).Select(l => l.ToString()).ToArray();

                if (jsonOutput)
                {
                    var payload = new
                    {
                        input = text,
                        normalizedText = res.NormalizedText,
                        phones = res.Phones,
                        phoneIds = phoneIds,
                        word2Ph = res.Word2Ph,
                        languageTags = langTags,
                        segments = segments.Select(s => new
                        {
                            text = s.Text,
                            language = s.Language.ToString(),
                            startPhoneIndex = s.StartPhoneIndex,
                            phoneCount = s.PhoneCount,
                            word2Ph = s.Word2Ph ?? Array.Empty<int>()
                        }).ToArray()
                    };
                    outWriter.WriteLine(JsonSerializer.Serialize(payload, BenchJsonOptions));
                }
                else
                {
                    outWriter.WriteLine($"Input:          {text}");
                    outWriter.WriteLine($"NormalizedText: {res.NormalizedText}");
                    outWriter.WriteLine($"Phones ({res.Phones.Count}):    {string.Join(" ", res.Phones)}");
                    outWriter.WriteLine($"PhoneIds ({phoneIds.Length}):  {string.Join(" ", phoneIds)}");
                    outWriter.WriteLine($"Word2Ph ({res.Word2Ph.Length}):   [{string.Join(", ", res.Word2Ph)}]");
                    outWriter.WriteLine($"Segments ({segments.Count}):");
                    for (int i = 0; i < segments.Count; i++)
                    {
                        var seg = segments[i];
                        var segW2P = seg.Word2Ph != null ? string.Join(", ", seg.Word2Ph) : "";
                        outWriter.WriteLine($"  [{i}] ({seg.Language}) \"{seg.Text}\" phones=[{seg.StartPhoneIndex}..{seg.StartPhoneIndex + seg.PhoneCount}) count={seg.PhoneCount} word2ph=[{segW2P}]");
                    }
                }

                return ExitSuccess;
            }
            catch (Exception ex)
            {
                return Fail($"G2P dump failed: {ex.Message}", showUsage: false, errWriter);
            }
            finally
            {
                japanese?.Dispose();
            }
        }

        static string? ResolveG2PSharedDir(TTSConfig config)
        {
            static bool HasG2P(string? dir) =>
                !string.IsNullOrWhiteSpace(dir) &&
                File.Exists(Path.Combine(dir, "g2p", "dicts", "chinese", "opencpop-strict.txt"));

            if (HasG2P(config.SharedDir))
                return config.SharedDir;

            string? envShared = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR");
            if (HasG2P(envShared))
                return Path.GetFullPath(envShared!);

            string cwdShared = Path.Combine(Directory.GetCurrentDirectory(), "resources", "shared");
            if (HasG2P(cwdShared))
                return cwdShared;

            string? cur = AppDomain.CurrentDomain.BaseDirectory;
            for (int depth = 0; depth < 6 && !string.IsNullOrEmpty(cur); depth++)
            {
                string candidate = Path.Combine(cur, "resources", "shared");
                if (HasG2P(candidate))
                    return candidate;
                cur = Directory.GetParent(cur)?.FullName;
            }

            return null;
        }

        static string? ResolveNeuralG2PModel(string sharedDir)
        {
            string nested = Path.Combine(sharedDir, "g2p", "models", "english", "checkpoint20.npz");
            if (File.Exists(nested)) return nested;
            string root = Path.Combine(sharedDir, "g2p", "models", "checkpoint20.npz");
            if (File.Exists(root)) return root;
            return null;
        }

        static string GetVersion()
        {
            var assembly = Assembly.GetExecutingAssembly();
            var informational = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
            if (!string.IsNullOrWhiteSpace(informational))
            {
                int plus = informational.IndexOf('+');
                if (plus >= 0) informational = informational[..plus];
                return informational;
            }
            var version = assembly.GetName().Version;
            return version != null ? $"{version.Major}.{version.Minor}.{version.Build}" : "unknown";
        }

        static void PrintBanner(TextWriter? writer = null, bool useColor = true)
        {
            writer ??= Console.Out;
            if (useColor) Console.ForegroundColor = ConsoleColor.Cyan;
            writer.WriteLine("========================================");
            writer.WriteLine($"       AstraTTS CLI Tool v{GetVersion()}");
            writer.WriteLine("========================================");
            if (useColor) Console.ResetColor();
        }

        internal static void ShowUsage(TextWriter? writer = null)
        {
            writer ??= Console.Out;
            writer.WriteLine("\nUsage: AstraTTS.CLI [options] [text]");

            writer.WriteLine("\n[Options]");
            writer.WriteLine("  -c, --config <path>  Path to config.yaml (Default: config.yaml)");
            writer.WriteLine("  -O, --output <path>  Output file or directory path");
            writer.WriteLine("  -s, --stream         Enable real-time streaming playback");
            writer.WriteLine("      --stream-file P  流式合成写到 wav（不播放），打印首块延迟/RTF");
            writer.WriteLine("  -p, --priority <0|1|2> G2P priority mode (0=DictFirst, 1=DictOnly, 2=ModelFirst)");
            writer.WriteLine("  -L, --langs <l1[,l2]>  Allowed languages (comma separated, e.g. zh,en)");
            writer.WriteLine("  --avatar <id>        Avatar ID (Default: config DefaultAvatarId)");
            writer.WriteLine("  --ref <id>           Reference audio ID (Default: avatar default reference)");
            writer.WriteLine("  --speed <float>      Speech speed (0.5-2.0)");
            writer.WriteLine("  --noise <float>      Noise scale (0-2.0)");
            writer.WriteLine("  --temperature <float> Sampling temperature ((0,2])");
            writer.WriteLine("  --top-k <int>        Top-K sampling (1-50)");
            writer.WriteLine("  --repetition-penalty <float> Repetition penalty (1.0-3.0, 1.0 disables)");
            writer.WriteLine("  --top-p <float>      Top-P nucleus sampling ((0,1], 1.0 disables)");
            writer.WriteLine("  --chunk-size <int>   Streaming chunk size (1-256)");
            writer.WriteLine("  --sample-steps <int> CFM ODE steps (4|8|16|32)");
            writer.WriteLine("  --cfg <float>        CFM CFG rate (0-2.0)");
            writer.WriteLine("  --debug              Enable detailed debug logging");
            writer.WriteLine("  --g2p-dump <text>    Inference-free G2P diagnostic dump for positional text (normalized text, segments, phones, IDs, Word2Ph); use -- before text starting with '-'");
            writer.WriteLine("  --lang <zh|en|ja>    Explicit language hint for --g2p-dump");
            writer.WriteLine("  --bench [runs]       Benchmark: warmup + N runs, print per-stage timings and RTF");
            writer.WriteLine("  --json               With --bench or --g2p-dump, print machine-readable JSON to stdout only");
            writer.WriteLine("  --bench-json [path]  With --bench, print JSON to stdout and optionally write it to path");
            writer.WriteLine("                       (use --bench-json=path for an unambiguous path)");
            writer.WriteLine("  -h, --help           Show this help information");
            writer.WriteLine("  --                   Treat all following arguments as text");
            writer.WriteLine("  (--flag=value is supported for all options taking a value)");

            writer.WriteLine("\n[Interactive Commands]");
            writer.WriteLine("  /avatar <id>     Switch to a different voice");
            writer.WriteLine("  /avatars         List all available voices");
            writer.WriteLine("  /ref <id>        Switch reference audio within current voice");
            writer.WriteLine("  /refs            List all reference audios for current voice");
            writer.WriteLine("  /stream          Toggle streaming playback ON/OFF");
            writer.WriteLine("  /output <path>   Change output file or directory");
            writer.WriteLine("  /priority <0|1|2> Change G2P priority mode");
            writer.WriteLine("  /langs <l1[,l2]>   Change allowed languages (comma separated, e.g. zh,en)");
            writer.WriteLine("  /reload          Reload configuration and models");
            writer.WriteLine("  /help            Show this command list");
            writer.WriteLine("  /exit            Quit AstraTTS CLI");
            writer.WriteLine("\n[Exit Codes]");
            writer.WriteLine("  0  Success (including --help and normal interactive exit)");
            writer.WriteLine("  1  Argument/config/SDK/synthesis/benchmark error");
            writer.WriteLine();
        }
    }
}

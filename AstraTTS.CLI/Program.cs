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
        private const int ExitSuccess = 0;
        private const int ExitError = 1;

        private static string? _currentAvatarId;
        private static string? _currentReferenceId;
        private static string? _outputPath;
        private static bool _streamingPlayback;
        private static string? _streamFilePath;
        private static int? _priorityMode;
        private static bool _bench;
        private static int _benchRuns = 3;
        private static bool _jsonOutput;
        private static string? _benchJsonPath;
        private static bool _g2pDump;
        private static string? _explicitLanguage;
        private static WasapiLowLatencyHelper? _latencyHelper;

        // CLI 合成参数覆盖值（未指定时沿用 TtsOptions 默认值）
        private static string? _avatarOverride;
        private static string? _refOverride;
        private static float? _speedOverride;
        private static float? _noiseOverride;
        private static float? _temperatureOverride;
        private static int? _topKOverride;
        private static int? _chunkSizeOverride;
        private static int? _sampleStepsOverride;
        private static float? _cfgOverride;

        private static readonly JsonSerializerOptions BenchJsonOptions = new()
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        };

        static async Task<int> Main(string[] args)
        {
            TextWriter? realOut = null;
            try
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

                // JSON bench 模式下 stdout 只输出 JSON，跳过 banner 与日志
                bool jsonCandidate = args.Any(a =>
                    a.Equals("--json", StringComparison.OrdinalIgnoreCase) ||
                    a.Equals("--bench-json", StringComparison.OrdinalIgnoreCase) ||
                    a.StartsWith("--bench-json=", StringComparison.OrdinalIgnoreCase));
                bool bannerPrinted = false;
                if (!jsonCandidate)
                {
                    PrintBanner();
                    bannerPrinted = true;
                }

                // Parse arguments
                string? configPath = null;
                bool? forceDebug = null;
                bool helpRequested = false;
                List<string> remainingArgs = new List<string>();
                bool stopParsingFlags = false;
                List<string>? langsOverride = null;

                for (int i = 0; i < args.Length; i++)
                {
                    string arg = args[i];

                    if (stopParsingFlags)
                    {
                        remainingArgs.Add(arg);
                        continue;
                    }

                    if (arg == "--")
                    {
                        stopParsingFlags = true;
                        continue;
                    }

                    if (arg.StartsWith("-"))
                    {
                        string flag = arg;
                        string? value = null;

                        if (arg.Contains('='))
                        {
                            var parts = arg.Split('=', 2);
                            flag = parts[0];
                            value = parts[1];
                        }

                        switch (flag.ToLowerInvariant())
                        {
                            case "-c":
                            case "--config":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var configValue, out var configError))
                                    return Fail(configError!, showUsage: true);
                                configPath = configValue;
                                break;

                            case "-o":
                            case "-O":
                            case "--output":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var outputValue, out var outputError))
                                    return Fail(outputError!, showUsage: true);
                                _outputPath = outputValue!.Trim('\"');
                                break;

                            case "-s":
                            case "--stream":
                                _streamingPlayback = true;
                                break;

                            case "--stream-file":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var streamFileValue, out var streamFileError))
                                    return Fail(streamFileError!, showUsage: true);
                                _streamFilePath = streamFileValue!.Trim('\"');
                                break;

                            case "-p":
                            case "--priority":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var priorityValue, out var priorityError))
                                    return Fail(priorityError!, showUsage: true);
                                if (!TryParseIntRange(flag, priorityValue!, 0, 2, out int p, out var priorityRangeError))
                                    return Fail(priorityRangeError!, showUsage: true);
                                _priorityMode = p;
                                break;

                            case "-h":
                            case "--help":
                            case "/?":
                                helpRequested = true;
                                break;

                            case "-l":
                            case "-L":
                            case "--langs":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var langsValue, out var langsError))
                                    return Fail(langsError!, showUsage: true);
                                var langs = langsValue!.Split(',').Select(s => s.Trim()).Where(s => s.Length > 0).ToList();
                                if (langs.Count == 0)
                                    return Fail($"Invalid value for {flag}: expected comma separated languages (e.g. zh,en).", showUsage: true);
                                langsOverride = langs;
                                break;

                            case "--debug":
                                forceDebug = true;
                                break;

                            case "--bench":
                                _bench = true;
                                if (value != null)
                                {
                                    if (!TryParseIntRange(flag, value, 1, int.MaxValue, out int bv, out var benchError))
                                        return Fail(benchError!, showUsage: true);
                                    _benchRuns = bv;
                                }
                                else if (i + 1 < args.Length &&
                                         int.TryParse(args[i + 1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int bn))
                                {
                                    if (bn < 1)
                                        return Fail($"Value for --bench out of range: {args[i + 1]} (expected >= 1).", showUsage: true);
                                    _benchRuns = bn;
                                    i++;
                                }
                                break;

                            case "--json":
                                _jsonOutput = true;
                                break;

                            case "--bench-json":
                                _jsonOutput = true;
                                if (value != null)
                                {
                                    if (string.IsNullOrWhiteSpace(value))
                                        return Fail("Missing value for --bench-json.", showUsage: true);
                                    _benchJsonPath = value.Trim('\"');
                                }
                                else if (i + 1 < args.Length && IsLikelyJsonPath(args[i + 1]))
                                {
                                    _benchJsonPath = args[++i].Trim('\"');
                                }
                                break;

                            case "--avatar":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var avatarValue, out var avatarError))
                                    return Fail(avatarError!, showUsage: true);
                                if (string.IsNullOrWhiteSpace(avatarValue))
                                    return Fail("Missing value for --avatar.", showUsage: true);
                                _avatarOverride = avatarValue!.Trim('\"');
                                break;

                            case "--ref":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var refValue, out var refError))
                                    return Fail(refError!, showUsage: true);
                                if (string.IsNullOrWhiteSpace(refValue))
                                    return Fail("Missing value for --ref.", showUsage: true);
                                _refOverride = refValue!.Trim('\"');
                                break;

                            case "--speed":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var speedValue, out var speedError))
                                    return Fail(speedError!, showUsage: true);
                                if (!TryParseFloatRange(flag, speedValue!, 0.5f, 2.0f, false, out float speed, out var speedRangeError))
                                    return Fail(speedRangeError!, showUsage: true);
                                _speedOverride = speed;
                                break;

                            case "--noise":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var noiseValue, out var noiseError))
                                    return Fail(noiseError!, showUsage: true);
                                if (!TryParseFloatRange(flag, noiseValue!, 0.0f, 2.0f, false, out float noise, out var noiseRangeError))
                                    return Fail(noiseRangeError!, showUsage: true);
                                _noiseOverride = noise;
                                break;

                            case "--temperature":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var tempValue, out var tempError))
                                    return Fail(tempError!, showUsage: true);
                                if (!TryParseFloatRange(flag, tempValue!, 0.0f, 2.0f, true, out float temperature, out var tempRangeError))
                                    return Fail(tempRangeError!, showUsage: true);
                                _temperatureOverride = temperature;
                                break;

                            case "--top-k":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var topKValue, out var topKError))
                                    return Fail(topKError!, showUsage: true);
                                if (!TryParseIntRange(flag, topKValue!, 1, 50, out int topK, out var topKRangeError))
                                    return Fail(topKRangeError!, showUsage: true);
                                _topKOverride = topK;
                                break;

                            case "--chunk-size":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var chunkValue, out var chunkError))
                                    return Fail(chunkError!, showUsage: true);
                                if (!TryParseIntRange(flag, chunkValue!, 1, 256, out int chunkSize, out var chunkRangeError))
                                    return Fail(chunkRangeError!, showUsage: true);
                                _chunkSizeOverride = chunkSize;
                                break;

                            case "--sample-steps":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var stepsValue, out var stepsError))
                                    return Fail(stepsError!, showUsage: true);
                                if (!TryParseIntRange(flag, stepsValue!, 4, 32, out int sampleSteps, out var stepsRangeError))
                                    return Fail(stepsRangeError!, showUsage: true);
                                if (sampleSteps != 4 && sampleSteps != 8 && sampleSteps != 16 && sampleSteps != 32)
                                    return Fail($"Value for {flag} must be one of 4, 8, 16, 32 (got {stepsValue}).", showUsage: true);
                                _sampleStepsOverride = sampleSteps;
                                break;

                            case "--cfg":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var cfgValue, out var cfgError))
                                    return Fail(cfgError!, showUsage: true);
                                if (!TryParseFloatRange(flag, cfgValue!, 0.0f, 2.0f, false, out float cfg, out var cfgRangeError))
                                    return Fail(cfgRangeError!, showUsage: true);
                                _cfgOverride = cfg;
                                break;

                            case "--g2p-dump":
                                _g2pDump = true;
                                break;

                            case "--lang":
                                if (!TryReadOptionValue(flag, value, args, ref i, out var langValue, out var langError))
                                    return Fail(langError!, showUsage: true);
                                if (string.IsNullOrWhiteSpace(langValue))
                                    return Fail("Missing value for --lang.", showUsage: true);
                                _explicitLanguage = langValue.Trim();
                                break;

                            default:
                                return Fail($"Unknown flag '{flag}'.", showUsage: true);
                        }
                    }
                    else
                    {
                        remainingArgs.Add(arg);
                    }
                }

                if (helpRequested)
                {
                    if (!bannerPrinted) PrintBanner();
                    ShowUsage();
                    return ExitSuccess;
                }

                bool quietJson = (_bench || _g2pDump) && _jsonOutput;
                if (quietJson)
                {
                    realOut = Console.Out;
                    Console.SetOut(TextWriter.Null);
                }
                else if (!bannerPrinted)
                {
                    PrintBanner();
                }

                TTSConfig config;
                string configLoadLog;
                var previousOut = Console.Out;
                using (var capture = new StringWriter())
                {
                    Console.SetOut(capture);
                    try
                    {
                        config = configPath != null ? TTSConfig.LoadOrCreate(configPath) : TTSConfig.Load();
                    }
                    catch (Exception ex)
                    {
                        return Fail($"Failed to load config: {ex.Message}");
                    }
                    finally
                    {
                        Console.SetOut(previousOut);
                    }
                    configLoadLog = capture.ToString();
                }

                // TTSConfig.Load 内部会吞掉解析异常并回退默认配置，这里通过其输出识别加载失败。
                if (configLoadLog.Contains("Error loading config from", StringComparison.Ordinal))
                    return Fail(configLoadLog.Trim());
                if (configLoadLog.Length > 0 && !_g2pDump)
                    Console.Write(configLoadLog);

                if (forceDebug.HasValue) config.DebugMode = forceDebug.Value;
                if (langsOverride != null) config.G2P.Languages = langsOverride;

                if (_g2pDump)
                {
                    string dumpText = remainingArgs.Count > 0
                        ? string.Join(" ", remainingArgs)
                        : (Console.IsInputRedirected ? Console.In.ReadToEnd().Trim() : "");
                    if (string.IsNullOrWhiteSpace(dumpText))
                        return Fail("No input text provided for --g2p-dump.", showUsage: true);

                    return RunG2PDump(config, dumpText, _explicitLanguage, langsOverride != null, _jsonOutput, realOut ?? Console.Out);
                }

                Console.WriteLine($"Loading config from: {TTSConfig.LoadedPath}");

                // 如果命令行未强制开启 (-s)，则遵循配置文件
                if (!_streamingPlayback)
                    _streamingPlayback = config.StreamingMode;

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
                    return Fail($"SDK initialization failed: {ex.Message}");
                }
                sw.Stop();
                Console.WriteLine($"SDK Initialized in {sw.ElapsedMilliseconds}ms.");
                Console.WriteLine($"Sampling Rate: {sdk.SamplingRate}Hz");
                Console.WriteLine($"Available Avatars: {sdk.Avatars.Count}");

                // Resolve avatar / reference (CLI overrides, else config defaults)
                _currentAvatarId = string.IsNullOrWhiteSpace(_avatarOverride) ? config.DefaultAvatarId : _avatarOverride;
                if (!string.IsNullOrWhiteSpace(_avatarOverride) && sdk.GetAvatar(_currentAvatarId) == null)
                {
                    var available = sdk.Avatars.Count > 0
                        ? string.Join(", ", sdk.Avatars.Select(a => a.Id))
                        : "(none)";
                    return Fail($"Unknown avatar '{_avatarOverride}'. Available avatars: {available}");
                }

                var resolvedAvatar = sdk.GetAvatar(_currentAvatarId) ?? config.GetDefaultAvatar();
                if (!string.IsNullOrWhiteSpace(_refOverride))
                {
                    if (resolvedAvatar == null)
                        return Fail($"Unknown reference '{_refOverride}': no avatar configured.");
                    if (resolvedAvatar.References.All(r => r.Id != _refOverride))
                    {
                        var available = resolvedAvatar.References.Count > 0
                            ? string.Join(", ", resolvedAvatar.References.Select(r => r.Id))
                            : "(none)";
                        return Fail($"Unknown reference '{_refOverride}' for avatar '{resolvedAvatar.Id}'. Available references: {available}");
                    }
                    _currentReferenceId = _refOverride;
                }
                else
                {
                    _currentReferenceId = resolvedAvatar?.GetDefaultReference()?.Id;
                }

                if (_bench)
                {
                    var benchText = remainingArgs.Count > 0
                        ? string.Join(" ", remainingArgs)
                        : "今天天气很不错，我们一起去公园散步吧。";
                    try
                    {
                        var json = await RunBenchmark(sdk, benchText, _benchRuns);
                        if (json != null)
                        {
                            var outWriter = realOut ?? Console.Out;
                            outWriter.WriteLine(json);
                            if (!string.IsNullOrWhiteSpace(_benchJsonPath))
                            {
                                EnsureDirectoryExists(_benchJsonPath);
                                File.WriteAllText(_benchJsonPath, json);
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        return Fail($"Benchmark failed: {ex.Message}");
                    }
                    return ExitSuccess;
                }
                else if (remainingArgs.Count > 0)
                {
                    // Simple one-shot mode
                    string text = string.Join(" ", remainingArgs);
                    try
                    {
                        await RunOneShot(sdk, text);
                    }
                    catch (Exception ex)
                    {
                        return Fail($"Synthesis failed: {ex.Message}");
                    }
                    return ExitSuccess;
                }
                else
                {
                    ShowUsage();
                    Console.WriteLine("\nEntering interactive mode...\n");
                    await RunInteractive(sdk);
                    return ExitSuccess;
                }
            }
            catch (Exception ex)
            {
                return Fail(ex is TtsValidationException
                    ? $"Validation error: {ex.Message}"
                    : $"Unexpected error: {ex.Message}");
            }
            finally
            {
                if (realOut != null)
                    Console.SetOut(realOut);
            }
        }

        static bool TryReadOptionValue(string flag, string? inlineValue, string[] args, ref int i,
            out string? value, out string? error)
        {
            if (inlineValue != null)
            {
                value = inlineValue;
                error = null;
                return true;
            }
            if (i + 1 < args.Length && !args[i + 1].StartsWith("-"))
            {
                value = args[++i];
                error = null;
                return true;
            }
            value = null;
            error = $"Missing value for {flag}.";
            return false;
        }

        static bool TryParseFloatRange(string flag, string raw, float min, float max, bool minExclusive,
            out float value, out string? error)
        {
            if (!float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out value) ||
                float.IsNaN(value) || float.IsInfinity(value))
            {
                error = $"Invalid value for {flag}: '{raw}' (expected a number).";
                return false;
            }
            bool belowMin = minExclusive ? value <= min : value < min;
            if (belowMin || value > max)
            {
                error = $"Value for {flag} out of range: {raw} (expected {(minExclusive ? "(" : "[")}{min}, {max}]).";
                return false;
            }
            error = null;
            return true;
        }

        static bool TryParseIntRange(string flag, string raw, int min, int max, out int value, out string? error)
        {
            if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out value))
            {
                error = $"Invalid value for {flag}: '{raw}' (expected an integer).";
                return false;
            }
            if (value < min || value > max)
            {
                error = $"Value for {flag} out of range: {raw} (expected {min}-{max}).";
                return false;
            }
            error = null;
            return true;
        }

        static bool IsLikelyJsonPath(string arg)
        {
            if (string.IsNullOrWhiteSpace(arg) || arg.StartsWith("-")) return false;
            if (arg.EndsWith(".json", StringComparison.OrdinalIgnoreCase)) return true;
            if (arg.Any(char.IsWhiteSpace)) return false;
            return arg.Contains('/') || arg.Contains('\\');
        }

        static int Fail(string message, bool showUsage = false)
        {
            Console.Error.WriteLine($"Error: {message}");
            if (showUsage)
                ShowUsage(Console.Error);
            return ExitError;
        }

        static void PrintError(string message)
        {
            Console.Error.WriteLine($"[Error] {message}");
        }

        static TtsOptions BuildOptions()
        {
            var options = new TtsOptions { G2PPriorityMode = _priorityMode };
            if (_speedOverride.HasValue) options.Speed = _speedOverride.Value;
            if (_noiseOverride.HasValue) options.NoiseScale = _noiseOverride.Value;
            if (_temperatureOverride.HasValue) options.Temperature = _temperatureOverride.Value;
            if (_topKOverride.HasValue) options.TopK = _topKOverride.Value;
            if (_chunkSizeOverride.HasValue) options.StreamingChunkSize = _chunkSizeOverride.Value;
            if (_sampleStepsOverride.HasValue) options.SampleSteps = _sampleStepsOverride.Value;
            if (_cfgOverride.HasValue) options.CfgRate = _cfgOverride.Value;
            return options;
        }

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
            bool json = _jsonOutput;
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
            if (_streamFilePath != null)
            {
                await RunStreamingToFile(sdk, text, _streamFilePath);
            }
            else if (_streamingPlayback)
            {
                await RunStreamingPlayback(sdk, text);
            }
            else
            {
                var sw = Stopwatch.StartNew();
                var options = BuildOptions();
                var result = await sdk.PredictAsync(text, options, _currentAvatarId, _currentReferenceId);
                sw.Stop();

                string fileName = GetEffectiveOutputPath(_outputPath, _currentAvatarId ?? "default");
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

            string savePath = GetEffectiveOutputPath(_outputPath, _currentAvatarId ?? "default");
            EnsureDirectoryExists(savePath);
            AudioHelper.SaveWav(savePath, allAudio.ToArray(), outputRate);
            Console.WriteLine($"Saved to {savePath}");
        }

        /// <summary>
        /// Unix (Linux/macOS) 环境下的音频播放器，通过管道 (Pipe) 调用系统播放器
        /// macOS 下若未安装 ffplay/sox，则降级使用 afplay 缓存写文件方案
        /// </summary>
        class UnixAudioPlayer : IDisposable
        {
            private Process? _process;
            private Stream? _stdin;
            private string _command = "aplay";
            private string _commandName = "aplay";
            private bool _isStarted = false;
            private bool _isMac = false;

            // afplay 降级模式：将 PCM 累积写入临时 WAV，每隔一段时间播放一次
            private MemoryStream? _pcmBuffer;
            private int _sampleRate;
            private readonly object _bufLock = new();
            private string? _tempWavPath;

            public void Init(int sampleRate)
            {
                _sampleRate = sampleRate;
                _isMac = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX);

                // 探测播放器（优先选择支持 stdin 的）。macOS .app 从 Finder 启动时 PATH 很精简，
                // 因此额外检查 Homebrew / 系统目录。
                var candidates = new List<(string Name, string? Path)>
                {
                    ("ffplay", FindExecutable("ffplay")),
                    ("play", FindExecutable("play")),
                };
                if (!_isMac)
                {
                    candidates.Add(("pw-play", FindExecutable("pw-play")));
                    candidates.Add(("paplay", FindExecutable("paplay")));
                    candidates.Add(("aplay", FindExecutable("aplay")));
                }
                else
                {
                    candidates.Add(("afplay", FindExecutable("afplay")));
                }
                var chosen = candidates.FirstOrDefault(c => c.Path != null);
                if (chosen.Path == null)
                {
                    _commandName = _isMac ? "afplay" : "aplay";
                    _command = _commandName;
                }
                else
                {
                    _commandName = chosen.Name;
                    _command = chosen.Path!;
                }

                // afplay 不支持 stdin，使用文件回退模式
                if (_commandName == "afplay")
                {
                    _pcmBuffer = new MemoryStream();
                    _tempWavPath = Path.Combine(Path.GetTempPath(), $"astratts_stream_{Guid.NewGuid():N}.wav");
                    return;
                }

                var args = _commandName switch
                {
                    "ffplay" => $"-f s16le -ar {sampleRate} -ac 1 -nodisp -autoexit -loglevel quiet -i pipe:0",
                    "play" => $"-q -t raw -r {sampleRate} -e signed -b 16 -c 1 -",
                    "pw-play" => $"--format=s16 --rate={sampleRate} --channels=1 -",
                    "paplay" => $"--format=s16le --rate={sampleRate} --channels=1 --raw",
                    "aplay" => $"-q -f S16_LE -r {sampleRate} -c 1",
                    _ => ""
                };

                try
                {
                    _process = new Process
                    {
                        StartInfo = new ProcessStartInfo
                        {
                            FileName = _command,
                            Arguments = args,
                            RedirectStandardInput = true,
                            UseShellExecute = false,
                            CreateNoWindow = true
                        }
                    };
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[UnixAudio] 无法初始化播放进程 ({_command}): {ex.Message}");
                }
            }

            private static string? FindExecutable(string cmd)
            {
                var dirs = new List<string>();
                string? pathEnv = Environment.GetEnvironmentVariable("PATH");
                if (!string.IsNullOrEmpty(pathEnv))
                    dirs.AddRange(pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries));
                if (OperatingSystem.IsMacOS())
                {
                    dirs.Add("/opt/homebrew/bin");
                    dirs.Add("/usr/local/bin");
                }
                dirs.Add("/usr/bin");
                dirs.Add("/bin");
                foreach (var dir in dirs)
                {
                    try
                    {
                        string candidate = Path.Combine(dir.Trim(), cmd);
                        if (File.Exists(candidate)) return candidate;
                    }
                    catch { /* ignore malformed PATH entries */ }
                }
                return null;
            }

            public void Play()
            {
                if (_isStarted) return;
                if (_commandName == "afplay")
                {
                    // 文件回退模式：在 WaitForFinish 时统一播放
                    _isStarted = true;
                    return;
                }
                try
                {
                    _process?.Start();
                    _stdin = _process?.StandardInput.BaseStream;
                    _isStarted = true;
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[UnixAudio] 启动播放失败: {ex.Message}");
                }
            }

            public void AddSamples(byte[] buffer, int offset, int count)
            {
                if (_commandName == "afplay")
                {
                    lock (_bufLock) { _pcmBuffer?.Write(buffer, offset, count); }
                    return;
                }
                try
                {
                    _stdin?.Write(buffer, offset, count);
                    _stdin?.Flush();
                }
                catch { /* 进程可能已退出 */ }
            }

            public void WaitForFinish()
            {
                if (_commandName == "afplay")
                {
                    // 写入完整 WAV 文件后用 afplay 阻塞播放
                    try
                    {
                        if (_pcmBuffer == null || _tempWavPath == null) return;
                        byte[] pcm;
                        lock (_bufLock) { pcm = _pcmBuffer.ToArray(); }
                        WriteWavFile(_tempWavPath, pcm, _sampleRate);
                        var p = Process.Start(new ProcessStartInfo
                        {
                            FileName = _command,
                            Arguments = $"\"{_tempWavPath}\"",
                            UseShellExecute = false,
                            CreateNoWindow = true
                        });
                        p?.WaitForExit();
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"[UnixAudio] afplay 播放失败: {ex.Message}");
                    }
                    return;
                }
                _stdin?.Close();
                _process?.WaitForExit(5000);
            }

            private static void WriteWavFile(string path, byte[] pcm, int sampleRate)
            {
                using var fs = File.Create(path);
                using var bw = new BinaryWriter(fs);
                int byteRate = sampleRate * 2; // 16-bit mono
                bw.Write(System.Text.Encoding.ASCII.GetBytes("RIFF"));
                bw.Write(36 + pcm.Length);
                bw.Write(System.Text.Encoding.ASCII.GetBytes("WAVE"));
                bw.Write(System.Text.Encoding.ASCII.GetBytes("fmt "));
                bw.Write(16);
                bw.Write((short)1);
                bw.Write((short)1);
                bw.Write(sampleRate);
                bw.Write(byteRate);
                bw.Write((short)2);
                bw.Write((short)16);
                bw.Write(System.Text.Encoding.ASCII.GetBytes("data"));
                bw.Write(pcm.Length);
                bw.Write(pcm);
            }

            public void Stop()
            {
                try
                {
                    if (_process != null && !_process.HasExited) _process.Kill();
                }
                catch { }
            }

            public void Dispose()
            {
                Stop();
                _process?.Dispose();
                if (_tempWavPath != null && File.Exists(_tempWavPath))
                {
                    try { File.Delete(_tempWavPath); } catch { }
                }
            }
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
                    _currentAvatarId = string.IsNullOrWhiteSpace(_avatarOverride) ? sdk.Config.DefaultAvatarId : _avatarOverride;
                    var avatar = sdk.GetAvatar(_currentAvatarId);
                    if (avatar == null && string.IsNullOrWhiteSpace(_avatarOverride))
                        avatar = sdk.Config.GetDefaultAvatar();
                    _currentReferenceId = !string.IsNullOrWhiteSpace(_refOverride)
                        ? _refOverride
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
                    _streamingPlayback = !_streamingPlayback;
                    Console.WriteLine($"Streaming playback: {(_streamingPlayback ? "ON" : "OFF")}");
                    await Task.CompletedTask;
                }),
                ("/output", "<path> - Set output file path", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current output path: {(_outputPath ?? "(Default/Not Set)")}");
                        Console.WriteLine("Usage: /output <path> | off | clear");
                    } else if (arg.ToLower() is "off" or "clear" or "none" or "-") {
                        _outputPath = null;
                        Console.WriteLine("Output path cleared. Will use default filename in current directory.");
                    } else {
                        _outputPath = arg.Trim('\"');
                        string effective = GetEffectiveOutputPath(_outputPath, _currentAvatarId ?? "default");
                        Console.WriteLine($"Output path base set to: {_outputPath}");
                        Console.WriteLine($"Example full path: {effective}");
                    }
                    await Task.CompletedTask;
                }),

                ("/priority", "<mode> - Set G2P priority (0=DictFirst, 1=DictOnly, 2=ModelFirst)", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current G2P Priority: {(_priorityMode?.ToString() ?? "Default (0)")}");
                        Console.WriteLine("Usage: /priority <0|1|2|default>");
                    } else if (arg.ToLower() == "default" || arg == "-1") {
                        _priorityMode = null;
                        Console.WriteLine("G2P Priority set to: Default (from config)");
                    } else if (int.TryParse(arg, out int p)) {
                        _priorityMode = p;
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
            TextWriter outWriter)
        {
            string? sharedDir = ResolveG2PSharedDir(config);
            if (sharedDir == null)
            {
                return Fail(
                    "G2P resources not found. Expected 'resources/shared/g2p' in config ResourcesDir, " +
                    "ASTRATTS_SHARED_DIR, or current repository directory.");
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
                return Fail($"Incomplete G2P resources under '{sharedDir}'. Expected Chinese/English dictionaries and taggers.");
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
                    posDir, segDir, enSpecial, _priorityMode ?? config.G2P.PriorityMode);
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
                var res = mixed.Process(preprocessed, explicitLanguage, _priorityMode ?? config.G2P.PriorityMode);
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
                return Fail($"G2P dump failed: {ex.Message}");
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

        static void PrintBanner()
        {
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("========================================");
            Console.WriteLine($"       AstraTTS CLI Tool v{GetVersion()}");
            Console.WriteLine("========================================");
            Console.ResetColor();
        }

        static void ShowUsage(TextWriter? writer = null)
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
            writer.WriteLine("  --chunk-size <int>   Streaming chunk size (1-256)");
            writer.WriteLine("  --sample-steps <int> CFM ODE steps (4|8|16|32)");
            writer.WriteLine("  --cfg <float>        CFM CFG rate (0-2.0)");
            writer.WriteLine("  --debug              Enable detailed debug logging");
            writer.WriteLine("  --g2p-dump           Inference-free G2P diagnostic dump (normalized text, segments, phones, IDs, Word2Ph)");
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

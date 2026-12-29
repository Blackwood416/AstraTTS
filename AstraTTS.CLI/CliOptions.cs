using System.Globalization;
using AstraTTS.Core.Core;

namespace AstraTTS.CLI
{
    internal sealed class CliOptions
    {
        public string? ConfigPath { get; set; }
        public string? OutputPath { get; set; }
        public bool StreamingPlayback { get; set; }
        public string? StreamFilePath { get; set; }
        public int? PriorityMode { get; set; }
        public bool? ForceDebug { get; set; }
        public bool HelpRequested { get; set; }
        public List<string>? LangsOverride { get; set; }
        public bool Bench { get; set; }
        public int BenchRuns { get; set; } = 3;
        public bool JsonOutput { get; set; }
        public string? BenchJsonPath { get; set; }
        public bool G2pDump { get; set; }
        public string? ExplicitLanguage { get; set; }

        // CLI 合成参数覆盖值（未指定时沿用 TtsOptions 默认值）
        public string? AvatarOverride { get; set; }
        public string? RefOverride { get; set; }
        public float? SpeedOverride { get; set; }
        public float? NoiseOverride { get; set; }
        public float? TemperatureOverride { get; set; }
        public int? TopKOverride { get; set; }
        public float? RepetitionPenaltyOverride { get; set; }
        public float? TopPOverride { get; set; }
        public int? ChunkSizeOverride { get; set; }
        public int? SampleStepsOverride { get; set; }
        public float? CfgOverride { get; set; }

        public List<string> RemainingArgs { get; } = new();

        public TtsOptions ToTtsOptions()
        {
            var options = new TtsOptions { G2PPriorityMode = PriorityMode };
            if (SpeedOverride.HasValue) options.Speed = SpeedOverride.Value;
            if (NoiseOverride.HasValue) options.NoiseScale = NoiseOverride.Value;
            if (TemperatureOverride.HasValue) options.Temperature = TemperatureOverride.Value;
            if (TopKOverride.HasValue) options.TopK = TopKOverride.Value;
            if (RepetitionPenaltyOverride.HasValue) options.RepetitionPenalty = RepetitionPenaltyOverride.Value;
            if (TopPOverride.HasValue) options.TopP = TopPOverride.Value;
            if (ChunkSizeOverride.HasValue) options.StreamingChunkSize = ChunkSizeOverride.Value;
            if (SampleStepsOverride.HasValue) options.SampleSteps = SampleStepsOverride.Value;
            if (CfgOverride.HasValue) options.CfgRate = CfgOverride.Value;
            return options;
        }
    }

    internal sealed class CliParseResult
    {
        public bool Success { get; }
        public CliOptions Options { get; }
        public string? ErrorMessage { get; }
        public bool ShowUsage { get; }

        private CliParseResult(bool success, CliOptions options, string? errorMessage, bool showUsage)
        {
            Success = success;
            Options = options;
            ErrorMessage = errorMessage;
            ShowUsage = showUsage;
        }

        public static CliParseResult Ok(CliOptions options) => new(true, options, null, false);

        public static CliParseResult Fail(string errorMessage, bool showUsage = true) =>
            new(false, new CliOptions(), errorMessage, showUsage);
    }

    internal static class CliArgumentParser
    {
        public static bool IsJsonCandidate(string[] args)
        {
            return args.Any(a =>
                a.Equals("--json", StringComparison.OrdinalIgnoreCase) ||
                a.Equals("--bench-json", StringComparison.OrdinalIgnoreCase) ||
                a.StartsWith("--bench-json=", StringComparison.OrdinalIgnoreCase));
        }

        public static CliParseResult Parse(string[] args)
        {
            var options = new CliOptions();
            bool stopParsingFlags = false;

            for (int i = 0; i < args.Length; i++)
            {
                string arg = args[i];

                if (stopParsingFlags)
                {
                    options.RemainingArgs.Add(arg);
                    continue;
                }

                if (arg == "--")
                {
                    stopParsingFlags = true;
                    continue;
                }

                if (arg.StartsWith("-") || arg == "/?")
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
                                return CliParseResult.Fail(configError!, showUsage: true);
                            options.ConfigPath = configValue;
                            break;

                        case "-o":
                        case "--output":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var outputValue, out var outputError))
                                return CliParseResult.Fail(outputError!, showUsage: true);
                            options.OutputPath = outputValue!.Trim('\"');
                            break;

                        case "-s":
                        case "--stream":
                            options.StreamingPlayback = true;
                            break;

                        case "--stream-file":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var streamFileValue, out var streamFileError))
                                return CliParseResult.Fail(streamFileError!, showUsage: true);
                            options.StreamFilePath = streamFileValue!.Trim('\"');
                            break;

                        case "-p":
                        case "--priority":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var priorityValue, out var priorityError))
                                return CliParseResult.Fail(priorityError!, showUsage: true);
                            if (!TryParseIntRange(flag, priorityValue!, 0, 2, out int p, out var priorityRangeError))
                                return CliParseResult.Fail(priorityRangeError!, showUsage: true);
                            options.PriorityMode = p;
                            break;

                        case "-h":
                        case "--help":
                        case "/?":
                            options.HelpRequested = true;
                            break;

                        case "-l":
                        case "--langs":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var langsValue, out var langsError))
                                return CliParseResult.Fail(langsError!, showUsage: true);
                            var langs = langsValue!.Split(',').Select(s => s.Trim()).Where(s => s.Length > 0).ToList();
                            if (langs.Count == 0)
                                return CliParseResult.Fail($"Invalid value for {flag}: expected comma separated languages (e.g. zh,en).", showUsage: true);
                            options.LangsOverride = langs;
                            break;

                        case "--debug":
                            options.ForceDebug = true;
                            break;

                        case "--bench":
                            options.Bench = true;
                            if (value != null)
                            {
                                if (!TryParseIntRange(flag, value, 1, int.MaxValue, out int bv, out var benchError))
                                    return CliParseResult.Fail(benchError!, showUsage: true);
                                options.BenchRuns = bv;
                            }
                            else if (i + 1 < args.Length &&
                                     int.TryParse(args[i + 1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int bn))
                            {
                                if (bn < 1)
                                    return CliParseResult.Fail($"Value for --bench out of range: {args[i + 1]} (expected >= 1).", showUsage: true);
                                options.BenchRuns = bn;
                                i++;
                            }
                            break;

                        case "--json":
                            options.JsonOutput = true;
                            break;

                        case "--g2p-dump":
                            options.G2pDump = true;
                            break;

                        case "--lang":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var langValue, out var langError))
                                return CliParseResult.Fail(langError!, showUsage: true);
                            if (string.IsNullOrWhiteSpace(langValue))
                                return CliParseResult.Fail("Missing value for --lang.", showUsage: true);
                            options.ExplicitLanguage = langValue!.Trim();
                            break;

                        case "--bench-json":
                            options.JsonOutput = true;
                            if (value != null)
                            {
                                if (string.IsNullOrWhiteSpace(value))
                                    return CliParseResult.Fail("Missing value for --bench-json.", showUsage: true);
                                options.BenchJsonPath = value.Trim('\"');
                            }
                            else if (i + 1 < args.Length && IsLikelyJsonPath(args[i + 1]))
                            {
                                options.BenchJsonPath = args[++i].Trim('\"');
                            }
                            break;

                        case "--avatar":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var avatarValue, out var avatarError))
                                return CliParseResult.Fail(avatarError!, showUsage: true);
                            if (string.IsNullOrWhiteSpace(avatarValue))
                                return CliParseResult.Fail("Missing value for --avatar.", showUsage: true);
                            options.AvatarOverride = avatarValue!.Trim('\"');
                            break;

                        case "--ref":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var refValue, out var refError))
                                return CliParseResult.Fail(refError!, showUsage: true);
                            if (string.IsNullOrWhiteSpace(refValue))
                                return CliParseResult.Fail("Missing value for --ref.", showUsage: true);
                            options.RefOverride = refValue!.Trim('\"');
                            break;

                        case "--speed":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var speedValue, out var speedError))
                                return CliParseResult.Fail(speedError!, showUsage: true);
                            if (!TryParseFloatRange(flag, speedValue!, 0.5f, 2.0f, false, out float speed, out var speedRangeError))
                                return CliParseResult.Fail(speedRangeError!, showUsage: true);
                            options.SpeedOverride = speed;
                            break;

                        case "--noise":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var noiseValue, out var noiseError))
                                return CliParseResult.Fail(noiseError!, showUsage: true);
                            if (!TryParseFloatRange(flag, noiseValue!, 0.0f, 2.0f, false, out float noise, out var noiseRangeError))
                                return CliParseResult.Fail(noiseRangeError!, showUsage: true);
                            options.NoiseOverride = noise;
                            break;

                        case "--temperature":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var tempValue, out var tempError))
                                return CliParseResult.Fail(tempError!, showUsage: true);
                            if (!TryParseFloatRange(flag, tempValue!, 0.0f, 2.0f, true, out float temperature, out var tempRangeError))
                                return CliParseResult.Fail(tempRangeError!, showUsage: true);
                            options.TemperatureOverride = temperature;
                            break;

                        case "--top-k":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var topKValue, out var topKError))
                                return CliParseResult.Fail(topKError!, showUsage: true);
                            if (!TryParseIntRange(flag, topKValue!, 1, 50, out int topK, out var topKRangeError))
                                return CliParseResult.Fail(topKRangeError!, showUsage: true);
                            options.TopKOverride = topK;
                            break;

                        case "--repetition-penalty":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var repValue, out var repError))
                                return CliParseResult.Fail(repError!, showUsage: true);
                            if (!TryParseFloatRange(flag, repValue!, 1.0f, 3.0f, false, out float repPenalty, out var repRangeError))
                                return CliParseResult.Fail(repRangeError!, showUsage: true);
                            options.RepetitionPenaltyOverride = repPenalty;
                            break;

                        case "--top-p":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var topPValue, out var topPError))
                                return CliParseResult.Fail(topPError!, showUsage: true);
                            if (!TryParseFloatRange(flag, topPValue!, 0.0f, 1.0f, true, out float topP, out var topPRangeError))
                                return CliParseResult.Fail(topPRangeError!, showUsage: true);
                            options.TopPOverride = topP;
                            break;

                        case "--chunk-size":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var chunkValue, out var chunkError))
                                return CliParseResult.Fail(chunkError!, showUsage: true);
                            if (!TryParseIntRange(flag, chunkValue!, 1, 256, out int chunkSize, out var chunkRangeError))
                                return CliParseResult.Fail(chunkRangeError!, showUsage: true);
                            options.ChunkSizeOverride = chunkSize;
                            break;

                        case "--sample-steps":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var stepsValue, out var stepsError))
                                return CliParseResult.Fail(stepsError!, showUsage: true);
                            if (!TryParseIntRange(flag, stepsValue!, 4, 32, out int sampleSteps, out var stepsRangeError))
                                return CliParseResult.Fail(stepsRangeError!, showUsage: true);
                            if (sampleSteps != 4 && sampleSteps != 8 && sampleSteps != 16 && sampleSteps != 32)
                                return CliParseResult.Fail($"Value for {flag} must be one of 4, 8, 16, 32 (got {stepsValue}).", showUsage: true);
                            options.SampleStepsOverride = sampleSteps;
                            break;

                        case "--cfg":
                            if (!TryReadOptionValue(flag, value, args, ref i, out var cfgValue, out var cfgError))
                                return CliParseResult.Fail(cfgError!, showUsage: true);
                            if (!TryParseFloatRange(flag, cfgValue!, 0.0f, 2.0f, false, out float cfg, out var cfgRangeError))
                                return CliParseResult.Fail(cfgRangeError!, showUsage: true);
                            options.CfgOverride = cfg;
                            break;

                        default:
                            return CliParseResult.Fail($"Unknown flag '{flag}'.", showUsage: true);
                    }
                }
                else
                {
                    options.RemainingArgs.Add(arg);
                }
            }

            return CliParseResult.Ok(options);
        }

        internal static bool TryReadOptionValue(string flag, string? inlineValue, string[] args, ref int i,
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

        internal static bool TryParseFloatRange(string flag, string raw, float min, float max, bool minExclusive,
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

        internal static bool TryParseIntRange(string flag, string raw, int min, int max, out int value, out string? error)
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

        internal static bool IsLikelyJsonPath(string arg)
        {
            if (string.IsNullOrWhiteSpace(arg) || arg.StartsWith("-")) return false;
            if (arg.EndsWith(".json", StringComparison.OrdinalIgnoreCase)) return true;
            if (arg.Any(char.IsWhiteSpace)) return false;
            return arg.Contains('/') || arg.Contains('\\');
        }
    }
}

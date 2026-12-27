using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Utils;

namespace SeedEval
{
    internal sealed record EvalEntry(string Id, string Text);

    internal static class Program
    {
        private static readonly JsonSerializerOptions JsonOptions = new()
        {
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        };

        public static async Task<int> Main(string[] args)
        {
            if (args.Length == 0 || args.Any(a => a is "-h" or "--help"))
            {
                PrintUsage();
                return 0;
            }

            var positional = new List<string>();
            int sampleCount = 0;
            int seed = 42;
            string? avatarId = null;
            string? referenceId = null;
            List<string>? languages = null;
            int concurrency = 0;

            for (int i = 0; i < args.Length; i++)
            {
                string arg = args[i];
                switch (arg)
                {
                    case "--sample":
                        if (i + 1 >= args.Length || !int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out sampleCount) || sampleCount < 0)
                            return Fail("Invalid value for --sample (expected non-negative integer).");
                        break;
                    case "--seed":
                        if (i + 1 >= args.Length || !int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out seed))
                            return Fail("Invalid value for --seed (expected integer).");
                        break;
                    case "--avatar":
                        if (i + 1 >= args.Length)
                            return Fail("Missing value for --avatar.");
                        avatarId = args[++i];
                        break;
                    case "--ref":
                        if (i + 1 >= args.Length)
                            return Fail("Missing value for --ref.");
                        referenceId = args[++i];
                        break;
                    case "--langs":
                        if (i + 1 >= args.Length)
                            return Fail("Missing value for --langs.");
                        languages = args[++i].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
                        break;
                    case "--concurrency":
                        if (i + 1 >= args.Length || !int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out concurrency) || concurrency < 1)
                            return Fail("Invalid value for --concurrency (expected >= 1).");
                        break;
                    default:
                        if (arg.StartsWith("-"))
                            return Fail($"Unknown option: {arg}");
                        positional.Add(arg);
                        break;
                }
            }

            if (positional.Count < 3)
                return Fail("Expected 3 positional arguments: <config.yaml> <meta.lst> <output_dir>");

            string configPath = positional[0];
            string metaPath = positional[1];
            string outputDir = positional[2];

            if (!File.Exists(configPath))
                return Fail($"Config file not found: {configPath}");
            if (!File.Exists(metaPath))
                return Fail($"Meta file not found: {metaPath}");

            var entries = LoadMetaEntries(metaPath);
            if (entries.Count == 0)
                return Fail($"No valid entries found in meta file: {metaPath}");

            if (sampleCount > 0 && sampleCount < entries.Count)
            {
                var rng = new Random(seed);
                entries = entries.OrderBy(_ => rng.Next()).Take(sampleCount).ToList();
            }

            Directory.CreateDirectory(outputDir);
            string wavDir = Path.Combine(outputDir, "wavs");
            Directory.CreateDirectory(wavDir);

            Console.WriteLine($"[seed_eval] Loaded {entries.Count} entries from {metaPath} (seed={seed}, sample={sampleCount}).");

            var config = TTSConfig.LoadOrCreate(configPath);
            if (languages is { Count: > 0 })
                config.G2P.Languages = languages;

            using var sdk = new AstraTtsSdk(config);
            await sdk.InitializeAsync();

            int maxParallel = concurrency > 0 ? concurrency : Math.Max(1, sdk.PoolCapacity);
            Console.WriteLine($"[seed_eval] SDK initialized (pool={sdk.PoolCapacity}, concurrency={maxParallel}, sr={sdk.SamplingRate}Hz).");

            var manifestLines = new string?[entries.Count];
            int completed = 0;
            int failed = 0;
            var totalSw = Stopwatch.StartNew();

            using var sem = new SemaphoreSlim(maxParallel, maxParallel);
            var tasks = entries.Select((entry, index) => Task.Run(async () =>
            {
                await sem.WaitAsync();
                try
                {
                    var sw = Stopwatch.StartNew();
                    var options = new TtsOptions
                    {
                        Languages = languages
                    };
                    var result = await sdk.PredictAsync(entry.Text, options, avatarId, referenceId);
                    sw.Stop();

                    int sr = result.SampleRate > 0 ? result.SampleRate : sdk.SamplingRate;
                    string safeId = SanitizeFileName(entry.Id);
                    string wavPath = Path.GetFullPath(Path.Combine(wavDir, $"{index:D4}_{safeId}.wav"));
                    AudioHelper.SaveWav(wavPath, result.Audio, sr);

                    double durationSec = sr > 0 ? result.Audio.Length / (double)sr : 0.0;
                    manifestLines[index] = JsonSerializer.Serialize(new
                    {
                        id = entry.Id,
                        text = entry.Text,
                        wav = wavPath,
                        sample_rate = sr,
                        duration_sec = Math.Round(durationSec, 3),
                        elapsed_ms = sw.ElapsedMilliseconds
                    }, JsonOptions);

                    int done = Interlocked.Increment(ref completed);
                    if (done % 10 == 0 || done == entries.Count)
                        Console.WriteLine($"[seed_eval] Synthesized {done}/{entries.Count} ({totalSw.Elapsed.TotalSeconds:F1}s)");
                }
                catch (Exception ex)
                {
                    Interlocked.Increment(ref failed);
                    Console.Error.WriteLine($"[seed_eval] Failed item {entry.Id}: {ex.Message}");
                }
                finally
                {
                    sem.Release();
                }
            })).ToArray();

            await Task.WhenAll(tasks);
            totalSw.Stop();

            string manifestPath = Path.Combine(outputDir, "manifest.jsonl");
            var validLines = manifestLines.Where(l => l != null).Select(l => l!).ToArray();
            await File.WriteAllLinesAsync(manifestPath, validLines, new UTF8Encoding(false));

            Console.WriteLine($"[seed_eval] Done: {validLines.Length} succeeded, {failed} failed in {totalSw.Elapsed.TotalSeconds:F1}s.");
            Console.WriteLine($"[seed_eval] Manifest written to: {manifestPath}");
            return failed == 0 ? 0 : 1;
        }

        internal static List<EvalEntry> LoadMetaEntries(string metaPath)
        {
            var entries = new List<EvalEntry>();
            int lineNo = 0;
            foreach (string rawLine in File.ReadLines(metaPath, Encoding.UTF8))
            {
                lineNo++;
                string line = rawLine.Trim();
                if (string.IsNullOrEmpty(line) || line.StartsWith('#'))
                    continue;

                if (line.Contains('|'))
                {
                    // Official Seed-TTS-Eval meta.lst format: utt_id|prompt_text|prompt_wav|target_text
                    var parts = line.Split('|');
                    if (parts.Length >= 4)
                    {
                        entries.Add(new EvalEntry(parts[0].Trim(), parts[3].Trim()));
                    }
                    else if (parts.Length >= 2)
                    {
                        entries.Add(new EvalEntry(parts[0].Trim(), parts[^1].Trim()));
                    }
                }
                else if (line.Contains('\t'))
                {
                    var parts = line.Split('\t', 2);
                    entries.Add(new EvalEntry(parts[0].Trim(), parts[1].Trim()));
                }
                else
                {
                    entries.Add(new EvalEntry($"utt_{lineNo:D5}", line));
                }
            }
            return entries;
        }

        private static string SanitizeFileName(string id)
        {
            var invalid = Path.GetInvalidFileNameChars();
            var sb = new StringBuilder(id.Length);
            foreach (char c in id)
            {
                sb.Append(Array.IndexOf(invalid, c) >= 0 || c == '/' || c == '\\' ? '_' : c);
            }
            return sb.Length > 0 ? sb.ToString() : "item";
        }

        private static int Fail(string message)
        {
            Console.Error.WriteLine($"[seed_eval] Error: {message}");
            PrintUsage();
            return 1;
        }

        private static void PrintUsage()
        {
            Console.WriteLine("Usage: seed_eval <config.yaml> <meta.lst> <output_dir> [options]");
            Console.WriteLine();
            Console.WriteLine("Options:");
            Console.WriteLine("  --sample <N>       Randomly sample N items (0 = all, default: 0)");
            Console.WriteLine("  --seed <S>         Random seed for sampling (default: 42)");
            Console.WriteLine("  --avatar <id>      Override avatar ID");
            Console.WriteLine("  --ref <id>         Override reference audio ID");
            Console.WriteLine("  --langs <l1,l2>    Override allowed G2P languages (e.g. zh,en or ja,en)");
            Console.WriteLine("  --concurrency <N>  Max concurrent synthesis requests (default: pool capacity)");
            Console.WriteLine("  -h, --help         Show this help message");
        }
    }
}

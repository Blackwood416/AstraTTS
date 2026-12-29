using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using AstraTTS.Core.Frontend.TextNorm;
using SharpOpenJTalk.Lang;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Core;

namespace AstraTTS.Core.Frontend.G2P.Japanese
{
    /// <summary>
    /// 日语 G2P 处理器，使用 SharpOpenJTalk.Lang 提取音素。
    /// 注意：OpenJTalk 不是线程安全的，所有 API 调用都需要同步。
    /// </summary>
    public class JapaneseG2P : IG2P, IDisposable
    {
        private readonly OpenJTalkAPI? _api;
        private readonly Func<string, IEnumerable<string>?> _labelProvider;
        private readonly string _dictPath;
        private readonly Dictionary<string, string[]> _customDict;
        private string[] _customDictKeys = Array.Empty<string>();
        private bool _initialized;
        private bool _disposed;
        public bool DebugMode { get; set; } = false;

        // OpenJTalk 不是线程安全的，需要使用锁来同步所有 API 调用及生命周期状态
        private static readonly object _lock = new object();

        private static readonly ConcurrentDictionary<string, byte> SkippedCustomDictLogged = new ConcurrentDictionary<string, byte>(StringComparer.Ordinal);

        // 实例级缓存频繁出现的短语或词组，避免跨实例污染并减少重复调用昂贵的 OpenJTalk API
        private readonly Dictionary<string, G2PResult> _cache = new Dictionary<string, G2PResult>(MaxCacheSize);
        private const int MaxCacheSize = 512;

        // 句子标点切分正则 (保留分隔符，后续经 PostReplacePunctuation 映射)
        private static readonly Regex SentencePunctuationSplitRegex = new Regex(@"([。、！？：；，…\n·])", RegexOptions.Compiled);

        // 日语音素到 Symbols 的映射 (ty/fy/vy 展开为有效音素对)
        private static readonly Dictionary<string, string[]> PhonemeMapping = new Dictionary<string, string[]>()
        {
            { "sil", new[] { "SP" } }, { "pau", new[] { "," } }, { "cl", new[] { "cl" } },
            { "a", new[] { "a" } }, { "i", new[] { "i" } }, { "u", new[] { "u" } }, { "e", new[] { "e" } }, { "o", new[] { "o" } },
            { "A", new[] { "a" } }, { "I", new[] { "i" } }, { "U", new[] { "u" } }, { "E", new[] { "e" } }, { "O", new[] { "o" } },
            { "N", new[] { "N" } }, { "n", new[] { "n" } }, { "m", new[] { "m" } }, { "ny", new[] { "ny" } }, { "my", new[] { "my" } },
            { "k", new[] { "k" } }, { "ky", new[] { "ky" } }, { "g", new[] { "g" } }, { "gy", new[] { "gy" } },
            { "s", new[] { "s" } }, { "sh", new[] { "sh" } }, { "z", new[] { "z" } }, { "j", new[] { "j" } },
            { "t", new[] { "t" } }, { "ts", new[] { "ts" } }, { "ch", new[] { "ch" } }, { "ty", new[] { "t", "y" } },
            { "d", new[] { "d" } }, { "dy", new[] { "dy" } },
            { "h", new[] { "h" } }, { "hy", new[] { "hy" } }, { "f", new[] { "f" } }, { "fy", new[] { "f", "y" } },
            { "b", new[] { "b" } }, { "by", new[] { "by" } },
            { "p", new[] { "p" } }, { "py", new[] { "py" } }, { "r", new[] { "r" } }, { "ry", new[] { "ry" } },
            { "w", new[] { "w" } }, { "y", new[] { "y" } }, { "v", new[] { "v" } }, { "vy", new[] { "v", "y" } },
        };

        // 有效日语音素集合（来源于 PhonemeMapping 映射结果及模型标点，并排除 UNK）
        private static readonly HashSet<string> ValidJapanesePhonemes = BuildValidJapanesePhonemes();

        private static HashSet<string> BuildValidJapanesePhonemes()
        {
            int unkId = Symbols.GetId("UNK");
            var set = new HashSet<string>(StringComparer.Ordinal);
            foreach (var mapped in PhonemeMapping.Values)
            {
                foreach (var ph in mapped)
                {
                    if (Symbols.GetId(ph) != unkId)
                    {
                        set.Add(ph);
                    }
                }
            }
            foreach (var punc in new[] { "!", "?", "…", ",", "." })
            {
                if (Symbols.GetId(punc) != unkId)
                {
                    set.Add(punc);
                }
            }
            return set;
        }

        private static bool IsValidJapanesePhonemeSequence(string[] phones)
        {
            if (phones.Length == 0)
                return false;

            int unkId = Symbols.GetId("UNK");
            foreach (var phone in phones)
            {
                if (!ValidJapanesePhonemes.Contains(phone) || Symbols.GetId(phone) == unkId)
                {
                    return false;
                }
            }
            return true;
        }

        public JapaneseG2P(string dictPath, string? customDictPath = null)
            : this(
                dictPath,
                customDictPath,
                openJTalkInitializer: path =>
                {
                    var api = new OpenJTalkAPI();
                    // Note: userDictPath is for OpenJTalk's internal binary user dict, we use our own text-based dict
                    bool initialized = api.Initialize(path, string.Empty);
                    return (api, initialized, segment => api.GetLabels(segment));
                })
        {
        }

        internal JapaneseG2P(
            string dictPath,
            string? customDictPath,
            Func<string, (OpenJTalkAPI? Api, bool Initialized, Func<string, IEnumerable<string>?> LabelProvider)> openJTalkInitializer)
        {
            ArgumentNullException.ThrowIfNull(openJTalkInitializer);

            _api = null;
            _labelProvider = _ => null;
            _dictPath = dictPath;
            _customDict = new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase);

            if (string.IsNullOrWhiteSpace(dictPath) || !Directory.Exists(dictPath))
            {
                Console.WriteLine($"[JapaneseG2P] Warning: Dictionary not found at {dictPath}");
                LoadCustomDictionary(customDictPath);
                return;
            }

            try
            {
                lock (_lock)
                {
                    var (api, initialized, labelProvider) = openJTalkInitializer(dictPath);
                    _api = api;
                    _initialized = initialized;
                    _labelProvider = labelProvider ?? (_ => null);
                }
            }
            catch (Exception ex) when (IsNativeLoadException(ex, out var rootCause))
            {
                Console.WriteLine(
                    $"[JapaneseG2P] Warning: Failed to load OpenJTalk native library ({rootCause.GetType().Name}: {rootCause.Message}). Japanese G2P will be disabled.");
                _api = null;
                _initialized = false;
                _labelProvider = _ => null;
                LoadCustomDictionary(customDictPath);
                return;
            }

            if (_initialized)
            {
                Console.WriteLine($"[JapaneseG2P] Initialized with dictionary: {dictPath}");
            }
            else
            {
                Console.WriteLine($"[JapaneseG2P] Failed to initialize OpenJTalk");
            }

            LoadCustomDictionary(customDictPath);
        }

        private static bool IsNativeLoadException(Exception ex, out Exception rootCause)
        {
            Exception current = ex;
            while (current is TypeInitializationException tie && tie.InnerException != null)
            {
                current = tie.InnerException;
            }

            rootCause = current;
            return ex is TypeInitializationException
                || current is DllNotFoundException
                || current is BadImageFormatException
                || current is EntryPointNotFoundException;
        }

        internal JapaneseG2P(Func<string, IEnumerable<string>?> labelProvider, string? customDictPath = null, bool initialized = true)
        {
            _api = null;
            _labelProvider = labelProvider ?? throw new ArgumentNullException(nameof(labelProvider));
            _dictPath = string.Empty;
            _customDict = new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase);
            _initialized = initialized;

            LoadCustomDictionary(customDictPath);
        }

        private void LoadCustomDictionary(string? path)
        {
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) return;

            try
            {
                var parsed = CustomDictParser.ParseFile(path, "ja");
                int count = 0;
                int skipped = parsed.SkippedOtherLanguageCount;
                foreach (var entry in parsed.Entries)
                {
                    if (!IsValidJapanesePhonemeSequence(entry.Tokens))
                    {
                        skipped++;
                        continue;
                    }

                    _customDict[entry.Word] = entry.Tokens;
                    string normalizedWord = JapaneseTextNormalizer.Normalize(entry.Word);
                    if (!string.IsNullOrEmpty(normalizedWord) && !_customDict.ContainsKey(normalizedWord))
                    {
                        _customDict[normalizedWord] = entry.Tokens;
                    }
                    count++;
                }
                _customDictKeys = _customDict.Keys
                    .OrderByDescending(k => k.Length)
                    .ThenBy(k => k, StringComparer.OrdinalIgnoreCase)
                    .ToArray();
                if (count > 0)
                    Console.WriteLine($"[JapaneseG2P] Loaded {count} custom Japanese words from {path}");
                if (skipped > 0 && SkippedCustomDictLogged.TryAdd($"ja:{Path.GetFullPath(path)}", 0))
                    Console.WriteLine($"[JapaneseG2P] Skipped {skipped} non-Japanese custom dictionary entries from {path}");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[JapaneseG2P] Error loading custom dictionary: {ex.Message}");
            }
        }

        public G2PResult Process(string text, int? priorityMode = null)
        {
            if (string.IsNullOrWhiteSpace(text))
                return CreateFallbackResult("");

            var normalized = JapaneseTextNormalizer.Normalize(text);

            // 1. 检查生命周期状态与实例缓存
            lock (_lock)
            {
                if (_disposed || !_initialized)
                    return CreateFallbackResult(normalized);

                if (_cache.TryGetValue(normalized, out var cached))
                    return CloneResult(cached);
            }

            // 2. 最长匹配自定义词典切分，与 OpenJTalk 片段和标点韵律拼接
            var phones = new List<string>();
            var spans = SegmentWithCustomDict(normalized);

            foreach (var (spanText, customPhones) in spans)
            {
                if (customPhones != null)
                {
                    phones.AddRange(customPhones);
                    continue;
                }

                if (string.IsNullOrEmpty(spanText))
                    continue;

                if (!ProcessPlainSpan(spanText, phones))
                {
                    return CreateFallbackResult(normalized);
                }
            }

            if (phones.Count == 0)
                return CreateFallbackResult(normalized);

            var result = new G2PResult
            {
                NormalizedText = normalized,
                Phones = phones,
                PhoneIds = Symbols.GetIds(phones),
                Word2Ph = Enumerable.Repeat(1, phones.Count).ToArray()
            };

            // 3. 更新实例缓存 (存储副本，防止调用方修改污染缓存)
            lock (_lock)
            {
                if (_disposed)
                    return CreateFallbackResult(normalized);

                if (_cache.Count >= MaxCacheSize) _cache.Remove(_cache.Keys.First());
                _cache[normalized] = CloneResult(result);

                if (DebugMode)
                {
                    Console.WriteLine($"[JapaneseG2P] Processed: '{normalized}', Phones: {string.Join(" ", phones)}");
                }
            }

            return result;
        }

        private List<(string Text, string[]? CustomPhones)> SegmentWithCustomDict(string text)
        {
            var segments = new List<(string Text, string[]? CustomPhones)>();
            if (_customDictKeys.Length == 0)
            {
                segments.Add((text, null));
                return segments;
            }

            int pos = 0;
            int plainStart = 0;

            while (pos < text.Length)
            {
                string? matchedKey = null;
                foreach (var key in _customDictKeys)
                {
                    if (key.Length <= text.Length - pos &&
                        string.Compare(text, pos, key, 0, key.Length, StringComparison.OrdinalIgnoreCase) == 0 &&
                        MatchesAsciiWordBoundaries(text, pos, key))
                    {
                        matchedKey = key;
                        break;
                    }
                }

                if (matchedKey != null)
                {
                    if (pos > plainStart)
                    {
                        segments.Add((text.Substring(plainStart, pos - plainStart), null));
                    }
                    segments.Add((matchedKey, _customDict[matchedKey]));
                    pos += matchedKey.Length;
                    plainStart = pos;
                }
                else
                {
                    pos++;
                }
            }

            if (plainStart < text.Length)
            {
                segments.Add((text.Substring(plainStart), null));
            }

            return segments;
        }

        private static bool IsAsciiAlphanumeric(char c) =>
            (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');

        private static bool MatchesAsciiWordBoundaries(string text, int pos, string key)
        {
            if (IsAsciiAlphanumeric(key[0]) && pos > 0 && IsAsciiAlphanumeric(text[pos - 1]))
                return false;

            int end = pos + key.Length;
            if (IsAsciiAlphanumeric(key[^1]) && end < text.Length && IsAsciiAlphanumeric(text[end]))
                return false;

            return true;
        }

        private bool ProcessPlainSpan(string spanText, List<string> targetPhones)
        {
            var parts = SentencePunctuationSplitRegex.Split(spanText);
            foreach (var part in parts)
            {
                if (string.IsNullOrEmpty(part))
                    continue;

                if (part.Length == 1 && SentencePunctuationSplitRegex.IsMatch(part))
                {
                    string mappedPunc = JapaneseTextNormalizer.PostReplacePunctuation(part);
                    if (!string.IsNullOrEmpty(mappedPunc) && Symbols.Punctuation.Contains(mappedPunc))
                    {
                        // 避免与前一个子句末尾已有的相同停顿标点重复
                        if (targetPhones.Count == 0 || targetPhones[targetPhones.Count - 1] != mappedPunc)
                        {
                            targetPhones.Add(mappedPunc);
                        }
                    }
                    continue;
                }

                if (string.IsNullOrWhiteSpace(part))
                    continue;

                List<string>? labelList = null;
                lock (_lock)
                {
                    if (_disposed || !_initialized)
                        return false;

                    try
                    {
                        var labels = _labelProvider(part);
                        if (labels != null) labelList = labels.ToList();
                        else if (DebugMode) Console.WriteLine($"[JapaneseG2P] API returned NULL for input: '{part}'");
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"[JapaneseG2P Error] Extract labels failed: {ex.Message}");
                    }
                }

                if (labelList == null || labelList.Count == 0)
                    continue;

                var clausePhones = new List<string>(labelList.Count);
                foreach (var label in labelList)
                {
                    int start = label.IndexOf('-');
                    int end = label.IndexOf('+', start + 1);
                    if (start >= 0 && end > start)
                    {
                        string rawPhoneme = label.Substring(start + 1, end - start - 1);
                        if (PhonemeMapping.TryGetValue(rawPhoneme, out string[]? mapped))
                            clausePhones.AddRange(mapped);
                        else if (DebugMode)
                            Console.WriteLine($"[JapaneseG2P] Warning: Unknown phoneme '{rawPhoneme}'");
                    }
                }

                // 过滤子句首尾多余的 SP
                while (clausePhones.Count > 0 && clausePhones[0] == "SP") clausePhones.RemoveAt(0);
                while (clausePhones.Count > 0 && clausePhones[clausePhones.Count - 1] == "SP") clausePhones.RemoveAt(clausePhones.Count - 1);

                targetPhones.AddRange(clausePhones);
            }

            return true;
        }

        private static G2PResult CloneResult(G2PResult source)
        {
            return new G2PResult
            {
                NormalizedText = source.NormalizedText,
                Phones = new List<string>(source.Phones),
                PhoneIds = (long[])source.PhoneIds.Clone(),
                Word2Ph = (int[])source.Word2Ph.Clone(),
                LanguageTags = source.LanguageTags != null ? (PhoneLanguage[])source.LanguageTags.Clone() : null,
                Segments = source.Segments != null ? new List<LanguageSegment>(source.Segments) : null
            };
        }

        private G2PResult CreateFallbackResult(string normalized)
        {
            return new G2PResult
            {
                NormalizedText = normalized,
                Phones = new List<string> { "SP" },
                PhoneIds = Symbols.GetIds(new List<string> { "SP" }),
                Word2Ph = new[] { 1 }
            };
        }

        public void Dispose()
        {
            lock (_lock)
            {
                if (!_disposed)
                {
                    _api?.Dispose();
                    _cache.Clear();
                    _disposed = true;
                    _initialized = false;
                }
            }
        }
    }
}

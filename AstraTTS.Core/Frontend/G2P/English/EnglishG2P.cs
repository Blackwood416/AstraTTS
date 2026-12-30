using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using AstraTTS.Core.Core;

using AstraTTS.Core.Frontend.G2P.Common;

namespace AstraTTS.Core.Frontend.G2P.English
{
    /// <summary>
    /// 英文 G2P 处理器，使用 CMUDict 将英文单词转换为 ARPAbet 音素。
    /// </summary>
    public class EnglishG2P : IG2P
    {
        // Word -> Phonemes (e.g. "hello" -> ["HH", "AH0", "L", "OW1"])
        private readonly Dictionary<string, string[]> _cmuDict;

        // 外部自定义词典 (用户配置)
        private readonly Dictionary<string, string[]> _customDict;

        // 手动特殊词典 (从 en_special_words.txt 加载)
        private readonly Dictionary<string, string[]> _specialDict;

        // 进阶语言学组件
        private readonly EnglishPosTagger? _posTagger;
        private readonly EnglishWordSegmenter? _wordSegmenter;
        private readonly EnglishNeuralG2P? _neuralG2P;

        // 优先级模式：0-词典优先, 1-仅词典, 2-模型优先
        public int PriorityMode { get; set; } = 0;

        public bool HasPosTagger => _posTagger != null;
        public bool HasWordSegmenter => _wordSegmenter != null;
        public bool HasNeuralG2P => _neuralG2P != null;

        // 有效英文 ARPAbet 音素集合（排除 UNK）
        private static readonly HashSet<string> ValidEnglishPhonemes = BuildValidEnglishPhonemes();

        private static HashSet<string> BuildValidEnglishPhonemes()
        {
            string[] arpabet =
            {
                "AA", "AA0", "AA1", "AA2",
                "AE0", "AE1", "AE2",
                "AH0", "AH1", "AH2",
                "AO0", "AO1", "AO2",
                "AW0", "AW1", "AW2",
                "AY0", "AY1", "AY2",
                "B", "CH", "D", "DH",
                "EH0", "EH1", "EH2",
                "ER", "ER0", "ER1", "ER2",
                "EY0", "EY1", "EY2",
                "F", "G", "HH",
                "IH", "IH0", "IH1", "IH2",
                "IY0", "IY1", "IY2",
                "JH", "K", "L", "M", "N", "NG",
                "OW0", "OW1", "OW2",
                "OY0", "OY1", "OY2",
                "P", "R", "S", "SH", "T", "TH",
                "UH0", "UH1", "UH2",
                "UW0", "UW1", "UW2",
                "V", "W", "Y", "Z", "ZH",
                "SP"
            };

            int unkId = Symbols.GetId("UNK");
            var set = new HashSet<string>(StringComparer.Ordinal);
            foreach (var ph in arpabet)
            {
                if (Symbols.GetId(ph) != unkId)
                {
                    set.Add(ph);
                }
            }
            return set;
        }

        private static bool IsValidEnglishPhonemeSequence(string[] phonemes)
        {
            if (phonemes.Length == 0)
                return false;

            int unkId = Symbols.GetId("UNK");
            foreach (var ph in phonemes)
            {
                if (!ValidEnglishPhonemes.Contains(ph) || Symbols.GetId(ph) == unkId)
                {
                    return false;
                }
            }
            return true;
        }

        // CMUDict 中被过滤的缩写词（与 Genie-TTS 一致），直接按字母表拼读避免被错误切分
        private static readonly HashSet<string> FilteredAcronyms = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "ae", "ai", "ar", "ios", "hud", "os"
        };

        // 保守的相邻缩写边界规则：仅对明确的技术缩写/拼读缩写插入单个 SP，
        // 避免普通全大写句子或常见全大写词被误加停顿。
        private static readonly HashSet<string> KnownAcronyms = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "CPU", "GPU", "API", "SDK", "CLI", "ORT", "NPU", "LLM", "ASR", "TTS",
            "SQL", "URL", "HTML", "HTTP", "JSON", "YAML", "ONNX", "AI", "IO", "OS",
            "RAM", "VRAM", "ROM", "USB", "SSD", "HDD", "BIOS", "FPGA", "CUDA",
            "CSS", "XML", "CSV", "PDF", "UUID", "GUID"
        };

        private static readonly HashSet<string> CommonUppercaseWords = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "WHAT", "ARE", "YOU", "DOING", "HELLO", "WORLD", "I", "AM", "PM", "US", "IT",
            "IS", "THE", "AND", "OR", "BUT", "FOR", "NOT", "YES", "NO", "OK", "HI",
            "HOW", "WHO", "WHY", "WHEN", "WHERE", "THIS", "THAT", "THESE", "THOSE",
            "WE", "THEY", "HE", "SHE", "ME", "MY", "YOUR", "OUR", "THEIR",
            "WAS", "WERE", "BE", "BEEN", "DO", "DOES", "DID", "HAVE", "HAS", "HAD",
            "CAN", "WILL", "WOULD", "SHOULD", "COULD", "MAY", "MIGHT", "MUST",
            "ON", "IN", "AT", "TO", "OF", "BY", "UP", "SO", "IF", "AS", "AN",
            "A", "GO", "NOW", "THEN", "THERE", "HERE", "ALL", "ANY", "SOME", "ONE"
        };

        private static readonly ConcurrentDictionary<string, byte> SkippedCustomDictLogged = new ConcurrentDictionary<string, byte>(StringComparer.Ordinal);

        // 单字母发音词典 (用于字母拼读保底)
        private static readonly Dictionary<string, string[]> _manualDict = new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase)
        {
            { "a", new[] { "EY1" } },
            { "b", new[] { "B", "IY1" } },
            { "c", new[] { "S", "IY1" } },
            { "d", new[] { "D", "IY1" } },
            { "e", new[] { "IY1" } },
            { "f", new[] { "EH1", "F" } },
            { "g", new[] { "JH", "IY1" } },
            { "h", new[] { "EY1", "CH" } },
            { "i", new[] { "AY1" } },
            { "j", new[] { "JH", "EY1" } },
            { "k", new[] { "K", "EY1" } },
            { "l", new[] { "EH1", "L" } },
            { "m", new[] { "EH1", "M" } },
            { "n", new[] { "EH1", "N" } },
            { "o", new[] { "OW1" } },
            { "p", new[] { "P", "IY1" } },
            { "q", new[] { "K", "Y", "UW1" } },
            { "r", new[] { "AA1", "R" } },
            { "s", new[] { "EH1", "S" } },
            { "t", new[] { "T", "IY1" } },
            { "u", new[] { "Y", "UW1" } },
            { "v", new[] { "V", "IY1" } },
            { "w", new[] { "D", "AH1", "B", "L", "Y", "UW1" } },
            { "x", new[] { "EH1", "K", "S" } },
            { "y", new[] { "W", "AY1" } },
            { "z", new[] { "Z", "IY1" } },
            { "0", new[] { "Z", "IH1", "R", "OW0" } },
            { "1", new[] { "W", "AH1", "N" } },
            { "2", new[] { "T", "UW1" } },
            { "3", new[] { "TH", "R", "IY1" } },
            { "4", new[] { "F", "AO1", "R" } },
            { "5", new[] { "F", "AY1", "V" } },
            { "6", new[] { "S", "IH1", "K", "S" } },
            { "7", new[] { "S", "EH1", "V", "AH0", "N" } },
            { "8", new[] { "EY1", "T" } },
            { "9", new[] { "N", "AY1", "N" } }
        };

        public EnglishG2P(string cmuDictPath, string? neuralG2PModelPath = null, string? customDictPath = null,
            string? posTaggerDir = null, string? wordSegmentDir = null, string? specialDictPath = null, int priorityMode = 0)
        {
            _cmuDict = new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase);
            _customDict = new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase);
            _specialDict = new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase);
            PriorityMode = priorityMode;

            // Initialize POS Tagger
            if (!string.IsNullOrEmpty(posTaggerDir) && Directory.Exists(posTaggerDir))
            {
                _posTagger = new EnglishPosTagger(posTaggerDir);
            }

            // Initialize Word Segmenter
            if (!string.IsNullOrEmpty(wordSegmentDir) && Directory.Exists(wordSegmentDir))
            {
                _wordSegmenter = new EnglishWordSegmenter(wordSegmentDir);
            }

            // Initialize NeuralG2P if model path is provided
            if (!string.IsNullOrEmpty(neuralG2PModelPath) && File.Exists(neuralG2PModelPath))
            {
                _neuralG2P = new EnglishNeuralG2P();
                _neuralG2P.LoadModel(neuralG2PModelPath);
            }

            // Load CMUDict
            if (File.Exists(cmuDictPath))
            {
                Console.WriteLine($"[EnglishG2P] Loading CMUDict from {cmuDictPath}...");
                foreach (var line in File.ReadLines(cmuDictPath))
                {
                    if (line.StartsWith(";;;") || string.IsNullOrWhiteSpace(line)) continue;
                    var parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length < 2) continue;
                    string word = parts[0];
                    int parenIdx = word.IndexOf('(');
                    if (parenIdx > 0) word = word.Substring(0, parenIdx);

                    // Filter problematic words as in Genie-TTS
                    if (FilteredAcronyms.Contains(word)) continue;

                    if (_cmuDict.ContainsKey(word)) continue;
                    _cmuDict[word] = parts.Skip(1).ToArray();
                }
                Console.WriteLine($"[EnglishG2P] Loaded {_cmuDict.Count} words from CMUDict.");
            }

            // Load Custom Dict
            if (!string.IsNullOrEmpty(customDictPath) && File.Exists(customDictPath))
            {
                Console.WriteLine($"[EnglishG2P] Loading custom dictionary from {customDictPath}...");
                var parsed = CustomDictParser.ParseFile(customDictPath, "en");
                int skipped = parsed.SkippedOtherLanguageCount;
                foreach (var entry in parsed.Entries)
                {
                    if (!IsValidEnglishPhonemeSequence(entry.Tokens))
                    {
                        skipped++;
                        continue;
                    }
                    _customDict[entry.Word] = entry.Tokens;
                }
                Console.WriteLine($"[EnglishG2P] Loaded {_customDict.Count} custom English words.");
                if (skipped > 0 && SkippedCustomDictLogged.TryAdd($"en:{Path.GetFullPath(customDictPath)}", 0))
                {
                    Console.WriteLine($"[EnglishG2P] Skipped {skipped} non-English custom dictionary entries from {customDictPath}.");
                }
            }

            // Load Special Dict
            if (!string.IsNullOrEmpty(specialDictPath) && File.Exists(specialDictPath))
            {
                Console.WriteLine($"[EnglishG2P] Loading special dictionary from {specialDictPath}...");
                foreach (var line in File.ReadAllLines(specialDictPath))
                {
                    if (string.IsNullOrWhiteSpace(line) || line.StartsWith("#")) continue;
                    var parts = line.Split('\t');
                    if (parts.Length >= 2)
                    {
                        string word = parts[0].Trim();
                        string[] phonemes = parts[1].Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                        _specialDict[word] = phonemes;
                    }
                }
                Console.WriteLine($"[EnglishG2P] Loaded {_specialDict.Count} special English words/abbreviations.");
            }
        }

        public bool DebugMode { get; set; } = false;

        /// <summary>
        /// 处理纯英文文本。
        /// </summary>
        public G2PResult Process(string text, int? priorityMode = null) => Process(text, priorityMode, padShortInput: true);

        /// <summary>
        /// 处理纯英文文本，可控制是否对短片段（&lt;3 个音素）追加尾部 SP 静音补齐。
        /// </summary>
        public G2PResult Process(string text, int? priorityMode, bool padShortInput)
        {
            // Use override if provided, otherwise use property
            int effectiveMode = priorityMode ?? PriorityMode;
            // 0. 文本正规化 (数字 -> 英文)，再清理模型不支持的引号/括号
            text = TextNorm.EnglishTextNormalizer.Normalize(text);
            text = NormalizePunctuation(text);

            // 2. Split by whitespace and punctuation, but KEEPing them as tokens
            var rawWords = Regex.Split(text, @"([\s,\.!?;:…\(\)\[\]/])").Where(w => !string.IsNullOrEmpty(w));
            var cleanedWords = new List<string>();
            foreach (var rawWord in rawWords)
            {
                if (Regex.IsMatch(rawWord, @"[a-zA-Z]"))
                {
                    string cleaned = StripOuterSingleQuotes(rawWord);
                    if (!string.IsNullOrEmpty(cleaned))
                    {
                        cleanedWords.Add(cleaned);
                    }
                }
                else if (rawWord.All(c => c == '\''))
                {
                    continue;
                }
                else
                {
                    cleanedWords.Add(rawWord);
                }
            }
            var words = cleanedWords.ToArray();
            text = string.Concat(words);

            List<string> phones = new List<string>();
            List<int> word2ph = new List<int>();

            // 2.5 词性标注 (按句子分段，避免跨句标点污染上下文和过去时启发式)
            var alphabeticWords = words.Where(w => Regex.IsMatch(w, @"[a-zA-Z]", RegexOptions.IgnoreCase)).Select(w => w.Trim()).Where(w => !string.IsNullOrEmpty(w)).ToArray();
            string[] tags;
            if (_posTagger != null && alphabeticWords.Length > 0)
            {
                var tagList = new List<string>(alphabeticWords.Length);
                var currentSegment = new List<string>();
                foreach (var w in words)
                {
                    if (w == "." || w == "!" || w == "?")
                    {
                        if (currentSegment.Count > 0)
                        {
                            tagList.AddRange(_posTagger.Tag(currentSegment.ToArray()));
                            currentSegment.Clear();
                        }
                    }
                    else if (Regex.IsMatch(w, @"[a-zA-Z]", RegexOptions.IgnoreCase))
                    {
                        string trimmed = w.Trim();
                        if (!string.IsNullOrEmpty(trimmed))
                        {
                            currentSegment.Add(trimmed);
                        }
                    }
                }
                if (currentSegment.Count > 0)
                {
                    tagList.AddRange(_posTagger.Tag(currentSegment.ToArray()));
                }
                tags = tagList.ToArray();
            }
            else
            {
                tags = Array.Empty<string>();
            }

            if (DebugMode)
            {
                Console.WriteLine($"[EnglishG2P] Input Text: \"{text}\"");
                Console.WriteLine($"[EnglishG2P] Split Words: [{string.Join(" | ", words)}]");
                Console.WriteLine($"[EnglishG2P] AlphaWords: [{string.Join(", ", alphabeticWords)}]");
                Console.WriteLine($"[EnglishG2P] Tags: [{string.Join(", ", tags)}]");
            }

            int alphaIdx = 0;
            bool prevTokenWasSpelledOutAcronym = false;

            for (int i = 0; i < words.Length; i++)
            {
                var word = words[i];
                if (string.IsNullOrWhiteSpace(word)) continue;

                bool isAlpha = Regex.IsMatch(word, @"[a-z]", RegexOptions.IgnoreCase);
                string? currentTag = isAlpha && alphaIdx < tags.Length ? tags[alphaIdx++] : null;

                List<string> qRes;
                if (word == ":" || word == ";")
                {
                    // ASCII colon/semicolon are not model symbols; keep them as a comma-like pause
                    // (matching Chinese/Japanese normalization) instead of emitting UNK.
                    qRes = new List<string> { "," };
                }
                else if (Symbols.Punctuation.Contains(word))
                {
                    qRes = new List<string> { word
    };
                }
                else if (!isAlpha)
                {
                    qRes = new List<string>(); // Non-alphabetic, non-punctuation words are skipped for phonemization
                }
                else
                {
                    qRes = QueryWord(word, currentTag, effectiveMode);
                }

                bool isSpelledOutAcronym = false;
                if (qRes.Count > 0)
                {
                    isSpelledOutAcronym = isAlpha && IsSpelledOutAcronymToken(word);

                    // 仅在相邻两个已拼读缩写之间插入单个 SP，避免 ORT CPU 这类缩写粘连；
                    // 普通英文词之间仍保持连续音素（no-SP 回归边界见下方注释）。
                    if (isSpelledOutAcronym && prevTokenWasSpelledOutAcronym &&
                        phones.Count > 0 && phones[^1] != "SP" && !Symbols.Punctuation.Contains(phones[^1]) &&
                        qRes[0] != "SP")
                    {
                        phones.Add("SP");
                        word2ph[^1] += 1;
                    }

                    phones.AddRange(qRes);

                    // 记录当前词对应的音素数量。
                    // 注意：英文词之间不插入 SP —— Seed-TTS-Eval 实测显示插入 SP 会显著抬高 WER
                    // （V5 30 句 WER 0.414→0.087、V2 0.306→0.141，no-SP 明显更好），
                    // 模型训练时英文词间就是连续音素，停顿由标点/韵律决定。
                    int phCount = qRes.Count;
                    word2ph.Add(phCount);
                }

                prevTokenWasSpelledOutAcronym = isSpelledOutAcronym;
            }

            if (padShortInput)
            {
                // 补全静音音素 (用于对齐 BERT 等后续模块的最小长度要求)
                while (phones.Count < 3)
                {
                    phones.Add("SP");
                    word2ph.Add(1);
                }
            }

            if (DebugMode)
            {
                Console.WriteLine($"[EnglishG2P] Final phones ({phones.Count}): {string.Join(", ", phones)}");
            }

            return new G2PResult
            {
                NormalizedText = text,
                Phones = phones,
                PhoneIds = Symbols.GetIds(phones),
                Word2Ph = word2ph.ToArray()
            };
        }

        public G2PResult ProcessSingleLetter(char c)
        {
            string lower = char.ToLowerInvariant(c).ToString();
            var phones = _manualDict.TryGetValue(lower, out var manual)
                ? manual.ToList()
                : new List<string> { "SP" };
            return new G2PResult
            {
                NormalizedText = c.ToString(),
                Phones = phones,
                PhoneIds = Symbols.GetIds(phones),
                Word2Ph = new[] { phones.Count }
            };
        }

        private static string NormalizePunctuation(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;
            var sb = new System.Text.StringBuilder(text.Length);
            for (int i = 0; i < text.Length; i++)
            {
                char c = text[i];
                switch (c)
                {
                    case '“': case '”': case '「': case '」': case '『': case '』': case '"': case '«': case '»':
                        continue;
                    case '‘': case '’':
                        sb.Append('\'');
                        break;
                    case '，': case '、': case '；': case '：': case ';': case ':':
                        sb.Append(',');
                        break;
                    case '。':
                        sb.Append('.');
                        break;
                    case '！':
                        sb.Append('!');
                        break;
                    case '？':
                        sb.Append('?');
                        break;
                    case '（': case '）': case '【': case '】': case '《': case '》': case '(': case ')': case '[': case ']':
                        sb.Append(' ');
                        break;
                    case '-':
                        // 保留词内连字符（两侧均为 ASCII 字母），让 POS 标注与词典查询看到完整词形；
                        // 其余连字符、破折号与斜杠仍按空格处理。
                        if (i > 0 && i + 1 < text.Length && char.IsAsciiLetter(text[i - 1]) && char.IsAsciiLetter(text[i + 1]))
                            sb.Append('-');
                        else
                            sb.Append(' ');
                        break;
                    case '—': case '–': case '/': case '／':
                        sb.Append(' ');
                        break;
                    default:
                        sb.Append(c);
                        break;
                }
            }
            return sb.ToString();
        }


        private bool HasDictionaryEntry(string word)
        {
            if (string.IsNullOrEmpty(word)) return false;
            string lower = word.ToLowerInvariant();
            return _customDict.ContainsKey(lower) ||
                   _specialDict.ContainsKey(lower) ||
                   _cmuDict.ContainsKey(lower);
        }

        private bool IsSpelledOutAcronymToken(string token)
        {
            if (token.Length < 2) return false;
            for (int i = 0; i < token.Length; i++)
            {
                char c = token[i];
                if (c < 'A' || c > 'Z') return false;
            }

            if (CommonUppercaseWords.Contains(token)) return false;
            if (KnownAcronyms.Contains(token) || FilteredAcronyms.Contains(token)) return true;
            return !HasDictionaryEntry(token);
        }

        private string StripOuterSingleQuotes(string token)
        {
            if (string.IsNullOrEmpty(token)) return token;
            if (token[0] != '\'' && token[^1] != '\'') return token;

            string current = token;

            // 1. Strip matched outer single-quote pairs first (e.g. 'hello' -> hello, ''tis' -> 'tis, 'don't' -> don't).
            //    If stripping only the trailing quote yields a dictionary-backed leading-apostrophe elision
            //    while stripping both does not (e.g. "He said 'oh, 'tis'" -> token "'tis'"), keep the leading quote.
            while (current.Length >= 2 && current[0] == '\'' && current[^1] == '\'')
            {
                string withoutTrailing = current.Substring(0, current.Length - 1);
                string withoutBoth = current.Substring(1, current.Length - 2);
                if (HasDictionaryEntry(withoutTrailing) && !HasDictionaryEntry(withoutBoth))
                {
                    current = withoutTrailing;
                    break;
                }
                current = withoutBoth;
            }

            // 2. Strip remaining leading single quotes unless the token is a dictionary-backed elision
            //    (e.g. 'tis, 'twas, 'em, 'cause).
            while (current.Length > 0 && current[0] == '\'' && !HasDictionaryEntry(current))
            {
                current = current.Substring(1);
            }

            // 3. Strip remaining trailing single quotes unless the token is a dictionary entry
            //    (e.g. goin', ol', students', James').
            while (current.Length > 0 && current[^1] == '\'' && !HasDictionaryEntry(current))
            {
                current = current.Substring(0, current.Length - 1);
            }

            return current;
        }

        private bool TryLookupDictionary(string lowerWord, out string[] phonemes)
        {
            if (_customDict.TryGetValue(lowerWord, out var customPhones) && customPhones.Length > 0)
            {
                phonemes = customPhones;
                return true;
            }

            if (_specialDict.TryGetValue(lowerWord, out var specialPhones) && specialPhones.Length > 0)
            {
                phonemes = specialPhones;
                return true;
            }

            if (_cmuDict.TryGetValue(lowerWord, out var cmuPhones) && cmuPhones.Length > 0)
            {
                bool isCommonShortWord = lowerWord == "i" || lowerWord == "a" || lowerWord == "o" ||
                                         lowerWord == "an" || lowerWord == "am" || lowerWord == "is" ||
                                         lowerWord == "it" || lowerWord == "in" || lowerWord == "on" ||
                                         lowerWord == "or" || lowerWord == "at" || lowerWord == "to";
                if (cmuPhones.Length >= 2 || lowerWord.Length >= 2 || isCommonShortWord)
                {
                    phonemes = cmuPhones;
                    return true;
                }
            }

            phonemes = Array.Empty<string>();
            return false;
        }

        private static List<string> SpellOutWord(string lower)
        {
            var phones = new List<string>();
            foreach (char c in lower)
            {
                if (_manualDict.TryGetValue(c.ToString(), out var letterPhones))
                    phones.AddRange(letterPhones);
            }
            return phones;
        }

        internal List<string> QueryWord(string word, string? tag, int priorityMode)
        {
            string lower = word.ToLowerInvariant();
            bool hasAsciiDigit = ContainsAsciiDigit(lower);

            // 1. Lookup in Custom Dictionary
            if (_customDict.TryGetValue(lower, out var customPhones)) return customPhones.ToList();

            // 2. Lookup in Special Dictionary (Technical terms, abbreviations)
            if (_specialDict.TryGetValue(lower, out var specialPhones)) return specialPhones.ToList();

            // 3. Model-First Mode optimization (skip when digits or word-internal hyphens are present since NeuralG2P only encodes a-z)
            if (priorityMode == 2 && _neuralG2P != null && !hasAsciiDigit && !lower.Contains('-'))
            {
                var modelPhones = _neuralG2P.Predict(lower);
                if (modelPhones.Count > 0) return modelPhones;
            }



            // 4. Advanced Homograph Handling
            if (priorityMode != 2 && tag != null)
            {
                if (lower == "read")
                {
                    if (tag == "VBD" || tag == "VBN")
                        return new List<string> { "R", "EH1", "D" };
                    return new List<string> { "R", "IY1", "D" };
                }
                if (lower == "lead")
                {
                    if (tag == "NN") return new List<string> { "L", "EH1", "D" };
                    return new List<string> { "L", "IY1", "D" };
                }
                if (lower == "live")
                {
                    if (tag.StartsWith("JJ") || tag.StartsWith("RB"))
                        return new List<string> { "L", "AY1", "V" };
                    return new List<string> { "L", "IH1", "V" };
                }
                if (lower == "record" || lower == "records")
                {
                    bool isPlural = lower.EndsWith("s");
                    if (tag.StartsWith("VB"))
                    {
                        var p = new List<string> { "R", "IH0", "K", "AO1", "R", "D" };
                        if (isPlural) p.Add("Z");
                        return p;
                    }
                    var n = new List<string> { "R", "EH1", "K", "ER0", "D" };
                    if (isPlural) n.Add("Z");
                    return n;
                }
                if (lower == "object" || lower == "objects")
                {
                    bool isPlural = lower.EndsWith("s");
                    if (tag.StartsWith("VB"))
                    {
                        var p = new List<string> { "AH0", "B", "JH", "EH1", "K", "T" };
                        if (isPlural) p.Add("S");
                        return p;
                    }
                    var n = new List<string> { "AA1", "B", "JH", "EH0", "K", "T" };
                    if (isPlural) n.Add("S");
                    return n;
                }
                if (lower == "desert" || lower == "deserts")
                {
                    bool isPlural = lower.EndsWith("s");
                    if (tag.StartsWith("VB"))
                    {
                        var p = new List<string> { "D", "IH0", "Z", "ER1", "T" };
                        if (isPlural) p.Add("S");
                        return p;
                    }
                    var n = new List<string> { "D", "EH1", "Z", "ER0", "T" };
                    if (isPlural) n.Add("S");
                    return n;
                }
                if (lower == "content" || lower == "contents")
                {
                    bool isPlural = lower.EndsWith("s");
                    if (tag.StartsWith("JJ") || tag.StartsWith("VB"))
                    {
                        var p = new List<string> { "K", "AH0", "N", "T", "EH1", "N", "T" };
                        if (isPlural) p.Add("S");
                        return p;
                    }
                    var n = new List<string> { "K", "AA1", "N", "T", "EH0", "N", "T" };
                    if (isPlural) n.Add("S");
                    return n;
                }
                if (lower == "present" || lower == "presents")
                {
                    bool isVerb = tag.StartsWith("VB");
                    bool isPlural = lower.EndsWith("s");
                    if (isVerb)
                    {
                        var p = new List<string> { "P", "R", "IY0", "Z", "EH1", "N", "T" };
                        if (isPlural) p.Add("S");
                        return p;
                    }
                    var n = new List<string> { "P", "R", "EH1", "Z", "AH0", "N", "T" };
                    if (isPlural) n.Add("S");
                    return n;
                }
            }

            if (lower == "a") return new List<string> { (word == "A" && tag != "DT") ? "EY1" : "AH0" };
            if (word == "AM") return new List<string> { "EY1", "EH1", "M" };
            if (word == "PM") return new List<string> { "P", "IY1", "EH1", "M" };
            if (word == "AM's" || word == "AM'S") return new List<string> { "EY1", "EH1", "M", "Z" };
            if (word == "PM's" || word == "PM'S") return new List<string> { "P", "IY1", "EH1", "M", "Z" };

            // 5. CMUDict Lookup
            if (_cmuDict.TryGetValue(lower, out var phonemes))
            {
                bool isCommonShortWord = lower == "i" || lower == "a" || lower == "o" ||
                                         lower == "an" || lower == "am" || lower == "is" ||
                                         lower == "it" || lower == "in" || lower == "on" ||
                                         lower == "or" || lower == "at" || lower == "to";
                if (phonemes.Length > 0 && (phonemes.Length >= 2 || lower.Length >= 2 || isCommonShortWord)) return phonemes.ToList();
            }

            // 6. Manual Dict (Single Letters) and CMUDict-Filtered Acronyms
            if (_manualDict.TryGetValue(lower, out var manualPhones)) return manualPhones.ToList();
            if (FilteredAcronyms.Contains(lower))
            {
                var acronymPhones = SpellOutWord(lower);
                if (acronymPhones.Count > 0) return acronymPhones;
            }

            // 6.5 Possessives (before CamelCase and compound segmentation so possessives resolve their base word
            //     with original casing preserved, e.g. A's, AM's, PM's, OpenAI's, students', James')
            if (lower.EndsWith("'s") && word.Length > 2)
            {
                string baseWord = word.Substring(0, word.Length - 2);
                string? baseTag = tag == "DT" ? null : tag;
                var basePron = QueryWord(baseWord, baseTag, priorityMode);
                if (basePron.Count > 0)
                {
                    string lastPh = basePron.Last();
                    if (new[] { "S", "Z", "SH", "ZH", "CH", "JH" }.Any(s => lastPh.StartsWith(s)))
                        basePron.AddRange(new[] { "AH0", "Z" });
                    else if (new[] { "P", "T", "K", "F", "TH" }.Any(s => lastPh.StartsWith(s)))
                        basePron.Add("S");
                    else basePron.Add("Z");
                    return basePron;
                }
            }

            if (word.EndsWith("'") && word.Length > 1)
            {
                string baseWord = word.TrimEnd('\'');
                if (baseWord.Length > 0)
                {
                    string? baseTag = tag == "DT" ? null : tag;
                    var basePron = QueryWord(baseWord, baseTag, priorityMode);
                    if (basePron.Count > 0)
                    {
                        return basePron;
                    }
                }
            }

            // 6.6 Hyphenated compound fallback: resolve each sub-word without inserting pauses.
            // Dictionary hits above still win for whole hyphenated keys (e.g. Wi-Fi, co-op, e-mail).
            if (lower.Contains('-'))
            {
                var hyphenParts = word.Split('-', StringSplitOptions.RemoveEmptyEntries);
                if (hyphenParts.Length > 1)
                {
                    var combinedPhones = new List<string>();
                    foreach (var part in hyphenParts)
                    {
                        var partPhones = QueryWord(part, null, priorityMode);
                        combinedPhones.AddRange(partPhones.Where(p => p != "SP"));
                    }
                    if (combinedPhones.Count > 0) return combinedPhones;
                }
            }

            // 7. CamelCase Fallback (e.g. "OpenAI" -> "Open", "AI")
            // Try only if the word actually contains camelCase patterns
            string split = Regex.Replace(word, @"([a-z])([A-Z])", "$1 $2");
            split = Regex.Replace(split, @"([A-Z]+)([A-Z][a-z])", "$1 $2");
            if (split != word)
            {
                var parts = split.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length > 1)
                {
                    List<string> combined = new List<string>();
                    for (int j = 0; j < parts.Length; j++)
                    {
                        var partPhones = QueryWord(parts[j], null, priorityMode);
                        combined.AddRange(partPhones);
                    }
                    return combined;
                }
            }

            // 8. Compound Word Segmentation (only accept dictionary-backed >=2-char segments; skip apostrophe tokens)
            if (_wordSegmenter != null && !lower.Contains('\''))

            {
                var segments = _wordSegmenter.Segment(lower);
                if (segments.Length > 1)
                {
                    List<string> combinedPhones = new List<string>();
                    bool allSegmentsMatched = true;
                    foreach (var segment in segments)
                    {
                        if (segment.Length < 2 || !TryLookupDictionary(segment, out var segPhones))
                        {
                            allSegmentsMatched = false;
                            break;
                        }
                        combinedPhones.AddRange(segPhones.Where(p => p != "SP"));
                    }
                    if (allSegmentsMatched && combinedPhones.Count > 0) return combinedPhones;
                }
            }

            // 9. Neural G2P or Spell-out (skip NeuralG2P when digits or word-internal hyphens are present so spell-out emits digit/hyphen phonemes)
            List<string> oovPhones = new List<string>();
            if (priorityMode != 1 && priorityMode != 2 && _neuralG2P != null && !hasAsciiDigit && !lower.Contains('-'))
            {
                oovPhones = _neuralG2P.Predict(lower);
            }

            if (oovPhones.Count == 0)
            {
                oovPhones = SpellOutWord(lower);
            }
            return oovPhones.Count > 0 ? oovPhones : new List<string> { "SP" };
        }

        private static bool ContainsAsciiDigit(string text)
        {
            for (int i = 0; i < text.Length; i++)
            {
                if (char.IsAsciiDigit(text[i])) return true;
            }
            return false;
        }
    }
}

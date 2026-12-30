using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using AstraTTS.Core.Utils;

using AstraTTS.Core.Frontend.G2P.Common;

namespace AstraTTS.Core.Frontend.G2P.Chinese
{
    /// <summary>
    /// 增强版本的中文 G2P 处理器。
    /// 集成了 Jieba 分词、变调处理、多音字修正、儿化处理以及 Native Mode。
    /// </summary>
    public class ChineseG2P : IG2P
    {
        private readonly JiebaSegmenter _segmenter;
        private readonly ToneSandhi _toneSandhi;
        private readonly CorrectPronunciation _corrector;
        private readonly ErhuaProcessor _erhuaProcessor;

        // Pinyin -> Phonemes (e.g. "ni" -> ["n", "i"])
        private readonly Dictionary<string, string[]> _pinyinToPhonemes;

        // Word -> Pinyin[] (Mandarin basic dict)
        private readonly Dictionary<string, string[]> _wordToPinyin;

        // User Custom Dictionary
        private readonly Dictionary<string, string[]> _customWordToPinyin;

        private static readonly ConcurrentDictionary<string, byte> SkippedCustomDictLogged = new ConcurrentDictionary<string, byte>(StringComparer.Ordinal);

        public ChineseG2P(string vocabPath, string pinyinDictPath, string customDictPath, string polyphonicJsonPath, string jiebaDictDir)
        {
            _segmenter = new JiebaSegmenter(jiebaDictDir);
            _toneSandhi = new ToneSandhi();
            _corrector = new CorrectPronunciation(polyphonicJsonPath);
            _erhuaProcessor = new ErhuaProcessor();

            _pinyinToPhonemes = new Dictionary<string, string[]>();
            _wordToPinyin = new Dictionary<string, string[]>();
            _customWordToPinyin = new Dictionary<string, string[]>();

            LoadVocab(vocabPath);
            LoadDictionary(pinyinDictPath);
            LoadCustomDictionary(customDictPath);
        }

        // 仅在无声调时与日语音素重叠的单字母拼音（用于区分未标记语言的两列条目）
        private static readonly HashSet<string> AmbiguousTonelessJapaneseOverlap = new(StringComparer.Ordinal)
        {
            "a", "e", "o", "n", "m", "SP"
        };

        private void LoadVocab(string vocabPath)
        {
            if (string.IsNullOrEmpty(vocabPath) || !File.Exists(vocabPath)) return;
            foreach (var line in File.ReadAllLines(vocabPath))
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                var parts = line.Split('\t');
                if (parts.Length >= 2)
                {
                    string key = parts[0].Trim();
                    string[] phonemes = parts[1].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (!string.IsNullOrEmpty(key) && phonemes.Length > 0)
                        _pinyinToPhonemes[key] = phonemes;
                }
            }
        }

        private void LoadDictionary(string pinyinDictPath)
        {
            if (string.IsNullOrEmpty(pinyinDictPath) || !File.Exists(pinyinDictPath)) return;
            foreach (var line in File.ReadAllLines(pinyinDictPath))
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                var parts = line.Split('\t');
                if (parts.Length >= 2)
                {
                    string key = parts[0].Trim();
                    string[] pinyins = parts[1].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (!string.IsNullOrEmpty(key) && pinyins.Length > 0)
                        _wordToPinyin[key] = pinyins;
                }
            }
        }

        private void LoadCustomDictionary(string customDictPath)
        {
            if (string.IsNullOrEmpty(customDictPath) || !File.Exists(customDictPath)) return;
            var parsed = CustomDictParser.ParseFile(customDictPath, "zh");
            int skipped = parsed.SkippedOtherLanguageCount;
            foreach (var entry in parsed.Entries)
            {
                if (!IsValidChinesePinyinSequence(entry.Tokens, entry.IsExplicitLanguageMatch))
                {
                    skipped++;
                    continue;
                }

                _customWordToPinyin[entry.Word] = entry.Tokens;
                if (entry.Word.Length > 1)
                {
                    _segmenter.AddWord(entry.Word);
                }
            }
            if (skipped > 0 && SkippedCustomDictLogged.TryAdd($"zh:{Path.GetFullPath(customDictPath)}", 0))
            {
                Console.WriteLine($"[ChineseG2P] Skipped {skipped} non-Chinese custom dictionary entries from {customDictPath}");
            }
        }

        private bool IsValidChinesePinyinSequence(string[] tokens, bool isExplicitChinese)
        {
            if (tokens.Length == 0)
                return false;

            bool hasUnambiguousChineseSignal = isExplicitChinese;

            foreach (var py in tokens)
            {
                if (string.IsNullOrWhiteSpace(py))
                    return false;

                if (py == "SP")
                    continue;

                bool hasDigit = char.IsDigit(py[^1]);
                if (hasDigit)
                {
                    char tone = py[^1];
                    if (tone < '1' || tone > '5')
                        return false;
                }

                string pure = hasDigit ? py[..^1] : py;
                if (pure.Length == 0)
                    return false;

                bool knownPinyin = _pinyinToPhonemes.ContainsKey(pure) ||
                                   pure is "n" or "ng" or "m" or "hm" or "hng";
                if (!knownPinyin)
                    return false;

                if (hasDigit || !AmbiguousTonelessJapaneseOverlap.Contains(py))
                {
                    hasUnambiguousChineseSignal = true;
                }
            }

            return hasUnambiguousChineseSignal;
        }

        public G2PResult Process(string text, int? priorityMode = null)
        {
            // --- 1. Native Mode Check ---
            // If text is wrapped in { }, treat as direct phonemes
            if (text.StartsWith("{") && text.EndsWith("}"))
            {
                return ProcessNativeMode(text);
            }

            // --- 2. Normalization ---
            string normalized = TextNorm.ChineseTextNormalizer.Normalize(text);
            // 清理模型符号表不支持的标点/引号，并统一为模型可接受的 ASCII 标点。
            normalized = NormalizePunctuation(normalized);
            string processed = normalized;

            // --- 3. Segmentation with POS ---
            var rawSegments = _segmenter.Cut(processed);

            // --- 4. Resolve Initial Pinyin & Polyphonic Correction (before Pre-Merge) ---
            var resolvedSegments = new List<ToneSandhiSegment>(rawSegments.Count);
            foreach (var (word, pos) in rawSegments)
            {
                if (ToneSandhi.IsPunctuationOrSeparator(word))
                {
                    resolvedSegments.Add(new ToneSandhiSegment(word, pos, new List<string>(), isCustom: false, isPunctuation: true));
                    continue;
                }

                // User custom dictionary has highest priority and bypasses automatic
                // polyphone correction / pre-merge / tone sandhi so user pronunciations are exact.
                bool isCustomWord = _customWordToPinyin.TryGetValue(word, out var customPinyins);
                List<string> pinyins;
                if (isCustomWord)
                {
                    pinyins = new List<string>(customPinyins!);
                }
                else
                {
                    pinyins = GetPinyin(word);
                    if (pinyins.Any(p => p != "SP"))
                    {
                        // --- 5. Correct Pronunciation (Polyphonic) ---
                        pinyins = _corrector.Correct(word, pinyins);
                    }
                }

                resolvedSegments.Add(new ToneSandhiSegment(word, pos, pinyins, isCustom: isCustomWord, isPunctuation: false));
            }

            // --- 6. Pre-Merge (Sentence level) ---
            var segments = _toneSandhi.PreMergeForModify(resolvedSegments);

            List<string> finalPhones = new List<string>();
            List<int> word2phList = new List<int>();
            List<PhoneSpan> phoneSpans = new List<PhoneSpan>();
            int charCursor = 0;

            foreach (var seg in segments)
            {
                string word = seg.Word;
                string pos = seg.Pos;
                int wordStart = normalized.IndexOf(word, charCursor, StringComparison.Ordinal);
                if (wordStart < 0) wordStart = Math.Min(charCursor, normalized.Length);
                int wordEnd = Math.Min(wordStart + word.Length, normalized.Length);
                charCursor = wordEnd;

                // Punctuation / whitespace handling
                if (seg.IsPunctuation || ToneSandhi.IsPunctuationOrSeparator(word))
                {
                    string mapped = MapPunctuation(word);
                    int phoneStart = finalPhones.Count;
                    finalPhones.Add(mapped);
                    word2phList.Add(1);
                    phoneSpans.Add(new PhoneSpan(wordStart, wordEnd, phoneStart, 1, ZeroBert: mapped == "SP"));
                    continue;
                }

                bool isCustomWord = seg.IsCustom;
                List<string> pinyins = seg.Pinyins;
                if (!isCustomWord && _customWordToPinyin.TryGetValue(word, out var mergedCustomPinyins))
                {
                    isCustomWord = true;
                    pinyins = new List<string>(mergedCustomPinyins);
                }

                if (pinyins.Count == 0 || pinyins.All(p => p == "SP"))
                {
                    for (int ci = 0; ci < word.Length; ci++)
                    {
                        int phoneStart = finalPhones.Count;
                        finalPhones.Add("SP");
                        word2phList.Add(1);
                        int cs = Math.Min(wordStart + ci, normalized.Length);
                        int ce = Math.Min(cs + 1, normalized.Length);
                        phoneSpans.Add(new PhoneSpan(cs, ce, phoneStart, 1, ZeroBert: true));
                    }
                    continue;
                }

                List<string> initials;
                List<string> finals;
                if (!isCustomWord)
                {
                    // --- 7. Tone Sandhi ---
                    pinyins = _toneSandhi.ModifyTones(word, pos, pinyins);

                    // --- 8. Erhua Processing (R-coloring) ---
                    // Need to split into initials/finals for Erhua
                    (initials, finals) = SplitPinyin(pinyins);
                    (initials, finals) = _erhuaProcessor.MergeErhua(initials, finals, word, pos);
                }
                else
                {
                    (initials, finals) = SplitPinyin(pinyins);
                }

                // --- 9. Final Phoneme Mapping ---
                for (int i = 0; i < finals.Count; i++)
                {
                    string ini = initials[i];
                    string fin = finals[i];
                    int phoneStart = finalPhones.Count;

                    int phoneCount = 0;
                    if (!string.IsNullOrEmpty(ini))
                    {
                        finalPhones.Add(ini);
                        phoneCount++;
                    }
                    if (!string.IsNullOrEmpty(fin))
                    {
                        finalPhones.Add(fin);
                        phoneCount++;
                    }
                    word2phList.Add(phoneCount);

                    bool zeroBert = string.IsNullOrEmpty(ini) && fin == "SP";
                    int cs, ce;
                    if (finals.Count == word.Length)
                    {
                        cs = Math.Min(wordStart + i, normalized.Length);
                        ce = Math.Min(cs + 1, normalized.Length);
                    }
                    else if (finals.Count == 1)
                    {
                        cs = wordStart;
                        ce = wordEnd;
                    }
                    else
                    {
                        cs = Math.Min(wordStart + Math.Min(i, Math.Max(0, word.Length - 1)), normalized.Length);
                        ce = Math.Min(cs + 1, normalized.Length);
                    }
                    phoneSpans.Add(new PhoneSpan(cs, ce, phoneStart, phoneCount, ZeroBert: zeroBert));
                }
            }

            return new G2PResult
            {
                NormalizedText = normalized,
                Phones = finalPhones,
                PhoneIds = Symbols.GetIds(finalPhones),
                Word2Ph = word2phList.ToArray(),
                PhoneSpans = phoneSpans.ToArray()
            };
        }

        private static string NormalizePunctuation(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;
            // 三个及以上 ASCII 句点与重复省略号归一为单个省略号，保留两个句点。
            text = Regex.Replace(text, @"\.{3,}", "…");
            text = Regex.Replace(text, @"…{2,}", "…");
            var sb = new System.Text.StringBuilder(text.Length);
            foreach (char c in text)
            {
                switch (c)
                {
                    case '“': case '”': case '‘': case '’': case '\'':
                    case '「': case '」': case '『': case '』':
                    case '"': case '《': case '》': case '【': case '】':
                    case '（': case '）': case '(': case ')':
                    case '[': case ']':
                        continue;
                    case '，': case '、': case '；': case '：': case ';': case ':':
                    case '—': case '–': case '-': case '_': case '/':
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
                    case '\t': case '\r': case '\n':
                        sb.Append(' ');
                        break;
                    default:
                        sb.Append(c);
                        break;
                }
            }
            return sb.ToString();
        }

        private static string MapPunctuation(string word)
        {
            if (string.IsNullOrWhiteSpace(word)) return "SP";
            string mapped = MixedLanguageG2P.MapPunctuationSegment(word);
            return string.IsNullOrEmpty(mapped) ? "SP" : mapped;
        }

        private G2PResult ProcessNativeMode(string text)
        {
            // Input: {ni3}{hao3} or {n i3 h ao3}
            // Logic: Strip { } and split by } { or spaces.
            string content = text.Trim('{', '}');
            var units = content.Split(new[] { "}{", " " }, StringSplitOptions.RemoveEmptyEntries);

            List<string> phones = new List<string>();
            List<int> w2p = new List<int>();
            List<PhoneSpan> spans = new List<PhoneSpan>();
            int searchPos = 0;

            foreach (var unit in units)
            {
                int phoneStart = phones.Count;
                int unitIdx = text.IndexOf(unit, searchPos, StringComparison.Ordinal);
                int charStart = unitIdx >= 0 ? unitIdx : Math.Min(searchPos, text.Length);
                int charEnd = Math.Min(charStart + unit.Length, text.Length);
                if (charStart > 0 && text[charStart - 1] == '{') charStart--;
                if (charEnd < text.Length && text[charEnd] == '}') charEnd++;
                searchPos = charEnd;

                int count;
                // If it's a pinyin like "ni3"
                if (char.IsDigit(unit[^1]) || _pinyinToPhonemes.ContainsKey(unit))
                {
                    string py = unit;
                    char tone = char.IsDigit(py[^1]) ? py[^1] : '5';
                    string pure = char.IsDigit(py[^1]) ? py[..^1] : py;

                    if (_pinyinToPhonemes.TryGetValue(pure, out var ps) && ps.Length > 0)
                    {
                        if (ps.Length > 1)
                        {
                            phones.Add(ps[0]); // initial
                            phones.Add(ps[1] + tone); // final+tone
                            count = 2;
                        }
                        else
                        {
                            phones.Add(ps[0] + tone); // single-phoneme syllable (e.g. e2, er2)
                            count = 1;
                        }
                    }
                    else
                    {
                        phones.Add(ResolveNativeSymbol(unit));
                        count = 1;
                    }
                }
                else
                {
                    phones.Add(ResolveNativeSymbol(unit));
                    count = 1;
                }
                w2p.Add(count);
                spans.Add(new PhoneSpan(charStart, charEnd, phoneStart, count, ZeroBert: true));
            }

            return new G2PResult
            {
                NormalizedText = text,
                Phones = phones,
                PhoneIds = Symbols.GetIds(phones),
                Word2Ph = w2p.ToArray(),
                PhoneSpans = spans.ToArray()
            };
        }

        private static string ResolveNativeSymbol(string unit)
        {
            int unkId = Symbols.GetId("UNK");
            if (Symbols.GetId(unit) != unkId)
                return unit;

            string upper = unit.ToUpperInvariant();
            if (Symbols.GetId(upper) != unkId)
                return upper;

            return unit;
        }

        private List<string> GetPinyin(string word)
        {
            if (_customWordToPinyin.TryGetValue(word, out var cp)) return new List<string>(cp);
            if (_wordToPinyin.TryGetValue(word, out var dp)) return new List<string>(dp);

            // Fallback: character by character
            var result = new List<string>();
            foreach (var c in word)
            {
                string s = c.ToString();
                if (_customWordToPinyin.TryGetValue(s, out var ccp) && ccp.Length > 0) result.Add(ccp[0]);
                else if (_wordToPinyin.TryGetValue(s, out var cdp) && cdp.Length > 0) result.Add(cdp[0]);
                else result.Add("SP");
            }
            return result;
        }

        private (List<string> initials, List<string> finals) SplitPinyin(List<string> pinyins)
        {
            var initials = new List<string>();
            var finals = new List<string>();

            foreach (var py in pinyins)
            {
                if (string.IsNullOrWhiteSpace(py))
                    continue;

                if (py == "SP")
                {
                    initials.Add("");
                    finals.Add("SP");
                    continue;
                }

                char tone = char.IsDigit(py[^1]) ? py[^1] : '5';
                string pure = char.IsDigit(py[^1]) ? py[..^1] : py;

                if (_pinyinToPhonemes.TryGetValue(pure, out var ps) && ps.Length > 0)
                {
                    // Opencpop: [Initial, Final]
                    initials.Add(ps.Length > 1 ? ps[0] : "");
                    finals.Add((ps.Length > 1 ? ps[1] : ps[0]) + tone);
                }
                else if (pure is "n" or "ng" or "m" or "hm" or "hng")
                {
                    // 嗯/呣/唔等鼻音/成音节叹词：模型符号表使用 En1..En5，避免输出 UNK。
                    initials.Add("");
                    finals.Add("En" + tone);
                }
                else
                {
                    initials.Add("");
                    finals.Add(py);
                }
            }
            return (initials, finals);
        }
    }
}

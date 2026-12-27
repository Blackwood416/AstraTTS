using System;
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

        private void LoadVocab(string vocabPath)
        {
            if (!File.Exists(vocabPath)) return;
            foreach (var line in File.ReadAllLines(vocabPath))
            {
                var parts = line.Split('\t');
                if (parts.Length >= 2)
                    _pinyinToPhonemes[parts[0]] = parts[1].Split(' ');
            }
        }

        private void LoadDictionary(string pinyinDictPath)
        {
            if (!File.Exists(pinyinDictPath)) return;
            foreach (var line in File.ReadAllLines(pinyinDictPath))
            {
                var parts = line.Split('\t');
                if (parts.Length >= 2)
                    _wordToPinyin[parts[0]] = parts[1].Split(' ');
            }
        }

        private void LoadCustomDictionary(string customDictPath)
        {
            if (!File.Exists(customDictPath)) return;
            foreach (var line in File.ReadAllLines(customDictPath))
            {
                if (string.IsNullOrWhiteSpace(line) || line.StartsWith("#")) continue;
                var parts = line.Split('\t');
                if (parts.Length >= 2)
                    _customWordToPinyin[parts[0]] = parts[1].Split(' ');
            }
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
                    if (pinyins.Count > 0 && pinyins[0] != "SP")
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

            foreach (var seg in segments)
            {
                string word = seg.Word;
                string pos = seg.Pos;

                // Punctuation / whitespace handling
                if (seg.IsPunctuation || ToneSandhi.IsPunctuationOrSeparator(word))
                {
                    finalPhones.Add(MapPunctuation(word));
                    word2phList.Add(1);
                    continue;
                }

                bool isCustomWord = seg.IsCustom;
                List<string> pinyins = seg.Pinyins;
                if (!isCustomWord && _customWordToPinyin.TryGetValue(word, out var mergedCustomPinyins))
                {
                    isCustomWord = true;
                    pinyins = new List<string>(mergedCustomPinyins);
                }

                if (pinyins.Count == 0 || pinyins[0] == "SP")
                {
                    foreach (var c in word)
                    {
                        finalPhones.Add("SP");
                        word2phList.Add(1);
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
                }
            }

            return new G2PResult
            {
                NormalizedText = normalized,
                Phones = finalPhones,
                PhoneIds = Symbols.GetIds(finalPhones),
                Word2Ph = word2phList.ToArray()
            };
        }

        private static string NormalizePunctuation(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;
            var sb = new System.Text.StringBuilder(text.Length);
            foreach (char c in text)
            {
                switch (c)
                {
                    case '“': case '”': case '‘': case '’':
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
            if (word == "…") return "…";
            if (word == "!") return "!";
            if (word == "?") return "?";
            if (word == ".") return ".";
            if (word == ",") return ",";
            return "SP";
        }

        private G2PResult ProcessNativeMode(string text)
        {
            // Input: {ni3}{hao3} or {n i3 h ao3}
            // Logic: Strip { } and split by } { or spaces.
            string content = text.Trim('{', '}');
            var units = content.Split(new[] { "}{", " " }, StringSplitOptions.RemoveEmptyEntries);

            List<string> phones = new List<string>();
            List<int> w2p = new List<int>();

            foreach (var unit in units)
            {
                // If it's a pinyin like "ni3"
                if (char.IsDigit(unit[^1]) || _pinyinToPhonemes.ContainsKey(unit))
                {
                    string py = unit;
                    char tone = char.IsDigit(py[^1]) ? py[^1] : '5';
                    string pure = char.IsDigit(py[^1]) ? py[..^1] : py;

                    if (_pinyinToPhonemes.TryGetValue(pure, out var ps))
                    {
                        phones.Add(ps[0]); // initial
                        phones.Add(ps[1] + tone); // final+tone
                        w2p.Add(2);
                    }
                    else
                    {
                        phones.Add(unit);
                        w2p.Add(1);
                    }
                }
                else
                {
                    phones.Add(unit);
                    w2p.Add(1);
                }
            }

            return new G2PResult
            {
                NormalizedText = text,
                Phones = phones,
                PhoneIds = Symbols.GetIds(phones),
                Word2Ph = w2p.ToArray()
            };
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
                if (_customWordToPinyin.TryGetValue(s, out var ccp)) result.Add(ccp[0]);
                else if (_wordToPinyin.TryGetValue(s, out var cdp)) result.Add(cdp[0]);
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
                if (py == "SP")
                {
                    initials.Add("");
                    finals.Add("SP");
                    continue;
                }

                char tone = char.IsDigit(py[^1]) ? py[^1] : '5';
                string pure = char.IsDigit(py[^1]) ? py[..^1] : py;

                if (_pinyinToPhonemes.TryGetValue(pure, out var ps))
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

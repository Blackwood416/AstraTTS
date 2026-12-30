using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;

namespace AstraTTS.Core.Frontend.G2P
{
    /// <summary>
    /// 混合语言 G2P 处理器，自动检测中英日文片段并路由到对应的 G2P。
    /// </summary>
    public class MixedLanguageG2P : IG2P
    {
        private readonly ChineseG2P _chineseG2P;
        private readonly EnglishG2P _englishG2P;
        private readonly JapaneseG2P? _japaneseG2P;
        private readonly HashSet<Language> _allowedLanguages;
        public bool DebugMode { get; set; } = false;

        public MixedLanguageG2P(ChineseG2P chineseG2P, EnglishG2P englishG2P, JapaneseG2P? japaneseG2P = null, IEnumerable<string>? allowedLanguages = null)
        {
            _chineseG2P = chineseG2P;
            _englishG2P = englishG2P;
            _japaneseG2P = japaneseG2P;
            _allowedLanguages = ParseLanguages(allowedLanguages);
        }

        private HashSet<Language> ParseLanguages(IEnumerable<string>? langs)
        {
            var result = new HashSet<Language>();
            if (langs != null)
            {
                foreach (var l in langs)
                {
                    var lower = l.ToLowerInvariant();
                    if (lower == "zh" || lower == "chs") result.Add(Language.Chinese);
                    else if (lower == "en") result.Add(Language.English);
                    else if (lower == "ja" || lower == "jp") result.Add(Language.Japanese);
                }
            }

            // 默认兜底 [zh, en]
            if (result.Count == 0)
            {
                result.Add(Language.Chinese);
                result.Add(Language.English);
            }

            return result;
        }

        /// <summary>
        /// 处理混合语言文本（自动检测语言）。
        /// </summary>
        public G2PResult Process(string text, int? priorityMode = null) => Process(text, null, priorityMode, padShortInput: true);

        /// <summary>
        /// 处理文本，可选择显式指定语言。
        /// </summary>
        /// <param name="text">要处理的文本</param>
        /// <param name="explicitLanguage">显式语言代码 (zh, en, jp/ja)，null 表示自动检测</param>
        /// <remarks>支持文本中的强制标签，例如 {zh 文本} 或 {en text}</remarks>
        /// <param name="priorityMode">G2P 优先级模式</param>
        /// <param name="padShortInput">是否对短输入（&lt;6 个音素）在句首补齐 SP 静音音素；默认启用以兼容目标文本推理，参考文本应设为 false</param>
        public G2PResult Process(string text, string? explicitLanguage, int? priorityMode = null, bool padShortInput = true)
        {
            // 0. 全角 ASCII 转半角（如 四Ｇ网络 / Ｆ四 / Ｃ一驾驶证），再清理引号。
            text = NormalizeFullWidthAscii(text);
            text = SanitizeQuotes(text);
            // 1. 使用 TaggedTextParser 解析文本标签 ([lang] 和 {ph})
            var textSegments = TaggedTextParser.Parse(text);

            // 显式指定语言代码
            bool isExplicitJapanese = IsJapaneseLanguageCode(explicitLanguage);
            bool isExplicitChinese = explicitLanguage != null && (explicitLanguage.ToLowerInvariant() == "zh" || explicitLanguage.ToLowerInvariant() == "chs");
            bool isExplicitEnglish = explicitLanguage != null && explicitLanguage.ToLowerInvariant() == "en";

            List<string> allPhones = new List<string>();
            List<int> allWord2Ph = new List<int>();
            List<PhoneLanguage> languageTags = new List<PhoneLanguage>();
            List<LanguageSegment> segmentList = new List<LanguageSegment>();
            StringBuilder normalizedBuilder = new StringBuilder();

            Language? prevLang = null;

            foreach (var textSeg in textSegments)
            {
                if (string.IsNullOrEmpty(textSeg.Text)) continue;

                if (textSeg.Type == TextSegmentType.Native)
                {
                    // 原生音素模式：直接委派给 ChineseG2P 展开，保持 Word2Ph 与 ZeroBert PhoneSpans 对齐，
                    // 避免经过 EnglishG2P / JapaneseG2P 拼读字母或插入多余的跨语种 SP 停顿。
                    var nativeResult = _chineseG2P.Process(textSeg.Text, priorityMode);
                    if (nativeResult.Phones.Count == 0) continue;

                    PhoneLanguage nativePhoneLang = ResolveNativePhoneLanguage(nativeResult.Phones, prevLang);

                    int startIdx = allPhones.Count;
                    allPhones.AddRange(nativeResult.Phones);
                    allWord2Ph.AddRange(nativeResult.Word2Ph);
                    for (int i = 0; i < nativeResult.Phones.Count; i++)
                    {
                        languageTags.Add(nativePhoneLang);
                    }
                    normalizedBuilder.Append(nativeResult.NormalizedText);

                    segmentList.Add(new LanguageSegment
                    {
                        Text = nativeResult.NormalizedText,
                        Language = nativePhoneLang,
                        StartPhoneIndex = startIdx,
                        PhoneCount = nativeResult.Phones.Count,
                        Word2Ph = nativeResult.Word2Ph,
                        PhoneSpans = nativeResult.PhoneSpans
                    });
                    continue;
                }

                // 2. 根据片段属性决定如何处理
                var subSegments = new List<(string segment, Language lang)>();

                if (textSeg.Language != null)
                {
                    // 强制指定了语言
                    Language l = Language.English; // 默认英文
                    string langCode = textSeg.Language.ToLowerInvariant();
                    if (IsJapaneseLanguageCode(langCode)) l = Language.Japanese;
                    else if (langCode == "zh" || langCode == "chs") l = Language.Chinese;
                    else if (langCode == "en") l = Language.English;

                    // 既然是强制指定的，直接添加，不再进行二次分割
                    subSegments.Add((textSeg.Text, l));
                }
                else
                {
                    // 普通文本：进行正常的语种分割（符号展开放到各语言 G2P 内，
                    // 避免中文语境里的 20% 被全局替换成英文 percent）。
                    string normalizedSeg = textSeg.Text;

                    // 确定该段落的语言倾向
                    Language? preference = null;
                    if (isExplicitJapanese) preference = Language.Japanese;
                    else if (isExplicitChinese) preference = Language.Chinese;
                    else if (isExplicitEnglish) preference = Language.English;

                    subSegments.AddRange(SplitByLanguage(normalizedSeg, preference));
                }

                // 3. 路由到具体 G2P
                for (int si = 0; si < subSegments.Count; si++)
                {
                    var (segment, lang) = subSegments[si];
                    if (string.IsNullOrWhiteSpace(segment)) continue;



                    G2PResult result;
                    PhoneLanguage phoneLang;

                    if (lang == Language.Chinese)
                    {
                        // 去掉跨语种边界处被归入中文段的纯空白，避免 ChineseG2P 在段首/段尾
                        // 产出多余 SP（中英间有空格/无空格应得到一致的音素序列，且不出现 SP SP）。
                        string chineseSegment = segment.Trim();
                        if (chineseSegment.Length == 0)
                        {
                            prevLang = Language.Chinese;
                            continue;
                        }
                        result = _chineseG2P.Process(chineseSegment, priorityMode);
                        phoneLang = PhoneLanguage.Chinese;
                        prevLang = Language.Chinese;
                    }
                    else if (lang == Language.English)
                    {
                        string trimmed = segment.Trim().Trim('\'');
                        bool letterInCjkContext = IsSingleLetterInCjkContext(subSegments, si, prevLang);
                        if (prevLang == Language.Chinese || prevLang == Language.Japanese)
                        {
                            if (!letterInCjkContext && ShouldInsertCrossLanguageSp(allPhones))
                            {
                                allPhones.Add("SP");
                                allWord2Ph.Add(1);
                                languageTags.Add(PhoneLanguage.Other);
                            }
                        }
                        result = letterInCjkContext
                            ? _englishG2P.ProcessSingleLetter(trimmed[0])
                            : _englishG2P.Process(segment, priorityMode, padShortInput: false);
                        phoneLang = PhoneLanguage.English;
                        prevLang = Language.English;
                    }
                    else if (lang == Language.Japanese)
                    {
                        if (_japaneseG2P == null)
                        {
                            Console.WriteLine($"[MixedG2P] Warning: Japanese processor missing. Falling back to Chinese for: '{segment}'");
                            result = _chineseG2P.Process(segment);
                            phoneLang = PhoneLanguage.Chinese;
                        }
                        else
                        {
                            if (prevLang.HasValue && prevLang != Language.Japanese && ShouldInsertCrossLanguageSp(allPhones))
                            {
                                allPhones.Add("SP");
                                allWord2Ph.Add(1);
                                languageTags.Add(PhoneLanguage.Other);
                            }
                            string japaneseSegment = segment.Trim();
                            if (japaneseSegment.Length == 0)
                            {
                                prevLang = Language.Japanese;
                                continue;
                            }
                            if (DebugMode)
                                Console.WriteLine($"[MixedG2P] Using Japanese processor for: '{japaneseSegment}'");
                            result = _japaneseG2P.Process(japaneseSegment, priorityMode);
                            phoneLang = PhoneLanguage.Japanese;
                        }
                        prevLang = Language.Japanese;
                    }
                    else if (lang == Language.Punctuation || lang == Language.Symbol)
                    {
                        // 映射常见标点（含跨语种合并的多字符标点簇）到静态音素表支持的符号
                        string mapped = MapPunctuationSegment(segment);

                        if (!string.IsNullOrEmpty(mapped) && Symbols.Punctuation.Contains(mapped))
                        {
                            allPhones.Add(mapped);
                            allWord2Ph.Add(1);
                            languageTags.Add(PhoneLanguage.Other);
                        }

                        normalizedBuilder.Append(segment);
                        continue;
                    }
                    else
                    {
                        normalizedBuilder.Append(segment);
                        continue;
                    }

                    int startIdx = allPhones.Count;
                    allPhones.AddRange(result.Phones);
                    allWord2Ph.AddRange(result.Word2Ph);
                    for (int i = 0; i < result.Phones.Count; i++)
                    {
                        languageTags.Add(phoneLang);
                    }
                    normalizedBuilder.Append(result.NormalizedText);

                    segmentList.Add(new LanguageSegment
                    {
                        Text = result.NormalizedText,
                        Language = phoneLang,
                        StartPhoneIndex = startIdx,
                        PhoneCount = result.Phones.Count,
                        Word2Ph = result.Word2Ph,
                        PhoneSpans = result.PhoneSpans
                    });
                }
            }

            // 添加尾部标点，防止模型截断最后一个音素
            if (allPhones.Count > 0 && !Symbols.Punctuation.Contains(allPhones.Last()))
            {
                allPhones.Add(".");
                allWord2Ph.Add(1);
                languageTags.Add(PhoneLanguage.Other);
                normalizedBuilder.Append("."); // 同步更新文本，确保与 Word2Ph 长度一致
            }

            // 检查音素数量是否足够 (太短的输入可能导致模型输出异常)
            const int MIN_PHONES = 6;
            int paddingCount = 0;
            if (padShortInput && allPhones.Count < MIN_PHONES)
            {
                if (DebugMode)
                    Console.WriteLine($"[MixedG2P] Warning: Input too short ({allPhones.Count} phonemes). Padding to {MIN_PHONES}.");
                while (allPhones.Count < MIN_PHONES)
                {
                    // 在句首添加 SP 作为 padding
                    allPhones.Insert(0, "SP");
                    allWord2Ph.Insert(0, 1);
                    languageTags.Insert(0, PhoneLanguage.Other);
                    normalizedBuilder.Insert(0, " "); // 同步更新文本，插入空格占据一个 Token 位置
                    paddingCount++;
                }

                // 更新所有片段的 startPhoneIndex（因为在开头插入了 padding）
                for (int i = 0; i < segmentList.Count; i++)
                {
                    var seg = segmentList[i];
                    seg.StartPhoneIndex += paddingCount;
                    segmentList[i] = seg;
                }
            }

            return new G2PResult
            {
                NormalizedText = normalizedBuilder.ToString(),
                Phones = allPhones,
                PhoneIds = Symbols.GetIds(allPhones),
                Word2Ph = allWord2Ph.ToArray(),
                LanguageTags = languageTags.ToArray(),
                Segments = segmentList
            };
        }

        internal enum Language { Chinese, English, Japanese, Han, Numeric, Punctuation, Symbol, Other }

        internal static string MapPunctuationSegment(string segment)
        {
            if (string.IsNullOrEmpty(segment)) return "";

            var filtered = new StringBuilder(segment.Length);
            foreach (char c in segment)
            {
                if (IsPunctuationWrapper(c)) continue;
                filtered.Append(c);
            }

            string s = filtered.ToString();
            if (s.Length == 0) return "";

            // 三个及以上句点或重复省略号归一为单个省略号；两个句点不误判为省略号。
            if (s.All(c => c == '…')) return "…";
            if (s.All(c => c == '.')) return s.Length >= 3 ? "…" : ".";

            // 重复破折号映射为逗号停顿（主音素表不含 —）。
            if (s.All(IsDashLike)) return ",";

            // 混合/重复标点簇按优先级取一个音素：? > ! > … > . > ,
            if (s.IndexOfAny(new[] { '?', '？' }) >= 0) return "?";
            if (s.IndexOfAny(new[] { '!', '！' }) >= 0) return "!";
            if (s.Contains('…')) return "…";
            if (s.IndexOfAny(new[] { '.', '。' }) >= 0) return ".";
            if (s.IndexOfAny(new[] { ',', '，', '、', '；', '：', ';', ':' }) >= 0) return ",";
            return "";
        }

        private static bool IsPunctuationWrapper(char c)
        {
            return c is '《' or '》' or '【' or '】' or '（' or '）' or '(' or ')' or '[' or ']'
                or '"' or '\'' or '“' or '”' or '‘' or '’' or '「' or '」' or '『' or '』';
        }

        private static bool IsDashLike(char c)
        {
            return c is '—' or '–' or '-' or '_' or '〜' or '～' or '－';
        }

        private static PhoneLanguage ResolveNativePhoneLanguage(IReadOnlyList<string> phones, Language? prevLang)
        {
            bool hasChineseTone = false;
            bool hasArpabet = false;
            foreach (var p in phones)
            {
                if (string.IsNullOrEmpty(p) || p == "SP" || p == "SP2" || p == "SP3" || p == "UNK") continue;
                char last = p[^1];
                if (char.IsAsciiLetterLower(p[0]) && last >= '1' && last <= '5')
                {
                    hasChineseTone = true;
                }
                else if (p is not ("E1" or "E2" or "E3" or "E4" or "E5") &&
                         p.All(c => char.IsAsciiLetterUpper(c) || (c >= '0' && c <= '2')))
                {
                    hasArpabet = true;
                }
            }

            if (hasChineseTone) return PhoneLanguage.Chinese;
            if (hasArpabet) return PhoneLanguage.English;
            if (prevLang == Language.English) return PhoneLanguage.English;
            if (prevLang == Language.Japanese) return PhoneLanguage.Japanese;
            return PhoneLanguage.Chinese;
        }

        private static bool ShouldInsertCrossLanguageSp(List<string> allPhones)
        {
            if (allPhones.Count == 0) return false;
            string last = allPhones[^1];
            return last != "SP" && !Symbols.Punctuation.Contains(last);
        }

        private static bool IsJapaneseLanguageCode(string? langCode)
        {
            if (string.IsNullOrEmpty(langCode)) return false;
            var code = langCode.ToLowerInvariant();
            return code == "jp" || code == "ja" || code == "jpn" || code == "japanese";
        }

        private bool ContainsJapaneseKana(string text)
        {
            foreach (char c in text)
            {
                if (c >= 0x3040 && c <= 0x309F) return true;
                if (c >= 0x30A0 && c <= 0x30FF) return true;
                if (c >= 0x31F0 && c <= 0x31FF) return true;
            }
            return false;
        }

        private static bool ContainsHiragana(string text)
        {
            foreach (char c in text)
            {
                if (c >= 0x3040 && c <= 0x309F) return true;
            }
            return false;
        }

        private static bool ContainsKatakana(string text)
        {
            foreach (char c in text)
            {
                if ((c >= 0x30A0 && c <= 0x30FF) || (c >= 0x31F0 && c <= 0x31FF)) return true;
            }
            return false;
        }

        // 中文语气/结构助词、常见代词虚词与高频简体专用汉字：
        // 这些字紧邻片假名时通常是中文句子成分（如“吃ラーメン吧”“喜欢アニメ的”），不应被归为日语汉字复合词。
        private static readonly HashSet<char> ChineseContextMarkers = new()
        {
            // 中文语气/结构助词、高频虚词与代词
            '吧', '的', '了', '吗', '呢', '啊', '呀', '哇', '嘛', '哦', '啦', '呗', '哟', '么',
            '们', '这', '那', '哪', '谁', '啥', '咱', '您', '个', '把', '被', '给', '让', '跟',
            '很', '挺', '真', '就', '才', '都', '也', '还', '没', '别', '着', '过', '和', '与',
            '并', '却', '但', '只',
            // 高频简体专用字（日语常用汉字使用不同字形）
            '东', '车', '电', '风', '飞', '书', '长', '头', '买', '卖', '读', '写', '听', '见',
            '觉', '认', '请', '谢', '欢', '爱', '热', '开', '关', '点', '发', '动', '对', '说',
            '时', '会', '为', '从', '进', '来', '里', '后', '门', '问', '间', '国', '图', '团',
            '园', '场', '块', '报', '饭', '馆', '饿', '鱼', '鸟', '马', '龙', '话', '语', '课',
            '计', '证', '识', '词', '试', '该', '变', '记', '讲', '许', '华', '单', '卫', '厂',
            '厅', '历', '压', '双', '叶', '号', '员', '响', '严', '圆', '圣', '坏', '坚', '执',
            '扩', '扫', '扬', '拥', '拦', '拨', '择', '挡', '挥', '损', '换', '据', '摄', '摆',
            '摊', '网', '线', '级', '红', '经', '结', '统', '续', '维', '练', '织', '组', '细',
            '终', '绝', '约', '纪', '纸', '钱', '钟', '铁', '银', '镜'
        };

        private static bool ContainsChineseContextMarker(string text)
        {
            foreach (char c in text)
            {
                if (ChineseContextMarkers.Contains(c)) return true;
            }
            return false;
        }

        private static bool IsLikelyJapaneseKanjiKatakanaCompound(string hanText)
        {
            if (hanText.Length < 1 || hanText.Length > 2) return false;
            return !ContainsChineseContextMarker(hanText);
        }

        private static bool IsSingleAsciiLetter(string segment)
        {
            string trimmed = segment.Trim().Trim('\'');
            return trimmed.Length == 1 && char.IsAsciiLetter(trimmed[0]);
        }

        /// <summary>
        /// 判断单个英文字母是否处于中/日文语境中（如 A座、维生素C、我买了B、A、C三个）。
        /// 会跨越标点、符号、空白以及其他单字母片段查找相邻的中文或日文片段。
        /// </summary>
        internal static bool IsSingleLetterInCjkContext(
            List<(string segment, Language lang)> subSegments,
            int index,
            Language? prevLang)
        {
            if (index < 0 || index >= subSegments.Count) return false;
            var (segment, lang) = subSegments[index];
            if (lang != Language.English || !IsSingleAsciiLetter(segment)) return false;

            // 向前扫描：跳过标点、符号、纯空白以及其他单字母英文片段
            bool reachedStart = true;
            for (int j = index - 1; j >= 0; j--)
            {
                var (segText, segLang) = subSegments[j];
                if (segLang == Language.Chinese || segLang == Language.Japanese)
                    return true;
                if (segLang == Language.Punctuation || segLang == Language.Symbol || string.IsNullOrWhiteSpace(segText))
                    continue;
                if (segLang == Language.English && IsSingleAsciiLetter(segText))
                    continue;
                reachedStart = false;
                break;
            }

            if (reachedStart && (prevLang == Language.Chinese || prevLang == Language.Japanese))
                return true;

            // 向后扫描：跳过标点、符号、纯空白以及其他单字母英文片段
            for (int j = index + 1; j < subSegments.Count; j++)
            {
                var (segText, segLang) = subSegments[j];
                if (segLang == Language.Chinese || segLang == Language.Japanese)
                    return true;
                if (segLang == Language.Punctuation || segLang == Language.Symbol || string.IsNullOrWhiteSpace(segText))
                    continue;
                if (segLang == Language.English && IsSingleAsciiLetter(segText))
                    continue;
                break;
            }

            return false;
        }

        private static bool IsNonTerminalPunctuation(string text)
        {
            if (string.IsNullOrEmpty(text)) return false;
            foreach (char c in text)
            {
                if (c != '，' && c != '、' && c != '；' && c != '：' && c != ',' && c != ';' && c != ':' && c != '〜')
                    return false;
            }
            return true;
        }

        private static bool IsJapaneseContextBracket(string text)
        {
            if (string.IsNullOrEmpty(text)) return false;
            foreach (char c in text)
            {
                if (c != '（' && c != '）' && c != '(' && c != ')' &&
                    c != '【' && c != '】' && c != '[' && c != ']')
                    return false;
            }
            return true;
        }

        private static bool IsContentLanguage(Language lang) =>
            lang == Language.Chinese || lang == Language.English || lang == Language.Japanese;

        private static bool IsDottedEnglishAbbreviationPair(string prevText, string nextText)
        {
            string p = prevText.Trim();
            string n = nextText.Trim();
            if (p.Length != 1 || n.Length != 1) return false;
            char a = char.ToLowerInvariant(p[0]);
            char b = char.ToLowerInvariant(n[0]);
            return (a == 'a' && b == 'm') ||
                   (a == 'p' && b == 'm') ||
                   (a == 'e' && b == 'g') ||
                   (a == 'i' && b == 'e');
        }

        private static bool IsJapaneseClauseAnchor(string text)
        {
            // 平假名或已消歧为日文的汉字片段（不含片假名）可作为日文子句上下文锚点；
            // 纯片假名借词（如“ラーメン”）不跨标点将中文子句拉向日文。
            return ContainsHiragana(text) || !ContainsKatakana(text);
        }

        private static bool HasExtendedJapaneseContext(List<(string text, Language lang)> segments, int index)
        {
            // 中文语境标记保护：包含高频中文助词或简体专用字的片段不跨标点/空格归入日文
            if (ContainsChineseContextMarker(segments[index].text))
                return false;

            // 向前跨非句末标点、括号、空格、中性英文/数字查找平假名或已解析的日文汉字
            for (int j = index - 1; j >= 0; j--)
            {
                var s = segments[j];
                if (s.lang == Language.Japanese)
                {
                    if (IsJapaneseClauseAnchor(s.text))
                        return true;
                    break;
                }
                if (s.lang == Language.Punctuation && IsNonTerminalPunctuation(s.text))
                    continue;
                if (s.lang == Language.Symbol && IsJapaneseContextBracket(s.text))
                    continue;
                if (s.lang == Language.Other && string.IsNullOrWhiteSpace(s.text))
                    continue;
                if (s.lang == Language.English || s.lang == Language.Numeric)
                    continue;
                break;
            }

            // 向后跨非句末标点、括号、空格、中性英文/数字以及无中文标记的未解析汉字查找平假名
            for (int j = index + 1; j < segments.Count; j++)
            {
                var s = segments[j];
                if (s.lang == Language.Japanese)
                {
                    if (IsJapaneseClauseAnchor(s.text))
                        return true;
                    break;
                }
                if (s.lang == Language.Han && !ContainsChineseContextMarker(s.text))
                    continue;
                if (s.lang == Language.Punctuation && IsNonTerminalPunctuation(s.text))
                    continue;
                if (s.lang == Language.Symbol && IsJapaneseContextBracket(s.text))
                    continue;
                if (s.lang == Language.Other && string.IsNullOrWhiteSpace(s.text))
                    continue;
                if (s.lang == Language.English || s.lang == Language.Numeric)
                    continue;
                break;
            }

            return false;
        }

        internal List<(string segment, Language lang)> SplitByLanguage(string text, Language? preference = null)
        {
            var result = new List<(string, Language)>();
            if (string.IsNullOrEmpty(text)) return result;

            // 1. 初步脚本识别
            var chars = new List<(char c, Language lang)>();
            for (int i = 0; i < text.Length; i++)
            {
                chars.Add((text[i], DetectCharLanguage(text, i)));
            }
            if (chars.Count == 0) return result;

            // 2. 识别汉字片段的归属；数字 + 常见单位合并为一个整体（3kg / 100km/h）
            var rawSegments = new List<(string text, Language lang)>();
            {
                StringBuilder sb = new StringBuilder();
                Language currentType = chars[0].lang;
                sb.Append(chars[0].c);
                for (int i = 1; i < chars.Count; i++)
                {
                    if (chars[i].lang == currentType)
                    {
                        sb.Append(chars[i].c);
                    }
                    else
                    {
                        rawSegments.Add((sb.ToString(), currentType));
                        sb.Clear();
                        currentType = chars[i].lang;
                        sb.Append(chars[i].c);
                    }
                }
                rawSegments.Add((sb.ToString(), currentType));
                rawSegments = MergeNumericUnits(rawSegments);
            }
            var segments = rawSegments;

            // 3. 上下文修正（两阶段路由）
            // Pass 1: 先完成所有 Language.Han 的语种消歧，避免句首数字在汉字消歧前误计入中文权重
            for (int i = 0; i < segments.Count; i++)
            {
                var seg = segments[i];
                if (seg.lang != Language.Han) continue;

                Language detected = Language.Chinese; // 默认中文
                if (preference == Language.Japanese && _allowedLanguages.Contains(Language.Japanese))
                {
                    detected = Language.Japanese;
                }
                else if (!_allowedLanguages.Contains(Language.Chinese) && _allowedLanguages.Contains(Language.Japanese))
                {
                    // 未允许中文但允许日文时，汉字归属为日文汉字
                    detected = Language.Japanese;
                }
                else if (_allowedLanguages.Contains(Language.Japanese))
                {
                    // 判定是否具备明确的日文语法上下文
                    bool hasJaContext = false;

                    // 1. 如果前面紧邻日文假名片段
                    if (i > 0 && segments[i - 1].lang == Language.Japanese)
                    {
                        var prev = segments[i - 1].text;
                        if (ContainsHiragana(prev))
                        {
                            hasJaContext = true;
                        }
                        else if (ContainsKatakana(prev) && IsLikelyJapaneseKanjiKatakanaCompound(seg.text))
                        {
                            hasJaContext = true;
                        }
                        else if (seg.text.Length <= 2 && i > 1 && segments[i - 2].lang == Language.Japanese && ContainsHiragana(segments[i - 2].text))
                        {
                            hasJaContext = true;
                        }
                    }

                    // 2. 如果后面紧邻日文假名片段
                    if (!hasJaContext && i + 1 < segments.Count && segments[i + 1].lang == Language.Japanese)
                    {
                        var next = segments[i + 1].text;
                        if (ContainsHiragana(next))
                        {
                            hasJaContext = true;
                        }
                        else if (ContainsKatakana(next) && IsLikelyJapaneseKanjiKatakanaCompound(seg.text))
                        {
                            hasJaContext = true;
                        }
                        else if (seg.text.Length <= 2 && i + 2 < segments.Count && segments[i + 2].lang == Language.Japanese && ContainsHiragana(segments[i + 2].text))
                        {
                            hasJaContext = true;
                        }
                    }

                    // 3. 跨非句末标点、空格与中性英文/数字查找日文平假名或已消歧日文汉字上下文
                    if (!hasJaContext)
                    {
                        hasJaContext = HasExtendedJapaneseContext(segments, i);
                    }

                    detected = hasJaContext ? Language.Japanese : Language.Chinese;
                }
                segments[i] = (seg.text, detected);
            }

            // Pass 2: 基于已消歧的汉字结果计算一次主体语言，再解析 Numeric 与 Other
            int zhCount = 0, enCount = 0, jaCount = 0;
            foreach (var s in segments)
            {
                if (s.lang == Language.Chinese && _allowedLanguages.Contains(Language.Chinese))
                    zhCount += s.text.Length * 3;
                else if (s.lang == Language.English && _allowedLanguages.Contains(Language.English))
                    enCount += s.text.Where(c => !char.IsWhiteSpace(c)).Count();
                else if (s.lang == Language.Japanese && _allowedLanguages.Contains(Language.Japanese))
                    jaCount += s.text.Length * 3;
            }

            Language dominantLang;
            if (preference.HasValue && _allowedLanguages.Contains(preference.Value))
                dominantLang = preference.Value;
            else if (jaCount > 0 && jaCount >= zhCount && jaCount >= enCount)
                dominantLang = Language.Japanese;
            else if (zhCount >= enCount && zhCount > 0)
                dominantLang = Language.Chinese;
            else if (enCount > 0)
                dominantLang = Language.English;
            else
                dominantLang = _allowedLanguages.Contains(Language.English) ? Language.English : _allowedLanguages.First();

            for (int i = 0; i < segments.Count; i++)
            {
                var seg = segments[i];
                if (seg.lang != Language.Numeric && seg.lang != Language.Other) continue;

                Language context;

                if (seg.lang == Language.Numeric)
                {
                    bool hasCurrencyPrefix = false;
                    bool hasYenCurrency = seg.text.Contains('¥') || seg.text.Contains('￥');
                    if (i > 0)
                    {
                        string prevText = segments[i - 1].text.Trim();
                        if ((prevText == "$" || prevText == "£" || prevText == "€") && _allowedLanguages.Contains(Language.English))
                            hasCurrencyPrefix = true;
                        if (prevText == "¥" || prevText == "￥")
                            hasYenCurrency = true;
                    }
                    if (hasCurrencyPrefix)
                        context = Language.English;
                    else if (hasYenCurrency && dominantLang == Language.Japanese && _allowedLanguages.Contains(Language.Japanese))
                        context = Language.Japanese;
                    else if (hasYenCurrency && _allowedLanguages.Contains(Language.Chinese))
                        context = Language.Chinese;
                    else if (hasYenCurrency && _allowedLanguages.Contains(Language.Japanese))
                        context = Language.Japanese;
                    else
                        context = dominantLang;
                }
                else
                {
                    // Other (空格/符号)
                    context = Language.Other;
                    Language? prevLangCandidate = null, nextLangCandidate = null;

                    for (int j = i - 1, skipped = 0; j >= 0 && skipped < 2; j--)
                    {
                        var l = segments[j].lang;
                        if (_allowedLanguages.Contains(l)) { prevLangCandidate = l; break; }
                        skipped++;
                    }

                    for (int j = i + 1, skipped = 0; j < segments.Count && skipped < 2; j++)
                    {
                        var l = segments[j].lang;
                        if (_allowedLanguages.Contains(l)) { nextLangCandidate = l; break; }
                        skipped++;
                    }

                    if (prevLangCandidate.HasValue && nextLangCandidate.HasValue)
                        context = (prevLangCandidate == nextLangCandidate) ? prevLangCandidate.Value : dominantLang;
                    else if (prevLangCandidate.HasValue)
                        context = prevLangCandidate.Value;
                    else if (nextLangCandidate.HasValue)
                        context = nextLangCandidate.Value;
                    else
                        context = dominantLang;
                }
                segments[i] = (seg.text, context);
            }

            // Pass 3: 同语种标点与符号吸收，避免单语种句子在逗号、句号、括号等处被碎片化；
            // 仅在跨语种边界、句首异语种边界或纯标点文本中保留独立 Punctuation/Symbol。
            bool[] isSingleLetterCjk = new bool[segments.Count];
            for (int i = 0; i < segments.Count; i++)
            {
                if (segments[i].lang == Language.English && IsSingleAsciiLetter(segments[i].text))
                {
                    isSingleLetterCjk[i] = IsSingleLetterInCjkContext(segments, i, null);
                }
            }

            for (int i = 0; i < segments.Count; i++)
            {
                var seg = segments[i];
                if (seg.lang != Language.Punctuation && seg.lang != Language.Symbol)
                    continue;

                int prevContentIdx = -1;
                for (int j = i - 1; j >= 0; j--)
                {
                    if (IsContentLanguage(segments[j].lang) && !string.IsNullOrWhiteSpace(segments[j].text))
                    {
                        prevContentIdx = j;
                        break;
                    }
                }

                int nextContentIdx = -1;
                for (int j = i + 1; j < segments.Count; j++)
                {
                    if (IsContentLanguage(segments[j].lang) && !string.IsNullOrWhiteSpace(segments[j].text))
                    {
                        nextContentIdx = j;
                        break;
                    }
                }

                if (prevContentIdx < 0 && nextContentIdx < 0)
                {
                    // 纯标点/符号文本：保持独立
                    continue;
                }

                if (prevContentIdx >= 0 && nextContentIdx >= 0)
                {
                    Language prevContentLang = segments[prevContentIdx].lang;
                    Language nextContentLang = segments[nextContentIdx].lang;
                    if (prevContentLang != nextContentLang)
                    {
                        // 跨语种边界标点/符号：保持独立
                        continue;
                    }

                    // 保护 CJK 语境下的单字母列表（如“我买了B、A、C三个”），但允许英文点号缩写（如 a.m. / p.m. / e.g. / i.e.）
                    if (prevContentLang == Language.English &&
                        (isSingleLetterCjk[prevContentIdx] || isSingleLetterCjk[nextContentIdx]) &&
                        !(seg.text == "." && IsDottedEnglishAbbreviationPair(segments[prevContentIdx].text, segments[nextContentIdx].text)))
                    {
                        continue;
                    }

                    segments[i] = (seg.text, prevContentLang);
                }
                else if (prevContentIdx >= 0)
                {
                    Language prevContentLang = segments[prevContentIdx].lang;
                    if (prevContentLang == Language.English && isSingleLetterCjk[prevContentIdx])
                    {
                        continue;
                    }
                    segments[i] = (seg.text, prevContentLang);
                }
                else // nextContentIdx >= 0
                {
                    Language nextContentLang = segments[nextContentIdx].lang;
                    if (nextContentLang != dominantLang)
                    {
                        // 句首标点/符号位于异语种片段之前：保持独立
                        continue;
                    }
                    if (nextContentLang == Language.English && isSingleLetterCjk[nextContentIdx])
                    {
                        continue;
                    }
                    segments[i] = (seg.text, nextContentLang);
                }
            }

            // 4. 合并相同语言的相邻片段
            if (segments.Count == 0) return result;

            string currentText = segments[0].text;
            Language currentLang = segments[0].lang;

            for (int i = 1; i < segments.Count; i++)
            {
                if (segments[i].lang == currentLang)
                {
                    currentText += segments[i].text;
                }
                else
                {
                    result.Add((currentText, currentLang));
                    currentText = segments[i].text;
                    currentLang = segments[i].lang;
                }
            }
            result.Add((currentText, currentLang));

            // 5. 语言限制校验
            var detectedLangs = result
                .Select(r => r.Item2)
                .Where(l => l == Language.Chinese || l == Language.English || l == Language.Japanese)
                .Distinct()
                .ToList();

            if (detectedLangs.Count > 2)
            {
                throw new TtsValidationException($"Input text contains too many languages ({string.Join(", ", detectedLangs)}). Maximum 2 languages are allowed.");
            }

            bool isExplicitJapanese = preference == Language.Japanese;
            bool isExplicitChinese = preference == Language.Chinese;
            bool isExplicitEnglish = preference == Language.English;

            foreach (var l in detectedLangs)
            {
                if (!_allowedLanguages.Contains(l))
                {
                    // === 豁免逻辑 ===
                    // 如果语种是显式指定的 (通过 explicitLanguage 参数)，则允许处理
                    bool isExplicit = (l == Language.Japanese && isExplicitJapanese) ||
                                     (l == Language.Chinese && isExplicitChinese) ||
                                     (l == Language.English && isExplicitEnglish);

                    if (!isExplicit)
                    {
                        throw new TtsValidationException($"Language '{l}' is detected but not allowed in current configuration. Allowed: {string.Join(", ", _allowedLanguages)}");
                    }
                }
            }

            return result;
        }

        private static string NormalizeFullWidthAscii(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;
            var sb = new StringBuilder(text.Length);
            foreach (char c in text)
            {
                if (c >= 0xFF01 && c <= 0xFF5E) sb.Append((char)(c - 0xFEE0));
                else sb.Append(c);
            }
            return sb.ToString();
        }

        private static string SanitizeQuotes(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;
            var sb = new StringBuilder(text.Length);
            foreach (char c in text)
            {
                if (c == '“' || c == '”' || c == '「' || c == '」' || c == '『' || c == '』' || c == '"' || c == '«' || c == '»')
                    continue;
                if (c == '‘' || c == '’') sb.Append('\'');
                else sb.Append(c);
            }
            return sb.ToString();
        }

        private static readonly HashSet<string> NumericUnitSuffixes = new(StringComparer.OrdinalIgnoreCase)
        {
            "kg", "mg", "km", "cm", "mm", "ml", "mL", "L", "m",
            "GHz", "MHz", "Hz", "kW"
        };

        private static bool IsHorizontalWhitespace(string text)
        {
            if (string.IsNullOrEmpty(text)) return false;
            foreach (char c in text)
            {
                if (c != ' ' && c != '\t') return false;
            }
            return true;
        }

        private static bool IsNonHyphenRangeOtherSegment(string text)
        {
            int pos = 0;
            while (pos < text.Length && (text[pos] == ' ' || text[pos] == '\t')) pos++;
            if (pos >= text.Length) return false;
            char conn = text[pos];
            if (conn != '~' && conn != '～' && conn != '–') return false;
            pos++;
            while (pos < text.Length && (text[pos] == ' ' || text[pos] == '\t')) pos++;
            if (pos == text.Length) return true;
            if (text[pos] == '-' && pos + 1 == text.Length) return true;
            return false;
        }

        private static bool IsOptionalWsAndMinus(string text)
        {
            int pos = 0;
            while (pos < text.Length && (text[pos] == ' ' || text[pos] == '\t')) pos++;
            if (pos == text.Length) return true;
            return text[pos] == '-' && pos + 1 == text.Length;
        }

        private static bool TryMatchRangeConnector(
            List<(string text, Language lang)> segments,
            int startIndex,
            out string connectorText,
            out int nextNumericIndex)
        {
            connectorText = string.Empty;
            nextNumericIndex = -1;
            if (startIndex >= segments.Count) return false;

            var first = segments[startIndex];

            // 1. 紧凑连字符 10-20（不含两侧空格，避免把算术减法 "5 - 3 = 2" 当成范围）
            if (first.lang == Language.Other && first.text == "-" &&
                startIndex + 1 < segments.Count && segments[startIndex + 1].lang == Language.Numeric)
            {
                connectorText = "-";
                nextNumericIndex = startIndex + 1;
                return true;
            }

            // 2. ~ / ～ / –（允许两侧水平空白与右侧可选负号）
            if (first.lang == Language.Other && IsNonHyphenRangeOtherSegment(first.text) &&
                startIndex + 1 < segments.Count && segments[startIndex + 1].lang == Language.Numeric)
            {
                connectorText = first.text;
                nextNumericIndex = startIndex + 1;
                return true;
            }

            // 3. 破折号 —（Symbol，允许两侧可选水平空白与右侧可选负号）
            int idx = startIndex;
            var sb = new StringBuilder();
            if (idx < segments.Count && segments[idx].lang == Language.Other && IsHorizontalWhitespace(segments[idx].text))
            {
                sb.Append(segments[idx].text);
                idx++;
            }
            if (idx < segments.Count && segments[idx].lang == Language.Symbol && segments[idx].text == "—")
            {
                sb.Append(segments[idx].text);
                idx++;
                if (idx < segments.Count && segments[idx].lang == Language.Other && IsOptionalWsAndMinus(segments[idx].text))
                {
                    sb.Append(segments[idx].text);
                    idx++;
                }
                if (idx < segments.Count && segments[idx].lang == Language.Numeric)
                {
                    connectorText = sb.ToString();
                    nextNumericIndex = idx;
                    return true;
                }
            }

            return false;
        }

        private static List<(string text, Language lang)> MergeNumericUnits(List<(string text, Language lang)> segments)
        {
            var merged = new List<(string text, Language lang)>(segments.Count);
            for (int i = 0; i < segments.Count; i++)
            {
                var seg = segments[i];
                if (seg.lang == Language.Numeric)
                {
                    while (i + 1 < segments.Count)
                    {
                        // 0. 数值范围连接符：10—20 / 10~20 / 10～20 / 10–20 / 10-20
                        if (TryMatchRangeConnector(segments, i + 1, out string connText, out int nextNumIdx))
                        {
                            seg = (seg.text + connText + segments[nextNumIdx].text, Language.Numeric);
                            i = nextNumIdx;
                            continue;
                        }

                        // 允许数字与英文单位之间存在可选水平空白（如 100 km/h、5 kg）
                        int unitIdx = i + 1;
                        string wsPrefix = string.Empty;
                        if (segments[unitIdx].lang == Language.Other && IsHorizontalWhitespace(segments[unitIdx].text))
                        {
                            wsPrefix = segments[unitIdx].text;
                            unitIdx++;
                        }

                        // 1. 100km/h / 100 km/h（必须先于 NumericUnitSuffixes，避免 km 抢先匹配）
                        if (unitIdx + 2 < segments.Count &&
                            segments[unitIdx].lang == Language.English &&
                            segments[unitIdx].text.Equals("km", StringComparison.OrdinalIgnoreCase) &&
                            segments[unitIdx + 1].text == "/" &&
                            segments[unitIdx + 2].lang == Language.English &&
                            segments[unitIdx + 2].text.Equals("h", StringComparison.OrdinalIgnoreCase))
                        {
                            seg = (seg.text + wsPrefix + segments[unitIdx].text + "/" + segments[unitIdx + 2].text, Language.Numeric);
                            i = unitIdx + 2;
                            continue;
                        }

                        // 2. 25°C / 25 °C / 77°F / 77 °F
                        if (i + 2 < segments.Count &&
                            segments[i + 1].lang == Language.Other &&
                            segments[i + 1].text.TrimStart(' ', '\t') == "°" &&
                            segments[i + 2].lang == Language.English &&
                            (segments[i + 2].text.Equals("C", StringComparison.OrdinalIgnoreCase) ||
                             segments[i + 2].text.Equals("F", StringComparison.OrdinalIgnoreCase)))
                        {
                            seg = (seg.text + segments[i + 1].text + segments[i + 2].text, Language.Numeric);
                            i += 2;
                            continue;
                        }

                        // 3. 25℃ / 25 ℃ / 77℉ / 77 ℉
                        if (segments[i + 1].lang == Language.Other && segments[i + 1].text.Length > 0)
                        {
                            string otherText = segments[i + 1].text;
                            int nonWsIdx = 0;
                            while (nonWsIdx < otherText.Length && (otherText[nonWsIdx] == ' ' || otherText[nonWsIdx] == '\t'))
                                nonWsIdx++;
                            if (nonWsIdx < otherText.Length && (otherText[nonWsIdx] == '℃' || otherText[nonWsIdx] == '℉'))
                            {
                                seg = (seg.text + otherText.Substring(0, nonWsIdx + 1), Language.Numeric);
                                if (nonWsIdx + 1 == otherText.Length)
                                {
                                    i++;
                                    continue;
                                }
                                segments[i + 1] = (otherText.Substring(nonWsIdx + 1), Language.Other);
                                break;
                            }
                        }

                        // 4. 3kg / 5 kg / 100km / 5mL / 2.4GHz / 5kW
                        if (unitIdx < segments.Count &&
                            segments[unitIdx].lang == Language.English &&
                            NumericUnitSuffixes.Contains(segments[unitIdx].text))
                        {
                            seg = (seg.text + wsPrefix + segments[unitIdx].text, Language.Numeric);
                            i = unitIdx;
                            continue;
                        }
                        break;
                    }
                }
                merged.Add(seg);
            }
            return merged;
        }

        private static bool IsThousandsGroupingComma(string text, int index)
        {
            // 逗号后必须紧跟恰好 3 位 ASCII 数字（不能是 4 位及以上）
            if (index <= 0 || index + 3 >= text.Length) return false;
            if (!char.IsAsciiDigit(text[index + 1]) ||
                !char.IsAsciiDigit(text[index + 2]) ||
                !char.IsAsciiDigit(text[index + 3]))
                return false;
            if (index + 4 < text.Length && char.IsAsciiDigit(text[index + 4]))
                return false;

            // 向左校验各千分位分组：首组 1~3 位数字，后续各组必须恰好 3 位数字
            int cur = index;
            while (true)
            {
                int left = cur;
                while (left > 0 && char.IsAsciiDigit(text[left - 1]))
                    left--;

                int digitCount = cur - left;
                if (digitCount < 1 || digitCount > 3)
                    return false;

                // 若当前数字组前紧邻 "<digit>,"，则当前组属于中间分组，必须恰好 3 位并继续向左校验
                if (left >= 2 && text[left - 1] == ',' && char.IsAsciiDigit(text[left - 2]))
                {
                    if (digitCount != 3)
                        return false;
                    cur = left - 1;
                    continue;
                }

                return true;
            }
        }

        private Language DetectCharLanguage(string text, int index)
        {
            char c = text[index];
            if ((c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF) ||
                (c >= 0x31F0 && c <= 0x31FF) || c == 0x30FC || c == 0x3005)
                return Language.Japanese;

            if ((c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF))
                return Language.Han;

            if (c == '.')
            {
                bool isDigitBefore = index > 0 && char.IsAsciiDigit(text[index - 1]);
                bool isDigitAfter = index < text.Length - 1 && char.IsAsciiDigit(text[index + 1]);
                if (isDigitBefore && isDigitAfter)
                    return Language.Numeric;
            }

            if (c == ',' && IsThousandsGroupingComma(text, index))
                return Language.Numeric;

            if (char.IsDigit(c) || c == '￥' || c == '¥') return Language.Numeric;
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return Language.English;
            if (c == '$' || c == '£' || c == '€' || c == '@' || c == '&') return Language.English;

            if (c == '〜' || c == ':' || c == ';')
                return Language.Punctuation;

            string s = c.ToString();
            if (Symbols.Punctuation.Contains(s))
            {
                // 区分“呼吸/停顿”标点和“结构”标点
                if ("，。！？；：, . ! ? ; : 、…".Contains(s)) return Language.Punctuation;
                return Language.Symbol;
            }

            return Language.Other;
        }
    }
}

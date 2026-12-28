using System.Linq;

namespace AstraTTS.Core.Frontend.TextNorm
{
    /// <summary>
    /// 语言检测和文本预处理工具
    /// </summary>
    public static class LanguageDetector
    {
        /// <summary>
        /// 语言模式
        /// </summary>
        public enum LanguageMode
        {
            Chinese,  // 纯中文
            English,  // 纯英文
            Mixed,    // 中英混合
            Japanese  // 包含日语假名
        }

        /// <summary>
        /// 检测文本的语言模式
        /// </summary>
        public static LanguageMode DetectMode(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return LanguageMode.English;

            bool hasChinese = false;
            bool hasEnglish = false;
            bool hasJapanese = false;

            foreach (char c in text)
            {
                // 日语平假名 (U+3040-U+309F)
                if (c >= 0x3040 && c <= 0x309F)
                {
                    hasJapanese = true;
                }
                // 日语片假名 (U+30A0-U+30FF)
                else if (c >= 0x30A0 && c <= 0x30FF)
                {
                    hasJapanese = true;
                }
                // 中文字符 (CJK Unified Ideographs + Extension A)
                else if ((c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF))
                {
                    hasChinese = true;
                }
                // 英文字母
                else if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))
                {
                    hasEnglish = true;
                }
                // 其他字符（数字、标点等）不参与判断
            }

            // 日语优先级最高（包含假名即视为日语）
            if (hasJapanese) return LanguageMode.Japanese;

            if (hasChinese && hasEnglish) return LanguageMode.Mixed;
            if (hasChinese && !hasEnglish) return LanguageMode.Chinese;
            if (hasEnglish && !hasChinese) return LanguageMode.English;

            // 既没中文也没英文（纯数字/标点），默认英文模式
            return LanguageMode.English;
        }

        /// <summary>
        /// 将全角标点转换为半角标点
        /// </summary>
        public static string NormalizePunctuation(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;

            return text
                .Replace('\uFF0C', ',')  // \uFF0C = \uFF0C
                .Replace('\u3002', '.')  // \u3002 = \u3002
                .Replace('\uFF01', '!')  // \uFF01 = \uFF01
                .Replace('\uFF1F', '?')  // \uFF1F = \uFF1F
                .Replace('\uFF1A', ':')  // \uFF1A = \uFF1A
                .Replace('\uFF1B', ';')  // \uFF1B = \uFF1B
                .Replace('\u201C', '"')  // \u201C = \u201C
                .Replace('\u201D', '"')  // \u201D = \u201D
                .Replace('\u2018', '\'')  // \u2018 = \u2018
                .Replace('\u2019', '\'')  // \u2019 = \u2019
                .Replace('\uFF08', '(')  // \uFF08 = \uFF08
                .Replace('\uFF09', ')')  // \uFF09 = \uFF09
                .Replace('\u3010', '[')  // \u3010 = \u3010
                .Replace('\u3011', ']'); // \u3011 = \u3011
        }

        private static readonly char[] TerminalSplitChars = { '。', '！', '？', '.', '!', '?', '…' };
        private static readonly char[] ClosingQuotesAndBrackets = { '"', '\'', '\u201D', '\u2019', '」', '』', ')', ']', '）', '】', '》', '〉' };
        private static readonly System.Collections.Generic.HashSet<string> KnownAbbreviations =
            new System.Collections.Generic.HashSet<string>(System.StringComparer.OrdinalIgnoreCase)
            {
                "Mr.", "Mrs.", "Dr.", "Prof.", "St.", "Co.", "Ltd."
            };

        private static bool IsDottedAbbreviationPair(char first, char second, out bool isTimeSuffix)
        {
            char a = char.ToLowerInvariant(first);
            char b = char.ToLowerInvariant(second);
            if ((a == 'a' && b == 'm') || (a == 'p' && b == 'm'))
            {
                isTimeSuffix = true;
                return true;
            }
            if ((a == 'e' && b == 'g') || (a == 'i' && b == 'e'))
            {
                isTimeSuffix = false;
                return true;
            }
            isTimeSuffix = false;
            return false;
        }

        private static bool IsNonSplittingPeriod(string text, int dotIndex)
        {
            // 1. 小数点逻辑：前后都是数字，不视为句号
            bool isDigitBefore = dotIndex > 0 && char.IsDigit(text[dotIndex - 1]);
            bool isDigitAfter = dotIndex < text.Length - 1 && char.IsDigit(text[dotIndex + 1]);
            if (isDigitBefore && isDigitAfter) return true;

            // 省略号（如 ...）仍按句末标点切分
            if (dotIndex + 1 < text.Length && text[dotIndex + 1] == '.') return false;

            // 2. 双点缩写内部点号：e.g. / i.e. / a.m. / p.m. 的第一个点号
            if (dotIndex >= 1 && dotIndex + 2 < text.Length && text[dotIndex + 2] == '.')
            {
                bool boundaryBefore = dotIndex - 1 == 0 || !char.IsLetterOrDigit(text[dotIndex - 2]);
                bool boundaryAfter = dotIndex + 3 == text.Length || !char.IsLetterOrDigit(text[dotIndex + 3]);
                if (boundaryBefore && boundaryAfter &&
                    IsDottedAbbreviationPair(text[dotIndex - 1], text[dotIndex + 1], out _))
                {
                    return true;
                }
            }

            // 3. 双点缩写末尾点号：e.g. / i.e. / a.m. / p.m. 的第二个点号
            if (dotIndex >= 3 && text[dotIndex - 2] == '.')
            {
                bool boundaryBefore = dotIndex - 3 == 0 || !char.IsLetterOrDigit(text[dotIndex - 4]);
                bool boundaryAfter = dotIndex + 1 == text.Length || !char.IsLetterOrDigit(text[dotIndex + 1]);
                if (boundaryBefore && boundaryAfter &&
                    IsDottedAbbreviationPair(text[dotIndex - 3], text[dotIndex - 1], out bool isTimeSuffix))
                {
                    if (!isTimeSuffix)
                    {
                        // e.g. / i.e. 不在末尾点号断句
                        return true;
                    }

                    // a.m. / p.m. 末尾点号若紧跟空白与大写英文字母（如 "10:30 p.m. He left early."），视为句末并断句；
                    // 否则（如 "10:30 a.m. today" / "10:30 p.m., then" / 句尾）不断句。
                    int next = dotIndex + 1;
                    bool sawSpace = false;
                    while (next < text.Length && (text[next] == ' ' || text[next] == '\t'))
                    {
                        sawSpace = true;
                        next++;
                    }
                    if (sawSpace && next < text.Length && char.IsAsciiLetterUpper(text[next]))
                    {
                        return false;
                    }
                    return true;
                }
            }

            // 4. 常见英文单点缩写：Mr. / Mrs. / Dr. / Prof. / St. / Co. / Ltd.
            int wordStart = dotIndex;
            while (wordStart > 0 && char.IsAsciiLetter(text[wordStart - 1]))
            {
                wordStart--;
            }
            if (wordStart < dotIndex && (wordStart == 0 || !char.IsLetterOrDigit(text[wordStart - 1])))
            {
                string candidate = text.Substring(wordStart, dotIndex - wordStart + 1);
                if (KnownAbbreviations.Contains(candidate))
                {
                    return true;
                }
            }

            return false;
        }

        /// <summary>
        /// 将长文本智能切分为句子列表，支持中英文标点及换行
        /// </summary>
        public static System.Collections.Generic.List<string> SplitSentences(string text)
        {
            var sentences = new System.Collections.Generic.List<string>();
            if (string.IsNullOrWhiteSpace(text)) return sentences;

            var sb = new System.Text.StringBuilder();
            bool inTag = false;

            for (int i = 0; i < text.Length; i++)
            {
                char c = text[i];

                // 追踪是否在标签内 {}
                if (c == '{') inTag = true;
                else if (c == '}') inTag = false;

                sb.Append(c);

                if (inTag) continue;

                if (c == '\n' || c == '\r')
                {
                    string s = sb.ToString().Trim();
                    if (!string.IsNullOrEmpty(s))
                    {
                        sentences.Add(s);
                    }
                    sb.Clear();
                    continue;
                }

                if (System.Array.IndexOf(TerminalSplitChars, c) >= 0)
                {
                    // 小数点与英文缩写/时间点号逻辑：非句末点号不触发断句
                    if (c == '.' && IsNonSplittingPeriod(text, i))
                    {
                        continue;
                    }

                    // 合并连续句末标点（如 ...、?!、……）
                    while (i + 1 < text.Length && System.Array.IndexOf(TerminalSplitChars, text[i + 1]) >= 0)
                    {
                        i++;
                        sb.Append(text[i]);
                    }

                    // 吸收紧随句末标点后的闭合引号/括号（如 ”、'、」、)、] 等）
                    while (i + 1 < text.Length && System.Array.IndexOf(ClosingQuotesAndBrackets, text[i + 1]) >= 0)
                    {
                        i++;
                        sb.Append(text[i]);
                    }

                    string s = sb.ToString().Trim();
                    if (!string.IsNullOrEmpty(s))
                    {
                        sentences.Add(s);
                    }
                    sb.Clear();
                }
            }

            string remaining = sb.ToString().Trim();
            if (!string.IsNullOrEmpty(remaining))
            {
                sentences.Add(remaining);
            }

            return sentences;
        }
    }
}

using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;
using AstraTTS.Core.Frontend.G2P.Common;

namespace AstraTTS.Core.Frontend.G2P.English
{
    public enum TextSegmentType { Normal, Native }

    public class TextSegment
    {
        public string Text { get; set; } = string.Empty;
        public string? Language { get; set; }
        public TextSegmentType Type { get; set; } = TextSegmentType.Normal;
    }

    /// <summary>
    /// 解析带标签的文本，识别白名单内的 {lang 内容} 语言切换及 {ni3}{hao3} / {n i3 h ao3} 原生音素块。
    /// </summary>
    public static class TaggedTextParser
    {
        // 单遍扫描非嵌套花括号块 {...}
        private static readonly Regex BraceBlockRegex = new Regex(@"\{([^{}]+)\}", RegexOptions.Compiled);
        // 匹配块内的语言标签前缀：2-3 位 ASCII 字母 + 空白 + 内容
        private static readonly Regex LanguageTagContentRegex = new Regex(@"^([a-zA-Z]{2,3})\s+(.+)$", RegexOptions.Compiled | RegexOptions.Singleline);
        // 匹配有效音素或拼音 token 的基本字符形态（ASCII 字母 + 可选 1-2 位数字，如 i01, ong4, AH0, ni3）
        private static readonly Regex AsciiTokenRegex = new Regex(@"^[a-zA-Z]+[0-9]{0,2}$", RegexOptions.Compiled);
        // 匹配有效的普通话拼音音节（不含声调）
        private static readonly Regex MandarinPinyinBaseRegex = new Regex(
            @"^(?:(?:zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?(?:a|o|e|i|u|v|ai|ei|ui|ao|ou|iu|ie|ve|er|an|en|in|un|vn|ang|eng|ing|ong|ia|iao|ian|iang|iong|ua|uo|uai|uan|uang|ue|van)|m|n|ng|hm|hng)$",
            RegexOptions.Compiled);

        /// <summary>
        /// 判断标签前缀是否为受支持的语言覆盖标签（不区分大小写）。
        /// </summary>
        public static bool IsSupportedLanguageTag(string? lang)
        {
            if (string.IsNullOrEmpty(lang)) return false;
            return lang.Equals("zh", StringComparison.OrdinalIgnoreCase)
                || lang.Equals("chs", StringComparison.OrdinalIgnoreCase)
                || lang.Equals("en", StringComparison.OrdinalIgnoreCase)
                || lang.Equals("ja", StringComparison.OrdinalIgnoreCase)
                || lang.Equals("jp", StringComparison.OrdinalIgnoreCase)
                || lang.Equals("jpn", StringComparison.OrdinalIgnoreCase);
        }

        public static List<TextSegment> Parse(string text)
        {
            var result = new List<TextSegment>();
            if (string.IsNullOrEmpty(text)) return result;

            int lastIdx = 0;
            var matches = BraceBlockRegex.Matches(text);

            foreach (Match match in matches)
            {
                string inner = match.Groups[1].Value;
                var langMatch = LanguageTagContentRegex.Match(inner);

                if (langMatch.Success && IsSupportedLanguageTag(langMatch.Groups[1].Value))
                {
                    string lang = langMatch.Groups[1].Value;
                    string content = langMatch.Groups[2].Value;

                    if (!string.IsNullOrWhiteSpace(content))
                    {
                        if (lang == "zh" && IsZhInitialPhonemeSequence(inner))
                        {
                            EmitNormalIfNeeded(text, lastIdx, match.Index, result);
                            result.Add(new TextSegment { Text = match.Value, Language = null, Type = TextSegmentType.Native });
                            lastIdx = match.Index + match.Length;
                            continue;
                        }

                        EmitNormalIfNeeded(text, lastIdx, match.Index, result);
                        result.Add(new TextSegment { Text = content, Language = lang, Type = TextSegmentType.Normal });
                        lastIdx = match.Index + match.Length;
                        continue;
                    }
                }

                if (IsNativePhonemeBlock(inner))
                {
                    EmitNormalIfNeeded(text, lastIdx, match.Index, result);
                    result.Add(new TextSegment { Text = match.Value, Language = null, Type = TextSegmentType.Native });
                    lastIdx = match.Index + match.Length;
                }
                // 任意非语言标签且非有效音素/拼音块的花括号文本保持为普通文本（不推进 lastIdx，与周围文本合并）
            }

            if (lastIdx < text.Length)
            {
                result.Add(new TextSegment { Text = text.Substring(lastIdx), Language = null, Type = TextSegmentType.Normal });
            }

            return result;
        }

        private static void EmitNormalIfNeeded(string text, int startIdx, int endIdx, List<TextSegment> result)
        {
            if (endIdx > startIdx)
            {
                result.Add(new TextSegment
                {
                    Text = text.Substring(startIdx, endIdx - startIdx),
                    Language = null,
                    Type = TextSegmentType.Normal
                });
            }
        }

        /// <summary>
        /// 消歧 {zh ong4}（小写 zh 声母后仅跟有效中文音素序列）与 {zh 5.3} / {zh 你好} 等语言覆盖标签。
        /// </summary>
        internal static bool IsZhInitialPhonemeSequence(string inner)
        {
            var tokens = inner.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (tokens.Length < 2 || tokens[0] != "zh")
                return false;

            // 紧随 zh 的第二个 token 必须是带声调(1-5)的中文韵母音素符号（如 ong4, i4, a1）
            if (!IsExactChineseTonedFinalSymbol(tokens[1]))
                return false;

            for (int i = 0; i < tokens.Length; i++)
            {
                if (!IsExactPhonemeSymbol(tokens[i]))
                    return false;
            }

            return true;
        }

        private static bool IsNativePhonemeBlock(string inner)
        {
            var tokens = inner.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (tokens.Length == 0)
                return false;

            foreach (var token in tokens)
            {
                if (!IsValidNativeToken(token))
                    return false;
            }

            return true;
        }

        private static bool IsValidNativeToken(string token)
        {
            if (string.IsNullOrEmpty(token) || token.Equals("UNK", StringComparison.OrdinalIgnoreCase))
                return false;

            if (!AsciiTokenRegex.IsMatch(token))
                return false;

            // 1. 精确命中静态音素表（如 zh, ch, sh, ong4, i3, SH, HH, AH0, SP 等）
            if (Symbols.Contains(token))
                return true;

            // 2. 大写回退命中 ARPAbet 音素表（如 hh -> HH, ah0 -> AH0, ow1 -> OW1）
            string upper = token.ToUpperInvariant();
            if (upper != "UNK" && Symbols.Contains(upper))
                return true;

            // 3. 带声调(1-5)的普通话拼音音节（如 ni3, hao3, zhong4, lv4）
            if (token.Length >= 2 && token[^1] >= '1' && token[^1] <= '5')
            {
                string basePinyin = token[..^1];
                if (MandarinPinyinBaseRegex.IsMatch(basePinyin))
                    return true;
            }

            return false;
        }

        private static bool IsExactPhonemeSymbol(string token)
        {
            if (string.IsNullOrEmpty(token) || token.Equals("UNK", StringComparison.OrdinalIgnoreCase))
                return false;

            return AsciiTokenRegex.IsMatch(token) && Symbols.Contains(token);
        }

        private static bool IsExactChineseTonedFinalSymbol(string token)
        {
            if (token.Length < 2)
                return false;

            char last = token[^1];
            return last >= '1' && last <= '5' && IsExactPhonemeSymbol(token);
        }
    }
}

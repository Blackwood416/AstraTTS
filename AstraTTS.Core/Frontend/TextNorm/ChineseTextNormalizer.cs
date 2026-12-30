using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace AstraTTS.Core.Frontend.TextNorm
{
    /// <summary>
    /// 中文文本正规化器：把数字、日期、时间、百分比、货币、单位、分数、范围、
    /// 电话/长数字、温度与常见数学符号转换为自然中文读法。
    /// 规则顺序很重要：结构化模式（日期/时间/电话/单位）必须先于通用整数/小数。
    /// </summary>
    public static class ChineseTextNormalizer
    {
        private static readonly string[] ChineseDigits = { "零", "一", "二", "三", "四", "五", "六", "七", "八", "九" };
        private static readonly string[] ChineseUnits = { "", "十", "百", "千" };
        private static readonly string[] ChineseBigUnits = { "", "万", "亿", "万亿" };

        private static readonly Dictionary<string, string> ChineseUnitMap = new(StringComparer.OrdinalIgnoreCase)
        {
            { "km/h", "公里每小时" },
            { "km²", "平方公里" },
            { "m²", "平方米" },
            { "㎡", "平方米" },
            { "cm", "厘米" },
            { "mm", "毫米" },
            { "km", "公里" },
            { "kg", "公斤" },
            { "mg", "毫克" },
            { "ml", "毫升" },
            { "GHz", "吉赫兹" },
            { "MHz", "兆赫兹" },
            { "Hz", "赫兹" },
            { "kW", "千瓦" },
        };

        // 常见量词：2 在这些词前读“两”而不是“二”（保持“月”在外，避免 2月 -> 两月）。
        private const string MeasureWords =
            "个|只|位|名|天|年|周|小时|分钟|秒|元|块|角|分|斤|公斤|克|米|公里|次|遍|本|张|台|辆|架|双|对|杯|瓶|碗|盘|件|套|条|根|支|把|间|家|所|座|层|楼|页|岁|点";
        private static readonly HashSet<string> MeasureWordSet = new(MeasureWords.Split('|'), StringComparer.Ordinal);
        // 中文单位/量词范围与负数豁免列表（多字单位置于单字前缀之前，含 月/日/号/万/亿/度 等）。
        private const string ChineseRangeUnitsPattern =
            "小时|分钟|公斤|公里|毫升|厘米|毫米|毫克|千克|千米|平方米|平方公里|兆赫兹|吉赫兹|赫兹|千瓦|" +
            "个|只|位|名|天|年|周|秒|元|块|角|分|斤|克|米|次|遍|本|张|台|辆|架|双|对|杯|瓶|碗|盘|件|套|条|根|支|把|间|家|所|座|层|楼|页|岁|点|" +
            "月|日|号|万|亿|度|升|吨|兆";

        // 已转换为中文的日期/时间/单位范围：用于 Steps 2/3 之后、Step 4 之前的范围展开。
        private const string ChineseNumeralPattern = @"[零一二三四五六七八九十百千万亿两]+";
        private const string ChineseDateRangePattern =
            $@"(?:{ChineseNumeralPattern}年(?:{ChineseNumeralPattern}月(?:{ChineseNumeralPattern}[日号])?)?|{ChineseNumeralPattern}月(?:{ChineseNumeralPattern}[日号])?|{ChineseNumeralPattern}[日号])";
        private const string ChineseTimeRangePattern =
            $@"{ChineseNumeralPattern}点(?:{ChineseNumeralPattern}分(?:{ChineseNumeralPattern}秒)?|{ChineseNumeralPattern}秒)?";
        private const string ChineseNumericUnitRangePattern =
            $@"(?:{ChineseNumeralPattern}|\d{{1,3}}(?:,\d{{3}})+(?!\d)|\d+)(?:\.\d+)?(?:{ChineseRangeUnitsPattern})";
        private static readonly Regex ConvertedChineseRangeRegex = new Regex(
            $@"(?<left>{ChineseDateRangePattern}|{ChineseTimeRangePattern}|{ChineseNumericUnitRangePattern})\s*(?<sep>[-~—–])\s*(?<right>{ChineseDateRangePattern}|{ChineseTimeRangePattern}|{ChineseNumericUnitRangePattern})",
            RegexOptions.Compiled);
        private static readonly Regex TrailingChineseUnitRegex = new Regex($"({ChineseRangeUnitsPattern})$", RegexOptions.Compiled);

        // 支持千分位逗号或普通数字（含可选小数部分），避免匹配非千分位逗号如 1,2,3。
        private const string UnsignedNumberPattern = @"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?";
        private const string SignedNumberPattern = @"-?" + UnsignedNumberPattern;
        // 范围连接符：~ / ～ / — / – 允许右侧负数；- 仅允许右侧非负。
        private const string RangeSepAndRight = $@"(?:\s*(?:~|～|—|–)\s*(?<rangeRightSigned>{SignedNumberPattern})|\s*-\s*(?<rangeRightUnsigned>{UnsignedNumberPattern}))";
        private const string UnitNamesPattern = @"km/h|km²|m²|㎡|cm|mm|km|kg|mg|ml|mL|GHz|MHz|Hz|kW";
        // 常见中文标签前缀：后接 "-数字" 时视为分隔连字符而非负号（如 "步骤-1"、"图-2"）。
        private const string LabelPrefixPattern =
            @"步骤|编号|型号|代码|代号|版本|阶段|任务|方案|模块|测试|实验|样例|用例|附录|附件|项目|章节|条目|选项|问题|图|表|章|节|项|条|款|型|号|版|级|类|组|区|栋|座|楼|室|层|页|题|例|卷|册|篇|期";

        public static string Normalize(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;

            text = NormalizeFullWidth(text);

            // 1. 显式电话号码与三段式热线：逐位读，避免被日期/范围/基数词规则拆散。
            text = Regex.Replace(text, @"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d{9}(?!\d)",
                m => ConvertDigits(m.Value));
            text = Regex.Replace(text, @"(?<!\d)(?:([48]00)-(\d{3,4})-(\d{3,4})|(\d{3,4})-(\d{4})-(\d{4}))(?!\d)",
                m =>
                {
                    if (m.Groups[1].Success)
                        return ConvertDigits(m.Groups[1].Value) + " " + ConvertDigits(m.Groups[2].Value) + " " + ConvertDigits(m.Groups[3].Value);
                    return ConvertDigits(m.Groups[4].Value) + " " + ConvertDigits(m.Groups[5].Value) + " " + ConvertDigits(m.Groups[6].Value);
                });
            text = Regex.Replace(text,
                $@"(?<!\d)(0\d{{2,3}})-(\d{{7,8}})(?!\d|\.\d)(?!\s*(?:[%％‰℃℉元块]|°[CcFf]|(?i:{UnitNamesPattern})(?![A-Za-z])|[LlMm](?![A-Za-z])))",
                m => ConvertDigits(m.Groups[1].Value) + " " + ConvertDigits(m.Groups[2].Value));

            // 2. 日期（年份逐位读，月/日按基数词；校验月日范围避免误匹配）。
            text = Regex.Replace(text, @"(?<!\d)(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*([日号])",
                m => ConvertYear(m.Groups[1].Value) + "年" + ConvertCardinal(m.Groups[2].Value) + "月" + ConvertCardinal(m.Groups[3].Value) + m.Groups[4].Value);
            text = Regex.Replace(text, @"(?<![\d.])(\d{4})([-/.])(\d{1,2})\2(\d{1,2})(?!\d|\.\d)",
                m =>
                {
                    int month = int.Parse(m.Groups[3].Value, CultureInfo.InvariantCulture);
                    int day = int.Parse(m.Groups[4].Value, CultureInfo.InvariantCulture);
                    if (month < 1 || month > 12 || day < 1 || day > 31) return m.Value;
                    return ConvertYear(m.Groups[1].Value) + "年" + ConvertCardinal(m.Groups[3].Value) + "月" + ConvertCardinal(m.Groups[4].Value) + "日";
                });
            text = Regex.Replace(text, @"(?<![\d-/.])((?:19|20)\d{2})[-/](0[1-9]|1[0-2])(?![\d-/]|\.\d)",
                m => ConvertYear(m.Groups[1].Value) + "年" + ConvertCardinal(m.Groups[2].Value) + "月");
            text = Regex.Replace(text, @"(?<!\d)(\d{4})\s*年\s*(\d{1,2})\s*月(?!\d)",
                m => ConvertYear(m.Groups[1].Value) + "年" + ConvertCardinal(m.Groups[2].Value) + "月");
            text = Regex.Replace(text, @"(?<!\d)(\d{4})\s*年",
                m => ConvertYear(m.Groups[1].Value) + "年");
            text = Regex.Replace(text, @"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*([日号])",
                m => ConvertCardinal(m.Groups[1].Value) + "月" + ConvertCardinal(m.Groups[2].Value) + m.Groups[3].Value);

            // 3. 时间 HH:MM(:SS)（校验时分秒范围，避免将 98:85 等误读为时钟时间）。
            text = Regex.Replace(text, @"(?<!\d)(\d{1,2})[:：](\d{2})(?:[:：](\d{2}))?(?!\d)",
                m => ConvertTime(m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Success ? m.Groups[3].Value : null) ?? m.Value);

            // 3b. 展开已转为中文的日期/时间/单位范围（如 10:30-12:00、2024年1月-2024年3月、3月1日-5日、十元-20元）。
            // 须在 Step 5 减法与 Step 13 负数规则之前，避免分隔符被读成“减”或“负”。
            text = ConvertedChineseRangeRegex.Replace(text, m =>
            {
                string left = m.Groups["left"].Value;
                string right = m.Groups["right"].Value;
                if (!AreCompatibleConvertedRange(left, right)) return m.Value;
                return left + "到" + right;
            });

            // 4. 带后缀单位/百分比/温度/货币的范围（先于减法与单值单位规则，避免 "10 - 20%" 被误判为减法或右侧单位先消耗右操作数）。
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*[%％]?{RangeSepAndRight}\s*[%％]",
                m => ConvertPercent(m.Groups[1].Value, "百分之") + "到" + ConvertPercent(GetRangeRight(m), "百分之"));
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*‰?{RangeSepAndRight}\s*‰",
                m => ConvertPercent(m.Groups[1].Value, "千分之") + "到" + ConvertPercent(GetRangeRight(m), "千分之"));
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})(?:\s*(?:℃|°C|°c))?{RangeSepAndRight}\s*(?:℃|°C|°c)",
                m => ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(GetRangeRight(m)) + "摄氏度");
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})(?:\s*(?:℉|°F|°f))?{RangeSepAndRight}\s*(?:℉|°F|°f)",
                m => ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(GetRangeRight(m)) + "华氏度");
            text = Regex.Replace(text,
                $@"(?<![\d.])({SignedNumberPattern})(?:\s*(?<leftUnit>{UnitNamesPattern})(?![A-Za-z]))?{RangeSepAndRight}\s*(?<rightUnit>{UnitNamesPattern})(?![A-Za-z])",
                m =>
                {
                    string rightUnit = ChineseUnitMap[m.Groups["rightUnit"].Value];
                    if (m.Groups["leftUnit"].Success && ChineseUnitMap[m.Groups["leftUnit"].Value] != rightUnit)
                        return m.Value;
                    return ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(GetRangeRight(m)) + rightUnit;
                },
                RegexOptions.IgnoreCase);
            text = Regex.Replace(text,
                $@"(?<![\d.])({SignedNumberPattern})(?:\s*(?<leftUnit>[LlMm])(?![A-Za-z]))?{RangeSepAndRight}\s*(?<rightUnit>[LlMm])(?![A-Za-z])",
                m =>
                {
                    string rightUnit = MapSingleLetterUnit(m.Groups["rightUnit"].Value);
                    if (m.Groups["leftUnit"].Success && MapSingleLetterUnit(m.Groups["leftUnit"].Value) != rightUnit)
                        return m.Value;
                    return ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(GetRangeRight(m)) + rightUnit;
                });
            text = Regex.Replace(text,
                $@"[¥￥]\s*({UnsignedNumberPattern})(?:\s*元)?(?:\s*(?:~|～|—|–)\s*[¥￥]?\s*(?<rangeRightSigned>{SignedNumberPattern})|\s*-\s*[¥￥]?\s*(?<rangeRightUnsigned>{UnsignedNumberPattern}))(?:\s*元)?",
                m => ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(GetRangeRight(m)) + "元");
            text = Regex.Replace(text,
                $@"(?<![\d.])({SignedNumberPattern})\s*(?<leftUnit>{ChineseRangeUnitsPattern})?{RangeSepAndRight}\s*(?<rightUnit>{ChineseRangeUnitsPattern})",
                m =>
                {
                    bool hasLeftUnit = m.Groups["leftUnit"].Success;
                    string leftUnit = m.Groups["leftUnit"].Value;
                    string rightUnit = m.Groups["rightUnit"].Value;
                    if (hasLeftUnit && leftUnit != rightUnit)
                        return m.Value;
                    bool precededByOrdinal = m.Index > 0 && text[m.Index - 1] == '第';
                    string leftText = hasLeftUnit
                        ? ConvertNumberWithChineseUnit(m.Groups[1].Value, leftUnit, precededByOrdinal)
                        : ConvertNumber(m.Groups[1].Value);
                    return leftText
                        + "到"
                        + ConvertNumberWithChineseUnit(GetRangeRight(m), rightUnit, false);
                });

            // 5. 算术减法（先于普通连字符范围规则，避免将 "5 - 3 = 2" 误读为 "五到三"）。
            text = Regex.Replace(text, @"(?<=\d)\s+-\s+(?=\d)", " 减 ");
            text = Regex.Replace(text, @"(?<=\d)-(?=\d+(?:\.\d+)?\s*[=+×÷])", "减");

            // 6. 百分比 / 千分比（支持可选负号与千分位逗号）。
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*[%％]",
                m => ConvertPercent(m.Groups[1].Value, "百分之"));
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*‰",
                m => ConvertPercent(m.Groups[1].Value, "千分之"));

            // 7. 货币（￥/¥ 走中文读法，支持可选负号、千分位逗号与尾部可选“元”；$ / £ / € 由英文 G2P 处理）。
            text = Regex.Replace(text, $@"(?<![\d.])(-?)[¥￥]\s*(-?{UnsignedNumberPattern})(?:\s*元)?",
                m =>
                {
                    bool neg = m.Groups[1].Value == "-" || m.Groups[2].Value.StartsWith("-");
                    string num = m.Groups[2].Value.TrimStart('-');
                    return (neg ? "负" : "") + ConvertNumber(num) + "元";
                });

            // 8. 温度。
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*(?:℃|°C|°c)",
                m => ConvertNumber(m.Groups[1].Value) + "摄氏度");
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*(?:℉|°F|°f)",
                m => ConvertNumber(m.Groups[1].Value) + "华氏度");

            // 9. 常见单位（按长度从长到短，避免 km 被 m 抢先匹配；支持千分位逗号）。
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*({UnitNamesPattern})(?![A-Za-z])",
                m => ConvertNumber(m.Groups[1].Value) + ChineseUnitMap[m.Groups[2].Value],
                RegexOptions.IgnoreCase);
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*([LlMm])(?![A-Za-z])",
                m => ConvertNumber(m.Groups[1].Value) + MapSingleLetterUnit(m.Groups[2].Value));

            // 10. 分数（日期已在前面处理，避免 2024/10/01、多段斜杠与小数分母被误判；支持可选负号并保留末尾句点）。
            text = Regex.Replace(text, @"(?<![\d./])(-?)(\d+)\s*/\s*(\d+)(?![\d/]|\.\d)",
                m =>
                {
                    string denom = m.Groups[3].Value;
                    string num = m.Groups[2].Value;
                    if (long.TryParse(denom, out long d) && d == 0) return m.Value;
                    string prefix = m.Groups[1].Value == "-" ? "负" : "";
                    return prefix + ConvertCardinal(denom) + "分之" + ConvertCardinal(num);
                });

            // 11. 普通范围（~ / ～ / — / – / 数字间的 -）。
            text = Regex.Replace(text, $@"(?<![\d.])({SignedNumberPattern})\s*(?:~|～|—|–)\s*({SignedNumberPattern})",
                m => ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(m.Groups[2].Value));
            text = Regex.Replace(text, $@"(?<![\d.])({UnsignedNumberPattern})\s*-\s*({UnsignedNumberPattern})(?!\d|\.\d)",
                m => ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(m.Groups[2].Value));

            // 12. 多段点分数字（版本号如 v2.1.0、IP 如 192.168.1.1），须先于两段小数规则。
            text = Regex.Replace(text, @"(?<!\d)\d+(?:\.\d+){2,}(?!\d)",
                m => string.Join("点", m.Value.Split('.').Select(ConvertCardinal)));

            // 13. 负数（排除紧跟字母/数字、数字或中文数字+中文单位及常见标签前缀的连字符，避免 "步骤-1"、"10月-20日" 误读为负号，同时保留 "最低-5度"）。
            text = Regex.Replace(text, $@"(?<![\dA-Za-z])(?<!(?:{LabelPrefixPattern}))(?<!(?:\d|[零一二三四五六七八九十百千万亿两])(?:{ChineseRangeUnitsPattern}))-({UnsignedNumberPattern})",
                m => "负" + ConvertNumber(m.Groups[1].Value));

            // 14. 数学符号。
            text = text.Replace("+", "加").Replace("=", "等于").Replace("×", "乘").Replace("÷", "除以");

            // 15. 两段小数（支持千分位逗号；须先于 7+ 位长数字逐位读规则，避免破坏 3.1415926）。
            text = Regex.Replace(text, @"(?<!\d)(\d{1,3}(?:,\d{3})+(?!\d)|\d+)\.(\d+)(?!\d)",
                m => ConvertDecimal(m.Groups[1].Value, m.Groups[2].Value));

            // 16. 独立千分位数字（如 1,000,000；须先于 7+ 位长数字规则，且保留 1,2,3）。
            text = Regex.Replace(text, @"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d)",
                m => ConvertCardinal(m.Value));

            // 17. 通用 7 位及以上独立长数字（编号/订单号等）：逐位读。
            text = Regex.Replace(text, @"(?<!\d)\d{7,}(?!\d)",
                m => ConvertDigits(m.Value));

            // 18. 量词前的 2 读“两”（2月与序数词“第2个”除外）。
            text = Regex.Replace(text, $@"(?<![\d第])2(?=\s*(?:{MeasureWords}))", "两");

            // 19. 剩余整数。
            text = Regex.Replace(text, @"\d+", m => ConvertCardinal(m.Value));

            // 20. 二百/二千/二万/二亿 → 两百/两千/两万/两亿（十二万、第200等不误改）。
            text = Regex.Replace(text, @"(?<![零一二三四五六七八九十第])二(?=[百千万亿])", "两");

            // 清理多余空白。
            text = Regex.Replace(text, @"[ \t]+", " ");
            return text;
        }

        private static string GetRangeRight(Match m)
        {
            return m.Groups["rangeRightSigned"].Success
                ? m.Groups["rangeRightSigned"].Value
                : m.Groups["rangeRightUnsigned"].Value;
        }

        private static bool AreCompatibleConvertedRange(string left, string right)
        {
            bool leftIsTime = IsConvertedTime(left);
            bool rightIsTime = IsConvertedTime(right);
            if (leftIsTime && rightIsTime) return true;

            var leftUnit = TrailingChineseUnitRegex.Match(left);
            var rightUnit = TrailingChineseUnitRegex.Match(right);
            return leftUnit.Success && rightUnit.Success && leftUnit.Groups[1].Value == rightUnit.Groups[1].Value;
        }

        private static bool IsConvertedTime(string value)
        {
            if (!value.Contains('点')) return false;
            return value.EndsWith("点", StringComparison.Ordinal)
                || value.EndsWith("分", StringComparison.Ordinal)
                || value.EndsWith("秒", StringComparison.Ordinal);
        }

        private static string MapSingleLetterUnit(string unit)
        {
            return unit switch
            {
                "L" or "l" => "升",
                "m" => "米",
                "M" => "兆",
                _ => unit
            };
        }

        private static string ConvertNumberWithChineseUnit(string numStr, string unit, bool precededByOrdinal)
        {
            if (!precededByOrdinal && numStr.Trim() == "2" && MeasureWordSet.Contains(unit))
                return "两" + unit;
            return ConvertNumber(numStr) + unit;
        }

        private static string ConvertPercent(string numStr, string prefix)
        {
            numStr = numStr.Trim();
            if (numStr.StartsWith("-"))
            {
                return "负" + prefix + ConvertNumber(numStr.Substring(1));
            }
            return prefix + ConvertNumber(numStr);
        }

        private static string NormalizeFullWidth(string text)
        {
            var sb = new StringBuilder(text.Length);
            foreach (char c in text)
            {
                if (c >= 0xFF01 && c <= 0xFF5E) sb.Append((char)(c - 0xFEE0));
                else if (c == '−') sb.Append('-');
                else sb.Append(c);
            }
            return sb.ToString();
        }

        private static string ConvertDigits(string s)
        {
            var sb = new StringBuilder(s.Length);
            foreach (char c in s)
            {
                if (c >= '0' && c <= '9') sb.Append(ChineseDigits[c - '0']);
            }
            return sb.ToString();
        }

        private static string? ConvertTime(string hourStr, string minuteStr, string? secondStr)
        {
            int h = int.Parse(hourStr, CultureInfo.InvariantCulture);
            int m = int.Parse(minuteStr, CultureInfo.InvariantCulture);
            if (h < 0 || h > 23 || m < 0 || m > 59) return null;

            int? sec = null;
            if (!string.IsNullOrEmpty(secondStr))
            {
                int s = int.Parse(secondStr, CultureInfo.InvariantCulture);
                if (s < 0 || s > 59) return null;
                sec = s;
            }

            string hWord = h == 2 ? "两" : ConvertCardinal(hourStr);
            if (m == 0)
            {
                if (!sec.HasValue || sec.Value == 0) return hWord + "点";
                string sWord = sec.Value < 10 ? "零" + ChineseDigits[sec.Value] : ConvertCardinal(secondStr!);
                return hWord + "点" + sWord + "秒";
            }

            string mWord = m < 10 ? "零" + ChineseDigits[m] : ConvertCardinal(minuteStr);
            string result = hWord + "点" + mWord + "分";
            if (sec.HasValue && sec.Value > 0)
            {
                string sWord = sec.Value < 10 ? "零" + ChineseDigits[sec.Value] : ConvertCardinal(secondStr!);
                result += sWord + "秒";
            }
            return result;
        }

        public static string ConvertNumber(string numStr)
        {
            if (string.IsNullOrEmpty(numStr)) return "";
            numStr = numStr.Trim().Replace(",", "");
            bool negative = numStr.StartsWith("-");
            if (negative) numStr = numStr.Substring(1);
            int dot = numStr.IndexOf('.');
            string body = dot >= 0
                ? ConvertDecimal(numStr.Substring(0, dot), numStr.Substring(dot + 1))
                : ConvertCardinal(numStr);
            return negative ? "负" + body : body;
        }

        /// <summary>
        /// 转换普通整数 (基数词)。
        /// 例如: 123 -> 一百二十三
        /// </summary>
        public static string ConvertCardinal(string numStr)
        {
            if (string.IsNullOrEmpty(numStr)) return "";

            numStr = numStr.Replace(",", "");

            // 去除前导零
            numStr = numStr.TrimStart('0');
            if (numStr.Length == 0) return "零";

            // 超出 ChineseBigUnits 范围（超过 16 位）时按位读，避免索引越界
            if (numStr.Length > ChineseBigUnits.Length * 4 && numStr.All(char.IsAsciiDigit))
            {
                return ConvertDigits(numStr);
            }

            if (!long.TryParse(numStr, NumberStyles.None, CultureInfo.InvariantCulture, out long num)) return numStr;

            if (num == 0) return "零";
            if (num < 0) return "负" + ConvertCardinal((-num).ToString(CultureInfo.InvariantCulture));

            var result = new StringBuilder();
            int groupIndex = 0;
            bool lowerGroupNeedZero = false;

            while (num > 0)
            {
                if (groupIndex >= ChineseBigUnits.Length)
                {
                    return ConvertDigits(numStr);
                }

                int group = (int)(num % 10000);
                if (group > 0)
                {
                    string groupStr = ConvertFourDigits(group);
                    if (result.Length > 0 && lowerGroupNeedZero && !result.ToString().StartsWith("零"))
                        result.Insert(0, "零");
                    result.Insert(0, groupStr + ChineseBigUnits[groupIndex]);
                    lowerGroupNeedZero = group < 1000;
                }
                else
                {
                    if (result.Length > 0 && !result.ToString().StartsWith("零"))
                    {
                        result.Insert(0, "零");
                    }
                    lowerGroupNeedZero = false;
                }
                num /= 10000;
                groupIndex++;
            }

            // 清理多余的零
            string final = result.ToString();
            final = Regex.Replace(final, "零+", "零");
            final = final.TrimEnd('零');
            if (final.Length == 0) final = "零";

            // 特殊规则: 开头的 一十 -> 十（如 10 -> 十、120000 -> 十二万、123456 -> 十二万三千四百五十六），
            // 不影响内部的一十（如 110 -> 一百一十、10010 -> 一万零一十）。
            if (final.StartsWith("一十"))
            {
                final = final.Substring(1);
            }

            return final;
        }

        /// <summary>
        /// 转换四位以内的数字组。
        /// </summary>
        private static string ConvertFourDigits(int num)
        {
            if (num == 0) return "";

            var sb = new StringBuilder();
            int[] digits = new int[4];
            for (int i = 0; i < 4; i++)
            {
                digits[3 - i] = num % 10;
                num /= 10;
            }

            bool needZero = false;
            for (int i = 0; i < 4; i++)
            {
                if (digits[i] != 0)
                {
                    if (needZero) sb.Append("零");
                    sb.Append(ChineseDigits[digits[i]]);
                    sb.Append(ChineseUnits[3 - i]);
                    needZero = false;
                }
                else
                {
                    if (sb.Length > 0) needZero = true;
                }
            }

            return sb.ToString();
        }

        /// <summary>
        /// 转换小数。
        /// 例如: 3.14 -> 三点一四
        /// </summary>
        public static string ConvertDecimal(string intPart, string decPart)
        {
            var sb = new StringBuilder();
            sb.Append(ConvertCardinal(intPart));
            sb.Append("点");

            // 小数部分逐位读
            foreach (char c in decPart)
            {
                if (char.IsDigit(c))
                {
                    sb.Append(ChineseDigits[c - '0']);
                }
            }

            return sb.ToString();
        }

        /// <summary>
        /// 转换年份 (逐位读)。
        /// 例如: 2023 -> 二零二三
        /// </summary>
        public static string ConvertYear(string yearStr)
        {
            var sb = new StringBuilder();
            foreach (char c in yearStr)
            {
                if (char.IsDigit(c))
                {
                    sb.Append(ChineseDigits[c - '0']);
                }
            }
            return sb.ToString();
        }

        /// <summary>
        /// 转换百分比。
        /// 例如: 50 -> 百分之五十
        /// </summary>
        public static string ConvertPercentage(string numStr)
        {
            return ConvertPercent(numStr, "百分之");
        }
    }
}

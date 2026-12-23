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

        // 常见量词：2 在这些词前读“两”而不是“二”。
        private const string MeasureWords =
            "个|只|位|名|天|年|周|小时|分钟|秒|元|块|角|分|斤|公斤|克|米|公里|次|遍|本|张|台|辆|架|双|对|杯|瓶|碗|盘|件|套|条|根|支|把|间|家|所|座|层|楼|页|岁|点";

        public static string Normalize(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;

            text = NormalizeFullWidth(text);

            // 1. 电话号码 / 长数字：逐位读，避免被当成巨大基数词。
            text = Regex.Replace(text, @"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d{9}(?!\d)",
                m => ConvertDigits(m.Value));
            text = Regex.Replace(text, @"(?<!\d)(\d{3,4})-(\d{7,8})(?!\d)",
                m => ConvertDigits(m.Groups[1].Value) + " " + ConvertDigits(m.Groups[2].Value));
            text = Regex.Replace(text, @"(?<!\d)\d{7,}(?!\d)",
                m => ConvertDigits(m.Value));

            // 2. 日期（年份逐位读，月/日按基数词）。
            text = Regex.Replace(text, @"(?<!\d)(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?(?!\d)",
                m => ConvertYear(m.Groups[1].Value) + "年" + ConvertCardinal(m.Groups[2].Value) + "月" + ConvertCardinal(m.Groups[3].Value) + "日");
            text = Regex.Replace(text, @"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)",
                m => ConvertYear(m.Groups[1].Value) + "年" + ConvertCardinal(m.Groups[2].Value) + "月" + ConvertCardinal(m.Groups[3].Value) + "日");
            text = Regex.Replace(text, @"(?<!\d)(\d{4})\s*年\s*(\d{1,2})\s*月(?!\d)",
                m => ConvertYear(m.Groups[1].Value) + "年" + ConvertCardinal(m.Groups[2].Value) + "月");
            text = Regex.Replace(text, @"(?<!\d)(\d{4})\s*年",
                m => ConvertYear(m.Groups[1].Value) + "年");
            text = Regex.Replace(text, @"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]",
                m => ConvertCardinal(m.Groups[1].Value) + "月" + ConvertCardinal(m.Groups[2].Value) + "日");

            // 3. 时间 HH:MM(:SS)。
            text = Regex.Replace(text, @"(?<!\d)(\d{1,2})[:：](\d{2})(?:[:：](\d{2}))?(?!\d)",
                m => ConvertTime(m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Success ? m.Groups[3].Value : null));

            // 4. 百分比 / 千分比。
            text = Regex.Replace(text, @"(\d+(?:\.\d+)?)\s*[%％]",
                m => "百分之" + ConvertNumber(m.Groups[1].Value));
            text = Regex.Replace(text, @"(\d+(?:\.\d+)?)\s*‰",
                m => "千分之" + ConvertNumber(m.Groups[1].Value));

            // 5. 货币（￥/¥ 走中文读法；$ / £ / € 由英文 G2P 处理）。
            text = Regex.Replace(text, @"[¥￥]\s*(\d+(?:\.\d+)?)",
                m => ConvertNumber(m.Groups[1].Value) + "元");

            // 6. 温度。
            text = Regex.Replace(text, @"(-?\d+(?:\.\d+)?)\s*(?:℃|°C|°c)",
                m => ConvertNumber(m.Groups[1].Value) + "摄氏度");
            text = Regex.Replace(text, @"(-?\d+(?:\.\d+)?)\s*(?:℉|°F|°f)",
                m => ConvertNumber(m.Groups[1].Value) + "华氏度");

            // 7. 常见单位（按长度从长到短，避免 km 被 m 抢先匹配）。
            text = Regex.Replace(text, @"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(km/h|km²|m²|㎡|cm|mm|km|kg|mg|ml|mL|GHz|MHz|Hz|kW)(?![A-Za-z])",
                m => ConvertNumber(m.Groups[1].Value) + ChineseUnitMap[m.Groups[2].Value],
                RegexOptions.IgnoreCase);
            text = Regex.Replace(text, @"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(L|m)(?![A-Za-z])",
                m => ConvertNumber(m.Groups[1].Value) + (m.Groups[2].Value == "L" ? "升" : "米"));

            // 8. 分数（日期已在前面处理，避免 2024/10/01 被误判）。
            text = Regex.Replace(text, @"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)",
                m =>
                {
                    string denom = m.Groups[2].Value;
                    string num = m.Groups[1].Value;
                    if (long.TryParse(denom, out long d) && d == 0) return m.Value;
                    return ConvertCardinal(denom) + "分之" + ConvertCardinal(num);
                });

            // 9. 范围（~ / ～ / — / – / 数字间的 -）。
            text = Regex.Replace(text, @"(-?\d+(?:\.\d+)?)\s*(?:~|～|—|–)\s*(-?\d+(?:\.\d+)?)",
                m => ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(m.Groups[2].Value));
            text = Regex.Replace(text, @"(?<![\d.])(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)(?![\d.])",
                m => ConvertNumber(m.Groups[1].Value) + "到" + ConvertNumber(m.Groups[2].Value));

            // 10. 数学符号。
            text = text.Replace("+", "加").Replace("=", "等于").Replace("×", "乘").Replace("÷", "除以");

            // 11. 负数。
            text = Regex.Replace(text, @"(^|[^\dA-Za-z])-\s*(\d+(?:\.\d+)?)",
                m => m.Groups[1].Value + "负" + ConvertNumber(m.Groups[2].Value));

            // 12. 小数。
            text = Regex.Replace(text, @"(\d+)\.(\d+)",
                m => ConvertDecimal(m.Groups[1].Value, m.Groups[2].Value));

            // 13. 量词前的 2 读“两”（2月除外）。
            text = Regex.Replace(text, $@"(?<!\d)2(?=\s*(?:{MeasureWords}))", "两");

            // 14. 剩余整数。
            text = Regex.Replace(text, @"\d+", m => ConvertCardinal(m.Value));

            // 15. 二百/二千/二万/二亿 → 两百/两千/两万/两亿（十二万等不误改）。
            text = Regex.Replace(text, @"(?<![零一二三四五六七八九十])二(?=[百千万亿])", "两");

            // 清理多余空白。
            text = Regex.Replace(text, @"[ \t]+", " ");
            return text;
        }

        private static string NormalizeFullWidth(string text)
        {
            var sb = new StringBuilder(text.Length);
            foreach (char c in text)
            {
                if (c >= '０' && c <= '９') sb.Append((char)(c - '０' + '0'));
                else if (c == '％') sb.Append('%');
                else if (c == '．') sb.Append('.');
                else if (c == '：') sb.Append(':');
                else if (c == '－' || c == '−') sb.Append('-');
                else if (c == '／') sb.Append('/');
                else if (c == '＋') sb.Append('+');
                else if (c == '＝') sb.Append('=');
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

        private static string ConvertTime(string hourStr, string minuteStr, string? secondStr)
        {
            int h = int.Parse(hourStr, CultureInfo.InvariantCulture);
            int m = int.Parse(minuteStr, CultureInfo.InvariantCulture);
            string hWord = h == 2 ? "两" : ConvertCardinal(hourStr);
            if (m == 0)
            {
                if (string.IsNullOrEmpty(secondStr)) return hWord + "点";
                return hWord + "点" + ConvertCardinal(secondStr) + "秒";
            }
            string mWord = m < 10 ? "零" + ChineseDigits[m] : ConvertCardinal(minuteStr);
            string result = hWord + "点" + mWord + "分";
            if (!string.IsNullOrEmpty(secondStr))
            {
                int sec = int.Parse(secondStr, CultureInfo.InvariantCulture);
                if (sec > 0) result += ConvertCardinal(secondStr) + "秒";
            }
            return result;
        }

        public static string ConvertNumber(string numStr)
        {
            if (string.IsNullOrEmpty(numStr)) return "";
            numStr = numStr.Trim();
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

            // 去除前导零
            numStr = numStr.TrimStart('0');
            if (numStr.Length == 0) return "零";

            if (!long.TryParse(numStr, NumberStyles.None, CultureInfo.InvariantCulture, out long num)) return numStr;

            if (num == 0) return "零";
            if (num < 0) return "负" + ConvertCardinal((-num).ToString(CultureInfo.InvariantCulture));

            var result = new StringBuilder();
            int groupIndex = 0;

            while (num > 0)
            {
                int group = (int)(num % 10000);
                if (group > 0)
                {
                    string groupStr = ConvertFourDigits(group);
                    if (result.Length > 0 && group < 1000 && !result.ToString().StartsWith("零"))
                        result.Insert(0, "零");
                    result.Insert(0, groupStr + ChineseBigUnits[groupIndex]);
                }
                else if (result.Length > 0 && !result.ToString().StartsWith("零"))
                {
                    result.Insert(0, "零");
                }
                num /= 10000;
                groupIndex++;
            }

            // 清理多余的零
            string final = result.ToString();
            final = Regex.Replace(final, "零+", "零");
            final = final.TrimEnd('零');
            if (final.Length == 0) final = "零";

            // 特殊规则: 一十 -> 十 (仅用于 10-19)
            if (final.StartsWith("一十") && final.Length <= 3)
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
            return "百分之" + ConvertNumber(numStr);
        }
    }
}

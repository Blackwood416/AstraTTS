using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace AstraTTS.Core.Frontend.TextNorm
{
    /// <summary>
    /// 日语文本规范化器
    /// </summary>
    public static class JapaneseTextNormalizer
    {
        // 简中 -> 日文汉字常见变体转换 (防止 OpenJTalk 字典查表失败)
        private static readonly Dictionary<char, char> KanjiVariantMap = new Dictionary<char, char>
        {
            { '场', '場' }, { '语', '語' }, { '发', '発' }, { '经', '経' },
            { '过', '過' }, { '进', '進' }, { '开', '開' }, { '实', '実' },
            { '现', '現' }, { '对', '対' }, { '说', '説' }, { '话', '話' },
            { '长', '長' }, { '门', '門' }, { '间', '間' }, { '问', '問' },
            { '题', '題' }, { '东', '東' }, { '应', '応' }, { '该', '該' },
        };

        // 常见日语单位/助数词后缀 (汉字、片假名单位或 つ，排除平假名助词如 は/が/に)
        private const string JapaneseUnitSuffixPattern = @"(?:[一-龥々ヶ]{1,3}|[ァ-ヶー]{1,8}|つ)";

        // 连续标点合并正则 (防止过长的停顿导致模型异常)
        private static readonly Regex ConsecutivePunctuation = new Regex(@"([,./?!~…・。、！？：；〜～])\1+", RegexOptions.Compiled);

        // 千分位分隔数字 (如 1,000 / 12,345,678)
        private static readonly Regex ThousandsNumberRegex = new Regex(@"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d)", RegexOptions.Compiled);

        // 日期 YYYY/MM/DD 与 YYYY/MM，也支持 ISO YYYY-MM-DD / YYYY-MM (校验月日范围，避免误匹配非法日期)
        private static readonly Regex SlashDateRegex = new Regex(@"(?<![\d/.])(\d{4})([/\-])(\d{1,2})\2(\d{1,2})(?![\d/]|\.\d)", RegexOptions.Compiled);
        private static readonly Regex SlashYearMonthRegex = new Regex(@"(?<![\d/.])((?:19|20)\d{2})([/\-])(0[1-9]|1[0-2])(?![\d/]|\.\d|-\d{1,2}(?![\d/]))", RegexOptions.Compiled);

        // 分数 (如 1/2 -> 2分の1，在日期规则之后执行并排除多段斜杠如 2024/13/45；跳过 0 分母)
        private static readonly Regex FractionRegex = new Regex(@"(?<![\d./])(\d+)\s*/\s*(\d+)(?![\d/]|\.\d)", RegexOptions.Compiled);

        // 时间 HH:MM 或 HH:MM:SS (避免匹配畸形多冒号串如 10:30:45:99)
        private static readonly Regex TimeRegex = new Regex(@"(?<![\d:：])(\d{1,2})[:：](\d{2})(?:[:：](\d{2}))?(?![\d:：])", RegexOptions.Compiled);

        // 货币 (￥ / ¥ / $)
        private static readonly Regex YenCurrencyRegex = new Regex(@"[￥¥]\s*(-?\d+(?:\.\d+)?)円?", RegexOptions.Compiled);
        private static readonly Regex DollarCurrencyRegex = new Regex(@"\$\s*(-?\d+(?:\.\d+)?)", RegexOptions.Compiled);

        // ASCII 公制/频率单位（混合语种路由到日语后展开；case-sensitive 区分 m/M 与 L/l）
        private static readonly Regex AsciiUnitRegex = new Regex(
            @"(?<=\d)\s*(km/h|GHz|MHz|kg|mg|km|cm|mm|mL|ml|kW|Hz|L|l|m|M)(?![A-Za-z])",
            RegexOptions.Compiled);

        // 温度单位 (华氏温度按日语语序输出 華氏<number>度 / 華氏マイナス<number>度，并避免吞掉范围连字符)
        private static readonly Regex CelsiusRegex = new Regex(@"(?<=\d)\s*(?:℃|°C|°c)", RegexOptions.Compiled);
        private static readonly Regex FahrenheitRegex = new Regex(
            @"(?:(?<!(?:[\dA-Za-z]|℉|°[Ff]|度)\s*)([-−－])|(?<![\d.]))(\d+(?:\.\d+)?)\s*(?:℉|°F|°f)",
            RegexOptions.Compiled);

        // 数值与单位范围 (如 10-20 / 10:00-12:00 / 10℃-20℃ / ¥100-¥500 / 10%-20% / 10月-12月)
        // 在单位展开后、负数规则前执行，避免范围连字符被误读为 マイナス，同时避开多段连字符编号如 03-1234-5678
        private static readonly Regex RangeRegex = new Regex(
            $@"(?<=(?<![A-Za-z]\d*)(?<![\dA-Za-z][-−－]\d*)\d(?:{JapaneseUnitSuffixPattern})?)\s*[-−－]\s*(?=(?:華氏)?\d(?!(?:\d*(?:\.\d+)?)[-−－]\d))",
            RegexOptions.Compiled);

        // 负数 (避免把范围如 10-5、带单位后缀的连字符如 10月- 或标识符如 GPT-4 误判为负数，同时保留助词后的负数如 気温は-3.5℃です。)
        private static readonly Regex NegativeNumberRegex = new Regex(
            $@"(?<![\dA-Za-z])(?<!\d{JapaneseUnitSuffixPattern})[-−－](\d+(?:\.\d+)?)",
            RegexOptions.Compiled);

        // 小数 (排除多点版本号如 1.2.3)
        private static readonly Regex DecimalNumberRegex = new Regex(@"(?<![\d.])(\d+)\.(\d+)(?!\d|\.\d)", RegexOptions.Compiled);

        /// <summary>
        /// 规范化日语文本
        /// </summary>
        public static string Normalize(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return text;

            // 1. 快速符号替换 (避免正则开销)
            text = text.Replace("%", "パーセント").Replace("％", "パーセント")
                       .Replace("&", "アンド").Replace("＆", "アンド");

            // 2. 有序数字与单位规范化
            // 2a. 千分位逗号移除 (先于货币与小数规则，避免 ￥1,000 或 1,000円 残留逗号)
            text = ThousandsNumberRegex.Replace(text, m => m.Value.Replace(",", ""));

            // 2b. 日期 YYYY/MM/DD 与 YYYY/MM (兼容 ISO YYYY-MM-DD / YYYY-MM；先于分数规则)
            text = SlashDateRegex.Replace(text, m =>
            {
                int month = int.Parse(m.Groups[3].Value, CultureInfo.InvariantCulture);
                int day = int.Parse(m.Groups[4].Value, CultureInfo.InvariantCulture);
                if (month < 1 || month > 12 || day < 1 || day > 31)
                    return m.Value;
                return $"{m.Groups[1].Value}年{month}月{day}日";
            });
            text = SlashYearMonthRegex.Replace(text, m =>
            {
                int month = int.Parse(m.Groups[3].Value, CultureInfo.InvariantCulture);
                return $"{m.Groups[1].Value}年{month}月";
            });

            // 2c. 分数 (如 1/2 -> 2分の1；-3/4 -> -4分の3，由后续负数规则转为 マイナス4分の3)
            text = FractionRegex.Replace(text, m =>
            {
                string numerator = m.Groups[1].Value;
                string denominator = m.Groups[2].Value;
                if (IsAllZeros(denominator))
                    return m.Value;
                return $"{denominator}分の{numerator}";
            });

            // 2d. 时间 HH:MM(:SS)，仅转换合法时分秒
            text = TimeRegex.Replace(text, m =>
            {
                int hour = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
                int minute = int.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture);
                bool hasSecond = m.Groups[3].Success;
                int second = hasSecond ? int.Parse(m.Groups[3].Value, CultureInfo.InvariantCulture) : 0;

                if (hour > 23 || minute > 59 || second > 59)
                    return m.Value;

                if (hasSecond)
                    return $"{hour}時{minute}分{second}秒";
                return minute == 0 ? $"{hour}時" : $"{hour}時{minute}分";
            });

            // 2e. 货币
            text = YenCurrencyRegex.Replace(text, "$1円");
            text = DollarCurrencyRegex.Replace(text, "$1ドル");

            // 2f. 温度单位
            text = CelsiusRegex.Replace(text, "度");
            text = FahrenheitRegex.Replace(text, m =>
                m.Groups[1].Success
                    ? $"華氏マイナス{m.Groups[2].Value}度"
                    : $"華氏{m.Groups[2].Value}度");

            // 2f-2. ASCII 单位展开（混合语种路由到日语的 km/h 与 NumericUnitSuffixes）
            text = AsciiUnitRegex.Replace(text, m => m.Groups[1].Value switch
            {
                "km/h" => "キロメートル毎時",
                "kg" => "キログラム",
                "mg" => "ミリグラム",
                "km" => "キロメートル",
                "cm" => "センチメートル",
                "mm" => "ミリメートル",
                "ml" or "mL" => "ミリリットル",
                "L" or "l" => "リットル",
                "m" => "メートル",
                "M" => "メガ",
                "GHz" => "ギガヘルツ",
                "MHz" => "メガヘルツ",
                "Hz" => "ヘルツ",
                "kW" => "キロワット",
                _ => m.Groups[1].Value
            });

            // 2g. 数值与单位范围 (先于负数规则，防止 10:00-12:00 / 10℃-20℃ / ¥100-¥500 / 10%-20% / 10月-12月 触发 マイナス)
            text = RangeRegex.Replace(text, "から");

            // 2h. 负数
            text = NegativeNumberRegex.Replace(text, "マイナス$1");

            // 2i. 小数 (不破坏多点版本号如 1.2.3)
            text = DecimalNumberRegex.Replace(text, "$1点$2");

            // 3. 保留 ASCII 省略号，避免被后续逐字符转成单个句号后折叠
            text = Regex.Replace(text, @"\.{3,}", "…");

            // 3. 汉字变体转换 (简中 -> 日文汉字) 和 标点还原 (全角，跳过数字之间的 . , :)
            // 使用 StringBuilder 减少分配
            var sb = new StringBuilder(text.Length);
            for (int i = 0; i < text.Length; i++)
            {
                char c = text[i];
                if (KanjiVariantMap.TryGetValue(c, out char replaced))
                {
                    sb.Append(replaced);
                }
                else
                {
                    bool betweenDigits = i > 0 && i + 1 < text.Length &&
                                         char.IsDigit(text[i - 1]) && char.IsDigit(text[i + 1]);

                    // 标点统一还原为全角，OpenJTalk 对全角标点支持更好；数字间的 . , : 保持原样
                    char target = c switch
                    {
                        '.' when !betweenDigits => '。',
                        ',' when !betweenDigits => '、',
                        '!' => '！',
                        '?' => '？',
                        ':' when !betweenDigits => '：',
                        ';' => '；',
                        _ => c
                    };
                    sb.Append(target);
                }
            }
            text = sb.ToString();

            // 4. 合并连续标点
            text = ConsecutivePunctuation.Replace(text, "$1");

            return text;
        }

        private static bool IsAllZeros(string digits)
        {
            if (string.IsNullOrEmpty(digits)) return false;
            foreach (char c in digits)
            {
                if (c != '0') return false;
            }
            return true;
        }

        /// <summary>
        /// 标点后处理替换 (用于音素映射阶段)
        /// </summary>
        public static string PostReplacePunctuation(string phoneme)
        {
            return phoneme switch
            {
                "：" or "；" or "，" or "、" or "·" => ",",
                "。" => ".",
                "！" => "!",
                "？" => "?",
                "\n" => ".",
                "..." => "…",
                _ => phoneme
            };
        }
    }
}

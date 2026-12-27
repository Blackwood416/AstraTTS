using System;
using System.Collections.Generic;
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

        // 连续标点合并正则 (防止过长的停顿导致模型异常)
        private static readonly Regex ConsecutivePunctuation = new Regex(@"([,./?!~…・。、！？：；〜～])\1+", RegexOptions.Compiled);

        // 千分位分隔数字 (如 1,000 / 12,345,678)
        private static readonly Regex ThousandsNumberRegex = new Regex(@"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d)", RegexOptions.Compiled);

        // 时间 HH:MM 或 HH:MM:SS (避免匹配畸形多冒号串如 10:30:45:99)
        private static readonly Regex TimeRegex = new Regex(@"(?<![\d:：])(\d{1,2})[:：](\d{2})(?:[:：](\d{2}))?(?![\d:：])", RegexOptions.Compiled);

        // 货币 (￥ / ¥ / $)
        private static readonly Regex YenCurrencyRegex = new Regex(@"[￥¥]\s*(-?\d+(?:\.\d+)?)円?", RegexOptions.Compiled);
        private static readonly Regex DollarCurrencyRegex = new Regex(@"\$\s*(-?\d+(?:\.\d+)?)", RegexOptions.Compiled);

        // 温度单位
        private static readonly Regex CelsiusRegex = new Regex(@"(?<=\d)\s*(?:℃|°C|°c)", RegexOptions.Compiled);
        private static readonly Regex FahrenheitRegex = new Regex(@"(?<=\d)\s*(?:℉|°F|°f)", RegexOptions.Compiled);

        // 负数 (避免把范围如 10-5 或标识符如 GPT-4 误判为负数)
        private static readonly Regex NegativeNumberRegex = new Regex(@"(?<=^|[^\dA-Za-z])[-−－](\d+(?:\.\d+)?)", RegexOptions.Compiled);

        // 小数 (排除多点版本号如 1.2.3)
        private static readonly Regex DecimalNumberRegex = new Regex(@"(?<![\d.])(\d+)\.(\d+)(?![\d.])", RegexOptions.Compiled);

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

            // 2b. 时间 HH:MM(:SS)，仅转换合法时分秒
            text = TimeRegex.Replace(text, m =>
            {
                int hour = int.Parse(m.Groups[1].Value);
                int minute = int.Parse(m.Groups[2].Value);
                bool hasSecond = m.Groups[3].Success;
                int second = hasSecond ? int.Parse(m.Groups[3].Value) : 0;

                if (hour > 23 || minute > 59 || second > 59)
                    return m.Value;

                if (hasSecond)
                    return $"{hour}時{minute}分{second}秒";
                return minute == 0 ? $"{hour}時" : $"{hour}時{minute}分";
            });

            // 2c. 货币
            text = YenCurrencyRegex.Replace(text, "$1円");
            text = DollarCurrencyRegex.Replace(text, "$1ドル");

            // 2d. 温度单位
            text = CelsiusRegex.Replace(text, "度");
            text = FahrenheitRegex.Replace(text, "華氏度");

            // 2e. 负数
            text = NegativeNumberRegex.Replace(text, "マイナス$1");

            // 2f. 小数 (不破坏多点版本号如 1.2.3)
            text = DecimalNumberRegex.Replace(text, "$1点$2");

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

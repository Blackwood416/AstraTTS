using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace AstraTTS.Core.Frontend.TextNorm
{
    /// <summary>
    /// 英文文本正规化器，将数字、货币、日期、缩写等转换为英文读法。
    /// 移植自 Genie-TTS 的 Normalization.py。
    /// </summary>
    public static class EnglishTextNormalizer
    {
        private static readonly string[] Ones = { "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                                                  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
                                                  "seventeen", "eighteen", "nineteen" };
        private static readonly string[] Tens = { "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety" };
        private static readonly string[] Thousands = { "", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion" };

        private static readonly Dictionary<string, (string singular, string plural)> MeasurementMap = new Dictionary<string, (string, string)>(StringComparer.OrdinalIgnoreCase)
        {
            { "km/h", ("kilometer per hour", "kilometers per hour") },
            { "mph", ("mile per hour", "miles per hour") },
            { "°C", ("degree celsius", "degrees celsius") },
            { "°F", ("degree fahrenheit", "degrees fahrenheit") },
            { "tbsp", ("tablespoon", "tablespoons") },
            { "tsp", ("teaspoon", "teaspoons") },
            { "km", ("kilometer", "kilometers") },
            { "kg", ("kilogram", "kilograms") },
            { "min", ("minute", "minutes") },
            { "ft", ("foot", "feet") },
            { "cm", ("centimeter", "centimeters") },
            { "mm", ("millimeter", "millimeters") },
            { "mg", ("milligram", "milligrams") },
            { "ml", ("milliliter", "milliliters") },
            { "GHz", ("gigahertz", "gigahertz") },
            { "MHz", ("megahertz", "megahertz") },
            { "Hz", ("hertz", "hertz") },
            { "kW", ("kilowatt", "kilowatts") },
            { "m", ("meter", "meters") },
            { "L", ("liter", "liters") },
            { "h", ("hour", "hours") },
            { "s", ("second", "seconds") },
        };

        private static readonly Dictionary<string, string> AbbreviationMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            { "Mr.", "Mister" },
            { "Mrs.", "Missus" },
            { "Dr.", "Doctor" },
            { "Prof.", "Professor" },
            { "St.", "Street" },
            { "Co.", "Company" },
            { "Ltd.", "Limited" },
            { "e.g.", "for example" },
            { "i.e.", "that is" },
        };

        private static readonly Dictionary<string, string> RomanMap = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            { "II", "two" }, { "III", "three" }, { "IV", "four" }, { "V", "five" }, { "VI", "six" }, { "VII", "seven" },
            { "VIII", "eight" }, { "IX", "nine" }, { "X", "ten" }, { "XI", "eleven" }, { "XII", "twelve" },
            { "XIII", "thirteen" }, { "XIV", "fourteen" }, { "XV", "fifteen" }, { "XVI", "sixteen" },
            { "XVII", "seventeen" }, { "XVIII", "eighteen" }, { "XIX", "nineteen" }
        };

        private static readonly HashSet<string> RomanSingleLetterContextWords = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "chapter", "part", "section", "volume", "vol", "book", "act", "scene",
            "episode", "phase", "stage", "tier", "level", "grade", "class", "type",
            "version", "edition", "series", "article", "rule", "appendix", "figure",
            "table", "mark", "mk", "war", "bowl",
            "king", "queen", "pope", "prince", "princess", "emperor", "empress",
            "duke", "duchess", "lord", "saint", "st",
            "henry", "louis", "charles", "george", "edward", "richard", "elizabeth",
            "philip", "james", "william", "john", "paul", "benedict", "francis",
            "pius", "leo", "gregory", "alexander", "nicholas", "peter", "frederick"
        };

        private static readonly HashSet<string> RomanTitleWords = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "king", "queen", "pope", "prince", "princess", "emperor", "empress", "duke", "duchess", "saint", "st"
        };

        private static readonly string MeasurementUnitsRegexPart = string.Join("|", MeasurementMap.Keys.OrderByDescending(k => k.Length).Select(Regex.Escape));

        /// <summary>
        /// 全量正规化：处理缩写、货币、手机号、日期、时间、度量衡、数字等。
        /// </summary>
        public static string Normalize(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;

            // 1. 去除重音符号 (简化的 NFD 处理)
            text = text.Normalize(NormalizationForm.FormD);
            StringBuilder sb = new StringBuilder();
            foreach (char c in text)
            {
                if (CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark)
                    sb.Append(c);
            }
            text = sb.ToString().Normalize(NormalizationForm.FormC);

            // 2. 符号归一化 (为语种分割做准备的部分)
            text = NormalizeSymbols(text);

            // 3. 高级正则处理
            text = ExpandAbbreviations(text);
            text = ExpandCurrencySuffix(text); // $5 million
            text = ExpandPhoneNumbers(text);
            text = ExpandDimensions(text); // 10x20
            text = ExpandRomanNumerals(text);
            text = ExpandDecades(text); // 1990s
            text = ExpandIsoDates(text); // 2024-10-01
            text = ExpandDates(text); // 10/1/2023
            text = ExpandTimes(text); // 10:30pm
            text = ExpandCurrencies(text); // $5.20, $10-20
            text = ExpandMeasurements(text); // 5km, 5-10 kg, 10-20°C
            text = ExpandFractions(text); // 1/2
            text = ExpandDecimals(text); // 3.14, 10-20.5
            text = ExpandCommaNumbers(text); // 1,000
            text = ExpandOrdinals(text); // 1st, 2nd, 3rd, 12th
            text = ExpandScores(text); // 3-1
            text = ExpandAlphanumeric(text); // GPT4
            // text = ExpandAcronyms(text); // HTML - Deprecated, G2P handles this better

            // 4. 数字归一化 (兜底)
            text = NormalizeNumbers(text);

            // 保持原文，仅清理不可见的控制字符，由后续各自的 G2P 决定清洗策略
            text = Regex.Replace(text, @"[\u0000-\u001F\u007F-\u009F]", " ");
            text = Regex.Replace(text, @"\s+", " ").Trim();

            return text;
        }

        public static string NormalizeSymbols(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;
            text = Regex.Replace(text, @"(?<![A-Za-z])C#(?![A-Za-z])", "C sharp", RegexOptions.IgnoreCase);
            text = Regex.Replace(text, @"(?<![A-Za-z])F#(?![A-Za-z])", "F sharp", RegexOptions.IgnoreCase);
            text = Regex.Replace(text, @"(?<![A-Za-z])C\+\+(?![A-Za-z])", "C plus plus", RegexOptions.IgnoreCase);
            text = Regex.Replace(text, @"\.NET(?![A-Za-z])", "dot net", RegexOptions.IgnoreCase);
            text = text.Replace("℃", "°C").Replace("℉", "°F");
            text = Regex.Replace(text, @"@", " at ");
            text = Regex.Replace(text, @"&", " and ");
            text = Regex.Replace(text, @"%", " percent ");
            return text;
        }

        public static string NormalizeNumbers(string text)
        {
            if (string.IsNullOrEmpty(text)) return text;
            // 兜底处理所有剩余数字
            return Regex.Replace(text, @"(?<!\w)-?\d+(?!\w)", m => " " + ConvertFullNumber(m.Value) + " ");
        }

        #region Regex Expansions

        private static string ExpandAbbreviations(string text)
        {
            foreach (var kvp in AbbreviationMap)
            {
                text = Regex.Replace(text, $@"\b{Regex.Escape(kvp.Key)}(?!\w)", kvp.Value, RegexOptions.IgnoreCase);
            }
            return text;
        }

        private static string ExpandCurrencySuffix(string text)
        {
            // ((?<!\w)-)?([£$€])([\d,.]*\d)\s*(million|billion|thousand)\b
            return Regex.Replace(text, @"((?<!\w)-)?([£$€])([\d,.]*\d)\s*(million|billion|thousand)\b", m =>
            {
                bool isNeg = m.Groups[1].Success;
                string symbol = m.Groups[2].Value;
                string amount = m.Groups[3].Value.Replace(",", "");
                string suffix = m.Groups[4].Value;
                string major = symbol == "$" ? "dollars" : (symbol == "£" ? "pounds" : "euros");
                string prefix = isNeg ? " minus " : "";
                return $"{prefix}{ConvertNumber(amount)} {suffix} {major}";
            }, RegexOptions.IgnoreCase);
        }

        private static string ExpandPhoneNumbers(string text)
        {
            // (\+?\d{1,3}-)?\b(\d{3})-(?:(\d{3})-)?(\d{4})\b
            return Regex.Replace(text, @"(\+?\d{1,3}-)?\b(\d{3})-(?:(\d{3})-)?(\d{4})\b", m =>
            {
                List<string> parts = new List<string>();
                if (m.Groups[1].Success)
                {
                    string country = m.Groups[1].Value.Trim('-');
                    if (country.StartsWith("+")) parts.Add("plus");
                    foreach (char c in country.TrimStart('+')) if (char.IsDigit(c)) parts.Add(ConvertNumber(c.ToString()));
                }
                foreach (char c in m.Groups[2].Value) parts.Add(ConvertNumber(c.ToString()));
                if (m.Groups[3].Success) foreach (char c in m.Groups[3].Value) parts.Add(ConvertNumber(c.ToString()));
                foreach (char c in m.Groups[4].Value) parts.Add(ConvertNumber(c.ToString()));
                return string.Join(" ", parts);
            });
        }

        private static string ExpandDimensions(string text)
        {
            // \b(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)(?:\s*x\s*(\d+(?:\.\d+)?))?\b
            return Regex.Replace(text, @"\b(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)(?:\s*x\s*(\d+(?:\.\d+)?))?\b", m =>
            {
                string p1 = ConvertNumber(m.Groups[1].Value);
                string p2 = ConvertNumber(m.Groups[2].Value);
                if (m.Groups[3].Success) return $"{p1} by {p2} by {ConvertNumber(m.Groups[3].Value)}";
                return $"{p1} by {p2}";
            }, RegexOptions.IgnoreCase);
        }

        private static string ExpandRomanNumerals(string text)
        {
            // Match uppercase Roman numerals only, rejecting hyphen-attached tokens like X-ray or V-neck.
            return Regex.Replace(text, @"(?<![A-Za-z0-9-])(XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II)(?![A-Za-z0-9-])", m =>
            {
                if (!RomanMap.TryGetValue(m.Value, out var val)) return m.Value;
                if (m.Value.Length == 1 && !HasRomanSingleLetterContext(text, m.Index))
                {
                    return m.Value;
                }
                return val;
            });
        }

        private static bool HasRomanSingleLetterContext(string text, int matchIndex)
        {
            if (matchIndex <= 0) return false;
            string before = text.Substring(0, matchIndex);

            var prevWordMatch = Regex.Match(before, @"\b([A-Za-z]+)\.?\s+$");
            if (!prevWordMatch.Success) return false;

            string prevWord = prevWordMatch.Groups[1].Value;
            if (RomanSingleLetterContextWords.Contains(prevWord)) return true;

            // Allow "<Title> <Name> V/X" (e.g. "Pope Innocent X")
            if (char.IsUpper(prevWord[0]))
            {
                string beforePrev = before.Substring(0, prevWordMatch.Index);
                var titleMatch = Regex.Match(beforePrev, @"\b([A-Za-z]+)\.?\s+$");
                if (titleMatch.Success && RomanTitleWords.Contains(titleMatch.Groups[1].Value))
                {
                    return true;
                }
            }

            return false;
        }

        private static string ExpandDecades(string text)
        {
            // 4-digit decades: \b((?:1[89]|20)\d0)s\b
            text = Regex.Replace(text, @"\b((?:1[89]|20)\d0)s\b", m =>
            {
                string yearWords = ConvertYear(m.Groups[1].Value);
                if (yearWords.EndsWith("ty")) return yearWords.Substring(0, yearWords.Length - 1) + "ies";
                return yearWords + "s";
            });
            // 2-digit decades: \b([2-9]0)s\b (e.g., 80s -> eighties, 20s -> twenties)
            text = Regex.Replace(text, @"\b([2-9]0)s\b", m =>
            {
                string decadeWords = ConvertNumber(m.Groups[1].Value);
                if (decadeWords.EndsWith("ty")) return decadeWords.Substring(0, decadeWords.Length - 1) + "ies";
                return decadeWords + "s";
            });
            return text;
        }

        private static string ExpandScores(string text)
        {
            // Guard against currency prefixes/suffixes, decimal points, leading minus signs, and chained hyphens.
            return Regex.Replace(text, @"(?<![£$€.\-\w])(\d{1,2})-(\d{1,2})(?![£$€\-\w]|\.\d)", m =>
            {
                return $"{ConvertNumber(m.Groups[1].Value)} to {ConvertNumber(m.Groups[2].Value)}";
            });
        }

        private static string ExpandIsoDates(string text)
        {
            return Regex.Replace(text, @"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", m =>
            {
                int month = int.Parse(m.Groups[2].Value);
                if (month < 1 || month > 12) return m.Value;
                int day = int.Parse(m.Groups[3].Value);
                if (day < 1 || day > 31) return m.Value;
                string monthName = CultureInfo.InvariantCulture.DateTimeFormat.GetMonthName(month);
                return $"{monthName} {ConvertOrdinal(day.ToString())}, {ConvertYear(m.Groups[1].Value)}";
            });
        }

        private static string ExpandDates(string text)
        {
            // \b(0?[1-9]|1[0-2])/([0-2]?\d|3[01])/(\d{2,4})\b
            return Regex.Replace(text, @"\b(0?[1-9]|1[0-2])/([0-2]?\d|3[01])/(\d{2,4})\b", m =>
            {
                int month = int.Parse(m.Groups[1].Value);
                string day = m.Groups[2].Value;
                string year = m.Groups[3].Value;
                string monthName = CultureInfo.InvariantCulture.DateTimeFormat.GetMonthName(month);
                string dayOrdinal = ConvertOrdinal(day);
                int yearNum = int.Parse(year);
                if (year.Length == 2) yearNum += yearNum < 50 ? 2000 : 1900;
                return $"{monthName} {dayOrdinal}, {ConvertYear(yearNum.ToString())}";
            });
        }

        private static string ExpandTimes(string text)
        {
            // \b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(\s*(?:a\.m\.|p\.m\.|am|pm))?(?!\w)
            text = Regex.Replace(text, @"\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(\s*(?:a\.m\.?|p\.m\.?|am|pm))?(?!\w)", m =>
            {
                int h = int.Parse(m.Groups[1].Value);
                int min = int.Parse(m.Groups[2].Value);
                string ampm = m.Groups[4].Value.ToLower();

                string hWord = ConvertNumber((h > 12 && !string.IsNullOrEmpty(ampm)) ? (h - 12).ToString() : h.ToString());
                if (h == 0 && !string.IsNullOrEmpty(ampm)) hWord = "twelve";

                string mWord = "";
                if (min > 0) mWord = (min < 10 ? " oh " : " ") + ConvertNumber(min.ToString());

                string result = hWord + mWord;
                if (m.Groups[3].Success) result += " and " + ConvertNumber(m.Groups[3].Value) + " seconds";
                if (!string.IsNullOrEmpty(ampm)) result += (ampm.Contains("p") ? " PM" : " AM");
                return result;
            }, RegexOptions.IgnoreCase);

            // Compact and space-separated hour-only times (e.g. "9am", "10pm", "9 am", "10 pm", "9 a.m.")
            text = Regex.Replace(text, @"(?<![\w.$£€])(1[0-2]|0?[1-9])[ \t]*(a\.m\.?|p\.m\.?|am|pm)(?!\w)", m =>
            {
                int h = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
                string suffix = m.Groups[2].Value.IndexOf('p', StringComparison.OrdinalIgnoreCase) >= 0 ? "PM" : "AM";
                return $"{ConvertNumber(h.ToString(CultureInfo.InvariantCulture))} {suffix}";
            }, RegexOptions.IgnoreCase);

            // Standalone dotted time suffixes (e.g. "a.m." / "p.m.")
            text = Regex.Replace(text, @"\ba\.m\.?(?!\w)", "AM", RegexOptions.IgnoreCase);
            text = Regex.Replace(text, @"\bp\.m\.?(?!\w)", "PM", RegexOptions.IgnoreCase);
            return text;
        }

        private static string ExpandCommaNumbers(string text)
        {
            return Regex.Replace(text, @"(?<!\w)(-?)(\d{1,3}(?:,\d{3})+)(?!\w)", m =>
            {
                bool isNeg = m.Groups[1].Value == "-";
                string clean = m.Groups[2].Value.Replace(",", "");
                string prefix = isNeg ? " minus " : "";
                return prefix + ConvertNumber(clean);
            });
        }

        private static string ExpandCurrencies(string text)
        {
            const string numPattern = @"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+";

            // Expand currency ranges before single-amount matching (e.g., $10-20, $10-$20, 10-20€).
            string rangePattern = $@"(?<![\w-])([£$€])({numPattern})-\1?({numPattern})(?![\w-]|\.\d)|(?<![\w.-])({numPattern})-({numPattern})\s*([£$€])(?![\w-])";
            text = Regex.Replace(text, rangePattern, m =>
            {
                string symbol = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[6].Value;
                string startStr = m.Groups[2].Success ? m.Groups[2].Value : m.Groups[4].Value;
                string endStr = m.Groups[3].Success ? m.Groups[3].Value : m.Groups[5].Value;

                if (!startStr.Contains('.') && !endStr.Contains('.'))
                {
                    var (majorS, majorP) = GetCurrencyMajorUnit(symbol);
                    string cleanStart = startStr.Replace(",", "");
                    string cleanEnd = endStr.Replace(",", "");
                    bool endIsOne = long.TryParse(cleanEnd, out long endVal) && endVal == 1;
                    return $"{ConvertNumber(cleanStart)} to {ConvertNumber(cleanEnd)} {(endIsOne ? majorS : majorP)}";
                }

                return $"{FormatSingleCurrency(symbol, startStr, false)} to {FormatSingleCurrency(symbol, endStr, false)}";
            });

            string pattern = $@"((?<!\w)-)?([£$€])({numPattern})|(?<!\w)(-?)({numPattern})\s*([£$€])";
            return Regex.Replace(text, pattern, m =>
            {
                bool isNeg = m.Groups[1].Success || m.Groups[4].Value == "-";
                string symbol = m.Groups[2].Success ? m.Groups[2].Value : m.Groups[6].Value;
                string amountStr = m.Groups[3].Success ? m.Groups[3].Value : m.Groups[5].Value;
                return FormatSingleCurrency(symbol, amountStr, isNeg);
            });
        }

        private static (string singular, string plural) GetCurrencyMajorUnit(string symbol) => symbol switch
        {
            "$" => ("dollar", "dollars"),
            "£" => ("pound", "pounds"),
            "€" => ("euro", "euros"),
            _ => ("", "")
        };

        private static (string singular, string plural) GetCurrencyMinorUnit(string symbol) => symbol switch
        {
            "$" => ("cent", "cents"),
            "£" => ("penny", "pence"),
            "€" => ("cent", "cents"),
            _ => ("", "")
        };

        private static string FormatSingleCurrency(string symbol, string amountStr, bool isNeg)
        {
            amountStr = amountStr.Replace(",", "");
            if (amountStr.StartsWith(".")) amountStr = "0" + amountStr;

            var (majorS, majorP) = GetCurrencyMajorUnit(symbol);
            string[] parts = amountStr.Split('.');
            bool hasMajorLong = long.TryParse(parts[0], out long majorVal);
            long minorVal = parts.Length > 1 && long.TryParse(parts[1].PadRight(2, '0').Substring(0, 2), out long parsedMinor) ? parsedMinor : 0;

            List<string> result = new List<string>();
            if (!hasMajorLong)
            {
                result.Add($"{ConvertNumber(parts[0])} {majorP}");
            }
            else if (majorVal > 0)
            {
                result.Add($"{ConvertNumber(majorVal.ToString())} {(majorVal == 1 ? majorS : majorP)}");
            }
            if (minorVal > 0)
            {
                var (minorS, minorP) = GetCurrencyMinorUnit(symbol);
                result.Add($"{ConvertNumber(minorVal.ToString())} {(minorVal == 1 ? minorS : minorP)}");
            }
            string body = result.Count == 0 ? $"zero {majorP}" : string.Join(" and ", result);
            return isNeg ? " minus " + body : body;
        }

        private static string ExpandMeasurements(string text)
        {
            const string rangeNumPattern = @"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?";
            string rangePattern = $@"(?<![\w.-])(-?{rangeNumPattern})-({rangeNumPattern})(\s*)({MeasurementUnitsRegexPart})\b";
            text = Regex.Replace(text, rangePattern, m =>
            {
                string startRaw = m.Groups[1].Value;
                string endRaw = m.Groups[2].Value;
                string whitespace = m.Groups[3].Value;
                string unit = m.Groups[4].Value;

                // Require whitespace before bare "s" so tokens like "iPhone 5s" or "5-10s" do not become seconds.
                if (unit.Equals("s", StringComparison.OrdinalIgnoreCase) && whitespace.Length == 0) return m.Value;

                string cleanEnd = endRaw.Replace(",", "");
                string startWord = ConvertDecimalOrInt(startRaw);
                string endWord = ConvertDecimalOrInt(endRaw);
                bool isPlural = !double.TryParse(cleanEnd, NumberStyles.Float, CultureInfo.InvariantCulture, out double endVal) || endVal != 1.0;

                var (singular, plural) = MeasurementMap[unit];
                return $"{startWord} to {endWord} {(isPlural ? plural : singular)}";
            }, RegexOptions.IgnoreCase);

            // (?<!\w)(-?(?:\d+/\d+|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?))(\s*)({units})\b
            string pattern = $@"(?<!\w)(-?(?:\d+/\d+|(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?))(\s*)({MeasurementUnitsRegexPart})\b";
            return Regex.Replace(text, pattern, m =>
            {
                string numStr = m.Groups[1].Value;
                string whitespace = m.Groups[2].Value;
                string unit = m.Groups[3].Value;

                // Require whitespace before bare "s" so tokens like "iPhone 5s" or "80s" do not become seconds.
                if (unit.Equals("s", StringComparison.OrdinalIgnoreCase) && whitespace.Length == 0) return m.Value;

                bool isNeg = numStr.StartsWith("-");
                if (isNeg) numStr = numStr.Substring(1);
                string cleanNum = numStr.Replace(",", "");

                string numWord;
                bool isPlural;
                if (cleanNum.Contains("/"))
                {
                    numWord = ExpandSingleFraction(cleanNum);
                    isPlural = true;
                }
                else
                {
                    numWord = ConvertDecimalOrInt(cleanNum);
                    isPlural = !double.TryParse(cleanNum, NumberStyles.Float, CultureInfo.InvariantCulture, out double dVal) || dVal != 1.0;
                }

                var (singular, plural) = MeasurementMap[unit];
                string result = $"{numWord} {(isPlural ? plural : singular)}";
                return isNeg ? "minus " + result : result;
            }, RegexOptions.IgnoreCase);
        }

        private static string ExpandFractions(string text)
        {
            return Regex.Replace(text, @"(?<!\w)(-?)(\d+)/(\d+)\b", m =>
            {
                bool isNeg = m.Groups[1].Value == "-";
                string frac = $"{m.Groups[2].Value}/{m.Groups[3].Value}";
                string expanded = ExpandSingleFraction(frac);
                if (expanded == frac) return m.Value;
                return isNeg ? " minus " + expanded : expanded;
            });
        }

        private static string ExpandSingleFraction(string frac)
        {
            var parts = frac.Split('/');
            if (!long.TryParse(parts[0], out long n) || !long.TryParse(parts[1], out long d) || d == 0) return frac;
            if (n == 1 && d == 2) return "one half";
            if (n == 1 && d == 4) return "one quarter";
            if (n == 3 && d == 4) return "three quarters";
            return $"{ConvertNumber(n.ToString())} over {ConvertNumber(d.ToString())}";
        }

        private static string ExpandDecimals(string text)
        {
            const string intOrDec = @"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?";
            string rangePattern = $@"(?<![\w.-])({intOrDec})-({intOrDec})(?![\w-]|\.\d)";
            text = Regex.Replace(text, rangePattern, m =>
            {
                string start = m.Groups[1].Value;
                string end = m.Groups[2].Value;
                if (!start.Contains('.') && !end.Contains('.')) return m.Value;
                return $"{ConvertDecimalOrInt(start)} to {ConvertDecimalOrInt(end)}";
            });

            // Letter-prefixed versions (e.g. "v2.5", "v1.2.3", "GPT3.5") while preserving any trailing sentence period.
            text = Regex.Replace(text, @"([A-Za-z]+)(\d+(?:\.\d+)+)", m =>
            {
                string prefix = m.Groups[1].Value;
                string version = ConvertDecimalOrInt(m.Groups[2].Value);
                bool precededByDigit = m.Index > 0 && char.IsAsciiDigit(text[m.Index - 1]);
                int endIdx = m.Index + m.Length;
                bool followedByLetter = endIdx < text.Length && char.IsAsciiLetter(text[endIdx]);
                return (precededByDigit ? " " : "") + prefix + " " + version + (followedByLetter ? " " : "");
            });

            // Standard decimals and multi-dot numeric versions (e.g. "3.14", "1,234.56", "1.2.3")
            return Regex.Replace(text, @"(?<!\w)(-?)((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)+)", m =>
            {
                bool isNeg = m.Groups[1].Value == "-";
                string result = ConvertDecimalOrInt(m.Groups[2].Value);
                int endIdx = m.Index + m.Length;
                bool followedByLetter = endIdx < text.Length && char.IsAsciiLetter(text[endIdx]);
                string body = isNeg ? " minus " + result : result;
                return followedByLetter ? body + " " : body;
            });
        }

        private static string ConvertDecimalOrInt(string numStr)
        {
            bool isNeg = numStr.StartsWith("-");
            if (isNeg) numStr = numStr.Substring(1);

            string result;
            if (numStr.Contains('.'))
            {
                var parts = numStr.Split('.');
                if (parts.Length == 2)
                {
                    string intPart = ConvertNumber(parts[0].Replace(",", ""));
                    StringBuilder decPart = new StringBuilder();
                    foreach (char c in parts[1]) decPart.Append(" " + (c == '0' ? "zero" : Ones[c - '0']));
                    result = $"{intPart} point{decPart}";
                }
                else
                {
                    List<string> spokenParts = new List<string>(parts.Length);
                    for (int i = 0; i < parts.Length; i++)
                    {
                        string part = i == 0 ? parts[i].Replace(",", "") : parts[i];
                        if (i > 0 && part.Length > 1 && part[0] == '0')
                        {
                            spokenParts.Add(ConvertDigitsToWords(part));
                        }
                        else
                        {
                            spokenParts.Add(ConvertNumber(part));
                        }
                    }
                    result = string.Join(" point ", spokenParts);
                }
            }
            else
            {
                result = ConvertNumber(numStr.Replace(",", ""));
            }

            return isNeg ? "minus " + result : result;
        }

        private static string ExpandOrdinals(string text)
        {
            return Regex.Replace(text, @"\b(\d+)(st|nd|rd|th)\b", m =>
            {
                string numStr = m.Groups[1].Value;
                string suffix = m.Groups[2].Value.ToLowerInvariant();
                if (!int.TryParse(numStr, out int num)) return m.Value;

                int mod100 = num % 100;
                string expectedSuffix = (mod100 >= 11 && mod100 <= 13)
                    ? "th"
                    : (num % 10) switch
                    {
                        1 => "st",
                        2 => "nd",
                        3 => "rd",
                        _ => "th"
                    };

                if (suffix != expectedSuffix) return m.Value;
                return ConvertOrdinal(numStr);
            }, RegexOptions.IgnoreCase);
        }

        private static string ExpandAlphanumeric(string text)
        {
            // Match tokens with two or more alternating ASCII letter and digit runs (e.g. GPT4, 3D, H2O, G2P, B2B, GPT4o, MP3s)
            return Regex.Replace(text, @"\b(?:[a-zA-Z]+[0-9]+|[0-9]+[a-zA-Z]+)[a-zA-Z0-9]*\b", m =>
            {
                var parts = Regex.Matches(m.Value, @"[a-zA-Z]+|[0-9]+");
                List<string> expanded = new List<string>();
                foreach (Match part in parts)
                {
                    expanded.Add(part.Value);
                }
                return string.Join(" ", expanded);
            });
        }

        private static string ExpandAcronyms(string text)
        {
            return Regex.Replace(text, @"\b[A-Z]{2,}\b", m => string.Join(" ", m.Value.ToCharArray()));
        }

        #endregion

        #region Core Conversions

        private static string ConvertNumber(string numStr)
        {
            if (string.IsNullOrEmpty(numStr)) return numStr;

            if (!long.TryParse(numStr, out long num))
            {
                // Fall back to digit words if this is an integer that overflowed long.
                bool isNegOverflow = numStr[0] == '-' && numStr.Length > 1;
                string digits = isNegOverflow ? numStr.Substring(1) : numStr;
                if (IsAsciiDigits(digits))
                {
                    string digitWords = ConvertDigitsToWords(digits);
                    return isNegOverflow ? "negative " + digitWords : digitWords;
                }
                return numStr;
            }

            if (num == 0) return "zero";

            bool isNegative = num < 0;
            ulong absNum = num == long.MinValue ? (ulong)long.MaxValue + 1UL : (ulong)(isNegative ? -num : num);

            string result = "";
            int groupIndex = 0;
            while (absNum > 0)
            {
                if (groupIndex >= Thousands.Length)
                {
                    string digits = isNegative ? numStr.Substring(1) : numStr;
                    string digitWords = ConvertDigitsToWords(digits);
                    return isNegative ? "negative " + digitWords : digitWords;
                }

                int group = (int)(absNum % 1000);
                if (group > 0)
                {
                    string groupStr = ConvertThreeDigits(group);
                    result = groupStr + (Thousands[groupIndex] == "" ? "" : " " + Thousands[groupIndex]) + (result == "" ? "" : " " + result);
                }
                absNum /= 1000;
                groupIndex++;
            }

            string words = result.Trim();
            return isNegative ? "negative " + words : words;
        }

        private static bool IsAsciiDigits(string s)
        {
            if (string.IsNullOrEmpty(s)) return false;
            for (int i = 0; i < s.Length; i++)
            {
                if (s[i] < '0' || s[i] > '9') return false;
            }
            return true;
        }

        private static string ConvertDigitsToWords(string digits)
        {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < digits.Length; i++)
            {
                if (i > 0) sb.Append(' ');
                char c = digits[i];
                sb.Append(c == '0' ? "zero" : Ones[c - '0']);
            }
            return sb.ToString();
        }

        private static string ConvertThreeDigits(int n)
        {
            string res = "";
            if (n >= 100)
            {
                res += Ones[n / 100] + " hundred";
                n %= 100;
                if (n > 0) res += " ";
            }
            if (n >= 20)
            {
                res += Tens[n / 10];
                if (n % 10 > 0) res += " " + Ones[n % 10];
            }
            else if (n > 0)
            {
                res += Ones[n];
            }
            return res.Trim();
        }

        private static string ConvertFullNumber(string numStr)
        {
            if (numStr.StartsWith("-")) return "minus " + ConvertNumber(numStr.Substring(1));
            return ConvertNumberPositive(numStr);
        }

        private static string ConvertNumberPositive(string numStr)
        {
            if (!long.TryParse(numStr, out long num)) return ConvertNumber(numStr);
            // 处理年份等特殊规律
            if (num == 2000) return "two thousand";
            if (num > 2000 && num < 2010) return $"two thousand and {ConvertNumber((num % 100).ToString())}";
            if (num >= 1100 && num < 2100 && num % 100 != 0)
            {
                long rem = num % 100;
                string prefix = ConvertNumber((num / 100).ToString());
                string suffix = ConvertNumber(rem.ToString());
                return rem < 10 ? $"{prefix} oh {suffix}" : $"{prefix} {suffix}";
            }
            return ConvertNumber(numStr);
        }

        private static string ConvertYear(string yearStr)
        {
            if (long.TryParse(yearStr, out long year) && year >= 1100 && year <= 1999 && year % 100 == 0)
            {
                return ConvertNumber((year / 100).ToString()) + " hundred";
            }
            return ConvertNumberPositive(yearStr);
        }

        private static string ConvertOrdinal(string numStr)
        {
            if (!int.TryParse(numStr, out int num)) return numStr;
            string numWord = ConvertNumber(numStr);
            if (numWord.EndsWith("twelve")) return numWord.Substring(0, numWord.Length - 2) + "fth";
            if (num % 100 >= 11 && num % 100 <= 13) return numWord + "th";
            switch (num % 10)
            {
                case 1: return numWord.EndsWith("one") ? numWord.Substring(0, numWord.Length - 3) + "first" : numWord + "st";
                case 2: return numWord.EndsWith("two") ? numWord.Substring(0, numWord.Length - 3) + "second" : numWord + "nd";
                case 3: return numWord.EndsWith("three") ? numWord.Substring(0, numWord.Length - 5) + "third" : numWord + "rd";
                default:
                    if (numWord.EndsWith("y")) return numWord.Substring(0, numWord.Length - 1) + "ieth";
                    if (numWord.EndsWith("eight")) return numWord + "h";
                    if (numWord.EndsWith("five")) return numWord.Substring(0, numWord.Length - 2) + "fth";
                    if (numWord.EndsWith("nine")) return numWord.Substring(0, numWord.Length - 1) + "th";
                    return numWord + "th";
            }
        }

        #endregion
    }
}

using System;
using System.Collections.Generic;
using System.IO;

namespace AstraTTS.Core.Frontend.G2P.Common
{
    /// <summary>
    /// Shared parser for <c>custom_dict.txt</c> supporting:
    /// - 2-column rows: <c>word\tphonemes</c> (auto-filtered by language phoneme set)
    /// - 3-column rows: <c>lang\tword\tphonemes</c> where <c>lang</c> is <c>zh</c>, <c>en</c>, or <c>ja</c>
    /// - Section markers: <c># [zh]</c>, <c># [en]</c>, <c># [ja]</c>, or <c># [all]</c> to reset
    /// </summary>
    internal static class CustomDictParser
    {
        internal readonly record struct Entry(string Word, string[] Tokens, bool IsExplicitLanguageMatch);

        internal readonly record struct ParseResult(List<Entry> Entries, int SkippedOtherLanguageCount);

        public static ParseResult ParseFile(string? path, string targetLanguage)
        {
            var entries = new List<Entry>();
            int skippedOtherLanguage = 0;

            if (string.IsNullOrEmpty(path) || !File.Exists(path))
                return new ParseResult(entries, skippedOtherLanguage);

            string normalizedTarget = NormalizeLanguageTag(targetLanguage)
                ?? throw new ArgumentException($"Unsupported target language: {targetLanguage}", nameof(targetLanguage));

            string? currentSectionLang = null;

            foreach (var rawLine in File.ReadAllLines(path))
            {
                if (string.IsNullOrWhiteSpace(rawLine))
                    continue;

                string trimmedLine = rawLine.Trim();
                if (trimmedLine.StartsWith("#", StringComparison.Ordinal))
                {
                    if (TryParseSectionMarker(trimmedLine, out string? sectionLang))
                    {
                        currentSectionLang = sectionLang;
                    }
                    continue;
                }

                var parts = rawLine.Split('\t');
                if (parts.Length < 2)
                    continue;

                string? entryLang = currentSectionLang;
                string word;
                string rawValues;

                if (parts.Length >= 3 &&
                    !string.IsNullOrWhiteSpace(parts[2]) &&
                    TryNormalizeLanguageTag(parts[0].Trim(), out string? prefixLang))
                {
                    entryLang = prefixLang;
                    word = parts[1].Trim();
                    rawValues = parts[2];
                }
                else
                {
                    word = parts[0].Trim();
                    rawValues = parts[1];
                }

                if (string.IsNullOrEmpty(word))
                    continue;

                string[] tokens = rawValues.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                if (tokens.Length == 0)
                    continue;

                if (entryLang != null && !string.Equals(entryLang, normalizedTarget, StringComparison.Ordinal))
                {
                    skippedOtherLanguage++;
                    continue;
                }

                entries.Add(new Entry(word, tokens, IsExplicitLanguageMatch: entryLang != null));
            }

            return new ParseResult(entries, skippedOtherLanguage);
        }

        private static bool TryParseSectionMarker(string trimmedCommentLine, out string? sectionLang)
        {
            sectionLang = null;
            string rest = trimmedCommentLine.Substring(1).Trim();
            if (rest.Length < 2 || rest[0] != '[' || rest[^1] != ']')
                return false;

            string inner = rest.Substring(1, rest.Length - 2).Trim();
            if (inner.Length == 0 ||
                inner.Equals("all", StringComparison.OrdinalIgnoreCase) ||
                inner.Equals("default", StringComparison.OrdinalIgnoreCase))
            {
                sectionLang = null;
                return true;
            }

            if (TryNormalizeLanguageTag(inner, out string? normalized))
            {
                sectionLang = normalized;
                return true;
            }

            return false;
        }

        private static bool TryNormalizeLanguageTag(string raw, out string? normalized)
        {
            normalized = NormalizeLanguageTag(raw);
            return normalized != null;
        }

        private static string? NormalizeLanguageTag(string raw)
        {
            if (string.IsNullOrWhiteSpace(raw))
                return null;

            return raw.Trim().ToLowerInvariant() switch
            {
                "zh" or "cn" => "zh",
                "en" => "en",
                "ja" or "jp" => "ja",
                _ => null
            };
        }
    }
}

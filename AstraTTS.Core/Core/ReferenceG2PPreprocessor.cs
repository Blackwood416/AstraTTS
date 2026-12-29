using System;
using System.Collections.Generic;
using System.Linq;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Core.Frontend.TextNorm;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 共享的参考音频 G2P 预处理器，供 <see cref="TtsEngineV2"/> 与 <see cref="TtsEngineV1"/> 共同使用。
    /// 将参考文本的标点归一化、语言提示解析与允许语种集合与目标合成的 config.G2P.Languages 解耦。
    /// </summary>
    internal static class ReferenceG2PPreprocessor
    {
        /// <summary>
        /// 规范化显式指定的参考音频语种标签（将 jp 规范化为 ja，chs 规范化为 zh）。
        /// </summary>
        internal static string? NormalizeLanguageHint(string? explicitLanguage)
        {
            if (string.IsNullOrWhiteSpace(explicitLanguage))
                return null;

            string trimmed = explicitLanguage.Trim();
            return trimmed.ToLowerInvariant() switch
            {
                "jp" or "ja" => "ja",
                "chs" or "zh" => "zh",
                "en" => "en",
                _ => trimmed
            };
        }

        /// <summary>
        /// 解析参考音频语种提示：保留并规范化显式语种；当显式语种为空时仅自动检测日语特征。
        /// 对空白文本不抛异常，以兼容 <see cref="TtsEngineV1.DetectReferenceLanguage"/>。
        /// </summary>
        internal static string? DetectLanguage(string? refText, string? explicitLanguage)
        {
            string? resolvedLanguage = NormalizeLanguageHint(explicitLanguage);
            if (resolvedLanguage != null || string.IsNullOrWhiteSpace(refText))
                return resolvedLanguage;

            string normalized = LanguageDetector.NormalizePunctuation(refText);
            return DetectLanguageFromNormalizedText(normalized);
        }

        /// <summary>
        /// 对参考文本执行全角标点归一化并解析参考语种提示；空白文本抛出 <see cref="TtsValidationException"/>。
        /// </summary>
        internal static (string NormalizedText, string? ResolvedLanguage) NormalizeAndDetectLanguage(
            string? refText, string? explicitLanguage)
        {
            if (string.IsNullOrWhiteSpace(refText))
                throw new TtsValidationException("参考文本不能为空或仅包含空白字符。");

            string normalized = LanguageDetector.NormalizePunctuation(refText);
            string? resolvedLanguage = NormalizeLanguageHint(explicitLanguage)
                ?? DetectLanguageFromNormalizedText(normalized);

            return (normalized, resolvedLanguage);
        }

        private static string? DetectLanguageFromNormalizedText(string normalizedText)
        {
            // 仅依据日语假名、长音符号 ー (U+30FC)、叠字符 々 (U+3005) 与 LanguageDetector.DetectMode，
            // 不将中文也常用的直角引号「」(U+300C/U+300D) 或中文间隔号・(U+30FB) 判为日语。
            bool hasJaHints = normalizedText.Any(c =>
                (c >= 0x3040 && c <= 0x309F) ||
                (c >= 0x30A0 && c <= 0x30FF && c != 0x30FB) ||
                c == 0x30FC ||
                c == 0x3005);

            string textForModeDetection = normalizedText.Contains('\u30FB')
                ? normalizedText.Replace('\u30FB', ' ')
                : normalizedText;

            if (hasJaHints || LanguageDetector.DetectMode(textForModeDetection) == LanguageDetector.LanguageMode.Japanese)
                return "ja";

            return null;
        }

        /// <summary>
        /// 构建独立于 config.G2P.Languages 的专用参考音频 <see cref="MixedLanguageG2P"/>。
        /// 始终包含 zh 与 en；仅在 <paramref name="japaneseG2p"/> 已初始化或显式需要日语回退时包含 ja。
        /// </summary>
        internal static MixedLanguageG2P CreateReferenceG2P(
            ChineseG2P chineseG2p,
            EnglishG2P englishG2p,
            JapaneseG2P? japaneseG2p,
            bool debugMode = false,
            bool includeJapaneseWithoutFrontend = false)
        {
            ArgumentNullException.ThrowIfNull(chineseG2p);
            ArgumentNullException.ThrowIfNull(englishG2p);

            var allowedLanguages = new List<string>(3) { "zh", "en" };
            if (japaneseG2p != null || includeJapaneseWithoutFrontend)
            {
                allowedLanguages.Add("ja");
            }

            var refG2p = new MixedLanguageG2P(chineseG2p, englishG2p, japaneseG2p, allowedLanguages);
            refG2p.DebugMode = debugMode;
            return refG2p;
        }

        /// <summary>
        /// 对原始参考文本执行归一化、语种解析与 G2P 处理（始终禁用短输入 SP 填充）。
        /// </summary>
        internal static G2PResult Process(
            ChineseG2P chineseG2p,
            EnglishG2P englishG2p,
            JapaneseG2P? japaneseG2p,
            MixedLanguageG2P? reusableRefG2p,
            string? refText,
            string? explicitLanguage,
            bool debugMode = false)
        {
            var (normalizedText, resolvedLanguage) = NormalizeAndDetectLanguage(refText, explicitLanguage);
            return ProcessNormalized(
                chineseG2p,
                englishG2p,
                japaneseG2p,
                reusableRefG2p,
                normalizedText,
                resolvedLanguage,
                debugMode);
        }

        /// <summary>
        /// 对已归一化并完成语种解析的参考文本执行 G2P 处理（始终禁用短输入 SP 填充）。
        /// </summary>
        internal static G2PResult ProcessNormalized(
            ChineseG2P chineseG2p,
            EnglishG2P englishG2p,
            JapaneseG2P? japaneseG2p,
            MixedLanguageG2P? reusableRefG2p,
            string normalizedText,
            string? resolvedLanguage,
            bool debugMode = false)
        {
            bool japaneseWithoutFrontend =
                japaneseG2p == null &&
                string.Equals(resolvedLanguage, "ja", StringComparison.OrdinalIgnoreCase);

            MixedLanguageG2P refG2p;
            if (japaneseWithoutFrontend)
            {
                refG2p = CreateReferenceG2P(
                    chineseG2p,
                    englishG2p,
                    japaneseG2p,
                    debugMode,
                    includeJapaneseWithoutFrontend: true);
            }
            else if (reusableRefG2p != null)
            {
                refG2p = reusableRefG2p;
                refG2p.DebugMode = debugMode;
            }
            else
            {
                refG2p = CreateReferenceG2P(chineseG2p, englishG2p, japaneseG2p, debugMode);
            }

            return refG2p.Process(normalizedText, resolvedLanguage, priorityMode: null, padShortInput: false);
        }
    }
}

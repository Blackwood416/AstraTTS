using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Core.Frontend.TextNorm;
using Xunit;

namespace AstraTTS.Tests
{
    public class G2PHardcaseRegressionTests
    {
        private sealed class HardcaseEntry
        {
            [JsonPropertyName("id")]
            public string Id { get; set; } = string.Empty;

            [JsonPropertyName("category")]
            public string Category { get; set; } = string.Empty;

            [JsonPropertyName("text")]
            public string Text { get; set; } = string.Empty;

            [JsonPropertyName("explicitLanguage")]
            public string? ExplicitLanguage { get; set; }

            [JsonPropertyName("expectedNormalizedContains")]
            public string[]? ExpectedNormalizedContains { get; set; }

            [JsonPropertyName("expectedPhonesContains")]
            public string[]? ExpectedPhonesContains { get; set; }

            [JsonPropertyName("forbiddenPhones")]
            public string[]? ForbiddenPhones { get; set; }
        }

        private static string ResolveCorpusPath()
        {
            string fromProject = Path.Combine(G2PTestResources.ProjectDir, "AstraTTS.Tests", "TestData", "g2p_hardcases.jsonl");
            if (File.Exists(fromProject)) return fromProject;

            string fromBase = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "TestData", "g2p_hardcases.jsonl");
            if (File.Exists(fromBase)) return fromBase;

            return fromProject;
        }

        private static List<HardcaseEntry> LoadCorpus()
        {
            string path = ResolveCorpusPath();
            Assert.True(File.Exists(path), $"Hardcase corpus file not found at '{path}'.");

            var entries = new List<HardcaseEntry>();
            int lineNo = 0;
            foreach (string raw in File.ReadLines(path))
            {
                lineNo++;
                string line = raw.Trim();
                if (string.IsNullOrEmpty(line)) continue;
                var entry = JsonSerializer.Deserialize<HardcaseEntry>(line);
                Assert.NotNull(entry);
                Assert.False(string.IsNullOrWhiteSpace(entry!.Id), $"Missing id at line {lineNo}");
                Assert.False(string.IsNullOrWhiteSpace(entry.Category), $"Missing category at line {lineNo}");
                Assert.False(string.IsNullOrWhiteSpace(entry.Text), $"Missing text at line {lineNo}");
                entries.Add(entry);
            }
            return entries;
        }

        [Fact]
        public void HardcaseCorpus_MeetsSizeCategoryAndUniquenessRequirements()
        {
            var entries = LoadCorpus();
            Assert.InRange(entries.Count, 300, 500);

            var uniqueIds = new HashSet<string>(entries.Select(e => e.Id), StringComparer.Ordinal);
            Assert.Equal(entries.Count, uniqueIds.Count);

            var categories = new HashSet<string>(entries.Select(e => e.Category), StringComparer.Ordinal);
            foreach (string required in new[] { "polyphone", "place_name", "number", "date_time", "unit_currency", "mixed_language", "punctuation" })
            {
                Assert.Contains(required, categories);
            }
        }

        [SkippableFact]
        public void HardcaseCorpus_ZeroExceptionsZeroUnkAlignedWord2PhAndGoldenAssertions()
        {
            string shared = G2PTestResources.ResolveSharedDir();
            string dictDir = Path.Combine(shared, "g2p", "dicts", "chinese");
            string vocab = Path.Combine(dictDir, "opencpop-strict.txt");
            string dict = Path.Combine(dictDir, "mandarin_pinyin.dict");
            string poly = Path.Combine(dictDir, "polyphonic.json");
            string jieba = Path.Combine(dictDir, "jieba");
            string customDict = Path.Combine(shared, "custom_dict.txt");

            string cmu = Path.Combine(shared, "g2p", "dicts", "english", "cmudict.dict");
            string g2pBase = Path.Combine(shared, "g2p", "models", "english");
            string? g2pModel = G2PTestResources.ResolveNeuralG2PModelPath(shared);
            string posDir = Path.Combine(g2pBase, "taggers", "averaged_perceptron_tagger_eng");
            string segDir = Path.Combine(g2pBase, "wordsegment");
            string special = Path.Combine(shared, "g2p", "dicts", "english", "en_special_words.txt");
            string jpDictDir = Path.Combine(shared, "g2p", "dicts", "japanese", "open_jtalk_dic_utf_8-1.11");

            bool missing = !File.Exists(vocab) || !File.Exists(dict) || !File.Exists(poly) || !Directory.Exists(jieba) ||
                           !File.Exists(cmu) || !File.Exists(special) || g2pModel == null ||
                           !Directory.Exists(posDir) || !Directory.Exists(segDir) || !Directory.Exists(jpDictDir);
            G2PTestResources.RequireOrSkip(missing, "Full multilingual G2P resources unavailable (resources/shared/g2p)");

            var chinese = new ChineseG2P(vocab, dict, File.Exists(customDict) ? customDict : "", poly, jieba);
            var english = new EnglishG2P(cmu, g2pModel, File.Exists(customDict) ? customDict : null, posDir, segDir, special);
            using var japanese = new JapaneseG2P(jpDictDir, File.Exists(customDict) ? customDict : null);
            var mixed = new MixedLanguageG2P(chinese, english, japanese, new[] { "zh", "en", "ja" });

            long unkId = Symbols.GetId("UNK");
            var entries = LoadCorpus();
            var failures = new List<string>();

            foreach (var entry in entries)
            {
                try
                {
                    string preprocessed = LanguageDetector.NormalizePunctuation(entry.Text);
                    var res = mixed.Process(preprocessed, entry.ExplicitLanguage);

                    if (res.Phones == null || res.Phones.Count == 0)
                    {
                        failures.Add($"[{entry.Id}] Empty phones for '{entry.Text}'");
                        continue;
                    }

                    if (string.IsNullOrWhiteSpace(res.NormalizedText))
                    {
                        failures.Add($"[{entry.Id}] Empty NormalizedText for '{entry.Text}'");
                    }

                    long[] phoneIds = res.PhoneIds is { Length: > 0 } ? res.PhoneIds : Symbols.GetIds(res.Phones);
                    if (phoneIds.Length != res.Phones.Count)
                    {
                        failures.Add($"[{entry.Id}] PhoneIds length {phoneIds.Length} != Phones count {res.Phones.Count}");
                    }

                    for (int i = 0; i < res.Phones.Count; i++)
                    {
                        if (string.IsNullOrEmpty(res.Phones[i]) || res.Phones[i] == "UNK" || phoneIds[i] == unkId)
                        {
                            failures.Add($"[{entry.Id}] UNK/empty phone '{res.Phones[i]}' (id={phoneIds[i]}) at index {i} for '{entry.Text}'");
                        }
                    }

                    if (res.Word2Ph == null || res.Word2Ph.Length == 0 || res.Word2Ph.Sum() != res.Phones.Count)
                    {
                        int sum = res.Word2Ph?.Sum() ?? -1;
                        failures.Add($"[{entry.Id}] Word2Ph sum {sum} != Phones count {res.Phones.Count} for '{entry.Text}'");
                    }

                    if (res.Word2Ph != null && res.Word2Ph.Any(w => w <= 0))
                    {
                        failures.Add($"[{entry.Id}] Non-positive Word2Ph entry for '{entry.Text}'");
                    }

                    if (res.LanguageTags == null || res.LanguageTags.Length != res.Phones.Count)
                    {
                        failures.Add($"[{entry.Id}] LanguageTags length {res.LanguageTags?.Length ?? -1} != Phones count {res.Phones.Count}");
                    }

                    if (res.Segments != null)
                    {
                        foreach (var seg in res.Segments)
                        {
                            int segSum = seg.Word2Ph?.Sum() ?? 0;
                            if (segSum != seg.PhoneCount)
                            {
                                failures.Add($"[{entry.Id}] Segment '{seg.Text}' Word2Ph sum {segSum} != PhoneCount {seg.PhoneCount}");
                            }
                            if (seg.StartPhoneIndex < 0 || seg.StartPhoneIndex + seg.PhoneCount > res.Phones.Count)
                            {
                                failures.Add($"[{entry.Id}] Segment '{seg.Text}' range [{seg.StartPhoneIndex}..{seg.StartPhoneIndex + seg.PhoneCount}) out of bounds ({res.Phones.Count})");
                            }
                        }
                    }

                    if (entry.ExpectedNormalizedContains != null)
                    {
                        foreach (string expectedSub in entry.ExpectedNormalizedContains)
                        {
                            if (!res.NormalizedText.Contains(expectedSub, StringComparison.OrdinalIgnoreCase))
                            {
                                failures.Add($"[{entry.Id}] Expected NormalizedText to contain '{expectedSub}', got '{res.NormalizedText}'");
                            }
                        }
                    }

                    if (entry.ExpectedPhonesContains != null)
                    {
                        var phoneSet = new HashSet<string>(res.Phones, StringComparer.OrdinalIgnoreCase);
                        foreach (string expectedPhone in entry.ExpectedPhonesContains)
                        {
                            if (!phoneSet.Contains(expectedPhone))
                            {
                                failures.Add($"[{entry.Id}] Expected phone '{expectedPhone}' in [{string.Join(" ", res.Phones)}] for '{entry.Text}'");
                            }
                        }
                    }

                    if (entry.ForbiddenPhones != null)
                    {
                        var phoneSet = new HashSet<string>(res.Phones, StringComparer.Ordinal);
                        foreach (string forbidden in entry.ForbiddenPhones)
                        {
                            if (phoneSet.Contains(forbidden))
                            {
                                failures.Add($"[{entry.Id}] Forbidden phone '{forbidden}' appeared in [{string.Join(" ", res.Phones)}] for '{entry.Text}'");
                            }
                        }
                    }
                }
                catch (Exception ex)
                {
                    failures.Add($"[{entry.Id}] Exception {ex.GetType().Name}: {ex.Message} for '{entry.Text}'");
                }
            }

            Assert.True(failures.Count == 0,
                $"Hardcase G2P regression failures ({failures.Count}/{entries.Count}):\n" +
                string.Join("\n", failures.Take(25)));
        }
    }
}

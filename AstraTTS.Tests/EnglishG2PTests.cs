using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.TextNorm;
using Xunit;

namespace AstraTTS.Tests
{
    public class EnglishG2PTests
    {
        #region EnglishTextNormalizer

        [Theory]
        [InlineData("X-ray", "X-ray")]
        [InlineData("V-neck", "V-neck")]
        [InlineData("Press X", "Press X")]
        [InlineData("Press V to continue", "Press V to continue")]
        [InlineData("Smith v. Jones", "Smith v. Jones")]
        [InlineData("Chapter X", "Chapter ten")]
        [InlineData("Part V", "Part five")]
        [InlineData("Vol. X", "Vol. ten")]
        [InlineData("Henry V", "Henry five")]
        [InlineData("Pope Innocent X", "Pope Innocent ten")]
        [InlineData("World War II", "World War two")]
        [InlineData("Chapter XIV", "Chapter fourteen")]
        public void Normalize_HandlesRomanNumeralsWithoutFalsePositives(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("1st", "first")]
        [InlineData("2nd", "second")]
        [InlineData("3rd", "third")]
        [InlineData("12th", "twelfth")]
        [InlineData("21st", "twenty first")]
        [InlineData("112th", "one hundred twelfth")]
        [InlineData("2024-10-12", "October twelfth, twenty twenty four")]
        [InlineData("2024-10-01", "October first, twenty twenty four")]
        public void Normalize_HandlesOrdinalsAndIsoDates(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("2000", "two thousand")]
        [InlineData("2005", "two thousand and five")]
        [InlineData("1905", "nineteen oh five")]
        [InlineData("1990", "nineteen ninety")]
        [InlineData("2024", "twenty twenty four")]
        public void Normalize_HandlesYearsCorrectly(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        #endregion

        #region EnglishG2P ManualDict, CamelCase, and Possessives

        [Fact]
        public void ProcessSingleLetter_CleanLetterPhonemesWithoutSpOrDuplicateY()
        {
            var g2p = new EnglishG2P(cmuDictPath: string.Empty);

            Assert.Equal(new[] { "IY1" }, g2p.ProcessSingleLetter('e').Phones);
            Assert.Equal(new[] { "OW1" }, g2p.ProcessSingleLetter('o').Phones);
            Assert.Equal(new[] { "K", "Y", "UW1" }, g2p.ProcessSingleLetter('q').Phones);
            Assert.Equal(new[] { "Z", "IY1" }, g2p.ProcessSingleLetter('z').Phones);

            int unkId = Symbols.GetId("UNK");
            for (char c = 'a'; c <= 'z'; c++)
            {
                var res = g2p.ProcessSingleLetter(c);
                Assert.DoesNotContain("SP", res.Phones);
                Assert.All(res.Phones, ph => Assert.NotEqual(unkId, Symbols.GetId(ph)));
            }
        }

        [Fact]
        public void Process_CamelCaseFallback_DoesNotInsertInterPartSp()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "open OW1 P AH0 N",
                "source S AO1 R S"
            }));

            var g2p = new EnglishG2P(cmuPath);
            var result = g2p.Process("OpenSource");

            Assert.DoesNotContain("SP", result.Phones);
            Assert.Equal(new[] { "OW1", "P", "AH0", "N", "S", "AO1", "R", "S" }, result.Phones);
        }

        [Fact]
        public void Process_OovPossessives_ResolveBaseWordBeforeSegmentation()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "water W AO1 T ER0",
                "fall F AO1 L",
                "cat K AE1 T",
                "bus B AH1 S"
            }));

            string segDir = temp.CreateSubDir("wordsegment");
            File.WriteAllText(Path.Combine(segDir, "unigrams.txt"), string.Join("\n", new[]
            {
                "water\t100000000",
                "fall\t100000000",
                "cat\t100000000",
                "bus\t100000000",
                "s\t100000000"
            }));
            File.WriteAllText(Path.Combine(segDir, "bigrams.txt"), "water fall\t50000000\n");

            var g2p = new EnglishG2P(cmuPath, wordSegmentDir: segDir);

            // Base word "waterfall" is segmented into "water" + "fall" (ends in L) -> appends "Z"
            var waterfallPossessive = g2p.Process("waterfall's");
            Assert.Equal(new[] { "W", "AO1", "T", "ER0", "F", "AO1", "L", "Z" }, waterfallPossessive.Phones);

            // Base word "cat" ends in T -> appends "S"
            var catPossessive = g2p.Process("cat's");
            Assert.Equal(new[] { "K", "AE1", "T", "S" }, catPossessive.Phones);

            // Base word "bus" ends in S -> appends "AH0", "Z"
            var busPossessive = g2p.Process("bus's");
            Assert.Equal(new[] { "B", "AH1", "S", "AH0", "Z" }, busPossessive.Phones);
        }

        [Fact]
        public void Process_SharedCustomDict_FiltersNonEnglishEntries_AndSupportsLanguageMarkers()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", "hello HH AH0 L OW1\n");
            string customPath = temp.WriteFile("custom_dict.txt", string.Join("\n", new[]
            {
                "单县\tshan4 xian4",
                "hello\tni3 hao3",
                "hello\ta s u",
                "AI\tEY1 AY1",
                "ja\tAI\te e a i",
                "en\tAstra\tAE1 S T R AH0",
                "# [zh]",
                "hello\tHH EH1 L OW0",
                "# [en]",
                "Codex\tK OW1 D EH2 K S",
            }));

            var g2p = new EnglishG2P(cmuPath, customDictPath: customPath);

            // Chinese/Japanese entries and # [zh]-scoped entry for "hello" are ignored
            var hello = g2p.Process("hello");
            Assert.Equal(new[] { "HH", "AH0", "L", "OW1" }, hello.Phones);

            // Valid 2-column English entry loads and is not overwritten by ja-tagged entry
            var ai = g2p.Process("AI");
            Assert.Equal(new[] { "EY1", "AY1", "SP" }, ai.Phones);

            // Explicit 3-column en entry and # [en] section entry load
            var astra = g2p.Process("Astra");
            Assert.Equal(new[] { "AE1", "S", "T", "R", "AH0" }, astra.Phones);

            var codex = g2p.Process("Codex");
            Assert.Equal(new[] { "K", "OW1", "D", "EH2", "K", "S" }, codex.Phones);
        }

        [Fact]
        public void Process_SingleQuotedWords_MatchUnquotedPhonemesAndWord2Ph()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "hello HH AH0 L OW1",
                "world W ER1 L D",
                "use Y UW1 Z",
                "the DH AH0",
                "command K AH0 M AE1 N D"
            }));

            var g2p = new EnglishG2P(cmuPath);

            var unquoted = g2p.Process("hello");
            var asciiQuoted = g2p.Process("'hello'");
            var curlyQuoted = g2p.Process("‘hello’");

            Assert.Equal(unquoted.Phones, asciiQuoted.Phones);
            Assert.Equal(unquoted.PhoneIds, asciiQuoted.PhoneIds);
            Assert.Equal(unquoted.Word2Ph, asciiQuoted.Word2Ph);
            Assert.Equal(unquoted.Phones, curlyQuoted.Phones);
            Assert.Equal(unquoted.PhoneIds, curlyQuoted.PhoneIds);
            Assert.Equal(unquoted.Word2Ph, curlyQuoted.Word2Ph);

            var sentenceUnquoted = g2p.Process("Use the hello world command");
            var sentenceAsciiQuoted = g2p.Process("Use the 'hello world' command");
            var sentenceCurlyQuoted = g2p.Process("Use the ‘hello world’ command");

            Assert.Equal(sentenceUnquoted.Phones, sentenceAsciiQuoted.Phones);
            Assert.Equal(sentenceUnquoted.Word2Ph, sentenceAsciiQuoted.Word2Ph);
            Assert.Equal(sentenceUnquoted.Phones, sentenceCurlyQuoted.Phones);
            Assert.Equal(sentenceUnquoted.Word2Ph, sentenceCurlyQuoted.Word2Ph);
            Assert.DoesNotContain("SP", sentenceAsciiQuoted.Phones);
            Assert.Equal(sentenceAsciiQuoted.Phones.Count, sentenceAsciiQuoted.Word2Ph.Sum());
        }

        [Fact]
        public void Process_QuotedHomographs_ReceiveSamePosTagsAndPhonemesAsUnquoted()
        {
            using var temp = new TempTestDir();
            string posDir = temp.CreateSubDir("pos_quoted");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.weights.json"), "{}");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.tagdict.json"),
                "{\"I\":\"PRP\",\"read\":\"VBP\",\"it\":\"PRP\",\"yesterday\":\"NN\",\"will\":\"MD\"}");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.classes.json"),
                "[\"NN\",\"VBP\",\"VB\",\"VBD\"]");

            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "i AY1",
                "it IH1 T",
                "yesterday Y EH1 S T ER0 D EY2",
                "will W IH1 L"
            }));

            var g2p = new EnglishG2P(cmuPath, posTaggerDir: posDir);

            var pastUnquoted = g2p.Process("I read it yesterday");
            var pastAsciiQuoted = g2p.Process("I 'read' it yesterday");
            var pastCurlyQuoted = g2p.Process("I ‘read’ it yesterday");

            Assert.Equal(pastUnquoted.Phones, pastAsciiQuoted.Phones);
            Assert.Equal(pastUnquoted.Phones, pastCurlyQuoted.Phones);
            Assert.Contains("EH1", pastAsciiQuoted.Phones);
            Assert.DoesNotContain("IY1", pastAsciiQuoted.Phones);

            var futureUnquoted = g2p.Process("I will read it");
            var futureAsciiQuoted = g2p.Process("I will 'read' it");
            var futureCurlyQuoted = g2p.Process("I will ‘read’ it");

            Assert.Equal(futureUnquoted.Phones, futureAsciiQuoted.Phones);
            Assert.Equal(futureUnquoted.Phones, futureCurlyQuoted.Phones);
            Assert.Contains("IY1", futureAsciiQuoted.Phones);
            Assert.DoesNotContain("EH1", futureAsciiQuoted.Phones);
        }

        [Fact]
        public void Process_TrailingApostrophePossessives_ResolveViaBaseWord()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "students S T UW1 D AH0 N T S",
                "james JH EY1 M Z",
                "books B UH1 K S",
                "car K AA1 R"
            }));

            var g2p = new EnglishG2P(cmuPath);

            Assert.Equal(new[] { "S", "T", "UW1", "D", "AH0", "N", "T", "S" }, g2p.Process("students'").Phones);
            Assert.Equal(new[] { "JH", "EY1", "M", "Z" }, g2p.Process("James'").Phones);

            var phrase = g2p.Process("students' books");
            Assert.Equal(new[] { "S", "T", "UW1", "D", "AH0", "N", "T", "S", "B", "UH1", "K", "S" }, phrase.Phones);
            Assert.Equal(phrase.Phones.Count, phrase.Word2Ph.Sum());
            Assert.DoesNotContain("SP", phrase.Phones);
        }

        [Fact]
        public void Process_UppercaseAndCamelCasePossessives_PreserveBaseWordCasing()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "a AH0",
                "am AE1 M",
                "am's AE1 M Z",
                "open OW1 P AH0 N",
                "source S AO1 R S"
            }));
            string specialPath = temp.WriteFile("en_special_words.txt", "AI\tEY1 AY1\n");

            var g2p = new EnglishG2P(cmuPath, specialDictPath: specialPath);

            Assert.Equal(new[] { "EY1", "Z" }, g2p.Process("A's", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "EY1", "EH1", "M", "Z" }, g2p.Process("AM's").Phones);
            Assert.Equal(new[] { "P", "IY1", "EH1", "M", "Z" }, g2p.Process("PM's").Phones);
            Assert.Equal(new[] { "OW1", "P", "AH0", "N", "EY1", "AY1", "Z" }, g2p.Process("OpenAI's").Phones);
            Assert.Equal(new[] { "OW1", "P", "AH0", "N", "S", "AO1", "R", "S", "AH0", "Z" }, g2p.Process("OpenSource's").Phones);
        }

        [Fact]
        public void Process_ContractionsAndDictionaryElisions_RetainDictionaryPronunciations()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "don't D OW1 N T",
                "it's IH1 T S",
                "o'clock AH0 K L AA1 K",
                "'tis T IH1 Z",
                "'twas T W AH1 Z",
                "'em AH0 M",
                "'cause K AH0 Z",
                "goin' G OW1 AH0 N"
            }));

            var g2p = new EnglishG2P(cmuPath);

            Assert.Equal(new[] { "D", "OW1", "N", "T" }, g2p.Process("don't").Phones);
            Assert.Equal(new[] { "D", "OW1", "N", "T" }, g2p.Process("'don't'").Phones);
            Assert.Equal(new[] { "IH1", "T", "S" }, g2p.Process("it's").Phones);
            Assert.Equal(new[] { "AH0", "K", "L", "AA1", "K" }, g2p.Process("o'clock").Phones);
            Assert.Equal(new[] { "T", "IH1", "Z" }, g2p.Process("'tis").Phones);
            Assert.Equal(new[] { "T", "IH1", "Z" }, g2p.Process("''tis'").Phones);
            Assert.Equal(new[] { "T", "W", "AH1", "Z" }, g2p.Process("'twas").Phones);
            Assert.Equal(new[] { "AH0", "M", "SP" }, g2p.Process("'em").Phones);
            Assert.Equal(new[] { "K", "AH0", "Z" }, g2p.Process("'cause").Phones);
            Assert.Equal(new[] { "G", "OW1", "AH0", "N" }, g2p.Process("goin'").Phones);
        }

        #endregion

        #region EnglishPosTagger Exact Past-Marker Matching

        [Fact]
        public void PosTagger_RefineTags_UsesExactMatchNotSubstring()
        {
            using var temp = new TempTestDir();
            string posDir = CreateMinimalPosTaggerDir(temp);
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "i AY1",
                "about AH0 B AW1 T",
                "a AH0",
                "dragon D R AE1 G AH0 N",
                "elastic IH0 L AE1 S T IH0 K",
                "it IH1 T",
                "yesterday Y EH1 S T ER0 D EY2"
            }));

            var tagger = new EnglishPosTagger(posDir);

            // "dragon" contains "ago" and "elastic" contains "last", neither should trigger past-tense refinement.
            var dragonTags = tagger.Tag(new[] { "I", "read", "about", "a", "dragon" });
            Assert.Equal("VBP", dragonTags[1]);

            var elasticTags = tagger.Tag(new[] { "I", "read", "about", "elastic" });
            Assert.Equal("VBP", elasticTags[1]);

            // Exact token "yesterday" should refine "read" from VBP to VBD.
            var yesterdayTags = tagger.Tag(new[] { "I", "read", "it", "yesterday" });
            Assert.Equal("VBD", yesterdayTags[1]);

            // End-to-end homograph pronunciation check via EnglishG2P
            var g2p = new EnglishG2P(cmuPath, posTaggerDir: posDir);

            var presentRead = g2p.Process("I read about a dragon");
            Assert.Contains("IY1", presentRead.Phones);
            Assert.DoesNotContain("EH1", presentRead.Phones);

            var pastRead = g2p.Process("I read it yesterday");
            Assert.Contains("EH1", pastRead.Phones);
            Assert.DoesNotContain("IY1", pastRead.Phones);
        }

        [Fact]
        public void Process_SinglePhonemeCmuDictWords_AreAcceptedWithoutOovFallback()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "oh OW1",
                "eye AY1",
                "owe OW1",
                "awe AO1",
                "eight EY1 T",
                "five F AY1 V",
                "am AE1 M",
                "i AY1",
                "here HH IY1 R"
            }));

            var g2p = new EnglishG2P(cmuPath);

            Assert.Equal(new[] { "OW1", "SP", "SP" }, g2p.Process("oh").Phones);
            Assert.Equal(new[] { "AY1", "SP", "SP" }, g2p.Process("eye").Phones);
            Assert.Equal(new[] { "OW1", "SP", "SP" }, g2p.Process("owe").Phones);
            Assert.Equal(new[] { "AO1", "SP", "SP" }, g2p.Process("awe").Phones);

            // 8:05am -> "eight oh five AM" -> oh is OW1 and uppercase AM spells out EY1 EH1 M
            var timeAm = g2p.Process("8:05am");
            Assert.Equal(new[] { "EY1", "T", "OW1", "F", "AY1", "V", "EY1", "EH1", "M" }, timeAm.Phones);

            // Lowercase "am" still uses CMUDict verb pronunciation AE1 M
            var verbAm = g2p.Process("I am here");
            Assert.Equal(new[] { "AY1", "AE1", "M", "HH", "IY1", "R" }, verbAm.Phones);

            // Uppercase PM spells out P IY1 EH1 M
            var timePm = g2p.Process("8:05pm");
            Assert.Equal(new[] { "EY1", "T", "OW1", "F", "AY1", "V", "P", "IY1", "EH1", "M" }, timePm.Phones);

            // padShortInput: false suppresses sub-3-phoneme trailing SP padding while default Process preserves it
            Assert.Equal(new[] { "OW1" }, g2p.Process("oh", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "AY1" }, g2p.Process("I", priorityMode: null, padShortInput: false).Phones);
        }

        [Fact]
        public void Process_HyphenatedTokens_SplitIntoDictionaryWords()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "well W EH1 L",
                "known N OW1 N",
                "ray R EY1",
                "neck N EH1 K"
            }));

            var g2p = new EnglishG2P(cmuPath);

            var wellKnown = g2p.Process("well-known");
            Assert.Equal(new[] { "W", "EH1", "L", "N", "OW1", "N" }, wellKnown.Phones);

            var xray = g2p.Process("X-ray");
            Assert.Equal(new[] { "EH1", "K", "S", "R", "EY1" }, xray.Phones);

            var vneck = g2p.Process("V-neck");
            Assert.Equal(new[] { "V", "IY1", "N", "EH1", "K" }, vneck.Phones);
        }

        [Fact]
        public void Process_HyphenatedTokens_UseWholeWordDictionariesAndSubwordFallback()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "e-mail IY1 M EY1 L",
                "state S T EY1 T",
                "of AH1 V",
                "the DH AH0",
                "art AA1 R T",
                "hello HH AH0 L OW1",
                "world W ER1 L D"
            }));
            string customPath = temp.WriteFile("custom_dict.txt", "en\twi-fi\tW AY1 F AY1\n");
            string specialPath = temp.WriteFile("en_special_words.txt", "co-op\tK OW1 AA1 P\n");

            var g2p = new EnglishG2P(cmuPath, customDictPath: customPath, specialDictPath: specialPath);

            Assert.Equal(new[] { "W", "AY1", "F", "AY1" }, g2p.Process("Wi-Fi").Phones);
            Assert.Equal(new[] { "W", "AY1", "F", "AY1", "Z" }, g2p.Process("Wi-Fi's").Phones);
            Assert.Equal(new[] { "K", "OW1", "AA1", "P" }, g2p.Process("co-op").Phones);
            Assert.Equal(new[] { "IY1", "M", "EY1", "L" }, g2p.Process("e-mail").Phones);
            Assert.Equal(new[] { "S", "T", "EY1", "T", "AH1", "V", "DH", "AH0", "AA1", "R", "T" },
                g2p.Process("state-of-the-art").Phones);

            var expectedHelloWorld = new[] { "HH", "AH0", "L", "OW1", "W", "ER1", "L", "D" };
            Assert.Equal(expectedHelloWorld, g2p.Process("hello world").Phones);
            Assert.Equal(expectedHelloWorld, g2p.Process("hello-world").Phones);
            Assert.Equal(expectedHelloWorld, g2p.Process("hello - world").Phones);
            Assert.Equal(expectedHelloWorld, g2p.Process("hello--world").Phones);
            Assert.Equal(expectedHelloWorld, g2p.Process("hello–world").Phones);
            Assert.Equal(expectedHelloWorld, g2p.Process("hello—world").Phones);
        }

        [Fact]
        public void Process_SlashJoinedWordsAndAcronyms_SplitIntoSeparateDictionaryTokens()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "and AE1 N D",
                "or AO1 R",
                "read R IY1 D",
                "write R AY1 T",
                "i AY1",
                "o OW1",
                "one W AH1 N",
                "two T UW1",
                "half HH AE1 F",
                "hundred HH AH1 N D R AH0 D",
                "to T UW1",
                "kilometers K IH0 L AA1 M AH0 T ER0 Z",
                "per P ER1",
                "hour AW1 ER0",
                "october AA0 K T OW1 B ER0",
                "first F ER1 S T",
                "twenty T W EH1 N T IY0",
                "three TH R IY1"
            }));
            string specialPath = temp.WriteFile("en_special_words.txt", string.Join("\n", new[]
            {
                "tcp\tT IY1 S IY1 P IY1",
                "ip\tAY1 P IY1",
                "ci\tS IY1 AY1",
                "cd\tS IY1 D IY1"
            }));
            string segDir = temp.CreateSubDir("wordsegment");
            File.WriteAllText(Path.Combine(segDir, "unigrams.txt"), string.Join("\n", new[]
            {
                "and\t100000000",
                "or\t100000000",
                "io\t100000000",
                "tcpip\t100000000",
                "cicd\t100000000"
            }));
            File.WriteAllText(Path.Combine(segDir, "bigrams.txt"), string.Empty);

            string posDir = temp.CreateSubDir("pos_slash");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.weights.json"), "{}");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.tagdict.json"),
                "{\"read\":\"VB\",\"write\":\"VB\",\"I\":\"PRP\",\"it\":\"PRP\",\"yesterday\":\"NN\"}");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.classes.json"),
                "[\"NN\",\"VB\",\"VBP\",\"VBD\"]");

            var g2p = new EnglishG2P(cmuPath, posTaggerDir: posDir, wordSegmentDir: segDir, specialDictPath: specialPath);

            // Slash-joined words split into dictionary tokens (ASCII and fullwidth slash)
            Assert.Equal(new[] { "AE1", "N", "D", "AO1", "R" }, g2p.Process("and/or").Phones);
            Assert.Equal(new[] { "AE1", "N", "D", "AO1", "R" }, g2p.Process("and／or").Phones);

            // POS tagging runs on split tokens ("read" is tagged VB -> R IY1 D, "write" -> R AY1 T)
            Assert.Equal(new[] { "R", "IY1", "D", "R", "AY1", "T" }, g2p.Process("read/write").Phones);

            // Slash-joined acronyms resolve per token instead of fusing via word segmenter
            Assert.Equal(new[] { "T", "IY1", "S", "IY1", "P", "IY1", "AY1", "P", "IY1" }, g2p.Process("TCP/IP").Phones);
            Assert.Equal(new[] { "S", "IY1", "AY1", "S", "IY1", "D", "IY1" }, g2p.Process("CI/CD").Phones);
            Assert.Equal(new[] { "AY1", "OW1", "SP" }, g2p.Process("I/O").Phones);

            // Slash constructs handled by EnglishTextNormalizer still expand before slash splitting
            Assert.Equal("one half", g2p.Process("1/2").NormalizedText);
            Assert.Equal("one hundred kilometers per hour", g2p.Process("100km/h").NormalizedText);
            Assert.Equal("one to two kilometers per hour", g2p.Process("1-2 km/h").NormalizedText);
            Assert.Equal("October first, twenty twenty three", g2p.Process("10/1/2023").NormalizedText);
        }

        [Fact]
        public void PosTagger_RefineTags_ScopesToSentenceAndExcludesInfinitivesAndNonTimeLast()
        {
            using var temp = new TempTestDir();
            string posDir = temp.CreateSubDir("pos_refined");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.weights.json"), "{}");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.tagdict.json"),
                "{\"I\":\"PRP\",\"want\":\"VBP\",\"to\":\"TO\",\"read\":\"VB\",\"the\":\"DT\",\"last\":\"JJ\",\"chapter\":\"NN\"," +
                "\"went\":\"VBD\",\"there\":\"RB\",\"yesterday\":\"NN\",\"books\":\"NNS\",\"night\":\"NN\",\"it\":\"PRP\"," +
                "\"did\":\"VBD\",\"not\":\"RB\",\"will\":\"MD\"}");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.classes.json"),
                "[\"NN\",\"VBP\",\"VB\",\"VBD\"]");

            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "i AY1",
                "want W AA1 N T",
                "to T UW1",
                "the DH AH0",
                "last L AE1 S T",
                "chapter CH AE1 P T ER0",
                "went W EH1 N T",
                "there DH EH1 R",
                "yesterday Y EH1 S T ER0 D EY2",
                "books B UH1 K S",
                "night N AY1 T",
                "it IH1 T",
                "did D IH1 D",
                "not N AA1 T",
                "will W IH1 L"
            }));

            var tagger = new EnglishPosTagger(posDir);

            // "the last chapter" is not a time expression and "to read" is an infinitive -> stays VB
            var lastChapterTags = tagger.Tag(new[] { "I", "want", "to", "read", "the", "last", "chapter" });
            Assert.Equal("VB", lastChapterTags[3]);

            // Infinitive / modal / auxiliary complements must not become VBD even with "yesterday"
            var toReadYesterday = tagger.Tag(new[] { "I", "want", "to", "read", "it", "yesterday" });
            Assert.Equal("VB", toReadYesterday[3]);

            var didNotReadYesterday = tagger.Tag(new[] { "I", "did", "not", "read", "it", "yesterday" });
            Assert.Equal("VB", didNotReadYesterday[3]);

            var willReadYesterday = tagger.Tag(new[] { "I", "will", "read", "it", "yesterday" });
            Assert.Equal("VB", willReadYesterday[2]);

            // "last night" IS a past time expression -> "read" becomes VBD
            var lastNightTags = tagger.Tag(new[] { "I", "read", "it", "last", "night" });
            Assert.Equal("VBD", lastNightTags[1]);

            // End-to-end check: "I want to read the last chapter." uses present /ri:d/ (IY1), not /rEd/ (EH1)
            var g2p = new EnglishG2P(cmuPath, posTaggerDir: posDir);
            var chapterResult = g2p.Process("I want to read the last chapter.");
            Assert.Contains("IY1", chapterResult.Phones);
            Assert.DoesNotContain("EH1", chapterResult.Phones);

            // Cross-sentence isolation: "yesterday" in sentence 1 must not force "read" in sentence 2 to VBD
            var twoSentences = g2p.Process("I went there yesterday. I read books.");
            Assert.Contains("IY1", twoSentences.Phones);
        }

        #endregion

        #region EnglishNeuralG2P Symbol Filtering

        [Theory]
        [InlineData(0)] // <pad>
        [InlineData(1)] // <unk>
        [InlineData(2)] // <s>
        public void NeuralG2P_Predict_FiltersSpecialTokensAndAllowsCleanFallback(int specialTokenIdx)
        {
            using var temp = new TempTestDir();
            string npzPath = Path.Combine(temp.Root, $"special_{specialTokenIdx}.npz");
            CreateSyntheticNeuralModel(npzPath, firstStepIdx: specialTokenIdx, stopAfterFirstStep: false);

            var neural = new EnglishNeuralG2P();
            neural.LoadModel(npzPath);

            var predicted = neural.Predict("qz");
            Assert.Empty(predicted);

            // When wired into EnglishG2P, empty neural output falls back cleanly to _manualDict without UNK.
            var g2p = new EnglishG2P(cmuDictPath: string.Empty, neuralG2PModelPath: npzPath);
            var res = g2p.Process("qz");

            int unkId = Symbols.GetId("UNK");
            Assert.Equal(new[] { "K", "Y", "UW1", "Z", "IY1" }, res.Phones);
            Assert.All(res.PhoneIds, id => Assert.NotEqual(unkId, (int)id));
        }

        [Fact]
        public void NeuralG2P_Predict_NormalizesBareUwToUw1InMasterSymbolList()
        {
            using var temp = new TempTestDir();
            string npzPath = Path.Combine(temp.Root, "uw_model.npz");
            // Index 65 in EnglishNeuralG2P.Phonemes was bare "UW" and must emit "UW1".
            CreateSyntheticNeuralModel(npzPath, firstStepIdx: 65, stopAfterFirstStep: true);

            var neural = new EnglishNeuralG2P();
            neural.LoadModel(npzPath);

            var predicted = neural.Predict("foo");
            Assert.Equal(new[] { "UW1" }, predicted);
            Assert.NotEqual(Symbols.GetId("UNK"), Symbols.GetId(predicted[0]));
        }

        [Fact]

        public void NeuralG2P_Predict_SanitizesApostrophesAndNeverFeedsUnk()
        {
            using var temp = new TempTestDir();
            string npzPath = Path.Combine(temp.Root, "unk_detector.npz");
            CreateUnkDetectorNeuralModel(npzPath, cleanPhonemeIdx: 42 /* IY1 */, unkPhonemeIdx: 5 /* AA1 */);

            var neural = new EnglishNeuralG2P();
            neural.LoadModel(npzPath);

            // Sanity check: an actual out-of-alphabet character triggers _unkIdx -> AA1.
            Assert.Equal(new[] { "AA1" }, neural.Predict("brien#"));

            // Apostrophes and curly single quotes are stripped before encoding and never trigger _unkIdx.
            var baseline = neural.Predict("obrien");
            Assert.Equal(new[] { "IY1" }, baseline);
            Assert.Equal(baseline, neural.Predict("o'brien"));
            Assert.Equal(baseline, neural.Predict("'obrien'"));
            Assert.Equal(baseline, neural.Predict("‘obrien’"));
            Assert.Equal(baseline, neural.Predict("obrien'"));
        }

        [Fact]
        public void Process_CompoundSegmentation_GatesOnDictionaryAndMinLength_RoutesOovToNeuralG2P()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "water W AO1 T ER0",
                "fall F AO1 L",
                "token T OW1 K AH0 N",
                "wen W EH1 N",
                "ya Y AA1",
                "ll EH1 L",
                "all AO1 L",
                "q K Y UW1"
            }));
            string customPath = temp.WriteFile("custom_dict.txt", "en\tastra\tAE1 S T R AH0\n");
            string specialPath = temp.WriteFile("en_special_words.txt", "tts\tT IY1 T IY1 EH1 S\n");

            string segDir = temp.CreateSubDir("wordsegment");
            File.WriteAllText(Path.Combine(segDir, "unigrams.txt"), string.Join("\n", new[]
            {
                "water\t100000000",
                "fall\t100000000",
                "astra\t100000000",
                "tts\t100000000",
                "q\t100000000",
                "wen\t100000000",
                "kuber\t100000000",
                "netes\t100000000",
                "token\t100000000",
                "izing\t100000000",
                "ya\t100000000",
                "ll\t100000000",
                "y\t100000000",
                "all\t100000000"
            }));
            File.WriteAllText(Path.Combine(segDir, "bigrams.txt"), string.Join("\n", new[]
            {
                "water fall\t50000000",
                "ya ll\t50000000"
            }));

            string npzPath = Path.Combine(temp.Root, "neural_aa1.npz");
            // Index 5 in EnglishNeuralG2P.Phonemes is "AA1".
            CreateSyntheticNeuralModel(npzPath, firstStepIdx: 5, stopAfterFirstStep: true);

            var g2p = new EnglishG2P(
                cmuPath,
                neuralG2PModelPath: npzPath,
                customDictPath: customPath,
                wordSegmentDir: segDir,
                specialDictPath: specialPath);

            int unkId = Symbols.GetId("UNK");

            // Valid >=2-char dictionary-backed compounds succeed via Step 8
            var waterfall = g2p.Process("waterfall", priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "W", "AO1", "T", "ER0", "F", "AO1", "L" }, waterfall.Phones);
            Assert.Equal(waterfall.Phones.Count, waterfall.Word2Ph.Sum());

            var waterfallPossessive = g2p.Process("waterfall's", priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "W", "AO1", "T", "ER0", "F", "AO1", "L", "Z" }, waterfallPossessive.Phones);
            Assert.Equal(waterfallPossessive.Phones.Count, waterfallPossessive.Word2Ph.Sum());

            // Custom + special dictionary-backed compound succeeds via Step 8
            var astraTts = g2p.Process("astratts", priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "AE1", "S", "T", "R", "AH0", "T", "IY1", "T", "IY1", "EH1", "S" }, astraTts.Phones);
            Assert.Equal(astraTts.Phones.Count, astraTts.Word2Ph.Sum());

            // Rejected splits (1-char segment, unknown segment, or apostrophe contraction) route to neural G2P
            foreach (var oov in new[] { "qwen", "Kubernetes", "tokenizing", "y'all" })
            {
                var res = g2p.Process(oov, priorityMode: null, padShortInput: false);
                Assert.Equal(new[] { "AA1" }, res.Phones);
                Assert.Equal(res.Phones.Count, res.Word2Ph.Sum());
                Assert.All(res.PhoneIds, id => Assert.NotEqual(unkId, (int)id));
            }
        }

        [Fact]
        public void Process_FilteredAcronyms_SpellOutViaManualDict_AndRespectCustomAndSpecialOverrides()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "ae EY1",
                "ai AY1",
                "ar AA1 R",
                "ios IY1 OW0 S",
                "hud HH AH1 D",
                "os AA1 S",
                "a AH0",
                "i AY1",
                "o OW1",
                "open OW1 P AH0 N"
            }));

            string segDir = temp.CreateSubDir("wordsegment");
            File.WriteAllText(Path.Combine(segDir, "unigrams.txt"), string.Join("\n", new[]
            {
                "a\t100000000",
                "e\t100000000",
                "i\t100000000",
                "r\t100000000",
                "o\t100000000",
                "s\t100000000",
                "h\t100000000",
                "u\t100000000",
                "d\t100000000"
            }));
            File.WriteAllText(Path.Combine(segDir, "bigrams.txt"), string.Empty);

            string npzPath = Path.Combine(temp.Root, "neural_aa1.npz");
            CreateSyntheticNeuralModel(npzPath, firstStepIdx: 5, stopAfterFirstStep: true);

            var g2p = new EnglishG2P(cmuPath, neuralG2PModelPath: npzPath, wordSegmentDir: segDir);

            // Default Process("AI") pads short output with trailing SP
            var aiPadded = g2p.Process("AI");
            Assert.Equal(new[] { "EY1", "AY1", "SP" }, aiPadded.Phones);
            Assert.Equal(aiPadded.Phones.Count, aiPadded.Word2Ph.Sum());

            Assert.Equal(new[] { "EY1", "AY1" }, g2p.Process("AI", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "EY1", "AY1" }, g2p.Process("ai", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "EY1", "IY1" }, g2p.Process("AE", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "EY1", "AA1", "R" }, g2p.Process("AR", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "AY1", "OW1", "EH1", "S" }, g2p.Process("iOS", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "EY1", "CH", "Y", "UW1", "D", "IY1" }, g2p.Process("HUD", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "OW1", "EH1", "S" }, g2p.Process("OS", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "OW1", "P", "AH0", "N", "EY1", "AY1" }, g2p.Process("OpenAI", priorityMode: null, padShortInput: false).Phones);

            // Custom and special dictionaries still take precedence over filtered-acronym spell-out
            string customPath = temp.WriteFile("custom_dict.txt", "en\tai\tAA1 IY1\n");
            string specialPath = temp.WriteFile("en_special_words.txt", "ios\tAY1 OW1 S\n");
            var g2pWithOverrides = new EnglishG2P(
                cmuPath,
                neuralG2PModelPath: npzPath,
                customDictPath: customPath,
                wordSegmentDir: segDir,
                specialDictPath: specialPath);

            Assert.Equal(new[] { "AA1", "IY1" }, g2pWithOverrides.Process("AI", priorityMode: null, padShortInput: false).Phones);
            Assert.Equal(new[] { "AY1", "OW1", "S" }, g2pWithOverrides.Process("iOS", priorityMode: null, padShortInput: false).Phones);
        }

        [Fact]
        public void Process_PriorityModes_PreservedWithGatedSegmentation()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "hello HH AH0 L OW1",
                "water W AO1 T ER0",
                "fall F AO1 L",
                "wen W EH1 N"
            }));

            string segDir = temp.CreateSubDir("wordsegment");
            File.WriteAllText(Path.Combine(segDir, "unigrams.txt"), string.Join("\n", new[]
            {
                "water\t100000000",
                "fall\t100000000",
                "q\t100000000",
                "wen\t100000000"
            }));
            File.WriteAllText(Path.Combine(segDir, "bigrams.txt"), "water fall\t50000000\n");

            string npzPath = Path.Combine(temp.Root, "neural_aa1.npz");
            CreateSyntheticNeuralModel(npzPath, firstStepIdx: 5, stopAfterFirstStep: true);

            var g2p = new EnglishG2P(cmuPath, neuralG2PModelPath: npzPath, wordSegmentDir: segDir);

            // PriorityMode 1 (dictionary-only): skips neural G2P, falls back to letter spell-out on rejected split
            var qwenDictOnly = g2p.Process("qwen", priorityMode: 1, padShortInput: false);
            Assert.Equal(new[] { "K", "Y", "UW1", "D", "AH1", "B", "L", "Y", "UW1", "IY1", "EH1", "N" }, qwenDictOnly.Phones);

            // PriorityMode 1 still resolves dictionary-backed compounds
            var waterfallDictOnly = g2p.Process("waterfall", priorityMode: 1, padShortInput: false);
            Assert.Equal(new[] { "W", "AO1", "T", "ER0", "F", "AO1", "L" }, waterfallDictOnly.Phones);

            // PriorityMode 2 (model-first): calls neural G2P before CMUDict, acronyms, and segmentation
            Assert.Equal(new[] { "AA1" }, g2p.Process("hello", priorityMode: 2, padShortInput: false).Phones);
            Assert.Equal(new[] { "AA1" }, g2p.Process("AI", priorityMode: 2, padShortInput: false).Phones);
            Assert.Equal(new[] { "AA1" }, g2p.Process("waterfall", priorityMode: 2, padShortInput: false).Phones);

        }

        [Fact]
        public void Process_CompactAndSpacedTimesVersionsAndMultiPartAlphanumerics()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "i AY1",
                "am AE1 M",
                "one W AH1 N",
                "two T UW1",
                "three TH R IY1",
                "four F AO1 R",
                "five F AY1 V",
                "nine N AY1 N",
                "ten T EH1 N",
                "twelve T W EH1 L V",
                "point P OY1 N T",
                "upgrade AH0 P G R EY1 D",
                "from F R AH1 M",
                "to T UW1",
                "at AE1 T"
            }));

            var g2p = new EnglishG2P(cmuPath);

            // Compact and spaced AM/PM emit EY1 EH1 M / P IY1 EH1 M
            Assert.Equal(new[] { "N", "AY1", "N", "EY1", "EH1", "M" }, g2p.Process("9am").Phones);
            Assert.Equal(new[] { "N", "AY1", "N", "EY1", "EH1", "M" }, g2p.Process("9 am").Phones);
            Assert.Equal(new[] { "T", "EH1", "N", "P", "IY1", "EH1", "M" }, g2p.Process("10pm").Phones);
            Assert.Equal(new[] { "T", "EH1", "N", "P", "IY1", "EH1", "M" }, g2p.Process("10 pm").Phones);

            // Standalone lowercase "am" still resolves to verb AE1 M
            Assert.Equal(new[] { "AY1", "AE1", "M" }, g2p.Process("I am").Phones);

            // Versions emit no internal period tokens
            var v25 = g2p.Process("v2.5");
            Assert.DoesNotContain(".", v25.Phones);
            Assert.Equal(new[] { "V", "IY1", "T", "UW1", "P", "OY1", "N", "T", "F", "AY1", "V" }, v25.Phones);

            var semver = g2p.Process("1.2.3");
            Assert.DoesNotContain(".", semver.Phones);
            Assert.Equal(new[] { "W", "AH1", "N", "P", "OY1", "N", "T", "T", "UW1", "P", "OY1", "N", "T", "TH", "R", "IY1" }, semver.Phones);

            // Trailing sentence period is preserved as a single final "." phoneme
            var sentence = g2p.Process("Upgrade from v1.2.3 to GPT3.5 at 9am.");
            Assert.Equal(1, sentence.Phones.Count(p => p == "."));
            Assert.Equal(".", sentence.Phones.Last());

            // Multi-part alphanumerics retain spoken digit phonemes
            Assert.Equal(new[] { "EY1", "CH", "T", "UW1", "OW1" }, g2p.Process("H2O").Phones);
            Assert.Equal(new[] { "JH", "IY1", "T", "UW1", "P", "IY1" }, g2p.Process("G2P").Phones);
            Assert.Equal(new[] { "B", "IY1", "T", "UW1", "B", "IY1" }, g2p.Process("B2B").Phones);
            Assert.Equal(new[] { "JH", "IY1", "P", "IY1", "T", "IY1", "F", "AO1", "R", "OW1" }, g2p.Process("GPT4o").Phones);
            Assert.Equal(new[] { "EH1", "M", "P", "IY1", "TH", "R", "IY1", "EH1", "S" }, g2p.Process("MP3s").Phones);
        }

        [Fact]
        public void SpellOut_DefensiveDigitFallback_EmitsDigitPhonemesInsteadOfDropping()
        {
            using var temp = new TempTestDir();
            string npzPath = Path.Combine(temp.Root, "uw_model.npz");
            // Even when a neural G2P model is loaded, tokens with unexpanded digits must fall back to spell-out.
            CreateSyntheticNeuralModel(npzPath, firstStepIdx: 65, stopAfterFirstStep: true);

            var g2p = new EnglishG2P(cmuDictPath: string.Empty, neuralG2PModelPath: npzPath);

            int unkId = Symbols.GetId("UNK");
            for (char d = '0'; d <= '9'; d++)
            {
                var res = g2p.ProcessSingleLetter(d);
                Assert.NotEmpty(res.Phones);
                Assert.DoesNotContain("SP", res.Phones);
                Assert.All(res.Phones, ph => Assert.NotEqual(unkId, Symbols.GetId(ph)));
            }

            // Direct QueryWord call with unexpanded digits (default mode and model-first mode)
            Assert.Equal(new[] { "EY1", "CH", "T", "UW1", "OW1" }, g2p.QueryWord("H2O", null, priorityMode: 0));
            Assert.Equal(new[] { "JH", "IY1", "T", "UW1", "P", "IY1" }, g2p.QueryWord("G2P", null, priorityMode: 2));
            Assert.Equal(
                new[] { "EH1", "K", "S", "Z", "IH1", "R", "OW0", "N", "AY1", "N" },
                g2p.QueryWord("x09", null, priorityMode: 0));

            // End-to-end Process with an underscore-attached digit that bypasses normalizer word boundaries
            var underscoreDigit = g2p.Process("x_2");
            Assert.Equal(new[] { "EH1", "K", "S", "T", "UW1" }, underscoreDigit.Phones);
            Assert.All(underscoreDigit.PhoneIds, id => Assert.NotEqual(unkId, (int)id));
        }

        #endregion

        #region Test Helpers

        private static string CreateMinimalPosTaggerDir(TempTestDir temp)
        {
            string posDir = temp.CreateSubDir("pos");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.weights.json"), "{}");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.tagdict.json"),
                "{\"I\":\"PRP\",\"read\":\"VBP\",\"about\":\"IN\",\"a\":\"DT\",\"dragon\":\"NN\",\"elastic\":\"JJ\",\"it\":\"PRP\",\"yesterday\":\"NN\"}");
            File.WriteAllText(Path.Combine(posDir, "averaged_perceptron_tagger_eng.classes.json"),
                "[\"NN\",\"VBP\",\"VBD\"]");
            return posDir;
        }

        private static void CreateSyntheticNeuralModel(string npzPath, int firstStepIdx, bool stopAfterFirstStep)
        {
            const int graphemeCount = 29;
            const int phonemeCount = 74;
            const int eosIdx = 3; // "</s>"

            float[] decEmb = new float[phonemeCount];
            float[] decWIh = new float[3];
            float[] decBIh = new float[3];
            float[] fcW = new float[phonemeCount];
            float[] fcB = new float[phonemeCount];

            fcB[firstStepIdx] = 5.0f;

            if (stopAfterFirstStep)
            {
                // On step 0, input is dec_emb[<s>=2] == 0 => h = 0 => logits = fcB => picks firstStepIdx.
                // On step 1, input is dec_emb[firstStepIdx] == 1 => h = tanh(10) ~ 1 => logits[eos] = 10 > 5 => stops.
                decEmb[firstStepIdx] = 1.0f;
                decBIh[1] = -10.0f; // z ~ 0 so h_new ~ n
                decWIh[2] = 10.0f;  // n = tanh(10 * x)
                fcW[eosIdx] = 10.0f;
            }

            using var archive = ZipFile.Open(npzPath, ZipArchiveMode.Create);
            WriteNpyEntry(archive, "enc_emb.npy", new float[graphemeCount], new[] { graphemeCount, 1 });
            WriteNpyEntry(archive, "enc_w_ih.npy", new float[3], new[] { 3, 1 });
            WriteNpyEntry(archive, "enc_w_hh.npy", new float[3], new[] { 3, 1 });
            WriteNpyEntry(archive, "enc_b_ih.npy", new float[3], new[] { 3 });
            WriteNpyEntry(archive, "enc_b_hh.npy", new float[3], new[] { 3 });

            WriteNpyEntry(archive, "dec_emb.npy", decEmb, new[] { phonemeCount, 1 });
            WriteNpyEntry(archive, "dec_w_ih.npy", decWIh, new[] { 3, 1 });
            WriteNpyEntry(archive, "dec_w_hh.npy", new float[3], new[] { 3, 1 });
            WriteNpyEntry(archive, "dec_b_ih.npy", decBIh, new[] { 3 });
            WriteNpyEntry(archive, "dec_b_hh.npy", new float[3], new[] { 3 });

            WriteNpyEntry(archive, "fc_w.npy", fcW, new[] { phonemeCount, 1 });
            WriteNpyEntry(archive, "fc_b.npy", fcB, new[] { phonemeCount });
        }

        /// <summary>
        /// Builds a 1-hidden-unit synthetic GRU where enc_emb[unk=1] == 10.0 and all other graphemes are 0.0.
        /// If _unkIdx is ever encoded, encoder hidden state becomes ~1.0 -> decoder picks unkPhonemeIdx;
        /// otherwise encoder hidden state stays 0.0 -> decoder picks cleanPhonemeIdx.
        /// </summary>
        private static void CreateUnkDetectorNeuralModel(string npzPath, int cleanPhonemeIdx, int unkPhonemeIdx)
        {
            const int graphemeCount = 29;
            const int phonemeCount = 74;
            const int unkGraphemeIdx = 1;
            const int eosIdx = 3; // "</s>"

            float[] encEmb = new float[graphemeCount];
            encEmb[unkGraphemeIdx] = 10.0f;

            // Encoder GRU:
            // - r = sigmoid(0) = 0.5
            // - z = sigmoid(5 - 2 * x): when x == 0, z ~ 0.993 (preserves h); when x == 10, z ~ 0 (updates h to n)
            // - n = tanh(10 * x): when x == 10, n = 1.0
            // So h stays 0 if <unk> is never seen, and latches to ~1.0 if <unk> appears anywhere in the word.
            float[] encWIh = { 0.0f, -2.0f, 10.0f };
            float[] encWHh = { 0.0f, 0.0f, 0.0f };
            float[] encBIh = { 0.0f, 5.0f, 0.0f };
            float[] encBHh = { 0.0f, 0.0f, 0.0f };

            // Decoder GRU:
            // Step 0: dec_emb[<s>=2] == 0 -> z ~ 1 (preserves encoder h).
            // Step 1: dec_emb[clean/unk] == -10 -> z ~ 0, n = -1 -> h becomes -1 -> fc picks </s> and stops.
            float[] decEmb = new float[phonemeCount];
            decEmb[cleanPhonemeIdx] = -10.0f;
            decEmb[unkPhonemeIdx] = -10.0f;
            float[] decWIh = { 0.0f, 2.0f, 10.0f };
            float[] decWHh = { 0.0f, 0.0f, 0.0f };
            float[] decBIh = { 0.0f, 5.0f, 0.0f };
            float[] decBHh = { 0.0f, 0.0f, 0.0f };

            // Linear head:
            // h ~ 0  => logits[clean] = 5, logits[unk] = 0, logits[eos] = 0  => cleanPhonemeIdx
            // h ~ 1  => logits[clean] = 5, logits[unk] = 15, logits[eos] = -15 => unkPhonemeIdx
            // h ~ -1 => logits[clean] = 5, logits[unk] = -15, logits[eos] = 15 => eosIdx
            float[] fcW = new float[phonemeCount];
            float[] fcB = new float[phonemeCount];
            fcB[cleanPhonemeIdx] = 5.0f;
            fcW[unkPhonemeIdx] = 15.0f;
            fcW[eosIdx] = -15.0f;

            using var archive = ZipFile.Open(npzPath, ZipArchiveMode.Create);
            WriteNpyEntry(archive, "enc_emb.npy", encEmb, new[] { graphemeCount, 1 });
            WriteNpyEntry(archive, "enc_w_ih.npy", encWIh, new[] { 3, 1 });
            WriteNpyEntry(archive, "enc_w_hh.npy", encWHh, new[] { 3, 1 });
            WriteNpyEntry(archive, "enc_b_ih.npy", encBIh, new[] { 3 });
            WriteNpyEntry(archive, "enc_b_hh.npy", encBHh, new[] { 3 });

            WriteNpyEntry(archive, "dec_emb.npy", decEmb, new[] { phonemeCount, 1 });
            WriteNpyEntry(archive, "dec_w_ih.npy", decWIh, new[] { 3, 1 });
            WriteNpyEntry(archive, "dec_w_hh.npy", decWHh, new[] { 3, 1 });
            WriteNpyEntry(archive, "dec_b_ih.npy", decBIh, new[] { 3 });
            WriteNpyEntry(archive, "dec_b_hh.npy", decBHh, new[] { 3 });

            WriteNpyEntry(archive, "fc_w.npy", fcW, new[] { phonemeCount, 1 });
            WriteNpyEntry(archive, "fc_b.npy", fcB, new[] { phonemeCount });
        }

        private static void WriteNpyEntry(ZipArchive archive, string entryName, float[] data, int[] shape)
        {
            var entry = archive.CreateEntry(entryName);
            using var stream = entry.Open();

            // NPY v1.0 header
            byte[] magic = { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y' };
            byte[] version = { 1, 0 };
            string shapeStr = shape.Length == 1 ? $"({shape[0]},)" : $"({string.Join(", ", shape)})";
            string header = $"{{'descr': '<f4', 'fortran_order': False, 'shape': {shapeStr}, }}\n";
            byte[] headerBytes = Encoding.ASCII.GetBytes(header);
            byte[] headerLenBytes = BitConverter.GetBytes((ushort)headerBytes.Length);

            stream.Write(magic, 0, magic.Length);
            stream.Write(version, 0, version.Length);
            stream.Write(headerLenBytes, 0, headerLenBytes.Length);
            stream.Write(headerBytes, 0, headerBytes.Length);

            byte[] dataBytes = new byte[data.Length * sizeof(float)];
            Buffer.BlockCopy(data, 0, dataBytes, 0, dataBytes.Length);
            stream.Write(dataBytes, 0, dataBytes.Length);
        }

        [Fact]
        public void Process_AdjacentSpelledOutAcronyms_InsertSingleBoundarySp()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "ort AO1 R T",
                "cpu S IY2 P IY2 Y UW1",
                "what W AH1 T",
                "are AA1 R",
                "you Y UW1",
                "doing D UW1 IH0 NG",
                "hello HH AH0 L OW1",
                "world W ER1 L D",
                "i AY1",
                "am AE1 M",
                "us AH1 S",
                "it IH1 T",
                "vulkan V AH1 L K AH0 N"
            }));
            string specialPath = temp.WriteFile("en_special_words.txt", "onnx\tAA1 N IH1 K S\n");

            var g2p = new EnglishG2P(cmuPath, specialDictPath: specialPath);

            // Dictionary-backed known acronyms: exactly one SP between ORT and CPU.
            var ortCpu = g2p.Process("ORT CPU", priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "AO1", "R", "T", "SP", "S", "IY2", "P", "IY2", "Y", "UW1" }, ortCpu.Phones);
            Assert.Equal(ortCpu.Phones.Count, ortCpu.Word2Ph.Sum());
            Assert.Equal(1, ortCpu.Phones.Count(p => p == "SP"));

            // Special-dict known acronym ONNX also gets a single boundary SP before CPU.
            var onnxCpu = g2p.Process("ONNX CPU", priorityMode: null, padShortInput: false);
            Assert.Equal(new[] { "AA1", "N", "IH1", "K", "S", "SP", "S", "IY2", "P", "IY2", "Y", "UW1" }, onnxCpu.Phones);
            Assert.Equal(onnxCpu.Phones.Count, onnxCpu.Word2Ph.Sum());
            Assert.Equal(1, onnxCpu.Phones.Count(p => p == "SP"));

            // Punctuation already separates tokens; do not add another SP.
            var punctuated = g2p.Process("ORT, CPU", priorityMode: null, padShortInput: false);
            Assert.DoesNotContain("SP", punctuated.Phones);
            Assert.Equal(punctuated.Phones.Count, punctuated.Word2Ph.Sum());
        }

        [Fact]
        public void Process_AdjacentOovSpelledOutAcronyms_InsertSingleBoundarySpAndKeepAlignment()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Empty);
            var g2p = new EnglishG2P(cmuPath);

            // Reproduces the issue shape: ORT (5 phones) + CPU (6 phones) without any separator.
            var res = g2p.Process("ORT CPU", priorityMode: null, padShortInput: false);
            Assert.Equal(12, res.Phones.Count);
            Assert.Equal(1, res.Phones.Count(p => p == "SP"));
            Assert.Equal("SP", res.Phones[5]);
            Assert.Equal(res.Phones.Count, res.Word2Ph.Sum());
            Assert.Equal(2, res.Word2Ph.Length);
            Assert.DoesNotContain(res.PhoneIds, id => id == Symbols.GetId("UNK"));
        }

        [Fact]
        public void Process_OrdinaryUppercaseWordsAndSingleAcronyms_DoNotInsertSp()
        {
            using var temp = new TempTestDir();
            string cmuPath = temp.WriteFile("cmudict.dict", string.Join("\n", new[]
            {
                "ort AO1 R T",
                "cpu S IY2 P IY2 Y UW1",
                "what W AH1 T",
                "are AA1 R",
                "you Y UW1",
                "doing D UW1 IH0 NG",
                "hello HH AH0 L OW1",
                "world W ER1 L D",
                "i AY1",
                "am AE1 M",
                "us AH1 S",
                "it IH1 T",
                "vulkan V AH1 L K AH0 N"
            }));

            var g2p = new EnglishG2P(cmuPath);

            foreach (string input in new[]
            {
                "WHAT ARE YOU DOING",
                "HELLO WORLD",
                "I AM",
                "US IT",
                "ORT",
                "CPU",
                "Vulkan GPU"
            })
            {
                var res = g2p.Process(input, priorityMode: null, padShortInput: false);
                Assert.DoesNotContain("SP", res.Phones);
                Assert.Equal(res.Phones.Count, res.Word2Ph.Sum());
            }
        }

        private sealed class TempTestDir : IDisposable
        {
            public string Root { get; } = Path.Combine(Path.GetTempPath(), $"astratts_en_g2p_{Guid.NewGuid():N}");

            public TempTestDir()
            {
                Directory.CreateDirectory(Root);
            }

            public string CreateSubDir(string name)
            {
                string path = Path.Combine(Root, name);
                Directory.CreateDirectory(path);
                return path;
            }

            public string WriteFile(string name, string content)
            {
                string path = Path.Combine(Root, name);
                File.WriteAllText(path, content);
                return path;
            }

            public void Dispose()
            {
                try { Directory.Delete(Root, recursive: true); } catch { }
            }
        }

        #endregion
    }
}

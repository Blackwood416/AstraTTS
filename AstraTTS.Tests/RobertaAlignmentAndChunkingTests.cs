using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.BERT;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// Verifies character-offset span alignment, zero-row preservation for SP / native tags,
    /// sliding-window chunking above 512 tokens, and structured BERT warning logging in TtsEngineV2.
    /// </summary>
    public class RobertaAlignmentAndChunkingTests : IDisposable
    {
        private const int Hidden = 1024;
        private readonly string _tempDir;
        private readonly string _tokenizerPath;

        // Token IDs in our minimal BertWordPiece tokenizer.json
        private const int IdUnk = 0;
        private const int IdCls = 101;
        private const int IdSep = 102;
        private const int IdNi = 1001;
        private const int IdHao = 1002;
        private const int IdShi = 1003;
        private const int IdJie = 1004;
        private const int IdDot = 1005;
        private const int IdEllipsis = 1006;
        private const int IdLBrace = 1007;
        private const int IdRBrace = 1008;
        private const int IdNiAscii = 1009;
        private const int IdHaoAscii = 1010;
        private const int IdSub3 = 1011;
        private const int IdJin = 1012;
        private const int IdTian = 1013;

        private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

        public RobertaAlignmentAndChunkingTests()
        {
            _tempDir = Path.Combine(Path.GetTempPath(), $"astratts_bert_align_{Guid.NewGuid():N}");
            Directory.CreateDirectory(_tempDir);
            _tokenizerPath = Path.Combine(_tempDir, "tokenizer.json");
            File.WriteAllText(_tokenizerPath, BuildMinimalChineseWordPieceTokenizerJson(), Utf8NoBom);
        }

        public void Dispose()
        {
            try { Directory.Delete(_tempDir, recursive: true); } catch { }
        }

        /// <summary>
        /// Deterministic mock IBertEncoder that enforces SafetensorsBertEncoder.MaxPositions (512)
        /// and writes each token's ID into channel 0 (and a non-zero signature into channel 1)
        /// so tests can verify exact token-to-phoneme alignment.
        /// </summary>
        private sealed class TokenIdEchoBertEncoder : IBertEncoder
        {
            public string ComputeBackend => "MockEcho";
            public ConcurrentBag<int> ObservedSequenceLengths { get; } = new();

            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
            {
                if (inputIds.Length > SafetensorsBertEncoder.MaxPositions)
                    throw new ArgumentException($"sequence length {inputIds.Length} exceeds max positions {SafetensorsBertEncoder.MaxPositions}");
                ObservedSequenceLengths.Add(inputIds.Length);

                var hidden = new float[inputIds.Length * Hidden];
                for (int i = 0; i < inputIds.Length; i++)
                {
                    hidden[i * Hidden] = inputIds[i];
                    hidden[i * Hidden + 1] = i + 1; // position within window (always > 0)
                }
                return hidden;
            }

            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats)
            {
                if (inputIds.Length > SafetensorsBertEncoder.MaxPositions)
                    throw new ArgumentException($"sequence length {inputIds.Length} exceeds max positions {SafetensorsBertEncoder.MaxPositions}");
                int expectedRepeats = Math.Max(0, inputIds.Length - 2);
                if (repeats.Length != expectedRepeats)
                    throw new ArgumentException($"repeats length {repeats.Length} != expected {expectedRepeats}");

                var hidden = Encode(inputIds, attentionMask, new long[inputIds.Length]);
                int total = (int)repeats.Sum();
                var result = new float[total * Hidden];
                int dst = 0;
                for (int i = 0; i < repeats.Length; i++)
                {
                    for (int r = 0; r < repeats[i]; r++)
                    {
                        Array.Copy(hidden, (i + 1) * Hidden, result, dst * Hidden, Hidden);
                        dst++;
                    }
                }
                return result;
            }
        }

        private sealed class ThrowingBertEncoder : IBertEncoder
        {
            private readonly Exception _toThrow;
            public ThrowingBertEncoder(Exception toThrow) => _toThrow = toThrow;
            public string ComputeBackend => "MockThrowing";
            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds) => throw _toThrow;
            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats) => throw _toThrow;
        }

        private static string BuildMinimalChineseWordPieceTokenizerJson()
        {
            // Minimal HuggingFace BertWordPiece tokenizer matching Chinese RoBERTa behavior:
            // - Whitespace is dropped during pre-tokenization
            // - Each CJK character is tokenized individually
            // - Punctuation ("...", "……") and "{ni3}" are split into separate tokens
            return $$"""
            {
              "version": "1.0",
              "truncation": null,
              "padding": null,
              "added_tokens": [
                { "id": {{IdUnk}}, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": {{IdCls}}, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": {{IdSep}}, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
              ],
              "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
              },
              "pre_tokenizer": {
                "type": "BertPreTokenizer"
              },
              "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                  { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                  { "Sequence": { "id": "A", "type_id": 0 } },
                  { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }
                ],
                "pair": [
                  { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                  { "Sequence": { "id": "A", "type_id": 0 } },
                  { "SpecialToken": { "id": "[SEP]", "type_id": 0 } },
                  { "Sequence": { "id": "B", "type_id": 1 } },
                  { "SpecialToken": { "id": "[SEP]", "type_id": 1 } }
                ],
                "special_tokens": {
                  "[CLS]": { "id": "[CLS]", "ids": [{{IdCls}}], "tokens": ["[CLS]"] },
                  "[SEP]": { "id": "[SEP]", "ids": [{{IdSep}}], "tokens": ["[SEP]"] }
                }
              },
              "decoder": {
                "type": "WordPiece",
                "prefix": "##",
                "cleanup": true
              },
              "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                  "[UNK]": {{IdUnk}},
                  "[CLS]": {{IdCls}},
                  "[SEP]": {{IdSep}},
                  "你": {{IdNi}},
                  "好": {{IdHao}},
                  "世": {{IdShi}},
                  "界": {{IdJie}},
                  ".": {{IdDot}},
                  "…": {{IdEllipsis}},
                  "{": {{IdLBrace}},
                  "}": {{IdRBrace}},
                  "ni": {{IdNiAscii}},
                  "hao": {{IdHaoAscii}},
                  "##3": {{IdSub3}},
                  "今": {{IdJin}},
                  "天": {{IdTian}}
                }
              }
            }
            """;
        }

        private static bool IsZeroRow(float[,] matrix, int row)
        {
            int cols = matrix.GetLength(1);
            for (int c = 0; c < cols; c++)
            {
                if (matrix[row, c] != 0f) return false;
            }
            return true;
        }

        [Fact]
        public void Spaces_PreserveZeroRowForSp_AndDoNotShiftDownstreamPhonemes()
        {
            var encoder = new TokenIdEchoBertEncoder();
            using var extractor = new RobertaFeatureExtractor("unused.onnx", _tokenizerPath, null, encoder);

            // "你好 世界" -> phones: [n, i2, h, ao3, SP, sh, ir4, j, ie4] (9 phones)
            string text = "你好 世界";
            int[] word2ph = { 2, 2, 1, 2, 2 };
            PhoneSpan[] spans =
            {
                new(0, 1, 0, 2, ZeroBert: false),
                new(1, 2, 2, 2, ZeroBert: false),
                new(2, 3, 4, 1, ZeroBert: true),  // space -> SP
                new(3, 4, 5, 2, ZeroBert: false),
                new(4, 5, 7, 2, ZeroBert: false),
            };

            // Verify both explicit PhoneSpans and 2-arg fallback Prepare(text, word2ph)
            foreach (var feat in new[] { extractor.Extract(text, word2ph, spans), extractor.Extract(text, word2ph) })
            {
                Assert.Equal(9, feat.GetLength(0));
                Assert.Equal(Hidden, feat.GetLength(1));

                Assert.Equal(IdNi, feat[0, 0]);
                Assert.Equal(IdNi, feat[1, 0]);
                Assert.Equal(IdHao, feat[2, 0]);
                Assert.Equal(IdHao, feat[3, 0]);
                Assert.True(IsZeroRow(feat, 4), "SP slot for whitespace must remain all zeros");
                Assert.Equal(IdShi, feat[5, 0]);
                Assert.Equal(IdShi, feat[6, 0]);
                Assert.Equal(IdJie, feat[7, 0]);
                Assert.Equal(IdJie, feat[8, 0]);
            }
        }

        [Fact]
        public void TrailingSpaces_WithUtf8BytesLessThanOrEqualToTextLength_StillAlignsAccurately()
        {
            var encoder = new TokenIdEchoBertEncoder();
            using var extractor = new RobertaFeatureExtractor("unused.onnx", _tokenizerPath, null, encoder);

            // "你好     ": text.Length = 7, UTF-8 offsets for 你=[0,3), 好=[3,6) where max end (6) <= text.Length (7)
            string text = "你好     ";
            int[] word2ph = { 2, 2, 1 };
            PhoneSpan[] spans =
            {
                new(0, 1, 0, 2, ZeroBert: false),
                new(1, 2, 2, 2, ZeroBert: false),
                new(2, 7, 4, 1, ZeroBert: true),
            };

            var feat = extractor.Extract(text, word2ph, spans);
            Assert.Equal(5, feat.GetLength(0));
            Assert.Equal(IdNi, feat[0, 0]);
            Assert.Equal(IdNi, feat[1, 0]);
            Assert.Equal(IdHao, feat[2, 0]);
            Assert.Equal(IdHao, feat[3, 0]);
            Assert.True(IsZeroRow(feat, 4));
        }

        [Theory]
        [InlineData("你好...世界", 2, 5)]
        [InlineData("你好……世界", 2, 4)]
        public void RepeatedPunctuation_DoesNotShiftDownstreamChinesePhonemes(string text, int puncStart, int puncEnd)
        {
            var encoder = new TokenIdEchoBertEncoder();
            using var extractor = new RobertaFeatureExtractor("unused.onnx", _tokenizerPath, null, encoder);

            // ChineseG2P emits a single SP phoneme (word2ph=1) for multi-char punctuation ("..." / "……")
            int[] word2ph = { 2, 2, 1, 2, 2 };
            PhoneSpan[] spans =
            {
                new(0, 1, 0, 2, ZeroBert: false),
                new(1, 2, 2, 2, ZeroBert: false),
                new(puncStart, puncEnd, 4, 1, ZeroBert: true),
                new(puncEnd, puncEnd + 1, 5, 2, ZeroBert: false),
                new(puncEnd + 1, puncEnd + 2, 7, 2, ZeroBert: false),
            };

            foreach (var feat in new[] { extractor.Extract(text, word2ph, spans), extractor.Extract(text, word2ph) })
            {
                Assert.Equal(9, feat.GetLength(0));
                Assert.Equal(IdNi, feat[0, 0]);
                Assert.Equal(IdNi, feat[1, 0]);
                Assert.Equal(IdHao, feat[2, 0]);
                Assert.Equal(IdHao, feat[3, 0]);
                Assert.True(IsZeroRow(feat, 4), $"Multi-char punctuation in '{text}' should keep SP slot zeroed");
                Assert.Equal(IdShi, feat[5, 0]);
                Assert.Equal(IdShi, feat[6, 0]);
                Assert.Equal(IdJie, feat[7, 0]);
                Assert.Equal(IdJie, feat[8, 0]);
            }
        }

        [Fact]
        public void NativePhonemeTags_BypassWordPieceSplitting_AndKeepSurroundingTokensAligned()
        {
            var encoder = new TokenIdEchoBertEncoder();
            using var extractor = new RobertaFeatureExtractor("unused.onnx", _tokenizerPath, null, encoder);

            // 1. Standalone native mode "{ni3}{hao3}" (4 phones)
            var nativeInput = extractor.Prepare("{ni3}{hao3}", new[] { 2, 2 }, new[]
            {
                new PhoneSpan(0, 5, 0, 2, ZeroBert: true),
                new PhoneSpan(5, 11, 2, 2, ZeroBert: true),
            });
            Assert.Empty(nativeInput.Chunks);
            Assert.Equal(4, nativeInput.TotalPhones);

            var nativeFeat = extractor.ExtractPrepared(nativeInput);
            Assert.Equal(4, nativeFeat.GetLength(0));
            for (int r = 0; r < 4; r++)
                Assert.True(IsZeroRow(nativeFeat, r));
            Assert.Empty(encoder.ObservedSequenceLengths); // encoder was completely bypassed

            // 2. Inline native tags surrounded by Chinese: "你好{ni3}{hao3}世界"
            string inlineText = "你好{ni3}{hao3}世界";
            int[] inlineW2P = { 2, 2, 2, 2, 2, 2 };
            PhoneSpan[] inlineSpans =
            {
                new(0, 1, 0, 2, ZeroBert: false),   // 你
                new(1, 2, 2, 2, ZeroBert: false),   // 好
                new(2, 7, 4, 2, ZeroBert: true),    // {ni3}
                new(7, 13, 6, 2, ZeroBert: true),   // {hao3}
                new(13, 14, 8, 2, ZeroBert: false), // 世
                new(14, 15, 10, 2, ZeroBert: false),// 界
            };

            foreach (var feat in new[] { extractor.Extract(inlineText, inlineW2P, inlineSpans), extractor.Extract(inlineText, inlineW2P) })
            {
                Assert.Equal(12, feat.GetLength(0));
                Assert.Equal(IdNi, feat[0, 0]);
                Assert.Equal(IdNi, feat[1, 0]);
                Assert.Equal(IdHao, feat[2, 0]);
                Assert.Equal(IdHao, feat[3, 0]);
                for (int r = 4; r < 8; r++)
                    Assert.True(IsZeroRow(feat, r), $"Native tag phoneme row {r} must be zero");
                Assert.Equal(IdShi, feat[8, 0]);
                Assert.Equal(IdShi, feat[9, 0]);
                Assert.Equal(IdJie, feat[10, 0]);
                Assert.Equal(IdJie, feat[11, 0]);
            }
        }

        [Fact]
        public void SingleWindowFastPath_BypassesChunkingUnder512Tokens()
        {
            var encoder = new TokenIdEchoBertEncoder();
            using var extractor = new RobertaFeatureExtractor("unused.onnx", _tokenizerPath, null, encoder);

            string text = string.Concat(Enumerable.Repeat("今天", 50)); // 100 chars -> 102 tokens <= 512
            int[] w2p = Enumerable.Repeat(2, text.Length).ToArray();

            var prepared = extractor.Prepare(text, w2p);
            Assert.Single(prepared.Chunks);
            Assert.True(prepared.Chunks[0].IsContiguous);
            Assert.Equal(text.Length * 2, prepared.TotalPhones);

            var feat = extractor.ExtractPrepared(prepared);
            Assert.Equal(text.Length * 2, feat.GetLength(0));
            Assert.Single(encoder.ObservedSequenceLengths);
        }

        [Fact]
        public void LongChineseSegment_Over512Tokens_UsesSlidingWindowChunking_AndStitchesExactRows()
        {
            var encoder = new TokenIdEchoBertEncoder();
            using var extractor = new RobertaFeatureExtractor("unused.onnx", _tokenizerPath, null, encoder);

            // Build a 650-character Chinese text with embedded spaces (> 600 WordPiece tokens > 512 limit)
            var sb = new StringBuilder();
            var w2p = new List<int>();
            var spans = new List<PhoneSpan>();
            var expectedTokenIdPerPhone = new List<int>();
            char[] cycle = { '你', '好', '世', '界', '今', '天' };
            int[] cycleIds = { IdNi, IdHao, IdShi, IdJie, IdJin, IdTian };

            int phoneCursor = 0;
            for (int i = 0; i < 620; i++)
            {
                if (i > 0 && i % 50 == 0)
                {
                    int cs = sb.Length;
                    sb.Append(' ');
                    w2p.Add(1);
                    spans.Add(new PhoneSpan(cs, cs + 1, phoneCursor, 1, ZeroBert: true));
                    expectedTokenIdPerPhone.Add(0);
                    phoneCursor += 1;
                }
                int idx = i % cycle.Length;
                int charStart = sb.Length;
                sb.Append(cycle[idx]);
                w2p.Add(2);
                spans.Add(new PhoneSpan(charStart, charStart + 1, phoneCursor, 2, ZeroBert: false));
                expectedTokenIdPerPhone.Add(cycleIds[idx]);
                expectedTokenIdPerPhone.Add(cycleIds[idx]);
                phoneCursor += 2;
            }

            string longText = sb.ToString();
            var prepared = extractor.Prepare(longText, w2p.ToArray(), spans.ToArray());

            Assert.True(prepared.Ids.Length > SafetensorsBertEncoder.MaxPositions);
            Assert.True(prepared.Chunks.Length >= 2);
            Assert.All(prepared.Chunks, chunk =>
            {
                Assert.InRange(chunk.Ids.Length, 2, SafetensorsBertEncoder.MaxPositions);
                Assert.Equal(IdCls, chunk.Ids[0]);
                Assert.Equal(IdSep, chunk.Ids[^1]);
            });

            var feat = extractor.ExtractPrepared(prepared);
            Assert.Equal(phoneCursor, feat.GetLength(0));
            Assert.Equal(Hidden, feat.GetLength(1));

            for (int row = 0; row < phoneCursor; row++)
            {
                int expectedId = expectedTokenIdPerPhone[row];
                if (expectedId == 0)
                {
                    Assert.True(IsZeroRow(feat, row), $"SP row {row} should remain zero");
                }
                else
                {
                    Assert.Equal(expectedId, feat[row, 0]);
                    Assert.True(feat[row, 1] > 0, $"Row {row} should be non-zero");
                }
            }

            // Concurrent multi-chunk extraction must be deterministic and thread-safe
            var concurrentResults = new float[4][,];
            Parallel.For(0, 4, i => concurrentResults[i] = extractor.ExtractPrepared(prepared, maxThreads: 2));
            foreach (var r in concurrentResults)
            {
                Assert.Equal(feat.GetLength(0), r.GetLength(0));
                for (int row = 0; row < phoneCursor; row++)
                    Assert.Equal(feat[row, 0], r[row, 0]);
            }
        }

        [Fact]
        public void ChineseG2P_RecordsExplicitPhoneSpans_ForSpacesPunctuationAndNativeMode()
        {
            // Self-contained minimal ChineseG2P dictionaries + minimal jieba resources
            string vocabPath = Path.Combine(_tempDir, "opencpop-strict.txt");
            string dictPath = Path.Combine(_tempDir, "mandarin_pinyin.dict");
            string polyPath = Path.Combine(_tempDir, "polyphonic.json");
            string jiebaDir = ResolveOrCreateJiebaDir(_tempDir);
            File.WriteAllText(vocabPath, "ni\tn i\nhao\th ao\nshi\tsh ir\njie\tj ie\n", Utf8NoBom);
            File.WriteAllText(dictPath, "你\tni3\n好\thao3\n世\tshi4\n界\tjie4\n你好\tni3 hao3\n世界\tshi4 jie4\n", Utf8NoBom);
            File.WriteAllText(polyPath, "{}", Utf8NoBom);

            var g2p = new ChineseG2P(vocabPath, dictPath, "", polyPath, jiebaDir);

            // 1. Native mode "{ni3}{hao3}"
            var nativeRes = g2p.Process("{ni3}{hao3}");
            Assert.NotNull(nativeRes.PhoneSpans);
            Assert.Equal(2, nativeRes.PhoneSpans!.Length);
            Assert.All(nativeRes.PhoneSpans, s => Assert.True(s.ZeroBert));
            Assert.Equal(4, nativeRes.PhoneSpans.Sum(s => s.PhoneCount));

            // 2. Spaces and repeated punctuation
            var spacedRes = g2p.Process("你好 世界");
            Assert.NotNull(spacedRes.PhoneSpans);
            Assert.Equal(spacedRes.Phones.Count, spacedRes.PhoneSpans!.Sum(s => s.PhoneCount));
            Assert.Contains(spacedRes.PhoneSpans, s => s.ZeroBert && spacedRes.NormalizedText[s.CharStart..s.CharEnd] == " ");

            var ellipsisRes = g2p.Process("你好...世界");
            Assert.NotNull(ellipsisRes.PhoneSpans);
            Assert.Equal(ellipsisRes.Phones.Count, ellipsisRes.PhoneSpans!.Sum(s => s.PhoneCount));
            var shiSpan = ellipsisRes.PhoneSpans.First(s => ellipsisRes.NormalizedText[s.CharStart..s.CharEnd] == "世");
            Assert.False(shiSpan.ZeroBert);
            Assert.Equal("sh", ellipsisRes.Phones[shiSpan.PhoneStart]);
        }

        private static string ResolveOrCreateJiebaDir(string tempDir)
        {
            string projectDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));
            string repoJieba = Path.Combine(projectDir, "resources", "shared", "g2p", "dicts", "chinese", "jieba");
            if (Directory.Exists(repoJieba)) return repoJieba;

            string nugetRoot = Environment.GetEnvironmentVariable("NUGET_PACKAGES")
                ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".nuget", "packages");
            string nugetJieba = Path.Combine(nugetRoot, "jieba.net", "0.42.2", "Resources");
            if (Directory.Exists(nugetJieba)) return nugetJieba;

            string minimalDir = Path.Combine(tempDir, "jieba");
            Directory.CreateDirectory(minimalDir);
            File.WriteAllText(Path.Combine(minimalDir, "dict.txt"), "你好 100 l\n世界 100 n\n你 50 r\n好 50 a\n世 50 n\n界 50 n\n", Utf8NoBom);
            File.WriteAllText(Path.Combine(minimalDir, "pos_prob_start.json"), "{\"('B', 'n')\": -1.0, \"('S', 'n')\": -1.0, \"('E', 'n')\": -1.0, \"('M', 'n')\": -1.0}", Utf8NoBom);
            File.WriteAllText(Path.Combine(minimalDir, "pos_prob_trans.json"), "{}", Utf8NoBom);
            File.WriteAllText(Path.Combine(minimalDir, "pos_prob_emit.json"), "{}", Utf8NoBom);
            File.WriteAllText(Path.Combine(minimalDir, "char_state_tab.json"), "{}", Utf8NoBom);
            File.WriteAllText(Path.Combine(minimalDir, "prob_emit.json"), "{}", Utf8NoBom);
            File.WriteAllText(Path.Combine(minimalDir, "prob_trans.json"), "{}", Utf8NoBom);
            return minimalDir;
        }

        [Fact]
        public void TtsEngineV2_BertExceptions_EmitStructuredWarningLogs()
        {
            var warnings = new ConcurrentBag<string>();
            var prevSink = TtsEngineV2.BertWarningSink;
            TtsEngineV2.BertWarningSink = msg => warnings.Add(msg);

            var throwingEncoder = new ThrowingBertEncoder(new InvalidOperationException("simulated bert boom"));
            using var throwingBert = new RobertaFeatureExtractor("unused.onnx", _tokenizerPath, null, throwingEncoder);
            using var engine = new TtsEngineV2();
            try
            {
                // Wire _bert on TtsEngineV2 via reflection to test EncodePreparedBertFeatures & ExtractMixedBertFeature
                var bertField = typeof(TtsEngineV2).GetField("_bert", BindingFlags.Instance | BindingFlags.NonPublic)!;
                bertField.SetValue(engine, throwingBert);

                // 1. Test ExtractMixedBertFeature warning log
                var g2pRes = new G2PResult
                {
                    NormalizedText = "你好",
                    Phones = new List<string> { "n", "i2", "h", "ao3" },
                    PhoneIds = new long[] { 1, 2, 3, 4 },
                    Word2Ph = new[] { 2, 2 },
                    Segments = new List<LanguageSegment>
                    {
                        new LanguageSegment
                        {
                            Text = "你好",
                            Language = PhoneLanguage.Chinese,
                            StartPhoneIndex = 0,
                            PhoneCount = 4,
                            Word2Ph = new[] { 2, 2 },
                            PhoneSpans = new[]
                            {
                                new PhoneSpan(0, 1, 0, 2, false),
                                new PhoneSpan(1, 2, 2, 2, false)
                            }
                        }
                    }
                };

                var extractMixed = typeof(TtsEngineV2).GetMethod("ExtractMixedBertFeature", BindingFlags.Static | BindingFlags.NonPublic)!;
                var mixedOut = (float[,])extractMixed.Invoke(null, new object?[] { throwingBert, g2pRes })!;
                Assert.Equal(4, mixedOut.GetLength(0));
                Assert.Contains(warnings, w =>
                    w.Contains("stage=ExtractMixedBertFeature") &&
                    w.Contains("textLen=2") &&
                    w.Contains("phoneCount=4") &&
                    w.Contains("simulated bert boom"));

                // 2. Test EncodePreparedBertFeatures warning log
                var preparedInput = throwingBert.Prepare("你好", new[] { 2, 2 });
                var preparedSegType = typeof(TtsEngineV2).GetNestedType("PreparedBertSegment", BindingFlags.NonPublic)!;
                var preparedItem = Activator.CreateInstance(preparedSegType, 0, 4, 2, preparedInput)!;
                var listType = typeof(List<>).MakeGenericType(preparedSegType);
                var preparedList = Activator.CreateInstance(listType)!;
                listType.GetMethod("Add")!.Invoke(preparedList, new[] { preparedItem });

                var encodeMethod = typeof(TtsEngineV2).GetMethod("EncodePreparedBertFeatures", BindingFlags.Instance | BindingFlags.NonPublic)!;
                var finalBuf = new float[4, Hidden];
                encodeMethod.Invoke(engine, new[] { preparedList, finalBuf });

                Assert.Contains(warnings, w =>
                    w.Contains("stage=EncodePreparedBertFeatures") &&
                    w.Contains("textLen=2") &&
                    w.Contains("phoneCount=4") &&
                    w.Contains("simulated bert boom"));
            }
            finally
            {
                TtsEngineV2.BertWarningSink = prevSink;
                // Avoid double-disposing throwingBert
                typeof(TtsEngineV2).GetField("_bert", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(engine, null);
            }
        }

        [SkippableFact]
        public void RealSafetensorsBertEncoder_LongSegmentOver512Tokens_ReturnsAlignedNonZeroFeatures()
        {
            string projectDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", ".."));
            string? env = Environment.GetEnvironmentVariable("ASTRATTS_SHARED_DIR");
            string? shared = (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env))
                ? env
                : Path.Combine(projectDir, "resources", "shared");
            string weights = Path.Combine(shared, "v1_extra", "bert", "bert.safetensors");
            string tokenizer = Path.Combine(shared, "v1_extra", "bert", "tokenizer", "tokenizer.json");
            Skip.If(!File.Exists(weights) || !File.Exists(tokenizer), "shared BERT resources unavailable");

            var native = SafetensorsBertEncoder.Load(weights);
            using var extractor = new RobertaFeatureExtractor("unused.onnx", tokenizer, null, native);

            string text = string.Concat(Enumerable.Repeat("今天天气不错 ", 90)).TrimEnd();
            var w2p = new int[text.Length];
            var spans = new PhoneSpan[text.Length];
            int phonePos = 0;
            for (int i = 0; i < text.Length; i++)
            {
                bool isSpace = char.IsWhiteSpace(text[i]);
                int count = isSpace ? 1 : 2;
                w2p[i] = count;
                spans[i] = new PhoneSpan(i, i + 1, phonePos, count, ZeroBert: isSpace);
                phonePos += count;
            }

            var prepared = extractor.Prepare(text, w2p, spans);
            Assert.True(prepared.Ids.Length > SafetensorsBertEncoder.MaxPositions);
            Assert.True(prepared.Chunks.Length >= 2);

            var feat = extractor.ExtractPrepared(prepared);
            Assert.Equal(phonePos, feat.GetLength(0));
            Assert.Equal(Hidden, feat.GetLength(1));

            for (int i = 0; i < spans.Length; i++)
            {
                if (spans[i].ZeroBert)
                    Assert.True(IsZeroRow(feat, spans[i].PhoneStart));
                else
                    Assert.False(IsZeroRow(feat, spans[i].PhoneStart));
            }
        }
    }
}

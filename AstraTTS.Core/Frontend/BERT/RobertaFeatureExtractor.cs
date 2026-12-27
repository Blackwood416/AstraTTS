using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using AstraTTS.Core.Core;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Inference;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace AstraTTS.Core.Frontend.BERT
{
    public class RobertaFeatureExtractor : IDisposable
    {
        public const int MaxSequenceLength = SafetensorsBertEncoder.MaxPositions;
        public const int MaxContentTokens = MaxSequenceLength - 2;
        public const int WindowOverlapTokens = 128;
        private const int DefaultHiddenSize = 1024;

        private readonly Tokenizers.HuggingFace.Tokenizer.Tokenizer _tokenizer;
        private readonly InferenceSession? _session;
        private readonly IBertEncoder? _nativeBert;
        private readonly BertBatcher? _batcher;
        private readonly bool _ownsBatcher;
        public bool DebugMode { get; set; } = false;
        public BertBatcher? Batcher => _batcher;

        public readonly record struct PhonePlacement(int TokenIndex, int DestPhoneStart, int PhoneCount);

        public sealed class BertChunk
        {
            public required long[] Ids { get; init; }
            public required long[] Mask { get; init; }
            public required long[] Repeats { get; init; }
            public required PhonePlacement[] Placements { get; init; }
            public int TotalRows { get; init; }
            public bool IsContiguous { get; init; }
        }

        public sealed class BertInput
        {
            public required long[] Ids { get; init; }
            public required long[] Mask { get; init; }
            public required long[] Repeats { get; init; }
            public int TotalPhones { get; init; }
            public BertChunk[] Chunks { get; init; } = Array.Empty<BertChunk>();
        }

        public RobertaFeatureExtractor(string modelPath, string tokenizerJsonPath, SessionOptions? options = null, IBertEncoder? nativeBert = null, BertBatcher? batcher = null)
        {
            if (!File.Exists(tokenizerJsonPath)) throw new FileNotFoundException(tokenizerJsonPath);

            _tokenizer = Tokenizers.HuggingFace.Tokenizer.Tokenizer.FromFile(tokenizerJsonPath);
            _nativeBert = nativeBert;
            if (nativeBert != null)
            {
                if (batcher != null)
                {
                    _batcher = batcher;
                    _ownsBatcher = false;
                }
                else
                {
                    _batcher = new BertBatcher(nativeBert);
                    _ownsBatcher = true;
                }
            }
            else
            {
                if (!File.Exists(modelPath)) throw new FileNotFoundException(modelPath);
                options ??= new SessionOptions();
                _session = new InferenceSession(modelPath, options);
            }
        }

        /// <summary>
        /// Tokenize and align word2ph to token repeats. Tokenizer is not thread-safe, so callers
        /// must hold their frontend lock around Prepare; ExtractPrepared may then run concurrently.
        /// </summary>
        public BertInput Prepare(string text, int[] word2ph)
            => Prepare(text, word2ph, null);

        /// <summary>
        /// Tokenize and align character spans to phoneme destination indices using tokenizer character
        /// offsets, splitting inputs exceeding <see cref="MaxSequenceLength"/> into overlapping windows.
        /// </summary>
        public BertInput Prepare(string text, int[] word2ph, PhoneSpan[]? phoneSpans)
        {
            text ??= string.Empty;
            word2ph ??= Array.Empty<int>();

            PhoneSpan[] spans = phoneSpans != null && phoneSpans.Length > 0
                ? phoneSpans
                : SynthesizeSpans(text, word2ph);

            int totalPhones = ComputeTotalPhones(spans, word2ph);
            if (totalPhones == 0 || string.IsNullOrEmpty(text) || AllSpansZeroBert(spans))
            {
                return new BertInput
                {
                    Ids = Array.Empty<long>(),
                    Mask = Array.Empty<long>(),
                    Repeats = Array.Empty<long>(),
                    TotalPhones = totalPhones,
                    Chunks = Array.Empty<BertChunk>()
                };
            }

            // 1. 分词 - 请求字符偏移与特殊 Token 掩码，避免依赖易错位的 encoding.Words 索引
            var encodings = _tokenizer.Encode(
                text,
                addSpecialTokens: true,
                includeOffsets: true,
                includeSpecialTokensMask: true);
            var encoding = encodings.First();
            var ids = encoding.Ids.Select(x => (long)x).ToArray();
            var mask = ids.Select(_ => 1L).ToArray();

            int contentLen = Math.Max(0, ids.Length - 2);
            if (contentLen == 0)
            {
                return new BertInput
                {
                    Ids = ids,
                    Mask = mask,
                    Repeats = Array.Empty<long>(),
                    TotalPhones = totalPhones,
                    Chunks = Array.Empty<BertChunk>()
                };
            }

            long[] inferenceRepeats = new long[contentLen];
            var placements = AlignTokensToSpans(text, encoding, spans, inferenceRepeats);

            // 2. 单窗口快速路径：不超过 512 位置时直接跳过滑窗切分
            BertChunk[] chunks;
            if (ids.Length <= MaxSequenceLength)
            {
                int chunkRows = placements.Sum(p => p.PhoneCount);
                chunks = new[]
                {
                    new BertChunk
                    {
                        Ids = ids,
                        Mask = mask,
                        Repeats = inferenceRepeats,
                        Placements = placements,
                        TotalRows = chunkRows,
                        IsContiguous = IsContiguousPlacements(placements, totalPhones)
                    }
                };
            }
            else
            {
                chunks = BuildSlidingWindowChunks(ids, placements);
            }

            if (DebugMode)
            {
                Console.WriteLine($"[BERT Debug] Text: {text}");
                Console.WriteLine($"[BERT Debug] IDs: {ids.Length}, Chunks: {chunks.Length}, TotalPhones: {totalPhones}");
                Console.WriteLine($"[BERT Debug] Repeats (Content): {string.Join(",", inferenceRepeats)}");
            }

            return new BertInput
            {
                Ids = ids,
                Mask = mask,
                Repeats = inferenceRepeats,
                TotalPhones = totalPhones,
                Chunks = chunks
            };
        }

        private static int ComputeTotalPhones(PhoneSpan[] spans, int[] word2ph)
        {
            int maxFromSpans = 0;
            for (int i = 0; i < spans.Length; i++)
            {
                int end = spans[i].PhoneStart + spans[i].PhoneCount;
                if (end > maxFromSpans) maxFromSpans = end;
            }
            int sumFromWord2Ph = 0;
            for (int i = 0; i < word2ph.Length; i++)
            {
                if (word2ph[i] > 0) sumFromWord2Ph += word2ph[i];
            }
            return Math.Max(maxFromSpans, sumFromWord2Ph);
        }

        private static bool AllSpansZeroBert(PhoneSpan[] spans)
        {
            if (spans.Length == 0) return true;
            for (int i = 0; i < spans.Length; i++)
            {
                if (!spans[i].ZeroBert && spans[i].PhoneCount > 0) return false;
            }
            return true;
        }

        private static PhoneSpan[] SynthesizeSpans(string text, int[] word2ph)
        {
            if (word2ph.Length == 0) return Array.Empty<PhoneSpan>();

            // Native mode block like "{ni3}{hao3}": preserve all phonemes as zero rows and bypass WordPiece
            if (text.Length >= 2 && text[0] == '{' && text[^1] == '}')
            {
                int total = 0;
                for (int i = 0; i < word2ph.Length; i++)
                    if (word2ph[i] > 0) total += word2ph[i];
                return total > 0
                    ? new[] { new PhoneSpan(0, text.Length, 0, total, ZeroBert: true) }
                    : Array.Empty<PhoneSpan>();
            }

            // Fast path: 1 char per word2ph entry
            if (word2ph.Length == text.Length)
            {
                var spans = new PhoneSpan[text.Length];
                int phonePos = 0;
                for (int i = 0; i < text.Length; i++)
                {
                    int count = Math.Max(0, word2ph[i]);
                    bool zeroBert = char.IsWhiteSpace(text[i]);
                    spans[i] = new PhoneSpan(i, i + 1, phonePos, count, ZeroBert: zeroBert);
                    phonePos += count;
                }
                return spans;
            }

            // Group contiguous native tags, whitespace, or repeated punctuation into single units
            var units = ParseFallbackUnits(text);
            if (units.Count == word2ph.Length)
            {
                var spans = new PhoneSpan[units.Count];
                int phonePos = 0;
                for (int i = 0; i < units.Count; i++)
                {
                    var (start, end, zeroBert) = units[i];
                    int count = Math.Max(0, word2ph[i]);
                    spans[i] = new PhoneSpan(start, end, phonePos, count, ZeroBert: zeroBert);
                    phonePos += count;
                }
                return spans;
            }

            // Fallback: map sequentially up to min length
            int n = Math.Min(text.Length, word2ph.Length);
            var fallback = new PhoneSpan[n];
            int p = 0;
            for (int i = 0; i < n; i++)
            {
                int count = Math.Max(0, word2ph[i]);
                fallback[i] = new PhoneSpan(i, i + 1, p, count, ZeroBert: char.IsWhiteSpace(text[i]));
                p += count;
            }
            return fallback;
        }

        private static List<(int Start, int End, bool ZeroBert)> ParseFallbackUnits(string text)
        {
            var units = new List<(int, int, bool)>();
            int i = 0;
            while (i < text.Length)
            {
                char c = text[i];
                if (c == '{')
                {
                    int close = text.IndexOf('}', i + 1);
                    if (close > i)
                    {
                        units.Add((i, close + 1, true));
                        i = close + 1;
                        continue;
                    }
                }
                if (char.IsWhiteSpace(c))
                {
                    int start = i;
                    while (i < text.Length && char.IsWhiteSpace(text[i])) i++;
                    units.Add((start, i, true));
                    continue;
                }
                if (char.IsPunctuation(c) && i + 1 < text.Length && text[i + 1] == c)
                {
                    int start = i;
                    while (i < text.Length && text[i] == c) i++;
                    units.Add((start, i, true));
                    continue;
                }
                units.Add((i, i + 1, false));
                i++;
            }
            return units;
        }

        private static PhonePlacement[] AlignTokensToSpans(
            string text,
            Tokenizers.HuggingFace.Tokenizer.Encoding encoding,
            PhoneSpan[] spans,
            long[] inferenceRepeats)
        {
            int tokenCount = encoding.Ids.Count;
            int contentLen = inferenceRepeats.Length;
            var offsets = encoding.Offsets;
            var specialMask = encoding.SpecialTokensMask;

            var placements = new List<PhonePlacement>(spans.Length);
            if (offsets == null || offsets.Count != tokenCount)
            {
                // Fallback when tokenizer does not expose offsets
                int n = Math.Min(contentLen, spans.Length);
                for (int i = 0; i < n; i++)
                {
                    var span = spans[i];
                    if (span.ZeroBert || span.PhoneCount <= 0) continue;
                    inferenceRepeats[i] += span.PhoneCount;
                    placements.Add(new PhonePlacement(i, span.PhoneStart, span.PhoneCount));
                }
                return placements.ToArray();
            }

            // Rust tokenizers (Tokenizers.HuggingFace) always expose UTF-8 byte offsets;
            // convert to UTF-16 char indices whenever text contains multi-byte characters.
            int utf8Len = Encoding.UTF8.GetByteCount(text);
            int[]? byteToChar = utf8Len != text.Length ? BuildUtf8ByteToCharMap(text, utf8Len) : null;

            bool[] spanAssigned = new bool[spans.Length];
            int spanScanStart = 0;

            for (int i = 1; i < tokenCount - 1; i++)
            {
                if (specialMask != null && i < specialMask.Count && specialMask[i] != 0)
                    continue;

                int rawStart = (int)offsets[i].Start;
                int rawEnd = (int)offsets[i].End;
                if (rawEnd <= rawStart)
                    continue;

                int tokStart = MapOffsetToChar(rawStart, text.Length, byteToChar);
                int tokEnd = MapOffsetToChar(rawEnd, text.Length, byteToChar);
                if (tokEnd <= tokStart)
                    continue;

                int contentIdx = i - 1;
                if (contentIdx < 0 || contentIdx >= contentLen)
                    continue;

                while (spanScanStart < spans.Length && spans[spanScanStart].CharEnd <= tokStart)
                    spanScanStart++;

                for (int s = spanScanStart; s < spans.Length; s++)
                {
                    var span = spans[s];
                    if (span.CharStart >= tokEnd) break;
                    if (span.CharEnd <= tokStart) continue;
                    if (spanAssigned[s] || span.ZeroBert || span.PhoneCount <= 0) continue;

                    spanAssigned[s] = true;
                    inferenceRepeats[contentIdx] += span.PhoneCount;
                    placements.Add(new PhonePlacement(contentIdx, span.PhoneStart, span.PhoneCount));
                }
            }

            return placements.ToArray();
        }

        private static int[] BuildUtf8ByteToCharMap(string text, int utf8Len)
        {
            var map = new int[utf8Len + 1];
            int b = 0;
            for (int ci = 0; ci < text.Length; ci++)
            {
                int charBytes;
                if (char.IsHighSurrogate(text[ci]) && ci + 1 < text.Length && char.IsLowSurrogate(text[ci + 1]))
                {
                    charBytes = 4;
                    for (int k = 0; k < charBytes; k++) map[b + k] = ci;
                    b += charBytes;
                    ci++;
                }
                else
                {
                    charBytes = text[ci] < 0x80 ? 1 : (text[ci] < 0x800 ? 2 : 3);
                    for (int k = 0; k < charBytes; k++) map[b + k] = ci;
                    b += charBytes;
                }
            }
            map[b] = text.Length;
            return map;
        }

        private static int MapOffsetToChar(int offset, int textLength, int[]? byteToChar)
        {
            if (byteToChar != null)
            {
                if (offset <= 0) return 0;
                if (offset >= byteToChar.Length) return textLength;
                return byteToChar[offset];
            }
            return Math.Clamp(offset, 0, textLength);
        }

        private static bool IsContiguousPlacements(PhonePlacement[] placements, int totalPhones)
        {
            int expected = 0;
            for (int i = 0; i < placements.Length; i++)
            {
                if (placements[i].DestPhoneStart != expected) return false;
                expected += placements[i].PhoneCount;
            }
            return expected == totalPhones;
        }

        private static BertChunk[] BuildSlidingWindowChunks(long[] fullIds, PhonePlacement[] allPlacements)
        {
            long clsId = fullIds[0];
            long sepId = fullIds[^1];
            int contentLen = fullIds.Length - 2;
            int windowSize = MaxContentTokens;
            int stride = windowSize - WindowOverlapTokens;

            var windows = new List<(int Start, int End)>();
            int pos = 0;
            while (pos < contentLen)
            {
                int end = Math.Min(pos + windowSize, contentLen);
                int start = end == contentLen ? Math.Max(0, end - windowSize) : pos;
                windows.Add((start, end));
                if (end == contentLen) break;
                pos += stride;
            }

            var chunks = new BertChunk[windows.Count];
            for (int w = 0; w < windows.Count; w++)
            {
                var (winStart, winEnd) = windows[w];
                int keepStart = w == 0 ? 0 : (winStart + windows[w - 1].End) / 2;
                int keepEnd = w == windows.Count - 1 ? contentLen : (windows[w + 1].Start + winEnd) / 2;

                int chunkContentLen = winEnd - winStart;
                var chunkIds = new long[chunkContentLen + 2];
                chunkIds[0] = clsId;
                Array.Copy(fullIds, 1 + winStart, chunkIds, 1, chunkContentLen);
                chunkIds[^1] = sepId;

                var chunkMask = new long[chunkIds.Length];
                Array.Fill(chunkMask, 1L);

                var chunkRepeats = new long[chunkContentLen];
                var chunkPlacements = new List<PhonePlacement>();
                int chunkRows = 0;

                for (int p = 0; p < allPlacements.Length; p++)
                {
                    var pl = allPlacements[p];
                    if (pl.TokenIndex < keepStart || pl.TokenIndex >= keepEnd) continue;
                    int localIdx = pl.TokenIndex - winStart;
                    chunkRepeats[localIdx] += pl.PhoneCount;
                    chunkPlacements.Add(new PhonePlacement(localIdx, pl.DestPhoneStart, pl.PhoneCount));
                    chunkRows += pl.PhoneCount;
                }

                chunks[w] = new BertChunk
                {
                    Ids = chunkIds,
                    Mask = chunkMask,
                    Repeats = chunkRepeats,
                    Placements = chunkPlacements.ToArray(),
                    TotalRows = chunkRows,
                    IsContiguous = false
                };
            }

            return chunks;
        }

        /// <summary>
        /// Run the native/ONNX encoder for a prepared input. Thread-safe for the native
        /// encoder (readonly weights + coalescing batcher); maxThreads caps internal parallelism.
        /// </summary>
        public float[,] ExtractPrepared(BertInput input, int maxThreads = 0, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();

            // Backward compatibility if a caller manually constructed BertInput without Chunks
            if (input.Chunks.Length == 0 && input.Ids.Length > 0 && input.Repeats.Length > 0)
            {
                return ExtractLegacyDirect(input.Ids, input.Mask, input.Repeats, maxThreads, cancellationToken);
            }

            int totalPhones = input.TotalPhones;
            if (totalPhones <= 0 || input.Chunks.Length == 0)
            {
                return new float[Math.Max(0, totalPhones), DefaultHiddenSize];
            }

            // Single-window contiguous fast path
            if (input.Chunks.Length == 1 && input.Chunks[0].IsContiguous && input.Chunks[0].TotalRows == totalPhones)
            {
                var single = input.Chunks[0];
                if (single.TotalRows == 0)
                    return new float[totalPhones, DefaultHiddenSize];

                var (flat, hidden) = EncodeChunk(single.Ids, single.Mask, single.Repeats, maxThreads, cancellationToken);
                float[,] result = new float[totalPhones, hidden];
                int copyFloats = Math.Min(flat.Length, totalPhones * hidden);
                if (copyFloats > 0)
                    Buffer.BlockCopy(flat, 0, result, 0, copyFloats * sizeof(float));
                LogDebugStats(result);
                return result;
            }

            float[,]? output = null;
            int hiddenSize = DefaultHiddenSize;

            for (int c = 0; c < input.Chunks.Length; c++)
            {
                var chunk = input.Chunks[c];
                if (chunk.TotalRows == 0 || chunk.Placements.Length == 0) continue;

                var (flat, hidden) = EncodeChunk(chunk.Ids, chunk.Mask, chunk.Repeats, maxThreads, cancellationToken);
                hiddenSize = hidden;
                output ??= new float[totalPhones, hiddenSize];
                ScatterChunkPlacements(flat, hiddenSize, chunk, output, totalPhones);
            }

            output ??= new float[totalPhones, hiddenSize];
            LogDebugStats(output);
            return output;
        }

        private static void ScatterChunkPlacements(float[] flat, int hiddenSize, BertChunk chunk, float[,] output, int totalPhones)
        {
            int srcRow = 0;
            int encodedRows = hiddenSize > 0 ? flat.Length / hiddenSize : 0;
            for (int p = 0; p < chunk.Placements.Length; p++)
            {
                var pl = chunk.Placements[p];
                int count = pl.PhoneCount;
                if (count <= 0) continue;

                int copyRows = Math.Min(count, Math.Min(encodedRows - srcRow, totalPhones - pl.DestPhoneStart));
                if (copyRows > 0 && pl.DestPhoneStart >= 0)
                {
                    Buffer.BlockCopy(
                        flat,
                        srcRow * hiddenSize * sizeof(float),
                        output,
                        pl.DestPhoneStart * hiddenSize * sizeof(float),
                        copyRows * hiddenSize * sizeof(float));
                }
                srcRow += count;
            }
        }

        private float[,] ExtractLegacyDirect(long[] ids, long[] mask, long[] repeats, int maxThreads, CancellationToken cancellationToken = default)
        {
            var (flat, hidden) = EncodeChunk(ids, mask, repeats, maxThreads, cancellationToken);
            int rows = hidden > 0 ? flat.Length / hidden : 0;
            float[,] features = new float[rows, hidden];
            if (flat.Length > 0)
                Buffer.BlockCopy(flat, 0, features, 0, flat.Length * sizeof(float));
            LogDebugStats(features);
            return features;
        }

        private (float[] Flat, int Hidden) EncodeChunk(long[] ids, long[] mask, long[] repeats, int maxThreads, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (_nativeBert != null)
            {
                float[] flat = _batcher != null
                    ? _batcher.EncodePhoneFeatures(ids, mask, repeats, maxThreads, cancellationToken)
                    : (_nativeBert is SafetensorsBertEncoder nativeBert
                        ? nativeBert.EncodePhoneFeatures(ids, mask, repeats, maxThreads)
                        : _nativeBert.EncodePhoneFeatures(ids, mask, repeats));
                return (flat, DefaultHiddenSize);
            }

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(ids, new[] { 1, ids.Length })),
                NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(mask, new[] { 1, mask.Length })),
                NamedOnnxValue.CreateFromTensor("repeats", new DenseTensor<long>(repeats, new[] { repeats.Length }))
            };

            using var results = _session!.Run(inputs);
            var outputValue = results.First().Value;

            ReadOnlySpan<int> dims = outputValue switch
            {
                DenseTensor<Float16> f16 => f16.Dimensions,
                DenseTensor<float> f32 => f32.Dimensions,
                _ => throw new Exception($"Unsupported BERT output type: {outputValue?.GetType().FullName}")
            };

            int hidden = dims[dims.Length - 1];
            if (outputValue is DenseTensor<float> f32Tensor)
            {
                return (f32Tensor.ToArray(), hidden);
            }
            if (outputValue is DenseTensor<Float16> f16Tensor)
            {
                var raw = f16Tensor.ToArray();
                var converted = new float[raw.Length];
                for (int i = 0; i < raw.Length; i++)
                    converted[i] = (float)raw[i];
                return (converted, hidden);
            }

            throw new Exception($"Unsupported BERT output type: {outputValue?.GetType().FullName}");
        }

        private void LogDebugStats(float[,] features)
        {
            if (!DebugMode) return;
            int rows = features.GetLength(0);
            int hidden = features.GetLength(1);
            float sum = 0, sumSq = 0;
            int total = features.Length;
            foreach (var f in features) { sum += f; sumSq += f * f; }
            float mean = total > 0 ? sum / total : 0;
            float std = total > 0 ? (float)Math.Sqrt(Math.Max(0, sumSq / total - mean * mean)) : 0;
            string backend = _nativeBert != null ? "Native" : "Final";
            Console.WriteLine($"[BERT] {backend} Output Shape: ({rows}, {hidden}), mean={mean}, std={std}");
        }

        /// <summary>
        /// Run the encoder for multiple prepared inputs, coalescing through the shared
        /// <see cref="BertBatcher"/> when using the native safetensors backend.
        /// </summary>
        public float[][,] ExtractPreparedBatch(IReadOnlyList<BertInput> inputs, int maxThreads = 0, CancellationToken cancellationToken = default)
        {
            if (inputs == null) throw new ArgumentNullException(nameof(inputs));
            cancellationToken.ThrowIfCancellationRequested();
            if (inputs.Count == 0) return Array.Empty<float[,]>();
            if (inputs.Count == 1)
                return new[] { ExtractPrepared(inputs[0], maxThreads, cancellationToken) };

            if (_nativeBert != null)
            {
                var results = new float[inputs.Count][,];
                var jobs = new List<(int InputIndex, BertChunk? Chunk, BertPhoneFeaturesInput Payload)>(inputs.Count);

                for (int i = 0; i < inputs.Count; i++)
                {
                    var item = inputs[i] ?? throw new ArgumentNullException(nameof(inputs), "batch item is null");
                    if (item.Chunks.Length == 0 && item.Ids.Length > 0 && item.Repeats.Length > 0)
                    {
                        jobs.Add((i, null, new BertPhoneFeaturesInput(item.Ids, item.Mask, item.Repeats)));
                        continue;
                    }

                    int totalPhones = item.TotalPhones;
                    if (totalPhones <= 0 || item.Chunks.Length == 0)
                    {
                        results[i] = new float[Math.Max(0, totalPhones), DefaultHiddenSize];
                        continue;
                    }

                    for (int c = 0; c < item.Chunks.Length; c++)
                    {
                        var chunk = item.Chunks[c];
                        if (chunk.TotalRows == 0 || (chunk.Placements.Length == 0 && !chunk.IsContiguous))
                            continue;
                        jobs.Add((i, chunk, new BertPhoneFeaturesInput(chunk.Ids, chunk.Mask, chunk.Repeats)));
                    }
                }

                if (jobs.Count > 0)
                {
                    var batchInputs = new BertPhoneFeaturesInput[jobs.Count];
                    for (int j = 0; j < jobs.Count; j++)
                        batchInputs[j] = jobs[j].Payload;

                    float[][] flatBatch = _batcher != null
                        ? _batcher.EncodePhoneFeaturesBatch(batchInputs, maxThreads, cancellationToken)
                        : (_nativeBert is SafetensorsBertEncoder nativeBert
                            ? nativeBert.EncodePhoneFeaturesBatch(batchInputs, maxThreads)
                            : _nativeBert.EncodePhoneFeaturesBatch(batchInputs));

                    for (int j = 0; j < jobs.Count; j++)
                    {
                        var (inputIdx, chunk, _) = jobs[j];
                        var flat = flatBatch[j];
                        if (chunk == null)
                        {
                            results[inputIdx] = ToFeatureMatrix(flat);
                        }
                        else
                        {
                            var item = inputs[inputIdx];
                            int totalPhones = item.TotalPhones;
                            if (item.Chunks.Length == 1 && chunk.IsContiguous && chunk.TotalRows == totalPhones)
                            {
                                float[,] mat = new float[totalPhones, DefaultHiddenSize];
                                int copyFloats = Math.Min(flat.Length, totalPhones * DefaultHiddenSize);
                                if (copyFloats > 0)
                                    Buffer.BlockCopy(flat, 0, mat, 0, copyFloats * sizeof(float));
                                results[inputIdx] = mat;
                            }
                            else
                            {
                                results[inputIdx] ??= new float[totalPhones, DefaultHiddenSize];
                                ScatterChunkPlacements(flat, DefaultHiddenSize, chunk, results[inputIdx], totalPhones);
                            }
                        }
                    }
                }

                for (int i = 0; i < inputs.Count; i++)
                {
                    results[i] ??= new float[Math.Max(0, inputs[i].TotalPhones), DefaultHiddenSize];
                    LogDebugStats(results[i]);
                }
                return results;
            }

            var onnxResults = new float[inputs.Count][,];
            for (int i = 0; i < inputs.Count; i++)
                onnxResults[i] = ExtractPrepared(inputs[i], maxThreads, cancellationToken);
            return onnxResults;
        }

        private float[,] ToFeatureMatrix(float[] flat)
        {
            int nativeRows = flat.Length / 1024;
            float[,] nativeFeatures = new float[nativeRows, 1024];
            if (flat.Length > 0)
            {
                Buffer.BlockCopy(flat, 0, nativeFeatures, 0, flat.Length * sizeof(float));
            }
            if (DebugMode)
            {
                float sum = 0, sumSq = 0;
                int total = flat.Length;
                foreach (var f in flat) { sum += f; sumSq += f * f; }
                float mean = total > 0 ? sum / total : 0;
                float std = total > 0 ? (float)Math.Sqrt(Math.Max(0, sumSq / total - mean * mean)) : 0;
                Console.WriteLine($"[BERT] Native Output Shape: ({nativeRows}, 1024), mean={mean}, std={std}");
            }
            return nativeFeatures;
        }

        public float[,] Extract(string text, int[] word2ph)
            => ExtractPrepared(Prepare(text, word2ph));

        public float[,] Extract(string text, int[] word2ph, PhoneSpan[]? phoneSpans)
            => ExtractPrepared(Prepare(text, word2ph, phoneSpans));

        public void Dispose()
        {
            // _nativeBert 归 InferenceEngineV2 的共享资源持有者所有，这里只释放本类自有的 ONNX session
            // 和内部创建的 batcher（外部共享 batcher 由 TtsEngineV2 的 SharedFrontendResources 释放）。
            _session?.Dispose();
            if (_ownsBatcher) _batcher?.Dispose();
        }
    }
}

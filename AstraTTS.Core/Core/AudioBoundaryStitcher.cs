using System;
using System.Collections.Generic;
using AstraTTS.Core.Config;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 音频块之间的边界类型。
    /// </summary>
    public enum AudioBoundaryKind
    {
        /// <summary>无边界（首块或末块结束后）。</summary>
        None = 0,

        /// <summary>句子边界：应用淡出 + 可配置静音停顿 + 淡入。</summary>
        Sentence = 1,

        /// <summary>超长单句的次级切分边界：应用短重叠交叉淡入淡出，不插入整句静音停顿。</summary>
        SubChunk = 2
    }

    /// <summary>
    /// 共享的浮点域音频边界拼接器（纯 float[] 域，不做高通滤波或 PCM16 量化）。
    /// 支持批处理与流式路径共用同一状态机，确保两者边界时序与波形完全一致。
    /// </summary>
    public sealed class AudioBoundaryStitcher
    {
        public const int DefaultSentencePauseMs = 200;
        public const int DefaultBoundaryFadeMs = 10;
        public const int MinSentencePauseMs = 0;
        public const int MaxSentencePauseMs = 5000;
        public const int MinBoundaryFadeMs = 0;
        public const int MaxBoundaryFadeMs = 200;

        public int SampleRate { get; }
        public int SentencePauseMs { get; }
        public int BoundaryFadeMs { get; }
        public int PauseSamples { get; }
        public int FadeSamples { get; }

        /// <summary>
        /// 当静音停顿与边界淡入淡出均为 0 时进入零开销直通模式，保持逐样本原始拼接。
        /// </summary>
        public bool IsPassthrough => PauseSamples == 0 && FadeSamples == 0;

        private readonly float[] _tailBuffer;
        private int _tailLen;

        private int _incomingFadeTotal;
        private int _incomingFadeRemaining;
        private int _incomingFadePos;

        private float[]? _crossfadeTail;
        private int _crossfadePos;

        public AudioBoundaryStitcher(int sampleRate, int sentencePauseMs, int boundaryFadeMs)
        {
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), sampleRate, "sampleRate must be positive.");
            ValidateSettingsOrThrow(sentencePauseMs, boundaryFadeMs);

            SampleRate = sampleRate;
            SentencePauseMs = sentencePauseMs;
            BoundaryFadeMs = boundaryFadeMs;
            PauseSamples = MsToSamples(sampleRate, sentencePauseMs);
            FadeSamples = MsToSamples(sampleRate, boundaryFadeMs);
            _tailBuffer = FadeSamples > 0 ? new float[FadeSamples] : Array.Empty<float>();
        }

        public static int MsToSamples(int sampleRate, int durationMs)
        {
            if (sampleRate <= 0 || durationMs <= 0)
                return 0;
            return (int)((long)sampleRate * durationMs / 1000L);
        }

        public static string? ValidateSettings(int? sentencePauseMs, int? boundaryFadeMs)
        {
            if (sentencePauseMs is int pause && (pause < MinSentencePauseMs || pause > MaxSentencePauseMs))
                return $"sentencePauseMs must be between {MinSentencePauseMs} and {MaxSentencePauseMs}";
            if (boundaryFadeMs is int fade && (fade < MinBoundaryFadeMs || fade > MaxBoundaryFadeMs))
                return $"boundaryFadeMs must be between {MinBoundaryFadeMs} and {MaxBoundaryFadeMs}";
            return null;
        }

        public static void ValidateSettingsOrThrow(int sentencePauseMs, int boundaryFadeMs)
        {
            if (sentencePauseMs < MinSentencePauseMs || sentencePauseMs > MaxSentencePauseMs)
                throw new ArgumentOutOfRangeException(
                    nameof(sentencePauseMs),
                    sentencePauseMs,
                    $"sentencePauseMs must be between {MinSentencePauseMs} and {MaxSentencePauseMs}.");
            if (boundaryFadeMs < MinBoundaryFadeMs || boundaryFadeMs > MaxBoundaryFadeMs)
                throw new ArgumentOutOfRangeException(
                    nameof(boundaryFadeMs),
                    boundaryFadeMs,
                    $"boundaryFadeMs must be between {MinBoundaryFadeMs} and {MaxBoundaryFadeMs}.");
        }

        public static (int SentencePauseMs, int BoundaryFadeMs) ResolveSettings(TtsOptions? options, TTSConfig? config)
        {
            int pauseMs = options?.SentencePauseMs ?? config?.SentencePauseMs ?? DefaultSentencePauseMs;
            int fadeMs = options?.BoundaryFadeMs ?? config?.BoundaryFadeMs ?? DefaultBoundaryFadeMs;
            ValidateSettingsOrThrow(pauseMs, fadeMs);
            return (pauseMs, fadeMs);
        }

        /// <summary>
        /// 合并连续边界（当中间纯标点或空块被跳过时保留更强的边界：Sentence &gt; SubChunk &gt; None）。
        /// </summary>
        public static AudioBoundaryKind CombineBoundary(AudioBoundaryKind existing, AudioBoundaryKind next)
        {
            if (existing == AudioBoundaryKind.Sentence || next == AudioBoundaryKind.Sentence)
                return AudioBoundaryKind.Sentence;
            if (existing == AudioBoundaryKind.SubChunk || next == AudioBoundaryKind.SubChunk)
                return AudioBoundaryKind.SubChunk;
            return AudioBoundaryKind.None;
        }

        /// <summary>
        /// 写入当前合成单元的一段音频，并返回可立即输出的浮点样本。
        /// 当 <paramref name="holdBackTail"/> 为 true 且 <see cref="FadeSamples"/> &gt; 0 时，
        /// 最多保留末尾 <see cref="FadeSamples"/> 个样本用于后续淡出或交叉淡入淡出。
        /// </summary>
        public float[] WriteChunk(ReadOnlySpan<float> samples, bool holdBackTail)
        {
            if (samples.IsEmpty)
                return Array.Empty<float>();

            if (IsPassthrough)
                return samples.ToArray();

            float[] work = samples.ToArray();

            // 1. 应用来自上一单元的入边界处理（SubChunk 交叉淡入淡出 或 Sentence 淡入）
            if (_crossfadeTail != null)
            {
                int total = _crossfadeTail.Length;
                int remaining = total - _crossfadePos;
                int count = Math.Min(work.Length, remaining);
                for (int i = 0; i < count; i++)
                {
                    float w = CrossfadeWeight(_crossfadePos + i, total);
                    work[i] = _crossfadeTail[_crossfadePos + i] * (1f - w) + work[i] * w;
                }
                _crossfadePos += count;
                if (_crossfadePos >= total)
                {
                    _crossfadeTail = null;
                    _crossfadePos = 0;
                }
            }
            else if (_incomingFadeRemaining > 0)
            {
                int count = Math.Min(work.Length, _incomingFadeRemaining);
                for (int i = 0; i < count; i++)
                {
                    work[i] *= FadeInGain(_incomingFadePos + i, _incomingFadeTotal);
                }
                _incomingFadePos += count;
                _incomingFadeRemaining -= count;
            }

            // 2. 尾部保留（仅当后续可能存在边界且启用了淡入淡出窗口时）
            if (!holdBackTail || FadeSamples == 0)
            {
                if (_tailLen == 0)
                    return work;

                float[] combined = new float[_tailLen + work.Length];
                Array.Copy(_tailBuffer, 0, combined, 0, _tailLen);
                Array.Copy(work, 0, combined, _tailLen, work.Length);
                _tailLen = 0;
                return combined;
            }

            int totalBuffered = _tailLen + work.Length;
            int newTailLen = Math.Min(FadeSamples, totalBuffered);
            int emitLen = totalBuffered - newTailLen;

            if (emitLen == 0)
            {
                Array.Copy(work, 0, _tailBuffer, _tailLen, work.Length);
                _tailLen = newTailLen;
                return Array.Empty<float>();
            }

            float[] output = new float[emitLen];
            int fromOldTail = Math.Min(_tailLen, emitLen);
            if (fromOldTail > 0)
                Array.Copy(_tailBuffer, 0, output, 0, fromOldTail);

            int fromWork = emitLen - fromOldTail;
            if (fromWork > 0)
                Array.Copy(work, 0, output, fromOldTail, fromWork);

            int remOldTail = _tailLen - fromOldTail;
            if (remOldTail > 0)
                Array.Copy(_tailBuffer, fromOldTail, _tailBuffer, 0, remOldTail);

            int remWork = work.Length - fromWork;
            if (remWork > 0)
                Array.Copy(work, fromWork, _tailBuffer, remOldTail, remWork);

            _tailLen = newTailLen;
            return output;
        }

        /// <summary>
        /// 结束当前合成单元并根据后续边界类型输出必要的淡出/静音缓冲，或将尾部移交至下一次交叉淡入淡出。
        /// 当 <paramref name="outgoingBoundary"/> 为 <see cref="AudioBoundaryKind.None"/> 时，
        /// 仅冲刷未发送的尾部，不追加尾随静音。
        /// </summary>
        public float[] CompleteUnit(AudioBoundaryKind outgoingBoundary)
        {
            if (IsPassthrough)
                return Array.Empty<float>();

            // 极端短块保护：若当前单元比上一 SubChunk 的交叉淡入淡出尾部更短，
            // 将未消耗的尾部平滑淡出并合入当前尾部，避免截断爆音。
            if (_crossfadeTail != null)
            {
                int total = _crossfadeTail.Length;
                int rem = total - _crossfadePos;
                if (rem > 0)
                {
                    float[] leftover = new float[rem];
                    for (int i = 0; i < rem; i++)
                    {
                        float w = CrossfadeWeight(_crossfadePos + i, total);
                        leftover[i] = _crossfadeTail[_crossfadePos + i] * (1f - w);
                    }
                    _crossfadeTail = null;
                    _crossfadePos = 0;

                    var flushedBefore = WriteChunk(leftover, holdBackTail: outgoingBoundary != AudioBoundaryKind.None);
                    var boundaryOut = CompleteUnitCore(outgoingBoundary);
                    return ConcatArrays(flushedBefore, boundaryOut);
                }

                _crossfadeTail = null;
                _crossfadePos = 0;
            }

            _incomingFadeRemaining = 0;
            _incomingFadePos = 0;

            return CompleteUnitCore(outgoingBoundary);
        }

        private float[] CompleteUnitCore(AudioBoundaryKind outgoingBoundary)
        {
            switch (outgoingBoundary)
            {
                case AudioBoundaryKind.None:
                    if (_tailLen == 0)
                        return Array.Empty<float>();
                    float[] tailOnly = new float[_tailLen];
                    Array.Copy(_tailBuffer, 0, tailOnly, 0, _tailLen);
                    _tailLen = 0;
                    return tailOnly;

                case AudioBoundaryKind.Sentence:
                    int outLen = _tailLen + PauseSamples;
                    float[] sentenceBoundary = outLen > 0 ? new float[outLen] : Array.Empty<float>();
                    if (_tailLen > 0)
                    {
                        for (int i = 0; i < _tailLen; i++)
                        {
                            sentenceBoundary[i] = _tailBuffer[i] * FadeOutGain(i, _tailLen);
                        }
                        _tailLen = 0;
                    }
                    // sentenceBoundary[_tailLen .. outLen] 已由 CLR 默认清零，即静音停顿。
                    if (FadeSamples > 0)
                    {
                        _incomingFadeTotal = FadeSamples;
                        _incomingFadeRemaining = FadeSamples;
                        _incomingFadePos = 0;
                    }
                    return sentenceBoundary;

                case AudioBoundaryKind.SubChunk:
                    if (_tailLen > 0)
                    {
                        _crossfadeTail = new float[_tailLen];
                        Array.Copy(_tailBuffer, 0, _crossfadeTail, 0, _tailLen);
                        _crossfadePos = 0;
                        _tailLen = 0;
                    }
                    return Array.Empty<float>();

                default:
                    throw new ArgumentOutOfRangeException(nameof(outgoingBoundary), outgoingBoundary, "Unsupported boundary kind.");
            }
        }

        /// <summary>
        /// 批处理辅助方法：按顺序拼接带边界标记的音频单元。
        /// </summary>
        public static float[] StitchBatch(
            IReadOnlyList<(float[] Audio, AudioBoundaryKind BoundaryBefore)> units,
            int sampleRate,
            int sentencePauseMs,
            int boundaryFadeMs)
        {
            var stitcher = new AudioBoundaryStitcher(sampleRate, sentencePauseMs, boundaryFadeMs);
            if (units.Count == 0)
                return Array.Empty<float>();

            if (stitcher.IsPassthrough)
            {
                if (units.Count == 1)
                    return units[0].Audio;

                int rawTotal = 0;
                for (int i = 0; i < units.Count; i++)
                    rawTotal += units[i].Audio.Length;

                float[] raw = new float[rawTotal];
                int rawOffset = 0;
                for (int i = 0; i < units.Count; i++)
                {
                    var src = units[i].Audio;
                    Array.Copy(src, 0, raw, rawOffset, src.Length);
                    rawOffset += src.Length;
                }
                return raw;
            }

            var pieces = new List<float[]>(units.Count * 2);
            int totalSamples = 0;

            for (int i = 0; i < units.Count; i++)
            {
                AudioBoundaryKind outgoing = (i + 1 < units.Count)
                    ? units[i + 1].BoundaryBefore
                    : AudioBoundaryKind.None;
                bool holdBackTail = outgoing != AudioBoundaryKind.None;

                float[] body = stitcher.WriteChunk(units[i].Audio, holdBackTail);
                if (body.Length > 0)
                {
                    pieces.Add(body);
                    totalSamples += body.Length;
                }

                float[] boundary = stitcher.CompleteUnit(outgoing);
                if (boundary.Length > 0)
                {
                    pieces.Add(boundary);
                    totalSamples += boundary.Length;
                }
            }

            if (totalSamples == 0)
                return Array.Empty<float>();
            if (pieces.Count == 1)
                return pieces[0];

            float[] result = new float[totalSamples];
            int offset = 0;
            foreach (var piece in pieces)
            {
                Array.Copy(piece, 0, result, offset, piece.Length);
                offset += piece.Length;
            }
            return result;
        }

        private static float FadeInGain(int index, int total)
        {
            if (total <= 1)
                return 0f;
            return 0.5f * (1f - MathF.Cos(MathF.PI * index / total));
        }

        private static float FadeOutGain(int index, int total)
        {
            if (total <= 1)
                return 0f;
            return 0.5f * (1f + MathF.Cos(MathF.PI * (index + 1) / total));
        }

        private static float CrossfadeWeight(int index, int total)
        {
            return 0.5f * (1f - MathF.Cos(MathF.PI * (index + 1) / (total + 1)));
        }

        private static float[] ConcatArrays(float[] first, float[] second)
        {
            if (first.Length == 0) return second;
            if (second.Length == 0) return first;
            float[] combined = new float[first.Length + second.Length];
            Array.Copy(first, 0, combined, 0, first.Length);
            Array.Copy(second, 0, combined, first.Length, second.Length);
            return combined;
        }
    }
}

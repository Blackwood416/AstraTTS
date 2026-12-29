using System;
using System.Collections.Generic;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 有状态的增量语义 Token 重采样器，按与 <see cref="Stretch"/> 相同的速率曲线
    /// 将流式到达的原始 AR 语义 Token 增量映射为变速后的 Token 增量。
    /// </summary>
    public sealed class SemanticTokenResampler
    {
        public const float UnitSpeedTolerance = 0.01f;
        public const float MinSpeed = 0.25f;
        public const float MaxSpeed = 4.0f;
        public const int MaxStretchedTokens = 16384;

        private readonly float _speed;
        private readonly bool _bypass;
        private readonly List<long> _sourceTokens = new();
        private int _emittedCount;
        private bool _finalized;

        public SemanticTokenResampler(float speed)
        {
            ValidateSpeed(speed);
            _speed = speed;
            _bypass = IsUnitSpeed(speed);
        }

        public float Speed => _speed;
        public bool IsBypassed => _bypass;
        public int SourceCount => _sourceTokens.Count;
        public int EmittedCount => _emittedCount;
        public bool IsFinalized => _finalized;

        public static bool IsUnitSpeed(float speed) => Math.Abs(speed - 1.0f) <= UnitSpeedTolerance;

        public static void ValidateSpeed(float speed)
        {
            if (!float.IsFinite(speed) || speed < MinSpeed || speed > MaxSpeed)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(speed),
                    speed,
                    $"语速 speed 必须在 [{MinSpeed}, {MaxSpeed}] 范围内，当前值: {speed}");
            }
        }

        /// <summary>
        /// 计算全量拉伸后的输出 Token 数量，与离线 <see cref="Stretch"/> 完全一致。
        /// </summary>
        public static int ComputeOutputLength(int sourceLength, float speed)
        {
            ValidateSpeed(speed);
            if (sourceLength <= 0) return 0;
            if (IsUnitSpeed(speed)) return sourceLength;
            int outputLength = Math.Max(1, (int)Math.Round(sourceLength / speed));
            if (outputLength > MaxStretchedTokens)
                throw new ArgumentOutOfRangeException(nameof(sourceLength), sourceLength,
                    $"拉伸后的语义 token 数 {outputLength} 超过上限 {MaxStretchedTokens}。");
            return outputLength;
        }

        /// <summary>
        /// 计算产出至少 <paramref name="targetStretchedTokens"/> 个变速后 Token 所需的原始 AR Token 下限。
        /// </summary>
        public static int ComputeRequiredSourceTokens(int targetStretchedTokens, float speed)
        {
            ValidateSpeed(speed);
            if (targetStretchedTokens <= 0) return 0;
            if (IsUnitSpeed(speed)) return targetStretchedTokens;
            return Math.Max(1, (int)Math.Ceiling(targetStretchedTokens * (double)speed));
        }

        /// <summary>
        /// 离线全量语义 Token 拉伸（基准实现，供非流式路径与一致性校验共用）。
        /// </summary>
        public static long[] Stretch(long[] tokens, float speed)
        {
            ValidateSpeed(speed);
            if (tokens == null || tokens.Length == 0) return tokens!;
            if (IsUnitSpeed(speed)) return tokens;

            int newLen = Math.Max(1, (int)Math.Round(tokens.Length / speed));
            if (newLen > MaxStretchedTokens)
                throw new ArgumentOutOfRangeException(nameof(tokens), tokens.Length,
                    $"拉伸后的语义 token 数 {newLen} 超过上限 {MaxStretchedTokens}。");
            long[] result = new long[newLen];
            for (int i = 0; i < newLen; i++)
            {
                int oldIdx = (int)Math.Floor(i * speed);
                result[i] = tokens[Math.Min(oldIdx, tokens.Length - 1)];
            }
            return result;
        }

        /// <summary>
        /// 推入新增的原始语义 Token 增量，并返回本次可安全提交的变速后 Token 增量。
        /// </summary>
        public long[] Push(ReadOnlySpan<long> newTokens, bool isFinal)
        {
            if (_finalized)
            {
                if (newTokens.Length > 0)
                    throw new InvalidOperationException("重采样器已完成冲刷，不能再推入新 Token。");
                return Array.Empty<long>();
            }

            if (_bypass)
            {
                int count = newTokens.Length;
                if (count > 0)
                {
                    for (int i = 0; i < count; i++)
                        _sourceTokens.Add(newTokens[i]);
                    _emittedCount += count;
                }
                if (isFinal) _finalized = true;
                return count > 0 ? newTokens.ToArray() : Array.Empty<long>();
            }

            for (int i = 0; i < newTokens.Length; i++)
                _sourceTokens.Add(newTokens[i]);

            int n = _sourceTokens.Count;
            if (n == 0)
            {
                if (isFinal) _finalized = true;
                return Array.Empty<long>();
            }

            int targetLen = Math.Max(1, (int)Math.Round(n / _speed));
            if (targetLen > MaxStretchedTokens)
                throw new ArgumentOutOfRangeException("speed", _speed,
                    $"拉伸后的语义 token 数 {targetLen} 超过上限 {MaxStretchedTokens}。");
            if (isFinal)
            {
                _finalized = true;
                int emitCount = targetLen - _emittedCount;
                if (emitCount <= 0)
                    return Array.Empty<long>();

                var output = new long[emitCount];
                for (int k = 0; k < emitCount; k++)
                {
                    int outIdx = _emittedCount + k;
                    int oldIdx = (int)Math.Floor(outIdx * _speed);
                    output[k] = _sourceTokens[Math.Min(oldIdx, n - 1)];
                }
                _emittedCount = targetLen;
                return output;
            }

            // 非最终块：仅提交满足 outIdx < targetLen 且 oldIdx < n 的输出位。
            // 因 targetLen(n) 随 n 单调不减且 oldIdx < n <= N，
            // 这些位置的索引与取值在任意未来最终长度 N >= n 下都与 Stretch(full, speed) 严格一致。
            int safeEnd = _emittedCount;
            while (safeEnd < targetLen)
            {
                int oldIdx = (int)Math.Floor(safeEnd * _speed);
                if (oldIdx >= n)
                    break;
                safeEnd++;
            }

            int deltaLen = safeEnd - _emittedCount;
            if (deltaLen <= 0)
                return Array.Empty<long>();

            var delta = new long[deltaLen];
            for (int k = 0; k < deltaLen; k++)
            {
                int outIdx = _emittedCount + k;
                int oldIdx = (int)Math.Floor(outIdx * _speed);
                delta[k] = _sourceTokens[oldIdx];
            }
            _emittedCount = safeEnd;
            return delta;
        }
    }
}

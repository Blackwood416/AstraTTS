using System;
using System.Collections.Generic;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// Causal incremental semantic token stretcher that mirrors <see cref="InferenceEngineV2.StretchSemanticTokens"/>.
    /// Emits only immutable stretched tokens whose index is guaranteed to be within the final rounded length
    /// and whose source index <c>(int)Math.Floor(i * speed)</c> has already been observed.
    /// Resolves the final rounded length on EOS via <see cref="FinalizeStream"/> without mutating earlier tokens.
    /// </summary>
    internal sealed class IncrementalSemanticTokenStretcher
    {
        internal const float MinSpeed = 0.1f;
        internal const int MaxStretchedTokens = 1_000_000;

        private readonly float _speed;
        private readonly List<long> _rawTokens = new();
        private readonly List<long> _stretchedTokens = new();
        private int _nextOutputIndex;
        private bool _finalized;

        internal IncrementalSemanticTokenStretcher(float speed)
        {
            ValidateSpeed(speed);
            _speed = speed;
        }

        internal static void ValidateSpeed(float speed)
        {
            if (!float.IsFinite(speed) || speed < MinSpeed)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(speed),
                    speed,
                    $"语速 speed 必须为不小于 {MinSpeed} 的有限正数。");
            }
        }

        internal List<long> StretchedTokens => _stretchedTokens;
        internal int RawCount => _rawTokens.Count;
        internal bool IsFinalized => _finalized;

        internal void Append(long token)
        {
            if (_finalized)
                throw new InvalidOperationException("Cannot append semantic tokens after FinalizeStream has been called.");

            _rawTokens.Add(token);
            int rawCount = _rawTokens.Count;
            int minFinalLen = ComputeTargetLength(rawCount);

            while (_nextOutputIndex < minFinalLen)
            {
                int oldIdx = (int)Math.Floor(_nextOutputIndex * _speed);
                if (oldIdx >= rawCount)
                    break;

                _stretchedTokens.Add(_rawTokens[oldIdx]);
                _nextOutputIndex++;
            }
        }

        internal void FinalizeStream()
        {
            if (_finalized)
                return;

            _finalized = true;
            int rawCount = _rawTokens.Count;
            if (rawCount == 0)
                return;

            int finalLen = ComputeTargetLength(rawCount);
            while (_nextOutputIndex < finalLen)
            {
                int oldIdx = (int)Math.Floor(_nextOutputIndex * _speed);
                _stretchedTokens.Add(_rawTokens[Math.Min(oldIdx, rawCount - 1)]);
                _nextOutputIndex++;
            }
        }

        private int ComputeTargetLength(int rawCount)
        {
            float ratio = rawCount / _speed;
            if (!float.IsFinite(ratio) || ratio > MaxStretchedTokens)
            {
                throw new InvalidOperationException(
                    $"Stretched semantic token length exceeds safe limit (raw={rawCount}, speed={_speed}).");
            }
            return Math.Max(1, (int)Math.Round(ratio));
        }
    }
}

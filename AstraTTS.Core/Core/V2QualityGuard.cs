using System;
using System.Collections.Generic;

namespace AstraTTS.Core.Core
{
    // ============================================================================
    // A. Semantic token guard (V2 semantic tokens: 25 tok/s, 1 token = 40 ms)
    // ============================================================================

    /// <summary>
    /// 语义 token 序列守护的告警/停止原因。
    /// </summary>
    internal enum SemanticGuardReason
    {
        None = 0,
        IdenticalRun = 1,
        Loop = 2
    }

    /// <summary>
    /// 单次 <see cref="SemanticTokenGuard.Observe"/> 的判定结果。
    /// </summary>
    internal readonly record struct GuardDecision(
        bool Stop,
        bool Warn,
        SemanticGuardReason Reason,
        int RunLength,
        int LoopPeriod = 0);

    /// <summary>
    /// 监测 V2 语义 token 序列的纯托管守护器（25 tok/s，1 token = 40 ms）。
    /// 检测两类退化：1) 连续相同 token；2) 尾部连续重复的周期性 n-gram 循环。
    /// 一旦给出 Stop，守护器进入停止锁存状态：后续 Observe 不再累积历史，也不会重复返回 Stop。
    /// </summary>
    internal sealed class SemanticTokenGuard
    {
        public const int DefaultIdenticalRunWarn = 38;   // ~1.5 s
        public const int DefaultIdenticalRunStop = 63;   // ~2.5 s
        public const int DefaultLoopMinPeriod = 4;
        public const int DefaultLoopMaxPeriod = 48;
        public const int DefaultLoopRepeatCycles = 3;

        public int IdenticalRunWarn { get; }
        public int IdenticalRunStop { get; }
        public int LoopMinPeriod { get; }
        public int LoopMaxPeriod { get; }
        public int LoopRepeatCycles { get; }
        public bool LoopStop { get; }

        private readonly List<long> _tokens = new();
        private int _identicalRun;
        private bool _stopped;
        private bool _loopWarned;

        public SemanticTokenGuard(
            int identicalRunWarn = DefaultIdenticalRunWarn,
            int identicalRunStop = DefaultIdenticalRunStop,
            int loopMinPeriod = DefaultLoopMinPeriod,
            int loopMaxPeriod = DefaultLoopMaxPeriod,
            int loopRepeatCycles = DefaultLoopRepeatCycles,
            bool loopStop = true)
        {
            if (identicalRunWarn <= 0)
                throw new ArgumentOutOfRangeException(nameof(identicalRunWarn), identicalRunWarn, "identicalRunWarn must be positive.");
            if (identicalRunStop < identicalRunWarn)
                throw new ArgumentOutOfRangeException(nameof(identicalRunStop), identicalRunStop, "identicalRunStop must be >= identicalRunWarn.");
            if (loopMinPeriod <= 0)
                throw new ArgumentOutOfRangeException(nameof(loopMinPeriod), loopMinPeriod, "loopMinPeriod must be positive.");
            if (loopMaxPeriod < loopMinPeriod)
                throw new ArgumentOutOfRangeException(nameof(loopMaxPeriod), loopMaxPeriod, "loopMaxPeriod must be >= loopMinPeriod.");
            if (loopRepeatCycles < 2)
                throw new ArgumentOutOfRangeException(nameof(loopRepeatCycles), loopRepeatCycles, "loopRepeatCycles must be >= 2.");

            IdenticalRunWarn = identicalRunWarn;
            IdenticalRunStop = identicalRunStop;
            LoopMinPeriod = loopMinPeriod;
            LoopMaxPeriod = loopMaxPeriod;
            LoopRepeatCycles = loopRepeatCycles;
            LoopStop = loopStop;
        }

        /// <summary>当前已累积的 token 数量（停止后不再增长）。</summary>
        public int Count => _tokens.Count;

        /// <summary>是否已经触发过 Stop 锁存。</summary>
        public bool IsStopped => _stopped;

        /// <summary>
        /// 观察一个新 token 并返回判定。停止锁存后调用不会改变内部状态。
        /// </summary>
        public GuardDecision Observe(long token)
        {
            if (_stopped)
                return new GuardDecision(false, false, SemanticGuardReason.None, _identicalRun, 0);

            _tokens.Add(token);
            if (_tokens.Count == 1 || token != _tokens[_tokens.Count - 2])
                _identicalRun = 1;
            else
                _identicalRun++;

            if (_identicalRun >= IdenticalRunStop)
            {
                _stopped = true;
                bool warn = _identicalRun == IdenticalRunWarn;
                return new GuardDecision(true, warn, SemanticGuardReason.IdenticalRun, _identicalRun, 0);
            }

            if (_identicalRun == IdenticalRunWarn)
                return new GuardDecision(false, true, SemanticGuardReason.IdenticalRun, _identicalRun, 0);

            int loopPeriod = DetectLoop();
            if (loopPeriod > 0)
            {
                if (LoopStop)
                {
                    _stopped = true;
                    return new GuardDecision(true, false, SemanticGuardReason.Loop, _identicalRun, loopPeriod);
                }

                bool warn = !_loopWarned;
                _loopWarned = true;
                return new GuardDecision(false, warn, SemanticGuardReason.Loop, _identicalRun, loopPeriod);
            }

            _loopWarned = false;
            return new GuardDecision(false, false, SemanticGuardReason.None, _identicalRun, 0);
        }

        /// <summary>清空历史与锁存状态，可重新用于下一次合成。</summary>
        public void Reset()
        {
            _tokens.Clear();
            _identicalRun = 0;
            _stopped = false;
            _loopWarned = false;
        }

        /// <summary>
        /// 返回按当前阈值裁剪掉尾部多余循环后应保留的 token 数量。
        /// 至少保留循环的第一次出现；无循环时返回 <see cref="Count"/>。
        /// </summary>
        public int GetTrimmedLength()
        {
            return ComputeTrimmedLength(_tokens, LoopMinPeriod, LoopMaxPeriod, LoopRepeatCycles);
        }

        /// <summary>
        /// 返回按当前阈值裁剪掉尾部多余循环后的 token 数组。
        /// 至少保留循环的第一次出现；无循环时返回等长副本。
        /// </summary>
        public long[] GetTrimmedTokens()
        {
            int keep = GetTrimmedLength();
            var result = new long[keep];
            for (int i = 0; i < keep; i++)
                result[i] = _tokens[i];
            return result;
        }

        /// <summary>
        /// 按默认阈值（周期 4..48、重复 3 次）裁剪尾部重复循环，至少保留循环的第一次出现。
        /// 无循环时返回等长副本。
        /// </summary>
        public static long[] TrimTrailingLoop(IReadOnlyList<long> tokens)
        {
            if (tokens == null)
                throw new ArgumentNullException(nameof(tokens));

            int keep = ComputeTrimmedLength(
                tokens,
                DefaultLoopMinPeriod,
                DefaultLoopMaxPeriod,
                DefaultLoopRepeatCycles);

            var result = new long[keep];
            for (int i = 0; i < keep; i++)
                result[i] = tokens[i];
            return result;
        }

        private int DetectLoop()
        {
            int n = _tokens.Count;
            for (int period = LoopMinPeriod; period <= LoopMaxPeriod; period++)
            {
                // 连续相同 token 由 IdenticalRun 规则处理，不当作周期循环。
                if (_identicalRun >= period)
                    continue;

                int needed = period * LoopRepeatCycles;
                if (n < needed)
                    continue;

                bool periodic = true;
                for (int i = n - needed + period; i < n; i++)
                {
                    if (_tokens[i] != _tokens[i - period])
                    {
                        periodic = false;
                        break;
                    }
                }

                if (periodic)
                    return period;
            }

            return 0;
        }

        private static int ComputeTrimmedLength(
            IReadOnlyList<long> tokens,
            int minPeriod,
            int maxPeriod,
            int repeatCycles)
        {
            int n = tokens.Count;
            if (n < minPeriod * repeatCycles)
                return n;

            int trailingIdenticalRun = 1;
            for (int i = n - 1; i > 0 && tokens[i] == tokens[i - 1]; i--)
                trailingIdenticalRun++;

            for (int period = minPeriod; period <= maxPeriod; period++)
            {
                // 全相同尾部不是周期循环（由 IdenticalRun 规则负责），不裁剪。
                if (trailingIdenticalRun >= period)
                    continue;

                int needed = period * repeatCycles;
                if (n < needed)
                    continue;

                bool periodic = true;
                for (int i = n - needed + period; i < n; i++)
                {
                    if (tokens[i] != tokens[i - period])
                    {
                        periodic = false;
                        break;
                    }
                }

                if (!periodic)
                    continue;

                // 向后尽可能扩展完整循环次数，以便一次裁掉所有多余重复。
                int cycles = repeatCycles;
                while (true)
                {
                    int tailStart = n - cycles * period;
                    int prevStart = tailStart - period;
                    if (prevStart < 0)
                        break;

                    bool extends = true;
                    for (int j = prevStart; j < tailStart; j++)
                    {
                        if (tokens[j] != tokens[j + period])
                        {
                            extends = false;
                            break;
                        }
                    }

                    if (!extends)
                        break;

                    cycles++;
                }

                return n - (cycles - 1) * period;
            }

            return n;
        }
    }

    // ============================================================================
    // B. Audio quality analyzer / streaming gate
    // ============================================================================

    /// <summary>
    /// 音频质量检测阈值。默认值针对 24/32/48 kHz 单通道浮点音频。
    /// </summary>
    public sealed record AudioQualityThresholds
    {
        /// <summary>帧 RMS 低于该值视为静音帧。</summary>
        public double SilenceRms { get; init; } = 0.005;

        /// <summary>连续静音超过该时长判为过长静音（ExcessiveSilence）。</summary>
        public int MaxSilenceMs { get; init; } = 1800;

        /// <summary>尾部静音告警阈值（供上层可选裁剪使用）。</summary>
        public int TrailingSilenceMs { get; init; } = 1200;

        /// <summary>&gt;3 kHz 高通能量占总能量比例阈值（0.75 可覆盖真实 490 ms 擦音尾部的边缘样本）。</summary>
        public double HighFreqRatioThreshold { get; init; } = 0.75;

        /// <summary>高频噪声判定所需的零交叉率阈值。</summary>
        public double HighFreqZcrThreshold { get; init; } = 0.20;

        /// <summary>噪声坍缩判定的最大 RMS（高于此值不视为坍缩噪声）。</summary>
        public double NoiseCollapseMaxRms { get; init; } = 0.05;

        /// <summary>噪声坍缩需连续持续的最短时长。</summary>
        public int NoiseCollapseDurationMs { get; init; } = 500;

        /// <summary>超长擦音需连续持续的最短时长。</summary>
        public int SibilanceDurationMs { get; init; } = 700;

        /// <summary>分析帧长（毫秒）。</summary>
        public int FrameMs { get; init; } = 20;

        /// <summary>分析帧移（毫秒）。</summary>
        public int HopMs { get; init; } = 10;

        /// <summary>
        /// 擦音判定的最大 RMS：中低能量高频持续段才视为擦音，避免把高能纯音误判为擦音。
        /// </summary>
        public double SibilanceMaxRms { get; init; } = 0.20;
    }

    /// <summary>
    /// 音频质量分析结果。时长单位为毫秒，比例/速率为无量纲。
    /// </summary>
    public sealed record AudioQualityMetrics
    {
        /// <summary>最长连续静音时长（毫秒）。</summary>
        public double MaxSilenceMs { get; init; }

        /// <summary>音频末尾连续静音时长（毫秒）。</summary>
        public double TrailingSilenceMs { get; init; }

        /// <summary>最长连续高频（HF ratio 达阈值）时长（毫秒）。</summary>
        public double MaxHighFreqRunMs { get; init; }

        /// <summary>整段音频的 RMS。</summary>
        public double OverallRms { get; init; }

        /// <summary>单帧最大 HF ratio（&gt;3 kHz 能量 / 总能量）。</summary>
        public double MaxHighFreqRatio { get; init; }

        /// <summary>单帧最大零交叉率。</summary>
        public double MaxZcr { get; init; }

        /// <summary>检测到低能量高频噪声坍缩。</summary>
        public bool NoiseCollapseDetected { get; init; }

        /// <summary>检测到超长擦音（噪声坍缩优先，二者同时满足时只置 NoiseCollapseDetected）。</summary>
        public bool SibilanceDetected { get; init; }

        /// <summary>检测到超过 MaxSilenceMs 的连续静音。</summary>
        public bool ExcessiveSilenceDetected { get; init; }

        /// <summary>已分析完成的帧数。</summary>
        public int FrameCount { get; init; }

        /// <summary>已分析样本对应的总时长（毫秒）。</summary>
        public double DurationMs { get; init; }
    }

    /// <summary>
    /// 2 阶 Butterworth 高通 biquad（Direct Form II Transposed）。
    /// </summary>
    internal sealed class BiquadHighPass
    {
        private readonly double _b0;
        private readonly double _b1;
        private readonly double _b2;
        private readonly double _a1;
        private readonly double _a2;
        private double _z1;
        private double _z2;

        public BiquadHighPass(double sampleRate, double cutoffHz, double q)
        {
            double w0 = 2.0 * Math.PI * cutoffHz / sampleRate;
            double cosW0 = Math.Cos(w0);
            double sinW0 = Math.Sin(w0);
            double alpha = sinW0 / (2.0 * q);
            double a0 = 1.0 + alpha;

            _b0 = ((1.0 + cosW0) / 2.0) / a0;
            _b1 = -(1.0 + cosW0) / a0;
            _b2 = ((1.0 + cosW0) / 2.0) / a0;
            _a1 = (-2.0 * cosW0) / a0;
            _a2 = (1.0 - alpha) / a0;
        }

        public float Process(float sample)
        {
            double x = sample;
            double y = _b0 * x + _z1;
            _z1 = _b1 * x - _a1 * y + _z2;
            _z2 = _b2 * x - _a2 * y;
            return (float)y;
        }

        public void Reset()
        {
            _z1 = 0.0;
            _z2 = 0.0;
        }
    }

    /// <summary>
    /// 4 阶 Butterworth 高通（两个 2 阶 biquad 级联，fc=3000 Hz）。
    /// 相比单个 2 阶 biquad，在 32 kHz 采样率下对白噪声的 &gt;3 kHz 能量占比更接近理论值
    /// （~0.8125），使 0.80 阈值在 32k/48k 都保持稳定裕量。
    /// </summary>
    internal sealed class HighPassCascade
    {
        public const double CutoffHz = 3000.0;
        private const double Q1 = 0.541196100146197; // 4th-order Butterworth pole pair 1
        private const double Q2 = 1.306562964876377; // 4th-order Butterworth pole pair 2

        private readonly BiquadHighPass _stage1;
        private readonly BiquadHighPass _stage2;

        public HighPassCascade(int sampleRate)
        {
            _stage1 = new BiquadHighPass(sampleRate, CutoffHz, Q1);
            _stage2 = new BiquadHighPass(sampleRate, CutoffHz, Q2);
        }

        public float Process(float sample)
        {
            return _stage2.Process(_stage1.Process(sample));
        }

        public void Reset()
        {
            _stage1.Reset();
            _stage2.Reset();
        }
    }

    /// <summary>
    /// 有状态的帧分析器：同时供离线 <see cref="AudioQualityAnalyzer"/> 与流式 <see cref="AudioQualityGate"/> 使用，
    /// 保证两条路径的帧划分、高通状态与判定逻辑完全一致。
    /// 帧长 20 ms、帧移 10 ms，帧从音频起点按帧移对齐；不足一帧的尾部样本计入 OverallRms 但不生成完整帧。
    /// </summary>
    internal sealed class AudioQualityStreamAnalyzer
    {
        private readonly int _sampleRate;
        private readonly AudioQualityThresholds _thresholds;
        private readonly int _frameSamples;
        private readonly int _hopSamples;
        private readonly HighPassCascade _highPass;
        private readonly float[] _rawRing;
        private readonly float[] _hfRing;

        private int _ringPos;
        private int _filled;
        private int _hopCounter;

        private long _totalSamples;
        private double _totalSumSq;
        private int _frameCount;

        private double _maxHighFreqRatio;
        private double _maxZcr;

        private int _silenceRunFrames;
        private double _currentSilenceMs;
        private double _maxSilenceMs;
        private double _trailingSilenceMs;
        private bool _excessiveSilence;

        private int _highFreqRunFrames;
        private double _maxHighFreqRunMs;

        private int _noiseRunFrames;
        private double _noiseRunSumRaw;
        private double _noiseRunSumHf;
        private bool _noiseCollapse;

        private int _sibilanceRunFrames;
        private double _sibilanceRunSumRaw;
        private double _sibilanceRunSumHf;
        private bool _sibilance;

        public AudioQualityStreamAnalyzer(int sampleRate, AudioQualityThresholds thresholds)
        {
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), sampleRate, "sampleRate must be positive.");
            ArgumentNullException.ThrowIfNull(thresholds);
            if (thresholds.FrameMs <= 0)
                throw new ArgumentOutOfRangeException(nameof(thresholds), thresholds.FrameMs, "FrameMs must be positive.");
            if (thresholds.HopMs <= 0)
                throw new ArgumentOutOfRangeException(nameof(thresholds), thresholds.HopMs, "HopMs must be positive.");
            if (thresholds.HopMs > thresholds.FrameMs)
                throw new ArgumentOutOfRangeException(nameof(thresholds), thresholds.HopMs, "HopMs must be <= FrameMs.");

            _sampleRate = sampleRate;
            _thresholds = thresholds;
            _frameSamples = Math.Max(1, (int)((long)sampleRate * thresholds.FrameMs / 1000L));
            _hopSamples = Math.Max(1, (int)((long)sampleRate * thresholds.HopMs / 1000L));
            _highPass = new HighPassCascade(sampleRate);
            _rawRing = new float[_frameSamples];
            _hfRing = new float[_frameSamples];
        }

        public bool NoiseCollapseDetected => _noiseCollapse;
        public bool SibilanceDetected => _sibilance;

        public void AddSamples(ReadOnlySpan<float> samples)
        {
            for (int i = 0; i < samples.Length; i++)
            {
                float raw = samples[i];
                float hf = _highPass.Process(raw);

                _totalSamples++;
                _totalSumSq += (double)raw * raw;

                _rawRing[_ringPos] = raw;
                _hfRing[_ringPos] = hf;
                _ringPos++;
                if (_ringPos == _frameSamples)
                    _ringPos = 0;

                if (_filled < _frameSamples)
                    _filled++;

                _hopCounter++;
                if (_filled == _frameSamples && _hopCounter >= _hopSamples)
                {
                    EmitFrame();
                    _hopCounter = 0;
                }
            }
        }

        public AudioQualityMetrics GetMetrics()
        {
            return new AudioQualityMetrics
            {
                MaxSilenceMs = _maxSilenceMs,
                TrailingSilenceMs = _trailingSilenceMs,
                MaxHighFreqRunMs = _maxHighFreqRunMs,
                OverallRms = _totalSamples > 0 ? Math.Sqrt(_totalSumSq / _totalSamples) : 0.0,
                MaxHighFreqRatio = _maxHighFreqRatio,
                MaxZcr = _maxZcr,
                NoiseCollapseDetected = _noiseCollapse,
                SibilanceDetected = _sibilance,
                ExcessiveSilenceDetected = _excessiveSilence,
                FrameCount = _frameCount,
                DurationMs = _sampleRate > 0 ? _totalSamples * 1000.0 / _sampleRate : 0.0
            };
        }

        public void Reset()
        {
            _highPass.Reset();
            Array.Clear(_rawRing, 0, _rawRing.Length);
            Array.Clear(_hfRing, 0, _hfRing.Length);
            _ringPos = 0;
            _filled = 0;
            _hopCounter = 0;

            _totalSamples = 0;
            _totalSumSq = 0.0;
            _frameCount = 0;
            _maxHighFreqRatio = 0.0;
            _maxZcr = 0.0;

            _silenceRunFrames = 0;
            _currentSilenceMs = 0.0;
            _maxSilenceMs = 0.0;
            _trailingSilenceMs = 0.0;
            _excessiveSilence = false;

            _highFreqRunFrames = 0;
            _maxHighFreqRunMs = 0.0;

            _noiseRunFrames = 0;
            _noiseRunSumRaw = 0.0;
            _noiseRunSumHf = 0.0;
            _noiseCollapse = false;

            _sibilanceRunFrames = 0;
            _sibilanceRunSumRaw = 0.0;
            _sibilanceRunSumHf = 0.0;
            _sibilance = false;
        }

        private void EmitFrame()
        {
            int n = _frameSamples;
            double sumRaw = 0.0;
            double sumHf = 0.0;
            int crossings = 0;

            float prev = _rawRing[_ringPos];
            for (int i = 0; i < n; i++)
            {
                int idx = _ringPos + i;
                if (idx >= n)
                    idx -= n;

                float raw = _rawRing[idx];
                float hf = _hfRing[idx];
                sumRaw += (double)raw * raw;
                sumHf += (double)hf * hf;

                if (i > 0)
                {
                    if ((prev >= 0f && raw < 0f) || (prev < 0f && raw >= 0f))
                        crossings++;
                }
                prev = raw;
            }

            double rms = Math.Sqrt(sumRaw / n);
            double hfRatio = sumRaw > 1e-12 ? sumHf / sumRaw : 0.0;
            if (hfRatio > 1.0)
                hfRatio = 1.0;
            double zcr = n > 1 ? (double)crossings / (n - 1) : 0.0;

            UpdateMetrics(rms, hfRatio, zcr, sumRaw, sumHf);
        }

        private void UpdateMetrics(double rms, double hfRatio, double zcr, double sumRaw, double sumHf)
        {
            _frameCount++;
            if (hfRatio > _maxHighFreqRatio)
                _maxHighFreqRatio = hfRatio;
            if (zcr > _maxZcr)
                _maxZcr = zcr;

            // 1) 连续静音
            if (rms < _thresholds.SilenceRms)
            {
                _silenceRunFrames++;
                _currentSilenceMs = RunDurationMs(_silenceRunFrames);
                if (_currentSilenceMs > _maxSilenceMs)
                    _maxSilenceMs = _currentSilenceMs;
                _trailingSilenceMs = _currentSilenceMs;
                if (_currentSilenceMs >= _thresholds.MaxSilenceMs)
                    _excessiveSilence = true;
            }
            else
            {
                _silenceRunFrames = 0;
                _currentSilenceMs = 0.0;
                _trailingSilenceMs = 0.0;
            }

            // 2) 高频连续段（单帧 HF ratio 达阈值）
            if (hfRatio >= _thresholds.HighFreqRatioThreshold)
            {
                _highFreqRunFrames++;
                double durationMs = RunDurationMs(_highFreqRunFrames);
                if (durationMs > _maxHighFreqRunMs)
                    _maxHighFreqRunMs = durationMs;
            }
            else
            {
                _highFreqRunFrames = 0;
            }

            // 3) 噪声坍缩：低能量 + 高 ZCR + 高频能量占比高，持续达阈值。
            //    高频占比使用整个候选段累计能量比，避免短帧统计波动（尤其 32 kHz 白噪声）打断连续段。
            bool noiseCandidate = rms >= _thresholds.SilenceRms
                && rms <= _thresholds.NoiseCollapseMaxRms
                && zcr >= _thresholds.HighFreqZcrThreshold;
            if (noiseCandidate)
            {
                _noiseRunFrames++;
                _noiseRunSumRaw += sumRaw;
                _noiseRunSumHf += sumHf;
                double durationMs = RunDurationMs(_noiseRunFrames);
                double runHfRatio = _noiseRunSumRaw > 1e-12 ? _noiseRunSumHf / _noiseRunSumRaw : 0.0;
                if (durationMs >= _thresholds.NoiseCollapseDurationMs
                    && runHfRatio >= _thresholds.HighFreqRatioThreshold)
                {
                    _noiseCollapse = true;
                    _sibilance = false; // 噪声坍缩优先
                }
            }
            else
            {
                _noiseRunFrames = 0;
                _noiseRunSumRaw = 0.0;
                _noiseRunSumHf = 0.0;
            }

            // 4) 超长擦音：中低 RMS 持续高频段，持续达阈值且未判为噪声坍缩。
            bool sibilanceCandidate = rms >= _thresholds.SilenceRms
                && rms <= _thresholds.SibilanceMaxRms;
            if (sibilanceCandidate)
            {
                _sibilanceRunFrames++;
                _sibilanceRunSumRaw += sumRaw;
                _sibilanceRunSumHf += sumHf;
                double durationMs = RunDurationMs(_sibilanceRunFrames);
                double runHfRatio = _sibilanceRunSumRaw > 1e-12 ? _sibilanceRunSumHf / _sibilanceRunSumRaw : 0.0;
                if (!_noiseCollapse
                    && durationMs >= _thresholds.SibilanceDurationMs
                    && runHfRatio >= _thresholds.HighFreqRatioThreshold)
                {
                    _sibilance = true;
                }
            }
            else
            {
                _sibilanceRunFrames = 0;
                _sibilanceRunSumRaw = 0.0;
                _sibilanceRunSumHf = 0.0;
            }
        }

        private double RunDurationMs(int frameCount)
        {
            if (frameCount <= 0)
                return 0.0;
            return ((frameCount - 1) * (double)_hopSamples + _frameSamples) * 1000.0 / _sampleRate;
        }
    }

    /// <summary>
    /// 离线音频质量分析器（纯 C#，无 FFT 依赖）。
    /// 使用 4 阶 Butterworth 高通（fc=3000 Hz，两个 2 阶 biquad 级联）分离 &gt;3 kHz 能量，
    /// 按 20 ms 帧长 / 10 ms 帧移计算 RMS、ZCR 与 HF ratio。
    /// </summary>
    public static class AudioQualityAnalyzer
    {
        public static AudioQualityMetrics Analyze(
            float[] audio,
            int sampleRate,
            AudioQualityThresholds? thresholds = null)
        {
            ArgumentNullException.ThrowIfNull(audio);
            var analyzer = new AudioQualityStreamAnalyzer(sampleRate, thresholds ?? new AudioQualityThresholds());
            analyzer.AddSamples(audio);
            return analyzer.GetMetrics();
        }
    }

    /// <summary>
    /// 有状态的流式/分块音频质量门。
    /// <para>
    /// 检测：跨 chunk 维护高通滤波器与 20 ms/10 ms 帧分析状态；检测到噪声坍缩或超长擦音后
    /// <see cref="ShouldStop"/> 置 true，供上层停止流式生成。检测逻辑不改变正常音频样本。
    /// </para>
    /// <para>
    /// 静音裁剪：按样本幅度判断，连续样本满足 |sample| &lt; <see cref="AudioQualityThresholds.SilenceRms"/>
    /// 视为静音样本；保留前 MaxSilenceMs 的静音样本，超出部分直接丢弃，不缓冲、不延迟正常音频。
    /// 幅度达到阈值的正常样本逐样本原样输出（无裁剪发生时直接返回输入 chunk 引用）。
    /// 注意：若长时间静音后紧接的正常音频开头恰好有低于阈值的样本（例如相位从 0 开始的极少数样本），
    /// 这些样本会按静音处理，这是无延迟逐样本裁剪的固有权衡。
    /// </para>
    /// </summary>
    public sealed class AudioQualityGate
    {
        private readonly AudioQualityStreamAnalyzer _analyzer;
        private readonly long _maxSilenceSamples;
        private long _quietRunSamples;

        public int SampleRate { get; }
        public AudioQualityThresholds Thresholds { get; }

        /// <summary>检测到噪声坍缩或超长擦音后置 true，供上层停止生成。</summary>
        public bool ShouldStop => _analyzer.NoiseCollapseDetected || _analyzer.SibilanceDetected;

        public AudioQualityGate(int sampleRate, AudioQualityThresholds? thresholds = null)
        {
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), sampleRate, "sampleRate must be positive.");

            SampleRate = sampleRate;
            Thresholds = thresholds ?? new AudioQualityThresholds();
            _analyzer = new AudioQualityStreamAnalyzer(sampleRate, Thresholds);
            _maxSilenceSamples = Math.Max(0L, (long)sampleRate * Math.Max(0, Thresholds.MaxSilenceMs) / 1000L);
        }

        /// <summary>
        /// 处理一个音频 chunk：分析全部输入样本，并裁掉超过 MaxSilenceMs 的连续静音样本。
        /// 正常音频样本逐样本保持不变；无裁剪时返回原 chunk。
        /// </summary>
        public float[] Process(float[] chunk)
        {
            ArgumentNullException.ThrowIfNull(chunk);
            if (chunk.Length == 0)
                return chunk;

            _analyzer.AddSamples(chunk);

            float[]? output = null;
            int outLen = 0;
            double silenceThreshold = Thresholds.SilenceRms;

            for (int i = 0; i < chunk.Length; i++)
            {
                float sample = chunk[i];
                bool quiet = Math.Abs(sample) < silenceThreshold;

                if (quiet)
                {
                    _quietRunSamples++;
                    if (_quietRunSamples > _maxSilenceSamples)
                    {
                        if (output == null)
                        {
                            output = new float[chunk.Length];
                            if (i > 0)
                                Array.Copy(chunk, 0, output, 0, i);
                            outLen = i;
                        }
                        continue;
                    }
                }
                else
                {
                    _quietRunSamples = 0;
                }

                if (output != null)
                    output[outLen++] = sample;
            }

            if (output == null)
                return chunk;
            if (outLen == 0)
                return Array.Empty<float>();
            if (outLen == output.Length)
                return output;

            var trimmed = new float[outLen];
            Array.Copy(output, trimmed, outLen);
            return trimmed;
        }

        public AudioQualityMetrics GetMetrics() => _analyzer.GetMetrics();

        public void Reset()
        {
            _analyzer.Reset();
            _quietRunSamples = 0;
        }
    }
}

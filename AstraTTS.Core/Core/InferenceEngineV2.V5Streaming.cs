using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Inference;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// V5 流式合成的窗口参数。所有字段留空时采用模型 <c>config.json</c> 的 v5 段
    /// （对应上游 <c>streaming_chunk_seconds</c> / <c>streaming_lookahead_seconds</c> /
    /// <c>streaming_overlap_seconds</c> / <c>gpt_streaming_lookahead_seconds</c> 的默认值）。
    /// </summary>
    public sealed class V5StreamOptions
    {
        /// <summary>核心窗口帧数（100 Hz 帧网格，200 ≈ 2.0 秒），用于首窗。</summary>
        public int? CoreFrames { get; set; }

        /// <summary>首窗后的窗口帧数上限；缺省取模型配置，DML 固定桶模式下自动维持单形状。</summary>
        public int? MaxCoreFrames { get; set; }

        /// <summary>前视帧数：为编码器非因果注意力提供的尾部上下文。</summary>
        public int? LookaheadFrames { get; set; }

        /// <summary>交叉淡化帧数（4 帧 = 1920 样本 @48 kHz）。</summary>
        public int? OverlapFrames { get; set; }

        /// <summary>首窗等待语义 token 的提前量帧数；缺省为 0（仅消费 core + lookahead）。</summary>
        public int? FirstWindowHoldbackFrames { get; set; }

        /// <summary>等待语义 token 的提前量帧数（用于后续稳态窗口；若显式指定且未单独指定首窗提前量，则同时作用于首窗）。</summary>
        public int? HoldbackFrames { get; set; }

        /// <summary>声码器重算的历史帧数下限。</summary>
        public int? LeftContextFrames { get; set; }

        /// <summary>Euler 步数（4/8/16/32）。</summary>
        public int? SampleSteps { get; set; }

        /// <summary>CFG 系数，0 表示关闭。</summary>
        public float? CfgRate { get; set; }

        /// <summary>语速倍率（&gt; 0，1.0 ± 0.01 时旁路重采样保持原样输出）。</summary>
        public float? Speed { get; set; }
    }

    /// <summary>
    /// V5 流式合成状态机，逐行移植上游 <c>TTS_infer_pack/streaming.py::stream_v5_windows</c>。
    /// <para>
    /// 每来一批语义 token 就整体重跑一次 <c>decode_encp</c>，但只提交已经拿到
    /// 「核心窗口 + 前视 + 提前量」的声学帧；声码器每次带上历史 mel 一起重算，
    /// 再与上一块留出的尾部做线性交叉淡化，保证拼接处连续。
    /// </para>
    /// <para>
    /// CFM 从随机噪声出发，所以流式结果与整句合成不可能逐样本相同；两边的声学帧划分一致。
    /// </para>
    /// </summary>
    public sealed class V5StreamingSynthesizer : IDisposable
    {
        private readonly InferenceEngineV2 _engine;
        private readonly V5PromptState _prompt;
        private readonly int _steps;
        private readonly float _cfg;
        private readonly float _speed;
        private readonly SemanticTokenResampler? _resampler;
        private readonly List<long>? _resampledTokens;

        private readonly long[] _targetPhones;
        private readonly int _melCh;
        private readonly int _vocoderUpsample;
        private readonly int _framesPerToken;
        private readonly int _coreFrames;
        private readonly int _coreFramesMax;
        private readonly int _futureFrames;
        private readonly int _firstWindowHoldbackFrames;
        private readonly int _holdbackFrames;
        private readonly int _historyLimit;

        private readonly float[] _refFeatures;
        private readonly float[] _refMel;
        private readonly int _refCount;

        private readonly int _leftFrames;
        private readonly int _fadeSamples;
        private readonly float[]? _alpha;
        /// <summary>首窗 cfm 的固定帧数（= ref + core + future）。</summary>
        private readonly int _cfmFixedFrames;
        /// <summary>首窗之后大窗口的固定帧数（= ref + maxCore + future）。</summary>
        private readonly int _cfmFixedFramesMax;
        /// <summary>本句声码器的固定帧数（= left + core + future）。</summary>
        private readonly int _vocFixedFrames;
        private readonly int _vocFixedFramesMax;

        private float[] _historyMel = Array.Empty<float>();
        private int _historyFrames;
        private float[]? _pending;
        private int _cursor;
        private int _previousTokens;
        private IV5EncpTargetContext? _targetContext;
        private bool _disposed;

        internal V5StreamingSynthesizer(InferenceEngineV2 engine, long[] targetPhones, V5StreamOptions options, V5PromptState prompt)
        {
            _engine = engine;
            _targetPhones = targetPhones;
            _prompt = prompt ?? throw new ArgumentNullException(nameof(prompt));

            InferenceEngineV2.ValidateV5StreamWindow(options.CoreFrames, options.MaxCoreFrames);

            var v5 = engine.V5Config;
            _melCh = v5.MelChannels;
            _vocoderUpsample = v5.VocoderUpsample;
            _framesPerToken = Math.Max(1, v5.SemanticFramesPerToken);

            _futureFrames = Math.Max(0, options.LookaheadFrames ?? v5.StreamLookaheadFrames);
            _holdbackFrames = Math.Max(0, options.HoldbackFrames ?? v5.StreamHoldbackFrames);
            _firstWindowHoldbackFrames = Math.Max(0,
                options.FirstWindowHoldbackFrames ?? options.HoldbackFrames ?? v5.StreamFirstWindowHoldbackFrames);

            // count = min(500, fea_ref, refer_mel)，取尾部帧
            var (feaRef, feaRefFrames) = engine.RunV5EncpReference(
                _prompt.PromptSemantic, _prompt.PromptPhones,
                _prompt.ReferSpec, _prompt.ReferSpecLen,
                _prompt.EncpCacheKey,
                cancellationToken: default,
                priority: BatchPriority.High);

            int referMelFrames = _prompt.ReferMelFrames;
            int refFrames = Math.Min(feaRefFrames, referMelFrames);
            if (refFrames <= 0)
                throw new InvalidOperationException(
                    $"V5 参考特征为空 (fea_ref={feaRefFrames}, refer_mel={referMelFrames})");

            _refCount = Math.Min(v5.ReferenceFrames, refFrames);
            int start = refFrames - _refCount;
            _refFeatures = InferenceEngineV2.TakeFrames(feaRef, feaRefFrames, start, _refCount);
            _refMel = InferenceEngineV2.TakeFrames(_prompt.ReferMel, referMelFrames, start, _refCount);

            (_coreFrames, _coreFramesMax) = InferenceEngineV2.ClampV5StreamWindow(
                options.CoreFrames,
                options.MaxCoreFrames,
                v5.StreamCoreFrames,
                v5.StreamCoreFramesMax,
                v5.TotalChunkFrames,
                _refCount,
                _futureFrames);

            int overlapFrames = Math.Min(Math.Max(0, options.OverlapFrames ?? v5.StreamOverlapFrames),
                                         _coreFrames - 1);

            // 与上游一致：多数情况下保留 24 帧声码器历史上下文
            _leftFrames = Math.Max(options.LeftContextFrames ?? v5.StreamLeftContextFrames, overlapFrames);
            _historyLimit = Math.Max(_leftFrames, v5.RollingTailFrames);
            _fadeSamples = overlapFrames * _vocoderUpsample;
            if (_fadeSamples > 0)
            {
                _alpha = new float[_fadeSamples];
                for (int i = 0; i < _fadeSamples; i++)
                    _alpha[i] = _fadeSamples == 1 ? 1f : i / (float)(_fadeSamples - 1);
            }

            _steps = options.SampleSteps ?? 4;
            _cfg = options.CfgRate ?? 0f;
            _speed = options.Speed ?? 1.0f;
            SemanticTokenResampler.ValidateSpeed(_speed);
            if (!SemanticTokenResampler.IsUnitSpeed(_speed))
            {
                _resampler = new SemanticTokenResampler(_speed);
                _resampledTokens = new List<long>();
            }

            // Native CPU backend has no accelerator fixed-shape buckets.
            _cfmFixedFrames = 0;
            _vocFixedFrames = 0;
            _cfmFixedFramesMax = 0;
            _vocFixedFramesMax = 0;
        }

        /// <summary>已提交（已产生音频）的声学帧数。</summary>
        public int Cursor => _cursor;

        /// <summary>首窗实际使用的核心窗口大小（帧）。</summary>
        public int EffectiveCoreFrames => _coreFrames;

        /// <summary>首窗之后实际使用的核心窗口上限（帧）。</summary>
        public int EffectiveMaxCoreFrames => _coreFramesMax;

        /// <summary>首窗实际使用的提前量帧数。</summary>
        public int EffectiveFirstWindowHoldbackFrames => _firstWindowHoldbackFrames;

        /// <summary>后续窗口实际使用的提前量帧数。</summary>
        public int EffectiveHoldbackFrames => _holdbackFrames;

        /// <summary>已输出的采样总数。</summary>
        public long EmittedSamples { get; private set; }

        /// <summary>首次产出音频所需的最小原始语义 token 数。</summary>
        public int MinimumTokensForFirstBlock
        {
            get
            {
                int stretchedNeeded = (int)((_coreFrames + _futureFrames + _firstWindowHoldbackFrames + _framesPerToken - 1) / _framesPerToken);
                return _resampler != null
                    ? SemanticTokenResampler.ComputeRequiredSourceTokens(stretchedNeeded, _speed)
                    : stretchedNeeded;
            }
        }

        private int CoreFramesForNextWindow => _cursor == 0 ? _coreFrames : _coreFramesMax;

        private int HoldbackFramesForNextWindow => _cursor == 0 ? _firstWindowHoldbackFrames : _holdbackFrames;

        /// <summary>
        /// 下一次 <see cref="Push"/> 至少需要的原始语义 token 数（不足时 Push 会立即返回、什么都不做）。
        /// 调用方可以先用它做廉价判断，避免把不会产出音频的窗口丢到后台线程。
        /// </summary>
        public int TokensNeededToEmit
        {
            get
            {
                int stretchedNeeded = (int)((_cursor + CoreFramesForNextWindow + _futureFrames + HoldbackFramesForNextWindow + _framesPerToken - 1) / _framesPerToken);
                return _resampler != null
                    ? SemanticTokenResampler.ComputeRequiredSourceTokens(stretchedNeeded, _speed)
                    : stretchedNeeded;
            }
        }

        /// <summary>
        /// 在后台线程执行一次 <see cref="Push"/>，供流式管线与语义 token 生成重叠。
        /// </summary>
        /// <remarks>
        /// 窗口之间共享 <c>_cursor/_historyMel/_pending</c> 状态，所以两次 Push <b>不能并发</b>：
        /// 调用方必须等上一个任务完成后才能发起下一个（管线里同一时刻只有一个在途任务）。
        /// </remarks>
        internal Task<IReadOnlyList<float[]>> PushAsync(
            IReadOnlyList<long> tokensSoFar,
            bool finished,
            int maxThreads = 0,
            CancellationToken cancellationToken = default)
            => Task.Run(() =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (maxThreads > 0 && !_engine.AllV5AcousticModulesUseVulkan)
                {
                    using var _ = AstraTTS.Inference.NativeBlas.BeginThreadCap(maxThreads);
                    return Push(tokensSoFar, finished, cancellationToken);
                }
                return Push(tokensSoFar, finished, cancellationToken);
            }, cancellationToken);

        /// <summary>
        /// 推入「截至目前」的语义 token 序列（上游语义流只增不减）。
        /// </summary>
        /// <param name="tokensSoFar">从头开始的全部语义 token。</param>
        /// <param name="finished">语义流是否已结束（EOS）。</param>
        /// <param name="cancellationToken">取消令牌。</param>
        /// <returns>本次新产出的音频块（48 kHz 单声道 float，可能为空）。</returns>
        public IReadOnlyList<float[]> Push(
            IReadOnlyList<long> tokensSoFar,
            bool finished,
            CancellationToken cancellationToken = default)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(V5StreamingSynthesizer));
            cancellationToken.ThrowIfCancellationRequested();
            var emitted = new List<float[]>();
            int n = tokensSoFar.Count;
            if (n < _previousTokens)
                throw new InvalidOperationException(
                    $"语义流回退：本次 {n} 个 token 少于上一次的 {_previousTokens} 个");

            int deltaLen = n - _previousTokens;
            if (_resampler != null)
            {
                if (deltaLen > 0 || (finished && !_resampler.IsFinalized))
                {
                    long[] stretchedDelta;
                    if (deltaLen == 0)
                    {
                        stretchedDelta = _resampler.Push(ReadOnlySpan<long>.Empty, finished);
                    }
                    else if (tokensSoFar is long[] arr)
                    {
                        stretchedDelta = _resampler.Push(arr.AsSpan(_previousTokens, deltaLen), finished);
                    }
                    else if (tokensSoFar is List<long> list)
                    {
                        stretchedDelta = _resampler.Push(CollectionsMarshal.AsSpan(list).Slice(_previousTokens, deltaLen), finished);
                    }
                    else
                    {
                        var rawDelta = new long[deltaLen];
                        for (int i = 0; i < deltaLen; i++) rawDelta[i] = tokensSoFar[_previousTokens + i];
                        stretchedDelta = _resampler.Push(rawDelta, finished);
                    }

                    if (stretchedDelta.Length > 0)
                        _resampledTokens!.AddRange(stretchedDelta);
                }
            }
            _previousTokens = n;

            int stretchedCount = _resampledTokens != null ? _resampledTokens.Count : n;

            // 声学帧网格基于变速后的语义 token 数（speed 已在 encp 图里折叠为 1）：
            // 每个变速后 token 对应 _framesPerToken 帧，不足一个核心窗口 + 前视 + 提前量时不触发 encp。
            long neededFrames = _cursor + CoreFramesForNextWindow + _futureFrames + HoldbackFramesForNextWindow;
            long neededTokens = (neededFrames + _framesPerToken - 1) / _framesPerToken;
            if (!finished && stretchedCount < neededTokens)
                return emitted;

            long expectedTotal = (long)stretchedCount * _framesPerToken;
            if (_cursor >= expectedTotal)
            {
                if (finished)
                {
                    if (_pending != null)
                    {
                        emitted.Add(_pending);
                        EmittedSamples += _pending.Length;
                        _pending = null;
                    }
                    ReleaseTargetContext();
                }
                return emitted;
            }

            long[] targetTokens;
            if (_resampledTokens != null)
            {
                targetTokens = _resampledTokens.ToArray();
            }
            else
            {
                targetTokens = new long[n];
                for (int i = 0; i < n; i++) targetTokens[i] = tokensSoFar[i];
            }

            int expectedTotalFrames = checked(targetTokens.Length * _framesPerToken);
            int initialTail = _cursor == 0
                ? 0
                : Math.Min(Math.Min(_engine.V5Config.RollingTailFrames, _refCount), _historyFrames);
            int sliceStart = _cursor - initialTail;
            int sliceEnd = ComputeRequiredSliceEnd(expectedTotalFrames, finished);
            if (sliceEnd <= _cursor)
            {
                if (finished)
                    ReleaseTargetContext();
                return emitted;
            }
            int requestedSliceFrames = sliceEnd - sliceStart;

            cancellationToken.ThrowIfCancellationRequested();
            _targetContext ??= _engine.PrepareV5EncpTargetContext(
                _prompt.PromptSemantic, _prompt.PromptPhones,
                _targetPhones,
                _prompt.ReferSpec, _prompt.ReferSpecLen,
                _prompt.EncpCacheKey,
                cancellationToken,
                BatchPriority.High);

            var (feaTodoSlice, feaTodoSliceFrames, total) = _engine.RunV5EncpTargetSlice(
                _prompt.PromptSemantic, _prompt.PromptPhones,
                targetTokens, _targetPhones,
                _prompt.ReferSpec, _prompt.ReferSpecLen,
                sliceStart, requestedSliceFrames,
                _prompt.EncpCacheKey,
                _targetContext,
                cancellationToken,
                BatchPriority.High);

            int SafeEndForNextWindow() =>
                finished ? total : Math.Max(0, total - _futureFrames - HoldbackFramesForNextWindow);

            while (_cursor < total && (finished || _cursor + CoreFramesForNextWindow <= SafeEndForNextWindow()))
            {
                cancellationToken.ThrowIfCancellationRequested();
                int core = CoreFramesForNextWindow;
                int end = Math.Min(_cursor + core, total);
                // 已结束且剩余帧不超过本窗已计算的前视范围时，直接吸收尾部，
                // 避免为了几帧尾音再开一个带完整参考上下文的窗口。
                if (finished && total - _cursor <= core + _futureFrames)
                    end = total;

                float[] prompt;
                float[] features;
                if (_cursor == 0)
                {
                    prompt = _refMel;
                    features = _refFeatures;
                }
                else
                {
                    int tail = Math.Min(Math.Min(_engine.V5Config.RollingTailFrames, _refCount), _historyFrames);
                    int prefix = _refCount - tail;
                    prompt = InferenceEngineV2.ConcatFrames(
                        InferenceEngineV2.TakeFrames(_refMel, _refCount, 0, prefix), prefix,
                        InferenceEngineV2.TakeFrames(_historyMel, _historyFrames, _historyFrames - tail, tail), tail);
                    features = InferenceEngineV2.ConcatFrames(
                        InferenceEngineV2.TakeFrames(_refFeatures, _refCount, 0, prefix), prefix,
                        InferenceEngineV2.TakeFrames(feaTodoSlice, feaTodoSliceFrames, (_cursor - tail) - sliceStart, tail), tail);
                }

                int segEnd = Math.Min(end + _futureFrames, total);
                int segFrames = segEnd - _cursor;
                int muFrames = _refCount + segFrames;

                // mu = cat((features, target[cursor:segEnd]), -1) → [512, T]，再用 [T, 512] 送 cfm_step
                var targetChunk = InferenceEngineV2.TakeFrames(feaTodoSlice, feaTodoSliceFrames, _cursor - sliceStart, segFrames);
                var muChannelsFirst = InferenceEngineV2.ConcatFrames(features, _refCount, targetChunk, segFrames);
                var condition = InferenceEngineV2.ChannelsToFrames(muChannelsFirst, 512, muFrames);

                double cfmBefore = _engine.Stats.CfmStepMs;
                double vocBefore = _engine.Stats.VocoderMs;

                cancellationToken.ThrowIfCancellationRequested();
                var generatedFull = _engine.RunV5CfmInference(condition, muFrames, prompt, _refCount, _steps, _cfg,
                                                              _cursor == 0 ? _cfmFixedFrames : _cfmFixedFramesMax,
                                                              cancellationToken, BatchPriority.High);
                // 上游: generated = cfm(...)[..., prompt.shape[-1]:]
                var generated = InferenceEngineV2.TakeFrames(generatedFull, muFrames, _refCount, segFrames);

                // 声码器：带上历史帧一起重算，再按 offset 裁掉历史区域
                int leftLen = Math.Min(_leftFrames, _historyFrames);
                var left = InferenceEngineV2.TakeFrames(_historyMel, _historyFrames,
                    _historyFrames - leftLen, leftLen);
                var vocMel = InferenceEngineV2.ConcatFrames(left, leftLen, generated, segFrames);
                cancellationToken.ThrowIfCancellationRequested();
                var audio = RunVocoder(vocMel, leftLen + segFrames, cancellationToken);

                int offset = leftLen * _vocoderUpsample;
                int want = (end - _cursor) * _vocoderUpsample;
                if (offset + want > audio.Length)
                    throw new InvalidOperationException(
                        $"声码器返回的窗口不完整: {audio.Length} 采样，需要 {offset + want}");

                var current = new float[want];
                Array.Copy(audio, offset, current, 0, want);

                if (_engine.DebugMode)
                    _engine.DebugLog($"[V5] 窗口 cursor={_cursor} end={end}/{total} seg={segFrames} " +
                                     $"cfm={_engine.Stats.CfmStepMs - cfmBefore:F0}ms " +
                                     $"voc={_engine.Stats.VocoderMs - vocBefore:F0}ms " +
                                     $"cfmShape={Math.Max(_cursor == 0 ? _cfmFixedFrames : _cfmFixedFramesMax, muFrames)}");

                bool keepPending = _fadeSamples > 0 && (!finished || end != total);
                if (_pending == null)
                {
                    // 上游: prefix_audio = current[:0]（空）
                    if (keepPending && want > _fadeSamples)
                    {
                        var block = new float[want - _fadeSamples];
                        Array.Copy(current, block, block.Length);
                        _pending = new float[_fadeSamples];
                        Array.Copy(current, want - _fadeSamples, _pending, 0, _fadeSamples);
                        emitted.Add(block);
                    }
                    else
                    {
                        _pending = null;
                        emitted.Add(current);
                    }
                }
                else
                {
                    // 上一块留出的尾部与本次重算出的同一区域做线性交叉淡化
                    var overlap = new float[_fadeSamples];
                    for (int i = 0; i < _fadeSamples; i++)
                    {
                        int ia = offset - _fadeSamples + i;
                        float right = ia >= 0 && ia < audio.Length ? audio[ia] : 0f;
                        overlap[i] = _pending[i] * (1f - _alpha![i]) + right * _alpha[i];
                    }

                    if (keepPending && want > _fadeSamples)
                    {
                        var block = new float[overlap.Length + want - _fadeSamples];
                        Array.Copy(overlap, block, overlap.Length);
                        Array.Copy(current, 0, block, overlap.Length, want - _fadeSamples);
                        _pending = new float[_fadeSamples];
                        Array.Copy(current, want - _fadeSamples, _pending, 0, _fadeSamples);
                        emitted.Add(block);
                    }
                    else
                    {
                        var block = new float[overlap.Length + want];
                        Array.Copy(overlap, block, overlap.Length);
                        Array.Copy(current, 0, block, overlap.Length, want);
                        _pending = null;
                        emitted.Add(block);
                    }
                }

                // history = cat((history, generated[..., :end-cursor]), -1)[..., -max(left,32):]
                var accepted = InferenceEngineV2.TakeFrames(generated, segFrames, 0, end - _cursor);
                _historyMel = InferenceEngineV2.ConcatFrames(_historyMel, _historyFrames, accepted, end - _cursor);
                _historyFrames += end - _cursor;
                if (_historyFrames > _historyLimit)
                {
                    _historyMel = InferenceEngineV2.TakeFrames(_historyMel, _historyFrames,
                        _historyFrames - _historyLimit, _historyLimit);
                    _historyFrames = _historyLimit;
                }

                _cursor = end;
            }

            foreach (var block in emitted)
                EmittedSamples += block.Length;

            if (finished)
            {
                if (_cursor != total)
                    throw new InvalidOperationException(
                        $"流式合成未能冲刷全部声学帧: cursor={_cursor}, total={total}");
                if (_pending != null)
                {
                    emitted.Add(_pending);
                    EmittedSamples += _pending.Length;
                    _pending = null;
                }
                ReleaseTargetContext();
            }

            return emitted;
        }

        private int ComputeRequiredSliceEnd(int total, bool finished)
        {
            int simCursor = _cursor;
            int sliceEnd = _cursor;
            while (simCursor < total)
            {
                int simCore = simCursor == 0 ? _coreFrames : _coreFramesMax;
                int simHoldback = simCursor == 0 ? _firstWindowHoldbackFrames : _holdbackFrames;
                int simSafeEnd = finished ? total : Math.Max(0, total - _futureFrames - simHoldback);
                if (!finished && simCursor + simCore > simSafeEnd)
                    break;
                int simEnd = Math.Min(simCursor + simCore, total);
                if (finished && total - simCursor <= simCore + _futureFrames)
                    simEnd = total;
                int simSegEnd = Math.Min(simEnd + _futureFrames, total);
                if (simSegEnd > sliceEnd)
                    sliceEnd = simSegEnd;
                simCursor = simEnd;
            }
            return sliceEnd;
        }

        private void ReleaseTargetContext()
        {
            var ctx = _targetContext;
            _targetContext = null;
            ctx?.Dispose();
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            ReleaseTargetContext();
        }

        private float[] RunVocoder(float[] mel, int frames, CancellationToken cancellationToken)
        {
            var v5 = _engine.V5Config;
            float span = v5.SpecMax - v5.SpecMin;
            var denorm = new float[mel.Length];
            for (int i = 0; i < denorm.Length; i++)
                denorm[i] = (mel[i] + 1f) * 0.5f * span + v5.SpecMin;

            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            var audio = _engine.RunV5Vocoder(denorm, _melCh, frames,
                                             _cursor == 0 ? _vocFixedFrames : _vocFixedFramesMax,
                                             cancellationToken, BatchPriority.High);
            _engine.Stats.VocoderCalls++;
            _engine.Stats.VocoderMs += System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            return audio;
        }
    }

    public partial class InferenceEngineV2
    {
        /// <summary>创建 V5 流式合成器（对应上游 stream_v5_windows）。</summary>
        public V5StreamingSynthesizer CreateV5Streaming(long[] targetPhones, V5StreamOptions? options = null, V5PromptState? promptState = null)
        {
            if (!_isV5)
                throw new InvalidOperationException("当前模型不是 v5，无法使用 V5 流式合成");
            if (_v5EncpBackend == null || _v5CfmStepBackend == null || _v5VocoderBackend == null || _cfmCondBackend == null)
                throw new InvalidOperationException("V5 子图未加载（需要 v5_encp / cfm_step / cfm_cond / vocoder safetensors）");

            var opts = options ?? new V5StreamOptions();
            var (steps, cfg) = ResolveV5SamplingOptions(
                opts.SampleSteps,
                opts.CfgRate,
                _config?.Inference?.SampleSteps,
                _config?.Inference?.CfgRate,
                _modelConfig?.ExportOptions?.SampleSteps,
                _modelConfig?.ExportOptions?.CfgRate);
            ValidateV5Sampling(steps, cfg);

            var (resolvedCore, resolvedMaxCore) = ResolveV5StreamWindowOptions(
                opts.CoreFrames,
                opts.MaxCoreFrames,
                _config?.Inference?.V5StreamCoreFrames,
                _config?.Inference?.V5StreamCoreFramesMax,
                HasActiveVulkanV5AcousticModules);

            var resolvedOpts = new V5StreamOptions
            {
                CoreFrames = resolvedCore,
                MaxCoreFrames = resolvedMaxCore,
                LookaheadFrames = opts.LookaheadFrames,
                OverlapFrames = opts.OverlapFrames,
                FirstWindowHoldbackFrames = opts.FirstWindowHoldbackFrames,
                HoldbackFrames = opts.HoldbackFrames,
                LeftContextFrames = opts.LeftContextFrames,
                SampleSteps = steps,
                CfgRate = cfg,
                Speed = opts.Speed
            };

            var prompt = promptState ?? _v5PromptState
                ?? throw new InvalidOperationException("V5 参考状态未设置，请先调用 SetV5Prompt 或传入 V5PromptState");
            return new V5StreamingSynthesizer(this, targetPhones, resolvedOpts, prompt);
        }
    }
}

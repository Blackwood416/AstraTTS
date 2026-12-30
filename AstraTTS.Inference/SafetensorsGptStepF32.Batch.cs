using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

public sealed partial class SafetensorsGptStepF32
{
    public const int DefaultMaxConsecutiveHighBatches = 4;

    private enum PendingState
    {
        Queued = 0,
        Running = 1,
        Completed = 2,
        Cancelled = 3,
    }

    private sealed class PendingStep
    {
        public PendingStep(GptStepInput input, BatchPriority priority)
        {
            Input = input;
            Priority = priority;
        }

        public GptStepInput Input { get; }
        public BatchPriority Priority { get; }
        public LinkedListNode<PendingStep>? Node;
        public PendingState State = PendingState.Queued;
        public GptStepOutput? Result;
        public Exception? Error;
    }

    private sealed class BatchWorkspace
    {
        public int Capacity;
        public float[] HiddenBuf = Array.Empty<float>();
        public float[] QkvBuf = Array.Empty<float>();
        public float[] AttnBuf = Array.Empty<float>();
        public float[] ProjBuf = Array.Empty<float>();
        public float[] InterBuf = Array.Empty<float>();
        public float[] FfBuf = Array.Empty<float>();
        public float[] LogitsBuf = Array.Empty<float>();
        public bool[] UsedBuf = Array.Empty<bool>();
        public float[][] KCaches = Array.Empty<float[]>();
        public float[][] VCaches = Array.Empty<float[]>();
        public float[][] KNews = Array.Empty<float[]>();
        public float[][] VNews = Array.Empty<float[]>();
        public float[][] LogitsDests = Array.Empty<float[]>();
        public int[] WritePositions = Array.Empty<int>();
        public int[] ValidLens = Array.Empty<int>();
        public int[] Positions = Array.Empty<int>();
        public float[] ScoresPerThread = Array.Empty<float>();
        public int ScoresThreads;

        public void Ensure(int batch, int threads = 1)
        {
            int cap = Math.Max(4, batch);
            if (Capacity < cap)
            {
                Capacity = cap;
                HiddenBuf = new float[cap * Hidden];
                QkvBuf = new float[cap * 3 * Hidden];
                AttnBuf = new float[cap * Hidden];
                ProjBuf = new float[cap * Hidden];
                InterBuf = new float[cap * Ffn];
                FfBuf = new float[cap * Hidden];
                LogitsBuf = new float[cap * PredictVocab];
                UsedBuf = new bool[cap * PredictVocab];
                KCaches = new float[cap][];
                VCaches = new float[cap][];
                KNews = new float[cap][];
                VNews = new float[cap][];
                LogitsDests = new float[cap][];
                WritePositions = new int[cap];
                ValidLens = new int[cap];
                Positions = new int[cap];
            }
            if (ScoresThreads < threads)
            {
                ScoresThreads = threads;
                ScoresPerThread = new float[threads * CacheSeq];
            }
        }
    }

    private readonly object _batchLock = new();
    private readonly LinkedList<PendingStep> _highQueue = new();
    private readonly LinkedList<PendingStep> _normalQueue = new();
    private int _maxBatchSize = 1;
    private int _maxConsecutiveHighBatches = DefaultMaxConsecutiveHighBatches;
    private int _consecutiveHighBatches;
    private bool _batchEnabled;
    private int _batchDisposed;
    private BatchWorkspace? _batchWorkspace;
    private int _activeStepCalls;
    private int _activeSessions;
    private int _leader;
    private double _batchWaitMs = 1.0;
    private bool _batchDebug;
    private long _cancelledBeforeRun;
    private int _lastLeaderTarget;
    private int _lastLeaderWaitCount;

    internal Action<IReadOnlyList<GptStepInput>>? OnBatchExecutingForTest { get; set; }

    public long CancelledBeforeRun => Interlocked.Read(ref _cancelledBeforeRun);

    internal double BatchWaitMs
    {
        get => _batchWaitMs;
        set => _batchWaitMs = Math.Clamp(value, 0.0, 5000.0);
    }

    internal int MaxConsecutiveHighBatches
    {
        get => _maxConsecutiveHighBatches;
        set => _maxConsecutiveHighBatches = Math.Max(1, value);
    }

    internal int ActiveSessions
    {
        get
        {
            lock (_batchLock) return _activeSessions;
        }
    }

    internal int QueuedCount
    {
        get
        {
            lock (_batchLock) return _highQueue.Count + _normalQueue.Count;
        }
    }

    internal int LastLeaderTarget => Volatile.Read(ref _lastLeaderTarget);
    internal int LastLeaderWaitCount => Volatile.Read(ref _lastLeaderWaitCount);
    internal long BatchWaitSpins => 0;

    public void BeginDecodeSession()
    {
        lock (_batchLock)
        {
            _activeSessions++;
        }
    }

    public void EndDecodeSession()
    {
        lock (_batchLock)
        {
            if (_activeSessions > 0) _activeSessions--;
            Monitor.PulseAll(_batchLock);
        }
    }

    public void PauseDecodeSession()
    {
        lock (_batchLock)
        {
            if (_activeSessions > 0) _activeSessions--;
            Monitor.PulseAll(_batchLock);
        }
    }

    public void ResumeDecodeSession()
    {
        lock (_batchLock)
        {
            _activeSessions++;
        }
    }

    public bool IsActive => Volatile.Read(ref _activeStepCalls) > 0 || _pool.IsActive;
    public int WorkerThreads => _pool.ThreadCount;

    private void InitBatch(int? batchSize)
    {
        int env = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_GPT_STEP_BATCH_SIZE"), out int eb) ? eb : 0;
        int requested = batchSize ?? (env > 0 ? env : 4);
        _maxBatchSize = Math.Clamp(requested, 1, 4);
        if (double.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_GPT_STEP_BATCH_WAIT_MS"),
                System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double waitMs))
            _batchWaitMs = Math.Clamp(waitMs, 0.0, 5.0);
        _batchEnabled = _maxBatchSize > 1;
        _batchDebug = Environment.GetEnvironmentVariable("ASTRATTS_GPT_STEP_BATCH_DEBUG") == "1";
    }

    private void DisposeBatch()
    {
        if (Interlocked.Exchange(ref _batchDisposed, 1) != 0) return;
        var disposedEx = new ObjectDisposedException(nameof(SafetensorsGptStepF32));
        lock (_batchLock)
        {
            FailQueueLocked(_highQueue, disposedEx);
            FailQueueLocked(_normalQueue, disposedEx);
            Monitor.PulseAll(_batchLock);
        }
    }

    private static void FailQueueLocked(LinkedList<PendingStep> queue, Exception ex)
    {
        while (queue.First != null)
        {
            var pending = queue.First.Value;
            queue.RemoveFirst();
            pending.Node = null;
            pending.Error = ex;
            pending.State = PendingState.Completed;
        }
    }

    private void CancelQueuedItemLocked(PendingStep pending)
    {
        if (pending.State == PendingState.Queued)
        {
            if (pending.Node != null)
            {
                var q = pending.Priority == BatchPriority.High ? _highQueue : _normalQueue;
                q.Remove(pending.Node);
                pending.Node = null;
            }
            pending.State = PendingState.Cancelled;
            Interlocked.Increment(ref _cancelledBeforeRun);
        }
    }

    /// <summary>
    /// Runs one decoding step. Concurrent callers on the shared v2ProPlus F32 backend are
    /// collected into a small batch (up to 4) so the 307 MB dense weights are streamed once
    /// across all active slots instead of once per slot. The first caller becomes the leader.
    /// </summary>
    public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx)
        => Step(token, kCache, vCache, xLen, yLen, idx, null, null, null, default, BatchPriority.Normal);

    public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        float[]? kNewDest, float[]? vNewDest)
        => Step(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest, null, default, BatchPriority.Normal);

    public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
        => Step(token, kCache, vCache, xLen, yLen, idx, null, null, null, cancellationToken, priority);

    public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        float[]? kNewDest, float[]? vNewDest,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
        => Step(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest, null, cancellationToken, priority);

    public GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        float[]? kNewDest, float[]? vNewDest, float[]? logitsDest,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal,
        bool computeTopK = true)
    {
        ValidateStepInput(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest, logitsDest, out _, out _, out _);
        cancellationToken.ThrowIfCancellationRequested();
        if (!_batchEnabled)
            return StepSingleCore(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest, logitsDest, computeTopK);

        if (Volatile.Read(ref _batchDisposed) != 0)
            throw new ObjectDisposedException(nameof(SafetensorsGptStepF32));

        var pending = new PendingStep(new GptStepInput(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest, logitsDest, computeTopK), priority);
        lock (_batchLock)
        {
            if (Volatile.Read(ref _batchDisposed) != 0)
                throw new ObjectDisposedException(nameof(SafetensorsGptStepF32));
            _activeStepCalls++;
            var queue = priority == BatchPriority.High ? _highQueue : _normalQueue;
            pending.Node = queue.AddLast(pending);
            Monitor.PulseAll(_batchLock);
        }

        CancellationTokenRegistration registration = default;
        if (cancellationToken.CanBeCanceled)
        {
            registration = cancellationToken.Register(() =>
            {
                lock (_batchLock)
                {
                    CancelQueuedItemLocked(pending);
                    Monitor.PulseAll(_batchLock);
                }
            });
        }

        try
        {
            while (true)
            {
                bool lead = false;
                lock (_batchLock)
                {
                    if (pending.State == PendingState.Completed) break;
                    if (pending.State == PendingState.Cancelled)
                        throw new OperationCanceledException(cancellationToken);

                    if (cancellationToken.IsCancellationRequested && pending.State == PendingState.Queued)
                    {
                        CancelQueuedItemLocked(pending);
                        Monitor.PulseAll(_batchLock);
                        cancellationToken.ThrowIfCancellationRequested();
                    }

                    if (Volatile.Read(ref _batchDisposed) != 0 && pending.State == PendingState.Queued)
                        throw new ObjectDisposedException(nameof(SafetensorsGptStepF32));

                    if (_leader == 0 && (_highQueue.Count > 0 || _normalQueue.Count > 0))
                    {
                        _leader = 1;
                        lead = true;
                    }
                    else
                    {
                        Monitor.Wait(_batchLock);
                        continue;
                    }
                }

                if (lead)
                {
                    try
                    {
                        ProcessAsLeader(pending, cancellationToken);
                    }
                    finally
                    {
                        lock (_batchLock)
                        {
                            _leader = 0;
                            Monitor.PulseAll(_batchLock);
                        }
                    }
                }
            }
        }
        finally
        {
            registration.Dispose();
            lock (_batchLock)
            {
                CancelQueuedItemLocked(pending);
                if (_activeStepCalls > 0) _activeStepCalls--;
                Monitor.PulseAll(_batchLock);
            }
        }

        if (pending.Error != null)
            ExceptionDispatchInfo.Capture(pending.Error).Throw();
        return pending.Result!;
    }

    private void ProcessAsLeader(PendingStep leaderPending, CancellationToken leaderCt)
    {
        List<PendingStep> batch;
        int activeSnapshot;
        int sessionsSnapshot;
        int target = 1;
        int waitCount = 0;
        double freq = Stopwatch.Frequency;

        lock (_batchLock)
        {
            if (_highQueue.Count == 0 && _normalQueue.Count == 0) return;

            long waitStart = Stopwatch.GetTimestamp();

            while ((_highQueue.Count > 0 || _normalQueue.Count > 0) && Volatile.Read(ref _batchDisposed) == 0)
            {
                if (leaderCt.IsCancellationRequested && leaderPending.State == PendingState.Queued)
                {
                    CancelQueuedItemLocked(leaderPending);
                    return;
                }

                int eligibleCount = Math.Min(_maxBatchSize, _highQueue.Count + _normalQueue.Count);
                int expectedCallers = Math.Max(_activeStepCalls, _activeSessions);
                target = Math.Min(_maxBatchSize, Math.Max(eligibleCount, expectedCallers));

                if (eligibleCount >= target || _batchWaitMs <= 0.0)
                    break;

                double elapsedMs = (Stopwatch.GetTimestamp() - waitStart) * 1000.0 / freq;
                double remainingMs = _batchWaitMs - elapsedMs;
                if (remainingMs <= 0.0) break;

                int sleepMs = Math.Max(1, (int)Math.Ceiling(remainingMs));
                waitCount++;
                Monitor.Wait(_batchLock, sleepMs);
            }

            if (leaderCt.IsCancellationRequested && leaderPending.State == PendingState.Queued)
            {
                CancelQueuedItemLocked(leaderPending);
                return;
            }

            if ((_highQueue.Count == 0 && _normalQueue.Count == 0) || Volatile.Read(ref _batchDisposed) != 0)
                return;

            activeSnapshot = _activeStepCalls;
            sessionsSnapshot = _activeSessions;
            Volatile.Write(ref _lastLeaderTarget, target);
            Volatile.Write(ref _lastLeaderWaitCount, waitCount);

            bool claimPreferNormal = _consecutiveHighBatches >= _maxConsecutiveHighBatches && _normalQueue.Count > 0;
            bool hadNormal = _normalQueue.Count > 0;
            var firstQ = claimPreferNormal ? _normalQueue : _highQueue;
            var secondQ = claimPreferNormal ? _highQueue : _normalQueue;

            batch = new List<PendingStep>(_maxBatchSize);
            bool tookHigh = false;
            bool tookNormal = false;

            DrainQueueIntoBatchLocked(firstQ, batch, ref tookHigh, ref tookNormal);
            if (batch.Count < _maxBatchSize)
                DrainQueueIntoBatchLocked(secondQ, batch, ref tookHigh, ref tookNormal);

            if (claimPreferNormal || tookNormal || !hadNormal)
                _consecutiveHighBatches = 0;
            else if (tookHigh)
                _consecutiveHighBatches++;
        }

        if (batch.Count == 0) return;

        bool dbg = _batchDebug;
        long execStart = dbg ? Stopwatch.GetTimestamp() : 0;
        try
        {
            if (OnBatchExecutingForTest != null)
            {
                var hookInputs = new GptStepInput[batch.Count];
                for (int i = 0; i < batch.Count; i++) hookInputs[i] = batch[i].Input;
                OnBatchExecutingForTest(hookInputs);
            }

            if (batch.Count == 1)
            {
                var p = batch[0];
                var input = p.Input;
                var output = StepSingleCore(input.Token, input.KCache, input.VCache, input.XLen, input.YLen, input.Idx,
                    input.KNewDest, input.VNewDest, input.LogitsDest, input.ComputeTopK);
                lock (_batchLock)
                {
                    p.Result = output;
                    p.State = PendingState.Completed;
                    Monitor.PulseAll(_batchLock);
                }
            }
            else
            {
                var inputs = new GptStepInput[batch.Count];
                for (int i = 0; i < batch.Count; i++) inputs[i] = batch[i].Input;
                var outputs = StepBatchCore(inputs);
                lock (_batchLock)
                {
                    for (int i = 0; i < batch.Count; i++)
                    {
                        batch[i].Result = outputs[i];
                        batch[i].State = PendingState.Completed;
                    }
                    Monitor.PulseAll(_batchLock);
                }
            }
            if (dbg)
            {
                double execMs = (Stopwatch.GetTimestamp() - execStart) * 1000.0 / freq;
                Console.WriteLine($"[gpt_batch_f32] count={batch.Count} active={activeSnapshot} sessions={sessionsSnapshot} target={target} execMs={execMs:F2}");
            }
        }
        catch (Exception ex)
        {
            lock (_batchLock)
            {
                foreach (var pending in batch)
                {
                    pending.Error = ex;
                    pending.State = PendingState.Completed;
                }
                Monitor.PulseAll(_batchLock);
            }
        }
    }

    private void DrainQueueIntoBatchLocked(
        LinkedList<PendingStep> queue,
        List<PendingStep> batch,
        ref bool tookHigh,
        ref bool tookNormal)
    {
        while (batch.Count < _maxBatchSize && queue.First != null)
        {
            var item = queue.First.Value;
            queue.RemoveFirst();
            item.Node = null;
            item.State = PendingState.Running;
            batch.Add(item);
            if (item.Priority == BatchPriority.High) tookHigh = true;
            else tookNormal = true;
        }
    }

    /// <summary>Explicit batch entry point (B=1..4); bit-exact with single Step per slot.</summary>
    public GptStepOutput[] StepBatch(IReadOnlyList<GptStepInput> inputs)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Count == 0) return Array.Empty<GptStepOutput>();
        foreach (var input in inputs)
        {
            if (input == null) throw new ArgumentNullException(nameof(inputs), "batch item is null");
            ValidateStepInput(input.Token, input.KCache, input.VCache, input.XLen, input.YLen, input.Idx,
                input.KNewDest, input.VNewDest, input.LogitsDest, out _, out _, out _);
        }
        if (inputs.Count == 1)
        {
            var x = inputs[0];
            return new[] { StepSingleCore(x.Token, x.KCache, x.VCache, x.XLen, x.YLen, x.Idx, x.KNewDest, x.VNewDest, x.LogitsDest, x.ComputeTopK) };
        }
        if (inputs.Count > _maxBatchSize || inputs.Count > 4)
            throw new ArgumentOutOfRangeException(nameof(inputs), $"batch size {inputs.Count} exceeds supported maximum ({Math.Min(_maxBatchSize, 4)})");
        return StepBatchCore(inputs);
    }

    private static void ValidateStepInput(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        float[]? kNewDest, float[]? vNewDest, float[]? logitsDest, out int writePos, out int validLen, out int pos)
    {
        if (kCache == null) throw new ArgumentNullException(nameof(kCache));
        if (vCache == null) throw new ArgumentNullException(nameof(vCache));
        long expectedCache = (long)Layers * CacheSeq * Hidden;
        if (kCache.LongLength != expectedCache || vCache.LongLength != expectedCache)
            throw new ArgumentException($"kCache/vCache must contain {expectedCache} floats each");
        int expectedNew = Layers * Hidden;
        if (kNewDest != null && kNewDest.Length != expectedNew)
            throw new ArgumentException($"kNewDest must contain {expectedNew} floats, got {kNewDest.Length}", nameof(kNewDest));
        if (vNewDest != null && vNewDest.Length != expectedNew)
            throw new ArgumentException($"vNewDest must contain {expectedNew} floats, got {vNewDest.Length}", nameof(vNewDest));
        if (logitsDest != null && logitsDest.Length != PredictVocab)
            throw new ArgumentException($"logitsDest must contain {PredictVocab} floats, got {logitsDest.Length}", nameof(logitsDest));
        if (token < 0 || token >= AudioVocab)
            throw new ArgumentOutOfRangeException(nameof(token), $"token {token} out of range [0, {AudioVocab})");
        if (xLen < 0 || yLen < 0 || idx < 0)
            throw new ArgumentOutOfRangeException(nameof(idx), "xLen, yLen and idx must be non-negative");
        long writePosL = xLen + yLen + idx;
        if (writePosL < 0 || writePosL >= CacheSeq)
            throw new ArgumentOutOfRangeException(nameof(idx), $"cache write position {writePosL} out of range [0, {CacheSeq})");
        writePos = (int)writePosL;
        validLen = writePos + 1;
        long posL = yLen + idx;
        if (posL < 0 || posL >= MaxPositions)
            throw new ArgumentOutOfRangeException(nameof(idx), $"position {posL} out of range [0, {MaxPositions})");
        pos = (int)posL;
    }

    private GptStepOutput[] StepBatchCore(IReadOnlyList<GptStepInput> inputs)
    {
        int B = inputs.Count;
        var results = new GptStepOutput[B];

        using var batchWeightScope = NativeBlas.BeginBatchWeightScope(B);
        lock (_stepLock)
        {
            var ws = _batchWorkspace ??= new BatchWorkspace();
            int threads = Math.Clamp(NativeBlas.Threads, 1, _pool.ThreadCount);
            ws.Ensure(B, threads);

            for (int b = 0; b < B; b++)
            {
                var input = inputs[b];
                ValidateStepInput(input.Token, input.KCache, input.VCache, input.XLen, input.YLen, input.Idx,
                    input.KNewDest, input.VNewDest, input.LogitsDest, out ws.WritePositions[b], out ws.ValidLens[b], out ws.Positions[b]);
                ws.KCaches[b] = input.KCache;
                ws.VCaches[b] = input.VCache;
                ws.KNews[b] = input.KNewDest ?? new float[Layers * Hidden];
                ws.VNews[b] = input.VNewDest ?? new float[Layers * Hidden];
                ws.LogitsDests[b] = input.LogitsDest ?? new float[PredictVocab];
            }

            _pool.BeginSession(threads);
            try
            {
                // Loop slots by stride: on low-core hosts _pool.ThreadCount can be smaller than B.
                _pool.Dispatch(tid =>
                {
                    for (int b = tid; b < B; b += threads)
                    {
                        int tokenBase = (int)inputs[b].Token * Hidden;
                        int posBase = ws.Positions[b] * Hidden;
                        int hBase = b * Hidden;
                        for (int c = 0; c < Hidden; c++)
                            ws.HiddenBuf[hBase + c] = _audioEmbedding[tokenBase + c] + _audioAlpha * _positionTable[posBase + c];
                    }
                });

                for (int n = 0; n < Layers; n++)
                {
                    var layer = _layers[n];
                    F32MatMulBatch(ws.HiddenBuf, 0, Hidden, B, layer.InProj, layer.InProjBias,
                        ws.QkvBuf, 0);

                    // Copy K/V new rows and run all B * Heads attention heads in ONE dispatch.
                    int newBase = n * Hidden;
                    for (int b = 0; b < B; b++)
                    {
                        int qkvBase = b * 3 * Hidden;
                        Array.Copy(ws.QkvBuf, qkvBase + Hidden, ws.KNews[b], newBase, Hidden);
                        Array.Copy(ws.QkvBuf, qkvBase + 2 * Hidden, ws.VNews[b], newBase, Hidden);
                    }
                    ForwardAttentionBatch(n, B, newBase, ws);

                    F32MatMulBatch(ws.AttnBuf, 0, Hidden, B, layer.OutProj, layer.OutProjBias,
                        ws.ProjBuf, 0);
                    _pool.Dispatch(tid =>
                    {
                        for (int b = tid; b < B; b += threads)
                        {
                            int hBase = b * Hidden;
                            AddInPlaceOffset(ws.HiddenBuf, hBase, ws.ProjBuf, hBase, Hidden);
                            LayerNormInPlace(ws.HiddenBuf, hBase, Hidden, layer.Norm1Weight, layer.Norm1Bias);
                        }
                    });

                    F32MatMulBatch(ws.HiddenBuf, 0, Hidden, B, layer.Linear1, layer.Linear1Bias,
                        ws.InterBuf, 0);
                    _pool.Dispatch(tid =>
                    {
                        for (int b = tid; b < B; b += threads)
                            ReluSlice(ws.InterBuf, b * Ffn, Ffn);
                    });

                    F32MatMulBatch(ws.InterBuf, 0, Ffn, B, layer.Linear2, layer.Linear2Bias,
                        ws.FfBuf, 0);
                    _pool.Dispatch(tid =>
                    {
                        for (int b = tid; b < B; b += threads)
                        {
                            int hBase = b * Hidden;
                            AddInPlaceOffset(ws.HiddenBuf, hBase, ws.FfBuf, hBase, Hidden);
                            LayerNormInPlace(ws.HiddenBuf, hBase, Hidden, layer.Norm2Weight, layer.Norm2Bias);
                        }
                    });
                }

                F32MatMulBatch(ws.HiddenBuf, 0, Hidden, B, _predict, null, ws.LogitsBuf, 0);

                // Parallel top-50 extraction across workers before ending the spin session.
                _pool.Dispatch(tid =>
                {
                    for (int b = tid; b < B; b += threads)
                    {
                        int logBase = b * PredictVocab;
                        var logitsOut = ws.LogitsDests[b];
                        Array.Copy(ws.LogitsBuf, logBase, logitsOut, 0, PredictVocab);
                        float[] topkValues;
                        long[] topkIndices;
                        if (inputs[b].ComputeTopK)
                        {
                            int usedBase = b * PredictVocab;
                            Array.Clear(ws.UsedBuf, usedBase, PredictVocab);
                            topkValues = new float[TopK];
                            topkIndices = new long[TopK];
                            for (int k = 0; k < TopK; k++)
                            {
                                float best = float.NegativeInfinity;
                                int bestIdx = 0;
                                for (int j = 0; j < PredictVocab; j++)
                                {
                                    if (ws.UsedBuf[usedBase + j]) continue;
                                    float v = ws.LogitsBuf[logBase + j];
                                    if (v > best)
                                    {
                                        best = v;
                                        bestIdx = j;
                                    }
                                }
                                ws.UsedBuf[usedBase + bestIdx] = true;
                                topkValues[k] = best;
                                topkIndices[k] = bestIdx;
                            }
                        }
                        else
                        {
                            topkValues = Array.Empty<float>();
                            topkIndices = Array.Empty<long>();
                        }
                        results[b] = new GptStepOutput
                        {
                            TopkValues = topkValues,
                            TopkIndices = topkIndices,
                            KNew = ws.KNews[b],
                            VNew = ws.VNews[b],
                            WriteIdx = ws.WritePositions[b],
                            Logits = logitsOut,
                        };
                    }
                });
            }
            finally
            {
                _pool.EndSession();
                Array.Clear(ws.KCaches, 0, B);
                Array.Clear(ws.VCaches, 0, B);
                Array.Clear(ws.KNews, 0, B);
                Array.Clear(ws.VNews, 0, B);
                Array.Clear(ws.LogitsDests, 0, B);
            }
        }

        return results;
    }

    /// <summary>
    /// Fused multi-slot multi-head attention across all B * Heads in a single spin-barrier dispatch.
    /// Eliminates per-slot dispatches, partialMax/partialCtx reductions, buffer copies, and serial softmax.
    /// Preserves bit-exact parity with single-request Step by reproducing the exact segment accumulation
    /// order for writePos &gt;= 64 while executing everything per-(b,h) in registers with L1-local scores.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void ForwardAttentionBatch(int layerIndex, int B, int newBase, BatchWorkspace ws)
    {
        long layerCacheBase = (long)layerIndex * CacheSeq * Hidden;
        int threads = _pool.ActiveThreadCount;
        int totalTasks = B * Heads;

        void HeadChunk(int tid)
        {
            float* segBuf = stackalloc float[HeadDim];
            fixed (float* qkvAll = ws.QkvBuf, attnAll = ws.AttnBuf, scoresAll = ws.ScoresPerThread)
            {
                float* row = scoresAll + tid * CacheSeq;
                // Interleave by head (h = task / B, b = task % B) so mixed validLens balance evenly.
                for (int task = tid; task < totalTasks; task += threads)
                {
                    int h = task / B;
                    int b = task - h * B;
                    int col = h * HeadDim;
                    int writePos = ws.WritePositions[b];
                    int validLen = ws.ValidLens[b];
                    float* qHead = qkvAll + b * (3 * Hidden) + col;
                    float* dst = attnAll + b * Hidden + col;

                    fixed (float* kp = ws.KCaches[b], vp = ws.VCaches[b], knp = ws.KNews[b], vnp = ws.VNews[b])
                    {
                        float* kLayer = kp + layerCacheBase + col;
                        float* vLayer = vp + layerCacheBase + col;
                        float* kNewHead = knp + newBase + col;
                        float* vNewHead = vnp + newBase + col;

                        // 1. QK dot products + max
                        float max = float.NegativeInfinity;
                        for (int j = 0; j < writePos; j++)
                        {
                            float s = Dot32Ptr(qHead, kLayer + (long)j * Hidden) * QkScale;
                            row[j] = s;
                            if (s > max) max = s;
                        }
                        {
                            float s = Dot32Ptr(qHead, kNewHead) * QkScale;
                            row[writePos] = s;
                            if (s > max) max = s;
                        }

                        // 2. Softmax (bit-exact MathF.Exp + double sum, parallel across all B * Heads)
                        double sum = 0.0;
                        for (int j = 0; j < validLen; j++)
                        {
                            float e = MathF.Exp(row[j] - max);
                            row[j] = e;
                            sum += e;
                        }
                        float inv = sum > 0.0 ? (float)(1.0 / sum) : 0f;
                        int jj = 0;
                        if (Avx.IsSupported)
                        {
                            var invV = Vector256.Create(inv);
                            for (; jj + 8 <= validLen; jj += 8)
                                Avx.Store(row + jj, Avx.Multiply(Avx.LoadVector256(row + jj), invV));
                        }
                        for (; jj < validLen; jj++) row[jj] *= inv;

                        // 3. PV in registers (reproduces exact segment reduction order when writePos >= 64).
                        if (Avx2.IsSupported && Fma.IsSupported)
                        {
                            if (writePos >= 64)
                            {
                                var tot0 = Vector256<float>.Zero;
                                var tot1 = Vector256<float>.Zero;
                                var tot2 = Vector256<float>.Zero;
                                var tot3 = Vector256<float>.Zero;
                                for (int seg = 0; seg < threads; seg++)
                                {
                                    int j0 = seg * writePos / threads;
                                    int j1 = (seg + 1) * writePos / threads;
                                    var c0 = Vector256<float>.Zero;
                                    var c1 = Vector256<float>.Zero;
                                    var c2 = Vector256<float>.Zero;
                                    var c3 = Vector256<float>.Zero;
                                    for (int j = j0; j < j1; j++)
                                    {
                                        var pv = Avx.BroadcastScalarToVector256(row + j);
                                        float* vr = vLayer + (long)j * Hidden;
                                        c0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), c0);
                                        c1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), c1);
                                        c2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), c2);
                                        c3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), c3);
                                    }
                                    if (seg == 0)
                                    {
                                        var pv = Avx.BroadcastScalarToVector256(row + writePos);
                                        c0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vNewHead + 0), c0);
                                        c1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vNewHead + 8), c1);
                                        c2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vNewHead + 16), c2);
                                        c3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vNewHead + 24), c3);
                                        tot0 = c0; tot1 = c1; tot2 = c2; tot3 = c3;
                                    }
                                    else
                                    {
                                        tot0 = Avx.Add(tot0, c0);
                                        tot1 = Avx.Add(tot1, c1);
                                        tot2 = Avx.Add(tot2, c2);
                                        tot3 = Avx.Add(tot3, c3);
                                    }
                                }
                                Avx.Store(dst + 0, tot0);
                                Avx.Store(dst + 8, tot1);
                                Avx.Store(dst + 16, tot2);
                                Avx.Store(dst + 24, tot3);
                            }
                            else
                            {
                                var c0 = Vector256<float>.Zero;
                                var c1 = Vector256<float>.Zero;
                                var c2 = Vector256<float>.Zero;
                                var c3 = Vector256<float>.Zero;
                                for (int j = 0; j < writePos; j++)
                                {
                                    var pv = Avx.BroadcastScalarToVector256(row + j);
                                    float* vr = vLayer + (long)j * Hidden;
                                    c0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), c0);
                                    c1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), c1);
                                    c2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), c2);
                                    c3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), c3);
                                }
                                var pvn = Avx.BroadcastScalarToVector256(row + writePos);
                                c0 = Fma.MultiplyAdd(pvn, Avx.LoadVector256(vNewHead + 0), c0);
                                c1 = Fma.MultiplyAdd(pvn, Avx.LoadVector256(vNewHead + 8), c1);
                                c2 = Fma.MultiplyAdd(pvn, Avx.LoadVector256(vNewHead + 16), c2);
                                c3 = Fma.MultiplyAdd(pvn, Avx.LoadVector256(vNewHead + 24), c3);
                                Avx.Store(dst + 0, c0);
                                Avx.Store(dst + 8, c1);
                                Avx.Store(dst + 16, c2);
                                Avx.Store(dst + 24, c3);
                            }
                        }
                        else
                        {
                            for (int d = 0; d < HeadDim; d++) dst[d] = 0f;
                            if (writePos >= 64)
                            {
                                for (int seg = 0; seg < threads; seg++)
                                {
                                    int j0 = seg * writePos / threads;
                                    int j1 = (seg + 1) * writePos / threads;
                                    for (int d = 0; d < HeadDim; d++) segBuf[d] = 0f;
                                    for (int j = j0; j < j1; j++)
                                    {
                                        float p = row[j];
                                        float* vr = vLayer + (long)j * Hidden;
                                        for (int d = 0; d < HeadDim; d++) segBuf[d] += p * vr[d];
                                    }
                                    if (seg == 0)
                                    {
                                        float p = row[writePos];
                                        for (int d = 0; d < HeadDim; d++) dst[d] = segBuf[d] + p * vNewHead[d];
                                    }
                                    else
                                    {
                                        for (int d = 0; d < HeadDim; d++) dst[d] += segBuf[d];
                                    }
                                }
                            }
                            else
                            {
                                for (int j = 0; j < writePos; j++)
                                {
                                    float p = row[j];
                                    float* vr = vLayer + (long)j * Hidden;
                                    for (int d = 0; d < HeadDim; d++) dst[d] += p * vr[d];
                                }
                                float pn = row[writePos];
                                for (int d = 0; d < HeadDim; d++) dst[d] += pn * vNewHead[d];
                            }
                        }
                    }
                }
            }
        }

        _pool.Dispatch(HeadChunk);
    }

    /// <summary>
    /// Dense F32 GEMV for B slots. Keeps the output-row loop outermost so each 2 KB or 8 KB
    /// weight row stays in L1 cache across all active slots (streaming the 307 MB weights once
    /// per step for B=1..4) while preserving the exact 4-accumulator FMA order and tail/bias
    /// arithmetic of <see cref="F32MatMul"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void F32MatMulBatch(float[] inputs, int inputOffset, int inDim, int batch,
        F32Weight w, float[]? bias, float[] outputs, int outputOffset)
    {
        int outDim = w.OutDim;
        int threads = _pool.ActiveThreadCount;
        _pool.Dispatch(tid =>
        {
            int o0 = tid * outDim / threads;
            int o1 = (tid + 1) * outDim / threads;
            if (o0 >= o1) return;
            float[] weights = w.Weight;
            fixed (float* wp = weights, ip = inputs, op = outputs, bp = bias)
            {
                float* inBase = ip + inputOffset;
                float* outBase = op + outputOffset;
                if (Avx2.IsSupported && Fma.IsSupported && inDim >= 32)
                {
                    int kFull = inDim & ~31;
                    for (int o = o0; o < o1; o++)
                    {
                        float* row = wp + (long)o * inDim;
                        for (int b0 = 0; b0 < batch; b0 += 2)
                        {
                            int b1 = b0 + 1;
                            if (b1 < batch)
                            {
                                float* x0 = inBase + b0 * inDim;
                                float* x1 = inBase + b1 * inDim;
                                var a00 = Vector256<float>.Zero;
                                var a01 = Vector256<float>.Zero;
                                var a02 = Vector256<float>.Zero;
                                var a03 = Vector256<float>.Zero;
                                var a10 = Vector256<float>.Zero;
                                var a11 = Vector256<float>.Zero;
                                var a12 = Vector256<float>.Zero;
                                var a13 = Vector256<float>.Zero;
                                int k = 0;
                                for (; k < kFull; k += 32)
                                {
                                    var w0 = Avx.LoadVector256(row + k);
                                    a00 = Fma.MultiplyAdd(Avx.LoadVector256(x0 + k), w0, a00);
                                    a10 = Fma.MultiplyAdd(Avx.LoadVector256(x1 + k), w0, a10);
                                    var w1 = Avx.LoadVector256(row + k + 8);
                                    a01 = Fma.MultiplyAdd(Avx.LoadVector256(x0 + k + 8), w1, a01);
                                    a11 = Fma.MultiplyAdd(Avx.LoadVector256(x1 + k + 8), w1, a11);
                                    var w2 = Avx.LoadVector256(row + k + 16);
                                    a02 = Fma.MultiplyAdd(Avx.LoadVector256(x0 + k + 16), w2, a02);
                                    a12 = Fma.MultiplyAdd(Avx.LoadVector256(x1 + k + 16), w2, a12);
                                    var w3 = Avx.LoadVector256(row + k + 24);
                                    a03 = Fma.MultiplyAdd(Avx.LoadVector256(x0 + k + 24), w3, a03);
                                    a13 = Fma.MultiplyAdd(Avx.LoadVector256(x1 + k + 24), w3, a13);
                                }
                                float s0 = Vector256.Sum((a00 + a01) + (a02 + a03));
                                float s1 = Vector256.Sum((a10 + a11) + (a12 + a13));
                                for (; k < inDim; k++)
                                {
                                    float wv = row[k];
                                    s0 += x0[k] * wv;
                                    s1 += x1[k] * wv;
                                }
                                outBase[b0 * outDim + o] = bias != null ? s0 + bp[o] : s0;
                                outBase[b1 * outDim + o] = bias != null ? s1 + bp[o] : s1;
                            }
                            else
                            {
                                float* x0 = inBase + b0 * inDim;
                                var a0 = Vector256<float>.Zero;
                                var a1 = Vector256<float>.Zero;
                                var a2 = Vector256<float>.Zero;
                                var a3 = Vector256<float>.Zero;
                                int k = 0;
                                for (; k < kFull; k += 32)
                                {
                                    a0 = Fma.MultiplyAdd(Avx.LoadVector256(x0 + k), Avx.LoadVector256(row + k), a0);
                                    a1 = Fma.MultiplyAdd(Avx.LoadVector256(x0 + k + 8), Avx.LoadVector256(row + k + 8), a1);
                                    a2 = Fma.MultiplyAdd(Avx.LoadVector256(x0 + k + 16), Avx.LoadVector256(row + k + 16), a2);
                                    a3 = Fma.MultiplyAdd(Avx.LoadVector256(x0 + k + 24), Avx.LoadVector256(row + k + 24), a3);
                                }
                                float sum = Vector256.Sum((a0 + a1) + (a2 + a3));
                                for (; k < inDim; k++) sum += x0[k] * row[k];
                                outBase[b0 * outDim + o] = bias != null ? sum + bp[o] : sum;
                            }
                        }
                    }
                }
                else if (batch == 4)
                {
                    float* x0 = inBase;
                    float* x1 = inBase + inDim;
                    float* x2 = inBase + 2 * inDim;
                    float* x3 = inBase + 3 * inDim;
                    float* y0 = outBase;
                    float* y1 = outBase + outDim;
                    float* y2 = outBase + 2 * outDim;
                    float* y3 = outBase + 3 * outDim;
                    for (int o = o0; o < o1; o++)
                    {
                        float* row = wp + (long)o * inDim;
                        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
                        for (int k = 0; k < inDim; k++)
                        {
                            float wv = row[k];
                            s0 += x0[k] * wv;
                            s1 += x1[k] * wv;
                            s2 += x2[k] * wv;
                            s3 += x3[k] * wv;
                        }
                        if (bias != null)
                        {
                            float bv = bp[o];
                            y0[o] = s0 + bv;
                            y1[o] = s1 + bv;
                            y2[o] = s2 + bv;
                            y3[o] = s3 + bv;
                        }
                        else
                        {
                            y0[o] = s0;
                            y1[o] = s1;
                            y2[o] = s2;
                            y3[o] = s3;
                        }
                    }
                }
                else if (batch == 3)
                {
                    float* x0 = inBase;
                    float* x1 = inBase + inDim;
                    float* x2 = inBase + 2 * inDim;
                    float* y0 = outBase;
                    float* y1 = outBase + outDim;
                    float* y2 = outBase + 2 * outDim;
                    for (int o = o0; o < o1; o++)
                    {
                        float* row = wp + (long)o * inDim;
                        float s0 = 0f, s1 = 0f, s2 = 0f;
                        for (int k = 0; k < inDim; k++)
                        {
                            float wv = row[k];
                            s0 += x0[k] * wv;
                            s1 += x1[k] * wv;
                            s2 += x2[k] * wv;
                        }
                        if (bias != null)
                        {
                            float bv = bp[o];
                            y0[o] = s0 + bv;
                            y1[o] = s1 + bv;
                            y2[o] = s2 + bv;
                        }
                        else
                        {
                            y0[o] = s0;
                            y1[o] = s1;
                            y2[o] = s2;
                        }
                    }
                }
                else if (batch == 2)
                {
                    float* x0 = inBase;
                    float* x1 = inBase + inDim;
                    float* y0 = outBase;
                    float* y1 = outBase + outDim;
                    for (int o = o0; o < o1; o++)
                    {
                        float* row = wp + (long)o * inDim;
                        float s0 = 0f, s1 = 0f;
                        for (int k = 0; k < inDim; k++)
                        {
                            float wv = row[k];
                            s0 += x0[k] * wv;
                            s1 += x1[k] * wv;
                        }
                        if (bias != null)
                        {
                            float bv = bp[o];
                            y0[o] = s0 + bv;
                            y1[o] = s1 + bv;
                        }
                        else
                        {
                            y0[o] = s0;
                            y1[o] = s1;
                        }
                    }
                }
                else
                {
                    float* sums = stackalloc float[batch];
                    for (int o = o0; o < o1; o++)
                    {
                        float* row = wp + (long)o * inDim;
                        for (int b = 0; b < batch; b++) sums[b] = 0f;
                        for (int k = 0; k < inDim; k++)
                        {
                            float wv = row[k];
                            for (int b = 0; b < batch; b++)
                                sums[b] += inBase[b * inDim + k] * wv;
                        }
                        for (int b = 0; b < batch; b++)
                            outBase[b * outDim + o] = bias != null ? sums[b] + bp[o] : sums[b];
                    }
                }
            }
        });
    }

    private static unsafe void AddInPlaceOffset(float[] dst, int dstOffset, float[] src, int srcOffset, int len)
    {
        fixed (float* dp = dst, sp = src)
        {
            float* d = dp + dstOffset;
            float* s = sp + srcOffset;
            int i = 0;
            if (Avx.IsSupported)
            {
                for (; i + 8 <= len; i += 8)
                    Avx.Store(d + i, Avx.Add(Avx.LoadVector256(d + i), Avx.LoadVector256(s + i)));
            }
            for (; i < len; i++) d[i] += s[i];
        }
    }

    private static unsafe void ReluSlice(float[] data, int offset, int len)
    {
        fixed (float* dp0 = data)
        {
            float* dp = dp0 + offset;
            int i = 0;
            if (Avx.IsSupported)
            {
                var zero = Vector256<float>.Zero;
                for (; i + 8 <= len; i += 8)
                    Avx.Store(dp + i, Avx.Max(Avx.LoadVector256(dp + i), zero));
            }
            for (; i < len; i++) if (dp[i] < 0f) dp[i] = 0f;
        }
    }
}

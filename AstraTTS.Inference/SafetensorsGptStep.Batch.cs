using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>One request slot for a batched gpt_step call.</summary>
public sealed record GptStepInput(
    long Token,
    float[] KCache,
    float[] VCache,
    long XLen,
    long YLen,
    int Idx,
    float[]? KNewDest = null,
    float[]? VNewDest = null,
    float[]? LogitsDest = null,
    bool ComputeTopK = true);

public sealed partial class SafetensorsGptStep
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
        public byte[] QBuf = Array.Empty<byte>();
        public float[] QScale = Array.Empty<float>();
        public int[] QZp = Array.Empty<int>();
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
                QBuf = new byte[cap * Ffn];
                QScale = new float[cap];
                QZp = new int[cap];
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
        var disposedEx = new ObjectDisposedException(nameof(SafetensorsGptStep));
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
    /// Runs one decoding step. When multiple callers invoke this concurrently on the same
    /// shared backend they are automatically collected into a small batch (up to 4) and
    /// executed together, sharing the 72.5 MB INT8 packed weights. The first caller becomes
    /// the leader and executes the batch directly (no dedicated coordinator thread).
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
            throw new ObjectDisposedException(nameof(SafetensorsGptStep));

        var pending = new PendingStep(new GptStepInput(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest, logitsDest, computeTopK), priority);
        lock (_batchLock)
        {
            if (Volatile.Read(ref _batchDisposed) != 0)
                throw new ObjectDisposedException(nameof(SafetensorsGptStep));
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
                        throw new ObjectDisposedException(nameof(SafetensorsGptStep));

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
                Console.WriteLine($"[gpt_batch] count={batch.Count} active={activeSnapshot} sessions={sessionsSnapshot} target={target} execMs={execMs:F2}");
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

    /// <summary>Explicit batch entry point (B=1..4); preserves per-slot KV cache and top-50 outputs.</summary>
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
                // Fuse embedding + initial quantization for layer 0 InProj across workers.
                // Loop slots by stride: on low-core hosts (e.g. 3-core macOS ARM64 runners)
                // _pool.ThreadCount can be smaller than B, so one worker may handle several slots.
                _pool.Dispatch(tid =>
                {
                    for (int b = tid; b < B; b += threads)
                    {
                        int tokenBase = (int)inputs[b].Token * Hidden;
                        int posBase = ws.Positions[b] * Hidden;
                        int hBase = b * Hidden;
                        for (int c = 0; c < Hidden; c++)
                            ws.HiddenBuf[hBase + c] = _audioEmbedding[tokenBase + c] + _audioAlpha * _positionTable[posBase + c];
                        QuantizeTo(ws.HiddenBuf, hBase, Hidden, ws.QBuf, b * Ffn, out ws.QScale[b], out ws.QZp[b]);
                    }
                });

                for (int n = 0; n < Layers; n++)
                {
                    var layer = _layers[n];
                    QuantizedMatMulBatch(ws.HiddenBuf, Hidden, B, Hidden, layer.InProj, layer.InProjBias,
                        ws.QkvBuf, 3 * Hidden, ws, preQuantized: true);

                    // Copy K/V new rows and run all B * Heads attention heads in ONE dispatch (zero partialCtx/reduction barriers).
                    int newBase = n * Hidden;
                    for (int b = 0; b < B; b++)
                    {
                        int qkvBase = b * 3 * Hidden;
                        Array.Copy(ws.QkvBuf, qkvBase + Hidden, ws.KNews[b], newBase, Hidden);
                        Array.Copy(ws.QkvBuf, qkvBase + 2 * Hidden, ws.VNews[b], newBase, Hidden);
                    }
                    ForwardAttentionBatch(n, B, newBase, ws);

                    QuantizedMatMulBatch(ws.AttnBuf, Hidden, B, Hidden, layer.OutProj, layer.OutProjBias,
                        ws.ProjBuf, Hidden, ws);
                    _pool.Dispatch(tid =>
                    {
                        for (int b = tid; b < B; b += threads)
                        {
                            int hBase = b * Hidden;
                            AddInPlaceOffset(ws.HiddenBuf, hBase, ws.ProjBuf, hBase, Hidden);
                            LayerNormInPlaceOffset(ws.HiddenBuf, hBase, Hidden, layer.Norm1Weight, layer.Norm1Bias);
                            QuantizeTo(ws.HiddenBuf, hBase, Hidden, ws.QBuf, b * Ffn, out ws.QScale[b], out ws.QZp[b]);
                        }
                    });

                    QuantizedMatMulBatch(ws.HiddenBuf, Hidden, B, Hidden, layer.Linear1, layer.Linear1Bias,
                        ws.InterBuf, Ffn, ws, preQuantized: true);
                    _pool.Dispatch(tid =>
                    {
                        for (int b = tid; b < B; b += threads)
                        {
                            int fBase = b * Ffn;
                            ReluInPlaceOffset(ws.InterBuf, fBase, Ffn);
                            QuantizeTo(ws.InterBuf, fBase, Ffn, ws.QBuf, fBase, out ws.QScale[b], out ws.QZp[b]);
                        }
                    });

                    QuantizedMatMulBatch(ws.InterBuf, Ffn, B, Ffn, layer.Linear2, layer.Linear2Bias,
                        ws.FfBuf, Hidden, ws, preQuantized: true);
                    _pool.Dispatch(tid =>
                    {
                        for (int b = tid; b < B; b += threads)
                        {
                            int hBase = b * Hidden;
                            AddInPlaceOffset(ws.HiddenBuf, hBase, ws.FfBuf, hBase, Hidden);
                            LayerNormInPlaceOffset(ws.HiddenBuf, hBase, Hidden, layer.Norm2Weight, layer.Norm2Bias);
                            QuantizeTo(ws.HiddenBuf, hBase, Hidden, ws.QBuf, b * Ffn, out ws.QScale[b], out ws.QZp[b]);
                        }
                    });
                }

                QuantizedMatMulBatch(ws.HiddenBuf, Hidden, B, Hidden, _predict, null, ws.LogitsBuf, PredictVocab, ws, preQuantized: true);

                // Parallel top-50 extraction across workers before ending the spin session.
                _pool.Dispatch(tid =>
                {
                    for (int b = tid; b < B; b += threads)
                    {
                        int logitBase = b * PredictVocab;
                        var logitsOut = ws.LogitsDests[b];
                        Array.Copy(ws.LogitsBuf, logitBase, logitsOut, 0, PredictVocab);
                        float[] topkValues;
                        long[] topkIndices;
                        if (inputs[b].ComputeTopK)
                        {
                            topkValues = new float[TopK];
                            topkIndices = new long[TopK];
                            int usedBase = b * PredictVocab;
                            Array.Clear(ws.UsedBuf, usedBase, PredictVocab);
                            for (int k = 0; k < TopK; k++)
                            {
                                float best = float.NegativeInfinity;
                                int bestIdx = 0;
                                for (int j = 0; j < PredictVocab; j++)
                                {
                                    if (ws.UsedBuf[usedBase + j]) continue;
                                    float v = ws.LogitsBuf[logitBase + j];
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

    private unsafe void QuantizedMatMulBatch(float[] input, int inputStride, int B, int inDim,
        QuantWeight w, float[]? bias, float[] output, int outputStride, BatchWorkspace ws, bool preQuantized = false)
    {
        if (!preQuantized)
        {
            for (int b = 0; b < B; b++)
                QuantizeTo(input, b * inputStride, inDim, ws.QBuf, b * Ffn, out ws.QScale[b], out ws.QZp[b]);
        }

        int outDim = w.OutDim;
        int blocks = outDim / 4;

        if (w.Packed4 != null)
        {
            int threads = _pool.ActiveThreadCount;
            void Chunk(int tid)
            {
                int b0 = tid * blocks / threads;
                int b1 = (tid + 1) * blocks / threads;
                if (b0 < b1)
                {
                    fixed (byte* qp = ws.QBuf)
                    fixed (sbyte* wp = w.Packed4)
                    fixed (int* rsp = w.RowSum)
                    fixed (float* wsp = w.Scale, op = output)
                    fixed (float* qsp = ws.QScale)
                    fixed (int* zpp = ws.QZp)
                    {
                        if (bias != null)
                        {
                            fixed (float* bp = bias)
                                GemmPacked4BatchRange(qp, Ffn, qsp, zpp, B, wp, b0, b1, inDim, rsp, wsp, bp, op, outputStride);
                        }
                        else
                        {
                            GemmPacked4BatchRange(qp, Ffn, qsp, zpp, B, wp, b0, b1, inDim, rsp, wsp, null, op, outputStride);
                        }
                    }
                }

                if (tid == 0 && w.TailWeight != null)
                {
                    int tailStart = blocks * 4;
                    int tailCount = outDim - tailStart;
                    fixed (byte* qp = ws.QBuf)
                    fixed (sbyte* tw = w.TailWeight)
                    fixed (int* rsp = w.RowSum)
                    fixed (float* wsp = w.Scale, op = output)
                    fixed (float* qsp = ws.QScale)
                    fixed (int* zpp = ws.QZp)
                    {
                        for (int b = 0; b < B; b++)
                        {
                            byte* qb = qp + b * Ffn;
                            float aScale = qsp[b];
                            int zp = zpp[b];
                            for (int t = 0; t < tailCount; t++)
                            {
                                int o = tailStart + t;
                                int sum = DotU8S8SatPtr(qb, tw + t * inDim, inDim) - zp * rsp[o];
                                float v = (float)sum * (aScale * wsp[o]);
                                if (bias != null) v += bias[o];
                                op[b * outputStride + o] = v;
                            }
                        }
                    }
                }
            }

            _pool.Dispatch(Chunk);
            return;
        }

        // Non-AVX2 fallback path.
        var raw = w.Weight!;
        fixed (byte* qp = ws.QBuf)
        fixed (sbyte* rp = raw)
        fixed (int* rsp = w.RowSum)
        fixed (float* wsp = w.Scale, op = output)
        fixed (float* qsp = ws.QScale)
        fixed (int* zpp = ws.QZp)
        {
            for (int b = 0; b < B; b++)
            {
                byte* qb = qp + b * Ffn;
                float aScale = qsp[b];
                int zp = zpp[b];
                for (int o = 0; o < outDim; o++)
                {
                    int sum = DotU8S8SatPtr(qb, rp + (long)o * inDim, inDim) - zp * rsp[o];
                    float v = (float)sum * (aScale * wsp[o]);
                    if (bias != null) v += bias[o];
                    op[b * outputStride + o] = v;
                }
            }
        }
    }

    private static unsafe void QuantizeTo(float[] input, int inputOffset, int inDim,
        byte[] qbuf, int qbufOffset, out float scale, out int zp)
    {
        float min = 0f, max = 0f;
        int k = 0;
        if (Avx.IsSupported && inDim >= 8)
        {
            var vmin = Vector256<float>.Zero;
            var vmax = Vector256<float>.Zero;
            fixed (float* ip = input)
            {
                float* p = ip + inputOffset;
                for (; k + 8 <= inDim; k += 8)
                {
                    var v = Avx.LoadVector256(p + k);
                    vmin = Avx.Min(vmin, v);
                    vmax = Avx.Max(vmax, v);
                }
            }
            for (int i = 0; i < 8; i++)
            {
                if (vmin.GetElement(i) < min) min = vmin.GetElement(i);
                if (vmax.GetElement(i) > max) max = vmax.GetElement(i);
            }
        }
        for (; k < inDim; k++)
        {
            float v = input[inputOffset + k];
            if (v < min) min = v;
            if (v > max) max = v;
        }

        float range = max - min;
        if (range <= 0f)
        {
            scale = 0f;
            zp = 0;
            Array.Clear(qbuf, qbufOffset, inDim);
            return;
        }

        scale = range / 255f;
        zp = (int)MathF.Round(-min / scale);
        if (zp < 0) zp = 0; else if (zp > 255) zp = 255;
        float invScale = 1f / scale;
        int idx = 0;
        if (Avx2.IsSupported && Sse41.IsSupported && inDim >= 8)
        {
            fixed (float* ip = input)
            fixed (byte* qp = qbuf)
            {
                float* p = ip + inputOffset;
                byte* q = qp + qbufOffset;
                var invV = Vector256.Create(invScale);
                var zpV = Vector256.Create(zp);
                for (; idx + 8 <= inDim; idx += 8)
                {
                    var qf = Avx.RoundToNearestInteger(Avx.Multiply(Avx.LoadVector256(p + idx), invV));
                    var qi = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(qf), zpV);
                    var p16 = Sse2.PackSignedSaturate(qi.GetLower(), qi.GetUpper());
                    var p8 = Sse2.PackUnsignedSaturate(p16, p16);
                    *(ulong*)(q + idx) = p8.AsUInt64().ToScalar();
                }
            }
        }
        for (; idx < inDim; idx++)
        {
            int qv = (int)MathF.Round(input[inputOffset + idx] * invScale) + zp;
            if (qv < 0) qv = 0; else if (qv > 255) qv = 255;
            qbuf[qbufOffset + idx] = (byte)qv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void WriteBatchRow(int batch, int row, Vector256<int> acc,
        int* qZp, float* qScale, int* rowSum, float* wScale, float* bias, float* output, int outStride)
    {
        float v = (float)(Vector256.Sum(acc) - qZp[batch] * rowSum[row]) * (qScale[batch] * wScale[row]);
        if (bias != null) v += bias[row];
        output[batch * outStride + row] = v;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void GemmPacked4BatchRange(
        byte* qbuf, int qStride, float* qScale, int* qZp, int B,
        sbyte* packed, int bStart, int bEnd, int inDim,
        int* rowSum, float* wScale, float* bias, float* output, int outStride)
    {
        if (bStart >= bEnd) return;
        var ones = Vector256.Create((short)1);
        int kb = inDim >> 5;

        for (int blk = bStart; blk < bEnd; blk++)
        {
            sbyte* wBase = packed + (long)blk * inDim * 4;
            int r0 = blk * 4;

            if (B == 1)
            {
                var a0 = Vector256<int>.Zero;
                var a1 = Vector256<int>.Zero;
                var a2 = Vector256<int>.Zero;
                var a3 = Vector256<int>.Zero;
                sbyte* w = wBase;
                for (int k = 0; k < kb; k++)
                {
                    var av = Avx.LoadVector256(qbuf + (k << 5));
                    a0 = Avx2.Add(a0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, Avx.LoadVector256(w)), ones));
                    a1 = Avx2.Add(a1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, Avx.LoadVector256(w + 32)), ones));
                    a2 = Avx2.Add(a2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, Avx.LoadVector256(w + 64)), ones));
                    a3 = Avx2.Add(a3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, Avx.LoadVector256(w + 96)), ones));
                    w += 128;
                }
                WriteBatchRow(0, r0 + 0, a0, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(0, r0 + 1, a1, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(0, r0 + 2, a2, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(0, r0 + 3, a3, qZp, qScale, rowSum, wScale, bias, output, outStride);
            }
            else if (B == 2)
            {
                var a00 = Vector256<int>.Zero; var a01 = Vector256<int>.Zero;
                var a10 = Vector256<int>.Zero; var a11 = Vector256<int>.Zero;
                var a20 = Vector256<int>.Zero; var a21 = Vector256<int>.Zero;
                var a30 = Vector256<int>.Zero; var a31 = Vector256<int>.Zero;
                sbyte* w = wBase;
                byte* q0 = qbuf;
                byte* q1 = qbuf + qStride;
                for (int k = 0; k < kb; k++)
                {
                    var w0 = Avx.LoadVector256(w);
                    var w1 = Avx.LoadVector256(w + 32);
                    var w2 = Avx.LoadVector256(w + 64);
                    var w3 = Avx.LoadVector256(w + 96);
                    var x0 = Avx.LoadVector256(q0 + (k << 5));
                    var x1 = Avx.LoadVector256(q1 + (k << 5));
                    a00 = Avx2.Add(a00, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x0, w0), ones));
                    a01 = Avx2.Add(a01, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x1, w0), ones));
                    a10 = Avx2.Add(a10, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x0, w1), ones));
                    a11 = Avx2.Add(a11, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x1, w1), ones));
                    a20 = Avx2.Add(a20, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x0, w2), ones));
                    a21 = Avx2.Add(a21, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x1, w2), ones));
                    a30 = Avx2.Add(a30, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x0, w3), ones));
                    a31 = Avx2.Add(a31, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x1, w3), ones));
                    w += 128;
                }
                WriteBatchRow(0, r0 + 0, a00, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(1, r0 + 0, a01, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(0, r0 + 1, a10, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(1, r0 + 1, a11, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(0, r0 + 2, a20, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(1, r0 + 2, a21, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(0, r0 + 3, a30, qZp, qScale, rowSum, wScale, bias, output, outStride);
                WriteBatchRow(1, r0 + 3, a31, qZp, qScale, rowSum, wScale, bias, output, outStride);
            }
            else if (B == 3)
            {
                for (int half = 0; half < 2; half++)
                {
                    var a00 = Vector256<int>.Zero; var a01 = Vector256<int>.Zero; var a02 = Vector256<int>.Zero;
                    var a10 = Vector256<int>.Zero; var a11 = Vector256<int>.Zero; var a12 = Vector256<int>.Zero;
                    sbyte* w = wBase + half * 64;
                    byte* q0 = qbuf;
                    byte* q1 = qbuf + qStride;
                    byte* q2 = qbuf + 2 * qStride;
                    for (int k = 0; k < kb; k++)
                    {
                        var w0 = Avx.LoadVector256(w);
                        var w1 = Avx.LoadVector256(w + 32);
                        var x0 = Avx.LoadVector256(q0 + (k << 5));
                        var x1 = Avx.LoadVector256(q1 + (k << 5));
                        var x2 = Avx.LoadVector256(q2 + (k << 5));
                        a00 = Avx2.Add(a00, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x0, w0), ones));
                        a01 = Avx2.Add(a01, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x1, w0), ones));
                        a02 = Avx2.Add(a02, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x2, w0), ones));
                        a10 = Avx2.Add(a10, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x0, w1), ones));
                        a11 = Avx2.Add(a11, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x1, w1), ones));
                        a12 = Avx2.Add(a12, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x2, w1), ones));
                        w += 128;
                    }
                    int r = r0 + half * 2;
                    WriteBatchRow(0, r + 0, a00, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(1, r + 0, a01, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(2, r + 0, a02, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(0, r + 1, a10, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(1, r + 1, a11, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(2, r + 1, a12, qZp, qScale, rowSum, wScale, bias, output, outStride);
                }
            }
            else // B == 4
            {
                for (int half = 0; half < 2; half++)
                {
                    var a00 = Vector256<int>.Zero; var a01 = Vector256<int>.Zero; var a02 = Vector256<int>.Zero; var a03 = Vector256<int>.Zero;
                    var a10 = Vector256<int>.Zero; var a11 = Vector256<int>.Zero; var a12 = Vector256<int>.Zero; var a13 = Vector256<int>.Zero;
                    sbyte* w = wBase + half * 64;
                    byte* q0 = qbuf;
                    byte* q1 = qbuf + qStride;
                    byte* q2 = qbuf + 2 * qStride;
                    byte* q3 = qbuf + 3 * qStride;
                    for (int k = 0; k < kb; k++)
                    {
                        var w0 = Avx.LoadVector256(w);
                        var w1 = Avx.LoadVector256(w + 32);
                        var x0 = Avx.LoadVector256(q0 + (k << 5));
                        var x1 = Avx.LoadVector256(q1 + (k << 5));
                        var x2 = Avx.LoadVector256(q2 + (k << 5));
                        var x3 = Avx.LoadVector256(q3 + (k << 5));
                        a00 = Avx2.Add(a00, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x0, w0), ones));
                        a01 = Avx2.Add(a01, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x1, w0), ones));
                        a02 = Avx2.Add(a02, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x2, w0), ones));
                        a03 = Avx2.Add(a03, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x3, w0), ones));
                        a10 = Avx2.Add(a10, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x0, w1), ones));
                        a11 = Avx2.Add(a11, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x1, w1), ones));
                        a12 = Avx2.Add(a12, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x2, w1), ones));
                        a13 = Avx2.Add(a13, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x3, w1), ones));
                        w += 128;
                    }
                    int r = r0 + half * 2;
                    WriteBatchRow(0, r + 0, a00, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(1, r + 0, a01, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(2, r + 0, a02, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(3, r + 0, a03, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(0, r + 1, a10, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(1, r + 1, a11, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(2, r + 1, a12, qZp, qScale, rowSum, wScale, bias, output, outStride);
                    WriteBatchRow(3, r + 1, a13, qZp, qScale, rowSum, wScale, bias, output, outStride);
                }
            }
        }
    }

    private static unsafe int DotU8S8SatPtr(byte* ap, sbyte* wp, int len)
    {
        int sum = 0;
        int k = 0;
        if (Avx2.IsSupported)
        {
            var ones = Vector256.Create((short)1);
            var acc = Vector256<int>.Zero;
            for (; k + 32 <= len; k += 32)
            {
                var pairs = Avx2.MultiplyAddAdjacent(Avx.LoadVector256(ap + k), Avx.LoadVector256(wp + k));
                acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(pairs, ones));
            }
            sum = Vector256.Sum(acc);
        }
        for (; k + 1 < len; k += 2)
        {
            int pair = ap[k] * wp[k] + ap[k + 1] * wp[k + 1];
            if (pair > short.MaxValue) pair = short.MaxValue;
            else if (pair < short.MinValue) pair = short.MinValue;
            sum += pair;
        }
        if (k < len) sum += ap[k] * wp[k];
        return sum;
    }

    /// <summary>
    /// Fused multi-slot multi-head attention across all B * Heads in a single spin-barrier dispatch.
    /// Shares SoftmaxInPlace and AccumulatePvHead with single-request ForwardAttention so B=1 and
    /// StepBatch stay bit-exact while executing per-(b,h) in registers with L1-local scores.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void ForwardAttentionBatch(int layerIndex, int B, int newBase, BatchWorkspace ws)
    {
        long layerCacheBase = (long)layerIndex * CacheSeq * Hidden;
        int threads = _pool.ActiveThreadCount;
        int totalTasks = B * Heads;

        void HeadChunk(int tid)
        {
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

                        // 2. Vectorized softmax (matches B=1 ForwardAttention bit-for-bit)
                        SoftmaxInPlace(row, validLen, max);

                        // 3. PV accumulation in registers (matches B=1 ForwardAttention bit-for-bit)
                        AccumulatePvHead(row, vLayer, vNewHead, writePos, dst);
                    }
                }
            }
        }

        _pool.Dispatch(HeadChunk);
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

    private static unsafe void ReluInPlaceOffset(float[] data, int offset, int len)
    {
        fixed (float* dp = data)
        {
            float* d = dp + offset;
            int i = 0;
            if (Avx.IsSupported)
            {
                var zero = Vector256<float>.Zero;
                for (; i + 8 <= len; i += 8)
                    Avx.Store(d + i, Avx.Max(Avx.LoadVector256(d + i), zero));
            }
            for (; i < len; i++) if (d[i] < 0f) d[i] = 0f;
        }
    }

    private static unsafe void LayerNormInPlaceOffset(float[] data, int offset, int len, float[] weight, float[] bias)
    {
        fixed (float* dp = data, wp = weight, bp = bias)
        {
            float* d = dp + offset;
            if (Avx.IsSupported && len >= 8)
            {
                var sum0 = Vector256<double>.Zero;
                var sum1 = Vector256<double>.Zero;
                int i = 0;
                for (; i + 8 <= len; i += 8)
                {
                    var v = Avx.LoadVector256(d + i);
                    sum0 = Avx.Add(sum0, Avx.ConvertToVector256Double(v.GetLower()));
                    sum1 = Avx.Add(sum1, Avx.ConvertToVector256Double(v.GetUpper()));
                }
                double s = 0;
                for (int j = 0; j < 4; j++) s += sum0.GetElement(j) + sum1.GetElement(j);
                for (; i < len; i++) s += d[i];
                double mean = s / len;

                var var0 = Vector256<double>.Zero;
                var var1 = Vector256<double>.Zero;
                i = 0;
                var meanV = Vector256.Create(mean);
                for (; i + 8 <= len; i += 8)
                {
                    var v = Avx.LoadVector256(d + i);
                    var lo = Avx.Subtract(Avx.ConvertToVector256Double(v.GetLower()), meanV);
                    var hi = Avx.Subtract(Avx.ConvertToVector256Double(v.GetUpper()), meanV);
                    var0 = Avx.Add(var0, Avx.Multiply(lo, lo));
                    var1 = Avx.Add(var1, Avx.Multiply(hi, hi));
                }
                double vr = 0;
                for (int j = 0; j < 4; j++) vr += var0.GetElement(j) + var1.GetElement(j);
                for (; i < len; i++)
                {
                    double v = d[i] - mean;
                    vr += v * v;
                }
                float istd = 1f / MathF.Sqrt((float)(vr / len) + LayerNormEps);
                i = 0;
                var meanF = Vector256.Create((float)mean);
                var istdV = Vector256.Create(istd);
                for (; i + 8 <= len; i += 8)
                {
                    var v = Avx.LoadVector256(d + i);
                    var norm = Avx.Multiply(Avx.Subtract(v, meanF), istdV);
                    var outv = Avx.Add(Avx.Multiply(norm, Avx.LoadVector256(wp + i)), Avx.LoadVector256(bp + i));
                    Avx.Store(d + i, outv);
                }
                for (; i < len; i++)
                    d[i] = (d[i] - (float)mean) * istd * wp[i] + bp[i];
                return;
            }

            double sum = 0;
            for (int i = 0; i < len; i++) sum += d[i];
            double m = sum / len;
            double var = 0;
            for (int i = 0; i < len; i++)
            {
                double v = d[i] - m;
                var += v * v;
            }
            float inv = 1f / MathF.Sqrt((float)(var / len) + LayerNormEps);
            float mf = (float)m;
            for (int i = 0; i < len; i++)
                d[i] = (d[i] - mf) * inv * wp[i] + bp[i];
        }
    }
}

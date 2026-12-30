using System.Diagnostics;
using System.Globalization;
using System.Runtime.ExceptionServices;

namespace AstraTTS.Inference;

/// <summary>
/// Leader-follower coalescing batcher for <see cref="IBertEncoder"/> (modeled on
/// <see cref="SafetensorsGptStep"/>). Concurrent callers coalesce into one ragged
/// [sumT, 1024] pass bounded by <see cref="MaxBatchSize"/> and <see cref="MaxBatchTokens"/>,
/// with zero coalescing wait when idle, prompt <see cref="CancellationToken"/> removal before
/// execution starts, and per-item validation error isolation.
/// </summary>
public sealed class BertBatcher : IDisposable
{
    public const int DefaultMaxBatchSize = 4;
    public const double DefaultBatchWaitMs = 2.0;
    public const int DefaultMaxBatchTokens = 256;

    private enum PendingState
    {
        Queued = 0,
        Running = 1,
        Completed = 2,
        Cancelled = 3,
    }

    private sealed class PendingItem
    {
        public PendingItem(
            long[] inputIds,
            long[] attentionMask,
            long[]? tokenTypeIds,
            long[]? repeats,
            long repeatTotal,
            bool isPhoneFeatures,
            int requestedMaxThreads)
        {
            InputIds = inputIds;
            AttentionMask = attentionMask;
            TokenTypeIds = tokenTypeIds;
            Repeats = repeats;
            RepeatTotal = repeatTotal;
            IsPhoneFeatures = isPhoneFeatures;
            RequestedMaxThreads = requestedMaxThreads;
        }

        public long[] InputIds { get; }
        public long[] AttentionMask { get; }
        public long[]? TokenTypeIds { get; }
        public long[]? Repeats { get; }
        public long RepeatTotal { get; }
        public bool IsPhoneFeatures { get; }
        public int RequestedMaxThreads { get; }
        public int TokenCount => InputIds.Length;

        public LinkedListNode<PendingItem>? Node;
        public PendingState State = PendingState.Queued;
        public float[]? Result;
        public Exception? Error;
    }

    private readonly IBertEncoder _encoder;
    private readonly Func<int>? _maxThreadsProvider;
    private readonly object _batchLock = new();
    private readonly LinkedList<PendingItem> _queue = new();

    private readonly int _maxBatchSize;
    private readonly double _batchWaitMs;
    private readonly int _maxBatchTokens;
    private readonly bool _batchDebug;

    private int _activeCalls;
    private int _activeFrontendCalls;
    private readonly AsyncLocal<int> _frontendScopeDepth = new();
    private int _leader;
    private int _disposed;

    private long _totalBatches;
    private long _totalItems;
    private long _coalescedBatches;
    private long _cancelledBeforeRun;

    public BertBatcher(
        IBertEncoder encoder,
        int? maxBatchSize = null,
        double? batchWaitMs = null,
        int? maxBatchTokens = null,
        Func<int>? maxThreadsProvider = null)
    {
        _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
        _maxThreadsProvider = maxThreadsProvider;

        int envBatch = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_BERT_BATCH_SIZE"), out int eb) && eb > 0 ? eb : 0;
        int requestedBatch = maxBatchSize ?? (envBatch > 0 ? envBatch : DefaultMaxBatchSize);
        _maxBatchSize = Math.Clamp(requestedBatch, 1, 16);

        double requestedWait = DefaultBatchWaitMs;
        if (batchWaitMs.HasValue)
        {
            requestedWait = batchWaitMs.Value;
        }
        else if (double.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_BERT_BATCH_WAIT_MS"),
                     NumberStyles.Float, CultureInfo.InvariantCulture, out double ew))
        {
            requestedWait = ew;
        }
        _batchWaitMs = Math.Clamp(requestedWait, 0.0, 20.0);

        int envTokens = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_BERT_MAX_BATCH_TOKENS"), out int et) && et > 0 ? et : 0;
        int requestedTokens = maxBatchTokens ?? (envTokens > 0 ? envTokens : DefaultMaxBatchTokens);
        _maxBatchTokens = Math.Clamp(requestedTokens, 16, 4096);

        _batchDebug = Environment.GetEnvironmentVariable("ASTRATTS_BERT_BATCH_DEBUG") == "1";
    }

    public int MaxBatchSize => _maxBatchSize;
    public double BatchWaitMs => _batchWaitMs;
    public int MaxBatchTokens => _maxBatchTokens;
    public bool BatchingEnabled => _maxBatchSize > 1;

    public long TotalBatches => Interlocked.Read(ref _totalBatches);
    public long TotalItems => Interlocked.Read(ref _totalItems);
    public long CoalescedBatches => Interlocked.Read(ref _coalescedBatches);
    public long CancelledBeforeRun => Interlocked.Read(ref _cancelledBeforeRun);
    internal int QueuedCount { get { lock (_batchLock) return _queue.Count; } }
    internal int ActiveFrontendCalls { get { lock (_batchLock) return _activeFrontendCalls; } }

    /// <summary>
    /// Signals that a frontend request has entered tokenization/G2P ahead of BERT submission.
    /// Allows the leader to wait briefly for peers currently serialized behind the frontend lock,
    /// while keeping idle single-request latency at 0 ms wait. Re-entrant calls on the same async
    /// execution flow are tracked via <see cref="_frontendScopeDepth"/> so only the outermost
    /// entry increments <see cref="_activeFrontendCalls"/>.
    /// </summary>
    public void EnterFrontendScope()
    {
        int prevDepth = _frontendScopeDepth.Value;
        _frontendScopeDepth.Value = prevDepth + 1;
        if (prevDepth == 0)
        {
            lock (_batchLock)
            {
                _activeFrontendCalls++;
            }
        }
    }

    public void ExitFrontendScope()
    {
        int depth = _frontendScopeDepth.Value;
        if (depth <= 0) return;

        int newDepth = depth - 1;
        _frontendScopeDepth.Value = newDepth;
        if (newDepth == 0)
        {
            lock (_batchLock)
            {
                if (_activeFrontendCalls > 0) _activeFrontendCalls--;
                Monitor.PulseAll(_batchLock);
            }
        }
    }

    public float[] Encode(
        long[] inputIds,
        long[] attentionMask,
        long[] tokenTypeIds,
        int maxThreads = 0,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        SafetensorsBertEncoder.ValidateEncodeInput(inputIds, attentionMask, tokenTypeIds);
        if (inputIds.Length == 0) return Array.Empty<float>();

        if (!BatchingEnabled)
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            int effThreads = ResolveEffectiveThreads(maxThreads);
            Interlocked.Increment(ref _totalBatches);
            Interlocked.Increment(ref _totalItems);
            return ExecuteSingleEncode(inputIds, attentionMask, tokenTypeIds, effThreads);
        }

        var item = new PendingItem(inputIds, attentionMask, tokenTypeIds, null, 0, isPhoneFeatures: false, maxThreads);
        SubmitItems(new[] { item }, cancellationToken);
        if (item.Error != null) ExceptionDispatchInfo.Capture(item.Error).Throw();
        return item.Result!;
    }

    public float[] EncodePhoneFeatures(
        long[] inputIds,
        long[] attentionMask,
        long[] repeats,
        int maxThreads = 0,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        long total = SafetensorsBertEncoder.ValidatePhoneFeaturesInput(inputIds, attentionMask, repeats);
        if (repeats.Length == 0) return Array.Empty<float>();

        if (!BatchingEnabled)
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            int effThreads = ResolveEffectiveThreads(maxThreads);
            Interlocked.Increment(ref _totalBatches);
            Interlocked.Increment(ref _totalItems);
            return ExecuteSinglePhoneFeatures(inputIds, attentionMask, repeats, effThreads);
        }

        var item = new PendingItem(inputIds, attentionMask, null, repeats, total, isPhoneFeatures: true, maxThreads);
        SubmitItems(new[] { item }, cancellationToken);
        if (item.Error != null) ExceptionDispatchInfo.Capture(item.Error).Throw();
        return item.Result!;
    }

    public float[][] EncodePhoneFeaturesBatch(
        IReadOnlyList<BertPhoneFeaturesInput> inputs,
        int maxThreads = 0,
        CancellationToken cancellationToken = default)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));
        cancellationToken.ThrowIfCancellationRequested();
        int count = inputs.Count;
        if (count == 0) return Array.Empty<float[]>();

        // Validate every input eagerly on the caller thread before enqueuing.
        var totals = new long[count];
        for (int i = 0; i < count; i++)
        {
            var input = inputs[i] ?? throw new ArgumentNullException(nameof(inputs), "batch item is null");
            totals[i] = SafetensorsBertEncoder.ValidatePhoneFeaturesInput(input.InputIds, input.AttentionMask, input.Repeats);
        }

        if (!BatchingEnabled)
        {
            ThrowIfDisposed();
            var direct = new float[count][];
            for (int i = 0; i < count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var inp = inputs[i];
                if (inp.Repeats.Length == 0)
                {
                    direct[i] = Array.Empty<float>();
                    continue;
                }
                int effThreads = ResolveEffectiveThreads(maxThreads);
                Interlocked.Increment(ref _totalBatches);
                Interlocked.Increment(ref _totalItems);
                direct[i] = ExecuteSinglePhoneFeatures(inp.InputIds, inp.AttentionMask, inp.Repeats, effThreads);
            }
            return direct;
        }

        var results = new float[count][];
        var pending = new List<PendingItem>(count);
        var pendingMap = new List<int>(count);
        for (int i = 0; i < count; i++)
        {
            var inp = inputs[i];
            if (inp.Repeats.Length == 0)
            {
                results[i] = Array.Empty<float>();
                continue;
            }
            pending.Add(new PendingItem(inp.InputIds, inp.AttentionMask, null, inp.Repeats, totals[i], isPhoneFeatures: true, maxThreads));
            pendingMap.Add(i);
        }

        if (pending.Count == 0) return results;

        var itemsArray = pending.ToArray();
        SubmitItems(itemsArray, cancellationToken);

        for (int i = 0; i < itemsArray.Length; i++)
        {
            if (itemsArray[i].Error != null)
                ExceptionDispatchInfo.Capture(itemsArray[i].Error!).Throw();
            results[pendingMap[i]] = itemsArray[i].Result!;
        }
        return results;
    }

    private void SubmitItems(PendingItem[] items, CancellationToken cancellationToken)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();

        lock (_batchLock)
        {
            if (Volatile.Read(ref _disposed) != 0)
                throw new ObjectDisposedException(nameof(BertBatcher));
            _activeCalls++;
            foreach (var item in items)
                item.Node = _queue.AddLast(item);
            Monitor.PulseAll(_batchLock);
        }

        CancellationTokenRegistration registration = default;
        if (cancellationToken.CanBeCanceled)
        {
            registration = cancellationToken.Register(() =>
            {
                lock (_batchLock)
                {
                    CancelQueuedItemsLocked(items);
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
                    if (AllCompleted(items)) break;

                    if (cancellationToken.IsCancellationRequested)
                    {
                        CancelQueuedItemsLocked(items);
                        Monitor.PulseAll(_batchLock);
                        cancellationToken.ThrowIfCancellationRequested();
                    }

                    if (Volatile.Read(ref _disposed) != 0)
                        throw new ObjectDisposedException(nameof(BertBatcher));

                    if (_leader == 0 && _queue.Count > 0)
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
                        ProcessAsLeader(items, cancellationToken);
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
                CancelQueuedItemsLocked(items);
                if (_activeCalls > 0) _activeCalls--;
                Monitor.PulseAll(_batchLock);
            }
        }
    }

    private void CancelQueuedItemsLocked(PendingItem[] items)
    {
        for (int i = 0; i < items.Length; i++)
        {
            var item = items[i];
            if (item.State == PendingState.Queued)
            {
                if (item.Node != null)
                {
                    _queue.Remove(item.Node);
                    item.Node = null;
                }
                item.State = PendingState.Cancelled;
                Interlocked.Increment(ref _cancelledBeforeRun);
            }
        }
    }

    private static bool AllCompleted(PendingItem[] items)
    {
        for (int i = 0; i < items.Length; i++)
        {
            if (items[i].State != PendingState.Completed) return false;
        }
        return true;
    }

    private void ProcessAsLeader(PendingItem[] leaderItems, CancellationToken leaderCt)
    {
        List<PendingItem> batch;
        double waitedMs = 0.0;
        int activeSnapshot;

        lock (_batchLock)
        {
            if (_queue.Count == 0) return;

            long waitStart = Stopwatch.GetTimestamp();
            double freq = Stopwatch.Frequency;

            // Coalesce while keeping items in _queue so any cancelled caller (including the leader)
            // can remove its own queued items cleanly before execution begins.
            while (_queue.Count > 0 && Volatile.Read(ref _disposed) == 0)
            {
                if (leaderCt.IsCancellationRequested)
                {
                    CancelQueuedItemsLocked(leaderItems);
                    return;
                }

                ComputeEligibleLocked(out int eligibleCount, out int eligibleTokens, out bool budgetBlocked);
                int expectedCallers = Math.Max(_activeCalls, _activeFrontendCalls);
                int target = Math.Min(_maxBatchSize, Math.Max(eligibleCount, expectedCallers));

                // Zero idle-latency overhead: when no other caller is active (expectedCallers <= eligibleCount),
                // or batch size / token budget is already full, dispatch immediately with 0 ms wait.
                if (eligibleCount >= target || budgetBlocked || eligibleTokens >= _maxBatchTokens || _batchWaitMs <= 0.0)
                    break;

                double elapsedMs = (Stopwatch.GetTimestamp() - waitStart) * 1000.0 / freq;
                double remainingMs = _batchWaitMs - elapsedMs;
                if (remainingMs <= 0.0) break;

                int sleepMs = Math.Max(1, (int)Math.Ceiling(remainingMs));
                Monitor.Wait(_batchLock, sleepMs);
            }

            if (leaderCt.IsCancellationRequested)
            {
                CancelQueuedItemsLocked(leaderItems);
                return;
            }

            if (_queue.Count == 0 || Volatile.Read(ref _disposed) != 0)
                return;

            waitedMs = (Stopwatch.GetTimestamp() - waitStart) * 1000.0 / Stopwatch.Frequency;
            activeSnapshot = Math.Max(_activeCalls, _activeFrontendCalls);

            // Atomically claim the batch from _queue and transition items to Running.
            batch = new List<PendingItem>(_maxBatchSize);
            int batchTokens = 0;
            while (batch.Count < _maxBatchSize && _queue.First != null)
            {
                var node = _queue.First;
                var item = node.Value;
                if (batch.Count > 0 && batchTokens + item.TokenCount > _maxBatchTokens)
                    break;
                _queue.RemoveFirst();
                item.Node = null;
                item.State = PendingState.Running;
                batch.Add(item);
                batchTokens += item.TokenCount;
            }
        }

        if (batch.Count == 0) return;

        int effThreads = ResolveBatchEffectiveThreads(batch);
        long execStart = _batchDebug ? Stopwatch.GetTimestamp() : 0;

        Interlocked.Increment(ref _totalBatches);
        Interlocked.Add(ref _totalItems, batch.Count);
        if (batch.Count > 1)
            Interlocked.Increment(ref _coalescedBatches);

        ExecuteBatchAndComplete(batch, effThreads);

        if (_batchDebug)
        {
            int sumTokens = 0;
            foreach (var it in batch) sumTokens += it.TokenCount;
            double execMs = (Stopwatch.GetTimestamp() - execStart) * 1000.0 / Stopwatch.Frequency;
            Console.WriteLine($"[bert_batch] count={batch.Count} tokens={sumTokens} active={activeSnapshot} waitMs={waitedMs:F2} execMs={execMs:F2} maxThreads={effThreads}");
        }
    }

    private void ComputeEligibleLocked(out int count, out int tokens, out bool budgetBlocked)
    {
        count = 0;
        tokens = 0;
        budgetBlocked = false;
        for (var node = _queue.First; node != null && count < _maxBatchSize; node = node.Next)
        {
            int t = node.Value.TokenCount;
            if (count > 0 && tokens + t > _maxBatchTokens)
            {
                budgetBlocked = true;
                break;
            }
            count++;
            tokens += t;
        }
    }

    private void ExecuteBatchAndComplete(List<PendingItem> batch, int effThreads)
    {
        try
        {
            if (batch.Count == 1)
            {
                var p = batch[0];
                float[] output = p.IsPhoneFeatures
                    ? ExecuteSinglePhoneFeatures(p.InputIds, p.AttentionMask, p.Repeats!, effThreads)
                    : ExecuteSingleEncode(p.InputIds, p.AttentionMask, p.TokenTypeIds!, effThreads);
                CompleteItems(batch, new[] { output });
                return;
            }

            bool allPhoneFeatures = true;
            bool allRawEncode = true;
            for (int i = 0; i < batch.Count; i++)
            {
                if (batch[i].IsPhoneFeatures) allRawEncode = false;
                else allPhoneFeatures = false;
            }

            float[][] outputs;
            using (NativeBlas.BeginBatchWeightScope(batch.Count))
            {
                if (allPhoneFeatures)
                {
                    var inputs = new BertPhoneFeaturesInput[batch.Count];
                    for (int i = 0; i < batch.Count; i++)
                        inputs[i] = new BertPhoneFeaturesInput(batch[i].InputIds, batch[i].AttentionMask, batch[i].Repeats!);
                    outputs = _encoder is SafetensorsBertEncoder native
                        ? native.EncodePhoneFeaturesBatch(inputs, effThreads)
                        : _encoder.EncodePhoneFeaturesBatch(inputs);
                }
                else if (allRawEncode)
                {
                    var inputs = new BertEncodeInput[batch.Count];
                    for (int i = 0; i < batch.Count; i++)
                        inputs[i] = new BertEncodeInput(batch[i].InputIds, batch[i].AttentionMask, batch[i].TokenTypeIds!);
                    outputs = _encoder is SafetensorsBertEncoder native
                        ? native.EncodeBatch(inputs, effThreads)
                        : _encoder.EncodeBatch(inputs);
                }
                else
                {
                    var inputs = new BertEncodeInput[batch.Count];
                    for (int i = 0; i < batch.Count; i++)
                    {
                        var p = batch[i];
                        var types = p.TokenTypeIds ?? new long[p.InputIds.Length];
                        inputs[i] = new BertEncodeInput(p.InputIds, p.AttentionMask, types);
                    }
                    var hiddenBatch = _encoder is SafetensorsBertEncoder native
                        ? native.EncodeBatch(inputs, effThreads)
                        : _encoder.EncodeBatch(inputs);
                    outputs = new float[batch.Count][];
                    for (int i = 0; i < batch.Count; i++)
                    {
                        var p = batch[i];
                        outputs[i] = p.IsPhoneFeatures
                            ? SafetensorsBertEncoder.GatherPhoneFeatures(hiddenBatch[i], 0, p.Repeats!, p.RepeatTotal)
                            : hiddenBatch[i];
                    }
                }
            }

            CompleteItems(batch, outputs);
        }
        catch (ArgumentException) when (batch.Count > 1)
        {
            // Isolate per-item validation errors from custom IBertEncoder implementations so valid
            // requests in the same batch still succeed.
            for (int i = 0; i < batch.Count; i++)
            {
                var p = batch[i];
                try
                {
                    float[] output = p.IsPhoneFeatures
                        ? ExecuteSinglePhoneFeatures(p.InputIds, p.AttentionMask, p.Repeats!, effThreads)
                        : ExecuteSingleEncode(p.InputIds, p.AttentionMask, p.TokenTypeIds!, effThreads);
                    CompleteItem(p, output, null);
                }
                catch (Exception itemEx)
                {
                    CompleteItem(p, null, itemEx);
                }
            }
        }
        catch (Exception ex)
        {
            FailItems(batch, ex);
        }
    }

    private void CompleteItems(List<PendingItem> batch, float[][] outputs)
    {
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

    private void CompleteItem(PendingItem item, float[]? output, Exception? error)
    {
        lock (_batchLock)
        {
            item.Result = output;
            item.Error = error;
            item.State = PendingState.Completed;
            Monitor.PulseAll(_batchLock);
        }
    }

    private void FailItems(List<PendingItem> batch, Exception ex)
    {
        lock (_batchLock)
        {
            for (int i = 0; i < batch.Count; i++)
            {
                batch[i].Error = ex;
                batch[i].State = PendingState.Completed;
            }
            Monitor.PulseAll(_batchLock);
        }
    }

    private float[] ExecuteSingleEncode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds, int maxThreads)
        => _encoder is SafetensorsBertEncoder native
            ? native.Encode(inputIds, attentionMask, tokenTypeIds, maxThreads)
            : _encoder.Encode(inputIds, attentionMask, tokenTypeIds);

    private float[] ExecuteSinglePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats, int maxThreads)
        => _encoder is SafetensorsBertEncoder native
            ? native.EncodePhoneFeatures(inputIds, attentionMask, repeats, maxThreads)
            : _encoder.EncodePhoneFeatures(inputIds, attentionMask, repeats);

    private int ResolveEffectiveThreads(int requestedMaxThreads)
    {
        int providerCap = _maxThreadsProvider?.Invoke() ?? 0;
        if (requestedMaxThreads > 0 && providerCap > 0) return Math.Min(requestedMaxThreads, providerCap);
        return requestedMaxThreads > 0 ? requestedMaxThreads : providerCap;
    }

    private int ResolveBatchEffectiveThreads(List<PendingItem> batch)
    {
        int minRequested = 0;
        for (int i = 0; i < batch.Count; i++)
        {
            int r = batch[i].RequestedMaxThreads;
            if (r > 0 && (minRequested == 0 || r < minRequested))
                minRequested = r;
        }
        return ResolveEffectiveThreads(minRequested);
    }

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(BertBatcher));
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        lock (_batchLock)
        {
            var ex = new ObjectDisposedException(nameof(BertBatcher));
            while (_queue.First != null)
            {
                var item = _queue.First.Value;
                _queue.RemoveFirst();
                item.Node = null;
                item.Error = ex;
                item.State = PendingState.Completed;
            }
            Monitor.PulseAll(_batchLock);
        }
    }
}

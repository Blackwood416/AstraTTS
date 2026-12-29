using System.Diagnostics;
using AstraTTS.Inference;

namespace AstraTTS.Vulkan;

/// <summary>
/// Point-in-time telemetry snapshot for <see cref="VulkanExecutionScheduler"/>.
/// </summary>
public readonly record struct VulkanSchedulerTelemetry(
    bool IsBusy,
    int HighQueueDepth,
    int NormalQueueDepth,
    long TotalHighAcquisitions,
    long TotalNormalAcquisitions,
    long TotalCancelledWaiters,
    double TotalQueueWaitMs,
    double HighQueueWaitMs,
    double NormalQueueWaitMs,
    double MaxQueueWaitMs,
    int MaxConsecutiveHigh)
{
    public int QueuedWaiters => HighQueueDepth + NormalQueueDepth;
}

/// <summary>
/// Priority-aware FIFO execution scheduler owned by a shared <see cref="VulkanRuntime"/>.
/// Serializes access to the single Vulkan command buffer/fence across all model pools sharing
/// the device, prioritizing <see cref="BatchPriority.High"/> streaming work ahead of queued
/// <see cref="BatchPriority.Normal"/> work with bounded consecutive-high fairness and
/// cooperative <see cref="CancellationToken"/> removal before GPU execution.
/// </summary>
public sealed class VulkanExecutionScheduler : IDisposable
{
    public const int DefaultMaxConsecutiveHigh = 4;

    private enum WaiterState
    {
        Waiting = 0,
        Granted = 1,
        Cancelled = 2,
        Disposed = 3,
    }

    private sealed class Waiter
    {
        public Waiter(BatchPriority priority, long enqueuedTimestamp, bool isAsync)
        {
            Priority = priority;
            EnqueuedTimestamp = enqueuedTimestamp;
            if (isAsync)
                AsyncTcs = new TaskCompletionSource<Lease>(TaskCreationOptions.RunContinuationsAsynchronously);
            else
                SyncEvent = new ManualResetEventSlim(false);
        }

        public BatchPriority Priority { get; }
        public long EnqueuedTimestamp { get; }
        public LinkedListNode<Waiter>? Node { get; set; }
        public WaiterState State { get; set; }
        public ManualResetEventSlim? SyncEvent { get; }
        public TaskCompletionSource<Lease>? AsyncTcs { get; }
    }

    /// <summary>
    /// Exclusive execution lease for the shared Vulkan device. Disposing the lease
    /// hands ownership to the next eligible waiter or marks the device idle.
    /// </summary>
    public sealed class Lease : IDisposable
    {
        private VulkanExecutionScheduler? _scheduler;

        internal Lease(VulkanExecutionScheduler scheduler)
        {
            _scheduler = scheduler;
        }

        public void Dispose()
        {
            var scheduler = Interlocked.Exchange(ref _scheduler, null);
            scheduler?.Release();
        }
    }

    private readonly object _gate = new();
    private readonly LinkedList<Waiter> _highQueue = new();
    private readonly LinkedList<Waiter> _normalQueue = new();
    private readonly int _maxConsecutiveHigh;

    private bool _busy;
    private bool _disposed;
    private int _consecutiveHighGrants;

    private long _totalHighAcquisitions;
    private long _totalNormalAcquisitions;
    private long _totalCancelledWaiters;
    private long _totalQueueWaitTicks;
    private long _highQueueWaitTicks;
    private long _normalQueueWaitTicks;
    private long _maxQueueWaitTicks;

    public VulkanExecutionScheduler(int maxConsecutiveHigh = DefaultMaxConsecutiveHigh)
    {
        _maxConsecutiveHigh = Math.Max(1, maxConsecutiveHigh);
    }

    public int MaxConsecutiveHigh => _maxConsecutiveHigh;

    public bool IsBusy
    {
        get { lock (_gate) return _busy; }
    }

    public int HighQueueDepth
    {
        get { lock (_gate) return _highQueue.Count; }
    }

    public int NormalQueueDepth
    {
        get { lock (_gate) return _normalQueue.Count; }
    }

    public int QueuedWaiters
    {
        get { lock (_gate) return _highQueue.Count + _normalQueue.Count; }
    }

    public VulkanSchedulerTelemetry GetTelemetrySnapshot()
    {
        double ticksToMs = 1000.0 / Stopwatch.Frequency;
        lock (_gate)
        {
            return new VulkanSchedulerTelemetry(
                IsBusy: _busy,
                HighQueueDepth: _highQueue.Count,
                NormalQueueDepth: _normalQueue.Count,
                TotalHighAcquisitions: _totalHighAcquisitions,
                TotalNormalAcquisitions: _totalNormalAcquisitions,
                TotalCancelledWaiters: _totalCancelledWaiters,
                TotalQueueWaitMs: _totalQueueWaitTicks * ticksToMs,
                HighQueueWaitMs: _highQueueWaitTicks * ticksToMs,
                NormalQueueWaitMs: _normalQueueWaitTicks * ticksToMs,
                MaxQueueWaitMs: _maxQueueWaitTicks * ticksToMs,
                MaxConsecutiveHigh: _maxConsecutiveHigh);
        }
    }

    /// <summary>
    /// Synchronously acquires exclusive access to the shared Vulkan device.
    /// </summary>
    public Lease Acquire(BatchPriority priority = BatchPriority.Normal, CancellationToken cancellationToken = default)
    {
        Waiter waiter;
        lock (_gate)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(VulkanExecutionScheduler));
            cancellationToken.ThrowIfCancellationRequested();

            if (!_busy)
            {
                _busy = true;
                _consecutiveHighGrants = 0;
                if (priority == BatchPriority.High) _totalHighAcquisitions++;
                else _totalNormalAcquisitions++;
                return new Lease(this);
            }

            waiter = new Waiter(priority, Stopwatch.GetTimestamp(), isAsync: false);
            var queue = priority == BatchPriority.High ? _highQueue : _normalQueue;
            waiter.Node = queue.AddLast(waiter);
        }

        CancellationTokenRegistration registration = default;
        if (cancellationToken.CanBeCanceled)
        {
            registration = cancellationToken.Register(static state =>
            {
                var (scheduler, w, ct) = ((VulkanExecutionScheduler, Waiter, CancellationToken))state!;
                scheduler.CancelWaiter(w, ct);
            }, (this, waiter, cancellationToken));
        }

        try
        {
            waiter.SyncEvent!.Wait();
        }
        finally
        {
            registration.Dispose();
            // Ensure any in-flight SyncEvent.Set() inside _gate has returned before disposing SyncEvent.
            lock (_gate) { }
            waiter.SyncEvent!.Dispose();
        }

        switch (waiter.State)
        {
            case WaiterState.Granted:
                if (cancellationToken.IsCancellationRequested)
                {
                    Release();
                    throw new OperationCanceledException(cancellationToken);
                }
                return new Lease(this);
            case WaiterState.Cancelled:
                throw new OperationCanceledException(cancellationToken);
            case WaiterState.Disposed:
                throw new ObjectDisposedException(nameof(VulkanExecutionScheduler));
            default:
                throw new InvalidOperationException($"Unexpected scheduler waiter state: {waiter.State}");
        }
    }

    /// <summary>
    /// Asynchronously acquires exclusive access to the shared Vulkan device without holding any monitor across await.
    /// </summary>
    public Task<Lease> AcquireAsync(BatchPriority priority = BatchPriority.Normal, CancellationToken cancellationToken = default)
    {
        Waiter waiter;
        lock (_gate)
        {
            if (_disposed)
                return Task.FromException<Lease>(new ObjectDisposedException(nameof(VulkanExecutionScheduler)));
            if (cancellationToken.IsCancellationRequested)
                return Task.FromCanceled<Lease>(cancellationToken);

            if (!_busy)
            {
                _busy = true;
                _consecutiveHighGrants = 0;
                if (priority == BatchPriority.High) _totalHighAcquisitions++;
                else _totalNormalAcquisitions++;
                return Task.FromResult(new Lease(this));
            }

            waiter = new Waiter(priority, Stopwatch.GetTimestamp(), isAsync: true);
            var queue = priority == BatchPriority.High ? _highQueue : _normalQueue;
            waiter.Node = queue.AddLast(waiter);
        }

        if (!cancellationToken.CanBeCanceled)
            return waiter.AsyncTcs!.Task;

        return AwaitWithCancellationAsync(waiter, cancellationToken);
    }

    private async Task<Lease> AwaitWithCancellationAsync(Waiter waiter, CancellationToken cancellationToken)
    {
        using var registration = cancellationToken.Register(static state =>
        {
            var (scheduler, w, ct) = ((VulkanExecutionScheduler, Waiter, CancellationToken))state!;
            scheduler.CancelWaiter(w, ct);
        }, (this, waiter, cancellationToken));

        var lease = await waiter.AsyncTcs!.Task.ConfigureAwait(false);
        if (cancellationToken.IsCancellationRequested)
        {
            lease.Dispose();
            throw new OperationCanceledException(cancellationToken);
        }
        return lease;
    }

    private void Release()
    {
        Waiter? nextAsync = null;
        lock (_gate)
        {
            if (_disposed)
            {
                _busy = false;
                _consecutiveHighGrants = 0;
                return;
            }

            var next = TryDequeueNextWaiterLocked();
            if (next == null)
            {
                _busy = false;
                _consecutiveHighGrants = 0;
                return;
            }

            if (next.SyncEvent != null)
                next.SyncEvent.Set();
            else
                nextAsync = next;
        }

        if (nextAsync != null)
        {
            if (!nextAsync.AsyncTcs!.TrySetResult(new Lease(this)))
                Release();
        }
    }

    private Waiter? TryDequeueNextWaiterLocked()
    {
        bool hasHigh = _highQueue.Count > 0;
        bool hasNormal = _normalQueue.Count > 0;
        if (!hasHigh && !hasNormal)
            return null;

        bool pickHigh;
        if (hasHigh && hasNormal)
            pickHigh = _consecutiveHighGrants < _maxConsecutiveHigh;
        else
            pickHigh = hasHigh;

        var queue = pickHigh ? _highQueue : _normalQueue;
        var node = queue.First!;
        queue.RemoveFirst();
        var waiter = node.Value;
        waiter.Node = null;
        waiter.State = WaiterState.Granted;

        if (pickHigh)
        {
            _consecutiveHighGrants = hasNormal ? _consecutiveHighGrants + 1 : 0;
            _totalHighAcquisitions++;
        }
        else
        {
            _consecutiveHighGrants = 0;
            _totalNormalAcquisitions++;
        }

        long waitedTicks = Math.Max(0, Stopwatch.GetTimestamp() - waiter.EnqueuedTimestamp);
        _totalQueueWaitTicks += waitedTicks;
        if (pickHigh) _highQueueWaitTicks += waitedTicks;
        else _normalQueueWaitTicks += waitedTicks;
        if (waitedTicks > _maxQueueWaitTicks) _maxQueueWaitTicks = waitedTicks;

        return waiter;
    }

    private void CancelWaiter(Waiter waiter, CancellationToken ct)
    {
        bool removedAsync = false;
        lock (_gate)
        {
            if (waiter.State != WaiterState.Waiting)
                return;

            waiter.State = WaiterState.Cancelled;
            RemoveWaiterLocked(waiter);
            _totalCancelledWaiters++;

            if (waiter.SyncEvent != null)
                waiter.SyncEvent.Set();
            else
                removedAsync = true;
        }

        if (removedAsync)
            waiter.AsyncTcs!.TrySetCanceled(ct);
    }

    private void RemoveWaiterLocked(Waiter waiter)
    {
        var node = waiter.Node;
        if (node == null) return;
        var queue = waiter.Priority == BatchPriority.High ? _highQueue : _normalQueue;
        if (node.List == queue)
            queue.Remove(node);
        waiter.Node = null;
    }

    public void Dispose()
    {
        List<Waiter>? abortedAsync = null;
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            DrainQueueOnDisposeLocked(_highQueue, ref abortedAsync);
            DrainQueueOnDisposeLocked(_normalQueue, ref abortedAsync);
        }

        if (abortedAsync != null)
        {
            foreach (var waiter in abortedAsync)
                waiter.AsyncTcs!.TrySetException(new ObjectDisposedException(nameof(VulkanExecutionScheduler)));
        }
    }

    private static void DrainQueueOnDisposeLocked(LinkedList<Waiter> queue, ref List<Waiter>? abortedAsync)
    {
        while (queue.First != null)
        {
            var node = queue.First;
            queue.RemoveFirst();
            var waiter = node.Value;
            waiter.Node = null;
            waiter.State = WaiterState.Disposed;
            if (waiter.SyncEvent != null)
            {
                waiter.SyncEvent.Set();
            }
            else
            {
                abortedAsync ??= new List<Waiter>();
                abortedAsync.Add(waiter);
            }
        }
    }
}

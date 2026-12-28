using System;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// Bounded asynchronous background disposal queue for evicted model pools.
    /// Keeps request threads responsive during native teardown, logs disposal exceptions
    /// without crashing thread-pool workers, and drains cleanly on <see cref="Dispose"/>.
    /// </summary>
    internal sealed class AsyncDisposalQueue : IDisposable
    {
        public const int DefaultCapacity = 64;

        private readonly Channel<IDisposable> _channel;
        private readonly Action<Exception>? _errorLogger;
        private readonly object _sync = new();
        private Task? _workerTask;
        private bool _completed;
        private int _pendingCount;
        private TaskCompletionSource<bool> _idleTcs;

        public AsyncDisposalQueue(int capacity = DefaultCapacity, Action<Exception>? errorLogger = null)
        {
            if (capacity < 1)
                throw new ArgumentOutOfRangeException(nameof(capacity));

            _errorLogger = errorLogger;
            _channel = Channel.CreateBounded<IDisposable>(new BoundedChannelOptions(capacity)
            {
                SingleReader = true,
                SingleWriter = false,
                FullMode = BoundedChannelFullMode.Wait,
            });
            _idleTcs = CreateCompletedIdleTcs();
        }

        public int PendingCount => Volatile.Read(ref _pendingCount);

        public void Enqueue(IDisposable item)
        {
            if (item == null) return;

            bool inlineDispose = false;
            lock (_sync)
            {
                if (_completed)
                {
                    inlineDispose = true;
                }
                else
                {
                    _workerTask ??= Task.Run(ProcessLoopAsync);
                    if (Interlocked.Increment(ref _pendingCount) == 1)
                        _idleTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                }
            }

            if (inlineDispose)
            {
                DisposeSafe(item);
                return;
            }

            if (_channel.Writer.TryWrite(item))
                return;

            try
            {
                _channel.Writer.WriteAsync(item).AsTask().GetAwaiter().GetResult();
            }
            catch (ChannelClosedException)
            {
                DisposeSafe(item);
                DecrementPending();
            }
            catch (InvalidOperationException)
            {
                DisposeSafe(item);
                DecrementPending();
            }
        }

        public Task WaitForIdleAsync(CancellationToken cancellationToken = default)
        {
            Task idleTask;
            lock (_sync)
            {
                idleTask = _idleTcs.Task;
            }
            return cancellationToken.CanBeCanceled
                ? idleTask.WaitAsync(cancellationToken)
                : idleTask;
        }

        private async Task ProcessLoopAsync()
        {
            try
            {
                await foreach (var item in _channel.Reader.ReadAllAsync().ConfigureAwait(false))
                {
                    try
                    {
                        DisposeSafe(item);
                    }
                    finally
                    {
                        DecrementPending();
                    }
                }
            }
            catch (Exception ex)
            {
                LogError(ex);
            }
        }

        private void DecrementPending()
        {
            lock (_sync)
            {
                if (Interlocked.Decrement(ref _pendingCount) == 0)
                    _idleTcs.TrySetResult(true);
            }
        }

        private void DisposeSafe(IDisposable item)
        {
            try
            {
                item.Dispose();
            }
            catch (Exception ex)
            {
                LogError(ex);
            }
        }

        private void LogError(Exception ex)
        {
            try
            {
                if (_errorLogger != null)
                    _errorLogger(ex);
                else
                    Console.Error.WriteLine($"[TtsModelPoolRouter] Background pool disposal failed: {ex}");
            }
            catch
            {
                // best effort logging
            }
        }

        public void Dispose()
        {
            Task? worker;
            lock (_sync)
            {
                if (_completed) return;
                _completed = true;
                _channel.Writer.TryComplete();
                worker = _workerTask;
            }

            if (worker != null)
            {
                try
                {
                    worker.GetAwaiter().GetResult();
                }
                catch (Exception ex)
                {
                    LogError(ex);
                }
            }
        }

        private static TaskCompletionSource<bool> CreateCompletedIdleTcs()
        {
            var tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            tcs.TrySetResult(true);
            return tcs;
        }
    }
}

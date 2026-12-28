using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using AstraTTS.Inference;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// Router-owned registry that shares one <see cref="IBertEncoder"/> (<see cref="SafetensorsBertEncoder"/>)
    /// and one <see cref="BertBatcher"/> per canonical <c>bert.safetensors</c> file path across model pools
    /// using reference-counted leases.
    /// </summary>
    internal sealed class SharedBertRegistry : IDisposable
    {
        private static readonly StringComparer PathComparer =
            OperatingSystem.IsWindows() || OperatingSystem.IsMacOS()
                ? StringComparer.OrdinalIgnoreCase
                : StringComparer.Ordinal;

        internal sealed class Entry
        {
            public readonly object InitLock = new();
            public readonly object ProvidersLock = new();
            public readonly List<Func<int>> MaxThreadsProviders = new();
            public IBertEncoder? Encoder;
            public BertBatcher? Batcher;
            public int ActiveLeases;
            public bool PendingDispose;
            public bool Disposed;

            public int ResolveMaxThreads()
            {
                int minPositive = 0;
                lock (ProvidersLock)
                {
                    for (int i = 0; i < MaxThreadsProviders.Count; i++)
                    {
                        int cap = MaxThreadsProviders[i]();
                        if (cap > 0 && (minPositive == 0 || cap < minPositive))
                            minPositive = cap;
                    }
                }
                return minPositive;
            }
        }

        public sealed class SharedBertLease : IDisposable
        {
            private readonly SharedBertRegistry _registry;
            private readonly Func<int>? _maxThreadsProvider;
            private Entry? _entry;

            internal SharedBertLease(
                SharedBertRegistry registry,
                Entry entry,
                IBertEncoder encoder,
                BertBatcher batcher,
                Func<int>? maxThreadsProvider)
            {
                _registry = registry;
                _entry = entry;
                Encoder = encoder;
                Batcher = batcher;
                _maxThreadsProvider = maxThreadsProvider;
            }

            public IBertEncoder Encoder { get; }
            public BertBatcher Batcher { get; }

            public void Dispose()
            {
                var entry = Interlocked.Exchange(ref _entry, null);
                if (entry != null)
                    _registry.Release(entry, _maxThreadsProvider);
            }
        }

        private readonly Func<string, IBertEncoder> _encoderFactory;
        private readonly Func<IBertEncoder, Func<int>, BertBatcher> _batcherFactory;
        private readonly object _gate = new();
        private readonly Dictionary<string, Entry> _entries = new(PathComparer);
        private bool _disposed;

        public SharedBertRegistry(
            Func<string, IBertEncoder>? encoderFactory = null,
            Func<IBertEncoder, Func<int>, BertBatcher>? batcherFactory = null)
        {
            _encoderFactory = encoderFactory ?? (path => SafetensorsBertEncoder.Load(path));
            _batcherFactory = batcherFactory ?? ((encoder, maxThreadsProvider) => new BertBatcher(encoder, maxThreadsProvider: maxThreadsProvider));
        }

        internal static string CanonicalizePath(string weightsPath)
        {
            if (string.IsNullOrWhiteSpace(weightsPath))
                throw new ArgumentException("BERT weights path cannot be null or empty.", nameof(weightsPath));
            return Path.GetFullPath(weightsPath);
        }

        internal int EntryCount
        {
            get { lock (_gate) return _entries.Count; }
        }

        internal int GetActiveLeaseCount(string weightsPath)
        {
            string key = CanonicalizePath(weightsPath);
            lock (_gate)
            {
                return _entries.TryGetValue(key, out var entry) ? entry.ActiveLeases : 0;
            }
        }

        public SharedBertLease Acquire(string weightsPath, Func<int>? maxThreadsProvider = null)
        {
            string key = CanonicalizePath(weightsPath);
            while (true)
            {
                Entry entry;
                lock (_gate)
                {
                    if (_disposed)
                        throw new ObjectDisposedException(nameof(SharedBertRegistry));

                    if (_entries.TryGetValue(key, out var existing))
                    {
                        if (existing.Encoder != null && existing.Batcher != null && !existing.PendingDispose && !existing.Disposed)
                        {
                            existing.ActiveLeases++;
                            RegisterProvider(existing, maxThreadsProvider);
                            return new SharedBertLease(this, existing, existing.Encoder, existing.Batcher, maxThreadsProvider);
                        }
                        entry = existing;
                    }
                    else
                    {
                        entry = new Entry();
                        _entries[key] = entry;
                    }
                }

                lock (entry.InitLock)
                {
                    IBertEncoder? existingEncoder = null;
                    BertBatcher? existingBatcher = null;
                    bool shouldRetry = false;
                    lock (_gate)
                    {
                        if (_disposed)
                            throw new ObjectDisposedException(nameof(SharedBertRegistry));

                        if (entry.Encoder != null && entry.Batcher != null && !entry.PendingDispose && !entry.Disposed)
                        {
                            entry.ActiveLeases++;
                            existingEncoder = entry.Encoder;
                            existingBatcher = entry.Batcher;
                        }
                        else if (!_entries.TryGetValue(key, out var current) || !ReferenceEquals(current, entry))
                        {
                            shouldRetry = true;
                        }
                    }

                    if (existingEncoder != null && existingBatcher != null)
                    {
                        RegisterProvider(entry, maxThreadsProvider);
                        return new SharedBertLease(this, entry, existingEncoder, existingBatcher, maxThreadsProvider);
                    }
                    if (shouldRetry)
                        continue;

                    IBertEncoder? createdEncoder = null;
                    BertBatcher? createdBatcher = null;
                    try
                    {
                        createdEncoder = _encoderFactory(key);
                        if (createdEncoder == null)
                            throw new InvalidOperationException("BERT encoder factory returned null.");
                        createdBatcher = _batcherFactory(createdEncoder, entry.ResolveMaxThreads);
                        if (createdBatcher == null)
                            throw new InvalidOperationException("BertBatcher factory returned null.");
                    }
                    catch
                    {
                        DisposePairSafe(createdBatcher, createdEncoder);
                        lock (_gate)
                        {
                            if (_entries.TryGetValue(key, out var current) && ReferenceEquals(current, entry) && entry.Encoder == null)
                                _entries.Remove(key);
                        }
                        throw;
                    }

                    bool disposeCreated = false;
                    lock (_gate)
                    {
                        if (_disposed)
                        {
                            if (_entries.TryGetValue(key, out var current) && ReferenceEquals(current, entry))
                                _entries.Remove(key);
                            disposeCreated = true;
                        }
                        else
                        {
                            entry.Encoder = createdEncoder;
                            entry.Batcher = createdBatcher;
                            entry.ActiveLeases++;
                            RegisterProvider(entry, maxThreadsProvider);
                            return new SharedBertLease(this, entry, createdEncoder, createdBatcher, maxThreadsProvider);
                        }
                    }

                    if (disposeCreated)
                    {
                        DisposePairSafe(createdBatcher, createdEncoder);
                        throw new ObjectDisposedException(nameof(SharedBertRegistry));
                    }
                }
            }
        }

        private static void RegisterProvider(Entry entry, Func<int>? maxThreadsProvider)
        {
            if (maxThreadsProvider == null) return;
            lock (entry.ProvidersLock)
            {
                entry.MaxThreadsProviders.Add(maxThreadsProvider);
            }
        }

        private void Release(Entry entry, Func<int>? maxThreadsProvider)
        {
            if (maxThreadsProvider != null)
            {
                lock (entry.ProvidersLock)
                {
                    entry.MaxThreadsProviders.Remove(maxThreadsProvider);
                }
            }

            BertBatcher? batcherToDispose = null;
            IBertEncoder? encoderToDispose = null;
            lock (_gate)
            {
                if (entry.ActiveLeases > 0)
                    entry.ActiveLeases--;

                if (entry.PendingDispose && !entry.Disposed && entry.ActiveLeases == 0)
                {
                    entry.Disposed = true;
                    batcherToDispose = entry.Batcher;
                    encoderToDispose = entry.Encoder;
                    entry.Batcher = null;
                    entry.Encoder = null;
                }
            }

            if (batcherToDispose != null || encoderToDispose != null)
                DisposePairSafe(batcherToDispose, encoderToDispose);
        }

        public void Dispose()
        {
            List<(BertBatcher? Batcher, IBertEncoder? Encoder)>? toDispose = null;
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;

                foreach (var entry in _entries.Values)
                {
                    entry.PendingDispose = true;
                    if (!entry.Disposed && entry.ActiveLeases == 0 && (entry.Batcher != null || entry.Encoder != null))
                    {
                        entry.Disposed = true;
                        toDispose ??= new List<(BertBatcher?, IBertEncoder?)>();
                        toDispose.Add((entry.Batcher, entry.Encoder));
                        entry.Batcher = null;
                        entry.Encoder = null;
                    }
                }

                _entries.Clear();
            }

            if (toDispose != null)
            {
                foreach (var (batcher, encoder) in toDispose)
                    DisposePairSafe(batcher, encoder);
            }
        }

        private static void DisposePairSafe(BertBatcher? batcher, IBertEncoder? encoder)
        {
            if (batcher != null)
            {
                try
                {
                    batcher.Dispose();
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"[SharedBertRegistry] Error disposing BertBatcher: {ex}");
                }
            }

            if (encoder is IDisposable disposableEncoder)
            {
                try
                {
                    disposableEncoder.Dispose();
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"[SharedBertRegistry] Error disposing IBertEncoder: {ex}");
                }
            }
        }
    }
}

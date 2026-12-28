using System;
using System.Collections.Generic;
using System.Threading;
using AstraTTS.Vulkan;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// Router-owned registry that shares one <see cref="VulkanRuntime"/> per
    /// <c>(VulkanDeviceIndex, VulkanValidation)</c> key across model pools using reference-counted leases.
    /// </summary>
    internal sealed class SharedVulkanRuntimeRegistry : IDisposable
    {
        public readonly record struct Key(int DeviceIndex, bool Validation, bool AllowSoftware);

        internal sealed class Entry
        {
            public readonly object InitLock = new();
            public VulkanRuntime? Runtime;
            public int ActiveLeases;
            public bool PendingDispose;
            public bool Disposed;
        }

        public sealed class VulkanRuntimeLease : IDisposable
        {
            private readonly SharedVulkanRuntimeRegistry _registry;
            private Entry? _entry;

            internal VulkanRuntimeLease(SharedVulkanRuntimeRegistry registry, Entry entry, VulkanRuntime runtime)
            {
                _registry = registry;
                _entry = entry;
                Runtime = runtime;
            }

            public VulkanRuntime Runtime { get; }

            public void Dispose()
            {
                var entry = Interlocked.Exchange(ref _entry, null);
                if (entry != null)
                    _registry.Release(entry);
            }
        }

        private readonly Func<int, bool, VulkanRuntime>? _runtimeFactory;
        private readonly object _gate = new();
        private readonly Dictionary<Key, Entry> _entries = new();
        private bool _disposed;

        public SharedVulkanRuntimeRegistry(Func<int, bool, VulkanRuntime>? runtimeFactory = null)
        {
            _runtimeFactory = runtimeFactory;
        }

        internal int EntryCount
        {
            get { lock (_gate) return _entries.Count; }
        }

        internal int GetActiveLeaseCount(int deviceIndex, bool validation, bool allowSoftware = false)
        {
            lock (_gate)
            {
                return _entries.TryGetValue(new Key(deviceIndex, validation, allowSoftware), out var entry)
                    ? entry.ActiveLeases
                    : 0;
            }
        }

        public VulkanRuntimeLease Acquire(int deviceIndex, bool validation, bool allowSoftware = false)
        {
            var key = new Key(deviceIndex, validation, allowSoftware);
            while (true)
            {
                Entry entry;
                lock (_gate)
                {
                    if (_disposed)
                        throw new ObjectDisposedException(nameof(SharedVulkanRuntimeRegistry));

                    if (_entries.TryGetValue(key, out var existing))
                    {
                        if (existing.Runtime != null && !existing.PendingDispose && !existing.Disposed)
                        {
                            existing.ActiveLeases++;
                            return new VulkanRuntimeLease(this, existing, existing.Runtime);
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
                    VulkanRuntime? existingRuntime = null;
                    bool shouldRetry = false;
                    lock (_gate)
                    {
                        if (_disposed)
                            throw new ObjectDisposedException(nameof(SharedVulkanRuntimeRegistry));

                        if (entry.Runtime != null && !entry.PendingDispose && !entry.Disposed)
                        {
                            entry.ActiveLeases++;
                            existingRuntime = entry.Runtime;
                        }
                        else if (!_entries.TryGetValue(key, out var current) || !ReferenceEquals(current, entry))
                        {
                            shouldRetry = true;
                        }
                    }

                    if (existingRuntime != null)
                        return new VulkanRuntimeLease(this, entry, existingRuntime);
                    if (shouldRetry)
                        continue;

                    VulkanRuntime created;
                    try
                    {
                        created = _runtimeFactory != null
                            ? _runtimeFactory(deviceIndex, validation)
                            : VulkanRuntime.Create(deviceIndex, validation, allowSoftware);
                        if (created == null)
                            throw new InvalidOperationException("VulkanRuntime factory returned null.");
                    }
                    catch
                    {
                        lock (_gate)
                        {
                            if (_entries.TryGetValue(key, out var current) && ReferenceEquals(current, entry) && entry.Runtime == null)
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
                            entry.Runtime = created;
                            entry.ActiveLeases++;
                            return new VulkanRuntimeLease(this, entry, created);
                        }
                    }

                    if (disposeCreated)
                    {
                        DisposeRuntimeSafe(created);
                        throw new ObjectDisposedException(nameof(SharedVulkanRuntimeRegistry));
                    }
                }
            }
        }

        private void Release(Entry entry)
        {
            VulkanRuntime? toDispose = null;
            lock (_gate)
            {
                if (entry.ActiveLeases > 0)
                    entry.ActiveLeases--;

                if (entry.PendingDispose && !entry.Disposed && entry.ActiveLeases == 0)
                {
                    entry.Disposed = true;
                    toDispose = entry.Runtime;
                    entry.Runtime = null;
                }
            }

            if (toDispose != null)
                DisposeRuntimeSafe(toDispose);
        }

        public void Dispose()
        {
            List<VulkanRuntime>? toDispose = null;
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;

                foreach (var entry in _entries.Values)
                {
                    entry.PendingDispose = true;
                    if (!entry.Disposed && entry.ActiveLeases == 0 && entry.Runtime != null)
                    {
                        entry.Disposed = true;
                        toDispose ??= new List<VulkanRuntime>();
                        toDispose.Add(entry.Runtime);
                        entry.Runtime = null;
                    }
                }

                _entries.Clear();
            }

            if (toDispose != null)
            {
                foreach (var runtime in toDispose)
                    DisposeRuntimeSafe(runtime);
            }
        }

        private static void DisposeRuntimeSafe(VulkanRuntime runtime)
        {
            try
            {
                runtime.Dispose();
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[SharedVulkanRuntimeRegistry] Error disposing VulkanRuntime: {ex}");
            }
        }
    }
}

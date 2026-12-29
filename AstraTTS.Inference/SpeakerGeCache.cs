using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;

namespace AstraTTS.Inference;

/// <summary>
/// Content-addressed key for SoVITS speaker conditioning (<c>ge</c>, <c>ge512</c>):
/// 128-bit digest over the active 704-channel <c>referSpec</c> prefix and optional <c>svEmb</c>,
/// paired with explicit <c>ReferSpecLen</c> and <c>HasSvEmb</c> metadata.
/// </summary>
internal readonly record struct SpeakerGeCacheKey(
    ulong HashLo,
    ulong HashHi,
    int ReferSpecLen,
    bool HasSvEmb)
{
    public const int ActiveSpecChannels = 704;

    public static SpeakerGeCacheKey Compute(float[] referSpec, int referSpecLen, float[]? svEmb)
    {
        if (referSpec == null) throw new ArgumentNullException(nameof(referSpec));
        return Compute(referSpec.AsSpan(), referSpecLen, svEmb != null ? svEmb.AsSpan() : ReadOnlySpan<float>.Empty, svEmb != null);
    }

    public static SpeakerGeCacheKey Compute(
        ReadOnlySpan<float> referSpec,
        int referSpecLen,
        ReadOnlySpan<float> svEmb,
        bool hasSvEmb)
    {
        if (referSpecLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(referSpecLen), "referSpecLen must be positive");
        int specElems = checked(ActiveSpecChannels * referSpecLen);
        if (referSpec.Length < specElems)
            throw new ArgumentException($"referSpec must have at least {specElems} floats", nameof(referSpec));

        // Seed mixes referSpecLen and svEmb presence/length so structurally distinct inputs
        // start from distinct hash states even before streaming the float payload.
        ulong seed = ((ulong)(uint)referSpecLen << 1) | (hasSvEmb ? 1UL : 0UL);
        if (hasSvEmb)
            seed ^= (ulong)(uint)svEmb.Length * 0x9E3779B97F4A7C15UL;

        var hasher = new MurmurHash3x64_128(seed);
        hasher.Append(MemoryMarshal.AsBytes(referSpec.Slice(0, specElems)));
        if (hasSvEmb)
        {
            // Domain separator between referSpec and svEmb.
            Span<byte> sep = stackalloc byte[16];
            BinaryPrimitives.WriteUInt64LittleEndian(sep, 0xD6E8FEB86659FD93UL);
            BinaryPrimitives.WriteUInt64LittleEndian(sep.Slice(8), (ulong)(uint)svEmb.Length);
            hasher.Append(sep);
            hasher.Append(MemoryMarshal.AsBytes(svEmb));
        }

        var (lo, hi) = hasher.Finish();
        return new SpeakerGeCacheKey(lo, hi, referSpecLen, hasSvEmb);
    }

    /// <summary>
    /// Streaming MurmurHash3_x64_128 implementation (zero allocations, AOT-safe).
    /// </summary>
    private struct MurmurHash3x64_128
    {
        private const ulong C1 = 0x87C37B91114253D5UL;
        private const ulong C2 = 0x4CF5AD432745937FUL;

        private ulong _h1;
        private ulong _h2;
        private ulong _totalLen;
        private ulong _tail0;
        private ulong _tail1;
        private int _tailCount;

        public MurmurHash3x64_128(ulong seed)
        {
            _h1 = seed;
            _h2 = seed ^ 0x9E3779B97F4A7C15UL;
            _totalLen = 0;
            _tail0 = 0;
            _tail1 = 0;
            _tailCount = 0;
        }

        public void Append(ReadOnlySpan<byte> data)
        {
            int len = data.Length;
            if (len == 0) return;
            _totalLen += (ulong)len;

            int offset = 0;

            // Fill any buffered partial block first.
            if (_tailCount > 0)
            {
                while (_tailCount < 16 && offset < len)
                {
                    WriteTailByte(_tailCount++, data[offset++]);
                }
                if (_tailCount == 16)
                {
                    MixBlock(_tail0, _tail1);
                    _tail0 = 0;
                    _tail1 = 0;
                    _tailCount = 0;
                }
            }

            // Fast path: 16-byte aligned blocks directly from the input span.
            int remaining = len - offset;
            int fullBlocks = remaining >> 4;
            if (fullBlocks > 0)
            {
                ReadOnlySpan<byte> blocks = data.Slice(offset, fullBlocks << 4);
                for (int i = 0; i < blocks.Length; i += 16)
                {
                    ulong k1 = BinaryPrimitives.ReadUInt64LittleEndian(blocks.Slice(i, 8));
                    ulong k2 = BinaryPrimitives.ReadUInt64LittleEndian(blocks.Slice(i + 8, 8));
                    MixBlock(k1, k2);
                }
                offset += fullBlocks << 4;
            }

            // Buffer remaining tail bytes (< 16).
            while (offset < len)
            {
                WriteTailByte(_tailCount++, data[offset++]);
            }
        }

        private void WriteTailByte(int index, byte value)
        {
            if (index < 8)
                _tail0 |= (ulong)value << (index * 8);
            else
                _tail1 |= (ulong)value << ((index - 8) * 8);
        }

        private void MixBlock(ulong k1, ulong k2)
        {
            k1 *= C1;
            k1 = BitOperations.RotateLeft(k1, 31);
            k1 *= C2;
            _h1 ^= k1;

            _h1 = BitOperations.RotateLeft(_h1, 27);
            _h1 += _h2;
            _h1 = _h1 * 5UL + 0x52DCE729UL;

            k2 *= C2;
            k2 = BitOperations.RotateLeft(k2, 33);
            k2 *= C1;
            _h2 ^= k2;

            _h2 = BitOperations.RotateLeft(_h2, 31);
            _h2 += _h1;
            _h2 = _h2 * 5UL + 0x38495AB5UL;
        }

        public (ulong Lo, ulong Hi) Finish()
        {
            if (_tailCount > 0)
            {
                if (_tailCount > 8)
                {
                    ulong k2 = _tail1 * C2;
                    k2 = BitOperations.RotateLeft(k2, 33);
                    k2 *= C1;
                    _h2 ^= k2;
                }
                ulong k1 = _tail0 * C1;
                k1 = BitOperations.RotateLeft(k1, 31);
                k1 *= C2;
                _h1 ^= k1;
            }

            _h1 ^= _totalLen;
            _h2 ^= _totalLen;

            _h1 += _h2;
            _h2 += _h1;

            _h1 = Fmix64(_h1);
            _h2 = Fmix64(_h2);

            _h1 += _h2;
            _h2 += _h1;

            return (_h1, _h2);
        }

        private static ulong Fmix64(ulong k)
        {
            k ^= k >> 33;
            k *= 0xFF51AFD7ED558CCDUL;
            k ^= k >> 33;
            k *= 0xC4CEB9FE1A85EC53UL;
            k ^= k >> 33;
            return k;
        }
    }
}

/// <summary>
/// Thread-safe, strictly bounded LRU cache for SoVITS speaker conditioning vectors
/// (<c>ge</c> [1024] and <c>ge512</c> [512]).
/// Always returns defensive array copies so callers cannot mutate cached entries in place.
/// </summary>
internal sealed class SpeakerGeCache
{
    public const int DefaultCapacity = 16;
    public const string CapacityEnvVar = "ASTRATTS_V2_SPEAKER_CACHE_SIZE";

    private sealed class CacheEntry
    {
        public readonly SpeakerGeCacheKey Key;
        public float[] Ge;
        public float[] Ge512;

        public CacheEntry(SpeakerGeCacheKey key, float[] ge, float[] ge512)
        {
            Key = key;
            Ge = ge;
            Ge512 = ge512;
        }
    }

    private readonly object _lock = new();
    private readonly int _capacity;
    private readonly Dictionary<SpeakerGeCacheKey, LinkedListNode<CacheEntry>> _map;
    private readonly LinkedList<CacheEntry> _lru = new();
    private long _hits;
    private long _misses;
    private long _evictions;

    public SpeakerGeCache(int capacity = DefaultCapacity)
    {
        if (capacity < 0)
            throw new ArgumentOutOfRangeException(nameof(capacity), "Speaker cache capacity cannot be negative.");
        _capacity = capacity;
        _map = new Dictionary<SpeakerGeCacheKey, LinkedListNode<CacheEntry>>(capacity);
    }

    public static int ResolveCapacity(int? explicitCapacity = null, string? envOverride = null)
    {
        if (explicitCapacity.HasValue)
        {
            if (explicitCapacity.Value < 0)
                throw new ArgumentOutOfRangeException(nameof(explicitCapacity), "Speaker cache capacity cannot be negative.");
            return explicitCapacity.Value;
        }

        string? raw = envOverride ?? Environment.GetEnvironmentVariable(CapacityEnvVar);
        if (!string.IsNullOrWhiteSpace(raw) && int.TryParse(raw.Trim(), out int parsed) && parsed >= 0)
            return parsed;

        return DefaultCapacity;
    }

    public int Capacity => _capacity;

    public int Count
    {
        get { lock (_lock) return _map.Count; }
    }

    public long Hits => Interlocked.Read(ref _hits);
    public long Misses => Interlocked.Read(ref _misses);
    public long Evictions => Interlocked.Read(ref _evictions);

    public (float[] Ge, float[] Ge512) GetOrAdd(SpeakerGeCacheKey key, Func<(float[] Ge, float[] Ge512)> factory)
    {
        if (factory == null) throw new ArgumentNullException(nameof(factory));

        if (_capacity == 0)
        {
            Interlocked.Increment(ref _misses);
            return factory();
        }

        lock (_lock)
        {
            if (_map.TryGetValue(key, out var node))
            {
                if (node != _lru.First)
                {
                    _lru.Remove(node);
                    _lru.AddFirst(node);
                }
                Interlocked.Increment(ref _hits);
                return ((float[])node.Value.Ge.Clone(), (float[])node.Value.Ge512.Clone());
            }
        }

        // Compute outside the lock so concurrent hits on other speakers are never blocked
        // and backend execution locks (e.g. VulkanRuntime.ExecutionLock) cannot invert lock order.
        Interlocked.Increment(ref _misses);
        var (computedGe, computedGe512) = factory();
        if (computedGe == null) throw new InvalidOperationException("SpeakerGeCache factory returned null ge.");
        if (computedGe512 == null) throw new InvalidOperationException("SpeakerGeCache factory returned null ge512.");

        var storedGe = (float[])computedGe.Clone();
        var storedGe512 = (float[])computedGe512.Clone();

        lock (_lock)
        {
            if (_map.TryGetValue(key, out var existing))
            {
                existing.Value.Ge = storedGe;
                existing.Value.Ge512 = storedGe512;
                if (existing != _lru.First)
                {
                    _lru.Remove(existing);
                    _lru.AddFirst(existing);
                }
            }
            else
            {
                var entry = new CacheEntry(key, storedGe, storedGe512);
                var newNode = new LinkedListNode<CacheEntry>(entry);
                _lru.AddFirst(newNode);
                _map[key] = newNode;

                while (_map.Count > _capacity && _lru.Last != null)
                {
                    var tail = _lru.Last;
                    _lru.RemoveLast();
                    _map.Remove(tail.Value.Key);
                    Interlocked.Increment(ref _evictions);
                }
            }
        }

        return (computedGe, computedGe512);
    }

    public void Clear()
    {
        lock (_lock)
        {
            _map.Clear();
            _lru.Clear();
        }
    }
}

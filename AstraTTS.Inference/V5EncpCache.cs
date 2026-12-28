using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace AstraTTS.Inference;

/// <summary>
/// 256-bit cryptographic digest (SHA-256) used as a compact, collision-resistant cache key.
/// </summary>
public readonly record struct V5Digest256(ulong H0, ulong H1, ulong H2, ulong H3)
{
    public static V5Digest256 FromBytes(ReadOnlySpan<byte> hash32)
    {
        if (hash32.Length < 32)
            throw new ArgumentException("Expected at least 32 hash bytes.", nameof(hash32));
        return new V5Digest256(
            BinaryPrimitives.ReadUInt64LittleEndian(hash32[0..8]),
            BinaryPrimitives.ReadUInt64LittleEndian(hash32[8..16]),
            BinaryPrimitives.ReadUInt64LittleEndian(hash32[16..24]),
            BinaryPrimitives.ReadUInt64LittleEndian(hash32[24..32]));
    }
}

/// <summary>
/// Compact key identifying a V5 reference linear spectrogram (<c>referSpec[1025, T]</c>).
/// </summary>
public readonly record struct V5RefSpecKey(V5Digest256 Digest, int ReferSpecLen)
{
    public static V5RefSpecKey Compute(ReadOnlySpan<float> referSpec, int referSpecLen)
    {
        if (referSpecLen <= 0)
            throw new ArgumentException("referSpecLen must be positive", nameof(referSpecLen));
        int specElems = checked(1025 * referSpecLen);
        if (referSpec.Length < specElems)
            throw new ArgumentException("referSpec too short for 1025 channels", nameof(referSpec));

        Span<byte> hash = stackalloc byte[32];
        SHA256.HashData(MemoryMarshal.AsBytes(referSpec.Slice(0, specElems)), hash);
        return new V5RefSpecKey(V5Digest256.FromBytes(hash), referSpecLen);
    }
}

/// <summary>
/// Compact key identifying a V5 reference spectrogram together with prompt semantic and phone sequences.
/// </summary>
public readonly record struct V5PromptKey(
    V5RefSpecKey RefSpecKey,
    V5Digest256 PromptDigest,
    int PromptSemanticLen,
    int PromptPhonesLen)
{
    public static V5PromptKey Compute(
        ReadOnlySpan<float> referSpec,
        int referSpecLen,
        ReadOnlySpan<long> promptSemantic,
        ReadOnlySpan<long> promptPhones)
    {
        var refKey = V5RefSpecKey.Compute(referSpec, referSpecLen);
        return Compute(refKey, promptSemantic, promptPhones);
    }

    public static V5PromptKey Compute(
        V5RefSpecKey refSpecKey,
        ReadOnlySpan<long> promptSemantic,
        ReadOnlySpan<long> promptPhones)
    {
        int semBytes = checked(promptSemantic.Length * sizeof(long));
        int phBytes = checked(promptPhones.Length * sizeof(long));
        int totalBytes = checked(8 + semBytes + phBytes);
        byte[]? rented = totalBytes > 4096 ? ArrayPool<byte>.Shared.Rent(totalBytes) : null;
        try
        {
            Span<byte> buf = rented != null ? rented.AsSpan(0, totalBytes) : stackalloc byte[totalBytes];
            BinaryPrimitives.WriteInt32LittleEndian(buf[0..4], promptSemantic.Length);
            BinaryPrimitives.WriteInt32LittleEndian(buf[4..8], promptPhones.Length);
            MemoryMarshal.AsBytes(promptSemantic).CopyTo(buf.Slice(8, semBytes));
            MemoryMarshal.AsBytes(promptPhones).CopyTo(buf.Slice(8 + semBytes, phBytes));
            Span<byte> hash = stackalloc byte[32];
            SHA256.HashData(buf, hash);
            return new V5PromptKey(refSpecKey, V5Digest256.FromBytes(hash), promptSemantic.Length, promptPhones.Length);
        }
        finally
        {
            if (rented != null)
                ArrayPool<byte>.Shared.Return(rented);
        }
    }
}

/// <summary>
/// Bounded, thread-safe LRU cache for V5 encp reference style embeddings (<c>ge</c>) and
/// prompt condition features (<c>feaRef</c>), shared by CPU and Vulkan backends.
/// All lock acquisitions are O(1) and never wrap model execution.
/// </summary>
public sealed class V5EncpCache
{
    /// <summary>
    /// Default LRU capacity matching <c>ReferenceCache.DefaultCapacity</c> (4 distinct references).
    /// </summary>
    public const int DefaultCapacity = 4;

    private readonly object _lock = new();
    private readonly LruStore<V5RefSpecKey, float[]> _geCache;
    private readonly LruStore<V5PromptKey, float[]> _feaRefCache;

    public V5EncpCache(int capacity = DefaultCapacity)
    {
        if (capacity < 1)
            throw new ArgumentOutOfRangeException(nameof(capacity), "LRU cache capacity must be at least 1.");
        Capacity = capacity;
        _geCache = new LruStore<V5RefSpecKey, float[]>(capacity);
        _feaRefCache = new LruStore<V5PromptKey, float[]>(capacity);
    }

    public int Capacity { get; }

    public int GeCount
    {
        get { lock (_lock) return _geCache.Count; }
    }

    public int FeaRefCount
    {
        get { lock (_lock) return _feaRefCache.Count; }
    }

    public bool TryGetGe(V5RefSpecKey refKey, out float[]? ge)
    {
        lock (_lock)
            return _geCache.TryGet(refKey, out ge);
    }

    public bool TryGetFeaRef(V5PromptKey promptKey, out float[]? feaRef)
    {
        lock (_lock)
            return _feaRefCache.TryGet(promptKey, out feaRef);
    }

    public void TryGetPrompt(V5PromptKey promptKey, out float[]? ge, out float[]? feaRef)
    {
        lock (_lock)
        {
            _geCache.TryGet(promptKey.RefSpecKey, out ge);
            _feaRefCache.TryGet(promptKey, out feaRef);
        }
    }

    public void SetGe(V5RefSpecKey refKey, float[] ge)
    {
        ArgumentNullException.ThrowIfNull(ge);
        lock (_lock)
            _geCache.Set(refKey, ge);
    }

    public void SetFeaRef(V5PromptKey promptKey, float[] feaRef)
    {
        ArgumentNullException.ThrowIfNull(feaRef);
        lock (_lock)
            _feaRefCache.Set(promptKey, feaRef);
    }

    public void SetPrompt(V5PromptKey promptKey, float[] ge, float[] feaRef)
    {
        ArgumentNullException.ThrowIfNull(ge);
        ArgumentNullException.ThrowIfNull(feaRef);
        lock (_lock)
        {
            _geCache.Set(promptKey.RefSpecKey, ge);
            _feaRefCache.Set(promptKey, feaRef);
        }
    }

    private sealed class LruStore<TKey, TValue> where TKey : notnull
    {
        private readonly int _capacity;
        private readonly Dictionary<TKey, LinkedListNode<(TKey Key, TValue Value)>> _map;
        private readonly LinkedList<(TKey Key, TValue Value)> _lru = new();

        public LruStore(int capacity)
        {
            _capacity = capacity;
            _map = new Dictionary<TKey, LinkedListNode<(TKey Key, TValue Value)>>(capacity);
        }

        public int Count => _map.Count;

        public bool TryGet(TKey key, out TValue? value)
        {
            if (_map.TryGetValue(key, out var node))
            {
                Promote(node);
                value = node.Value.Value;
                return true;
            }
            value = default;
            return false;
        }

        public void Set(TKey key, TValue value)
        {
            if (_map.TryGetValue(key, out var existing))
            {
                existing.Value = (key, value);
                Promote(existing);
                return;
            }

            while (_map.Count >= _capacity && _lru.Last != null)
            {
                var tail = _lru.Last;
                _lru.RemoveLast();
                _map.Remove(tail.Value.Key);
            }

            var node = _lru.AddFirst((key, value));
            _map[key] = node;
        }

        private void Promote(LinkedListNode<(TKey Key, TValue Value)> node)
        {
            if (!ReferenceEquals(node, _lru.First))
            {
                _lru.Remove(node);
                _lru.AddFirst(node);
            }
        }
    }
}

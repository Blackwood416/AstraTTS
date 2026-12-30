using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#if ASTRA_NATIVE_BLAS
using Spreads;
#endif

namespace AstraTTS.Inference;

/// <summary>
/// Matrix multiplication backend for the native CPU kernels.
/// OpenBLAS (via Spreads.BLAS) is optional and only used when the project is built with
/// -p:AstraTTSNativeBlas=true. The default path is a pure-managed AVX2/FMA blocked SGEMM with
/// 6x16 register micro-kernel, packing and L1/L2 cache blocking; it falls back to a
/// Vector&lt;float&gt; loop on platforms without AVX2/FMA (e.g. ARM NEON).
/// </summary>
internal static class NativeBlas
{
    private const int MR = 6;
    private const int NR = 16;
    private const int MC = 120;
    private const int NC = 256;
    private const int KC = 256;
    private const int KCP = 256;

    private static readonly object Gate = new();
    private static int _threads = Math.Max(1, Environment.ProcessorCount);
    private static readonly AsyncLocal<ThreadCapNode?> _threadCap = new();
    private static readonly AsyncLocal<int> _batchWeight = new();
    private static bool _initialized;
#if ASTRA_NATIVE_BLAS
    private static bool _openBlasAvailable = true;
#endif

    private static string ManagedBackendLabel =>
        Avx2.IsSupported && Fma.IsSupported ? "managed AVX2/FMA" : "managed portable";

    private static string ConvBackendLabel =>
        Avx2.IsSupported && Fma.IsSupported ? "AVX2/FMA" : "portable";

    public static string BackendName
    {
        get
        {
#if ASTRA_NATIVE_BLAS
            return _openBlasAvailable ? $"OpenBLAS + {ConvBackendLabel} conv" : ManagedBackendLabel;
#else
            return ManagedBackendLabel;
#endif
        }
    }

    internal static int ConfiguredThreads => Volatile.Read(ref _threads);

    internal static int Threads
    {
        get
        {
            int configured = Volatile.Read(ref _threads);
            var node = _threadCap.Value;
            if (node == null) return configured;

            int batchWeight = _batchWeight.Value;
            if (batchWeight < 1) batchWeight = 1;

            int effective = configured;
            for (var cur = node; cur != null; cur = cur.Parent)
            {
                int cap = cur.GetEffectiveCap(configured, batchWeight);
                if (cap > 0 && cap < effective)
                {
                    effective = cap;
                    if (effective == 1) return 1;
                }
            }
            return effective;
        }
    }

    /// <summary>
    /// Lock-free shared budget cell for dynamic per-lease CPU thread caps.
    /// Readers observe updated <see cref="Divisor"/> values immediately via volatile reads
    /// without acquiring locks in hot SGEMM loops.
    /// </summary>
    internal sealed class ThreadBudgetCell
    {
        private readonly int _maxThreads;
        private int _divisor;

        public ThreadBudgetCell(int maxThreads = 0)
        {
            _maxThreads = maxThreads > 0 ? maxThreads : 0;
        }

        public int Divisor
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Volatile.Read(ref _divisor);
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            set => Volatile.Write(ref _divisor, value > 0 ? value : 0);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int IncrementDivisor()
            => Interlocked.Increment(ref _divisor);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int DecrementDivisor()
        {
            while (true)
            {
                int current = Volatile.Read(ref _divisor);
                if (current <= 0) return 0;
                if (Interlocked.CompareExchange(ref _divisor, current - 1, current) == current)
                    return current - 1;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int GetBudget(int configuredThreads)
            => GetBudget(configuredThreads, 1);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int GetBudget(int configuredThreads, int batchWeight)
        {
            int d = Volatile.Read(ref _divisor);
            if (d <= 0) return 0;
            int maxThreads = _maxThreads > 0 ? Math.Min(configuredThreads, _maxThreads) : configuredThreads;
            int weight = batchWeight > 1 ? batchWeight : 1;
            long scaled = (long)maxThreads * weight / d;
            return (int)Math.Clamp(scaled, 1L, maxThreads);
        }
    }

    internal sealed class ThreadCapNode
    {
        public readonly ThreadCapNode? Parent;
        public readonly int FixedCap;
        private ThreadBudgetCell? _budgetCell;
        // 0 = inactive/disposed, 1 = active, 2 = pending (dormant until activated or disposed)
        private int _state;

        public ThreadCapNode(ThreadCapNode? parent, int fixedCap)
        {
            Parent = parent;
            FixedCap = fixedCap;
            _state = 1;
        }

        public ThreadCapNode(ThreadCapNode? parent, ThreadBudgetCell budgetCell)
        {
            Parent = parent;
            _budgetCell = budgetCell;
            _state = 1;
        }

        public ThreadCapNode(ThreadCapNode? parent)
        {
            Parent = parent;
            _state = 2;
        }

        public bool IsAlive
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Volatile.Read(ref _state) != 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Activate(ThreadBudgetCell cell)
        {
            Volatile.Write(ref _budgetCell, cell);
            Volatile.Write(ref _state, 1);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Deactivate()
        {
            Volatile.Write(ref _state, 0);
            Volatile.Write(ref _budgetCell, null);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int GetEffectiveCap(int configuredThreads, int batchWeight = 1)
        {
            if (Volatile.Read(ref _state) != 1) return 0;
            if (FixedCap > 0) return FixedCap;
            var cell = Volatile.Read(ref _budgetCell);
            return cell != null ? cell.GetBudget(configuredThreads, batchWeight) : 0;
        }
    }

    private static void PruneInactiveHead()
    {
        var cur = _threadCap.Value;
        var pruned = cur;
        while (pruned != null && !pruned.IsAlive)
            pruned = pruned.Parent;
        if (!ReferenceEquals(pruned, cur))
            _threadCap.Value = pruned;
    }

    internal readonly struct ThreadCapScope : IDisposable
    {
        private readonly ThreadCapNode? _node;

        internal ThreadCapScope(ThreadCapNode? node)
        {
            _node = node;
        }

        public void Dispose()
        {
            if (_node != null)
            {
                _node.Deactivate();
                PruneInactiveHead();
            }
        }
    }

    /// <summary>
    /// A dormant thread-cap slot pushed synchronously onto the caller's async execution context
    /// before awaiting a queued or cold-init lease. It has no effect on <see cref="Threads"/>
    /// until <see cref="Activate"/> is called; disposing without activating cleanly removes it.
    /// </summary>
    internal readonly struct DeferredThreadCap : IDisposable
    {
        private readonly ThreadCapNode? _node;

        internal DeferredThreadCap(ThreadCapNode? node)
        {
            _node = node;
        }

        public ThreadCapScope Activate(ThreadBudgetCell budgetCell)
        {
            if (_node == null) return default;
            _node.Activate(budgetCell);
            return new ThreadCapScope(_node);
        }

        public void Dispose()
        {
            if (_node != null)
            {
                _node.Deactivate();
                PruneInactiveHead();
            }
        }
    }

    /// <summary>
    /// Caps <see cref="Threads"/> and SGEMM worker counts for the current async execution context
    /// to at most <paramref name="maxThreads"/> (values &lt;= 0 are a no-op). Nested scopes intersect
    /// (take the minimum) and restore the prior cap on dispose.
    /// </summary>
    internal static ThreadCapScope BeginThreadCap(int maxThreads)
    {
        if (maxThreads <= 0)
            return default;
        var node = new ThreadCapNode(_threadCap.Value, maxThreads);
        _threadCap.Value = node;
        return new ThreadCapScope(node);
    }

    /// <summary>
    /// Enters a dynamic thread cap backed by <paramref name="budgetCell"/> for the current async
    /// execution context. Nested scopes intersect (take the minimum) and restore cleanly on dispose.
    /// </summary>
    internal static ThreadCapScope BeginDynamicThreadCap(ThreadBudgetCell budgetCell)
    {
        if (budgetCell == null) throw new ArgumentNullException(nameof(budgetCell));
        var node = new ThreadCapNode(_threadCap.Value, budgetCell);
        _threadCap.Value = node;
        return new ThreadCapScope(node);
    }

    internal readonly struct BatchWeightScope : IDisposable
    {
        private readonly int _previous;
        private readonly bool _active;

        internal BatchWeightScope(int previous)
        {
            _previous = previous;
            _active = true;
        }

        public void Dispose()
        {
            if (_active)
                _batchWeight.Value = _previous;
        }
    }

    /// <summary>
    /// Scales dynamic <see cref="ThreadBudgetCell"/> budgets for the current async execution
    /// context by <paramref name="batchSize"/> (clamped to configured threads) while preserving
    /// stricter explicit <see cref="BeginThreadCap"/> limits.
    /// </summary>
    internal static BatchWeightScope BeginBatchWeightScope(int batchSize)
    {
        int normalized = batchSize > 1 ? batchSize : 1;
        int previous = _batchWeight.Value;
        if (normalized == 1 && previous <= 1)
            return default;
        _batchWeight.Value = normalized;
        return new BatchWeightScope(previous);
    }

    /// <summary>
    /// Reserves a dormant dynamic thread-cap slot in the current async execution context before
    /// an async boundary so that activating it after an await applies to the caller's continuation.
    /// </summary>
    internal static DeferredThreadCap BeginDeferredThreadCap()
    {
        var node = new ThreadCapNode(_threadCap.Value);
        _threadCap.Value = node;
        return new DeferredThreadCap(node);
    }

    public static void Initialize(int? threads = null)
    {
        lock (Gate)
        {
            if (threads.HasValue) Volatile.Write(ref _threads, Math.Max(1, threads.Value));
            else if (!_initialized) Volatile.Write(ref _threads, Math.Max(1, Environment.ProcessorCount));
#if ASTRA_NATIVE_BLAS
            if (!_initialized)
            {
                try
                {
                    Spreads.Native.BLASSettings.UseMKLIfAvailable = false;
                    BLAS.BlasNumThreads = Volatile.Read(ref _threads);
                }
                catch (Exception ex) when (IsNativeLoadFailure(ex))
                {
                    _openBlasAvailable = false;
                }
            }
#endif
            _initialized = true;
        }
    }

    /// <summary>
    /// Returns the element count of a matrix packed by <see cref="PackWeightB"/> or
    /// <see cref="PackWeightBInto"/>.
    /// </summary>
    public static int PackedWeightBLength(int k, int n)
    {
        if (k < 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (n < 0) throw new ArgumentOutOfRangeException(nameof(n));
        int nPanels = (n + NR - 1) / NR;
        return checked(nPanels * k * NR);
    }

    /// <summary>
    /// Packs a row-major [k, n] weight matrix into the [n/16][k][16] panel layout used by
    /// <see cref="SgemmPackedB"/>.  The packed array has the same element count (rounded up to
    /// a multiple of 16 columns) and can replace the original weight after loading.
    /// </summary>
    public static float[] PackWeightB(float[] w, int k, int n)
    {
        var packed = new float[PackedWeightBLength(k, n)];
        PackWeightBInto(w, k, n, packed, 0);
        return packed;
    }

    /// <summary>
    /// Packs a row-major [k, n] weight matrix directly into <paramref name="destination"/>
    /// starting at <paramref name="destinationOffset"/> in the [n/16][k][16] panel layout
    /// used by <see cref="SgemmPackedB"/>.
    /// </summary>
    public static void PackWeightBInto(float[] w, int k, int n, float[] destination, int destinationOffset)
    {
        int required = PackedWeightBLength(k, n);
        if (destinationOffset < 0 || destination.Length - destinationOffset < required)
            throw new ArgumentException("destination buffer too small for packed weight", nameof(destination));
        int nPanels = (n + NR - 1) / NR;
        for (int jp = 0; jp < nPanels; jp++)
        {
            int c0 = jp * NR;
            int cols = Math.Min(NR, n - c0);
            long dstBase = (long)destinationOffset + (long)jp * k * NR;
            for (int kk = 0; kk < k; kk++)
            {
                long dst = dstBase + (long)kk * NR;
                int src = kk * n + c0;
                int j = 0;
                for (; j < cols; j++) destination[dst + j] = w[src + j];
                for (; j < NR; j++) destination[dst + j] = 0f;
            }
        }
    }

    /// <summary>
    /// Directly transposes and packs one tap of a Conv1d weight tensor shaped
    /// [outChannels, inChannels, kernel] into the [outChannels/16][inChannels][16]
    /// panel layout used by <see cref="SgemmPackedB"/> without allocating a transient
    /// transposed [inChannels, outChannels] buffer.
    /// </summary>
    public static float[] PackConv1dTapWeightB(float[] weight, int outChannels, int inChannels, int kernel, int tap)
    {
        if (kernel <= 0) throw new ArgumentOutOfRangeException(nameof(kernel));
        if ((uint)tap >= (uint)kernel) throw new ArgumentOutOfRangeException(nameof(tap));
        int nPanels = (outChannels + NR - 1) / NR;
        var packed = new float[checked(nPanels * inChannels * NR)];
        for (int jp = 0; jp < nPanels; jp++)
        {
            int o0 = jp * NR;
            int cols = Math.Min(NR, outChannels - o0);
            long dstBase = (long)jp * inChannels * NR;
            for (int c = 0; c < inChannels; c++)
            {
                long dst = dstBase + (long)c * NR;
                int j = 0;
                for (; j < cols; j++)
                    packed[dst + j] = weight[((o0 + j) * inChannels + c) * kernel + tap];
                for (; j < NR; j++)
                    packed[dst + j] = 0f;
            }
        }
        return packed;
    }

    /// <summary>
    /// Directly transposes and packs a ConvTranspose1d weight tensor shaped
    /// [inChannels, outChannels, kernel] (where <paramref name="kernel"/> is a multiple of
    /// <paramref name="stride"/>) into the [totalN/16][inChannels][16] panel layout used by
    /// <see cref="SgemmPackedB"/> without allocating a transient transposed buffer.
    /// </summary>
    public static float[] PackConvTranspose1dWeightB(
        float[] weight, int inChannels, int outChannels, int kernel, int stride, int padding)
    {
        if (inChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inChannels));
        if (outChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outChannels));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (kernel < stride || kernel % stride != 0)
            throw new ArgumentException("kernel must be a positive multiple of stride", nameof(kernel));

        int tapsPerPhase = kernel / stride;
        int totalN = checked(tapsPerPhase * stride * outChannels);
        int nPanels = (totalN + NR - 1) / NR;
        var packed = new float[checked(nPanels * inChannels * NR)];

        Span<int> k0ByPhase = stride <= 64 ? stackalloc int[stride] : new int[stride];
        for (int phase = 0; phase < stride; phase++)
        {
            int r = (phase + padding) % stride;
            k0ByPhase[phase] = r < 0 ? r + stride : r;
        }

        int inChannelStride = checked(outChannels * kernel);
        Span<int> laneOffset = stackalloc int[NR];
        for (int jp = 0; jp < nPanels; jp++)
        {
            int col0 = jp * NR;
            int cols = Math.Min(NR, totalN - col0);
            for (int l = 0; l < cols; l++)
            {
                int col = col0 + l;
                int slot = col / outChannels;
                int o = col - slot * outChannels;
                int j = slot / stride;
                int phase = slot - j * stride;
                int k = k0ByPhase[phase] + j * stride;
                laneOffset[l] = o * kernel + k;
            }

            long dstBase = (long)jp * inChannels * NR;
            for (int c = 0; c < inChannels; c++)
            {
                long dst = dstBase + (long)c * NR;
                int wCBase = c * inChannelStride;
                int l = 0;
                for (; l < cols; l++)
                    packed[dst + l] = weight[wCBase + laneOffset[l]];
                for (; l < NR; l++)
                    packed[dst + l] = 0f;
            }
        }
        return packed;
    }

    /// <summary>
    /// Fused multi-tap time-major packed SGEMM for dilated Conv1d:
    /// Y[t, :] = sum_{tap} X[t + shifts[tap], :] * packedTaps[tap] (zero-padded outside [0, m)).
    /// Keeps each worker's C tile resident in L2 across all taps, eliminates per-tap xTap copies,
    /// and uses a single parallel region instead of one per tap.
    /// </summary>
    public static unsafe void SgemmPackedBTaps(int m, int n, int k, float[] xTM, float[][] packedTaps,
        int[] shifts, float[] yTM, int maxThreads = 0)
    {
        if (m <= 0 || n <= 0 || k <= 0 || packedTaps.Length == 0) return;
        int numTaps = packedTaps.Length;
        if (shifts.Length != numTaps) throw new ArgumentException("shifts length must match packedTaps length");
        int baseThreads = Threads;
        int threads = maxThreads > 0 ? Math.Min(maxThreads, baseThreads) : baseThreads;
        if (!(Avx2.IsSupported && Fma.IsSupported && n >= NR))
        {
            var tmp = ArrayPool<float>.Shared.Rent(checked(m * k));
            try
            {
                int rowBytes = k * sizeof(float);
                for (int tap = 0; tap < numTaps; tap++)
                {
                    int shift = shifts[tap];
                    // Clamp both bounds to [0, m]: for large negative/positive shifts the valid
                    // source range can lie completely outside the destination rows.
                    int tStart = Math.Clamp(-shift, 0, m);
                    int tEnd = Math.Clamp(m - shift, 0, m);
                    int copyCount = Math.Max(0, tEnd - tStart);
                    if (tStart > 0) Array.Clear(tmp, 0, tStart * k);
                    int tailStart = tStart + copyCount;
                    if (tailStart < m) Array.Clear(tmp, tailStart * k, (m - tailStart) * k);
                    if (copyCount > 0)
                    {
                        fixed (float* src = xTM, dst = tmp)
                        {
                            long bytes = (long)copyCount * rowBytes;
                            Buffer.MemoryCopy(src + (long)(tStart + shift) * k, dst + (long)tStart * k, bytes, bytes);
                        }
                    }
                    SgemmPackedB(m, n, k, tmp, k, packedTaps[tap], yTM, n, accumulate: tap > 0, maxThreads: threads);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(tmp);
            }
            return;
        }

        int nPanels = (n + NR - 1) / NR;
        int totalMPanels = (m + MR - 1) / MR;
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        int mBlocks, nBlocks;
        if (threads <= 1) { mBlocks = 1; nBlocks = 1; }
        else (mBlocks, nBlocks) = Choose2DGrid(m, n, totalMPanels, nPanels, threads);

        int totalTasks = mBlocks * nBlocks;
        int maxRowsPerTask = ((totalMPanels + mBlocks - 1) / mBlocks) * MR;
        int mcSub = maxRowsPerTask <= 180 ? maxRowsPerTask : MC;
        int packASize = ((mcSub + MR - 1) / MR) * KCP * MR;

        void RunTask(int task)
        {
            int mb = task / nBlocks;
            int nb = task % nBlocks;
            int p0 = mb * totalMPanels / mBlocks;
            int p1 = (mb + 1) * totalMPanels / mBlocks;
            int rowStart = p0 * MR;
            int rows = Math.Min(m, p1 * MR) - rowStart;
            if (rows <= 0) return;
            int jp0 = nb * nPanels / nBlocks;
            int jp1 = (nb + 1) * nPanels / nBlocks;
            if (jp1 <= jp0) return;

            var pa = _threadPackA;
            if (pa == null || pa.Length < packASize)
            {
                pa = new float[packASize];
                _threadPackA = pa;
            }
            fixed (float* ap = xTM)
            fixed (float* cp = yTM)
            fixed (float* pap = pa)
            {
                for (int rOff = 0; rOff < rows; rOff += mcSub)
                {
                    int subRowStart = rowStart + rOff;
                    int subRows = Math.Min(mcSub, rows - rOff);
                    int mPanels = (subRows + MR - 1) / MR;
                    for (int tap = 0; tap < numTaps; tap++)
                    {
                        int shift = shifts[tap];
                        fixed (float* bp = packedTaps[tap])
                        {
                            for (int pc = 0; pc < k; pc += KCP)
                            {
                                int kc = Math.Min(KCP, k - pc);
                                bool first = tap == 0 && pc == 0;
                                PackAChunkShifted(ap, m, k, subRowStart, subRows, shift, kc, pc, pap);
                                for (int jp = jp0; jp < jp1; jp++)
                                {
                                    int col = jp * NR;
                                    int cols = Math.Min(NR, n - col);
                                    float* pbPanel = bp + (long)jp * k * NR + (long)pc * NR;
                                    for (int ip = 0; ip < mPanels; ip++)
                                    {
                                        int row = subRowStart + ip * MR;
                                        int valid = Math.Min(MR, subRows - ip * MR);
                                        float* paPanel = pap + (long)ip * kc * MR;
                                        float* cTile = cp + (long)row * n + col;
                                        if (valid == MR && cols == NR)
                                            Kernel6x16Packed(kc, paPanel, pbPanel, cTile, n, first);
                                        else
                                            KernelGenericPacked(kc, paPanel, pbPanel, cTile, n, valid, cols, first);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (threads <= 1 || totalTasks == 1)
        {
            for (int t = 0; t < totalTasks; t++) RunTask(t);
        }
        else
        {
            Parallel.For(0, totalTasks, po, RunTask);
        }
    }

    private static unsafe void PackAChunkShifted(float* a, int m, int lda, int rowStart, int rows, int shift, int kb, int pc, float* pa)
    {
        int panels = (rows + MR - 1) / MR;
        for (int p = 0; p < panels; p++)
        {
            int i0 = p * MR;
            int valid = Math.Min(MR, rows - i0);
            float* dst = pa + (long)p * kb * MR;
            int s0 = rowStart + i0 + shift;
            if (valid == MR && s0 >= 0 && s0 + MR <= m)
            {
                float* r0 = a + (long)(s0 + 0) * lda + pc;
                float* r1 = r0 + lda;
                float* r2 = r1 + lda;
                float* r3 = r2 + lda;
                float* r4 = r3 + lda;
                float* r5 = r4 + lda;
                int kk = 0;
                for (; kk + 4 <= kb; kk += 4)
                {
                    var v0 = Sse.LoadVector128(r0 + kk);
                    var v1 = Sse.LoadVector128(r1 + kk);
                    var v2 = Sse.LoadVector128(r2 + kk);
                    var v3 = Sse.LoadVector128(r3 + kk);
                    var v4 = Sse.LoadVector128(r4 + kk);
                    var v5 = Sse.LoadVector128(r5 + kk);

                    var t0 = Sse.UnpackLow(v0, v1);
                    var t1 = Sse.UnpackHigh(v0, v1);
                    var t2 = Sse.UnpackLow(v2, v3);
                    var t3 = Sse.UnpackHigh(v2, v3);
                    var c0 = Sse.Shuffle(t0, t2, 0x44);
                    var c1 = Sse.Shuffle(t0, t2, 0xEE);
                    var c2 = Sse.Shuffle(t1, t3, 0x44);
                    var c3 = Sse.Shuffle(t1, t3, 0xEE);

                    var u0 = Sse.UnpackLow(v4, v5).AsDouble();
                    var u1 = Sse.UnpackHigh(v4, v5).AsDouble();

                    float* d = dst + kk * 6;
                    Sse.Store(d + 0, c0);
                    *(double*)(d + 4) = u0.GetElement(0);
                    Sse.Store(d + 6, c1);
                    *(double*)(d + 10) = u0.GetElement(1);
                    Sse.Store(d + 12, c2);
                    *(double*)(d + 16) = u1.GetElement(0);
                    Sse.Store(d + 18, c3);
                    *(double*)(d + 22) = u1.GetElement(1);
                }
                for (; kk < kb; kk++)
                {
                    float* d = dst + kk * 6;
                    d[0] = r0[kk]; d[1] = r1[kk]; d[2] = r2[kk];
                    d[3] = r3[kk]; d[4] = r4[kk]; d[5] = r5[kk];
                }
            }
            else
            {
                for (int r = 0; r < valid; r++)
                {
                    int sr = s0 + r;
                    if ((uint)sr < (uint)m)
                    {
                        float* src = a + (long)sr * lda + pc;
                        for (int kk = 0; kk < kb; kk++) dst[kk * MR + r] = src[kk];
                    }
                    else
                    {
                        for (int kk = 0; kk < kb; kk++) dst[kk * MR + r] = 0f;
                    }
                }
                for (int r = valid; r < MR; r++)
                    for (int kk = 0; kk < kb; kk++) dst[kk * MR + r] = 0f;
            }
        }
    }

    /// <summary>
    /// Row-major C = A * B (or C += A * B) where B is pre-packed with <see cref="PackWeightB"/>.
    /// Eliminates runtime B packing and uses a single parallel region per call.
    /// </summary>
    public static unsafe void SgemmPackedB(int m, int n, int k, float[] a, int lda, float[] packedB,
        float[] c, int ldc, bool accumulate = false, int maxThreads = 0)
        => SgemmPackedBOffset(m, n, k, a, lda, packedB, c, ldc, accumulate, maxThreads, 0);

    public static unsafe void SgemmPackedBOffset(int m, int n, int k, float[] a, int lda, float[] packedB,
        float[] c, int ldc, bool accumulate, int maxThreads, int aOffset)
    {
        if (m <= 0 || n <= 0 || k <= 0) return;
        int baseThreads = Threads;
        int threads = maxThreads > 0 ? Math.Min(maxThreads, baseThreads) : baseThreads;
        if (Avx2.IsSupported && Fma.IsSupported && n >= NR)
        {
            Avx2SgemmPackedB(m, n, k, a, lda, packedB, c, ldc, accumulate, threads, aOffset);
            return;
        }
        PortableSgemmPackedB(m, n, k, a, lda, packedB, c, ldc, accumulate, threads, aOffset);
    }

    /// <summary>
    /// Portable packed-B SGEMM fallback (ARM64 NEON / non-AVX2 x86). Uses System.Numerics.Vector&lt;float&gt;
    /// across output columns and reuses each B vector across 4 output rows, so macOS/ARM64 CPU inference
    /// does not fall back to a scalar dot-product loop.
    /// </summary>
    private static unsafe void PortableSgemmPackedB(int m, int n, int k, float[] a, int lda, float[] packedB,
        float[] c, int ldc, bool accumulate, int threads, int aOffset)
    {
        int nPanels = (n + NR - 1) / NR;
        int width = Vector<float>.Count;
        int fullBlocks = m / 4;
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        void RunBlock(int block)
        {
            int i0 = block * 4;
            fixed (float* ap = a)
            fixed (float* bp = packedB)
            fixed (float* cp = c)
            {
                float* a0 = ap + aOffset + (long)(i0 + 0) * lda;
                float* a1 = a0 + lda;
                float* a2 = a1 + lda;
                float* a3 = a2 + lda;
                float* c0 = cp + (long)(i0 + 0) * ldc;
                float* c1 = c0 + ldc;
                float* c2 = c1 + ldc;
                float* c3 = c2 + ldc;
                for (int jp = 0; jp < nPanels; jp++)
                {
                    int col = jp * NR;
                    int cols = Math.Min(NR, n - col);
                    float* pbPanel = bp + (long)jp * k * NR;
                    int cvec = 0;
                    if (width == 4)
                    {
                        // Process 8 columns at once with 4 rows: B is read once per 4 rows and
                        // each 32-byte B pair is loaded contiguously (avoids 4x cache-line waste).
                        for (; cvec + 8 <= cols; cvec += 8)
                        {
                            Vector<float> v00, v01, v10, v11, v20, v21, v30, v31;
                            if (accumulate)
                            {
                                v00 = Unsafe.ReadUnaligned<Vector<float>>(c0 + col + cvec);
                                v01 = Unsafe.ReadUnaligned<Vector<float>>(c0 + col + cvec + 4);
                                v10 = Unsafe.ReadUnaligned<Vector<float>>(c1 + col + cvec);
                                v11 = Unsafe.ReadUnaligned<Vector<float>>(c1 + col + cvec + 4);
                                v20 = Unsafe.ReadUnaligned<Vector<float>>(c2 + col + cvec);
                                v21 = Unsafe.ReadUnaligned<Vector<float>>(c2 + col + cvec + 4);
                                v30 = Unsafe.ReadUnaligned<Vector<float>>(c3 + col + cvec);
                                v31 = Unsafe.ReadUnaligned<Vector<float>>(c3 + col + cvec + 4);
                            }
                            else
                            {
                                v00 = v01 = v10 = v11 = v20 = v21 = v30 = v31 = Vector<float>.Zero;
                            }
                            for (int kk = 0; kk < k; kk++)
                            {
                                float* prow = pbPanel + (long)kk * NR + cvec;
                                var b0 = Unsafe.ReadUnaligned<Vector<float>>(prow);
                                var b1 = Unsafe.ReadUnaligned<Vector<float>>(prow + 4);
                                var s0 = new Vector<float>(a0[kk]);
                                var s1 = new Vector<float>(a1[kk]);
                                var s2 = new Vector<float>(a2[kk]);
                                var s3 = new Vector<float>(a3[kk]);
                                v00 = Vector.Add(v00, Vector.Multiply(s0, b0));
                                v01 = Vector.Add(v01, Vector.Multiply(s0, b1));
                                v10 = Vector.Add(v10, Vector.Multiply(s1, b0));
                                v11 = Vector.Add(v11, Vector.Multiply(s1, b1));
                                v20 = Vector.Add(v20, Vector.Multiply(s2, b0));
                                v21 = Vector.Add(v21, Vector.Multiply(s2, b1));
                                v30 = Vector.Add(v30, Vector.Multiply(s3, b0));
                                v31 = Vector.Add(v31, Vector.Multiply(s3, b1));
                            }
                            Unsafe.WriteUnaligned(c0 + col + cvec, v00);
                            Unsafe.WriteUnaligned(c0 + col + cvec + 4, v01);
                            Unsafe.WriteUnaligned(c1 + col + cvec, v10);
                            Unsafe.WriteUnaligned(c1 + col + cvec + 4, v11);
                            Unsafe.WriteUnaligned(c2 + col + cvec, v20);
                            Unsafe.WriteUnaligned(c2 + col + cvec + 4, v21);
                            Unsafe.WriteUnaligned(c3 + col + cvec, v30);
                            Unsafe.WriteUnaligned(c3 + col + cvec + 4, v31);
                        }
                    }
                    else
                    {
                        for (; cvec + width <= cols; cvec += width)
                        {
                            Vector<float> v0, v1, v2, v3;
                            if (accumulate)
                            {
                                v0 = Unsafe.ReadUnaligned<Vector<float>>(c0 + col + cvec);
                                v1 = Unsafe.ReadUnaligned<Vector<float>>(c1 + col + cvec);
                                v2 = Unsafe.ReadUnaligned<Vector<float>>(c2 + col + cvec);
                                v3 = Unsafe.ReadUnaligned<Vector<float>>(c3 + col + cvec);
                            }
                            else
                            {
                                v0 = v1 = v2 = v3 = Vector<float>.Zero;
                            }
                            for (int kk = 0; kk < k; kk++)
                            {
                                var bv = Unsafe.ReadUnaligned<Vector<float>>(pbPanel + (long)kk * NR + cvec);
                                v0 = Vector.Add(v0, Vector.Multiply(new Vector<float>(a0[kk]), bv));
                                v1 = Vector.Add(v1, Vector.Multiply(new Vector<float>(a1[kk]), bv));
                                v2 = Vector.Add(v2, Vector.Multiply(new Vector<float>(a2[kk]), bv));
                                v3 = Vector.Add(v3, Vector.Multiply(new Vector<float>(a3[kk]), bv));
                            }
                            Unsafe.WriteUnaligned(c0 + col + cvec, v0);
                            Unsafe.WriteUnaligned(c1 + col + cvec, v1);
                            Unsafe.WriteUnaligned(c2 + col + cvec, v2);
                            Unsafe.WriteUnaligned(c3 + col + cvec, v3);
                        }
                    }
                    for (; cvec < cols; cvec++)
                    {
                        float* p = pbPanel + cvec;
                        float s0 = accumulate ? c0[col + cvec] : 0f;
                        float s1 = accumulate ? c1[col + cvec] : 0f;
                        float s2 = accumulate ? c2[col + cvec] : 0f;
                        float s3 = accumulate ? c3[col + cvec] : 0f;
                        for (int kk = 0; kk < k; kk++)
                        {
                            float w = p[(long)kk * NR];
                            s0 += a0[kk] * w; s1 += a1[kk] * w; s2 += a2[kk] * w; s3 += a3[kk] * w;
                        }
                        c0[col + cvec] = s0; c1[col + cvec] = s1; c2[col + cvec] = s2; c3[col + cvec] = s3;
                    }
                }
            }
        }

        if (fullBlocks > 0)
        {
            if (threads <= 1 || fullBlocks == 1)
            {
                for (int b = 0; b < fullBlocks; b++) RunBlock(b);
            }
            else
            {
                Parallel.For(0, fullBlocks, po, RunBlock);
            }
        }

        int tailStart = fullBlocks * 4;
        if (tailStart < m)
        {
            void RunTail(int i)
            {
                fixed (float* ap = a)
                fixed (float* bp = packedB)
                fixed (float* cp = c)
                {
                    float* aRow = ap + aOffset + (long)i * lda;
                    float* cRow = cp + (long)i * ldc;
                    for (int jp = 0; jp < nPanels; jp++)
                    {
                        int col = jp * NR;
                        int cols = Math.Min(NR, n - col);
                        float* pbPanel = bp + (long)jp * k * NR;
                        int cvec = 0;
                        if (width == 4)
                        {
                            for (; cvec + 8 <= cols; cvec += 8)
                            {
                                var v0 = accumulate ? Unsafe.ReadUnaligned<Vector<float>>(cRow + col + cvec) : Vector<float>.Zero;
                                var v1 = accumulate ? Unsafe.ReadUnaligned<Vector<float>>(cRow + col + cvec + 4) : Vector<float>.Zero;
                                for (int kk = 0; kk < k; kk++)
                                {
                                    float* prow = pbPanel + (long)kk * NR + cvec;
                                    var s = new Vector<float>(aRow[kk]);
                                    v0 = Vector.Add(v0, Vector.Multiply(s, Unsafe.ReadUnaligned<Vector<float>>(prow)));
                                    v1 = Vector.Add(v1, Vector.Multiply(s, Unsafe.ReadUnaligned<Vector<float>>(prow + 4)));
                                }
                                Unsafe.WriteUnaligned(cRow + col + cvec, v0);
                                Unsafe.WriteUnaligned(cRow + col + cvec + 4, v1);
                            }
                        }
                        else
                        {
                            for (; cvec + width <= cols; cvec += width)
                            {
                                var acc = accumulate
                                    ? Unsafe.ReadUnaligned<Vector<float>>(cRow + col + cvec)
                                    : Vector<float>.Zero;
                                for (int kk = 0; kk < k; kk++)
                                {
                                    var bv = Unsafe.ReadUnaligned<Vector<float>>(pbPanel + (long)kk * NR + cvec);
                                    acc = Vector.Add(acc, Vector.Multiply(new Vector<float>(aRow[kk]), bv));
                                }
                                Unsafe.WriteUnaligned(cRow + col + cvec, acc);
                            }
                        }
                        for (; cvec < cols; cvec++)
                        {
                            float s = accumulate ? cRow[col + cvec] : 0f;
                            float* p = pbPanel + cvec;
                            for (int kk = 0; kk < k; kk++) s += aRow[kk] * p[(long)kk * NR];
                            cRow[col + cvec] = s;
                        }
                    }
                }
            }
            if (threads <= 1)
            {
                for (int i = tailStart; i < m; i++) RunTail(i);
            }
            else
            {
                Parallel.For(tailStart, m, po, RunTail);
            }
        }
    }

    private static unsafe void Avx2SgemmPackedB(int m, int n, int k, float[] a, int lda, float[] packedB,
        float[] c, int ldc, bool accumulate, int threads, int aOffset)
    {
        int nPanels = (n + NR - 1) / NR;
        int totalMPanels = (m + MR - 1) / MR;
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        int envMb = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_SGEMM_MBLOCKS"), out int emb) ? emb : 0;
        int envNb = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_SGEMM_NBLOCKS"), out int enb) ? enb : 0;

        int mBlocks, nBlocks;
        if (threads <= 1)
        {
            mBlocks = 1;
            nBlocks = 1;
        }
        else if (envMb > 0 && envNb > 0 && envMb <= totalMPanels && envNb <= nPanels)
        {
            mBlocks = envMb;
            nBlocks = envNb;
        }
        else
        {
            (mBlocks, nBlocks) = Choose2DGrid(m, n, totalMPanels, nPanels, threads);
        }

        int totalTasks = mBlocks * nBlocks;
        int maxRowsPerTask = ((totalMPanels + mBlocks - 1) / mBlocks) * MR;
        // Avoid splitting a slightly-over-120 row block (e.g. 162 rows in 4x4 on m=632,
        // or 173 rows in 1x16 on m=173) into 120+tail, which re-reads the entire B slice.
        int mcSub = maxRowsPerTask <= 180 ? maxRowsPerTask : MC;
        int packASize = ((mcSub + MR - 1) / MR) * KCP * MR;

        void RunTask(int task)
        {
            int mb = task / nBlocks;
            int nb = task % nBlocks;
            int p0 = mb * totalMPanels / mBlocks;
            int p1 = (mb + 1) * totalMPanels / mBlocks;
            int rowStart = p0 * MR;
            int rows = Math.Min(m, p1 * MR) - rowStart;
            if (rows <= 0) return;
            int jp0 = nb * nPanels / nBlocks;
            int jp1 = (nb + 1) * nPanels / nBlocks;
            if (jp1 <= jp0) return;

            var pa = _threadPackA;
            if (pa == null || pa.Length < packASize)
            {
                pa = new float[packASize];
                _threadPackA = pa;
            }
            fixed (float* ap0 = a)
            fixed (float* bp = packedB)
            fixed (float* cp = c)
            fixed (float* pap = pa)
            {
                float* ap = ap0 + aOffset;
                // Loop order within each disjoint 2D tile:
                // pc (KCP=256) -> ic (MC=120) -> jp -> ip.
                // Each worker already owns a narrow N slice, so packing A once per (pc, ic)
                // avoids redundant PackA work while keeping packed A (<=120 KB) and B panel (16 KB) hot.
                for (int pc = 0; pc < k; pc += KCP)
                {
                    int kc = Math.Min(KCP, k - pc);
                    bool first = pc == 0 && !accumulate;
                    for (int rOff = 0; rOff < rows; rOff += mcSub)
                    {
                        int subRowStart = rowStart + rOff;
                        int subRows = Math.Min(mcSub, rows - rOff);
                        int mPanels = (subRows + MR - 1) / MR;
                        PackAChunk(ap, lda, subRowStart, subRows, kc, pc, pap);
                        for (int jp = jp0; jp < jp1; jp++)
                        {
                            int col = jp * NR;
                            int cols = Math.Min(NR, n - col);
                            float* pbPanel = bp + (long)jp * k * NR + (long)pc * NR;
                            for (int ip = 0; ip < mPanels; ip++)
                            {
                                int row = subRowStart + ip * MR;
                                int valid = Math.Min(MR, subRows - ip * MR);
                                float* paPanel = pap + (long)ip * kc * MR;
                                float* cTile = cp + (long)row * ldc + col;
                                if (valid == MR && cols == NR)
                                    Kernel6x16Packed(kc, paPanel, pbPanel, cTile, ldc, first);
                                else
                                    KernelGenericPacked(kc, paPanel, pbPanel, cTile, ldc, valid, cols, first);
                            }
                        }
                    }
                }
            }
        }

        if (threads <= 1 || totalTasks == 1)
        {
            for (int t = 0; t < totalTasks; t++) RunTask(t);
        }
        else
        {
            Parallel.For(0, totalTasks, po, RunTask);
        }
    }

    private static (int mBlocks, int nBlocks) Choose2DGrid(int m, int n, int totalMPanels, int nPanels, int threads)
    {
        if (totalMPanels == 1)
            return (1, Math.Min(threads, nPanels));
        if (nPanels == 1)
            return (Math.Min(threads, totalMPanels), 1);

        // Minimize total A+B memory/packing traffic across workers:
        // B is read mBlocks times (proportional to mBlocks * n);
        // A is read & packed nBlocks times (weighted 2x for strided PackA cost).
        // Multiply by panel-rounding imbalance so uneven splits are penalized.
        int bestM = Math.Min(threads, totalMPanels);
        int bestN = 1;
        double bestScore = double.MaxValue;
        double idealTotal = (double)totalMPanels * nPanels;

        int maxM = Math.Min(threads, totalMPanels);
        int maxN = Math.Min(threads, nPanels);

        // Prefer exact thread-filling factorizations (e.g. 2x8, 4x4, 1x16 for t=16; 2x9, 3x6 for t=18).
        bool found = false;
        for (int mb = 1; mb <= maxM; mb++)
        {
            if (threads % mb != 0) continue;
            int nb = threads / mb;
            if (nb < 1 || nb > maxN) continue;
            found = true;
            double roundedM = ((totalMPanels + mb - 1) / mb) * mb;
            double roundedN = ((nPanels + nb - 1) / nb) * nb;
            double imbalance = (roundedM * roundedN) / idealTotal;
            double traffic = (double)mb * n + 2.0 * nb * m;
            double score = traffic * imbalance;
            if (score < bestScore)
            {
                bestScore = score;
                bestM = mb;
                bestN = nb;
            }
        }
        if (found) return (bestM, bestN);

        // Fallback when no exact divisor pair fits (e.g. prime thread count or very small matrix).
        int targetTasks = Math.Min(threads * 2, totalMPanels * nPanels);
        for (int mb = 1; mb <= Math.Min(targetTasks, totalMPanels); mb++)
        {
            int nb = Math.Min(nPanels, Math.Max(1, targetTasks / mb));
            if (mb * nb < Math.Min(threads, totalMPanels * nPanels)) continue;
            double roundedM = ((totalMPanels + mb - 1) / mb) * mb;
            double roundedN = ((nPanels + nb - 1) / nb) * nb;
            double imbalance = (roundedM * roundedN) / idealTotal;
            double traffic = (double)mb * n + 2.0 * nb * m;
            double score = traffic * imbalance;
            if (score < bestScore)
            {
                bestScore = score;
                bestM = mb;
                bestN = nb;
            }
        }
        return (bestM, bestN);
    }

    /// <summary>
    /// Row-major C = A * B (or C += A * B when <paramref name="accumulate"/> is true).
    /// A is [m, k] with row stride lda, B is [k, n] with row stride ldb (offset by bOffset),
    /// C is [m, n] with row stride ldc.
    /// </summary>
    public static unsafe void Sgemm(int m, int n, int k, float[] a, int lda, float[] b, int ldb,
        float[] c, int ldc, bool accumulate = false, int bOffset = 0, int maxThreads = 0)
    {
        if (m <= 0 || n <= 0 || k <= 0) return;
        int baseThreads = Threads;
        int threads = maxThreads > 0 ? Math.Min(maxThreads, baseThreads) : baseThreads;
#if ASTRA_NATIVE_BLAS
        if (_openBlasAvailable)
        {
            try
            {
                fixed (float* ap = a)
                fixed (float* bp = b)
                fixed (float* cp = c)
                    BLAS.CBLAS.Sgemm(BLAS.LAYOUT.RowMajor, BLAS.TRANSPOSE.NoTrans, BLAS.TRANSPOSE.NoTrans,
                        m, n, k, 1f, ap, lda, bp + bOffset, ldb, accumulate ? 1f : 0f, cp, ldc);
                return;
            }
            catch (Exception ex) when (IsNativeLoadFailure(ex))
            {
                _openBlasAvailable = false;
            }
        }
#endif
        if (Avx2.IsSupported && Fma.IsSupported && n >= NR)
        {
            Avx2Sgemm(m, n, k, a, lda, b, ldb, c, ldc, accumulate, bOffset, threads);
            return;
        }
        ManagedSgemm(m, n, k, a, lda, b, ldb, c, ldc, accumulate, bOffset, threads);
    }

#if ASTRA_NATIVE_BLAS
    private static bool IsNativeLoadFailure(Exception ex) => ex is DllNotFoundException or
        EntryPointNotFoundException or BadImageFormatException ||
        ex is TypeInitializationException tie && tie.InnerException is not null && IsNativeLoadFailure(tie.InnerException);
#endif

    // ---------------------------------------------------------------------
    // Pure managed AVX2/FMA path
    // ---------------------------------------------------------------------

    [ThreadStatic] private static float[]? _threadPackB;
    [ThreadStatic] private static float[]? _threadPackA;

    private static unsafe void PackAChunk(float* a, int lda, int rowStart, int rows, int kb, int pc, float* pa)
    {
        int panels = (rows + MR - 1) / MR;
        for (int p = 0; p < panels; p++)
        {
            int i0 = p * MR;
            int valid = Math.Min(MR, rows - i0);
            float* dst = pa + (long)p * kb * MR;
            if (valid == MR)
            {
                float* r0 = a + (long)(rowStart + i0 + 0) * lda + pc;
                float* r1 = a + (long)(rowStart + i0 + 1) * lda + pc;
                float* r2 = a + (long)(rowStart + i0 + 2) * lda + pc;
                float* r3 = a + (long)(rowStart + i0 + 3) * lda + pc;
                float* r4 = a + (long)(rowStart + i0 + 4) * lda + pc;
                float* r5 = a + (long)(rowStart + i0 + 5) * lda + pc;
                int kk = 0;
                for (; kk + 4 <= kb; kk += 4)
                {
                    var v0 = Sse.LoadVector128(r0 + kk);
                    var v1 = Sse.LoadVector128(r1 + kk);
                    var v2 = Sse.LoadVector128(r2 + kk);
                    var v3 = Sse.LoadVector128(r3 + kk);
                    var v4 = Sse.LoadVector128(r4 + kk);
                    var v5 = Sse.LoadVector128(r5 + kk);

                    var t0 = Sse.UnpackLow(v0, v1);
                    var t1 = Sse.UnpackHigh(v0, v1);
                    var t2 = Sse.UnpackLow(v2, v3);
                    var t3 = Sse.UnpackHigh(v2, v3);
                    var c0 = Sse.Shuffle(t0, t2, 0x44);
                    var c1 = Sse.Shuffle(t0, t2, 0xEE);
                    var c2 = Sse.Shuffle(t1, t3, 0x44);
                    var c3 = Sse.Shuffle(t1, t3, 0xEE);

                    var u0 = Sse.UnpackLow(v4, v5).AsDouble();
                    var u1 = Sse.UnpackHigh(v4, v5).AsDouble();

                    float* d = dst + kk * 6;
                    Sse.Store(d + 0, c0);
                    *(double*)(d + 4) = u0.GetElement(0);
                    Sse.Store(d + 6, c1);
                    *(double*)(d + 10) = u0.GetElement(1);
                    Sse.Store(d + 12, c2);
                    *(double*)(d + 16) = u1.GetElement(0);
                    Sse.Store(d + 18, c3);
                    *(double*)(d + 22) = u1.GetElement(1);
                }
                for (; kk < kb; kk++)
                {
                    float* d = dst + kk * 6;
                    d[0] = r0[kk]; d[1] = r1[kk]; d[2] = r2[kk];
                    d[3] = r3[kk]; d[4] = r4[kk]; d[5] = r5[kk];
                }
            }
            else
            {
                for (int r = 0; r < valid; r++)
                {
                    float* src = a + (long)(rowStart + i0 + r) * lda + pc;
                    for (int kk = 0; kk < kb; kk++) dst[kk * MR + r] = src[kk];
                }
                for (int r = valid; r < MR; r++)
                    for (int kk = 0; kk < kb; kk++) dst[kk * MR + r] = 0f;
            }
        }
    }

    private static unsafe void Avx2Sgemm(int m, int n, int k, float[] a, int lda, float[] b, int ldb,
        float[] c, int ldc, bool accumulate, int bOffset, int threads)
    {
        int mPad = ((m + MR - 1) / MR) * MR;
        int nPad = ((n + NR - 1) / NR) * NR;
        int mc = MC;
        int nc = NC;
        int mBlocks = (m + MC - 1) / MC;
        if (mBlocks < threads && m > MR)
        {
            int maxPanels = (m + MR - 1) / MR;
            int target = Math.Min(threads, maxPanels);
            int candidate = ((m + target - 1) / target + MR - 1) / MR * MR;
            if (candidate < mc) mc = Math.Max(MR, candidate);
            mBlocks = (m + mc - 1) / mc;
        }
        int nBlocks = (n + NC - 1) / NC;
        // Shrink NC panels when there are too few of them to feed all workers; both the
        // parallel-N and parallel-M branches then get a much better thread utilization.
        if (nBlocks < threads && n > NR)
        {
            int target = Math.Min(threads, (n + NR - 1) / NR);
            int candidate = ((n + target - 1) / target + NR - 1) / NR * NR;
            if (candidate < nc) nc = Math.Max(NR, candidate);
            nBlocks = (n + nc - 1) / nc;
        }
        bool parallelN = nBlocks > mBlocks;
        int kbMax = Math.Min(KC, k);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        float[]? sharedA = null;
        float[]? sharedB = null;
        try
        {
            if (parallelN)
                sharedA = ArrayPool<float>.Shared.Rent(mPad * kbMax);
            else
                sharedB = ArrayPool<float>.Shared.Rent(nPad * kbMax);

            for (int pc = 0; pc < k; pc += KC)
            {
                int kb = Math.Min(KC, k - pc);
                bool first = pc == 0 && !accumulate;
                if (parallelN)
                {
                    fixed (float* ap = a)
                    fixed (float* pa = sharedA)
                        PackA(ap, lda, m, kb, pc, pa);

                    void ProcessJ(int jb)
                    {
                        int j0 = jb * nc;
                        int ncols = Math.Min(nc, n - j0);
                        int bSize = nc * kb;
                        var tb = _threadPackB;
                        if (tb == null || tb.Length < bSize)
                        {
                            tb = new float[bSize];
                            _threadPackB = tb;
                        }
                        fixed (float* bp = b)
                        fixed (float* cp = c)
                        fixed (float* pb = tb)
                        fixed (float* pa = sharedA)
                        {
                            PackB(bp + bOffset, ldb, kb, n, pc, j0, ncols, pb);
                            ComputePackedA(m, j0, ncols, kb, pa, pb, cp, ldc, first);
                        }
                    }
                    if (threads <= 1)
                    {
                        for (int jb = 0; jb < nBlocks; jb++) ProcessJ(jb);
                    }
                    else
                    {
                        Parallel.For(0, nBlocks, po, ProcessJ);
                    }
                }
                else
                {
                    int nPanels = (n + NR - 1) / NR;
                    void PackOne(int panel)
                    {
                        int c0 = panel * NR;
                        int cols = Math.Min(NR, n - c0);
                        fixed (float* bp = b)
                        fixed (float* pb = sharedB)
                            PackBPanel(bp + bOffset, ldb, kb, n, pc, c0, cols, pb + (long)panel * kb * NR);
                    }
                    if (threads <= 1 || nPanels < 2)
                    {
                        for (int p = 0; p < nPanels; p++) PackOne(p);
                    }
                    else
                    {
                        Parallel.For(0, nPanels, po, PackOne);
                    }

                    void ProcessI(int ib)
                    {
                        int i0 = ib * mc;
                        int rows = Math.Min(mc, m - i0);
                        fixed (float* ap = a)
                        fixed (float* cp = c)
                        fixed (float* pb = sharedB)
                            ComputeDirectA(ap, lda, pc, i0, rows, n, kb, pb, cp, ldc, first);
                    }
                    if (threads <= 1)
                    {
                        for (int ib = 0; ib < mBlocks; ib++) ProcessI(ib);
                    }
                    else
                    {
                        Parallel.For(0, mBlocks, po, ProcessI);
                    }
                }
            }
        }
        finally
        {
            if (sharedA != null) ArrayPool<float>.Shared.Return(sharedA);
            if (sharedB != null) ArrayPool<float>.Shared.Return(sharedB);
        }
    }

    private static unsafe void PackA(float* a, int lda, int m, int kb, int pc, float* pa)
        => PackAChunk(a, lda, 0, m, kb, pc, pa);

    private static unsafe void PackB(float* b, int ldb, int kb, int n, int pc, int j0, int ncols, float* pb)
    {
        int panels = (ncols + NR - 1) / NR;
        for (int p = 0; p < panels; p++)
        {
            int c0 = j0 + p * NR;
            int cols = Math.Min(NR, j0 + ncols - c0);
            PackBPanel(b, ldb, kb, n, pc, c0, cols, pb + (long)p * kb * NR);
        }
    }

    private static unsafe void PackBPanel(float* b, int ldb, int kb, int n, int pc, int c0, int cols, float* dst)
    {
        for (int kk = 0; kk < kb; kk++)
        {
            float* src = b + (long)(pc + kk) * ldb + c0;
            int j = 0;
            for (; j < cols; j++) dst[kk * NR + j] = src[j];
            for (; j < NR; j++) dst[kk * NR + j] = 0;
        }
    }

    private static unsafe void ComputePackedA(int m, int j0, int ncols, int kb, float* pa, float* pb,
        float* c, int ldc, bool first)
    {
        int mPanels = (m + MR - 1) / MR;
        int nPanels = (ncols + NR - 1) / NR;
        for (int jp = 0; jp < nPanels; jp++)
        {
            int col = j0 + jp * NR;
            int cols = Math.Min(NR, j0 + ncols - col);
            float* pbPanel = pb + (long)jp * kb * NR;
            for (int ip = 0; ip < mPanels; ip++)
            {
                int row = ip * MR;
                int rows = Math.Min(MR, m - row);
                float* paPanel = pa + (long)ip * kb * MR;
                float* cTile = c + (long)row * ldc + col;
                if (rows == MR && cols == NR)
                    Kernel6x16Packed(kb, paPanel, pbPanel, cTile, ldc, first);
                else
                    KernelGenericPacked(kb, paPanel, pbPanel, cTile, ldc, rows, cols, first);
            }
        }
    }

    private static unsafe void ComputeDirectA(float* a, int lda, int pc, int i0, int rows, int n, int kb,
        float* pb, float* c, int ldc, bool first)
    {
        int mPanels = (rows + MR - 1) / MR;
        int nPanels = (n + NR - 1) / NR;
        // Keep each 16-column B panel (kb * 16 floats, <= 16 KB) resident in L1 while
        // walking all row panels of this block; the old ip-outer order re-read the whole
        // packed B from L3 once per row panel.
        for (int jp = 0; jp < nPanels; jp++)
        {
            int col = jp * NR;
            int cols = Math.Min(NR, n - col);
            float* pbPanel = pb + (long)jp * kb * NR;
            for (int ip = 0; ip < mPanels; ip++)
            {
                int localRow = ip * MR;
                int row = i0 + localRow;
                int validRows = Math.Min(MR, rows - localRow);
                float* aRow = a + (long)row * lda + pc;
                float* cTile = c + (long)row * ldc + col;
                if (validRows == MR && cols == NR)
                    Kernel6x16DirectA(kb, aRow, lda, pbPanel, cTile, ldc, first);
                else
                    KernelGenericDirectA(kb, aRow, lda, pbPanel, cTile, ldc, validRows, cols, first);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Kernel6x16Packed(int kc, float* pa, float* pb, float* c, int ldc, bool first)
    {
        Vector256<float> c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
        if (first)
        {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = Vector256<float>.Zero;
        }
        else
        {
            c00 = Avx.LoadVector256(c);
            c01 = Avx.LoadVector256(c + 8);
            c10 = Avx.LoadVector256(c + ldc);
            c11 = Avx.LoadVector256(c + ldc + 8);
            c20 = Avx.LoadVector256(c + 2 * ldc);
            c21 = Avx.LoadVector256(c + 2 * ldc + 8);
            c30 = Avx.LoadVector256(c + 3 * ldc);
            c31 = Avx.LoadVector256(c + 3 * ldc + 8);
            c40 = Avx.LoadVector256(c + 4 * ldc);
            c41 = Avx.LoadVector256(c + 4 * ldc + 8);
            c50 = Avx.LoadVector256(c + 5 * ldc);
            c51 = Avx.LoadVector256(c + 5 * ldc + 8);
        }
        int p = 0;
        for (; p + 2 <= kc; p += 2)
        {
            Sse.Prefetch0(pb + 64);
            var b0 = Avx.LoadVector256(pb);
            var b1 = Avx.LoadVector256(pb + 8);
            var a0 = Avx.BroadcastScalarToVector256(pa + 0);
            var a1 = Avx.BroadcastScalarToVector256(pa + 1);
            c00 = Fma.MultiplyAdd(a0, b0, c00);
            c01 = Fma.MultiplyAdd(a0, b1, c01);
            c10 = Fma.MultiplyAdd(a1, b0, c10);
            c11 = Fma.MultiplyAdd(a1, b1, c11);
            a0 = Avx.BroadcastScalarToVector256(pa + 2);
            a1 = Avx.BroadcastScalarToVector256(pa + 3);
            c20 = Fma.MultiplyAdd(a0, b0, c20);
            c21 = Fma.MultiplyAdd(a0, b1, c21);
            c30 = Fma.MultiplyAdd(a1, b0, c30);
            c31 = Fma.MultiplyAdd(a1, b1, c31);
            a0 = Avx.BroadcastScalarToVector256(pa + 4);
            a1 = Avx.BroadcastScalarToVector256(pa + 5);
            c40 = Fma.MultiplyAdd(a0, b0, c40);
            c41 = Fma.MultiplyAdd(a0, b1, c41);
            c50 = Fma.MultiplyAdd(a1, b0, c50);
            c51 = Fma.MultiplyAdd(a1, b1, c51);

            b0 = Avx.LoadVector256(pb + 16);
            b1 = Avx.LoadVector256(pb + 24);
            a0 = Avx.BroadcastScalarToVector256(pa + 6);
            a1 = Avx.BroadcastScalarToVector256(pa + 7);
            c00 = Fma.MultiplyAdd(a0, b0, c00);
            c01 = Fma.MultiplyAdd(a0, b1, c01);
            c10 = Fma.MultiplyAdd(a1, b0, c10);
            c11 = Fma.MultiplyAdd(a1, b1, c11);
            a0 = Avx.BroadcastScalarToVector256(pa + 8);
            a1 = Avx.BroadcastScalarToVector256(pa + 9);
            c20 = Fma.MultiplyAdd(a0, b0, c20);
            c21 = Fma.MultiplyAdd(a0, b1, c21);
            c30 = Fma.MultiplyAdd(a1, b0, c30);
            c31 = Fma.MultiplyAdd(a1, b1, c31);
            a0 = Avx.BroadcastScalarToVector256(pa + 10);
            a1 = Avx.BroadcastScalarToVector256(pa + 11);
            c40 = Fma.MultiplyAdd(a0, b0, c40);
            c41 = Fma.MultiplyAdd(a0, b1, c41);
            c50 = Fma.MultiplyAdd(a1, b0, c50);
            c51 = Fma.MultiplyAdd(a1, b1, c51);
            pa += 12;
            pb += 32;
        }
        for (; p < kc; p++)
        {
            var b0 = Avx.LoadVector256(pb);
            var b1 = Avx.LoadVector256(pb + 8);
            var a0 = Avx.BroadcastScalarToVector256(pa + 0);
            var a1 = Avx.BroadcastScalarToVector256(pa + 1);
            c00 = Fma.MultiplyAdd(a0, b0, c00);
            c01 = Fma.MultiplyAdd(a0, b1, c01);
            c10 = Fma.MultiplyAdd(a1, b0, c10);
            c11 = Fma.MultiplyAdd(a1, b1, c11);
            a0 = Avx.BroadcastScalarToVector256(pa + 2);
            a1 = Avx.BroadcastScalarToVector256(pa + 3);
            c20 = Fma.MultiplyAdd(a0, b0, c20);
            c21 = Fma.MultiplyAdd(a0, b1, c21);
            c30 = Fma.MultiplyAdd(a1, b0, c30);
            c31 = Fma.MultiplyAdd(a1, b1, c31);
            a0 = Avx.BroadcastScalarToVector256(pa + 4);
            a1 = Avx.BroadcastScalarToVector256(pa + 5);
            c40 = Fma.MultiplyAdd(a0, b0, c40);
            c41 = Fma.MultiplyAdd(a0, b1, c41);
            c50 = Fma.MultiplyAdd(a1, b0, c50);
            c51 = Fma.MultiplyAdd(a1, b1, c51);
            pa += 6;
            pb += 16;
        }
        Avx.Store(c, c00);
        Avx.Store(c + 8, c01);
        Avx.Store(c + ldc, c10);
        Avx.Store(c + ldc + 8, c11);
        Avx.Store(c + 2 * ldc, c20);
        Avx.Store(c + 2 * ldc + 8, c21);
        Avx.Store(c + 3 * ldc, c30);
        Avx.Store(c + 3 * ldc + 8, c31);
        Avx.Store(c + 4 * ldc, c40);
        Avx.Store(c + 4 * ldc + 8, c41);
        Avx.Store(c + 5 * ldc, c50);
        Avx.Store(c + 5 * ldc + 8, c51);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Kernel6x16DirectA(int kc, float* a, int lda, float* pb, float* c, int ldc, bool first)
    {
        Vector256<float> c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
        if (first)
        {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = Vector256<float>.Zero;
        }
        else
        {
            c00 = Avx.LoadVector256(c);
            c01 = Avx.LoadVector256(c + 8);
            c10 = Avx.LoadVector256(c + ldc);
            c11 = Avx.LoadVector256(c + ldc + 8);
            c20 = Avx.LoadVector256(c + 2 * ldc);
            c21 = Avx.LoadVector256(c + 2 * ldc + 8);
            c30 = Avx.LoadVector256(c + 3 * ldc);
            c31 = Avx.LoadVector256(c + 3 * ldc + 8);
            c40 = Avx.LoadVector256(c + 4 * ldc);
            c41 = Avx.LoadVector256(c + 4 * ldc + 8);
            c50 = Avx.LoadVector256(c + 5 * ldc);
            c51 = Avx.LoadVector256(c + 5 * ldc + 8);
        }
        float* a0p = a;
        float* a1p = a + lda;
        float* a2p = a + 2 * lda;
        float* a3p = a + 3 * lda;
        float* a4p = a + 4 * lda;
        float* a5p = a + 5 * lda;
        for (int p = 0; p < kc; p++)
        {
            var b0 = Avx.LoadVector256(pb);
            var b1 = Avx.LoadVector256(pb + 8);
            var a0 = Avx.BroadcastScalarToVector256(a0p + p);
            var a1 = Avx.BroadcastScalarToVector256(a1p + p);
            c00 = Fma.MultiplyAdd(a0, b0, c00);
            c01 = Fma.MultiplyAdd(a0, b1, c01);
            c10 = Fma.MultiplyAdd(a1, b0, c10);
            c11 = Fma.MultiplyAdd(a1, b1, c11);
            a0 = Avx.BroadcastScalarToVector256(a2p + p);
            a1 = Avx.BroadcastScalarToVector256(a3p + p);
            c20 = Fma.MultiplyAdd(a0, b0, c20);
            c21 = Fma.MultiplyAdd(a0, b1, c21);
            c30 = Fma.MultiplyAdd(a1, b0, c30);
            c31 = Fma.MultiplyAdd(a1, b1, c31);
            a0 = Avx.BroadcastScalarToVector256(a4p + p);
            a1 = Avx.BroadcastScalarToVector256(a5p + p);
            c40 = Fma.MultiplyAdd(a0, b0, c40);
            c41 = Fma.MultiplyAdd(a0, b1, c41);
            c50 = Fma.MultiplyAdd(a1, b0, c50);
            c51 = Fma.MultiplyAdd(a1, b1, c51);
            pb += 16;
        }
        Avx.Store(c, c00);
        Avx.Store(c + 8, c01);
        Avx.Store(c + ldc, c10);
        Avx.Store(c + ldc + 8, c11);
        Avx.Store(c + 2 * ldc, c20);
        Avx.Store(c + 2 * ldc + 8, c21);
        Avx.Store(c + 3 * ldc, c30);
        Avx.Store(c + 3 * ldc + 8, c31);
        Avx.Store(c + 4 * ldc, c40);
        Avx.Store(c + 4 * ldc + 8, c41);
        Avx.Store(c + 5 * ldc, c50);
        Avx.Store(c + 5 * ldc + 8, c51);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void KernelGenericPacked(int kc, float* pa, float* pb, float* c, int ldc,
        int rows, int cols, bool first)
    {
        if (cols == NR)
        {
            // Process all tail rows (1..5) in a single pass over pb so weights are never re-read
            // from DRAM/L3 once per row (huge win for small-M shapes like BERT seq=9/10/16/32).
            float* pbP = pb;
            float* paP = pa;
            switch (rows)
            {
                case 1:
                {
                    var c00 = first ? Vector256<float>.Zero : Avx.LoadVector256(c);
                    var c01 = first ? Vector256<float>.Zero : Avx.LoadVector256(c + 8);
                    for (int p = 0; p < kc; p++, paP += MR, pbP += NR)
                    {
                        var a0 = Avx.BroadcastScalarToVector256(paP);
                        c00 = Fma.MultiplyAdd(a0, Avx.LoadVector256(pbP), c00);
                        c01 = Fma.MultiplyAdd(a0, Avx.LoadVector256(pbP + 8), c01);
                    }
                    Avx.Store(c, c00); Avx.Store(c + 8, c01);
                    return;
                }
                case 2:
                {
                    float* r1 = c + ldc;
                    var c00 = first ? Vector256<float>.Zero : Avx.LoadVector256(c);
                    var c01 = first ? Vector256<float>.Zero : Avx.LoadVector256(c + 8);
                    var c10 = first ? Vector256<float>.Zero : Avx.LoadVector256(r1);
                    var c11 = first ? Vector256<float>.Zero : Avx.LoadVector256(r1 + 8);
                    for (int p = 0; p < kc; p++, paP += MR, pbP += NR)
                    {
                        var b0 = Avx.LoadVector256(pbP);
                        var b1 = Avx.LoadVector256(pbP + 8);
                        var a0 = Avx.BroadcastScalarToVector256(paP + 0);
                        var a1 = Avx.BroadcastScalarToVector256(paP + 1);
                        c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);
                        c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);
                    }
                    Avx.Store(c, c00); Avx.Store(c + 8, c01);
                    Avx.Store(r1, c10); Avx.Store(r1 + 8, c11);
                    return;
                }
                case 3:
                {
                    float* r1 = c + ldc;
                    float* r2 = r1 + ldc;
                    var c00 = first ? Vector256<float>.Zero : Avx.LoadVector256(c);
                    var c01 = first ? Vector256<float>.Zero : Avx.LoadVector256(c + 8);
                    var c10 = first ? Vector256<float>.Zero : Avx.LoadVector256(r1);
                    var c11 = first ? Vector256<float>.Zero : Avx.LoadVector256(r1 + 8);
                    var c20 = first ? Vector256<float>.Zero : Avx.LoadVector256(r2);
                    var c21 = first ? Vector256<float>.Zero : Avx.LoadVector256(r2 + 8);
                    for (int p = 0; p < kc; p++, paP += MR, pbP += NR)
                    {
                        var b0 = Avx.LoadVector256(pbP);
                        var b1 = Avx.LoadVector256(pbP + 8);
                        var a0 = Avx.BroadcastScalarToVector256(paP + 0);
                        var a1 = Avx.BroadcastScalarToVector256(paP + 1);
                        c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);
                        c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);
                        a0 = Avx.BroadcastScalarToVector256(paP + 2);
                        c20 = Fma.MultiplyAdd(a0, b0, c20); c21 = Fma.MultiplyAdd(a0, b1, c21);
                    }
                    Avx.Store(c, c00); Avx.Store(c + 8, c01);
                    Avx.Store(r1, c10); Avx.Store(r1 + 8, c11);
                    Avx.Store(r2, c20); Avx.Store(r2 + 8, c21);
                    return;
                }
                case 4:
                {
                    float* r1 = c + ldc;
                    float* r2 = r1 + ldc;
                    float* r3 = r2 + ldc;
                    var c00 = first ? Vector256<float>.Zero : Avx.LoadVector256(c);
                    var c01 = first ? Vector256<float>.Zero : Avx.LoadVector256(c + 8);
                    var c10 = first ? Vector256<float>.Zero : Avx.LoadVector256(r1);
                    var c11 = first ? Vector256<float>.Zero : Avx.LoadVector256(r1 + 8);
                    var c20 = first ? Vector256<float>.Zero : Avx.LoadVector256(r2);
                    var c21 = first ? Vector256<float>.Zero : Avx.LoadVector256(r2 + 8);
                    var c30 = first ? Vector256<float>.Zero : Avx.LoadVector256(r3);
                    var c31 = first ? Vector256<float>.Zero : Avx.LoadVector256(r3 + 8);
                    for (int p = 0; p < kc; p++, paP += MR, pbP += NR)
                    {
                        var b0 = Avx.LoadVector256(pbP);
                        var b1 = Avx.LoadVector256(pbP + 8);
                        var a0 = Avx.BroadcastScalarToVector256(paP + 0);
                        var a1 = Avx.BroadcastScalarToVector256(paP + 1);
                        c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);
                        c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);
                        a0 = Avx.BroadcastScalarToVector256(paP + 2);
                        a1 = Avx.BroadcastScalarToVector256(paP + 3);
                        c20 = Fma.MultiplyAdd(a0, b0, c20); c21 = Fma.MultiplyAdd(a0, b1, c21);
                        c30 = Fma.MultiplyAdd(a1, b0, c30); c31 = Fma.MultiplyAdd(a1, b1, c31);
                    }
                    Avx.Store(c, c00); Avx.Store(c + 8, c01);
                    Avx.Store(r1, c10); Avx.Store(r1 + 8, c11);
                    Avx.Store(r2, c20); Avx.Store(r2 + 8, c21);
                    Avx.Store(r3, c30); Avx.Store(r3 + 8, c31);
                    return;
                }
                case 5:
                {
                    float* r1 = c + ldc;
                    float* r2 = r1 + ldc;
                    float* r3 = r2 + ldc;
                    float* r4 = r3 + ldc;
                    var c00 = first ? Vector256<float>.Zero : Avx.LoadVector256(c);
                    var c01 = first ? Vector256<float>.Zero : Avx.LoadVector256(c + 8);
                    var c10 = first ? Vector256<float>.Zero : Avx.LoadVector256(r1);
                    var c11 = first ? Vector256<float>.Zero : Avx.LoadVector256(r1 + 8);
                    var c20 = first ? Vector256<float>.Zero : Avx.LoadVector256(r2);
                    var c21 = first ? Vector256<float>.Zero : Avx.LoadVector256(r2 + 8);
                    var c30 = first ? Vector256<float>.Zero : Avx.LoadVector256(r3);
                    var c31 = first ? Vector256<float>.Zero : Avx.LoadVector256(r3 + 8);
                    var c40 = first ? Vector256<float>.Zero : Avx.LoadVector256(r4);
                    var c41 = first ? Vector256<float>.Zero : Avx.LoadVector256(r4 + 8);
                    for (int p = 0; p < kc; p++, paP += MR, pbP += NR)
                    {
                        var b0 = Avx.LoadVector256(pbP);
                        var b1 = Avx.LoadVector256(pbP + 8);
                        var a0 = Avx.BroadcastScalarToVector256(paP + 0);
                        var a1 = Avx.BroadcastScalarToVector256(paP + 1);
                        c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);
                        c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);
                        a0 = Avx.BroadcastScalarToVector256(paP + 2);
                        a1 = Avx.BroadcastScalarToVector256(paP + 3);
                        c20 = Fma.MultiplyAdd(a0, b0, c20); c21 = Fma.MultiplyAdd(a0, b1, c21);
                        c30 = Fma.MultiplyAdd(a1, b0, c30); c31 = Fma.MultiplyAdd(a1, b1, c31);
                        a0 = Avx.BroadcastScalarToVector256(paP + 4);
                        c40 = Fma.MultiplyAdd(a0, b0, c40); c41 = Fma.MultiplyAdd(a0, b1, c41);
                    }
                    Avx.Store(c, c00); Avx.Store(c + 8, c01);
                    Avx.Store(r1, c10); Avx.Store(r1 + 8, c11);
                    Avx.Store(r2, c20); Avx.Store(r2 + 8, c21);
                    Avx.Store(r3, c30); Avx.Store(r3 + 8, c31);
                    Avx.Store(r4, c40); Avx.Store(r4 + 8, c41);
                    return;
                }
            }
        }
        Span<float> acc = stackalloc float[MR * NR];
        acc.Clear();
        if (!first)
        {
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < cols; j++)
                    acc[r * NR + j] = c[(long)r * ldc + j];
        }
        for (int p = 0; p < kc; p++)
        {
            float* bRow = pb + p * NR;
            for (int r = 0; r < rows; r++)
            {
                float av = pa[p * MR + r];
                for (int j = 0; j < cols; j++) acc[r * NR + j] += av * bRow[j];
            }
        }
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++)
                c[(long)r * ldc + j] = acc[r * NR + j];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void KernelGenericDirectA(int kc, float* a, int lda, float* pb, float* c, int ldc,
        int rows, int cols, bool first)
    {
        if (cols == NR)
        {
            for (int r = 0; r < rows; r++)
            {
                float* cRow = c + (long)r * ldc;
                float* aRow = a + (long)r * lda;
                var c0 = first ? Vector256<float>.Zero : Avx.LoadVector256(cRow);
                var c1 = first ? Vector256<float>.Zero : Avx.LoadVector256(cRow + 8);
                float* pbP = pb;
                for (int p = 0; p < kc; p++)
                {
                    var av = Avx.BroadcastScalarToVector256(aRow + p);
                    c0 = Fma.MultiplyAdd(av, Avx.LoadVector256(pbP), c0);
                    c1 = Fma.MultiplyAdd(av, Avx.LoadVector256(pbP + 8), c1);
                    pbP += NR;
                }
                Avx.Store(cRow, c0);
                Avx.Store(cRow + 8, c1);
            }
            return;
        }
        Span<float> acc = stackalloc float[MR * NR];
        acc.Clear();
        if (!first)
        {
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < cols; j++)
                    acc[r * NR + j] = c[(long)r * ldc + j];
        }
        for (int p = 0; p < kc; p++)
        {
            float* bRow = pb + p * NR;
            for (int r = 0; r < rows; r++)
            {
                float av = a[(long)r * lda + p];
                for (int j = 0; j < cols; j++) acc[r * NR + j] += av * bRow[j];
            }
        }
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++)
                c[(long)r * ldc + j] = acc[r * NR + j];
    }

    // ---------------------------------------------------------------------
    // Portable fallback (no AVX2/FMA, e.g. ARM NEON via Vector<float>)
    // ---------------------------------------------------------------------

    private static unsafe void ManagedSgemm(int m, int n, int k, float[] a, int lda, float[] b, int ldb,
        float[] c, int ldc, bool accumulate, int bOffset, int threads)
    {
        if (!accumulate)
        {
            if (ldc == n) Array.Clear(c, 0, checked(m * n));
            else for (int i = 0; i < m; i++) Array.Clear(c, i * ldc, n);
        }
        int width = Vector<float>.Count;
        int vectorN = n / width * width;
        void ProcessRow(int i)
        {
            fixed (float* ap = a)
            fixed (float* bp = b)
            fixed (float* cp = c)
            {
                float* bBase = bp + bOffset;
                float* cRow = cp + (long)i * ldc;
                float* aRow = ap + (long)i * lda;
                for (int r = 0; r < k; r++)
                {
                    float aValue = aRow[r];
                    var av = new Vector<float>(aValue);
                    float* bRow = bBase + (long)r * ldb;
                    int j = 0;
                    for (; j < vectorN; j += width)
                    {
                        var cv = Unsafe.ReadUnaligned<Vector<float>>(cRow + j);
                        var bv = Unsafe.ReadUnaligned<Vector<float>>(bRow + j);
                        Unsafe.WriteUnaligned(cRow + j, Vector.Add(cv, Vector.Multiply(av, bv)));
                    }
                    for (; j < n; j++) cRow[j] += aValue * bRow[j];
                }
            }
        }
        if (threads <= 1)
        {
            for (int i = 0; i < m; i++) ProcessRow(i);
        }
        else
        {
            Parallel.For(0, m, new ParallelOptions { MaxDegreeOfParallelism = threads }, ProcessRow);
        }
    }
}

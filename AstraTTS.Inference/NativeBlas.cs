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
/// 4x16 register micro-kernel, packing and L1/L2 cache blocking; it falls back to a
/// Vector&lt;float&gt; loop on platforms without AVX2/FMA (e.g. ARM NEON).
/// </summary>
internal static class NativeBlas
{
    private const int MR = 4;
    private const int NR = 16;
    private const int MC = 128;
    private const int NC = 256;
    private const int KC = 256;

    private static readonly object Gate = new();
    private static int _threads = Math.Min(8, Environment.ProcessorCount);
    private static bool _initialized;
#if ASTRA_NATIVE_BLAS
    private static bool _openBlasAvailable = true;
#endif

    public static string BackendName
    {
        get
        {
#if ASTRA_NATIVE_BLAS
            return _openBlasAvailable ? "OpenBLAS + AVX2/FMA conv" : "managed AVX2/FMA";
#else
            return "managed AVX2/FMA";
#endif
        }
    }

    internal static int Threads => _threads;

    public static void Initialize(int? threads = null)
    {
        lock (Gate)
        {
            if (threads.HasValue) _threads = Math.Max(1, threads.Value);
            else if (!_initialized) _threads = Math.Min(8, Environment.ProcessorCount);
#if ASTRA_NATIVE_BLAS
            if (!_initialized)
            {
                try
                {
                    Spreads.Native.BLASSettings.UseMKLIfAvailable = false;
                    BLAS.BlasNumThreads = _threads;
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
    /// Row-major C = A * B (or C += A * B when <paramref name="accumulate"/> is true).
    /// A is [m, k] with row stride lda, B is [k, n] with row stride ldb (offset by bOffset),
    /// C is [m, n] with row stride ldc.
    /// </summary>
    public static unsafe void Sgemm(int m, int n, int k, float[] a, int lda, float[] b, int ldb,
        float[] c, int ldc, bool accumulate = false, int bOffset = 0, int maxThreads = 0)
    {
        if (m <= 0 || n <= 0 || k <= 0) return;
        int threads = maxThreads > 0 ? Math.Min(maxThreads, _threads) : _threads;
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

    private static unsafe void Avx2Sgemm(int m, int n, int k, float[] a, int lda, float[] b, int ldb,
        float[] c, int ldc, bool accumulate, int bOffset, int threads)
    {
        int mPad = ((m + MR - 1) / MR) * MR;
        int nPad = ((n + NR - 1) / NR) * NR;
        int mc = MC;
        int mBlocks = (m + MC - 1) / MC;
        int nBlocks = (n + NC - 1) / NC;
        if (mBlocks < threads && m > MR)
        {
            int maxPanels = (m + MR - 1) / MR;
            int target = Math.Min(threads, maxPanels);
            int candidate = ((m + target - 1) / target + MR - 1) / MR * MR;
            if (candidate < mc) mc = Math.Max(MR, candidate);
            mBlocks = (m + mc - 1) / mc;
        }
        bool parallelN = nBlocks > mBlocks;
        int kbMax = Math.Min(KC, k);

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
                        int j0 = jb * NC;
                        int ncols = Math.Min(NC, n - j0);
                        int bSize = NC * kb;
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
                        Parallel.For(0, nBlocks, new ParallelOptions { MaxDegreeOfParallelism = threads }, ProcessJ);
                    }
                }
                else
                {
                    fixed (float* bp = b)
                    fixed (float* pb = sharedB)
                        PackB(bp + bOffset, ldb, kb, n, pc, 0, n, pb);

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
                        Parallel.For(0, mBlocks, new ParallelOptions { MaxDegreeOfParallelism = threads }, ProcessI);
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
    {
        int panels = (m + MR - 1) / MR;
        for (int p = 0; p < panels; p++)
        {
            int i0 = p * MR;
            int rows = Math.Min(MR, m - i0);
            float* dst = pa + (long)p * kb * MR;
            for (int r = 0; r < rows; r++)
            {
                float* src = a + (long)(i0 + r) * lda + pc;
                for (int kk = 0; kk < kb; kk++) dst[kk * MR + r] = src[kk];
            }
            for (int r = rows; r < MR; r++)
                for (int kk = 0; kk < kb; kk++) dst[kk * MR + r] = 0;
        }
    }

    private static unsafe void PackB(float* b, int ldb, int kb, int n, int pc, int j0, int ncols, float* pb)
    {
        int panels = (ncols + NR - 1) / NR;
        for (int p = 0; p < panels; p++)
        {
            int c0 = j0 + p * NR;
            int cols = Math.Min(NR, n - c0);
            float* dst = pb + (long)p * kb * NR;
            for (int kk = 0; kk < kb; kk++)
            {
                float* src = b + (long)(pc + kk) * ldb + c0;
                int j = 0;
                for (; j < cols; j++) dst[kk * NR + j] = src[j];
                for (; j < NR; j++) dst[kk * NR + j] = 0;
            }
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
                    Kernel4x16Packed(kb, paPanel, pbPanel, cTile, ldc, first);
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
        for (int ip = 0; ip < mPanels; ip++)
        {
            int localRow = ip * MR;
            int row = i0 + localRow;
            int validRows = Math.Min(MR, rows - localRow);
            float* aRow = a + (long)row * lda + pc;
            for (int jp = 0; jp < nPanels; jp++)
            {
                int col = jp * NR;
                int cols = Math.Min(NR, n - col);
                float* pbPanel = pb + (long)jp * kb * NR;
                float* cTile = c + (long)row * ldc + col;
                if (validRows == MR && cols == NR)
                    Kernel4x16DirectA(kb, aRow, lda, pbPanel, cTile, ldc, first);
                else
                    KernelGenericDirectA(kb, aRow, lda, pbPanel, cTile, ldc, validRows, cols, first);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Kernel4x16Packed(int kc, float* pa, float* pb, float* c, int ldc, bool first)
    {
        Vector256<float> c00, c01, c10, c11, c20, c21, c30, c31;
        if (first)
        {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = Vector256<float>.Zero;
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
        }
        for (int p = 0; p < kc; p++)
        {
            var b0 = Avx.LoadVector256(pb + p * 16);
            var b1 = Avx.LoadVector256(pb + p * 16 + 8);
            var a0 = Avx.BroadcastScalarToVector256(pa + p * 4 + 0);
            c00 = Fma.MultiplyAdd(a0, b0, c00);
            c01 = Fma.MultiplyAdd(a0, b1, c01);
            var a1 = Avx.BroadcastScalarToVector256(pa + p * 4 + 1);
            c10 = Fma.MultiplyAdd(a1, b0, c10);
            c11 = Fma.MultiplyAdd(a1, b1, c11);
            var a2 = Avx.BroadcastScalarToVector256(pa + p * 4 + 2);
            c20 = Fma.MultiplyAdd(a2, b0, c20);
            c21 = Fma.MultiplyAdd(a2, b1, c21);
            var a3 = Avx.BroadcastScalarToVector256(pa + p * 4 + 3);
            c30 = Fma.MultiplyAdd(a3, b0, c30);
            c31 = Fma.MultiplyAdd(a3, b1, c31);
        }
        Avx.Store(c, c00);
        Avx.Store(c + 8, c01);
        Avx.Store(c + ldc, c10);
        Avx.Store(c + ldc + 8, c11);
        Avx.Store(c + 2 * ldc, c20);
        Avx.Store(c + 2 * ldc + 8, c21);
        Avx.Store(c + 3 * ldc, c30);
        Avx.Store(c + 3 * ldc + 8, c31);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Kernel4x16DirectA(int kc, float* a, int lda, float* pb, float* c, int ldc, bool first)
    {
        Vector256<float> c00, c01, c10, c11, c20, c21, c30, c31;
        if (first)
        {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = Vector256<float>.Zero;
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
        }
        float* a0p = a;
        float* a1p = a + lda;
        float* a2p = a + 2 * lda;
        float* a3p = a + 3 * lda;
        for (int p = 0; p < kc; p++)
        {
            var b0 = Avx.LoadVector256(pb + p * 16);
            var b1 = Avx.LoadVector256(pb + p * 16 + 8);
            var a0 = Avx.BroadcastScalarToVector256(a0p + p);
            c00 = Fma.MultiplyAdd(a0, b0, c00);
            c01 = Fma.MultiplyAdd(a0, b1, c01);
            var a1 = Avx.BroadcastScalarToVector256(a1p + p);
            c10 = Fma.MultiplyAdd(a1, b0, c10);
            c11 = Fma.MultiplyAdd(a1, b1, c11);
            var a2 = Avx.BroadcastScalarToVector256(a2p + p);
            c20 = Fma.MultiplyAdd(a2, b0, c20);
            c21 = Fma.MultiplyAdd(a2, b1, c21);
            var a3 = Avx.BroadcastScalarToVector256(a3p + p);
            c30 = Fma.MultiplyAdd(a3, b0, c30);
            c31 = Fma.MultiplyAdd(a3, b1, c31);
        }
        Avx.Store(c, c00);
        Avx.Store(c + 8, c01);
        Avx.Store(c + ldc, c10);
        Avx.Store(c + ldc + 8, c11);
        Avx.Store(c + 2 * ldc, c20);
        Avx.Store(c + 2 * ldc + 8, c21);
        Avx.Store(c + 3 * ldc, c30);
        Avx.Store(c + 3 * ldc + 8, c31);
    }

    private static unsafe void KernelGenericPacked(int kc, float* pa, float* pb, float* c, int ldc,
        int rows, int cols, bool first)
    {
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

    private static unsafe void KernelGenericDirectA(int kc, float* a, int lda, float* pb, float* c, int ldc,
        int rows, int cols, bool first)
    {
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
        if (!accumulate) Array.Clear(c);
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

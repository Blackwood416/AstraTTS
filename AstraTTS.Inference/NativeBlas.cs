using System.Numerics;
#if ASTRA_NATIVE_BLAS
using Spreads;
#endif

namespace AstraTTS.Inference;

internal static class NativeBlas
{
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
            return _openBlasAvailable ? "OpenBLAS" : "managed SIMD";
#else
            return "managed SIMD";
#endif
        }
    }

    public static void Initialize(int? threads = null)
    {
        lock (Gate)
        {
            if (_initialized) return;
            _threads = Math.Max(1, threads ?? Math.Min(8, Environment.ProcessorCount));
#if ASTRA_NATIVE_BLAS
            try
            {
                Spreads.Native.BLASSettings.UseMKLIfAvailable = false;
                BLAS.BlasNumThreads = _threads;
            }
            catch (Exception ex) when (IsNativeLoadFailure(ex))
            {
                _openBlasAvailable = false;
            }
#endif
            _initialized = true;
        }
    }

    public static unsafe void Sgemm(int m, int n, int k, float[] a, int lda, float[] b, int ldb, float[] c, int ldc)
    {
#if ASTRA_NATIVE_BLAS
        if (_openBlasAvailable)
        {
            try
            {
                fixed (float* ap = a)
                fixed (float* bp = b)
                fixed (float* cp = c)
                    BLAS.CBLAS.Sgemm(BLAS.LAYOUT.RowMajor, BLAS.TRANSPOSE.NoTrans, BLAS.TRANSPOSE.NoTrans,
                        m, n, k, 1f, ap, lda, bp, ldb, 0f, cp, ldc);
                return;
            }
            catch (Exception ex) when (IsNativeLoadFailure(ex))
            {
                _openBlasAvailable = false;
            }
        }
#endif
        ManagedSgemm(m, n, k, a, lda, b, ldb, c, ldc);
    }

#if ASTRA_NATIVE_BLAS
    private static bool IsNativeLoadFailure(Exception ex) => ex is DllNotFoundException or
        EntryPointNotFoundException or BadImageFormatException ||
        ex is TypeInitializationException tie && tie.InnerException is not null && IsNativeLoadFailure(tie.InnerException);
#endif

    private static void ManagedSgemm(int m, int n, int k, float[] a, int lda, float[] b, int ldb, float[] c, int ldc)
    {
        Array.Clear(c);
        int width = Vector<float>.Count;
        int vectorN = n / width * width;
        Parallel.For(0, m, new ParallelOptions { MaxDegreeOfParallelism = _threads }, i =>
        {
            int cBase = i * ldc;
            for (int r = 0; r < k; r++)
            {
                float aValue = a[i * lda + r];
                var av = new Vector<float>(aValue);
                int bBase = r * ldb;
                int j = 0;
                for (; j < vectorN; j += width)
                {
                    var cv = new Vector<float>(c, cBase + j);
                    var bv = new Vector<float>(b, bBase + j);
                    Vector.Add(cv, Vector.Multiply(av, bv)).CopyTo(c, cBase + j);
                }
                for (; j < n; j++) c[cBase + j] += aValue * b[bBase + j];
            }
        });
    }
}

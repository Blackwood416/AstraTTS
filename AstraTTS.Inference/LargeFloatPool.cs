using System.Buffers;

namespace AstraTTS.Inference;

/// <summary>
/// Bounded float buffer pool for large vocoder, SoVITS, and transposed convolution scratch arrays.
/// <see cref="ArrayPool{T}.Shared"/> drops arrays larger than 1,048,576 elements (4 MiB), causing
/// repeated LOH allocations and Gen2 GC stalls on streaming windows; this helper delegates requests
/// up to 1,048,576 floats to <see cref="ArrayPool{T}.Shared"/> and routes larger requests (up to
/// 16,777,216 floats / 64 MiB) through a bounded custom <see cref="ArrayPool{T}"/>.
/// </summary>
internal static class LargeFloatPool
{
    internal const int SharedMaxArrayLength = 1024 * 1024;
    internal const int MaxArrayLength = 16 * 1024 * 1024;
    internal const int MaxArraysPerBucket = 8;

    private static readonly ArrayPool<float> s_largePool =
        ArrayPool<float>.Create(maxArrayLength: MaxArrayLength, maxArraysPerBucket: MaxArraysPerBucket);

    public static float[] Rent(int minimumLength)
    {
        if (minimumLength <= SharedMaxArrayLength)
            return ArrayPool<float>.Shared.Rent(minimumLength);
        return s_largePool.Rent(minimumLength);
    }

    public static void Return(float[]? array, bool clearArray = false)
    {
        if (array == null || array.Length == 0)
            return;
        if (array.Length <= SharedMaxArrayLength)
            ArrayPool<float>.Shared.Return(array, clearArray);
        else
            s_largePool.Return(array, clearArray);
    }
}

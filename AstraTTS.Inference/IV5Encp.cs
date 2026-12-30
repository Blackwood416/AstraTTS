namespace AstraTTS.Inference;

/// <summary>
/// Per-utterance cached target context for <see cref="IV5Encp"/> holding invariant text encoder,
/// MRTE K/V projections, and WaveNet conditioning for repeated streaming windows.
/// Must be disposed when the utterance finishes or aborts.
/// </summary>
public interface IV5EncpTargetContext : IDisposable
{
    int PhoneFrames { get; }
}

/// <summary>
/// Shared slicing helper for <see cref="IV5Encp"/> target outputs.
/// </summary>
public static class V5EncpSlicing
{
    public static void ValidateSlice(int totalFrames, int sliceStart, int sliceFrames)
    {
        if (sliceStart < 0 || sliceFrames <= 0 || sliceStart > totalFrames - sliceFrames)
            throw new ArgumentOutOfRangeException(
                nameof(sliceStart),
                $"Invalid feaTodo slice [{sliceStart}..{sliceStart + sliceFrames}) for totalFrames={totalFrames}.");
    }

    public static (float[] FeaTodoSlice, int SliceFrames, int TotalFrames) SliceFeaTodo(
        float[] feaTodo, int totalFrames, int sliceStart, int sliceFrames, bool cloneFullSlice = false)
    {
        ValidateSlice(totalFrames, sliceStart, sliceFrames);
        if (sliceStart == 0 && sliceFrames == totalFrames)
            return (cloneFullSlice ? (float[])feaTodo.Clone() : feaTodo, totalFrames, totalFrames);

        var slice = new float[checked(512 * sliceFrames)];
        for (int c = 0; c < 512; c++)
            Array.Copy(feaTodo, c * totalFrames + sliceStart, slice, c * sliceFrames, sliceFrames);
        return (slice, sliceFrames, totalFrames);
    }
}

/// <summary>
/// Native V5 condition encoder (decode_encp): reference style encoder + quantizer decode +
/// Conformer SSL/text encoders + MRTE cross-attention + bridge + WN encoder.
/// </summary>
public interface IV5Encp
{
    string ComputeBackend { get; }

    (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen);

    /// <summary>
    /// Computes <c>FeaRef</c>, <c>FeaTodo</c>, and <c>Ge</c> using an optional precomputed cache key
    /// to avoid rescanning <paramref name="referSpec"/> on cache hits.
    /// </summary>
    (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey)
        => Compute(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen);

    (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey,
        CancellationToken cancellationToken,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Compute(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey);
    }

    /// <summary>
    /// Computes or retrieves only <c>FeaRef</c> (for streaming synthesizer initialization)
    /// without cloning an unused <c>FeaTodo</c> or <c>Ge</c>.
    /// </summary>
    (float[] FeaRef, int FeaRefFrames) ComputeReference(
        long[] promptSemantic, long[] promptPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null)
    {
        var (feaRef, feaRefFrames, _, _, _) = Compute(
            promptSemantic, promptPhones, promptSemantic, promptPhones, referSpec, referSpecLen, cacheKey);
        return (feaRef, feaRefFrames);
    }

    (float[] FeaRef, int FeaRefFrames) ComputeReference(
        long[] promptSemantic, long[] promptPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey,
        CancellationToken cancellationToken,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return ComputeReference(promptSemantic, promptPhones, referSpec, referSpecLen, cacheKey);
    }

    /// <summary>
    /// Computes only <c>FeaTodo</c> (for streaming windows) without cloning or returning <c>FeaRef</c> or <c>Ge</c>.
    /// </summary>
    (float[] FeaTodo, int FeaTodoFrames) ComputeTarget(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null)
    {
        var (_, _, feaTodo, feaTodoFrames, _) = Compute(
            promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey);
        return (feaTodo, feaTodoFrames);
    }

    (float[] FeaTodo, int FeaTodoFrames) ComputeTarget(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey,
        CancellationToken cancellationToken,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return ComputeTarget(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey);
    }

    /// <summary>
    /// Prepares a per-utterance target context caching invariant target text projections
    /// (<c>_encoderText</c>, <c>_textPre</c>, <c>_crossK</c>, <c>_crossV</c>) and WaveNet conditioning
    /// <c>g</c> for <paramref name="targetPhones"/> and the reference style <c>ge</c>.
    /// Returns <c>null</c> if the backend does not implement per-utterance target caching.
    /// </summary>
    IV5EncpTargetContext? PrepareTargetContext(
        long[] promptSemantic, long[] promptPhones,
        long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return null;
    }

    /// <summary>
    /// Computes only the contiguous frame slice <c>[sliceStart .. sliceStart + sliceFrames)</c> of
    /// <c>FeaTodo</c> (out of <c>targetSemantic.Length * 4</c> total frames), optionally reusing a
    /// per-utterance <paramref name="targetContext"/> prepared by <see cref="PrepareTargetContext"/>.
    /// </summary>
    (float[] FeaTodoSlice, int SliceFrames, int TotalFrames) ComputeTargetSlice(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        int sliceStart, int sliceFrames,
        V5PromptKey? cacheKey = null,
        IV5EncpTargetContext? targetContext = null,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var (feaTodo, totalFrames) = ComputeTarget(
            promptSemantic, promptPhones, targetSemantic, targetPhones,
            referSpec, referSpecLen, cacheKey, cancellationToken, priority);
        return V5EncpSlicing.SliceFeaTodo(feaTodo, totalFrames, sliceStart, sliceFrames);
    }
}

namespace AstraTTS.Inference;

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
}

namespace AstraTTS.Inference;

/// <summary>
/// V5 48 kHz vocoder seam. The input is de-normalized channel-major mel [100, frames].
/// The implementation returns mono float PCM with exactly 480 samples per mel frame.
/// Implementations are stateless between calls and must not mutate the supplied buffer.
/// </summary>
public interface IV5Vocoder
{
    /// <summary>The matrix backend used for the convolution kernels (for diagnostics).</summary>
    string ComputeBackend { get; }

    /// <summary>Synthesize a 48 kHz waveform from de-normalized V5 mel.</summary>
    float[] Synthesize(float[] deNormalizedMel, int frames);

    /// <summary>Synthesize a 48 kHz waveform with optional cancellation and scheduling priority.</summary>
    float[] Synthesize(float[] deNormalizedMel, int frames,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Synthesize(deNormalizedMel, frames);
    }
}

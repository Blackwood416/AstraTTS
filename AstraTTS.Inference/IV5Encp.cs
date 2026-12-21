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
}

using AstraTTS.Inference;
using Microsoft.ML.OnnxRuntime;

namespace AstraTTS.Core.Core;

/// <summary>ONNX adapter for the same small V5 vocoder interface used by the native implementation.</summary>
internal sealed class OnnxV5VocoderAdapter : IV5Vocoder
{
    private readonly InferenceEngineV2 _owner;
    private readonly InferenceSession _session;

    public OnnxV5VocoderAdapter(InferenceEngineV2 owner, InferenceSession session)
    {
        _owner = owner;
        _session = session;
    }

    public string ComputeBackend => "ONNX Runtime";

    public float[] Synthesize(float[] deNormalizedMel, int frames)
        => _owner.RunV5VocoderSession(_session, deNormalizedMel, frames);
}

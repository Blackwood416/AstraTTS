namespace AstraTTS.Inference;

internal sealed class ResBlock1
{
    private readonly Conv1d[] _conv1;
    private readonly Conv1d[] _conv2;

    public ResBlock1(Dictionary<string, SafeTensor> tensors, string prefix, int channels, int[] dilations)
    {
        _conv1 = new Conv1d[3];
        _conv2 = new Conv1d[3];
        for (int i = 0; i < 3; i++)
        {
            _conv1[i] = new Conv1d(tensors, $"{prefix}.convs1.{i}", dilations[i]);
            _conv2[i] = new Conv1d(tensors, $"{prefix}.convs2.{i}");
            if (_conv1[i].InChannels != channels || _conv1[i].OutChannels != channels ||
                _conv2[i].InChannels != channels || _conv2[i].OutChannels != channels)
                throw new InvalidDataException($"{prefix} channel mismatch at conv {i}");
        }
    }

    public float[] Forward(float[] input, int frames)
    {
        var x = (float[])input.Clone();
        for (int i = 0; i < 3; i++)
        {
            var h = Leaky(x, 0.1f);
            h = _conv1[i].Forward(h, frames);
            h = Leaky(h, 0.1f);
            h = _conv2[i].Forward(h, frames);
            for (int n = 0; n < x.Length; n++) x[n] += h[n];
        }
        return x;
    }

    private static float[] Leaky(float[] x, float slope)
    {
        var y = new float[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = x[i] >= 0f ? x[i] : x[i] * slope;
        return y;
    }
}

/// <summary>Native CPU implementation of the GPT-SoVITS V5 48 kHz Generator.</summary>
public sealed class SafetensorsV5Vocoder : IV5Vocoder
{
    private static readonly int[] Rates = [10, 6, 2, 2, 2];
    private static readonly int[] UpKernels = [20, 12, 4, 4, 4];
    private static readonly int[] Dilations = [1, 3, 5];
    private readonly Conv1d _pre;
    private readonly Conv1d _post;
    private readonly ConvTranspose1d[] _ups;
    private readonly ResBlock1[] _resblocks;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsV5Vocoder Load(string weightsPath, int blasThreads = 8)
    {
        NativeBlas.Initialize(blasThreads);
        var tensors = SafeTensorFile.LoadV5Vocoder(weightsPath);
        return new SafetensorsV5Vocoder(tensors);
    }

    private SafetensorsV5Vocoder(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 194) throw new InvalidDataException($"Expected 194 V5 vocoder tensors, found {tensors.Count}");
        _pre = new Conv1d(tensors, "conv_pre");
        _ups = new ConvTranspose1d[Rates.Length];
        _resblocks = new ResBlock1[Rates.Length * 3];
        for (int stage = 0; stage < Rates.Length; stage++)
        {
            int inputChannels = 512 >> stage;
            int outputChannels = 512 >> (stage + 1);
            int padding = (UpKernels[stage] - Rates[stage]) / 2;
            _ups[stage] = new ConvTranspose1d(tensors, $"ups.{stage}", Rates[stage], padding);
            if (_ups[stage].InChannels != inputChannels || _ups[stage].OutChannels != outputChannels)
                throw new InvalidDataException($"ups.{stage} channel mismatch");
            for (int branch = 0; branch < 3; branch++)
                _resblocks[stage * 3 + branch] = new ResBlock1(
                    tensors, $"resblocks.{stage * 3 + branch}", outputChannels, Dilations);
        }
        _post = new Conv1d(tensors, "conv_post");
        if (_pre.InChannels != 100 || _pre.OutChannels != 512 || _post.OutChannels != 1)
            throw new InvalidDataException("V5 vocoder channel contract mismatch");
    }

    public float[] Synthesize(float[] deNormalizedMel, int frames)
    {
        if (frames <= 0 || deNormalizedMel.Length != 100 * frames)
            throw new ArgumentException("V5 vocoder expects channel-major mel [100,frames]");
        var x = _pre.Forward(deNormalizedMel, frames);
        int workFrames = frames;
        for (int stage = 0; stage < _ups.Length; stage++)
        {
            LeakyInPlace(x, 0.1f);
            x = _ups[stage].Forward(x, workFrames);
            workFrames = checked((workFrames - 1) * Rates[stage]
                                 - 2 * ((UpKernels[stage] - Rates[stage]) / 2) + UpKernels[stage]);
            float[]? sum = null;
            for (int branch = 0; branch < 3; branch++)
            {
                var y = _resblocks[stage * 3 + branch].Forward(x, workFrames);
                if (sum == null) sum = y;
                else for (int i = 0; i < sum.Length; i++) sum[i] += y[i];
            }
            x = sum!;
            for (int i = 0; i < x.Length; i++) x[i] /= 3f;
        }

        LeakyInPlace(x, 0.01f);
        x = _post.Forward(x, workFrames);
        for (int i = 0; i < x.Length; i++) x[i] = MathF.Tanh(x[i]);
        if (workFrames != frames * 480 || x.Length != frames * 480)
            throw new InvalidDataException($"V5 vocoder length mismatch: mel={frames}, output={x.Length}");
        return x;
    }

    private static void LeakyInPlace(float[] x, float slope)
    {
        for (int i = 0; i < x.Length; i++) if (x[i] < 0f) x[i] *= slope;
    }
}

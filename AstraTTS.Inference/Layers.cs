using System.Numerics;

namespace AstraTTS.Inference;

internal sealed class Conv1d
{
    private readonly int _inChannels;
    private readonly int _outChannels;
    private readonly int _kernel;
    private readonly int _dilation;
    private readonly int _padding;
    private readonly float[] _weightKciO;
    private readonly float[]? _weightOciK;
    private readonly float[] _bias;

    public Conv1d(Dictionary<string, SafeTensor> tensors, string prefix, int dilation = 1, int? padding = null)
    {
        var weight = tensors[prefix + ".weight"];
        if (weight.Shape.Length != 3) throw new InvalidDataException($"{prefix}.weight must rank 3");
        _outChannels = weight.Shape[0];
        _inChannels = weight.Shape[1];
        _kernel = weight.Shape[2];
        _dilation = dilation;
        _padding = padding ?? ((_kernel - 1) * dilation) / 2;
        _bias = tensors[prefix + ".bias"].Data;
        _weightOciK = weight.Data;
        _weightKciO = new float[checked(_kernel * _inChannels * _outChannels)];
        for (int k = 0; k < _kernel; k++)
            for (int c = 0; c < _inChannels; c++)
                for (int o = 0; o < _outChannels; o++)
                    _weightKciO[((k * _inChannels + c) * _outChannels) + o] =
                        weight.Data[(o * _inChannels + c) * _kernel + k];
    }

    public int InChannels => _inChannels;
    public int OutChannels => _outChannels;

    public float[] Forward(float[] x, int frames)
    {
        if (_inChannels <= 32 && _outChannels <= 32) return ForwardTimeVector(x, frames);
        int reduction = checked(_kernel * _inChannels);
        const int blockFramesMax = 8192;
        int blockFrames = Math.Min(frames, blockFramesMax);
        var timeMajor = new float[checked(frames * _inChannels)];
        for (int c = 0; c < _inChannels; c++)
            for (int t = 0; t < frames; t++) timeMajor[t * _inChannels + c] = x[c * frames + t];
        var columns = new float[checked(blockFrames * reduction)];
        var rowMajor = new float[checked(blockFrames * _outChannels)];
        var output = new float[checked(_outChannels * frames)];
        for (int start = 0; start < frames; start += blockFrames)
        {
            int count = Math.Min(blockFrames, frames - start);
            bool clearColumns = start < _padding || start + count > frames - _padding;
            if (clearColumns) Array.Clear(columns);
            for (int local = 0; local < count; local++)
            {
                int t = start + local;
                int colBase = local * reduction;
                for (int k = 0; k < _kernel; k++)
                {
                    int sourceT = t - _padding + k * _dilation;
                    if ((uint)sourceT >= (uint)frames) continue;
                    int dstBase = colBase + k * _inChannels;
                    Array.Copy(timeMajor, sourceT * _inChannels, columns, dstBase, _inChannels);
                }
            }
            NativeBlas.Sgemm(count, _outChannels, reduction, columns, reduction,
                             _weightKciO, _outChannels, rowMajor, _outChannels);
            for (int local = 0; local < count; local++)
                for (int o = 0; o < _outChannels; o++)
                    output[o * frames + start + local] = rowMajor[local * _outChannels + o] + _bias[o];
        }
        return output;
    }

    private float[] ForwardTimeVector(float[] x, int frames)
    {
        var output = new float[checked(_outChannels * frames)];
        int width = Vector<float>.Count;
        int interiorStart = _padding;
        int interiorEnd = frames - _padding;
        int vectorEnd = interiorStart + Math.Max(0, (interiorEnd - interiorStart) / width) * width;
        void RunOutput(int o)
        {
            int yBase = o * frames;
            int wBase = o * _inChannels * _kernel;
            int t = 0;
            for (; t < interiorStart; t++) output[yBase + t] = Scalar(o, t, wBase, x, frames);
            for (; t < vectorEnd; t += width)
            {
                var acc = new Vector<float>(_bias[o]);
                for (int c = 0; c < _inChannels; c++)
                    for (int k = 0; k < _kernel; k++)
                    {
                        int sourceT = t - _padding + k * _dilation;
                        var xv = new Vector<float>(x, c * frames + sourceT);
                        var wv = new Vector<float>(_weightOciK![wBase + c * _kernel + k]);
                        acc = Vector.Add(acc, Vector.Multiply(xv, wv));
                    }
                acc.CopyTo(output, yBase + t);
            }
            for (; t < frames; t++) output[yBase + t] = Scalar(o, t, wBase, x, frames);
        }

        if (frames >= 512 && _outChannels >= 8)
            Parallel.For(0, _outChannels, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(8, _outChannels) }, RunOutput);
        else
            for (int o = 0; o < _outChannels; o++) RunOutput(o);
        return output;
    }

    private float Scalar(int o, int t, int wBase, float[] x, int frames)
    {
        float sum = _bias[o];
        for (int c = 0; c < _inChannels; c++)
            for (int k = 0; k < _kernel; k++)
            {
                int sourceT = t - _padding + k * _dilation;
                if ((uint)sourceT < (uint)frames)
                    sum += x[c * frames + sourceT] * _weightOciK![wBase + c * _kernel + k];
            }
        return sum;
    }
}

internal sealed class ConvTranspose1d
{
    private sealed record PhasePlan(int Phase, int InputOffset, int[] Taps, float[] PackedWeights);
    private readonly int _inChannels;
    private readonly int _outChannels;
    private readonly int _kernel;
    private readonly int _stride;
    private readonly int _padding;
    private readonly float[] _bias;
    private readonly PhasePlan[] _phases;

    public ConvTranspose1d(Dictionary<string, SafeTensor> tensors, string prefix, int stride, int padding)
    {
        var weight = tensors[prefix + ".weight"];
        if (weight.Shape.Length != 3) throw new InvalidDataException($"{prefix}.weight must rank 3");
        _inChannels = weight.Shape[0];
        _outChannels = weight.Shape[1];
        _kernel = weight.Shape[2];
        _stride = stride;
        _padding = padding;
        _bias = tensors[prefix + ".bias"].Data;
        _phases = new PhasePlan[stride];
        for (int phase = 0; phase < stride; phase++)
        {
            int k0 = Mod(phase + padding, stride);
            int inputOffset = (phase + padding - k0) / stride;
            var taps = new List<int>();
            for (int k = k0; k < _kernel; k += stride) taps.Add(k);
            var packed = new float[checked(taps.Count * _inChannels * _outChannels)];
            for (int j = 0; j < taps.Count; j++)
                for (int c = 0; c < _inChannels; c++)
                    for (int o = 0; o < _outChannels; o++)
                        packed[(j * _inChannels + c) * _outChannels + o] =
                            weight.Data[(c * _outChannels + o) * _kernel + taps[j]];
            _phases[phase] = new PhasePlan(phase, inputOffset, taps.ToArray(), packed);
        }
    }

    public int InChannels => _inChannels;
    public int OutChannels => _outChannels;

    public float[] Forward(float[] x, int frames)
    {
        int outFrames = checked((frames - 1) * _stride - 2 * _padding + _kernel);
        var output = new float[checked(_outChannels * outFrames)];
        var timeMajor = new float[checked(frames * _inChannels)];
        for (int c = 0; c < _inChannels; c++)
            for (int t = 0; t < frames; t++) timeMajor[t * _inChannels + c] = x[c * frames + t];
        foreach (var plan in _phases)
        {
            int phase = plan.Phase;
            int phaseFrames = phase < outFrames ? (outFrames - 1 - phase) / _stride + 1 : 0;
            if (phaseFrames == 0) continue;
            int reduction = plan.Taps.Length * _inChannels;
            const int blockFramesMax = 8192;
            int blockFrames = Math.Min(phaseFrames, blockFramesMax);
            var columns = new float[checked(blockFrames * reduction)];
            var rowMajor = new float[checked(blockFrames * _outChannels)];
            for (int start = 0; start < phaseFrames; start += blockFrames)
            {
                int count = Math.Min(blockFrames, phaseFrames - start);
                bool clearColumns = start + plan.InputOffset - (plan.Taps.Length - 1) < 0 ||
                                    start + count - 1 + plan.InputOffset >= frames;
                if (clearColumns) Array.Clear(columns);
                for (int local = 0; local < count; local++)
                {
                    int n = start + local;
                    int colBase = local * reduction;
                    for (int j = 0; j < plan.Taps.Length; j++)
                    {
                        int inputFrame = n + plan.InputOffset - j;
                        if ((uint)inputFrame >= (uint)frames) continue;
                        int dst = colBase + j * _inChannels;
                        Array.Copy(timeMajor, inputFrame * _inChannels, columns, dst, _inChannels);
                    }
                }
                NativeBlas.Sgemm(count, _outChannels, reduction, columns, reduction,
                                 plan.PackedWeights, _outChannels, rowMajor, _outChannels);
                for (int local = 0; local < count; local++)
                {
                    int outFrame = (start + local) * _stride + phase;
                    int row = local * _outChannels;
                    for (int o = 0; o < _outChannels; o++)
                        output[o * outFrames + outFrame] = rowMajor[row + o] + _bias[o];
                }
            }
        }
        return output;
    }

    private static int Mod(int value, int modulus) => ((value % modulus) + modulus) % modulus;
}

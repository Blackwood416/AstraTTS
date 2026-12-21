namespace AstraTTS.Inference;

/// <summary>V5 reference-audio spectral frontend (32 kHz STFT linear magnitude + 100-bin log-mel).</summary>
public interface IV5Frontend
{
    string ComputeBackend { get; }

    /// <summary>
    /// Runs the reflect-padded STFT / mel pipeline on a mono 32 kHz waveform.
    /// Returns channel-major [1025, specLen] linear magnitude and normalized [100, melLen] log-mel.
    /// </summary>
    (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k);
}

/// <summary>
/// Native CPU implementation of v5_frontend.onnx. Windows and the mel filter bank are extracted
/// from the trusted ONNX graph by tools/converter/v5_frontend_safetensors.py.
/// </summary>
public sealed class SafetensorsV5Frontend : IV5Frontend
{
    private const int SpecFft = 2048;
    private const int SpecHop = 640;
    private const int SpecPad = 704;
    private const int SpecBins = 1025;
    private const int MelFft = 1280;
    private const int MelHop = 320;
    private const int MelPad = 480;
    private const int MelBins = 641;
    private const int MelChannels = 100;
    private const float Epsilon = 1e-8f;

    private static readonly FftPlan Plan2048 = FftPlan.Create(SpecFft);
    private static readonly FftPlan Plan256 = FftPlan.Create(256);
    private static readonly float[] Twiddle1280Cos = new float[5 * 256];
    private static readonly float[] Twiddle1280Sin = new float[5 * 256];
    private static readonly float[] Twiddle5Cos = new float[25];
    private static readonly float[] Twiddle5Sin = new float[25];

    [ThreadStatic] private static float[]? _fftRe;
    [ThreadStatic] private static float[]? _fftIm;

    private readonly float[] _specWindow;
    private readonly float[] _melWindow;
    private readonly float[] _melFilter;

    static SafetensorsV5Frontend()
    {
        // W_1280^(r*k0) for r=0..4, k0=0..255
        for (int r = 0; r < 5; r++)
            for (int k = 0; k < 256; k++)
            {
                double angle = -2.0 * Math.PI * r * k / MelFft;
                Twiddle1280Cos[r * 256 + k] = (float)Math.Cos(angle);
                Twiddle1280Sin[r * 256 + k] = (float)Math.Sin(angle);
            }
        // W_5^(r*k1)
        for (int r = 0; r < 5; r++)
            for (int k = 0; k < 5; k++)
            {
                double angle = -2.0 * Math.PI * r * k / 5.0;
                Twiddle5Cos[r * 5 + k] = (float)Math.Cos(angle);
                Twiddle5Sin[r * 5 + k] = (float)Math.Sin(angle);
            }
    }

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsV5Frontend Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadV5Frontend(weightsPath);
        return new SafetensorsV5Frontend(tensors);
    }

    private SafetensorsV5Frontend(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 3)
            throw new InvalidDataException($"Expected 3 v5_frontend tensors, found {tensors.Count}");
        var specWindow = tensors["spec_window"];
        var melWindow = tensors["mel_window"];
        var melFilter = tensors["mel_filter"];
        if (specWindow.Shape.Length != 1 || specWindow.Shape[0] != SpecFft)
            throw new InvalidDataException("spec_window must have shape [2048]");
        if (melWindow.Shape.Length != 1 || melWindow.Shape[0] != MelFft)
            throw new InvalidDataException("mel_window must have shape [1280]");
        if (melFilter.Shape.Length != 2 || melFilter.Shape[0] != MelChannels || melFilter.Shape[1] != MelBins)
            throw new InvalidDataException("mel_filter must have shape [100,641]");
        _specWindow = specWindow.Data;
        _melWindow = melWindow.Data;
        _melFilter = melFilter.Data;
    }

    public unsafe (float[] Spec, int SpecLen, float[] Mel, int MelLen) Run(float[] audio32k)
    {
        if (audio32k == null) throw new ArgumentNullException(nameof(audio32k));
        if (audio32k.Length < SpecFft)
            throw new ArgumentException($"audio must have at least {SpecFft} samples, got {audio32k.Length}");

        var paddedSpec = ReflectPad(audio32k, SpecPad, SpecPad);
        int specFrames = 1 + (paddedSpec.Length - SpecFft) / SpecHop;
        var spec = new float[SpecBins * specFrames];
        int threads = Math.Max(1, NativeBlas.Threads);

        Parallel.For(0, specFrames, new ParallelOptions { MaxDegreeOfParallelism = threads }, t =>
        {
            var reArr = EnsureScratch(out var imArr);
            int frameStart = t * SpecHop;
            fixed (float* re = reArr)
            fixed (float* im = imArr)
            {
                for (int i = 0; i < SpecFft; i++)
                {
                    re[i] = paddedSpec[frameStart + i] * _specWindow[i];
                    im[i] = 0f;
                }
                FftPlan.Transform(Plan2048, re, im);
                for (int bin = 0; bin < SpecBins; bin++)
                {
                    float r = re[bin], m = im[bin];
                    spec[bin * specFrames + t] = MathF.Sqrt(r * r + m * m + Epsilon);
                }
            }
        });

        var paddedMel = ReflectPad(audio32k, MelPad, MelPad);
        int melFrames = 1 + (paddedMel.Length - MelFft) / MelHop;
        var melMag = new float[MelBins * melFrames];
        Parallel.For(0, melFrames, new ParallelOptions { MaxDegreeOfParallelism = threads }, t =>
        {
            var reArr = EnsureScratch(out var imArr);
            int frameStart = t * MelHop;
            fixed (float* re = reArr)
            fixed (float* im = imArr)
            {
                // 1280 = 5 * 256: five 256-point FFTs on x[r + 5m], then combine.
                for (int r = 0; r < 5; r++)
                {
                    int dst = r * 256;
                    for (int m = 0; m < 256; m++)
                    {
                        int idx = r + 5 * m;
                        re[dst + m] = paddedMel[frameStart + idx] * _melWindow[idx];
                        im[dst + m] = 0f;
                    }
                    FftPlan.Transform(Plan256, re + dst, im + dst);
                }
                Span<float> tr = stackalloc float[5];
                Span<float> ti = stackalloc float[5];
                for (int k0 = 0; k0 < 256; k0++)
                {
                    for (int r = 0; r < 5; r++)
                    {
                        float xr = re[r * 256 + k0];
                        float xi = im[r * 256 + k0];
                        float c = Twiddle1280Cos[r * 256 + k0];
                        float s = Twiddle1280Sin[r * 256 + k0];
                        tr[r] = xr * c - xi * s;
                        ti[r] = xr * s + xi * c;
                    }
                    int k1Max = (MelBins - 1 - k0) / 256;
                    for (int k1 = 0; k1 <= k1Max; k1++)
                    {
                        float sr = 0f, si = 0f;
                        for (int r = 0; r < 5; r++)
                        {
                            float c = Twiddle5Cos[r * 5 + k1];
                            float s = Twiddle5Sin[r * 5 + k1];
                            sr += tr[r] * c - ti[r] * s;
                            si += tr[r] * s + ti[r] * c;
                        }
                        int bin = k0 + 256 * k1;
                        melMag[bin * melFrames + t] = MathF.Sqrt(sr * sr + si * si + Epsilon);
                    }
                }
            }
        });

        var mel = new float[MelChannels * melFrames];
        NativeBlas.Sgemm(MelChannels, melFrames, MelBins, _melFilter, MelBins, melMag, melFrames, mel, melFrames);
        const float logEps = 1e-5f;
        const float scale = 2f / 14f;
        for (int i = 0; i < mel.Length; i++)
        {
            float v = mel[i];
            if (v < logEps) v = logEps;
            mel[i] = (MathF.Log(v) + 12f) * scale - 1f;
        }
        return (spec, specFrames, mel, melFrames);
    }

    private static float[] EnsureScratch(out float[] im)
    {
        var re = _fftRe;
        if (re == null)
        {
            re = new float[SpecFft];
            _fftRe = re;
        }
        im = _fftIm ??= new float[SpecFft];
        return re;
    }

    private static float[] ReflectPad(float[] input, int padLeft, int padRight)
    {
        int n = input.Length;
        if (padLeft >= n || padRight >= n)
            throw new ArgumentException("reflect padding must be smaller than the input length");
        var output = new float[checked(n + padLeft + padRight)];
        for (int i = 0; i < padLeft; i++) output[i] = input[padLeft - i];
        Array.Copy(input, 0, output, padLeft, n);
        for (int i = 0; i < padRight; i++) output[padLeft + n + i] = input[n - 2 - i];
        return output;
    }

    private sealed class FftPlan
    {
        public readonly int N;
        public readonly int[] BitReverse;
        public readonly float[] Cos;
        public readonly float[] Sin;

        private FftPlan(int n)
        {
            N = n;
            BitReverse = new int[n];
            for (int i = 1, j = 0; i < n; i++)
            {
                int bit = n >> 1;
                for (; (j & bit) != 0; bit >>= 1) j ^= bit;
                j ^= bit;
                BitReverse[i] = j;
            }
            Cos = new float[n / 2];
            Sin = new float[n / 2];
            for (int k = 0; k < n / 2; k++)
            {
                double angle = -2.0 * Math.PI * k / n;
                Cos[k] = (float)Math.Cos(angle);
                Sin[k] = (float)Math.Sin(angle);
            }
        }

        public static FftPlan Create(int n) => new(n);

        public static unsafe void Transform(FftPlan plan, float* re, float* im)
        {
            int n = plan.N;
            int[] br = plan.BitReverse;
            for (int i = 0; i < n; i++)
            {
                int j = br[i];
                if (i < j)
                {
                    (re[i], re[j]) = (re[j], re[i]);
                    (im[i], im[j]) = (im[j], im[i]);
                }
            }
            float[] cos = plan.Cos;
            float[] sin = plan.Sin;
            for (int len = 2; len <= n; len <<= 1)
            {
                int half = len >> 1;
                int step = n / len;
                for (int start = 0; start < n; start += len)
                {
                    for (int j = 0; j < half; j++)
                    {
                        float c = cos[j * step];
                        float s = sin[j * step];
                        int a = start + j;
                        int b = a + half;
                        float xr = re[b], xi = im[b];
                        float tr = xr * c - xi * s;
                        float ti = xr * s + xi * c;
                        re[b] = re[a] - tr;
                        im[b] = im[a] - ti;
                        re[a] += tr;
                        im[a] += ti;
                    }
                }
            }
        }
    }
}

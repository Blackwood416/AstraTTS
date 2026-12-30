using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>Native v2ProPlus SoVITS (VITS posterior-free decode path).</summary>
public interface ISovits
{
    string ComputeBackend { get; }

    /// <summary>
    /// Synthesizes 32 kHz PCM from semantic codes, text phone ids, reference linear spectrogram
    /// [1025, referSpecLen] (channel-major) and the 20480-d speaker embedding.
    /// </summary>
    float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale);

    float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Synthesize(codes, textSeq, referSpec, referSpecLen, svEmb, noiseScale);
    }

    /// <summary>
    /// Creates an incremental streaming session.  Speaker conditioning (ref_enc + sv_emb + PReLU)
    /// and text encoding are computed once; <see cref="IVitsStream.Push"/> then decodes only newly
    /// generated semantic codes using a bounded left-context window with overlap crossfade.
    /// </summary>
    IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale);

    IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return CreateStream(textSeq, referSpec, referSpecLen, svEmb, noiseScale);
    }
}

/// <summary>Incremental 32 kHz SoVITS decoder session.</summary>
public interface IVitsStream : IDisposable
{
    /// <summary>
    /// Append newly generated semantic codes and return newly available 32 kHz PCM.
    /// Set <paramref name="isFinal"/> on the last call to flush the held overlap tail.
    /// </summary>
    float[] Push(long[] newCodes, bool isFinal);

    /// <summary>
    /// Append newly generated semantic codes and return newly available 32 kHz PCM,
    /// observing cooperative cancellation between decode phases.
    /// </summary>
    float[] Push(long[] newCodes, bool isFinal, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Push(newCodes, isFinal);
    }

    /// <summary>
    /// Append newly generated semantic codes and return newly available 32 kHz PCM,
    /// observing cooperative cancellation and GPU scheduling priority.
    /// </summary>
    float[] Push(long[] newCodes, bool isFinal, CancellationToken cancellationToken, BatchPriority priority)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Push(newCodes, isFinal, cancellationToken);
    }
}

/// <summary>
/// Optional extension implemented by streaming SoVITS sessions that support capping
/// internal parallelism when running overlapped behind GPT token generation.
/// </summary>
public interface IThreadedVitsStream : IVitsStream
{
    /// <summary>Maximum worker threads per Push call (0 = default NativeBlas.Threads).</summary>
    int MaxThreads { get; set; }
}

/// <summary>
/// Pure managed implementation of v2ProPlus <c>sovits.onnx</c>: MelStyleEncoder ref_enc +
/// sv_emb/PReLU/ge_to512, quantizer codebook lookup, Conformer enc_p + MRTE, weight-normed
/// ResidualCouplingBlock flow and VITS Generator decoder (32 kHz).
/// </summary>
public sealed class SafetensorsSovits : ISovits
{
    private const int Hidden = 192;
    private const int Heads = 2;
    private const int HeadDim = 96;
    private const int Window = 4;
    private const int RelCount = 2 * Window + 1;
    private const int MrteHidden = 512;
    private const int MrteHeads = 4;
    private const int MrteHeadDim = 128;
    private const int FlowHidden = 192;
    private const int FlowLayers = 4;
    private const int Gin = 1024;
    private const int RefStyleDim = 1024;
    private const int SvDim = 20480;
    private const int DecChannels = 768;
    private const int TextVocab = 732;

    private static readonly int[] Rates = [10, 8, 2, 2, 2];
    private static readonly int[] Dilations = [1, 3, 5];

    [ThreadStatic] private static float[]? _threadScores;

    private Dictionary<string, SafeTensor>? _t;
    private readonly float[] _codebook;          // [1024, 768]
    private readonly float[] _textEmbedding;     // [732, 192]
    private readonly Conv1d _sslProj;            // 768 -> 192
    private readonly ConformerEncoder _encoderSsl;
    private readonly ConformerEncoder _encoderText;
    private readonly ConformerEncoder _encoder2;
    private readonly Conv1d _cPre;
    private readonly Conv1d _textPre;
    private readonly Conv1d _crossQ, _crossK, _crossV, _crossO;
    private readonly Conv1d _cPost;
    private readonly Conv1d _proj;               // 192 -> 384
    private readonly float[] _refW0, _refB0, _refW3, _refB3;
    private readonly Conv1d _refTemporal0, _refTemporal1;
    private readonly float[] _refWq, _refBq, _refWk, _refBk, _refWv, _refBv, _refWfc, _refBfc;
    private readonly float[] _refWout, _refBout;
    private readonly float[] _svWeight;          // [1024, 20480]
    private readonly float[] _svBias;            // [1024]
    private readonly float[] _preluSlope;        // [1024]
    private readonly float[] _geTo512Packed;
    private readonly float[] _geTo512Bias;
    private readonly FlowBlock[] _flows;         // 4 blocks
    private readonly Conv1d _decPre;
    private readonly Conv1d _decCond;
    private readonly ConvTranspose1d[] _ups;
    private readonly int[] _upKernels = new int[5];
    private readonly int[] _upPaddings = new int[5];
    private readonly VitsResBlock1[] _resblocks;
    private readonly Conv1d _decPost;
    private readonly SpeakerGeCache _speakerCache;

    public string ComputeBackend => NativeBlas.BackendName;
    internal SpeakerGeCache SpeakerCache => _speakerCache;

    public static SafetensorsSovits Load(string path, int? blasThreads = null, int? speakerCacheCapacity = null)
    {
        NativeBlas.Initialize(blasThreads);
        var tensors = SafeTensorFile.LoadSovits(path);
        return new SafetensorsSovits(tensors, speakerCacheCapacity);
    }

    private SafetensorsSovits(Dictionary<string, SafeTensor> tensors, int? speakerCacheCapacity = null)
    {
        _speakerCache = new SpeakerGeCache(SpeakerGeCache.ResolveCapacity(speakerCacheCapacity));
        _t = tensors;
        Require("quantizer.vq.layers.0._codebook.embed", 1024, 768);
        _codebook = tensors["quantizer.vq.layers.0._codebook.embed"].Data;
        Require("enc_p.text_embedding.weight", TextVocab, Hidden);
        _textEmbedding = tensors["enc_p.text_embedding.weight"].Data;

        Require("ref_enc.spectral.0.fc.weight", 704, 128);
        Require("ref_enc.spectral.0.fc.bias", 128);
        _refW0 = NativeBlas.PackWeightB(tensors["ref_enc.spectral.0.fc.weight"].Data, 704, 128);
        tensors.Remove("ref_enc.spectral.0.fc.weight");
        _refB0 = tensors["ref_enc.spectral.0.fc.bias"].Data;
        Require("ref_enc.spectral.3.fc.weight", 128, 128);
        Require("ref_enc.spectral.3.fc.bias", 128);
        _refW3 = NativeBlas.PackWeightB(tensors["ref_enc.spectral.3.fc.weight"].Data, 128, 128);
        tensors.Remove("ref_enc.spectral.3.fc.weight");
        _refB3 = tensors["ref_enc.spectral.3.fc.bias"].Data;
        _refTemporal0 = new Conv1d(tensors, "ref_enc.temporal.0.conv1.conv");
        _refTemporal1 = new Conv1d(tensors, "ref_enc.temporal.1.conv1.conv");
        Require("ref_enc.slf_attn.w_qs.weight", 128, 128);
        Require("ref_enc.slf_attn.w_qs.bias", 128);
        Require("ref_enc.slf_attn.w_ks.weight", 128, 128);
        Require("ref_enc.slf_attn.w_ks.bias", 128);
        Require("ref_enc.slf_attn.w_vs.weight", 128, 128);
        Require("ref_enc.slf_attn.w_vs.bias", 128);
        Require("ref_enc.slf_attn.fc.weight", 128, 128);
        Require("ref_enc.slf_attn.fc.bias", 128);
        _refWq = NativeBlas.PackWeightB(tensors["ref_enc.slf_attn.w_qs.weight"].Data, 128, 128);
        tensors.Remove("ref_enc.slf_attn.w_qs.weight");
        _refBq = tensors["ref_enc.slf_attn.w_qs.bias"].Data;
        _refWk = NativeBlas.PackWeightB(tensors["ref_enc.slf_attn.w_ks.weight"].Data, 128, 128);
        tensors.Remove("ref_enc.slf_attn.w_ks.weight");
        _refBk = tensors["ref_enc.slf_attn.w_ks.bias"].Data;
        _refWv = NativeBlas.PackWeightB(tensors["ref_enc.slf_attn.w_vs.weight"].Data, 128, 128);
        tensors.Remove("ref_enc.slf_attn.w_vs.weight");
        _refBv = tensors["ref_enc.slf_attn.w_vs.bias"].Data;
        _refWfc = NativeBlas.PackWeightB(tensors["ref_enc.slf_attn.fc.weight"].Data, 128, 128);
        tensors.Remove("ref_enc.slf_attn.fc.weight");
        _refBfc = tensors["ref_enc.slf_attn.fc.bias"].Data;
        Require("ref_enc.fc.fc.weight", 128, RefStyleDim);
        Require("ref_enc.fc.fc.bias", RefStyleDim);
        _refWout = NativeBlas.PackWeightB(tensors["ref_enc.fc.fc.weight"].Data, 128, RefStyleDim);
        tensors.Remove("ref_enc.fc.fc.weight");
        _refBout = tensors["ref_enc.fc.fc.bias"].Data;

        Require("sv_emb.weight", Gin, SvDim);
        Require("sv_emb.bias", Gin);
        _svWeight = tensors["sv_emb.weight"].Data;
        _svBias = tensors["sv_emb.bias"].Data;
        Require("prelu.weight", Gin, 1);
        _preluSlope = tensors["prelu.weight"].Data;
        Require("ge_to512.weight", Gin, 512);
        Require("ge_to512.bias", 512);
        _geTo512Packed = NativeBlas.PackWeightB(tensors["ge_to512.weight"].Data, Gin, 512);
        tensors.Remove("ge_to512.weight");
        _geTo512Bias = tensors["ge_to512.bias"].Data;

        _sslProj = new Conv1d(tensors, "enc_p.ssl_proj");
        _encoderSsl = new ConformerEncoder(tensors, "enc_p.encoder_ssl", 3);
        _encoderText = new ConformerEncoder(tensors, "enc_p.encoder_text", 6);
        _encoder2 = new ConformerEncoder(tensors, "enc_p.encoder2", 3);
        _cPre = new Conv1d(tensors, "enc_p.mrte.c_pre");
        _textPre = new Conv1d(tensors, "enc_p.mrte.text_pre");
        _crossQ = new Conv1d(tensors, "enc_p.mrte.cross_attention.conv_q");
        _crossK = new Conv1d(tensors, "enc_p.mrte.cross_attention.conv_k");
        _crossV = new Conv1d(tensors, "enc_p.mrte.cross_attention.conv_v");
        _crossO = new Conv1d(tensors, "enc_p.mrte.cross_attention.conv_o");
        _cPost = new Conv1d(tensors, "enc_p.mrte.c_post");
        _proj = new Conv1d(tensors, "enc_p.proj");

        _flows = new FlowBlock[4];
        for (int i = 0; i < 4; i++)
        {
            string p = $"flow.flows.{i * 2}";
            _flows[i] = new FlowBlock(tensors, p);
        }

        _decPre = new Conv1d(tensors, "dec.conv_pre");
        _decCond = new Conv1d(tensors, "dec.cond");
        _ups = new ConvTranspose1d[5];
        for (int stage = 0; stage < 5; stage++)
        {
            var w = tensors[$"dec.ups.{stage}.weight"];
            int k = w.Shape[2];
            int padding = (k - Rates[stage]) / 2;
            _upKernels[stage] = k;
            _upPaddings[stage] = padding;
            _ups[stage] = new ConvTranspose1d(tensors, $"dec.ups.{stage}", Rates[stage], padding);
        }
        _resblocks = new VitsResBlock1[15];
        for (int block = 0; block < 15; block++)
            _resblocks[block] = new VitsResBlock1(tensors, $"dec.resblocks.{block}", Dilations);
        _decPost = new Conv1d(tensors, "dec.conv_post");
        // 构造完成后释放原始 tensor 字典；打包后的权重与直接引用的数组仍由字段持有。
        _t = null;
    }

    private void Require(string name, params int[] shape)
    {
        if (_t == null || !_t.TryGetValue(name, out var st))
            throw new InvalidDataException($"sovits bundle missing tensor {name}");
        if (st.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: rank {st.Shape.Length} != {shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (st.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: shape [{string.Join(",", st.Shape)}] != [{string.Join(",", shape)}]");
    }

    public IVitsStream CreateStream(long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale)
    {
        if (textSeq == null || textSeq.Length == 0) throw new ArgumentException("textSeq empty", nameof(textSeq));
        if (referSpecLen <= 0) throw new ArgumentException("referSpecLen must be positive", nameof(referSpecLen));
        if (referSpec == null || referSpec.Length < 1025 * referSpecLen)
            throw new ArgumentException("referSpec too short for 1025 channels", nameof(referSpec));
        if (svEmb != null && svEmb.Length != SvDim)
            throw new ArgumentException($"svEmb must have {SvDim} floats", nameof(svEmb));
        return new SovitsStream(this, textSeq, referSpec, referSpecLen, svEmb, noiseScale);
    }

    public float[] Synthesize(long[] codes, long[] textSeq, float[] referSpec, int referSpecLen,
        float[]? svEmb, float noiseScale)
    {
        if (codes == null || codes.Length == 0) throw new ArgumentException("semantic codes empty", nameof(codes));
        if (textSeq == null || textSeq.Length == 0) throw new ArgumentException("textSeq empty", nameof(textSeq));
        if (referSpecLen <= 0) throw new ArgumentException("referSpecLen must be positive", nameof(referSpecLen));
        if (referSpec == null || referSpec.Length < 1025 * referSpecLen)
            throw new ArgumentException("referSpec too short for 1025 channels", nameof(referSpec));
        if (svEmb != null && svEmb.Length != SvDim)
            throw new ArgumentException($"svEmb must have {SvDim} floats", nameof(svEmb));

        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_SOVITS_TIMING") == "1";
        var sw = timing ? Stopwatch.StartNew() : null;

        // 1. ge = PReLU(ref_enc(refer_spec[:, :704]) + sv_emb @ W_sv + b_sv) + ge_to512
        var (ge, ge512) = GetGe(referSpec, referSpecLen, svEmb, po);
        double tGe = sw?.Elapsed.TotalMilliseconds ?? 0;

        // 2-5. quantizer/enc_p/flow/dec
        var textEnc = EncodeText(textSeq, po);
        var audio = SynthesizeCore(codes, textEnc, textSeq.Length, ge, ge512, noiseScale,
            perFrameNoise: false, frameOffset: 0, po, timing,
            out double tEncP, out double tFlow, out double tDec);
        if (sw != null)
            Console.WriteLine($"[sovits] codes={codes.Length} frames={codes.Length * 2} ge={tGe:F1}ms encp={tEncP:F1}ms flow={tFlow:F1}ms dec={tDec:F1}ms");
        return audio;
    }

    private (float[] Ge, float[] Ge512) GetGe(float[] referSpec, int referSpecLen, float[]? svEmb, ParallelOptions po)
    {
        var key = SpeakerGeCacheKey.Compute(referSpec, referSpecLen, svEmb);
        return _speakerCache.GetOrAdd(key, () => ComputeGe(referSpec, referSpecLen, svEmb, po));
    }

    private (float[] Ge, float[] Ge512) ComputeGe(float[] referSpec, int referSpecLen, float[]? svEmb, ParallelOptions po)
    {
        var ge = RefEncode(referSpec, referSpecLen, po);
        if (svEmb != null)
        {
            var sv = MatVecRowMajor(svEmb, SvDim, _svWeight, Gin, _svBias, po);
            for (int i = 0; i < Gin; i++) ge[i] += sv[i];
        }
        else
        {
            for (int i = 0; i < Gin; i++) ge[i] += _svBias[i];
        }
        for (int i = 0; i < Gin; i++)
        {
            if (ge[i] < 0f) ge[i] *= _preluSlope[i];
        }
        var ge512 = LinearAddPacked(ge, 1, Gin, _geTo512Packed, _geTo512Bias, 512);
        return (ge, ge512);
    }

    private float[] EncodeText(long[] textSeq, ParallelOptions po)
    {
        int phoneFrames = textSeq.Length;
        var text = new float[Hidden * phoneFrames];
        for (int p = 0; p < phoneFrames; p++)
        {
            long id = textSeq[p];
            if (id < 0 || id >= TextVocab) throw new ArgumentException($"phone id out of range: {id}");
            int src = (int)id * Hidden;
            for (int c = 0; c < Hidden; c++) text[c * phoneFrames + p] = _textEmbedding[src + c];
        }
        return _encoderText.Forward(text, phoneFrames, po);
    }

    private unsafe float[] EncodeZ(ReadOnlySpan<long> codes, float[] textEnc, int phoneFrames,
        float[] ge, float[] ge512, float noiseScale, bool perFrameNoise, int frameOffset,
        ParallelOptions po, int maxThreads, bool timing, out double tEncP, out double tFlow, out int frames)
    {
        var sw = timing ? Stopwatch.StartNew() : null;
        int codeFrames = codes.Length;
        int qLen = checked(768 * codeFrames);
        var q = ArrayPool<float>.Shared.Rent(qLen);
        float[] y;
        try
        {
            for (int t = 0; t < codeFrames; t++)
            {
                long id = codes[t];
                if (id < 0 || id >= 1024) throw new ArgumentException($"semantic code out of range: {id}");
                int src = (int)id * 768;
                for (int c = 0; c < 768; c++) q[c * codeFrames + t] = _codebook[src + c];
            }
            y = Upsample2(q, 768, codeFrames);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(q);
        }
        frames = codeFrames * 2;

        // enc_p: ssl_proj -> encoder_ssl -> MRTE(textEnc) -> encoder2 -> proj
        y = _sslProj.Forward(y, frames, maxThreads: maxThreads);
        y = _encoderSsl.Forward(y, frames, po, maxThreads);
        y = Mrte(y, frames, textEnc, phoneFrames, ge512, po, maxThreads);
        y = _encoder2.Forward(y, frames, po, maxThreads);
        var stats = _proj.Forward(y, frames, maxThreads: maxThreads); // [384, T] = m (0..191), logs (192..383)
        int statsLen = Hidden * frames;
        var z = ArrayPool<float>.Shared.Rent(statsLen);
        try
        {
            if (noiseScale != 0f)
            {
                var noise = perFrameNoise
                    ? GaussianNoiseFrames(frameOffset, frames, Hidden)
                    : GaussianNoise(statsLen, 0x5EED1234UL);
                for (int i = 0; i < statsLen; i++)
                {
                    float logVar = stats[statsLen + i];
                    z[i] = stats[i] + noise[i] * MathF.Exp(logVar) * noiseScale;
                }
            }
            else
            {
                Array.Copy(stats, 0, z, 0, statsLen);
            }
            tEncP = sw?.Elapsed.TotalMilliseconds ?? 0;
            sw?.Restart();

            po.CancellationToken.ThrowIfCancellationRequested();

            // flow reverse: for i = 3..0: Flip; ResidualCouplingLayer reverse
            var x0Buf = ArrayPool<float>.Shared.Rent((Hidden / 2) * frames);
            var flowOutBuf = ArrayPool<float>.Shared.Rent(FlowHidden * frames);
            var flowActsBuf = ArrayPool<float>.Shared.Rent(FlowHidden * frames);
            try
            {
                for (int i = 3; i >= 0; i--)
                {
                    po.CancellationToken.ThrowIfCancellationRequested();
                    FlipChannels(z, Hidden, frames);
                    FlowReverse(_flows[i], z, frames, ge, po, maxThreads, x0Buf, flowOutBuf, flowActsBuf);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(x0Buf);
                ArrayPool<float>.Shared.Return(flowOutBuf);
                ArrayPool<float>.Shared.Return(flowActsBuf);
            }
            tFlow = sw?.Elapsed.TotalMilliseconds ?? 0;
            return z;
        }
        catch
        {
            ArrayPool<float>.Shared.Return(z);
            throw;
        }
    }

    private unsafe float[] SynthesizeCore(long[] codes, float[] textEnc, int phoneFrames,
        float[] ge, float[] ge512, float noiseScale, bool perFrameNoise, int frameOffset,
        ParallelOptions po, bool timing, out double tEncP, out double tFlow, out double tDec)
    {
        var z = EncodeZ(codes, textEnc, phoneFrames, ge, ge512, noiseScale, perFrameNoise, frameOffset,
            po, maxThreads: 0, timing, out tEncP, out tFlow, out int frames);
        try
        {
            var sw = timing ? Stopwatch.StartNew() : null;
            var audio = Decode(z, frames, ge, po, maxThreads: 0, ws: null, timing);
            tDec = sw?.Elapsed.TotalMilliseconds ?? 0;
            return audio;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(z);
        }
    }

    private static float[] GaussianNoiseFrames(int frameStart, int frameCount, int channels)
    {
        // Deterministic per-absolute-frame noise so overlapping windows see identical noise
        // for the same absolute frames (improves crossfade continuity).
        var result = new float[checked(frameCount * channels)];
        for (int f = 0; f < frameCount; f++)
        {
            ulong state = 0x5EED1234UL + (ulong)(frameStart + f) * 0x9E3779B97F4A7C15UL;
            for (int c = 0; c < channels; c += 2)
            {
                double u1 = NextUnit(ref state);
                double u2 = NextUnit(ref state);
                double r = Math.Sqrt(-2.0 * Math.Log(Math.Max(u1, 1e-12)));
                double theta = 2.0 * Math.PI * u2;
                // EncodeZ stores stats/z in channel-major [channels, frameCount] layout.
                result[c * frameCount + f] = (float)(r * Math.Cos(theta));
                if (c + 1 < channels) result[(c + 1) * frameCount + f] = (float)(r * Math.Sin(theta));
            }
        }
        return result;
    }

    internal sealed class DecodeWorkspace : IDisposable
    {
        public float[] BufIn = Array.Empty<float>();
        public float[] BufSum = Array.Empty<float>();
        public float[] BufX = Array.Empty<float>();
        public float[] BufH = Array.Empty<float>();
        public int Capacity { get; private set; }

        public void Ensure(int needed)
        {
            if (needed <= Capacity) return;
            ReturnBuffers();
            float[]? bufIn = null, bufSum = null, bufX = null, bufH = null;
            try
            {
                bufIn = LargeFloatPool.Rent(needed);
                bufSum = LargeFloatPool.Rent(needed);
                bufX = LargeFloatPool.Rent(needed);
                bufH = LargeFloatPool.Rent(needed);
            }
            catch
            {
                LargeFloatPool.Return(bufIn);
                LargeFloatPool.Return(bufSum);
                LargeFloatPool.Return(bufX);
                LargeFloatPool.Return(bufH);
                throw;
            }
            BufIn = bufIn;
            BufSum = bufSum;
            BufX = bufX;
            BufH = bufH;
            Capacity = Math.Min(Math.Min(bufIn.Length, bufSum.Length), Math.Min(bufX.Length, bufH.Length));
        }

        private void ReturnBuffers()
        {
            if (Capacity == 0) return;
            LargeFloatPool.Return(BufIn);
            LargeFloatPool.Return(BufSum);
            LargeFloatPool.Return(BufX);
            LargeFloatPool.Return(BufH);
            BufIn = BufSum = BufX = BufH = Array.Empty<float>();
            Capacity = 0;
        }

        public void Dispose() => ReturnBuffers();
    }

    /// <summary>
    /// Sliding-window streaming decoder: keeps speaker/text conditioning fixed, decodes
    /// [left context + new codes] with the full enc_p/flow/dec chain and crossfades the
    /// held overlap tail in the waveform domain.
    /// </summary>
    private sealed class SovitsStream : IThreadedVitsStream
    {
        private const int SamplesPerCode = 1280; // 2 frames/code * 640 upsample
        private readonly SafetensorsSovits _owner;
        private readonly float[] _textEnc;
        private readonly int _phoneFrames;
        private readonly float[] _ge;
        private readonly float[] _ge512;
        private readonly float _noiseScale;
        private readonly List<long> _allCodes = new();
        private readonly int _contextCodes;
        private readonly int _overlapCodes;
        private readonly int _lookaheadCodes;
        private readonly bool _timing;
        private readonly DecodeWorkspace _decodeWs = new();
        private readonly float[] _winIn;
        private readonly float[] _winOut;
        private float[] _zSlice = Array.Empty<float>();
        private float[] _held = Array.Empty<float>();
        private int _processedCodes;
        private int _maxThreads;
        private bool _disposed;

        public int MaxThreads
        {
            get => _maxThreads;
            set => _maxThreads = Math.Max(0, value);
        }

        public SovitsStream(SafetensorsSovits owner, long[] textSeq, float[] referSpec, int referSpecLen,
            float[]? svEmb, float noiseScale)
        {
            _owner = owner;
            _noiseScale = noiseScale;
            _timing = Environment.GetEnvironmentVariable("ASTRATTS_SOVITS_TIMING") == "1";
            var initPo = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, NativeBlas.Threads) };
            long ti0 = _timing ? Stopwatch.GetTimestamp() : 0;
            (_ge, _ge512) = owner.GetGe(referSpec, referSpecLen, svEmb, initPo);
            double tGe = _timing ? Stopwatch.GetElapsedTime(ti0).TotalMilliseconds : 0;
            long ti1 = _timing ? Stopwatch.GetTimestamp() : 0;
            _phoneFrames = textSeq.Length;
            _textEnc = owner.EncodeText(textSeq, initPo);
            if (_timing)
                Console.WriteLine($"[sovits-stream-init] ge={tGe:F1}ms text={Stopwatch.GetElapsedTime(ti1).TotalMilliseconds:F1}ms");
            _contextCodes = ParseEnvInt("ASTRATTS_V2_STREAM_CONTEXT", 12, 0, 64);
            _overlapCodes = Math.Min(ParseEnvInt("ASTRATTS_V2_STREAM_OVERLAP", 2, 0, 16), _contextCodes);
            _lookaheadCodes = ParseEnvInt("ASTRATTS_V2_STREAM_LOOKAHEAD", 0, 0, 64);

            int maxOverlapSamples = _overlapCodes * SamplesPerCode;
            _winIn = new float[maxOverlapSamples];
            _winOut = new float[maxOverlapSamples];
            for (int j = 0; j < maxOverlapSamples; j++)
            {
                float t = (j + 0.5f) / maxOverlapSamples;
                _winIn[j] = MathF.Sin(0.5f * MathF.PI * t);
                _winOut[j] = MathF.Cos(0.5f * MathF.PI * t);
            }
        }

        private static int ParseEnvInt(string name, int def, int min, int max)
        {
            string? s = Environment.GetEnvironmentVariable(name);
            return int.TryParse(s, out int v) ? Math.Clamp(v, min, max) : def;
        }

        public float[] Push(long[] newCodes, bool isFinal) => Push(newCodes, isFinal, CancellationToken.None);

        public float[] Push(long[] newCodes, bool isFinal, CancellationToken cancellationToken)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(SovitsStream));
            cancellationToken.ThrowIfCancellationRequested();
            int newLen = newCodes?.Length ?? 0;
            if (newLen > 0)
            {
                for (int i = 0; i < newLen; i++)
                {
                    long id = newCodes![i];
                    if (id < 0 || id >= 1024) throw new ArgumentException($"semantic code out of range: {id}");
                }
                _allCodes.AddRange(newCodes!);
            }
            int total = _allCodes.Count;
            int S = _processedCodes;
            int E = isFinal ? total : total - _lookaheadCodes;
            if (E <= S)
            {
                if (!isFinal || _held.Length == 0) return Array.Empty<float>();
                var flush = _held;
                _held = Array.Empty<float>();
                return flush;
            }

            int winStart = Math.Max(0, S - _contextCodes);
            int winEnd = Math.Min(total, E + _lookaheadCodes);
            int winLen = winEnd - winStart;

            int hw = Math.Max(1, NativeBlas.Threads);
            int maxT = _maxThreads > 0 ? Math.Min(hw, _maxThreads) : hw;
            var po = new ParallelOptions { MaxDegreeOfParallelism = maxT, CancellationToken = cancellationToken };

            cancellationToken.ThrowIfCancellationRequested();
            long t0 = _timing ? Stopwatch.GetTimestamp() : 0;
            // Full-prefix enc_p + flow keeps Conformer/MRTE self-attention identical to the
            // non-streaming path; only the dominant convolutional decoder is windowed.
            var zFull = _owner.EncodeZ(CollectionsMarshal.AsSpan(_allCodes), _textEnc, _phoneFrames, _ge, _ge512,
                _noiseScale, perFrameNoise: true, frameOffset: 0, po, maxT, _timing,
                out double tEncP, out double tFlow, out int totalFrames);
            float[] audioWin;
            try
            {
                cancellationToken.ThrowIfCancellationRequested();
                int winStartFrame = winStart * 2;
                int winFrames = winLen * 2;
                int zNeed = Hidden * winFrames;
                if (_zSlice.Length < zNeed)
                {
                    if (_zSlice.Length > 0)
                    {
                        var oldSlice = _zSlice;
                        _zSlice = Array.Empty<float>();
                        ArrayPool<float>.Shared.Return(oldSlice);
                    }
                    _zSlice = ArrayPool<float>.Shared.Rent(zNeed);
                }
                for (int c = 0; c < Hidden; c++)
                    Array.Copy(zFull, c * totalFrames + winStartFrame, _zSlice, c * winFrames, winFrames);
                long td0 = _timing ? Stopwatch.GetTimestamp() : 0;
                audioWin = _owner.Decode(_zSlice, winFrames, _ge, po, maxT, _decodeWs, _timing);
                if (_timing)
                {
                    double tDec = Stopwatch.GetElapsedTime(td0).TotalMilliseconds;
                    double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    Console.WriteLine($"[sovits-stream] new={newLen} region={S}..{E} win={winStart}..{winEnd} thr={maxT} final={isFinal} encp={tEncP:F1} flow={tFlow:F1} dec={tDec:F1} ms={ms:F1} emit={( _held.Length + (E - S) * SamplesPerCode - (isFinal ? 0 : Math.Min(_overlapCodes, E - S) * SamplesPerCode))}");
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(zFull);
            }

            int regionCodes = E - S;
            int regionSamples = regionCodes * SamplesPerCode;
            int offsetS = (S - winStart) * SamplesPerCode;
            int holdCodes = isFinal ? 0 : Math.Min(_overlapCodes, regionCodes);
            int holdSamples = holdCodes * SamplesPerCode;
            int heldLen = _held.Length;
            var output = new float[heldLen + regionSamples - holdSamples];
            int outPos = 0;
            if (heldLen > 0)
            {
                int heldOffset = offsetS - heldLen;
                if (heldOffset >= 0 && heldLen == _winIn.Length)
                {
                    for (int j = 0; j < heldLen; j++)
                        output[outPos + j] = _held[j] * _winOut[j] + audioWin[heldOffset + j] * _winIn[j];
                }
                else if (heldOffset >= 0)
                {
                    for (int j = 0; j < heldLen; j++)
                    {
                        float t = (j + 0.5f) / heldLen;
                        output[outPos + j] = _held[j] * MathF.Cos(0.5f * MathF.PI * t) + audioWin[heldOffset + j] * MathF.Sin(0.5f * MathF.PI * t);
                    }
                }
                else
                {
                    Array.Copy(_held, 0, output, outPos, heldLen);
                }
                outPos += heldLen;
            }
            int copyNew = regionSamples - holdSamples;
            Array.Copy(audioWin, offsetS, output, outPos, copyNew);
            if (holdSamples > 0)
            {
                if (_held.Length != holdSamples) _held = new float[holdSamples];
                Array.Copy(audioWin, offsetS + copyNew, _held, 0, holdSamples);
            }
            else
            {
                _held = Array.Empty<float>();
            }
            _processedCodes = E;
            return output;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _decodeWs.Dispose();
            if (_zSlice.Length > 0)
            {
                ArrayPool<float>.Shared.Return(_zSlice);
                _zSlice = Array.Empty<float>();
            }
            _held = Array.Empty<float>();
            _allCodes.Clear();
        }
    }

    private unsafe float[] RefEncode(float[] referSpec, int frames, ParallelOptions po)
    {
        var x = new float[frames * 704];
        for (int t = 0; t < frames; t++)
        {
            int dst = t * 704;
            for (int c = 0; c < 704; c++) x[dst + c] = referSpec[c * frames + t];
        }
        x = LinearAddPacked(x, frames, 704, _refW0, _refB0, 128);
        MishInPlace(x);
        x = LinearAddPacked(x, frames, 128, _refW3, _refB3, 128);
        MishInPlace(x);

        var cm = new float[128 * frames];
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < 128; c++) cm[c * frames + t] = x[t * 128 + c];
        Conv1dGluInPlace(_refTemporal0, cm, frames);
        Conv1dGluInPlace(_refTemporal1, cm, frames);
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < 128; c++) x[t * 128 + c] = cm[c * frames + t];

        var q = LinearAddPacked(x, frames, 128, _refWq, _refBq, 128);
        var k = LinearAddPacked(x, frames, 128, _refWk, _refBk, 128);
        var v = LinearAddPacked(x, frames, 128, _refWv, _refBv, 128);
        var attn = new float[frames * 128];
        float invTemp = 1f / MathF.Sqrt(128f);
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, frames, po, i =>
        {
            var scores = _threadScores;
            if (scores == null || scores.Length < frames)
            {
                scores = new float[frames];
                _threadScores = scores;
            }
            fixed (float* qp = q, kp = k, vp = v, ap = attn, sc = scores)
            {
                for (int h = 0; h < 2; h++)
                {
                    int ho = h * 64;
                    float* qr = qp + (long)i * 128 + ho;
                    if (avx)
                    {
                        for (int j = 0; j < frames; j++)
                        {
                            float* kr = kp + (long)j * 128 + ho;
                            var d0 = Vector256<double>.Zero;
                            var d1 = Vector256<double>.Zero;
                            for (int d = 0; d < 64; d += 8)
                            {
                                var qv = Avx.LoadVector256(qr + d);
                                var kv = Avx.LoadVector256(kr + d);
                                d0 = Fma.MultiplyAdd(Avx.ConvertToVector256Double(qv.GetLower()), Avx.ConvertToVector256Double(kv.GetLower()), d0);
                                d1 = Fma.MultiplyAdd(Avx.ConvertToVector256Double(qv.GetUpper()), Avx.ConvertToVector256Double(kv.GetUpper()), d1);
                            }
                            sc[j] = (float)Vector256.Sum(d0 + d1) * invTemp;
                        }
                        float max = float.NegativeInfinity;
                        for (int j = 0; j < frames; j++) if (sc[j] > max) max = sc[j];
                        double sum = 0;
                        for (int j = 0; j < frames; j++)
                        {
                            float e = MathF.Exp(sc[j] - max);
                            sc[j] = e;
                            sum += e;
                        }
                        float invSum = 1f / (float)sum;
                        var invV = Vector256.Create(invSum);
                        int jj = 0;
                        for (; jj + 8 <= frames; jj += 8)
                            Avx.Store(sc + jj, Avx.Multiply(Avx.LoadVector256(sc + jj), invV));
                        for (; jj < frames; jj++) sc[jj] *= invSum;
                        float* orow = ap + (long)i * 128 + ho;
                        for (int dc = 0; dc < 64; dc += 32)
                        {
                            var a0 = Vector256<double>.Zero; var a1 = Vector256<double>.Zero;
                            var a2 = Vector256<double>.Zero; var a3 = Vector256<double>.Zero;
                            var a4 = Vector256<double>.Zero; var a5 = Vector256<double>.Zero;
                            var a6 = Vector256<double>.Zero; var a7 = Vector256<double>.Zero;
                            for (int j = 0; j < frames; j++)
                            {
                                var pv = Vector256.Create((double)sc[j]);
                                float* vr = vp + (long)j * 128 + ho + dc;
                                var v0 = Avx.LoadVector256(vr + 0);
                                var v1 = Avx.LoadVector256(vr + 8);
                                var v2 = Avx.LoadVector256(vr + 16);
                                var v3 = Avx.LoadVector256(vr + 24);
                                a0 = Fma.MultiplyAdd(pv, Avx.ConvertToVector256Double(v0.GetLower()), a0);
                                a1 = Fma.MultiplyAdd(pv, Avx.ConvertToVector256Double(v0.GetUpper()), a1);
                                a2 = Fma.MultiplyAdd(pv, Avx.ConvertToVector256Double(v1.GetLower()), a2);
                                a3 = Fma.MultiplyAdd(pv, Avx.ConvertToVector256Double(v1.GetUpper()), a3);
                                a4 = Fma.MultiplyAdd(pv, Avx.ConvertToVector256Double(v2.GetLower()), a4);
                                a5 = Fma.MultiplyAdd(pv, Avx.ConvertToVector256Double(v2.GetUpper()), a5);
                                a6 = Fma.MultiplyAdd(pv, Avx.ConvertToVector256Double(v3.GetLower()), a6);
                                a7 = Fma.MultiplyAdd(pv, Avx.ConvertToVector256Double(v3.GetUpper()), a7);
                            }
                            Avx.Store(orow + dc + 0, Vector256.Create(Avx.ConvertToVector128Single(a0), Avx.ConvertToVector128Single(a1)));
                            Avx.Store(orow + dc + 8, Vector256.Create(Avx.ConvertToVector128Single(a2), Avx.ConvertToVector128Single(a3)));
                            Avx.Store(orow + dc + 16, Vector256.Create(Avx.ConvertToVector128Single(a4), Avx.ConvertToVector128Single(a5)));
                            Avx.Store(orow + dc + 24, Vector256.Create(Avx.ConvertToVector128Single(a6), Avx.ConvertToVector128Single(a7)));
                        }
                    }
                    else
                    {
                        float max = float.NegativeInfinity;
                        for (int j = 0; j < frames; j++)
                        {
                            float* kr = kp + (long)j * 128 + ho;
                            float dot = 0;
                            for (int d = 0; d < 64; d++) dot += qr[d] * kr[d];
                            dot *= invTemp;
                            sc[j] = dot;
                            if (dot > max) max = dot;
                        }
                        float sum = 0;
                        for (int j = 0; j < frames; j++)
                        {
                            float e = MathF.Exp(sc[j] - max);
                            sc[j] = e;
                            sum += e;
                        }
                        float invSum = 1f / sum;
                        float* orow = ap + (long)i * 128 + ho;
                        for (int d = 0; d < 64; d++)
                        {
                            float acc = 0;
                            for (int j = 0; j < frames; j++) acc += sc[j] * vp[(long)j * 128 + ho + d];
                            orow[d] = acc * invSum;
                        }
                    }
                }
            }
        });
        var proj = LinearAddPacked(attn, frames, 128, _refWfc, _refBfc, 128);
        AddInPlace(x, proj);

        var feats = LinearAddPacked(x, frames, 128, _refWout, _refBout, RefStyleDim);
        var ge = new float[RefStyleDim];
        var geSum = new double[RefStyleDim];
        for (int t = 0; t < frames; t++)
        {
            int off = t * RefStyleDim;
            for (int c = 0; c < RefStyleDim; c++) geSum[c] += feats[off + c];
        }
        double invFrames = 1.0 / frames;
        for (int c = 0; c < RefStyleDim; c++) ge[c] = (float)(geSum[c] * invFrames);
        return ge;
    }

    private unsafe float[] Mrte(float[] sslEnc, int tFrames, float[] textEnc, int pFrames, float[] ge, ParallelOptions po, int maxThreads = 0)
    {
        var cPre = _cPre.Forward(sslEnc, tFrames, maxThreads: maxThreads);
        var textPre = _textPre.Forward(textEnc, pFrames, maxThreads: maxThreads);
        var q = _crossQ.Forward(cPre, tFrames, maxThreads: maxThreads);
        var k = _crossK.Forward(textPre, pFrames, maxThreads: maxThreads);
        var v = _crossV.Forward(textPre, pFrames, maxThreads: maxThreads);

        var qt = ArrayPool<float>.Shared.Rent(tFrames * MrteHidden);
        var kt = ArrayPool<float>.Shared.Rent(pFrames * MrteHidden);
        var vt = ArrayPool<float>.Shared.Rent(pFrames * MrteHidden);
        var attnT = ArrayPool<float>.Shared.Rent(tFrames * MrteHidden);
        var attn = new float[MrteHidden * tFrames];
        try
        {
            TransposeCToT(q, MrteHidden, tFrames, qt);
            TransposeCToT(k, MrteHidden, pFrames, kt);
            TransposeCToT(v, MrteHidden, pFrames, vt);

            float scale = 1f / MathF.Sqrt(MrteHeadDim);
            bool avx = MathOps.HasAvx2Fma;
            Parallel.For(0, MrteHeads * tFrames, po, task =>
            {
                int h = task / tFrames;
                int i = task % tFrames;
                int ho = h * MrteHeadDim;
                var scores = _threadScores;
                if (scores == null || scores.Length < pFrames)
                {
                    scores = new float[pFrames];
                    _threadScores = scores;
                }
                fixed (float* qp = qt, kp = kt, vp = vt, ap = attnT, sc = scores)
                {
                    float* qr = qp + (long)i * MrteHidden + ho;
                    if (avx)
                    {
                        for (int j = 0; j < pFrames; j++)
                        {
                            float* kr = kp + (long)j * MrteHidden + ho;
                            var acc0 = Vector256<float>.Zero;
                            var acc1 = Vector256<float>.Zero;
                            var acc2 = Vector256<float>.Zero;
                            var acc3 = Vector256<float>.Zero;
                            for (int d = 0; d < MrteHeadDim; d += 32)
                            {
                                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(qr + d), Avx.LoadVector256(kr + d), acc0);
                                acc1 = Fma.MultiplyAdd(Avx.LoadVector256(qr + d + 8), Avx.LoadVector256(kr + d + 8), acc1);
                                acc2 = Fma.MultiplyAdd(Avx.LoadVector256(qr + d + 16), Avx.LoadVector256(kr + d + 16), acc2);
                                acc3 = Fma.MultiplyAdd(Avx.LoadVector256(qr + d + 24), Avx.LoadVector256(kr + d + 24), acc3);
                            }
                            sc[j] = HorizontalSum((acc0 + acc1) + (acc2 + acc3)) * scale;
                        }
                        SoftmaxRowAvx2(sc, pFrames);
                        float* orow = ap + (long)i * MrteHidden + ho;
                        for (int dc = 0; dc < MrteHeadDim; dc += 64)
                        {
                            var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
                            var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
                            var a4 = Vector256<float>.Zero; var a5 = Vector256<float>.Zero;
                            var a6 = Vector256<float>.Zero; var a7 = Vector256<float>.Zero;
                            for (int j = 0; j < pFrames; j++)
                            {
                                var pv = Avx.BroadcastScalarToVector256(sc + j);
                                float* vr = vp + (long)j * MrteHidden + ho + dc;
                                a0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), a0);
                                a1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), a1);
                                a2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), a2);
                                a3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), a3);
                                a4 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 32), a4);
                                a5 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 40), a5);
                                a6 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 48), a6);
                                a7 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 56), a7);
                            }
                            Avx.Store(orow + dc + 0, a0); Avx.Store(orow + dc + 8, a1);
                            Avx.Store(orow + dc + 16, a2); Avx.Store(orow + dc + 24, a3);
                            Avx.Store(orow + dc + 32, a4); Avx.Store(orow + dc + 40, a5);
                            Avx.Store(orow + dc + 48, a6); Avx.Store(orow + dc + 56, a7);
                        }
                    }
                    else
                    {
                        float max = float.NegativeInfinity;
                        for (int j = 0; j < pFrames; j++)
                        {
                            float* kr = kp + (long)j * MrteHidden + ho;
                            float dot = 0;
                            for (int d = 0; d < MrteHeadDim; d++) dot += qr[d] * kr[d];
                            dot *= scale;
                            sc[j] = dot;
                            if (dot > max) max = dot;
                        }
                        float sum = 0;
                        for (int j = 0; j < pFrames; j++)
                        {
                            float e = MathF.Exp(sc[j] - max);
                            sc[j] = e;
                            sum += e;
                        }
                        float invSum = 1f / sum;
                        float* orow = ap + (long)i * MrteHidden + ho;
                        for (int d = 0; d < MrteHeadDim; d++)
                        {
                            float acc = 0;
                            for (int j = 0; j < pFrames; j++) acc += sc[j] * vp[(long)j * MrteHidden + ho + d];
                            orow[d] = acc * invSum;
                        }
                    }
                }
            });
            TransposeTToC(attnT, MrteHidden, tFrames, attn);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qt);
            ArrayPool<float>.Shared.Return(kt);
            ArrayPool<float>.Shared.Return(vt);
            ArrayPool<float>.Shared.Return(attnT);
        }
        var o = _crossO.Forward(attn, tFrames, maxThreads: maxThreads);
        fixed (float* op = o, cp = cPre)
        {
            bool avx = MathOps.HasAvx2Fma && tFrames >= 8;
            for (int c = 0; c < MrteHidden; c++)
            {
                float g = ge[c];
                var gv = Vector256.Create(g);
                int off = c * tFrames;
                int t = 0;
                if (avx)
                {
                    for (; t + 8 <= tFrames; t += 8)
                    {
                        var v0 = Avx.Add(Avx.LoadVector256(op + off + t), Avx.Add(Avx.LoadVector256(cp + off + t), gv));
                        Avx.Store(op + off + t, v0);
                    }
                }
                for (; t < tFrames; t++) op[off + t] += cp[off + t] + g;
            }
        }
        return _cPost.Forward(o, tFrames, maxThreads: maxThreads);
    }

    // ---------------------------------------------------------------- flow (reverse)

    private sealed class FlowBlock
    {
        public Conv1d Pre = null!, Post = null!, Cond = null!;
        public Conv1d[] InLayers = null!;
        public Conv1d[] ResSkip = null!;
        public FlowBlock(Dictionary<string, SafeTensor> t, string p)
        {
            Pre = new Conv1d(t, p + ".pre");
            Post = new Conv1d(t, p + ".post");
            Cond = new Conv1d(t, p + ".enc.cond_layer");
            InLayers = new Conv1d[FlowLayers];
            ResSkip = new Conv1d[FlowLayers];
            for (int i = 0; i < FlowLayers; i++)
            {
                InLayers[i] = new Conv1d(t, $"{p}.enc.in_layers.{i}");
                ResSkip[i] = new Conv1d(t, $"{p}.enc.res_skip_layers.{i}");
            }
        }
    }

    private static unsafe void FlipChannels(float[] x, int channels, int frames)
    {
        int half = channels / 2;
        fixed (float* xp = x)
        {
            for (int c = 0; c < half; c++)
            {
                float* pa = xp + (long)c * frames;
                float* pb = xp + (long)(channels - 1 - c) * frames;
                int t = 0;
                if (MathOps.HasAvx2Fma)
                {
                    for (; t + 8 <= frames; t += 8)
                    {
                        var va = Avx.LoadVector256(pa + t);
                        var vb = Avx.LoadVector256(pb + t);
                        Avx.Store(pa + t, vb);
                        Avx.Store(pb + t, va);
                    }
                }
                for (; t < frames; t++)
                {
                    float tmp = pa[t];
                    pa[t] = pb[t];
                    pb[t] = tmp;
                }
            }
        }
    }

    private static unsafe void FlowReverse(FlowBlock block, float[] x, int frames, float[] ge, ParallelOptions po,
        int maxThreads, float[] x0, float[] output, float[] acts)
    {
        int half = Hidden / 2;
        int halfElems = half * frames;
        Array.Copy(x, 0, x0, 0, halfElems);
        var h = block.Pre.Forward(x0, frames, maxThreads: maxThreads); // [192, T]
        FlowWn(block, h, frames, ge, po, maxThreads, output, acts);
        var m = block.Post.Forward(output, frames, maxThreads: maxThreads); // [96, T]
        fixed (float* xp = x, mp = m)
        {
            float* dst = xp + halfElems;
            int i = 0;
            if (MathOps.HasAvx2Fma)
            {
                for (; i + 8 <= halfElems; i += 8)
                    Avx.Store(dst + i, Avx.Subtract(Avx.LoadVector256(dst + i), Avx.LoadVector256(mp + i)));
            }
            for (; i < halfElems; i++) dst[i] -= mp[i];
        }
    }

    private static unsafe void FlowWn(FlowBlock block, float[] x, int frames, float[] ge, ParallelOptions po,
        int maxThreads, float[] output, float[] acts)
    {
        var g = block.Cond.Forward(ge, 1, maxThreads: maxThreads); // [1536]
        int halfLen = FlowHidden * frames;
        Array.Clear(output, 0, halfLen);
        for (int i = 0; i < FlowLayers; i++)
        {
            var xIn = block.InLayers[i].Forward(x, frames, maxThreads: maxThreads); // [384, T]
            int gOff = i * 2 * FlowHidden;
            if (MathOps.HasAvx2Fma && frames >= 8)
            {
                Parallel.For(0, FlowHidden, po, c =>
                {
                    float gt = g[gOff + c];
                    float gs = g[gOff + FlowHidden + c];
                    int io = c * frames;
                    int is2 = (FlowHidden + c) * frames;
                    fixed (float* xp = xIn, ap = acts)
                    {
                        float* srcA = xp + io;
                        float* srcB = xp + is2;
                        float* dst = ap + io;
                        var gtV = Vector256.Create(gt);
                        var gsV = Vector256.Create(gs);
                        var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                        var minNormal = Vector256.Create(1.17549435e-38f);
                        int t = 0;
                        for (; t + 8 <= frames; t += 8)
                        {
                            var a = MathOps.Tanh256(Avx.LoadVector256(srcA + t) + gtV);
                            var b = MathOps.Sigmoid256(Avx.LoadVector256(srcB + t) + gsV);
                            var p = Avx.Multiply(a, b);
                            var normMask = Avx.CompareGreaterThanOrEqual(Avx.And(p, absMask), minNormal);
                            Avx.Store(dst + t, Avx.And(p, normMask));
                        }
                        for (; t < frames; t++)
                        {
                            float p = MathF.Tanh(srcA[t] + gt) * MathOps.Sigmoid(srcB[t] + gs);
                            dst[t] = MathF.Abs(p) >= 1.17549435e-38f ? p : 0f;
                        }
                    }
                });
            }
            else
            {
                for (int c = 0; c < FlowHidden; c++)
                {
                    float gt = g[gOff + c];
                    float gs = g[gOff + FlowHidden + c];
                    int io = c * frames;
                    int is2 = (FlowHidden + c) * frames;
                    for (int t = 0; t < frames; t++)
                        acts[io + t] = MathF.Tanh(xIn[io + t] + gt) * MathOps.Sigmoid(xIn[is2 + t] + gs);
                }
            }
            var rs = block.ResSkip[i].Forward(acts, frames, maxThreads: maxThreads);
            if (i < FlowLayers - 1)
            {
                fixed (float* xp = x, op = output, rp = rs)
                {
                    int t = 0;
                    if (MathOps.HasAvx2Fma)
                    {
                        for (; t + 8 <= halfLen; t += 8)
                        {
                            Avx.Store(xp + t, Avx.Add(Avx.LoadVector256(xp + t), Avx.LoadVector256(rp + t)));
                            Avx.Store(op + t, Avx.Add(Avx.LoadVector256(op + t), Avx.LoadVector256(rp + halfLen + t)));
                        }
                    }
                    for (; t < halfLen; t++)
                    {
                        xp[t] += rp[t];
                        op[t] += rp[halfLen + t];
                    }
                }
            }
            else
            {
                AddInPlaceLen(output, rs, halfLen);
            }
        }
    }

    // ---------------------------------------------------------------- decoder (Generator)

    private sealed class VitsResBlock1
    {
        private readonly Conv1d[] _conv1 = new Conv1d[3];
        private readonly Conv1d[] _conv2 = new Conv1d[3];

        public VitsResBlock1(Dictionary<string, SafeTensor> t, string prefix, int[] dilations)
        {
            for (int i = 0; i < 3; i++)
            {
                _conv1[i] = new Conv1d(t, $"{prefix}.convs1.{i}", dilations[i]);
                _conv2[i] = new Conv1d(t, $"{prefix}.convs2.{i}");
            }
        }

        public void ForwardInto(float[] input, int frames, int length, float[] bufX, float[] bufH, ParallelOptions po, int maxThreads)
        {
            if (!ReferenceEquals(input, bufX))
                ParallelCopy(input, bufX, length, po);
            for (int i = 0; i < 3; i++)
            {
                _conv1[i].ForwardInto(bufX, frames, 0.1f, bufH, accumulate: false, maxThreads: maxThreads);
                _conv2[i].ForwardInto(bufH, frames, 0.1f, bufX, accumulate: true, maxThreads: maxThreads);
            }
        }
    }

    private unsafe float[] Decode(float[] z, int frames, float[] ge, ParallelOptions po, int maxThreads, DecodeWorkspace? ws, bool timing)
    {
        int maxLen = checked(DecChannels * frames);
        int tmpFrames = frames;
        for (int stage = 0; stage < 5; stage++)
        {
            tmpFrames = checked((tmpFrames - 1) * Rates[stage] - 2 * _upPaddings[stage] + _upKernels[stage]);
            int stageLen = checked(_ups[stage].OutChannels * tmpFrames);
            if (stageLen > maxLen) maxLen = stageLen;
        }

        DecodeWorkspace? owned = null;
        if (ws == null)
        {
            owned = new DecodeWorkspace();
            ws = owned;
        }
        ws.Ensure(maxLen);
        var bufIn = ws.BufIn;
        var bufSum = ws.BufSum;
        var bufX = ws.BufX;
        var bufH = ws.BufH;

        try
        {
            long t0 = timing ? Stopwatch.GetTimestamp() : 0;
            int curLen = checked(DecChannels * frames);
            _decPre.ForwardInto(z, frames, 0f, bufIn, accumulate: false, maxThreads: maxThreads);
            var cond = _decCond.Forward(ge, 1, maxThreads: maxThreads); // [768, 1]
            Parallel.For(0, DecChannels, po, c =>
            {
                float cb = cond[c];
                int off = c * frames;
                int t = 0;
                var cv = Vector256.Create(cb);
                fixed (float* xp = bufIn)
                {
                    if (MathOps.HasAvx2Fma)
                    {
                        for (; t + 8 <= frames; t += 8)
                            Avx.Store(xp + off + t, Avx.Add(Avx.LoadVector256(xp + off + t), cv));
                    }
                    for (; t < frames; t++) xp[off + t] += cb;
                }
            });
            if (timing)
                Console.WriteLine($"[sovits-dec] frames={frames} pre={Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F1}ms");

            int workFrames = frames;
            for (int stage = 0; stage < 5; stage++)
            {
                po.CancellationToken.ThrowIfCancellationRequested();
                LeakyInPlaceAvx(bufIn, curLen, 0.1f, po);
                long s0 = timing ? Stopwatch.GetTimestamp() : 0;
                int nextFrames = checked((workFrames - 1) * Rates[stage] - 2 * _upPaddings[stage] + _upKernels[stage]);
                int nextLen = checked(_ups[stage].OutChannels * nextFrames);
                _ups[stage].ForwardInto(bufIn, workFrames, bufSum, maxThreads: maxThreads);
                long s1 = timing ? Stopwatch.GetTimestamp() : 0;

                // Branch 2 runs in-place on upOut (bufSum) since upOut is unused afterward (zero copy).
                var upOut = bufSum;
                var accSum = bufIn;
                _resblocks[stage * 3].ForwardInto(upOut, nextFrames, nextLen, accSum, bufH, po, maxThreads);
                _resblocks[stage * 3 + 1].ForwardInto(upOut, nextFrames, nextLen, bufX, bufH, po, maxThreads);
                AddInPlaceAvx(accSum, bufX, nextLen, po);
                _resblocks[stage * 3 + 2].ForwardInto(upOut, nextFrames, nextLen, upOut, bufH, po, maxThreads);
                AddAndScaleAvx(accSum, upOut, nextLen, 1f / 3f, po);

                workFrames = nextFrames;
                curLen = nextLen;
                if (timing)
                    Console.WriteLine($"[sovits-dec] stage={stage} c={_ups[stage].OutChannels} frames={workFrames} ups={Stopwatch.GetElapsedTime(s0, s1).TotalMilliseconds:F1}ms res={Stopwatch.GetElapsedTime(s1).TotalMilliseconds:F1}ms");
            }
            LeakyInPlaceAvx(bufIn, curLen, 0.01f, po);
            long p0 = timing ? Stopwatch.GetTimestamp() : 0;
            var audio = new float[workFrames];
            _decPost.ForwardInto(bufIn, workFrames, 0f, audio, accumulate: false, maxThreads: maxThreads);
            TanhInPlaceAvx(audio, po);
            if (timing)
                Console.WriteLine($"[sovits-dec] post+tanh={Stopwatch.GetElapsedTime(p0).TotalMilliseconds:F1}ms total={Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F1}ms");
            return audio;
        }
        finally
        {
            owned?.Dispose();
        }
    }

    private static unsafe void ParallelCopy(float[] src, float[] dst, int len, ParallelOptions po)
    {
        if (len < 65536)
        {
            Array.Copy(src, 0, dst, 0, len);
            return;
        }
        const int chunk = 65536;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int count = Math.Min(chunk, len - start);
            fixed (float* sp = src, dp = dst)
                Buffer.MemoryCopy(sp + start, dp + start, (long)count * sizeof(float), (long)count * sizeof(float));
        });
    }

    private static unsafe void AddInPlaceAvx(float[] dst, float[] src, int len, ParallelOptions po)
    {
        if (!MathOps.HasAvx2Fma || len < 1024)
        {
            for (int i = 0; i < len; i++) dst[i] += src[i];
            return;
        }
        const int chunk = 16384;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            fixed (float* dp = dst, sp = src)
            {
                int i = start;
                for (; i + 8 <= end; i += 8)
                    Avx.Store(dp + i, Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i)));
                for (; i < end; i++) dp[i] += sp[i];
            }
        });
    }

    private static unsafe void AddAndScaleAvx(float[] dst, float[] src, int len, float scale, ParallelOptions po)
    {
        if (!MathOps.HasAvx2Fma || len < 1024)
        {
            for (int i = 0; i < len; i++) dst[i] = (dst[i] + src[i]) * scale;
            return;
        }
        const int chunk = 16384;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            var scaleV = Vector256.Create(scale);
            fixed (float* dp = dst, sp = src)
            {
                int i = start;
                for (; i + 8 <= end; i += 8)
                    Avx.Store(dp + i, Avx.Multiply(Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i)), scaleV));
                for (; i < end; i++) dp[i] = (dp[i] + src[i]) * scale;
            }
        });
    }

    private static unsafe void LeakyInPlaceAvx(float[] x, int len, float slope, ParallelOptions po)
    {
        if (!MathOps.HasAvx2Fma || len < 1024)
        {
            for (int i = 0; i < len; i++) if (x[i] < 0f) x[i] *= slope;
            return;
        }
        const int chunk = 16384;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            var zero = Vector256<float>.Zero;
            var slopeV = Vector256.Create(slope);
            fixed (float* xp = x)
            {
                int i = start;
                for (; i + 8 <= end; i += 8)
                {
                    var v = Avx.LoadVector256(xp + i);
                    Avx.Store(xp + i, Avx.BlendVariable(Avx.Multiply(v, slopeV), v, Avx.CompareGreaterThanOrEqual(v, zero)));
                }
                for (; i < end; i++) if (xp[i] < 0f) xp[i] *= slope;
            }
        });
    }

    private static unsafe void TanhInPlaceAvx(float[] x, ParallelOptions po)
    {
        int len = x.Length;
        if (!MathOps.HasAvx2Fma || len < 1024)
        {
            for (int i = 0; i < len; i++) x[i] = MathF.Tanh(x[i]);
            return;
        }
        const int chunk = 16384;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, po, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            fixed (float* xp = x)
            {
                int i = start;
                for (; i + 8 <= end; i += 8)
                    Avx.Store(xp + i, MathOps.Tanh256(Avx.LoadVector256(xp + i)));
                for (; i < end; i++) xp[i] = MathF.Tanh(xp[i]);
            }
        });
    }

    // ---------------------------------------------------------------- helpers

    private static float[] MatVecRowMajor(float[] x, int k, float[] w, int n, float[] bias, ParallelOptions po)
    {
        var y = new float[n];
        Parallel.For(0, n, po, o =>
        {
            unsafe
            {
                fixed (float* xp = x, wp = w, bp = bias)
                {
                    float* row = wp + (long)o * k;
                    float sum = 0;
                    int i = 0;
                    if (Avx2.IsSupported && Fma.IsSupported && k >= 32)
                    {
                        var a0 = Vector256<float>.Zero;
                        var a1 = Vector256<float>.Zero;
                        var a2 = Vector256<float>.Zero;
                        var a3 = Vector256<float>.Zero;
                        for (; i + 32 <= k; i += 32)
                        {
                            a0 = Fma.MultiplyAdd(Avx.LoadVector256(xp + i), Avx.LoadVector256(row + i), a0);
                            a1 = Fma.MultiplyAdd(Avx.LoadVector256(xp + i + 8), Avx.LoadVector256(row + i + 8), a1);
                            a2 = Fma.MultiplyAdd(Avx.LoadVector256(xp + i + 16), Avx.LoadVector256(row + i + 16), a2);
                            a3 = Fma.MultiplyAdd(Avx.LoadVector256(xp + i + 24), Avx.LoadVector256(row + i + 24), a3);
                        }
                        sum = Vector256.Sum((a0 + a1) + (a2 + a3));
                    }
                    for (; i < k; i++) sum += xp[i] * row[i];
                    y[o] = sum + bp[o];
                }
            }
        });
        return y;
    }

    private static float[] LinearAddPacked(float[] x, int rows, int k, float[] packedW, float[] bias, int n)
    {
        var y = new float[checked(rows * n)];
        NativeBlas.SgemmPackedB(rows, n, k, x, k, packedW, y, n, maxThreads: Math.Min(NativeBlas.Threads, 16));
        for (int r = 0; r < rows; r++)
        {
            int ro = r * n;
            for (int c = 0; c < n; c++) y[ro + c] += bias[c];
        }
        return y;
    }

    private static unsafe void Conv1dGluInPlace(Conv1d conv, float[] x, int frames)
    {
        var y = conv.Forward(x, frames);
        int c = y.Length / (2 * frames);
        fixed (float* xp = x, yp = y)
        {
            bool avx = MathOps.HasAvx2Fma && frames >= 8;
            for (int ch = 0; ch < c; ch++)
            {
                float* xd = xp + (long)ch * frames;
                float* y1 = yp + (long)ch * frames;
                float* y2 = yp + (long)(ch + c) * frames;
                int t = 0;
                if (avx)
                {
                    for (; t + 8 <= frames; t += 8)
                    {
                        var v = Fma.MultiplyAdd(Avx.LoadVector256(y1 + t),
                                                MathOps.Sigmoid256(Avx.LoadVector256(y2 + t)),
                                                Avx.LoadVector256(xd + t));
                        Avx.Store(xd + t, v);
                    }
                }
                for (; t < frames; t++) xd[t] += y1[t] * MathOps.Sigmoid(y2[t]);
            }
        }
    }

    private static void MishInPlace(float[] x)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            float sp = v > 20f ? v : MathF.Log(1f + MathF.Exp(v));
            x[i] = v * MathF.Tanh(sp);
        }
    }

    private static float[] Upsample2(float[] x, int channels, int frames)
    {
        int outFrames = checked(frames * 2);
        var y = new float[checked(channels * outFrames)];
        for (int c = 0; c < channels; c++)
        {
            int src = c * frames;
            int dst = c * outFrames;
            for (int t = 0; t < frames; t++)
            {
                float v = x[src + t];
                y[dst + 2 * t] = v;
                y[dst + 2 * t + 1] = v;
            }
        }
        return y;
    }

    private static unsafe void TransposeCToT(float[] src, int channels, int frames, float[] dst)
    {
        fixed (float* sp = src, dp = dst)
        {
            for (int t = 0; t < frames; t++)
            {
                float* dRow = dp + (long)t * channels;
                for (int c = 0; c < channels; c++)
                    dRow[c] = sp[(long)c * frames + t];
            }
        }
    }

    private static unsafe void TransposeTToC(float[] srcTM, int channels, int frames, float[] dst)
    {
        fixed (float* sp = srcTM, dp = dst)
        {
            for (int c = 0; c < channels; c++)
            {
                float* dRow = dp + (long)c * frames;
                for (int t = 0; t < frames; t++)
                    dRow[t] = sp[(long)t * channels + c];
            }
        }
    }

    private static unsafe void AddInPlace(float[] dst, float[] src) => AddInPlaceLen(dst, src, dst.Length);

    private static unsafe void AddInPlaceLen(float[] dst, float[] src, int len)
    {
        fixed (float* dp = dst, sp = src)
        {
            int i = 0;
            if (MathOps.HasAvx2Fma)
            {
                for (; i + 8 <= len; i += 8)
                    Avx.Store(dp + i, Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i)));
            }
            for (; i < len; i++) dp[i] += sp[i];
        }
    }

    private static unsafe void SoftmaxRowAvx2(float* row, int len)
    {
        var vmax = Vector256.Create(float.NegativeInfinity);
        int j = 0;
        for (; j + 8 <= len; j += 8)
            vmax = Avx.Max(vmax, Avx.LoadVector256(row + j));
        float max = HorizontalMax(vmax);
        for (; j < len; j++) if (row[j] > max) max = row[j];

        var maxV = Vector256.Create(max);
        var sumD = Vector256<double>.Zero;
        j = 0;
        for (; j + 8 <= len; j += 8)
        {
            var e = MathOps.Exp256(Avx.Subtract(Avx.LoadVector256(row + j), maxV));
            Avx.Store(row + j, e);
            var lo = Avx.ConvertToVector256Double(e.GetLower());
            var hi = Avx.ConvertToVector256Double(e.GetUpper());
            sumD = Avx.Add(sumD, Avx.Add(lo, hi));
        }
        double sum = Vector256.Sum(sumD);
        for (; j < len; j++)
        {
            float e = MathF.Exp(row[j] - max);
            row[j] = e;
            sum += e;
        }
        float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
        var invV = Vector256.Create(inv);
        j = 0;
        for (; j + 8 <= len; j += 8)
            Avx.Store(row + j, Avx.Multiply(Avx.LoadVector256(row + j), invV));
        for (; j < len; j++) row[j] *= inv;
    }

    private static float HorizontalSum(Vector256<float> v)
    {
        var s = Avx.Add(v, Avx.Permute2x128(v, v, 0x01));
        s = Avx.Add(s, Avx.Shuffle(s, s, 0x4E));
        return s.ToScalar() + s.GetElement(1);
    }

    private static float HorizontalMax(Vector256<float> v)
    {
        var s = Avx.Max(v, Avx.Permute2x128(v, v, 0x01));
        s = Avx.Max(s, Avx.Shuffle(s, s, 0x4E));
        var lo = s.GetLower();
        var hi = s.GetUpper();
        return MathF.Max(MathF.Max(lo.ToScalar(), lo.GetElement(1)), MathF.Max(hi.ToScalar(), hi.GetElement(1)));
    }

    private static float[] GaussianNoise(int count, ulong seed)
    {
        var result = new float[count];
        ulong state = seed;
        int i = 0;
        while (i < count)
        {
            double u1 = NextUnit(ref state);
            double u2 = NextUnit(ref state);
            double r = Math.Sqrt(-2.0 * Math.Log(Math.Max(u1, 1e-12)));
            double theta = 2.0 * Math.PI * u2;
            result[i++] = (float)(r * Math.Cos(theta));
            if (i < count) result[i++] = (float)(r * Math.Sin(theta));
        }
        return result;
    }

    private static double NextUnit(ref ulong state)
    {
        state += 0x9E3779B97F4A7C15UL;
        ulong z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        z ^= z >> 31;
        return ((z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    // ---------------------------------------------------------------- Conformer encoder

    private sealed class ConformerLayer
    {
        public required Conv1d Q, K, V, O;
        public required float[] RelK, RelV;
        public required float[] Norm1Gamma, Norm1Beta, Norm2Gamma, Norm2Beta;
        public required Conv1d Ffn1, Ffn2;
    }

    private sealed class ConformerEncoder
    {
        private readonly ConformerLayer[] _layers;

        public ConformerEncoder(Dictionary<string, SafeTensor> t, string prefix, int layerCount)
        {
            _layers = new ConformerLayer[layerCount];
            for (int i = 0; i < layerCount; i++)
            {
                string a = $"{prefix}.attn_layers.{i}";
                _layers[i] = new ConformerLayer
                {
                    Q = new Conv1d(t, $"{a}.conv_q"),
                    K = new Conv1d(t, $"{a}.conv_k"),
                    V = new Conv1d(t, $"{a}.conv_v"),
                    O = new Conv1d(t, $"{a}.conv_o"),
                    RelK = Tensor(t, $"{a}.emb_rel_k", 1, 9, 96),
                    RelV = Tensor(t, $"{a}.emb_rel_v", 1, 9, 96),
                    Norm1Gamma = Tensor(t, $"{prefix}.norm_layers_1.{i}.gamma", 192),
                    Norm1Beta = Tensor(t, $"{prefix}.norm_layers_1.{i}.beta", 192),
                    Norm2Gamma = Tensor(t, $"{prefix}.norm_layers_2.{i}.gamma", 192),
                    Norm2Beta = Tensor(t, $"{prefix}.norm_layers_2.{i}.beta", 192),
                    Ffn1 = new Conv1d(t, $"{prefix}.ffn_layers.{i}.conv_1"),
                    Ffn2 = new Conv1d(t, $"{prefix}.ffn_layers.{i}.conv_2"),
                };
            }
        }

        private static float[] Tensor(Dictionary<string, SafeTensor> t, string name, params int[] shape)
        {
            if (!t.TryGetValue(name, out var st)) throw new InvalidDataException($"sovits missing {name}");
            if (st.Shape.Length != shape.Length) throw new InvalidDataException($"{name}: rank mismatch");
            for (int i = 0; i < shape.Length; i++)
                if (st.Shape[i] != shape[i]) throw new InvalidDataException($"{name}: shape mismatch");
            return st.Data;
        }

        public float[] Forward(float[] x, int frames, ParallelOptions po, int maxThreads = 0)
        {
            foreach (var layer in _layers)
            {
                var y = Attention(layer, x, frames, po, maxThreads);
                AddInPlace(x, y);
                LayerNorm(x, frames, Hidden, layer.Norm1Gamma, layer.Norm1Beta, po);

                var f = layer.Ffn1.Forward(x, frames, maxThreads: maxThreads);
                ReluInPlace(f);
                f = layer.Ffn2.Forward(f, frames, maxThreads: maxThreads);
                AddInPlace(x, f);
                LayerNorm(x, frames, Hidden, layer.Norm2Gamma, layer.Norm2Beta, po);
            }
            return x;
        }

        private static unsafe void ReluInPlace(float[] data)
        {
            int len = data.Length;
            fixed (float* dp = data)
            {
                int i = 0;
                if (MathOps.HasAvx2Fma)
                {
                    var zero = Vector256<float>.Zero;
                    for (; i + 8 <= len; i += 8)
                        Avx.Store(dp + i, Avx.Max(Avx.LoadVector256(dp + i), zero));
                }
                for (; i < len; i++) if (dp[i] < 0f) dp[i] = 0f;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe float[] Attention(ConformerLayer layer, float[] x, int frames, ParallelOptions po, int maxThreads)
        {
            var q = layer.Q.Forward(x, frames, maxThreads: maxThreads);
            var k = layer.K.Forward(x, frames, maxThreads: maxThreads);
            var v = layer.V.Forward(x, frames, maxThreads: maxThreads);
            var qt = ArrayPool<float>.Shared.Rent(frames * Hidden);
            var kt = ArrayPool<float>.Shared.Rent(frames * Hidden);
            var vt = ArrayPool<float>.Shared.Rent(frames * Hidden);
            var attnT = ArrayPool<float>.Shared.Rent(frames * Hidden);
            var attn = new float[Hidden * frames];
            try
            {
                TransposeCToT(q, Hidden, frames, qt);
                TransposeCToT(k, Hidden, frames, kt);
                TransposeCToT(v, Hidden, frames, vt);

                float scale = 1f / MathF.Sqrt(HeadDim);
                bool avx = MathOps.HasAvx2Fma;
                Parallel.For(0, Heads * frames, po, task =>
                {
                    int h = task / frames;
                    int i = task % frames;
                    int ho = h * HeadDim;
                    var scores = _threadScores;
                    if (scores == null || scores.Length < frames)
                    {
                        scores = new float[frames];
                        _threadScores = scores;
                    }
                    fixed (float* qp = qt, kp = kt, vp = vt, ap = attnT, sc = scores, rkp = layer.RelK, rvp = layer.RelV)
                    {
                        float* qr = qp + (long)i * Hidden + ho;
                        if (avx)
                        {
                            Span<float> relBias = stackalloc float[RelCount];
                            for (int rel = 0; rel < RelCount; rel++)
                            {
                                float* rk = rkp + rel * HeadDim;
                                var r0 = Avx.Multiply(Avx.LoadVector256(qr), Avx.LoadVector256(rk));
                                var r1 = Avx.Multiply(Avx.LoadVector256(qr + 8), Avx.LoadVector256(rk + 8));
                                var r2 = Avx.Multiply(Avx.LoadVector256(qr + 16), Avx.LoadVector256(rk + 16));
                                r0 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 24), Avx.LoadVector256(rk + 24), r0);
                                r1 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 32), Avx.LoadVector256(rk + 32), r1);
                                r2 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 40), Avx.LoadVector256(rk + 40), r2);
                                r0 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 48), Avx.LoadVector256(rk + 48), r0);
                                r1 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 56), Avx.LoadVector256(rk + 56), r1);
                                r2 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 64), Avx.LoadVector256(rk + 64), r2);
                                r0 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 72), Avx.LoadVector256(rk + 72), r0);
                                r1 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 80), Avx.LoadVector256(rk + 80), r1);
                                r2 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 88), Avx.LoadVector256(rk + 88), r2);
                                relBias[rel] = HorizontalSum(r0 + r1 + r2) * scale;
                            }
                            for (int j = 0; j < frames; j++)
                            {
                                float* kr = kp + (long)j * Hidden + ho;
                                var a0 = Avx.Multiply(Avx.LoadVector256(qr), Avx.LoadVector256(kr));
                                var a1 = Avx.Multiply(Avx.LoadVector256(qr + 8), Avx.LoadVector256(kr + 8));
                                var a2 = Avx.Multiply(Avx.LoadVector256(qr + 16), Avx.LoadVector256(kr + 16));
                                a0 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 24), Avx.LoadVector256(kr + 24), a0);
                                a1 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 32), Avx.LoadVector256(kr + 32), a1);
                                a2 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 40), Avx.LoadVector256(kr + 40), a2);
                                a0 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 48), Avx.LoadVector256(kr + 48), a0);
                                a1 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 56), Avx.LoadVector256(kr + 56), a1);
                                a2 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 64), Avx.LoadVector256(kr + 64), a2);
                                a0 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 72), Avx.LoadVector256(kr + 72), a0);
                                a1 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 80), Avx.LoadVector256(kr + 80), a1);
                                a2 = Fma.MultiplyAdd(Avx.LoadVector256(qr + 88), Avx.LoadVector256(kr + 88), a2);
                                float s = HorizontalSum(a0 + a1 + a2) * scale;
                                int rel = j - i + Window;
                                if ((uint)rel < RelCount) s += relBias[rel];
                                sc[j] = s;
                            }
                            SoftmaxRowAvx2(sc, frames);

                            var o0 = Vector256<float>.Zero; var o1 = Vector256<float>.Zero;
                            var o2 = Vector256<float>.Zero; var o3 = Vector256<float>.Zero;
                            var o4 = Vector256<float>.Zero; var o5 = Vector256<float>.Zero;
                            var o6 = Vector256<float>.Zero; var o7 = Vector256<float>.Zero;
                            var o8 = Vector256<float>.Zero; var o9 = Vector256<float>.Zero;
                            var o10 = Vector256<float>.Zero; var o11 = Vector256<float>.Zero;
                            for (int j = 0; j < frames; j++)
                            {
                                var pv = Avx.BroadcastScalarToVector256(sc + j);
                                float* vr = vp + (long)j * Hidden + ho;
                                o0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), o0);
                                o1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), o1);
                                o2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), o2);
                                o3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), o3);
                                o4 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 32), o4);
                                o5 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 40), o5);
                                o6 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 48), o6);
                                o7 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 56), o7);
                                o8 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 64), o8);
                                o9 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 72), o9);
                                o10 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 80), o10);
                                o11 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 88), o11);
                            }
                            for (int rel = 0; rel < RelCount; rel++)
                            {
                                int j = i + rel - Window;
                                if ((uint)j >= (uint)frames) continue;
                                var pv = Avx.BroadcastScalarToVector256(sc + j);
                                float* rv = rvp + rel * HeadDim;
                                o0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 0), o0);
                                o1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 8), o1);
                                o2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 16), o2);
                                o3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 24), o3);
                                o4 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 32), o4);
                                o5 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 40), o5);
                                o6 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 48), o6);
                                o7 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 56), o7);
                                o8 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 64), o8);
                                o9 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 72), o9);
                                o10 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 80), o10);
                                o11 = Fma.MultiplyAdd(pv, Avx.LoadVector256(rv + 88), o11);
                            }
                            float* orow = ap + (long)i * Hidden + ho;
                            Avx.Store(orow + 0, o0); Avx.Store(orow + 8, o1);
                            Avx.Store(orow + 16, o2); Avx.Store(orow + 24, o3);
                            Avx.Store(orow + 32, o4); Avx.Store(orow + 40, o5);
                            Avx.Store(orow + 48, o6); Avx.Store(orow + 56, o7);
                            Avx.Store(orow + 64, o8); Avx.Store(orow + 72, o9);
                            Avx.Store(orow + 80, o10); Avx.Store(orow + 88, o11);
                        }
                        else
                        {
                            float max = float.NegativeInfinity;
                            for (int j = 0; j < frames; j++)
                            {
                                float* kr = kp + (long)j * Hidden + ho;
                                float dot = 0;
                                for (int d = 0; d < HeadDim; d++) dot += qr[d] * kr[d];
                                dot *= scale;
                                int rel = j - i + Window;
                                if ((uint)rel < RelCount)
                                {
                                    float* rk = rkp + rel * HeadDim;
                                    float rdot = 0;
                                    for (int d = 0; d < HeadDim; d++) rdot += qr[d] * rk[d];
                                    dot += rdot * scale;
                                }
                                sc[j] = dot;
                                if (dot > max) max = dot;
                            }
                            float sum = 0;
                            for (int j = 0; j < frames; j++)
                            {
                                float e = MathF.Exp(sc[j] - max);
                                sc[j] = e;
                                sum += e;
                            }
                            float invSum = 1f / sum;
                            float* orow = ap + (long)i * Hidden + ho;
                            for (int d = 0; d < HeadDim; d++)
                            {
                                float acc = 0;
                                for (int j = 0; j < frames; j++) acc += sc[j] * vp[(long)j * Hidden + ho + d];
                                for (int rel = 0; rel < RelCount; rel++)
                                {
                                    int j = i + rel - Window;
                                    if ((uint)j < (uint)frames) acc += sc[j] * rvp[rel * HeadDim + d];
                                }
                                orow[d] = acc * invSum;
                            }
                        }
                    }
                });
                TransposeTToC(attnT, Hidden, frames, attn);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(qt);
                ArrayPool<float>.Shared.Return(kt);
                ArrayPool<float>.Shared.Return(vt);
                ArrayPool<float>.Shared.Return(attnT);
            }
            return layer.O.Forward(attn, frames, maxThreads: maxThreads);
        }

        private static unsafe void LayerNorm(float[] x, int frames, int channels, float[] gamma, float[] beta, ParallelOptions po)
        {
            const float eps = 1e-5f;
            if (MathOps.HasAvx2Fma && frames >= 8)
            {
                int vecBlocks = frames / 8;
                Parallel.For(0, vecBlocks, po, b =>
                {
                    int t = b * 8;
                    fixed (float* xp = x, gp = gamma, bp = beta)
                    {
                        var sum0 = Vector256<double>.Zero;
                        var sum1 = Vector256<double>.Zero;
                        for (int c = 0; c < channels; c++)
                        {
                            var v8 = Avx.LoadVector256(xp + (long)c * frames + t);
                            sum0 = Avx.Add(sum0, Avx.ConvertToVector256Double(v8.GetLower()));
                            sum1 = Avx.Add(sum1, Avx.ConvertToVector256Double(v8.GetUpper()));
                        }
                        var invCh = Vector256.Create(1.0 / channels);
                        var mean0 = Avx.Multiply(sum0, invCh);
                        var mean1 = Avx.Multiply(sum1, invCh);
                        var var0 = Vector256<double>.Zero;
                        var var1 = Vector256<double>.Zero;
                        for (int c = 0; c < channels; c++)
                        {
                            var v8 = Avx.LoadVector256(xp + (long)c * frames + t);
                            var d0 = Avx.Subtract(Avx.ConvertToVector256Double(v8.GetLower()), mean0);
                            var d1 = Avx.Subtract(Avx.ConvertToVector256Double(v8.GetUpper()), mean1);
                            var0 = Fma.MultiplyAdd(d0, d0, var0);
                            var1 = Fma.MultiplyAdd(d1, d1, var1);
                        }
                        var meanF = Vector256.Create(Avx.ConvertToVector128Single(mean0), Avx.ConvertToVector128Single(mean1));
                        var v0f = Avx.ConvertToVector128Single(Avx.Multiply(var0, invCh));
                        var v1f = Avx.ConvertToVector128Single(Avx.Multiply(var1, invCh));
                        var varF = Vector256.Create(v0f, v1f);
                        var invStd = Avx.Divide(Vector256<float>.One, Avx.Sqrt(Avx.Add(varF, Vector256.Create(eps))));
                        for (int c = 0; c < channels; c++)
                        {
                            float* p = xp + (long)c * frames + t;
                            var n = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(p), meanF), invStd);
                            Avx.Store(p, Fma.MultiplyAdd(n, Vector256.Create(gp[c]), Vector256.Create(bp[c])));
                        }
                    }
                });
                int tailStart = vecBlocks * 8;
                for (int t = tailStart; t < frames; t++)
                    LayerNormScalarFrame(x, frames, channels, gamma, beta, t, eps);
                return;
            }
            Parallel.For(0, frames, po, t => LayerNormScalarFrame(x, frames, channels, gamma, beta, t, eps));
        }

        private static void LayerNormScalarFrame(float[] x, int frames, int channels, float[] gamma, float[] beta, int t, float eps)
        {
            double sum = 0;
            for (int c = 0; c < channels; c++) sum += x[c * frames + t];
            double mean = sum / channels;
            double var = 0;
            for (int c = 0; c < channels; c++)
            {
                double d = x[c * frames + t] - mean;
                var += d * d;
            }
            float inv = 1f / MathF.Sqrt((float)(var / channels) + eps);
            float meanF = (float)mean;
            for (int c = 0; c < channels; c++)
            {
                int idx = c * frames + t;
                x[idx] = (x[idx] - meanF) * inv * gamma[c] + beta[c];
            }
        }
    }
}

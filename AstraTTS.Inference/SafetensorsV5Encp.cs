using System.Diagnostics;
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>
/// Pure managed implementation of the V5 <c>v5_encp.onnx</c> condition encoder (decode_encp).
/// Inputs are channel-major float arrays matching the ONNX tensor layouts; all computation is F32.
/// </summary>
public sealed class SafetensorsV5Encp : IV5Encp
{
    private const int Hidden = 192;
    private const int Filter = 768;
    private const int Heads = 2;
    private const int HeadDim = 96;
    private const int Window = 4;
    private const int RelCount = 2 * Window + 1; // 9
    private const int MrteHidden = 512;
    private const int MrteHeads = 4;
    private const int MrteHeadDim = 128;
    private const int WnHidden = 512;
    private const int WnLayers = 8;
    private const int WnKernel = 5;

    private readonly Dictionary<string, SafeTensor> _t;
    private readonly float[] _codebook;          // [1024, 768]
    private readonly float[] _textEmbedding;     // [732, 192]
    private readonly Conv1d _sslProj;            // 768 -> 192
    private readonly ConformerEncoder _encoderSsl;
    private readonly ConformerEncoder _encoderText;
    private readonly ConformerEncoder _encoder2;
    private readonly Conv1d _cPre;               // 192 -> 512
    private readonly Conv1d _textPre;            // 192 -> 512
    private readonly Conv1d _crossQ, _crossK, _crossV, _crossO;
    private readonly Conv1d _cPost;              // 512 -> 192
    private readonly Conv1d _bridge;             // 192 -> 512
    private readonly Conv1d _wnPre;              // 512 -> 512
    private readonly Conv1d _wnCond;             // 512 -> 8192
    private readonly Conv1d[] _wnIn = new Conv1d[WnLayers];
    private readonly Conv1d[] _wnResSkip = new Conv1d[WnLayers];
    private readonly Conv1d _wnProj;             // 512 -> 512
    private readonly float[] _refW0, _refB0, _refW3, _refB3;
    private readonly Conv1d _refTemporal0, _refTemporal1;
    private readonly float[] _refWq, _refBq, _refWk, _refBk, _refWv, _refBv, _refWfc, _refBfc;
    private readonly float[] _refWout, _refBout;

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsV5Encp Load(string path, int? blasThreads = null)
    {
        NativeBlas.Initialize(blasThreads);
        var tensors = SafeTensorFile.LoadV5Encp(path);
        return new SafetensorsV5Encp(tensors);
    }

    private SafetensorsV5Encp(Dictionary<string, SafeTensor> tensors)
    {
        _t = tensors;
        Require("quantizer.vq.layers.0._codebook.embed", 1024, 768);
        _codebook = tensors["quantizer.vq.layers.0._codebook.embed"].Data;
        Require("enc_p.text_embedding.weight", 732, Hidden);
        _textEmbedding = tensors["enc_p.text_embedding.weight"].Data;

        Require("ref_enc.spectral.0.fc.weight", 704, 128);
        Require("ref_enc.spectral.0.fc.bias", 128);
        _refW0 = tensors["ref_enc.spectral.0.fc.weight"].Data;
        _refB0 = tensors["ref_enc.spectral.0.fc.bias"].Data;
        Require("ref_enc.spectral.3.fc.weight", 128, 128);
        Require("ref_enc.spectral.3.fc.bias", 128);
        _refW3 = tensors["ref_enc.spectral.3.fc.weight"].Data;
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
        _refWq = tensors["ref_enc.slf_attn.w_qs.weight"].Data;
        _refBq = tensors["ref_enc.slf_attn.w_qs.bias"].Data;
        _refWk = tensors["ref_enc.slf_attn.w_ks.weight"].Data;
        _refBk = tensors["ref_enc.slf_attn.w_ks.bias"].Data;
        _refWv = tensors["ref_enc.slf_attn.w_vs.weight"].Data;
        _refBv = tensors["ref_enc.slf_attn.w_vs.bias"].Data;
        _refWfc = tensors["ref_enc.slf_attn.fc.weight"].Data;
        _refBfc = tensors["ref_enc.slf_attn.fc.bias"].Data;
        Require("ref_enc.fc.fc.weight", 128, 512);
        Require("ref_enc.fc.fc.bias", 512);
        _refWout = tensors["ref_enc.fc.fc.weight"].Data;
        _refBout = tensors["ref_enc.fc.fc.bias"].Data;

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

        _bridge = new Conv1d(tensors, "bridge.0");
        _wnPre = new Conv1d(tensors, "wns1.pre");
        _wnCond = new Conv1d(tensors, "wns1.enc.cond_layer");
        for (int i = 0; i < WnLayers; i++)
        {
            _wnIn[i] = new Conv1d(tensors, $"wns1.enc.in_layers.{i}");
            _wnResSkip[i] = new Conv1d(tensors, $"wns1.enc.res_skip_layers.{i}");
        }
        _wnProj = new Conv1d(tensors, "wns1.proj");
    }

    private void Require(string name, params int[] shape)
    {
        if (!_t.TryGetValue(name, out var st))
            throw new InvalidDataException($"v5_encp bundle missing tensor {name}");
        if (st.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: rank {st.Shape.Length} != {shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (st.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: shape [{string.Join(",", st.Shape)}] != [{string.Join(",", shape)}]");
    }

    public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen)
    {
        if (promptSemantic.Length == 0) throw new ArgumentException("prompt semantic codes empty");
        if (targetSemantic.Length == 0) throw new ArgumentException("target semantic codes empty");
        if (promptPhones.Length == 0 || targetPhones.Length == 0) throw new ArgumentException("phones empty");
        if (referSpecLen <= 0) throw new ArgumentException("referSpecLen must be positive");
        if (referSpec.Length < 1025 * referSpecLen)
            throw new ArgumentException("referSpec too short for 1025 channels");

        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_ENCP_TIMING") == "1";
        var sw = timing ? Stopwatch.StartNew() : null;
        var ge = RefEncode(referSpec, referSpecLen);
        double tRef = sw?.Elapsed.TotalMilliseconds ?? 0;
        sw?.Restart();
        var feaRef = DecodeEncp(promptSemantic, promptPhones, ge, timing, "ref");
        double tRefDec = sw?.Elapsed.TotalMilliseconds ?? 0;
        sw?.Restart();
        var feaTodo = DecodeEncp(targetSemantic, targetPhones, ge, timing, "todo");
        if (sw != null)
            Console.WriteLine($"[encp] Tp={promptSemantic.Length} Tt={targetSemantic.Length} Tr={referSpecLen} ref={tRef:F1}ms refDec={tRefDec:F1}ms todoDec={sw.Elapsed.TotalMilliseconds:F1}ms");
        return (feaRef, promptSemantic.Length * 4, feaTodo, targetSemantic.Length * 4, ge);
    }

    // ---------------------------------------------------------------- reference style encoder

    private float[] RefEncode(float[] referSpec, int frames)
    {
        // Channel-major [1025, T] -> time-major [T, 704] (first 704 linear-spectrogram channels).
        var x = new float[frames * 704];
        for (int t = 0; t < frames; t++)
        {
            int dst = t * 704;
            for (int c = 0; c < 704; c++) x[dst + c] = referSpec[c * frames + t];
        }
        x = LinearAdd(x, frames, 704, _refW0, _refB0, 128);
        MishInPlace(x);
        x = LinearAdd(x, frames, 128, _refW3, _refB3, 128);
        MishInPlace(x);

        // Temporal Conv1dGLU x2 (channel-major [128, T]).
        var cm = new float[128 * frames];
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < 128; c++) cm[c * frames + t] = x[t * 128 + c];
        Conv1dGluInPlace(_refTemporal0, cm, frames);
        Conv1dGluInPlace(_refTemporal1, cm, frames);

        // Back to time-major [T, 128].
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < 128; c++) x[t * 128 + c] = cm[c * frames + t];

        // Self-attention: 2 heads x 64, temperature sqrt(d_model)=sqrt(128).
        var q = LinearAdd(x, frames, 128, _refWq, _refBq, 128);
        var k = LinearAdd(x, frames, 128, _refWk, _refBk, 128);
        var v = LinearAdd(x, frames, 128, _refWv, _refBv, 128);
        var attn = new float[frames * 128];
        float invTemp = 1f / MathF.Sqrt(128f);
        Parallel.For(0, frames, i =>
        {
            Span<float> scores = frames <= 1024 ? stackalloc float[frames] : new float[frames];
            for (int h = 0; h < 2; h++)
            {
                int ho = h * 64;
                int qi = i * 128 + ho;
                float max = float.NegativeInfinity;
                for (int j = 0; j < frames; j++)
                {
                    int kj = j * 128 + ho;
                    float dot = 0;
                    for (int d = 0; d < 64; d++) dot += q[qi + d] * k[kj + d];
                    dot *= invTemp;
                    scores[j] = dot;
                    if (dot > max) max = dot;
                }
                float sum = 0;
                for (int j = 0; j < frames; j++)
                {
                    float e = MathF.Exp(scores[j] - max);
                    scores[j] = e;
                    sum += e;
                }
                float invSum = 1f / sum;
                int oi = i * 128 + ho;
                for (int d = 0; d < 64; d++)
                {
                    float acc = 0;
                    for (int j = 0; j < frames; j++)
                        acc += scores[j] * v[j * 128 + ho + d];
                    attn[oi + d] = acc * invSum;
                }
            }
        });
        var proj = LinearAdd(attn, frames, 128, _refWfc, _refBfc, 128);
        for (int i = 0; i < x.Length; i++) x[i] = proj[i] + x[i];

        // fc LinearNorm 128 -> 512 and temporal average pool.
        var feats = LinearAdd(x, frames, 128, _refWout, _refBout, 512);
        var ge = new float[512];
        float invFrames = 1f / frames;
        for (int t = 0; t < frames; t++)
        {
            int off = t * 512;
            for (int c = 0; c < 512; c++) ge[c] += feats[off + c];
        }
        for (int c = 0; c < 512; c++) ge[c] *= invFrames;
        return ge;
    }

    private static void Conv1dGluInPlace(Conv1d conv, float[] x, int frames)
    {
        var y = conv.Forward(x, frames); // [2*C, T]
        int c = y.Length / (2 * frames);
        for (int ch = 0; ch < c; ch++)
        {
            int xo = ch * frames;
            int y1 = ch * frames;
            int y2 = (ch + c) * frames;
            for (int t = 0; t < frames; t++)
                x[xo + t] += y[y1 + t] * MathOps.Sigmoid(y[y2 + t]);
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

    private static float[] LinearAdd(float[] x, int rows, int k, float[] w, float[] bias, int n)
    {
        var y = new float[checked(rows * n)];
        NativeBlas.Sgemm(rows, n, k, x, k, w, n, y, n);
        for (int r = 0; r < rows; r++)
        {
            int ro = r * n;
            for (int c = 0; c < n; c++) y[ro + c] += bias[c];
        }
        return y;
    }

    // ---------------------------------------------------------------- decode_encp

    private float[] DecodeEncp(long[] codes, long[] phones, float[] ge, bool timing = false, string tag = "")
    {
        var sw = timing ? Stopwatch.StartNew() : null;
        double tQuant = 0, tSsl = 0, tEncSsl = 0, tText = 0, tMrte = 0, tEnc2 = 0, tBridge = 0, tWn = 0;
        void Mark(ref double slot) { if (sw != null) { slot = sw.Elapsed.TotalMilliseconds; sw.Restart(); } }
        int codeFrames = codes.Length;
        // quantizer.decode: gather codebook -> channel-major [768, T], then nearest x2.
        var q = new float[768 * codeFrames];
        for (int t = 0; t < codeFrames; t++)
        {
            long id = codes[t];
            if (id < 0 || id >= 1024) throw new ArgumentException($"semantic code out of range: {id}");
            int src = (int)id * 768;
            for (int c = 0; c < 768; c++) q[c * codeFrames + t] = _codebook[src + c];
        }
        var y = Upsample2(q, 768, codeFrames); // [768, 2*T]
        int frames = codeFrames * 2;
        Mark(ref tQuant);

        y = _sslProj.Forward(y, frames);       // [192, 2*T]
        Mark(ref tSsl);
        y = _encoderSsl.Forward(y, frames);
        Mark(ref tEncSsl);

        int phoneFrames = phones.Length;
        var text = new float[Hidden * phoneFrames];
        for (int p = 0; p < phoneFrames; p++)
        {
            long id = phones[p];
            if (id < 0 || id >= 732) throw new ArgumentException($"phone id out of range: {id}");
            int src = (int)id * Hidden;
            for (int c = 0; c < Hidden; c++) text[c * phoneFrames + p] = _textEmbedding[src + c];
        }
        text = _encoderText.Forward(text, phoneFrames);
        Mark(ref tText);

        y = Mrte(y, frames, text, phoneFrames, ge);
        Mark(ref tMrte);
        y = _encoder2.Forward(y, frames);
        Mark(ref tEnc2);

        y = _bridge.Forward(y, frames);        // [512, 2*T]
        for (int i = 0; i < y.Length; i++) if (y[i] < 0f) y[i] *= 0.01f; // LeakyReLU(0.01)

        y = Upsample2(y, 512, frames);         // [512, 4*T]
        int outFrames = frames * 2;
        Mark(ref tBridge);

        y = _wnPre.Forward(y, outFrames);      // [512, 4*T]
        y = WnForward(y, outFrames, ge);
        y = _wnProj.Forward(y, outFrames);
        Mark(ref tWn);
        if (sw != null)
            Console.WriteLine($"[encp:{tag}] frames={outFrames} quant={tQuant:F1} sslProj={tSsl:F1} encSsl={tEncSsl:F1} encText={tText:F1} mrte={tMrte:F1} enc2={tEnc2:F1} bridge={tBridge:F1} wn={tWn:F1}");
        return y;
    }

    private float[] Mrte(float[] sslEnc, int tFrames, float[] textEnc, int pFrames, float[] ge)
    {
        var cPre = _cPre.Forward(sslEnc, tFrames);        // [512, T]
        var textPre = _textPre.Forward(textEnc, pFrames); // [512, P]
        var q = _crossQ.Forward(cPre, tFrames);           // [512, T]
        var k = _crossK.Forward(textPre, pFrames);        // [512, P]
        var v = _crossV.Forward(textPre, pFrames);        // [512, P]

        var attn = new float[MrteHidden * tFrames];
        float scale = 1f / MathF.Sqrt(MrteHeadDim);
        Parallel.For(0, tFrames, i =>
        {
            Span<float> scores = pFrames <= 1024 ? stackalloc float[pFrames] : new float[pFrames];
            for (int h = 0; h < MrteHeads; h++)
            {
                int ho = h * MrteHeadDim;
                int qo = i; // channel-major index: (ho + d) * tFrames + i
                float max = float.NegativeInfinity;
                for (int j = 0; j < pFrames; j++)
                {
                    float dot = 0;
                    for (int d = 0; d < MrteHeadDim; d++)
                        dot += q[(ho + d) * tFrames + i] * k[(ho + d) * pFrames + j];
                    dot *= scale;
                    scores[j] = dot;
                    if (dot > max) max = dot;
                }
                float sum = 0;
                for (int j = 0; j < pFrames; j++)
                {
                    float e = MathF.Exp(scores[j] - max);
                    scores[j] = e;
                    sum += e;
                }
                float invSum = 1f / sum;
                for (int d = 0; d < MrteHeadDim; d++)
                {
                    float acc = 0;
                    int ko = (ho + d) * pFrames;
                    for (int j = 0; j < pFrames; j++) acc += scores[j] * v[ko + j];
                    attn[(ho + d) * tFrames + i] = acc * invSum;
                }
            }
        });
        var o = _crossO.Forward(attn, tFrames); // [512, T]
        for (int c = 0; c < MrteHidden; c++)
        {
            float g = ge[c];
            int off = c * tFrames;
            for (int t = 0; t < tFrames; t++)
                o[off + t] += cPre[off + t] + g;
        }
        return _cPost.Forward(o, tFrames); // [192, T]
    }

    private unsafe float[] WnForward(float[] x, int frames, float[] ge)
    {
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_ENCP_TIMING") == "1";
        long tIn = 0, tGate = 0, tSkip = 0;
        var g = _wnCond.Forward(ge, 1); // [8192, 1] -> flattened [8192]
        var output = new float[WnHidden * frames];
        for (int i = 0; i < WnLayers; i++)
        {
            long t0 = timing ? Stopwatch.GetTimestamp() : 0;
            var xIn = _wnIn[i].Forward(x, frames); // [1024, T]
            if (timing) tIn += Stopwatch.GetTimestamp() - t0;
            t0 = timing ? Stopwatch.GetTimestamp() : 0;
            int gOff = i * 2 * WnHidden;
            var acts = new float[WnHidden * frames];
            if (MathOps.HasAvx2Fma && frames >= 8)
            {
                int wnThreads = Math.Max(1, NativeBlas.Threads);
                Parallel.For(0, WnHidden, new ParallelOptions { MaxDegreeOfParallelism = wnThreads }, c =>
                {
                    float gt = g[gOff + c];
                    float gs = g[gOff + WnHidden + c];
                    int io = c * frames;
                    int is2 = (WnHidden + c) * frames;
                    fixed (float* xp = xIn)
                    fixed (float* ap = acts)
                    {
                        float* srcA = xp + io;
                        float* srcB = xp + is2;
                        float* dst = ap + io;
                        var gtV = Vector256.Create(gt);
                        var gsV = Vector256.Create(gs);
                        int t = 0;
                        for (; t + 8 <= frames; t += 8)
                        {
                            var a = MathOps.Tanh256(Avx.LoadVector256(srcA + t) + gtV);
                            var b = MathOps.Sigmoid256(Avx.LoadVector256(srcB + t) + gsV);
                            Avx.Store(dst + t, a * b);
                        }
                        for (; t < frames; t++)
                            dst[t] = MathF.Tanh(srcA[t] + gt) * MathOps.Sigmoid(srcB[t] + gs);
                    }
                });
            }
            else
            {
                for (int c = 0; c < WnHidden; c++)
                {
                    float gt = g[gOff + c];
                    float gs = g[gOff + WnHidden + c];
                    int io = c * frames;
                    int is2 = (WnHidden + c) * frames;
                    for (int t = 0; t < frames; t++)
                    {
                        float a = MathF.Tanh(xIn[io + t] + gt);
                        float b = MathOps.Sigmoid(xIn[is2 + t] + gs);
                        acts[io + t] = a * b;
                    }
                }
            }
            if (timing) tGate += Stopwatch.GetTimestamp() - t0;
            t0 = timing ? Stopwatch.GetTimestamp() : 0;
            var rs = _wnResSkip[i].Forward(acts, frames); // [1024,T] or [512,T]
            if (timing) tSkip += Stopwatch.GetTimestamp() - t0;
            if (i < WnLayers - 1)
            {
                for (int c = 0; c < WnHidden; c++)
                {
                    int co = c * frames;
                    int so = (WnHidden + c) * frames;
                    for (int t = 0; t < frames; t++)
                    {
                        x[co + t] += rs[co + t];
                        output[co + t] += rs[so + t];
                    }
                }
            }
            else
            {
                for (int k = 0; k < output.Length; k++) output[k] += rs[k];
            }
        }
        if (timing)
            Console.WriteLine($"[wn] frames={frames} in={tIn * 1000.0 / Stopwatch.Frequency:F1} gate={tGate * 1000.0 / Stopwatch.Frequency:F1} skip={tSkip * 1000.0 / Stopwatch.Frequency:F1}");
        return output;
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

    // ---------------------------------------------------------------- Conformer encoder

    private sealed class ConformerLayer
    {
        public required Conv1d Q, K, V, O;
        public required float[] RelK, RelV; // [9, 96]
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
                var layer = new ConformerLayer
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
                _layers[i] = layer;
            }
        }

        private static float[] Tensor(Dictionary<string, SafeTensor> t, string name, params int[] shape)
        {
            if (!t.TryGetValue(name, out var st)) throw new InvalidDataException($"v5_encp missing {name}");
            if (st.Shape.Length != shape.Length) throw new InvalidDataException($"{name}: rank mismatch");
            for (int i = 0; i < shape.Length; i++)
                if (st.Shape[i] != shape[i]) throw new InvalidDataException($"{name}: shape mismatch");
            return st.Data;
        }

        public float[] Forward(float[] x, int frames)
        {
            foreach (var layer in _layers)
            {
                var y = Attention(layer, x, frames);
                for (int i = 0; i < x.Length; i++) x[i] += y[i];
                LayerNorm(x, frames, Hidden, layer.Norm1Gamma, layer.Norm1Beta);

                var f = layer.Ffn1.Forward(x, frames); // [768, T], padding 1 each side
                for (int i = 0; i < f.Length; i++) if (f[i] < 0f) f[i] = 0f; // ReLU
                f = layer.Ffn2.Forward(f, frames);     // [192, T]
                for (int i = 0; i < x.Length; i++) x[i] += f[i];
                LayerNorm(x, frames, Hidden, layer.Norm2Gamma, layer.Norm2Beta);
            }
            return x;
        }

        private static float[] Attention(ConformerLayer layer, float[] x, int frames)
        {
            var q = layer.Q.Forward(x, frames); // [192, T]
            var k = layer.K.Forward(x, frames);
            var v = layer.V.Forward(x, frames);
            var attn = new float[Hidden * frames];
            float scale = 1f / MathF.Sqrt(HeadDim);
            Parallel.For(0, frames, i =>
            {
                Span<float> scores = frames <= 1024 ? stackalloc float[frames] : new float[frames];
                for (int h = 0; h < Heads; h++)
                {
                    int ho = h * HeadDim;
                    float max = float.NegativeInfinity;
                    for (int j = 0; j < frames; j++)
                    {
                        float dot = 0;
                        for (int d = 0; d < HeadDim; d++)
                            dot += q[(ho + d) * frames + i] * k[(ho + d) * frames + j];
                        dot *= scale;
                        int rel = j - i + Window;
                        if ((uint)rel < RelCount)
                        {
                            int ro = rel * HeadDim;
                            float rdot = 0;
                            for (int d = 0; d < HeadDim; d++)
                                rdot += q[(ho + d) * frames + i] * layer.RelK[ro + d];
                            dot += rdot * scale;
                        }
                        scores[j] = dot;
                        if (dot > max) max = dot;
                    }
                    float sum = 0;
                    for (int j = 0; j < frames; j++)
                    {
                        float e = MathF.Exp(scores[j] - max);
                        scores[j] = e;
                        sum += e;
                    }
                    float invSum = 1f / sum;
                    for (int d = 0; d < HeadDim; d++)
                    {
                        float acc = 0;
                        int ko = (ho + d) * frames;
                        for (int j = 0; j < frames; j++) acc += scores[j] * v[ko + j];
                        // relative value term: sum_j p[i,j] * emb_rel_v[j-i+Window]
                        for (int j = 0; j < frames; j++)
                        {
                            int rel = j - i + Window;
                            if ((uint)rel < RelCount)
                                acc += scores[j] * layer.RelV[rel * HeadDim + d];
                        }
                        attn[(ho + d) * frames + i] = acc * invSum;
                    }
                }
            });
            return layer.O.Forward(attn, frames);
        }

        private static void LayerNorm(float[] x, int frames, int channels, float[] gamma, float[] beta)
        {
            Parallel.For(0, frames, t =>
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
                float inv = 1f / MathF.Sqrt((float)(var / channels) + 1e-6f);
                float meanF = (float)mean;
                for (int c = 0; c < channels; c++)
                {
                    int idx = c * frames + t;
                    x[idx] = (x[idx] - meanF) * inv * gamma[c] + beta[c];
                }
            });
        }
    }
}

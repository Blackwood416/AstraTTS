using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;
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
    private const int Heads = 2;
    private const int HeadDim = 96;
    private const int Window = 4;
    private const int RelCount = 2 * Window + 1; // 9
    private const int MrteHidden = 512;
    private const int MrteHeads = 4;
    private const int MrteHeadDim = 128;
    private const int WnHidden = 512;
    private const int WnLayers = 8;

    [ThreadStatic] private static float[]? _threadScores;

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

    // Bounded LRU cache for reference style (ge) and prompt features (feaRef).
    // Streaming and concurrent multi-reference calls hit by compact digest key without 2 MB scans.
    private readonly V5EncpCache _cache = new();
    private readonly int _wnHaloFrames;
    private long _textEncoderInvocations;

    internal long TextEncoderInvocations => Interlocked.Read(ref _textEncoderInvocations);

    private sealed class SafetensorsTargetContext : IV5EncpTargetContext
    {
        public readonly SafetensorsV5Encp Owner;
        public readonly V5RefSpecKey RefKey;
        public int PhoneFrames { get; }
        public float[]? Ge;
        public float[]? MrteKt;
        public float[]? MrteVt;
        public float[]? WnG;
        private volatile bool _disposed;

        public SafetensorsTargetContext(
            SafetensorsV5Encp owner,
            V5RefSpecKey refKey,
            int phoneFrames,
            float[] ge,
            float[] mrteKt,
            float[] mrteVt,
            float[] wnG)
        {
            Owner = owner;
            RefKey = refKey;
            PhoneFrames = phoneFrames;
            Ge = ge;
            MrteKt = mrteKt;
            MrteVt = mrteVt;
            WnG = wnG;
        }

        public bool IsDisposed => _disposed;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            Ge = null;
            MrteKt = null;
            MrteVt = null;
            WnG = null;
        }
    }

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsV5Encp Load(string path, int? blasThreads = null)
    {
        NativeBlas.Initialize(blasThreads);
        var tensors = SafeTensorFile.LoadV5Encp(path);
        return new SafetensorsV5Encp(tensors);
    }

    internal SafetensorsV5Encp(Dictionary<string, SafeTensor> tensors)
    {
        _codebook = Require(tensors, "quantizer.vq.layers.0._codebook.embed", 1024, 768);
        _textEmbedding = Require(tensors, "enc_p.text_embedding.weight", 732, Hidden);

        _refW0 = NativeBlas.PackWeightB(Take(tensors, "ref_enc.spectral.0.fc.weight", 704, 128), 704, 128);
        _refB0 = Require(tensors, "ref_enc.spectral.0.fc.bias", 128);
        _refW3 = NativeBlas.PackWeightB(Take(tensors, "ref_enc.spectral.3.fc.weight", 128, 128), 128, 128);
        _refB3 = Require(tensors, "ref_enc.spectral.3.fc.bias", 128);
        _refTemporal0 = new Conv1d(tensors, "ref_enc.temporal.0.conv1.conv");
        _refTemporal1 = new Conv1d(tensors, "ref_enc.temporal.1.conv1.conv");
        _refWq = NativeBlas.PackWeightB(Take(tensors, "ref_enc.slf_attn.w_qs.weight", 128, 128), 128, 128);
        _refBq = Require(tensors, "ref_enc.slf_attn.w_qs.bias", 128);
        _refWk = NativeBlas.PackWeightB(Take(tensors, "ref_enc.slf_attn.w_ks.weight", 128, 128), 128, 128);
        _refBk = Require(tensors, "ref_enc.slf_attn.w_ks.bias", 128);
        _refWv = NativeBlas.PackWeightB(Take(tensors, "ref_enc.slf_attn.w_vs.weight", 128, 128), 128, 128);
        _refBv = Require(tensors, "ref_enc.slf_attn.w_vs.bias", 128);
        _refWfc = NativeBlas.PackWeightB(Take(tensors, "ref_enc.slf_attn.fc.weight", 128, 128), 128, 128);
        _refBfc = Require(tensors, "ref_enc.slf_attn.fc.bias", 128);
        _refWout = NativeBlas.PackWeightB(Take(tensors, "ref_enc.fc.fc.weight", 128, 512), 128, 512);
        _refBout = Require(tensors, "ref_enc.fc.fc.bias", 512);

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
        int wnHalo = 0;
        for (int i = 0; i < WnLayers; i++)
        {
            _wnIn[i] = new Conv1d(tensors, $"wns1.enc.in_layers.{i}");
            _wnResSkip[i] = new Conv1d(tensors, $"wns1.enc.res_skip_layers.{i}");
            wnHalo += _wnIn[i].Padding;
        }
        _wnHaloFrames = wnHalo;
        _wnProj = new Conv1d(tensors, "wns1.proj");
    }

    private static float[] Require(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var st))
            throw new InvalidDataException($"v5_encp bundle missing tensor {name}");
        if (st.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: rank {st.Shape.Length} != {shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (st.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: shape [{string.Join(",", st.Shape)}] != [{string.Join(",", shape)}]");
        return st.Data;
    }

    private static float[] Take(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        var data = Require(tensors, name, shape);
        tensors.Remove(name);
        return data;
    }

    public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen)
        => Compute(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey: null);

    public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) Compute(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey)
    {
        ValidateInputs(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen);

        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_ENCP_TIMING") == "1";
        var sw = timing ? Stopwatch.StartNew() : null;

        V5PromptKey promptKey = ResolvePromptKey(cacheKey, promptSemantic, promptPhones, referSpec, referSpecLen);
        _cache.TryGetPrompt(promptKey, out var ge, out var feaRef);
        bool refHit = ge != null;
        bool feaRefHit = feaRef != null;
        if (ge == null)
            ge = RefEncode(referSpec, referSpecLen, po);
        double tRef = sw?.Elapsed.TotalMilliseconds ?? 0;
        sw?.Restart();
        if (feaRef == null)
            feaRef = DecodeEncp(promptSemantic, promptPhones, ge, po, timing, "ref");
        double tRefDec = sw?.Elapsed.TotalMilliseconds ?? 0;
        if (!refHit || !feaRefHit)
            _cache.SetPrompt(promptKey, ge, feaRef);
        sw?.Restart();
        bool targetMatchesPrompt = TargetMatchesPrompt(targetSemantic, targetPhones, promptSemantic, promptPhones);
        var feaTodo = targetMatchesPrompt
            ? (float[])feaRef.Clone()
            : DecodeEncp(targetSemantic, targetPhones, ge, po, timing, "todo");
        if (sw != null)
            Console.WriteLine($"[encp] Tp={promptSemantic.Length} Tt={targetSemantic.Length} Tr={referSpecLen} ref={tRef:F1}ms{(refHit ? "(hit)" : "")} refDec={tRefDec:F1}ms{(feaRefHit ? "(hit)" : "")} todoDec={sw.Elapsed.TotalMilliseconds:F1}ms{(targetMatchesPrompt ? "(alias)" : "")}");
        return ((float[])feaRef.Clone(), promptSemantic.Length * 4, feaTodo, targetSemantic.Length * 4, (float[])ge.Clone());
    }

    public (float[] FeaRef, int FeaRefFrames) ComputeReference(
        long[] promptSemantic, long[] promptPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null)
    {
        ValidateInputs(promptSemantic, promptPhones, promptSemantic, promptPhones, referSpec, referSpecLen);

        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_ENCP_TIMING") == "1";
        var sw = timing ? Stopwatch.StartNew() : null;

        V5PromptKey promptKey = ResolvePromptKey(cacheKey, promptSemantic, promptPhones, referSpec, referSpecLen);
        _cache.TryGetPrompt(promptKey, out var ge, out var feaRef);
        bool refHit = ge != null;
        bool feaRefHit = feaRef != null;
        if (ge == null)
            ge = RefEncode(referSpec, referSpecLen, po);
        double tRef = sw?.Elapsed.TotalMilliseconds ?? 0;
        sw?.Restart();
        if (feaRef == null)
            feaRef = DecodeEncp(promptSemantic, promptPhones, ge, po, timing, "ref");
        double tRefDec = sw?.Elapsed.TotalMilliseconds ?? 0;
        if (!refHit || !feaRefHit)
            _cache.SetPrompt(promptKey, ge, feaRef);
        if (sw != null)
            Console.WriteLine($"[encp:ref] Tp={promptSemantic.Length} Tr={referSpecLen} ref={tRef:F1}ms{(refHit ? "(hit)" : "")} refDec={tRefDec:F1}ms{(feaRefHit ? "(hit)" : "")}");
        return ((float[])feaRef.Clone(), promptSemantic.Length * 4);
    }

    public (float[] FeaTodo, int FeaTodoFrames) ComputeTarget(
        long[] promptSemantic, long[] promptPhones,
        long[] targetSemantic, long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null)
    {
        ValidateInputs(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen);

        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_ENCP_TIMING") == "1";
        var sw = timing ? Stopwatch.StartNew() : null;

        V5RefSpecKey refKey = ResolveRefSpecKey(cacheKey, referSpec, referSpecLen);
        bool refHit = _cache.TryGetGe(refKey, out var ge);
        if (ge == null)
        {
            ge = RefEncode(referSpec, referSpecLen, po);
            _cache.SetGe(refKey, ge);
        }
        double tRef = sw?.Elapsed.TotalMilliseconds ?? 0;
        sw?.Restart();

        bool targetMatchesPrompt = TargetMatchesPrompt(targetSemantic, targetPhones, promptSemantic, promptPhones);
        float[]? feaTodo = null;
        bool aliasHit = false;
        if (targetMatchesPrompt)
        {
            V5PromptKey promptKey = ResolvePromptKey(cacheKey, promptSemantic, promptPhones, referSpec, referSpecLen, refKey);
            if (_cache.TryGetFeaRef(promptKey, out var cachedFeaRef) && cachedFeaRef != null)
            {
                feaTodo = (float[])cachedFeaRef.Clone();
                aliasHit = true;
            }
        }
        feaTodo ??= DecodeEncp(targetSemantic, targetPhones, ge, po, timing, "todo");

        if (sw != null)
            Console.WriteLine($"[encp:target] Tp={promptSemantic.Length} Tt={targetSemantic.Length} Tr={referSpecLen} ref={tRef:F1}ms{(refHit ? "(hit)" : "")} todoDec={sw.Elapsed.TotalMilliseconds:F1}ms{(aliasHit ? "(alias)" : "")}");
        return (feaTodo, targetSemantic.Length * 4);
    }

    public IV5EncpTargetContext? PrepareTargetContext(
        long[] promptSemantic, long[] promptPhones,
        long[] targetPhones,
        float[] referSpec, int referSpecLen,
        V5PromptKey? cacheKey = null,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ValidateInputs(promptSemantic, promptPhones, promptSemantic, targetPhones, referSpec, referSpecLen);

        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        V5RefSpecKey refKey = ResolveRefSpecKey(cacheKey, referSpec, referSpecLen);
        if (!_cache.TryGetGe(refKey, out var ge) || ge == null)
        {
            ge = RefEncode(referSpec, referSpecLen, po);
            _cache.SetGe(refKey, ge);
        }

        cancellationToken.ThrowIfCancellationRequested();
        int phoneFrames = targetPhones.Length;
        var textEnc = EncodeTargetText(targetPhones, po);
        var textPre = _textPre.Forward(textEnc, phoneFrames); // [512, P]
        var k = _crossK.Forward(textPre, phoneFrames);        // [512, P]
        var v = _crossV.Forward(textPre, phoneFrames);        // [512, P]
        var kt = new float[checked(phoneFrames * MrteHidden)];
        var vt = new float[checked(phoneFrames * MrteHidden)];
        TransposeCToT(k, MrteHidden, phoneFrames, kt);
        TransposeCToT(v, MrteHidden, phoneFrames, vt);
        var wnG = _wnCond.Forward(ge, 1);                     // [8192]

        return new SafetensorsTargetContext(this, refKey, phoneFrames, ge, kt, vt, wnG);
    }

    public (float[] FeaTodoSlice, int SliceFrames, int TotalFrames) ComputeTargetSlice(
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
        ValidateInputs(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen);
        int totalFrames = checked(targetSemantic.Length * 4);
        V5EncpSlicing.ValidateSlice(totalFrames, sliceStart, sliceFrames);

        SafetensorsTargetContext? ctx = null;
        if (targetContext != null)
        {
            if (targetContext is SafetensorsTargetContext typed && ReferenceEquals(typed.Owner, this))
            {
                if (typed.IsDisposed)
                    throw new ObjectDisposedException(nameof(IV5EncpTargetContext));
                if (typed.PhoneFrames == targetPhones.Length)
                    ctx = typed;
            }
        }

        int threads = Math.Max(1, NativeBlas.Threads);
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_ENCP_TIMING") == "1";
        var sw = timing ? Stopwatch.StartNew() : null;

        V5RefSpecKey refKey = ResolveRefSpecKey(cacheKey, referSpec, referSpecLen);
        float[]? ge = ctx != null && ctx.RefKey == refKey ? ctx.Ge : null;
        bool refHit = ge != null;
        if (ge == null)
        {
            refHit = _cache.TryGetGe(refKey, out ge);
            if (ge == null)
            {
                ge = RefEncode(referSpec, referSpecLen, po);
                _cache.SetGe(refKey, ge);
            }
            // Do not reuse WnG from a context prepared for a different reference style.
            if (ctx != null && ctx.RefKey != refKey)
                ctx = null;
        }
        double tRef = sw?.Elapsed.TotalMilliseconds ?? 0;
        sw?.Restart();

        bool targetMatchesPrompt = TargetMatchesPrompt(targetSemantic, targetPhones, promptSemantic, promptPhones);
        if (targetMatchesPrompt)
        {
            V5PromptKey promptKey = ResolvePromptKey(cacheKey, promptSemantic, promptPhones, referSpec, referSpecLen, refKey);
            if (_cache.TryGetFeaRef(promptKey, out var cachedFeaRef) && cachedFeaRef != null)
                return V5EncpSlicing.SliceFeaTodo(cachedFeaRef, totalFrames, sliceStart, sliceFrames, cloneFullSlice: true);
        }

        var feaSlice = DecodeEncpSlice(targetSemantic, targetPhones, ge, po, sliceStart, sliceFrames, ctx, timing, "todo-slice");
        if (sw != null)
            Console.WriteLine($"[encp:target-slice] Tp={promptSemantic.Length} Tt={targetSemantic.Length} Tr={referSpecLen} slice=[{sliceStart}..{sliceStart + sliceFrames})/{totalFrames} ref={tRef:F1}ms{(refHit ? "(hit)" : "")} ctx={(ctx != null ? "hit" : "miss")} todoDec={sw.Elapsed.TotalMilliseconds:F1}ms");
        return (feaSlice, sliceFrames, totalFrames);
    }

    private static void ValidateInputs(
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
    }

    private static V5RefSpecKey ResolveRefSpecKey(V5PromptKey? cacheKey, float[] referSpec, int referSpecLen)
    {
        if (cacheKey is { } k && k.RefSpecKey.ReferSpecLen == referSpecLen)
            return k.RefSpecKey;
        return V5RefSpecKey.Compute(referSpec, referSpecLen);
    }

    private static V5PromptKey ResolvePromptKey(
        V5PromptKey? cacheKey,
        long[] promptSemantic, long[] promptPhones,
        float[] referSpec, int referSpecLen,
        V5RefSpecKey? precomputedRefKey = null)
    {
        if (cacheKey is { } k &&
            k.RefSpecKey.ReferSpecLen == referSpecLen &&
            k.PromptSemanticLen == promptSemantic.Length &&
            k.PromptPhonesLen == promptPhones.Length)
        {
            return k;
        }
        var refKey = precomputedRefKey ?? V5RefSpecKey.Compute(referSpec, referSpecLen);
        return V5PromptKey.Compute(refKey, promptSemantic, promptPhones);
    }

    private static bool TargetMatchesPrompt(
        long[] targetSemantic, long[] targetPhones,
        long[] promptSemantic, long[] promptPhones)
        => (ReferenceEquals(targetSemantic, promptSemantic) || targetSemantic.AsSpan().SequenceEqual(promptSemantic.AsSpan())) &&
           (ReferenceEquals(targetPhones, promptPhones) || targetPhones.AsSpan().SequenceEqual(promptPhones.AsSpan()));

    // ---------------------------------------------------------------- reference style encoder

    private unsafe float[] RefEncode(float[] referSpec, int frames, ParallelOptions po)
    {
        // Channel-major [1025, T] -> time-major [T, 704] (first 704 linear-spectrogram channels).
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
                        // Exact MathF.Exp + double accumulation in RefEncode (small frame count)
                        // minimizes rounding amplification in ge (|ge| up to ~171).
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

        // fc LinearNorm 128 -> 512 and temporal average pool.
        var feats = LinearAddPacked(x, frames, 128, _refWout, _refBout, 512);
        var ge = new float[512];
        var geSum = new double[512];
        for (int t = 0; t < frames; t++)
        {
            int off = t * 512;
            for (int c = 0; c < 512; c++) geSum[c] += feats[off + c];
        }
        double invFrames = 1.0 / frames;
        for (int c = 0; c < 512; c++) ge[c] = (float)(geSum[c] * invFrames);
        return ge;
    }

    private static unsafe void Conv1dGluInPlace(Conv1d conv, float[] x, int frames)
    {
        var y = conv.Forward(x, frames); // [2*C, T]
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

    // ---------------------------------------------------------------- decode_encp

    private float[] EncodeTargetText(long[] phones, ParallelOptions po)
    {
        int phoneFrames = phones.Length;
        var text = new float[Hidden * phoneFrames];
        for (int p = 0; p < phoneFrames; p++)
        {
            long id = phones[p];
            if (id < 0 || id >= 732) throw new ArgumentException($"phone id out of range: {id}");
            int src = (int)id * Hidden;
            for (int c = 0; c < Hidden; c++) text[c * phoneFrames + p] = _textEmbedding[src + c];
        }
        Interlocked.Increment(ref _textEncoderInvocations);
        return _encoderText.Forward(text, phoneFrames, po);
    }

    private float[] DecodeEncp(long[] codes, long[] phones, float[] ge, ParallelOptions po, bool timing = false, string tag = "")
        => DecodeEncpSlice(codes, phones, ge, po, sliceStart: 0, sliceFrames: checked(codes.Length * 4), targetCtx: null, timing, tag);

    private float[] DecodeEncpSlice(
        long[] codes, long[] phones, float[] ge, ParallelOptions po,
        int sliceStart, int sliceFrames, SafetensorsTargetContext? targetCtx,
        bool timing = false, string tag = "")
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
        y = _encoderSsl.Forward(y, frames, po);
        Mark(ref tEncSsl);

        int phoneFrames = phones.Length;
        float[]? cachedKt = targetCtx?.MrteKt;
        float[]? cachedVt = targetCtx?.MrteVt;
        float[]? textEnc = null;
        if (cachedKt == null || cachedVt == null)
            textEnc = EncodeTargetText(phones, po);
        Mark(ref tText);

        y = Mrte(y, frames, textEnc, phoneFrames, ge, po, cachedKt, cachedVt);
        Mark(ref tMrte);
        y = _encoder2.Forward(y, frames, po);
        Mark(ref tEnc2);

        y = _bridge.Forward(y, frames);        // [512, 2*T]
        for (int i = 0; i < y.Length; i++) if (y[i] < 0f) y[i] *= 0.01f; // LeakyReLU(0.01)

        int outFrames = frames * 2;
        Mark(ref tBridge);

        y = WnForwardSlice(y, frames, outFrames, sliceStart, sliceFrames, ge, targetCtx?.WnG, po);
        Mark(ref tWn);
        if (sw != null)
            Console.WriteLine($"[encp:{tag}] frames={sliceFrames}/{outFrames} quant={tQuant:F1} sslProj={tSsl:F1} encSsl={tEncSsl:F1} encText={tText:F1} mrte={tMrte:F1} enc2={tEnc2:F1} bridge={tBridge:F1} wn={tWn:F1}");
        return y;
    }

    private unsafe float[] Mrte(
        float[] sslEnc, int tFrames, float[]? textEnc, int pFrames, float[] ge, ParallelOptions po,
        float[]? cachedKt = null, float[]? cachedVt = null)
    {
        var cPre = _cPre.Forward(sslEnc, tFrames);        // [512, T]
        var q = _crossQ.Forward(cPre, tFrames);           // [512, T]

        var qt = ArrayPool<float>.Shared.Rent(tFrames * MrteHidden);
        float[]? rentedKt = null;
        float[]? rentedVt = null;
        float[] kt;
        float[] vt;
        if (cachedKt != null && cachedVt != null)
        {
            kt = cachedKt;
            vt = cachedVt;
        }
        else
        {
            var textPre = _textPre.Forward(textEnc!, pFrames); // [512, P]
            var k = _crossK.Forward(textPre, pFrames);         // [512, P]
            var v = _crossV.Forward(textPre, pFrames);         // [512, P]
            rentedKt = ArrayPool<float>.Shared.Rent(pFrames * MrteHidden);
            rentedVt = ArrayPool<float>.Shared.Rent(pFrames * MrteHidden);
            TransposeCToT(k, MrteHidden, pFrames, rentedKt);
            TransposeCToT(v, MrteHidden, pFrames, rentedVt);
            kt = rentedKt;
            vt = rentedVt;
        }

        var attnT = ArrayPool<float>.Shared.Rent(tFrames * MrteHidden);
        var attn = new float[MrteHidden * tFrames];
        try
        {
            TransposeCToT(q, MrteHidden, tFrames, qt);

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
            if (rentedKt != null) ArrayPool<float>.Shared.Return(rentedKt);
            if (rentedVt != null) ArrayPool<float>.Shared.Return(rentedVt);
            ArrayPool<float>.Shared.Return(attnT);
        }
        var o = _crossO.Forward(attn, tFrames); // [512, T]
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
        return _cPost.Forward(o, tFrames); // [192, T]
    }

    private unsafe float[] WnForwardSlice(
        float[] bridgeChannelMajor, int bridgeFrames, int outFrames,
        int sliceStart, int sliceFrames, float[] ge, float[]? cachedG, ParallelOptions po)
    {
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_ENCP_TIMING") == "1";
        long tIn = 0, tGate = 0, tSkip = 0;
        var g = cachedG ?? _wnCond.Forward(ge, 1); // [8192, 1] -> flattened [8192]

        int wnStart = Math.Max(0, sliceStart - _wnHaloFrames);
        int wnEnd = Math.Min(outFrames, sliceStart + sliceFrames + _wnHaloFrames);
        int frames = wnEnd - wnStart;
        int projOffset = sliceStart - wnStart;

        int half = checked(WnHidden * frames);
        int full = checked(2 * WnHidden * frames);

        bool useTM = _wnPre.SupportsTimeMajor && _wnProj.SupportsTimeMajor;
        for (int i = 0; i < WnLayers && useTM; i++)
            useTM = _wnIn[i].SupportsTimeMajor && _wnResSkip[i].SupportsTimeMajor;

        if (useTM)
        {
            var output = new float[checked(WnHidden * sliceFrames)];
            var xRawTM = ArrayPool<float>.Shared.Rent(half);
            var xTM = ArrayPool<float>.Shared.Rent(half);
            var outTM = ArrayPool<float>.Shared.Rent(half);
            var xInTM = ArrayPool<float>.Shared.Rent(full);
            var actsTM = ArrayPool<float>.Shared.Rent(half);
            var rsTM = ArrayPool<float>.Shared.Rent(full);
            try
            {
                // Upsample2 + transpose directly into [frames, 512] for [wnStart .. wnEnd).
                fixed (float* sp = bridgeChannelMajor, dp = xRawTM)
                {
                    for (int t = 0; t < frames; t++)
                    {
                        int srcFrame = (wnStart + t) >> 1;
                        float* dRow = dp + (long)t * WnHidden;
                        for (int c = 0; c < WnHidden; c++)
                            dRow[c] = sp[(long)c * bridgeFrames + srcFrame];
                    }
                }
                _wnPre.ForwardTimeMajor(xRawTM, frames, xTM);
                Array.Clear(outTM, 0, half);
                bool avx = MathOps.HasAvx2Fma;
                for (int i = 0; i < WnLayers; i++)
                {
                    long t0 = timing ? Stopwatch.GetTimestamp() : 0;
                    _wnIn[i].ForwardTimeMajor(xTM, frames, xInTM);
                    if (timing) tIn += Stopwatch.GetTimestamp() - t0;

                    t0 = timing ? Stopwatch.GetTimestamp() : 0;
                    int gOff = i * 2 * WnHidden;
                    Parallel.For(0, frames, po, t =>
                    {
                        fixed (float* ip = xInTM, ap = actsTM, gp = g)
                        {
                            float* srcA = ip + (long)t * 2 * WnHidden;
                            float* srcB = srcA + WnHidden;
                            float* dst = ap + (long)t * WnHidden;
                            float* gt = gp + gOff;
                            float* gs = gt + WnHidden;
                            int c = 0;
                            if (avx)
                            {
                                var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                                var minNormal = Vector256.Create(1.17549435e-38f);
                                for (; c + 8 <= WnHidden; c += 8)
                                {
                                    var a = MathOps.Tanh256(Avx.Add(Avx.LoadVector256(srcA + c), Avx.LoadVector256(gt + c)));
                                    var b = MathOps.Sigmoid256(Avx.Add(Avx.LoadVector256(srcB + c), Avx.LoadVector256(gs + c)));
                                    var p = Avx.Multiply(a, b);
                                    var normMask = Avx.CompareGreaterThanOrEqual(Avx.And(p, absMask), minNormal);
                                    Avx.Store(dst + c, Avx.And(p, normMask));
                                }
                            }
                            for (; c < WnHidden; c++)
                            {
                                float p = MathF.Tanh(srcA[c] + gt[c]) * MathOps.Sigmoid(srcB[c] + gs[c]);
                                dst[c] = MathF.Abs(p) >= 1.17549435e-38f ? p : 0f;
                            }
                        }
                    });
                    if (timing) tGate += Stopwatch.GetTimestamp() - t0;

                    t0 = timing ? Stopwatch.GetTimestamp() : 0;
                    _wnResSkip[i].ForwardTimeMajor(actsTM, frames, rsTM);
                    if (timing) tSkip += Stopwatch.GetTimestamp() - t0;

                    if (i < WnLayers - 1)
                    {
                        fixed (float* xp = xTM, op = outTM, rp = rsTM)
                        {
                            for (int t = 0; t < frames; t++)
                            {
                                float* xRow = xp + (long)t * WnHidden;
                                float* oRow = op + (long)t * WnHidden;
                                float* r0 = rp + (long)t * 2 * WnHidden;
                                float* r1 = r0 + WnHidden;
                                int c = 0;
                                if (avx)
                                {
                                    for (; c + 8 <= WnHidden; c += 8)
                                    {
                                        Avx.Store(xRow + c, Avx.Add(Avx.LoadVector256(xRow + c), Avx.LoadVector256(r0 + c)));
                                        Avx.Store(oRow + c, Avx.Add(Avx.LoadVector256(oRow + c), Avx.LoadVector256(r1 + c)));
                                    }
                                }
                                for (; c < WnHidden; c++)
                                {
                                    xRow[c] += r0[c];
                                    oRow[c] += r1[c];
                                }
                            }
                        }
                    }
                    else
                    {
                        fixed (float* op = outTM, rp = rsTM)
                        {
                            int c = 0;
                            if (avx)
                            {
                                for (; c + 8 <= half; c += 8)
                                    Avx.Store(op + c, Avx.Add(Avx.LoadVector256(op + c), Avx.LoadVector256(rp + c)));
                            }
                            for (; c < half; c++) op[c] += rp[c];
                        }
                    }
                }
                if (projOffset > 0)
                    Array.Copy(outTM, projOffset * WnHidden, outTM, 0, sliceFrames * WnHidden);
                _wnProj.ForwardTimeMajor(outTM, sliceFrames, xRawTM);
                TransposeTToC(xRawTM, WnHidden, sliceFrames, output);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(xRawTM);
                ArrayPool<float>.Shared.Return(xTM);
                ArrayPool<float>.Shared.Return(outTM);
                ArrayPool<float>.Shared.Return(xInTM);
                ArrayPool<float>.Shared.Return(actsTM);
                ArrayPool<float>.Shared.Return(rsTM);
            }
            if (timing)
                Console.WriteLine($"[wn] frames={frames} slice={sliceFrames} in={tIn * 1000.0 / Stopwatch.Frequency:F1} gate={tGate * 1000.0 / Stopwatch.Frequency:F1} skip={tSkip * 1000.0 / Stopwatch.Frequency:F1}");
            return output;
        }

        // Fallback channel-major path.
        var ySlice = new float[half];
        for (int c = 0; c < WnHidden; c++)
        {
            int srcBase = c * bridgeFrames;
            int dstBase = c * frames;
            for (int t = 0; t < frames; t++)
                ySlice[dstBase + t] = bridgeChannelMajor[srcBase + ((wnStart + t) >> 1)];
        }
        var wnOutput = new float[half];
        var x = _wnPre.Forward(ySlice, frames);
        var acts = ArrayPool<float>.Shared.Rent(half);
        try
        {
            for (int i = 0; i < WnLayers; i++)
            {
                long t0 = timing ? Stopwatch.GetTimestamp() : 0;
                var xIn = _wnIn[i].Forward(x, frames);
                if (timing) tIn += Stopwatch.GetTimestamp() - t0;
                t0 = timing ? Stopwatch.GetTimestamp() : 0;
                int gOff = i * 2 * WnHidden;
                if (MathOps.HasAvx2Fma && frames >= 8)
                {
                    Parallel.For(0, WnHidden, po, c =>
                    {
                        float gt = g[gOff + c];
                        float gs = g[gOff + WnHidden + c];
                        int io = c * frames;
                        int is2 = (WnHidden + c) * frames;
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
                    for (int c = 0; c < WnHidden; c++)
                    {
                        float gt = g[gOff + c];
                        float gs = g[gOff + WnHidden + c];
                        int io = c * frames;
                        int is2 = (WnHidden + c) * frames;
                        for (int t = 0; t < frames; t++)
                            acts[io + t] = MathF.Tanh(xIn[io + t] + gt) * MathOps.Sigmoid(xIn[is2 + t] + gs);
                    }
                }
                if (timing) tGate += Stopwatch.GetTimestamp() - t0;
                t0 = timing ? Stopwatch.GetTimestamp() : 0;
                var rs = _wnResSkip[i].Forward(acts, frames);
                if (timing) tSkip += Stopwatch.GetTimestamp() - t0;
                if (i < WnLayers - 1)
                {
                    fixed (float* xp = x, op = wnOutput, rp = rs)
                    {
                        int t = 0;
                        if (MathOps.HasAvx2Fma)
                        {
                            for (; t + 8 <= half; t += 8)
                            {
                                Avx.Store(xp + t, Avx.Add(Avx.LoadVector256(xp + t), Avx.LoadVector256(rp + t)));
                                Avx.Store(op + t, Avx.Add(Avx.LoadVector256(op + t), Avx.LoadVector256(rp + half + t)));
                            }
                        }
                        for (; t < half; t++)
                        {
                            xp[t] += rp[t];
                            op[t] += rp[half + t];
                        }
                    }
                }
                else
                {
                    AddInPlace(wnOutput, rs);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(acts);
        }
        if (timing)
            Console.WriteLine($"[wn] frames={frames} slice={sliceFrames} in={tIn * 1000.0 / Stopwatch.Frequency:F1} gate={tGate * 1000.0 / Stopwatch.Frequency:F1} skip={tSkip * 1000.0 / Stopwatch.Frequency:F1}");
        if (projOffset == 0 && sliceFrames == frames)
            return _wnProj.Forward(wnOutput, frames);
        var projIn = new float[checked(WnHidden * sliceFrames)];
        for (int c = 0; c < WnHidden; c++)
            Array.Copy(wnOutput, c * frames + projOffset, projIn, c * sliceFrames, sliceFrames);
        return _wnProj.Forward(projIn, sliceFrames);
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

    private static unsafe void AddInPlace(float[] dst, float[] src)
    {
        int len = dst.Length;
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
            sumD = Avx.Add(sumD, Avx.ConvertToVector256Double(e.GetLower()));
            sumD = Avx.Add(sumD, Avx.ConvertToVector256Double(e.GetUpper()));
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalSum(Vector256<float> v)
    {
        var s = v.GetLower() + v.GetUpper();
        var s2 = s.GetLower() + s.GetUpper();
        return s2.ToScalar() + s2.GetElement(1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalMax(Vector256<float> v)
    {
        var s = Avx.Max(v.GetLower(), v.GetUpper());
        var lo = s.GetLower();
        var hi = s.GetUpper();
        return MathF.Max(MathF.Max(lo.ToScalar(), lo.GetElement(1)), MathF.Max(hi.ToScalar(), hi.GetElement(1)));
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

        public float[] Forward(float[] x, int frames, ParallelOptions po)
        {
            foreach (var layer in _layers)
            {
                var y = Attention(layer, x, frames, po);
                AddInPlace(x, y);
                LayerNorm(x, frames, Hidden, layer.Norm1Gamma, layer.Norm1Beta, po);

                var f = layer.Ffn1.Forward(x, frames); // [768, T], padding 1 each side
                ReluInPlace(f);
                f = layer.Ffn2.Forward(f, frames);     // [192, T]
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
        private static unsafe float[] Attention(ConformerLayer layer, float[] x, int frames, ParallelOptions po)
        {
            var q = layer.Q.Forward(x, frames); // [192, T]
            var k = layer.K.Forward(x, frames);
            var v = layer.V.Forward(x, frames);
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
                            // Precompute relative key biases for this query (window 9 entries).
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

                            // P @ V (96 floats = 12 YMM accumulators, 14 live total -> zero spills).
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
                            // Relative value term: only up to 9 valid window positions.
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
            return layer.O.Forward(attn, frames);
        }

        private static unsafe void LayerNorm(float[] x, int frames, int channels, float[] gamma, float[] beta, ParallelOptions po)
        {
            // Keep eps = 1e-6f matching the original ONNX export and accumulate mean/variance in
            // Vector256<double> across 8 contiguous frames at a time in [C, T] layout.
            const float eps = 1e-6f;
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

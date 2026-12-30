using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>V5 CFM DiT single-step velocity estimator.</summary>
public interface IV5CfmStep
{
    string ComputeBackend { get; }

    /// <summary>
    /// Runs one DiT step.
    /// </summary>
    /// <param name="x">Channel-major noisy mel [100, frames].</param>
    /// <param name="frames">Number of mel frames T.</param>
    /// <param name="t">Flow time in [0, 1).</param>
    /// <param name="staticCond">Static conditioning [frames, 1024] row-major (from cfm_cond).</param>
    /// <returns>Channel-major velocity [100, frames].</returns>
    float[] Step(float[] x, int frames, float t, float[] staticCond);

    /// <summary>
    /// Runs one DiT step with optional pre-run cancellation and scheduling priority.
    /// </summary>
    float[] Step(
        float[] x,
        int frames,
        float t,
        float[] staticCond,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Step(x, frames, t, staticCond);
    }

    /// <summary>Registers an active CFM Euler loop for batch leader sizing.</summary>
    void BeginCfmSession() { }

    /// <summary>Unregisters a completed CFM Euler loop.</summary>
    void EndCfmSession() { }

    /// <summary>Whether this backend supports GPU-resident multi-step Euler ODE execution.</summary>
    bool SupportsGpuOde => false;

    /// <summary>
    /// Runs a full multi-step CFM Euler ODE integration on-device, keeping the latent tensor
    /// resident across steps and downloading only the final latent.
    /// </summary>
    float[] RunOde(
        float[] initialX,
        int frames,
        int promptLen,
        int steps,
        float stepSize,
        float cfg,
        float[] positiveCond,
        float[]? negativeCond,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
        => throw new NotSupportedException($"{ComputeBackend} does not support GPU-resident ODE stepping.");

    /// <summary>
    /// Runs a CFG positive/negative DiT step pair sharing the same (x, frames, t).
    /// Defaults to two sequential <see cref="Step"/> calls for backends without native batching.
    /// </summary>
    (float[] Positive, float[] Negative) StepPair(float[] x, int frames, float t, float[] positiveCond, float[] negativeCond)
        => (Step(x, frames, t, positiveCond), Step(x, frames, t, negativeCond));

    /// <summary>
    /// Runs a CFG positive/negative DiT step pair with optional pre-run cancellation and scheduling priority.
    /// </summary>
    (float[] Positive, float[] Negative) StepPair(
        float[] x,
        int frames,
        float t,
        float[] positiveCond,
        float[] negativeCond,
        CancellationToken cancellationToken = default,
        BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return StepPair(x, frames, t, positiveCond, negativeCond);
    }
}

/// <summary>
/// Native CPU implementation of cfm_step.onnx: 22-layer DiT (hidden 1024, 16 heads x 64,
/// FFN 2048 with tanh-GELU), sinusoidal time MLP, AdaLN modulation, grouped positional convs
/// (16 groups x 64 channels, kernel 31), partial RoPE on the first 64 channels of Q/K, and
/// channel-major mel input/output.
/// </summary>
public sealed class SafetensorsV5CfmStep : IV5CfmStep
{
    private const int Hidden = 1024;
    private const int Blocks = 22;
    private const int Heads = 16;
    private const int HeadDim = 64;
    private const int Ffn = 2048;
    private const int Mel = 100;
    private const int ConvGroups = 16;
    private const int ConvChannels = 64;
    private const int ConvKernel = 31;
    private const int ConvPad = 15;
    private const float LayerNormEps = 1e-6f;
    private const float QkScale = 0.35355339f; // 64^(-1/4)
    private const float GeluC = 0.044715f;
    private const float GeluSqrt2OverPi = 0.7978845608f;

    private static readonly int CfmSgemmThreads =
        int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_CFM_SGEMM_THREADS"), out int cfmSt) && cfmSt > 0 ? cfmSt : 16;

    private sealed class Block
    {
        public required float[] AttnNormWeight, AttnNormBias; // [6144, 1024], [6144]
        public required float[] QKVWeight, QKVBias;          // packed [1024, 3072], [3072]
        public required float[] OutWeight, OutBias;
        public required float[] Ff1Weight, Ff1Bias;          // [1024, 2048], [2048]
        public required float[] Ff2Weight, Ff2Bias;          // [2048, 1024], [1024]
    }

    private readonly float[] _timeFreq;       // [128]
    private readonly float[] _ropeFreq;       // [32]
    private readonly float[] _timeW0, _timeB0; // [1024, 256], [1024]
    private readonly float[] _timeW2, _timeB2; // [1024, 1024], [1024]
    private readonly float[] _inputProjW;     // [100, 1024]
    private readonly float[][][] _conv0Taps, _conv2Taps; // [16][31][64*64]
    private readonly float[] _conv0Bias, _conv2Bias;
    private readonly float[] _normOutW, _normOutB; // [2048, 1024], [2048]
    private readonly float[] _projOutW, _projOutB; // [1024, 100], [100]
    private readonly Block[] _blocks;

    // 共享后端（ReuseMemory=true + PoolCapacity>1）可被多个引擎并发调用；
    // 每次 Step 从池中租用独立 workspace，返回后归还，避免实例锁串行化。
    internal const int MaxPooledWorkspaces = 8;
    private readonly ConcurrentBag<StepWorkspace> _workspacePool = new();
    private readonly object _workspacePoolGate = new();

    internal int PooledWorkspaceCount => _workspacePool.Count;

    private sealed class StepWorkspace
    {
        public readonly CfmWorkspace Cfm = new();
        public readonly AttentionWorkspace Attn = new();

        public void Ensure(int frames, int batch = 1)
        {
            Cfm.Ensure(frames, batch);
            Attn.Ensure(frames, batch);
        }
    }

    private sealed class CfmWorkspace
    {
        public int BranchFrames;
        public int RowCapacity;
        public float[] XT = Array.Empty<float>();
        public float[] Hidden = Array.Empty<float>();
        public float[] ChannelMajor = Array.Empty<float>();
        public float[] Conv1 = Array.Empty<float>();
        public float[] Conv2 = Array.Empty<float>();
        public float[] RopeCos = Array.Empty<float>();
        public float[] RopeSin = Array.Empty<float>();
        public float[] Norm = Array.Empty<float>();
        public float[] Qkv = Array.Empty<float>();
        public float[] AttnOut = Array.Empty<float>();
        public float[] Proj = Array.Empty<float>();
        public float[] Inter = Array.Empty<float>();
        public float[] FfOut = Array.Empty<float>();
        public float[] Mod = Array.Empty<float>();
        public float[] ModNext = Array.Empty<float>();
        public float[] ModOut = Array.Empty<float>();
        public float[] VelT = Array.Empty<float>();

        public void Ensure(int frames, int batch = 1)
        {
            int rows = checked(frames * batch);
            if (frames > BranchFrames)
            {
                BranchFrames = frames;
                XT = new float[checked(frames * SafetensorsV5CfmStep.Mel)];
                RopeCos = new float[checked(frames * 32)];
                RopeSin = new float[checked(frames * 32)];
            }
            if (rows > RowCapacity)
            {
                RowCapacity = rows;
                Hidden = new float[checked(rows * SafetensorsV5CfmStep.Hidden)];
                ChannelMajor = new float[checked(rows * SafetensorsV5CfmStep.Hidden)];
                Conv1 = new float[checked(rows * SafetensorsV5CfmStep.Hidden)];
                Conv2 = new float[checked(rows * SafetensorsV5CfmStep.Hidden)];
                Norm = new float[checked(rows * SafetensorsV5CfmStep.Hidden)];
                Qkv = new float[checked(rows * 3 * SafetensorsV5CfmStep.Hidden)];
                AttnOut = new float[checked(rows * SafetensorsV5CfmStep.Hidden)];
                Proj = new float[checked(rows * SafetensorsV5CfmStep.Hidden)];
                Inter = new float[checked(rows * SafetensorsV5CfmStep.Ffn)];
                FfOut = new float[checked(rows * SafetensorsV5CfmStep.Hidden)];
                VelT = new float[checked(rows * SafetensorsV5CfmStep.Mel)];
            }
            if (Mod.Length == 0)
            {
                Mod = new float[6 * SafetensorsV5CfmStep.Hidden];
                ModNext = new float[6 * SafetensorsV5CfmStep.Hidden];
                ModOut = new float[2 * SafetensorsV5CfmStep.Hidden];
            }
        }
    }

    public string ComputeBackend => NativeBlas.BackendName;

    public static SafetensorsV5CfmStep Load(string weightsPath)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadV5CfmStep(weightsPath);
        return new SafetensorsV5CfmStep(tensors);
    }

    private static float[] Get(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var tensor))
            throw new InvalidDataException($"Missing cfm_step tensor: {name}");
        if (tensor.Int8 != null) throw new InvalidDataException($"{name}: expected F32");
        if (tensor.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: expected rank {shape.Length}, got {tensor.Shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (tensor.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: expected shape [{string.Join(",", shape)}], got [{string.Join(",", tensor.Shape)}]");
        return tensor.Data;
    }

    private static float[] Take(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        var data = Get(tensors, name, shape);
        tensors.Remove(name);
        return data;
    }

    private static float[][][] BuildConvTaps(Dictionary<string, SafeTensor> tensors, string prefix)
    {
        var w = Take(tensors, prefix + ".weight", 1024, ConvChannels, ConvKernel);
        var taps = new float[ConvGroups][][];
        for (int g = 0; g < ConvGroups; g++)
        {
            taps[g] = new float[ConvKernel][];
            for (int k = 0; k < ConvKernel; k++)
            {
                var tap = new float[ConvChannels * ConvChannels];
                for (int o = 0; o < ConvChannels; o++)
                {
                    int outChannel = g * ConvChannels + o;
                    for (int c = 0; c < ConvChannels; c++)
                        tap[o * ConvChannels + c] = w[((outChannel * ConvChannels + c) * ConvKernel) + k];
                }
                taps[g][k] = tap;
            }
        }
        return taps;
    }

    private SafetensorsV5CfmStep(Dictionary<string, SafeTensor> tensors)
    {
        if (tensors.Count != 323)
            throw new InvalidDataException($"Expected 323 cfm_step tensors, found {tensors.Count}");

        _timeFreq = Get(tensors, "time_freq", 128);
        _ropeFreq = Get(tensors, "rope_freq", 32);
        _timeW0 = Get(tensors, "time_mlp.0.weight", 1024, 256);
        _timeB0 = Get(tensors, "time_mlp.0.bias", 1024);
        _timeW2 = Get(tensors, "time_mlp.2.weight", 1024, 1024);
        _timeB2 = Get(tensors, "time_mlp.2.bias", 1024);
        _inputProjW = NativeBlas.PackWeightB(Take(tensors, "input_embed.proj.weight", Mel, Hidden), Mel, Hidden);
        _conv0Taps = BuildConvTaps(tensors, "conv_pos.0");
        _conv0Bias = Get(tensors, "conv_pos.0.bias", 1024);
        _conv2Taps = BuildConvTaps(tensors, "conv_pos.2");
        _conv2Bias = Get(tensors, "conv_pos.2.bias", 1024);
        _normOutW = Get(tensors, "norm_out.linear.weight", 2048, 1024);
        _normOutB = Get(tensors, "norm_out.linear.bias", 2048);
        _projOutW = NativeBlas.PackWeightB(Take(tensors, "proj_out.weight", 1024, Mel), Hidden, Mel);
        _projOutB = Get(tensors, "proj_out.bias", Mel);

        int qkvPanelLen = NativeBlas.PackedWeightBLength(Hidden, Hidden);
        _blocks = new Block[Blocks];
        for (int n = 0; n < Blocks; n++)
        {
            string p = $"blocks.{n}.";
            var qkvPacked = new float[checked(3 * qkvPanelLen)];
            NativeBlas.PackWeightBInto(Take(tensors, p + "to_q.weight", Hidden, Hidden), Hidden, Hidden, qkvPacked, 0);
            NativeBlas.PackWeightBInto(Take(tensors, p + "to_k.weight", Hidden, Hidden), Hidden, Hidden, qkvPacked, qkvPanelLen);
            NativeBlas.PackWeightBInto(Take(tensors, p + "to_v.weight", Hidden, Hidden), Hidden, Hidden, qkvPacked, 2 * qkvPanelLen);
            var qb = Take(tensors, p + "to_q.bias", Hidden);
            var kb = Take(tensors, p + "to_k.bias", Hidden);
            var vb = Take(tensors, p + "to_v.bias", Hidden);
            var qkvBias = new float[3 * Hidden];
            Array.Copy(qb, 0, qkvBias, 0, Hidden);
            Array.Copy(kb, 0, qkvBias, Hidden, Hidden);
            Array.Copy(vb, 0, qkvBias, 2 * Hidden, Hidden);
            _blocks[n] = new Block
            {
                AttnNormWeight = Get(tensors, p + "attn_norm.weight", 6144, 1024),
                AttnNormBias = Get(tensors, p + "attn_norm.bias", 6144),
                QKVWeight = qkvPacked,
                QKVBias = qkvBias,
                OutWeight = NativeBlas.PackWeightB(Take(tensors, p + "to_out.weight", Hidden, Hidden), Hidden, Hidden),
                OutBias = Get(tensors, p + "to_out.bias", Hidden),
                Ff1Weight = NativeBlas.PackWeightB(Take(tensors, p + "ff1.weight", Hidden, Ffn), Hidden, Ffn),
                Ff1Bias = Get(tensors, p + "ff1.bias", Ffn),
                Ff2Weight = NativeBlas.PackWeightB(Take(tensors, p + "ff2.weight", Ffn, Hidden), Ffn, Hidden),
                Ff2Bias = Get(tensors, p + "ff2.bias", Hidden),
            };
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] Step(float[] x, int frames, float t, float[] staticCond)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (staticCond == null) throw new ArgumentNullException(nameof(staticCond));
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (x.Length != Mel * frames)
            throw new ArgumentException($"x must have {Mel * frames} values, got {x.Length}", nameof(x));
        if (staticCond.Length != Hidden * frames)
            throw new ArgumentException($"staticCond must have {Hidden * frames} values, got {staticCond.Length}", nameof(staticCond));

        var ws = _workspacePool.TryTake(out var pooled) ? pooled : new StepWorkspace();
        try
        {
            return StepWithWorkspace(x, frames, t, staticCond, ws);
        }
        finally
        {
            ReturnWorkspace(ws);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public (float[] Positive, float[] Negative) StepPair(float[] x, int frames, float t, float[] positiveCond, float[] negativeCond)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (positiveCond == null) throw new ArgumentNullException(nameof(positiveCond));
        if (negativeCond == null) throw new ArgumentNullException(nameof(negativeCond));
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        long expectedX = (long)Mel * frames;
        if (x.Length != expectedX)
            throw new ArgumentException($"x must have {expectedX} values, got {x.Length}", nameof(x));
        long expectedCond = (long)Hidden * frames;
        if (positiveCond.Length != expectedCond)
            throw new ArgumentException($"positiveCond must have {expectedCond} values, got {positiveCond.Length}", nameof(positiveCond));
        if (negativeCond.Length != expectedCond)
            throw new ArgumentException($"negativeCond must have {expectedCond} values, got {negativeCond.Length}", nameof(negativeCond));

        var ws = _workspacePool.TryTake(out var pooled) ? pooled : new StepWorkspace();
        try
        {
            return StepPairWithWorkspace(x, frames, t, positiveCond, negativeCond, ws);
        }
        finally
        {
            ReturnWorkspace(ws);
        }
    }

    private void ReturnWorkspace(StepWorkspace ws)
    {
        lock (_workspacePoolGate)
        {
            if (_workspacePool.Count >= MaxPooledWorkspaces) return;
            _workspacePool.Add(ws);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private float[] StepWithWorkspace(float[] x, int frames, float t, float[] staticCond, StepWorkspace ws)
    {
        int threads = Math.Max(1, NativeBlas.Threads);
        ws.Ensure(frames);
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_CFM_TIMING") == "1";
        long tIn0 = timing ? Stopwatch.GetTimestamp() : 0;

        // 1. input_embed: x^T @ proj[:, 0:100]^T + static -> [T, 1024].
        var xT = ws.Cfm.XT;
        for (int c = 0; c < Mel; c++)
        {
            int src = c * frames;
            for (int i = 0; i < frames; i++) xT[i * Mel + c] = x[src + i];
        }
        var hidden = ws.Cfm.Hidden;
        NativeBlas.SgemmPackedB(frames, Hidden, Mel, xT, Mel, _inputProjW, hidden, Hidden, maxThreads: Math.Min(threads, CfmSgemmThreads));
        AddInPlace(hidden, staticCond, frames * Hidden, threads);
        long tIn1 = timing ? Stopwatch.GetTimestamp() : 0;

        // 2. conv_pos_embed: parallel 8x8 AVX2 transpose (avoids 4K aliasing on stride 1024*4=4096 B),
        //    two grouped convs (x*tanh(softplus(x))) with residual, then parallel transpose back.
        var channelMajor = ws.Cfm.ChannelMajor;
        TransposeTToC(hidden, frames, Hidden, channelMajor, threads);
        var conv1 = ws.Cfm.Conv1;
        GroupedConv(channelMajor, frames, _conv0Taps, _conv0Bias, conv1, threads);
        var conv2 = ws.Cfm.Conv2;
        GroupedConv(conv1, frames, _conv2Taps, _conv2Bias, conv2, threads);
        AddInPlace(conv2, channelMajor, frames * Hidden, threads);
        TransposeCToT(conv2, Hidden, frames, hidden, threads);
        long tConv1 = timing ? Stopwatch.GetTimestamp() : 0;

        // 3. time embedding + SiLU (reused by every block and norm_out).
        var timeSiLU = ComputeTimeEmbedding(t);

        // Precompute the partial-RoPE cos/sin tables once per step.
        var ropeCos = ws.Cfm.RopeCos;
        var ropeSin = ws.Cfm.RopeSin;
        FillRopeTables(frames, ropeCos, ropeSin);

        // Reusable per-step block workspace (avoids ~530 MB of per-block allocations).
        var norm = ws.Cfm.Norm;
        var qkv = ws.Cfm.Qkv;
        var attnOut = ws.Cfm.AttnOut;
        var proj = ws.Cfm.Proj;
        var inter = ws.Cfm.Inter;
        var ffOut = ws.Cfm.FfOut;
        var mod = ws.Cfm.Mod;
        var modNext = ws.Cfm.ModNext;
        var modOut = ws.Cfm.ModOut;

        // 4. 22 DiT blocks + fused final norm_out AdaLN.
        var tm = timing ? new CfmTiming() : null;
        long tTime1 = timing ? Stopwatch.GetTimestamp() : 0;
        long tsBlocks = Stopwatch.GetTimestamp();
        var attnWs = ws.Attn;
        tm?.Begin();
        MatVec(timeSiLU, _blocks[0].AttnNormWeight, 6 * Hidden, Hidden, _blocks[0].AttnNormBias, mod);
        LayerNormModulate(hidden, norm, frames, mod, scaleOffset: Hidden, shiftOffset: 0, threads);
        if (tm != null) tm.Qkv += tm.End();
        for (int n = 0; n < Blocks; n++)
        {
            if (n + 1 < Blocks)
            {
                var nextBlock = _blocks[n + 1];
                ForwardBlock(hidden, frames, batch: 1, timeSiLU, _blocks[n], threads,
                    norm, qkv, attnOut, proj, inter, ffOut, mod, modNext,
                    nextBlock.AttnNormWeight, nextBlock.AttnNormBias, 6 * Hidden,
                    nextScaleOffset: Hidden, nextShiftOffset: 0, nextNormOut: norm,
                    ropeCos, ropeSin, attnWs, tm);
                (mod, modNext) = (modNext, mod);
            }
            else
            {
                ForwardBlock(hidden, frames, batch: 1, timeSiLU, _blocks[n], threads,
                    norm, qkv, attnOut, proj, inter, ffOut, mod, modOut,
                    _normOutW, _normOutB, 2 * Hidden,
                    nextScaleOffset: 0, nextShiftOffset: Hidden, nextNormOut: hidden,
                    ropeCos, ropeSin, attnWs, tm);
            }
        }
        if (tm != null)
            Console.WriteLine($"[cfm_step] T={frames} in={Stopwatch.GetElapsedTime(tIn0, tIn1).TotalMilliseconds:F1} conv={Stopwatch.GetElapsedTime(tIn1, tConv1).TotalMilliseconds:F1} timeRope={Stopwatch.GetElapsedTime(tConv1, tTime1).TotalMilliseconds:F1} blocks={Stopwatch.GetElapsedTime(tsBlocks).TotalMilliseconds:F1}ms " +
                $"qkv={tm.Qkv:F1} attn={tm.Attn:F1} out={tm.Out:F1} ff={tm.Ff:F1}");

        // 5. proj_out -> velocity [100, T] (norm_out AdaLN already fused into final block FFN residual).
        var velT = ws.Cfm.VelT;
        NativeBlas.SgemmPackedB(frames, Mel, Hidden, hidden, Hidden, _projOutW, velT, Mel, maxThreads: Math.Min(threads, CfmSgemmThreads));
        AddBiasRows(velT, frames, Mel, _projOutB, threads);
        var velocity = new float[Mel * frames];
        for (int i = 0; i < frames; i++)
            for (int c = 0; c < Mel; c++) velocity[c * frames + i] = velT[i * Mel + c];
        return velocity;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private (float[] Positive, float[] Negative) StepPairWithWorkspace(
        float[] x, int frames, float t, float[] positiveCond, float[] negativeCond, StepWorkspace ws)
    {
        const int batch = 2;
        int totalRows = checked(batch * frames);
        int branchLen = checked(frames * Hidden);
        int threads = Math.Max(1, NativeBlas.Threads);
        ws.Ensure(frames, batch);
        bool timing = Environment.GetEnvironmentVariable("ASTRATTS_CFM_TIMING") == "1";
        long tIn0 = timing ? Stopwatch.GetTimestamp() : 0;

        // 1. Shared input_embed: transpose x and project once, then add positive/negative cond into
        //    the two halves of hidden [2 * frames, 1024].
        var xT = ws.Cfm.XT;
        for (int c = 0; c < Mel; c++)
        {
            int src = c * frames;
            for (int i = 0; i < frames; i++) xT[i * Mel + c] = x[src + i];
        }
        var hidden = ws.Cfm.Hidden;
        int st = Math.Min(threads, CfmSgemmThreads);
        NativeBlas.SgemmPackedB(frames, Hidden, Mel, xT, Mel, _inputProjW, hidden, Hidden, maxThreads: st);
        AddPairCond(hidden, positiveCond, negativeCond, branchLen, threads);
        long tIn1 = timing ? Stopwatch.GetTimestamp() : 0;

        // 2. conv_pos_embed dispatched across both branches in parallel with isolated per-branch k=31 padding.
        var channelMajor = ws.Cfm.ChannelMajor;
        var conv1 = ws.Cfm.Conv1;
        var conv2 = ws.Cfm.Conv2;
        TransposeTToC(hidden, frames, Hidden, channelMajor, threads, batch);
        GroupedConv(channelMajor, frames, _conv0Taps, _conv0Bias, conv1, threads, batch);
        GroupedConv(conv1, frames, _conv2Taps, _conv2Bias, conv2, threads, batch);
        AddInPlace(conv2, channelMajor, checked(totalRows * Hidden), threads);
        TransposeCToT(conv2, Hidden, frames, hidden, threads, batch);
        long tConv1 = timing ? Stopwatch.GetTimestamp() : 0;

        // 3. Shared time embedding + SiLU and partial-RoPE cos/sin tables (computed once).
        var timeSiLU = ComputeTimeEmbedding(t);
        var ropeCos = ws.Cfm.RopeCos;
        var ropeSin = ws.Cfm.RopeSin;
        FillRopeTables(frames, ropeCos, ropeSin);

        var norm = ws.Cfm.Norm;
        var qkv = ws.Cfm.Qkv;
        var attnOut = ws.Cfm.AttnOut;
        var proj = ws.Cfm.Proj;
        var inter = ws.Cfm.Inter;
        var ffOut = ws.Cfm.FfOut;
        var mod = ws.Cfm.Mod;
        var modNext = ws.Cfm.ModNext;
        var modOut = ws.Cfm.ModOut;

        // 4. 22 DiT blocks: shared AdaLN MatVec, M = 2 * frames SGEMMs, parallel batch * Heads AttentionSgemm,
        //    and fused residual + next LayerNormModulate (including final norm_out).
        var tm = timing ? new CfmTiming() : null;
        long tTime1 = timing ? Stopwatch.GetTimestamp() : 0;
        long tsBlocks = Stopwatch.GetTimestamp();
        var attnWs = ws.Attn;
        tm?.Begin();
        MatVec(timeSiLU, _blocks[0].AttnNormWeight, 6 * Hidden, Hidden, _blocks[0].AttnNormBias, mod);
        LayerNormModulate(hidden, norm, totalRows, mod, scaleOffset: Hidden, shiftOffset: 0, threads);
        if (tm != null) tm.Qkv += tm.End();
        for (int n = 0; n < Blocks; n++)
        {
            if (n + 1 < Blocks)
            {
                var nextBlock = _blocks[n + 1];
                ForwardBlock(hidden, frames, batch, timeSiLU, _blocks[n], threads,
                    norm, qkv, attnOut, proj, inter, ffOut, mod, modNext,
                    nextBlock.AttnNormWeight, nextBlock.AttnNormBias, 6 * Hidden,
                    nextScaleOffset: Hidden, nextShiftOffset: 0, nextNormOut: norm,
                    ropeCos, ropeSin, attnWs, tm);
                (mod, modNext) = (modNext, mod);
            }
            else
            {
                ForwardBlock(hidden, frames, batch, timeSiLU, _blocks[n], threads,
                    norm, qkv, attnOut, proj, inter, ffOut, mod, modOut,
                    _normOutW, _normOutB, 2 * Hidden,
                    nextScaleOffset: 0, nextShiftOffset: Hidden, nextNormOut: hidden,
                    ropeCos, ropeSin, attnWs, tm);
            }
        }
        if (tm != null)
            Console.WriteLine($"[cfm_step_pair] T={frames} B=2 in={Stopwatch.GetElapsedTime(tIn0, tIn1).TotalMilliseconds:F1} conv={Stopwatch.GetElapsedTime(tIn1, tConv1).TotalMilliseconds:F1} timeRope={Stopwatch.GetElapsedTime(tConv1, tTime1).TotalMilliseconds:F1} blocks={Stopwatch.GetElapsedTime(tsBlocks).TotalMilliseconds:F1}ms " +
                $"qkv={tm.Qkv:F1} attn={tm.Attn:F1} out={tm.Out:F1} ff={tm.Ff:F1}");

        // 5. Batched proj_out -> split channel-major [100, T] velocities (norm_out AdaLN already fused).
        var velT = ws.Cfm.VelT;
        NativeBlas.SgemmPackedB(totalRows, Mel, Hidden, hidden, Hidden, _projOutW, velT, Mel, maxThreads: st);
        AddBiasRows(velT, totalRows, Mel, _projOutB, threads);

        var positive = new float[Mel * frames];
        var negative = new float[Mel * frames];
        int negRowBase = frames * Mel;
        for (int i = 0; i < frames; i++)
        {
            int posSrc = i * Mel;
            int negSrc = negRowBase + posSrc;
            for (int c = 0; c < Mel; c++)
            {
                int dst = c * frames + i;
                positive[dst] = velT[posSrc + c];
                negative[dst] = velT[negSrc + c];
            }
        }
        return (positive, negative);
    }

    private void FillRopeTables(int frames, float[] ropeCos, float[] ropeSin)
    {
        for (int i = 0; i < frames; i++)
        {
            int off = i * 32;
            for (int p = 0; p < 32; p++)
            {
                float angle = i * _ropeFreq[p];
                ropeCos[off + p] = MathF.Cos(angle);
                ropeSin[off + p] = MathF.Sin(angle);
            }
        }
    }

    /// <summary>
    /// 预热：构造一个按 <paramref name="frames"/> 和 <paramref name="batch"/> 预分配的 workspace 并放入池中，
    /// 供后续 Step / StepPair 复用；ConcurrentBag 的并发 Add/TryTake 保证与并发调用无竞争。
    /// </summary>
    public void Warmup(int frames, int batch = 1)
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (batch <= 0) throw new ArgumentOutOfRangeException(nameof(batch));
        var ws = new StepWorkspace();
        ws.Ensure(frames, batch);
        ReturnWorkspace(ws);
    }

    private float[] ComputeTimeEmbedding(float t)
    {
        var emb = new float[256];
        float scaled = t * 1000f;
        for (int j = 0; j < 128; j++)
        {
            float angle = scaled * _timeFreq[j];
            emb[j] = MathF.Sin(angle);
            emb[128 + j] = MathF.Cos(angle);
        }
        var h = new float[Hidden];
        MatVec(emb, _timeW0, Hidden, 256, _timeB0, h);
        for (int i = 0; i < Hidden; i++) h[i] = Silu(h[i]);
        var te = new float[Hidden];
        MatVec(h, _timeW2, Hidden, Hidden, _timeB2, te);
        for (int i = 0; i < Hidden; i++) te[i] = Silu(te[i]);
        return te;
    }

    private sealed class CfmTiming
    {
        public double Qkv, Attn, Out, Ff;
        private long _t0;
        public void Begin() => _t0 = Stopwatch.GetTimestamp();
        public double End() => Stopwatch.GetElapsedTime(_t0).TotalMilliseconds;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ForwardBlock(float[] hidden, int frames, int batch, float[] timeSiLU, Block block, int threads,
        float[] norm, float[] qkv, float[] attnOut, float[] proj,
        float[] inter, float[] ffOut, float[] mod, float[] nextMod,
        float[] nextModWeight, float[] nextModBias, int nextModDim,
        int nextScaleOffset, int nextShiftOffset, float[] nextNormOut,
        float[] ropeCos, float[] ropeSin,
        AttentionWorkspace attnWs, CfmTiming? tm)
    {
        int totalRows = checked(batch * frames);
        int st = Math.Min(threads, CfmSgemmThreads);

        // Attention path (norm and mod are already prepared before entering this block).
        tm?.Begin();
        NativeBlas.SgemmPackedB(totalRows, 3 * Hidden, Hidden, norm, Hidden, block.QKVWeight, qkv, 3 * Hidden, maxThreads: st);
        AddBiasAndRope(qkv, totalRows, frames, block.QKVBias, ropeCos, ropeSin, threads);
        if (tm != null) tm.Qkv += tm.End();
        tm?.Begin();
        AttentionSgemm(qkv, attnOut, frames, batch, threads, attnWs);
        if (tm != null) tm.Attn += tm.End();
        tm?.Begin();
        NativeBlas.SgemmPackedB(totalRows, Hidden, Hidden, attnOut, Hidden, block.OutWeight, proj, Hidden, maxThreads: st);
        int gateA = 2 * Hidden;
        BiasGateResidualLayerNormModulate(hidden, proj, block.OutBias, norm, totalRows,
            mod, gateOffset: gateA, mod, scaleOffset: 4 * Hidden, shiftOffset: 3 * Hidden, threads);
        if (tm != null) tm.Out += tm.End();
        tm?.Begin();
        // Feed-forward path.
        NativeBlas.SgemmPackedB(totalRows, Ffn, Hidden, norm, Hidden, block.Ff1Weight, inter, Ffn, maxThreads: st);
        BiasGeluTanhInPlace(inter, block.Ff1Bias, totalRows, Ffn, threads);
        NativeBlas.SgemmPackedB(totalRows, Hidden, Ffn, inter, Ffn, block.Ff2Weight, ffOut, Hidden, maxThreads: st);
        MatVec(timeSiLU, nextModWeight, nextModDim, Hidden, nextModBias, nextMod);
        int gateF = 5 * Hidden;
        BiasGateResidualLayerNormModulate(hidden, ffOut, block.Ff2Bias, nextNormOut, totalRows,
            mod, gateOffset: gateF, nextMod, scaleOffset: nextScaleOffset, shiftOffset: nextShiftOffset, threads);
        if (tm != null) tm.Ff += tm.End();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AddBiasAndRope(float[] qkv, int totalRows, int frames, float[] bias, float[] cosTable, float[] sinTable, int threads)
    {
        Parallel.For(0, totalRows, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            int baseIdx = i * 3 * Hidden;
            int pos = i < frames ? i : i % frames;
            int tableIdx = pos * 32;
            if (MathOps.HasAvx2Fma)
            {
                fixed (float* qp = qkv, bp = bias, csp = cosTable, snp = sinTable)
                {
                    float* row = qp + baseIdx;
                    for (int seg = 0; seg < 3; seg++)
                    {
                        float* p = row + seg * Hidden;
                        float* bs = bp + seg * Hidden;
                        int c = 0;
                        for (; c + 8 <= Hidden; c += 8)
                            Avx.Store(p + c, Avx.Add(Avx.LoadVector256(p + c), Avx.LoadVector256(bs + c)));
                        for (; c < Hidden; c++) p[c] += bs[c];
                    }
                    // Vectorized partial RoPE on first 64 channels (32 interleaved even/odd pairs).
                    float* cPtr = csp + tableIdx;
                    float* sPtr = snp + tableIdx;
                    for (int seg = 0; seg < 2; seg++)
                    {
                        float* p = row + seg * Hidden;
                        for (int k = 0; k < 32; k += 4)
                        {
                            var v = Avx.LoadVector256(p + 2 * k); // [a0, b0, a1, b1, a2, b2, a3, b3]
                            var cv128 = Sse.LoadVector128(cPtr + k);
                            var sv128 = Sse.LoadVector128(sPtr + k);
                            var cv = Vector256.Create(Sse.UnpackLow(cv128, cv128), Sse.UnpackHigh(cv128, cv128));
                            var sv = Vector256.Create(Sse.UnpackLow(sv128, sv128), Sse.UnpackHigh(sv128, sv128));
                            var swp = Avx.Permute(v, 0xB1);        // [b0, a0, b1, a1, b2, a2, b3, a3]
                            // AddSub: even lanes subtract (a*c - b*s), odd lanes add (b*c + a*s)!
                            Avx.Store(p + 2 * k, Avx.AddSubtract(Avx.Multiply(v, cv), Avx.Multiply(swp, sv)));
                        }
                    }
                }
            }
            else
            {
                for (int seg = 0; seg < 3; seg++)
                    for (int c = 0; c < Hidden; c++) qkv[baseIdx + seg * Hidden + c] += bias[seg * Hidden + c];
                for (int seg = 0; seg < 2; seg++)
                {
                    int off = baseIdx + seg * Hidden;
                    for (int p = 0; p < 32; p++)
                    {
                        float c = cosTable[tableIdx + p];
                        float s = sinTable[tableIdx + p];
                        int idx = off + 2 * p;
                        float a = qkv[idx];
                        float b = qkv[idx + 1];
                        qkv[idx] = a * c - b * s;
                        qkv[idx + 1] = b * c + a * s;
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void BiasGateResidualLayerNormModulate(
        float[] hidden, float[] src, float[] bias, float[] output, int rows,
        float[] gateMod, int gateOffset, float[] normMod, int scaleOffset, int shiftOffset, int threads)
    {
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * Hidden;
            if (avx)
            {
                fixed (float* hp = hidden, sp = src, bp = bias, op = output, gmp = gateMod, nmp = normMod)
                {
                    float* h = hp + row;
                    float* s = sp + row;
                    float* outp = op + row;
                    float* g = gmp + gateOffset;
                    var s0 = Vector256<double>.Zero;
                    var s1 = Vector256<double>.Zero;
                    for (int c = 0; c < Hidden; c += 8)
                    {
                        var sv = Avx.Add(Avx.LoadVector256(s + c), Avx.LoadVector256(bp + c));
                        var hv = Fma.MultiplyAdd(Avx.LoadVector256(g + c), sv, Avx.LoadVector256(h + c));
                        Avx.Store(h + c, hv);
                        s0 = Avx.Add(s0, Avx.ConvertToVector256Double(hv.GetLower()));
                        s1 = Avx.Add(s1, Avx.ConvertToVector256Double(hv.GetUpper()));
                    }
                    double mean = HorizontalSumDouble(s0 + s1) / Hidden;
                    var meanD = Vector256.Create(mean);
                    var v0 = Vector256<double>.Zero;
                    var v1 = Vector256<double>.Zero;
                    for (int c = 0; c < Hidden; c += 8)
                    {
                        var v = Avx.LoadVector256(h + c);
                        var d0 = Avx.Subtract(Avx.ConvertToVector256Double(v.GetLower()), meanD);
                        var d1 = Avx.Subtract(Avx.ConvertToVector256Double(v.GetUpper()), meanD);
                        v0 = Fma.MultiplyAdd(d0, d0, v0);
                        v1 = Fma.MultiplyAdd(d1, d1, v1);
                    }
                    float invStd = 1f / MathF.Sqrt((float)(HorizontalSumDouble(v0 + v1) / Hidden) + LayerNormEps);
                    float meanF = (float)mean;
                    float* sc = nmp + scaleOffset;
                    float* sh = nmp + shiftOffset;
                    var meanV = Vector256.Create(meanF);
                    var invV = Vector256.Create(invStd);
                    var one = Vector256<float>.One;
                    for (int c = 0; c < Hidden; c += 8)
                    {
                        var n = (Avx.LoadVector256(h + c) - meanV) * invV;
                        var y = Fma.MultiplyAdd(n, one + Avx.LoadVector256(sc + c), Avx.LoadVector256(sh + c));
                        Avx.Store(outp + c, y);
                    }
                }
            }
            else
            {
                double sum = 0;
                for (int c = 0; c < Hidden; c++)
                {
                    float hv = hidden[row + c] + gateMod[gateOffset + c] * (src[row + c] + bias[c]);
                    hidden[row + c] = hv;
                    sum += hv;
                }
                double mean = sum / Hidden;
                double variance = 0;
                for (int c = 0; c < Hidden; c++)
                {
                    double d = hidden[row + c] - mean;
                    variance += d * d;
                }
                float invStd = 1f / MathF.Sqrt((float)(variance / Hidden) + LayerNormEps);
                float meanF = (float)mean;
                for (int c = 0; c < Hidden; c++)
                {
                    float n = (hidden[row + c] - meanF) * invStd;
                    output[row + c] = n * (1f + normMod[scaleOffset + c]) + normMod[shiftOffset + c];
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void BiasGateResidual(float[] hidden, float[] src, float[] bias, int rows, int cols,
        float[] mod, int gateOffset, int threads)
    {
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * cols;
            if (avx)
            {
                fixed (float* hp = hidden)
                fixed (float* sp = src)
                fixed (float* bp = bias)
                fixed (float* mp = mod)
                {
                    float* h = hp + row;
                    float* s = sp + row;
                    float* g = mp + gateOffset;
                    int c = 0;
                    for (; c + 8 <= cols; c += 8)
                    {
                        var sv = Avx.Add(Avx.LoadVector256(s + c), Avx.LoadVector256(bp + c));
                        var hv = Fma.MultiplyAdd(Avx.LoadVector256(g + c), sv, Avx.LoadVector256(h + c));
                        Avx.Store(h + c, hv);
                    }
                    for (; c < cols; c++) h[c] += g[c] * (s[c] + bp[c]);
                }
            }
            else
            {
                for (int c = 0; c < cols; c++) hidden[row + c] += mod[gateOffset + c] * (src[row + c] + bias[c]);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void BiasGeluTanhInPlace(float[] data, float[] bias, int rows, int cols, int threads)
    {
        bool avx = MathOps.HasAvx2Fma && cols >= 8;
        var cHalf = Vector256.Create(0.5f);
        var cC = Vector256.Create(GeluC);
        var cS = Vector256.Create(GeluSqrt2OverPi);
        var one = Vector256<float>.One;
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * cols;
            if (avx)
            {
                fixed (float* dp = data)
                fixed (float* bp = bias)
                {
                    float* d = dp + row;
                    int c = 0;
                    for (; c + 8 <= cols; c += 8)
                    {
                        var x = Avx.Add(Avx.LoadVector256(d + c), Avx.LoadVector256(bp + c));
                        var x3 = x * x * x;
                        var arg = cS * (x + cC * x3);
                        var t = MathOps.Tanh256(arg);
                        var y = cHalf * x * (one + t);
                        Avx.Store(d + c, y);
                    }
                    for (; c < cols; c++)
                    {
                        float x = d[c] + bp[c];
                        d[c] = 0.5f * x * (1f + MathF.Tanh(GeluSqrt2OverPi * (x + GeluC * x * x * x)));
                    }
                }
            }
            else
            {
                for (int c = 0; c < cols; c++)
                {
                    float x = data[row + c] + bias[c];
                    data[row + c] = 0.5f * x * (1f + MathF.Tanh(GeluSqrt2OverPi * (x + GeluC * x * x * x)));
                }
            }
        });
    }

    private const int AttnQueryBlock = 8;
    private static readonly int AttnTileQ =
        int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_CFM_ATTN_TILE"), out int atq) && atq >= 6 ? atq : 42;

    private sealed class AttentionWorkspace
    {
        public float[][] Q = Array.Empty<float[]>();
        public float[][] KT = Array.Empty<float[]>();
        public float[][] VPacked = Array.Empty<float[]>();
        public float[][] Scores = Array.Empty<float[]>();
        public float[][] OutBlock = Array.Empty<float[]>();
        public float[][] InvSum = Array.Empty<float[]>();
        public int Capacity { get; private set; }
        public int BatchCapacity { get; private set; }

        public void Ensure(int frames, int batch = 1)
        {
            if (frames <= Capacity && batch <= BatchCapacity) return;
            int targetFrames = Math.Max(Capacity, frames);
            int targetBatch = Math.Max(BatchCapacity, batch);
            int targetSlots = checked(targetBatch * Heads);
            int prevSlots = BatchCapacity * Heads;
            bool growFrames = targetFrames > Capacity;

            if (targetSlots > prevSlots)
            {
                Array.Resize(ref Q, targetSlots);
                Array.Resize(ref KT, targetSlots);
                Array.Resize(ref VPacked, targetSlots);
                Array.Resize(ref Scores, targetSlots);
                Array.Resize(ref OutBlock, targetSlots);
                Array.Resize(ref InvSum, targetSlots);
            }

            Capacity = targetFrames;
            BatchCapacity = targetBatch;
            int qSize = checked(targetFrames * HeadDim);
            int kPackedSize = checked(((targetFrames + 15) / 16) * HeadDim * 16);
            int vPackedSize = checked(targetFrames * HeadDim);
            int sSize = checked(AttnTileQ * targetFrames);
            int blockSize = AttnTileQ * HeadDim;
            int startSlot = growFrames ? 0 : prevSlots;
            for (int slot = startSlot; slot < targetSlots; slot++)
            {
                Q[slot] = new float[qSize];
                KT[slot] = new float[kPackedSize];
                VPacked[slot] = new float[vPackedSize];
                Scores[slot] = new float[sSize];
                OutBlock[slot] = new float[blockSize];
                InvSum[slot] = new float[AttnTileQ];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AttentionSgemm(float[] qkv, float[] attnOut, int frames, int batch, int threads, AttentionWorkspace ws)
    {
        int totalHeads = checked(batch * Heads);
        Parallel.For(0, totalHeads, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
        {
            int b = task / Heads;
            int head = task % Heads;
            int rowOffset = b * frames;
            long qkvOffset = (long)rowOffset * 3 * Hidden;
            var qh = ws.Q[task];
            var kp = ws.KT[task];
            var vp = ws.VPacked[task];
            var scores = ws.Scores[task];
            var outBlock = ws.OutBlock[task];
            var invSum = ws.InvSum[task];
            int col = head * HeadDim;
            int kCol = Hidden + col;
            int vCol = 2 * Hidden + col;
            // Apply full 1/sqrt(64) = 0.125f (exact IEEE-754 exponent decrement) to Q only,
            // saving 16*frames*64 multiplies during K^T packing.
            if (MathOps.HasAvx2Fma)
            {
                var scaleV = Vector256.Create(0.125f);
                fixed (float* qp = qh, qkvp = qkv)
                {
                    float* qkvBase = qkvp + qkvOffset;
                    for (int i = 0; i < frames; i++)
                    {
                        float* src = qkvBase + (long)i * 3 * Hidden + col;
                        float* d = qp + (long)i * HeadDim;
                        for (int d0 = 0; d0 < HeadDim; d0 += 8)
                            Avx.Store(d + d0, Avx.Multiply(Avx.LoadVector256(src + d0), scaleV));
                    }
                }
            }
            else
            {
                for (int i = 0; i < frames; i++)
                {
                    int srcQ = (rowOffset + i) * 3 * Hidden + col;
                    int dst = i * HeadDim;
                    for (int d = 0; d < HeadDim; d++)
                        qh[dst + d] = qkv[srcQ + d] * 0.125f;
                }
            }
            // Pack K^T [64, frames] (unscaled) and V [frames, 64] for the 6x16 packed SGEMM kernel.
            int nPanels = (frames + 15) / 16;
            if (MathOps.HasAvx2Fma)
            {
                fixed (float* kpp = kp)
                fixed (float* qkvp = qkv)
                {
                    float* qkvBase = qkvp + qkvOffset;
                    var zeroV = Vector256<float>.Zero;
                    for (int jp = 0; jp < nPanels; jp++)
                    {
                        long panelBase = (long)jp * HeadDim * 16;
                        int j0 = jp * 16;
                        for (int kk0 = 0; kk0 < HeadDim; kk0 += 8)
                        {
                            // First 8 rows of the panel.
                            Vector256<float> r0 = j0 + 0 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 0) * 3 * Hidden + kCol + kk0) : zeroV;
                            Vector256<float> r1 = j0 + 1 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 1) * 3 * Hidden + kCol + kk0) : zeroV;
                            Vector256<float> r2 = j0 + 2 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 2) * 3 * Hidden + kCol + kk0) : zeroV;
                            Vector256<float> r3 = j0 + 3 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 3) * 3 * Hidden + kCol + kk0) : zeroV;
                            Vector256<float> r4 = j0 + 4 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 4) * 3 * Hidden + kCol + kk0) : zeroV;
                            Vector256<float> r5 = j0 + 5 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 5) * 3 * Hidden + kCol + kk0) : zeroV;
                            Vector256<float> r6 = j0 + 6 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 6) * 3 * Hidden + kCol + kk0) : zeroV;
                            Vector256<float> r7 = j0 + 7 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 7) * 3 * Hidden + kCol + kk0) : zeroV;
                            Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7,
                                out var c0, out var c1, out var c2, out var c3, out var c4, out var c5, out var c6, out var c7);
                            float* pBase = kpp + panelBase + kk0 * 16;
                            Avx.Store(pBase + 0 * 16, c0);
                            Avx.Store(pBase + 1 * 16, c1);
                            Avx.Store(pBase + 2 * 16, c2);
                            Avx.Store(pBase + 3 * 16, c3);
                            Avx.Store(pBase + 4 * 16, c4);
                            Avx.Store(pBase + 5 * 16, c5);
                            Avx.Store(pBase + 6 * 16, c6);
                            Avx.Store(pBase + 7 * 16, c7);
                            // Second 8 rows of the panel.
                            r0 = j0 + 8 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 8) * 3 * Hidden + kCol + kk0) : zeroV;
                            r1 = j0 + 9 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 9) * 3 * Hidden + kCol + kk0) : zeroV;
                            r2 = j0 + 10 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 10) * 3 * Hidden + kCol + kk0) : zeroV;
                            r3 = j0 + 11 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 11) * 3 * Hidden + kCol + kk0) : zeroV;
                            r4 = j0 + 12 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 12) * 3 * Hidden + kCol + kk0) : zeroV;
                            r5 = j0 + 13 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 13) * 3 * Hidden + kCol + kk0) : zeroV;
                            r6 = j0 + 14 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 14) * 3 * Hidden + kCol + kk0) : zeroV;
                            r7 = j0 + 15 < frames ? Avx.LoadVector256(qkvBase + (long)(j0 + 15) * 3 * Hidden + kCol + kk0) : zeroV;
                            Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7,
                                out c0, out c1, out c2, out c3, out c4, out c5, out c6, out c7);
                            Avx.Store(pBase + 0 * 16 + 8, c0);
                            Avx.Store(pBase + 1 * 16 + 8, c1);
                            Avx.Store(pBase + 2 * 16 + 8, c2);
                            Avx.Store(pBase + 3 * 16 + 8, c3);
                            Avx.Store(pBase + 4 * 16 + 8, c4);
                            Avx.Store(pBase + 5 * 16 + 8, c5);
                            Avx.Store(pBase + 6 * 16 + 8, c6);
                            Avx.Store(pBase + 7 * 16 + 8, c7);
                        }
                    }
                }
            }
            else
            {
                for (int jp = 0; jp < nPanels; jp++)
                {
                    long panelBase = (long)jp * HeadDim * 16;
                    int j0 = jp * 16;
                    int cols = Math.Min(16, frames - j0);
                    for (int kk = 0; kk < HeadDim; kk++)
                    {
                        long dst = panelBase + (long)kk * 16;
                        int lane = 0;
                        for (; lane < cols; lane++)
                            kp[dst + lane] = qkv[(rowOffset + j0 + lane) * 3 * Hidden + kCol + kk];
                        for (; lane < 16; lane++) kp[dst + lane] = 0f;
                    }
                }
            }
            for (int jp = 0; jp < 4; jp++)
            {
                long panelBase = (long)jp * frames * 16;
                int j0 = jp * 16;
                if (MathOps.HasAvx2Fma)
                {
                    fixed (float* vpp = vp)
                    fixed (float* qkvp = qkv)
                    {
                        float* qkvBase = qkvp + qkvOffset;
                        for (int kk = 0; kk < frames; kk++)
                        {
                            float* src = qkvBase + (long)kk * 3 * Hidden + vCol + j0;
                            float* dst = vpp + panelBase + (long)kk * 16;
                            Avx.Store(dst, Avx.LoadVector256(src));
                            Avx.Store(dst + 8, Avx.LoadVector256(src + 8));
                        }
                    }
                }
                else
                {
                    for (int kk = 0; kk < frames; kk++)
                    {
                        int src = (rowOffset + kk) * 3 * Hidden + vCol + j0;
                        long dst = panelBase + (long)kk * 16;
                        for (int lane = 0; lane < 16; lane++) vp[dst + lane] = qkv[src + lane];
                    }
                }
            }
            for (int q0 = 0; q0 < frames; q0 += AttnTileQ)
            {
                int qRows = Math.Min(AttnTileQ, frames - q0);
                NativeBlas.SgemmPackedBOffset(qRows, frames, HeadDim, qh, HeadDim, kp, scores, frames, accumulate: false, maxThreads: 1, aOffset: q0 * HeadDim);
                if (MathOps.HasAvx2Fma && frames >= 8)
                {
                    fixed (float* sp = scores)
                    {
                        for (int i = 0; i < qRows; i++)
                        {
                            float* row = sp + (long)i * frames;
                            var vmax = Vector256.Create(float.NegativeInfinity);
                            int j = 0;
                            for (; j + 8 <= frames; j += 8)
                                vmax = Avx.Max(vmax, Avx.LoadVector256(row + j));
                            float max = HorizontalMax(vmax);
                            for (; j < frames; j++) if (row[j] > max) max = row[j];
                            var vmaxB = Vector256.Create(max);
                            var dsum = Vector256<double>.Zero;
                            j = 0;
                            for (; j + 8 <= frames; j += 8)
                            {
                                var e = MathOps.Exp256Neg(Avx.Subtract(Avx.LoadVector256(row + j), vmaxB));
                                Avx.Store(row + j, e);
                                dsum = Avx.Add(dsum, Avx.ConvertToVector256Double(e.GetLower()));
                                dsum = Avx.Add(dsum, Avx.ConvertToVector256Double(e.GetUpper()));
                            }
                            double sum = HorizontalSumDouble(dsum);
                            for (; j < frames; j++)
                            {
                                float e = MathF.Exp(row[j] - max);
                                row[j] = e;
                                sum += e;
                            }
                            float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                            invSum[i] = inv;
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < qRows; i++)
                    {
                        int row = i * frames;
                        float max = float.NegativeInfinity;
                        for (int j = 0; j < frames; j++) if (scores[row + j] > max) max = scores[row + j];
                        double sum = 0;
                        for (int j = 0; j < frames; j++)
                        {
                            float e = MathF.Exp(scores[row + j] - max);
                            scores[row + j] = e;
                            sum += e;
                        }
                        invSum[i] = sum > 0 ? (float)(1.0 / sum) : 0f;
                    }
                }
                NativeBlas.SgemmPackedB(qRows, HeadDim, frames, scores, frames, vp, outBlock, HeadDim, maxThreads: 1);
                for (int i = 0; i < qRows; i++)
                {
                    float inv = invSum[i];
                    int dstRow = (rowOffset + q0 + i) * Hidden + col;
                    if (MathOps.HasAvx2Fma)
                    {
                        var invV = Vector256.Create(inv);
                        fixed (float* obp = outBlock)
                        fixed (float* aop = attnOut)
                        {
                            float* src = obp + i * HeadDim;
                            float* dst = aop + dstRow;
                            for (int d = 0; d < HeadDim; d += 8)
                                Avx.Store(dst + d, Avx.Multiply(Avx.LoadVector256(src + d), invV));
                        }
                    }
                    else
                    {
                        for (int d = 0; d < HeadDim; d++) attnOut[dstRow + d] = outBlock[i * HeadDim + d] * inv;
                    }
                }
            }
        });
    }

    private static unsafe void Attention(float[] q, float[] k, float[] v, float[] attnOut, int frames, int threads)
    {
        if (!(Avx2.IsSupported && Fma.IsSupported))
        {
            AttentionScalar(q, k, v, attnOut, frames, threads);
            return;
        }
        const int Br = AttnQueryBlock;
        int qBlocks = (frames + Br - 1) / Br;
        Parallel.For(0, Heads * qBlocks, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
        {
            int head = task / qBlocks;
            int qb = task % qBlocks;
            int i0 = qb * Br;
            int rows = Math.Min(Br, frames - i0);
            int col = head * HeadDim;
            var scores = ArrayPool<float>.Shared.Rent(Br * frames);
            try
            {
                fixed (float* qp = q, kp = k, vp = v, op = attnOut)
                fixed (float* sc = scores)
                {
                    if (rows == Br)
                    {
                        // QK^T: read each K row once for all 8 queries in this block.
                        for (int j = 0; j < frames; j++)
                        {
                            float* krow = kp + (long)j * Hidden + col;
                            var k0 = Avx.LoadVector256(krow + 0); var k1 = Avx.LoadVector256(krow + 8);
                            var k2 = Avx.LoadVector256(krow + 16); var k3 = Avx.LoadVector256(krow + 24);
                            var k4 = Avx.LoadVector256(krow + 32); var k5 = Avx.LoadVector256(krow + 40);
                            var k6 = Avx.LoadVector256(krow + 48); var k7 = Avx.LoadVector256(krow + 56);
                            for (int r = 0; r < Br; r++)
                            {
                                float* qr = qp + (long)(i0 + r) * Hidden + col;
                                var acc = Vector256<float>.Zero;
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 0), k0, acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 8), k1, acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 16), k2, acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 24), k3, acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 32), k4, acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 40), k5, acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 48), k6, acc);
                                acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + 56), k7, acc);
                                sc[r * frames + j] = HorizontalSum(acc) * 0.125f;
                            }
                        }
                        for (int r = 0; r < Br; r++)
                        {
                            float* row = sc + r * frames;
                            float max = float.NegativeInfinity;
                            for (int j = 0; j < frames; j++) if (row[j] > max) max = row[j];
                            double sum = 0;
                            for (int j = 0; j < frames; j++)
                            {
                                float e = MathF.Exp(row[j] - max);
                                row[j] = e;
                                sum += e;
                            }
                            float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                            for (int j = 0; j < frames; j++) row[j] *= inv;
                        }
                        // P @ V: for each 8-wide output chunk, read each V row once for 8 queries.
                        for (int dc = 0; dc < HeadDim; dc += 8)
                        {
                            var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
                            var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
                            var a4 = Vector256<float>.Zero; var a5 = Vector256<float>.Zero;
                            var a6 = Vector256<float>.Zero; var a7 = Vector256<float>.Zero;
                            for (int j = 0; j < frames; j++)
                            {
                                var vv = Avx.LoadVector256(vp + (long)j * Hidden + col + dc);
                                a0 = Fma.MultiplyAdd(Vector256.Create(sc[0 * frames + j]), vv, a0);
                                a1 = Fma.MultiplyAdd(Vector256.Create(sc[1 * frames + j]), vv, a1);
                                a2 = Fma.MultiplyAdd(Vector256.Create(sc[2 * frames + j]), vv, a2);
                                a3 = Fma.MultiplyAdd(Vector256.Create(sc[3 * frames + j]), vv, a3);
                                a4 = Fma.MultiplyAdd(Vector256.Create(sc[4 * frames + j]), vv, a4);
                                a5 = Fma.MultiplyAdd(Vector256.Create(sc[5 * frames + j]), vv, a5);
                                a6 = Fma.MultiplyAdd(Vector256.Create(sc[6 * frames + j]), vv, a6);
                                a7 = Fma.MultiplyAdd(Vector256.Create(sc[7 * frames + j]), vv, a7);
                            }
                            Avx.Store(op + (long)(i0 + 0) * Hidden + col + dc, a0);
                            Avx.Store(op + (long)(i0 + 1) * Hidden + col + dc, a1);
                            Avx.Store(op + (long)(i0 + 2) * Hidden + col + dc, a2);
                            Avx.Store(op + (long)(i0 + 3) * Hidden + col + dc, a3);
                            Avx.Store(op + (long)(i0 + 4) * Hidden + col + dc, a4);
                            Avx.Store(op + (long)(i0 + 5) * Hidden + col + dc, a5);
                            Avx.Store(op + (long)(i0 + 6) * Hidden + col + dc, a6);
                            Avx.Store(op + (long)(i0 + 7) * Hidden + col + dc, a7);
                        }
                    }
                    else
                    {
                        for (int r = 0; r < rows; r++)
                        {
                            int i = i0 + r;
                            float* qr = qp + (long)i * Hidden + col;
                            float* row = sc + r * frames;
                            float max = float.NegativeInfinity;
                            for (int j = 0; j < frames; j++)
                            {
                                float* krow = kp + (long)j * Hidden + col;
                                var acc = Vector256<float>.Zero;
                                for (int d = 0; d < HeadDim; d += 8)
                                    acc = Fma.MultiplyAdd(Avx.LoadVector256(qr + d), Avx.LoadVector256(krow + d), acc);
                                float s = HorizontalSum(acc) * 0.125f;
                                row[j] = s;
                                if (s > max) max = s;
                            }
                            double sum = 0;
                            for (int j = 0; j < frames; j++)
                            {
                                float e = MathF.Exp(row[j] - max);
                                row[j] = e;
                                sum += e;
                            }
                            float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                            for (int j = 0; j < frames; j++) row[j] *= inv;
                            float* orow = op + (long)i * Hidden + col;
                            var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
                            var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
                            var a4 = Vector256<float>.Zero; var a5 = Vector256<float>.Zero;
                            var a6 = Vector256<float>.Zero; var a7 = Vector256<float>.Zero;
                            for (int j = 0; j < frames; j++)
                            {
                                var pv = Vector256.Create(row[j]);
                                float* vrow = vp + (long)j * Hidden + col;
                                a0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vrow + 0), a0);
                                a1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vrow + 8), a1);
                                a2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vrow + 16), a2);
                                a3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vrow + 24), a3);
                                a4 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vrow + 32), a4);
                                a5 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vrow + 40), a5);
                                a6 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vrow + 48), a6);
                                a7 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vrow + 56), a7);
                            }
                            Avx.Store(orow + 0, a0); Avx.Store(orow + 8, a1);
                            Avx.Store(orow + 16, a2); Avx.Store(orow + 24, a3);
                            Avx.Store(orow + 32, a4); Avx.Store(orow + 40, a5);
                            Avx.Store(orow + 48, a6); Avx.Store(orow + 56, a7);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scores);
            }
        });
    }

    private static void Transpose8x8(Vector256<float> r0, Vector256<float> r1, Vector256<float> r2, Vector256<float> r3,
        Vector256<float> r4, Vector256<float> r5, Vector256<float> r6, Vector256<float> r7,
        out Vector256<float> c0, out Vector256<float> c1, out Vector256<float> c2, out Vector256<float> c3,
        out Vector256<float> c4, out Vector256<float> c5, out Vector256<float> c6, out Vector256<float> c7)
    {
        var t0 = Avx.UnpackLow(r0, r1);
        var t1 = Avx.UnpackHigh(r0, r1);
        var t2 = Avx.UnpackLow(r2, r3);
        var t3 = Avx.UnpackHigh(r2, r3);
        var t4 = Avx.UnpackLow(r4, r5);
        var t5 = Avx.UnpackHigh(r4, r5);
        var t6 = Avx.UnpackLow(r6, r7);
        var t7 = Avx.UnpackHigh(r6, r7);
        var tt0 = Avx.Shuffle(t0, t2, 0x44);
        var tt1 = Avx.Shuffle(t0, t2, 0xEE);
        var tt2 = Avx.Shuffle(t1, t3, 0x44);
        var tt3 = Avx.Shuffle(t1, t3, 0xEE);
        var tt4 = Avx.Shuffle(t4, t6, 0x44);
        var tt5 = Avx.Shuffle(t4, t6, 0xEE);
        var tt6 = Avx.Shuffle(t5, t7, 0x44);
        var tt7 = Avx.Shuffle(t5, t7, 0xEE);
        c0 = Avx.Permute2x128(tt0, tt4, 0x20);
        c1 = Avx.Permute2x128(tt1, tt5, 0x20);
        c2 = Avx.Permute2x128(tt2, tt6, 0x20);
        c3 = Avx.Permute2x128(tt3, tt7, 0x20);
        c4 = Avx.Permute2x128(tt0, tt4, 0x31);
        c5 = Avx.Permute2x128(tt1, tt5, 0x31);
        c6 = Avx.Permute2x128(tt2, tt6, 0x31);
        c7 = Avx.Permute2x128(tt3, tt7, 0x31);
    }

    private static float HorizontalSum(Vector256<float> v)
    {
        var s = v.GetLower() + v.GetUpper();
        var s2 = s.GetLower() + s.GetUpper();
        return s2.ToScalar() + s2.GetElement(1);
    }

    private static float HorizontalMax(Vector256<float> v)
    {
        var s = Avx.Max(v.GetLower(), v.GetUpper());
        var lo = s.GetLower();
        var hi = s.GetUpper();
        float m1 = MathF.Max(lo.ToScalar(), lo.GetElement(1));
        float m2 = MathF.Max(hi.ToScalar(), hi.GetElement(1));
        return MathF.Max(m1, m2);
    }

    private static double HorizontalSumDouble(Vector256<double> v)
    {
        var lo = v.GetLower();
        var hi = Avx.ExtractVector128(v, 1);
        var s = Sse2.Add(lo, hi);
        return s.GetElement(0) + s.GetElement(1);
    }

    private static unsafe void AttentionScalar(float[] q, float[] k, float[] v, float[] attnOut, int frames, int threads)
    {
        // Portable Vector<float> attention fallback for ARM64/NEON and non-AVX2 x86.
        // Processes 4 queries per block so K/V vector loads are reused across queries.
        const int Br = 4;
        int width = Vector<float>.Count;
        int qBlocks = (frames + Br - 1) / Br;
        Parallel.For(0, Heads * qBlocks, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
        {
            int head = task / qBlocks;
            int qb = task % qBlocks;
            int i0 = qb * Br;
            int rows = Math.Min(Br, frames - i0);
            int col = head * HeadDim;
            var scores = ArrayPool<float>.Shared.Rent(Br * frames);
            try
            {
                fixed (float* qp = q, kp = k, vp = v, op = attnOut, sc = scores)
                {
                    if (rows == Br)
                    {
                        for (int j = 0; j < frames; j++)
                        {
                            float* krow = kp + (long)j * Hidden + col;
                            var a0 = Vector<float>.Zero; var a1 = Vector<float>.Zero;
                            var a2 = Vector<float>.Zero; var a3 = Vector<float>.Zero;
                            float* q0 = qp + (long)(i0 + 0) * Hidden + col;
                            float* q1 = qp + (long)(i0 + 1) * Hidden + col;
                            float* q2 = qp + (long)(i0 + 2) * Hidden + col;
                            float* q3 = qp + (long)(i0 + 3) * Hidden + col;
                            for (int d = 0; d < HeadDim; d += width)
                            {
                                var kv = Unsafe.ReadUnaligned<Vector<float>>(krow + d);
                                a0 = Vector.Add(a0, Vector.Multiply(Unsafe.ReadUnaligned<Vector<float>>(q0 + d), kv));
                                a1 = Vector.Add(a1, Vector.Multiply(Unsafe.ReadUnaligned<Vector<float>>(q1 + d), kv));
                                a2 = Vector.Add(a2, Vector.Multiply(Unsafe.ReadUnaligned<Vector<float>>(q2 + d), kv));
                                a3 = Vector.Add(a3, Vector.Multiply(Unsafe.ReadUnaligned<Vector<float>>(q3 + d), kv));
                            }
                            sc[0 * frames + j] = PortableVectorSum(a0) * 0.125f;
                            sc[1 * frames + j] = PortableVectorSum(a1) * 0.125f;
                            sc[2 * frames + j] = PortableVectorSum(a2) * 0.125f;
                            sc[3 * frames + j] = PortableVectorSum(a3) * 0.125f;
                        }
                        for (int r = 0; r < Br; r++)
                        {
                            float* row = sc + r * frames;
                            float max = float.NegativeInfinity;
                            for (int j = 0; j < frames; j++) if (row[j] > max) max = row[j];
                            double sum = 0;
                            for (int j = 0; j < frames; j++)
                            {
                                float e = MathF.Exp(row[j] - max);
                                row[j] = e;
                                sum += e;
                            }
                            float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                            for (int j = 0; j < frames; j++) row[j] *= inv;
                        }
                        for (int dc = 0; dc < HeadDim; dc += width)
                        {
                            var a0 = Vector<float>.Zero; var a1 = Vector<float>.Zero;
                            var a2 = Vector<float>.Zero; var a3 = Vector<float>.Zero;
                            for (int j = 0; j < frames; j++)
                            {
                                var vv = Unsafe.ReadUnaligned<Vector<float>>(vp + (long)j * Hidden + col + dc);
                                a0 = Vector.Add(a0, Vector.Multiply(new Vector<float>(sc[0 * frames + j]), vv));
                                a1 = Vector.Add(a1, Vector.Multiply(new Vector<float>(sc[1 * frames + j]), vv));
                                a2 = Vector.Add(a2, Vector.Multiply(new Vector<float>(sc[2 * frames + j]), vv));
                                a3 = Vector.Add(a3, Vector.Multiply(new Vector<float>(sc[3 * frames + j]), vv));
                            }
                            Unsafe.WriteUnaligned(op + (long)(i0 + 0) * Hidden + col + dc, a0);
                            Unsafe.WriteUnaligned(op + (long)(i0 + 1) * Hidden + col + dc, a1);
                            Unsafe.WriteUnaligned(op + (long)(i0 + 2) * Hidden + col + dc, a2);
                            Unsafe.WriteUnaligned(op + (long)(i0 + 3) * Hidden + col + dc, a3);
                        }
                    }
                    else
                    {
                        for (int r = 0; r < rows; r++)
                        {
                            int i = i0 + r;
                            float* qrow = qp + (long)i * Hidden + col;
                            float* row = sc + r * frames;
                            float max = float.NegativeInfinity;
                            for (int j = 0; j < frames; j++)
                            {
                                float* krow = kp + (long)j * Hidden + col;
                                var acc = Vector<float>.Zero;
                                for (int d = 0; d < HeadDim; d += width)
                                    acc = Vector.Add(acc, Vector.Multiply(
                                        Unsafe.ReadUnaligned<Vector<float>>(qrow + d),
                                        Unsafe.ReadUnaligned<Vector<float>>(krow + d)));
                                float s = PortableVectorSum(acc) * 0.125f;
                                row[j] = s;
                                if (s > max) max = s;
                            }
                            double sum = 0;
                            for (int j = 0; j < frames; j++)
                            {
                                float e = MathF.Exp(row[j] - max);
                                row[j] = e;
                                sum += e;
                            }
                            float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
                            for (int j = 0; j < frames; j++) row[j] *= inv;
                            float* orow = op + (long)i * Hidden + col;
                            for (int dc = 0; dc < HeadDim; dc += width)
                            {
                                var acc = Vector<float>.Zero;
                                for (int j = 0; j < frames; j++)
                                    acc = Vector.Add(acc, Vector.Multiply(new Vector<float>(row[j]),
                                        Unsafe.ReadUnaligned<Vector<float>>(vp + (long)j * Hidden + col + dc)));
                                Unsafe.WriteUnaligned(orow + dc, acc);
                            }
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scores);
            }
        });
    }

    private static float PortableVectorSum(Vector<float> v)
    {
        float s = 0f;
        for (int i = 0; i < Vector<float>.Count; i++) s += v[i];
        return s;
    }

    private static void ApplyRope(float[] data, int frames, float[] cosTable, float[] sinTable)
    {
        // Partial RoPE on the first 64 channels using interleaved (even, odd) pairs and the
        // duplicated cos/sin table of cfm_step.onnx.
        for (int i = 0; i < frames; i++)
        {
            int baseIdx = i * Hidden;
            int tableIdx = i * 32;
            for (int p = 0; p < 32; p++)
            {
                float c = cosTable[tableIdx + p];
                float s = sinTable[tableIdx + p];
                int idx = baseIdx + 2 * p;
                float a = data[idx];
                float b = data[idx + 1];
                data[idx] = a * c - b * s;
                data[idx + 1] = b * c + a * s;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void GroupedConv(float[] input, int frames, float[][][] taps, float[] bias, float[] output, int threads, int batch = 1)
    {
        if (!(Avx2.IsSupported && Fma.IsSupported))
        {
            GroupedConvSgemm(input, frames, taps, bias, output, threads, batch);
            return;
        }
        int paddedLen = frames + 2 * ConvPad;
        int branchLen = checked(frames * Hidden);
        int totalGroups = checked(batch * ConvGroups);
        Parallel.For(0, totalGroups, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
        {
            int b = task / ConvGroups;
            int g = task % ConvGroups;
            int branchOffset = b * branchLen;
            var padded = ArrayPool<float>.Shared.Rent(ConvChannels * paddedLen);
            var outG = ArrayPool<float>.Shared.Rent(ConvChannels * frames);
            try
            {
                for (int c = 0; c < ConvChannels; c++)
                {
                    int baseOff = c * paddedLen;
                    Array.Clear(padded, baseOff, ConvPad);
                    Array.Clear(padded, baseOff + ConvPad + frames, ConvPad);
                    Array.Copy(input, branchOffset + (g * ConvChannels + c) * frames, padded, baseOff + ConvPad, frames);
                }
                var wg = taps[g];
                fixed (float* pp = padded)
                fixed (float* op = outG)
                fixed (float* outp = output)
                {
                    float* branchOut = outp + branchOffset;
                    // Loop o0 outer so the 4 output channels' weights across all 31 taps
                    // (4 * 64 * 31 * 4 = 31.7 KB) stay resident in L1d instead of re-streaming 496 KB from L3.
                    for (int o0 = 0; o0 < ConvChannels; o0 += 4)
                    {
                        int oBase0 = o0 * ConvChannels;
                        int oBase1 = oBase0 + ConvChannels;
                        int oBase2 = oBase1 + ConvChannels;
                        int oBase3 = oBase2 + ConvChannels;
                        int t = 0;
                        for (; t + 16 <= frames; t += 16)
                        {
                            var a00 = Vector256<float>.Zero; var a01 = Vector256<float>.Zero;
                            var a10 = Vector256<float>.Zero; var a11 = Vector256<float>.Zero;
                            var a20 = Vector256<float>.Zero; var a21 = Vector256<float>.Zero;
                            var a30 = Vector256<float>.Zero; var a31 = Vector256<float>.Zero;
                            for (int tap = 0; tap < ConvKernel; tap++)
                            {
                                fixed (float* wp = wg[tap])
                                {
                                    for (int c = 0; c < ConvChannels; c++)
                                    {
                                        float* xp = pp + (long)c * paddedLen + t + tap;
                                        var x0 = Avx.LoadVector256(xp);
                                        var x1 = Avx.LoadVector256(xp + 8);
                                        var w0 = Avx.BroadcastScalarToVector256(wp + oBase0 + c);
                                        a00 = Fma.MultiplyAdd(w0, x0, a00);
                                        a01 = Fma.MultiplyAdd(w0, x1, a01);
                                        var w1 = Avx.BroadcastScalarToVector256(wp + oBase1 + c);
                                        a10 = Fma.MultiplyAdd(w1, x0, a10);
                                        a11 = Fma.MultiplyAdd(w1, x1, a11);
                                        var w2 = Avx.BroadcastScalarToVector256(wp + oBase2 + c);
                                        a20 = Fma.MultiplyAdd(w2, x0, a20);
                                        a21 = Fma.MultiplyAdd(w2, x1, a21);
                                        var w3 = Avx.BroadcastScalarToVector256(wp + oBase3 + c);
                                        a30 = Fma.MultiplyAdd(w3, x0, a30);
                                        a31 = Fma.MultiplyAdd(w3, x1, a31);
                                    }
                                }
                            }
                            float* dst0 = op + (long)o0 * frames + t;
                            Avx.Store(dst0, a00); Avx.Store(dst0 + 8, a01);
                            float* dst1 = dst0 + frames;
                            Avx.Store(dst1, a10); Avx.Store(dst1 + 8, a11);
                            float* dst2 = dst1 + frames;
                            Avx.Store(dst2, a20); Avx.Store(dst2 + 8, a21);
                            float* dst3 = dst2 + frames;
                            Avx.Store(dst3, a30); Avx.Store(dst3 + 8, a31);
                        }
                        for (; t + 8 <= frames; t += 8)
                        {
                            var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
                            var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
                            for (int tap = 0; tap < ConvKernel; tap++)
                            {
                                fixed (float* wp = wg[tap])
                                {
                                    for (int c = 0; c < ConvChannels; c++)
                                    {
                                        var x0 = Avx.LoadVector256(pp + (long)c * paddedLen + t + tap);
                                        a0 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(wp + oBase0 + c), x0, a0);
                                        a1 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(wp + oBase1 + c), x0, a1);
                                        a2 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(wp + oBase2 + c), x0, a2);
                                        a3 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(wp + oBase3 + c), x0, a3);
                                    }
                                }
                            }
                            float* dst0 = op + (long)o0 * frames + t;
                            Avx.Store(dst0, a0);
                            Avx.Store(dst0 + frames, a1);
                            Avx.Store(dst0 + 2 * frames, a2);
                            Avx.Store(dst0 + 3 * frames, a3);
                        }
                        for (; t < frames; t++)
                        {
                            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
                            for (int tap = 0; tap < ConvKernel; tap++)
                            {
                                fixed (float* wp = wg[tap])
                                {
                                    for (int c = 0; c < ConvChannels; c++)
                                    {
                                        float xv = pp[(long)c * paddedLen + t + tap];
                                        s0 += wp[oBase0 + c] * xv;
                                        s1 += wp[oBase1 + c] * xv;
                                        s2 += wp[oBase2 + c] * xv;
                                        s3 += wp[oBase3 + c] * xv;
                                    }
                                }
                            }
                            op[(long)(o0 + 0) * frames + t] = s0;
                            op[(long)(o0 + 1) * frames + t] = s1;
                            op[(long)(o0 + 2) * frames + t] = s2;
                            op[(long)(o0 + 3) * frames + t] = s3;
                        }
                    }
                    var neg20 = Vector256.Create(-20f);
                    var pos20 = Vector256.Create(20f);
                    var two = Vector256.Create(2f);
                    var one = Vector256<float>.One;
                    for (int o = 0; o < ConvChannels; o++)
                    {
                        float bVal = bias[g * ConvChannels + o];
                        float* row = op + (long)o * frames;
                        float* outRow = branchOut + (long)(g * ConvChannels + o) * frames;
                        int i = 0;
                        var bV = Vector256.Create(bVal);
                        for (; i + 8 <= frames; i += 8)
                        {
                            var v = Avx.Add(Avx.LoadVector256(row + i), bV);
                            var xc = Avx.Min(Avx.Max(v, neg20), pos20);
                            var u = MathOps.Exp256(xc);
                            var denom = Avx.Add(Avx.Add(Avx.Multiply(u, u), Avx.Add(u, u)), two);
                            var factor = Avx.Subtract(one, Avx.Divide(two, denom));
                            Avx.Store(outRow + i, Avx.Multiply(v, factor));
                        }
                        for (; i < frames; i++)
                        {
                            float v = row[i] + bVal;
                            outRow[i] = v * MathF.Tanh(Softplus(v));
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(padded);
                ArrayPool<float>.Shared.Return(outG);
            }
        });
    }

    private static void GroupedConvSgemm(float[] input, int frames, float[][][] taps, float[] bias, float[] output, int threads, int batch = 1)
    {
        int paddedLen = frames + 2 * ConvPad;
        int branchLen = checked(frames * Hidden);
        int totalGroups = checked(batch * ConvGroups);
        Parallel.For(0, totalGroups, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
        {
            int b = task / ConvGroups;
            int g = task % ConvGroups;
            int branchOffset = b * branchLen;
            var padded = ArrayPool<float>.Shared.Rent(ConvChannels * paddedLen);
            var outG = ArrayPool<float>.Shared.Rent(ConvChannels * frames);
            try
            {
                for (int c = 0; c < ConvChannels; c++)
                {
                    int baseOff = c * paddedLen;
                    Array.Clear(padded, baseOff, ConvPad);
                    Array.Clear(padded, baseOff + ConvPad + frames, ConvPad);
                    Array.Copy(input, branchOffset + (g * ConvChannels + c) * frames, padded, baseOff + ConvPad, frames);
                }
                for (int tap = 0; tap < ConvKernel; tap++)
                    NativeBlas.Sgemm(ConvChannels, frames, ConvChannels, taps[g][tap], ConvChannels,
                                     padded, paddedLen, outG, frames, accumulate: tap > 0, bOffset: tap, maxThreads: 1);
                for (int o = 0; o < ConvChannels; o++)
                {
                    float bVal = bias[g * ConvChannels + o];
                    int row = o * frames;
                    int outRow = branchOffset + (g * ConvChannels + o) * frames;
                    for (int i = 0; i < frames; i++)
                    {
                        float v = outG[row + i] + bVal;
                        output[outRow + i] = v * MathF.Tanh(Softplus(v));
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(padded);
                ArrayPool<float>.Shared.Return(outG);
            }
        });
    }

    private static float Softplus(float x)
    {
        if (x > 20f) return x;
        return MathF.Log(1f + MathF.Exp(x));
    }

    private static float Silu(float x) => x / (1f + MathF.Exp(-x));

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void MatVec(float[] x, float[] w, int outDim, int inDim, float[]? bias, float[] y)
    {
        int threads = Math.Max(1, NativeBlas.Threads);
        bool avx = MathOps.HasAvx2Fma;
        int blocks4 = outDim / 4;
        if (avx && blocks4 > 0 && inDim % 8 == 0)
        {
            int tasks = Math.Min(threads * 2, blocks4);
            Parallel.For(0, tasks, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
            {
                int b0 = task * blocks4 / tasks;
                int b1 = (task + 1) * blocks4 / tasks;
                fixed (float* xp = x, wp = w, yp = y)
                {
                    for (int b = b0; b < b1; b++)
                    {
                        int o = b * 4;
                        float* r0 = wp + (long)(o + 0) * inDim;
                        float* r1 = r0 + inDim;
                        float* r2 = r1 + inDim;
                        float* r3 = r2 + inDim;
                        var a0 = Vector256<float>.Zero;
                        var a1 = Vector256<float>.Zero;
                        var a2 = Vector256<float>.Zero;
                        var a3 = Vector256<float>.Zero;
                        for (int c = 0; c < inDim; c += 8)
                        {
                            var xv = Avx.LoadVector256(xp + c);
                            a0 = Fma.MultiplyAdd(xv, Avx.LoadVector256(r0 + c), a0);
                            a1 = Fma.MultiplyAdd(xv, Avx.LoadVector256(r1 + c), a1);
                            a2 = Fma.MultiplyAdd(xv, Avx.LoadVector256(r2 + c), a2);
                            a3 = Fma.MultiplyAdd(xv, Avx.LoadVector256(r3 + c), a3);
                        }
                        if (bias != null)
                        {
                            yp[o + 0] = HorizontalSum(a0) + bias[o + 0];
                            yp[o + 1] = HorizontalSum(a1) + bias[o + 1];
                            yp[o + 2] = HorizontalSum(a2) + bias[o + 2];
                            yp[o + 3] = HorizontalSum(a3) + bias[o + 3];
                        }
                        else
                        {
                            yp[o + 0] = HorizontalSum(a0);
                            yp[o + 1] = HorizontalSum(a1);
                            yp[o + 2] = HorizontalSum(a2);
                            yp[o + 3] = HorizontalSum(a3);
                        }
                    }
                }
            });
            for (int o = blocks4 * 4; o < outDim; o++)
            {
                float sum = 0f;
                int row = o * inDim;
                for (int c = 0; c < inDim; c++) sum += x[c] * w[row + c];
                y[o] = sum + (bias != null ? bias[o] : 0f);
            }
            return;
        }
        Parallel.For(0, outDim, new ParallelOptions { MaxDegreeOfParallelism = threads }, o =>
        {
            float sum = 0f;
            int row = o * inDim;
            for (int c = 0; c < inDim; c++) sum += x[c] * w[row + c];
            y[o] = sum + (bias != null ? bias[o] : 0f);
        });
    }

    private static unsafe void GateResidual(float[] hidden, float[] src, int rows, int cols, float[] mod, int gateOffset, int threads)
    {
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * cols;
            if (MathOps.HasAvx2Fma)
            {
                fixed (float* hp = hidden)
                fixed (float* sp = src)
                fixed (float* mp = mod)
                {
                    float* h = hp + row;
                    float* s = sp + row;
                    float* g = mp + gateOffset;
                    int c = 0;
                    for (; c + 8 <= cols; c += 8)
                    {
                        var hv = Avx.LoadVector256(h + c);
                        hv = Fma.MultiplyAdd(Avx.LoadVector256(g + c), Avx.LoadVector256(s + c), hv);
                        Avx.Store(h + c, hv);
                    }
                    for (; c < cols; c++) h[c] += g[c] * s[c];
                }
            }
            else
            {
                for (int c = 0; c < cols; c++) hidden[row + c] += mod[gateOffset + c] * src[row + c];
            }
        });
    }

    private static unsafe void AddInPlace(float[] dst, float[] src, int len, int threads)
    {
        const int chunk = 16384;
        int chunks = (len + chunk - 1) / chunk;
        Parallel.For(0, chunks, new ParallelOptions { MaxDegreeOfParallelism = threads }, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            fixed (float* dp = dst, sp = src)
            {
                int i = start;
                if (MathOps.HasAvx2Fma)
                {
                    for (; i + 8 <= end; i += 8)
                        Avx.Store(dp + i, Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i)));
                }
                for (; i < end; i++) dp[i] += sp[i];
            }
        });
    }

    private static unsafe void AddPairCond(float[] hidden, float[] positiveCond, float[] negativeCond, int branchLen, int threads)
    {
        const int chunk = 16384;
        int chunks = (branchLen + chunk - 1) / chunk;
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, chunks, new ParallelOptions { MaxDegreeOfParallelism = threads }, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(branchLen, start + chunk);
            fixed (float* hp = hidden, posp = positiveCond, negp = negativeCond)
            {
                float* negDst = hp + branchLen;
                int i = start;
                if (avx)
                {
                    for (; i + 8 <= end; i += 8)
                    {
                        var baseV = Avx.LoadVector256(hp + i);
                        Avx.Store(hp + i, Avx.Add(baseV, Avx.LoadVector256(posp + i)));
                        Avx.Store(negDst + i, Avx.Add(baseV, Avx.LoadVector256(negp + i)));
                    }
                }
                for (; i < end; i++)
                {
                    float baseVal = hp[i];
                    hp[i] = baseVal + posp[i];
                    negDst[i] = baseVal + negp[i];
                }
            }
        });
    }

    private static unsafe void TransposeTToC(float[] src, int frames, int channels, float[] dst, int threads, int batch = 1)
    {
        int cBlocks = (channels + 7) / 8;
        int branchLen = checked(frames * channels);
        int totalTasks = checked(batch * cBlocks);
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, totalTasks, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
        {
            int b = task / cBlocks;
            int cb = task % cBlocks;
            int branchOffset = b * branchLen;
            int c0 = cb * 8;
            fixed (float* spBase = src, dpBase = dst)
            {
                float* sp = spBase + branchOffset;
                float* dp = dpBase + branchOffset;
                if (avx && c0 + 8 <= channels && frames >= 8)
                {
                    int t = 0;
                    for (; t + 8 <= frames; t += 8)
                    {
                        var r0 = Avx.LoadVector256(sp + (long)(t + 0) * channels + c0);
                        var r1 = Avx.LoadVector256(sp + (long)(t + 1) * channels + c0);
                        var r2 = Avx.LoadVector256(sp + (long)(t + 2) * channels + c0);
                        var r3 = Avx.LoadVector256(sp + (long)(t + 3) * channels + c0);
                        var r4 = Avx.LoadVector256(sp + (long)(t + 4) * channels + c0);
                        var r5 = Avx.LoadVector256(sp + (long)(t + 5) * channels + c0);
                        var r6 = Avx.LoadVector256(sp + (long)(t + 6) * channels + c0);
                        var r7 = Avx.LoadVector256(sp + (long)(t + 7) * channels + c0);
                        Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7,
                            out var k0, out var k1, out var k2, out var k3, out var k4, out var k5, out var k6, out var k7);
                        Avx.Store(dp + (long)(c0 + 0) * frames + t, k0);
                        Avx.Store(dp + (long)(c0 + 1) * frames + t, k1);
                        Avx.Store(dp + (long)(c0 + 2) * frames + t, k2);
                        Avx.Store(dp + (long)(c0 + 3) * frames + t, k3);
                        Avx.Store(dp + (long)(c0 + 4) * frames + t, k4);
                        Avx.Store(dp + (long)(c0 + 5) * frames + t, k5);
                        Avx.Store(dp + (long)(c0 + 6) * frames + t, k6);
                        Avx.Store(dp + (long)(c0 + 7) * frames + t, k7);
                    }
                    for (; t < frames; t++)
                        for (int c = c0; c < c0 + 8; c++) dp[(long)c * frames + t] = sp[(long)t * channels + c];
                }
                else
                {
                    int c1 = Math.Min(channels, c0 + 8);
                    for (int t = 0; t < frames; t++)
                        for (int c = c0; c < c1; c++) dp[(long)c * frames + t] = sp[(long)t * channels + c];
                }
            }
        });
    }

    private static unsafe void TransposeCToT(float[] src, int channels, int frames, float[] dst, int threads, int batch = 1)
    {
        int tBlocks = (frames + 7) / 8;
        int branchLen = checked(frames * channels);
        int totalTasks = checked(batch * tBlocks);
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, totalTasks, new ParallelOptions { MaxDegreeOfParallelism = threads }, task =>
        {
            int b = task / tBlocks;
            int tb = task % tBlocks;
            int branchOffset = b * branchLen;
            int t0 = tb * 8;
            fixed (float* spBase = src, dpBase = dst)
            {
                float* sp = spBase + branchOffset;
                float* dp = dpBase + branchOffset;
                if (avx && t0 + 8 <= frames && channels >= 8)
                {
                    int c = 0;
                    for (; c + 8 <= channels; c += 8)
                    {
                        var r0 = Avx.LoadVector256(sp + (long)(c + 0) * frames + t0);
                        var r1 = Avx.LoadVector256(sp + (long)(c + 1) * frames + t0);
                        var r2 = Avx.LoadVector256(sp + (long)(c + 2) * frames + t0);
                        var r3 = Avx.LoadVector256(sp + (long)(c + 3) * frames + t0);
                        var r4 = Avx.LoadVector256(sp + (long)(c + 4) * frames + t0);
                        var r5 = Avx.LoadVector256(sp + (long)(c + 5) * frames + t0);
                        var r6 = Avx.LoadVector256(sp + (long)(c + 6) * frames + t0);
                        var r7 = Avx.LoadVector256(sp + (long)(c + 7) * frames + t0);
                        Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7,
                            out var k0, out var k1, out var k2, out var k3, out var k4, out var k5, out var k6, out var k7);
                        Avx.Store(dp + (long)(t0 + 0) * channels + c, k0);
                        Avx.Store(dp + (long)(t0 + 1) * channels + c, k1);
                        Avx.Store(dp + (long)(t0 + 2) * channels + c, k2);
                        Avx.Store(dp + (long)(t0 + 3) * channels + c, k3);
                        Avx.Store(dp + (long)(t0 + 4) * channels + c, k4);
                        Avx.Store(dp + (long)(t0 + 5) * channels + c, k5);
                        Avx.Store(dp + (long)(t0 + 6) * channels + c, k6);
                        Avx.Store(dp + (long)(t0 + 7) * channels + c, k7);
                    }
                    for (; c < channels; c++)
                        for (int t = t0; t < t0 + 8; t++) dp[(long)t * channels + c] = sp[(long)c * frames + t];
                }
                else
                {
                    int t1 = Math.Min(frames, t0 + 8);
                    for (int t = t0; t < t1; t++)
                        for (int c = 0; c < channels; c++) dp[(long)t * channels + c] = sp[(long)c * frames + t];
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void LayerNormModulate(float[] input, float[] output, int rows, float[] mod, int scaleOffset, int shiftOffset, int threads)
    {
        bool avx = MathOps.HasAvx2Fma;
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * Hidden;
            if (avx)
            {
                fixed (float* ip = input, op = output, mp = mod)
                {
                    float* inp = ip + row;
                    float* outp = op + row;
                    var s0 = Vector256<double>.Zero;
                    var s1 = Vector256<double>.Zero;
                    for (int c = 0; c < Hidden; c += 8)
                    {
                        var v = Avx.LoadVector256(inp + c);
                        s0 = Avx.Add(s0, Avx.ConvertToVector256Double(v.GetLower()));
                        s1 = Avx.Add(s1, Avx.ConvertToVector256Double(v.GetUpper()));
                    }
                    double mean = HorizontalSumDouble(s0 + s1) / Hidden;
                    var meanD = Vector256.Create(mean);
                    var v0 = Vector256<double>.Zero;
                    var v1 = Vector256<double>.Zero;
                    for (int c = 0; c < Hidden; c += 8)
                    {
                        var v = Avx.LoadVector256(inp + c);
                        var d0 = Avx.Subtract(Avx.ConvertToVector256Double(v.GetLower()), meanD);
                        var d1 = Avx.Subtract(Avx.ConvertToVector256Double(v.GetUpper()), meanD);
                        v0 = Fma.MultiplyAdd(d0, d0, v0);
                        v1 = Fma.MultiplyAdd(d1, d1, v1);
                    }
                    float invStd = 1f / MathF.Sqrt((float)(HorizontalSumDouble(v0 + v1) / Hidden) + LayerNormEps);
                    float meanF = (float)mean;
                    float* sc = mp + scaleOffset;
                    float* sh = mp + shiftOffset;
                    var meanV = Vector256.Create(meanF);
                    var invV = Vector256.Create(invStd);
                    var one = Vector256<float>.One;
                    for (int c = 0; c < Hidden; c += 8)
                    {
                        var n = (Avx.LoadVector256(inp + c) - meanV) * invV;
                        var y = Fma.MultiplyAdd(n, one + Avx.LoadVector256(sc + c), Avx.LoadVector256(sh + c));
                        Avx.Store(outp + c, y);
                    }
                }
            }
            else
            {
                double sum = 0;
                for (int c = 0; c < Hidden; c++) sum += input[row + c];
                double mean = sum / Hidden;
                double variance = 0;
                for (int c = 0; c < Hidden; c++)
                {
                    double d = input[row + c] - mean;
                    variance += d * d;
                }
                float invStd = 1f / MathF.Sqrt((float)(variance / Hidden) + LayerNormEps);
                float meanF = (float)mean;
                for (int c = 0; c < Hidden; c++)
                {
                    float n = (input[row + c] - meanF) * invStd;
                    output[row + c] = n * (1f + mod[scaleOffset + c]) + mod[shiftOffset + c];
                }
            }
        });
    }

    private static unsafe void AddBiasRows(float[] data, int rows, int cols, float[] bias, int threads)
    {
        bool avx = MathOps.HasAvx2Fma && cols >= 8;
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = threads }, r =>
        {
            int row = r * cols;
            if (avx)
            {
                fixed (float* dp = data)
                fixed (float* bp = bias)
                {
                    float* d = dp + row;
                    int c = 0;
                    for (; c + 8 <= cols; c += 8)
                        Avx.Store(d + c, Avx.Add(Avx.LoadVector256(d + c), Avx.LoadVector256(bp + c)));
                    for (; c < cols; c++) d[c] += bp[c];
                }
            }
            else
            {
                for (int c = 0; c < cols; c++) data[row + c] += bias[c];
            }
        });
    }

    private static unsafe void GeluTanhInPlace(float[] data, int threads)
    {
        if (MathOps.HasAvx2Fma && data.Length >= 64)
        {
            int len = data.Length;
            int chunks = (len + 63) / 64;
            Parallel.For(0, chunks, new ParallelOptions { MaxDegreeOfParallelism = threads }, ch =>
            {
                int start = ch * 64;
                int end = Math.Min(len, start + 64);
                fixed (float* dp = data)
                {
                    float* p = dp + start;
                    int n = end - start;
                    var cHalf = Vector256.Create(0.5f);
                    var cC = Vector256.Create(GeluC);
                    var cS = Vector256.Create(GeluSqrt2OverPi);
                    var one = Vector256<float>.One;
                    int i = 0;
                    for (; i + 8 <= n; i += 8)
                    {
                        var x = Avx.LoadVector256(p + i);
                        var x3 = x * x * x;
                        var arg = cS * (x + cC * x3);
                        var t = MathOps.Tanh256(arg);
                        var y = cHalf * x * (one + t);
                        Avx.Store(p + i, y);
                    }
                    for (; i < n; i++)
                    {
                        float x = p[i];
                        p[i] = 0.5f * x * (1f + MathF.Tanh(GeluSqrt2OverPi * (x + GeluC * x * x * x)));
                    }
                }
            });
            return;
        }
        Parallel.For(0, data.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            float x = data[i];
            data[i] = 0.5f * x * (1f + MathF.Tanh(GeluSqrt2OverPi * (x + GeluC * x * x * x)));
        });
    }
}

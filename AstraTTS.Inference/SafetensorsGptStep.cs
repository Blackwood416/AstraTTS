using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>Output of one autoregressive GPT step (gpt_step.onnx slot form).</summary>
public sealed class GptStepOutput
{
    public required float[] TopkValues { get; init; }   // [50]
    public required long[] TopkIndices { get; init; }   // [50]
    public required float[] KNew { get; init; }         // [24, 1, 512]
    public required float[] VNew { get; init; }         // [24, 1, 512]
    public required long WriteIdx { get; init; }        // cache row to write
    public float[]? Logits { get; init; }               // [1025] optional full raw logits
}

/// <summary>Single-step quantized GPT decoder with caller-owned KV cache.</summary>
public interface IGptStep
{
    string ComputeBackend { get; }

    /// <summary>
    /// Runs one decoding step.
    /// </summary>
    /// <param name="token">Input token id [0, 1025).</param>
    /// <param name="kCache">K cache [24, 1, CacheSeq, 512] (batch 1, max seq 1024, hidden 512).</param>
    /// <param name="vCache">V cache [24, 1, CacheSeq, 512].</param>
    /// <param name="xLen">Text length T.</param>
    /// <param name="yLen">Prompt token length P.</param>
    /// <param name="idx">Zero-based decoding step.</param>
    GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx);

    /// <summary>Number of CPU worker threads used by this gpt_step backend.</summary>
    int StepThreads => 8;

    /// <summary>Whether this gpt_step backend currently has active decode steps or worker sessions.</summary>
    bool IsActive => false;

    /// <summary>Number of worker threads in this gpt_step backend's worker pool.</summary>
    int WorkerThreads => StepThreads;

    /// <summary>Registers an active autoregressive decode loop for batch leader sizing.</summary>
    void BeginDecodeSession() { }

    /// <summary>Unregisters a completed autoregressive decode loop.</summary>
    void EndDecodeSession() { }

    /// <summary>
    /// Temporarily pauses an active autoregressive decode session (for example during a synchronous
    /// acoustic decode call) so peer requests do not wait in the batch leader loop.
    /// </summary>
    void PauseDecodeSession() => EndDecodeSession();

    /// <summary>Resumes a previously paused autoregressive decode session.</summary>
    void ResumeDecodeSession() => BeginDecodeSession();

    /// <summary>
    /// Runs one decoding step, optionally writing the per-layer new K/V rows into caller-owned
    /// buffers of length <c>24 * 512</c> each to avoid per-step heap allocations.
    /// </summary>
    GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        float[]? kNewDest, float[]? vNewDest)
        => Step(token, kCache, vCache, xLen, yLen, idx);

    /// <summary>
    /// Runs one decoding step with pre-run cancellation and scheduling priority.
    /// </summary>
    GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        CancellationToken cancellationToken, BatchPriority priority = BatchPriority.Normal)
        => Step(token, kCache, vCache, xLen, yLen, idx, null, null, cancellationToken, priority);

    /// <summary>
    /// Runs one decoding step with optional caller-owned K/V output buffers, pre-run cancellation,
    /// and scheduling priority.
    /// </summary>
    GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        float[]? kNewDest, float[]? vNewDest,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Step(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest);
    }

    /// <summary>
    /// Runs one decoding step with optional caller-owned K/V and full-logits output buffers
    /// (<c>1025</c> floats), pre-run cancellation, scheduling priority, and an optional flag
    /// to skip Top-50 extraction when the caller samples directly from full logits.
    /// </summary>
    GptStepOutput Step(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        float[]? kNewDest, float[]? vNewDest, float[]? logitsDest,
        CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal,
        bool computeTopK = true)
    {
        return Step(token, kCache, vCache, xLen, yLen, idx, kNewDest, vNewDest, cancellationToken, priority);
    }
}

/// <summary>
/// Native CPU implementation of the quantized gpt_step.onnx: per-tensor dynamic uint8
/// activation quantization + symmetric int8 weight MatMulInteger (replicating ONNX
/// DynamicQuantizeLinear/MatMulInteger), 24 GPT layers with 16x32 attention over the
/// caller-owned KV cache, and top-50 prediction.
/// </summary>
public sealed partial class SafetensorsGptStep : IGptStep, IDisposable
{
    private const int Hidden = 512;
    private const int Layers = 24;
    private const int Heads = 16;
    private const int HeadDim = 32;
    private const int Ffn = 2048;
    private const int AudioVocab = 1025;
    private const int PredictVocab = 1025;
    private const int MaxPositions = 4000;
    private const int CacheSeq = 1024;
    private const int TopK = 50;
    private const float LayerNormEps = 1e-5f;
    private const float QkScale = 0.176776695f; // 1 / sqrt(32)
    private const int DefaultStepThreads = 8;

    private sealed class QuantWeight
    {
        public sbyte[]? Weight;        // [outDim, inDim] int8 (kept only for non-AVX2 fallback)
        public sbyte[]? Packed4;       // [outDim/4][inDim/32][4][32] int8 for AVX2 vpmaddubsw+vpmaddwd
        public sbyte[]? TailWeight;    // [outDim % 4, inDim] int8 (e.g. predict row 1024)
        public required float[] Scale; // [outDim]
        public required int[] RowSum;  // [outDim] sum of int8 weights per output row
        public required int InDim;
        public required int OutDim;
    }

    private sealed class Layer
    {
        public required QuantWeight InProj;
        public required float[] InProjBias;
        public required QuantWeight OutProj;
        public required float[] OutProjBias;
        public required QuantWeight Linear1;
        public required float[] Linear1Bias;
        public required QuantWeight Linear2;
        public required float[] Linear2Bias;
        public required float[] Norm1Weight, Norm1Bias;
        public required float[] Norm2Weight, Norm2Bias;
    }

    /// <summary>
    /// Lightweight reusable spin-barrier worker pool scoped to a single <see cref="Step"/> call.
    /// Helpers park on <see cref="_wakeEvent"/> between steps (0% CPU, never steals acoustic threads)
    /// and use short spin-barriers inside a step (~150 ns/barrier instead of ~1 ms OS wake latency).
    /// </summary>
    private sealed class StepWorkerPool : IDisposable
    {
        private readonly int _threads;
        private readonly int _helpers;
        private readonly Thread[] _workers;
        private readonly ManualResetEventSlim[] _wakeEvents;
        private readonly int[] _workerSessions;
        private Action<int>? _job;
        private int _session;
        private int _gen;
        private int _done;
        private int _exited;
        private int _activeThreads = 1;
        private int _activeHelpers;
        private int _lastSessionThreads;
        private bool _active;
        private int _disposed;

        public int ThreadCount => _threads;
        public int ActiveThreadCount => Volatile.Read(ref _activeThreads);
        public int LastSessionThreads => Volatile.Read(ref _lastSessionThreads);
        public bool IsActive => Volatile.Read(ref _active);

        public StepWorkerPool(int threads)
        {
            _threads = Math.Max(1, threads);
            _helpers = _threads - 1;
            _workers = new Thread[_helpers];
            _wakeEvents = new ManualResetEventSlim[_helpers];
            _workerSessions = new int[_helpers];
            for (int i = 0; i < _helpers; i++)
            {
                var wakeEvent = new ManualResetEventSlim(false);
                _wakeEvents[i] = wakeEvent;
                int tid = i + 1;
                var t = new Thread(() => WorkerLoop(tid, wakeEvent))
                {
                    IsBackground = true,
                    Name = $"AstraTTS.GptStep.{tid}",
                };
                _workers[i] = t;
                t.Start();
            }
        }

        private void WorkerLoop(int tid, ManualResetEventSlim wakeEvent)
        {
            int workerIndex = tid - 1;
            int lastSession = 0;
            while (true)
            {
                wakeEvent.Wait();
                if (Volatile.Read(ref _disposed) != 0) return;
                int s = Volatile.Read(ref _workerSessions[workerIndex]);
                if (!Volatile.Read(ref _active) || s == lastSession)
                {
                    Thread.Yield();
                    continue;
                }
                lastSession = s;
                int myGen = 0;
                int spins = 0;
                while (Volatile.Read(ref _active))
                {
                    int g = Volatile.Read(ref _gen);
                    if (g != myGen)
                    {
                        myGen = g;
                        spins = 0;
                        _job!(tid);
                        Interlocked.Increment(ref _done);
                    }
                    else
                    {
                        if (spins < 16384)
                        {
                            Thread.SpinWait(8);
                            spins++;
                        }
                        else
                        {
                            Thread.Yield();
                        }
                    }
                }
                Interlocked.Increment(ref _exited);
            }
        }

        public int BeginSession(int maxThreads)
        {
            int activeThreads = Math.Clamp(maxThreads, 1, _threads);
            int activeHelpers = activeThreads - 1;
            Volatile.Write(ref _activeThreads, activeThreads);
            Volatile.Write(ref _activeHelpers, activeHelpers);
            Volatile.Write(ref _lastSessionThreads, activeThreads);
            if (activeHelpers == 0) return activeThreads;

            Volatile.Write(ref _gen, 0);
            Volatile.Write(ref _exited, 0);
            Volatile.Write(ref _done, 0);
            int newSession = _session + 1;
            for (int i = 0; i < activeHelpers; i++)
                Volatile.Write(ref _workerSessions[i], newSession);
            Volatile.Write(ref _active, true);
            Volatile.Write(ref _session, newSession);
            for (int i = 0; i < activeHelpers; i++)
                _wakeEvents[i].Set();
            return activeThreads;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Dispatch(Action<int> job)
        {
            int activeHelpers = _activeHelpers;
            if (activeHelpers == 0)
            {
                job(0);
                return;
            }
            _job = job;
            Volatile.Write(ref _done, 0);
            Interlocked.Increment(ref _gen);
            job(0);
            int spins = 0;
            while (Volatile.Read(ref _done) < activeHelpers)
            {
                if (spins < 16384)
                {
                    Thread.SpinWait(8);
                    spins++;
                }
                else
                {
                    Thread.Yield();
                }
            }
        }

        public void EndSession()
        {
            int activeHelpers = _activeHelpers;
            if (activeHelpers == 0) return;
            // Every Dispatch waited for all active helpers to finish, so they are inside
            // WorkerLoop's inner while(_active) loop; wait until all observe !_active before
            // resetting their wake events to avoid any lost-wakeup race.
            Volatile.Write(ref _active, false);
            int spins = 0;
            while (Volatile.Read(ref _exited) < activeHelpers)
            {
                if (spins < 16384)
                {
                    Thread.SpinWait(4);
                    spins++;
                }
                else
                {
                    Thread.Yield();
                }
            }
            for (int i = 0; i < activeHelpers; i++)
                _wakeEvents[i].Reset();
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            Volatile.Write(ref _active, false);
            foreach (var ev in _wakeEvents) ev.Set();
            foreach (var w in _workers) w.Join();
            foreach (var ev in _wakeEvents) ev.Dispose();
        }
    }

    private readonly float[] _positionTable;   // [4000, 512]
    private readonly float _audioAlpha;
    private readonly float[] _audioEmbedding;  // [1025, 512]
    private readonly QuantWeight _predict;
    private readonly Layer[] _layers;

    // Persistent per-instance workspace (guarded by _stepLock) to eliminate ~870 allocs/step.
    private readonly object _stepLock = new();
    private readonly StepWorkerPool _pool;
    private readonly float[] _hidden = new float[Hidden];
    private readonly float[] _qkv = new float[3 * Hidden];
    private readonly float[] _attnOut = new float[Hidden];
    private readonly float[] _proj = new float[Hidden];
    private readonly float[] _inter = new float[Ffn];
    private readonly float[] _ff = new float[Hidden];
    private readonly float[] _logits = new float[PredictVocab];
    private readonly bool[] _used = new bool[PredictVocab];
    private readonly byte[] _qbuf = new byte[Ffn];
    private readonly float[] _scores = new float[Heads * CacheSeq];
    private float _qScale;
    private int _qZp;

    public string ComputeBackend => NativeBlas.BackendName;
    public int StepThreads => _pool.ThreadCount;
    internal int LastStepThreads => _pool.LastSessionThreads;

    public static SafetensorsGptStep Load(string weightsPath) => Load(weightsPath, null);

    public static SafetensorsGptStep Load(string weightsPath, int? batchSize)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadGptStep(weightsPath);
        return new SafetensorsGptStep(tensors, batchSize);
    }

    public void Dispose()
    {
        DisposeBatch();
        // Wait for an in-flight StepBatchCore/StepSingleCore (both hold _stepLock) before
        // disposing the worker pool; otherwise workers may observe a disposed pool.
        lock (_stepLock)
        {
            _pool.Dispose();
        }
    }

    private static float[] GetF32(Dictionary<string, SafeTensor> tensors, string name, params int[] shape)
    {
        if (!tensors.TryGetValue(name, out var tensor))
            throw new InvalidDataException($"Missing gpt_step tensor: {name}");
        if (tensor.Int8 != null)
            throw new InvalidDataException($"{name}: expected F32, got I8");
        ValidateShape(name, tensor, shape);
        return tensor.Data;
    }

    private static QuantWeight GetQuant(Dictionary<string, SafeTensor> tensors, string prefix, int inDim, int outDim)
    {
        string weightName = prefix + ".weight";
        string scaleName = prefix + ".scale";
        if (!tensors.TryGetValue(weightName, out var weight) || weight.Int8 == null)
            throw new InvalidDataException($"Missing or non-I8 gpt_step tensor: {weightName}");
        ValidateShape(weightName, weight, new[] { outDim, inDim });
        if (!tensors.TryGetValue(scaleName, out var scale))
            throw new InvalidDataException($"Missing gpt_step tensor: {scaleName}");
        if (scale.Int8 != null) throw new InvalidDataException($"{scaleName}: expected F32");
        ValidateShape(scaleName, scale, new[] { outDim });
        var rowSum = new int[outDim];
        var weightBytes = weight.Int8;
        for (int o = 0; o < outDim; o++)
        {
            int sum = 0;
            int offset = o * inDim;
            for (int k = 0; k < inDim; k++) sum += weightBytes[offset + k];
            rowSum[o] = sum;
        }
        if (Avx2.IsSupported && inDim % 32 == 0)
        {
            int blocks = outDim / 4;
            int kb = inDim / 32;
            var packed = new sbyte[checked(blocks * inDim * 4)];
            for (int b = 0; b < blocks; b++)
            {
                for (int k = 0; k < kb; k++)
                {
                    int dstBase = (b * kb + k) * 128;
                    for (int r = 0; r < 4; r++)
                        Buffer.BlockCopy(weightBytes, (b * 4 + r) * inDim + k * 32, packed, dstBase + r * 32, 32);
                }
            }
            int tailRows = outDim - blocks * 4;
            sbyte[]? tail = null;
            if (tailRows > 0)
            {
                tail = new sbyte[checked(tailRows * inDim)];
                Buffer.BlockCopy(weightBytes, blocks * 4 * inDim, tail, 0, tail.Length);
            }
            return new QuantWeight
            {
                Packed4 = packed,
                TailWeight = tail,
                Scale = scale.Data,
                RowSum = rowSum,
                InDim = inDim,
                OutDim = outDim,
            };
        }
        return new QuantWeight { Weight = weightBytes, Scale = scale.Data, RowSum = rowSum, InDim = inDim, OutDim = outDim };
    }

    private static void ValidateShape(string name, SafeTensor tensor, int[] shape)
    {
        if (tensor.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: expected rank {shape.Length}, got {tensor.Shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (tensor.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: expected shape [{string.Join(",", shape)}], got [{string.Join(",", tensor.Shape)}]");
    }

    internal SafetensorsGptStep(Dictionary<string, SafeTensor> tensors, int? batchSize)
    {
        if (tensors.Count != 389)
            throw new InvalidDataException($"Expected 389 gpt_step tensors, found {tensors.Count}");

        _positionTable = GetF32(tensors, "position_table", MaxPositions, Hidden);
        _audioAlpha = GetF32(tensors, "audio_alpha", 1)[0];
        _audioEmbedding = GetF32(tensors, "audio_embedding", AudioVocab, Hidden);
        _predict = GetQuant(tensors, "predict", Hidden, PredictVocab);

        _layers = new Layer[Layers];
        for (int n = 0; n < Layers; n++)
        {
            string p = $"layers.{n}.";
            _layers[n] = new Layer
            {
                InProj = GetQuant(tensors, p + "in_proj", Hidden, 3 * Hidden),
                InProjBias = GetF32(tensors, p + "in_proj.bias", 3 * Hidden),
                OutProj = GetQuant(tensors, p + "out_proj", Hidden, Hidden),
                OutProjBias = GetF32(tensors, p + "out_proj.bias", Hidden),
                Linear1 = GetQuant(tensors, p + "linear1", Hidden, Ffn),
                Linear1Bias = GetF32(tensors, p + "linear1.bias", Ffn),
                Linear2 = GetQuant(tensors, p + "linear2", Ffn, Hidden),
                Linear2Bias = GetF32(tensors, p + "linear2.bias", Hidden),
                Norm1Weight = GetF32(tensors, p + "norm1.weight", Hidden),
                Norm1Bias = GetF32(tensors, p + "norm1.bias", Hidden),
                Norm2Weight = GetF32(tensors, p + "norm2.weight", Hidden),
                Norm2Bias = GetF32(tensors, p + "norm2.bias", Hidden),
            };
        }

        int envThreads = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_GPT_STEP_THREADS"), out int et) ? et : DefaultStepThreads;
        int threads = Math.Clamp(envThreads, 1, Math.Max(1, NativeBlas.ConfiguredThreads));
        _pool = new StepWorkerPool(threads);
        InitBatch(batchSize);
    }

    private GptStepOutput StepSingleCore(long token, float[] kCache, float[] vCache, long xLen, long yLen, int idx,
        float[]? kNewDest = null, float[]? vNewDest = null, float[]? logitsDest = null, bool computeTopK = true)
    {
        if (kCache == null) throw new ArgumentNullException(nameof(kCache));
        if (vCache == null) throw new ArgumentNullException(nameof(vCache));
        long expectedCache = (long)Layers * CacheSeq * Hidden;
        if (kCache.LongLength != expectedCache || vCache.LongLength != expectedCache)
            throw new ArgumentException($"kCache/vCache must contain {expectedCache} floats each");
        int expectedNew = Layers * Hidden;
        if (kNewDest != null && kNewDest.Length != expectedNew)
            throw new ArgumentException($"kNewDest must contain {expectedNew} floats, got {kNewDest.Length}", nameof(kNewDest));
        if (vNewDest != null && vNewDest.Length != expectedNew)
            throw new ArgumentException($"vNewDest must contain {expectedNew} floats, got {vNewDest.Length}", nameof(vNewDest));
        if (logitsDest != null && logitsDest.Length != PredictVocab)
            throw new ArgumentException($"logitsDest must contain {PredictVocab} floats, got {logitsDest.Length}", nameof(logitsDest));
        if (token < 0 || token >= AudioVocab)
            throw new ArgumentOutOfRangeException(nameof(token), $"token {token} out of range [0, {AudioVocab})");
        if (xLen < 0 || yLen < 0 || idx < 0)
            throw new ArgumentOutOfRangeException(nameof(idx), "xLen, yLen and idx must be non-negative");
        long writePosL = xLen + yLen + idx;
        if (writePosL < 0 || writePosL >= CacheSeq)
            throw new ArgumentOutOfRangeException(nameof(idx), $"cache write position {writePosL} out of range [0, {CacheSeq})");
        int writePos = (int)writePosL;
        int validLen = writePos + 1;
        long posL = yLen + idx;
        if (posL < 0 || posL >= MaxPositions)
            throw new ArgumentOutOfRangeException(nameof(idx), $"position {posL} out of range [0, {MaxPositions})");
        int pos = (int)posL;

        var kNew = kNewDest ?? new float[expectedNew];
        var vNew = vNewDest ?? new float[expectedNew];
        var logits = logitsDest ?? new float[PredictVocab];
        var topkValues = computeTopK ? new float[TopK] : Array.Empty<float>();
        var topkIndices = computeTopK ? new long[TopK] : Array.Empty<long>();

        lock (_stepLock)
        {
            // 1. Token embedding + audio position embedding (positions continue after the prompt).
            int tokenBase = (int)token * Hidden;
            int posBase = pos * Hidden;
            for (int c = 0; c < Hidden; c++)
                _hidden[c] = _audioEmbedding[tokenBase + c] + _audioAlpha * _positionTable[posBase + c];

            // 2. 24 layers + predict inside a single spin-barrier session (0% CPU between steps).
            _pool.BeginSession(NativeBlas.Threads);
            try
            {
                for (int n = 0; n < Layers; n++)
                    ForwardLayer(n, kCache, vCache, writePos, validLen, kNew, vNew);

                QuantizedMatMul(_hidden, Hidden, _predict, null, _logits);
            }
            finally
            {
                _pool.EndSession();
            }

            Array.Copy(_logits, 0, logits, 0, PredictVocab);

            if (computeTopK)
            {
                // 3. Top-50 selection (exact tie-breaking semantics).
                Array.Clear(_used, 0, PredictVocab);
                for (int k = 0; k < TopK; k++)
                {
                    float best = float.NegativeInfinity;
                    int bestIdx = 0;
                    for (int j = 0; j < PredictVocab; j++)
                    {
                        if (_used[j]) continue;
                        float v = _logits[j];
                        if (v > best)
                        {
                            best = v;
                            bestIdx = j;
                        }
                    }
                    _used[bestIdx] = true;
                    topkValues[k] = best;
                    topkIndices[k] = bestIdx;
                }
            }
        }

        return new GptStepOutput
        {
            TopkValues = topkValues,
            TopkIndices = topkIndices,
            KNew = kNew,
            VNew = vNew,
            WriteIdx = writePos,
            Logits = logits,
        };
    }

    private void ForwardLayer(int layerIndex, float[] kCache, float[] vCache,
        int writePos, int validLen, float[] kNew, float[] vNew)
    {
        var layer = _layers[layerIndex];
        QuantizedMatMul(_hidden, Hidden, layer.InProj, layer.InProjBias, _qkv);

        int newBase = layerIndex * Hidden;
        Array.Copy(_qkv, Hidden, kNew, newBase, Hidden);
        Array.Copy(_qkv, 2 * Hidden, vNew, newBase, Hidden);

        ForwardAttention(layerIndex, kCache, vCache, writePos, validLen, kNew, vNew, newBase);

        QuantizedMatMul(_attnOut, Hidden, layer.OutProj, layer.OutProjBias, _proj);
        AddInPlace(_hidden, _proj, Hidden);
        LayerNormInPlace(_hidden, Hidden, layer.Norm1Weight, layer.Norm1Bias);

        QuantizedMatMul(_hidden, Hidden, layer.Linear1, layer.Linear1Bias, _inter);
        ReluInPlace(_inter, Ffn);

        QuantizedMatMul(_inter, Ffn, layer.Linear2, layer.Linear2Bias, _ff);
        AddInPlace(_hidden, _ff, Hidden);
        LayerNormInPlace(_hidden, Hidden, layer.Norm2Weight, layer.Norm2Bias);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void SoftmaxInPlace(float* row, int validLen, float max)
    {
        double sum = 0.0;
        int j = 0;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var maxV = Vector256.Create(max);
            var sumV = Vector256<float>.Zero;
            for (; j + 8 <= validLen; j += 8)
            {
                var e = MathOps.Exp256Neg(Avx.Subtract(Avx.LoadVector256(row + j), maxV));
                Avx.Store(row + j, e);
                sumV = Avx.Add(sumV, e);
            }
            var lo = sumV.GetLower();
            var hi = Avx.ExtractVector128(sumV, 1);
            var s4 = Sse.Add(lo, hi);
            sum = (double)s4.GetElement(0) + s4.GetElement(1) + s4.GetElement(2) + s4.GetElement(3);
            for (; j < validLen; j++)
            {
                float e = MathF.Exp(row[j] - max);
                row[j] = e;
                sum += e;
            }
            float inv = sum > 0.0 ? (float)(1.0 / sum) : 0f;
            int jj = 0;
            var invV = Vector256.Create(inv);
            for (; jj + 8 <= validLen; jj += 8)
                Avx.Store(row + jj, Avx.Multiply(Avx.LoadVector256(row + jj), invV));
            for (; jj < validLen; jj++) row[jj] *= inv;
        }
        else
        {
            for (; j < validLen; j++)
            {
                float e = MathF.Exp(row[j] - max);
                row[j] = e;
                sum += e;
            }
            float inv = sum > 0.0 ? (float)(1.0 / sum) : 0f;
            int jj = 0;
            if (Avx.IsSupported)
            {
                var invV = Vector256.Create(inv);
                for (; jj + 8 <= validLen; jj += 8)
                    Avx.Store(row + jj, Avx.Multiply(Avx.LoadVector256(row + jj), invV));
            }
            for (; jj < validLen; jj++) row[jj] *= inv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void AccumulatePvHead(float* row, float* vLayer, float* vNewHead, int writePos, float* dst)
    {
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var c0 = Vector256<float>.Zero;
            var c1 = Vector256<float>.Zero;
            var c2 = Vector256<float>.Zero;
            var c3 = Vector256<float>.Zero;
            for (int j = 0; j < writePos; j++)
            {
                var pv = Avx.BroadcastScalarToVector256(row + j);
                float* vr = vLayer + (long)j * Hidden;
                c0 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), c0);
                c1 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), c1);
                c2 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), c2);
                c3 = Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), c3);
            }
            var pvn = Avx.BroadcastScalarToVector256(row + writePos);
            c0 = Fma.MultiplyAdd(pvn, Avx.LoadVector256(vNewHead + 0), c0);
            c1 = Fma.MultiplyAdd(pvn, Avx.LoadVector256(vNewHead + 8), c1);
            c2 = Fma.MultiplyAdd(pvn, Avx.LoadVector256(vNewHead + 16), c2);
            c3 = Fma.MultiplyAdd(pvn, Avx.LoadVector256(vNewHead + 24), c3);
            Avx.Store(dst + 0, c0);
            Avx.Store(dst + 8, c1);
            Avx.Store(dst + 16, c2);
            Avx.Store(dst + 24, c3);
        }
        else
        {
            for (int d = 0; d < HeadDim; d++) dst[d] = 0f;
            for (int j = 0; j < writePos; j++)
            {
                float p = row[j];
                float* vr = vLayer + (long)j * Hidden;
                for (int d = 0; d < HeadDim; d++) dst[d] += p * vr[d];
            }
            float pn = row[writePos];
            for (int d = 0; d < HeadDim; d++) dst[d] += pn * vNewHead[d];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void ForwardAttention(int layerIndex, float[] kCache, float[] vCache,
        int writePos, int validLen, float[] kNew, float[] vNew, int newBase)
    {
        long layerCacheBase = (long)layerIndex * CacheSeq * Hidden;
        int threads = _pool.ActiveThreadCount;

        void HeadChunk(int tid)
        {
            if (tid >= Heads) return;
            fixed (float* qp = _qkv, kp = kCache, vp = vCache, knp = kNew, vnp = vNew, sp = _scores, attn = _attnOut)
            {
                float* row = sp + tid * CacheSeq;
                for (int h = tid; h < Heads; h += threads)
                {
                    int col = h * HeadDim;
                    float* qHead = qp + col;
                    float* kLayer = kp + layerCacheBase + col;
                    float* vLayer = vp + layerCacheBase + col;
                    float* kNewHead = knp + newBase + col;
                    float* vNewHead = vnp + newBase + col;
                    float* dst = attn + col;

                    // 1. QK dot products + max
                    float max = float.NegativeInfinity;
                    for (int j = 0; j < writePos; j++)
                    {
                        float s = Dot32Ptr(qHead, kLayer + (long)j * Hidden) * QkScale;
                        row[j] = s;
                        if (s > max) max = s;
                    }
                    {
                        float s = Dot32Ptr(qHead, kNewHead) * QkScale;
                        row[writePos] = s;
                        if (s > max) max = s;
                    }

                    // 2. Vectorized softmax (AVX2+FMA Exp256Neg, scalar MathF.Exp fallback)
                    SoftmaxInPlace(row, validLen, max);

                    // 3. PV accumulation in registers
                    AccumulatePvHead(row, vLayer, vNewHead, writePos, dst);
                }
            }
        }

        _pool.Dispatch(HeadChunk);
    }

    private void QuantizedMatMul(float[] input, int inDim, QuantWeight w, float[]? bias, float[] output)
    {
        float min = 0f, max = 0f;
        int k = 0;
        if (Avx.IsSupported && inDim >= 8)
        {
            var vmin = Vector256<float>.Zero;
            var vmax = Vector256<float>.Zero;
            unsafe
            {
                fixed (float* ip = input)
                {
                    for (; k + 8 <= inDim; k += 8)
                    {
                        var v = Avx.LoadVector256(ip + k);
                        vmin = Avx.Min(vmin, v);
                        vmax = Avx.Max(vmax, v);
                    }
                }
            }
            for (int i = 0; i < 8; i++)
            {
                if (vmin.GetElement(i) < min) min = vmin.GetElement(i);
                if (vmax.GetElement(i) > max) max = vmax.GetElement(i);
            }
        }
        for (; k < inDim; k++)
        {
            float v = input[k];
            if (v < min) min = v;
            if (v > max) max = v;
        }
        float range = max - min;
        float scale;
        int zp = 0;
        if (range <= 0f)
        {
            scale = 0f;
            Array.Clear(_qbuf, 0, inDim);
        }
        else
        {
            scale = range / 255f;
            zp = (int)MathF.Round(-min / scale);
            if (zp < 0) zp = 0; else if (zp > 255) zp = 255;
            float invScale = 1f / scale;
            int idx = 0;
            if (Avx2.IsSupported && Sse41.IsSupported && inDim >= 8)
            {
                unsafe
                {
                    var invV = Vector256.Create(invScale);
                    var zpV = Vector256.Create(zp);
                    fixed (float* ip = input)
                    fixed (byte* qp = _qbuf)
                    {
                        for (; idx + 8 <= inDim; idx += 8)
                        {
                            var qf = Avx.RoundToNearestInteger(Avx.Multiply(Avx.LoadVector256(ip + idx), invV));
                            var qi = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(qf), zpV);
                            var p16 = Sse2.PackSignedSaturate(qi.GetLower(), qi.GetUpper());
                            var p8 = Sse2.PackUnsignedSaturate(p16, p16);
                            *(ulong*)(qp + idx) = p8.AsUInt64().ToScalar();
                        }
                    }
                }
            }
            for (; idx < inDim; idx++)
            {
                int q = (int)MathF.Round(input[idx] * invScale) + zp;
                if (q < 0) q = 0; else if (q > 255) q = 255;
                _qbuf[idx] = (byte)q;
            }
        }
        _qScale = scale;
        _qZp = zp;

        int outDim = w.OutDim;
        if (w.Packed4 != null)
        {
            int blocks = outDim / 4;
            int threads = _pool.ActiveThreadCount;
            _pool.Dispatch(tid =>
            {
                int b0 = tid * blocks / threads;
                int b1 = (tid + 1) * blocks / threads;
                GemvPacked4(_qbuf, w.Packed4, b0, b1, inDim, w.RowSum, w.Scale, bias, _qZp, _qScale, output);
                if (tid == 0 && w.TailWeight != null)
                {
                    int tailStart = blocks * 4;
                    int tailCount = outDim - tailStart;
                    for (int t = 0; t < tailCount; t++)
                    {
                        int o = tailStart + t;
                        int sum = DotU8S8Sat(_qbuf, w.TailWeight, t * inDim, inDim) - _qZp * w.RowSum[o];
                        float v = (float)sum * (_qScale * w.Scale[o]);
                        if (bias != null) v += bias[o];
                        output[o] = v;
                    }
                }
            });
            return;
        }

        // Non-AVX2 fallback path.
        var raw = w.Weight!;
        for (int o = 0; o < outDim; o++)
        {
            int sum = DotU8S8Sat(_qbuf, raw, o * inDim, inDim) - zp * w.RowSum[o];
            float v = (float)sum * (scale * w.Scale[o]);
            if (bias != null) v += bias[o];
            output[o] = v;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void GemvPacked4(byte[] a, sbyte[] packed, int bStart, int bEnd, int inDim,
        int[] rowSum, float[] wScale, float[]? bias, int zp, float aScale, float[] output)
    {
        if (bStart >= bEnd) return;
        var ones = Vector256.Create((short)1);
        int kb = inDim >> 5;
        fixed (byte* ap = a)
        fixed (sbyte* wp = packed)
        fixed (int* rsp = rowSum)
        fixed (float* wsp = wScale, op = output)
        {
            for (int b = bStart; b < bEnd; b++)
            {
                // ORT's AVX2 MatMulInteger kernel uses vpmaddubsw (saturating uint8*int8 -> int16).
                // vpmaddwd with short(1) widens+sums adjacent int16 pairs into int32 in 1 instruction
                // with zero overflow risk (max |sum| for inDim=2048 is ~4.2e6 << 2^31) and is bit-exact.
                var acc0 = Vector256<int>.Zero;
                var acc1 = Vector256<int>.Zero;
                var acc2 = Vector256<int>.Zero;
                var acc3 = Vector256<int>.Zero;
                sbyte* w = wp + (long)b * inDim * 4;
                for (int k = 0; k < kb; k++)
                {
                    var av = Avx.LoadVector256(ap + (k << 5));
                    acc0 = Avx2.Add(acc0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, Avx.LoadVector256(w)), ones));
                    acc1 = Avx2.Add(acc1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, Avx.LoadVector256(w + 32)), ones));
                    acc2 = Avx2.Add(acc2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, Avx.LoadVector256(w + 64)), ones));
                    acc3 = Avx2.Add(acc3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, Avx.LoadVector256(w + 96)), ones));
                    w += 128;
                }
                int r = b * 4;
                float v0 = (float)(Vector256.Sum(acc0) - zp * rsp[r + 0]) * (aScale * wsp[r + 0]);
                float v1 = (float)(Vector256.Sum(acc1) - zp * rsp[r + 1]) * (aScale * wsp[r + 1]);
                float v2 = (float)(Vector256.Sum(acc2) - zp * rsp[r + 2]) * (aScale * wsp[r + 2]);
                float v3 = (float)(Vector256.Sum(acc3) - zp * rsp[r + 3]) * (aScale * wsp[r + 3]);
                if (bias != null)
                {
                    v0 += bias[r + 0];
                    v1 += bias[r + 1];
                    v2 += bias[r + 2];
                    v3 += bias[r + 3];
                }
                op[r + 0] = v0;
                op[r + 1] = v1;
                op[r + 2] = v2;
                op[r + 3] = v3;
            }
        }
    }

    private static unsafe int DotU8S8Sat(byte[] a, sbyte[] w, int wOffset, int len)
    {
        int sum = 0;
        int k = 0;
        fixed (byte* ap = a)
        fixed (sbyte* wp = w)
        {
            if (Avx2.IsSupported)
            {
                var ones = Vector256.Create((short)1);
                var acc = Vector256<int>.Zero;
                for (; k + 32 <= len; k += 32)
                {
                    var pairs = Avx2.MultiplyAddAdjacent(Avx.LoadVector256(ap + k), Avx.LoadVector256(wp + wOffset + k));
                    acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(pairs, ones));
                }
                sum = Vector256.Sum(acc);
            }
            for (; k + 1 < len; k += 2)
            {
                int pair = ap[k] * wp[wOffset + k] + ap[k + 1] * wp[wOffset + k + 1];
                if (pair > short.MaxValue) pair = short.MaxValue;
                else if (pair < short.MinValue) pair = short.MinValue;
                sum += pair;
            }
            if (k < len) sum += ap[k] * wp[wOffset + k];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float Dot32Ptr(float* pa, float* pb)
    {
        if (Avx.IsSupported)
        {
            var acc = Avx.Multiply(Avx.LoadVector256(pa), Avx.LoadVector256(pb));
            if (Fma.IsSupported)
            {
                acc = Fma.MultiplyAdd(Avx.LoadVector256(pa + 8), Avx.LoadVector256(pb + 8), acc);
                acc = Fma.MultiplyAdd(Avx.LoadVector256(pa + 16), Avx.LoadVector256(pb + 16), acc);
                acc = Fma.MultiplyAdd(Avx.LoadVector256(pa + 24), Avx.LoadVector256(pb + 24), acc);
            }
            else
            {
                acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(pa + 8), Avx.LoadVector256(pb + 8)));
                acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(pa + 16), Avx.LoadVector256(pb + 16)));
                acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(pa + 24), Avx.LoadVector256(pb + 24)));
            }
            return Vector256.Sum(acc);
        }
        float sum = 0f;
        for (int i = 0; i < 32; i++) sum += pa[i] * pb[i];
        return sum;
    }

    private static unsafe void AddInPlace(float[] dst, float[] src, int len)
    {
        fixed (float* dp = dst, sp = src)
        {
            int i = 0;
            if (Avx.IsSupported)
            {
                for (; i + 8 <= len; i += 8)
                    Avx.Store(dp + i, Avx.Add(Avx.LoadVector256(dp + i), Avx.LoadVector256(sp + i)));
            }
            for (; i < len; i++) dp[i] += sp[i];
        }
    }

    private static unsafe void ReluInPlace(float[] data, int len)
    {
        fixed (float* dp = data)
        {
            int i = 0;
            if (Avx.IsSupported)
            {
                var zero = Vector256<float>.Zero;
                for (; i + 8 <= len; i += 8)
                    Avx.Store(dp + i, Avx.Max(Avx.LoadVector256(dp + i), zero));
            }
            for (; i < len; i++) if (dp[i] < 0f) dp[i] = 0f;
        }
    }

    private static unsafe void LayerNormInPlace(float[] data, int len, float[] weight, float[] bias)
    {
        if (Avx.IsSupported && len >= 8)
        {
            fixed (float* dp = data, wp = weight, bp = bias)
            {
                var sum0 = Vector256<double>.Zero;
                var sum1 = Vector256<double>.Zero;
                int i = 0;
                for (; i + 8 <= len; i += 8)
                {
                    var v = Avx.LoadVector256(dp + i);
                    sum0 = Avx.Add(sum0, Avx.ConvertToVector256Double(v.GetLower()));
                    sum1 = Avx.Add(sum1, Avx.ConvertToVector256Double(v.GetUpper()));
                }
                double sum = Vector256.Sum(sum0 + sum1);
                for (; i < len; i++) sum += dp[i];
                double mean = sum / len;
                var meanV = Vector256.Create(mean);
                var var0 = Vector256<double>.Zero;
                var var1 = Vector256<double>.Zero;
                i = 0;
                for (; i + 8 <= len; i += 8)
                {
                    var v = Avx.LoadVector256(dp + i);
                    var d0 = Avx.Subtract(Avx.ConvertToVector256Double(v.GetLower()), meanV);
                    var d1 = Avx.Subtract(Avx.ConvertToVector256Double(v.GetUpper()), meanV);
                    var0 = Avx.Add(var0, Avx.Multiply(d0, d0));
                    var1 = Avx.Add(var1, Avx.Multiply(d1, d1));
                }
                double variance = Vector256.Sum(var0 + var1);
                for (; i < len; i++) { double d = dp[i] - mean; variance += d * d; }
                float invStd = 1f / MathF.Sqrt((float)(variance / len) + LayerNormEps);
                float meanF = (float)mean;
                var mfV = Vector256.Create(meanF);
                var invV = Vector256.Create(invStd);
                i = 0;
                for (; i + 8 <= len; i += 8)
                {
                    var n = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(dp + i), mfV), invV);
                    Avx.Store(dp + i, Avx.Add(Avx.Multiply(n, Avx.LoadVector256(wp + i)), Avx.LoadVector256(bp + i)));
                }
                for (; i < len; i++) dp[i] = (dp[i] - meanF) * invStd * wp[i] + bp[i];
            }
            return;
        }
        double s = 0;
        for (int i = 0; i < len; i++) s += data[i];
        double m = s / len;
        double vr = 0;
        for (int i = 0; i < len; i++) { double d = data[i] - m; vr += d * d; }
        float istd = 1f / MathF.Sqrt((float)(vr / len) + LayerNormEps);
        float mf = (float)m;
        for (int i = 0; i < len; i++)
            data[i] = (data[i] - mf) * istd * weight[i] + bias[i];
    }
}

using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>
/// Native F32 implementation of the v2ProPlus gpt_step.onnx (24-layer GPT decoder,
/// 16 heads x 32, FFN 2048, vocab 1025).  Unlike the V5 quantized step, the v2ProPlus
/// export stores dense F32 MatMul weights, so each layer is a small set of memory-bound
/// F32 GEMVs (307 MB/step) executed by a reusable spin-barrier worker pool.
/// </summary>
public sealed partial class SafetensorsGptStepF32 : IGptStep, IDisposable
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

    private sealed class F32Weight
    {
        public required float[] Weight; // [outDim, inDim] row-major
        public required int InDim;
        public required int OutDim;
    }

    private sealed class Layer
    {
        public required F32Weight InProj;
        public required float[] InProjBias;
        public required F32Weight OutProj;
        public required float[] OutProjBias;
        public required F32Weight Linear1;
        public required float[] Linear1Bias;
        public required F32Weight Linear2;
        public required float[] Linear2Bias;
        public required float[] Norm1Weight, Norm1Bias;
        public required float[] Norm2Weight, Norm2Bias;
    }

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
                    Name = $"AstraTTS.GptStepF32.{tid}",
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
                        if (spins < 16384) { Thread.SpinWait(8); spins++; }
                        else Thread.Yield();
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
            if (activeHelpers == 0) { job(0); return; }
            _job = job;
            Volatile.Write(ref _done, 0);
            Interlocked.Increment(ref _gen);
            job(0);
            int spins = 0;
            while (Volatile.Read(ref _done) < activeHelpers)
            {
                if (spins < 16384) { Thread.SpinWait(8); spins++; }
                else Thread.Yield();
            }
        }

        public void EndSession()
        {
            int activeHelpers = _activeHelpers;
            if (activeHelpers == 0) return;
            Volatile.Write(ref _active, false);
            int spins = 0;
            while (Volatile.Read(ref _exited) < activeHelpers)
            {
                if (spins < 16384) { Thread.SpinWait(4); spins++; }
                else Thread.Yield();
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

    private readonly float[] _positionTable;
    private readonly float _audioAlpha;
    private readonly float[] _audioEmbedding;
    private readonly F32Weight _predict;
    private readonly Layer[] _layers;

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
    private readonly float[] _scores = new float[Heads * CacheSeq];
    private readonly float[] _partialCtx;
    private readonly float[] _partialMax;

    public string ComputeBackend => NativeBlas.BackendName;
    public int StepThreads => _pool.ThreadCount;
    internal int LastStepThreads => _pool.LastSessionThreads;

    public static SafetensorsGptStepF32 Load(string weightsPath, int? gptStepBatchSize = null)
    {
        NativeBlas.Initialize();
        var tensors = SafeTensorFile.LoadGptStepF32(weightsPath);
        return new SafetensorsGptStepF32(tensors, gptStepBatchSize);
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

    private static F32Weight GetWeight(Dictionary<string, SafeTensor> tensors, string prefix, int inDim, int outDim)
    {
        string name = prefix + ".weight";
        var data = GetF32(tensors, name, outDim, inDim);
        return new F32Weight { Weight = data, InDim = inDim, OutDim = outDim };
    }

    private static void ValidateShape(string name, SafeTensor tensor, int[] shape)
    {
        if (tensor.Shape.Length != shape.Length)
            throw new InvalidDataException($"{name}: expected rank {shape.Length}, got {tensor.Shape.Length}");
        for (int i = 0; i < shape.Length; i++)
            if (tensor.Shape[i] != shape[i])
                throw new InvalidDataException($"{name}: expected shape [{string.Join(",", shape)}], got [{string.Join(",", tensor.Shape)}]");
    }

    internal SafetensorsGptStepF32(Dictionary<string, SafeTensor> tensors, int? gptStepBatchSize = null)
    {
        if (tensors.Count != 292)
            throw new InvalidDataException($"Expected 292 gpt_step F32 tensors, found {tensors.Count}");

        _positionTable = GetF32(tensors, "position_table", MaxPositions, Hidden);
        _audioAlpha = GetF32(tensors, "audio_alpha", 1)[0];
        _audioEmbedding = GetF32(tensors, "audio_embedding", AudioVocab, Hidden);
        _predict = GetWeight(tensors, "predict", Hidden, PredictVocab);

        _layers = new Layer[Layers];
        for (int n = 0; n < Layers; n++)
        {
            string p = $"layers.{n}.";
            _layers[n] = new Layer
            {
                InProj = GetWeight(tensors, p + "in_proj", Hidden, 3 * Hidden),
                InProjBias = GetF32(tensors, p + "in_proj.bias", 3 * Hidden),
                OutProj = GetWeight(tensors, p + "out_proj", Hidden, Hidden),
                OutProjBias = GetF32(tensors, p + "out_proj.bias", Hidden),
                Linear1 = GetWeight(tensors, p + "linear1", Hidden, Ffn),
                Linear1Bias = GetF32(tensors, p + "linear1.bias", Ffn),
                Linear2 = GetWeight(tensors, p + "linear2", Ffn, Hidden),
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
        _partialCtx = new float[threads * Hidden];
        _partialMax = new float[threads * Heads];
        InitBatch(gptStepBatchSize);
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
            int tokenBase = (int)token * Hidden;
            int posBase = pos * Hidden;
            for (int c = 0; c < Hidden; c++)
                _hidden[c] = _audioEmbedding[tokenBase + c] + _audioAlpha * _positionTable[posBase + c];

            _pool.BeginSession(NativeBlas.Threads);
            try
            {
                for (int n = 0; n < Layers; n++)
                    ForwardLayer(n, kCache, vCache, writePos, validLen, kNew, vNew);

                F32MatMul(_hidden, Hidden, _predict, null, _logits);
            }
            finally
            {
                _pool.EndSession();
            }

            Array.Copy(_logits, 0, logits, 0, PredictVocab);

            if (computeTopK)
            {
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
        F32MatMul(_hidden, Hidden, layer.InProj, layer.InProjBias, _qkv);

        int newBase = layerIndex * Hidden;
        Array.Copy(_qkv, Hidden, kNew, newBase, Hidden);
        Array.Copy(_qkv, 2 * Hidden, vNew, newBase, Hidden);

        ForwardAttention(layerIndex, kCache, vCache, writePos, validLen, kNew, vNew, newBase);

        F32MatMul(_attnOut, Hidden, layer.OutProj, layer.OutProjBias, _proj);
        AddInPlace(_hidden, _proj, Hidden);
        LayerNormInPlace(_hidden, Hidden, layer.Norm1Weight, layer.Norm1Bias);

        F32MatMul(_hidden, Hidden, layer.Linear1, layer.Linear1Bias, _inter);
        ReluInPlace(_inter, Ffn);

        F32MatMul(_inter, Ffn, layer.Linear2, layer.Linear2Bias, _ff);
        AddInPlace(_hidden, _ff, Hidden);
        LayerNormInPlace(_hidden, Hidden, layer.Norm2Weight, layer.Norm2Bias);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void ForwardAttention(int layerIndex, float[] kCache, float[] vCache,
        int writePos, int validLen, float[] kNew, float[] vNew, int newBase)
    {
        long layerCacheBase = (long)layerIndex * CacheSeq * Hidden;
        int threads = _pool.ActiveThreadCount;
        int qkThreads = writePos >= 64 ? threads : 1;

        void QkChunk(int tid, int activeThreads)
        {
            int j0 = tid * writePos / activeThreads;
            int j1 = (tid + 1) * writePos / activeThreads;
            int mBase = tid * Heads;
            for (int h = 0; h < Heads; h++) _partialMax[mBase + h] = float.NegativeInfinity;

            fixed (float* qp = _qkv, kp = kCache, knp = kNew, sp = _scores, mp = _partialMax)
            {
                for (int j = j0; j < j1; j++)
                {
                    float* kRow = kp + layerCacheBase + (long)j * Hidden;
                    for (int h = 0; h < Heads; h++)
                    {
                        int col = h * HeadDim;
                        float s = Dot32Ptr(qp + col, kRow + col) * QkScale;
                        sp[h * validLen + j] = s;
                        if (s > mp[mBase + h]) mp[mBase + h] = s;
                    }
                }
                if (tid == 0)
                {
                    float* kNewRow = knp + newBase;
                    for (int h = 0; h < Heads; h++)
                    {
                        int col = h * HeadDim;
                        float s = Dot32Ptr(qp + col, kNewRow + col) * QkScale;
                        sp[h * validLen + writePos] = s;
                        if (s > mp[h]) mp[h] = s;
                    }
                }
            }
        }

        if (qkThreads > 1) _pool.Dispatch(tid => QkChunk(tid, threads));
        else QkChunk(0, 1);

        fixed (float* sp = _scores, mp = _partialMax)
        {
            for (int h = 0; h < Heads; h++)
            {
                float max = mp[h];
                for (int t = 1; t < qkThreads; t++)
                {
                    float m = mp[t * Heads + h];
                    if (m > max) max = m;
                }
                float* row = sp + h * validLen;
                double sum = 0;
                for (int j = 0; j < validLen; j++)
                {
                    float e = MathF.Exp(row[j] - max);
                    row[j] = e;
                    sum += e;
                }
                float inv = sum > 0 ? (float)(1.0 / sum) : 0f;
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

        int pvThreads = writePos >= 64 ? threads : 1;
        void PvChunk(int tid, int activeThreads)
        {
            int j0 = tid * writePos / activeThreads;
            int j1 = (tid + 1) * writePos / activeThreads;
            int cBase = tid * Hidden;
            Array.Clear(_partialCtx, cBase, Hidden);

            fixed (float* vp = vCache, vnp = vNew, sp = _scores, cp = _partialCtx)
            {
                float* ctx = cp + cBase;
                if (Avx2.IsSupported && Fma.IsSupported)
                {
                    for (int j = j0; j < j1; j++)
                    {
                        float* vRow = vp + layerCacheBase + (long)j * Hidden;
                        for (int h = 0; h < Heads; h++)
                        {
                            int col = h * HeadDim;
                            var pv = Avx.BroadcastScalarToVector256(sp + h * validLen + j);
                            float* vr = vRow + col;
                            float* cr = ctx + col;
                            Avx.Store(cr + 0, Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), Avx.LoadVector256(cr + 0)));
                            Avx.Store(cr + 8, Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), Avx.LoadVector256(cr + 8)));
                            Avx.Store(cr + 16, Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), Avx.LoadVector256(cr + 16)));
                            Avx.Store(cr + 24, Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), Avx.LoadVector256(cr + 24)));
                        }
                    }
                    if (tid == 0)
                    {
                        float* vNewRow = vnp + newBase;
                        for (int h = 0; h < Heads; h++)
                        {
                            int col = h * HeadDim;
                            var pv = Avx.BroadcastScalarToVector256(sp + h * validLen + writePos);
                            float* vr = vNewRow + col;
                            float* cr = ctx + col;
                            Avx.Store(cr + 0, Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 0), Avx.LoadVector256(cr + 0)));
                            Avx.Store(cr + 8, Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 8), Avx.LoadVector256(cr + 8)));
                            Avx.Store(cr + 16, Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 16), Avx.LoadVector256(cr + 16)));
                            Avx.Store(cr + 24, Fma.MultiplyAdd(pv, Avx.LoadVector256(vr + 24), Avx.LoadVector256(cr + 24)));
                        }
                    }
                }
                else
                {
                    for (int j = j0; j < j1; j++)
                    {
                        float* vRow = vp + layerCacheBase + (long)j * Hidden;
                        for (int h = 0; h < Heads; h++)
                        {
                            int col = h * HeadDim;
                            float p = sp[h * validLen + j];
                            for (int d = 0; d < HeadDim; d++) ctx[col + d] += p * vRow[col + d];
                        }
                    }
                    if (tid == 0)
                    {
                        float* vNewRow = vnp + newBase;
                        for (int h = 0; h < Heads; h++)
                        {
                            int col = h * HeadDim;
                            float p = sp[h * validLen + writePos];
                            for (int d = 0; d < HeadDim; d++) ctx[col + d] += p * vNewRow[col + d];
                        }
                    }
                }
            }
        }

        if (pvThreads > 1)
        {
            _pool.Dispatch(tid => PvChunk(tid, threads));
            fixed (float* dst = _attnOut, pc = _partialCtx)
            {
                if (Avx.IsSupported)
                {
                    for (int c = 0; c < Hidden; c += 8)
                    {
                        var acc = Avx.LoadVector256(pc + c);
                        for (int t = 1; t < threads; t++)
                            acc = Avx.Add(acc, Avx.LoadVector256(pc + t * Hidden + c));
                        Avx.Store(dst + c, acc);
                    }
                }
                else
                {
                    for (int c = 0; c < Hidden; c++)
                    {
                        float acc = pc[c];
                        for (int t = 1; t < threads; t++) acc += pc[t * Hidden + c];
                        dst[c] = acc;
                    }
                }
            }
        }
        else
        {
            PvChunk(0, 1);
            Array.Copy(_partialCtx, 0, _attnOut, 0, Hidden);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void F32MatMul(float[] input, int inDim, F32Weight w, float[]? bias, float[] output)
    {
        int outDim = w.OutDim;
        int threads = _pool.ActiveThreadCount;
        _pool.Dispatch(tid =>
        {
            int o0 = tid * outDim / threads;
            int o1 = (tid + 1) * outDim / threads;
            if (o0 >= o1) return;
            float[] weights = w.Weight;
            unsafe
            {
                fixed (float* wp = weights, ip = input, op = output, bp = bias)
                {
                    if (Avx2.IsSupported && Fma.IsSupported && inDim >= 32)
                    {
                        int kFull = inDim & ~31;
                        for (int o = o0; o < o1; o++)
                        {
                            float* row = wp + (long)o * inDim;
                            var a0 = Vector256<float>.Zero;
                            var a1 = Vector256<float>.Zero;
                            var a2 = Vector256<float>.Zero;
                            var a3 = Vector256<float>.Zero;
                            int k = 0;
                            for (; k < kFull; k += 32)
                            {
                                var x0 = Avx.LoadVector256(ip + k);
                                var x1 = Avx.LoadVector256(ip + k + 8);
                                var x2 = Avx.LoadVector256(ip + k + 16);
                                var x3 = Avx.LoadVector256(ip + k + 24);
                                a0 = Fma.MultiplyAdd(x0, Avx.LoadVector256(row + k), a0);
                                a1 = Fma.MultiplyAdd(x1, Avx.LoadVector256(row + k + 8), a1);
                                a2 = Fma.MultiplyAdd(x2, Avx.LoadVector256(row + k + 16), a2);
                                a3 = Fma.MultiplyAdd(x3, Avx.LoadVector256(row + k + 24), a3);
                            }
                            var sum = Vector256.Sum((a0 + a1) + (a2 + a3));
                            for (; k < inDim; k++) sum += ip[k] * row[k];
                            op[o] = bias != null ? sum + bp[o] : sum;
                        }
                    }
                    else
                    {
                        for (int o = o0; o < o1; o++)
                        {
                            float* row = wp + (long)o * inDim;
                            float sum = 0;
                            for (int k = 0; k < inDim; k++) sum += ip[k] * row[k];
                            op[o] = bias != null ? sum + bp[o] : sum;
                        }
                    }
                }
            }
        });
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
        => LayerNormInPlace(data, 0, len, weight, bias);

    private static unsafe void LayerNormInPlace(float[] data, int offset, int len, float[] weight, float[] bias)
    {
        if (Avx.IsSupported && len >= 8)
        {
            fixed (float* dp0 = data, wp = weight, bp = bias)
            {
                float* dp = dp0 + offset;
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
        for (int i = 0; i < len; i++) s += data[offset + i];
        double m = s / len;
        double vr = 0;
        for (int i = 0; i < len; i++) { double d = data[offset + i] - m; vr += d * d; }
        float istd = 1f / MathF.Sqrt((float)(vr / len) + LayerNormEps);
        float mf = (float)m;
        for (int i = 0; i < len; i++)
            data[offset + i] = (data[offset + i] - mf) * istd * weight[i] + bias[i];
    }
}

public static class SafetensorsGptStepLoader
{
    public static IGptStep LoadAny(string weightsPath, int? gptStepBatchSize = null)
    {
        string schema = SafeTensorFile.ReadSchema(weightsPath);
        if (schema == "astratts-gpt-step-inference-v1")
            return SafetensorsGptStep.Load(weightsPath, gptStepBatchSize);
        if (schema == "astratts-gpt-step-f32-inference-v1")
            return SafetensorsGptStepF32.Load(weightsPath, gptStepBatchSize);
        throw new InvalidDataException($"Unsupported gpt_step safetensors schema '{schema}'");
    }
}

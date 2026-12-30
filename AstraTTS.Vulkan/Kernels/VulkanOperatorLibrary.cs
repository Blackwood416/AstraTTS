using AstraTTS.Inference;

namespace AstraTTS.Vulkan;

public enum VulkanActivation : uint
{
    None = 0,
    GeluTanh = 1,
    GeluErf = 2,
    Silu = 3,
    LeakyRelu = 4,
    Tanh = 5,
    Sigmoid = 6,
}

/// <summary>
/// M1 common compute operators (B1-B3). Pipelines are cached per shader/signature and
/// created with a persistent VkPipelineCache. Each method records one dispatch and waits;
/// model-specific fused graphs will be added in M2+.
/// </summary>
public sealed class VulkanOperatorLibrary : IDisposable
{
    public VulkanContext Context { get; }
    private readonly VulkanPipelineCache _cache;
    private readonly bool _ownsCache;
    private readonly Dictionary<(string Shader, uint PushSize, int Bindings), VulkanComputePipeline> _pipelines = new();
    private readonly Func<string, uint, int, VulkanComputePipeline>? _pipelineFactory;
    private bool _disposed;

    public VulkanOperatorLibrary(VulkanContext context, VulkanPipelineCache? cache = null)
    {
        Context = context;
        if (cache != null)
        {
            _cache = cache;
            _ownsCache = false;
        }
        else
        {
            _cache = new VulkanPipelineCache(context);
            _ownsCache = true;
        }
    }

    internal VulkanOperatorLibrary(VulkanContext context, Func<string, uint, int, VulkanComputePipeline> pipelineFactory)
    {
        Context = context ?? throw new ArgumentNullException(nameof(context));
        _cache = null!;
        _ownsCache = false;
        _pipelineFactory = pipelineFactory ?? throw new ArgumentNullException(nameof(pipelineFactory));
    }

    public VulkanComputePipeline GetPipeline(string shader, uint pushConstantSize, int bindingCount)
    {
        var key = (shader, pushConstantSize, bindingCount);
        lock (Context.SyncRoot)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(VulkanOperatorLibrary));
            if (_pipelines.TryGetValue(key, out var pipe)) return pipe;
            pipe = _pipelineFactory != null
                ? _pipelineFactory(shader, pushConstantSize, bindingCount)
                : new VulkanComputePipeline(Context, shader, pushConstantSize, bindingCount, _cache);
            _pipelines[key] = pipe;
            return pipe;
        }
    }

    public void Dispatch(string shader, uint pushConstantSize, int bindingCount,
        ReadOnlySpan<VulkanBufferSlice> slices, ReadOnlySpan<byte> pushConstants, uint gx, uint gy = 1, uint gz = 1)
    {
        if (pushConstants.Length != pushConstantSize)
            throw new ArgumentException($"Expected {pushConstantSize} push bytes, got {pushConstants.Length}");
        var pipe = GetPipeline(shader, pushConstantSize, bindingCount);
        using var schedLease = Context.AcquireScheduler(BatchPriority.Normal);
        using var slotLease = Context.AcquireCommandSlot();
        var slot = slotLease.Slot;
        Context.ResetAndBeginCommandBuffer(slot);
        if (pipe.UsesPushDescriptors)
        {
            pipe.RecordWithSlices(slot.CommandBuffer, slices, pushConstants, gx, gy, gz);
        }
        else
        {
            lock (Context.SyncRoot)
            {
                pipe.SetBufferSlices(slices);
                pipe.Record(slot.CommandBuffer, gx, gy, gz, pushConstants);
            }
        }
        Context.EndCommandBuffer(slot);
        Context.Submit(slot);
        Context.WaitForSlot(slot);
    }

    private static uint F32Bits(float v) => BitConverter.SingleToUInt32Bits(v);

    public void Fill(VulkanBufferSlice output, uint count, float value)
    {
        Dispatch("fill_f32", 8, 1, [output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count, F32Bits(value) }), (count + 255) / 256);
    }

    public void Copy(VulkanBufferSlice src, VulkanBufferSlice dst, uint count)
    {
        Dispatch("copy_f32", 4, 2, [src, dst],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count }), (count + 255) / 256);
    }

    public void Transpose2D(VulkanBufferSlice src, VulkanBufferSlice dst, uint rows, uint cols)
    {
        uint gx = (cols + 31) / 32;
        uint gy = (rows + 31) / 32;
        Dispatch("transpose2d_f32", 8, 2, [src, dst],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, cols }), gx, gy);
    }

    public void ConvertF32ToBf16(VulkanBufferSlice src, VulkanBufferSlice dst, uint count)
    {
        uint pairs = (count + 1) / 2;
        Dispatch("convert_f32_to_bf16", 4, 2, [src, dst],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count }), (pairs + 255) / 256);
    }

    public void ConvertF32ToFp16(VulkanBufferSlice src, VulkanBufferSlice dst, uint count)
    {
        uint pairs = (count + 1) / 2;
        Dispatch("convert_f32_to_fp16", 4, 2, [src, dst],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count }), (pairs + 255) / 256);
    }

    public void LayerNorm(VulkanBufferSlice x, VulkanBufferSlice gamma, VulkanBufferSlice beta,
        VulkanBufferSlice output, uint rows, uint cols, float eps)
    {
        Dispatch("layernorm_f32", 16, 4, [x, gamma, beta, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, cols, F32Bits(eps), 0 }), rows);
    }

    public void Modulate(VulkanBufferSlice x, VulkanBufferSlice shift, VulkanBufferSlice scale,
        VulkanBufferSlice output, uint rows, uint cols)
    {
        uint total = checked(rows * cols);
        Dispatch("modulate_f32", 8, 4, [x, shift, scale, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, cols }), (total + 255) / 256);
    }

    public void BiasAct(VulkanBufferSlice x, VulkanBufferSlice bias, VulkanBufferSlice output,
        uint rows, uint cols, VulkanActivation activation = VulkanActivation.None, float param = 0f)
    {
        uint total = checked(rows * cols);
        Dispatch("bias_act_f32", 16, 3, [x, bias, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { rows, cols, (uint)activation, F32Bits(param) }), (total + 255) / 256);
    }

    public void Axpy(VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice output, uint count, float alpha = 1f)
    {
        Dispatch("axpy_f32", 8, 3, [a, b, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count, F32Bits(alpha) }), (count + 255) / 256);
    }

    public void MatVec(VulkanBufferSlice w, VulkanBufferSlice x, VulkanBufferSlice y, uint n, uint k)
    {
        Dispatch("matvec_f32", 8, 3, [w, x, y],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { n, k }), (n + 255) / 256);
    }

    public void DenormMel(VulkanBufferSlice input, VulkanBufferSlice output, uint count)
    {
        Dispatch("denorm_mel_f32", 4, 2, [input, output],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { count }), (count + 255) / 256);
    }

    /// <summary>Row-major C[M,N] = A[M,K] * B[K,N]; arbitrary M/N/K with bounds checks.</summary>
    public void GemmF32(VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice c, uint m, uint n, uint k)
    {
        Dispatch("gemm_f32", 12, 3, [a, b, c],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { m, n, k }), (n + 63) / 64, (m + 63) / 64);
    }

    /// <summary>Padded row-major FP16 cooperative-matrix GEMM: M,N multiples of 64; K multiple of 16.</summary>
    public void GemmFp16Cm(VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice c, uint mPadded, uint nPadded, uint kPadded)
    {
        if ((mPadded % 64) != 0 || (nPadded % 64) != 0 || (kPadded % 16) != 0)
            throw new ArgumentException("Cooperative matrix GEMM requires M,N multiples of 64 and K multiple of 16");
        Dispatch("gemm_fp16_cm", 12, 3, [a, b, c],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { mPadded, nPadded, kPadded }), nPadded / 64, mPadded / 64);
    }

    /// <summary>Padded row-major BF16 cooperative-matrix GEMM: M,N multiples of 64; K multiple of 16.</summary>
    public void GemmBf16Cm(VulkanBufferSlice a, VulkanBufferSlice b, VulkanBufferSlice c, uint mPadded, uint nPadded, uint kPadded)
    {
        if ((mPadded % 64) != 0 || (nPadded % 64) != 0 || (kPadded % 16) != 0)
            throw new ArgumentException("Cooperative matrix GEMM requires M,N multiples of 64 and K multiple of 16");
        Dispatch("gemm_bf16_cm", 12, 3, [a, b, c],
            VulkanCfmOps.AsPushBytes(stackalloc uint[] { mPadded, nPadded, kPadded }), nPadded / 64, mPadded / 64);
    }

    public void Dispose()
    {
        lock (Context.SyncRoot)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var p in _pipelines.Values) p.Dispose();
            _pipelines.Clear();
            if (_ownsCache) _cache.Dispose();
        }
    }
}

using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading.Channels;
using AstraTTS.Core.Config;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Inference;
using AstraTTS.Vulkan;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 不可变的 V5 参考（prompt）快照：参考语义码、参考音素、32 kHz 线性谱与归一化 log-mel。
    /// 创建后数组不得再被修改，保证共享引擎上的并发请求各自使用自己的参考状态。
    /// </summary>
    public sealed class V5PromptState
    {
        public V5PromptState(long[] promptSemantic, long[] promptPhones,
                             float[] referSpec, int referSpecLen,
                             float[] referMel, int referMelFrames)
        {
            PromptSemantic = promptSemantic ?? throw new ArgumentNullException(nameof(promptSemantic));
            PromptPhones = promptPhones ?? throw new ArgumentNullException(nameof(promptPhones));
            ReferSpec = referSpec ?? throw new ArgumentNullException(nameof(referSpec));
            ReferSpecLen = referSpecLen;
            ReferMel = referMel ?? throw new ArgumentNullException(nameof(referMel));
            ReferMelFrames = referMelFrames;
            if (referSpecLen > 0 && (long)referSpec.Length >= 1025L * referSpecLen &&
                promptSemantic.Length > 0 && promptPhones.Length > 0)
            {
                EncpCacheKey = V5PromptKey.Compute(referSpec, referSpecLen, promptSemantic, promptPhones);
            }
        }

        public long[] PromptSemantic { get; }
        public long[] PromptPhones { get; }
        public float[] ReferSpec { get; }
        public int ReferSpecLen { get; }
        public float[] ReferMel { get; }
        public int ReferMelFrames { get; }
        internal V5PromptKey? EncpCacheKey { get; }
    }

    /// <summary>
    /// 新版推理引擎 (基于 GPT-SoVITS_minimal_inference 架构)
    /// 支持:
    /// - 新的模型结构 (gpt_encoder + gpt_step + sovits)
    /// - KV-Cache 预分配
    /// - 语速调节
    /// - 流式推理
    /// </summary>
    public partial class InferenceEngineV2 : IDisposable
    {
        public bool DebugMode { get; set; } = false;

        /// <summary>
        /// 是否为共享模式。共享实例在 Dispose 时只释放自身持有的引用，
        /// 最后一个持有者释放后才会真正释放后端资源。
        /// </summary>
        public bool IsShared { get; set; } = false;

        internal void DebugLog(string message)
        {
            if (DebugMode) Console.WriteLine($"[V2] {message}");
        }

        private AstraTTS.Core.Config.TTSConfig? _config;
        private SharedModelResources? _sharedResources;
        private readonly object _resourceLock = new();
        private int _disposed;

        // ============================================================
        // Native safetensors backends (V2 engine has no ONNX Runtime path)
        // ============================================================
        private ISslEncoder? _sslBackend;            // HuBERT SSL encoder
        private IBertEncoder? _bertBackend;          // RoBERTa/BERT encoder
        private IGptEncoder? _gptEncoderBackend;     // GPT text encoder
        private IGptStep? _gptStepBackend;           // GPT step decoder
        private IV5CfmStep? _v5CfmStepBackend;       // V5 CFM DiT step
        private ISovits? _sovitsBackend;             // v2ProPlus SoVITS
        private IV5Vocoder? _v5VocoderBackend;       // V5 48kHz vocoder
        private IV5Frontend? _v5FrontendBackend;     // V5 STFT/mel frontend
        private IVqEncoder? _vqEncoderBackend;       // VQ encoder
        private IV5CfmCondition? _cfmCondBackend;     // V5 cfm_cond
        private VulkanRuntime? _vulkanRuntime;       // shared Vulkan runtime (M2+ accelerator)
        private SharedVulkanRuntimeRegistry.VulkanRuntimeLease? _vulkanRuntimeLease;
        private bool _ownsBertBackend = true;
        private IV5Encp? _v5EncpBackend;             // V5 decode_encp
        private KvCacheBufferPool? _kvCachePool;     // bounded pool of exact-size [24,1,1024,512] KV cache arrays

        internal sealed class ModelLoaderSeams
        {
            public Func<int, bool, VulkanRuntime>? CreateVulkanRuntime { get; init; }
            public Func<string, int?, IGptStep>? LoadGptStep { get; init; }
            public Func<string, VulkanRuntime, IGptEncoder>? LoadVulkanGptEncoder { get; init; }
            public Func<string, IGptEncoder>? LoadCpuGptEncoder { get; init; }
            public Func<string, IBertEncoder>? LoadCpuBert { get; init; }
            public Func<string, ISslEncoder>? LoadCpuSsl { get; init; }
            public Func<string, IVqEncoder>? LoadCpuVqEncoder { get; init; }
            public Func<string, VulkanRuntime, ISovits>? LoadVulkanSovits { get; init; }
            public Func<string, int, ISovits>? LoadCpuSovits { get; init; }
            public Func<string, VulkanRuntime, string, int?, IV5CfmStep>? LoadVulkanV5CfmStep { get; init; }
            public Func<string, IV5CfmStep>? LoadCpuV5CfmStep { get; init; }
            public Func<string, VulkanRuntime, IV5Vocoder>? LoadVulkanV5Vocoder { get; init; }
            public Func<string, int, IV5Vocoder>? LoadCpuV5Vocoder { get; init; }
            public Func<string, IV5Frontend>? LoadCpuV5Frontend { get; init; }
            public Func<string, VulkanRuntime, IV5Encp>? LoadVulkanV5Encp { get; init; }
            public Func<string, IV5Encp>? LoadCpuV5Encp { get; init; }
            public Func<string, VulkanRuntime, IV5CfmCondition>? LoadVulkanV5CfmCondition { get; init; }
            public Func<string, IV5CfmCondition>? LoadCpuV5CfmCondition { get; init; }
            public bool SkipWarmup { get; init; }
        }

        internal ModelLoaderSeams? TestSeams { get; set; }
        internal IBertEncoder? BertBackend => _bertBackend;
        internal IGptEncoder? GptEncoderBackend => _gptEncoderBackend;
        internal ISovits? SovitsBackend => _sovitsBackend;
        internal IV5CfmStep? V5CfmStepBackend => _v5CfmStepBackend;
        internal IV5Vocoder? V5VocoderBackend => _v5VocoderBackend;
        internal IV5Encp? V5EncpBackend => _v5EncpBackend;
        internal IV5CfmCondition? CfmCondBackend => _cfmCondBackend;
        internal VulkanRuntime? VulkanRuntimeInstance => _vulkanRuntime;
        internal KvCacheBufferPool? KvCachePool => _kvCachePool;

        internal EngineMemoryUsage GetMemoryUsage()
        {
            if (Volatile.Read(ref _disposed) != 0)
                return default;

            long weightBytes = 0;
            long workspaceBytes = 0;

            void AddBackend(object? backend)
            {
                if (backend is IVulkanMemoryTracked tracked)
                {
                    weightBytes += tracked.DeviceWeightBytes;
                    workspaceBytes += tracked.DeviceWorkspaceBytes;
                }
            }

            AddBackend(_gptEncoderBackend);
            AddBackend(_sovitsBackend);
            AddBackend(_v5CfmStepBackend);
            AddBackend(_v5VocoderBackend);
            AddBackend(_cfmCondBackend);
            AddBackend(_v5EncpBackend);

            long kvBytes = _kvCachePool?.RetainedBytes ?? 0;
            return new EngineMemoryUsage(weightBytes, workspaceBytes, kvBytes);
        }

        internal bool TrimIdleResources()
        {
            if (Volatile.Read(ref _disposed) != 0)
                return false;

            bool trimmed = false;

            void TrimBackend(object? backend)
            {
                if (backend is IVulkanMemoryTracked tracked && tracked.TryTrimWorkspace(0))
                    trimmed = true;
            }

            TrimBackend(_gptEncoderBackend);
            TrimBackend(_sovitsBackend);
            TrimBackend(_v5CfmStepBackend);
            TrimBackend(_v5VocoderBackend);
            TrimBackend(_cfmCondBackend);
            TrimBackend(_v5EncpBackend);

            if (_kvCachePool != null && _kvCachePool.Trim(0) > 0)
                trimmed = true;

            return trimmed;
        }

        // ============================================================
        // 模型配置
        // ============================================================
        private Config.V2ModelConfig? _modelConfig;
        private int _maxKvLen = 1024;
        private int[] _kvCacheShape = { 24, 1, 1024, 512 };
        private string _modelVersion = "v2";
        private bool _isProVersion = false;
        private bool _isV5 = false;

        // ============================================================
        // V5 参考（prompt）状态：SetV5Prompt 为兼容入口；并发请求直接传 V5PromptState 快照
        // ============================================================
        private volatile V5PromptState? _v5PromptState;
        private Config.V5Config _v5Config = new();

        /// <summary>
        /// 仅供数值对齐测试：注入确定性噪声源（返回未乘温度的标准正态样本）。
        /// 设置后 <see cref="RunV5Synthesis"/> 不再使用内部随机数，使 C# 结果可与上游 PyTorch 逐步比对。
        /// </summary>
        public Func<int, float[]>? NoiseSource { get; set; }

        // ============================================================
        // 随机采样器
        // ============================================================
        private readonly Random _random = new Random();

        // ============================================================
        // 属性
        // ============================================================
        public int SamplingRate => _isV5
            ? (_modelConfig?.V5?.OutputSamplingRate ?? _v5Config.OutputSamplingRate)
            : (_modelConfig?.Data?.SamplingRate ?? 32000);

        /// <summary>上一次合成的分阶段耗时（由合成调用方 Reset，引擎内部累加）。</summary>
        public InferenceStats Stats { get; } = new();
        public string ModelVersion => _modelVersion;
        public bool IsV5 => _isV5;
        internal bool IsGptStepActive => _gptStepBackend?.IsActive ?? false;
        internal int GptStepWorkerThreads => _gptStepBackend?.WorkerThreads ?? 0;
        public Config.V5Config V5Config => _v5Config;
        internal int MaxKvLen => _kvCacheShape.Length >= 3 ? _kvCacheShape[2] : _maxKvLen;
        public bool IsLoaded => _sslBackend != null && (_isV5
            ? _v5CfmStepBackend != null && _v5VocoderBackend != null && _v5EncpBackend != null &&
              _v5FrontendBackend != null && _cfmCondBackend != null
            : _sovitsBackend != null);

        /// <summary>当前是否至少有一个 Vulkan 后端处于活跃状态。</summary>
        public bool HasActiveVulkanBackend =>
            IsVulkanBackend(_gptEncoderBackend) ||
            IsVulkanBackend(_sovitsBackend) ||
            IsVulkanBackend(_v5CfmStepBackend) ||
            IsVulkanBackend(_cfmCondBackend) ||
            IsVulkanBackend(_v5EncpBackend) ||
            IsVulkanBackend(_v5VocoderBackend);

        /// <summary>当前实际生效的执行设备（至少有一个 Vulkan 后端活跃时为 "Vulkan/CPU"，否则为 "CPU"）。</summary>
        public string ActiveDevice => HasActiveVulkanBackend ? "Vulkan/CPU" : "CPU";

        /// <summary>仅供单元测试注入 VulkanRuntime 创建逻辑。</summary>
        internal Func<int, bool, VulkanRuntime>? VulkanRuntimeFactory { get; set; }

        /// <summary>仅供单元测试注入带 allowSoftwareDevice 参数的 VulkanRuntime 创建逻辑。</summary>
        internal Func<int, bool, bool, VulkanRuntime>? VulkanRuntimeFactoryWithOptions { get; set; }

        internal sealed class WarmupFallbackLoaders
        {
            public Func<IGptEncoder>? LoadCpuGptEncoder { get; init; }
            public Func<ISovits>? LoadCpuSovits { get; init; }
            public Func<IV5CfmCondition>? LoadCpuCfmCond { get; init; }
            public Func<IV5CfmStep>? LoadCpuCfmStep { get; init; }
            public Func<IV5Encp>? LoadCpuEncp { get; init; }
            public Func<IV5Vocoder>? LoadCpuVocoder { get; init; }
        }

        private static bool IsVulkanBackend(object? backend)
        {
            if (backend == null) return false;
            return backend switch
            {
                VulkanGptEncoder or VulkanSovits or VulkanV5CfmCondition or VulkanV5CfmStep or VulkanV5Encp or VulkanV5Vocoder => true,
                IGptEncoder g => g.ComputeBackend.StartsWith("Vulkan", StringComparison.OrdinalIgnoreCase),
                ISovits s => s.ComputeBackend.StartsWith("Vulkan", StringComparison.OrdinalIgnoreCase),
                IV5CfmCondition c => c.ComputeBackend.StartsWith("Vulkan", StringComparison.OrdinalIgnoreCase),
                IV5CfmStep st => st.ComputeBackend.StartsWith("Vulkan", StringComparison.OrdinalIgnoreCase),
                IV5Encp e => e.ComputeBackend.StartsWith("Vulkan", StringComparison.OrdinalIgnoreCase),
                IV5Vocoder v => v.ComputeBackend.StartsWith("Vulkan", StringComparison.OrdinalIgnoreCase),
                _ => false,
            };
        }

        internal void SetBackendsForTest(
            bool isV5,
            IGptEncoder? gptEncoder = null,
            ISovits? sovits = null,
            IV5CfmCondition? cfmCond = null,
            IV5CfmStep? cfmStep = null,
            IV5Encp? encp = null,
            IV5Vocoder? vocoder = null)
        {
            _isV5 = isV5;
            _gptEncoderBackend = gptEncoder;
            _sovitsBackend = sovits;
            _cfmCondBackend = cfmCond;
            _v5CfmStepBackend = cfmStep;
            _v5EncpBackend = encp;
            _v5VocoderBackend = vocoder;
        }

        // ============================================================
        // 模型加载
        // ============================================================
        private static void RequireNativeBackend(string? value, string name)
        {
            string v = (value ?? "safetensors").Trim();
            if (v.Length == 0) return;
            if (!v.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException(
                    $"{name}='{value}'：V2 引擎已移除 ONNX Runtime 后端，仅支持 safetensors（可删除该配置项使用默认值）");
        }

        public void LoadModels(string modelDir, AstraTTS.Core.Config.TTSConfig config, IBertEncoder? sharedBertBackend = null)
            => LoadModels(modelDir, config, sharedBertBackend, ownsBertBackend: true, vulkanRegistry: null, cancellationToken: default);

        internal void LoadModels(
            string modelDir,
            AstraTTS.Core.Config.TTSConfig config,
            IBertEncoder? sharedBertBackend,
            bool ownsBertBackend,
            SharedVulkanRuntimeRegistry? vulkanRegistry,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            _config = config;
            _ownsBertBackend = ownsBertBackend;
            this.DebugMode = config.DebugMode;
            var sw = Stopwatch.StartNew();
            Console.WriteLine($"[V2] 加载模型目录: {modelDir}");

            RequireNativeBackend(config.V5VocoderBackend, nameof(config.V5VocoderBackend));
            RequireNativeBackend(config.V5FrontendBackend, nameof(config.V5FrontendBackend));
            RequireNativeBackend(config.VqEncoderBackend, nameof(config.VqEncoderBackend));
            RequireNativeBackend(config.V5CfmCondBackend, nameof(config.V5CfmCondBackend));
            RequireNativeBackend(config.SslBackend, nameof(config.SslBackend));
            RequireNativeBackend(config.BertBackend, nameof(config.BertBackend));
            RequireNativeBackend(config.GptEncoderBackend, nameof(config.GptEncoderBackend));
            RequireNativeBackend(config.GptStepBackend, nameof(config.GptStepBackend));
            RequireNativeBackend(config.SovitsBackend, nameof(config.SovitsBackend));
            RequireNativeBackend(config.V5CfmStepBackend, nameof(config.V5CfmStepBackend));
            RequireNativeBackend(config.V5EncpBackend, nameof(config.V5EncpBackend));

            var configPath = Path.Combine(modelDir, "config.json");
            _modelConfig = Config.V2ModelConfig.Load(configPath);
            _modelVersion = _modelConfig.Model?.Version ?? "v2";
            _isProVersion = _modelVersion.Contains("Pro", StringComparison.OrdinalIgnoreCase);
            _isV5 = _modelVersion.Contains("v5", StringComparison.OrdinalIgnoreCase) || (_modelConfig.Data?.SamplingRate == 48000);
            _v5Config = _modelConfig.V5 ?? new Config.V5Config();
            // Native gpt_step uses a fixed [24,1,1024,512] slot KV cache held by the engine.
            _kvCacheShape = new[] { 24, 1, 1024, 512 };
            _maxKvLen = 1024;

            Console.WriteLine($"[V2] 模型版本: {_modelVersion} (IsV5: {_isV5}), 采样率: {SamplingRate}Hz, KV-Cache 最大长度: {_maxKvLen}");

            // Resolve Vulkan accelerator settings. M0-M4 default is cpu; only explicit vulkan/auto
            // enables GPU modules. In M2 only V5 cfm_step / cfm_cond have Vulkan implementations.
            string accelerator = (config.V2Accelerator ?? "cpu").Trim().ToLowerInvariant();
            bool useVulkan = accelerator == "vulkan" || accelerator == "auto";
            if (!useVulkan && accelerator.Length > 0 && accelerator != "cpu")
                throw new InvalidDataException($"V2Accelerator='{config.V2Accelerator}' 无效，可选值：cpu / auto / vulkan");
            if (!useVulkan)
                Console.WriteLine("[V2] 加速器: cpu（原生 CPU）。如需 GPU 加速，可在 config.yaml 设置 V2Accelerator: auto 或 vulkan，或在 WebUI 控制中心切换。");
            var vulkanModules = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            if (config.VulkanModules != null && config.VulkanModules.Count > 0)
            {
                foreach (var m in config.VulkanModules)
                    if (!string.IsNullOrWhiteSpace(m)) vulkanModules.Add(m.Trim());
            }
            else
            {
                vulkanModules.Add("cfm"); vulkanModules.Add("cfm_cond");
                if (_isV5) { vulkanModules.Add("vocoder"); vulkanModules.Add("encp"); vulkanModules.Add("gpt_encoder"); }
                else vulkanModules.Add("sovits");
            }
            bool vkCfm = _isV5 && useVulkan && (vulkanModules.Contains("cfm") || vulkanModules.Contains("cfm_step"));
            bool vkCfmCond = _isV5 && useVulkan && vulkanModules.Contains("cfm_cond");
            bool vkVocoder = _isV5 && useVulkan && vulkanModules.Contains("vocoder");
            bool vkEncp = _isV5 && useVulkan && (vulkanModules.Contains("encp") || vulkanModules.Contains("v5_encp"));
            bool vkGptEncoder = useVulkan && (vulkanModules.Contains("gpt_encoder") || vulkanModules.Contains("gpt_enc"));
            bool vkSovits = !_isV5 && useVulkan && vulkanModules.Contains("sovits");
            string vkPrecision = "f32";
            if (useVulkan)
            {
                vkPrecision = (config.VulkanPrecision ?? "f32").Trim().ToLowerInvariant();
                if (vkPrecision != "f32" && vkPrecision != "fp16" && vkPrecision != "auto")
                {
                    if (config.VulkanFallbackToCpu)
                    {
                        Console.WriteLine($"[V2] ⚠️ VulkanPrecision='{config.VulkanPrecision}' 在 M6 尚不支持，回退 CPU native");
                        vkCfm = false; vkCfmCond = false; vkVocoder = false; vkEncp = false; vkGptEncoder = false; vkSovits = false;
                    }
                    else throw new InvalidDataException($"VulkanPrecision='{config.VulkanPrecision}' 在 M6 尚不支持，仅支持 f32 / fp16 / auto");
                }
                else if (vkPrecision != "f32")
                {
                    Console.WriteLine($"[V2] VulkanPrecision='{config.VulkanPrecision}'：仅 V5 cfm_step 使用 FP16 混合精度（fp16_io_f32），其余 Vulkan 模块保持 F32");
                }
            }
            var seams = TestSeams;
            cancellationToken.ThrowIfCancellationRequested();
            if (vkCfm || vkCfmCond || vkVocoder || vkEncp || vkGptEncoder || vkSovits)
            {
                try
                {
                    bool validation = config.VulkanValidation || string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION"), "1", StringComparison.Ordinal);
                    bool allowSoftware = config.VulkanAllowSoftwareDevice || string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_VK_ALLOW_SOFTWARE"), "1", StringComparison.Ordinal);
                    if (vulkanRegistry != null && seams?.CreateVulkanRuntime == null && VulkanRuntimeFactory == null && VulkanRuntimeFactoryWithOptions == null)
                    {
                        _vulkanRuntimeLease = vulkanRegistry.Acquire(config.VulkanDeviceIndex, validation, allowSoftware);
                        _vulkanRuntime = _vulkanRuntimeLease.Runtime;
                        Console.WriteLine($"[V2] 复用共享 Vulkan 运行时：{_vulkanRuntime.Context.DeviceInfo.Name}（validation={validation}）");
                    }
                    else
                    {
                        _vulkanRuntime = seams?.CreateVulkanRuntime != null
                            ? seams.CreateVulkanRuntime(config.VulkanDeviceIndex, validation)
                            : VulkanRuntimeFactoryWithOptions != null
                                ? VulkanRuntimeFactoryWithOptions(config.VulkanDeviceIndex, validation, allowSoftware)
                                : VulkanRuntimeFactory != null
                                    ? VulkanRuntimeFactory(config.VulkanDeviceIndex, validation)
                                    : VulkanRuntime.Create(config.VulkanDeviceIndex, validation, allowSoftware);
                        Console.WriteLine($"[V2] Vulkan 运行时已创建：{_vulkanRuntime.Context.DeviceInfo.Name}（validation={validation}）");
                    }
                }
                catch (Exception ex) when (config.VulkanFallbackToCpu)
                {
                    Console.WriteLine($"[V2] ⚠️ Vulkan 初始化失败，回退 CPU native：{ex.Message}");
                    try { _vulkanRuntimeLease?.Dispose(); } catch { /* best effort */ }
                    _vulkanRuntimeLease = null;
                    _vulkanRuntime = null;
                    vkCfm = false; vkCfmCond = false; vkVocoder = false; vkEncp = false; vkGptEncoder = false; vkSovits = false;
                }
                if (_vulkanRuntime == null)
                {
                    vkCfm = false; vkCfmCond = false; vkVocoder = false; vkEncp = false; vkGptEncoder = false; vkSovits = false;
                    Console.WriteLine("[V2] 加速器: cpu（Vulkan 不可用或已回退）。可在 config.yaml 设置 V2Accelerator: auto 或 vulkan 重试 GPU 加速。");
                }
            }

            string RequireFile(string path, string what)
            {
                if (!File.Exists(path))
                {
                    // 加载失败回滚：释放本次已创建的资源，但不触碰外部传入的 sharedBertBackend。
                    DisposeLoadedBackends(sharedBertBackend);
                    throw new FileNotFoundException($"{what}缺少 safetensors 权重: {path}（V2 引擎已移除 ONNX Runtime 路径）", path);
                }
                return path;
            }

            var tasks = new List<Action>();

            string gptStepPath = RequireFile(Path.Combine(modelDir, "gpt_step.safetensors"), "GPT Step");
            tasks.Add(() =>
            {
                _gptStepBackend = seams?.LoadGptStep != null
                    ? seams.LoadGptStep(gptStepPath, config.GptStepBatchSize)
                    : SafetensorsGptStepLoader.LoadAny(gptStepPath, config.GptStepBatchSize);
                Console.WriteLine($"[V2] safetensors GPT Step 已加载（{_gptStepBackend.ComputeBackend}）");
            });

            string gptEncoderPath = RequireFile(Path.Combine(modelDir, "gpt_encoder.safetensors"), "GPT Encoder");
            tasks.Add(() =>
            {
                if (vkGptEncoder && _vulkanRuntime != null)
                {
                    try
                    {
                        _gptEncoderBackend = seams?.LoadVulkanGptEncoder != null
                            ? seams.LoadVulkanGptEncoder(gptEncoderPath, _vulkanRuntime)
                            : VulkanGptEncoder.Load(gptEncoderPath, _vulkanRuntime);
                        Console.WriteLine($"[V2] Vulkan GPT Encoder 已加载（{_gptEncoderBackend.ComputeBackend}）");
                    }
                    catch (Exception ex) when (config.VulkanFallbackToCpu)
                    {
                        Console.WriteLine($"[V2] ⚠️ Vulkan GPT Encoder 加载失败，回退 CPU：{ex.Message}");
                        _gptEncoderBackend = seams?.LoadCpuGptEncoder != null
                            ? seams.LoadCpuGptEncoder(gptEncoderPath)
                            : SafetensorsGptEncoder.Load(gptEncoderPath);
                        Console.WriteLine($"[V2] safetensors GPT Encoder 已加载（{_gptEncoderBackend.ComputeBackend}）");
                    }
                }
                else
                {
                    _gptEncoderBackend = seams?.LoadCpuGptEncoder != null
                        ? seams.LoadCpuGptEncoder(gptEncoderPath)
                        : SafetensorsGptEncoder.Load(gptEncoderPath);
                    Console.WriteLine($"[V2] safetensors GPT Encoder 已加载（{_gptEncoderBackend.ComputeBackend}）");
                }
            });

            if (sharedBertBackend != null)
            {
                _bertBackend = sharedBertBackend;
            }
            else
            {
                string bertPath = RequireFile(Path.Combine(modelDir, "bert.safetensors"), "BERT");
                tasks.Add(() =>
                {
                    _bertBackend = seams?.LoadCpuBert != null
                        ? seams.LoadCpuBert(bertPath)
                        : SafetensorsBertEncoder.Load(bertPath);
                    Console.WriteLine($"[V2] safetensors BERT (RoBERTa) 已加载（{_bertBackend.ComputeBackend}）");
                });
            }

            string sslPath = RequireFile(Path.Combine(modelDir, "ssl.safetensors"), "SSL");
            tasks.Add(() =>
            {
                _sslBackend = seams?.LoadCpuSsl != null
                    ? seams.LoadCpuSsl(sslPath)
                    : SafetensorsSslEncoder.Load(sslPath);
                Console.WriteLine($"[V2] safetensors SSL (HuBERT) 已加载（{_sslBackend.ComputeBackend}）");
            });

            string vqPath = RequireFile(Path.Combine(modelDir, "vq_encoder.safetensors"), "VQ Encoder");
            tasks.Add(() =>
            {
                _vqEncoderBackend = seams?.LoadCpuVqEncoder != null
                    ? seams.LoadCpuVqEncoder(vqPath)
                    : SafetensorsVqEncoder.Load(vqPath);
                Console.WriteLine($"[V2] safetensors VQ 编码器已加载（{_vqEncoderBackend.ComputeBackend}）");
            });

            string? sovitsPath = null;
            int sovitsThreads = 0;
            string? cfmStepPath = null;
            string? vocoderPath = null;
            int blasThreads = 0;
            string? encpPath = null;
            string? condPath = null;

            if (!_isV5)
            {
                sovitsPath = RequireFile(Path.Combine(modelDir, "sovits.safetensors"), "SoVITS");
                sovitsThreads = config.IntraOpNumThreads > 0 ? config.IntraOpNumThreads : Environment.ProcessorCount;
                tasks.Add(() =>
                {
                    if (vkSovits && _vulkanRuntime != null)
                    {
                        try
                        {
                            _sovitsBackend = seams?.LoadVulkanSovits != null
                                ? seams.LoadVulkanSovits(sovitsPath, _vulkanRuntime)
                                : VulkanSovits.Load(sovitsPath, _vulkanRuntime);
                            Console.WriteLine($"[V2] Vulkan SoVITS 已加载（{_sovitsBackend.ComputeBackend}，32 kHz）");
                        }
                        catch (Exception ex) when (config.VulkanFallbackToCpu)
                        {
                            Console.WriteLine($"[V2] ⚠️ Vulkan SoVITS 加载失败，回退 CPU：{ex.Message}");
                            _sovitsBackend = seams?.LoadCpuSovits != null
                                ? seams.LoadCpuSovits(sovitsPath, sovitsThreads)
                                : SafetensorsSovits.Load(sovitsPath, sovitsThreads);
                            Console.WriteLine($"[V2] safetensors SoVITS 已加载（{_sovitsBackend.ComputeBackend}，32 kHz）");
                        }
                    }
                    else
                    {
                        _sovitsBackend = seams?.LoadCpuSovits != null
                            ? seams.LoadCpuSovits(sovitsPath, sovitsThreads)
                            : SafetensorsSovits.Load(sovitsPath, sovitsThreads);
                        Console.WriteLine($"[V2] safetensors SoVITS 已加载（{_sovitsBackend.ComputeBackend}，32 kHz）");
                    }
                });
            }
            else
            {
                cfmStepPath = RequireFile(Path.Combine(modelDir, "cfm_step.safetensors"), "CFM DiT");
                tasks.Add(() =>
                {
                    if (vkCfm && _vulkanRuntime != null)
                    {
                        string requested = vkPrecision == "auto"
                            ? (VulkanV5CfmStep.SupportsFp16Mixed(_vulkanRuntime.Context.DeviceInfo) ? "fp16" : "f32")
                            : vkPrecision;
                        try
                        {
                            _v5CfmStepBackend = seams?.LoadVulkanV5CfmStep != null
                                ? seams.LoadVulkanV5CfmStep(cfmStepPath, _vulkanRuntime, requested, config.CfmStepBatchSize)
                                : VulkanV5CfmStep.Load(cfmStepPath, _vulkanRuntime, requested, config.CfmStepBatchSize);
                            Console.WriteLine($"[V5] Vulkan CFM DiT 已加载（{_v5CfmStepBackend.ComputeBackend}）");
                        }
                        catch (Exception ex) when (config.VulkanFallbackToCpu)
                        {
                            Console.WriteLine($"[V5] ⚠️ Vulkan CFM DiT ({requested}) 加载失败：{ex.Message}");
                            if (requested != "f32")
                            {
                                try
                                {
                                    _v5CfmStepBackend = seams?.LoadVulkanV5CfmStep != null
                                        ? seams.LoadVulkanV5CfmStep(cfmStepPath, _vulkanRuntime, "f32", config.CfmStepBatchSize)
                                        : VulkanV5CfmStep.Load(cfmStepPath, _vulkanRuntime, "f32", config.CfmStepBatchSize);
                                    Console.WriteLine($"[V5] Vulkan CFM DiT 回退 F32 已加载（{_v5CfmStepBackend.ComputeBackend}）");
                                }
                                catch (Exception ex2)
                                {
                                    Console.WriteLine($"[V5] ⚠️ Vulkan CFM DiT F32 加载失败，回退 CPU：{ex2.Message}");
                                    _v5CfmStepBackend = seams?.LoadCpuV5CfmStep != null
                                        ? seams.LoadCpuV5CfmStep(cfmStepPath)
                                        : SafetensorsV5CfmStep.Load(cfmStepPath);
                                    Console.WriteLine($"[V5] safetensors CFM DiT 已加载（{_v5CfmStepBackend.ComputeBackend}）");
                                }
                            }
                            else
                            {
                                _v5CfmStepBackend = seams?.LoadCpuV5CfmStep != null
                                    ? seams.LoadCpuV5CfmStep(cfmStepPath)
                                    : SafetensorsV5CfmStep.Load(cfmStepPath);
                                Console.WriteLine($"[V5] safetensors CFM DiT 已加载（{_v5CfmStepBackend.ComputeBackend}）");
                            }
                        }
                    }
                    else
                    {
                        _v5CfmStepBackend = seams?.LoadCpuV5CfmStep != null
                            ? seams.LoadCpuV5CfmStep(cfmStepPath)
                            : SafetensorsV5CfmStep.Load(cfmStepPath);
                        Console.WriteLine($"[V5] safetensors CFM DiT 已加载（{_v5CfmStepBackend.ComputeBackend}）");
                    }
                });

                vocoderPath = RequireFile(Path.Combine(modelDir, "vocoder.safetensors"), "V5 Vocoder");
                blasThreads = config.IntraOpNumThreads > 0 ? config.IntraOpNumThreads : Environment.ProcessorCount;
                tasks.Add(() =>
                {
                    if (vkVocoder && _vulkanRuntime != null)
                    {
                        try
                        {
                            _v5VocoderBackend = seams?.LoadVulkanV5Vocoder != null
                                ? seams.LoadVulkanV5Vocoder(vocoderPath, _vulkanRuntime)
                                : VulkanV5Vocoder.Load(vocoderPath, _vulkanRuntime);
                            Console.WriteLine($"[V5] Vulkan 声码器已加载（{_v5VocoderBackend.ComputeBackend}，48 kHz）");
                        }
                        catch (Exception ex) when (config.VulkanFallbackToCpu)
                        {
                            Console.WriteLine($"[V5] ⚠️ Vulkan 声码器加载失败，回退 CPU：{ex.Message}");
                            _v5VocoderBackend = seams?.LoadCpuV5Vocoder != null
                                ? seams.LoadCpuV5Vocoder(vocoderPath, blasThreads)
                                : SafetensorsV5Vocoder.Load(vocoderPath, blasThreads);
                            Console.WriteLine($"[V5] safetensors 声码器已加载（{_v5VocoderBackend.ComputeBackend}，48 kHz）");
                        }
                    }
                    else
                    {
                        _v5VocoderBackend = seams?.LoadCpuV5Vocoder != null
                            ? seams.LoadCpuV5Vocoder(vocoderPath, blasThreads)
                            : SafetensorsV5Vocoder.Load(vocoderPath, blasThreads);
                        Console.WriteLine($"[V5] safetensors 声码器已加载（{_v5VocoderBackend.ComputeBackend}，48 kHz）");
                    }
                });

                string frontendPath = RequireFile(Path.Combine(modelDir, "v5_frontend.safetensors"), "V5 Frontend");
                tasks.Add(() =>
                {
                    _v5FrontendBackend = seams?.LoadCpuV5Frontend != null
                        ? seams.LoadCpuV5Frontend(frontendPath)
                        : SafetensorsV5Frontend.Load(frontendPath);
                    Console.WriteLine($"[V5] safetensors 参考音频前端已加载（{_v5FrontendBackend.ComputeBackend}）");
                });

                encpPath = RequireFile(Path.Combine(modelDir, "v5_encp.safetensors"), "V5 Encoder (encp)");
                tasks.Add(() =>
                {
                    if (vkEncp && _vulkanRuntime != null)
                    {
                        try
                        {
                            _v5EncpBackend = seams?.LoadVulkanV5Encp != null
                                ? seams.LoadVulkanV5Encp(encpPath, _vulkanRuntime)
                                : VulkanV5Encp.Load(encpPath, _vulkanRuntime);
                            Console.WriteLine($"[V5] Vulkan 条件编码器已加载（{_v5EncpBackend.ComputeBackend}）");
                        }
                        catch (Exception ex) when (config.VulkanFallbackToCpu)
                        {
                            Console.WriteLine($"[V5] ⚠️ Vulkan 条件编码器加载失败，回退 CPU：{ex.Message}");
                            _v5EncpBackend = seams?.LoadCpuV5Encp != null
                                ? seams.LoadCpuV5Encp(encpPath)
                                : SafetensorsV5Encp.Load(encpPath);
                            Console.WriteLine($"[V5] safetensors 条件编码器已加载（{_v5EncpBackend.ComputeBackend}）");
                        }
                    }
                    else
                    {
                        _v5EncpBackend = seams?.LoadCpuV5Encp != null
                            ? seams.LoadCpuV5Encp(encpPath)
                            : SafetensorsV5Encp.Load(encpPath);
                        Console.WriteLine($"[V5] safetensors 条件编码器已加载（{_v5EncpBackend.ComputeBackend}）");
                    }
                });

                condPath = RequireFile(Path.Combine(modelDir, "cfm_cond.safetensors"), "CFM Condition");
                tasks.Add(() =>
                {
                    if (vkCfmCond && _vulkanRuntime != null)
                    {
                        try
                        {
                            _cfmCondBackend = seams?.LoadVulkanV5CfmCondition != null
                                ? seams.LoadVulkanV5CfmCondition(condPath, _vulkanRuntime)
                                : VulkanV5CfmCondition.Load(condPath, _vulkanRuntime);
                            Console.WriteLine($"[V5] Vulkan cfm_cond 已加载（{_cfmCondBackend.ComputeBackend}）");
                        }
                        catch (Exception ex) when (config.VulkanFallbackToCpu)
                        {
                            Console.WriteLine($"[V5] ⚠️ Vulkan cfm_cond 加载失败，回退 CPU：{ex.Message}");
                            _cfmCondBackend = seams?.LoadCpuV5CfmCondition != null
                                ? seams.LoadCpuV5CfmCondition(condPath)
                                : SafetensorsV5CfmCondition.Load(condPath);
                            Console.WriteLine($"[V5] safetensors cfm_cond 已加载（{_cfmCondBackend.ComputeBackend}）");
                        }
                    }
                    else
                    {
                        _cfmCondBackend = seams?.LoadCpuV5CfmCondition != null
                            ? seams.LoadCpuV5CfmCondition(condPath)
                            : SafetensorsV5CfmCondition.Load(condPath);
                        Console.WriteLine($"[V5] safetensors cfm_cond 已加载（{_cfmCondBackend.ComputeBackend}）");
                    }
                });
            }

            try
            {
                cancellationToken.ThrowIfCancellationRequested();
                Parallel.Invoke(new ParallelOptions { CancellationToken = cancellationToken }, tasks.ToArray());
                cancellationToken.ThrowIfCancellationRequested();

                if (_sovitsBackend != null)
                    Console.WriteLine("[V2] SoVITS 模型已加载");
                if (_isV5)
                {
                    if (IsLoaded)
                    {
                        var (resolvedSteps, resolvedCfg) = ResolveV5SamplingOptions(
                            null,
                            null,
                            _config?.Inference?.SampleSteps,
                            _config?.Inference?.CfgRate,
                            _modelConfig.ExportOptions?.SampleSteps,
                            _modelConfig.ExportOptions?.CfgRate);
                        Console.WriteLine($"[V5] 条件流匹配 (DiT 单步) + 条件编码器 + 48kHz {_v5VocoderBackend!.ComputeBackend} 声码器已加载 (steps={resolvedSteps}, cfg={resolvedCfg})");
                    }
                    else
                        Console.WriteLine("[V5] ⚠️ V5 子图不完整，推理将不可用");
                }

                var fallbackLoaders = new WarmupFallbackLoaders
                {
                    LoadCpuGptEncoder = () => SafetensorsGptEncoder.Load(gptEncoderPath),
                    LoadCpuSovits = sovitsPath != null ? () => SafetensorsSovits.Load(sovitsPath, sovitsThreads) : null,
                    LoadCpuCfmCond = condPath != null ? () => SafetensorsV5CfmCondition.Load(condPath) : null,
                    LoadCpuCfmStep = cfmStepPath != null ? () => SafetensorsV5CfmStep.Load(cfmStepPath) : null,
                    LoadCpuEncp = encpPath != null ? () => SafetensorsV5Encp.Load(encpPath) : null,
                    LoadCpuVocoder = vocoderPath != null ? () => SafetensorsV5Vocoder.Load(vocoderPath, blasThreads) : null,
                };

                bool nativeWarmup = !(seams?.SkipWarmup ?? false) &&
                    !string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_NATIVE_WARMUP"), "0", StringComparison.OrdinalIgnoreCase);
                if (nativeWarmup)
                {
                    if (_isV5)
                        WarmUpNativeV5(sharedBertBackend != null, config.VulkanFallbackToCpu, fallbackLoaders);
                    else
                        WarmUpNativeV2(sharedBertBackend != null, config.VulkanFallbackToCpu, fallbackLoaders);
                }
                else
                {
                    ReleaseUnusedVulkanRuntime();
                }

                sw.Stop();
                Console.WriteLine($"[V2] 模型加载完成，耗时: {sw.ElapsedMilliseconds}ms");

                int kvCacheLen = checked(_kvCacheShape[0] * _kvCacheShape[1] * _kvCacheShape[2] * _kvCacheShape[3]);
                _kvCachePool = new KvCacheBufferPool(Math.Max(1, config.PoolCapacity) * 2, kvCacheLen);

                _sharedResources = new SharedModelResources(
                    _sslBackend as IDisposable,
                    _ownsBertBackend ? _bertBackend as IDisposable : null,
                    _vqEncoderBackend as IDisposable,
                    _gptEncoderBackend as IDisposable,
                    _gptStepBackend as IDisposable,
                    _sovitsBackend as IDisposable,
                    _v5CfmStepBackend as IDisposable,
                    _v5VocoderBackend as IDisposable,
                    _v5FrontendBackend as IDisposable,
                    _cfmCondBackend as IDisposable,
                    _v5EncpBackend as IDisposable,
                    (IDisposable?)_vulkanRuntimeLease ?? _vulkanRuntime,
                    _kvCachePool);
            }
            catch
            {
                DisposeLoadedBackends(sharedBertBackend);
                throw;
            }
        }

        private void DisposeLoadedBackends(IBertEncoder? borrowedBertBackend)
        {
            void DisposeOne(object? backend)
            {
                if (backend == null || ReferenceEquals(backend, borrowedBertBackend)) return;
                try { (backend as IDisposable)?.Dispose(); }
                catch { /* best effort */ }
            }

            DisposeOne(_sslBackend);
            if (_ownsBertBackend)
                DisposeOne(_bertBackend);
            DisposeOne(_vqEncoderBackend);
            DisposeOne(_gptEncoderBackend);
            DisposeOne(_gptStepBackend);
            DisposeOne(_sovitsBackend);
            DisposeOne(_v5CfmStepBackend);
            DisposeOne(_v5VocoderBackend);
            DisposeOne(_v5FrontendBackend);
            DisposeOne(_cfmCondBackend);
            DisposeOne(_v5EncpBackend);
            if (_vulkanRuntimeLease != null)
            {
                try { _vulkanRuntimeLease.Dispose(); }
                catch { /* best effort */ }
                _vulkanRuntimeLease = null;
            }
            else
            {
                try { _vulkanRuntime?.Dispose(); }
                catch { /* best effort */ }
            }
            try { _kvCachePool?.Dispose(); }
            catch { /* best effort */ }

            _sslBackend = null;
            _bertBackend = null;
            _ownsBertBackend = true;
            _vqEncoderBackend = null;
            _gptEncoderBackend = null;
            _gptStepBackend = null;
            _sovitsBackend = null;
            _v5CfmStepBackend = null;
            _v5VocoderBackend = null;
            _v5FrontendBackend = null;
            _cfmCondBackend = null;
            _v5EncpBackend = null;
            _vulkanRuntime = null;
            _kvCachePool = null;
        }

        /// <summary>
        /// 从另一个实例共享模型会话
        /// </summary>
        public void ShareModelsFrom(InferenceEngineV2 other)
        {
            if (other == null) throw new ArgumentNullException(nameof(other));
            if (ReferenceEquals(this, other)) return;

            SharedModelResources? resources;
            lock (other._resourceLock)
            {
                if (other._disposed != 0)
                    throw new ObjectDisposedException(nameof(InferenceEngineV2));
                resources = other._sharedResources;
                resources?.Acquire();
            }

            _sslBackend = other._sslBackend;
            _bertBackend = other._bertBackend;
            _gptEncoderBackend = other._gptEncoderBackend;
            _gptStepBackend = other._gptStepBackend;
            _sovitsBackend = other._sovitsBackend;
            _v5CfmStepBackend = other._v5CfmStepBackend;
            _v5VocoderBackend = other._v5VocoderBackend;
            _v5FrontendBackend = other._v5FrontendBackend;
            _vqEncoderBackend = other._vqEncoderBackend;
            _cfmCondBackend = other._cfmCondBackend;
            _v5EncpBackend = other._v5EncpBackend;
            _vulkanRuntime = other._vulkanRuntime;
            _kvCachePool = other._kvCachePool;
            _modelConfig = other._modelConfig;
            _maxKvLen = other._maxKvLen;
            _kvCacheShape = other._kvCacheShape;
            _modelVersion = other._modelVersion;
            _isProVersion = other._isProVersion;
            _isV5 = other._isV5;
            _v5Config = other._v5Config;
            _v5PromptState = other._v5PromptState;
            _config = other._config;

            var previous = Interlocked.Exchange(ref _sharedResources, resources);
            previous?.Release();
            IsShared = true;
        }

        // ============================================================
        // SSL 特征提取 (HuBERT)
        // ============================================================
        public float[] ExtractSSL(float[] audio16k)
        {
            if (_sslBackend == null) throw new InvalidOperationException("SSL 模型未加载");
            var nativeSsl = _sslBackend.Extract(audio16k);
            DebugLog($"SSL 输出（native）: [1, 768, {nativeSsl.Length / 768}]");
            return nativeSsl;
        }

        // ============================================================
        // VQ 编码
        // ============================================================
        public long[] EncodeVQ(float[] sslContent)
        {
            if (_vqEncoderBackend == null) throw new InvalidOperationException("VQ Encoder 未加载");
            var nativeCodes = _vqEncoderBackend.Encode(sslContent);
            DebugLog($"VQ 编码输出（native）: {nativeCodes.Length} tokens");
            return nativeCodes;
        }

        // ============================================================
        // BERT 特征提取
        // ============================================================
        private (float[] TopkValues, long[] TopkIndices, float[]? Logits, float[] KCache, float[] VCache, long[] XLen, long[] YLen, bool Pooled)
            RunGptEncoder(long[] phonemeIds, long[] promptCodes, float[,] bertFeature,
                CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
        {
            if (_gptEncoderBackend == null) throw new InvalidOperationException("GPT Encoder 模型未加载");
            int cacheSeq = _kvCacheShape.Length >= 3 ? _kvCacheShape[2] : 1024;
            var pool = _kvCachePool;
            if (pool != null && phonemeIds.Length + promptCodes.Length <= cacheSeq)
            {
                float[] kDest = pool.Rent();
                float[] vDest = pool.Rent();
                try
                {
                    var enc = _gptEncoderBackend.Encode(phonemeIds, promptCodes, Flatten(bertFeature), kDest, vDest, cancellationToken, priority);
                    bool pooled = ReferenceEquals(enc.KCache, kDest) && ReferenceEquals(enc.VCache, vDest);
                    if (!pooled)
                    {
                        if (!ReferenceEquals(enc.KCache, kDest)) pool.Return(kDest);
                        if (!ReferenceEquals(enc.VCache, vDest)) pool.Return(vDest);
                    }
                    return (enc.TopkValues, enc.TopkIndices, enc.Logits, enc.KCache, enc.VCache, enc.XLen, enc.YLen, pooled);
                }
                catch
                {
                    pool.Return(kDest);
                    pool.Return(vDest);
                    throw;
                }
            }
            var unpooled = _gptEncoderBackend.Encode(phonemeIds, promptCodes, Flatten(bertFeature), null, null, cancellationToken, priority);
            return (unpooled.TopkValues, unpooled.TopkIndices, unpooled.Logits, unpooled.KCache, unpooled.VCache, unpooled.XLen, unpooled.YLen, false);
        }

        public float[] ExtractBERT(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
        {
            if (_bertBackend == null) throw new InvalidOperationException("BERT 模型未加载");
            var nativeHidden = _bertBackend.Encode(inputIds, attentionMask, tokenTypeIds);
            DebugLog($"BERT 输出形状（native）: [1, {inputIds.Length}, {nativeHidden.Length / Math.Max(1, inputIds.Length)}]");
            return nativeHidden;
        }

        // ============================================================
        // 计算 FBank 特征 (Kaldi 风格 80-bin)
        // ============================================================
        /// <summary>
        /// 计算 Kaldi 风格的 FBank 特征，用于 SV 模型
        /// </summary>
        /// <param name="audio16k">16kHz 单声道音频</param>
        /// <returns>FBank 特征 [T, 80]</returns>
        public float[,] ComputeFBank(float[] audio16k)
        {
            // FBank 参数 (Kaldi 默认值)
            const int sampleRate = 16000;
            const int numMelBins = 80;
            const float frameLengthMs = 25.0f;
            const float frameShiftMs = 10.0f;
            const int nFft = 512;

            int frameLength = (int)(sampleRate * frameLengthMs / 1000);  // 400
            int frameShift = (int)(sampleRate * frameShiftMs / 1000);    // 160
            int numFrames = (audio16k.Length - frameLength) / frameShift + 1;

            if (numFrames <= 0)
            {
                return new float[1, numMelBins];  // 音频太短
            }

            var fbank = new float[numFrames, numMelBins];

            // 简化实现：使用基本的 FFT 和 Mel 滤波器
            // 实际应用中应使用与 Python Kaldi 一致的实现
            var melFilters = CreateMelFilterBank(nFft / 2 + 1, numMelBins, sampleRate, 20, sampleRate / 2);
            var window = CreateHannWindow(frameLength);

            for (int frame = 0; frame < numFrames; frame++)
            {
                int offset = frame * frameShift;

                // 加窗
                var windowed = new double[nFft];
                for (int i = 0; i < frameLength && offset + i < audio16k.Length; i++)
                {
                    windowed[i] = audio16k[offset + i] * window[i];
                }

                // FFT (简化版本 - 使用 MathNet 或其他库效果更好)
                var spectrum = ComputePowerSpectrum(windowed);

                // Mel 滤波器组
                for (int mel = 0; mel < numMelBins; mel++)
                {
                    double sum = 0;
                    for (int k = 0; k < spectrum.Length; k++)
                    {
                        sum += spectrum[k] * melFilters[mel, k];
                    }
                    fbank[frame, mel] = (float)Math.Log(Math.Max(sum, 1e-10));
                }
            }

            DebugLog($"FBank 特征: [{numFrames}, {numMelBins}]");
            return fbank;
        }

        // 创建 Hann 窗函数
        private static double[] CreateHannWindow(int length)
        {
            var window = new double[length];
            for (int i = 0; i < length; i++)
            {
                window[i] = 0.5 * (1 - Math.Cos(2 * Math.PI * i / (length - 1)));
            }
            return window;
        }

        // 创建 Mel 滤波器组
        private static double[,] CreateMelFilterBank(int numFftBins, int numMelBins, int sampleRate, double lowFreq, double highFreq)
        {
            var filters = new double[numMelBins, numFftBins];

            // Hz to Mel
            Func<double, double> hzToMel = hz => 1127.0 * Math.Log(1 + hz / 700.0);
            Func<double, double> melToHz = mel => 700.0 * (Math.Exp(mel / 1127.0) - 1);

            double melLow = hzToMel(lowFreq);
            double melHigh = hzToMel(highFreq);
            double melStep = (melHigh - melLow) / (numMelBins + 1);

            var melPoints = new double[numMelBins + 2];
            for (int i = 0; i < melPoints.Length; i++)
            {
                melPoints[i] = melLow + i * melStep;
            }

            var hzPoints = melPoints.Select(m => melToHz(m)).ToArray();
            var binPoints = hzPoints.Select(hz => (int)Math.Floor((numFftBins - 1) * 2 * hz / sampleRate)).ToArray();

            for (int m = 0; m < numMelBins; m++)
            {
                int left = binPoints[m];
                int center = binPoints[m + 1];
                int right = binPoints[m + 2];

                for (int k = left; k <= center && k < numFftBins; k++)
                {
                    if (center != left)
                        filters[m, k] = (double)(k - left) / (center - left);
                }
                for (int k = center; k <= right && k < numFftBins; k++)
                {
                    if (right != center)
                        filters[m, k] = (double)(right - k) / (right - center);
                }
            }

            return filters;
        }

        // 计算功率谱 (简化版 FFT)
        private static double[] ComputePowerSpectrum(double[] signal)
        {
            int n = signal.Length;
            int halfN = n / 2 + 1;
            var spectrum = new double[halfN];

            // 简化 DFT (实际应用应使用 FFT 库)
            for (int k = 0; k < halfN; k++)
            {
                double realSum = 0, imagSum = 0;
                for (int t = 0; t < n; t++)
                {
                    double angle = -2 * Math.PI * k * t / n;
                    realSum += signal[t] * Math.Cos(angle);
                    imagSum += signal[t] * Math.Sin(angle);
                }
                spectrum[k] = (realSum * realSum + imagSum * imagSum) / n;
            }

            return spectrum;
        }

        // ============================================================
        // 说话人嵌入提取 (SV / ERes2NetV2)
        // ============================================================
        /// <summary>
        /// 从 16kHz 音频提取说话人嵌入 (20480 维)
        /// 仅适用于 V2ProPlus 模型
        /// </summary>
        public float[]? ExtractSpeakerEmbedding(float[] audio16k)
        {
            // V2 引擎已移除 ONNX Runtime 路径（sv.onnx）；V2ProPlus 的说话人嵌入由
            // 模型目录下的 sv_emb.npy 提供（TtsEngineV2.PrepareReference 会强制校验）。
            DebugLog("sv.onnx 推理路径已移除，请提供模型目录下的 sv_emb.npy");
            return null;
        }

        // ============================================================
        // Top-K / Repetition Penalty / Top-P 采样
        // ============================================================
        internal readonly record struct TopKSamplingInfo(
            float Top1Probability,
            float NormalizedEntropy,
            bool EosInTopK,
            int EosRank);

        internal long SampleTopK(
            float[] topkValues,
            long[] topkIndices,
            float temperature = 1.0f,
            int topK = 15,
            IReadOnlyList<long>? previousTokens = null,
            float repetitionPenalty = 1.0f,
            float[]? fullLogits = null,
            float topP = 1.0f)
            => SampleTopK(topkValues, topkIndices, temperature, topK, out _, previousTokens, repetitionPenalty, fullLogits, topP);

        internal long SampleTopK(
            float[] topkValues,
            long[] topkIndices,
            float temperature,
            int topK,
            out TopKSamplingInfo info,
            IReadOnlyList<long>? previousTokens = null,
            float repetitionPenalty = 1.0f,
            float[]? fullLogits = null,
            float topP = 1.0f)
        {
            const int eosToken = 1024;
            bool wantPenalty = float.IsFinite(repetitionPenalty) && repetitionPenalty > 1.0f
                && previousTokens != null && previousTokens.Count > 0;
            bool applyTopP = float.IsFinite(topP) && topP > 0f && topP < 1.0f;

            Span<bool> penalized = stackalloc bool[eosToken];
            bool hasPenalized = false;
            if (wantPenalty)
            {
                for (int i = 0; i < previousTokens!.Count; i++)
                {
                    long tok = previousTokens[i];
                    // 仅惩罚语义 token [0, 1024)，绝不惩罚 EOS_TOKEN (1024)
                    if ((ulong)tok < (ulong)eosToken)
                    {
                        penalized[(int)tok] = true;
                        hasPenalized = true;
                    }
                }
            }

            // 快速无操作路径：未触发重复惩罚且未启用 Top-P 时，严格保持原有 Top-K 采样行为（同随机种子逐位一致）
            if (!hasPenalized && !applyTopP)
            {
                int available = Math.Min(topkValues.Length, topkIndices.Length);
                if (available == 0)
                {
                    if (fullLogits == null || fullLogits.Length == 0)
                    {
                        info = new TopKSamplingInfo(1f, 0f, false, -1);
                        return eosToken;
                    }
                }
                else
                {
                    int k = topK > 0 ? Math.Clamp(topK, 1, available) : available;
                    int eosRank = -1;
                    for (int i = 0; i < available; i++)
                    {
                        if (topkIndices[i] >= eosToken)
                        {
                            eosRank = i;
                            break;
                        }
                    }

                    if (k == 1 || temperature <= 0f)
                    {
                        info = new TopKSamplingInfo(1f, 0f, eosRank >= 0, eosRank);
                        return topkIndices[0];
                    }

                    // 应用温度
                    if (Math.Abs(temperature - 1.0f) > 0.001f)
                    {
                        for (int i = 0; i < k; i++)
                        {
                            topkValues[i] /= temperature;
                        }
                    }

                    // Softmax (仅在 0..k-1 范围内求 maxVal，避免被截断的候选影响缩放)
                    float maxVal = topkValues[0];
                    for (int i = 1; i < k; i++)
                    {
                        if (topkValues[i] > maxVal)
                        {
                            maxVal = topkValues[i];
                        }
                    }

                    float sum = 0;
                    for (int i = 0; i < k; i++)
                    {
                        topkValues[i] = MathF.Exp(topkValues[i] - maxVal);
                        sum += topkValues[i];
                    }
                    float top1 = 0f;
                    float entropy = 0f;
                    for (int i = 0; i < k; i++)
                    {
                        topkValues[i] /= sum;
                        float p = topkValues[i];
                        if (p > top1) top1 = p;
                        if (p > 0f) entropy -= p * MathF.Log(p);
                    }
                    float normalizedEntropy = k > 1 ? Math.Clamp(entropy / MathF.Log(k), 0f, 1f) : 0f;
                    info = new TopKSamplingInfo(top1, normalizedEntropy, eosRank >= 0 && eosRank < k, eosRank);

                    // 采样
                    float r = (float)_random.NextDouble();
                    float cumulative = 0;
                    for (int i = 0; i < k; i++)
                    {
                        cumulative += topkValues[i];
                        if (r <= cumulative)
                        {
                            return topkIndices[i];
                        }
                    }

                    return topkIndices[k - 1];
                }
            }

            // 完整词表 logits 路径：在全词表（1025）上先应用符号感知重复惩罚，再选取 Top-K
            if (fullLogits != null && fullLogits.Length > 0)
            {
                int vocab = fullLogits.Length;
                Span<float> work = vocab <= 1025 ? stackalloc float[vocab] : new float[vocab];
                fullLogits.AsSpan().CopyTo(work);

                if (hasPenalized)
                {
                    int penLimit = Math.Min(eosToken, vocab);
                    for (int id = 0; id < penLimit; id++)
                    {
                        if (penalized[id])
                        {
                            float v = work[id];
                            work[id] = v < 0f ? v * repetitionPenalty : v / repetitionPenalty;
                        }
                    }
                }

                int k = topK > 0 ? Math.Clamp(topK, 1, vocab) : vocab;
                int eosRank = -1;
                if (eosToken < vocab)
                {
                    float eosVal = work[eosToken];
                    int rank = 0;
                    for (int j = 0; j < vocab; j++)
                    {
                        if (j == eosToken) continue;
                        float v = work[j];
                        if (v > eosVal || (v == eosVal && j < eosToken))
                            rank++;
                    }
                    eosRank = rank;
                }

                if (k == 1 || temperature <= 0f)
                {
                    float best = float.NegativeInfinity;
                    int bestIdx = -1;
                    for (int j = 0; j < vocab; j++)
                    {
                        float v = work[j];
                        if (bestIdx < 0 || v > best)
                        {
                            best = v;
                            bestIdx = j;
                        }
                    }
                    info = new TopKSamplingInfo(1f, 0f, eosRank >= 0 && eosRank < k, eosRank);
                    return bestIdx >= 0 ? bestIdx : eosToken;
                }

                Span<float> selVals = k <= 64 ? stackalloc float[k] : new float[k];
                Span<long> selIdxs = k <= 64 ? stackalloc long[k] : new long[k];
                Span<bool> used = vocab <= 1025 ? stackalloc bool[vocab] : new bool[vocab];
                for (int i = 0; i < k; i++)
                {
                    float best = float.NegativeInfinity;
                    int bestIdx = -1;
                    for (int j = 0; j < vocab; j++)
                    {
                        if (used[j]) continue;
                        float v = work[j];
                        if (bestIdx < 0 || v > best)
                        {
                            best = v;
                            bestIdx = j;
                        }
                    }
                    if (bestIdx < 0)
                    {
                        k = i;
                        break;
                    }
                    used[bestIdx] = true;
                    selVals[i] = best;
                    selIdxs[i] = bestIdx;
                }

                if (k == 0)
                {
                    info = new TopKSamplingInfo(1f, 0f, false, -1);
                    return eosToken;
                }

                return SampleFromSortedTopK(selVals, selIdxs, k, temperature, topP, eosRank, out info);
            }

            // 回退路径（自定义/Mock 后端未返回 fullLogits）：对返回的 Top-50 切片做惩罚并重排
            {
                int available = Math.Min(topkValues.Length, topkIndices.Length);
                if (available == 0)
                {
                    info = new TopKSamplingInfo(1f, 0f, false, -1);
                    return eosToken;
                }

                Span<float> workVals = available <= 64 ? stackalloc float[available] : new float[available];
                Span<long> workIdxs = available <= 64 ? stackalloc long[available] : new long[available];
                topkValues.AsSpan(0, available).CopyTo(workVals);
                topkIndices.AsSpan(0, available).CopyTo(workIdxs);

                if (hasPenalized)
                {
                    for (int i = 0; i < available; i++)
                    {
                        long id = workIdxs[i];
                        if ((ulong)id < (ulong)eosToken && penalized[(int)id])
                        {
                            float v = workVals[i];
                            workVals[i] = v < 0f ? v * repetitionPenalty : v / repetitionPenalty;
                        }
                    }

                    // 稳定插入排序（降序），保持同分时的原有顺序
                    for (int i = 1; i < available; i++)
                    {
                        float keyVal = workVals[i];
                        long keyIdx = workIdxs[i];
                        int j = i - 1;
                        while (j >= 0 && workVals[j] < keyVal)
                        {
                            workVals[j + 1] = workVals[j];
                            workIdxs[j + 1] = workIdxs[j];
                            j--;
                        }
                        workVals[j + 1] = keyVal;
                        workIdxs[j + 1] = keyIdx;
                    }
                }

                int k = topK > 0 ? Math.Clamp(topK, 1, available) : available;
                int eosRank = -1;
                for (int i = 0; i < available; i++)
                {
                    if (workIdxs[i] >= eosToken)
                    {
                        eosRank = i;
                        break;
                    }
                }

                if (k == 1 || temperature <= 0f)
                {
                    info = new TopKSamplingInfo(1f, 0f, eosRank >= 0, eosRank);
                    return workIdxs[0];
                }

                return SampleFromSortedTopK(workVals, workIdxs, k, temperature, topP, eosRank, out info);
            }
        }

        private long SampleFromSortedTopK(Span<float> values, Span<long> indices, int k, float temperature, float topP, int eosRank, out TopKSamplingInfo info)
        {
            if (Math.Abs(temperature - 1.0f) > 0.001f)
            {
                for (int i = 0; i < k; i++)
                {
                    values[i] /= temperature;
                }
            }

            float maxVal = values[0];
            for (int i = 1; i < k; i++)
            {
                if (values[i] > maxVal)
                {
                    maxVal = values[i];
                }
            }

            float sum = 0f;
            for (int i = 0; i < k; i++)
            {
                values[i] = MathF.Exp(values[i] - maxVal);
                sum += values[i];
            }
            float top1 = 0f;
            float entropy = 0f;
            for (int i = 0; i < k; i++)
            {
                values[i] /= sum;
                float p = values[i];
                if (p > top1) top1 = p;
                if (p > 0f) entropy -= p * MathF.Log(p);
            }
            float normalizedEntropy = k > 1 ? Math.Clamp(entropy / MathF.Log(k), 0f, 1f) : 0f;
            info = new TopKSamplingInfo(top1, normalizedEntropy, eosRank >= 0 && eosRank < k, eosRank);

            int sampleCount = k;
            float sampleScale = 1.0f;
            if (float.IsFinite(topP) && topP > 0f && topP < 1.0f)
            {
                float cum = 0f;
                sampleCount = 0;
                for (int i = 0; i < k; i++)
                {
                    cum += values[i];
                    sampleCount = i + 1;
                    if (cum >= topP)
                    {
                        break;
                    }
                }
                sampleScale = cum;
            }

            float r = (float)_random.NextDouble() * sampleScale;
            float cumulative = 0f;
            for (int i = 0; i < sampleCount; i++)
            {
                cumulative += values[i];
                if (r <= cumulative)
                {
                    return indices[i];
                }
            }

            return indices[sampleCount - 1];
        }

        /// <summary>在 SampleTopK 之前对 EOS 候选做温和偏置，避免超长/复读时一直不触发 EOS。</summary>
        private static void ApplySoftEosNudge(float[] topkValues, long[] topkIndices, int generatedCount, int minExpectedTokens, int softMaxTokens, float[]? fullLogits = null)
        {
            if (generatedCount < minExpectedTokens || generatedCount < softMaxTokens) return;
            int eosIndex = -1;
            int available = Math.Min(topkValues.Length, topkIndices.Length);
            for (int i = 0; i < available; i++)
            {
                if (topkIndices[i] >= 1024)
                {
                    eosIndex = i;
                    break;
                }
            }
            if (eosIndex < 0) return;
            float bias = MathF.Min(5.0f, 0.1f * (generatedCount - softMaxTokens + 1));
            topkValues[eosIndex] += bias;
            if (fullLogits != null && fullLogits.Length > 1024)
                fullLogits[1024] += bias;
        }

        // ============================================================
        // 流式推理 (生成器模式)
        // ============================================================
        internal const int DefaultSovitsFirstChunk = 24;

        internal static int ResolveSovitsFirstChunk(int chunkSize, string? envOverride = null)
        {
            if (int.TryParse(envOverride, out int sfc) && sfc > 0)
                return Math.Min(sfc, chunkSize);
            // Keep the historical full-chunk first window by default; shortening to 16 without
            // a CER/listening regression gate was not proven safe for the opening phrase.
            return chunkSize;
        }
        /// <summary>
        /// 流式推理：生成音频块
        /// </summary>
        /// <param name="phonemeIds">音素 ID 序列</param>
        /// <param name="bertFeature">BERT 特征 [1024, T]</param>
        /// <param name="promptCodes">参考音频的 VQ codes</param>
        /// <param name="referSpec">参考音频的频谱</param>
        /// <param name="svEmb">说话人嵌入 (V2ProPlus 需要)</param>
        /// <param name="topK">Top-K 采样</param>
        /// <param name="temperature">采样温度</param>
        /// <param name="noiseScale">噪声系数</param>
        /// <param name="speed">语速 (0.5-2.0)</param>
        /// <param name="chunkSize">每多少 token 输出一次</param>
        /// <param name="onAudioChunk">音频块回调</param>
        public async IAsyncEnumerable<float[]> InferStream(
            long[] refPhonemeIds, float[,] refBertFeature,
            long[] phonemeIds, float[,] bertFeature,
            long[] promptCodes, float[,] referSpec, float[]? svEmb,
            PhoneLanguage[]? languageTags = null, TtsOptions? options = null,
            int topK = 15, float temperature = 1.0f, float noiseScale = 0.35f,
            float speed = 1.0f, int chunkSize = 24,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default,
            V5PromptState? v5Prompt = null,
            float? repetitionPenalty = null,
            float? topP = null)
        {
            cancellationToken.ThrowIfCancellationRequested();
            SemanticTokenResampler.ValidateSpeed(speed);
            options = ApplyConfig(options);
            float effRepetitionPenalty = repetitionPenalty ?? options.RepetitionPenalty;
            float effTopP = topP ?? options.TopP;
            var v5PromptState = v5Prompt ?? _v5PromptState;
            if (_gptEncoderBackend == null || _gptStepBackend == null || (!_isV5 && _sovitsBackend == null))
                throw new InvalidOperationException("模型未加载");
            if (_isV5 && (_v5CfmStepBackend == null || _v5VocoderBackend == null ||
                          _v5EncpBackend == null || _v5FrontendBackend == null || _cfmCondBackend == null))
                throw new InvalidOperationException("V5 子图未完整加载");

            var sw = Stopwatch.StartNew();

            // 拼接参考和目标词 ID (用于 SoVITS)
            var generatedTokens = new List<long>();
            var validTokens = new List<long>();
            const long EOS_TOKEN = 1024;

            // ========== 1. GPT Encoder ==========
            DebugLog("运行 GPT Encoder...");

            // 拼接参考和目标音素 (Python: phones1 + phones2)
            var allPhonemeIds = refPhonemeIds.Concat(phonemeIds).ToArray();

            // 拼接参考和目标 BERT 特征 (Python: concatenate([bert1, bert2], axis=1))
            int bertDim = bertFeature.GetLength(0);  // 1024
            int refBertLen = refBertFeature.GetLength(1);
            int targetBertLen = bertFeature.GetLength(1);
            int totalBertLen = refBertLen + targetBertLen;

            var allBertFeature = new float[bertDim, totalBertLen];
            // 复制参考 BERT
            for (int d = 0; d < bertDim; d++)
                for (int t = 0; t < refBertLen; t++)
                    allBertFeature[d, t] = refBertFeature[d, t];
            // 复制目标 BERT
            for (int d = 0; d < bertDim; d++)
                for (int t = 0; t < targetBertLen; t++)
                    allBertFeature[d, refBertLen + t] = bertFeature[d, t];

            DebugLog($"音素拼接: ref={refPhonemeIds.Length} + target={phonemeIds.Length} = {allPhonemeIds.Length}");
            DebugLog($"BERT 拼接: ref={refBertLen} + target={targetBertLen} = {totalBertLen}");
            int textLen = allPhonemeIds.Length;
            int promptLen = promptCodes.Length;

            float[] topkValues, kCache, vCache;
            float[]? encoderLogits;
            long[] topkIndices, xLen, yLen;
            bool kvPooled;

            long encT0 = Stopwatch.GetTimestamp();
            (topkValues, topkIndices, encoderLogits, kCache, vCache, xLen, yLen, kvPooled) = RunGptEncoder(
                allPhonemeIds, promptCodes, allBertFeature, cancellationToken, BatchPriority.High);
            Stats.GptEncoderMs += Stopwatch.GetElapsedTime(encT0).TotalMilliseconds;

            DebugLog($"GPT Encoder 完成，耗时: {sw.ElapsedMilliseconds}ms");

            bool kvBuffersOwned = kvPooled;
            bool success = false;
            try
            {
                // ========== 2. GPT Step Loop with Retry ==========
                int minExpectedTokens = CalculateMinExpectedTokens(phonemeIds, languageTags, options);
                var quality = _config?.Inference ?? new TTSConfig.InferenceConfig();
                bool qualityGuards = quality.EnableQualityGuards;
                int qualityMaxIdentical = quality.QualityGuardMaxIdenticalTokens;
                int qualityAutoRetries = qualityGuards && quality.QualityGuardAutoRetry
                    ? Math.Clamp(quality.QualityGuardMaxRetries, 0, 5)
                    : 0;
                // V5 使用窗口流式合成：音频一旦产出就无法回退，所以不做整句重试
                // v2ProPlus 原生 SoVITS 流式同理：一旦吐出音频块就不能整句重试；
                // 但开启质量门禁自动重试时，在首块音频吐出前允许丢弃本次尝试并重采。
                // 变速通过增量语义 token 重采样在原生流式路径内完成，不再退化到旧的非 native 整前缀重算路径。
                bool useNativeSovitsStream = !_isV5 && _sovitsBackend != null;
                bool useV5NativeStream = _isV5;
                int maxRetries = useNativeSovitsStream && !useV5NativeStream && qualityAutoRetries > 0
                    ? qualityAutoRetries + 1
                    : ((useV5NativeStream || useNativeSovitsStream) ? 1 : options.MaxRetries!.Value);
                int retryCount = 0;
                bool emittedAnyAudio = false;
                // 旧的非 native 流式重试会修改 kCache/vCache；在允许重试时保留一份原始快照。
                float[]? pristineKCache = maxRetries > 1 ? (float[])kCache.Clone() : null;
                float[]? pristineVCache = maxRetries > 1 ? (float[])vCache.Clone() : null;

                float[]? flatReferSpec = null;
                if (useNativeSovitsStream)
                {
                    int specDim = referSpec.GetLength(0);
                    int specLen = referSpec.GetLength(1);
                    flatReferSpec = new float[checked(specDim * specLen)];
                    Buffer.BlockCopy(referSpec, 0, flatReferSpec, 0, flatReferSpec.Length * sizeof(float));
                }

                V5StreamingSynthesizer? v5Stream = null;
                bool streamPipeline = _config?.StreamPipeline ?? true;
                if (useV5NativeStream)
                {
                    v5Stream = CreateV5Streaming(phonemeIds, new V5StreamOptions
                    {
                        CoreFrames = options.V5StreamCoreFrames,
                        MaxCoreFrames = options.V5StreamCoreFramesMax,
                        V5StreamReferenceFrames = options.V5StreamReferenceFrames,
                        SampleSteps = options.SampleSteps,
                        CfgRate = options.CfgRate,
                        Speed = speed
                    }, v5PromptState);
                    DebugLog($"[V5] 窗口流式: ref={v5Stream.EffectiveReferenceFrames} core={v5Stream.EffectiveCoreFrames} max_core={v5Stream.EffectiveMaxCoreFrames} " +
                             $"future={_v5Config.StreamLookaheadFrames} overlap={_v5Config.StreamOverlapFrames} " +
                             $"first_holdback={v5Stream.EffectiveFirstWindowHoldbackFrames} holdback={v5Stream.EffectiveHoldbackFrames}，首块需 ~{v5Stream.MinimumTokensForFirstBlock} 个语义 token");

                    // 使用有界 Channel<float[]> 解耦 V5 异步声学窗口产出与 AR gpt_step 循环：
                    // - Vulkan 启用管线时从 step 0 即进入生产者-消费者通道，Window 1 PushAsync 完成后直接写入通道，
                    //   消费者可立即 yield 首块音频，无需等待正在执行的 gpt_step 返回。
                    // - 纯 CPU 启用管线时，Window 1 在调用线程同步满线程解码并直接 yield（零线程切换开销），
                    //   随后将剩余 AR 步与 Window 2+ 移交至有界通道生产者异步重叠。
                    // - 无论哪条路径，生产者侧都严格维持 V5StreamingSynthesizer.Push 单飞（游标与历史 mel 非线程安全）。
                    int stepThreads = _gptStepBackend?.StepThreads
                        ?? (int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_GPT_STEP_THREADS"), out int gst) && gst > 0 ? gst : 8);
                    int v5OverlapThreads = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_V5_OVERLAP_THREADS"), out int v5t) && v5t >= 0
                        ? v5t
                        : Math.Max(1, Environment.ProcessorCount - stepThreads);

                    long currentToken = SampleTopK((float[])topkValues.Clone(), topkIndices, temperature, topK, validTokens, effRepetitionPenalty, encoderLogits, effTopP);
                    int maxSteps = GetMaxArSteps((int)xLen[0], (int)yLen[0]);
                    int softMaxTokens = Math.Max(150, (int)(minExpectedTokens * 3.8));
                    int hardMaxTokens = Math.Min(maxSteps, Math.Max(250, (int)(minExpectedTokens * 5.5)));
                    SemanticTokenGuard? tokenGuard = null;
                    if (qualityGuards)
                    {
                        int stopRun = qualityMaxIdentical > 0 ? qualityMaxIdentical : int.MaxValue;
                        int warnRun = Math.Min(SemanticTokenGuard.DefaultIdenticalRunWarn, stopRun);
                        tokenGuard = new SemanticTokenGuard(identicalRunWarn: warnRun, identicalRunStop: stopRun);
                    }
                    bool qualityStopRequested = false;
                    string? qualityStopReason = null;
                    int lowEntropyStreak = 0;
                    if (currentToken < EOS_TOKEN && tokenGuard != null)
                    {
                        var initialDecision = tokenGuard.Observe(currentToken);
                        if (initialDecision.Stop)
                        {
                            qualityStopRequested = true;
                            qualityStopReason = initialDecision.Reason.ToString();
                        }
                    }
                    generatedTokens.Add(currentToken);
                    if (currentToken < EOS_TOKEN) validTokens.Add(currentToken);

                    bool AdvanceV5ArStep(GptStepCache cache, int step, CancellationToken ct, out bool isEos)
                    {
                        ct.ThrowIfCancellationRequested();
                        var (topkValuesNext, topkIndicesNext, logitsNext) = cache.Step(currentToken, xLen, yLen, step, ct, BatchPriority.High);

                        if (qualityGuards)
                            ApplySoftEosNudge(topkValuesNext, topkIndicesNext, generatedTokens.Count, minExpectedTokens, softMaxTokens, logitsNext);
                        currentToken = SampleTopK(topkValuesNext, topkIndicesNext, temperature, topK, out var samplingInfo, validTokens, effRepetitionPenalty, logitsNext, effTopP);
                        if (qualityGuards && currentToken < EOS_TOKEN)
                        {
                            bool eosNear = samplingInfo.EosRank >= 0 && samplingInfo.EosRank < 5;
                            bool lowEntropy = samplingInfo.NormalizedEntropy < 0.15f || samplingInfo.Top1Probability > 0.97f;
                            if (generatedTokens.Count >= softMaxTokens && lowEntropy && !eosNear)
                                lowEntropyStreak++;
                            else
                                lowEntropyStreak = 0;

                            if (tokenGuard != null)
                            {
                                var decision = tokenGuard.Observe(currentToken);
                                if (decision.Warn && !decision.Stop)
                                    DebugLog($"[V2] ⚠️ 质量守护告警: {decision.Reason} run={decision.RunLength}");
                                if (decision.Stop)
                                {
                                    qualityStopRequested = true;
                                    qualityStopReason = decision.Reason.ToString();
                                }
                            }
                            if (!qualityStopRequested && lowEntropyStreak >= 50)
                            {
                                qualityStopRequested = true;
                                qualityStopReason = "LowEntropyNoEos";
                            }
                            if (!qualityStopRequested && generatedTokens.Count + 1 >= hardMaxTokens)
                            {
                                qualityStopRequested = true;
                                qualityStopReason = "LengthBudgetExceeded";
                            }
                        }
                        if (qualityStopRequested)
                        {
                            Console.WriteLine($"[V2] ⚠️ 质量门禁早停: reason={qualityStopReason}, step={step}, tokens={generatedTokens.Count}, maxSteps={maxSteps}");
                            isEos = false;
                            return false;
                        }
                        generatedTokens.Add(currentToken);
                        if (currentToken < EOS_TOKEN) validTokens.Add(currentToken);
                        isEos = currentToken >= EOS_TOKEN;
                        return true;
                    }

                    GptStepCache? gptKvCache = null;
                    try
                    {
                        bool arFinished = currentToken >= EOS_TOKEN || qualityStopRequested;
                        int nextStep = 0;

                        if (!arFinished)
                        {
                            gptKvCache = new GptStepCache(this, kCache, vCache, topkValues.Length, ownsBuffers: kvBuffersOwned);
                            kvBuffersOwned = false;

                            bool useChannelImmediately = streamPipeline && HasActiveVulkanV5AcousticModules;
                            if (!useChannelImmediately)
                            {
                                // 非管线模式全同步执行；纯 CPU 管线模式先在调用线程同步满线程完成 Window 1，再移交异步通道。
                                for (int step = 0; step < maxSteps; step++)
                                {
                                    nextStep = step + 1;
                                    if (!AdvanceV5ArStep(gptKvCache, step, cancellationToken, out bool isEOS))
                                    {
                                        arFinished = true;
                                        break;
                                    }

                                    if (validTokens.Count > 0 && validTokens.Count >= v5Stream.TokensNeededToEmit)
                                    {
                                        var tokensForVocoder = validTokens.ToArray();
                                        IReadOnlyList<float[]> blocks;
                                        using (gptKvCache.PauseSession(resumeOnDispose: !isEOS))
                                        {
                                            blocks = v5Stream.Push(tokensForVocoder, isEOS, cancellationToken);
                                        }
                                        foreach (var block in blocks)
                                        {
                                            if (block.Length > 0)
                                            {
                                                emittedAnyAudio = true;
                                                yield return block;
                                            }
                                        }
                                    }

                                    if (isEOS)
                                    {
                                        arFinished = true;
                                        break;
                                    }

                                    if (streamPipeline && v5Stream.Cursor > 0)
                                    {
                                        // CPU Window 1 已在调用线程同步吐出，后续窗口移交至有界通道生产者异步重叠。
                                        break;
                                    }
                                }

                                if (nextStep >= maxSteps)
                                    arFinished = true;
                            }
                        }

                        if (arFinished)
                        {
                            gptKvCache?.Dispose();
                            gptKvCache = null;

                            if (generatedTokens.Count >= maxSteps && !generatedTokens.Any(t => t >= 1024))
                            {
                                Console.WriteLine($"[V2] ⚠️ 语义 token 达到 KV Cache 上限 {maxSteps}" +
                                                  $"（cache={GetKvCacheShape()[2]}），文本可能被截断；" +
                                                  "可用更大的 cache_len 或拆分文本。");
                            }

                            if (validTokens.Count > 0)
                            {
                                var tailTokens = validTokens.ToArray();
                                foreach (var block in v5Stream.Push(tailTokens, true, cancellationToken))
                                {
                                    if (block.Length > 0)
                                    {
                                        emittedAnyAudio = true;
                                        yield return block;
                                    }
                                }
                            }

                            DebugLog($"[V5] 流式完成: {generatedTokens.Count} tokens, " +
                                     $"{v5Stream.Cursor} 声学帧, {v5Stream.EmittedSamples} 采样");
                            if (DebugMode)
                                DebugLog($"[V5] 流式占比: {Stats.Summary} | " +
                                         $"overlap_wait={Stats.StreamOverlapWaitMs:F0}ms/{Stats.StreamOverlapWindows} 窗口");
                            if (generatedTokens.Count < minExpectedTokens && DebugMode)
                                DebugLog($"[InferStream] V5 token 数 {generatedTokens.Count} < 预期 {minExpectedTokens}（流式不做重试）");
                            success = true;
                        }
                        else
                        {
                            var v5Channel = Channel.CreateBounded<float[]>(new BoundedChannelOptions(16)
                            {
                                SingleReader = true,
                                SingleWriter = false,
                                FullMode = BoundedChannelFullMode.Wait
                            });
                            using var producerCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                            var producerToken = producerCts.Token;
                            var handedOffCache = gptKvCache!;
                            gptKvCache = null;
                            int producerStartStep = nextStep;

                            Task producerTask = Task.Factory.StartNew(async () =>
                            {
                                GptStepCache? localCache = handedOffCache;
                                Task? pendingWindow = null;
                                Exception? producerError = null;
                                try
                                {
                                    async Task RunAndEmitWindowAsync(long[] tokensSnapshot, bool finishedFlag, int overlapMaxThreads)
                                    {
                                        var blocks = await v5Stream.PushAsync(tokensSnapshot, finishedFlag, overlapMaxThreads, producerToken).ConfigureAwait(false);
                                        foreach (var block in blocks)
                                        {
                                            if (block.Length > 0)
                                                await v5Channel.Writer.WriteAsync(block, producerToken).ConfigureAwait(false);
                                        }
                                    }

                                    for (int step = producerStartStep; step < maxSteps; step++)
                                    {
                                        if (!AdvanceV5ArStep(localCache, step, producerToken, out bool isEOS))
                                            break;

                                        if (validTokens.Count > 0)
                                        {
                                            // 已完成的后台窗口已直接向通道吐出音频块；此处仅收口任务异常并释放单飞槽位。
                                            if (pendingWindow != null && pendingWindow.IsCompleted)
                                            {
                                                await pendingWindow.ConfigureAwait(false);
                                                pendingWindow = null;
                                            }

                                            // 上一个窗口还在跑时不要压新的（游标状态非线程安全）；
                                            // 也不要把“还凑不满一个窗口”的 Push 丢到后台，那是纯开销。
                                            if (pendingWindow == null && validTokens.Count >= v5Stream.TokensNeededToEmit)
                                            {
                                                var tokensForVocoder = validTokens.ToArray();
                                                bool vulkanV5Acoustic = HasActiveVulkanV5AcousticModules;
                                                bool allVulkanV5Acoustic = AllV5AcousticModulesUseVulkan;
                                                if (ShouldDispatchV5WindowAsync(streamPipeline, v5Stream.Cursor, vulkanV5Acoustic))
                                                {
                                                    // 仅当全部 V5 声学模块都在 GPU 上时才跳过 CPU BLAS 线程上限；混合 Vulkan/CPU
                                                    // fallback 仍有 CPU 模块参与，必须限流避免抢占 gpt_step 线程。
                                                    int overlapMaxThreads = ResolveV5OverlapMaxThreads(isEOS, v5OverlapThreads, allVulkanV5Acoustic);
                                                    pendingWindow = RunAndEmitWindowAsync(tokensForVocoder, isEOS, overlapMaxThreads);
                                                    Stats.StreamOverlapWindows++;
                                                }
                                                else
                                                {
                                                    IReadOnlyList<float[]> blocks;
                                                    using (localCache.PauseSession(resumeOnDispose: !isEOS))
                                                    {
                                                        blocks = v5Stream.Push(tokensForVocoder, isEOS, producerToken);
                                                    }
                                                    foreach (var block in blocks)
                                                    {
                                                        if (block.Length > 0)
                                                            await v5Channel.Writer.WriteAsync(block, producerToken).ConfigureAwait(false);
                                                    }
                                                }
                                            }
                                        }

                                        if (isEOS) break;
                                    }

                                    // 解码循环结束即注销活跃会话，避免同批其他请求在后续声学收尾期间空转等待
                                    localCache.Dispose();
                                    localCache = null;

                                    if (generatedTokens.Count >= maxSteps && !generatedTokens.Any(t => t >= 1024))
                                    {
                                        Console.WriteLine($"[V2] ⚠️ 语义 token 达到 KV Cache 上限 {maxSteps}" +
                                                          $"（cache={GetKvCacheShape()[2]}），文本可能被截断；" +
                                                          "可用更大的 cache_len 或拆分文本。");
                                    }

                                    // 先把在途窗口等回来（顺序不能乱），再冲出剩余声学帧
                                    if (pendingWindow != null)
                                    {
                                        await DrainOverlapTaskAsync(pendingWindow).ConfigureAwait(false);
                                        pendingWindow = null;
                                    }

                                    // EOS / 步数耗尽后把剩余声学帧冲出来（若已经在 Push 中冲完则为空操作）
                                    if (validTokens.Count > 0)
                                    {
                                        var tailTokens = validTokens.ToArray();
                                        foreach (var block in v5Stream.Push(tailTokens, true, producerToken))
                                        {
                                            if (block.Length > 0)
                                                await v5Channel.Writer.WriteAsync(block, producerToken).ConfigureAwait(false);
                                        }
                                    }

                                    DebugLog($"[V5] 流式完成: {generatedTokens.Count} tokens, " +
                                             $"{v5Stream.Cursor} 声学帧, {v5Stream.EmittedSamples} 采样");
                                    if (DebugMode)
                                        DebugLog($"[V5] 流式占比: {Stats.Summary} | " +
                                                 $"overlap_wait={Stats.StreamOverlapWaitMs:F0}ms/{Stats.StreamOverlapWindows} 窗口");
                                    if (generatedTokens.Count < minExpectedTokens && DebugMode)
                                        DebugLog($"[InferStream] V5 token 数 {generatedTokens.Count} < 预期 {minExpectedTokens}（流式不做重试）");
                                }
                                catch (Exception ex)
                                {
                                    producerError = ex;
                                }
                                finally
                                {
                                    if (pendingWindow != null)
                                    {
                                        // 后台声学窗口必须在本租约归还前结束，避免池引擎被下一请求复用时踩到旧状态。
                                        try { await pendingWindow.ConfigureAwait(false); } catch { }
                                        pendingWindow = null;
                                    }
                                    localCache?.Dispose();
                                    v5Channel.Writer.TryComplete(producerError);
                                }
                            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default).Unwrap();

                            try
                            {
                                await foreach (var block in v5Channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                                {
                                    cancellationToken.ThrowIfCancellationRequested();
                                    emittedAnyAudio = true;
                                    yield return block;
                                }
                                await producerTask.ConfigureAwait(false);
                                success = true;
                            }
                            finally
                            {
                                producerCts.Cancel();
                                try { await producerTask.ConfigureAwait(false); } catch { }
                            }
                        }
                    }
                    finally
                    {
                        gptKvCache?.Dispose();
                    }
                }
                else
                while (retryCount < maxRetries)
                {
                    retryCount++;
                    generatedTokens.Clear();
                    validTokens.Clear();
                    GptStepCache? gptKvCache = null;
                    IVitsStream? sovitsStream = null;
                    Task<(float[] Audio, double Ms)>? pendingSovits = null;
                    try
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        if (DebugMode) DebugLog($"[V2 Stream] Retry {retryCount}/{maxRetries}, clearing previous audio...");

                        if (useNativeSovitsStream)
                        {
                            sovitsStream = _sovitsBackend!.CreateStream(
                                phonemeIds, flatReferSpec!, referSpec.GetLength(1), svEmb, noiseScale,
                                cancellationToken, BatchPriority.High);
                        }
                        SemanticTokenResampler? sovitsResampler = useNativeSovitsStream && !SemanticTokenResampler.IsUnitSpeed(speed)
                            ? new SemanticTokenResampler(speed)
                            : null;
                        List<long>? sovitsResampledTokens = sovitsResampler != null ? new List<long>() : null;
                        int sovitsFedRawTokens = 0;
                        int sovitsEmittedTokens = 0;
                        bool sovitsFinalized = false;
                        int sovitsOverlapThreads = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_V2_SOVITS_THREADS"), out int svt) && svt >= 0
                            ? svt
                            : (Environment.ProcessorCount > 10 ? Environment.ProcessorCount - 8 : Math.Max(1, Environment.ProcessorCount / 2));
                        int stepThreads = _gptStepBackend?.StepThreads
                            ?? (int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_GPT_STEP_THREADS"), out int gst) && gst > 0 ? gst : 8);
                        int v5OverlapThreads = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_V5_OVERLAP_THREADS"), out int v5t) && v5t >= 0
                            ? v5t
                            : Math.Max(1, Environment.ProcessorCount - stepThreads);
                        // Default first chunk = 16 codes (clamped to chunkSize), paired with 4-code overlap
                        // crossfade to protect the opening seam while cutting first-chunk latency under 1s.
                        // Chunk 1 still decodes synchronously at full threads for lower first-chunk latency.
                        int sovitsFirstChunk = ResolveSovitsFirstChunk(chunkSize, Environment.GetEnvironmentVariable("ASTRATTS_V2_FIRST_CHUNK"));
                        bool sovitsFirstEmitted = false;
                        int sovitsLocalCalls = 0;
                        if (streamPipeline && sovitsStream is IThreadedVitsStream threadedSovits)
                            threadedSovits.MaxThreads = sovitsOverlapThreads;

                        long currentToken = SampleTopK((float[])topkValues.Clone(), topkIndices, temperature, topK, validTokens, effRepetitionPenalty, encoderLogits, effTopP);
                        int maxSteps = GetMaxArSteps((int)xLen[0], (int)yLen[0]);
                        int softMaxTokens = Math.Max(150, (int)(minExpectedTokens * 3.8));
                        int hardMaxTokens = Math.Min(maxSteps, Math.Max(250, (int)(minExpectedTokens * 5.5)));
                        SemanticTokenGuard? tokenGuard = null;
                        if (qualityGuards)
                        {
                            int stopRun = qualityMaxIdentical > 0 ? qualityMaxIdentical : int.MaxValue;
                            int warnRun = Math.Min(SemanticTokenGuard.DefaultIdenticalRunWarn, stopRun);
                            tokenGuard = new SemanticTokenGuard(identicalRunWarn: warnRun, identicalRunStop: stopRun);
                        }
                        bool qualityStopRequested = false;
                        string? qualityStopReason = null;
                        int lowEntropyStreak = 0;
                        if (currentToken < EOS_TOKEN && tokenGuard != null)
                        {
                            var initialDecision = tokenGuard.Observe(currentToken);
                            if (initialDecision.Stop)
                            {
                                qualityStopRequested = true;
                                qualityStopReason = initialDecision.Reason.ToString();
                            }
                        }
                        generatedTokens.Add(currentToken);
                        if (currentToken < EOS_TOKEN) validTokens.Add(currentToken);

                        int lastEmitPosition = 0;
                        int lastAudioLength = 0;

                        if (currentToken < EOS_TOKEN && !qualityStopRequested)
                        {
                            float[] attemptK = kCache, attemptV = vCache;
                            bool cacheOwnsBuffers = kvBuffersOwned;
                            if (retryCount > 1 && pristineKCache != null && pristineVCache != null)
                            {
                                attemptK = (float[])pristineKCache.Clone();
                                attemptV = (float[])pristineVCache.Clone();
                                cacheOwnsBuffers = false;
                            }
                            gptKvCache = new GptStepCache(this, attemptK, attemptV, topkValues.Length, ownsBuffers: cacheOwnsBuffers);
                            if (cacheOwnsBuffers) kvBuffersOwned = false;

                            for (int step = 0; step < maxSteps; step++)
                            {
                                cancellationToken.ThrowIfCancellationRequested();
                                // 一步 gpt_step（整份 cache 往返 或 slot 版由缓存自己打补丁）
                                var (topkValuesNext, topkIndicesNext, logitsNext) = gptKvCache.Step(currentToken, xLen, yLen, step, cancellationToken, BatchPriority.High);

                                if (qualityGuards)
                                    ApplySoftEosNudge(topkValuesNext, topkIndicesNext, generatedTokens.Count, minExpectedTokens, softMaxTokens, logitsNext);
                                currentToken = SampleTopK(topkValuesNext, topkIndicesNext, temperature, topK, out var samplingInfo, validTokens, effRepetitionPenalty, logitsNext, effTopP);
                                if (qualityGuards && currentToken < EOS_TOKEN)
                                {
                                    bool eosNear = samplingInfo.EosRank >= 0 && samplingInfo.EosRank < 5;
                                    bool lowEntropy = samplingInfo.NormalizedEntropy < 0.15f || samplingInfo.Top1Probability > 0.97f;
                                    if (generatedTokens.Count >= softMaxTokens && lowEntropy && !eosNear)
                                        lowEntropyStreak++;
                                    else
                                        lowEntropyStreak = 0;

                                    if (tokenGuard != null)
                                    {
                                        var decision = tokenGuard.Observe(currentToken);
                                        if (decision.Warn && !decision.Stop)
                                            DebugLog($"[V2] ⚠️ 质量守护告警: {decision.Reason} run={decision.RunLength}");
                                        if (decision.Stop)
                                        {
                                            qualityStopRequested = true;
                                            qualityStopReason = decision.Reason.ToString();
                                        }
                                    }
                                    if (!qualityStopRequested && lowEntropyStreak >= 50)
                                    {
                                        qualityStopRequested = true;
                                        qualityStopReason = "LowEntropyNoEos";
                                    }
                                    if (!qualityStopRequested && generatedTokens.Count + 1 >= hardMaxTokens)
                                    {
                                        qualityStopRequested = true;
                                        qualityStopReason = "LengthBudgetExceeded";
                                    }
                                }
                                if (qualityStopRequested)
                                {
                                    Console.WriteLine($"[V2] ⚠️ 质量门禁早停: reason={qualityStopReason}, step={step}, tokens={generatedTokens.Count}, maxSteps={maxSteps}");
                                    break;
                                }
                                generatedTokens.Add(currentToken);
                                if (currentToken < EOS_TOKEN) validTokens.Add(currentToken);

                        // 检查是否应该输出音频块
                        bool isEOS = currentToken >= EOS_TOKEN;
                        // V5 与 native SoVITS 重叠管线均需每步检查在途任务是否落地，以便尽快吐出首块并衔接下一窗
                        int sovitsOutputCount = sovitsResampledTokens != null ? sovitsResampledTokens.Count : validTokens.Count;
                        bool shouldEmit = v5Stream != null
                            || (sovitsStream != null && streamPipeline)
                            || (sovitsStream != null && sovitsResampler != null && sovitsOutputCount - sovitsEmittedTokens >= chunkSize)
                            || (generatedTokens.Count - lastEmitPosition) >= chunkSize;

                        if ((shouldEmit || isEOS))
                        {
                            if (sovitsStream != null)
                            {
                                if (sovitsResampler != null)
                                {
                                    int rawDeltaCount = validTokens.Count - sovitsFedRawTokens;
                                    if (rawDeltaCount > 0 || (isEOS && !sovitsResampler.IsFinalized))
                                    {
                                        var rawSpan = rawDeltaCount > 0
                                            ? CollectionsMarshal.AsSpan(validTokens).Slice(sovitsFedRawTokens, rawDeltaCount)
                                            : ReadOnlySpan<long>.Empty;
                                        var stretchedDelta = sovitsResampler.Push(rawSpan, isEOS);
                                        if (stretchedDelta.Length > 0)
                                            sovitsResampledTokens!.AddRange(stretchedDelta);
                                        sovitsFedRawTokens = validTokens.Count;
                                    }
                                }
                                var sovitsSourceTokens = sovitsResampledTokens ?? validTokens;

                                if (streamPipeline)
                                {
                                    if (pendingSovits != null && pendingSovits.IsCompleted)
                                    {
                                        var (doneAudio, doneMs) = await DrainSovitsAsync(pendingSovits);
                                        pendingSovits = null;
                                        Stats.SovitsMs += doneMs;
                                        Stats.SovitsCalls++;
                                        if (doneAudio.Length > 0)
                                        {
                                            emittedAnyAudio = true;
                                            yield return doneAudio;
                                        }
                                    }
                                    if (pendingSovits == null)
                                    {
                                        int validCount = sovitsSourceTokens.Count;
                                        int targetChunk = !sovitsFirstEmitted
                                            ? sovitsFirstChunk
                                            : (sovitsLocalCalls == 1 ? sovitsFirstChunk : chunkSize);
                                        if (validCount - sovitsEmittedTokens >= targetChunk || (isEOS && (validCount > sovitsEmittedTokens || !sovitsFinalized)))
                                        {
                                            int deltaCount = validCount - sovitsEmittedTokens;
                                            long[] deltaTokens;
                                            if (deltaCount > 0)
                                            {
                                                deltaTokens = new long[deltaCount];
                                                sovitsSourceTokens.CopyTo(sovitsEmittedTokens, deltaTokens, 0, deltaCount);
                                            }
                                            else
                                            {
                                                deltaTokens = Array.Empty<long>();
                                            }
                                            bool finalNow = isEOS;
                                            if (!sovitsFirstEmitted)
                                            {
                                                // Decode chunk 1 synchronously with full threads while gpt_step is idle
                                                // so the 8-thread spin pool does not stall first-chunk latency by >2x.
                                                if (sovitsStream is IThreadedVitsStream tsFirst)
                                                    tsFirst.MaxThreads = 0;
                                                long st = Stopwatch.GetTimestamp();
                                                float[] firstAudio;
                                                using (gptKvCache.PauseSession(resumeOnDispose: !finalNow))
                                                {
                                                    firstAudio = sovitsStream.Push(deltaTokens, finalNow, cancellationToken, BatchPriority.High);
                                                }
                                                Stats.SovitsMs += Stopwatch.GetElapsedTime(st).TotalMilliseconds;
                                                Stats.SovitsCalls++;
                                                sovitsLocalCalls++;
                                                if (!finalNow && sovitsStream is IThreadedVitsStream tsResume)
                                                    tsResume.MaxThreads = sovitsOverlapThreads;
                                                sovitsFirstEmitted = true;
                                                sovitsEmittedTokens = validCount;
                                                if (finalNow) sovitsFinalized = true;
                                                lastEmitPosition = generatedTokens.Count;
                                                if (firstAudio.Length > 0)
                                                {
                                                    emittedAnyAudio = true;
                                                    yield return firstAudio;
                                                }
                                            }
                                            else
                                            {
                                                if (finalNow && sovitsStream is IThreadedVitsStream tsFinal)
                                                    tsFinal.MaxThreads = 0;
                                                var streamRef = sovitsStream;
                                                pendingSovits = Task.Run(() =>
                                                {
                                                    long st = Stopwatch.GetTimestamp();
                                                    var audio = streamRef.Push(deltaTokens, finalNow, cancellationToken, BatchPriority.High);
                                                    return (audio, Stopwatch.GetElapsedTime(st).TotalMilliseconds);
                                                }, cancellationToken);
                                                Stats.StreamOverlapWindows++;
                                                sovitsLocalCalls++;
                                                sovitsEmittedTokens = validCount;
                                                if (finalNow) sovitsFinalized = true;
                                                lastEmitPosition = generatedTokens.Count;
                                            }
                                        }
                                    }
                                }
                                else
                                {
                                    int validCount = sovitsSourceTokens.Count;
                                    int deltaCount = validCount - sovitsEmittedTokens;
                                    if (deltaCount > 0 || isEOS)
                                    {
                                        long[] deltaTokens;
                                        if (deltaCount > 0)
                                        {
                                            deltaTokens = new long[deltaCount];
                                            sovitsSourceTokens.CopyTo(sovitsEmittedTokens, deltaTokens, 0, deltaCount);
                                        }
                                        else
                                        {
                                            deltaTokens = Array.Empty<long>();
                                        }
                                        long st = Stopwatch.GetTimestamp();
                                        float[] chunkAudio;
                                        using (gptKvCache.PauseSession(resumeOnDispose: !isEOS))
                                        {
                                            chunkAudio = sovitsStream.Push(deltaTokens, isEOS, cancellationToken, BatchPriority.High);
                                        }
                                        Stats.SovitsMs += Stopwatch.GetElapsedTime(st).TotalMilliseconds;
                                        Stats.SovitsCalls++;
                                        sovitsEmittedTokens = validCount;
                                        if (isEOS) sovitsFinalized = true;
                                        if (chunkAudio.Length > 0)
                                        {
                                            emittedAnyAudio = true;
                                            yield return chunkAudio;
                                        }
                                    }
                                    lastEmitPosition = generatedTokens.Count;
                                }
                            }
                            else if (validTokens.Count > 0)
                            {
                                var tokensForVocoder = validTokens.ToArray();
                                float[] fullAudio;
                                using (gptKvCache.PauseSession(resumeOnDispose: !isEOS))
                                {
                                    fullAudio = RunSoVITS(tokensForVocoder, phonemeIds, referSpec, svEmb, noiseScale, speed, options?.SampleSteps, options?.CfgRate, v5PromptState, cancellationToken);
                                }
                                int newSamplesCount = fullAudio.Length - lastAudioLength;
                                if (newSamplesCount > 0)
                                {
                                    float[] chunk = new float[newSamplesCount];
                                    Array.Copy(fullAudio, lastAudioLength, chunk, 0, newSamplesCount);
                                    emittedAnyAudio = true;
                                    await foreach (var item in AsyncEnumerable.Repeat(chunk, 1))
                                    {
                                        yield return item;
                                    }
                                    lastAudioLength = fullAudio.Length;
                                }
                                else if (isEOS && (generatedTokens.Count >= minExpectedTokens))
                                {
                                    await foreach (var item in AsyncEnumerable.Repeat(Array.Empty<float>(), 1))
                                    {
                                        yield return item;
                                    }
                                }

                                lastEmitPosition = generatedTokens.Count;
                            }
                        }

                        if (isEOS) break;
                    }

                            // 解码循环结束即注销活跃会话，避免同批其他请求在后续声学收尾期间空转等待
                            gptKvCache.Dispose();
                            gptKvCache = null;
                        }

                    if (qualityStopRequested && !emittedAnyAudio && retryCount < maxRetries
                        && useNativeSovitsStream && !useV5NativeStream)
                    {
                        if (DebugMode)
                            DebugLog($"[V2 Stream] 质量门禁触发 ({qualityStopReason})，首块音频前重试 {retryCount}/{maxRetries}...");
                        // 丢弃本次尝试并进入下一次 while；finally 会释放 sovitsStream / 等待在途任务。
                        continue;
                    }

                    if (generatedTokens.Count >= maxSteps && !generatedTokens.Any(t => t >= 1024))
                    {
                        Console.WriteLine($"[V2] ⚠️ 语义 token 达到 KV Cache 上限 {maxSteps}" +
                                          $"（cache={GetKvCacheShape()[2]}），文本可能被截断；" +
                                          "可用更大的 cache_len 或拆分文本。");
                    }

                    if (sovitsStream != null)
                    {
                        if (pendingSovits != null)
                        {
                            var (doneAudio, doneMs) = await DrainSovitsAsync(pendingSovits);
                            pendingSovits = null;
                            Stats.SovitsMs += doneMs;
                            Stats.SovitsCalls++;
                            if (doneAudio.Length > 0)
                            {
                                emittedAnyAudio = true;
                                yield return doneAudio;
                            }
                        }
                        if (!sovitsFinalized)
                        {
                            if (sovitsStream is IThreadedVitsStream tsFlush)
                                tsFlush.MaxThreads = 0;
                            if (sovitsResampler != null && (validTokens.Count > sovitsFedRawTokens || !sovitsResampler.IsFinalized))
                            {
                                int rawTailCount = validTokens.Count - sovitsFedRawTokens;
                                var rawTailSpan = rawTailCount > 0
                                    ? CollectionsMarshal.AsSpan(validTokens).Slice(sovitsFedRawTokens, rawTailCount)
                                    : ReadOnlySpan<long>.Empty;
                                var stretchedTail = sovitsResampler.Push(rawTailSpan, true);
                                if (stretchedTail.Length > 0)
                                    sovitsResampledTokens!.AddRange(stretchedTail);
                                sovitsFedRawTokens = validTokens.Count;
                            }
                            var sovitsSourceTokens = sovitsResampledTokens ?? validTokens;
                            int tailDeltaCount = sovitsSourceTokens.Count - sovitsEmittedTokens;
                            long[] delta;
                            if (tailDeltaCount > 0)
                            {
                                delta = new long[tailDeltaCount];
                                sovitsSourceTokens.CopyTo(sovitsEmittedTokens, delta, 0, tailDeltaCount);
                            }
                            else
                            {
                                delta = Array.Empty<long>();
                            }
                            long st = Stopwatch.GetTimestamp();
                            var tailAudio = sovitsStream.Push(delta, true, cancellationToken, BatchPriority.High);
                            Stats.SovitsMs += Stopwatch.GetElapsedTime(st).TotalMilliseconds;
                            Stats.SovitsCalls++;
                            if (tailAudio.Length > 0)
                            {
                                emittedAnyAudio = true;
                                yield return tailAudio;
                            }
                            sovitsFinalized = true;
                        }
                        DebugLog($"[V2] native SoVITS 流式完成: {generatedTokens.Count} tokens, " +
                                 $"{Stats.SovitsCalls} calls, {Stats.SovitsMs:F0}ms, " +
                                 $"overlap_wait={Stats.StreamOverlapWaitMs:F0}ms/{Stats.StreamOverlapWindows}");
                        if (generatedTokens.Count < minExpectedTokens && DebugMode)
                            DebugLog($"[InferStream] native SoVITS token 数 {generatedTokens.Count} < 预期 {minExpectedTokens}（流式不做重试）");
                        success = true;
                        break;
                    }

                    if (generatedTokens.Count >= minExpectedTokens)
                    {
                        success = true;
                        break;
                    }
                    if (emittedAnyAudio)
                    {
                        // 已经向调用方 yield 过音频，无法回退重试（否则会重复输出已下发的 PCM）。
                        success = true;
                        break;
                    }
                    if (DebugMode) DebugLog($"[InferStream] Insufficient tokens ({generatedTokens.Count} < {minExpectedTokens}), retrying {retryCount}/{maxRetries}...");
                }
                finally
                {
                    if (pendingSovits != null)
                    {
                        try { await pendingSovits.ConfigureAwait(false); } catch { }
                        pendingSovits = null;
                    }
                    sovitsStream?.Dispose();
                    gptKvCache?.Dispose();
                }
            }
            }
            finally
            {
                if (kvBuffersOwned && _kvCachePool != null)
                {
                    kvBuffersOwned = false;
                    _kvCachePool.Return(kCache);
                    _kvCachePool.Return(vCache);
                }
            }

            if (!success)
            {
                throw new Exception($"流式推理失败：在 {options.MaxRetries} 次重试后仍未能生成有效的语义序列。");
            }

            sw.Stop();
            DebugLog($"推理完成，总耗时: {sw.ElapsedMilliseconds}ms，生成 {generatedTokens.Count} tokens");
        }

        private async Task<(float[] Audio, double Ms)> DrainSovitsAsync(Task<(float[] Audio, double Ms)> pending)
        {
            if (!pending.IsCompleted)
            {
                long t0 = Stopwatch.GetTimestamp();
                var result = await pending.ConfigureAwait(false);
                Stats.StreamOverlapWaitMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                return result;
            }
            return await pending.ConfigureAwait(false);
        }

        /// <summary>等在途的声学窗口落地，并记下“停下来等它”的时间。</summary>
        private async Task DrainOverlapTaskAsync(Task pending)
        {
            if (!pending.IsCompleted)
            {
                long t0 = Stopwatch.GetTimestamp();
                await pending.ConfigureAwait(false);
                Stats.StreamOverlapWaitMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                return;
            }
            await pending.ConfigureAwait(false);
        }

        /// <summary>
        /// 非流式推理：一次性返回所有 semantic tokens
        /// </summary>
        /// <param name="refPhonemeIds">参考文本音素 ID</param>
        /// <param name="refBertFeature">参考文本 BERT 特征 [1024, T_ref]</param>
        /// <param name="phonemeIds">目标文本音素 ID</param>
        /// <param name="bertFeature">目标文本 BERT 特征 [1024, T_target]</param>
        /// <param name="promptCodes">参考音频的 VQ codes</param>
        /// <param name="topK">Top-K 采样</param>
        /// <param name="temperature">采样温度</param>
        public long[] InferTokens(
            long[] refPhonemeIds, float[,] refBertFeature,
            long[] phonemeIds, float[,] bertFeature,
            long[] promptCodes,
            PhoneLanguage[]? languageTags = null, TtsOptions? options = null,
            int topK = 15, float temperature = 1.0f,
            CancellationToken cancellationToken = default,
            float? repetitionPenalty = null,
            float? topP = null)
            => InferTokensWithQuality(
                refPhonemeIds, refBertFeature, phonemeIds, bertFeature, promptCodes,
                languageTags, options, topK, temperature, cancellationToken, out _,
                repetitionPenalty, topP);

        internal long[] InferTokensWithQuality(
            long[] refPhonemeIds, float[,] refBertFeature,
            long[] phonemeIds, float[,] bertFeature,
            long[] promptCodes,
            PhoneLanguage[]? languageTags, TtsOptions? options,
            int topK, float temperature,
            CancellationToken cancellationToken,
            out string? qualityStopReason,
            float? repetitionPenalty = null,
            float? topP = null)
        {
            cancellationToken.ThrowIfCancellationRequested();
            options = ApplyConfig(options);
            float effRepetitionPenalty = repetitionPenalty ?? options.RepetitionPenalty;
            float effTopP = topP ?? options.TopP;
            if (_gptEncoderBackend == null || _gptStepBackend == null)
                throw new InvalidOperationException("模型未加载");
            qualityStopReason = null;

            // 拼接参考和目标音素
            var allPhonemeIds = refPhonemeIds.Concat(phonemeIds).ToArray();

            // 拼接参考和目标 BERT 特征
            int bertDim = bertFeature.GetLength(0);  // 1024
            int refBertLen = refBertFeature.GetLength(1);
            int targetBertLen = bertFeature.GetLength(1);
            int totalBertLen = refBertLen + targetBertLen;

            var allBertFeature = new float[bertDim, totalBertLen];
            for (int d = 0; d < bertDim; d++)
                for (int t = 0; t < refBertLen; t++)
                    allBertFeature[d, t] = refBertFeature[d, t];
            for (int d = 0; d < bertDim; d++)
                for (int t = 0; t < targetBertLen; t++)
                    allBertFeature[d, refBertLen + t] = bertFeature[d, t];

            int textLen = allPhonemeIds.Length;
            int promptLen = promptCodes.Length;

            float[] topkValues, kCache, vCache;
            float[]? encoderLogits;
            long[] topkIndices, xLen, yLen;
            bool kvPooled;

            (topkValues, topkIndices, encoderLogits, kCache, vCache, xLen, yLen, kvPooled) = RunGptEncoder(
                allPhonemeIds, promptCodes, allBertFeature, cancellationToken, BatchPriority.Normal);

            bool success = false;
            long[]? finalResult = null;
            var quality = _config?.Inference ?? new TTSConfig.InferenceConfig();
            bool qualityGuards = quality.EnableQualityGuards;
            int qualityMaxIdentical = quality.QualityGuardMaxIdenticalTokens;
            try
            {
                int minExpectedTokens = CalculateMinExpectedTokens(phonemeIds, languageTags, options);
                int maxRetries = options.MaxRetries!.Value;
                int retryCount = 0;

                while (retryCount < maxRetries)
                {
                    retryCount++;
                    qualityStopReason = null;
                    const long EOS_TOKEN = 1024;
                    var generatedTokens = new List<long>();
                    long currentToken = SampleTopK(topkValues.ToArray(), topkIndices.ToArray(), temperature, topK, generatedTokens, effRepetitionPenalty, encoderLogits, effTopP);

                    int maxSteps = GetMaxArSteps((int)xLen[0], (int)yLen[0]);
                    int softMaxTokens = Math.Max(150, (int)(minExpectedTokens * 3.8));
                    int hardMaxTokens = Math.Min(maxSteps, Math.Max(250, (int)(minExpectedTokens * 5.5)));
                    SemanticTokenGuard? tokenGuard = null;
                    if (qualityGuards)
                    {
                        int stopRun = qualityMaxIdentical > 0 ? qualityMaxIdentical : int.MaxValue;
                        int warnRun = Math.Min(SemanticTokenGuard.DefaultIdenticalRunWarn, stopRun);
                        tokenGuard = new SemanticTokenGuard(identicalRunWarn: warnRun, identicalRunStop: stopRun);
                    }
                    bool qualityStop = false;
                    string? stopReason = null;
                    int lowEntropyStreak = 0;
                    if (currentToken < EOS_TOKEN && tokenGuard != null)
                    {
                        var initialDecision = tokenGuard.Observe(currentToken);
                        if (initialDecision.Stop)
                        {
                            qualityStop = true;
                            stopReason = initialDecision.Reason.ToString();
                        }
                    }

                    if (currentToken < EOS_TOKEN && !qualityStop)
                    {
                        generatedTokens.Add(currentToken);

                        using var gptKvCache = new GptStepCache(this, kCache, vCache, topkValues.Length, ownsBuffers: false);

                        for (int step = 0; step < maxSteps; step++)
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            var (topkValuesNext, topkIndicesNext, logitsNext) = gptKvCache.Step(currentToken, xLen, yLen, step, cancellationToken, BatchPriority.Normal);

                            if (qualityGuards)
                                ApplySoftEosNudge(topkValuesNext, topkIndicesNext, generatedTokens.Count, minExpectedTokens, softMaxTokens, logitsNext);
                            currentToken = SampleTopK(topkValuesNext, topkIndicesNext, temperature, topK, out var samplingInfo, generatedTokens, effRepetitionPenalty, logitsNext, effTopP);
                            if (currentToken >= EOS_TOKEN) break;

                            if (qualityGuards)
                            {
                                bool eosNear = samplingInfo.EosRank >= 0 && samplingInfo.EosRank < 5;
                                bool lowEntropy = samplingInfo.NormalizedEntropy < 0.15f || samplingInfo.Top1Probability > 0.97f;
                                if (generatedTokens.Count >= softMaxTokens && lowEntropy && !eosNear)
                                    lowEntropyStreak++;
                                else
                                    lowEntropyStreak = 0;

                                if (tokenGuard != null)
                                {
                                    var decision = tokenGuard.Observe(currentToken);
                                    if (decision.Warn && !decision.Stop)
                                        DebugLog($"[V2] ⚠️ 质量守护告警: {decision.Reason} run={decision.RunLength}");
                                    if (decision.Stop)
                                    {
                                        qualityStop = true;
                                        stopReason = decision.Reason.ToString();
                                    }
                                }
                                if (!qualityStop && lowEntropyStreak >= 50)
                                {
                                    qualityStop = true;
                                    stopReason = "LowEntropyNoEos";
                                }
                                if (!qualityStop && generatedTokens.Count + 1 >= hardMaxTokens)
                                {
                                    qualityStop = true;
                                    stopReason = "LengthBudgetExceeded";
                                }
                            }

                            if (qualityStop)
                            {
                                Console.WriteLine($"[V2] ⚠️ 质量门禁早停: reason={stopReason}, step={step}, tokens={generatedTokens.Count}, maxSteps={maxSteps}");
                                break;
                            }
                            generatedTokens.Add(currentToken);
                        }
                    }

                    if (qualityStop && stopReason != null)
                    {
                        qualityStopReason = stopReason;
                        if (stopReason == SemanticGuardReason.Loop.ToString() && tokenGuard != null)
                        {
                            int keep = tokenGuard.GetTrimmedLength();
                            if (keep > 0 && keep < generatedTokens.Count)
                                generatedTokens.RemoveRange(keep, generatedTokens.Count - keep);
                        }
                        else if (stopReason == SemanticGuardReason.IdenticalRun.ToString() && generatedTokens.Count > 4)
                        {
                            int run = 1;
                            for (int i = generatedTokens.Count - 1; i > 0 && generatedTokens[i] == generatedTokens[i - 1]; i--)
                                run++;
                            if (run > 4)
                                generatedTokens.RemoveRange(generatedTokens.Count - (run - 4), run - 4);
                        }

                        // 质量门禁已明确判定退化并完成裁剪：返回保留下来的有效前缀（即使短于常规最小长度），
                        // 由上层可选自动重试决定是否重采，避免直接抛出推理失败。
                        if (generatedTokens.Count > 0)
                        {
                            success = true;
                            finalResult = generatedTokens.ToArray();
                            break;
                        }
                    }

                    if (generatedTokens.Count >= maxSteps && !generatedTokens.Any(t => t >= 1024))
                    {
                        Console.WriteLine($"[V2] ⚠️ 语义 token 达到 KV Cache 上限 {maxSteps}" +
                                          $"（cache={GetKvCacheShape()[2]}），文本可能被截断；" +
                                          "可用更大的 cache_len 或拆分文本。");
                    }

                    if (generatedTokens.Count >= minExpectedTokens)
                    {
                        success = true;
                        finalResult = generatedTokens.ToArray();
                        break;
                    }
                    if (DebugMode) DebugLog($"[InferTokens] Insufficient tokens ({generatedTokens.Count} < {minExpectedTokens}), retrying {retryCount}/{maxRetries}...");
                }
            }
            finally
            {
                if (kvPooled && _kvCachePool != null)
                {
                    _kvCachePool.Return(kCache);
                    _kvCachePool.Return(vCache);
                }
            }

            if (!success || finalResult == null)
            {
                throw new Exception($"推理失败：在 {options.MaxRetries} 次重试后仍未能生成有效的语义序列。");
            }

            return finalResult;
        }

        // ============================================================
        // SoVITS 音频合成
        // ============================================================
        public float[] RunSoVITS(long[] predSemantic, long[] textSeq, float[,] referSpec, float[]? svEmb, float noiseScale = 0.35f, float speed = 1.0f, int? sampleSteps = null, float? cfgRate = null, V5PromptState? v5Prompt = null, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            SemanticTokenResampler.ValidateSpeed(speed);
            if (!SemanticTokenResampler.IsUnitSpeed(speed))
            {
                DebugLog($"执行语义 Token 插值变速: {speed}x");
                predSemantic = StretchSemanticTokens(predSemantic, speed);
            }

            // V5: 使用真实的 decode_encp + 条件流匹配 + 48kHz 声码器链路
            if (_isV5)
            {
                return RunV5Synthesis(predSemantic, textSeq, sampleSteps, cfgRate, v5Prompt, cancellationToken);
            }

            if (_sovitsBackend == null)
                throw new InvalidOperationException("SoVITS 模型未加载 (或 V5 CFM/Vocoder 缺失)");

            int nativeSpecDim = referSpec.GetLength(0);
            int nativeSpecLen = referSpec.GetLength(1);
            var flatSpec = new float[checked(nativeSpecDim * nativeSpecLen)];
            Buffer.BlockCopy(referSpec, 0, flatSpec, 0, flatSpec.Length * sizeof(float));
            long st0 = Stopwatch.GetTimestamp();
            var nativeAudio = _sovitsBackend.Synthesize(
                predSemantic, textSeq, flatSpec, nativeSpecLen, svEmb, noiseScale,
                cancellationToken, BatchPriority.Normal);
            Stats.SovitsMs += Stopwatch.GetElapsedTime(st0).TotalMilliseconds;
            Stats.SovitsCalls++;
            return nativeAudio;
        }

        // ============================================================
        // V5 (GPT-SoVITS v5turbo / v5dev) 真实条件流匹配推理
        // ============================================================

        /// <summary>
        /// 写入 V5 参考(prompt)状态。参考语义码、参考音素、32 kHz 线性谱与归一化 mel
        /// 必须来自真实推理链路（vq_encoder + v5_frontend），由 TtsEngineV2 在参考预处理阶段填充。
        /// </summary>
        public void SetV5Prompt(long[] promptSemantic, long[] promptPhones,
                                float[] referSpec, int referSpecLen,
                                float[] referMel, int referMelLen)
        {
            _v5PromptState = new V5PromptState(promptSemantic, promptPhones, referSpec, referSpecLen, referMel, referMelLen);
            DebugLog($"[V5] 参考状态: semantic={promptSemantic.Length}, phones={promptPhones.Length}, " +
                     $"spec_len={referSpecLen}, mel_len={referMelLen}");
        }

        /// <summary>
        /// V5 参考音频前端：32 kHz 波形 → 线性幅度谱 [1,1025,T] + 归一化 log-mel [1,100,T]。
        /// 与上游 spectrogram_torch / mel_fn_v4 + norm_spec 完全一致（reflect padding + 周期 Hann）。
        /// </summary>
        public (float[] Spec, int SpecLen, float[] Mel, int MelLen) RunV5Frontend(float[] audio32k)
        {
            if (_v5FrontendBackend == null)
                throw new InvalidOperationException("V5 参考音频前端模型 (v5_frontend.safetensors) 未加载");
            var (nSpec, nSpecLen, nMel, nMelLen) = _v5FrontendBackend.Run(audio32k);
            DebugLog($"[V5] 前端输出（native）: refer_spec=[1,1025,{nSpecLen}], refer_mel=[1,100,{nMelLen}]");
            return (nSpec, nSpecLen, nMel, nMelLen);
        }

        /// <summary>
        /// V5 条件编码器：真实 decode_encp()，输出参考特征、目标特征与音色向量 ge。
        /// </summary>
        public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) RunV5Encp(
            long[] promptSemantic, long[] promptPhones,
            long[] targetSemantic, long[] targetPhones,
            float[] referSpec, int referSpecLen)
            => RunV5Encp(promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey: null);

        internal (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) RunV5Encp(
            long[] promptSemantic, long[] promptPhones,
            long[] targetSemantic, long[] targetPhones,
            float[] referSpec, int referSpecLen,
            V5PromptKey? cacheKey,
            CancellationToken cancellationToken = default,
            BatchPriority priority = BatchPriority.Normal)
        {
            if (_v5EncpBackend == null)
                throw new InvalidOperationException("V5 条件编码器 (v5_encp.safetensors) 未加载");

            long t0 = Stopwatch.GetTimestamp();
            var (nFeaRef, nFeaRefFrames, nFeaTodo, nFeaTodoFrames, nGe) = _v5EncpBackend.Compute(
                promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey,
                cancellationToken, priority);
            Stats.EncpCalls++;
            Stats.EncpMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            DebugLog($"[V5] encp 输出（native）: fea_ref=[1,512,{nFeaRefFrames}], fea_todo=[1,512,{nFeaTodoFrames}]");
            return (nFeaRef, nFeaRefFrames, nFeaTodo, nFeaTodoFrames, nGe);
        }

        internal (float[] FeaRef, int FeaRefFrames) RunV5EncpReference(
            long[] promptSemantic, long[] promptPhones,
            float[] referSpec, int referSpecLen,
            V5PromptKey? cacheKey = null,
            CancellationToken cancellationToken = default,
            BatchPriority priority = BatchPriority.Normal)
        {
            if (_v5EncpBackend == null)
                throw new InvalidOperationException("V5 条件编码器 (v5_encp.safetensors) 未加载");

            long t0 = Stopwatch.GetTimestamp();
            var (nFeaRef, nFeaRefFrames) = _v5EncpBackend.ComputeReference(
                promptSemantic, promptPhones, referSpec, referSpecLen, cacheKey,
                cancellationToken, priority);
            Stats.EncpCalls++;
            Stats.EncpMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            DebugLog($"[V5] encp ref 输出（native）: fea_ref=[1,512,{nFeaRefFrames}]");
            return (nFeaRef, nFeaRefFrames);
        }

        internal (float[] FeaTodo, int FeaTodoFrames) RunV5EncpTarget(
            long[] promptSemantic, long[] promptPhones,
            long[] targetSemantic, long[] targetPhones,
            float[] referSpec, int referSpecLen,
            V5PromptKey? cacheKey = null,
            CancellationToken cancellationToken = default,
            BatchPriority priority = BatchPriority.Normal)
        {
            if (_v5EncpBackend == null)
                throw new InvalidOperationException("V5 条件编码器 (v5_encp.safetensors) 未加载");

            long t0 = Stopwatch.GetTimestamp();
            var (nFeaTodo, nFeaTodoFrames) = _v5EncpBackend.ComputeTarget(
                promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen, cacheKey,
                cancellationToken, priority);
            Stats.EncpCalls++;
            Stats.EncpMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            DebugLog($"[V5] encp target 输出（native）: fea_todo=[1,512,{nFeaTodoFrames}]");
            return (nFeaTodo, nFeaTodoFrames);
        }

        /// <summary>
        /// V5 完整合成：encp → 分块条件流匹配 (Euler ODE) → 反归一化 → 48 kHz 声码器。
        /// 分块策略与上游 synthesize_v5_mel() 完全一致：500 帧参考上下文、640 帧目标块、1000 帧总上下文、32 帧滚动尾部。
        /// </summary>
        public float[] RunV5Synthesis(long[] targetSemantic, long[] targetPhones,
                                      int? sampleSteps = null, float? cfgRate = null,
                                      V5PromptState? promptState = null,
                                      CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!_isV5)
                throw new InvalidOperationException("当前模型不是 V5 版本");
            if (_v5EncpBackend == null || _v5CfmStepBackend == null || _v5VocoderBackend == null || _cfmCondBackend == null)
                throw new InvalidOperationException("V5 子图未完整加载 (v5_encp / cfm_step / cfm_cond / vocoder)");
            var v5PromptState = promptState ?? _v5PromptState;
            if (v5PromptState == null)
                throw new InvalidOperationException("V5 参考状态未设置，请先调用 SetV5Prompt");

            var v5 = _v5Config;
            var (steps, cfg) = ResolveV5SamplingOptions(
                sampleSteps,
                cfgRate,
                _config?.Inference?.SampleSteps,
                _config?.Inference?.CfgRate,
                _modelConfig?.ExportOptions?.SampleSteps,
                _modelConfig?.ExportOptions?.CfgRate);

            // 与上游 validate_v5_sampling() 保持一致，避免无意中跑出无效采样配置
            ValidateV5Sampling(steps, cfg);

            int melCh = v5.MelChannels;
            int feaCh = 512;
            var sw = Stopwatch.StartNew();

            DebugLog($"[V5] 开始合成: steps={steps}, cfg={cfg}, target_tokens={targetSemantic.Length}, phones={targetPhones.Length}");

            // ---------- 1. 条件编码 (decode_encp) ----------
            var (feaRef, feaRefFrames, feaTodo, feaTodoFrames, _) =
                RunV5Encp(v5PromptState.PromptSemantic, v5PromptState.PromptPhones, targetSemantic, targetPhones,
                          v5PromptState.ReferSpec, v5PromptState.ReferSpecLen, v5PromptState.EncpCacheKey,
                          cancellationToken, BatchPriority.Normal);

            // ---------- 2. 参考 mel / 参考特征对齐并裁剪到 500 帧 ----------
            int refFrames = Math.Min(feaRefFrames, v5PromptState.ReferMelFrames);
            if (refFrames < 1)
                throw new InvalidOperationException(
                    $"V5 参考特征为空 (fea_ref={feaRefFrames}, refer_mel={v5PromptState.ReferMelFrames})");

            int keptFrames = Math.Min(refFrames, v5.ReferenceFrames);
            int keptStart = refFrames - keptFrames;

            var originalMel = TakeFrames(v5PromptState.ReferMel, v5PromptState.ReferMelFrames, keptStart, keptFrames);
            var originalFeatures = TakeFrames(feaRef, feaRefFrames, keptStart, keptFrames);

            if (keptFrames >= v5.TotalChunkFrames)
                throw new InvalidOperationException(
                    $"V5 参考上下文 {keptFrames} 帧已达到总上下文上限 {v5.TotalChunkFrames}");

            int chunkFrames = Math.Min(v5.TotalChunkFrames - keptFrames, v5.MaxTargetChunkFrames);
            DebugLog($"[V5] 参考 {keptFrames} 帧 (原 {refFrames}), 目标 {feaTodoFrames} 帧, 单块 {chunkFrames} 帧");

            var rollingMel = (float[])originalMel.Clone();
            int rollingMelFrames = keptFrames;
            var rollingFeatures = (float[])originalFeatures.Clone();
            int rollingFeaFrames = keptFrames;

            var generatedChunks = new List<float[]>();
            int chunkIndex = 0;

            for (int start = 0; start < feaTodoFrames; start += chunkFrames, chunkIndex++)
            {
                int len = Math.Min(chunkFrames, feaTodoFrames - start);
                var target = TakeFrames(feaTodo, feaTodoFrames, start, len);

                float[] prompt;
                float[] features;
                if (chunkIndex == 0)
                {
                    prompt = originalMel;
                    features = originalFeatures;
                }
                else
                {
                    int tail = Math.Min(v5.RollingTailFrames,
                        Math.Min(keptFrames, Math.Min(rollingMelFrames, rollingFeaFrames)));
                    int prefix = keptFrames - tail;
                    prompt = ConcatFrames(
                        TakeFrames(originalMel, keptFrames, 0, prefix), prefix,
                        TakeFrames(rollingMel, rollingMelFrames, rollingMelFrames - tail, tail), tail);
                    features = ConcatFrames(
                        TakeFrames(originalFeatures, keptFrames, 0, prefix), prefix,
                        TakeFrames(rollingFeatures, rollingFeaFrames, rollingFeaFrames - tail, tail), tail);
                }

                int muFrames = keptFrames + len;
                // mu = cat((features, target), dim=-1)  → [512, T]；转成 [T, 512] 作为 condition
                var muChannelsFirst = ConcatFrames(features, keptFrames, target, len);
                var condition = ChannelsToFrames(muChannelsFirst, feaCh, muFrames);

                var generatedFull = RunV5CfmInference(condition, muFrames, prompt, keptFrames, steps, cfg,
                                                      cancellationToken: cancellationToken, priority: BatchPriority.Normal);
                // 上游: generated = cfm(...)[..., prompt.shape[-1]:]
                var generated = TakeFrames(generatedFull, muFrames, keptFrames, len);

                generatedChunks.Add(generated);

                int keepMel = Math.Min(keptFrames, len);
                rollingMel = TakeFrames(generated, len, len - keepMel, keepMel);
                rollingMelFrames = keepMel;
                int keepFea = Math.Min(keptFrames, len);
                rollingFeatures = TakeFrames(target, len, len - keepFea, keepFea);
                rollingFeaFrames = keepFea;
            }

            if (generatedChunks.Count == 0)
                throw new InvalidOperationException("V5 未生成任何声学帧");

            var mel = generatedChunks[0];
            int melFrames = mel.Length / melCh;
            for (int i = 1; i < generatedChunks.Count; i++)
            {
                int addFrames = generatedChunks[i].Length / melCh;
                mel = ConcatFrames(mel, melFrames, generatedChunks[i], addFrames);
                melFrames += addFrames;
            }

            DebugLog($"[V5] ODE 完成: mel=[{melCh},{melFrames}]，耗时 {sw.ElapsedMilliseconds}ms");

            // ---------- 3. 反归一化并送声码器 ----------
            float span = v5.SpecMax - v5.SpecMin;
            int total = melCh * melFrames;
            var denorm = new float[total];
            for (int i = 0; i < total; i++)
                denorm[i] = (mel[i] + 1f) * 0.5f * span + v5.SpecMin;

            long vocT0 = Stopwatch.GetTimestamp();
            var audio = RunV5Vocoder(denorm, melCh, melFrames, cancellationToken: cancellationToken, priority: BatchPriority.Normal);
            Stats.VocoderCalls++;
            Stats.VocoderMs += Stopwatch.GetElapsedTime(vocT0).TotalMilliseconds;

            sw.Stop();
            DebugLog($"[V5] 合成完成: {audio.Length} 采样 @ {SamplingRate}Hz ({audio.Length / (double)SamplingRate:F2}s)，总耗时 {sw.ElapsedMilliseconds}ms");
            return audio;
        }

        private void ReleaseUnusedVulkanRuntime()
        {
            if (_vulkanRuntime != null && !HasActiveVulkanBackend)
            {
                if (_vulkanRuntimeLease != null)
                {
                    try { _vulkanRuntimeLease.Dispose(); }
                    catch { /* best effort */ }
                    _vulkanRuntimeLease = null;
                }
                else
                {
                    try { _vulkanRuntime.Dispose(); }
                    catch { /* best effort */ }
                }
                _vulkanRuntime = null;
            }
        }

        private static void WarmVulkanBackendWithFallback<TBackend>(
            string prefix,
            string moduleName,
            TBackend currentBackend,
            Action vulkanWarmAction,
            Func<TBackend>? loadCpuFallback,
            Action<TBackend> assignBackend,
            Action<TBackend> cpuWarmAction,
            bool fallbackToCpu,
            Action<string, Action> tryWarmCpu) where TBackend : class
        {
            try
            {
                vulkanWarmAction();
            }
            catch (Exception ex)
            {
                if (!fallbackToCpu)
                {
                    throw new InvalidOperationException(
                        $"Vulkan {moduleName} warmup failed and VulkanFallbackToCpu is disabled: {ex.Message}", ex);
                }

                Console.WriteLine($"[{prefix}] ⚠️ Vulkan 预热 {moduleName} 失败，回退 CPU: {ex.Message.Trim().Split('\n')[0]}");
                try { (currentBackend as IDisposable)?.Dispose(); }
                catch { /* best effort */ }

                if (loadCpuFallback == null)
                {
                    throw new InvalidOperationException(
                        $"Vulkan {moduleName} warmup failed and no CPU fallback loader is available: {ex.Message}", ex);
                }

                var cpuBackend = loadCpuFallback();
                assignBackend(cpuBackend);
                Console.WriteLine($"[{prefix}] safetensors {moduleName} 已回退加载");
                tryWarmCpu(moduleName, () => cpuWarmAction(cpuBackend));
            }
        }

        internal void WarmUpNativeV2(bool sharedBert, bool vulkanFallbackToCpu = true, WarmupFallbackLoaders? fallbackLoaders = null)
        {
            var wsw = Stopwatch.StartNew();
            void TryWarm(string name, Action action)
            {
                try { action(); }
                catch (Exception ex)
                {
                    Console.WriteLine($"[V2] ⚠️ native 预热 {name} 失败: {ex.Message.Trim().Split('\n')[0]}");
                }
            }

            if (_gptEncoderBackend != null && IsVulkanBackend(_gptEncoderBackend))
            {
                var vkGptEnc = _gptEncoderBackend;
                WarmVulkanBackendWithFallback(
                    "V2",
                    "gpt_encoder",
                    vkGptEnc,
                    () => vkGptEnc.Encode(new long[] { 1, 2, 3, 4 }, new long[] { 1, 2, 3, 4 }, new float[1024 * 4]),
                    fallbackLoaders?.LoadCpuGptEncoder,
                    cpu => _gptEncoderBackend = cpu,
                    cpu => cpu.Encode(new long[] { 1, 2, 3, 4 }, new long[] { 1, 2, 3, 4 }, new float[1024 * 4]),
                    vulkanFallbackToCpu,
                    TryWarm);
            }
            else if (_gptEncoderBackend is SafetensorsGptEncoder gptEnc)
            {
                TryWarm("gpt_encoder", () => gptEnc.Encode(new long[] { 1, 2, 3, 4 }, new long[] { 1, 2, 3, 4 }, new float[1024 * 4]));
            }

            if (_gptStepBackend != null)
            {
                var kCache = new float[24 * 1024 * 512];
                var vCache = new float[24 * 1024 * 512];
                TryWarm("gpt_step", () => _gptStepBackend.Step(0, kCache, vCache, 1, 1, 0));
            }

            if (_sovitsBackend != null && IsVulkanBackend(_sovitsBackend))
            {
                var vkSovits = _sovitsBackend;
                WarmVulkanBackendWithFallback(
                    "V2",
                    "sovits",
                    vkSovits,
                    () =>
                    {
                        if (vkSovits is VulkanSovits concreteVkSovits)
                            concreteVkSovits.Warmup();
                        else
                        {
                            var codes = new long[] { 0, 0, 0, 0 };
                            var phones = new long[] { 0, 0, 0, 0 };
                            var referSpec = new float[1025 * 4];
                            Array.Fill(referSpec, 1f);
                            var sv = new float[20480];
                            vkSovits.Synthesize(codes, phones, referSpec, 4, sv, 0f);
                        }
                    },
                    fallbackLoaders?.LoadCpuSovits,
                    cpu => _sovitsBackend = cpu,
                    cpu =>
                    {
                        var codes = new long[] { 0, 0, 0, 0 };
                        var phones = new long[] { 0, 0, 0, 0 };
                        var referSpec = new float[1025 * 4];
                        Array.Fill(referSpec, 1f);
                        var sv = new float[20480];
                        cpu.Synthesize(codes, phones, referSpec, 4, sv, 0f);
                    },
                    vulkanFallbackToCpu,
                    TryWarm);
            }
            else if (_sovitsBackend is SafetensorsSovits sovits)
            {
                var codes = new long[] { 0, 0, 0, 0 };
                var phones = new long[] { 0, 0, 0, 0 };
                var referSpec = new float[1025 * 4];
                Array.Fill(referSpec, 1f);
                var sv = new float[20480];
                TryWarm("sovits", () => sovits.Synthesize(codes, phones, referSpec, 4, sv, 0f));
            }

            if (_sslBackend is SafetensorsSslEncoder ssl)
                TryWarm("ssl", () => ssl.Extract(new float[16000]));
            if (_vqEncoderBackend is SafetensorsVqEncoder vq)
                TryWarm("vq_encoder", () => vq.Encode(new float[768 * 50]));
            if (!sharedBert && _bertBackend is SafetensorsBertEncoder bert)
                TryWarm("bert", () => bert.Encode(new long[] { 101, 100, 100, 102 }, new long[] { 1, 1, 1, 1 }, new long[] { 0, 0, 0, 0 }));

            ReleaseUnusedVulkanRuntime();
            Console.WriteLine($"[V2] native 预热完成（{wsw.ElapsedMilliseconds}ms）");
        }

        internal void WarmUpNativeV5(bool sharedBert, bool vulkanFallbackToCpu = true, WarmupFallbackLoaders? fallbackLoaders = null)
        {
            var wsw = Stopwatch.StartNew();
            void TryWarm(string name, Action action)
            {
                try { action(); }
                catch (Exception ex)
                {
                    Console.WriteLine($"[V5] ⚠️ native 预热 {name} 失败: {ex.Message.Trim().Split('\n')[0]}");
                }
            }

            if (_gptEncoderBackend != null && IsVulkanBackend(_gptEncoderBackend))
            {
                var vkGptEnc = _gptEncoderBackend;
                WarmVulkanBackendWithFallback(
                    "V5",
                    "gpt_encoder",
                    vkGptEnc,
                    () => vkGptEnc.Encode(new long[] { 1, 2, 3, 4 }, new long[] { 1, 2, 3, 4 }, new float[1024 * 4]),
                    fallbackLoaders?.LoadCpuGptEncoder,
                    cpu => _gptEncoderBackend = cpu,
                    cpu => cpu.Encode(new long[] { 1, 2, 3, 4 }, new long[] { 1, 2, 3, 4 }, new float[1024 * 4]),
                    vulkanFallbackToCpu,
                    TryWarm);
            }
            else if (_gptEncoderBackend is SafetensorsGptEncoder gptEnc)
            {
                TryWarm("gpt_encoder", () => gptEnc.Encode(new long[] { 1, 2, 3, 4 }, new long[] { 1, 2, 3, 4 }, new float[1024 * 4]));
            }

            if (_cfmCondBackend != null && IsVulkanBackend(_cfmCondBackend))
            {
                var vkCond = _cfmCondBackend;
                WarmVulkanBackendWithFallback(
                    "V5",
                    "cfm_cond",
                    vkCond,
                    () =>
                    {
                        if (vkCond is VulkanV5CfmCondition concreteVkCond)
                            concreteVkCond.Warmup(1000);
                        vkCond.Compute(new float[100 * 1000], 1000, new float[512 * 1000]);
                    },
                    fallbackLoaders?.LoadCpuCfmCond,
                    cpu => _cfmCondBackend = cpu,
                    cpu =>
                    {
                        if (cpu is SafetensorsV5CfmCondition cpuCond)
                            cpuCond.Warmup(1000);
                        cpu.Compute(new float[100 * 1000], 1000, new float[512 * 1000]);
                    },
                    vulkanFallbackToCpu,
                    TryWarm);
            }
            else if (_cfmCondBackend is SafetensorsV5CfmCondition cfmCond)
            {
                TryWarm("cfm_cond_prepare", () => cfmCond.Warmup(1000));
                TryWarm("cfm_cond", () => cfmCond.Compute(new float[100 * 1000], 1000, new float[512 * 1000]));
            }

            var (_, warmCfgRate) = ResolveV5SamplingOptions(
                null, null,
                _config?.Inference?.SampleSteps, _config?.Inference?.CfgRate,
                _modelConfig?.ExportOptions?.SampleSteps, _modelConfig?.ExportOptions?.CfgRate);
            int cfmWarmBatch = warmCfgRate > 0f ? 2 : 1;
            if (_v5CfmStepBackend != null && IsVulkanBackend(_v5CfmStepBackend))
            {
                var vkStep = _v5CfmStepBackend;
                WarmVulkanBackendWithFallback(
                    "V5",
                    "cfm_step",
                    vkStep,
                    () =>
                    {
                        if (vkStep is VulkanV5CfmStep concreteVkStep)
                            concreteVkStep.Warmup(1000);
                        vkStep.Step(new float[100 * 1000], 1000, 0.5f, new float[1000 * 1024]);
                    },
                    fallbackLoaders?.LoadCpuCfmStep,
                    cpu => _v5CfmStepBackend = cpu,
                    cpu =>
                    {
                        if (cpu is SafetensorsV5CfmStep cpuStep)
                            cpuStep.Warmup(1000, batch: cfmWarmBatch);
                        var warmCond = new float[1000 * 1024];
                        cpu.StepPair(new float[100 * 1000], 1000, 0.5f, warmCond, warmCond);
                    },
                    vulkanFallbackToCpu,
                    TryWarm);
            }
            else if (_v5CfmStepBackend is SafetensorsV5CfmStep cfmStep)
            {
                TryWarm("cfm_step_prepare", () => cfmStep.Warmup(1000, batch: cfmWarmBatch));
                TryWarm("cfm_step", () =>
                {
                    var warmCond = new float[1000 * 1024];
                    cfmStep.StepPair(new float[100 * 1000], 1000, 0.5f, warmCond, warmCond);
                });
            }

            if (_v5EncpBackend != null && IsVulkanBackend(_v5EncpBackend))
            {
                var vkEncp = _v5EncpBackend;
                WarmVulkanBackendWithFallback(
                    "V5",
                    "encp",
                    vkEncp,
                    () =>
                    {
                        var warmTokens = new long[105];
                        Array.Fill(warmTokens, 1L);
                        vkEncp.Compute(warmTokens, warmTokens, warmTokens, warmTokens, new float[1025 * 500], 500);
                    },
                    fallbackLoaders?.LoadCpuEncp,
                    cpu => _v5EncpBackend = cpu,
                    cpu =>
                    {
                        var warmTokens = new long[105];
                        Array.Fill(warmTokens, 1L);
                        cpu.Compute(warmTokens, warmTokens, warmTokens, warmTokens, new float[1025 * 500], 500);
                    },
                    vulkanFallbackToCpu,
                    TryWarm);
            }
            else if (_v5EncpBackend is SafetensorsV5Encp encp)
            {
                var warmTokens = new long[105];
                Array.Fill(warmTokens, 1L);
                TryWarm("encp", () => encp.Compute(warmTokens, warmTokens, warmTokens, warmTokens, new float[1025 * 500], 500));
            }

            if (_sslBackend is SafetensorsSslEncoder ssl)
                TryWarm("ssl", () => ssl.Extract(new float[16000]));
            if (_vqEncoderBackend is SafetensorsVqEncoder vq)
                TryWarm("vq_encoder", () => vq.Encode(new float[768 * 220]));
            if (_v5FrontendBackend is SafetensorsV5Frontend frontend)
                TryWarm("v5_frontend", () => frontend.Run(new float[32000]));

            if (_v5VocoderBackend != null && IsVulkanBackend(_v5VocoderBackend))
            {
                var vkVocoder = _v5VocoderBackend;
                WarmVulkanBackendWithFallback(
                    "V5",
                    "vocoder",
                    vkVocoder,
                    () =>
                    {
                        if (vkVocoder is VulkanV5Vocoder concreteVkVocoder)
                            concreteVkVocoder.Warmup(1000);
                        vkVocoder.Synthesize(new float[100 * 16], 16);
                    },
                    fallbackLoaders?.LoadCpuVocoder,
                    cpu => _v5VocoderBackend = cpu,
                    cpu => cpu.Synthesize(new float[100 * 16], 16),
                    vulkanFallbackToCpu,
                    TryWarm);
            }
            else if (_v5VocoderBackend is SafetensorsV5Vocoder vocoder)
            {
                TryWarm("vocoder", () => vocoder.Synthesize(new float[100 * 16], 16));
            }

            if (!sharedBert && _bertBackend is SafetensorsBertEncoder bert)
                TryWarm("bert", () => bert.Encode(new long[] { 101, 100, 100, 102 }, new long[] { 1, 1, 1, 1 }, new long[] { 0, 0, 0, 0 }));

            ReleaseUnusedVulkanRuntime();
            Console.WriteLine($"[V5] native 预热完成（{wsw.ElapsedMilliseconds}ms）");
        }

        internal float[] RunV5Vocoder(float[] denorm, int melCh, int melFrames, int padToFrames = 0,
            CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
        {
            var backend = _v5VocoderBackend
                ?? throw new InvalidOperationException("V5 声码器后端未加载");
            return backend.Synthesize(denorm, melFrames, cancellationToken, priority);
        }

        /// <summary>
        /// 单块 V5 条件流匹配 Euler 积分。与上游 CFMV5.inference() 逐步一致：
        /// 噪声温度 0.875、prompt 区域清零、CFG 负分支用全零 prompt_x 实现。
        /// 条件外提（cfm_cond）在真实长度上把 text_embed(ConvNeXtV2)+proj 算一次，steps 内共用。
        /// </summary>
        internal float[] RunV5CfmInference(float[] condition, int frames, float[] prompt, int promptLen,
                                          int steps, float cfg, int padToFrames = 0,
                                          CancellationToken cancellationToken = default,
                                          BatchPriority priority = BatchPriority.Normal)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int melCh = _v5Config.MelChannels;
            float stepSize = 1.0f / steps;
            if (_cfmCondBackend == null)
                throw new InvalidOperationException("cfm_cond 后端未加载");

            cancellationToken.ThrowIfCancellationRequested();

            // cfm_cond 需要完整长度 [1, melCh, frames] 的 prompt_x（promptLen 之后补 0）。
            var promptFull = new float[melCh * frames];
            for (int c = 0; c < melCh; c++)
                Array.Copy(prompt, c * promptLen, promptFull, c * frames, promptLen);

            cancellationToken.ThrowIfCancellationRequested();
            long c0 = Stopwatch.GetTimestamp();
            var (stat, neg) = _cfmCondBackend.Compute(promptFull, frames, condition, cancellationToken, priority);
            Stats.CfmCondCalls++;
            Stats.CfmCondMs += Stopwatch.GetElapsedTime(c0).TotalMilliseconds;
            return RunV5CfmInferenceStatic(stat, neg, frames, promptLen, steps, cfg, melCh, stepSize, cancellationToken, priority);
        }

        internal float[] RunV5CfmInferenceStatic(float[] stat, float[] negative,
                                                int frames, int promptLen, int steps, float cfg,
                                                int melCh, float stepSize,
                                                CancellationToken cancellationToken = default,
                                                BatchPriority priority = BatchPriority.Normal)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var x = GenerateGaussianNoise(melCh * frames, _v5Config.Temperature);
            for (int c = 0; c < melCh; c++) Array.Clear(x, c * frames, promptLen);

            var backend = _v5CfmStepBackend
                ?? throw new InvalidOperationException("cfm_step 后端未加载");
            if (steps <= 0)
                return x;

            if (backend.SupportsGpuOde)
            {
                backend.BeginCfmSession();
                try
                {
                    long t0 = Stopwatch.GetTimestamp();
                    var result = backend.RunOde(
                        x,
                        frames,
                        promptLen,
                        steps,
                        stepSize,
                        cfg,
                        stat,
                        cfg > 1e-5f ? negative : null,
                        cancellationToken,
                        priority);
                    Stats.CfmStepCalls += steps;
                    Stats.CfmStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    return result;
                }
                finally
                {
                    backend.EndCfmSession();
                }
            }

            backend.BeginCfmSession();
            try
            {
                for (int index = 0; index < steps; index++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    float t = index * stepSize;
                    float[] velocity;
                    if (cfg > 1e-5f)
                    {
                        var (vpos, vneg) = RunV5CfmStepPairNative(x, t, stat, negative, melCh, frames, cancellationToken, priority);
                        velocity = vpos;
                        for (int i = 0; i < velocity.Length; i++)
                            velocity[i] += cfg * (velocity[i] - vneg[i]);
                    }
                    else
                    {
                        velocity = RunV5CfmStepNative(x, t, stat, melCh, frames, cancellationToken, priority);
                    }
                    for (int i = 0; i < x.Length; i++) x[i] += stepSize * velocity[i];
                    for (int c = 0; c < melCh; c++) Array.Clear(x, c * frames, promptLen);
                }
            }
            finally
            {
                backend.EndCfmSession();
            }
            return x;
        }

        private float[] RunV5CfmStepNative(
            float[] x, float t, float[] staticCond, int channels, int frames,
            CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
        {
            var backend = _v5CfmStepBackend
                ?? throw new InvalidOperationException("cfm_step 后端未加载");
            long t0 = Stopwatch.GetTimestamp();
            var velocity = backend.Step(x, frames, t, staticCond, cancellationToken, priority);
            Stats.CfmStepCalls++;
            Stats.CfmStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            return velocity;
        }

        private (float[] Positive, float[] Negative) RunV5CfmStepPairNative(
            float[] x, float t, float[] positiveCond, float[] negativeCond, int channels, int frames,
            CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
        {
            var backend = _v5CfmStepBackend
                ?? throw new InvalidOperationException("cfm_step 后端未加载");
            long t0 = Stopwatch.GetTimestamp();
            var pair = backend.StepPair(x, frames, t, positiveCond, negativeCond, cancellationToken, priority);
            Stats.CfmStepCalls++;
            Stats.CfmStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            return pair;
        }

        /// <summary>V5 流式合成未显式覆盖时的统一低延迟首窗核心帧数（CPU 与 Vulkan 共用，0.72s → 21 语义 token）。</summary>
        internal const int DefaultV5StreamCoreFrames = 72;

        /// <summary>Vulkan V5 声学模块启用且未显式覆盖时的自动首窗核心帧数（与统一低延迟默认值保持一致）。</summary>
        internal const int VulkanDefaultV5StreamCoreFrames = DefaultV5StreamCoreFrames;

        /// <summary>Vulkan V5 声学模块启用且未显式覆盖时的自动后续最大核心窗口帧数。</summary>
        internal const int VulkanDefaultV5StreamCoreFramesMax = 568;

        /// <summary>V5 流式合成未显式覆盖时的默认参考音频上下文帧数上限（2.4s，取尾部帧；非流式仍保持 500 帧）。</summary>
        internal const int DefaultV5StreamReferenceFrames = 240;

        /// <summary>所有 V5 声学模块是否都在 Vulkan 上执行（用于决定是否跳过 CPU BLAS 线程上限）。</summary>
        internal bool AllV5AcousticModulesUseVulkan =>
            _v5CfmStepBackend != null && _v5VocoderBackend != null && _v5EncpBackend != null && _cfmCondBackend != null &&
            IsVulkanComputeBackend(_v5CfmStepBackend.ComputeBackend) &&
            IsVulkanComputeBackend(_v5VocoderBackend.ComputeBackend) &&
            IsVulkanComputeBackend(_v5EncpBackend.ComputeBackend) &&
            IsVulkanComputeBackend(_cfmCondBackend.ComputeBackend);

        /// <summary>当前引擎是否已加载任一 Vulkan V5 声学模块。</summary>
        internal bool HasActiveVulkanV5AcousticModules =>
            _v5CfmStepBackend is VulkanV5CfmStep ||
            _v5VocoderBackend is VulkanV5Vocoder ||
            _v5EncpBackend is VulkanV5Encp ||
            _cfmCondBackend is VulkanV5CfmCondition ||
            IsVulkanComputeBackend(_v5CfmStepBackend?.ComputeBackend) ||
            IsVulkanComputeBackend(_v5VocoderBackend?.ComputeBackend) ||
            IsVulkanComputeBackend(_v5EncpBackend?.ComputeBackend) ||
            IsVulkanComputeBackend(_cfmCondBackend?.ComputeBackend);

        private static bool IsVulkanComputeBackend(string? computeBackend) =>
            computeBackend != null && computeBackend.StartsWith("Vulkan", StringComparison.OrdinalIgnoreCase);

        /// <summary>判断 V5 流式窗口是否通过后台 PushAsync 与 gpt_step 重叠执行。</summary>
        internal static bool ShouldDispatchV5WindowAsync(bool streamPipeline, int cursor, bool hasActiveVulkanV5AcousticModules) =>
            streamPipeline && (cursor > 0 || hasActiveVulkanV5AcousticModules);

        /// <summary>计算 V5 重叠窗口的 CPU BLAS 线程上限（0 表示不限流）。</summary>
        internal static int ResolveV5OverlapMaxThreads(bool isEos, int v5OverlapThreads, bool hasActiveVulkanV5AcousticModules) =>
            (isEos || hasActiveVulkanV5AcousticModules) ? 0 : v5OverlapThreads;

        /// <summary>
        /// 解析 V5 采样参数，严格保持优先级：
        /// 单次请求 TtsOptions / V5StreamOptions &gt; 全局 TTSConfig.Inference &gt; 模型 config.json export_options &gt; 兜底默认值 (4 / 0.0f)。
        /// </summary>
        internal static (int SampleSteps, float CfgRate) ResolveV5SamplingOptions(
            int? requestSampleSteps,
            float? requestCfgRate,
            int? configSampleSteps,
            float? configCfgRate,
            int? modelSampleSteps,
            float? modelCfgRate)
        {
            int steps = requestSampleSteps ?? configSampleSteps ?? modelSampleSteps ?? 4;
            float cfg = requestCfgRate ?? configCfgRate ?? modelCfgRate ?? 0.0f;
            return (steps, cfg);
        }

        /// <summary>上游 validate_v5_sampling()：步数只能 4/8/16/32，cfg 必须在 [0, 2]。</summary>
        private static void ValidateV5Sampling(int steps, float cfg)
        {
            if (steps != 4 && steps != 8 && steps != 16 && steps != 32)
                throw new ArgumentOutOfRangeException(nameof(steps), steps,
                    "V5 Euler 步数必须是 4 / 8 / 16 / 32 之一");
            if (!float.IsFinite(cfg) || cfg < 0f || cfg > 2f)
                throw new ArgumentOutOfRangeException(nameof(cfg), cfg,
                    "V5 CFG 系数必须是 [0, 2] 内的有限值");
        }

        /// <summary>校验 V5 流式窗口帧数覆盖值：非空时必须为正整数。</summary>
        internal static void ValidateV5StreamWindow(int? coreFrames, int? maxCoreFrames)
        {
            if (coreFrames.HasValue && coreFrames.Value <= 0)
                throw new ArgumentOutOfRangeException(nameof(coreFrames), coreFrames.Value,
                    "V5 流式首窗核心帧数 (V5StreamCoreFrames) 必须大于 0");
            if (maxCoreFrames.HasValue && maxCoreFrames.Value <= 0)
                throw new ArgumentOutOfRangeException(nameof(maxCoreFrames), maxCoreFrames.Value,
                    "V5 流式最大核心窗口帧数 (V5StreamCoreFramesMax) 必须大于 0");
        }

        /// <summary>校验 V5 流式参考帧上限：非空时必须为正整数。</summary>
        internal static void ValidateV5StreamReferenceFrames(int? streamReferenceFrames)
        {
            if (streamReferenceFrames.HasValue && streamReferenceFrames.Value <= 0)
                throw new ArgumentOutOfRangeException(nameof(streamReferenceFrames), streamReferenceFrames.Value,
                    "V5 流式参考帧上限 (V5StreamReferenceFrames) 必须大于 0");
        }

        /// <summary>
        /// 解析 V5 流式参考帧上限，严格保持优先级：
        /// 显式 V5StreamOptions / 单次 TtsOptions &gt; TTSConfig.Inference &gt; 模型 config.json stream_reference_frames &gt; 引擎默认值 (240)。
        /// </summary>
        internal static int ResolveV5StreamReferenceFrames(
            int? optionReferenceFrames,
            int? configReferenceFrames,
            int? modelStreamReferenceFrames)
        {
            ValidateV5StreamReferenceFrames(optionReferenceFrames);
            ValidateV5StreamReferenceFrames(configReferenceFrames);
            ValidateV5StreamReferenceFrames(modelStreamReferenceFrames);

            return optionReferenceFrames
                ?? configReferenceFrames
                ?? modelStreamReferenceFrames
                ?? DefaultV5StreamReferenceFrames;
        }

        /// <summary>
        /// 将解析后的 V5 流式参考帧上限截断至合法区间：
        /// 不超过可用参考帧与模型 <c>ReferenceFrames</c> 上限，保证 <c>TotalChunkFrames - refCount - futureFrames &gt; 0</c>，
        /// 且在可用参考帧足够时不低于 <c>RollingTailFrames</c> 以保障跨窗续接。
        /// </summary>
        internal static int ClampV5StreamReferenceFrames(
            int requestedReferenceFrames,
            int availableRefFrames,
            int modelMaxReferenceFrames,
            int rollingTailFrames,
            int totalChunkFrames,
            int futureFrames)
        {
            ValidateV5StreamReferenceFrames(requestedReferenceFrames);
            if (availableRefFrames <= 0)
                throw new InvalidOperationException($"V5 参考特征为空 (availableRefFrames={availableRefFrames})");

            int maxAllowedByContext = totalChunkFrames - futureFrames - 1;
            if (maxAllowedByContext <= 0)
                throw new InvalidOperationException(
                    $"前视 {futureFrames} 帧已达到或超过 V5 上下文上限 {totalChunkFrames}");

            int modelCap = modelMaxReferenceFrames > 0 ? modelMaxReferenceFrames : availableRefFrames;
            int upperBound = Math.Min(Math.Min(availableRefFrames, modelCap), maxAllowedByContext);
            int minRef = Math.Min(Math.Max(1, rollingTailFrames), upperBound);
            return Math.Clamp(requestedReferenceFrames, minRef, upperBound);
        }

        /// <summary>
        /// 解析 V5 流式窗口覆盖值，严格保持优先级：
        /// 显式 V5StreamOptions / 单次 TtsOptions &gt; TTSConfig.Inference &gt; 统一低延迟首窗默认 (72) 与 Vulkan 稳态默认 (568) / CPU 模型稳态默认（返回 null）。
        /// </summary>
        internal static (int? CoreFrames, int? MaxCoreFrames) ResolveV5StreamWindowOptions(
            int? optionCoreFrames,
            int? optionMaxCoreFrames,
            int? configCoreFrames,
            int? configMaxCoreFrames,
            bool hasActiveVulkanV5AcousticModules)
        {
            ValidateV5StreamWindow(optionCoreFrames, optionMaxCoreFrames);
            ValidateV5StreamWindow(configCoreFrames, configMaxCoreFrames);

            int? coreFrames = optionCoreFrames
                ?? configCoreFrames
                ?? DefaultV5StreamCoreFrames;
            int? maxCoreFrames = optionMaxCoreFrames
                ?? configMaxCoreFrames
                ?? (hasActiveVulkanV5AcousticModules ? VulkanDefaultV5StreamCoreFramesMax : null);

            return (coreFrames, maxCoreFrames);
        }

        /// <summary>
        /// 将解析后的 V5 流式窗口大小截断至模型上下文上限（TotalChunkFrames - refCount - futureFrames），
        /// 并保证 MaxCoreFrames 不小于 CoreFrames。
        /// </summary>
        internal static (int CoreFrames, int MaxCoreFrames) ClampV5StreamWindow(
            int? resolvedCoreFrames,
            int? resolvedMaxCoreFrames,
            int modelCoreFrames,
            int? modelMaxCoreFrames,
            int totalChunkFrames,
            int refCount,
            int futureFrames)
        {
            ValidateV5StreamWindow(resolvedCoreFrames, resolvedMaxCoreFrames);

            int maxCoreCap = totalChunkFrames - refCount - futureFrames;
            if (maxCoreCap <= 0)
                throw new InvalidOperationException(
                    $"参考 {refCount} 帧 + 前视 {futureFrames} 帧超过 V5 上下文上限 {totalChunkFrames}");

            int requestedCore = resolvedCoreFrames ?? modelCoreFrames;
            int coreFrames = Math.Min(Math.Max(1, requestedCore), maxCoreCap);

            int requestedMaxCore = resolvedMaxCoreFrames ?? modelMaxCoreFrames ?? modelCoreFrames;
            int maxCoreFrames = Math.Max(coreFrames, Math.Min(Math.Max(1, requestedMaxCore), maxCoreCap));

            return (coreFrames, maxCoreFrames);
        }

        /// <summary>从 [C, T] 布局中截取 [start, start+count) 帧。</summary>
        internal static float[] TakeFrames(float[] src, int totalFrames, int start, int count)
        {
            if (totalFrames <= 0 || count <= 0) return Array.Empty<float>();
            int channels = src.Length / totalFrames;
            var dst = new float[channels * count];
            for (int c = 0; c < channels; c++)
                Array.Copy(src, c * totalFrames + start, dst, c * count, count);
            return dst;
        }

        /// <summary>按帧维拼接两个 [C, T] 张量（允许一侧为空，通道数从非空侧推导）。</summary>
        internal static float[] ConcatFrames(float[] a, int framesA, float[] b, int framesB)
        {
            int frames = framesA + framesB;
            if (frames <= 0) return Array.Empty<float>();
            int channels = framesA > 0 ? a.Length / framesA : b.Length / framesB;
            var dst = new float[channels * frames];
            for (int c = 0; c < channels; c++)
            {
                if (framesA > 0) Array.Copy(a, c * framesA, dst, c * frames, framesA);
                if (framesB > 0) Array.Copy(b, c * framesB, dst, c * frames + framesA, framesB);
            }
            return dst;
        }

        /// <summary>[C, T] → [T, C]。</summary>
        internal static float[] ChannelsToFrames(float[] src, int channels, int frames)
        {
            var dst = new float[channels * frames];
            for (int c = 0; c < channels; c++)
            {
                int srcBase = c * frames;
                for (int t = 0; t < frames; t++)
                    dst[t * channels + c] = src[srcBase + t];
            }
            return dst;
        }


        private float[] GenerateGaussianNoise(int length) => GenerateGaussianNoise(length, 1.0f);

        private float[] GenerateGaussianNoise(int length, float temperature)
        {
            if (NoiseSource != null)
            {
                var injected = NoiseSource(length);
                if (injected.Length != length)
                    throw new InvalidOperationException($"NoiseSource 返回长度 {injected.Length}，期望 {length}");
                if (Math.Abs(temperature - 1.0f) < 1e-6f) return injected;
                var scaled = new float[length];
                for (int i = 0; i < length; i++) scaled[i] = injected[i] * temperature;
                return scaled;
            }

            var noise = new float[length];
            for (int i = 0; i < length; i += 2)
            {
                double u1 = 1.0 - _random.NextDouble();
                double u2 = 1.0 - _random.NextDouble();
                double randStdNormal = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
                noise[i] = (float)(randStdNormal * temperature);
                if (i + 1 < length)
                {
                    double randStdNormal2 = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                    noise[i + 1] = (float)(randStdNormal2 * temperature);
                }
            }
            return noise;
        }

        // ============================================================
        // 辅助方法与类
        // ============================================================
        private int[] GetKvCacheShape() => _kvCacheShape;

        /// <summary>
        /// 自回归步数上限：受 KV Cache 容量约束。
        /// gpt_step 的 cache 是固定尺寸的线性缓冲（native 为 [24,1,1024,512]），
        /// gpt_step 写入位置是 xLen + yLen + step，因此预算必须同时扣除文本 token 与参考音频 token。
        /// </summary>
        private int GetMaxArSteps(int textLen, int promptLen)
        {
            int cap = _kvCacheShape.Length >= 3 ? _kvCacheShape[2] : 1024;
            int headroom = cap - textLen - promptLen - 8;
            if (headroom < 16)
                throw new InvalidOperationException(
                    $"KV Cache 容量 {cap} 不足以容纳 text token {textLen} + prompt token {promptLen}（当前上限 {cap}，可提高 KV Cache 容量）");
            return Math.Min(1500, headroom);
        }

        private static float[] Flatten(float[,] array)
        {
            int rows = array.GetLength(0), cols = array.GetLength(1);
            float[] flat = new float[rows * cols];
            Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));
            return flat;
        }

        private long[] StretchSemanticTokens(long[] tokens, float speed)
            => SemanticTokenResampler.Stretch(tokens, speed);

        /// <summary>
        /// 根据音素的语种属性动态计算最小预期 Token 数量。
        /// </summary>
        private int CalculateMinExpectedTokens(long[] phonemeIds, PhoneLanguage[]? languageTags, TtsOptions options)
        {
            if (languageTags == null || languageTags.Length == 0)
                return Math.Max(8, (int)(phonemeIds.Length * (double)options.MinTokenMultiplierChinese!.Value));

            double expected = 0;
            for (int i = 0; i < phonemeIds.Length; i++)
            {
                var lang = i < languageTags.Length ? languageTags[i] : PhoneLanguage.Chinese;
                expected += lang switch
                {
                    PhoneLanguage.Chinese => (double)options.MinTokenMultiplierChinese!.Value,
                    PhoneLanguage.Japanese => (double)options.MinTokenMultiplierJapanese!.Value,
                    PhoneLanguage.English => (double)options.MinTokenMultiplierEnglish!.Value,
                    _ => (double)options.MinTokenMultiplierOther!.Value
                };
            }
            return Math.Max(8, (int)expected);
        }

        internal TtsOptions ApplyConfig(TtsOptions? options)
        {
            options ??= TtsOptions.Default;
            ValidateV5StreamWindow(options.V5StreamCoreFrames, options.V5StreamCoreFramesMax);
            ValidateV5StreamReferenceFrames(options.V5StreamReferenceFrames);
            if (_config == null) return options;

            var inference = _config.Inference ?? new AstraTTS.Core.Config.TTSConfig.InferenceConfig();
            ValidateV5StreamWindow(inference.V5StreamCoreFrames, inference.V5StreamCoreFramesMax);
            ValidateV5StreamReferenceFrames(inference.V5StreamReferenceFrames);

            options.DebugMode ??= _config.DebugMode;
            options.MaxRetries ??= inference.MaxRetries;
            options.MinTokenMultiplierChinese ??= inference.MinTokenMultiplierChinese;
            options.MinTokenMultiplierJapanese ??= inference.MinTokenMultiplierJapanese;
            options.MinTokenMultiplierEnglish ??= inference.MinTokenMultiplierEnglish;
            options.MinTokenMultiplierOther ??= inference.MinTokenMultiplierOther;
            options.SampleSteps ??= inference.SampleSteps;
            options.CfgRate ??= inference.CfgRate;
            options.V5StreamCoreFrames ??= inference.V5StreamCoreFrames;
            options.V5StreamCoreFramesMax ??= inference.V5StreamCoreFramesMax;
            options.V5StreamReferenceFrames ??= inference.V5StreamReferenceFrames;

            // 同步 DebugMode 实例状态，以便 DebugLog 工作
            this.DebugMode = options.DebugMode.Value;

            return options;
        }

        /// <summary>GPT 自回归 KV Cache（native gpt_step slot 版，引擎自持 [24,1,1024,512] K/V）。</summary>
        private sealed class GptStepCache : IGptStepCache
        {
            private readonly GPT_KV_NativeSlotCache _nativeCache;

            public GptStepCache(InferenceEngineV2 owner, float[] kData, float[] vData, int topk, bool ownsBuffers = false)
            {
                if (owner._gptStepBackend == null)
                    throw new InvalidOperationException("GPT Step 模型未加载");
                _nativeCache = new GPT_KV_NativeSlotCache(owner, owner._gptStepBackend, kData, vData, ownsBuffers);
            }

            public (float[] Values, long[] Indices, float[]? Logits) Step(long token, long[] xLen, long[] yLen, int step,
                CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
                => _nativeCache.Step(token, xLen, yLen, step, cancellationToken, priority);

            public SessionPauseScope PauseSession(bool resumeOnDispose = true)
                => _nativeCache.PauseSession(resumeOnDispose);

            public void Dispose() => _nativeCache.Dispose();
        }

        internal readonly struct SessionPauseScope : IDisposable
        {
            private readonly GPT_KV_NativeSlotCache? _cache;

            internal SessionPauseScope(GPT_KV_NativeSlotCache cache)
            {
                _cache = cache;
            }

            public void Dispose() => _cache?.ResumeFromPauseScope();
        }

        /// <summary>Native gpt_step slot cache: keeps the [24,1,1024,512] K/V arrays in managed memory.</summary>
        internal sealed class GPT_KV_NativeSlotCache : IDisposable
        {
            private const int PredictVocab = 1025;
            private const int SessionActive = 0;
            private const int SessionPaused = 1;
            private const int SessionEnded = 2;
            private readonly InferenceEngineV2 _owner;
            private readonly IGptStep _step;
            private readonly KvCacheBufferPool? _returnPool;
            private readonly bool _ownsK;
            private readonly bool _ownsV;
            private float[]? _k;
            private float[]? _v;
            private readonly float[] _kNew;
            private readonly float[] _vNew;
            private readonly float[] _logits;
            private readonly int _layers;
            private readonly int _seq;
            private readonly int _dim;
            private int _sessionState;
            private int _disposed;

            public GPT_KV_NativeSlotCache(InferenceEngineV2 owner, IGptStep step, float[] kData, float[] vData, bool ownsBuffers = false)
            {
                _owner = owner;
                _step = step;
                var shape = owner.GetKvCacheShape();
                _layers = shape[0];
                _seq = shape[2];
                _dim = shape[3];
                var k = TrimCache(kData, shape);
                var v = TrimCache(vData, shape);
                _k = k;
                _v = v;
                _returnPool = ownsBuffers ? owner._kvCachePool : null;
                _ownsK = ownsBuffers && ReferenceEquals(k, kData);
                _ownsV = ownsBuffers && ReferenceEquals(v, vData);
                _kNew = new float[_layers * _dim];
                _vNew = new float[_layers * _dim];
                _logits = new float[PredictVocab];
                _step.BeginDecodeSession();
            }

            /// <summary>
            /// encoder 输出整份 cache（常见 max_len=2000），而 gpt_step 容量为 1024；
            /// 把多余帧裁掉（[layers, batch, seq, dim] 布局，每段取前 seq 帧）。
            /// </summary>
            internal static float[] TrimCache(float[] data, int[] shape)
            {
                long expected = 1;
                foreach (var d in shape) expected *= d;
                if (data.LongLength == expected) return data;

                int layers = shape[0], batch = shape[1], seq = shape[2], dim = shape[3];
                long perBlockSrc = (data.LongLength / (long)layers) / batch;
                int srcSeq = (int)(perBlockSrc / dim);
                if (srcSeq < seq)
                    throw new InvalidOperationException(
                        $"encoder 输出的 cache ({srcSeq} 帧) 小于 gpt_step 声明的容量 ({seq} 帧)");

                var dst = new float[expected];
                int blockDst = seq * dim;
                int blockSrc = srcSeq * dim;
                for (int l = 0; l < layers; l++)
                    for (int b = 0; b < batch; b++)
                        Array.Copy(data, ((long)l * batch + b) * blockSrc,
                                   dst, ((long)l * batch + b) * blockDst, blockDst);
                return dst;
            }

            public (float[] Values, long[] Indices, float[]? Logits) Step(long token, long[] xLen, long[] yLen, int step,
                CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal)
            {
                var k = _k ?? throw new ObjectDisposedException(nameof(GPT_KV_NativeSlotCache));
                var v = _v ?? throw new ObjectDisposedException(nameof(GPT_KV_NativeSlotCache));
                long xl = xLen.Length > 0 ? xLen[0] : 0;
                long yl = yLen.Length > 0 ? yLen[0] : 0;
                long t0 = Stopwatch.GetTimestamp();
                var output = _step.Step(token, k, v, xl, yl, step, _kNew, _vNew, _logits, cancellationToken, priority);
                _owner.Stats.GptStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                _owner.Stats.GptSteps++;

                int w = (int)output.WriteIdx;
                if (w < 0 || w >= _seq)
                    throw new InvalidOperationException($"gpt_step slot 写入位置越界: {w} (seq={_seq})");
                int rowStride = _seq * _dim;
                for (int l = 0; l < _layers; l++)
                {
                    long dst = (long)l * rowStride + (long)w * _dim;
                    Array.Copy(output.KNew, (long)l * _dim, k, dst, _dim);
                    Array.Copy(output.VNew, (long)l * _dim, v, dst, _dim);
                }
                _owner.Stats.KvHandoffs++;
                return (output.TopkValues, output.TopkIndices, output.Logits);
            }

            public SessionPauseScope PauseSession(bool resumeOnDispose = true)
            {
                if (Interlocked.CompareExchange(ref _sessionState, SessionPaused, SessionActive) != SessionActive)
                    return default;

                _step.PauseDecodeSession();
                return resumeOnDispose ? new SessionPauseScope(this) : default;
            }

            internal void ResumeFromPauseScope()
            {
                if (Interlocked.CompareExchange(ref _sessionState, SessionActive, SessionPaused) == SessionPaused)
                    _step.ResumeDecodeSession();
            }

            public void Dispose()
            {
                if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
                int prevState = Interlocked.Exchange(ref _sessionState, SessionEnded);
                if (prevState == SessionActive)
                    _step.EndDecodeSession();
                var k = Interlocked.Exchange(ref _k, null);
                var v = Interlocked.Exchange(ref _v, null);
                if (_returnPool != null)
                {
                    if (_ownsK && k != null) _returnPool.Return(k);
                    if (_ownsV && v != null) _returnPool.Return(v);
                }
            }
        }

        /// <summary>
        /// Bounded exact-size buffer pool for GPT KV cache arrays (24 * 1024 * 512 floats = 48 MiB each).
        /// Avoids <see cref="ArrayPool{T}.Shared"/> (1M element cap) and <see cref="ArrayPool{T}.Create"/>
        /// (power-of-two rounding to 64 MiB that fails exact-length checks in gpt_step).
        /// </summary>
        internal sealed class KvCacheBufferPool : IDisposable
        {
            internal const int DefaultArrayLength = 24 * 1024 * 512;

            private readonly ConcurrentStack<float[]> _stack = new();
            private readonly int _maxRetained;
            private readonly int _arrayLength;
            private int _count;
            private int _disposed;

            public KvCacheBufferPool(int maxRetained, int arrayLength = DefaultArrayLength)
            {
                if (maxRetained < 0) throw new ArgumentOutOfRangeException(nameof(maxRetained));
                if (arrayLength <= 0) throw new ArgumentOutOfRangeException(nameof(arrayLength));
                _maxRetained = maxRetained;
                _arrayLength = arrayLength;
            }

            internal int MaxRetained => _maxRetained;
            internal int ArrayLength => _arrayLength;
            internal int Count => _stack.Count;
            internal long RetainedBytes => (long)_stack.Count * _arrayLength * sizeof(float);

            /// <summary>
            /// Releases idle retained KV-cache arrays down to <paramref name="keepCount"/> without
            /// disposing the pool or affecting any buffers currently rented by active inferences/retries.
            /// </summary>
            public int Trim(int keepCount = 0)
            {
                if (keepCount < 0) throw new ArgumentOutOfRangeException(nameof(keepCount));
                int released = 0;
                while (_stack.Count > keepCount && _stack.TryPop(out _))
                {
                    Interlocked.Decrement(ref _count);
                    released++;
                }
                return released;
            }

            public float[] Rent()
            {
                if (Volatile.Read(ref _disposed) == 0 && _stack.TryPop(out var buffer))
                {
                    Interlocked.Decrement(ref _count);
                    return buffer;
                }
                return GC.AllocateUninitializedArray<float>(_arrayLength);
            }

            public void Return(float[]? buffer)
            {
                if (buffer == null || buffer.Length != _arrayLength) return;
                if (Volatile.Read(ref _disposed) != 0) return;

                while (true)
                {
                    int current = Volatile.Read(ref _count);
                    if (current >= _maxRetained || Volatile.Read(ref _disposed) != 0)
                        return;
                    if (Interlocked.CompareExchange(ref _count, current + 1, current) == current)
                        break;
                }

                if (Volatile.Read(ref _disposed) != 0)
                {
                    Interlocked.Decrement(ref _count);
                    return;
                }

                _stack.Push(buffer);

                if (Volatile.Read(ref _disposed) != 0)
                    Clear();
            }

            public void Dispose()
            {
                if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
                Clear();
            }

            private void Clear()
            {
                while (_stack.TryPop(out _))
                    Interlocked.Decrement(ref _count);
            }
        }

        private interface IGptStepCache : IDisposable
        {
            /// <summary>跑一步 gpt_step 并更新 KV cache，返回下一步的 topk 分布及可选全词表 logits。</summary>
            (float[] Values, long[] Indices, float[]? Logits) Step(long token, long[] xLen, long[] yLen, int step,
                CancellationToken cancellationToken = default, BatchPriority priority = BatchPriority.Normal);

            /// <summary>Temporarily pauses the active decode session until the returned scope is disposed.</summary>
            SessionPauseScope PauseSession(bool resumeOnDispose = true);
        }

        /// <summary>
        /// 引用计数的模型后端持有者：由成功加载模型的引擎创建（初始引用计数 1），
        /// 共享实例通过 <see cref="Acquire"/> 增加引用；最后一个引用释放时一次性释放全部后端。
        /// </summary>
        internal sealed class SharedModelResources : IDisposable
        {
            private readonly IDisposable?[] _resources;
            private int _refCount = 1;

            public SharedModelResources(params IDisposable?[] resources)
            {
                _resources = resources ?? Array.Empty<IDisposable?>();
            }

            internal int RefCount => Volatile.Read(ref _refCount);

            public void Acquire()
            {
                while (true)
                {
                    int current = Volatile.Read(ref _refCount);
                    if (current <= 0)
                        throw new ObjectDisposedException(nameof(SharedModelResources));
                    if (Interlocked.CompareExchange(ref _refCount, current + 1, current) == current)
                        return;
                }
            }

            public void Release()
            {
                if (Interlocked.Decrement(ref _refCount) == 0)
                    DisposeResources();
            }

            public void Dispose() => Release();

            private void DisposeResources()
            {
                foreach (var resource in _resources)
                {
                    try { resource?.Dispose(); }
                    catch { /* best effort */ }
                }
            }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;

            SharedModelResources? resources;
            lock (_resourceLock)
            {
                resources = _sharedResources;
                _sharedResources = null;
            }

            if (resources != null)
            {
                resources.Release();
                return;
            }

            if (IsShared) return;
            DisposeLoadedBackends(null);
        }
    }
}

using System.Buffers;
using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Inference;

namespace AstraTTS.Core.Core
{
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
        /// 是否为共享模式。如果是共享模式，Dispose 不会释放 Session。
        /// </summary>
        public bool IsShared { get; set; } = false;

        internal void DebugLog(string message)
        {
            if (DebugMode) Console.WriteLine($"[V2] {message}");
        }

        private AstraTTS.Core.Config.TTSConfig? _config;

        // ============================================================
        // ONNX Sessions
        // ============================================================
        private InferenceSession? _sslSession;       // ssl.onnx (HuBERT)
        private ISslEncoder? _sslBackend;            // native SSL encoder (optional)
        private IBertEncoder? _bertBackend;          // native RoBERTa/BERT encoder (optional)
        private IGptEncoder? _gptEncoderBackend;     // native GPT text encoder (optional)
        private IGptStep? _gptStepBackend;           // native GPT step decoder (optional)
        private IV5CfmStep? _v5CfmStepBackend;       // native V5 CFM DiT step (optional)
        private InferenceSession? _bertSession;      // bert.onnx
        private InferenceSession? _vqEncoderSession; // vq_encoder.onnx
        private InferenceSession? _gptEncoderSession;// gpt_encoder.onnx
        private InferenceSession? _gptStepSession;   // gpt_step.onnx
        private InferenceSession? _sovitsSession;    // sovits.onnx
        private ISovits? _sovitsBackend;             // native v2ProPlus SoVITS (optional)
        private InferenceSession? _svSession;        // sv.onnx (ERes2NetV2, V2ProPlus)
        private InferenceSession? _cfmStepSession;   // cfm_step.onnx (V5 Flow Matching)
        private InferenceSession? _vocoderSession;   // vocoder_48k.onnx / vocoder.onnx (V5 48kHz Vocoder)
        private IV5Vocoder? _v5VocoderBackend;        // ONNX adapter or safetensors native implementation
        private IV5Frontend? _v5FrontendBackend;      // native STFT/mel frontend (optional)
        private IVqEncoder? _vqEncoderBackend;        // native VQ encoder (optional)
        private IV5CfmCondition? _cfmCondBackend;     // native cfm_cond (optional)
        private InferenceSession? _v5FrontendSession; // v5_frontend.onnx (32kHz 线性谱 + v5 mel)
        private InferenceSession? _v5EncpSession;     // v5_encp.onnx (decode_encp)
        private IV5Encp? _v5EncpBackend;             // native decode_encp (optional)

        // ============================================================
        // 模型配置
        // ============================================================
        private Config.V2ModelConfig? _modelConfig;
        private int _maxKvLen = 2000; // 默认值改为 2000，与 minimal_inference 一致
        private int[] _kvCacheShape = { 24, 1, 2000, 512 }; // 从模型动态获取
        private string _modelVersion = "v2";
        private bool _isProVersion = false;
        private bool _isV5 = false;
        /// <summary>DirectML EP 是否真的注册成功（原生库缺失时会降级为 CPU）。</summary>
        private bool _dmlAvailable = true;
        /// <summary>gpt_step 是否是“只回新帧”的 slot 版（tools/gpt_step_slot.py 产出）。</summary>
        private bool _gptSlotMode;
        /// <summary>cfm_step 是否带 mask 输入（导出时加了；老模型没有，只能走原形状）。</summary>
        private bool _cfmHasMask;
        private float[] _cfmAllOnesMask;
        /// <summary>调试用：上一次 cfm 的形状（变化时才打印一次）。</summary>
        private int _cfmTraceWork = -1;
        /// <summary>是否使用“条件外提”图（cfm_cond.onnx + 4 输入的 cfm_step.onnx）。</summary>
        private bool _cfmStaticCache;
        private InferenceSession _cfmCondSession;
        /// <summary>带 padding mask 的 cfm_step 变体（定长桶专用；不存在时不做桶）。</summary>
        private InferenceSession _cfmStepMaskedSession;
        /// <summary>声码器定长桶步长（0 = 不填充），以及声码器是否在 GPU 上。</summary>
        private int _vocoderBucketFrames;
        private bool _vocoderOnDml;
        /// <summary>DirectML 会话不是线程安全的：预热线程与合成线程必须串行。</summary>
        private readonly object _dmlGate = new();
        /// <summary>解析后的 cfm 定长桶步长（0 = 不填充）。</summary>
        private int _cfmBucketFrames;
        /// <summary>流式窗口形状是否已经预热过（进程内一次）。</summary>
        private bool _streamShapesWarm;

        // ============================================================
        // V5 参考（prompt）状态：由 TtsEngineV2.SetV5Prompt 一次性写入
        // ============================================================
        private long[]? _v5PromptSemantic;
        private long[]? _v5PromptPhones;
        private float[]? _v5ReferSpec;
        private int _v5ReferSpecLen;
        private float[]? _v5ReferMel;
        private int _v5ReferMelLen;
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
        public Config.V5Config V5Config => _v5Config;
        public bool IsLoaded => (_sslSession != null || _sslBackend != null) && (_sovitsSession != null || _sovitsBackend != null ||
            ((_cfmStepSession != null || _v5CfmStepBackend != null) && (_vocoderSession != null || _v5VocoderBackend != null) &&
             (_v5EncpSession != null || _v5EncpBackend != null) && (_v5FrontendSession != null || _v5FrontendBackend != null)));

        // ============================================================
        // Session 配置
        // ============================================================
        public SessionOptions CreateSessionOptions(AstraTTS.Core.Config.TTSConfig config, bool? useDmlOverride = null,
                                                   bool? spinOverride = null)
        {
            var options = new SessionOptions();
            bool useDml = useDmlOverride ?? config.UseDirectML;

            bool isMac = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX);

            // 线程配置 (与 Win/Linux 保持一致，由用户在 config 显式指定)
            options.IntraOpNumThreads = config.IntraOpNumThreads;
            options.InterOpNumThreads = config.InterOpNumThreads;
            options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;

            // 图优化级别（留空 = ORT_ENABLE_ALL）
            options.GraphOptimizationLevel = config.GraphOptimizationLevel switch
            {
                0 => GraphOptimizationLevel.ORT_DISABLE_ALL,
                1 => GraphOptimizationLevel.ORT_ENABLE_BASIC,
                _ => GraphOptimizationLevel.ORT_ENABLE_ALL
            };

            // 内存优化
            options.EnableCpuMemArena = true;

            // 开启后 ORT 会输出 EP 分配警告（例如 DML 把 shape 相关算子放回 CPU），
            // 是排查"GPU 是否真的生效"的唯一直接证据。
            if (config.DebugMode)
            {
                options.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING;
            }

            // mac 调度延迟较大，开启 spinning 反而能降低延迟；其余平台默认关闭（实测开启反而变慢）
            // spinOverride 是逐图覆盖（IntraOpSpinningByGraph）：gpt_step 这种百余次微秒级
            // 串行调用适合自旋，cfm/声码器这种大图不适合。
            string spinning = spinOverride.HasValue
                ? (spinOverride.Value ? "1" : "0")
                : (config.IntraOpAllowSpinning.HasValue
                    ? (config.IntraOpAllowSpinning.Value ? "1" : "0")
                    : (isMac ? "1" : "0"));
            options.AddSessionConfigEntry("session.intra_op.allow_spinning", spinning);

            if (useDml && System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows))
            {
                options.EnableMemoryPattern = false;
                // 用字符串 API 注册 DirectML：与 AppendExecutionProvider_DML 等价，但不依赖
                // Microsoft.ML.OnnxRuntime.DirectML 包（该包自 1.24.4 之后已停止发布）。
                // 原生库缺失时抛 OrtException，回退 CPU。
                try
                {
                    options.AppendExecutionProvider("DML", new Dictionary<string, string> { ["device_id"] = "0" });
                    DebugLog("DirectML 加速已启用");
                }
                catch (Exception ex)
                {
                    DebugLog($"⚠️ DirectML 不可用（当前 ORT 原生库未包含 DML EP），已回退 CPU: {ex.Message}");
                    _dmlAvailable = false;
                    options.EnableMemoryPattern = true;
                }
            }
            else if (isMac && config.UseCoreML)
            {
                options.EnableMemoryPattern = false;
                try
                {
                    var coremlOptions = new Dictionary<string, string>
                    {
                        ["EnableOnSubgraphs"] = (config.CoreMLFlags & 0x2) != 0 ? "1" : "0",
                        ["MLComputeUnits"] = (config.CoreMLFlags & 0x4) != 0 ? "ANEOnly" : "ALL",
                        ["ModelFormat"] = (config.CoreMLFlags & 0x10) != 0 ? "MLProgram" : "NeuralNetwork",
                        ["RequireStaticInputShapes"] = (config.CoreMLFlags & 0x8) != 0 ? "1" : "0",
                    };
                    options.AppendExecutionProvider("CoreML", coremlOptions);
                    DebugLog($"CoreML 加速已启用 (V2/macOS) flags=0x{config.CoreMLFlags:X}");
                }
                catch (Exception ex)
                {
                    DebugLog($"⚠️ CoreML 加速启用失败，已回退至 CPU: {ex.Message}");
                    options.EnableMemoryPattern = true;
                }
            }
            else
            {
                if (useDml)
                    DebugLog("DirectML 仅在 Windows 上可用，当前环境将回退至 CPU");
                options.EnableMemoryPattern = true;
            }

            return options;
        }

        private static int GetMacPerformanceCoreCount()
        {
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = "sysctl",
                    Arguments = "-n hw.perflevel0.physicalcpu",
                    RedirectStandardOutput = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                using var p = Process.Start(psi);
                if (p != null)
                {
                    string output = p.StandardOutput.ReadToEnd().Trim();
                    p.WaitForExit(500);
                    if (int.TryParse(output, out int v) && v > 0) return v;
                }
            }
            catch { }
            return Math.Max(1, Environment.ProcessorCount / 2);
        }

        // ============================================================
        // 模型加载
        // ============================================================
        public void LoadModels(string modelDir, AstraTTS.Core.Config.TTSConfig config, IBertEncoder? sharedBertBackend = null)
        {
            _config = config;
            this.DebugMode = config.DebugMode;

            var sw = Stopwatch.StartNew();
            Console.WriteLine($"[V2] 加载模型目录: {modelDir}");

            // 加载配置
            var configPath = Path.Combine(modelDir, "config.json");
            _modelConfig = Config.V2ModelConfig.Load(configPath);
            _maxKvLen = _modelConfig.ExportOptions?.MaxLen ?? 1000;
            _modelVersion = _modelConfig.Model?.Version ?? "v2";
            _isProVersion = _modelVersion.Contains("Pro", StringComparison.OrdinalIgnoreCase);
            _isV5 = _modelVersion.Contains("v5", StringComparison.OrdinalIgnoreCase) || (_modelConfig.Data?.SamplingRate == 48000);
            _v5Config = _modelConfig.V5 ?? new Config.V5Config();
            var graphs = _modelConfig.ExportOptions?.Graphs;

            string vocoderBackend = (config.V5VocoderBackend ?? "onnx").Trim();
            if (!vocoderBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !vocoderBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 V5 声码器后端 '{vocoderBackend}'，仅支持 onnx / safetensors");
            bool useNativeV5Vocoder = _isV5 && vocoderBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            if (!_isV5 && vocoderBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("safetensors 声码器后端仅支持 V5 模型");
            _v5VocoderBackend = null;

            string frontendBackend = (config.V5FrontendBackend ?? "onnx").Trim();
            if (!frontendBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !frontendBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 V5 前端后端 '{frontendBackend}'，仅支持 onnx / safetensors");
            bool useNativeV5Frontend = _isV5 && frontendBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            if (!_isV5 && frontendBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("safetensors 前端后端仅支持 V5 模型");
            _v5FrontendBackend = null;

            string vqBackend = (config.VqEncoderBackend ?? "onnx").Trim();
            if (!vqBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !vqBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 VQ 编码器后端 '{vqBackend}'，仅支持 onnx / safetensors");
            bool useNativeVqEncoder = vqBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            _vqEncoderBackend = null;

            string cfmCondBackend = (config.V5CfmCondBackend ?? "onnx").Trim();
            if (!cfmCondBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !cfmCondBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 cfm_cond 后端 '{cfmCondBackend}'，仅支持 onnx / safetensors");
            bool useNativeCfmCond = _isV5 && cfmCondBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            if (!_isV5 && cfmCondBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("safetensors cfm_cond 后端仅支持 V5 模型");
            _cfmCondBackend = null;

            string sslBackend = (config.SslBackend ?? "onnx").Trim();
            if (!sslBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !sslBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 SSL 后端 '{sslBackend}'，仅支持 onnx / safetensors");
            bool useNativeSsl = sslBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            _sslBackend = null;

            string bertBackend = (config.BertBackend ?? "onnx").Trim();
            if (!bertBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !bertBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 BERT 后端 '{bertBackend}'，仅支持 onnx / safetensors");
            bool useNativeBert = bertBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            _bertBackend = null;

            string gptEncoderBackend = (config.GptEncoderBackend ?? "onnx").Trim();
            if (!gptEncoderBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !gptEncoderBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 GPT Encoder 后端 '{gptEncoderBackend}'，仅支持 onnx / safetensors");
            bool useNativeGptEncoder = gptEncoderBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            _gptEncoderBackend = null;

            string gptStepBackend = (config.GptStepBackend ?? "onnx").Trim();
            if (!gptStepBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !gptStepBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 GPT Step 后端 '{gptStepBackend}'，仅支持 onnx / safetensors");
            bool useNativeGptStep = gptStepBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            _gptStepBackend = null;

            string sovitsBackend = (config.SovitsBackend ?? "onnx").Trim();
            if (!sovitsBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !sovitsBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 SoVITS 后端 '{sovitsBackend}'，仅支持 onnx / safetensors");
            bool useNativeSovits = !_isV5 && sovitsBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            if (_isV5 && sovitsBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("safetensors SoVITS 后端仅支持 v2ProPlus/v2 模型");
            _sovitsBackend = null;

            string cfmStepBackend = (config.V5CfmStepBackend ?? "onnx").Trim();
            if (!cfmStepBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !cfmStepBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 cfm_step 后端 '{cfmStepBackend}'，仅支持 onnx / safetensors");
            bool useNativeCfmStep = _isV5 && cfmStepBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            if (!_isV5 && cfmStepBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("safetensors cfm_step 后端仅支持 V5 模型");
            _v5CfmStepBackend = null;

            string encpBackend = (config.V5EncpBackend ?? "onnx").Trim();
            if (!encpBackend.Equals("onnx", StringComparison.OrdinalIgnoreCase) &&
                !encpBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"未知的 v5_encp 后端 '{encpBackend}'，仅支持 onnx / safetensors");
            bool useNativeV5Encp = _isV5 && encpBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase);
            if (!_isV5 && encpBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("safetensors v5_encp 后端仅支持 V5 模型");
            _v5EncpBackend = null;

            Console.WriteLine($"[V2] 模型版本: {_modelVersion} (IsV5: {_isV5}), 采样率: {SamplingRate}Hz, KV-Cache 最大长度: {_maxKvLen}");

            // fp16 权重图靠 ORT 在加载时把 Cast(fp16->fp32) 常量折叠。
            // 若用户把 GraphOptimizationLevel 设为 0，这些 Cast 会在每次推理时展开成
            // 完整 fp32 权重副本，内存与耗时都会爆炸，必须显式告警。
            if (_modelConfig.ExportOptions?.UsesFp16Weights == true && config.GraphOptimizationLevel == 0)
            {
                Console.WriteLine("[V2] ⚠️ 模型以 fp16 权重导出，但 GraphOptimizationLevel=0 会禁用常量折叠，" +
                                  "导致每次推理都重新展开 fp32 权重（极慢且占用大量内存）。请把 " +
                                  "GraphOptimizationLevel 设为 1 或 2。");
            }

            // 并行加载所有模型
            // 并行加载所有模型。每个会话单独选择执行提供者与线程数：
            //   * DirectML 在 cfm_step / 声码器 这类大张量卷积图上稳态快 17~20 倍，
            //     但 gpt_step 是 batch=1 的百余次序贯小 kernel，GPU 反而吃亏；
            //   * 所以 DirectMLSessions 默认只开 cfm / vocoder / encp。
            // 加载失败时逐级降级：DML → CPU(ALL) → CPU(BASIC)，避免一张图拖垮整个模型目录。
            var dmlTags = config.DirectMLSessions;
            if (config.UseDirectML && (dmlTags == null || dmlTags.Count == 0))
            {
                dmlTags = new List<string> { "cfm", "vocoder", "encp" };
            }

            bool UseDmlFor(string tag)
                => config.UseDirectML && dmlTags != null && dmlTags.Contains(tag, StringComparer.OrdinalIgnoreCase);

            var optionsCache = new System.Collections.Concurrent.ConcurrentDictionary<(bool dml, bool basic, int threads, bool? spin), SessionOptions>();
            SessionOptions OptFor(string tag, bool useDml, bool basic)
            {
                int threads = config.IntraOpNumThreads;
                if (config.IntraOpThreadsByGraph != null &&
                    config.IntraOpThreadsByGraph.TryGetValue(tag, out int custom) && custom > 0)
                {
                    threads = custom;
                }
                else if (tag == "gpt_step" && config.IntraOpNumThreads == 0)
                {
                    // 自回归单步是 batch=1 的 GEMV + 48 套 ScatterElements：
                    // 实测本机 18 线程 28.5ms/step、8 线程 24.6ms/step（线程再多只能抢同步）。
                    threads = Math.Min(8, Environment.ProcessorCount);
                }

                // 自旋：gpt_step 这种百余次微秒级串行调用能直接接住下一个 Run（13.6 → 11.0 ms/step），
                // 而 cfm/声码器这种大图自旋会抢核，所以支持逐图覆盖（未列举 = 用全局默认）。
                bool? spin = null;
                if (config.IntraOpSpinningByGraph != null &&
                    config.IntraOpSpinningByGraph.TryGetValue(tag, out bool tagSpin))
                {
                    spin = tagSpin;
                }

                return optionsCache.GetOrAdd((useDml, basic, threads, spin), k =>
                {
                    var opt = CreateSessionOptions(config, k.dml, k.spin);
                    opt.IntraOpNumThreads = k.threads;
                    if (k.basic) opt.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_BASIC;
                    return opt;
                });
            }

            InferenceSession LoadSession(string path, string tag)
            {
                var attempts = new[]
                {
                    (dml: UseDmlFor(tag), basic: false),
                    (dml: false, basic: false),
                    (dml: false, basic: true),
                };
                Exception last = null;
                foreach (var (dml, basic) in attempts.Distinct())
                {
                    var opt = OptFor(tag, dml, basic);
                    try
                    {
                        var session = new InferenceSession(path, opt);
                        if (dml && _dmlAvailable) DebugLog($"{tag} 已启用 DirectML");
                        return session;
                    }
                    catch (Exception ex)
                    {
                        last = ex;
                        if (basic && !dml) break; // 最后一档，直接抛
                        Console.WriteLine($"[V2] ⚠️ {tag} 加载失败 (dml={dml}, {opt.GraphOptimizationLevel})，尝试降级: " +
                                          ex.Message.Trim().Split('\n')[0]);
                    }
                }
                throw last!;
            }

            var tasks = new List<Action>();
            if (useNativeGptStep)
            {
                var gptStepSafetensorsPath = Path.Combine(modelDir, "gpt_step.safetensors");
                if (!File.Exists(gptStepSafetensorsPath))
                    throw new FileNotFoundException($"safetensors GPT Step 模型缺少权重: {gptStepSafetensorsPath}");
                tasks.Add(() =>
                {
                    _gptStepBackend = SafetensorsGptStepLoader.LoadAny(gptStepSafetensorsPath);
                    Console.WriteLine($"[V2] safetensors GPT Step 已加载（{_gptStepBackend.ComputeBackend}）");
                });
            }
            else
            {
                tasks.Add(() => _gptStepSession = LoadSession(Path.Combine(modelDir, "gpt_step.onnx"), "gpt_step"));
            }
            if (useNativeGptEncoder)
            {
                var gptEncoderSafetensorsPath = Path.Combine(modelDir, "gpt_encoder.safetensors");
                if (!File.Exists(gptEncoderSafetensorsPath))
                    throw new FileNotFoundException($"safetensors GPT Encoder 模型缺少权重: {gptEncoderSafetensorsPath}");
                tasks.Add(() =>
                {
                    _gptEncoderBackend = SafetensorsGptEncoder.Load(gptEncoderSafetensorsPath);
                    Console.WriteLine($"[V2] safetensors GPT Encoder 已加载（{_gptEncoderBackend.ComputeBackend}）");
                });
            }
            else
            {
                tasks.Add(() => _gptEncoderSession = LoadSession(Path.Combine(modelDir, "gpt_encoder.onnx"), "gpt"));
            }
            if (useNativeBert)
            {
                tasks.Add(() =>
                {
                    if (sharedBertBackend != null)
                    {
                        _bertBackend = sharedBertBackend;
                    }
                    else
                    {
                        var bertSafetensorsPath = Path.Combine(modelDir, "bert.safetensors");
                        if (!File.Exists(bertSafetensorsPath))
                            throw new FileNotFoundException($"safetensors BERT 模型缺少权重: {bertSafetensorsPath}");
                        _bertBackend = SafetensorsBertEncoder.Load(bertSafetensorsPath);
                        Console.WriteLine($"[V2] safetensors BERT (RoBERTa) 已加载（{_bertBackend.ComputeBackend}）");
                    }
                });
            }
            else
            {
                tasks.Add(() => _bertSession = LoadSession(Path.Combine(modelDir, "bert.onnx"), "bert"));
            }
            if (useNativeSsl)
            {
                var sslSafetensorsPath = Path.Combine(modelDir, "ssl.safetensors");
                if (!File.Exists(sslSafetensorsPath))
                    throw new FileNotFoundException($"safetensors SSL 模型缺少权重: {sslSafetensorsPath}");
                tasks.Add(() =>
                {
                    _sslBackend = SafetensorsSslEncoder.Load(sslSafetensorsPath);
                    Console.WriteLine($"[V2] safetensors SSL (HuBERT) 已加载（{_sslBackend.ComputeBackend}）");
                });
            }
            else
            {
                tasks.Add(() => _sslSession = LoadSession(Path.Combine(modelDir, "ssl.onnx"), "ssl"));
            }
            if (useNativeVqEncoder)
            {
                var vqSafetensorsPath = Path.Combine(modelDir, "vq_encoder.safetensors");
                if (!File.Exists(vqSafetensorsPath))
                    throw new FileNotFoundException($"safetensors VQ 编码器缺少权重: {vqSafetensorsPath}");
                tasks.Add(() =>
                {
                    _vqEncoderBackend = SafetensorsVqEncoder.Load(vqSafetensorsPath);
                    Console.WriteLine($"[V2] safetensors VQ 编码器已加载（{_vqEncoderBackend.ComputeBackend}）");
                });
            }
            else
            {
                tasks.Add(() => _vqEncoderSession = LoadSession(Path.Combine(modelDir, "vq_encoder.onnx"), "vq"));
            }

            var sovitsPath = Path.Combine(modelDir, "sovits.onnx");
            if (!_isV5)
            {
                if (useNativeSovits)
                {
                    var sovitsSafetensors = Path.Combine(modelDir, "sovits.safetensors");
                    if (!File.Exists(sovitsSafetensors))
                        throw new FileNotFoundException($"safetensors SoVITS 模型缺少权重: {sovitsSafetensors}");
                    int sovitsThreads = config.IntraOpNumThreads > 0
                        ? config.IntraOpNumThreads
                        : Environment.ProcessorCount;
                    tasks.Add(() =>
                    {
                        _sovitsBackend = SafetensorsSovits.Load(sovitsSafetensors, sovitsThreads);
                        Console.WriteLine($"[V2] safetensors SoVITS 已加载（{_sovitsBackend.ComputeBackend}，32 kHz）");
                    });
                }
                else if (File.Exists(sovitsPath))
                {
                    tasks.Add(() => _sovitsSession = LoadSession(sovitsPath, "sovits"));
                }
            }

            var cfmPath = Path.Combine(modelDir, graphs?.CfmStep ?? "cfm_step.onnx");
            if (useNativeCfmStep)
            {
                var cfmSafetensorsPath = Path.Combine(modelDir, "cfm_step.safetensors");
                if (!File.Exists(cfmSafetensorsPath))
                    throw new FileNotFoundException($"safetensors CFM DiT 模型缺少权重: {cfmSafetensorsPath}");
                tasks.Add(() =>
                {
                    _v5CfmStepBackend = SafetensorsV5CfmStep.Load(cfmSafetensorsPath);
                    Console.WriteLine($"[V5] safetensors CFM DiT 已加载（{_v5CfmStepBackend.ComputeBackend}）");
                });
            }
            else if (File.Exists(cfmPath))
            {
                tasks.Add(() => _cfmStepSession = LoadSession(cfmPath, "cfm"));
            }

            var vocoderPath = Path.Combine(modelDir, graphs?.Vocoder ?? "vocoder_48k.onnx");
            if (!File.Exists(vocoderPath))
            {
                vocoderPath = Path.Combine(modelDir, "vocoder.onnx");
            }
            if (useNativeV5Vocoder)
            {
                var safetensorsPath = Path.Combine(modelDir, "vocoder.safetensors");
                if (!File.Exists(safetensorsPath))
                    throw new FileNotFoundException($"V5 safetensors 后端缺少声码器权重: {safetensorsPath}");
                int blasThreads = config.IntraOpNumThreads > 0
                    ? config.IntraOpNumThreads
                    : Environment.ProcessorCount;
                tasks.Add(() =>
                {
                    _v5VocoderBackend = SafetensorsV5Vocoder.Load(safetensorsPath, blasThreads);
                    Console.WriteLine($"[V5] safetensors 声码器已加载（{_v5VocoderBackend.ComputeBackend}，48 kHz）");
                });
            }
            else if (File.Exists(vocoderPath))
            {
                tasks.Add(() => _vocoderSession = LoadSession(vocoderPath, "vocoder"));
            }

            if (_isV5)
            {
                if (useNativeV5Frontend)
                {
                    var frontendSafetensors = Path.Combine(modelDir, "v5_frontend.safetensors");
                    if (!File.Exists(frontendSafetensors))
                        throw new FileNotFoundException($"V5 safetensors 前端缺少权重: {frontendSafetensors}");
                    tasks.Add(() =>
                    {
                        _v5FrontendBackend = SafetensorsV5Frontend.Load(frontendSafetensors);
                        Console.WriteLine($"[V5] safetensors 参考音频前端已加载（{_v5FrontendBackend.ComputeBackend}）");
                    });
                }
                else
                {
                    var frontendPath = Path.Combine(modelDir, graphs?.Frontend ?? "v5_frontend.onnx");
                    if (!File.Exists(frontendPath))
                        throw new FileNotFoundException($"V5 模型缺少参考音频前端图: {frontendPath}");
                    tasks.Add(() => _v5FrontendSession = LoadSession(frontendPath, "frontend"));
                }

                if (useNativeV5Encp)
                {
                    var encpSafetensors = Path.Combine(modelDir, "v5_encp.safetensors");
                    if (!File.Exists(encpSafetensors))
                        throw new FileNotFoundException($"V5 safetensors 条件编码器缺少权重: {encpSafetensors}");
                    tasks.Add(() =>
                    {
                        _v5EncpBackend = SafetensorsV5Encp.Load(encpSafetensors);
                        Console.WriteLine($"[V5] safetensors 条件编码器已加载（{_v5EncpBackend.ComputeBackend}）");
                    });
                }
                else
                {
                    var encpPath = Path.Combine(modelDir, graphs?.Encp ?? "v5_encp.onnx");
                    if (!File.Exists(encpPath))
                        throw new FileNotFoundException($"V5 模型缺少条件编码器: {encpPath}");
                    tasks.Add(() => _v5EncpSession = LoadSession(encpPath, "encp"));
                }
            }

            Parallel.Invoke(tasks.ToArray());

            if (_isV5 && !useNativeV5Vocoder && _vocoderSession != null)
                _v5VocoderBackend = new OnnxV5VocoderAdapter(this, _vocoderSession);

            // 带 mask 的 cfm_step 才支持定长桶（屏蔽填充帧），老模型只能走原形状
            _cfmHasMask = _cfmStepSession != null && _cfmStepSession.InputMetadata.ContainsKey("mask");
            _cfmStaticCache = useNativeCfmStep || (_cfmStepSession != null && _cfmStepSession.InputMetadata.ContainsKey("static"));
            if (_cfmStaticCache)
            {
                if (useNativeCfmCond)
                {
                    var condSafetensors = Path.Combine(modelDir, "cfm_cond.safetensors");
                    if (!File.Exists(condSafetensors))
                        throw new FileNotFoundException($"safetensors cfm_cond 缺少权重: {condSafetensors}");
                    _cfmCondBackend = SafetensorsV5CfmCondition.Load(condSafetensors);
                    Console.WriteLine($"[V5] safetensors cfm_cond 已加载（{_cfmCondBackend.ComputeBackend}）");
                }
                else
                {
                    var condPath = Path.Combine(modelDir, graphs?.CfmCond ?? "cfm_cond.onnx");
                    if (File.Exists(condPath))
                    {
                        _cfmCondSession = LoadSession(condPath, "cfm_cond");
                        Console.WriteLine("[V5] cfm 条件外提：静态条件只算一次/句（steps 内不再跑 text_embed）");
                    }
                    else
                    {
                        throw new FileNotFoundException($"cfm_step 需要 cfm_cond.onnx 预计算条件: {condPath}");
                    }
                }
                var maskedPath = Path.Combine(modelDir, graphs?.CfmStepMasked ?? "cfm_step_masked.onnx");
                // DML 上优先用“attention 已融合成 MultiHeadAttention”的变体：
                // 与 mask 版逐比特等价（tools/onnx_fuse_mha.py 验证 rel=0），
                // 但把每层 10~15 个串联算子换成 1 个 DML 原生 kernel。
                var maskedFusedPath = Path.Combine(modelDir, "cfm_step_masked_mha.onnx");
                if (!useNativeCfmStep && UseDmlFor("cfm") && File.Exists(maskedFusedPath))
                {
                    _cfmStepMaskedSession = LoadSession(maskedFusedPath, "cfm");
                    Console.WriteLine("[V5] cfm_step_masked_mha 已加载（attention 融合，DirectML 上 −4.5%/步）");
                }
                else if (!useNativeCfmStep && File.Exists(maskedPath))
                {
                    _cfmStepMaskedSession = LoadSession(maskedPath, "cfm");
                    Console.WriteLine("[V5] cfm_step_masked 已加载（可用定长桶，padding 数值等价 3e-7）");
                }
            }
            if (_cfmStepSession != null)
            {
                Console.WriteLine(_cfmHasMask
                    ? "[V5] cfm_step 支持 padding mask（可配合 DirectML 定长桶）"
                    : "[V5] cfm_step 无 mask 输入（旧版导出）：不能填充到定长桶");
            }
            else if (useNativeCfmStep)
            {
                Console.WriteLine("[V5] cfm_step 为 native 后端：不支持 padding mask（走原形状）");
            }

            int? bucketCfg = config.CfmBucketFrames;
            if (useNativeCfmStep) bucketCfg = 0;
            if (bucketCfg == null && config.UseDirectML && UseDmlFor("cfm")) bucketCfg = 64;
            _cfmBucketFrames = bucketCfg ?? 0;
            if (_cfmBucketFrames > 0)
            {
                if (_cfmStepMaskedSession == null)
                {
                    Console.WriteLine("[V5] ⚠️ 配置了 CfmBucketFrames 但没有 cfm_step_masked.onnx，已忽略（填充会改变输出）");
                    _cfmBucketFrames = 0;
                }
                else
                {
                    Console.WriteLine($"[V5] cfm 定长桶: {_cfmBucketFrames} 帧（DirectML 下可避免每句重编译 shader）");
                }
            }

            _vocoderOnDml = !useNativeV5Vocoder && config.UseDirectML && UseDmlFor("vocoder");
            int? vocBucketCfg = config.VocoderBucketFrames;
            if (vocBucketCfg == null && _vocoderOnDml) vocBucketCfg = 64;
            _vocoderBucketFrames = useNativeV5Vocoder ? 0 : vocBucketCfg ?? 0;
            if (_vocoderBucketFrames > 0)
                Console.WriteLine($"[V5] 声码器定长桶: {_vocoderBucketFrames} 帧（padding 只影响最后 ~100 ms）");

            if (config.UseDirectML && config.DirectMLWarmupFrames is { Count: > 0 } warmup)
            {
                var frames = warmup.ToArray();
                Console.WriteLine($"[V5] DirectML 预热 {frames.Length} 个桶（后台）: {string.Join(", ", frames)}");
                Task.Run(() => WarmUpDirectML(frames));
            }

            if (_sovitsSession != null || _sovitsBackend != null)
                Console.WriteLine("[V2] SoVITS 模型已加载");
            if (_isV5)
            {
                if ((_cfmStepSession != null || _v5CfmStepBackend != null) && (_vocoderSession != null || _v5VocoderBackend != null) &&
                    (_v5EncpSession != null || _v5EncpBackend != null) && (_v5FrontendSession != null || _v5FrontendBackend != null))
                    Console.WriteLine($"[V5] 条件流匹配 (DiT 单步) + 条件编码器 + 48kHz {_v5VocoderBackend?.ComputeBackend ?? "ONNX"} 声码器已加载 (steps={_modelConfig.ExportOptions?.SampleSteps ?? 4}, cfg={_modelConfig.ExportOptions?.CfgRate ?? 0f})");
                else
                    Console.WriteLine("[V5] ⚠️ V5 子图不完整，推理将不可用");
            }

            // 加载 SV 模型 (V2ProPlus 需要)
            if (_isProVersion)
            {
                var svPath = Path.Combine(modelDir, "sv.onnx");
                if (File.Exists(svPath))
                {
                    _svSession = LoadSession(svPath, "sv");
                    Console.WriteLine("[V2] SV 模型 (ERes2NetV2) 已加载");
                }
                else
                {
                    Console.WriteLine("[V2] ⚠️ 未找到 sv.onnx，V2ProPlus 颠音功能可能受限");
                }
            }

            // 从 gpt_step 模型获取实际的 KV Cache 形状
            if (useNativeGptStep)
            {
                _gptSlotMode = true;
                _kvCacheShape = new[] { 24, 1, 512, 512 };
                _maxKvLen = 512;
                Console.WriteLine("[V2] gpt_step 为 native slot 版：每步只回新帧，KV cache 由引擎自持");
            }
            else
            try
            {
                // slot 版图（tools/gpt_step_slot.py）只回每层新帧，KV cache 由引擎自持
                _gptSlotMode = _gptStepSession!.OutputMetadata.ContainsKey("k_new");
                if (_gptSlotMode)
                    Console.WriteLine("[V2] gpt_step 为 slot 版：每步只回新帧，KV cache 由引擎自持（零拷贝）");

                var kCacheInput = _gptStepSession!.InputMetadata["k_cache"];
                var dims = kCacheInput.Dimensions;
                if (dims.Length == 4)
                {
                    // 处理动态维度：ONNX 用 -1 表示动态维度，需要替换为实际值
                    int layers = dims[0] > 0 ? dims[0] : 24;      // 层数
                    int batchSize = dims[1] > 0 ? dims[1] : 1;    // 批次大小，通常为 1
                    int maxLen = dims[2] > 0 ? dims[2] : 2000;    // 最大序列长度
                    int headDim = dims[3] > 0 ? dims[3] : 512;    // 注意力头维度

                    _kvCacheShape = new[] { layers, batchSize, maxLen, headDim };
                    _maxKvLen = maxLen;
                    Console.WriteLine($"[V2] KV Cache 形状: [{layers}, {batchSize}, {maxLen}, {headDim}] (原始: [{dims[0]}, {dims[1]}, {dims[2]}, {dims[3]}])");
                    if (maxLen > 640)
                    {
                        double mb = (double)layers * batchSize * maxLen * headDim * 4 / 1048576;
                        Console.WriteLine($"[V2] ⓘ KV Cache 每份 {mb:F0} MB，每个自回归步都要读写一遍（K/V 共 2 份）。" +
                                          "若单句不太长，可用 tools/shrink_gpt_kv.py --cache-len 512 缩容，" +
                                          "实测自回归部分快 ~37%。");
                    }
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[V2] ⚠️ 无法从模型读取 KV Cache 形状，使用默认值: {ex.Message}");
            }

            bool nativeWarmup = _isV5 &&
                !string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_NATIVE_WARMUP"), "0", StringComparison.OrdinalIgnoreCase) &&
                (useNativeCfmStep || useNativeV5Encp || useNativeV5Vocoder || useNativeCfmCond || useNativeGptEncoder);
            if (nativeWarmup)
                WarmUpNativeV5(useNativeV5Vocoder, sharedBertBackend != null);
            bool nativeWarmupV2 = !_isV5 &&
                !string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_NATIVE_WARMUP"), "0", StringComparison.OrdinalIgnoreCase) &&
                (useNativeSovits || useNativeGptStep || useNativeGptEncoder || useNativeSsl || useNativeVqEncoder || useNativeBert);
            if (nativeWarmupV2)
                WarmUpNativeV2(useNativeSovits, useNativeGptStep, useNativeGptEncoder, useNativeSsl, useNativeVqEncoder, useNativeBert, sharedBertBackend != null);

            sw.Stop();
            Console.WriteLine($"[V2] 模型加载完成，耗时: {sw.ElapsedMilliseconds}ms");
        }

        /// <summary>
        /// 从另一个实例共享模型会话
        /// </summary>
        public void ShareModelsFrom(InferenceEngineV2 other)
        {
            _sslSession = other._sslSession;
            _sslBackend = other._sslBackend;
            _bertSession = other._bertSession;
            _bertBackend = other._bertBackend;
            _vqEncoderSession = other._vqEncoderSession;
            _gptEncoderSession = other._gptEncoderSession;
            _gptEncoderBackend = other._gptEncoderBackend;
            _gptStepSession = other._gptStepSession;
            _gptStepBackend = other._gptStepBackend;
            _gptSlotMode = other._gptSlotMode;
            _sovitsSession = other._sovitsSession;
            _sovitsBackend = other._sovitsBackend;
            _svSession = other._svSession;
            _cfmStepSession = other._cfmStepSession;
            _v5CfmStepBackend = other._v5CfmStepBackend;
            _vocoderSession = other._vocoderSession;
            _v5VocoderBackend = other._v5VocoderBackend;
            _v5FrontendBackend = other._v5FrontendBackend;
            _vqEncoderBackend = other._vqEncoderBackend;
            _cfmCondBackend = other._cfmCondBackend;
            _v5FrontendSession = other._v5FrontendSession;
            _v5EncpSession = other._v5EncpSession;
            _v5EncpBackend = other._v5EncpBackend;
            _modelConfig = other._modelConfig;
            _maxKvLen = other._maxKvLen;
            _kvCacheShape = other._kvCacheShape;
            _modelVersion = other._modelVersion;
            _isProVersion = other._isProVersion;
            _isV5 = other._isV5;
            _v5Config = other._v5Config;
            _v5PromptSemantic = other._v5PromptSemantic;
            _v5PromptPhones = other._v5PromptPhones;
            _v5ReferSpec = other._v5ReferSpec;
            _v5ReferSpecLen = other._v5ReferSpecLen;
            _v5ReferMel = other._v5ReferMel;
            _v5ReferMelLen = other._v5ReferMelLen;
            _config = other._config;
            IsShared = true;
        }

        // ============================================================
        // SSL 特征提取 (HuBERT)
        // ============================================================
        public float[] ExtractSSL(float[] audio16k)
        {
            if (_sslBackend != null)
            {
                var nativeSsl = _sslBackend.Extract(audio16k);
                DebugLog($"SSL 输出（native）: [1, 768, {nativeSsl.Length / 768}]");
                return nativeSsl;
            }
            if (_sslSession == null) throw new InvalidOperationException("SSL 模型未加载");

            var inputTensor = new DenseTensor<float>(audio16k, new[] { 1, audio16k.Length });
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("audio", inputTensor)
            };

            using var results = _sslSession.Run(inputs);
            var output = results.First().AsTensor<float>();

            // 输出形状: [1, 768, T]
            DebugLog($"SSL 输出形状: [1, {output.Dimensions[1]}, {output.Dimensions[2]}]");

            return output.ToArray();
        }

        // ============================================================
        // VQ 编码
        // ============================================================
        public long[] EncodeVQ(float[] sslContent)
        {
            if (_vqEncoderBackend != null)
            {
                var nativeCodes = _vqEncoderBackend.Encode(sslContent);
                DebugLog($"VQ 编码输出（native）: {nativeCodes.Length} tokens");
                return nativeCodes;
            }
            if (_vqEncoderSession == null) throw new InvalidOperationException("VQ Encoder 未加载");

            int T = sslContent.Length / 768;
            var inputTensor = new DenseTensor<float>(sslContent, new[] { 1, 768, T });
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("ssl_content", inputTensor)
            };

            using var results = _vqEncoderSession.Run(inputs);
            var codes = results.First().AsTensor<long>();

            DebugLog($"VQ 编码输出: {codes.Dimensions[2]} tokens");

            // 返回 [T] 形状的 codes
            return codes.ToArray();
        }

        // ============================================================
        // BERT 特征提取
        // ============================================================
        private (float[] TopkValues, long[] TopkIndices, float[] KCache, float[] VCache, long[] XLen, long[] YLen)
            RunGptEncoder(long[] phonemeIds, long[] promptCodes, float[,] bertFeature)
        {
            if (_gptEncoderBackend != null)
            {
                var enc = _gptEncoderBackend.Encode(phonemeIds, promptCodes, Flatten(bertFeature));
                return (enc.TopkValues, enc.TopkIndices, enc.KCache, enc.VCache, enc.XLen, enc.YLen);
            }
            if (_gptEncoderSession == null) throw new InvalidOperationException("GPT Encoder 模型未加载");
            int textLen = phonemeIds.Length;
            int promptLen = promptCodes.Length;
            int bertDim = bertFeature.GetLength(0);
            int totalBertLen = bertFeature.GetLength(1);
            var encoderInputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("phoneme_ids", new DenseTensor<long>(phonemeIds, new[] { 1, textLen })),
                NamedOnnxValue.CreateFromTensor("prompts", new DenseTensor<long>(promptCodes, new[] { 1, promptLen })),
                NamedOnnxValue.CreateFromTensor("bert_feature", new DenseTensor<float>(Flatten(bertFeature), new[] { 1, bertDim, totalBertLen }))
            };
            using var encoderResults = _gptEncoderSession.Run(encoderInputs);
            return (
                encoderResults.First(r => r.Name == "topk_values").AsTensor<float>().ToArray(),
                encoderResults.First(r => r.Name == "topk_indices").AsTensor<long>().ToArray(),
                encoderResults.First(r => r.Name == "k_cache").AsTensor<float>().ToArray(),
                encoderResults.First(r => r.Name == "v_cache").AsTensor<float>().ToArray(),
                encoderResults.First(r => r.Name == "x_len").AsTensor<long>().ToArray(),
                encoderResults.First(r => r.Name == "y_len").AsTensor<long>().ToArray());
        }

        public float[] ExtractBERT(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
        {            if (_bertBackend != null)
            {
                var nativeHidden = _bertBackend.Encode(inputIds, attentionMask, tokenTypeIds);
                DebugLog($"BERT 输出形状（native）: [1, {inputIds.Length}, {nativeHidden.Length / Math.Max(1, inputIds.Length)}]");
                return nativeHidden;
            }
            if (_bertSession == null) throw new InvalidOperationException("BERT 模型未加载");

            int seqLen = inputIds.Length;
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(inputIds, new[] { 1, seqLen })),
                NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(attentionMask, new[] { 1, seqLen })),
                NamedOnnxValue.CreateFromTensor("token_type_ids", new DenseTensor<long>(tokenTypeIds, new[] { 1, seqLen }))
            };

            using var results = _bertSession.Run(inputs);
            var hiddenStates = results.First().AsTensor<float>();

            DebugLog($"BERT 输出形状: [{hiddenStates.Dimensions[0]}, {hiddenStates.Dimensions[1]}, {hiddenStates.Dimensions[2]}]");

            return hiddenStates.ToArray();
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
            if (_svSession == null)
            {
                DebugLog("SV 模型未加载，无法提取说话人嵌入");
                return null;
            }

            // 1. 计算 FBank 特征
            var fbank = ComputeFBank(audio16k);
            int numFrames = fbank.GetLength(0);
            int numMelBins = fbank.GetLength(1);

            // 2. 运行 SV 模型
            var fbankTensor = new DenseTensor<float>(Flatten(fbank), new[] { 1, numFrames, numMelBins });
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("fbank_feat", fbankTensor)
            };

            using var results = _svSession.Run(inputs);
            var svEmb = results.First().AsTensor<float>().ToArray();

            DebugLog($"说话人嵌入提取完成: {svEmb.Length} 维");

            // 3. 处理维度 (确保 20480 维)
            const int expectedDim = 20480;
            if (svEmb.Length != expectedDim)
            {
                var padded = new float[expectedDim];
                Array.Copy(svEmb, padded, Math.Min(svEmb.Length, expectedDim));
                return padded;
            }

            return svEmb;
        }

        // ============================================================
        // Top-K 采样
        // ============================================================
        private long SampleTopK(float[] topkValues, long[] topkIndices, float temperature = 1.0f)
        {
            int k = topkValues.Length;

            // 应用温度
            if (Math.Abs(temperature - 1.0f) > 0.001f)
            {
                for (int i = 0; i < k; i++)
                {
                    topkValues[i] /= temperature;
                }
            }

            // Softmax
            float maxVal = topkValues.Max();
            float sum = 0;
            for (int i = 0; i < k; i++)
            {
                topkValues[i] = MathF.Exp(topkValues[i] - maxVal);
                sum += topkValues[i];
            }
            for (int i = 0; i < k; i++)
            {
                topkValues[i] /= sum;
            }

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

        // ============================================================
        // 流式推理 (生成器模式)
        // ============================================================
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
            float speed = 1.0f, int chunkSize = 24)
        {
            options = ApplyConfig(options);
            if ((_gptEncoderSession == null && _gptEncoderBackend == null) || (_gptStepSession == null && _gptStepBackend == null) || (!_isV5 && _sovitsSession == null && _sovitsBackend == null))
                throw new InvalidOperationException("模型未加载");
            if (_isV5 && ((_cfmStepSession == null && _v5CfmStepBackend == null) || (_vocoderSession == null && _v5VocoderBackend == null) ||
                          (_v5EncpSession == null && _v5EncpBackend == null)))
                throw new InvalidOperationException("V5 子图未完整加载");

            var sw = Stopwatch.StartNew();

            // 拼接参考和目标词 ID (用于 SoVITS)
            var generatedTokens = new List<long>();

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
            long[] topkIndices, xLen, yLen;

            long encT0 = Stopwatch.GetTimestamp();
            (topkValues, topkIndices, kCache, vCache, xLen, yLen) = RunGptEncoder(allPhonemeIds, promptCodes, allBertFeature);
            Stats.GptEncoderMs += Stopwatch.GetElapsedTime(encT0).TotalMilliseconds;

            DebugLog($"GPT Encoder 完成，耗时: {sw.ElapsedMilliseconds}ms");

            // ========== 2. GPT Step Loop with Retry ==========
            int minExpectedTokens = CalculateMinExpectedTokens(phonemeIds, languageTags, options);
            // V5 使用窗口流式合成：音频一旦产出就无法回退，所以不做整句重试
            // v2ProPlus 原生 SoVITS 流式同理：一旦吐出音频块就不能整句重试
            bool useNativeSovitsStream = !_isV5 && _sovitsBackend != null && Math.Abs(speed - 1f) <= 0.01f;
            int maxRetries = (_isV5 || useNativeSovitsStream) ? 1 : options.MaxRetries!.Value;
            int retryCount = 0;
            bool success = false;

            float[]? flatReferSpec = null;
            if (useNativeSovitsStream)
            {
                int specDim = referSpec.GetLength(0);
                int specLen = referSpec.GetLength(1);
                flatReferSpec = new float[checked(specDim * specLen)];
                Buffer.BlockCopy(referSpec, 0, flatReferSpec, 0, flatReferSpec.Length * sizeof(float));
            }

            V5StreamingSynthesizer? v5Stream = null;
            // V5 流式管线：声学窗口（encp/CFM/声码器）放后台线程，与语义 token 生成重叠。
            // 窗口之间共享游标状态，所以同一时刻只允许一个在途任务（队列深度 1）。
            Task<IReadOnlyList<float[]>>? pendingBlocks = null;
            bool streamPipeline = _config.StreamPipeline ?? true;
            if (_isV5)
            {
                v5Stream = CreateV5Streaming(phonemeIds, new V5StreamOptions
                {
                    SampleSteps = options.SampleSteps,
                    CfgRate = options.CfgRate
                });
                DebugLog($"[V5] 窗口流式: core={_v5Config.StreamCoreFrames} max_core={v5Stream.EffectiveMaxCoreFrames} " +
                         $"future={_v5Config.StreamLookaheadFrames} overlap={_v5Config.StreamOverlapFrames} " +
                         $"holdback={_v5Config.StreamHoldbackFrames}，首块需 ~{v5Stream.MinimumTokensForFirstBlock} 个语义 token");
            }

            while (retryCount < maxRetries)
            {
                retryCount++;
                generatedTokens.Clear();
                GptStepCache? gptKvCache = null;
                IVitsStream? sovitsStream = null;
                Task<(float[] Audio, double Ms)>? pendingSovits = null;
                try
                {
                    if (DebugMode) DebugLog($"[V2 Stream] Retry {retryCount}/{maxRetries}, clearing previous audio...");

                    if (useNativeSovitsStream)
                    {
                        sovitsStream = _sovitsBackend!.CreateStream(phonemeIds, flatReferSpec!, referSpec.GetLength(1), svEmb, noiseScale);
                    }
                    int sovitsEmittedTokens = 0;
                    bool sovitsFinalized = false;
                    int sovitsOverlapThreads = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_V2_SOVITS_THREADS"), out int svt) && svt >= 0
                        ? svt
                        : (Environment.ProcessorCount > 10 ? Environment.ProcessorCount - 8 : Math.Max(1, Environment.ProcessorCount / 2));
                    // Default first chunk = chunkSize (24): shorter lookahead=0 windows (12-16 codes)
                    // can place the unprotected seam inside the opening phrase and hurt ASR CER.
                    // Chunk 1 still decodes synchronously at full threads for lower first-chunk latency.
                    int sovitsFirstChunk = int.TryParse(Environment.GetEnvironmentVariable("ASTRATTS_V2_FIRST_CHUNK"), out int sfc) && sfc > 0
                        ? Math.Min(sfc, chunkSize)
                        : chunkSize;
                    bool sovitsFirstEmitted = false;
                    int sovitsLocalCalls = 0;
                    if (streamPipeline && sovitsStream is IThreadedVitsStream threadedSovits)
                        threadedSovits.MaxThreads = sovitsOverlapThreads;

                    long currentToken = SampleTopK(topkValues, topkIndices, temperature);
                    generatedTokens.Add(currentToken);

                    int lastEmitPosition = 0;
                    int lastAudioLength = 0;
                    int maxSteps = GetMaxArSteps(promptLen);
                    const long EOS_TOKEN = 1024;

                    gptKvCache = new GptStepCache(this, kCache, vCache, topkValues.Length);

                    for (int step = 0; step < maxSteps; step++)
                    {
                        // 一步 gpt_step（整份 cache 往返 或 slot 版由缓存自己打补丁）
                        var (topkValuesNext, topkIndicesNext) = gptKvCache.Step(currentToken, xLen, yLen, step);

                        currentToken = SampleTopK(topkValuesNext, topkIndicesNext, temperature);
                        generatedTokens.Add(currentToken);

                        // 检查是否应该输出音频块
                        bool isEOS = currentToken >= EOS_TOKEN;
                        // V5 与 native SoVITS 重叠管线均需每步检查在途任务是否落地，以便尽快吐出首块并衔接下一窗
                        bool shouldEmit = _isV5 || (sovitsStream != null && streamPipeline) || (generatedTokens.Count - lastEmitPosition) >= chunkSize;

                        if ((shouldEmit || isEOS))
                        {
                            var tokensForVocoder = generatedTokens.Where(t => t < EOS_TOKEN).ToArray();
                            if (tokensForVocoder.Length > 0 && v5Stream != null)
                            {
                                // 先把已完成的后台窗口吐出去（不阻塞）：语义 token 生成越往后走，
                                // 就越不该停下来等 GPU。
                                if (pendingBlocks != null && pendingBlocks.IsCompleted)
                                {
                                    var done = await DrainOverlapAsync(pendingBlocks);
                                    pendingBlocks = null;
                                    foreach (var block in done)
                                    {
                                        if (block.Length > 0) yield return block;
                                    }
                                }

                                // 上一个窗口还在跑时不要压新的（游标状态非线程安全）；
                                // 也不要把“还凑不满一个窗口”的 Push 丢到后台，那是纯开销。
                                if (pendingBlocks == null && tokensForVocoder.Length >= v5Stream.TokensNeededToEmit)
                                {
                                    if (streamPipeline)
                                    {
                                        pendingBlocks = v5Stream.PushAsync(tokensForVocoder, isEOS);
                                        Stats.StreamOverlapWindows++;
                                    }
                                    else
                                    {
                                        var blocks = v5Stream.Push(tokensForVocoder, isEOS);
                                        foreach (var block in blocks)
                                        {
                                            if (block.Length > 0) yield return block;
                                        }
                                    }
                                }
                                lastEmitPosition = generatedTokens.Count;
                            }
                            else if (sovitsStream != null)
                            {
                                if (streamPipeline)
                                {
                                    if (pendingSovits != null && pendingSovits.IsCompleted)
                                    {
                                        var (doneAudio, doneMs) = await DrainSovitsAsync(pendingSovits);
                                        pendingSovits = null;
                                        Stats.SovitsMs += doneMs;
                                        Stats.SovitsCalls++;
                                        if (doneAudio.Length > 0) yield return doneAudio;
                                    }
                                    if (pendingSovits == null)
                                    {
                                        int validCount = tokensForVocoder.Length;
                                        int targetChunk = !sovitsFirstEmitted
                                            ? sovitsFirstChunk
                                            : (sovitsLocalCalls == 1 ? sovitsFirstChunk : chunkSize);
                                        if (validCount - sovitsEmittedTokens >= targetChunk || (isEOS && (validCount > sovitsEmittedTokens || !sovitsFinalized)))
                                        {
                                            var deltaTokens = validCount > sovitsEmittedTokens
                                                ? tokensForVocoder[sovitsEmittedTokens..]
                                                : Array.Empty<long>();
                                            bool finalNow = isEOS;
                                            if (!sovitsFirstEmitted)
                                            {
                                                // Decode chunk 1 synchronously with full threads while gpt_step is idle
                                                // so the 8-thread spin pool does not stall first-chunk latency by >2x.
                                                if (sovitsStream is IThreadedVitsStream tsFirst)
                                                    tsFirst.MaxThreads = 0;
                                                long st = Stopwatch.GetTimestamp();
                                                var firstAudio = sovitsStream.Push(deltaTokens, finalNow);
                                                Stats.SovitsMs += Stopwatch.GetElapsedTime(st).TotalMilliseconds;
                                                Stats.SovitsCalls++;
                                                sovitsLocalCalls++;
                                                if (!finalNow && sovitsStream is IThreadedVitsStream tsResume)
                                                    tsResume.MaxThreads = sovitsOverlapThreads;
                                                sovitsFirstEmitted = true;
                                                sovitsEmittedTokens = validCount;
                                                if (finalNow) sovitsFinalized = true;
                                                lastEmitPosition = generatedTokens.Count;
                                                if (firstAudio.Length > 0) yield return firstAudio;
                                            }
                                            else
                                            {
                                                if (finalNow && sovitsStream is IThreadedVitsStream tsFinal)
                                                    tsFinal.MaxThreads = 0;
                                                var streamRef = sovitsStream;
                                                pendingSovits = Task.Run(() =>
                                                {
                                                    long st = Stopwatch.GetTimestamp();
                                                    var audio = streamRef.Push(deltaTokens, finalNow);
                                                    return (audio, Stopwatch.GetElapsedTime(st).TotalMilliseconds);
                                                });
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
                                    var deltaTokens = tokensForVocoder.Length > sovitsEmittedTokens
                                        ? tokensForVocoder[sovitsEmittedTokens..]
                                        : Array.Empty<long>();
                                    if (deltaTokens.Length > 0 || isEOS)
                                    {
                                        long st = Stopwatch.GetTimestamp();
                                        var chunkAudio = sovitsStream.Push(deltaTokens, isEOS);
                                        Stats.SovitsMs += Stopwatch.GetElapsedTime(st).TotalMilliseconds;
                                        Stats.SovitsCalls++;
                                        sovitsEmittedTokens = tokensForVocoder.Length;
                                        if (isEOS) sovitsFinalized = true;
                                        if (chunkAudio.Length > 0) yield return chunkAudio;
                                    }
                                    lastEmitPosition = generatedTokens.Count;
                                }
                            }
                            else if (tokensForVocoder.Length > 0)
                            {
                                var fullAudio = RunSoVITS(tokensForVocoder, phonemeIds, referSpec, svEmb, noiseScale, speed, options?.SampleSteps, options?.CfgRate);
                                int newSamplesCount = fullAudio.Length - lastAudioLength;
                                if (newSamplesCount > 0)
                                {
                                    float[] chunk = new float[newSamplesCount];
                                    Array.Copy(fullAudio, lastAudioLength, chunk, 0, newSamplesCount);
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

                    if (generatedTokens.Count + 1 >= maxSteps && !generatedTokens.Any(t => t >= 1024))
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
                            if (doneAudio.Length > 0) yield return doneAudio;
                        }
                        if (!sovitsFinalized)
                        {
                            if (sovitsStream is IThreadedVitsStream tsFlush)
                                tsFlush.MaxThreads = 0;
                            var tailTokens = generatedTokens.Where(t => t < EOS_TOKEN).ToArray();
                            var delta = tailTokens.Length > sovitsEmittedTokens
                                ? tailTokens[sovitsEmittedTokens..]
                                : Array.Empty<long>();
                            long st = Stopwatch.GetTimestamp();
                            var tailAudio = sovitsStream.Push(delta, true);
                            Stats.SovitsMs += Stopwatch.GetElapsedTime(st).TotalMilliseconds;
                            Stats.SovitsCalls++;
                            if (tailAudio.Length > 0) yield return tailAudio;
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

                    if (v5Stream != null)
                    {
                        // 先把在途窗口等回来（顺序不能乱），再冲出剩余声学帧
                        if (pendingBlocks != null)
                        {
                            var done = await DrainOverlapAsync(pendingBlocks);
                            pendingBlocks = null;
                            foreach (var block in done)
                            {
                                if (block.Length > 0) yield return block;
                            }
                        }

                        // EOS / 步数耗尽后把剩余声学帧冲出来（若已经在 Push 中冲完则为空操作）
                        var tailTokens = generatedTokens.Where(t => t < EOS_TOKEN).ToArray();
                        if (tailTokens.Length > 0)
                        {
                            foreach (var block in v5Stream.Push(tailTokens, true))
                            {
                                if (block.Length > 0) yield return block;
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
                        break;
                    }

                    if (generatedTokens.Count >= minExpectedTokens)
                    {
                        success = true;
                        break;
                    }
                    if (DebugMode) DebugLog($"[InferStream] Insufficient tokens ({generatedTokens.Count} < {minExpectedTokens}), retrying {retryCount}/{maxRetries}...");
                }
                finally
                {
                    if (pendingSovits != null)
                    {
                        try { pendingSovits.GetAwaiter().GetResult(); } catch { }
                        pendingSovits = null;
                    }
                    sovitsStream?.Dispose();
                    gptKvCache?.Dispose();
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
        private async Task<IReadOnlyList<float[]>> DrainOverlapAsync(Task<IReadOnlyList<float[]>> pending)
        {
            if (!pending.IsCompleted)
            {
                long t0 = Stopwatch.GetTimestamp();
                var blocks = await pending.ConfigureAwait(false);
                Stats.StreamOverlapWaitMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                return blocks;
            }
            return await pending.ConfigureAwait(false);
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
            int topK = 15, float temperature = 1.0f)
        {
            options = ApplyConfig(options);
            if ((_gptEncoderSession == null && _gptEncoderBackend == null) || (_gptStepSession == null && _gptStepBackend == null))
                throw new InvalidOperationException("模型未加载");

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
            long[] topkIndices, xLen, yLen;

            (topkValues, topkIndices, kCache, vCache, xLen, yLen) = RunGptEncoder(allPhonemeIds, promptCodes, allBertFeature);

            int minExpectedTokens = CalculateMinExpectedTokens(phonemeIds, languageTags, options);
            int maxRetries = options.MaxRetries!.Value;
            int retryCount = 0;
            bool success = false;
            long[]? finalResult = null;

            while (retryCount < maxRetries)
            {
                retryCount++;
                var generatedTokens = new List<long>();
                long currentToken = SampleTopK(topkValues.ToArray(), topkIndices.ToArray(), temperature);
                generatedTokens.Add(currentToken);

                using var gptKvCache = new GptStepCache(this, kCache, vCache, topkValues.Length);

                int maxSteps = GetMaxArSteps(promptLen);
                const long EOS_TOKEN = 1024;

                for (int step = 0; step < maxSteps; step++)
                {
                    var (topkValuesNext, topkIndicesNext) = gptKvCache.Step(currentToken, xLen, yLen, step);

                    currentToken = SampleTopK(topkValuesNext, topkIndicesNext, temperature);
                    if (currentToken >= EOS_TOKEN) break;
                    generatedTokens.Add(currentToken);
                }

                if (generatedTokens.Count + 1 >= maxSteps)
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

            if (!success || finalResult == null)
            {
                throw new Exception($"推理失败：在 {options.MaxRetries} 次重试后仍未能生成有效的语义序列。");
            }

            // 设置最后一个 token 为 0
            if (finalResult.Length > 0) finalResult[finalResult.Length - 1] = 0;
            return finalResult;
        }

        // ============================================================
        // SoVITS 音频合成
        // ============================================================
        public float[] RunSoVITS(long[] predSemantic, long[] textSeq, float[,] referSpec, float[]? svEmb, float noiseScale = 0.35f, float speed = 1.0f, int? sampleSteps = null, float? cfgRate = null)
        {
            if (Math.Abs(speed - 1.0f) > 0.01f)
            {
                DebugLog($"执行语义 Token 插值变速: {speed}x");
                predSemantic = StretchSemanticTokens(predSemantic, speed);
            }

            // V5: 使用真实的 decode_encp + 条件流匹配 + 48kHz 声码器链路
            if (_isV5)
            {
                return RunV5Synthesis(predSemantic, textSeq, sampleSteps, cfgRate);
            }

            if (_sovitsBackend != null)
            {
                int nativeSpecDim = referSpec.GetLength(0);
                int nativeSpecLen = referSpec.GetLength(1);
                var flatSpec = new float[checked(nativeSpecDim * nativeSpecLen)];
                Buffer.BlockCopy(referSpec, 0, flatSpec, 0, flatSpec.Length * sizeof(float));
                long st0 = Stopwatch.GetTimestamp();
                var nativeAudio = _sovitsBackend.Synthesize(predSemantic, textSeq, flatSpec, nativeSpecLen, svEmb, noiseScale);
                Stats.SovitsMs += Stopwatch.GetElapsedTime(st0).TotalMilliseconds;
                Stats.SovitsCalls++;
                return nativeAudio;
            }

            if (_sovitsSession == null) throw new InvalidOperationException("SoVITS 模型未加载 (或 V5 CFM/Vocoder 缺失)");

            int specDim = referSpec.GetLength(0);
            int specLen = referSpec.GetLength(1);

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("pred_semantic", new DenseTensor<long>(predSemantic, new[] { 1, 1, predSemantic.Length })),
                NamedOnnxValue.CreateFromTensor("text_seq", new DenseTensor<long>(textSeq, new[] { 1, textSeq.Length })),
                NamedOnnxValue.CreateFromTensor("refer_spec", new DenseTensor<float>(Flatten(referSpec), new[] { 1, specDim, specLen })),
                NamedOnnxValue.CreateFromTensor("noise_scale", new DenseTensor<float>(new[] { noiseScale }, new[] { 1 }))
            };

            if (_sovitsSession.InputMetadata.ContainsKey("speed"))
            {
                inputs.Add(NamedOnnxValue.CreateFromTensor("speed", new DenseTensor<float>(new[] { 1.0f }, new[] { 1 })));
            }

            if (_sovitsSession.InputMetadata.ContainsKey("sample_steps"))
            {
                int steps = sampleSteps ?? _modelConfig?.ExportOptions?.SampleSteps ?? _config?.Inference?.SampleSteps ?? 4;
                inputs.Add(NamedOnnxValue.CreateFromTensor("sample_steps", new DenseTensor<int>(new[] { steps }, new[] { 1 })));
            }

            if (_sovitsSession.InputMetadata.ContainsKey("cfg_rate"))
            {
                float cfg = cfgRate ?? _modelConfig?.ExportOptions?.CfgRate ?? _config?.Inference?.CfgRate ?? 0.0f;
                inputs.Add(NamedOnnxValue.CreateFromTensor("cfg_rate", new DenseTensor<float>(new[] { cfg }, new[] { 1 })));
            }

            if (_sovitsSession.InputMetadata.ContainsKey("sv_emb"))
            {
                var inputMeta = _sovitsSession.InputMetadata["sv_emb"];
                int svEmbDim = (inputMeta.Dimensions.Length >= 2 && inputMeta.Dimensions[1] > 0) ? inputMeta.Dimensions[1] : 20480;
                var emb = (svEmb != null && svEmb.Length == svEmbDim) ? svEmb : new float[svEmbDim];
                inputs.Add(NamedOnnxValue.CreateFromTensor("sv_emb", new DenseTensor<float>(emb, new[] { 1, svEmbDim })));
            }

            using var results = _sovitsSession.Run(inputs);
            return results.First().AsTensor<float>().ToArray();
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
            _v5PromptSemantic = promptSemantic;
            _v5PromptPhones = promptPhones;
            _v5ReferSpec = referSpec;
            _v5ReferSpecLen = referSpecLen;
            _v5ReferMel = referMel;
            _v5ReferMelLen = referMelLen;
            DebugLog($"[V5] 参考状态: semantic={promptSemantic.Length}, phones={promptPhones.Length}, " +
                     $"spec_len={referSpecLen}, mel_len={referMelLen}");
        }

        /// <summary>
        /// V5 参考音频前端：32 kHz 波形 → 线性幅度谱 [1,1025,T] + 归一化 log-mel [1,100,T]。
        /// 与上游 spectrogram_torch / mel_fn_v4 + norm_spec 完全一致（reflect padding + 周期 Hann）。
        /// </summary>
        public (float[] Spec, int SpecLen, float[] Mel, int MelLen) RunV5Frontend(float[] audio32k)
        {
            if (_v5FrontendBackend != null)
            {
                var (nSpec, nSpecLen, nMel, nMelLen) = _v5FrontendBackend.Run(audio32k);
                DebugLog($"[V5] 前端输出（native）: refer_spec=[1,1025,{nSpecLen}], refer_mel=[1,100,{nMelLen}]");
                return (nSpec, nSpecLen, nMel, nMelLen);
            }
            if (_v5FrontendSession == null)
                throw new InvalidOperationException("V5 参考音频前端模型 (v5_frontend.onnx) 未加载");

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("wav", new DenseTensor<float>(audio32k, new[] { 1, audio32k.Length }))
            };

            using var results = _v5FrontendSession.Run(inputs);
            var spec = results.First(r => r.Name == "refer_spec").AsTensor<float>();            var mel = results.First(r => r.Name == "refer_mel").AsTensor<float>();

            int specBins = spec.Dimensions[1];
            int specLen = spec.Dimensions[2];
            int melBins = mel.Dimensions[1];
            int melLen = mel.Dimensions[2];

            DebugLog($"[V5] 前端输出: refer_spec=[1,{specBins},{specLen}], refer_mel=[1,{melBins},{melLen}]");
            return (spec.ToArray(), specLen, mel.ToArray(), melLen);
        }

        /// <summary>
        /// V5 条件编码器：真实 decode_encp()，输出参考特征、目标特征与音色向量 ge。
        /// </summary>
        public (float[] FeaRef, int FeaRefFrames, float[] FeaTodo, int FeaTodoFrames, float[] Ge) RunV5Encp(
            long[] promptSemantic, long[] promptPhones,
            long[] targetSemantic, long[] targetPhones,
            float[] referSpec, int referSpecLen)
        {
            if (_v5EncpSession == null && _v5EncpBackend == null)
                throw new InvalidOperationException("V5 条件编码器 (v5_encp) 未加载");

            long t0 = Stopwatch.GetTimestamp();
            if (_v5EncpBackend != null)
            {
                var (nFeaRef, nFeaRefFrames, nFeaTodo, nFeaTodoFrames, nGe) = _v5EncpBackend.Compute(
                    promptSemantic, promptPhones, targetSemantic, targetPhones, referSpec, referSpecLen);
                Stats.EncpCalls++;
                Stats.EncpMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                DebugLog($"[V5] encp 输出（native）: fea_ref=[1,512,{nFeaRefFrames}], fea_todo=[1,512,{nFeaTodoFrames}]");
                return (nFeaRef, nFeaRefFrames, nFeaTodo, nFeaTodoFrames, nGe);
            }

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("prompt_semantic",
                    new DenseTensor<long>(promptSemantic, new[] { 1, 1, promptSemantic.Length })),
                NamedOnnxValue.CreateFromTensor("prompt_phones",
                    new DenseTensor<long>(promptPhones, new[] { 1, promptPhones.Length })),
                NamedOnnxValue.CreateFromTensor("target_semantic",
                    new DenseTensor<long>(targetSemantic, new[] { 1, 1, targetSemantic.Length })),
                NamedOnnxValue.CreateFromTensor("target_phones",
                    new DenseTensor<long>(targetPhones, new[] { 1, targetPhones.Length })),
                NamedOnnxValue.CreateFromTensor("refer_spec",
                    new DenseTensor<float>(referSpec, new[] { 1, _v5Config.ReferSpecChannels, referSpecLen }))
            };

            t0 = Stopwatch.GetTimestamp();
            using var results = _v5EncpSession!.Run(inputs);
            var feaRef = results.First(r => r.Name == "fea_ref").AsTensor<float>();
            var feaTodo = results.First(r => r.Name == "fea_todo").AsTensor<float>();
            var ge = results.First(r => r.Name == "ge").AsTensor<float>().ToArray();

            int feaRefFrames = feaRef.Dimensions[2];
            int feaTodoFrames = feaTodo.Dimensions[2];
            var feaRefData = feaRef.ToArray();
            var feaTodoData = feaTodo.ToArray();
            Stats.EncpCalls++;
            Stats.EncpMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            DebugLog($"[V5] encp 输出: fea_ref=[1,{feaRef.Dimensions[1]},{feaRefFrames}], " +
                     $"fea_todo=[1,{feaTodo.Dimensions[1]},{feaTodoFrames}]");

            return (feaRefData, feaRefFrames, feaTodoData, feaTodoFrames, ge);
        }

        /// <summary>
        /// V5 完整合成：encp → 分块条件流匹配 (Euler ODE) → 反归一化 → 48 kHz 声码器。
        /// 分块策略与上游 synthesize_v5_mel() 完全一致：500 帧参考上下文、640 帧目标块、1000 帧总上下文、32 帧滚动尾部。
        /// </summary>
        public float[] RunV5Synthesis(long[] targetSemantic, long[] targetPhones,
                                      int? sampleSteps = null, float? cfgRate = null)
        {
            if (!_isV5)
                throw new InvalidOperationException("当前模型不是 V5 版本");
            if ((_v5EncpSession == null && _v5EncpBackend == null) || (_cfmStepSession == null && _v5CfmStepBackend == null) ||
                (_vocoderSession == null && _v5VocoderBackend == null))
                throw new InvalidOperationException("V5 子图未完整加载 (v5_encp / cfm_step / vocoder_48k)");
            if (_v5PromptSemantic == null || _v5PromptPhones == null || _v5ReferSpec == null || _v5ReferMel == null)
                throw new InvalidOperationException("V5 参考状态未设置，请先调用 SetV5Prompt");

            var v5 = _v5Config;
            int steps = sampleSteps ?? _modelConfig?.ExportOptions?.SampleSteps ?? _config?.Inference?.SampleSteps ?? 4;
            float cfg = cfgRate ?? _modelConfig?.ExportOptions?.CfgRate ?? _config?.Inference?.CfgRate ?? 0.0f;
            if (steps <= 0) steps = 4;

            // 与上游 validate_v5_sampling() 保持一致，避免无意中跑出无效采样配置
            ValidateV5Sampling(steps, cfg);

            int melCh = v5.MelChannels;
            int feaCh = 512;
            var sw = Stopwatch.StartNew();

            DebugLog($"[V5] 开始合成: steps={steps}, cfg={cfg}, target_tokens={targetSemantic.Length}, phones={targetPhones.Length}");

            // ---------- 1. 条件编码 (decode_encp) ----------
            var (feaRef, feaRefFrames, feaTodo, feaTodoFrames, _) =
                RunV5Encp(_v5PromptSemantic, _v5PromptPhones, targetSemantic, targetPhones,
                          _v5ReferSpec, _v5ReferSpecLen);

            // ---------- 2. 参考 mel / 参考特征对齐并裁剪到 500 帧 ----------
            int refFrames = Math.Min(feaRefFrames, _v5ReferMelLen);
            if (refFrames < 1)
                throw new InvalidOperationException(
                    $"V5 参考特征为空 (fea_ref={feaRefFrames}, refer_mel={_v5ReferMelLen})");

            int keptFrames = Math.Min(refFrames, v5.ReferenceFrames);
            int keptStart = refFrames - keptFrames;

            var originalMel = TakeFrames(_v5ReferMel, _v5ReferMelLen, keptStart, keptFrames);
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

                var generatedFull = RunV5CfmInference(condition, muFrames, prompt, keptFrames, steps, cfg);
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
            var audio = RunV5Vocoder(denorm, melCh, melFrames);
            Stats.VocoderCalls++;
            Stats.VocoderMs += Stopwatch.GetElapsedTime(vocT0).TotalMilliseconds;

            sw.Stop();
            DebugLog($"[V5] 合成完成: {audio.Length} 采样 @ {SamplingRate}Hz ({audio.Length / (double)SamplingRate:F2}s)，总耗时 {sw.ElapsedMilliseconds}ms");
            return audio;
        }

        /// <summary>
        /// 所有推理调用走同一把锁：DirectML EP 的会话不能被并发 Run，
        /// 而预热是在后台线程跑的，会和合成线程撞上。串行后成本可忽略（本来也是顺序跑）。
        /// </summary>
        private IDisposableReadOnlyCollection<DisposableNamedOnnxValue> RunLocked(InferenceSession session, List<NamedOnnxValue> inputs)
        {
            lock (_dmlGate)
            {
                return session.Run(inputs);
            }
        }

        /// <summary>
        /// 后台预热 DirectML 的桶形状：用零输入把每个形状跑一遍，让 DML 把 shader 编译完。
        /// 只在开了 DirectML 且配置了 DirectMLWarmupFrames 时调用。
        /// </summary>
        private void WarmUpDirectML(int[] framesList)
        {
            var sw = Stopwatch.StartNew();
            int melCh = _v5Config?.MelChannels ?? 100;
            foreach (int frames in framesList)
            {
                if (frames <= 0) continue;
                try
                {
                    if (_cfmStepMaskedSession != null)
                    {
                        var x = new float[melCh * frames];
                        var stat = new float[frames * 1024];
                        var mask = new float[frames];
                        for (int i = 0; i < frames; i++) mask[i] = 1f;
                        RunV5CfmStepStatic(_cfmStepMaskedSession, x, 0.5f, stat, mask, melCh, frames);
                    }
                    if (_vocoderBucketFrames > 0 && _vocoderSession != null)
                    {
                        RunV5Vocoder(new float[melCh * frames], melCh, frames);
                    }
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[V5] ⚠️ 预热 {frames} 帧失败: {ex.Message.Trim().Split('\n')[0]}");
                }
            }
            Console.WriteLine($"[V5] DirectML 预热完成（{framesList.Length} 个桶，{sw.ElapsedMilliseconds}ms）");
        }

        private void WarmUpNativeV2(bool warmSovits, bool warmGptStep, bool warmGptEncoder, bool warmSsl, bool warmVq, bool warmBert, bool sharedBert)
        {
            var wsw = Stopwatch.StartNew();
            void TryWarm(string name, Action action)
            {
                try
                {
                    action();
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[V2] ⚠️ native 预热 {name} 失败: {ex.Message.Trim().Split('\n')[0]}");
                }
            }

            if (warmGptEncoder && _gptEncoderBackend is SafetensorsGptEncoder gptEnc)
                TryWarm("gpt_encoder", () => gptEnc.Encode(new long[] { 1, 2, 3, 4 }, new long[] { 1, 2, 3, 4 }, new float[1024 * 4]));
            if (warmGptStep && _gptStepBackend != null)
            {
                var kCache = new float[24 * 512 * 512];
                var vCache = new float[24 * 512 * 512];
                TryWarm("gpt_step", () => _gptStepBackend.Step(0, kCache, vCache, 1, 1, 0));
            }
            if (warmSovits && _sovitsBackend is SafetensorsSovits sovits)
            {
                var codes = new long[] { 0, 0, 0, 0 };
                var phones = new long[] { 0, 0, 0, 0 };
                var referSpec = new float[1025 * 4];
                Array.Fill(referSpec, 1f);
                var sv = new float[20480];
                TryWarm("sovits", () => sovits.Synthesize(codes, phones, referSpec, 4, sv, 0f));
            }
            if (warmSsl && _sslBackend is SafetensorsSslEncoder ssl)
                TryWarm("ssl", () => ssl.Extract(new float[16000]));
            if (warmVq && _vqEncoderBackend is SafetensorsVqEncoder vq)
                TryWarm("vq_encoder", () => vq.Encode(new float[768 * 50]));
            if (warmBert && !sharedBert && _bertBackend is SafetensorsBertEncoder bert)
                TryWarm("bert", () => bert.Encode(new long[] { 101, 100, 100, 102 }, new long[] { 1, 1, 1, 1 }, new long[] { 0, 0, 0, 0 }));

            Console.WriteLine($"[V2] native 预热完成（{wsw.ElapsedMilliseconds}ms）");
        }

        private void WarmUpNativeV5(bool warmVocoder, bool sharedBert)
        {
            var wsw = Stopwatch.StartNew();
            void TryWarm(string name, Action action)
            {
                try
                {
                    action();
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[V5] ⚠️ native 预热 {name} 失败: {ex.Message.Trim().Split('\n')[0]}");
                }
            }

            if (_gptEncoderBackend is SafetensorsGptEncoder gptEnc)
                TryWarm("gpt_encoder", () => gptEnc.Encode(new long[] { 1, 2, 3, 4 }, new long[] { 1, 2, 3, 4 }, new float[1024 * 4]));
            if (_cfmCondBackend is SafetensorsV5CfmCondition cfmCond)
            {
                TryWarm("cfm_cond_prepare", () => cfmCond.Warmup(1000));
                TryWarm("cfm_cond", () => cfmCond.Compute(new float[100 * 1000], 1000, new float[512 * 1000]));
            }
            if (_v5CfmStepBackend is SafetensorsV5CfmStep cfmStep)
            {
                TryWarm("cfm_step_prepare", () => cfmStep.Warmup(1000));
                TryWarm("cfm_step", () => cfmStep.Step(new float[100 * 1000], 1000, 0.5f, new float[1000 * 1024]));
            }
            if (_v5EncpBackend is SafetensorsV5Encp encp)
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
            if (warmVocoder && _v5VocoderBackend is SafetensorsV5Vocoder vocoder)
                TryWarm("vocoder", () => vocoder.Synthesize(new float[100 * 16], 16));
            if (!sharedBert && _bertBackend is SafetensorsBertEncoder bert)
                TryWarm("bert", () => bert.Encode(new long[] { 101, 100, 100, 102 }, new long[] { 1, 1, 1, 1 }, new long[] { 0, 0, 0, 0 }));

            Console.WriteLine($"[V5] native 预热完成（{wsw.ElapsedMilliseconds}ms）");
        }

        /// <summary>
        /// 声码器推理（含 DirectML 定长桶）。
        /// 声码器是纯卷积，padding 只影响**最后 ~100 ms**（实测 [0:n-9600] 完全一致，
        /// [n-4800:n] 才 8e-2），而且补零语义正好是“后面是静音”，所以桶对句尾天然友好。
        /// </summary>
        internal float[] RunV5Vocoder(float[] denorm, int melCh, int melFrames, int padToFrames = 0)
        {
            int bucket = _vocoderBucketFrames;
            // padToFrames > 0：一整个流式句子强制用同一种声码器形状。DML 上同一会话里
            // 不同形状的耗时差可达 4 倍（小形状不一定快），所以“帧数少”并不省时间，
            // 而是多一套着色器要编译。
            int target = Math.Max(melFrames, padToFrames);
            bool pad = bucket > 0 && (target > melFrames || target % bucket != 0);
            int work = pad ? (target + bucket - 1) / bucket * bucket : melFrames;

            var melBuf = denorm;
            if (pad)
            {
                melBuf = new float[melCh * work];
                for (int c = 0; c < melCh; c++)
                    Array.Copy(denorm, c * melFrames, melBuf, c * work, melFrames);
                Stats.VocoderPaddedFrames += work - melFrames;
            }

            var backend = _v5VocoderBackend
                ?? throw new InvalidOperationException("V5 声码器后端未加载");
            var audio = backend.Synthesize(melBuf, work);
            if (!pad) return audio;

            int keep = melFrames * (audio.Length / Math.Max(work, 1));
            if (keep <= 0 || keep >= audio.Length) return audio;
            var trimmed = new float[keep];
            Array.Copy(audio, trimmed, keep);
            return trimmed;
        }

        internal float[] RunV5VocoderSession(InferenceSession session, float[] mel, int frames)
        {
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("mel", new DenseTensor<float>(mel, new[] { 1, 100, frames }))
            };
            using var results = RunLocked(session, inputs);
            return results.First(r => r.Name == "audio").AsTensor<float>().ToArray();
        }

        /// <summary>
        /// 单块 V5 条件流匹配 Euler 积分。与上游 CFMV5.inference() 逐步一致：
        /// 噪声温度 0.875、prompt 区域清零、CFG 负分支用全零 prompt_x 实现。
        /// </summary>
        internal float[] RunV5CfmInference(float[] condition, int frames, float[] prompt, int promptLen,
                                          int steps, float cfg, int padToFrames = 0)
        {
            int melCh = _v5Config.MelChannels;
            float stepSize = 1.0f / steps;

            // 条件外提：cfm_cond.onnx 在真实长度上把 text_embed(ConvNeXtV2)+proj 算一次，
            // 4 个 Euler 步共用。与上游 DiT.prepare_static_cache 完全一致（导出器有比特级门禁）。
            if (_cfmStaticCache && (_cfmCondSession != null || _cfmCondBackend != null))
            {
                // cfm_cond 需要完整长度 [1, melCh, frames] 的 prompt_x（promptLen 之后补 0），
                // 与上游 prepare_static_cache(cond0=prompt_x) 一致。
                var promptFull = new float[melCh * frames];
                for (int c = 0; c < melCh; c++)
                    Array.Copy(prompt, c * promptLen, promptFull, c * frames, promptLen);

                long c0 = Stopwatch.GetTimestamp();
                float[] stat;
                float[] neg;
                if (_cfmCondBackend != null)
                {
                    (stat, neg) = _cfmCondBackend.Compute(promptFull, frames, condition);
                }
                else
                {
                    var condInputs = new List<NamedOnnxValue>
                    {
                        NamedOnnxValue.CreateFromTensor("prompt_x", new DenseTensor<float>(promptFull, new[] { 1, melCh, frames })),
                        NamedOnnxValue.CreateFromTensor("condition", new DenseTensor<float>(condition, new[] { 1, frames, 512 })),
                    };
                    using var cres = RunLocked(_cfmCondSession, condInputs);
                    stat = cres.First(r => r.Name == "static").AsTensor<float>().ToArray();
                    neg = cres.First(r => r.Name == "negative_static").AsTensor<float>().ToArray();
                }
                Stats.CfmCondCalls++;
                Stats.CfmCondMs += Stopwatch.GetElapsedTime(c0).TotalMilliseconds;
                return RunV5CfmInferenceStatic(stat, neg, frames, promptLen, steps, cfg, melCh, stepSize, padToFrames);
            }

            // 定长桶：DirectML 按具体形状编译着色器，形状每句都变就会每句重编译，
            // 所以把 T 向上对齐到 bucket。填充帧用 mask 屏蔽（依赖导出时加了 mask 输入），
            // 因此结果与不填充等价（导出器的 cfm_pad_* 自检项就是这条）。
            int bucket = _cfmBucketFrames;
            int workFrames = frames;
            if (bucket > 0 && _cfmHasMask && frames % bucket != 0)
            {
                workFrames = (frames + bucket - 1) / bucket * bucket;
            }

            var x = GenerateGaussianNoise(melCh * workFrames, _v5Config.Temperature);
            var promptX = new float[melCh * workFrames];
            var zeroPrompt = new float[melCh * workFrames];

            for (int c = 0; c < melCh; c++)
            {
                Array.Copy(prompt, c * promptLen, promptX, c * workFrames, promptLen);
                Array.Clear(x, c * workFrames, promptLen);
            }

            float[] cond = condition;
            float[] mask = null;
            if (workFrames != frames)
            {
                cond = new float[workFrames * 512];
                Array.Copy(condition, cond, frames * 512);
                mask = new float[workFrames];
                for (int i = 0; i < frames; i++) mask[i] = 1f;
                Stats.CfmPaddedFrames += workFrames - frames;
            }

            for (int index = 0; index < steps; index++)
            {
                float t = index * stepSize;
                var velocity = RunV5CfmStep(x, promptX, t, cond, melCh, workFrames, mask);

                if (cfg > 1e-5f)
                {
                    var negative = RunV5CfmStep(x, zeroPrompt, t, cond, melCh, workFrames, mask);
                    for (int i = 0; i < velocity.Length; i++)
                        velocity[i] += cfg * (velocity[i] - negative[i]);
                }

                for (int i = 0; i < x.Length; i++)
                    x[i] += stepSize * velocity[i];

                for (int c = 0; c < melCh; c++)
                    Array.Clear(x, c * workFrames, promptLen);
            }

            if (workFrames == frames) return x;

            // 裁掉桶尾部：x 是 [melCh, workFrames] 的通道主序
            var real = new float[melCh * frames];
            for (int c = 0; c < melCh; c++)
                Array.Copy(x, c * workFrames, real, c * frames, frames);
            return real;
        }

        /// <summary>条件外提路径：static / negative_static 已算好，只跑 N 个 Euler 步。
        /// 开了定长桶时，把 x/static 补到 bucket 长并用 cfm_step_masked（填充帧被 mask 屏蔽，
        /// 数值与不填充差异 3e-7），算完再裁回真实帧数。</summary>
        private float[] RunV5CfmInferenceStatic(float[] stat, float[] negative,
                                                int frames, int promptLen, int steps, float cfg,
                                                int melCh, float stepSize, int padToFrames = 0)
        {
            int bucket = _cfmBucketFrames;
            // padToFrames > 0：一整个流式句子强制用同一种 cfm 形状。DML 同一会话里
            // 不同形状的耗时差可达 4 倍（640 帧 116ms vs 512 帧 450ms），所以尾部窗口
            // 即使帧数更少也不省时间，反而多一套着色器要编译。
            int target = Math.Max(frames, padToFrames);
            bool padBucket = bucket > 0 && _cfmStepMaskedSession != null &&
                             (target > frames || frames % bucket != 0);
            int work = padBucket ? (target + bucket - 1) / bucket * bucket : frames;
            if (DebugMode && work != _cfmTraceWork)
            {
                _cfmTraceWork = work;
                DebugLog($"[V5] cfm 形状: frames={frames} work={work} 图={(padBucket ? "masked" : "maskless")} " +
                         $"session={(ReferenceEquals(_cfmStepMaskedSession, _cfmStepSession) ? "同一" : "独立")}");
            }

            var x = GenerateGaussianNoise(melCh * work, _v5Config.Temperature);
            for (int c = 0; c < melCh; c++) Array.Clear(x, c * work, promptLen);

            float[] statW = stat, negW = negative, mask = null;
            var session = _cfmStepSession;
            if (padBucket)
            {
                statW = PadRows(stat, frames, work, 1024);
                negW = PadRows(negative, frames, work, 1024);
                mask = new float[work];
                for (int i = 0; i < frames; i++) mask[i] = 1f;
                Stats.CfmPaddedFrames += work - frames;
                session = _cfmStepMaskedSession;
            }

            for (int index = 0; index < steps; index++)
            {
                float t = index * stepSize;
                var velocity = RunV5CfmStepStatic(session, x, t, statW, mask, melCh, work);
                if (cfg > 1e-5f)
                {
                    var vneg = RunV5CfmStepStatic(session, x, t, negW, mask, melCh, work);
                    for (int i = 0; i < velocity.Length; i++)
                        velocity[i] += cfg * (velocity[i] - vneg[i]);
                }
                for (int i = 0; i < x.Length; i++) x[i] += stepSize * velocity[i];
                for (int c = 0; c < melCh; c++) Array.Clear(x, c * work, promptLen);
            }

            if (!padBucket) return x;

            var real = new float[melCh * frames];
            for (int c = 0; c < melCh; c++)
                Array.Copy(x, c * work, real, c * frames, frames);
            return real;
        }

        /// <summary>把 [frames, cols] 的逐行张量补零到 [work, cols]（尾部填充）。</summary>
        private static float[] PadRows(float[] src, int frames, int work, int cols)
        {
            var dst = new float[work * cols];
            Array.Copy(src, dst, Math.Min(src.Length, frames * cols));
            return dst;
        }

        private float[] RunV5CfmStepStatic(InferenceSession session, float[] x, float t, float[] staticCond,
                                           float[] mask, int channels, int frames)
        {
            if (_v5CfmStepBackend != null)
            {
                long t0Native = Stopwatch.GetTimestamp();
                var nativeVelocity = _v5CfmStepBackend.Step(x, frames, t, staticCond);
                Stats.CfmStepCalls++;
                Stats.CfmStepMs += Stopwatch.GetElapsedTime(t0Native).TotalMilliseconds;
                return nativeVelocity;
            }
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("x", new DenseTensor<float>(x, new[] { 1, channels, frames })),
                NamedOnnxValue.CreateFromTensor("t", new DenseTensor<float>(new[] { t }, new[] { 1 })),
                NamedOnnxValue.CreateFromTensor("static", new DenseTensor<float>(staticCond, new[] { 1, frames, staticCond.Length / frames })),
            };
            if (session == _cfmStepMaskedSession)
            {
                var m = mask;
                if (m == null || m.Length != frames)
                {
                    m = new float[frames];
                    for (int i = 0; i < frames; i++) m[i] = 1f;
                }
                inputs.Add(NamedOnnxValue.CreateFromTensor("mask", new DenseTensor<float>(m, new[] { 1, frames })));
            }

            long t0 = Stopwatch.GetTimestamp();
            using var results = RunLocked(session!, inputs);
            var velocity = results.First(r => r.Name == "velocity").AsTensor<float>().ToArray();
            Stats.CfmStepCalls++;
            Stats.CfmStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            return velocity;
        }

        private float[] RunV5CfmStep(float[] x, float[] promptX, float t, float[] condition,
                                     int channels, int frames, float[] mask = null)
        {
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("x", new DenseTensor<float>(x, new[] { 1, channels, frames })),
                NamedOnnxValue.CreateFromTensor("prompt_x", new DenseTensor<float>(promptX, new[] { 1, channels, frames })),
                NamedOnnxValue.CreateFromTensor("t", new DenseTensor<float>(new[] { t }, new[] { 1 })),
                NamedOnnxValue.CreateFromTensor("condition", new DenseTensor<float>(condition, new[] { 1, frames, 512 }))
            };
            if (_cfmHasMask)
            {
                // 未填充时就是全 1；已填充时尾部为 0，被上游 Attention 的 bool attn_mask 屏蔽。
                var m = mask ?? _cfmAllOnesMask;
                if (m == null || m.Length != frames)
                {
                    m = new float[frames];
                    for (int i = 0; i < frames; i++) m[i] = 1f;
                    if (mask == null) _cfmAllOnesMask = m;
                }
                inputs.Add(NamedOnnxValue.CreateFromTensor("mask", new DenseTensor<float>(m, new[] { 1, frames })));
            }

            long t0 = Stopwatch.GetTimestamp();
            using var results = _cfmStepSession!.Run(inputs);
            var velocity = results.First(r => r.Name == "velocity").AsTensor<float>().ToArray();
            Stats.CfmStepCalls++;
            Stats.CfmStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            return velocity;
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
        /// gpt_step 的 cache 是一个固定尺寸的环形/线性缓冲（常见 2000，可用
        /// <c>tools/shrink_gpt_kv.py</c> 缩到 512 以降低每步的内存搬运），
        /// 写入超出容量会直接越界，所以这里按 “容量 - 参考 token - 余量” 算一个硬上限。
        /// </summary>
        private int GetMaxArSteps(int promptLen)
        {
            int cap = _kvCacheShape.Length >= 3 ? _kvCacheShape[2] : 2000;
            int headroom = cap - promptLen - 8;
            if (headroom < 16)
                throw new InvalidOperationException(
                    $"KV Cache 容量 {cap} 不足以容纳参考 token {promptLen} 个（可用 tools/shrink_gpt_kv.py 调大）");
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
        {
            if (tokens == null || tokens.Length == 0) return tokens!;
            int newLen = Math.Max(1, (int)Math.Round(tokens.Length / speed));
            long[] result = new long[newLen];
            for (int i = 0; i < newLen; i++)
            {
                int oldIdx = (int)Math.Floor(i * speed);
                result[i] = tokens[Math.Min(oldIdx, tokens.Length - 1)];
            }
            return result;
        }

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

        private TtsOptions ApplyConfig(TtsOptions? options)
        {
            options ??= TtsOptions.Default;
            if (_config == null) return options;

            options.DebugMode ??= _config.DebugMode;
            options.MaxRetries ??= _config.Inference.MaxRetries;
            options.MinTokenMultiplierChinese ??= _config.Inference.MinTokenMultiplierChinese;
            options.MinTokenMultiplierJapanese ??= _config.Inference.MinTokenMultiplierJapanese;
            options.MinTokenMultiplierEnglish ??= _config.Inference.MinTokenMultiplierEnglish;
            options.MinTokenMultiplierOther ??= _config.Inference.MinTokenMultiplierOther;
            options.SampleSteps ??= _config.Inference.SampleSteps;
            options.CfgRate ??= _config.Inference.CfgRate;

            // 同步 DebugMode 实例状态，以便 DebugLog 工作
            this.DebugMode = options.DebugMode.Value;

            return options;
        }

        /// <summary>
        /// GPT 自回归 KV Cache。
        /// <para>
        /// 上游导出的图每步都会把完整 cache 作为 <c>k_cache_new</c> / <c>v_cache_new</c> 输出
        /// （[24,1,2000,512] 约 98 MB × 2）。旧实现每步 <c>Tensor.Clone()</c> 复制一遗一逼，
        /// 实测占单句总耗时的 32%；这里改为把本轮输出的 OrtValue 直接当作下一轮输入（零拷贝），
        /// 只在名称上从 <c>*_new</c> 改回 <c>k_cache</c> / <c>v_cache</c>。
        /// </para>
        /// <para>
        /// 内存所有权：<c>_owner</c> 持有上一轮的结果集合，必须等下一轮 Run 读完才能释放，
        /// 所以 Advance 里“先接管、后释放上一轮”， Dispose 时释放最后一轮。
        /// </para>
        /// </summary>
        private sealed class GptStepCache : IGptStepCache
        {
            private readonly InferenceEngineV2 _owner;
            private readonly InferenceSession? _session;
            private readonly bool _slot;
            private readonly GPT_KV_Cache? _full;
            private readonly GPT_KV_SlotCache? _slotCache;
            private readonly GPT_KV_NativeSlotCache? _nativeCache;

            public GptStepCache(InferenceEngineV2 owner, float[] kData, float[] vData, int topk)
            {
                _owner = owner;
                if (owner._gptStepBackend != null)
                {
                    _nativeCache = new GPT_KV_NativeSlotCache(owner, owner._gptStepBackend, kData, vData);
                    return;
                }
                _session = owner._gptStepSession!;
                _slot = owner._gptSlotMode;
                if (_slot)
                    _slotCache = new GPT_KV_SlotCache(owner, _session, kData, vData, topk);
                else
                    _full = new GPT_KV_Cache(kData, vData, owner.GetKvCacheShape(), owner.Stats);
            }

            public (float[] Values, long[] Indices) Step(long token, long[] xLen, long[] yLen, int step)
            {
                if (_nativeCache != null) return _nativeCache.Step(token, xLen, yLen, step);
                if (_slotCache != null) return _slotCache.Step(token, xLen, yLen, step);
                return _full!.Step(_session!, token, xLen, yLen, step);
            }

            public void Dispose()
            {
                _full?.Dispose();
                _slotCache?.Dispose();
                _nativeCache?.Dispose();
            }
        }

        /// <summary>Native gpt_step slot cache: keeps the [24,1,512,512] K/V arrays in managed memory.</summary>
        private sealed class GPT_KV_NativeSlotCache : IDisposable
        {
            private readonly InferenceEngineV2 _owner;
            private readonly IGptStep _step;
            private readonly float[] _k;
            private readonly float[] _v;
            private readonly int _layers;
            private readonly int _seq;
            private readonly int _dim;

            public GPT_KV_NativeSlotCache(InferenceEngineV2 owner, IGptStep step, float[] kData, float[] vData)
            {
                _owner = owner;
                _step = step;
                var shape = owner.GetKvCacheShape();
                _layers = shape[0];
                _seq = shape[2];
                _dim = shape[3];
                _k = GPT_KV_Cache.TrimCache(kData, shape);
                _v = GPT_KV_Cache.TrimCache(vData, shape);
            }

            public (float[] Values, long[] Indices) Step(long token, long[] xLen, long[] yLen, int step)
            {
                long xl = xLen.Length > 0 ? xLen[0] : 0;
                long yl = yLen.Length > 0 ? yLen[0] : 0;
                long t0 = Stopwatch.GetTimestamp();
                var output = _step.Step(token, _k, _v, xl, yl, step);
                _owner.Stats.GptStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                _owner.Stats.GptSteps++;

                int w = (int)output.WriteIdx;
                if (w < 0 || w >= _seq)
                    throw new InvalidOperationException($"gpt_step slot 写入位置越界: {w} (seq={_seq})");
                int rowStride = _seq * _dim;
                for (int l = 0; l < _layers; l++)
                {
                    long dst = (long)l * rowStride + (long)w * _dim;
                    Array.Copy(output.KNew, (long)l * _dim, _k, dst, _dim);
                    Array.Copy(output.VNew, (long)l * _dim, _v, dst, _dim);
                }
                _owner.Stats.KvHandoffs++;
                return (output.TopkValues, output.TopkIndices);
            }

            public void Dispose() { }
        }

        private interface IGptStepCache : IDisposable
        {
            /// <summary>跑一步 gpt_step 并更新 KV cache，返回下一步的 topk 分布。</summary>
            (float[] Values, long[] Indices) Step(long token, long[] xLen, long[] yLen, int step);
        }

        private sealed class GPT_KV_Cache : IDisposable
        {
            private readonly InferenceStats? _stats;
            private IDisposableReadOnlyCollection<DisposableNamedOnnxValue>? _owner;
            private NamedOnnxValue _k;
            private NamedOnnxValue _v;

            public NamedOnnxValue KCache => _k;
            public NamedOnnxValue VCache => _v;

            public GPT_KV_Cache(float[] kData, float[] vData, int[] shape, InferenceStats? stats = null)
            {
                _stats = stats;
                _k = NamedOnnxValue.CreateFromTensor("k_cache", new DenseTensor<float>(TrimCache(kData, shape), shape));
                _v = NamedOnnxValue.CreateFromTensor("v_cache", new DenseTensor<float>(TrimCache(vData, shape), shape));
            }

            /// <summary>
            /// encoder 往往固定按 max_len（导出时常见 2000）输出整份 cache，
            /// 而 gpt_step 的容量可以用 <c>tools/shrink_gpt_kv.py</c> 缩到 512 等更小的值。
            /// 这里把多余帧裁掉（[layers, batch, seq, dim] 布局，每段取前 seq 帧）。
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

            /// <summary>跑一步 gpt_step（输入整份 cache，输出也是整份 cache）。</summary>
            public (float[] Values, long[] Indices) Step(InferenceSession session, long token,
                                                        long[] xLen, long[] yLen, int step)
            {
                var inputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("samples", new DenseTensor<long>(new[] { token }, new[] { 1, 1 })),
                    _k,
                    _v,
                    NamedOnnxValue.CreateFromTensor("x_len", new DenseTensor<long>(xLen, new[] { 1 })),
                    NamedOnnxValue.CreateFromTensor("y_len", new DenseTensor<long>(yLen, new[] { 1 })),
                    NamedOnnxValue.CreateFromTensor("idx", new DenseTensor<long>(new long[] { step }, new[] { 1 }))
                };

                long t0 = Stopwatch.GetTimestamp();
                var results = session.Run(inputs);
                if (_stats != null)
                {
                    _stats.GptStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    _stats.GptSteps++;
                }

                var values = results.First(r => r.Name == "topk_values").AsTensor<float>().ToArray();
                var indices = results.First(r => r.Name == "topk_indices").AsTensor<long>().ToArray();
                Advance(results);
                return (values, indices);
            }

            /// <summary>把本轮输出接管为下一轮输入（不复制，仅改绑名字）。</summary>
            public void Advance(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results)
            {
                var newK = results.First(r => r.Name == "k_cache_new");
                var newV = results.First(r => r.Name == "v_cache_new");

                // 上一轮输出到此刻才安全释放（本轮 Run 已读完它）
                _owner?.Dispose();
                _owner = results;

                newK.Name = "k_cache";
                newV.Name = "v_cache";
                _k = newK;
                _v = newV;
                if (_stats != null) _stats.KvHandoffs++;
            }

            public void Dispose()
            {
                _owner?.Dispose();
                _owner = null;
            }
        }

        /// <summary>
        /// slot 版 gpt_step（<c>tools/gpt_step_slot.py</c> 改写）：图只回每层的 1 个新帧，
        /// 引擎把整份 cache 拿在自己手里、每步只改一行。
        /// <para>
        /// 原图每步都要把 [24,1,512,512] 的 K/V 各写一遍（共 ~96 MB），而这部分占了
        /// 单步耗时的 ~70%；slot 版靠 IoBinding 把 cache 直接绑在引擎的托管数组上（零拷贝），
        /// 加上 int8 权重，实测 18.5 → 10.7 ms/step。
        /// </para>
        /// </summary>
        private sealed class GPT_KV_SlotCache : IDisposable
        {
            private readonly InferenceEngineV2 _owner;
            private readonly InferenceSession _session;
            private readonly OrtIoBinding _binding;
            private readonly RunOptions _runOptions = new();
            private readonly List<OrtValue> _bound = new();

            private readonly float[] _k;
            private readonly float[] _v;
            private readonly int _layers;
            private readonly int _seq;
            private readonly int _dim;

            private readonly long[] _samples = new long[1];
            private readonly long[] _xLen = new long[1];
            private readonly long[] _yLen = new long[1];
            private readonly long[] _idx = new long[1];
            private readonly float[] _topkValues;
            private readonly long[] _topkIndices;
            private readonly float[] _kNew;
            private readonly float[] _vNew;
            private readonly long[] _writeIdx;
            private readonly int _writeIdxFlat;

            public GPT_KV_SlotCache(InferenceEngineV2 owner, InferenceSession session,
                                    float[] kData, float[] vData, int topk)
            {
                _owner = owner;
                _session = session;
                var shape = owner.GetKvCacheShape();
                _layers = shape[0];
                _seq = shape[2];
                _dim = shape[3];

                long expected = (long)_layers * shape[1] * _seq * _dim;
                _k = GPT_KV_Cache.TrimCache(kData, shape);
                _v = GPT_KV_Cache.TrimCache(vData, shape);

                _topkValues = new float[topk];
                _topkIndices = new long[topk];
                _kNew = new float[(long)_layers * _dim];
                _vNew = new float[(long)_layers * _dim];

                var wiShape = session.OutputMetadata.TryGetValue("write_idx", out var wiMeta) &&
                              wiMeta.Dimensions.All(d => d > 0)
                    ? wiMeta.Dimensions.Select(d => (long)d).ToArray()
                    : new long[] { 1, 1, _seq };
                _writeIdxFlat = (int)wiShape.Aggregate(1L, (a, b) => a * b);
                _writeIdx = new long[_writeIdxFlat];

                _binding = session.CreateIoBinding();
                Bind(_samples, new long[] { 1, 1 }, "samples");
                Bind(_k, new long[] { _layers, shape[1], _seq, _dim }, "k_cache");
                Bind(_v, new long[] { _layers, shape[1], _seq, _dim }, "v_cache");
                Bind(_xLen, new long[] { 1 }, "x_len");
                Bind(_yLen, new long[] { 1 }, "y_len");
                Bind(_idx, new long[] { 1 }, "idx");

                BindOutput(_topkValues, new long[] { 1, topk }, "topk_values");
                BindOutput(_topkIndices, new long[] { 1, topk }, "topk_indices");
                BindOutput(_kNew, new long[] { _layers, 1, _dim }, "k_new");
                BindOutput(_vNew, new long[] { _layers, 1, _dim }, "v_new");
                BindOutput(_writeIdx, wiShape, "write_idx");
            }

            private void Bind(long[] buffer, long[] shape, string name)
            {
                var value = OrtValue.CreateTensorValueFromMemory(buffer, shape);
                _bound.Add(value);
                _binding.BindInput(name, value);
            }

            private void Bind(float[] buffer, long[] shape, string name)
            {
                var value = OrtValue.CreateTensorValueFromMemory(buffer, shape);
                _bound.Add(value);
                _binding.BindInput(name, value);
            }

            private void BindOutput(float[] buffer, long[] shape, string name)
            {
                var value = OrtValue.CreateTensorValueFromMemory(buffer, shape);
                _bound.Add(value);
                _binding.BindOutput(name, value);
            }

            private void BindOutput(long[] buffer, long[] shape, string name)
            {
                var value = OrtValue.CreateTensorValueFromMemory(buffer, shape);
                _bound.Add(value);
                _binding.BindOutput(name, value);
            }

            public (float[] Values, long[] Indices) Step(long token, long[] xLen, long[] yLen, int step)
            {
                _samples[0] = token;
                _idx[0] = step;
                Array.Copy(xLen, _xLen, Math.Min(xLen.Length, _xLen.Length));
                Array.Copy(yLen, _yLen, Math.Min(yLen.Length, _yLen.Length));

                long t0 = Stopwatch.GetTimestamp();
                _session.RunWithBinding(_runOptions, _binding);
                _owner.Stats.GptStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                _owner.Stats.GptSteps++;

                int w = (int)_writeIdx[0];
                if (w < 0 || w >= _seq)
                    throw new InvalidOperationException($"gpt_step slot 版给出的写入位置越界: {w} (seq={_seq})");

                int frameLen = _dim;
                int rowStride = _seq * _dim;
                for (int l = 0; l < _layers; l++)
                {
                    long dst = (long)l * rowStride + (long)w * frameLen;
                    Array.Copy(_kNew, (long)l * frameLen, _k, dst, frameLen);
                    Array.Copy(_vNew, (long)l * frameLen, _v, dst, frameLen);
                }

                _owner.Stats.KvHandoffs++;
                return (_topkValues, _topkIndices);
            }

            public void Dispose()
            {
                _binding.Dispose();
                _runOptions.Dispose();
                foreach (var v in _bound) v.Dispose();
            }
        }

        /// <summary>
        /// 流式窗口的 cfm/声码器形状（= ref+core+future）在首窗时才会撞上 DirectML 编译，
        /// 这里在合成开始时用零输入先把它们编译掉，让编译与“首批 66 个语义 token 的生成”重叠。
        /// 进程内只做一次（幂等）。
        /// </summary>
        internal void WarmupStreamingShapes(int cfmFrames, int vocFrames)
        {
            if (_streamShapesWarm) return;
            _streamShapesWarm = true;
            try
            {
                int melCh = _v5Config.MelChannels;
                if (cfmFrames > 0 && _cfmStepMaskedSession != null && _cfmBucketFrames > 0)
                {
                    int work = (Math.Max(cfmFrames, 1) + _cfmBucketFrames - 1) / _cfmBucketFrames * _cfmBucketFrames;
                    var x = new float[(long)melCh * work];
                    var stat = new float[(long)work * 1024];
                    var mask = new float[work];
                    Array.Fill(mask, 1f);
                    long t0 = Stopwatch.GetTimestamp();
                    RunV5CfmStepStatic(_cfmStepMaskedSession, x, 0f, stat, mask, melCh, work);
                    DebugLog($"[V5] 流式形状预热: cfm {work} 帧 {Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F0}ms");
                }
                if (vocFrames > 0 && _vocoderSession != null && _vocoderBucketFrames > 0)
                {
                    long t0 = Stopwatch.GetTimestamp();
                    RunV5Vocoder(new float[(long)melCh * Math.Max(vocFrames, 1)], melCh, vocFrames, vocFrames);
                    DebugLog($"[V5] 流式形状预热: 声码器 {vocFrames} 帧 {Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F0}ms");
                }
            }
            catch (Exception ex)
            {
                DebugLog($"[V5] ⚠️ 流式形状预热失败（忽略）: {ex.Message}");
            }
        }

        /// <summary>带计时统计的 gpt_step 调用。</summary>
        private IDisposableReadOnlyCollection<DisposableNamedOnnxValue> RunGptStepTimed(
            List<NamedOnnxValue> inputs)
        {
            long t0 = Stopwatch.GetTimestamp();
            var results = _gptStepSession!.Run(inputs);
            Stats.GptStepMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            Stats.GptSteps++;
            return results;
        }

        public void Dispose()
        {
            if (IsShared) return;

            _sslSession?.Dispose();
            _bertSession?.Dispose();
            _vqEncoderSession?.Dispose();
            _gptEncoderSession?.Dispose();
            _gptStepSession?.Dispose();
            _sovitsSession?.Dispose();
            (_sovitsBackend as IDisposable)?.Dispose();
            _svSession?.Dispose();
            _cfmStepSession?.Dispose();
            _vocoderSession?.Dispose();
        }
    }
}

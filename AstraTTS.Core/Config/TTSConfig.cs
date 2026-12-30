using System.Text.Json.Serialization;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;
using AstraTTS.Core.Core;

namespace AstraTTS.Core.Config
{
    public class TTSConfig
    {
        // ============================================================
        // 资源目录配置 (核心路径 - 只需配置这个)
        // ============================================================

        private string _resourcesDir = "resources";
        public string ResourcesDir
        {
            get => Path.IsPathRooted(_resourcesDir)
                ? _resourcesDir
                : Path.Combine(AppDomain.CurrentDomain.BaseDirectory, _resourcesDir);
            set => _resourcesDir = value;
        }

        // ============================================================
        // 派生路径 (自动计算，无需手动配置)
        // ============================================================

        /// <summary>
        /// 共享资源目录 (字典等)
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string SharedDir => Path.Combine(ResourcesDir, "shared");

        /// <summary>
        /// 字典目录
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string DictionariesDir => Path.Combine(SharedDir, "dictionaries");

        /// <summary>
        /// V1 引擎共享资源目录 (BERT, HuBERT 等)
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string V1ExtraDir => Path.Combine(SharedDir, "v1_extra");

        /// <summary>
        /// V1 引擎音色特定模型目录
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string ModelsV1BaseDir => Path.Combine(ResourcesDir, "models_v1");

        /// <summary>
        /// V2 引擎模型基础目录
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string ModelsV2BaseDir => Path.Combine(ResourcesDir, "models_v2");

        /// <summary>
        /// 获取指定 Avatar 的 V1 模型目录
        /// </summary>
        public string GetModelsV1Dir(string avatarId) => ResolveModelDir(ModelsV1BaseDir, avatarId);

        /// <summary>
        /// 获取指定 Avatar 的 V2 模型目录
        /// </summary>
        public string GetModelsV2Dir(string avatarId) => ResolveModelDir(ModelsV2BaseDir, avatarId);

        private static string ResolveModelDir(string baseDir, string modelId)
        {
            if (!ResourcePathSecurity.TryResolveResourceDirectory(baseDir, modelId, out var resolvedDir, out var error))
                throw new TtsValidationException($"无效的模型目录 ID: {error}");
            return resolvedDir;
        }

        /// <summary>
        /// 运行时模型目录 ID 覆盖（仅由多模型路由器按池设置，不持久化到配置文件）。
        /// 非空时 <see cref="ModelsV1Dir"/> 与 <see cref="ModelsV2Dir"/> 使用该值，否则回退到 <see cref="DefaultAvatarId"/>。
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        internal string? RuntimeModelId { get; set; }

        /// <summary>
        /// 获取默认 Avatar 的 V1 模型目录 (兼容旧代码)
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string ModelsV1Dir => GetModelsV1Dir(string.IsNullOrWhiteSpace(RuntimeModelId) ? DefaultAvatarId : RuntimeModelId!);

        /// <summary>
        /// 获取默认 Avatar 的 V2 模型目录 (兼容旧代码)
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string ModelsV2Dir => GetModelsV2Dir(string.IsNullOrWhiteSpace(RuntimeModelId) ? DefaultAvatarId : RuntimeModelId!);

        // ============================================================
        // V1 引擎模型路径
        // ============================================================

        [JsonIgnore]
        [YamlIgnore]
        public string HubertPath => Path.Combine(V1ExtraDir, "hubert", "chinese-hubert-base_full.onnx");

        [JsonIgnore]
        [YamlIgnore]
        public string SpeakerEncoderPath => Path.Combine(V1ExtraDir, "speaker_encoder.onnx");

        // V1 音色特定的 VITS 模型目录 (核心模型直接放置在音色目录下)
        [JsonIgnore]
        [YamlIgnore]
        public string V1TtsDir => ModelsV1Dir;

        [JsonIgnore]
        [YamlIgnore]
        public string BertModelPath => Path.Combine(V1ExtraDir, "bert", "roberta.onnx");

        [JsonIgnore]
        [YamlIgnore]
        public string TokenizerJsonPath => Path.Combine(V1ExtraDir, "bert", "tokenizer", "tokenizer.json");

        // ============================================================
        // 按 Avatar 获取 V1 路径
        // ============================================================

        // public string GetHubertPath(string avatarId) => HubertPath;
        // public string GetSpeakerEncoderPath(string avatarId) => SpeakerEncoderPath;
        // public string GetV1TtsDir(string avatarId) => GetModelsV1Dir(avatarId);
        // public string GetBertModelPath(string avatarId) => BertModelPath;
        // public string GetTokenizerJsonPath(string avatarId) => TokenizerJsonPath;

        // ============================================================
        // 共享资源路径 (G2P 字典与模型)
        // ============================================================

        [JsonIgnore]
        [YamlIgnore]
        public string G2PDir => Path.Combine(SharedDir, "g2p");

        [JsonIgnore]
        [YamlIgnore]
        public string G2PDictsDir => Path.Combine(G2PDir, "dicts");

        [JsonIgnore]
        [YamlIgnore]
        public string G2PModelsDir => Path.Combine(G2PDir, "models");

        [JsonIgnore]
        [YamlIgnore]
        public string CmuDict => Path.Combine(G2PDictsDir, "english", "cmudict.dict");

        [JsonIgnore]
        [YamlIgnore]
        public string PinyinDict => Path.Combine(G2PDictsDir, "chinese", "mandarin_pinyin.dict");

        [JsonIgnore]
        [YamlIgnore]
        public string ChineseG2PDict => Path.Combine(G2PDictsDir, "chinese", "opencpop-strict.txt");

        [JsonIgnore]
        [YamlIgnore]
        public string PolyphonicJson => Path.Combine(G2PDictsDir, "chinese", "polyphonic.json");

        [JsonIgnore]
        [YamlIgnore]
        public string NeuralG2PModel => Path.Combine(G2PModelsDir, "checkpoint20.npz");

        [JsonIgnore]
        [YamlIgnore]
        public string EnglishSpecialDict => Path.Combine(G2PDictsDir, "english", "en_special_words.txt");

        /// <summary>
        /// 英文词性标注模型目录
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string EnglishPosTaggerDir => Path.Combine(G2PModelsDir, "english", "taggers", "averaged_perceptron_tagger_eng");

        /// <summary>
        /// 英文单词分割数据目录
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string EnglishWordSegmentDir => Path.Combine(G2PModelsDir, "english", "wordsegment");

        /// <summary>
        /// 日语 OpenJTalk 词典目录
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string JapaneseDictDir => Path.Combine(G2PDictsDir, "japanese", "open_jtalk_dic_utf_8-1.11");

        [JsonIgnore]
        [YamlIgnore]
        public string JiebaDictDir => Path.Combine(G2PDictsDir, "chinese", "jieba");

        // ============================================================
        // 音色 (Avatar) 配置
        // ============================================================

        /// <summary>
        /// 默认音色 ID。如果请求中不指定，则使用此音色。
        /// </summary>
        public string DefaultAvatarId { get; set; } = "default";

        /// <summary>
        /// 音色目录。
        /// </summary>
        [JsonIgnore]
        [YamlIgnore]
        public string AvatarsDir => Path.Combine(ResourcesDir, "avatars");

        /// <summary>
        /// 音色列表。可以在配置文件中手动定义，也可以从 AvatarsDir 自动扫描。
        /// </summary>
        public List<Avatar> Avatars { get; set; } = new();

        /// <summary>
        /// 获取默认 Avatar
        /// </summary>
        public Avatar? GetDefaultAvatar()
        {
            return Avatars.FirstOrDefault(a => a.Id == DefaultAvatarId) ?? Avatars.FirstOrDefault();
        }

        /// <summary>
        /// 获取默认参考音频的完整路径和文本
        /// </summary>
        // public (string audioPath, string text)? GetDefaultReferenceAudio()
        // {
        //     var avatar = GetDefaultAvatar();
        //     if (avatar == null) return null;

        //     var reference = avatar.GetDefaultReference();
        //     if (reference == null) return null;

        //     var fullPath = reference.GetFullAudioPath(AvatarsDir, avatar.Id);
        //     return (fullPath, reference.Text);
        // }

        // ============================================================
        // 引擎选择
        // ============================================================

        /// <summary>
        /// 使用 V2 推理引擎 (基于 GPT-SoVITS minimal inference)。
        /// 默认开启：V2 引擎为纯托管 safetensors + 无 ORT 路径；仅旧 V1 模型需要显式设为 false。
        /// </summary>
        public bool UseEngineV2 { get; set; } = true;

        // ============================================================
        // 硬件加速
        // ============================================================

        /// <summary>
        /// 是否启用 DirectML 加速（仅 Windows + 含 DML EP 的原生库有效）。
        /// 实测在 Intel Arc A770 上 cfm_step 快 ~20 倍、48kHz 声码器快 ~17 倍（误差 ~1e-5）。
        /// 需要带 DirectML 的构建（dotnet build -p:OrtDirectML=true，固定 ORT 1.24.4）。
        /// </summary>
        public bool UseDirectML { get; set; } = false;

        /// <summary>
        /// cfm_step 的定长桶步长（帧）。0 = 不填充（默认，除非开了 DirectML）。
        /// DirectML 按具体形状编译着色器（新形状首次 9~53 秒），把 T 对齐到 bucket 后
        /// 形状数量有限，同一桶只会编译一次。需要导出的 cfm_step 带 mask 输入，
        /// 填充帧会被上游 Attention 的 bool attn_mask 屏蔽，结果与不填充等价。
        /// 开了 UseDirectML 且未显式设置时，默认 64。
        /// </summary>
        public int? CfmBucketFrames { get; set; }

        /// <summary>
        /// DirectML 的定长桶预热列表（帧）。DirectML 对每个新形状要编译一次 shader
        /// （cfm_step_masked 冷启 ~9 s、vocoder 冷启 ~19 s），长句会因为不断命中新桶而变慢。
        /// 填上常用桶（例如 448/512/640/832/896/1024）后，引擎会在后台线程先跑一遍，
        /// 让首次真实请求不再付编译代价。留空（默认）= 不预热。
        /// </summary>
        public List<int>? DirectMLWarmupFrames { get; set; }

        /// <summary>
        /// 声码器的定长桶步长（帧）。0 = 不填充（默认）。
        /// 声码器是纯卷积，padding 只影响最后 ~100 ms（实测 [0:n-9600] 完全一致，
        /// [n-4800:n] 才 8e-2）；补零语义就是“后面是静音”，所以适合定长桶。
        /// 开了 UseDirectML 且声码器在 DirectMLSessions 里时，默认 64。
        /// </summary>
        public int? VocoderBucketFrames { get; set; }

        /// <summary>
        /// V5 声码器执行后端。V2 引擎已移除 ONNX Runtime 路径，仅支持 safetensors
        /// （模型目录需含 vocoder.safetensors）。该配置项保留用于兼容旧配置文件，设为 onnx 会报错。
        /// </summary>
        public string V5VocoderBackend { get; set; } = "safetensors";

        /// <summary>
        /// V5 参考音频前端后端。V2 引擎仅支持 safetensors（需 v5_frontend.safetensors）。
        /// </summary>
        public string V5FrontendBackend { get; set; } = "safetensors";

        /// <summary>
        /// 语义 VQ 编码器后端。V2 引擎仅支持 safetensors（需 vq_encoder.safetensors）。
        /// </summary>
        public string VqEncoderBackend { get; set; } = "safetensors";

        /// <summary>
        /// V5 CFM 静态条件编码器后端。V2 引擎仅支持 safetensors（需 cfm_cond.safetensors）。
        /// </summary>
        public string V5CfmCondBackend { get; set; } = "safetensors";

        /// <summary>
        /// HuBERT SSL 特征提取后端。V2 引擎仅支持 safetensors（需 ssl.safetensors）。
        /// </summary>
        public string SslBackend { get; set; } = "safetensors";

        /// <summary>
        /// RoBERTa/BERT 文本编码后端。V2 引擎仅支持 safetensors（需 bert.safetensors，
        /// 优先放在 shared/v1_extra/bert/ 或模型目录下）。
        /// </summary>
        public string BertBackend { get; set; } = "safetensors";

        /// <summary>
        /// GPT 文本编码器后端。V2 引擎仅支持 safetensors（需 gpt_encoder.safetensors）。
        /// </summary>
        public string GptEncoderBackend { get; set; } = "safetensors";

        /// <summary>
        /// GPT 自回归单步后端。V2 引擎仅支持 safetensors（需 gpt_step.safetensors；
        /// 加载器按 schema 自动识别 V5 int8 或 v2ProPlus F32 权重）。
        /// </summary>
        public string GptStepBackend { get; set; } = "safetensors";

        /// <summary>
        /// v2ProPlus SoVITS 声码器后端。V2 引擎仅支持 safetensors（需 sovits.safetensors）。
        /// </summary>
        public string SovitsBackend { get; set; } = "safetensors";

        /// <summary>
        /// V5 CFM DiT 单步后端。V2 引擎仅支持 safetensors（需 cfm_step.safetensors）。
        /// </summary>
        public string V5CfmStepBackend { get; set; } = "safetensors";

        /// <summary>
        /// V5 条件编码器后端。V2 引擎仅支持 safetensors（需 v5_encp.safetensors）。
        /// </summary>
        public string V5EncpBackend { get; set; } = "safetensors";

        /// <summary>
        /// V5 流式合成是否把声学窗口（encp/CFM/声码器）丢到后台线程，与语义 token 生成重叠。
        /// 默认开启：GPU 跑窗口时 CPU 继续自回归，实测短句总耗时 6.2s（串行 7.0s）。
        /// 关掉它可得到“一步一窗口”的对照数据（诊断用）。
        /// </summary>
        public bool? StreamPipeline { get; set; }

        /// <summary>
        /// 按子图单独指定 intra-op 线程数，例如 <c>{ gpt_step: 8 }</c>。
        /// gpt_step 是 batch=1 的 GEMV + 48 套 ScatterElements，实测 8 线程最快
        /// （18 线程反而慢 15%：权重 GEMM 只能切 2 个 block，自旋/同步开销占上风）；
        /// cfm_step / vocoder 则是线程越多越好。未列举的子图仍用 IntraOpNumThreads。
        /// </summary>
        public Dictionary<string, int>? IntraOpThreadsByGraph { get; set; }

        /// <summary>
        /// 按子图覆盖线程自旋（<c>session.intra_op.allow_spinning</c>），例如 <c>{ gpt_step: true }</c>。
        /// 自回归每个步都是微秒级串行调用，自旋能接住下一个 Run：slot + int8 下实测
        /// 13.6 → 11.0 ms/step。但 cfm/声码器这种千帧级大图自旋反而抢核变慢，
        /// 所以只建议对 gpt_step 开。未列举的子图仍用 IntraOpAllowSpinning。
        /// </summary>
        public Dictionary<string, bool>? IntraOpSpinningByGraph { get; set; }

        /// <summary>
        /// 启用 DirectML 的子图列表，可选值：
        ///   gpt / gpt_step / ssl / bert / vq / cfm / vocoder / encp / frontend / sovits / sv
        /// 留空（默认）时只为 cfm / vocoder / encp 启用：
        /// 这三张图是千帧级的大张量卷积/GEMM，GPU 收益最大；
        /// gpt_step 是 batch=1 的百余次序贯小 kernel，GPU 反而吃亏。
        /// </summary>
        public List<string>? DirectMLSessions { get; set; }

        /// <summary>
        /// V2 引擎 GPU 加速器：<c>cpu</c>（默认）| <c>auto</c> | <c>vulkan</c>。
        /// M2 阶段仅 V5 的 cfm_step / cfm_cond 已迁移到 Vulkan，其余模块保持 CPU。
        /// 设为 <c>cpu</c> 时完全走原有 CPU native 路径。
        /// </summary>
        public string V2Accelerator { get; set; } = "cpu";

        /// <summary>Vulkan 物理设备索引；-1 = 自动选择（优先独显 + 显存 + cooperative matrix）。</summary>
        public int VulkanDeviceIndex { get; set; } = -1;

        /// <summary>是否允许在自动选择 Vulkan 设备时使用软件 CPU 驱动（如 llvmpipe / SwiftShader，默认 false）。显式指定 VulkanDeviceIndex >= 0 或设置环境变量 ASTRATTS_VK_ALLOW_SOFTWARE=1 也可启用。</summary>
        public bool VulkanAllowSoftwareDevice { get; set; } = false;

        /// <summary>是否启用 Vulkan Validation Layer（开发/测试用，默认 false）。</summary>
        public bool VulkanValidation { get; set; } = false;

        /// <summary>
        /// 启用 Vulkan 加速的子图列表，可选值：cfm（cfm_step）/ cfm_cond / vocoder / encp /
        /// gpt_encoder / sovits。留空时使用默认集合（V5: cfm, cfm_cond, vocoder, encp, gpt_encoder；
        /// v2ProPlus: sovits）；M6 已支持 V5 全部模块与 v2ProPlus sovits，其余自动回退 CPU。
        /// </summary>
        public List<string>? VulkanModules { get; set; }

        /// <summary>Vulkan 初始化/执行失败时是否回退到 CPU native 后端（默认 true）。</summary>
        public bool VulkanFallbackToCpu { get; set; } = true;

        /// <summary>Vulkan 计算精度：f32（默认，通用着色器路径，跨平台）/ fp16（显式启用 V5 cfm_step 的 cooperative matrix fp16_io_f32 混合精度）/ auto（设备支持时启用 fp16）；其余模块始终保持 F32。</summary>
        public string VulkanPrecision { get; set; } = "f32";

        /// <summary>
        /// 是否启用 CoreML 加速（仅 macOS 有效）。
        /// 默认关闭：实测对 GPT-SoVITS 这类带循环控制流的模型，CoreML 子图切分反而比纯 CPU 慢，
        /// 且首次加载需 ANE 编译耗时数十秒。仅在你确认自己的模型受益时开启。
        /// </summary>
        public bool UseCoreML { get; set; } = false;

        /// <summary>
        /// CoreML 加速标志位组合（仅 macOS 有效）。
        /// 0   = 默认 (CPU + ANE + GPU 全用)
        /// 1   = COREML_FLAG_USE_CPU_ONLY (仅 CPU，不推荐)
        /// 2   = COREML_FLAG_ENABLE_ON_SUBGRAPH (子图回退)
        /// 4   = COREML_FLAG_ONLY_ENABLE_DEVICE_WITH_ANE (优先 ANE)
        /// 8   = COREML_FLAG_ONLY_ALLOW_STATIC_INPUT_SHAPES
        /// 16  = COREML_FLAG_CREATE_MLPROGRAM (使用 MLProgram 格式，更现代但兼容性略差)
        /// 推荐: 2 (子图回退) 以兼顾兼容性
        /// </summary>
        public uint CoreMLFlags { get; set; } = 2;

        // ============================================================
        // 性能配置
        // ============================================================

        /// <summary>
        /// ONNX Runtime 内部操作并行线程数。0 表示使用默认值。
        /// </summary>
        public int IntraOpNumThreads { get; set; } = 0;

        /// <summary>
        /// ONNX Runtime 跨操作并行线程数。0 表示使用默认值。
        /// </summary>
        public int InterOpNumThreads { get; set; } = 0;

        /// <summary>
        /// 图优化级别 (0=禁用, 1=基础, 2=激进)。留空时使用 2（ORT_ENABLE_ALL）。
        /// 实测（v5turbo / Xeon E5-2696 v3）：vocoder 450 帧 837→691 ms（−17%），
        /// v5_encp 110 帧 149→136 ms（−8%），cfm_step 860 帧 788→753 ms（−4%）。
        /// </summary>
        public int? GraphOptimizationLevel { get; set; }

        /// <summary>
        /// 是否允许 intra-op 工作线程自旋等待（<c>session.intra_op.allow_spinning</c>）。
        /// 留空时：macOS 开启（系统调度延迟大），其余平台关闭。
        /// 实测在本机开启反而变慢（cfm_step 661→766 ms），所以默认不开。
        /// </summary>
        public bool? IntraOpAllowSpinning { get; set; }

        /// <summary>
        /// 推理池容量（并发数）。默认为 1。
        /// </summary>
        public int PoolCapacity { get; set; } = 1;

        /// <summary>
        /// 单个模型池等待队列的最大长度（未分别设置 <see cref="MaxHighQueueDepth"/> / <see cref="MaxNormalQueueDepth"/> 时的总上限）。默认 64。
        /// 设为 0 表示引擎全忙时立即拒绝（HTTP 429）；小于 0 表示不限制队列深度。
        /// 仅设置本字段时，默认会为 High 优先级保留一部分队列配额（约 25%，至少 1），避免 Normal 批处理打满队列导致交互式流式请求被拒。
        /// </summary>
        public int MaxQueueDepth { get; set; } = 64;

        /// <summary>
        /// High 优先级（交互式流式）等待队列的最大长度。留空时从 <see cref="MaxQueueDepth"/> 自动派生预留配额。
        /// 设为 0 表示引擎全忙时立即拒绝（HTTP 429）；小于 0 表示不限制队列深度。
        /// </summary>
        public int? MaxHighQueueDepth { get; set; }

        /// <summary>
        /// Normal 优先级（非流式/批量）等待队列的最大长度。留空时从 <see cref="MaxQueueDepth"/> 扣除 High 预留配额后派生。
        /// 设为 0 表示引擎全忙时立即拒绝（HTTP 429）；小于 0 表示不限制队列深度。
        /// </summary>
        public int? MaxNormalQueueDepth { get; set; }

        /// <summary>
        /// 等待引擎租约（及 ffmpeg 编码槽位）的超时时间（毫秒）。默认 30000（30 秒）。
        /// 超时后抛出 <see cref="TtsQueueTimeoutException"/>（HTTP 503）；小于等于 0 表示不设超时。
        /// </summary>
        public int QueueTimeoutMs { get; set; } = 30000;

        /// <summary>
        /// 队列满拒绝（HTTP 429）时返回的 Retry-After 响应头秒数。默认 1。
        /// </summary>
        public int QueueRetryAfterSeconds { get; set; } = 1;

        /// <summary>
        /// 防低优先级饥饿阈值：当 Normal 队列非空时，最多连续放行多少次 High 优先级租约后
        /// 必须放行 1 次 Normal 租约。默认 4（最小 1）。
        /// </summary>
        public int MaxConsecutiveHighPriorityLeases { get; set; } = 4;

        /// <summary>
        /// 单次 PredictBatchAsync / PredictBatchStreamAsync 调用的最大并发租约扇出数。
        /// 小于等于 0（默认）时自动取 PoolCapacity，避免单个 32 项批请求瞬间打满等待队列。
        /// </summary>
        public int MaxBatchConcurrency { get; set; } = 0;

        /// <summary>
        /// OpenAI Audio 端点（/v1/audio/speech）允许同时运行的 ffmpeg 子进程上限。默认 2（最小 1）。
        /// </summary>
        public int MaxConcurrentFfmpeg { get; set; } = 2;

        /// <summary>
        /// OpenAI Audio 端点（/v1/audio/speech）等待 ffmpeg 编码槽位的最大队列深度。默认 16。
        /// 设为 0 表示 ffmpeg 槽位全忙时立即拒绝（HTTP 429）；小于 0 表示不限制队列深度。
        /// </summary>
        public int MaxFfmpegQueueDepth { get; set; } = 16;

        /// <summary>
        /// 是否复用内存（共享模型 Session）。默认为 true。
        /// </summary>
        public bool ReuseMemory { get; set; } = true;

        /// <summary>
        /// 多模型路由中空闲模型池的回收超时（秒）。0 表示不回收（默认，保留所有已加载模型）。
        /// 仅在非默认池无活跃租约、无在途初始化且空闲超过该时长时回收（请求路径惰性触发 + Web 后台定期回收）。
        /// 默认模型池始终固定在内存中，不会被空闲超时或 LRU 回收。
        /// </summary>
        public int ModelPoolIdleTimeoutSeconds { get; set; } = 0;

        /// <summary>
        /// 多模型路由中允许同时驻留内存的最大模型池数量。0 表示不限制（默认，向后兼容）。
        /// 设为正数时，加载新模型前若已达上限，将优先按 LRU 回收最久未使用的空闲非默认模型池；
        /// 若所有已加载模型池均被固定（默认池）或正在使用，则快速失败抛出容量异常。
        /// </summary>
        public int MaxLoadedModels { get; set; } = 0;

        /// <summary>
        /// 多模型路由中允许所有已加载模型池占用的最大 Vulkan 设备显存预算（字节，含权重与工作区）。
        /// 0 表示不限制（默认，向后兼容）。
        /// 设为正数时，加载新模型前若超出预算，将按 LRU 回收最久未使用的空闲非默认模型池；
        /// 若所有已加载模型池均被固定（默认池）或正在使用，则快速失败抛出容量异常。
        /// </summary>
        public long MaxVramBudgetBytes { get; set; } = 0;

        /// <summary>
        /// 多模型路由中允许所有已加载模型池占用的最大宿主 KV-Cache 内存预算（字节）。
        /// 0 表示不限制（默认，向后兼容）。
        /// 设为正数时，加载新模型前若超出预算，将按 LRU 回收最久未使用的空闲非默认模型池。
        /// </summary>
        public long MaxKvCacheBudgetBytes { get; set; } = 0;

        /// <summary>
        /// V5 量化 gpt_step 自动批大小（1..4，默认 4）。
        /// 多个并发请求共享同一后端时自动合并为批处理；单请求仍走 B=1 路径。
        /// </summary>
        public int GptStepBatchSize { get; set; } = 4;

        /// <summary>
        /// V5 Vulkan CFM DiT（cfm_step）跨请求 ragged 批大小（1..4，默认 4）。
        /// 并发请求共享 CFM 后端时自动合并为批处理，单请求仍走 B=1 路径。
        /// </summary>
        public int CfmStepBatchSize { get; set; } = 4;

        // ============================================================
        // 合成参数
        // ============================================================

        /// <summary>
        /// 语速调节 (0.5 - 2.0)
        /// </summary>
        public float Speed { get; set; } = 1.0f;

        /// <summary>
        /// 噪声系数 (影响音色变化)
        /// </summary>
        public float NoiseScale { get; set; } = 0.35f;

        /// <summary>
        /// Top-K 采样 (推荐 15-50)
        /// </summary>
        public int TopK { get; set; } = 15;

        /// <summary>
        /// 采样温度 (越高越随机)
        /// </summary>
        public float Temperature { get; set; } = 1.0f;

        /// <summary>
        /// 重复惩罚系数 (1.0 表示禁用，推荐 1.35，抑制自回归语义 token 复读/卡顿)
        /// </summary>
        public float RepetitionPenalty { get; set; } = 1.35f;

        /// <summary>
        /// Top-P 核采样阈值 ((0, 1]，1.0 表示禁用)
        /// </summary>
        public float TopP { get; set; } = 1.0f;

        /// <summary>
        /// 句间静音停顿时长（毫秒，合法范围 0-5000，默认 200ms）。设为 0 可关闭句间静音插入。
        /// </summary>
        public int SentencePauseMs { get; set; } = Core.AudioBoundaryStitcher.DefaultSentencePauseMs;

        /// <summary>
        /// 句间淡入淡出及超长单句切分交叉淡入淡出窗口时长（毫秒，合法范围 0-200，默认 10ms）。设为 0 可关闭边界平滑。
        /// </summary>
        public int BoundaryFadeMs { get; set; } = Core.AudioBoundaryStitcher.DefaultBoundaryFadeMs;

        /// <summary>
        /// 参考音频送入 SSL (HuBERT) 编码前的目标尾部静音保底时长（毫秒，合法范围 0-5000，默认 600ms）。
        /// 按 10ms 窗口从尾部测量已有静音并仅补齐差值；设为 0 可关闭自适应尾部静音补齐。
        /// </summary>
        public int ReferenceSslTrailingSilenceMs { get; set; } = Utils.AudioHelper.DefaultReferenceSslTrailingSilenceMs;

        /// <summary>
        /// 参考音频尾部静音检测的 RMS 阈值（dBFS，合法范围 -120 到 0，默认 -45 dBFS）。
        /// RMS 低于该阈值的连续尾部窗口视为已有静音。
        /// </summary>
        public float ReferenceSslSilenceThresholdDb { get; set; } = Utils.AudioHelper.DefaultReferenceSslSilenceThresholdDb;

        // ============================================================
        // 流式配置
        // ============================================================

        public int StreamingChunkSize { get; set; } = 22;
        public int StreamingPreBufferChunks { get; set; } = 2;
        public bool StreamingMode { get; set; } = true;

        // ============================================================
        // 音频后端
        // ============================================================

        public bool WasapiExclusiveMode { get; set; } = true;
        public int LockFreeBufferSize { get; set; } = 65536 * 32;

        // ============================================================
        // 调试与推理配置
        // ============================================================

        /// <summary>
        /// 是否启用调试模式。启用后会输出详细的推理日志。
        /// </summary>
        public bool DebugMode { get; set; } = false;

        public InferenceConfig Inference { get; set; } = new InferenceConfig();

        public class InferenceConfig
        {
            /// <summary>
            /// 最大重试次数。当生成的 Token 数不足时引擎会尝试重新生成。
            /// </summary>
            public int MaxRetries { get; set; } = 3;

            /// <summary>
            /// 中文最小预期 Token 系数 (默认 2.1)。数值越大重试概率越高。
            /// </summary>
            public float MinTokenMultiplierChinese { get; set; } = 2.1f;

            /// <summary>
            /// 日语最小预期 Token 系数 (默认 2.0)。
            /// </summary>
            public float MinTokenMultiplierJapanese { get; set; } = 2.0f;

            /// <summary>
            /// 英语最小预期 Token 系数 (默认 1.3)。
            /// </summary>
            public float MinTokenMultiplierEnglish { get; set; } = 1.3f;

            /// <summary>
            /// 标点/其它最小预期 Token 系数 (默认 0.5)。
            /// </summary>
            public float MinTokenMultiplierOther { get; set; } = 0.5f;

            /// <summary>
            /// V5 条件流匹配 (CFM) ODE 积分步数（合法值 4/8/16/32）。
            /// 留空时使用模型 config.json 的 export_options.sample_steps（缺省回退 4）。
            /// </summary>
            public int? SampleSteps { get; set; }

            /// <summary>
            /// V5 条件流匹配 (CFM) CFG 系数（合法范围 [0, 2]）。
            /// 留空时使用模型 config.json 的 export_options.cfg_rate（缺省回退 0.0）。
            /// </summary>
            public float? CfgRate { get; set; }

            /// <summary>
            /// V5 流式合成首窗核心帧数（100 Hz 帧网格）。
            /// 留空时：启用 Vulkan V5 声学模块自动选 160，纯 CPU 保持模型 config.json 默认值。
            /// </summary>
            public int? V5StreamCoreFrames { get; set; }

            /// <summary>
            /// V5 流式合成首窗后的核心窗口帧数上限（100 Hz 帧网格）。
            /// 留空时：启用 Vulkan V5 声学模块自动选 568，纯 CPU 保持模型 config.json 默认值。
            /// </summary>
            public int? V5StreamCoreFramesMax { get; set; }

            /// <summary>
            /// 是否启用 V2 合成质量守护（语义 token 重复/EOS 防护、音频静音门禁与高频异常检测，默认 true）。
            /// </summary>
            public bool EnableQualityGuards { get; set; } = true;

            /// <summary>
            /// 音频层连续静音上限（毫秒，默认 2000）。超过上限的静音会被裁剪；设为 0 禁用静音裁剪。
            /// </summary>
            public int QualityGuardMaxSilenceMs { get; set; } = 2000;

            /// <summary>
            /// 语义 token 连续相同达到该次数时强制早停（默认 63，约 2.5 秒；设为 0 禁用单码连击早停）。
            /// </summary>
            public int QualityGuardMaxIdenticalTokens { get; set; } = 63;

            /// <summary>
            /// 高频噪声坍缩（持续高频白噪/啸叫）判定持续时长（毫秒，默认 500；设为 0 禁用）。
            /// </summary>
            public int QualityGuardNoiseCollapseMs { get; set; } = 500;

            /// <summary>
            /// 异常拖长擦音尾音判定持续时长（毫秒，默认 700；设为 0 禁用）。
            /// </summary>
            public int QualityGuardSibilanceMs { get; set; } = 700;

            /// <summary>
            /// 质量门禁触发时是否自动重试（默认 false；流式路径仅在尚未吐出任何音频前重试，非流式可整句重试）。
            /// </summary>
            public bool QualityGuardAutoRetry { get; set; } = false;

            /// <summary>
            /// 质量门禁触发的自动重试次数上限（默认 1，合法范围 0-5）。
            /// </summary>
            public int QualityGuardMaxRetries { get; set; } = 1;

            /// <summary>
            /// 深拷贝推理配置；新增属性时请同步更新并依赖 Clone_ReflectionParity 测试兜底。
            /// </summary>
            public InferenceConfig Clone()
            {
                return new InferenceConfig
                {
                    MaxRetries = MaxRetries,
                    MinTokenMultiplierChinese = MinTokenMultiplierChinese,
                    MinTokenMultiplierJapanese = MinTokenMultiplierJapanese,
                    MinTokenMultiplierEnglish = MinTokenMultiplierEnglish,
                    MinTokenMultiplierOther = MinTokenMultiplierOther,
                    SampleSteps = SampleSteps,
                    CfgRate = CfgRate,
                    V5StreamCoreFrames = V5StreamCoreFrames,
                    V5StreamCoreFramesMax = V5StreamCoreFramesMax,
                    EnableQualityGuards = EnableQualityGuards,
                    QualityGuardMaxSilenceMs = QualityGuardMaxSilenceMs,
                    QualityGuardMaxIdenticalTokens = QualityGuardMaxIdenticalTokens,
                    QualityGuardNoiseCollapseMs = QualityGuardNoiseCollapseMs,
                    QualityGuardSibilanceMs = QualityGuardSibilanceMs,
                    QualityGuardAutoRetry = QualityGuardAutoRetry,
                    QualityGuardMaxRetries = QualityGuardMaxRetries,
                };
            }
        }

        // ============================================================
        // G2P 配置
        // ============================================================

        public G2PConfig G2P { get; set; } = new G2PConfig();

        public class G2PConfig
        {
            /// <summary>
            /// 用户自定义词典路径 (相对于 SharedDir)
            /// </summary>
            public string? CustomDictPath { get; set; } = "custom_dict.txt";

            /// <summary>
            /// 优先级模式：0-词典优先, 1-仅词典, 2-模型优先
            /// </summary>
            public int PriorityMode { get; set; } = 0;

            /// <summary>
            /// 允许的语言列表 (最多 2 种)。可选值: "zh", "en", "ja"
            /// </summary>
            public List<string> Languages { get; set; } = new() { "zh", "en" };
        }

        // ============================================================
        // 获取完整的自定义词典路径
        // ============================================================

        [JsonIgnore]
        [YamlIgnore]
        public string? CustomDictFullPath
        {
            get
            {
                var customDictPath = G2P?.CustomDictPath;
                if (string.IsNullOrWhiteSpace(customDictPath))
                    return null;

                if (!ResourcePathSecurity.TryResolveRelativePathWithinRoot(customDictPath, SharedDir, out var resolved, out var error))
                    throw new TtsValidationException($"无效的自定义词典路径 (G2P.CustomDictPath): {error}");

                return resolved;
            }
        }

        // ============================================================
        // Web 管理端点安全
        // ============================================================

        /// <summary>
        /// 是否启用管理/写操作端点（/api/tts/config、/avatars 写操作、/fs/*、/converter/*）。
        /// 设为 false 时这些端点返回 403；/api/tts/predict、predict-stream、avatars 查询、
        /// info/status 与 OpenAI 兼容端点主体不受影响，但 /v1/* 不再接受 AdminApiKey。默认 true 以兼容本地开发。
        /// </summary>
        public bool EnableAdminEndpoints { get; set; } = true;

        /// <summary>
        /// 管理端点 API Key。非空时要求请求头 Authorization: Bearer &lt;key&gt;
        /// 或 X-Admin-Key: &lt;key&gt;。留空时仅放行本机直连回环请求，非回环或反代转发请求返回 403。
        /// </summary>
        public string? AdminApiKey { get; set; }

        /// <summary>
        /// OpenAI 兼容端点 (/v1/audio/speech、/v1/models) API Key。非空时要求请求头
        /// Authorization: Bearer &lt;key&gt;、X-Api-Key: &lt;key&gt; 或 X-Admin-Key: &lt;key&gt;；
        /// 留空时回退使用 TtsApiKey，同时当 EnableAdminEndpoints=true 时始终接受有效的 AdminApiKey。
        /// 未配置任何密钥时仅放行本机直连回环请求，非回环或反代转发请求返回 403。
        /// </summary>
        public string? OpenAIApiKey { get; set; }

        /// <summary>
        /// 原生 TTS 合成与发现端点 (/api/tts/*) API Key。非空时要求请求头
        /// Authorization: Bearer &lt;key&gt;、X-Api-Key: &lt;key&gt; 或 X-Admin-Key: &lt;key&gt;；
        /// 留空时回退使用 OpenAIApiKey，同时当 EnableAdminEndpoints=true 时始终接受有效的 AdminApiKey。
        /// 未配置任何密钥时仅放行本机直连回环请求，非回环或反代转发请求返回 403。
        /// </summary>
        public string? TtsApiKey { get; set; }

        /// <summary>
        /// /api/tts/fs/browse 允许浏览的根目录白名单。留空/未配置 = 不限制（仅拒绝非法路径）。
        /// </summary>
        public List<string>? AllowedBrowseRoots { get; set; }

        /// <summary>
        /// 转换器使用的 Python 解释器路径。留空时自动解析内置 runtime / venv / python3。
        /// 同时作为 converter/probe 与 converter/run 的 python 参数白名单来源。
        /// </summary>
        public string? ConverterPython { get; set; }

        /// <summary>
        /// V5 模型转换器使用的 GPT-SoVITS 上游源码目录。仅允许通过磁盘 config.yaml 修改，
        /// 同时作为 converter/run 的 upstream 参数白名单来源（与环境变量 GPT_SOVITS_UPSTREAM 并列）。
        /// </summary>
        public string? ConverterUpstream { get; set; }

        // ============================================================
        // 环境变量密钥覆盖（不持久化回磁盘）
        // ============================================================

        public const string AdminApiKeyEnvVar = "ASTRATTS_ADMIN_API_KEY";
        public const string OpenAIApiKeyEnvVar = "ASTRATTS_OPENAI_API_KEY";
        public const string TtsApiKeyEnvVar = "ASTRATTS_TTS_API_KEY";

        private bool _adminApiKeyFromEnv;
        private string? _persistedAdminApiKey;
        private bool _openAIApiKeyFromEnv;
        private string? _persistedOpenAIApiKey;
        private bool _ttsApiKeyFromEnv;
        private string? _persistedTtsApiKey;

        [JsonIgnore]
        [YamlIgnore]
        public bool IsAdminApiKeyFromEnvironment => _adminApiKeyFromEnv;

        [JsonIgnore]
        [YamlIgnore]
        public bool IsOpenAIApiKeyFromEnvironment => _openAIApiKeyFromEnv;

        [JsonIgnore]
        [YamlIgnore]
        public bool IsTtsApiKeyFromEnvironment => _ttsApiKeyFromEnv;

        [JsonIgnore]
        [YamlIgnore]
        public string? PersistedAdminApiKey => _adminApiKeyFromEnv ? _persistedAdminApiKey : AdminApiKey;

        [JsonIgnore]
        [YamlIgnore]
        public string? PersistedOpenAIApiKey => _openAIApiKeyFromEnv ? _persistedOpenAIApiKey : OpenAIApiKey;

        [JsonIgnore]
        [YamlIgnore]
        public string? PersistedTtsApiKey => _ttsApiKeyFromEnv ? _persistedTtsApiKey : TtsApiKey;

        /// <summary>
        /// 应用环境变量密钥覆盖（ASTRATTS_ADMIN_API_KEY / ASTRATTS_OPENAI_API_KEY / ASTRATTS_TTS_API_KEY）。
        /// 环境变量非空时优先于配置文件，同时保留原始磁盘值以便保存时不将环境变量密钥写回磁盘。
        /// </summary>
        public void ApplyEnvironmentOverrides(Func<string, string?>? getEnvironmentVariable = null)
        {
            var getter = getEnvironmentVariable ?? Environment.GetEnvironmentVariable;

            var envAdminKey = getter(AdminApiKeyEnvVar)?.Trim();
            if (!string.IsNullOrEmpty(envAdminKey))
            {
                if (!_adminApiKeyFromEnv)
                {
                    _persistedAdminApiKey = AdminApiKey;
                    _adminApiKeyFromEnv = true;
                }
                AdminApiKey = envAdminKey;
            }

            var envOpenAIKey = getter(OpenAIApiKeyEnvVar)?.Trim();
            if (!string.IsNullOrEmpty(envOpenAIKey))
            {
                if (!_openAIApiKeyFromEnv)
                {
                    _persistedOpenAIApiKey = OpenAIApiKey;
                    _openAIApiKeyFromEnv = true;
                }
                OpenAIApiKey = envOpenAIKey;
            }

            var envTtsKey = getter(TtsApiKeyEnvVar)?.Trim();
            if (!string.IsNullOrEmpty(envTtsKey))
            {
                if (!_ttsApiKeyFromEnv)
                {
                    _persistedTtsApiKey = TtsApiKey;
                    _ttsApiKeyFromEnv = true;
                }
                TtsApiKey = envTtsKey;
            }
        }

        // ============================================================
        // 配置加载与保存
        // ============================================================

        private static string? _loadedPath;

        [JsonIgnore]
        [YamlIgnore]
        public static string? LoadedPath => _loadedPath;

        [JsonIgnore]
        [YamlIgnore]
        public static string DefaultConfigName => "config.yaml";

        [JsonIgnore]
        [YamlIgnore]
        public static string LegacyConfigName => "config.json";

        public const string ConfigPathEnvVar = "ASTRATTS_CONFIG";

        public static string DefaultConfigPath => Path.Combine(AppDomain.CurrentDomain.BaseDirectory, DefaultConfigName);

        public static TTSConfig Load()
        {
            var envConfigPath = Environment.GetEnvironmentVariable(ConfigPathEnvVar);
            if (!string.IsNullOrWhiteSpace(envConfigPath))
            {
                return LoadOrCreate(envConfigPath.Trim());
            }

            // Try CWD first
            if (File.Exists(DefaultConfigName)) return Load(DefaultConfigName);
            if (File.Exists(LegacyConfigName)) return Load(LegacyConfigName);

            // Then try AppDir
            var appDirDefault = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, DefaultConfigName);
            if (File.Exists(appDirDefault)) return Load(appDirDefault);

            var appDirLegacy = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, LegacyConfigName);
            if (File.Exists(appDirLegacy)) return Load(appDirLegacy);

            // Fallback to default path (will create if LoadOrCreate is used)
            return LoadOrCreate(appDirDefault);
        }

        /// <summary>
        /// 仅反序列化指定配置文件，不修改 LoadedPath 也不应用环境变量覆盖。
        /// </summary>
        public static TTSConfig DeserializeFile(string path)
        {
            var fullPath = Path.GetFullPath(path);
            // File.Replace/ReplaceFileW on Windows can briefly make the path look absent to a
            // concurrent reader between rename steps; retry FileNotFoundException for reads only.
            var content = ExecuteWithWindowsFileSharingRetry(
                fullPath,
                () => ReadAllTextSharedDelete(fullPath),
                retryFileNotFound: true);
            if (string.IsNullOrWhiteSpace(content))
                throw new InvalidDataException($"Config file '{fullPath}' is empty.");

            var extension = Path.GetExtension(fullPath).ToLower();
            TTSConfig? loaded;
            if (extension == ".yaml" || extension == ".yml")
            {
                var deserializer = new DeserializerBuilder()
                    .WithNamingConvention(PascalCaseNamingConvention.Instance)
                    .IgnoreUnmatchedProperties()
                    .Build();
                loaded = deserializer.Deserialize<TTSConfig>(content);
            }
            else
            {
                // Fallback to JSON
                var options = new System.Text.Json.JsonSerializerOptions
                {
                    PropertyNameCaseInsensitive = true,
                    ReadCommentHandling = System.Text.Json.JsonCommentHandling.Skip
                };
                loaded = System.Text.Json.JsonSerializer.Deserialize<TTSConfig>(content, options);
            }

            if (loaded is null)
                throw new InvalidDataException($"Config file '{fullPath}' deserialized to null.");
            return loaded;
        }

        public static TTSConfig Load(string path)
        {
            _loadedPath = Path.GetFullPath(path);
            TTSConfig config;
            try
            {
                // Always go through the retrying reader: on Windows File.Exists can transiently
                // return false while File.Replace is swapping the file; DeserializeFile retries
                // both absent and sharing-violation windows before reporting a genuinely missing file.
                config = DeserializeFile(_loadedPath);
            }
            catch (FileNotFoundException)
            {
                config = new TTSConfig();
            }
            config.ApplyEnvironmentOverrides();
            if (Core.AudioBoundaryStitcher.ValidateSettings(config.SentencePauseMs, config.BoundaryFadeMs) is { } boundaryError)
                throw new InvalidDataException($"Invalid audio boundary settings in config: {boundaryError}");
            if (Utils.AudioHelper.ValidateReferenceSslPaddingSettings(config.ReferenceSslTrailingSilenceMs, config.ReferenceSslSilenceThresholdDb) is { } sslPaddingError)
                throw new InvalidDataException($"Invalid reference SSL padding settings in config: {sslPaddingError}");

            var quality = config.Inference ?? new InferenceConfig();
            if (quality.QualityGuardMaxSilenceMs < 0 || quality.QualityGuardMaxSilenceMs > 30000)
                throw new InvalidDataException("Invalid Inference.QualityGuardMaxSilenceMs: expected 0-30000 ms.");
            if (quality.QualityGuardMaxIdenticalTokens < 0 || quality.QualityGuardMaxIdenticalTokens > 512)
                throw new InvalidDataException("Invalid Inference.QualityGuardMaxIdenticalTokens: expected 0-512.");
            if (quality.QualityGuardNoiseCollapseMs < 0 || quality.QualityGuardNoiseCollapseMs > 10000)
                throw new InvalidDataException("Invalid Inference.QualityGuardNoiseCollapseMs: expected 0-10000 ms.");
            if (quality.QualityGuardSibilanceMs < 0 || quality.QualityGuardSibilanceMs > 10000)
                throw new InvalidDataException("Invalid Inference.QualityGuardSibilanceMs: expected 0-10000 ms.");
            if (quality.QualityGuardMaxRetries < 0 || quality.QualityGuardMaxRetries > 5)
                throw new InvalidDataException("Invalid Inference.QualityGuardMaxRetries: expected 0-5.");
            return config;
        }

        public static TTSConfig LoadOrCreate(string path)
        {
            _loadedPath = Path.GetFullPath(path);
            if (!File.Exists(_loadedPath))
            {
                Console.WriteLine($"Config file not found at '{path}'. Creating default config...");
                var defaultConfig = new TTSConfig();
                defaultConfig.Save(_loadedPath);
                Console.WriteLine($"Default config created at '{path}'.");
                defaultConfig.ApplyEnvironmentOverrides();
                return defaultConfig;
            }
            return Load(_loadedPath);
        }

        public static TTSConfig Reload()
        {
            if (string.IsNullOrEmpty(_loadedPath))
                return Load();
            return Load(_loadedPath);
        }

        public void Save(string path)
        {
            var fullPath = Path.GetFullPath(path);
            var dir = Path.GetDirectoryName(fullPath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            {
                Directory.CreateDirectory(dir);
            }

            var toSerialize = this;
            if (_adminApiKeyFromEnv || _openAIApiKeyFromEnv || _ttsApiKeyFromEnv)
            {
                toSerialize = (TTSConfig)MemberwiseClone();
                if (_adminApiKeyFromEnv) toSerialize.AdminApiKey = _persistedAdminApiKey;
                if (_openAIApiKeyFromEnv) toSerialize.OpenAIApiKey = _persistedOpenAIApiKey;
                if (_ttsApiKeyFromEnv) toSerialize.TtsApiKey = _persistedTtsApiKey;
            }

            var extension = Path.GetExtension(fullPath).ToLower();
            string content;
            if (extension == ".yaml" || extension == ".yml")
            {
                var serializer = new SerializerBuilder()
                    .WithNamingConvention(PascalCaseNamingConvention.Instance)
                    .Build();
                content = serializer.Serialize(toSerialize);
            }
            else
            {
                var options = new System.Text.Json.JsonSerializerOptions { WriteIndented = true };
                content = System.Text.Json.JsonSerializer.Serialize(toSerialize, options);
            }

            var directory = Path.GetDirectoryName(fullPath) ?? AppDomain.CurrentDomain.BaseDirectory;
            var fileName = Path.GetFileName(fullPath);
            var tempPath = Path.Combine(directory, $".{fileName}.{Guid.NewGuid():N}.tmp");

            try
            {
                WriteAllTextFlush(tempPath, FileMode.CreateNew, content);
                ExecuteWithWindowsFileSharingRetry(fullPath, () =>
                {
                    // File.Replace is atomic on Windows even while another handle holds the target
                    // open with FileShare.Delete (e.g. concurrent TTSConfig.Load readers); File.Move
                    // overwrite fails with access denied in that situation. On Unix/bind mounts where
                    // rename is not supported, the catch below falls back to an in-place rewrite.
                    if (File.Exists(fullPath))
                        File.Replace(tempPath, fullPath, destinationBackupFileName: null);
                    else
                        File.Move(tempPath, fullPath);
                });
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException)
            {
                TryDeleteFile(tempPath);

                // In hardened containers (e.g. root-owned /app with app-owned /app/config.yaml)
                // or Linux single-file bind mounts (rename -> EBUSY), fall back to truncating and
                // overwriting the existing target file in place.
                if (File.Exists(fullPath))
                {
                    try
                    {
                        WriteAllTextFlush(fullPath, FileMode.Truncate, content);
                        return;
                    }
                    catch
                    {
                        // Rethrow the original exception below if the in-place write fails.
                    }
                }

                throw;
            }
            catch
            {
                TryDeleteFile(tempPath);
                throw;
            }
        }

        private static readonly int[] WindowsSharingRetryDelaysMs = { 5, 10, 20, 40, 80 };

        internal static T ExecuteWithWindowsFileSharingRetry<T>(
            string targetPath,
            Func<T> operation,
            Func<bool>? isWindows = null,
            Action<int>? sleep = null,
            bool retryFileNotFound = false)
        {
            bool enableRetry = isWindows?.Invoke() ?? OperatingSystem.IsWindows();
            var sleepAction = sleep ?? Thread.Sleep;

            for (int attempt = 0; ; attempt++)
            {
                try
                {
                    return operation();
                }
                catch (Exception ex) when (enableRetry
                    && attempt < WindowsSharingRetryDelaysMs.Length
                    && IsTransientWindowsSharingException(ex, targetPath, retryFileNotFound))
                {
                    sleepAction(WindowsSharingRetryDelaysMs[attempt]);
                }
            }
        }

        internal static void ExecuteWithWindowsFileSharingRetry(
            string targetPath,
            Action operation,
            Func<bool>? isWindows = null,
            Action<int>? sleep = null,
            bool retryFileNotFound = false)
        {
            ExecuteWithWindowsFileSharingRetry<object?>(
                targetPath,
                () =>
                {
                    operation();
                    return null;
                },
                isWindows,
                sleep,
                retryFileNotFound);
        }

        private static bool IsTransientWindowsSharingException(Exception ex, string targetPath, bool retryFileNotFound = false)
        {
            if (ex is DirectoryNotFoundException)
                return false;

            if (ex is FileNotFoundException)
                return retryFileNotFound;

            if (ex is not IOException and not UnauthorizedAccessException)
                return false;

            if (Directory.Exists(targetPath))
                return false;

            return true;
        }

        private static string ReadAllTextSharedDelete(string fullPath)
        {
            using var stream = new FileStream(
                fullPath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            using var reader = new StreamReader(stream, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            return reader.ReadToEnd();
        }

        private static void WriteAllTextFlush(string path, FileMode mode, string content)
        {
            using var fs = new FileStream(path, mode, FileAccess.Write, FileShare.None);
            using var writer = new StreamWriter(fs, new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
            writer.Write(content);
            writer.Flush();
            fs.Flush(flushToDisk: true);
        }

        private static void TryDeleteFile(string path)
        {
            try
            {
                if (File.Exists(path))
                    File.Delete(path);
            }
            catch
            {
                // best effort cleanup
            }
        }

        /// <summary>
        /// 深拷贝当前配置对象，避免在修改或构建子池配置时污染正在生效的配置实例。
        /// </summary>
        public TTSConfig Clone()
        {
            return new TTSConfig
            {
                _resourcesDir = _resourcesDir,
                _adminApiKeyFromEnv = _adminApiKeyFromEnv,
                _persistedAdminApiKey = _persistedAdminApiKey,
                _openAIApiKeyFromEnv = _openAIApiKeyFromEnv,
                _persistedOpenAIApiKey = _persistedOpenAIApiKey,
                _ttsApiKeyFromEnv = _ttsApiKeyFromEnv,
                _persistedTtsApiKey = _persistedTtsApiKey,
                DefaultAvatarId = DefaultAvatarId,
                RuntimeModelId = RuntimeModelId,
                Avatars = Avatars?.Select(CloneAvatar).ToList() ?? new List<Avatar>(),
                UseEngineV2 = UseEngineV2,

                UseDirectML = UseDirectML,
                CfmBucketFrames = CfmBucketFrames,
                DirectMLWarmupFrames = DirectMLWarmupFrames != null
                    ? new List<int>(DirectMLWarmupFrames)
                    : null,
                VocoderBucketFrames = VocoderBucketFrames,
                V5VocoderBackend = V5VocoderBackend,
                V5FrontendBackend = V5FrontendBackend,
                VqEncoderBackend = VqEncoderBackend,
                V5CfmCondBackend = V5CfmCondBackend,
                SslBackend = SslBackend,
                BertBackend = BertBackend,
                GptEncoderBackend = GptEncoderBackend,
                GptStepBackend = GptStepBackend,
                SovitsBackend = SovitsBackend,
                V5CfmStepBackend = V5CfmStepBackend,
                V5EncpBackend = V5EncpBackend,
                StreamPipeline = StreamPipeline,
                IntraOpThreadsByGraph = IntraOpThreadsByGraph != null
                    ? new Dictionary<string, int>(IntraOpThreadsByGraph)
                    : null,
                IntraOpSpinningByGraph = IntraOpSpinningByGraph != null
                    ? new Dictionary<string, bool>(IntraOpSpinningByGraph)
                    : null,
                DirectMLSessions = DirectMLSessions != null
                    ? new List<string>(DirectMLSessions)
                    : null,
                V2Accelerator = V2Accelerator,
                VulkanDeviceIndex = VulkanDeviceIndex,
                VulkanAllowSoftwareDevice = VulkanAllowSoftwareDevice,
                VulkanValidation = VulkanValidation,
                VulkanModules = VulkanModules != null
                    ? new List<string>(VulkanModules)
                    : null,
                VulkanFallbackToCpu = VulkanFallbackToCpu,
                VulkanPrecision = VulkanPrecision,
                UseCoreML = UseCoreML,
                CoreMLFlags = CoreMLFlags,

                IntraOpNumThreads = IntraOpNumThreads,
                InterOpNumThreads = InterOpNumThreads,
                GraphOptimizationLevel = GraphOptimizationLevel,
                IntraOpAllowSpinning = IntraOpAllowSpinning,
                PoolCapacity = PoolCapacity,
                MaxQueueDepth = MaxQueueDepth,
                MaxHighQueueDepth = MaxHighQueueDepth,
                MaxNormalQueueDepth = MaxNormalQueueDepth,
                QueueTimeoutMs = QueueTimeoutMs,
                QueueRetryAfterSeconds = QueueRetryAfterSeconds,
                MaxConsecutiveHighPriorityLeases = MaxConsecutiveHighPriorityLeases,
                MaxBatchConcurrency = MaxBatchConcurrency,
                MaxConcurrentFfmpeg = MaxConcurrentFfmpeg,
                MaxFfmpegQueueDepth = MaxFfmpegQueueDepth,
                ReuseMemory = ReuseMemory,
                ModelPoolIdleTimeoutSeconds = ModelPoolIdleTimeoutSeconds,
                MaxLoadedModels = MaxLoadedModels,
                MaxVramBudgetBytes = MaxVramBudgetBytes,
                MaxKvCacheBudgetBytes = MaxKvCacheBudgetBytes,
                GptStepBatchSize = GptStepBatchSize,
                CfmStepBatchSize = CfmStepBatchSize,

                Speed = Speed,
                NoiseScale = NoiseScale,
                TopK = TopK,
                Temperature = Temperature,
                RepetitionPenalty = RepetitionPenalty,
                TopP = TopP,
                SentencePauseMs = SentencePauseMs,
                BoundaryFadeMs = BoundaryFadeMs,
                ReferenceSslTrailingSilenceMs = ReferenceSslTrailingSilenceMs,
                ReferenceSslSilenceThresholdDb = ReferenceSslSilenceThresholdDb,

                StreamingChunkSize = StreamingChunkSize,
                StreamingPreBufferChunks = StreamingPreBufferChunks,
                StreamingMode = StreamingMode,

                WasapiExclusiveMode = WasapiExclusiveMode,
                LockFreeBufferSize = LockFreeBufferSize,

                DebugMode = DebugMode,
                Inference = Inference?.Clone() ?? new InferenceConfig(),
                G2P = CloneG2P(G2P),

                EnableAdminEndpoints = EnableAdminEndpoints,
                AdminApiKey = AdminApiKey,
                OpenAIApiKey = OpenAIApiKey,
                TtsApiKey = TtsApiKey,
                AllowedBrowseRoots = AllowedBrowseRoots != null
                    ? new List<string>(AllowedBrowseRoots)
                    : null,
                ConverterPython = ConverterPython,
                ConverterUpstream = ConverterUpstream,
            };
        }

        private static Avatar CloneAvatar(Avatar source)
        {
            return new Avatar
            {
                Id = source.Id,
                Name = source.Name,
                Description = source.Description,
                UseEngineV2 = source.UseEngineV2,
                ModelId = source.ModelId,
                DefaultReferenceId = source.DefaultReferenceId,
                References = source.References?.Select(r => new ReferenceAudio
                {
                    Id = r.Id,
                    Name = r.Name,
                    AudioPath = r.AudioPath,
                    Text = r.Text,
                    Language = r.Language,
                }).ToList() ?? new List<ReferenceAudio>(),
            };
        }

        private static G2PConfig CloneG2P(G2PConfig? source)
        {
            if (source == null) return new G2PConfig();
            return new G2PConfig
            {
                CustomDictPath = source.CustomDictPath,
                PriorityMode = source.PriorityMode,
                Languages = source.Languages != null
                    ? new List<string>(source.Languages)
                    : null!,
            };
        }

        // ============================================================
        // 路径诊断输出
        // ============================================================

        public void PrintPaths()
        {
            Console.WriteLine("=== AstraTTS 路径配置 ===");
            Console.WriteLine($"ResourcesDir: {ResourcesDir}");
            Console.WriteLine($"SharedDir: {SharedDir}");
            Console.WriteLine($"DictionariesDir: {DictionariesDir}");
            Console.WriteLine($"ModelsV1Dir: {ModelsV1Dir}");
            Console.WriteLine($"ModelsV2Dir: {ModelsV2Dir}");
            Console.WriteLine($"AvatarsDir: {AvatarsDir}");
            Console.WriteLine($"UseEngineV2: {UseEngineV2}");
        }
    }
}

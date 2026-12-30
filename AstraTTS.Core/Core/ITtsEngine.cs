using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 引擎或模型池的设备显存（权重 + 工作区）与宿主 KV-Cache 内存统计快照。
    /// </summary>
    public readonly record struct EngineMemoryUsage(
        long DeviceWeightBytes,
        long DeviceWorkspaceBytes,
        long HostKvCacheBytes)
    {
        public long TotalDeviceBytes => DeviceWeightBytes + DeviceWorkspaceBytes;
        public long TotalTrackedBytes => DeviceWeightBytes + DeviceWorkspaceBytes + HostKvCacheBytes;

        public static EngineMemoryUsage operator +(EngineMemoryUsage a, EngineMemoryUsage b)
            => new(
                a.DeviceWeightBytes + b.DeviceWeightBytes,
                a.DeviceWorkspaceBytes + b.DeviceWorkspaceBytes,
                a.HostKvCacheBytes + b.HostKvCacheBytes);
    }

    /// <summary>
    /// TTS 推理引擎接口，定义了标准化的推理流程。
    /// </summary>
    public interface ITtsEngine : IDisposable
    {
        /// <summary>
        /// 引擎输出采样率 (Hz)
        /// </summary>
        int SamplingRate { get; }

        /// <summary>
        /// 当前是否至少有一个 Vulkan 后端处于活跃状态。
        /// </summary>
        bool IsVulkanActive => false;

        /// <summary>
        /// 当前引擎是否包含 CPU 推理阶段（例如 BERT、CNHubert、gpt_step 或 CPU 声学回退模块），
        /// 用于决定并发租约是否参与动态 CPU 线程预算分配。
        /// </summary>
        bool HasCpuInferenceStages => true;

        /// <summary>
        /// 当前实际生效的执行设备名称（如 "Vulkan/CPU"、"CPU"、"ONNX Runtime"）。
        /// </summary>
        string ActiveDevice => "CPU";

        /// <summary>
        /// 返回当前引擎占用的设备显存（权重与工作区）与宿主 KV-Cache 字节数。
        /// </summary>
        EngineMemoryUsage GetMemoryUsage() => default;

        /// <summary>
        /// 尝试回收空闲的设备工作区显存与宿主 KV-Cache 缓存，返回是否有内存被释放。
        /// </summary>
        bool TrimIdleResources() => false;

        /// <summary>
        /// 异步加载引擎所需的模型和资源。
        /// </summary>
        /// <param name="config">TTS 全局配置对象。</param>
        Task LoadAsync(Config.TTSConfig config);

        /// <summary>
        /// 异步加载引擎所需的模型和资源（支持取消）。
        /// </summary>
        /// <param name="config">TTS 全局配置对象。</param>
        /// <param name="cancellationToken">取消令牌。</param>
        Task LoadAsync(Config.TTSConfig config, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            return LoadAsync(config);
        }

        /// <summary>
        /// 执行异步推理并返回完整的音频数据及元数据。
        /// </summary>
        /// <param name="text">待生成的文本。</param>
        /// <param name="options">推理选项（如语速、噪声比例等）。</param>
        /// <returns>包含音频样本数组和元数据的 TtsResult。</returns>
        Task<TtsResult> PredictAsync(string text, TtsOptions options);

        /// <summary>
        /// 执行可取消的异步推理并返回完整的音频数据及元数据。
        /// </summary>
        Task<TtsResult> PredictAsync(string text, TtsOptions options, CancellationToken cancellationToken)
            => PredictAsync(text, options);

        /// <summary>
        /// 执行流式推理，持续返回音频片段。
        /// </summary>
        /// <param name="text">待生成的文本。</param>
        /// <param name="options">推理选项。</param>
        /// <param name="cancellationToken">取消令牌。</param>
        /// <returns>音频片段的异步流。</returns>
        IAsyncEnumerable<float[]> PredictStreamAsync(string text, TtsOptions options, CancellationToken cancellationToken = default);
    }

    /// <summary>
    /// TTS 推理结果。
    /// </summary>
    public class TtsResult
    {
        public float[] Audio { get; set; } = Array.Empty<float>();
        public int TokenCount { get; set; }
        public int SampleRate { get; set; }

        /// <summary>本次合成的分阶段耗时（非流式路径才有）。</summary>
        public InferenceStats? Stats { get; set; }
    }

    /// <summary>
    /// 推理过程中的可配置选项。
    /// </summary>
    public class TtsOptions
    {
        /// <summary>
        /// 语速控制 (0.5 - 2.0)。
        /// </summary>
        public float Speed { get; set; } = 1.0f;

        /// <summary>
        /// 噪声系数，影响音色的表现力。
        /// </summary>
        public float NoiseScale { get; set; } = 0.35f;

        /// <summary>
        /// 采样温度，影响生成的多样性。
        /// </summary>
        public float Temperature { get; set; } = 1.0f;

        /// <summary>
        /// Top-K 采样参数。
        /// </summary>
        public int TopK { get; set; } = 15;

        /// <summary>
        /// 重复惩罚系数（1.0 表示禁用，默认 1.35）。
        /// </summary>
        public float RepetitionPenalty { get; set; } = 1.35f;

        /// <summary>
        /// Top-P 核采样阈值（(0, 1]，1.0 表示禁用）。
        /// </summary>
        public float TopP { get; set; } = 1.0f;

        /// <summary>
        /// 流式输出的 Chunk 大小。对于 V1 引擎代表 T2S 采样间隔，对于 V2 引擎代表单次推理生成的 Token 数。
        /// </summary>
        public int StreamingChunkSize { get; set; } = 24;

        /// <summary>
        /// 请求的音色 ID（可选）。如果设置，引擎会在推理前切换到该音色。
        /// </summary>
        public string? AvatarId { get; set; }

        /// <summary>
        /// 请求的参考音频 ID（可选）。如果设置，引擎会使用该参考音频。
        /// </summary>
        public string? ReferenceId { get; set; }

        /// <summary>
        /// G2P 优先级模式 (可选): 0-词典优先, 1-仅词典, 2-模型优先。
        /// 如果不设置，则使用全局配置。
        /// </summary>
        public int? G2PPriorityMode { get; set; }

        /// <summary>
        /// 最大重试次数。当生成的 Token 数不足时引擎会尝试重新生成。
        /// 如果不设置，则使用全局配置。
        /// </summary>
        public int? MaxRetries { get; set; }

        /// <summary>
        /// 中文最小预期 Token 系数。数值越大重试概率越高。
        /// 如果不设置，则使用全局配置。
        /// </summary>
        public float? MinTokenMultiplierChinese { get; set; }

        /// <summary>
        /// 日语最小预期 Token 系数。
        /// 如果不设置，则使用全局配置。
        /// </summary>
        public float? MinTokenMultiplierJapanese { get; set; }

        /// <summary>
        /// 英语最小预期 Token 系数。
        /// 如果不设置，则使用全局配置。
        /// </summary>
        public float? MinTokenMultiplierEnglish { get; set; }

        /// <summary>
        /// 标点/其它最小预期 Token 系数。
        /// 如果不设置，则使用全局配置。
        /// </summary>
        public float? MinTokenMultiplierOther { get; set; }

        /// <summary>
        /// 调试模式开关。
        /// 如果不设置，则使用全局配置。
        /// </summary>
        public bool? DebugMode { get; set; }

        /// <summary>
        /// 允许的语言列表 (如 ["zh", "en"])。
        /// 如果设置，将覆盖全局配置中的语种限制。
        /// </summary>
        public List<string>? Languages { get; set; }

        /// <summary>
        /// V5 条件流匹配 (CFM) ODE 积分步数 (默认 4 步)。
        /// </summary>
        public int? SampleSteps { get; set; }

        /// <summary>
        /// V5 无分类器引导 (CFG) 系数 (默认 0.0)。
        /// </summary>
        public float? CfgRate { get; set; }

        /// <summary>
        /// V5 流式合成首窗核心帧数（100 Hz 帧网格）。
        /// 如果不设置，则使用全局配置或统一低延迟默认值（72）。
        /// </summary>
        public int? V5StreamCoreFrames { get; set; }

        /// <summary>
        /// V5 流式合成首窗后的核心窗口帧数上限（100 Hz 帧网格）。
        /// 如果不设置，则使用全局配置、Vulkan 自动策略（568）或模型 config.json 稳态默认值。
        /// </summary>
        public int? V5StreamCoreFramesMax { get; set; }

        /// <summary>
        /// V5 流式合成参考音频上下文上限帧数（100 Hz 帧网格，取尾部帧）。
        /// 如果不设置，则使用全局配置、模型 config.json 的 stream_reference_frames 或默认值（240）。
        /// </summary>
        public int? V5StreamReferenceFrames { get; set; }

        /// <summary>
        /// 句间静音停顿时长覆盖（毫秒，合法范围 0-5000）。
        /// 如果不设置，则使用全局配置 <see cref="Config.TTSConfig.SentencePauseMs"/>。
        /// </summary>
        public int? SentencePauseMs { get; set; }

        /// <summary>
        /// 边界淡入淡出与次级切分交叉淡入淡出窗口覆盖（毫秒，合法范围 0-200）。
        /// 如果不设置，则使用全局配置 <see cref="Config.TTSConfig.BoundaryFadeMs"/>。
        /// </summary>
        public int? BoundaryFadeMs { get; set; }

        /// <summary>
        /// 默认配置。
        /// </summary>
        public static TtsOptions Default => new TtsOptions();
    }
}

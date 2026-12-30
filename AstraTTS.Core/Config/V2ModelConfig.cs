using System.Text.Json;

namespace AstraTTS.Core.Config
{
    /// <summary>
    /// 模型配置 (对应 config.json)
    /// </summary>
    public class V2ModelConfig
    {
        public DataConfig? Data { get; set; }
        public ModelInfo? Model { get; set; }
        public ExportOptions? ExportOptions { get; set; }
        public Dictionary<string, int>? SymbolToId { get; set; }

        /// <summary>
        /// V5 (条件流匹配) 专用参数。仅当 model.version 为 v5turbo / v5dev 时存在。
        /// </summary>
        public V5Config? V5 { get; set; }

        public static V2ModelConfig Load(string path)
        {
            if (!File.Exists(path))
                throw new FileNotFoundException($"模型配置文件不存在: {path}");

            var json = File.ReadAllText(path);
            var options = new JsonSerializerOptions
            {
                PropertyNameCaseInsensitive = true,
                PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower
            };

            return JsonSerializer.Deserialize<V2ModelConfig>(json, options)
                   ?? throw new InvalidDataException("无法解析模型配置文件");
        }
    }

    /// <summary>
    /// 音频数据配置
    /// </summary>
    public class DataConfig
    {
        public int SamplingRate { get; set; } = 32000;
        public int FilterLength { get; set; } = 2048;
        public int HopLength { get; set; } = 640;
        public int WinLength { get; set; } = 2048;
        public int NMelChannels { get; set; } = 128;
        public float? MelFmin { get; set; } = 0.0f;
        public float? MelFmax { get; set; }
        public int NSpeakers { get; set; } = 300;
    }

    /// <summary>
    /// 模型信息
    /// </summary>
    public class ModelInfo
    {
        public string Version { get; set; } = "v2";
        public string SemanticFrameRate { get; set; } = "25hz";
    }

    /// <summary>
    /// 导出选项
    /// </summary>
    public class ExportOptions
    {
        public int MaxLen { get; set; } = 1000;
        public int OpsetVersion { get; set; } = 17;
        public int SampleSteps { get; set; } = 4;
        public float CfgRate { get; set; } = 0.0f;
        public string? ExportMode { get; set; }
        public string Target { get; set; } = "directml";

        /// <summary>
        /// 导出精度。
        /// <see cref="Fp32Precision"/>（默认原始）或 <see cref="Fp16WeightsPrecision"/>。
        /// fp16-weights 表示权重以 fp16 存储、计算仍为 fp32（体积约减半），
        /// 依赖 ORT 在加载时把 Cast(fp16→fp32) 常量折叠，因此要求
        /// <c>GraphOptimizationLevel &gt;= 1</c>。
        /// </summary>
        public string? Precision { get; set; }

        public const string Fp32Precision = "fp32";
        public const string Fp16WeightsPrecision = "fp16-weights";

        /// <summary>是否为 fp16 存储权重（需算法折叠 Cast）。</summary>
        public bool UsesFp16Weights =>
            string.Equals(Precision, Fp16WeightsPrecision, StringComparison.OrdinalIgnoreCase);

        /// <summary>
        /// V5 子图文件名覆盖（缺省时使用标准文件名）。
        /// </summary>
        public GraphPaths? Graphs { get; set; }
    }

    /// <summary>
    /// ONNX 子图文件路径（相对模型目录）。
    /// </summary>
    public class GraphPaths
    {
        public string? Frontend { get; set; }
        public string? VqEncoder { get; set; }
        public string? Encp { get; set; }
        public string? CfmStep { get; set; }
        /// <summary>带 padding mask 的 cfm_step 变体（定长桶用）。</summary>
        public string? CfmStepMasked { get; set; }
        /// <summary>条件外提图（v5 新导出）：prompt_x + condition → static/negative_static。</summary>
        public string? CfmCond { get; set; }
        public string? Vocoder { get; set; }
    }

    /// <summary>
    /// GPT-SoVITS V5 条件流匹配参数（32 kHz 参考谱 + 48 kHz 输出）。
    /// 默认值与上游 module/models_v5.py 完全一致。
    /// </summary>
    public class V5Config
    {
        /// <summary>CFM 初始噪声温度。</summary>
        public float Temperature { get; set; } = 0.875f;

        /// <summary>参考音频上下文最多保留的帧数。</summary>
        public int ReferenceFrames { get; set; } = 500;

        /// <summary>流式合成参考音频上下文最多保留的帧数（留空时使用引擎默认低延迟上限 240 帧）。</summary>
        public int? StreamReferenceFrames { get; set; }

        /// <summary>分块续接时保留的滚动帧数。</summary>
        public int RollingTailFrames { get; set; } = 32;

        /// <summary>单个目标块的最大帧数。</summary>
        public int MaxTargetChunkFrames { get; set; } = 640;

        /// <summary>参考 + 目标的总上下文上限帧数。</summary>
        public int TotalChunkFrames { get; set; } = 1000;

        /// <summary>每个语义 token 对应的声学帧数（25 Hz → 100 Hz）。</summary>
        public int SemanticFramesPerToken { get; set; } = 4;

        /// <summary>mel 反归一化下界。</summary>
        public float SpecMin { get; set; } = -12f;

        /// <summary>mel 反归一化上界。</summary>
        public float SpecMax { get; set; } = 2f;

        /// <summary>参考谱与参考 mel 的采样率。</summary>
        public int ReferSamplingRate { get; set; } = 32000;

        /// <summary>参考线性谱通道数 (n_fft / 2 + 1)。</summary>
        public int ReferSpecChannels { get; set; } = 1025;

        /// <summary>参考谱送入 ref_enc 时截取的通道数。</summary>
        public int ReferStyleChannels { get; set; } = 704;

        /// <summary>v5 声学 mel 通道数。</summary>
        public int MelChannels { get; set; } = 100;

        /// <summary>声码器总上采样倍率。</summary>
        public int VocoderUpsample { get; set; } = 480;

        /// <summary>最终输出采样率。</summary>
        public int OutputSamplingRate { get; set; } = 48000;

        /// <summary>流式合成首窗核心帧数（100 Hz 帧网格，200 = 2.0 秒）。</summary>
        public int StreamCoreFrames { get; set; } = 200;

        /// <summary>
        /// 首窗之后核心窗口帧数上限。留空时每窗都使用 <see cref="StreamCoreFrames"/>；
        /// 仅在 CPU/native 未定桶路径启用，固定形状加速桶存在时保留单形状。
        /// </summary>
        public int? StreamCoreFramesMax { get; set; }

        /// <summary>流式合成前视帧数（0.12 秒）。</summary>
        public int StreamLookaheadFrames { get; set; } = 12;

        /// <summary>流式合成交叉淡化帧数（0.04 秒 = 1920 样本 @48kHz）。</summary>
        public int StreamOverlapFrames { get; set; } = 4;

        /// <summary>首窗等待语义 token 的提前量帧数（默认 0，CFM/声码器仅消费 end + lookahead）。</summary>
        public int StreamFirstWindowHoldbackFrames { get; set; } = 0;

        /// <summary>等待语义 token 的提前量帧数（0.5 秒），用于后续稳态窗口。</summary>
        public int StreamHoldbackFrames { get; set; } = 50;

        /// <summary>声码器重算的历史帧数下限。</summary>
        public int StreamLeftContextFrames { get; set; } = 24;
    }
}

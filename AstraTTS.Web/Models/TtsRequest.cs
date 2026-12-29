namespace AstraTTS.Web.Models
{
    public class TtsRequest
    {
        /// <summary>
        /// 待合成的文本。
        /// </summary>
        public string? Text { get; set; }

        /// <summary>
        /// 音色 ID。不指定则使用默认音色。
        /// </summary>
        public string? AvatarId { get; set; }

        /// <summary>
        /// 参考音频 ID。不指定则使用音色的默认参考音频。
        /// </summary>
        public string? ReferenceId { get; set; }

        /// <summary>
        /// 语速 (0.5 - 2.0)。
        /// </summary>
        public float? Speed { get; set; }

        /// <summary>
        /// 噪声系数。
        /// </summary>
        public float? NoiseScale { get; set; }

        /// <summary>
        /// 采样温度。
        /// </summary>
        public float? Temperature { get; set; }

        /// <summary>
        /// Top-K 采样。
        /// </summary>
        public int? TopK { get; set; }

        /// <summary>
        /// 重复惩罚系数 (1.0 - 3.0，1.0 表示禁用)。
        /// </summary>
        public float? RepetitionPenalty { get; set; }

        /// <summary>
        /// Top-P 核采样阈值 ((0, 1]，1.0 表示禁用)。
        /// </summary>
        public float? TopP { get; set; }

        /// <summary>
        /// 流式分块大小。
        /// </summary>
        public int? StreamingChunkSize { get; set; }

        /// <summary>
        /// V5 条件流匹配 Euler 积分步数（合法值 4/8/16/32，v1/v2 忽略）。
        /// 不指定则使用 config 的 Inference.SampleSteps。
        /// </summary>
        public int? SampleSteps { get; set; }

        /// <summary>
        /// V5 无分类器引导系数（范围 [0, 2]，v1/v2 忽略）。
        /// 大于 0 时每步额外跑一次负条件分支，耗时约翻倍。
        /// </summary>
        public float? CfgRate { get; set; }

        /// <summary>
        /// G2P 优先级模式: 0-词典优先, 1-仅词典, 2-模型优先。
        /// </summary>
        public int? G2PPriorityMode { get; set; }

        /// <summary>
        /// 允许的语言列表 (如 ["zh", "en"])。
        /// </summary>
        [System.Text.Json.Serialization.JsonPropertyName("languages")]
        public List<string>? Languages { get; set; }

        /// <summary>
        /// 句间静音停顿时长覆盖（毫秒，合法范围 0-5000）。不指定则使用全局配置。
        /// </summary>
        public int? SentencePauseMs { get; set; }

        /// <summary>
        /// 边界淡入淡出及超长单句交叉淡入淡出窗口覆盖（毫秒，合法范围 0-200）。不指定则使用全局配置。
        /// </summary>
        public int? BoundaryFadeMs { get; set; }
    }

    /// <summary>Batch 请求项（可带客户端 id）。</summary>
    public class TtsBatchItemRequest : TtsRequest
    {
        public string? Id { get; set; }
    }

    /// <summary>POST /api/tts/batch 请求体。</summary>
    public class TtsBatchRequest
    {
        public List<TtsBatchItemRequest>? Items { get; set; }
    }
}

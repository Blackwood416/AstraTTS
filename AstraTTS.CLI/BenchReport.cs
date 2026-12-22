using System.Text.Json.Serialization;

namespace AstraTTS.CLI
{
    /// <summary>分阶段耗时（毫秒），字段名与 <c>--bench</c> 人类可读输出的分段名一致。</summary>
    internal sealed class BenchBreakdown
    {
        [JsonPropertyName("frontend")] public double Frontend { get; set; }
        [JsonPropertyName("gpt_enc")] public double GptEnc { get; set; }
        [JsonPropertyName("gpt_step")] public double GptStep { get; set; }
        [JsonPropertyName("kv")] public double Kv { get; set; }
        [JsonPropertyName("encp")] public double Encp { get; set; }
        [JsonPropertyName("cfm")] public double Cfm { get; set; }
        [JsonPropertyName("voc")] public double Voc { get; set; }
    }

    /// <summary>单次运行（含 warmup）的基准结果。</summary>
    internal sealed class BenchRun
    {
        public int Index { get; set; }
        public bool Warmup { get; set; }
        public double WallMs { get; set; }
        public double AudioSeconds { get; set; }
        public double Rtf { get; set; }
        public int Tokens { get; set; }
        public BenchBreakdown? Breakdown { get; set; }
    }

    /// <summary>热跑平均值。</summary>
    internal sealed class BenchAverages
    {
        public int Runs { get; set; }
        public double WallMs { get; set; }
        public double TotalMs { get; set; }
        public double AudioSeconds { get; set; }
        public double Rtf { get; set; }
        public BenchBreakdown? Breakdown { get; set; }
    }

    /// <summary><c>--bench --json</c> 的机器可读输出。</summary>
    internal sealed class BenchReport
    {
        public string Text { get; set; } = "";
        public int Runs { get; set; }
        public int Warmup { get; set; } = 1;
        public string? Avatar { get; set; }
        public string? Reference { get; set; }
        public string? Config { get; set; }
        public int SampleRate { get; set; }
        public List<BenchRun> Samples { get; set; } = new();
        public BenchAverages? Averages { get; set; }
        public BenchBreakdown? Breakdown { get; set; }
    }
}

using System;
using System.Diagnostics;
using System.Text;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 一次合成的分阶段耗时统计。引擎在每个阶段累加，调用方在结束时补上总耗时与样本数，
    /// 用于 <c>--bench</c> / 性能回归与线上定位瓶颈。
    /// </summary>
    public sealed class InferenceStats
    {
        /// <summary>前端（G2P + BERT 特征）耗时。</summary>
        public double FrontendMs { get; set; }

        /// <summary>GPT encoder（参考+目标首段前向）耗时。</summary>
        public double GptEncoderMs { get; set; }

        /// <summary>GPT 自回归步数。</summary>
        public int GptSteps { get; set; }

        /// <summary>GPT 单步（gpt_step.onnx 调用）累计耗时。</summary>
        public double GptStepMs { get; set; }

        /// <summary>KV Cache 搬运（结果张量复制）累计耗时。</summary>
        public double KvUpdateMs { get; set; }

        /// <summary>KV Cache 零拷贝接管次数（每步 1 次）。</summary>
        public int KvHandoffs { get; set; }

        /// <summary>条件编码器 decode_encp 累计耗时。</summary>
        public double EncpMs { get; set; }

        /// <summary>decode_encp 调用次数。</summary>
        public int EncpCalls { get; set; }

        /// <summary>cfm_step.onnx 调用次数。</summary>
        public int CfmStepCalls { get; set; }

        /// <summary>cfm_step.onnx 累计耗时（Euler 步 × chunk × CFG 分支）。</summary>
        public double CfmStepMs { get; set; }

        /// <summary>为凑定长桶而多算的帧数（所有调用累加），用于评估桶步长的浪费。</summary>
        public long CfmPaddedFrames { get; set; }

        /// <summary>声码器为凑定长桶而多算的帧数。</summary>
        public long VocoderPaddedFrames { get; set; }

        /// <summary>cfm_cond.onnx（条件外提图）调用次数。</summary>
        public int CfmCondCalls { get; set; }

        /// <summary>cfm_cond.onnx 累计耗时。</summary>
        public double CfmCondMs { get; set; }

        /// <summary>声码器累计耗时。</summary>
        public double VocoderMs { get; set; }

        /// <summary>声码器调用次数。</summary>
        public int VocoderCalls { get; set; }

        /// <summary>v2ProPlus SoVITS 原生合成累计耗时。</summary>
        public double SovitsMs { get; set; }

        /// <summary>v2ProPlus SoVITS 合成调用次数。</summary>
        public int SovitsCalls { get; set; }

        /// <summary>流式管线里等待在途声学窗口的累计耗时（越接近 0 说明 CPU 侧完全压住了 GPU）。</summary>
        public double StreamOverlapWaitMs { get; set; }

        /// <summary>流式管线重叠的声学窗口数（后台线程跑的 Push 次数）。</summary>
        public int StreamOverlapWindows { get; set; }

        /// <summary>端到端耗时（含前端）。</summary>
        public double TotalMs { get; set; }

        /// <summary>输出样本数。</summary>
        public int AudioSamples { get; set; }

        /// <summary>输出采样率。</summary>
        public int SampleRate { get; set; }

        /// <summary>音频时长（秒）。</summary>
        public double AudioSeconds => SampleRate > 0 ? AudioSamples / (double)SampleRate : 0;

        /// <summary>实时率：合成耗时 / 音频时长。&lt; 1 表示快于实时。</summary>
        public double Rtf => AudioSeconds > 0 ? TotalMs / 1000.0 / AudioSeconds : 0;

        /// <summary>便于日志的单行摘要。</summary>
        public string Summary =>
            $"total={TotalMs:F0}ms audio={AudioSeconds:F2}s RTF={Rtf:F2} | " +
            $"frontend={FrontendMs:F0} gpt_enc={GptEncoderMs:F0} " +
            $"gpt_step={GptStepMs:F0}ms/{GptSteps} kv={KvUpdateMs:F0}ms | " +
            $"encp={EncpMs:F0}ms/{EncpCalls} cfm={CfmStepMs:F0}ms/{CfmStepCalls} " +
            $"cond={CfmCondMs:F0}ms/{CfmCondCalls} " +
            $"voc={VocoderMs:F0}ms/{VocoderCalls}" +
            (SovitsCalls > 0 ? $" sovits={SovitsMs:F0}ms/{SovitsCalls}" : "");

        /// <summary>返回当前统计的快照，避免调用方持有的对象被下一次请求 Reset。</summary>
        public InferenceStats Clone()
        {
            return (InferenceStats)MemberwiseClone();
        }

        public void Reset()
        {
            FrontendMs = 0;
            GptEncoderMs = 0;
            GptSteps = 0;
            GptStepMs = 0;
            KvUpdateMs = 0;
            KvHandoffs = 0;
            EncpMs = 0;
            EncpCalls = 0;
            CfmStepCalls = 0;
            CfmStepMs = 0;
            CfmPaddedFrames = 0;
            VocoderPaddedFrames = 0;
            CfmCondCalls = 0;
            CfmCondMs = 0;
            VocoderMs = 0;
            VocoderCalls = 0;
            SovitsMs = 0;
            SovitsCalls = 0;
            StreamOverlapWaitMs = 0;
            StreamOverlapWindows = 0;
            TotalMs = 0;
            AudioSamples = 0;
            SampleRate = 0;
        }

        /// <summary>多行明细，供 benchmark 输出。</summary>
        public string ToDetailedString()
        {
            var sb = new StringBuilder();
            void Line(string name, double ms, string extra = "")
            {
                double pct = TotalMs > 0 ? ms / TotalMs * 100 : 0;
                sb.AppendLine($"  {name,-16} {ms,9:F1} ms  {pct,5:F1}%  {extra}");
            }

            sb.AppendLine($"  {"total",-16} {TotalMs,9:F1} ms   100.0%  audio={AudioSeconds:F2}s RTF={Rtf:F3}");
            Line("frontend", FrontendMs, "(G2P + BERT)");
            Line("gpt_encoder", GptEncoderMs);
            Line("gpt_step", GptStepMs, $"{GptSteps} steps, {Avg(GptStepMs, GptSteps):F2} ms/step");
            Line("kv_update", KvUpdateMs, $"{Avg(KvUpdateMs, GptSteps):F2} ms/step, {KvHandoffs} 零拷贝接管");
            Line("encp", EncpMs, $"{EncpCalls} calls");
            Line("cfm_step", CfmStepMs, $"{CfmStepCalls} calls");
            if (CfmCondCalls > 0)
                Line("cfm_cond", CfmCondMs, $"{CfmCondCalls} calls（条件外提，每句 1 次）");
            Line("vocoder", VocoderMs, $"{VocoderCalls} calls");
            if (SovitsCalls > 0)
                Line("sovits", SovitsMs, $"{SovitsCalls} calls");
            if (StreamOverlapWindows > 0)
                Line("overlap_wait", StreamOverlapWaitMs,
                     $"{StreamOverlapWindows} windows 后台跑（此为等它落地的时间，越小越好）");
            return sb.ToString().TrimEnd();
        }

        private static double Avg(double total, int count) => count > 0 ? total / count : 0;
    }

    /// <summary>作用域计时器：<c>using var t = StatsTimer.Measure();</c> 把耗时累加到回调。</summary>
    internal readonly struct StatsTimer : IDisposable
    {
        private readonly Stopwatch _sw;
        private readonly Action<double>? _sink;

        private StatsTimer(Action<double>? sink)
        {
            _sw = Stopwatch.StartNew();
            _sink = sink;
        }

        public static StatsTimer Measure(Action<double>? sink) => new(sink);

        public void Dispose()
        {
            if (_sink == null) return;
            _sw.Stop();
            _sink(_sw.Elapsed.TotalMilliseconds);
        }
    }
}

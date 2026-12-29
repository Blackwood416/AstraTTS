using System;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 引擎池租约请求优先级。
    /// </summary>
    public enum EngineLeasePriority
    {
        /// <summary>普通优先级（非流式推理、批量合成等）。</summary>
        Normal = 0,

        /// <summary>高优先级（交互式流式合成）。</summary>
        High = 1
    }

    /// <summary>
    /// 引擎池或编码等待队列已满，触发快速拒绝（应映射为 HTTP 429 Too Many Requests）。
    /// </summary>
    public sealed class TtsQueueFullException : InvalidOperationException
    {
        public int MaxQueueDepth { get; }
        public int RetryAfterSeconds { get; }
        public EngineLeasePriority? Priority { get; }

        public TtsQueueFullException(
            int maxQueueDepth,
            int retryAfterSeconds = 1,
            EngineLeasePriority? priority = null,
            string? message = null)
            : base(message ?? (priority.HasValue
                ? $"Engine pool {priority.Value} wait queue is full (max queue depth: {maxQueueDepth})."
                : $"Engine pool wait queue is full (max queue depth: {maxQueueDepth})."))
        {
            MaxQueueDepth = maxQueueDepth;
            RetryAfterSeconds = Math.Max(1, retryAfterSeconds);
            Priority = priority;
        }
    }

    /// <summary>
    /// 等待引擎池租约或编码槽位超时（应映射为 HTTP 503 Service Unavailable）。
    /// </summary>
    public sealed class TtsQueueTimeoutException : TimeoutException
    {
        public int TimeoutMs { get; }

        public TtsQueueTimeoutException(int timeoutMs, string? message = null)
            : base(message ?? $"Timed out waiting for an available engine after {timeoutMs} ms.")
        {
            TimeoutMs = timeoutMs;
        }
    }
}

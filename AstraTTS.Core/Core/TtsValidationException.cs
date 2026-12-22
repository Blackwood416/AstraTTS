using System;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 请求参数 / 输入文本校验失败（应映射为 HTTP 400）。
    /// 与引擎内部状态错误（InvalidOperationException / 模型未加载等）区分。
    /// </summary>
    public sealed class TtsValidationException : InvalidOperationException
    {
        public TtsValidationException(string message) : base(message) { }
    }
}

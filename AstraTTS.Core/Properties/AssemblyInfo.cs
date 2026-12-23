using System.Runtime.CompilerServices;

// 数值对齐测试需要访问 InferenceEngineV2 的 internals（RunV5CfmInference / 帧工具），
// 这样 fixture 比对可以精确到每个子图，而不必为了测试把内部实现提升为 public API。
[assembly: InternalsVisibleTo("AstraTTS.Tests")]
[assembly: InternalsVisibleTo("AstraTTS.Web.Tests")]

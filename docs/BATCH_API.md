# Batch 推理 API

AstraTTS 提供批量合成接口：一次性提交多条文本，共享模型权重并自动批处理 `gpt_step` / `cfm_step`，单项失败不影响其他项。

## 限制

- 单次最多 **32 项**
- 总文本长度最多 **20000 字符**
- 每项支持 `TtsRequest` 的全部字段（`text`、`avatarId`、`referenceId`、`speed`、`sampleSteps`、`cfgRate` 等），并可带客户端 `id`
- 单项校验失败或推理异常会作为该 item 的 `success=false` + `error` 返回

## 1. 非流式：`POST /api/tts/batch`

请求：

```json
{
  "items": [
    { "id": "a", "text": "今天天气不错，我们一起去公园散步吧。", "avatarId": "v5opt" },
    { "id": "b", "text": "你好。", "avatarId": "v5opt" }
  ]
}
```

响应（所有项完成后返回）：

```json
{
  "count": 2,
  "succeeded": 2,
  "failed": 0,
  "totalMs": 2650.1,
  "items": [
    {
      "index": 0,
      "id": "a",
      "text": "今天天气不错，我们一起去公园散步吧。",
      "success": true,
      "error": null,
      "sampleRate": 48000,
      "audioDurationSec": 4.04,
      "synthesisTimeMs": 2100.5,
      "tokenCount": 101,
      "wavBase64": "UklGR..."
    }
  ]
}
```

响应头包含 `X-Batch-Count`、`X-Batch-Succeeded`、`X-Batch-Failed`、`X-Synthesis-Time`。

## 2. 流式 NDJSON：`POST /api/tts/batch/stream`

也可以使用 `POST /api/tts/batch?stream=true` 或请求头 `Accept: application/x-ndjson` 触发流式响应。

响应类型：`application/x-ndjson; charset=utf-8`，每个事件一行 JSON，完成一项立即 flush 一项：

```json
{"type":"start","count":2,"totalMs":0}
{"type":"item","index":0,"id":"a","text":"今天天气不错，我们一起去公园散步吧。","success":true,"error":null,"sampleRate":48000,"audioDurationSec":4.04,"synthesisTimeMs":2100.5,"tokenCount":101,"wavBase64":"UklGR..."}
{"type":"item","index":1,"id":"b","text":"你好。","success":true,"error":null,"sampleRate":48000,"audioDurationSec":1.2,"synthesisTimeMs":900.2,"tokenCount":24,"wavBase64":"UklGR..."}
{"type":"done","count":2,"succeeded":2,"failed":0,"totalMs":2680.4}
```

约定：

- 事件顺序为**完成顺序**，`index` 始终是输入数组下标，`id` 为请求中的客户端 id
- 校验失败的项会先以 `type=item, success=false` 输出，有效项随后按完成顺序输出
- 若流中发生未预期异常，会输出 `{"type":"error","error":"...","totalMs":...}` 并结束响应
- 客户端断开连接会取消排队中的租约等待并停止枚举
- 响应头：`Cache-Control: no-cache, no-transform`、`X-Accel-Buffering: no`、`X-Batch-Count`

示例：

```bash
curl -N -X POST http://127.0.0.1:5000/api/tts/batch/stream \
  -H "Content-Type: application/json" \
  -d '{"items":[{"id":"a","text":"今天天气不错。"},{"id":"b","text":"你好。"}]}'
```

## 3. SDK

```csharp
using AstraTTS.Core.Core;

// 非流式：结果顺序与输入一致
TtsBatchItemResult[] results = await sdk.PredictBatchAsync(new[]
{
    new TtsBatchRequestItem("第一条文本"),
    new TtsBatchRequestItem("第二条文本", AvatarId: "v5opt"),
});

// 流式：每项完成立即 yield（完成顺序，不保证输入顺序）
await foreach (var item in sdk.PredictBatchStreamAsync(items, cancellationToken))
{
    // item.Index 是输入下标；item.Result.Audio 为 PCM float[]
    Console.WriteLine($"[{item.Index}] success={item.Success} error={item.Error}");
}
```

## 4. 性能建议与实测（A770 + Xeon E5-2696 v3）

- 配置模板默认 `PoolCapacity: 4`、`GptStepBatchSize: 4`、`CfmStepBatchSize: 4`
- 批量请求的端到端吞吐受 CPU `gpt_step` 与 GPU 声学阶段（`v5_encp` / `cfm_step` / `vocoder`）共同限制；
  适当调小批大小可让部分请求提前进入 GPU，与后续请求的 CPU GPT 阶段重叠
- `VulkanPrecision: fp16` 为可选高吞吐模式（CFM cooperative-matrix 路径），默认仍为跨平台 F32
- 流式 NDJSON 降低首项延迟与响应内存占用；总耗时仍由最慢项决定

实测（4/8 并发长句，3 轮均值）：

| 配置 | 4 并发 QPS | 8 并发 QPS |
| :--- | ---: | ---: |
| `PoolCapacity=4` F32（V5，默认） | ~1.80 req/s（2.22 s） | ~2.19 req/s（3.65 s） |
| `PoolCapacity=4` F32（v2ProPlus） | ~1.53 req/s（2.62 s） | ~1.71 req/s（4.67 s） |
| `PoolCapacity=4` + `VulkanPrecision: fp16`（V5） | ~2.02 req/s（1.98 s） | ~2.57 req/s（3.11 s） |

Web Batch（4 项长句，F32）：流式 NDJSON 总 2.2–2.3 s、首项 ~1.4 s；非流式紧凑 JSON 总 2.5–2.8 s。
8 项 F32：流式 3.77 s vs 非流式 4.81 s；8 项 FP16：流式 3.31 s vs 非流式 4.23 s。
模块级：`gpt_step` B=4 默认 8 线程 4.39 ms/步（V5；同线程数下单槽/Batch 逐位一致）；V2 dense F32
`gpt_step` B=4 15.17 ms/4 请求（单步 10.26 ms×4，逐位一致）；Vulkan F32 `cfm_step` T=450 B=4 95 ms（-18.9%），
T=450 B=1 27.6 ms（-22.2%）。`GptStepBatchSize` 同时作用于 V5 与 v2ProPlus；前端 BERT 编码采用受控并发
（V5 默认 1 路、v2ProPlus 默认 4 路）。G2P 数字/日期/单位/标点修复见 `docs/G2P.md`。
详见 `docs/PERFORMANCE_V2.md §41/§42/§43`、`docs/VULKAN_BACKEND.md §14.8` 与 `docs/G2P.md`。

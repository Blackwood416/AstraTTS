# OpenAI Audio 兼容端点

AstraTTS.Web 提供 OpenAI Audio API 兼容入口，便于现有 OpenAI SDK / 客户端直接接入 V2 引擎。

## POST /v1/audio/speech

请求体（JSON）：

```json
{
  "model": "tts-1",
  "input": "今天天气很不错，我们一起去公园散步吧。",
  "voice": "alloy",
  "response_format": "mp3",
  "speed": 1.0
}
```

字段说明：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `model` | string | 兼容字段，接受任意非空值（默认 `astra-tts`）；不影响模型选择。 |
| `input` | string | 必填，待合成文本；最长 5000 字符。 |
| `voice` | string | 优先按 `TTSConfig.Avatars[].Id` 精确（忽略大小写）匹配；也接受标准 OpenAI voice 名（`alloy/echo/fable/onyx/nova/shimmer/ash/sage/coral`）映射到默认音色。未知 voice 返回 400。 |
| `response_format` | string | `mp3`（默认）\| `opus` \| `aac` \| `flac` \| `wav` \| `pcm`。 |
| `speed` | number | 0.25–4.0（OpenAI 范围）；引擎实际支持 0.5–2.0，越界会 clamp 到 `[0.5, 2.0]`。 |
| `instructions` | string | 兼容字段，当前忽略。 |
| `stream_format` | string | `audio`（默认，直接流式返回音频字节）\| `sse`（返回 `text/event-stream`，每块为 `speech.audio.delta` base64 JSON 事件，结束发送 `speech.audio.done`）。其他值返回 400。 |

响应：

- `wav`：`audio/wav`，24 kHz mono 16-bit 流式 PCM WAV（44 字节未知长度 RIFF 头 + 增量 PCM16 音频块，原生生成，不依赖 ffmpeg）。
- `pcm`：`audio/pcm`，24 kHz mono 16-bit raw PCM（增量流式输出）。
- `mp3` / `opus` / `aac` / `flac`：通过系统 PATH 中的 `ffmpeg` 并发管道实时流式转码；未安装 ffmpeg 时返回 500 JSON 错误，可改用 `wav`/`pcm`。
- `stream_format: "sse"`：`text/event-stream`，依次推送 `data: {"type":"speech.audio.delta","audio":"<base64>"}\n\n`，完成后推送 `data: {"type":"speech.audio.done"}\n\n`。
- 响应头：`X-Synthesis-Time`（首块延迟，毫秒）。
- 错误格式：`{ "error": { "message": "...", "type": "invalid_request_error|server_error", "param": "...", "code": null } }`。

## GET /v1/models

返回 OpenAI list 格式：

```json
{
  "object": "list",
  "data": [
    { "id": "astra-tts", "object": "model", "created": 0, "owned_by": "astratts" }
  ]
}
```

## 示例

```powershell
curl.exe -X POST http://127.0.0.1:5000/v1/audio/speech `
  -H "Content-Type: application/json" `
  -d '{"model":"tts-1","input":"你好，欢迎使用 AstraTTS。","voice":"alloy","response_format":"wav"}' `
  --output speech.wav
```

OpenAI Python SDK（base_url 指向 AstraTTS.Web）：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:5000/v1", api_key="<OpenAIApiKey，未配置时任意值>")
with client.audio.speech.with_streaming_response.create(
    model="tts-1",
    voice="alloy",
    input="你好，欢迎使用 AstraTTS。",
    response_format="wav",
) as response:
    response.stream_to_file("speech.wav")
```

## 鉴权

在 `config.yaml` 配置 `OpenAIApiKey`（或通过环境变量 `ASTRATTS_OPENAI_API_KEY` 覆盖，默认空）：

- **密钥优先级与回退**：
  - `OpenAIApiKey` 非空时，要求使用 `OpenAIApiKey`（此时不接受 `TtsApiKey`）。
  - `OpenAIApiKey` 为空时，自动回退使用 `TtsApiKey`（`ASTRATTS_TTS_API_KEY`）。
  - 当 `EnableAdminEndpoints=true` 且 `AdminApiKey` 非空时，同时接受有效的 `AdminApiKey`。
  - 以上任一生效密钥存在时，`/v1/audio/speech`、`/v1/models` 与 `/v1/models/{model}` 需要通过 `Authorization: Bearer <key>`、`X-Api-Key: <key>` 或 `X-Admin-Key: <key>` 传递密钥；缺失或错误返回 **401**、`WWW-Authenticate: Bearer` 和 OpenAI 错误格式
    `{ "error": { "message": ..., "type": "invalid_request_error", "param": null, "code": "invalid_api_key" } }`。
- **未配置任何密钥（`OpenAIApiKey`、`TtsApiKey` 与启用的 `AdminApiKey` 均为空）**：
  - 仅放行本机直连回环请求（`127.0.0.1` / `::1` 且不含代理转发头），并在首次访问时打印一次警告。
  - 非回环请求或携带 `X-Forwarded-For` / `Forwarded` / `X-Real-IP` / `X-Original-For` / `X-Original-Proto` 的反代转发请求一律返回 **403**（无 `WWW-Authenticate` 头）与 OpenAI 错误格式
    `{ "error": { "message": ..., "type": "invalid_request_error", "param": null, "code": null } }`。
- 管理端点仍由 `EnableAdminEndpoints` / `AdminApiKey` 独立保护；当 `EnableAdminEndpoints=false` 时，`/v1/*` 也不会接受 `AdminApiKey`。

## 说明与限制

- 不提供 `/v1/audio/transcriptions` / `/v1/audio/translations`（本项目不包含语音识别模型）。
- 请求通过 `AstraTtsSdk.PredictStreamAsync` 流式合成并实时推送；`response_format=wav/pcm` 无需 ffmpeg。
- 服务健康/就绪探针：`GET /healthz`、`GET /readyz`（无需鉴权）。

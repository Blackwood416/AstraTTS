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
| `stream_format` | string | 兼容字段，当前忽略。 |

响应：

- `wav`：`audio/wav`，24 kHz mono 16-bit PCM WAV（原生生成，不依赖 ffmpeg）。
- `pcm`：`audio/pcm`，24 kHz mono 16-bit raw PCM。
- `mp3` / `opus` / `aac` / `flac`：通过系统 PATH 中的 `ffmpeg` 转码；未安装 ffmpeg 时返回 500 JSON 错误，可改用 `wav`/`pcm`。
- 响应头：`X-Synthesis-Time`（毫秒）、`X-Audio-Duration`（秒）。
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

在 `config.yaml` 配置 `OpenAIApiKey`（默认空）：

- 为空/未配置：`/v1/*` 不鉴权，保持向后兼容（首次访问打印一次警告）。
- 非空：`/v1/audio/speech` 与 `/v1/models` 需要 `Authorization: Bearer <OpenAIApiKey>` 或
  `X-Api-Key: <OpenAIApiKey>`；缺失/错误返回 **401**、`WWW-Authenticate: Bearer` 和 OpenAI 错误格式
  `{ "error": { "message": ..., "type": "invalid_request_error", "param": null, "code": "invalid_api_key" } }`。
- 管理端点仍由 `EnableAdminEndpoints` / `AdminApiKey` 独立保护，互不影响。

## 说明与限制

- 不提供 `/v1/audio/transcriptions` / `/v1/audio/translations`（本项目不包含语音识别模型）。
- 单次请求使用 `AstraTtsSdk.PredictAsync`，非流式；`response_format=wav/pcm` 无需 ffmpeg。
- 服务健康/就绪探针：`GET /healthz`、`GET /readyz`（无需鉴权）。

# AstraTTS V2 原生模型契约规范 (Model Tensor Specification)

本文档描述当前 **V2 引擎（v2ProPlus / V5）** 的模型目录、原生 `.safetensors` 张量契约与
`config.json` 规范。V2 引擎已移除 ONNX Runtime 路径，默认且只支持原生托管 / Vulkan 后端；
旧 V1 引擎（Genie-TTS 模板）仍保留 ONNX Runtime 作为历史兼容路径，不在本文范围内。

> 转换脚本与完整转换流程见 `docs/MODEL_CONVERSION.md`、`docs/MODEL_CONVERSION_V5.md`；
> 运行时性能与 Vulkan 后端见 `docs/PERFORMANCE_V2.md`、`docs/VULKAN_BACKEND.md`。

---

## 一、模型全景总览

### 1. v2ProPlus（32 kHz，6 个子图 + 说话人嵌入）

| 文件 | 功能 | 核心输入 | 核心输出 |
| :--- | :--- | :--- | :--- |
| `ssl.safetensors` | HuBERT/Wav2Vec2 特征提取（7 层卷积 + 12 层 Transformer） | 16 kHz 波形 `[T]` | SSL 特征 `[1, 768, T_ssl]`（`T_ssl = T/320`） |
| `bert.safetensors` | RoBERTa-large 文本编码器（22 层，hidden 1024，vocab 21128） | `input_ids` / `attention_mask` / `token_type_ids` | hidden `[seq, 1024]`；phone features 按 repeats 展开 |
| `vq_encoder.safetensors` | 语义离散量化（SSL 投影 + 码本查表） | SSL 特征 `[1, 768, T_ssl]` | codes `[T_ssl]`（int64） |
| `gpt_encoder.safetensors` | GPT 条件编码（24 层，16 头，hidden 512） | 音素 + prompt codes + BERT 特征 | `topk_values`/`topk_indices`、逐层 K/V cache、`x_len`/`y_len` |
| `gpt_step.safetensors` | GPT 单步自回归（F32 或动态量化 INT8） | 当前 token + 历史 K/V cache + `x_len`/`y_len`/`idx` | 下一步 top-50、新 K/V 帧、`write_idx` |
| `sovits.safetensors` | SoVITS 声学链路（ref_enc + enc_p/MRTE + flow + 32 kHz Generator） | 目标 codes、音素、参考谱、`sv_emb` | 32 kHz PCM `[T_wav]` |
| `sv_emb.npy` | 预计算说话人嵌入（v2ProPlus 必需） | — | `float32 [20480]` |

说明：

- `bert.safetensors` 可放在模型目录，或复用 `resources/shared/v1_extra/bert/bert.safetensors`；
  前端 `roberta.onnx` 仍可能用于旧配置/测试，但 V2 引擎运行时使用 `bert.safetensors`。
- `sv_emb.npy` 由转换流程从模板/上游生成并放入模型目录；V2 引擎已移除 `sv.onnx` 推理路径。
- 引擎默认从 `resources/models_v2/<DefaultAvatarId>/` 加载模型；音色/参考音频按请求由
  `AvatarId` / `ReferenceId` 切换（同一模型目录下）。

### 2. V5（CFM DiT + 48 kHz 声码器，10 个子图）

| 文件 | 功能 | 核心输入 | 核心输出 |
| :--- | :--- | :--- | :--- |
| `v5_frontend.safetensors` | 32 kHz 参考音频谱前端（STFT + 归一化 log-mel） | 32 kHz 波形 `[T]` | 线性谱 `[1025, T_spec]`（ref_enc 取前 704 通道）、归一化 mel `[100, T_mel]` |
| `ssl.safetensors` | HuBERT/Wav2Vec2（同 v2ProPlus） | 16 kHz 波形 `[T]` | `[1, 768, T_ssl]` |
| `vq_encoder.safetensors` | 语义离散量化（同 v2ProPlus，码本形状随模型） | SSL 特征 | codes `[T_ssl]` |
| `bert.safetensors` | RoBERTa-large（同 v2ProPlus） | token ids | phone features `[rows, 1024]` |
| `gpt_encoder.safetensors` | 24 层 GPT 条件编码 | 音素 + prompt codes + BERT | top-50、逐层 K/V cache、`x_len`/`y_len` |
| `gpt_step.safetensors` | GPT 单步自回归（动态量化 INT8，F32 回退由 loader 选择） | token + K/V cache（1024 slots） | top-50、新 K/V、`write_idx` |
| `cfm_cond.safetensors` | ConvNeXtV2 文本/prompt 条件编码（4 层） | prompt mel + 文本特征 | static condition `[T, 512]` |
| `cfm_step.safetensors` | 22 层 DiT 速度场（AdaLN、partial RoPE、分组位置卷积、tanh-GELU） | `x_t [100, T]`、条件、时间步 `t`、mask | velocity `[100, T]` |
| `v5_encp.safetensors` | `decode_encp`：RefEncode（MelStyleEncoder）+ Conformer SSL/文本编码 + MRTE + WaveNet | 参考谱、prompt/target codes、音素、`ge` | `fea_ref`、`fea_todo`、`ge` |
| `vocoder.safetensors` | 48 kHz Generator（conv_pre + 90×ResBlock1 + ConvTranspose + conv_post） | 反归一化 mel `[100, T]` | 48 kHz PCM `[T_wav]` |

说明：

- V5 运行时 KV cache 形状为 `[24, 1, 1024, 512]`（`CacheSeq = 1024`），支持约 80 字以上长文本；
  引擎 `GetMaxArSteps` 会为 `x_len + y_len` 预留槽位。
- `cfm_step` 的 ODE 步数由 `Inference.SampleSteps`（4/8/16/32）控制，CFG 由
  `Inference.CfgRate`（0–2）控制；Euler 积分在 C#/GPU 外层完成。
- V5 流式由 `V5StreamingSynthesizer` 按窗口重跑 `v5_encp` + CFM + 声码器，并在重叠区交叉淡化。

---

## 二、原生 Safetensors 契约

每个 `.safetensors` 文件头部 `__metadata__` 包含 `schema`、`component`（部分文件）与
`source_sha256` 等元数据；加载器会校验 schema/张量形状。权重统一存储为 F32（转换脚本将
上游 FP16 权重上转为 F32，数值对齐已验证）。

| 模型 | 转换脚本 | schema | 典型张量数 |
| :--- | :--- | :--- | ---: |
| `ssl` | `tools/converter/ssl_safetensors.py` | `astratts-ssl-inference-v1` | 210 |
| `bert` | `tools/converter/bert_safetensors.py` | `astratts-bert-inference-v1` | 357 |
| `vq_encoder` | `tools/converter/vq_encoder_safetensors.py` | `astratts-vq-encoder-inference-v1` | 3 |
| `gpt_encoder` | `tools/converter/gpt_encoder_safetensors.py` | `astratts-gpt-encoder-inference-v1` | 296 |
| `gpt_step` | `tools/converter/gpt_step_safetensors.py` | `astratts-gpt-step-inference-v1` / `astratts-gpt-step-f32-inference-v1` | 292（F32） |
| `sovits` | `tools/converter/sovits_safetensors.py` | `astratts-sovits-v2-inference-v1` | 543 |
| `v5_frontend` | `tools/converter/v5_frontend_safetensors.py` | `astratts-v5-frontend-inference-v1` | 3 |
| `cfm_cond` | `tools/converter/cfm_cond_safetensors.py` | `astratts-cfm-cond-inference-v1` | 43 |
| `cfm_step` | `tools/converter/cfm_step_safetensors.py` | `astratts-cfm-step-inference-v1` | 323 |
| `v5_encp` | `tools/converter/v5_encp_safetensors.py` | `astratts-v5-encp-inference-v1` | 292 |
| `vocoder` | `tools/converter/v5_vocoder_safetensors.py` | `astratts-v5-vocoder-inference-v1`（component `vocoder_48k`） | 194 |

统一入口：`tools/converter/native_safetensors.py`（由 `v2_converter.py` 在 ONNX 导出后默认调用；
`--no_native` 可跳过）。V5 声码器需要原始 194 张量 `vocoder.pth`（`--vocoder` 指定）。

后端配置项（`TTSConfig`）默认全部为 `safetensors`；设为 `onnx` 会直接抛出
`InvalidDataException`（V2 引擎已无 ONNX Runtime 路径）。Vulkan 加速通过
`V2Accelerator: cpu|auto|vulkan` 与 `VulkanModules` 在相同张量契约上替换计算后端，
数值门禁要求 max abs 误差 < 1e-4、余弦相似度 1.0、ASR CER 0.000（端到端）。

---

## 三、模型配置文件 `config.json` 规范

每个 V2 模型目录包含 `config.json`，供运行时解析采样率、模型版本、动态符号与 V5 配置：

```json
{
  "data": {
    "sampling_rate": 32000,
    "filter_length": 2048,
    "hop_length": 640,
    "win_length": 2048,
    "n_speakers": 300
  },
  "model": {
    "version": "v2ProPlus",
    "semantic_frame_rate": "25hz"
  },
  "export_options": {
    "max_len": 2000,
    "dynamic_axes": true,
    "sample_steps": 4,
    "cfg_rate": 0.0
  },
  "symbol_to_id": {
    "_": 0,
    "a": 1,
    "b": 2
  }
}
```

V5 模型额外包含 `v5` 节点（字段均可在模型目录 `config.json` 中覆盖）：

```json
{
  "v5": {
    "temperature": 0.875,
    "reference_frames": 500,
    "rolling_tail_frames": 32,
    "max_target_chunk_frames": 640,
    "total_chunk_frames": 1000,
    "semantic_frames_per_token": 4,
    "spec_min": -12.0,
    "spec_max": 2.0,
    "refer_sampling_rate": 32000,
    "refer_spec_channels": 1025,
    "refer_style_channels": 704,
    "mel_channels": 100,
    "vocoder_upsample": 480,
    "output_sampling_rate": 48000,
    "stream_core_frames": 568,
    "stream_lookahead_frames": 12,
    "stream_overlap_frames": 4,
    "stream_holdback_frames": 50,
    "stream_left_context_frames": 24
  }
}
```

运行时约定：

- `version` 包含 `v5` 或 `data.sampling_rate == 48000` 时走 V5 分支；否则为 v2ProPlus。
- `export_options.sample_steps` / `cfg_rate` 是默认值，请求可用 `TtsOptions.SampleSteps` /
  `CfgRate` 覆盖（合法值 4/8/16/32，0–2）。
- 旧 `v5turbo` / `v5kv512` / `v5mask` / `v5q8` / `v5q8slot` 等 ONNX-only 目录不再能被 V2 引擎
  直接加载；推荐使用 `resources/models_v2/v5opt`（V5 全 safetensors）与
  `resources/models_v2/default`（v2ProPlus 全 safetensors）。

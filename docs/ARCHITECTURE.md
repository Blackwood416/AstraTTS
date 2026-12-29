# AstraTTS 架构设计

本文档描述当前 AstraTTS（.NET 10 / C#）的运行时架构、模块边界与数据流。性能数据见
`docs/PERFORMANCE_V2.md`、`docs/VULKAN_BACKEND.md`；模型转换见 `docs/MODEL_CONVERSION.md`、
`docs/MODEL_CONVERSION_V5.md`；工程化状态见 `docs/ENGINEERING.md`。

---

## 1. 总览

AstraTTS 是跨平台（Windows / macOS / Linux）本地 TTS 引擎，核心算法面向 GPT-SoVITS。
当前存在两条引擎路径：

| 引擎 | 模型格式 | 运行时 | 状态 |
| :--- | :--- | :--- | :--- |
| **V2 引擎**（默认，`UseEngineV2: true`） | `.safetensors`（原生托管张量） | CPU SIMD/自研 SGEMM 或 Vulkan 计算着色器 | 当前主路径，**无 ONNX Runtime 依赖** |
| **V1 引擎**（历史兼容） | Genie-TTS 预编译 ONNX 模板 | ONNX Runtime | 兼容旧模型，保持可用 |

V2 引擎同时承载 **v2ProPlus（32 kHz SoVITS）** 与 **V5（CFM DiT + 48 kHz 声码器）**：
两者共享 G2P / BERT / SSL / VQ / GPT 语义链路，仅声学与声码器分支不同。

```
Web (AstraTTS.Web) / CLI (AstraTTS.CLI) / SDK (AstraTtsSdk)
                         │
                 TtsEnginePool (租约 / 共享资源)
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
   TtsEngineV2                    TtsEngineV1 (legacy ORT)
   ├─ G2P / BERT 前端             └─ Genie-TTS 模板
   ├─ ReferenceState 缓存
   └─ InferenceEngineV2
        ├─ CPU 后端：AstraTTS.Inference（纯托管 AVX2/FMA）
        ├─ GPU 后端：AstraTTS.Vulkan（通用 F32 着色器，CoopMat 可选）
        └─ 流式：V5StreamingSynthesizer / ISovits.CreateStream
```

---

## 2. V2 推理管线

### 2.1 v2ProPlus（32 kHz）

```
文本 ─▶ MixedLanguageG2P ─▶ Phone IDs ─┐
                                       ├─▶ RoBERTa (bert.safetensors) ─▶ BERT 特征
参考音频 (16k) ─▶ SSL (ssl.safetensors) ─▶ VQ (vq_encoder.safetensors) ─▶ Prompt Codes
                                                                              │
目标 Phone IDs + Prompt Codes + BERT ─▶ GPT Encoder ─▶ top-50 + KV Cache
                                                              │
                                        GPT Step（自回归，1024-slot KV Cache）
                                                              │
                                                       目标 semantic codes
                                                              │
参考音频 (32k) ─▶ STFT 参考谱 ─┐                              │
预计算 sv_emb.npy ─────────────┴─▶ SoVITS（sovits.safetensors）─▶ 32 kHz PCM
```

- 非流式：`TtsEngineV2.PredictAsync` → `InferenceEngineV2.InferTokens` + `RunSoVITS`。
- 流式：`PredictStreamAsync` → `InferStream`；v2ProPlus 使用 `SafetensorsSovits.CreateStream`
  做增量 `enc_p` + flow + decoder 滑窗，后台重叠生成与声学解码。
- 质量守护：语义 token 层 `SemanticTokenGuard`（相同 token 连击/周期复读/EOS 与长度兜底）与音频层
  `AudioQualityAnalyzer` / `AudioQualityGate`（长静音裁剪、高频噪声坍缩与超长擦音检测）；由
  `TtsEngineV2` / `InferenceEngineV2` 按 `Inference.EnableQualityGuards` 等配置启用，详见
  `docs/PERFORMANCE_V2.md` §44。

### 2.2 V5（CFM DiT + 48 kHz 声码器）

V5 复用 G2P/BERT/SSL/VQ/GPT，声学部分替换为：

```
参考音频 (32k) ─▶ v5_frontend ─▶ 线性谱 [1025,T] + mel [100,T]
参考 codes/phones + 参考谱 ─▶ v5_encp (decode_encp) ─▶ fea_ref / fea_todo / ge
目标文本 + prompt mel ─▶ cfm_cond ─▶ static / negative condition
(Euler ODE, SampleSteps=4/8/16/32, CfgRate=0–2)
x_t [100,T] + 条件 + t ─▶ cfm_step（22 层 DiT）─▶ velocity ─▶ x_{t+1}
反归一化 mel [100,T] ─▶ vocoder（48 kHz Generator）─▶ 48 kHz PCM
```

- 非流式：`RunV5Synthesis` 按 500 帧参考 + 最多 640 帧目标块（总上下文 1000 帧）滚动合成。
- 流式：`V5StreamingSynthesizer` 逐窗口重跑 `v5_encp` + CFM + 声码器，重叠区线性交叉淡化；
  窗口参数由模型 `config.json` 的 `v5.stream_*` 控制（`v5opt` 默认 `stream_core_frames=568`）。
- KV Cache：运行时 `[24, 1, 1024, 512]`，支持约 80 字以上长文本；`GetMaxArSteps` 为
  `x_len + y_len` 预留槽位。

---

## 3. 原生后端与 Vulkan

### 3.1 AstraTTS.Inference（CPU）

- 纯托管 C#，无 ONNX Runtime 依赖；默认无 BLAS 依赖。
- `NativeBlas.cs`：blocked SGEMM（AVX2/FMA 4×16 微内核、packing、MC/NC/KC 分块、自适应并行，
  无 AVX2 回退 `Vector<float>`）；`SafetensorsGptStep` 使用对称 INT8 量化 GEMV 复刻 ORT
  `vpmaddubsw` 饱和语义。
- `Layers.cs` / `MathOps.cs`：融合 direct Conv1d（多 tap SGEMM、按 tap 预打包权重）、
  ConvTranspose1d、LayerNorm、GELU/Erf/Mish 等。
- 各模型实现位于 `Safetensors*.cs`：`V5Frontend`、`V5Encp`、`V5CfmCondition`、`V5CfmStep`、
  `V5Vocoder`、`SslEncoder`、`VqEncoder`、`BertEncoder`、`GptEncoder`、`GptStep` /
  `GptStepF32`、`Sovits`。
- 共享实例的工作区由实例锁保护（`V5CfmStep`、`V5CfmCondition`；`GptStep` 原有步锁）。

### 3.2 AstraTTS.Vulkan（GPU，可选）

- 独立项目，`Vortice.Vulkan 3.4.0` + 动态加载系统 Vulkan loader；SPIR-V 离线编译嵌入 DLL，
  运行时不依赖 Vulkan SDK。
- `V2Accelerator: cpu | auto | vulkan`（默认 `cpu`）；`VulkanModules` 按模块启用：
  V5 默认 `cfm_step`、`cfm_cond`、`vocoder`、`v5_encp`、`gpt_encoder`；v2ProPlus 默认 `sovits`。
- 默认 `VulkanPrecision: f32`，走跨平台通用着色器；`fp16/auto` 仅作为 V5 `cfm_step`
  的 CoopMat 混合精度可选项（其他模块保持 F32）。
- 运行时：`VulkanArena` 权重/工作区常驻、`VulkanPipelineCache` 持久化管线缓存、
  `VulkanGraphRecorder` 单 command buffer 录制 + push descriptor、`VulkanStaging` 单 submit
  映射 staging（延迟回收旧缓冲避免录制期扩容 UAF）。
- 关键实现：`VulkanV5CfmCondition`、`VulkanV5CfmStep`、`VulkanV5Vocoder`、`VulkanV5Encp`、
  `VulkanGptEncoder`、`VulkanSovits`；公共算子与融合 Conv1d/ConvT/attention 着色器见
  `AstraTTS.Vulkan/Kernels` 与 `Shaders/src`。
- 加载失败按 `VulkanFallbackToCpu` 回退 CPU 后端；权重在 CPU 后端保留快照便于回退。

### 3.3 后端选择配置

`TTSConfig` 中 `SslBackend` / `BertBackend` / `VqEncoderBackend` / `GptEncoderBackend` /
`GptStepBackend` / `SovitsBackend` / `V5FrontendBackend` / `V5CfmCondBackend` /
`V5CfmStepBackend` / `V5EncpBackend` / `V5VocoderBackend` 默认均为 `safetensors`；
设为 `onnx` 会抛 `InvalidDataException`（V2 已无 ORT 路径）。

---

## 4. 前端与参考状态

### 4.1 文本前端

`MixedLanguageG2P` 调度 `ChineseG2P`（jieba + 多音字 + 变调）、`EnglishG2P`（CMUDict +
词性标注 + 复合词切分 + Neural G2P）、`JapaneseG2P`（OpenJTalk 词典）；支持 `{zh ...}`、
`[ja]`、`{ph ...}` 标签与语种限制校验（非法输入抛 `TtsValidationException`，Web 映射 400）。

### 4.2 参考音频与按请求切换

- `TtsEngineV2.ResolveReference` 解析 `options.AvatarId` / `ReferenceId`（默认回退
  `DefaultAvatarId` / 默认参考），生成不可变 `ReferenceState`（phone IDs、BERT、prompt codes、
  refer spec、`sv_emb`、V5 `V5PromptState`）并按 `(avatarId, referenceId)` FIFO 缓存。
- 池化共享实例共享 `_referenceLock` 串行化参考准备，参考缓存按实例持有。
- V5 的 `V5PromptState` 按请求传入 `RunSoVITS` / `InferStream` / `V5StreamingSynthesizer`，
  不再写入共享 `InferenceEngineV2` 字段。
- 按请求切换不同 `models_v2/<id>` 权重目录已实现：`Avatar.ModelId` 显式指定模型，否则若
  `models_v2/<avatar.Id>` 存在则使用它，否则回退 `DefaultAvatarId`；`TtsModelPoolRouter`
  为每个模型维护独立 `TtsEnginePool`，默认模型启动加载，其余模型首次请求时惰性加载。
  `Avatar.UseEngineV2` 可为单个音色选择 V1/V2 引擎。
- 混合采样率（V2 32 kHz / V5 48 kHz）场景：`AstraTtsSdk.GetSamplingRateAsync(avatarId)` /
  `TtsModelPoolRouter.GetSamplingRateAsync` 惰性初始化目标模型池并返回实际采样率；Web
  `predict-stream`、`stream/create`、`stream/{id}` 的 `X-Audio-Sample-Rate`/`sampleRate` 与
  CLI 流式 WAV/播放/bench 均使用目标模型采样率。

---

## 5. 生命周期与并发

- **SDK**：`AstraTtsSdk` 复制调用方 `TtsOptions`；`ApplyConfigAsync`/`ReloadConfigAsync`
  先初始化新池再原子换池；旧池延迟释放至在途租约归还。
- **引擎池**：`TtsEnginePool` 串行初始化模板；`ReuseMemory=true` 时池内实例共享模型资源
  （`InferenceEngineV2.ShareModelsFrom` / `TtsEngineV2.ShareResourcesFrom`）；租约计数与
  延迟释放避免共享资源 UAF；引用计数/所有权细节见 `docs/ENGINEERING.md`。
- **多模型池**：`TtsModelPoolRouter` 为每个模型维护独立池；`ModelPoolIdleTimeoutSeconds > 0`
  时在请求路径惰性回收空闲超时且无活跃租约/无在途初始化的池，下次请求重建；
  `/api/tts/status` 返回各池运行时快照（key/采样率/租约/容量/最近使用时间）。
- **前端与 G2P**：`MixedLanguageG2P` 先清理引号/标点、按脚本切分并合并数字+单位，再路由中/英/日
  G2P；中文 `ChineseTextNormalizer` 处理日期/时间/百分比/货币/单位/分数/范围/负数/小数/长数字，
  英文 `EnglishTextNormalizer` 处理数字/日期/时间/货币/度量衡；英文词间**不插入 `SP`**（Seed-TTS-Eval
  A/B 证明模型训练时为连续音素，插 `SP` 会显著抬高 WER）；全角字母转半角后按单字母读，`嗯` 映射 `En2`。
  `RobertaFeatureExtractor` 拆分为持锁的 tokenizer `Prepare` 与锁外的 native `ExtractPrepared`，
  `TtsEngineV2` 共享 `BertEncodeLimiter`（V5 默认 1 路、v2ProPlus 默认 4 路，第二路起限 6 线程），
  输出与串行基线逐位一致；G2P 细节与后续多音字/评测方案见 `docs/G2P.md`。
- **流式取消**：`InferStream` 接收 `CancellationToken`，`finally` 等待后台
  `pendingBlocks`/`pendingSovits` 完成后归还租约；Web 链接 `RequestAborted`。
- **Batch 与并发**：`PoolCapacity` 个引擎共享 `ReuseMemory` 后端；`SafetensorsGptStep`（V5 INT8）对并发 `Step`
  自动组成 B≤4 批（leader-follower，无专用协调线程；24 层 attention 融合为单次 `B*Heads` 派发），
  `SafetensorsGptStepF32`（v2ProPlus dense F32）按两槽成对共享 307 MB 权重并保持单步逐位一致；
  `VulkanV5CfmStep` 对并发 CFM 调用自动组成 B≤4 的 ragged 批（按样本 `frames/t` 隔离，
  单次提交；F32 `gemm_f32_vec4_full` / 8-lane clustered attention）；`VulkanRuntime.ExecutionLock`
  串行化共享 Vulkan 模型的单队列/单 recorder。`AstraTtsSdk.PredictBatchAsync` / `PredictBatchStreamAsync`、
  `POST /api/tts/batch`（紧凑 JSON）与 `POST /api/tts/batch/stream`（NDJSON 逐项流式，
  也支持 `?stream=true` / `Accept: application/x-ndjson`）并发执行多项请求并隔离单项失败
  （详见 `docs/BATCH_API.md` 与 `docs/ENGINEERING.md`）。
- **Web 会话**：`StreamSessionManager` 管理流式会话，单次消费预留、过期清理与取消安全
  （详见 `docs/ENGINEERING.md`）。

---

## 6. 服务层

- **AstraTTS.Web**：`/api/tts/predict`、`predict-stream`、`batch`、`batch/stream`、`stream/*`、`avatars`、`config`,
  `info/status`、`fs/*`（`fs/avatars` 与 `fs/avatars/{id}/references` 均为管理员端点）、
  `converter/*`；模型目录清单/校验 `GET /api/tts/models`、`GET /api/tts/models/{id}`、
  `GET /api/tts/models/current`、`POST /api/tts/models/{id}/verify`（管理员）；健康/就绪探针
  `GET /healthz`、`GET /readyz`；OpenAI Audio 兼容端点 `POST /v1/audio/speech`、`GET /v1/models`
  （支持 `OpenAIApiKey`，见 `docs/OPENAI_AUDIO_API.md`）。
- **AstraTTS.CLI**：一次性合成、流式播放/写文件、`--bench` 与交互模式；支持
  avatar/ref/采样/语速等参数与退出码。
- **转换器**：`tools/converter/native_safetensors.py` 统一编排 11 个 `*_safetensors.py`
  子转换器；`v2_converter.py` 在 ONNX 导出后默认调用；支持纯 Python safetensors 兼容回退。

---

## 7. 历史演进

1. **V1（Genie-TTS 模板）**：Python 脚本把 `.ckpt/.pth` 权重灌入 5 个预编译 ONNX 模板；
   结构僵化、上游微调易失效。
2. **V2（原生解耦 ONNX）**：从 PyTorch 定义导出解耦 ONNX 子图（v2ProPlus 7 图、V5 扩展
   CFM 图），消除黑盒模板依赖，曾以 ONNX Runtime（CPU/DirectML）运行。
3. **V2 去 ONNX（当前）**：全部子图迁移为纯托管原生 `.safetensors` 推理（`AstraTTS.Inference`），
   随后加入 Vulkan 通用着色器加速（`AstraTTS.Vulkan`）；V2 引擎移除 ONNX Runtime 路径，
   仅 V1 保留兼容。

历史设计细节与研究记录保留在 `docs/GSV_V5_NATIVE_ONNX_RESEARCH.md`、
`docs/HANDOFF_V5_REAL_MODEL.md`（已归档）、`docs/V5_REAL_MODEL_INTEGRATION.md` 中。

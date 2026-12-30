# AstraTTS 工程化状态（SDK / Web / 转换器 / 资源管理）

本文档记录当前 V2Engine 的工程化落地情况、验证方式与已知缺口。性能数据见
`docs/PERFORMANCE_V2.md` 与 `docs/VULKAN_BACKEND.md`，模型转换细节见
`docs/MODEL_CONVERSION.md` / `docs/MODEL_CONVERSION_V5.md`。

---

## 0. 本轮新增（2026-12-22 后续）

- **V2 按请求切换参考音频**：`TtsEngineV2.EnsureReference` 按 `options.AvatarId`/`ReferenceId`
  解析参考并缓存不可变 `ReferenceState`；共享池实例通过共享 `_referenceLock` 串行化参考准备；
  V5 使用不可变 `V5PromptState` 通过 `RunSoVITS`/`InferStream`/`V5StreamingSynthesizer` 按请求传入，
  不再写共享 `InferenceEngineV2` 字段。未知音色/参考返回 `TtsValidationException`（HTTP 400）。
- **共享 CPU 后端并发安全**：`SafetensorsV5CfmStep` / `SafetensorsV5CfmCondition` 已改为
  per-call workspace 池（无实例锁）；`SafetensorsGptStep` 保持步锁；Vulkan 由 `SyncRoot`
  串行化。`TtsEngineV2` 的共享 G2P/BERT 前端使用 `_frontendProcessLock`。
- **共享资源引用计数**：`InferenceEngineV2.SharedModelResources` 与 `TtsEngineV2.SharedFrontendResources`
  通过原子引用计数管理全部后端/VulkanRuntime/BERT 提取器/日语 G2P；模板先于共享实例 Dispose
  仍安全，最后一个持有者释放时资源只释放一次；`LoadModels` / `LoadAsync` 失败会回滚已创建资源
  （不释放外部传入的 `sharedBertBackend`）。
- **管理端点保护与路径校验**：新增配置 `EnableAdminEndpoints`（默认 true）、`AdminApiKey`（可选，
  `Authorization: Bearer` 或 `X-Admin-Key`，SHA-256 定长比较）、`AllowedBrowseRoots`、`ConverterPython`；
  14 个管理/写操作端点加 `[AdminEndpoint]`；`avatarId`/`referenceId` 白名单；`fs/copy-file`
  限制目标在 `ResourcesDir` 内；`fs/browse` 可选根目录白名单；`converter/probe|run` 的 `python`
  只允许内置 runtime / `ConverterPython` / 系统 `python3`/`python`。
- **流式会话生命周期**：`StreamSessionManager.TryStartSession` 原子占用（同一 session 并发 GET
  只有一个 200，另一个 409）；`CleanupOldSessions` 不再清理正在输出且持续活跃的流，只清理
  已完成/空闲超时会话；会话上限 256，取消活跃流只发取消信号、由 `GetStream` finally 释放 CTS。
- **CLI 工程化**：`Main` 返回退出码（成功/help 0，解析/范围/加载/合成失败 1）；新增
  `--avatar/--ref/--speed/--noise/--temperature/--top-k/--chunk-size/--sample-steps/--cfg`
  与 `--json`/`--bench-json [path]`；banner 版本从程序集读取。
- **CFM 共享后端并发**：`SafetensorsV5CfmStep` / `SafetensorsV5CfmCondition` 移除实例级 `_sync`
  与可变 workspace 字段，改为 `ConcurrentBag` 租用/归还 per-call workspace；共享 G2P/BERT
  前端由 `TtsEngineV2._frontendProcessLock`（池内共享）串行化，不跨越 GPT/SoVITS/CFM 重推理。
  并发 `Step`/`Compute` 与串行基线逐位一致（`differing=0`）。
- **WebUI Admin API Key**：顶栏新增 API Key 模态框，保存到 localStorage `astratts_admin_key`；
  `core.js` 全局 fetch 包装仅对同源 `/api/tts` 请求注入 `X-Admin-Key`，401/403 弹提示；
  转换器 SSE 改用 `App.fetchSse`（fetch 实现）以便携带 header。
- **Web 测试项目**：新增 `AstraTTS.Web.Tests`（xunit，163 测试）：AdminEndpointGuard、
  WebInputValidation、ConverterPythonPolicy、StreamSessionManager、OpenAIApiKeyGuard、
  HealthController、ModelCatalogService、ModelsController、TtsConverterStatus、BatchStreamingTests。
- **模型目录校验**：新增 `tools/converter/verify_model_dir.py`（仅 stdlib，读取 safetensors header，
  校验必需文件/schema/tensor 数/dtype/offset/关键形状/config.json/sv_emb.npy，支持 `--json`、
  `--check-sources`、`--shared-bert`）；`native_safetensors.py` / `v2_converter.py` 默认在完整
  转换后校验并支持 `--skip-verify`。`v5opt` / `default` 均 `VALID`，负例退出码 1。
- **文档更新**：`docs/ARCHITECTURE.md`、`docs/MODEL_SPECIFICATION.md` 已按 V2 原生 safetensors +
  Vulkan 当前架构重写；README/README_EN 同步。
- **多模型目录路由**：新增 `Avatar.ModelId` 与 `TtsModelPoolRouter`：按请求 `AvatarId`
  路由到独立 `TtsEnginePool`（`models_v2/<ModelId>`，未指定时若 `models_v2/<avatar.Id>` 存在则用它，
  否则回退 `DefaultAvatarId`）；默认模型启动初始化，其余模型首次请求惰性加载；支持单音色
  `UseEngineV2` 选择 V1/V2；SDK `TtsOptions.AvatarId/ReferenceId` 透传修复。
- **OpenAI 端点鉴权 / 健康探针**：新增 `OpenAIApiKey`（Bearer 或 `X-Api-Key`，401 OpenAI 错误格式）；
  `GET /healthz`（存活）与 `GET /readyz`（SDK 已初始化且有可用/活跃引擎）。
- **模型目录清单/校验 API**：`GET /api/tts/models`、`GET /api/tts/models/{id}`、
  `GET /api/tts/models/current`、`POST /api/tts/models/{modelId}/verify`（管理员，强制刷新）；
  列表不泄露绝对路径；`/api/tts/converter/status` 增加 `verifyScript`/`verifierAvailable`。
- **混合采样率流式元数据修复**：`AstraTtsSdk.GetSamplingRateAsync(avatarId)` /
  `TtsModelPoolRouter.GetSamplingRateAsync` 解析目标模型实际采样率（必要时惰性初始化）；
  Web `predict-stream`、`stream/create`、`stream/{id}` 响应头/字段与 CLI 流式 WAV/播放/bench
  均使用目标模型采样率（V5 48 kHz / V2 32 kHz）。
- **服务端加固**：`PredictAsync` 增加可选 `CancellationToken` 并透传至租约；Web
  `/api/tts/predict` 与 OpenAI `/v1/audio/speech` 传入 `RequestAborted`（取消返回 499）；
  `GET /api/tts/fs/avatars` 纳入 `[AdminEndpoint]`；`WebInputValidation.IsPathWithinRoot`
  新增逐段符号链接/目录联接 realpath 解析，防止 root 内链接逃逸；CFM per-call workspace
  池增加上限 8（`MaxPooledWorkspaces`，超出不回收、由 GC 释放）。
- **模型池空闲回收与可观测性**：新增 `TTSConfig.ModelPoolIdleTimeoutSeconds`（默认 0 不回收）；
  启用后 `TtsModelPoolRouter` 在每次请求时惰性回收无活跃租约、无在途初始化且空闲超时的模型池；
  `AstraTtsSdk.GetModelPools()` 返回各池 key/采样率/租约/容量/最近使用时间，`/api/tts/status`
  增加 `Models` 数组；配置热重载后清空 `ModelCatalogService` 共享校验缓存。
- **OpenAI Audio 兼容端点**：`POST /v1/audio/speech` 与 `GET /v1/models`，详见
  `docs/OPENAI_AUDIO_API.md`。
- **Batch 推理实现（M0 探针 → M1/M2 → 第二轮优化 + 流式）**：
  - **M0 探针**（`test_outputs/batch_probe`）：真实 gpt_step 权重 packed4 matmul B=1/2/4/8
    单线程总耗时 6.93/7.08/11.30/21.09 ms，每样本吞吐 **1.96×/2.45×/2.63×**，逐位一致。
  - **V5 gpt_step 自动批处理**：`SafetensorsGptStep.StepBatch` + leader-follower 协调器（`B<=4`，
    单请求 B=1 无等待，多请求共享 72.5 MB INT8 权重）；`GptStepBatchSize`（默认 4，1 禁用）。
    第二轮（与 agy-opt）将 24 层 attention 合并为单次 `B*Heads` 派发（barrier 192→24 次/步）、
    每线程私有 L1 scores、融合 embedding/QuantizeTo/Add+LN/Relu/topk；
    **默认已调为 8 线程**：B=4 `v=100×4` **4.39 ms**、mixed **4.45 ms**、`v=200×4` **5.54 ms**
    （6 线程时为 5.91/4.91/6.63 ms）；单槽与 Batch 在同一线程数下仍逐位一致，与旧 6 线程结果
    topk indices 一致、浮点最大差 ~2.9e-6。`ASTRATTS_GPT_STEP_THREADS` 可覆盖（6/8/12）。
  - **前端 BERT 受控并发**：`RobertaFeatureExtractor` 拆为 `Prepare`（tokenizer，持锁）与
    `ExtractPrepared`（native 编码，锁外）；`SafetensorsBertEncoder` 支持 `maxThreads` 上限；
    `TtsEngineV2` 共享 `BertEncodeLimiter`：V5 默认 1 路（避免与 GPU/ gpt_step 抢 CPU），
    v2ProPlus 默认 4 路（更快对齐成批），第二路起限 6 线程；可用
    `ASTRATTS_FRONTEND_BERT_CONCURRENCY` 覆盖。V2 4 并发 front 最长 774→~380 ms，
    V5 4 并发 front 最长 493→~350 ms；并发前端输出与串行基线逐位一致（
    `SharedG2P_ConcurrentProcessFrontend_MatchesSerialBaseline`）。
  - **G2P 质量修复（详见 `docs/G2P.md`）**：修复全局 `%` 被英文 `percent` 化、日期/时间
    `-`/`:` 进入音素、`￥8999` 被英文读、`3kg` 拆分、引号产生 UNK、全角字母（四Ｇ/Ｆ四/Ｃ一）
    落入中文段输出静音、`嗯` 映射 UNK、`A座` 读成冠词、自定义词典被多音字表覆盖；中文正规化补齐
    日期/时间/百分比/货币/单位/分数/范围/负数/小数/长数字/量词“两”/中间零。Seed-TTS-Eval 抽样
    发现英文词间插 `SP` 会显著抬高 WER，已固定为不插词间 SP（V5 WER 0.414→0.087，V2 0.306→0.141）。
    Seed-TTS-Eval 全部 3508 条目标文本 G2P 覆盖：0 异常/0 UNK/0 错位/0 裸标点。
    新增 `ChineseTextNormalizerTests` 16 条、`G2PNormalizationTests` 9 条。
  - **v2ProPlus F32 gpt_step 自动批处理**：`SafetensorsGptStepF32.StepBatch` + leader-follower（B≤4），
    307 MB dense F32 权重按 2 槽成对共享（每对只流式读一遍，4 槽读 2 遍，权重矩阵 1–4 MB 命中 L3），
    保留单步 4 累加器 FMA 顺序，与单步 **逐位一致**；B=4 执行 15.17 ms/4 请求（单步 10.26 ms×4），
    V2 4 并发 4.22→**2.66 s**（1.59×）、8 并发 7.68→**4.63 s**（1.66×）。
  - **V5 cfm_step ragged 批处理（与 agy-opt）**：`VulkanV5CfmStep.StepBatch` + batch shader；
    第二轮新增非转置 `vec4 sA` 的 `gemm_f32_vec4_full`、升级 `cfm_gemm_32x64_f32`、
    8-lane clustered `2×vec4` online-softmax attention `cfm_attention_c8(_batch)_f32`、
    `cfm_bias_gelu_f32` 与 vec4 `gate/rope` batch；F32 GEMM 达 ~11 TFLOPS。
    F32 T=450 B=4 117.1→**95.0 ms**（-18.9%）、T=173 B=4 45.8→**36.3 ms**（-20.9%）、
    T=632 B=4 166.1→**134.9 ms**（-18.7%）、T=450 B=1 35.5→**27.6 ms**（-22.2%）；
    F32 parity `max_rel≈2.6e-7–5.0e-7`，FP16 `≈3.7e-5–4.6e-5`，跨样本零串扰，validation 0 Error；
    `CfmStepBatchSize`（默认 4，1 禁用）。
  - **共享 Vulkan 并发安全**：`VulkanRuntime.ExecutionLock` 串行化共享模型调用（修复
    `PoolCapacity>1` 时 `VulkanGraphRecorder` 的 `Graph already recording`），SovitsStream.Push 同样加锁。
  - **Batch API + 流式返回**：`AstraTtsSdk.PredictBatchAsync` / `PredictBatchStreamAsync`；
    `POST /api/tts/batch`（紧凑 UTF-8 JSON，避免全局 `WriteIndented` 对大 base64 的开销）与
    `POST /api/tts/batch/stream`（NDJSON `start`/`item`/`done`/`error`，完成一项 flush 一项，
    支持 `?stream=true` 或 `Accept: application/x-ndjson`；最多 32 项/20000 字，单项错误隔离，
    客户端断开取消排队租约），详见 `docs/BATCH_API.md`。
  - **QPS 实测**（qps_probe，4/8 并发长句，三轮均值）：
    - F32：4 并发 **2.25 s（~1.78 req/s）**，8 并发 **3.74 s（~2.14 req/s）**；
    - `VulkanPrecision: fp16`：4 并发 **1.98 s（~2.02 req/s）**，8 并发 **3.11 s（~2.57 req/s）**；
    - 相比第一轮 F32 4/8 并发 2.7 s / 4.5 s，整体 QPS 提升约 20–30%；
    - `config.template.yaml` 默认 `PoolCapacity: 4`、`GptStepBatchSize: 4`、`CfmStepBatchSize: 4`。
  - **Web 流式实测**：F32 4 项 NDJSON 总 2.2–2.3 s、首项 ~1.4 s（非流式 ~2.5–2.8 s）；
    8 项流式 3.8 s（非流式 4.8 s）；FP16 4 项 2.0 s、8 项 3.3 s（非流式 4.2 s）。
  - **macOS / GitHub Actions（详见 `docs/MACOS_CI.md`）**：`NativeBlas.PortableSgemmPackedB` 与
    `SafetensorsV5CfmStep.AttentionScalar` 改为 `Vector<float>` 可移植回退（ARM64/NEON，无 AVX2 可正确推理）；
    Vulkan loader 支持 macOS 多路径/portability enumeration/API 版本钳制/条件特性链；CLI 与 OpenAI 端点
    增加 Homebrew 路径探测；G2P 测试在无 `resources/` 时跳过。新增 `.github/workflows/ci.yml`
    （linux-x64 / windows-x64 / macos-arm64），标准 CI run `51993091136` 的 Linux/Windows job 通过
    （macOS job 排队约 15 分钟被 GitHub 取消，无 runner；上一轮 run `51980825825` 的 macOS job 为 success）；
    macOS 额外完成 osx-arm64 self-contained publish（Web/CLI 分目录）、原生 dylib 校验与 `astra-cli --help` 冒烟。
  - **macOS ARM64 真实模型 CI（手动按需）**：`workflow_dispatch` 输入 `real_models=true` 只跑
    `macos-real-model` job（标准矩阵自动跳过）；从 Release `1.2.2` 的 `resources-minimal.zip` 提取
    g2p/tokenizer 并转换 `bert.safetensors`，从 Release `ci-models-v1`（19 资产/3.74GB）下载
    v5opt/default native safetensors，执行 Web 测试、osx-arm64 Web/CLI 发布与 dylib 校验、
    V5/V2 非流式与 V5 流式真实模型 CLI 合成（`tools/verify_wav.py` 校验 WAV）及 5 组真实权重单测，
    输出 `$GITHUB_STEP_SUMMARY` 与 `macos-real-model-audio` artifact。run `51991623731` 全部通过
    （V5 48kHz/1.880s、V2 32kHz/2.840s、V5 流式 48kHz/2.160s；真实权重单测 48 项 + Web 163 项全过）。
    首轮真实模型 CI 暴露并修复了低核 ARM64 下 V5 `gpt_step` 批量 `ThreadCount < B` 空引用、
    `SgemmPackedBTaps` 越界 shift、`ManagedSgemm` 全数组清零、`Dispose` 与 worker 竞态、
    `verify_wav.py` 截断/对齐校验等（详见 `docs/MACOS_CI.md`）。
- 测试：核心套件 **193/193** + Web 套件 **163/163** 全部通过。

## 1. SDK 与引擎池生命周期

- **`AstraTtsSdk`**
  - 每次 `PredictAsync` / `PredictStreamAsync` 复制调用方的 `TtsOptions`，不再就地改写
    `AvatarId`/`ReferenceId`/`Languages`，避免并发复用同一 options 的竞态。
  - 配置切换（`ApplyConfigAsync` / `ReloadConfigAsync`）先完整初始化新池再原子换池；
    旧池立即标记 disposed，已租出的旧引擎在租约归还时释放，不打断在途请求。
  - 提供 `IsInitialized` / `PoolCapacity` / `ActiveLeases` / `AvailableEngines` 供健康检查。
  - 空文本抛 `ArgumentException`；Dispose 幂等，Dispose 后调用抛 `ObjectDisposedException`。
- **`TtsEnginePool`**
  - `InitializeAsync` 串行化（`_initLock`），并发初始化只加载一次模板；模板在 `LoadAsync`
    之前就纳入失败清理列表，加载失败不会泄漏半初始化引擎。
  - 租约计数 `_activeLeases`；`Dispose` 时若有在途租约，引擎（含共享模板/后端）延迟到
    最后一个租约归还后再释放；配合 `InferenceEngineV2.SharedModelResources` /
    `TtsEngineV2.SharedFrontendResources` 引用计数，模板或任意共享实例先 Dispose 都安全。
  - 支持测试注入引擎工厂（`TtsEnginePool(config, engineFactory)`）。
- **多模型路由（`TtsModelPoolRouter`）**
  - 按 `AvatarId` 解析引擎类型（`Avatar.UseEngineV2 ?? config.UseEngineV2`）和模型 ID
    （`Avatar.ModelId` > 存在 `models_v2/<avatar.Id>` / `models_v1/<avatar.Id>` 时用 avatar.Id >
    `DefaultAvatarId`），每个 key（`v2:<id>` / `v1:<id>`）独立 `TtsEnginePool`。
  - 池配置为深拷贝（只改 `DefaultAvatarId`/`UseEngineV2`），不修改原始配置；默认池启动初始化，
    其余池首次请求惰性初始化；初始化失败移除并释放失败池，后续可重试。
  - `AstraTtsSdk.AvatarId/ReferenceId` 优先级修正为参数 > `TtsOptions` > 配置默认值。
- **资源所有权**
  - `InferenceEngineV2.LoadModels` 成功后创建 `SharedModelResources`（初始 refcount=1），
    `ShareModelsFrom` Acquire 同一持有者；`Dispose` 幂等释放自身引用，最后一个引用释放时
    一次性释放全部后端与 VulkanRuntime。
  - `TtsEngineV2` 只释放自己拥有的前端资源（`SharedFrontendResources` 管理 `_bert` 与
    日语 G2P）；中文/英文/Mixed G2P 非 `IDisposable`，不释放。
  - 原生 BERT 所有权在 `LoadModels` 成功后转交给 `InferenceEngineV2`；`RobertaFeatureExtractor.Dispose`
    只释放自己的 ONNX session，不释放借用的 native BERT。
- **`InferenceStats` / `TtsResult`**
  - `PredictAsync` 返回 `Stats.Clone()` 快照，`PredictStreamAsync` 每次请求开始 `Reset()`；
    `TtsResult.SampleRate` 随结果返回，Web 写 WAV/响应头不再二次读取 SDK 全局采样率。

## 2. Web / API

- **流式取消与资源回收**
  - `GetStream` / `PredictStream` 使用 `CreateLinkedTokenSource(session/request)` 链接客户端
    `RequestAborted`；取消后不再尝试修改已发送的响应状态（避免 “response already started”）。
  - `StreamSessionManager.TryStartSession` 原子占用会话：同一 session 并发 GET 只有一个 200，
    其余返回 409；会话记录 `LastActivityAt`/`IsStarted`/`IsStreaming`，流式块写入前 `TouchSession`。
  - `CleanupOldSessions` 跳过持续活跃输出的流，只清理已完成/空闲超时/未启动会话；会话上限
    256，创建时按“已完成→未开始→最久空闲”淘汰；取消活跃流只发取消信号，CTS 由 `GetStream`
    finally 幂等释放；`CancelSession` 对未启动/已完成会话立即移除并释放。
  - `InferenceEngineV2.InferStream` 新增 `CancellationToken` 并在自回归步/窗口边界检查；
    `finally` 等待后台 `pendingBlocks`/`pendingSovits` 落地后才归还租约。
- **管理端点保护 / 输入校验**
  - 配置项：`EnableAdminEndpoints`（默认 true）、`AdminApiKey`（默认空）、`AllowedBrowseRoots`
    （默认空=不限制）、`ConverterPython`（默认空=自动解析）。
  - `[AdminEndpoint]` 授权过滤器（模型绑定前执行）保护：`/config`（GET/POST）、`config/reset`、
    `reload`、`avatars` 写操作、`avatars/{id}/references` 写操作、`fs/browse`、
    `fs/avatars/{id}/references`、`fs/copy-file`、`converter/status`、`converter/probe`、
    `converter/run`。禁用返回 403 JSON；配置了 key 时缺少返回 401（`WWW-Authenticate: Bearer`），
    错误返回 403；未配置 key 时放行并首次打印警告。公开合成端点、`/api/tts/info|status`、
    `/v1/audio/*` 不受影响。
  - `avatarId` / `referenceId` 只允许 `[A-Za-z0-9_.-]+`（拒绝路径分隔符与 `..`）；
    `fs/copy-file` 目标目录必须在 `ResourcesDir` 内；`fs/browse` 配置 `AllowedBrowseRoots` 后
    强制前缀包含，`pattern` 禁止路径分隔符；`converter/probe|run` 的 `python` 仅允许
    内置 runtime / `ConverterPython` / 非 Windows 的 `python3`/`python`。
- **CLI**
  - 支持 `--avatar`、`--ref`、`--speed`、`--noise`、`--temperature`、`--top-k`、`--chunk-size`、
    `--sample-steps`、`--cfg`（`--flag value` 与 `--flag=value`）；范围校验失败/未知参数/
    配置或初始化失败/合成失败返回退出码 1，成功/help/交互 `/exit` 返回 0。
  - `--bench --json` 输出纯 JSON（抑制 banner 与 Core 日志），`--bench-json [path]` 同时写入文件；
    JSON 包含每轮 wall/audio/RTF/tokens/分阶段耗时与平均值。
- **错误模型**
  - 新增 `TtsValidationException`（语种/输入校验）；中间件映射：
    `TtsValidationException`/`ArgumentException` → 400，`InvalidOperationException`（模型未加载等
    引擎状态）→ 503，其余 → 500；响应已开始时只记日志不再写 JSON。
- **请求校验**
  - `TtsController` 统一校验 `speed ∈ [0.5,2]`、`noiseScale ∈ [0,2]`、`temperature ∈ (0,2]`、
    `topK ∈ [1,50]`、`chunkSize ∈ [1,256]`、`sampleSteps ∈ {4,8,16,32}`、`cfgRate ∈ [0,2]`、
    `g2pPriorityMode ∈ {0,1,2}`；`predict-stream` 补充 `g2pPriorityMode` 查询参数。
- **WebUI 管理密钥**
  - 顶栏「API Key」按钮保存/清除 `AdminApiKey` 到浏览器 localStorage `astratts_admin_key`，
    以 `X-Admin-Key` 自动附加到同源 `/api/tts/*` 请求；收到 401/403 时提示重新设置/检查密钥；
    未设置密钥时行为不变。
  - 转换器 SSE 改用 fetch 流读取（`App.fetchSse`），不再使用无法附加 header 的 `EventSource`。
- **健康探针与 OpenAI 鉴权**
  - `GET /healthz` 始终 200（进程存活）；`GET /readyz` 在 SDK 已初始化且
    `AvailableEngines + ActiveLeases > 0` 时 200，否则 503（不触发模型加载）。
  - `TTSConfig.OpenAIApiKey`（默认空）：非空时 `/v1/audio/speech` 与 `/v1/models` 需要
    `Authorization: Bearer <key>`、`X-Api-Key: <key>` 或 `X-Admin-Key: <key>`（SHA-256 定长比较）；
    缺失/错误返回 401 `WWW-Authenticate: Bearer` + OpenAI `invalid_api_key` 错误格式。为空时回退使用
    `TtsApiKey`，并在 `EnableAdminEndpoints=true` 时接受 `AdminApiKey`；全空时仅放行本机直连回环请求，
    非回环或反代转发请求返回 403（无 `WWW-Authenticate`，`code=null`）。
- **模型目录清单 API**
  - `GET /api/tts/models`（公开摘要，errors/warnings 截断 5 条）、`GET /api/tts/models/{id}`
    （含 files 摘要）、`GET /api/tts/models/current`（当前默认模型校验摘要）；
    `POST /api/tts/models/verify?modelId=...` 与 `POST /api/tts/models/{id}/verify` 为管理员强制刷新。
  - 复用 `verify_model_dir.py --json`（缓存 TTL + 可注入 runner），V2/V5 使用 Python 校验，
    V1 仅本地检查 ONNX 必需文件；verifier 不可用时返回 `validationAvailable=false` 与原因。
- **可观测性**
  - `/api/tts/info` 的 `Device` 不再硬编码 CPU，返回配置的 `Accelerator`/`VulkanModules`/
    `VulkanPrecision`；`/api/tts/status` 返回初始化状态、引擎类型、池容量/活跃租约/空闲数、
    采样率、默认音色与模型目录。
- **配置保存**
  - `TTSConfig` 所有派生路径属性添加 `[YamlIgnore]`，YAML 保存不再写入
    `SharedDir/ModelsV1Dir/...` 等绝对路径。
  - Web 配置页保存时合并而非覆盖 `Inference`/`G2P` 节点，保留 `SampleSteps`/`CfgRate` 等
    未在 UI 暴露的字段，并消除 PascalCase/camelCase 双写。

## 3. 模型转换器整合

- **统一入口**：`tools/converter/v2_converter.py` 在 ONNX 导出完成后默认调用
  `tools/converter/native_safetensors.py`，自动生成 V2 引擎所需的全部 `.safetensors`；
  `--no_native` 可只保留 ONNX；`--skip-verify` 可跳过转换后目录校验。
- **目录校验**：`tools/converter/verify_model_dir.py <model_dir>` 校验 v2/v5 必需文件、
  safetensors header/schema/tensor 数量/dtype/offset/关键形状、config.json、sv_emb.npy；
  支持 `--format auto|v2|v5`、`--json`、`--check-sources`、`--shared-bert`。完整 native 转换默认
  调用并打印校验报告；`--only` 部分转换跳过全量校验。
- **`native_safetensors.py`**
  - 自动识别 `v2` / `v5` 模型目录（`sovits.onnx` vs `cfm_step.onnx`/`v5_encp.onnx`）。
  - 编排 11 个子转换器：`ssl`、`bert`、`gpt_encoder`、`gpt_step`、`vq_encoder`、
    `sovits`、`v5_frontend`、`cfm_cond`、`cfm_step`、`v5_encp`、`vocoder`。
  - 支持 `--only` 子集、`--force` 覆盖、`sv_emb.npy` 缺失时从模板复制；V5 需要 `--vocoder`
    指向原始 `vocoder.pth`。
  - 纯 Python safetensors 写入回退 `_safetensors_compat.py`：内置 Windows runtime 未安装
    `safetensors` 包时仍可转换（优先使用已安装的 `safetensors` 包）。
  - 修正嵌入式 Windows Python（`python311._pth` 隔离路径）无法 import 同目录模块的问题：
    `v2_converter.py` / `v5_converter.py` 显式插入脚本目录；子进程传递 `PYTHONPATH`。
- **Web 转换页**
  - 状态检查包含 `native_safetensors.py`；依赖探测包含 `safetensors`；转换成功后校验必需
    `.safetensors` 与 `sv_emb.npy` 清单，缺失则报错而不是返回“成功”。
  - 前端更新环境提示、输出目录按钮改为复制路径（移除已删除的 `/fs/open-folder` 调用）。
- **发布脚本 / 模板**
  - 新增 `config.template.v1.yaml`（`UseEngineV2: false`、`DefaultAvatarId: chenxing`），
    `publish.ps1` / `publish-linux.sh` / `publish-mac.sh` / `Dockerfile` 在 `resources-minimal`
    发布包中使用它作为默认 `config.yaml`，避免开箱走 V2 缺少 `models_v2` 目录。
  - 发布脚本复制全部 `tools/converter/*.py`（v1 + v2ProPlus/v5 + native 编排器）与
    `templates/`；Docker/初始化脚本加入 `safetensors`（及 v5 上游依赖）安装说明。
  - `config.template.yaml` 默认 `DefaultAvatarId: default`，与 `resources/models_v2/default` 对齐。

## 4. 测试与验证

- `AstraTTS.Tests/EngineeringCoreTests.cs`：并发初始化/租约容量/取消、加载失败清理、
  在途租约延迟释放、YAML 保存不含派生路径、`InferenceStats.Clone` 独立快照。
- `AstraTTS.Tests/SharedResourceOwnershipTests.cs`：共享模型/前端资源引用计数并发 Acquire/Release、
  模板先 Dispose 后共享实例仍可用、最后持有者释放一次、池共享释放顺序。
- `AstraTTS.Tests/V2ReferenceSwitchingTests.cs`：按请求 AvatarId/ReferenceId 解析、缓存、并发隔离、
  V5 prompt 快照隔离。
- `AstraTTS.Tests/ConcurrentBackendSafetyTests.cs`：CFM Step/Condition 并发与串行基线逐位一致、
  共享 G2P 并发 ProcessFrontend 一致（真实权重测试在设置 `ASTRATTS_V5_MODELS` / `ASTRATTS_SHARED_DIR` 时运行）。
- `AstraTTS.Web.Tests`（xunit，163 测试）：AdminEndpointGuard、WebInputValidation、
  ConverterPythonPolicy、StreamSessionManager、OpenAIApiKeyGuard、HealthController、
  ModelCatalogService、ModelsController、TtsConverterStatus、BatchStreamingTests。
- `tools/converter/test_verify_model_dir.py`：13 个 verifier 自测（stdlib unittest）。
- 新增 `MultiModelRoutingTests`（含 `GetSamplingRateAsync`、取消、`PredictBatchAsync` 与
  `PredictBatchStreamAsync` 错误隔离测试）、`GptStepBatchTests`（V5 真实权重 B=4/并发 Step 与单步逐位一致）、
  `F32GptStepBatchTests`（v2ProPlus 真实权重 B=3/B=4/并发 Step 与单步逐位一致）、
  `ChineseTextNormalizerTests`/`G2PNormalizationTests`（中文数字日期/时间/单位/货币/百分比/
  引号/英文词间不插 SP/全角字母/`嗯` En 映射/字母 A 读音）、`BertConcurrencyTests`
  （native RoBERTa 并发编码与串行基线逐位一致）、
  `VulkanCfmBatchTests`（B=2/4 变长帧/不同 t 对拍、跨样本零串扰）、`BatchStreamingTests`
  （NDJSON start/item/done、错误项、`?stream=true`、紧凑 JSON）、`OpenAIApiKeyGuardTests`、
  `HealthControllerTests`、`ModelCatalogServiceTests`、`ModelsControllerTests`、`TtsConverterStatusTests`、
  `WebInputValidationTests` 符号链接逃逸用例、`AdminEndpointGuardTests` `fs/avatars` 标注用例、
  `ConcurrentBackendSafetyTests.CfmBackends_CapPooledWorkspaces`。
- 全量测试（带 `ASTRATTS_V5_MODELS`/`ASTRATTS_V2_MODELS`/`ASTRATTS_SOVITS_MODELS`/`ASTRATTS_SHARED_DIR`）：
  核心 **193/193** + Web **163/163** 通过；Release 构建 0 错误。
- GitHub Actions 标准矩阵（`.github/workflows/ci.yml`，run `51993091136`）：Linux/Windows job 通过
  （macOS job 排队约 15 分钟被 GitHub 取消，未分配 runner；上一轮 run `51980825825` 的 macOS job 通过）；
  无资源干净 checkout 下核心 124 pass/69 skip（Linux）、136 pass/57 skip（Windows），Web 163 pass；
  x64 禁硬件 intrinsic 的 `NativeInferenceKernelTests` 26/26；macOS arm64 构建/Web 163/发布/CLI 冒烟由真实模型 run `51991623731` 覆盖。
- GitHub Actions 真实模型 job（run `51991623731`，macOS ARM64 3 核）：V5/V2 非流式与 V5 流式 CLI 合成成功，
  WAV 校验通过，真实权重单测 48 项与 Web 163 项全部通过；artifact `macos-real-model-audio` 保留 7 天。
  本地禁 AVX2/FMA 端到端：V5PipelineParityTests 2/2、V2/V5 CLI 合成成功（详见 `docs/MACOS_CI.md`）。
- 实机多模型验证（同一 Web 进程同时加载 V5 与 v2ProPlus）：`/api/tts/predict` 对 `v5opt`
  返回 48 kHz WAV、对 `default` 返回 32 kHz WAV；流式 `predict-stream` / `stream/create` /
  `stream/{id}` 对 `v5opt` 均返回 `X-Audio-Sample-Rate: 48000`、对 `default` 均返回 `32000`；
  CLI `--stream-file` 输出 WAV 头部采样率分别为 48000/32000，`--bench --json` 的 `sampleRate`
  对 V5 为 48000；`/api/tts/models` 两者 `valid=true`；`OpenAIApiKey` 下 `/v1/models`
  无 key 401、Bearer 200；`/healthz`、`/readyz` 均 200。
- 回归命令：

```powershell
dotnet build AstraTTS.sln -c Release -m:1 /nodeReuse:false
dotnet test AstraTTS.Tests/AstraTTS.Tests.csproj -c Release --no-build
```

- 模型/GPU 测试环境变量：
  `ASTRATTS_V5_MODELS=E:/RiderProjects/AstraTTS/resources/models_v2/v5opt`、
  `ASTRATTS_V2_MODELS=E:/RiderProjects/AstraTTS/resources/models_v2/default`、
  `ASTRATTS_VK_VALIDATION=1`。

## 5. 已知缺口 / 后续优先级

1. **Batch 覆盖范围**：真张量批处理已覆盖 V5 quantized `gpt_step`（B≤4）、v2ProPlus F32 `gpt_step`
   （B≤4，两槽成对共享权重，逐位一致）与 Vulkan `cfm_step`（ragged B≤4）；BERT、encp/vocoder 尚未批处理；
   V2 F32 batch attention 目前按槽位顺序复用单槽实现（未跨槽融合）。
   第二轮 F32 `cfm_step` GEMM 已提升至 ~11 TFLOPS（T=450 B=4 95 ms）；剩余可挖：Q/K/V 权重拼接
   `[1024,3072]`（约 1.8 ms/步）、`ff2` 路由 32×64（约 0.7 ms/步）、`staticCond` 跨 ODE 步缓存
   （消除每批全量 H2D 上传，约数 ms/步）、长序列 T>512 专用 attention 分支（约 0.9 ms/步）。
   gpt_step 默认 8 线程（单槽/批在同一线程数下逐位一致；与旧 6 线程结果浮点差 ~3e-6，
   topk indices 一致），`ASTRATTS_GPT_STEP_THREADS` 可调。
   `/api/tts/batch/stream` 当前为 NDJSON+base64 WAV（每项独立 JSON 行），尚未支持二进制分块 /
   multipart 逐项 WAV 流；高并发 F32 仍建议配合 `VulkanPrecision: fp16` 或调小批大小做流水线。
   前端 BERT 仍非真张量批处理；G2P 多音字仍依赖词典，尚无神经消歧与 Seed-TTS-Eval 评测脚本
   （方案见 `docs/G2P.md`）。
2. **多模型内存与懒加载**：每个被请求过的模型各自持有 `PoolCapacity` 引擎（模型间不共享权重）；
   首次请求新模型需支付加载耗时。已提供 `ModelPoolIdleTimeoutSeconds`（默认 0 = 不回收）惰性空闲
   回收；后续可考虑预热列表/定时回收或显式卸载端点。Vulkan 空闲工作区裁剪已统一使用 `_modelLock`
   与非阻塞 `TryTrimWorkspace`，池裁剪与引擎销毁通过 `TtsEnginePool._trimLock` 及路由器 `Trimming` 标记
   串行化；V5 Vocoder/SoVITS 工作区去除冗余 scratch，并采用有界 16 MiB 步进增长与迟滞回收，避免
   常规长句反复 256 MiB 重分配。
3. **前端与 G2P 质量**：per-call CFM workspace 池已限制为 8；G2P/tokenizer 仍由
   `_frontendProcessLock` 串行化，BERT native 编码已改为锁外受控并发（V5 1 路 / V2 4 路）；
   高并发下 BERT 仍非真批处理。G2P 常见数字/日期/单位/标点/全角字母/`嗯` 已修复；Seed-TTS-Eval
   3508 条目标文本 G2P 覆盖 0 UNK/0 错位，与 pypinyin 段位一致率 99.9%+，抽样 CER/WER 表明主要
   误差在声学/模型/ASR 而非多音字，神经多音字模型暂不作为默认依赖（详见 `docs/G2P.md` §6）。
4. **管理/模型 API 细节**：WebUI 已支持 `AdminApiKey`；路径包含检查已解析符号链接/目录联接，
   `fs/avatars` 已纳入管理员保护；`ModelCatalogService` 缓存按配置实例/绝对目录键控，并通过全局与按模型
   失效版本阻止在途校验在 `Clear()`/`Invalidate()` 后写回过期条目；浏览器 localStorage 中的 key 可被同源 XSS 读取。
5. **OpenAI 端点**：`/v1/audio/speech` 与 `/v1/models` 已支持 `OpenAIApiKey`；mp3/opus/aac/flac
   依赖系统 ffmpeg；不含语音识别端点（见 `docs/OPENAI_AUDIO_API.md`）。
6. **模型目录资源**：`verify_model_dir.py` 已集成转换与模型清单 API；`resources/models_v2/v5turbo`
   等旧目录仍只有 ONNX，清单中会显示 invalid；推荐发布目录为 `default` 与 `v5opt`，后续可清理旧目录。
7. **文档历史化**：`docs/ARCHITECTURE.md` 与 `docs/MODEL_SPECIFICATION.md` 已更新为当前架构；
   `docs/HANDOFF_V5_REAL_MODEL.md`、`docs/GSV_V5_NATIVE_ONNX_RESEARCH.md` 已加归档标注并保留为历史记录。
8. **macOS / 跨平台 CI**：已完成 Apple Silicon 可移植 CPU 回退、macOS Vulkan loader 兼容、
   GitHub Actions 三平台标准 CI 与手动 macOS ARM64 真实模型 CI（V5/V2/流式 CLI + 真实权重单测）；
   真实模型 job 为按需手动（约 4.9GB 下载、约 11 分钟），MoltenVK GPU 数值验收与 Intel Mac V1 ORT
   原生库仍未覆盖，详见 `docs/MACOS_CI.md`。

## 6. Issue #162 修复记录

- **G2P 混排/缩写**：`MixedLanguageG2P` 在中文/日文段边界裁剪纯空白并阻止重复跨语种 `SP`（中英间有/无空格
  音素序列一致，无 `SP SP`）；`EnglishG2P` 仅对相邻已拼读/已知技术缩写插入单个 `SP`，普通英文词间保持无 SP。
- **V2 合成质量守护**：新增 `SemanticTokenGuard` + `AudioQualityAnalyzer` / `AudioQualityGate`，提供重复/EOS
  早停、长静音裁剪、高频噪声坍缩与超长擦音检测，以及可选自动重试；`ComputeMaxTargetPhones` 预算由 `/5`
  收紧为 `/6`；详见 `docs/PERFORMANCE_V2.md` §44。
- **发布打包与 WebUI**：`publish.ps1` 仅复制 `tools/converter`（排除 `tools/seed_eval` 等评测/构建产物）；
  控制中心新增 `V2Accelerator` / `VulkanPrecision` / `VulkanFallbackToCpu` 配置，旧标题改为
  “V1 兼容与线程优化（ONNX）”；默认 `V2Accelerator` 保持 `cpu` 并在启动日志/模板/UI 中提示 `auto`/`vulkan`。
- **日志与 CLI**：`custom_dict` 跳过日志按语言+路径只打印一次；`--help` 明确 `--g2p-dump <text>` 位置参数语义。

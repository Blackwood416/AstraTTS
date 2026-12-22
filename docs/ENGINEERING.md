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
- **共享 CPU 后端并发安全**：`SafetensorsV5CfmStep.Step/Warmup` 与
  `SafetensorsV5CfmCondition.Compute` 加实例锁，保护 `ReuseMemory=true + PoolCapacity>1` 共享的
  实例级 workspace（`SafetensorsGptStep` 原有步锁、Vulkan 由 `SyncRoot` 串行化）。
- **OpenAI Audio 兼容端点**：`POST /v1/audio/speech` 与 `GET /v1/models`，详见
  `docs/OPENAI_AUDIO_API.md`。
- 全量测试 **125/125 通过**（含新增 `V2ReferenceSwitchingTests` 等）。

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
    最后一个租约归还后再释放，避免共享资源的 use-after-free。
  - 支持测试注入引擎工厂（`TtsEnginePool(config, engineFactory)`）。
- **`InferenceStats` / `TtsResult`**
  - `PredictAsync` 返回 `Stats.Clone()` 快照，`PredictStreamAsync` 每次请求开始 `Reset()`；
    `TtsResult.SampleRate` 随结果返回，Web 写 WAV/响应头不再二次读取 SDK 全局采样率。

## 2. Web / API

- **流式取消与资源回收**
  - `GetStream` / `PredictStream` 使用 `CreateLinkedTokenSource(session/request)` 链接客户端
    `RequestAborted`；取消后不再尝试修改已发送的响应状态（避免 “response already started”）。
  - `StreamSessionManager` 清理所有超时会话（含异常断开的未完成会话），取消/移除带
    `ObjectDisposedException` 防护；`GetStream` 提前捕获取消令牌避免 CTS 竞态。
  - `InferenceEngineV2.InferStream` 新增 `CancellationToken` 并在自回归步/窗口边界检查；
    `finally` 等待后台 `pendingBlocks`/`pendingSovits` 落地后才归还租约。
- **错误模型**
  - 新增 `TtsValidationException`（语种/输入校验）；中间件映射：
    `TtsValidationException`/`ArgumentException` → 400，`InvalidOperationException`（模型未加载等
    引擎状态）→ 503，其余 → 500；响应已开始时只记日志不再写 JSON。
- **请求校验**
  - `TtsController` 统一校验 `speed ∈ [0.5,2]`、`noiseScale ∈ [0,2]`、`temperature ∈ (0,2]`、
    `topK ∈ [1,50]`、`chunkSize ∈ [1,256]`、`sampleSteps ∈ {4,8,16,32}`、`cfgRate ∈ [0,2]`、
    `g2pPriorityMode ∈ {0,1,2}`；`predict-stream` 补充 `g2pPriorityMode` 查询参数。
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
  `--no_native` 可只保留 ONNX。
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

- 新增 `AstraTTS.Tests/EngineeringCoreTests.cs`：
  - 并发初始化只加载一次模板 + 租约容量/取消；
  - 模板加载失败自动释放半初始化引擎；
  - `Dispose` 在途租约延迟释放、幂等租约 Dispose；
  - `TTSConfig` YAML 保存不含派生路径；
  - `InferenceStats.Clone` 独立快照。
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

1. **V2 多模型目录**：已支持同一已加载模型下按请求切换参考音频/文本（`AvatarId`/`ReferenceId`）；
   但模型权重目录仍由 `DefaultAvatarId` 决定，按请求切换不同 `models_v2/<id>` 需要重载权重
   （尚未实现；建议按 Avatar 分桶模型池或显式切换模型 API）。
2. **共享资源引用计数**：`InferenceEngineV2.ShareModelsFrom` 仅复制引用；虽然池级延迟释放
   已避免池销毁时的 UAF，但模板先于共享引擎单独 Dispose 仍不安全。建议加入引用计数并让
   `TtsEngineV2.Dispose` 只释放自己拥有的 G2P/BERT。
3. **共享 CPU 后端**：已为 `SafetensorsV5CfmStep` / `SafetensorsV5CfmCondition` 加实例锁；
   后续可改为每租约独立 workspace 以恢复 `ReuseMemory=true` 下的真正并行。
4. **OpenAI 端点**：`/v1/audio/speech` 与 `/v1/models` 已可用；无 API Key 鉴权，mp3/opus/aac/flac
   依赖系统 ffmpeg；不含语音识别端点（见 `docs/OPENAI_AUDIO_API.md`）。
5. **V5 参考/模型目录资源**：`resources/models_v2/v5turbo` 等旧目录仍只有 ONNX；推荐发布
   目录为 `default`（v2ProPlus）与 `v5opt`（V5，含全部 safetensors）。后续可增加
   `verify_model_dir.py`/manifest 校验。
6. **安全与运维**：管理端点（`/config`、`/avatars` 写操作、`/fs/*`、`/converter/*`）尚无
   鉴权与路径白名单；`converter/run` 可指定任意 Python；建议增加 `EnableAdminEndpoints`
   开关、`avatarId` 白名单和路径前缀校验。
7. **CLI**：帮助信息/README 已对齐位置参数；退出码（失败非 0）、`--avatar/--ref/--speed`
   等参数与 `--bench` JSON 输出仍待补充。
8. **文档**：`docs/ARCHITECTURE.md`、`docs/MODEL_SPECIFICATION.md` 仍保留较多 ONNX 时代
   描述；历史交接文档需标记归档。

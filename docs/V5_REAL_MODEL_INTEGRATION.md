# AstraTTS V5 真实模型接入 — 完成报告

接续 `docs/HANDOFF_V5_REAL_MODEL.md`。该交接文档里列出的 5 类真实问题全部已修复，
并补充了可复现的数值 + ASR 双向验收，不存在“有非空音频就算通过”的测试。

---

## 1. 交接文档问题的逐条闭环

| 交接文档章节 | 问题 | 现状 |
| :--- | :--- | :--- |
| §3.1 | `v5_converter.py` 是随机初始化玩具网络 | 玩具实现已删除，文件降级为废弃转发壳，调用即转发到真实导出器并打印告警 |
| §3.2 | `v2_converter.py` 没有 v5 分支 | 已加入 v5 分支：结构探测 + `--model_version` 显式声明，统一入口 |
| §3.3 | C# 按错误的 v5 张量契约实现 | `RunCfmOde` 已删除，改为 `RunV5Synthesis`（真实 encp + 分块 CFM + 480× 声码器） |
| §3.4 | 参考音频预处理参数错误 | 谱前端整体 ONNX 化（`v5_frontend.onnx`），C# 侧不再自己算 FFT |
| §3.5 | 文档包含错误契约 | `MODEL_CONVERSION_V5.md` / `GSV_V5_NATIVE_ONNX_RESEARCH.md` 已重写 |

---

## 2. 真实资产与校验

```
test_models/gsv-v5-pretrained/s2Gv5turbo.pth
  766,406,144 B  sha256=287b32a06b7d486f5303ec520468b0728fb01aac8b0f5d86fd5455c9a1d3e022
test_models/gsv-v5-pretrained/vocoder.pth
   57,761,163 B  sha256=b7543c83222aa2105bb4efb56845086bc5f2eeba61243d723ffa062052b3221f
```

上游 checkout：`%TEMP%/GPT-SoVITS-upstream` @ `b4570b8`。

**关键确认：`s2Gv5turbo.pth` 是完整的 v5 SoVITS 状态字典**，
用 `SynthesizerTrnV3(version="v5turbo")` 加载得到 `missing=0 / unexpected=0`（`strict=True` 也通过）。
`vocoder.pth` 是已 remove-weight-norm 的扁平 `OrderedDict`，必须先 `remove_weight_norm()`
再 `load_state_dict()`。

`config.model` 里没有 `version` 字段，所以版本必须显式声明或用结构特征推断；
结构特征（`cfm.estimator.proj_out.weight [100,1024]` + `ssl_proj.weight [768,768,2]`）
足以区分「是不是 v5」，但**无法**区分 `v5turbo` / `v5dev`（架构相同，只是采样默认值不同）。

---

## 3. 交付的转换器

`tools/converter/v2_converter.py`（统一入口）
└── `tools/converter/v5_export.py`（真实导出）

导出器要点：

1. 强制 `load_state_dict` 的 missing/unexpected 为 0，否则直接失败（不会静默保留随机值）。
2. 五个子图**全部**用上游模块类实例化 + 真实权重量化导出，无一手写近似网络。
3. 导出后立刻用 ONNX Runtime 与 PyTorch 做逐元素比对，并额外做一个
   「`cfm_step` vs 上游 `DiT(static_cache)`，正负分支各两组」的硬门禁。
4. `config.json` 记录权重 SHA256 与全部数值校验结果。

产物：

```
v5_frontend.onnx      277 KB      参考 32 kHz 线性谱 + 归一化 log-mel
vq_encoder.onnx         7.9 MB    ssl_proj(768→768,k=2,s=2) + RVQ(1024 bins)
v5_encp.onnx          182.5 MB    decode_encp（ref_enc + quantizer.decode + enc_p + bridge + wns1）
cfm_step.onnx        1290.5 MB    DiT 22 层单步速度场（fp32）
vocoder_48k.onnx       55.1 MB    Generator(100→48kHz, 480×)
```

---

## 4. 关键设计决策（与交接文档建议的差异）

1. **CFG 负分支不需要第二份 335 MB 权重**。
   上游 `drop_audio_cond=True` 在 `prepare_static_cache()` 里只把 `prompt_x`（`cond`）清零，
   `condition`（mu）保持不变。因此「负分支 ≡ 用全零 `prompt_x` 再跑同一张图」，
   C# 侧多调一次 `cfm_step` 即可。已在导出器里逐元素验证（rel ~1e-6）。
2. **`x_lens` 可以整个去掉**。上游恒有 `lengths = full((B,), mu.shape[1])`，
   于是 attention mask / conv-pos mask 全是 1；省略后时间轴变成真正动态，不牺牲数值。
3. **`speed` 折叠为 1.0**。与 v2 路径一致，用 `StretchSemanticTokens` 在语义码上变速，
   这样 `wns1` 的 mask 恒为全 1，避免 `int(tensor)` 这类不可导出/不可动态的写法。
4. **谱前端整体 ONNX 化**，而不是在 C# 里重写 `torch.stft`。
   一次性消除 reflect padding、周期 Hann、librosa mel 滤波器组的数值偏差风险。
5. **不导出整句大图**。步数（4/8/16/32）与分块数都是动态的，用 ONNX `Loop` 会牺牲
   DirectML/CoreML 兼容性；改用「C# 外层 ODE + 无状态 ONNX 子图」。

---

## 5. 验收证据

### 5.1 子图数值对齐（导出器内置门禁）

| 子图 | 相对误差 |
| :--- | ---: |
| `v5_frontend.refer_spec` | 2.9e-7 / 3.5e-7 |
| `v5_frontend.refer_mel` | 1.6e-4 / 1.4e-4 |
| `vq_encoder.codes` | 完全一致 |
| `v5_encp.fea_ref/fea_todo/ge` | 1.3e-7 ~ 5.0e-7 |
| `cfm_step.velocity` | 7.1e-7 / 1.9e-6 |
| `cfm_step` vs 上游 `DiT(static_cache)` | 3.0e-7 ~ 1.1e-6 |
| `vocoder_48k.audio` | 2.8e-5 / 3.3e-5 |

### 5.2 整链路等价性 vs 上游 PyTorch

`tools/verify_v5_pipeline.py`：参考 420 帧、目标 1500 帧（3 个 chunk，含两次滚动续接）。

```
mel  maxabs=2.623e-06 rel=5.348e-07
波形 maxabs=2.759e-06 len=720000 (15.00s @48kHz)
```

### 5.3 C# 侧等价性

`AstraTTS.Tests/V5PipelineParityTests`（fixture 由 `tools/v5_make_fixture.py` 生成，两个场景）：

```
[V5Parity:turbo_4step_cfg0] samples=768000, chunks=3, steps=4, cfg=0,   maxabs=5.499E-005, rel=1.299E-004
[V5Parity:dev_8step_cfg13]  samples=633600, chunks=3, steps=8, cfg=1.3, maxabs=1.151E-004, rel=2.537E-004
```

即 16 秒、3 个 chunk 的完整 C# 链路与上游参考逐采样一致（fp32 噪声级）。
第二个场景覆盖 **CFG 负分支**（全零 `prompt_x` 再跑一次 `cfm_step`）与非默认步数。

### 5.4 ASR 内容验收

`tools/v5_acceptance.ps1` + `tools/verify_asr.py`（faster-whisper medium）：

| 用例 | 采样率 | 时长 | CER |
| :--- | ---: | ---: | ---: |
| 今天天气很不错，我们一起去公园散步吧。 | 48 kHz | 4.88 s | **0.000** |
| 在很久很久以前，有一个美丽的小村庄，村子里住着一位善良的姑娘，她每天都会到山坡上去采花。 | 48 kHz | 10.96 s | **0.000** |
| 你好，我是 AstraTTS，很高兴认识你。 | 48 kHz | 6.36 s | **0.000** |
| 请把音量调到百分之五十。 | 48 kHz | 2.96 s | **0.000** |
| The quick brown fox jumps over the lazy dog. | 48 kHz | 3.48 s | **0.000** |

### 5.5 单元测试

`dotnet test AstraTTS.Tests`：59/59 通过（含 3 个需要真实权重的 `SkippableFact/Theory`）。
原来那个「非空音频 + 48 kHz」的假测试已删除，替换为：

- `TestInferenceEngineV2_V5Synthesis_RequiresPromptState`：未设置参考状态时必须抛错；
- `TestV5ModelConfig_ParsesV5SectionAndGraphs`：`v5` / `graphs` 反序列化契约；
- `V5Synthesis_MatchesUpstreamReference_Exact`（Theory ×2）：真实权重数值对齐，覆盖 CFG 与非默认步数。

### 5.6 Web API 链路

`POST /api/tts/predict` 与 `GET /api/tts/predict-stream` 新增可选参数
`sampleSteps` / `cfgRate`（`TtsRequest` + 查询串），流式会话也会记住这两个值。
控制器层对非法值返回 `400`（而不是让 `ArgumentOutOfRangeException` 打成 500）。

实测：`{"text":"你好，这是一次V5网络接口测试。","sampleSteps":4,"cfgRate":0.0}` →
`200`，48 kHz / 4.96 s / RTF 3.26，ASR `"您好,这是一次Five网络接口测试。"`（CER 0.083，通过）。

---

## 6. 复核用命令

```powershell
Set-Location E:\RiderProjects\AstraTTS

# 1. 真实导出（含数值门禁）
python tools\converter\v2_converter.py `
    --sovits  test_models\gsv-v5-pretrained\s2Gv5turbo.pth `
    --vocoder test_models\gsv-v5-pretrained\vocoder.pth `
    --out     resources\models_v2\v5turbo `
    --model_version v5turbo --templates resources\models_v2\default

# 2. 整链路 vs 上游 PyTorch
python tools\verify_v5_pipeline.py

# 3. C# 数值对齐
python tools\v5_make_fixture.py
$env:ASTRATTS_V5_MODELS="E:\RiderProjects\AstraTTS\resources\models_v2\v5turbo"
$env:ASTRATTS_V5_FIXTURE="E:\RiderProjects\AstraTTS\test_models\v5_fixture"
dotnet test AstraTTS.Tests --filter "FullyQualifiedName~V5PipelineParityTests"

# 4. ASR 内容验收
powershell -ExecutionPolicy Bypass -File tools\v5_acceptance.ps1
```

`config.v5.yaml` + `resources/avatars/v5turbo/` 是本机的验收配置，
模型目录可用硬链接节省 2.3 GB 共享资产：

```powershell
# 参考：把导出的 v5 图挂进 resources/models_v2/v5turbo
Get-ChildItem <v5_export_out> -File | ForEach-Object {
    New-Item -ItemType HardLink -Path (Join-Path resources\models_v2\v5turbo $_.Name) -Target $_.FullName
}
```

---

## 7. 补漏（第二轮审计发现并修复）

首轮交付后对「还有哪些缺口」做了一轮审计，以下问题已经修复：

| # | 缺口 | 影响 | 修复 |
| :--- | :--- | :--- | :--- |
| 1 | **v4 会被误判为 v5** | v3/v4 与 v5 共享同一个 DiT+CFM 签名（`proj_out [100,1024]` + `ssl_proj [768,768,2]`），旧逻辑会把 v4 当 v5 导出 | `detect_version()` 新增 `cfm.estimator.d_embed.*` 检测，明确拒绝 v3/v4 |
| 2 | **C# 的 CFG 负分支从未被测试** | 之前的 fixture 只有 `cfg=0`，`zeroPrompt` 代码路径零覆盖 | fixture 改为多场景，新增 `dev_8step_cfg13`（8 步 / cfg 1.3 / 3 chunk）；`V5PipelineParityTests` 改为 Theory |
| 3 | **步数/CFG 没有合法性校验** | 非法值会静默跑出无效采样，偏离上游契约 | `RunV5Synthesis` 复刻 `validate_v5_sampling()`；Web 层提前返回 400 |
| 4 | **Web API 无法调 v5 采样参数** | 渲染质量/速度不可从 API 侧调节 | `TtsRequest` + `predict-stream` 查询串 + `StreamSession` 新增 `SampleSteps`/`CfgRate`；前端 playground 增加两个输入 |
| 5 | **池化复用实例缺少参考状态** | `ReuseMemory=true` 且 `PoolCapacity>1` 时，池内实例不跑 `PrepareReference`，`_refPhoneIds`/`_promptCodes`/`_referSpec` 为空（v2 也受影响，属旧有 bug） | `TtsEngineV2.ShareResourcesFrom` 一并共享参考特征与音素 |
| 6 | **v2_converter 重复加载大权重** | 探测 + 导出各 `torch.load` 一次 766 MB | `export_v5(ckpt=...)` 接受预加载字典 |
| 7 | **导出器残留未使用导入、模板未文档化** | `_import_upstream` 导入了实际不用的 `mel_processing` 等；`config.template.*` 无 `SampleSteps/CfgRate` | 清理导入；补全 yaml/json 模板注释 |
| 8 | **`ARCHITECTURE.md` 仍把 v5 写成“前沿规划”** | 文档误导 | 改写为“已落地”，并列出未实现项 |

审计后确认**无需修改**的部分：

- **采样率传播**：CLI/WASM 播放、`AudioPipeline`、`LockFreeWaveProvider`、Web 头部
  全部通过 `sdk.SamplingRate` 动态取值，48 kHz 会自然贯通，无需硬编码改动。
- **`TtsEngineV1.ShareResourcesFrom`** 有同类参考状态缺口，但属 v1 旧有行为且当前不在任务范围，
  未改动以避免回归。

---

## 8. 第三轮：fp16 导出 + 真流式

前两轮完成后剩下的两个大块是「1.29 GB 的 `cfm_step` 没东西压」与「流式是假的」。
两者本轮都已落地。

### 8.1 fp16 导出

新增 `--precision {fp32,fp16-weights}`，**默认 `fp16-weights`**：
权重存为 fp16，同时前置 `Cast(fp16→fp32)` 保持算子仍为 fp32（对 SoVITS 逐位无损，
因为它的权重本来就是 fp16 转出的）。

| 子图 | fp32 | fp16-weights |
| :--- | ---: | ---: |
| `cfm_step.onnx` | 1290.5 MB | **650.1 MB** |
| `v5_encp.onnx` | 174.1 MB | **88.0 MB** |
| `vq_encoder.onnx` | 7.5 MB | **3.8 MB** |
| `vocoder_48k.onnx` | 55.1 MB | 55.1 MB（跳过） |
| **合计** | **1527.4 MB** | **797.2 MB（-48%）** |

实测：`cfm_step` velocity rel 1.1e-6 / 1.3e-6，`v5_encp` fea rel 5.0e-5，
声码器波形不变（2.8e-5）。真实 ASR 复验 CER 0.000，加载时间 8915 ms → 5806 ms。

**被否决**：全 fp16 计算（`convert_float_to_float16`）。在 `v5_encp` / `cfm_step` 上加载失败
（`Type parameter (T) of Optype (Mul) bound to different types`），在能跑的子图上 ORT CPU 慢 ~2×，
且需要逐执行提供器重新验证。保留为后续工作。

**踩过的坑**：权重必须在**追踪导出之前**就舍入到 fp16。最初是先导出、后舍入，
导致 PyTorch 参考侧与已落盘的 ONNX 不再一致（`CfmStep` 包装模块在构造时 `clone` 了
`rotary_embed.inv_freq`），velocity 误差被误报成 1.5e-4；改为「先舍入再导出」后回到 1.3e-6。

### 8.2 真流式（`stream_v5_windows` 移植）

新增 `AstraTTS.Core/Core/InferenceEngineV2.V5Streaming.cs`：
`V5StreamOptions` + `V5StreamingSynthesizer.Push(tokensSoFar, finished)`，
从 `InferStream` 的 v5 分支调用；`TtsEngineV2.PredictStreamAsync` 的「整句单块」退化已删除。

窗口参数进 `V5Config`（`StreamCoreFrames` 200 / `StreamLookaheadFrames` 12 /
`StreamOverlapFrames` 4 / `StreamHoldbackFrames` 50 / `StreamLeftContextFrames` 24），
默认值与上游 `TTS.py` 一致。

验证方式（新增 `tools/v5_stream_ref.py` 作为唯一算法实现，被两处共用）：

| 层 | 做法 | 结果 |
| :--- | :--- | :--- |
| 算法层 | 该算法驱动**上游 PyTorch 组件** + 重放上游捕获噪声 | **int16 maxdiff = 0（逐样本一致）** |
| 实现层 | 同一算法换 ONNX Runtime 组件 | SNR **51 dB** |
| C# 层 | `V5StreamingParityTests` vs `tools/v5_make_stream_fixture.py` | **rel 5.8e-5**，分块边界/噪声次数逐一相等 |

验收：

| 用例 | 块数 | 时长 | CER |
| :--- | ---: | ---: | ---: |
| 今天天气很不错，我们一起去公园散步吧。 | 3（1.96+2.00+0.64 s） | 4.60 s | **0.000** |
| 在很久很久以前，…山坡上去采花。 | 6 | 10.44 s | **0.000** |

非流式回归 `tools/v5_acceptance.ps1` 仍 5/5、CER 全 0。

### 8.3 本轮仍存在的限制

1. **流式不实时**：首块需 ~66 个语义 token，且每窗重跑 `decode_encp` + 一次 4 步 ODE；
   CPU RTF 约 2~3，流式的收益是降低首音延迟而非达实时。
2. **不做整句重试**：音频已产出无法回退，`MaxRetries` 对 v5 流式无效。
3. **hybrid 窗口调度未移植**（上游 `StreamingWindowSchedule`），只用固定窗口。
4. **全 fp16 算子**未接入（见 8.1）。

---

## 9. 仍未覆盖 / 后续可做

1. **`v5dev` 未做音频验收**：本机只有 `s2Gv5turbo.pth`。代码路径已支持（32 步 / CFG 1.30），
   拿到 `s2Gv5dev.pth` 后按同一命令加 `--model_version v5dev` 即可复验。
2. **全 fp16 算子 + DirectML 验证**：权重的 fp16 存储已默认开启；若要在 Intel Arc 上进一步提速，
   需在 C# 侧用 `Microsoft.ML.OnnxRuntime.DirectML` 逐子图验证 fp16 算子的精度与回退行为。
3. **hybrid 窗口调度**：上游会在播放余量不足时自动放大窗口，适合长文本实时播放。
4. **音色跨说话人**：验收用的是 v5 **预训练**（零样本）权重 + chenxing 参考音频，
   所以音色不是 chenxing 本体；要得到目标音色需要在该音色数据上微调 v5 SoVITS。

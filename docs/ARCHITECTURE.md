# AstraTTS 架构设计与技术演进规范

本文档详尽记录 AstraTTS 的核心架构设计、历史演进脉络、V1/V2 双引擎设计机制以及面向后续 GPT-SoVITS (GSV) 新版本的技术路线。

---

## 一、项目背景与演进脉络

AstraTTS 是一个基于 C# (.NET 10) 与 ONNX Runtime 的高性能、跨平台（Windows / macOS / Linux）本地语音合成（TTS）引擎，核心算法面向 GPT-SoVITS 深度定制。

在历史演进过程中，AstraTTS 经历了从**“黑盒模板注入”**到**“原生端到端 ONNX”**的技术蜕变：

```
                 【V1 引擎 (历史过渡方案)】
                 目标：GSV v2ProPlus 权重
                 依赖：Genie-TTS 预编译黑盒 ONNX 模板
                 机制：Python 脚本将 .ckpt/.pth 权重张量灌入固定模板
                                │
                                ▼ （痛点：上游微调即报废、无法深度调优与解耦）
                 【V2 引擎 (当前原生闭环方案)】
                 目标：GSV v2ProPlus / v5turbo / v5dev 权重
                 目标：彻底摆脱 Genie-TTS 模板依赖
                 机制：7 个模型原生从 PyTorch 定义导出为解耦 ONNX 计算图
                                │
                                ▼ （已落地：条件流匹配 + 48 kHz 声码器）
                 【V5 (CFM) 路径 — 复用 V2 引擎，非独立引擎】
                 目标：GSV v5turbo / v5dev (CFM DiT + 独立 48 kHz Generator)
                 机制：decode_encp + 分块 ODE 求解器 (C# 外层) + 无状态 ONNX 子图
```

---

## 二、双引擎架构对比与技术剖析

### 1. V1 引擎：Genie-TTS 架构方案

- **设计背景**：早期为快速跑通 C# 推理，参考并引入了 Genie-TTS 的推理流水线。
- **模型构成（5 个预置模板）**：
  1. `prompt_encoder_fp32.onnx`：提取参考音频的高级风格特征 $ge$ 与 $ge_{\text{advanced}}$；
  2. `t2s_encoder_fp32.onnx`：文本与语义前向编码；
  3. `t2s_first_stage_decoder_fp32.onnx`：GPT 首 token 解码；
  4. `t2s_stage_decoder_fp32.onnx`：GPT 后续自回归解码循环；
  5. `vits_fp32.onnx`：声码器波形还原。
- **局限性**：
  - **空壳依赖**：必须依赖 `tools/converter/templates/` 下预先编译好的 5 个 ONNX 壳；转换脚本 `v1_converter.py` 只是做权重键值重映射与替换；
  - **结构僵化**：无法适配网络超参调整（例如层数、注意力头数变化）；
  - **缺乏说话人原生解耦**：说话人特征通过固定维度映射，无法原生无缝接入 ERes2NetV2 说话人识别模型。

---

### 2. V2 引擎：v2ProPlus 原生解耦 ONNX 架构方案

- **设计目标**：实现从 PyTorch 源码级别真正原生导出 ONNX，消除一切黑盒模板依赖。
- **核心计算图拓扑（7 个原生解耦模型）**：

```
【文本前端】
 输入文本 ──▶ MixedLanguageG2P ──▶ Phone IDs
                 │
                 ├──▶ RobertaFeatureExtractor (roberta.onnx) ──▶ BERT 特征 [L, 1024]
                 └──▶ ssl.onnx (HuBERT 16k) ──────────────────▶ SSL 特征 [1, 768, T]
                                                                    │
                                                                    ▼
                                                            vq_encoder.onnx ──▶ Prompt Codes [1, T_ssl]

【自回归语义解码 (GPT)】
 (BERT + Phone IDs + Prompt Codes) ──▶ gpt_encoder.onnx ──▶ 初始 Top-K 候选 & 初始 KV Cache
                                            │
                                            ▼
                                ┌──▶ gpt_step.onnx (动态步进自回归解码循环)
                                │        │
                                │        ├──▶ 更新 KV Cache [Layers, 1, MaxLen, HeadDim]
                                └────────┴──▶ 生成下一个 Token Code，直至终止符或达到最大长度

【说话人表征与声学合成 (SoVITS)】
 参考音频 (16k) ──▶ sv.onnx (ERes2NetV2) ─────────────────────▶ sv_emb [20480] (说话人身份)
 参考音频 (32k) ──▶ 短时傅里叶变换 (STFT) ─────────────────────▶ 线性参考梅尔谱 [1, 1025, T_spec]
                                                                    │
 生成的目标 Codes + 参考梅尔谱 + sv_emb ──▶ sovits.onnx ─────────▶ 目标语音波形 (32kHz PCM)
```

- **V2 各子模型职责契约**：
  | 模型文件 | 作用 | 核心输入 | 核心输出 |
  | :--- | :--- | :--- | :--- |
  | `ssl.onnx` | HuBERT 特征抽取 | `audio_16k` [1, T] | `ssl_content` [1, 768, T/320] |
  | `bert.onnx` | 汉英多语上下文表征 | `input_ids` [1, L] | `bert_feature` [L, 1024] |
  | `vq_encoder.onnx`| 语义离散量化 | `ssl_content` [1, 768, T_ssl] | `codes` [1, T_ssl] (long) |
  | `gpt_encoder.onnx`| GPT 前置条件编码 | 文本特征 + prompt_codes | `topk_values`, `topk_indices` |
  | `gpt_step.onnx` | 单步自回归 KV 步进 | 当前 token + 历史 KV Cache | 新 token 预测 + 更新后 KV Cache |
  | `sv.onnx` | ERes2NetV2 说话人识别 | `audio_16k` [1, T] | `sv_emb` [20480] |
  | `sovits.onnx` | VITS 声码器合成 | 预测 codes + 参考谱 + sv_emb | 32kHz 原始音频波形 float32 [T_wav] |

---

## 三、前端文本与发音处理流水线 (Frontend G2P)

AstraTTS 自主实现了高精度、工业级多语种混合发音前端：

```
输入文本 (含混合语言与标签)
   │
   ▼
TaggedTextParser (解析 {zh ...}、[ja]、{ph ...} 原生音素标签)
   │
   ▼
SplitByLanguage (语种切分与边界识别)
   ├── 汉字判定：紧邻平假名判定为日文汉字；无语法粘连时维持中文判定
   ├── 片假名判定：作为独立外来词，不回溯侵蚀外部中文谓词与语气词
   └── 语言限制：校验当前允许语种（如 ["zh", "en", "ja"]），超限即拦截
   │
   ▼
具体语言 G2P 引擎调度
   ├── ChineseG2P (jieba 分词 + 词性标注 + 多音字消歧 + 连续变调 + 儿化音处理)
   ├── EnglishG2P (CMUDict + 感知器词性标注 + WordSegment 复合词切分 + Neural G2P)
   └── JapaneseG2P (OpenJTalk 词典解析 + 实例优先自定义词典覆盖)
   │
   ▼
音素映射与对齐：生成统一 Symbols Phone IDs，并构建 Word2Ph 映射序列
```

---

## 四、运行时与硬件加速策略

1. **跨平台硬件加速适配**：
   - **Windows**：首选 `Microsoft.ML.OnnxRuntime.DirectML`，利用 DirectX 12 广泛兼容 AMD / NVIDIA / Intel 显卡；针对不支持的算子或会话自动回退 CPU。
   - **macOS**：纯 CPU 推理针对 Apple Silicon 性能核（P-Core）进行线程拓扑亲和优化，开启 `session.intra_op.allow_spinning=1` 压制调度抖动。
   - **Linux**：标准 ONNX Runtime CPU 架构，支持 Docker 容器化一键部署。
2. **内存与会话复用（Session Management）**：
   - 基础特征模型（HuBERT、BERT、SV）在多并发会话中采用只读共享机制（`ReuseMemory=True`）；
   - 自回归解码会话（`gpt_step`）每个并发推理实例独占私有 KV Cache 缓冲区，杜绝跨句数据竞争。

---

## 五、条件流匹配 (v5) 的落地情况

上游新版 GSV 转向了**条件流匹配（CFM）+ 48 kHz 声码器**。v5 没有另起一个引擎，
而是作为 **V2 引擎的一条分支**接入（`InferenceEngineV2.IsV5`），因为 G2P / BERT / GPT
三段与前代完全相同，只有声学解码器与声码器被替换。

已实现的部分：

1. **ODE 求解器解耦**：单步速度场 `cfm_step.onnx`（DiT 22 层）+ C# 侧 Euler 积分，
   步数可配置（`Inference.SampleSteps`，合法值 4/8/16/32），CFG 可配置（`Inference.CfgRate`）。
2. **纯原生 ONNX 导出**：`tools/converter/v5_export.py` 从上游 `SynthesizerTrnV3` /
   `Generator` 实例化导出，权重缺失/多余即失败；内置 ORT↔PyTorch 数值门禁。
3. **验收方式**：不再用梅尔余弦相似度，而是「子图逐元素对齐 + 整链路波形对齐 + ASR 内容 CER」，
   详见 `docs/V5_REAL_MODEL_INTEGRATION.md`。
4. **fp16 权重存储**（默认）：`--precision fp16-weights` 把权重存为 fp16、计算保持 fp32，
   子图总体积 1527 MB → 797 MB，`cfm_step` 的 velocity 仍保持 1e-6 级一致。
   声码器与谱前端仍为 fp32（前者原生 fp32、后者太小不值得）。
   运行时要求 `GraphOptimizationLevel >= 1`（依靠常量折叠消除 `Cast`），否则引擎会告警。
5. **窗口式流式**：`Core/InferenceEngineV2.V5Streaming.cs` 逐行移植上游
   `stream_v5_windows`（每批 token 重跑 `decode_encp`、只提交已到齐的核心窗口、
   声码器带历史帧重算 + 线性交叉淡化）。算法层与上游 **逐样本一致**（int16 maxdiff = 0），
   C# 实现层相对参考链路 rel 5.8e-5。

未实现 / 待办：

- `v5dev` 尚无公开权重，代码路径已支持但未做音频验收。
- **全 fp16 算子**（权重的 fp16 存储已默认开启）：在 `v5_encp` / `cfm_step` 上加载失败，
  ORT CPU 上约慢 2×，需要逐执行提供器（尤其 DirectML）重新评估。
- 上游 `StreamingWindowSchedule` 的完整 hybrid 调度仍未移植；当前支持默认固定窗口，以及 CPU/native 未定桶路径下通过 `stream_core_frames_max` 设置首窗小、后窗大的两级窗口。
- `v3` / `v4` 未接入；`detect_version()` 会明确拒绝它们（它们带 `cfm.estimator.d_embed.*`
  step-embedding 参数，与 v5 结构不同）。

### 性能

V2 引擎的分阶段计时（`InferenceStats`）与 `astra-cli --bench` 可定位瓶颈，
实测与优化结论见 [`docs/PERFORMANCE_V2.md`](PERFORMANCE_V2.md)。当前（Xeon E5-2696 v3）：

* **KV Cache 零拷贝**：每步把 `gpt_step` 的输出直接当下一轮输入，省掉 98 MB×2 的 `Clone`（原占总耗时 32%）；
* **KV Cache 缩容**：`tools/shrink_gpt_kv.py` 可用 512 帧替代 2000 帧，自回归每步 −37%；
* **图优化默认 `ORT_ENABLE_ALL`**，并逐会话失败回退到 `BASIC`（ORT 1.23 下上游 `gpt_step` 装不起来，1.31 已修）；
* **逐图线程数**（`IntraOpThreadsByGraph`）：`gpt_step` 自动用 `min(8, 核数)`，其余子图用满核；
* **ONNX Runtime 1.31.1**：声码器 −25%、模型加载 14.7 s → 7.5 s；
* **DirectML 可选构建**（`-p:OrtDirectML=true`，固定 1.24.4）：单图稳态快 17~20 倍，
  但它按具体形状编译着色器（新形状首次 9~53 秒），所以 v5 用**定长桶 + 一句一个形状**
  把形状数量压下来（cfm 632→640、声码器 236→256）；
* **gpt_step 后处理**（`tools/v5_optimize_gpt.py`）：cache 缩容 → 动态 INT8（MatMul 306→84 MB）
  → slot 版图（只回每层新帧，整份 cache 由引擎自持，`OrtIoBinding` 零拷贝），
  单步 23.7 → 12.7 ms；
* **流式异步重叠**（`StreamPipeline`）：声学窗口在后台线程跑，与下一窗口的语义 token 生成重叠；
* **CPU/native 自适应窗口**：V5 模型 `config.json` 可选 `v5.stream_core_frames_max`，首窗保持 `stream_core_frames`，后窗按总上下文上限放大；固定桶加速路径维持单一 core/形状，CPU 未定桶可变形状。单次 CPU ORT A/B 见 `docs/PERFORMANCE_V2.md` §6.11，重复测试待无后台负载时完成；
* **Safetensors 原生 V5 模块（实验）**：独立 `AstraTTS.Inference` 模块运行时不依赖 ORT，已覆盖 `vocoder`（纯托管 AVX2/FMA SGEMM + 融合 direct Conv1d / ConvTranspose1d）、`v5_frontend`（STFT/mel）、`vq_encoder`（Conv1d + 码本查表）、`cfm_cond`（ConvNeXtV2 文本条件 + 投影）、`ssl`（HuBERT/Wav2Vec2：卷积特征提取 + 分组位置卷积 + 12 层 Transformer）与 `bert`（22 层 RoBERTa-large：嵌入 + 16 头 Transformer + repeats 展开）以及 `gpt_encoder`（24 层 GPT 编码器：文本/音频位置嵌入、双向文本+因果音频注意力、逐层 K/V cache、Top-50 预测）、`gpt_step`（动态 uint8 量化 + 对称 int8 权重单步解码、24 层 KV-cache 注意力、Top-50 预测）、`cfm_step`（22 层 DiT：AdaLN、RoPE、分组位置卷积、tanh-GELU）与 `v5_encp`（decode_encp：MelStyleEncoder + 码本查表 + Conformer SSL/文本编码器 + MRTE 交叉注意力 + bridge + 8 层 WaveNet）。分别用 `V5VocoderBackend` / `V5FrontendBackend` / `VqEncoderBackend` / `V5CfmCondBackend` / `V5CfmStepBackend` / `V5EncpBackend` / `SslBackend` / `BertBackend` / `GptEncoderBackend` / `GptStepBackend: safetensors` 选择，模型目录需放对应 `.safetensors`（`bert.safetensors` 优先从 `shared/v1_extra/bert/` 加载；转换脚本在 `tools/converter/`）。默认不需要任何 BLAS 库；`-p:AstraTTSNativeBlas=true` 仅为其它 SGEMM 路径引入通用 OpenBLAS。
**v2ProPlus 非流式与流式均已全 native**：`SslBackend/BertBackend/VqEncoderBackend/GptEncoderBackend/GptStepBackend/SovitsBackend: safetensors` 时 6 个子图全部无 ONNX；`SafetensorsSovits`（ref_enc + enc_p/MRTE + flow + 32kHz Generator，audio maxabs 4.9e-6）与 `SafetensorsGptStepF32`（24 层 F32 GPT 单步，topk 50/50，7.8–8.4 ms/步）接入引擎后，非流式短句 RTF 0.462、长句 RTF 0.420；流式（`ISovits.CreateStream` + 后台重叠管线 + decoder 滑窗）短句 RTF 0.62–0.66 / 首块 1.03–1.07 s、长句 RTF 0.47–0.49 / 首块 1.20–1.34 s，ASR 绝大多数轮次 CER 0.000（详见 `docs/PERFORMANCE_V2.md` §25/§27）。V5 经 P9 与 agy 协作优化后，全 native 流式短句中位 RTF 0.888（0.871–0.926）、长句 0.778，首块 3.8–4.3 s / 5.14 s（§26）。440 帧声码器 18 线程实测约 1.16 s（与 CPU ORT 约 1.19 s 相当，旧实现 4.30 s）；frontend/vq/cfm_cond/ssl/bert/gpt_encoder/gpt_step/cfm_step/v5_encp 数值对齐通过，全 native 短句（全部 10 个子图均 safetensors，无任何 ONNX session）ASR CER 0.000；gpt_step 约 12.6 ms/步已快于 ORT，其余 cfm_cond/ssl/bert/gpt_encoder/cfm_step/v5_encp 性能仍落后，待优化。**V2 引擎已移除 ONNX Runtime 路径**：默认后端固定为 safetensors，`UseEngineV2` 默认 true；后端配置项设为 onnx 会直接报错；旧 V1 引擎仍保留 ORT 作为兼容路径（详见 `docs/PERFORMANCE_V2.md` §28）。

**Vulkan GPU 后端（roadmap 第 4 步，M0 已完成）**：新增独立纯托管项目 `AstraTTS.Vulkan`（`Vortice.Vulkan 3.4.0`，无原生 DLL，动态加载系统 Vulkan loader，SPIR-V 离线编译嵌入），与现有 `AstraTTS.Inference` 接口解耦；M0 已完成能力探针、`vec_add` 与 F32/FP16 CoopMat/BF16 CoopMat GEMM 微基准（A770 上 FP16/BF16 CoopMat 1000×3072×3072 约 19.3 TFLOPS 有效吞吐，validation 0 Error，89/89 测试通过）。方案与 M0 数据见 `docs/VULKAN_BACKEND.md`；M1 已完成生产化 Arena/PipelineCache/push-descriptor 图、B1–B3 通用算子与 CoopMat GEMM 优化（A770 832×3072×3072 FP16/BF16 约 24.6–24.9 TFLOPS，F32 6.6 TFLOPS）。M2 已完成 V5 `cfm_cond` + `cfm_step`；M3 已完成 V5 `vocoder`；M4 已完成 V5 `v5_encp`（RefEncode + DecodeEncp，数值 rel < 3e-6、ge rel 6.4e-7；A770 上 cold 2.82×、warm 2.89×）；M5 已完成 V5 `gpt_encoder`（24 层 GPT，数值 rel < 2e-6，top-50 一致；优化后 T=12/20 6.1 ms、T=105/36 10.8 ms、T=160/60 13.7 ms，相对 CPU 4.6–8.1×）与全 V5 Vulkan 路径；RCS 队列族修复解锁 CoopMat（33.64 TFLOPS）并免费加速 F32；`cfm_step` FP16 混合精度原型通过严格门禁（rel 7.2e-5，RCS 下 2.13–3.85×，待生产接入）；小首窗 160/568 实测首块 ~1.0–1.1 s、RTF 0.26–0.35、CER 0.000；全量 101/101 通过，Vulkan validation 0 Error。下一步：`cfm_step` FP16 生产化与 `cfm_attention` 优化、vocoder 小通道 Conv1d、v2ProPlus `sovits`。

M6 已完成：V5 `cfm_step` 新增 `fp16_io_f32` 混合精度（`VulkanPrecision: fp16/auto`；严格门禁 rel 6.8–7.6e-5、cos 1.0；整步 T=173/632/832 20.2/35.4/44.2 ms，相对 CPU 10.7–11.3×）与 `cfm_attention` 优化（22 层 attention 最高 5.13×）；v2ProPlus `sovits` 迁移到 Vulkan F32（`VulkanModules: sovits`，非流式与流式均实现；非流式 max 9.2e-6、流式 max 8.1e-6，Validation Error=0；V2 流式长句 RTF 0.469→0.340，SoVITS 3.6×）。全 V5 Vulkan+FP16 流式短/长句 RTF 0.283/0.221–0.231，CER 0.000。全量 103/103 测试通过，19 个 Vulkan 测试 Validation 0 Error。

v5turbo 流式 RTF：串行 1.56 → **0.96**（4.4 s 短句）/ **0.70**（10.5 s 长句），首块 2.9 s；
非流式 `--bench` RTF **0.66~0.71**；v2ProPlus 1.28 → **0.90**。
CPU 侧三张主图已经贴近 roofline（cfm ≈550 GFLOPS、vocoder ≈398 GFLOPS），
再往下要靠改导出（见 `docs/PERFORMANCE_V2.md` §7）。
M7 已完成：默认 `VulkanPrecision: f32` 的通用着色器路径全面优化（cooperative matrix 保持显式 `fp16/auto` 可选，仅用于 cfm_step）。cfm_step F32 整步 T=173/632/832 降至 16.4/47.8/61.0 ms（1.31–2.35×），FP16 可选 12.2/26.2/32.4 ms；共享 `gemm_f32` +19%、`gemm_f32_offset_acc` 同步 vec4 升级；新增小/中通道融合多 tap Conv1d（`conv1d_small_f32` C≤32、`conv1d_med_f32` C≤48），V5 Vocoder T=440 142.9→107.5 ms、T=832 259.7→193.8 ms，SoVITS 微基准约 5–8% 提升。端到端 V5 F32 短/长 RTF 0.283/0.233（CER 0.000），V2 长句 RTF 0.335（CER 0.000）。全量 103/103 通过，19 个 Vulkan 测试 Validation 0 Error。

M8 已完成：通用 F32 注意力（Conformer 7.5–7.9×、Ref 23.7×、MRTE 11.3–11.5×）、融合隐式 GEMM Conv1d（`conv1d_gemm_f32`）、单输出 post conv（`conv1d_out1_f32`）、tiled ConvT（`convt_gemm_f32`）与单 submit `VulkanStaging` 全部落地；并修复了 staging 录制期扩容 UAF 导致的间歇 DeviceLost/OOM（延迟回收旧缓冲、download 指针跟踪、预留容量，validation detailed 日志验证 0 Error）。Vocoder T=440/832 降至 72.1/127.4 ms（M6 的 ~2.0×），SoVITS 非流式 codes=256 349→222.5 ms（1.57×），encp cold/warm 39.2/18.8 ms。V5 F32 长句 3/3 RTF 0.190–0.220 / CER 0.000；V2 长句 RTF 0.331 / CER 0.000。全量 103/103 通过，19/19 Vulkan validation 0 Error。随后完成长文本优化：GPT KV cache 512→1024 并修正 `GetMaxArSteps` 的 `xLen+yLen` 预算，80 字（约 21 s）V5 RTF 0.173、V2 RTF 0.293，CER 0.000（见 `docs/PERFORMANCE_V2.md` §39）。


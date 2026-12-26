# AstraTTS Batch 推理研究（设计稿 + 实现进展）

> 本文为 2026-12-23 与 agy-opt 的只读调研产物，基于提交 `19f828e`。
> **实现进展**：M0 探针、V5 quantized `gpt_step` 自动批（B≤4，逐位一致）、v2ProPlus F32 `gpt_step` 自动批
> （B≤4，两槽成对共享 307 MB 权重，逐位一致）、Vulkan `cfm_step` ragged 批（B≤4，F32/FP16）、
> `VulkanRuntime.ExecutionLock` 共享并发安全、`AstraTtsSdk.PredictBatchAsync` / `PredictBatchStreamAsync`、
> `POST /api/tts/batch`（紧凑 JSON）与 `POST /api/tts/batch/stream`（NDJSON 流式）已落地；第二轮 agy-opt 优化
> （gpt_step 融合 attention、Vulkan `gemm_f32_vec4_full` / 8-lane clustered attention）已合入；第三轮
> V5 gpt_step 默认 8 线程、前端 BERT 受控并发、G2P 文本正规化/标点/全角字母/`嗯` En 映射已合入；
> Seed-TTS-Eval 抽样确认英文词间不插 `SP`（详见 `docs/G2P.md` §6）。
> 实测数据见 `docs/PERFORMANCE_V2.md §41/§42/§43`、`docs/VULKAN_BACKEND.md §14.7/§14.8`、`docs/BATCH_API.md`、`docs/G2P.md` 与 `docs/ENGINEERING.md`。
> 尚未实现：BERT 真批、encp/vocoder 批、CFG B=2 专用合并、V2 batch attention 跨槽融合、神经多音字消歧、Seed-TTS-Eval 评测脚本、请求级优先级调度队列、二进制 multipart 逐项 WAV 流。

# AstraTTS 批处理推理（Batch Inference）架构与性能研究报告

- **基线提交**: `19f828e`（只读研究，未修改任何生产代码，未执行 `git commit`）
- **参考硬件**: `Intel Xeon E5-2696 v3`（18 核 Haswell，AVX2/FMA，无 AVX-512/VNNI，32 GB RAM）+ `Intel Arc A770 16GB`（`15.88 GiB` DeviceLocal，Vulkan `1.4.364` / 驱动 `101.9261`，RCS `QF=0`）
- **性能引用来源**: [PERFORMANCE_V2.md](file:///E:/RiderProjects/AstraTTS/docs/PERFORMANCE_V2.md)、[VULKAN_BACKEND.md](file:///E:/RiderProjects/AstraTTS/docs/VULKAN_BACKEND.md)、[ARCHITECTURE.md](file:///E:/RiderProjects/AstraTTS/docs/ARCHITECTURE.md) 及当前源码；凡属 roofline 推导与预测值，均显式标注为**估算**。

---

## 一页核心结论（TL;DR）

AstraTTS 的批处理不应追求“全图统一变长张量 batch”，而应按 **瓶颈性质 + 延迟约束** 分三层落地：

1. **请求层调度（最稳、先做）**：在 [TtsModelPoolRouter.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Core/Core/TtsModelPoolRouter.cs) 的每个 `PoolSlot` 下挂接双优先级 `ModelBatchScheduler`（`High`: 流式首窗/解码；`Normal`: 非流式与批量 API），配合 `QueueDepth` 背压（HTTP 429）、取消出队和显式 `POST /api/tts/batch`，保证流式首块延迟不被离线批请求拖垮。
2. **最高 ROI 的真张量 batch**：
   - **V5 `cfm_step` CFG `B=2`（免费午餐）**：当 `cfg > 1e-5f` 时，[InferenceEngineV2.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Core/Core/InferenceEngineV2.cs#L1745-L1767) 的 `RunV5CfmInferenceStatic` 当前对同一个 `(x, t)` 顺序调用两次 `Step`（正/负条件），完全等长、共享 ~1.30 GB F32 / ~958 MB FP16 权重，合并为 `B=2` 可几乎白赚 **~1.5×–1.8×**。
   - **`gpt_step` Continuous Batching（整条链路最大瓶颈）**：M8 V5 短句 `gpt_step` 占 `530 / 1160 ms`（**45.7%**），长句占 **~60%+**。单步 `batch=1` 受限于 84 MB INT8 权重访存（~17 GB/s，GPU DML 历史实测慢 5.7×）；改为 `B=2/4/8` 共享 `Packed4` 权重 + 每请求独立 KV cache 槽位（`96 MiB/请求` @ `1024` 槽）后，预期总 token/s 吞吐可达 **1.8×–4.5×**，并有望重新激活 Vulkan `gpt_step`。
   - **`cfm_step` 跨请求变长批**（`[B*T, C]` 压平 GEMM + `WorkGroupID.z` attention/conv31）与 **`bert` `EncodeBatch`**（1.197 GB 权重、单句 `seq=32` 严重访存受限）。
3. **不应盲目张量 batch 的模块**：`vocoder`（`T=440` 已展开至 `211,200` 帧，M8 `72.1 ms` ≈ `3.97 TFLOPS` 已接近 F32 计算上限）与 `SoVITS decoder` 大帧长窗口、规则型 `G2P`、`v5_frontend` STFT、`vq_encoder`。

---

## 一、TTS 批处理的现实边界与逐阶段评估

### 1.1 请求级微批 vs 真张量 batching

| 维度 | 请求级并发 / 微批调度 | 压平式真张量 batching | 变长 Continuous Batching |
| :--- | :--- | :--- | :--- |
| 适用场景 | 服务端排队、流式优先、避免线程超订阅、显式 `/api/tts/batch` | 无跨样本耦合的 Linear/GEMM（`[B*T, C]`）、同形状 CFG `B=2` | 自回归 `gpt_step`（不同请求长度差 5×–10×、流式动态进/退槽） |
| 改动风险 | 低（不改算子数学） | 低–中（复用现有 GEMM，仅注意卷积/注意力不串样本） | 中–高（需 slot/paged KV 与每槽独立 `xLen/yLen/writeIdx`） |
| 对首块延迟影响 | 配合高/低优先级可做到近零退化 | 等长 `B=2` 无等待；跨请求需控制 `WaitMs=2–5ms` | 极低（每步 tick 动态拼入新请求，无需等整句结束） |

### 1.2 全管线逐阶段批处理价值评估

| 阶段 / 模块 | 典型输入形状（B=1） | 瓶颈类型 | 变长处理难度 | 推荐策略 | 收益等级 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `G2P` (`MixedLanguageG2P`) | 文本 10–120 字 | 规则/词典/状态机 CPU | — | 请求级并发 `Task`（注意共享词典只读） | 低（不需张量 batch） |
| `v5_frontend` (`SafetensorsV5Frontend`) | 32 kHz 音频 | 轻量 FFT + mel | 低 | 请求级并发，缓存参考态（`ReferenceState` 已做） | 低 |
| `vq_encoder` (`SafetensorsVqEncoder`) | SSL 帧 | 极轻 Conv1d + 码本 | 低 | 请求级并发 | 低 |
| `ssl` (`SafetensorsSslEncoder`, 377 MB) | 16 kHz 6s | CPU 中等计算，参考缓存可命中 | 中（Conv + Transformer） | 同参考命中 `ReferenceState` 缓存；冷参考按需压平 Linear | 低–中 |
| `bert` (`SafetensorsBertEncoder`, **1.197 GB**) | `seq=16..64` | **严重权重访存受限** | 低（Linear 压平 + 按样本 attn mask） | `EncodeBatch`（压平 `[sumT,1024]` + per-item attn） | **高** |
| `gpt_encoder` (`VulkanGptEncoder`, ~300 MB) | `L=32..220` | 小形状 launch + 权重读取 | 低（per-item causal/bi mask） | 按请求拼批或与 `gpt_step` 同槽 prefill | **中** |
| `gpt_step` (`SafetensorsGptStep`, **84 MB INT8**) | `T=1`, cache `1024` | **头号瓶颈，纯访存受限** | **高（需槽位独立 KV）** | **Continuous Batching**（CPU 共享权重先做；GPU `B>=4` 探针评估） | **极高** |
| `cfm_cond` (`VulkanV5CfmCondition`, ~30 MB) | `T=173..832` | 轻量 ConvNeXtV2（M8 仅 5 ms） | 低 | 低优先；可选 `WorkGroupID.z` 或仅批 Linear | 低 |
| **`cfm_step`** (`VulkanV5CfmStep`, **1.30 GB F32 / 958 MB FP16**) | `T=173..832` | **大权重带宽 + 中小 M 利用率低** | 中（`conv_pos k=31` 中间层防串） | **1) CFG `B=2` 合并；2) 跨请求 `sumT` 变长批**（并重评 FP16 CoopMat） | **极高** |
| `v5_encp` (`VulkanV5Encp`, ~180 MB) | `T=105..210, Tr=500` | M8 仅 `18.4–39.9 ms`（ref 缓存） | 中（Conformer/MRTE/WaveNet） | 先利用同图 `ref+todo` 双分支合并；跨请求次优 | 中 |
| `vocoder` (`VulkanV5Vocoder`, ~50 MB) | `440..832 → 211k..400k` 帧 | **大帧长已算力饱和** | 低（纯卷积），但显存陡增 | **默认不张量 batch**（仅短窗 `T<=160` 可试 `B=2`；主靠流水重叠） | 低（大帧负收益风险） |
| `SoVITS` (`VulkanSovits`, ~190 MB + CPU `sv` 84 MB) | `codes=32..256` | `enc_p` 中等；decoder 大帧饱和 | 中–高（flow + 滑窗 + 确定性噪声） | `enc_p`/Flow 可选批；decoder 保持单请求滑窗 | 低–中 |

### 1.3 算子改造与内存布局设计

1. **Batched GEMM（线性层）**：
   - Q/K/V/Out/FFN/`attn_norm`/`input_embed`/`proj_out` 均无跨样本依赖。
   - **变长 Ragged 策略（推荐）**：将 `B` 个请求沿行维拼成 **`[sumT, C]`**（记录 `offsets[B+1]`），直接调用现有 `gemm_f32` / `gemm_fp16_cm` / `conv1d_gemm_f32`（`k=1`）和 CPU `NativeBlas.SgemmPackedB` —— **零 padding 浪费、零新 GEMM kernel**！
   - 对 `fp16_io_f32` 混合精度（`gemm_fp16_cm`），仅需将总行数 `sumT` 向上补齐到 64 的倍数，而非每个样本各自补 64，显著减少尾块浪费。
2. **Batched Conv1d / ConvTranspose1d（严防跨样本串扰）**：
   - **方案 A（推荐，`gl_WorkGroupID.z = batchIdx`）**：针对 `cfm_grouped_conv31_f32`、`conv1d_gemm_f32`、`convt_gemm_f32`，增加 `batchOffsets[]`（或等长 `batchStride`）push constant，WG 的 `z` 维映射请求索引；完全零串扰、零中间清零开销。
   - **方案 B（仅等长或需要单张量拼帧时）**：样本之间插入 `(kernel - 1) * dilation` 零帧（如 `cfm_step` `conv_pos k=31` 需 30 零帧），**且必须在两层 Conv1d 之间再次清零填充区**（直接沿用 [PERFORMANCE_V2.md §6.5](file:///E:/RiderProjects/AstraTTS/docs/PERFORMANCE_V2.md) 中 `bias` 经第二层卷积污染尾部 ~15 帧的实测教训）。
3. **Batched Attention（Ragged Varlen）**：
   - 改造 `cfm_attention_f32` / `cfm_attention_q4_f32` / `encp_attention_*` / `gpt_attention_f32`：新增 `binding` 传入 `offsets[B+1]` 与 `lengths[B]`（或 `(qOffset, kOffset, tq, tk)` 元数据表），将 `gl_WorkGroupID.z` 映射 `(batchIdx)` 或用一维 tile 索引表查所属样本，避免长短句互拖 `O(T_max^2)`。
4. **`gpt_step` KV Cache 布局与量化核改造**：
   - 现状：[SafetensorsGptStep.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Inference/SafetensorsGptStep.cs#L26-L50) 为 caller-owned `[24, 1, 1024, 512]`（`CacheSeq=1024`，单请求 `24 × 1024 × 512 × 4B × 2 = 96 MiB`），已返回独立 `WriteIdx`（slot 语义），极利于改为 continuous batching！
   - **CPU 路径**：无需搬运/重构 KV cache！`StepBatch(ReadOnlySpan<GptStepSlot> slots)` 直接持有一个 `float[]` 指针数组（每请求独立 `[24, 1, 1024, 512]`，`WriteIdx` 各自维护）。改造 `QuantizedMatMul`（[SafetensorsGptStep.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Inference/SafetensorsGptStep.cs#L56-L65) 的 `Packed4` `[outDim/4][inDim/32][4][32]` 布局），内循环**一次加载 4 行 int8 权重，连续与 `B` 份 `uint8` 激活做 `vpmaddubsw+vpmaddwd`**（寄存器充足，AVX2 `ymm` 轻松容纳 `B=4`），严格保留 ORT 饱和语义与 top-50 零漂移！Attention 阶段按 `(slot, head)` 独立遍历各自 `writePos[b]`（天然无 padding 浪费）。
   - **GPU 路径（仅当 M0 探针证明 `B>=4` 反超 CPU 时启用）**：采用 **Paged KV Cache**（例如 `blockSize=32`，每页 `32 × 512 × 4B = 64 KiB/层`，总池 `[24, numBlocks, 32, 512]` × K/V），配合 `blockTable[maxBatch, 32]`（覆盖 `1024` 槽）避免为短句预留 96 MiB 连续显存，并支持动态进槽/释放。
5. **Vulkan 与 CPU 执行引擎底层约束**：
   - **Vulkan 全局单锁**：[VulkanContext.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Core/VulkanContext.cs#L15-L34) 仅创建 **1 个 `ComputeQueue` + 1 个 `CommandBuffer` + 1 个 `Fence` + 单锁 `SyncRoot`**。因此当前即便设置 `PoolCapacity > 1` 且 `ReuseMemory=true`，多个 `EngineLease` 进 GPU 仍是完全串行的！批处理必须在 `SyncRoot` 内**一次录完并提交整批**；后续阶段再评估双缓冲 CommandBuffer / 独立 Transfer 队列（[VulkanContext.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Core/VulkanContext.cs) 已有 `QueueFamily=2 Transfer ×2` 探测结果）重叠 H2D/D2H 与计算。
   - **Staging 复用安全**：M8 引入的 `VulkanStaging` 延迟回收机制（`_retired`）已修复录制期扩容 UAF，批处理合并上传时必须按整批总字节提前 `Begin(reserveUploadBytes, reserveDownloadBytes)`。
   - **CPU 线程超订阅**：`NativeBlas.SgemmPackedB` 默认可吃到 16 线程，[SafetensorsGptStep.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Inference/SafetensorsGptStep.cs#L54) 的 `StepWorkerPool` 默认 `DefaultStepThreads = 6`。多请求若各自开线程池会互相抢核并触发 L3/ring 抖动；批调度器将并发收敛为 **单批共享一个线程池**，反而提高缓存命中与核效率。

---

## 二、基于现有代码的瓶颈分析与 B=2/4/8 估算

### 2.1 当前 `batch=1` 的真实利用率短板

1. **V5 端到端（A770 F32，M8 实测）**：
   - 短句 4.28 s：总 `1160 ms`（RTF `0.271`），其中 **`gpt_step 530 ms/107`（45.7%）**、`cfm 255 ms/4`（22.0%）、`voc 94 ms/1`（8.1%）、`encp 49 ms/2`（4.2%）、`gpt_enc 13 ms`、`cond 5 ms`。
   - 长句 80 字（~20–21 s）：总 `3576 ms`（RTF `0.173`），V2 80 字：`6270 ms`（RTF `0.293`，`SoVITS 1283 ms/23`）。
   - 推论：即便声学图再快 2×，单请求延迟仍被 `gpt_step` 主导；而服务端高并发下，`gpt_step`（CPU 带宽瓶颈）与 `cfm_step`（GPU 1.3 GB 权重读取）是最先打满的墙。
2. **A770 `cfm_step` 小 T 吞吐低 & CFG 双倍权重流量**：
   - [VulkanV5CfmStep.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Models/VulkanV5CfmStep.cs#L227-L230) 标注实占显存：F32 **~1.30 GB**（554 MB `attn_norm` + 738 MB DiT + ~40 MB conv/io/`time_mlp`），FP16-mixed **~958 MB**（554 MB F32 `attn_norm` + 369 MB FP16 DiT + ~35 MB conv/io）。
   - M7/M8 实测：`T=173 / 632 / 832` F32 = `16.3 / 47.0 / 60.8 ms`；FP16 可选 = `12.5 / 26.3 / 32.6 ms`。`T=173` 较 `T=832` 帧数少 `4.8×`，耗时却仅少 `3.7×`（`32×64` 在 `173×1024×1024` 仅 ~5.09 TFLOPS，热态大形状 `gemm_f32` 为 `7.41–7.53 TFLOPS`）；`attn_norm`（`6144×1024`）22 层共 554 MB 权重每步仅乘 1 个 `timeEmb` 向量（`2.02→1.53 ms`），**批内不同样本若共用同一时间步 `t`，`attn_norm` 只需算一次！**（例如 CFG `B=2` 完全共用 `_mod` 和 `_timeEmb`，零重复读取 554 MB！）
   - *注*：FP16 CoopMat（M1 实测 ~24–33 TFLOPS，M6/M7 `T=632` `26.3 ms`）在 `B=1` 收益已被通用 F32 追近，但当批合并使 `sumT` 增至 `1264..5056` 时，**CoopMat 计算吞吐优势（~3–4× vs F32）会重新显著拉开差距**！
3. **`bert` 与 `gpt_encoder` 小 M**：
   - `bert`（1.197 GB 权重，`seq=32`）纯 CPU 约 `88.7 ms`，每层 `QKV/FFN` 读数 10 MB 却只乘 32 行，典型带宽瓶颈。
   - `gpt_encoder`（~300 MB，GPU `L=32` `6.1 ms` vs `L=141` `10.8 ms` vs `L=220` `13.7 ms`），`L` 增长 `6.9×` 耗时仅增 `2.2×`，说明 `L=32` 一大半时间在固定开销与小形状访存。
4. **`vocoder` 已高饱和**：
   - `T=440`（`286 GFLOP` / `72.1 ms` ≈ **`3.97 TFLOPS`**），`T=832`（`127.4 ms`，线性缩放 `1.77×` vs `1.89×` 帧数），说明已吃满 A770 F32 卷积管线。

### 2.2 精确显存 / 内存成本基数（直接取自源码）

| 模块 | 权重显存/内存（共享 1 份） | Workspace 公式 / 单请求成本 | `B=2` 增量 | `B=4` 增量 | `B=8` 增量 |
| :--- | ---: | :--- | ---: | ---: | ---: |
| V5 `cfm_step` (F32) | ~1.30 GB（Arena `1400 MiB`） | [VulkanV5CfmStep.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Models/VulkanV5CfmStep.cs#L298-L322)：`58,544 B/帧` ≈ `35.3 MiB @632f` | +35 MiB | +106 MiB | **+247 MiB** |
| V5 `cfm_step` (FP16 可选) | ~958 MB（Arena `1024 MiB`） | `+6,144 B/帧` → `~39.0 MiB @632f` | +39 MiB | +117 MiB | **+273 MiB** |
| V5 `cfm_cond` | Arena `64 MiB` | 小（<10 MiB @632f） | ~+10 MiB | ~+30 MiB | ~+70 MiB |
| V5 `vocoder` | Arena `96 MiB` | ~110 MiB @440f / ~246 MiB @1000f | +110~246 MiB | +330~738 MiB | **+0.75~1.7 GiB** |
| V5 `v5_encp` | Arena `256 MiB` | 中等（估算 ~40–80 MiB） | ~+60 MiB | ~+180 MiB | ~+420 MiB |
| `gpt_encoder` | Arena `384 MiB` | 紧凑 `[24,L,512]`（<30 MiB @220f） | ~+25 MiB | ~+75 MiB | ~+175 MiB |
| `SoVITS` | Arena `320 MiB` + CPU `sv` 84 MB | 解码大帧长接近 vocoder（估算 ~80–160 MiB） | ~+120 MiB | ~+360 MiB | ~+840 MiB |
| **`gpt_step` KV Cache** | CPU INT8 `84 MB` / FP32 `306 MB` | **`96 MiB/请求`**（`[24,1,1024,512]` × K/V） | **+96 MiB** | **+288 MiB** | **+672 MiB** |
| `bert` (CPU) | `1.197 GB` | 小（<32 MiB @64f） | ~+16 MiB | ~+48 MiB | ~+112 MiB |

> **关键发现**：在 A770 **`15.88 GiB`** 显存下，V5 全套 Vulkan F32 权重仅 **~2.1 GB**，`B=8` `cfm_step` workspace 仅 **~282 MiB**（远低于 16 GB，非常宽松！）；真正容易爆显存的是 **1) `vocoder` / `SoVITS decoder` 高帧数 `B=8` workspace** 和 **2) 多模型池（`TtsModelPoolRouter`）未设 `ReuseMemory` 或同时加载过多模型**。

### 2.3 B=2 / 4 / 8 吞吐加速比估算（每样本等效成本下降倍数，**估算**）

| 模块（平台） | 基准 `B=1` | `B=2` 吞吐加速（估算） | `B=4` 吞吐加速（估算） | `B=8` 吞吐加速（估算） | 主要限制因素 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `cfm_step` F32（A770, `T=173`） | `16.3 ms` | **1.5–1.8×** | **2.1–2.8×** | **2.6–3.6×** | `B<=4` 摊薄权重/`attn_norm`/launch，`B=8` 转算力受限 |
| `cfm_step` F32（A770, `T=632`） | `47.0 ms` | **1.25–1.5×**（CFG 同 `t` 更高） | **1.4–1.8×** | **1.5–2.0×** | 通用 F32 `gemm_f32` ~7.5 TF 计算天花板 |
| `cfm_step` FP16（A770, `T=632`） | `26.3 ms` | **1.5–1.8×** | **2.2–2.9×** | **2.8–3.8×** | CoopMat XMX 峰值远高于 F32，大 M 吃满算力 |
| `cfm_step` CFG（A770, `cfg>0`, 同 `t`） | `2×Step` | **1.55–1.85×**（仅单次 `B=2`） | — | — | 完全共用 554 MB `attn_norm` + 权重只读 1 遍 |
| `gpt_step` INT8（E5-2696v3 CPU） | `~4.4–4.9 ms/步` | **1.6–1.9×** | **2.5–3.4×** | **3.5–5.0×** | 权重 84 MB 共享读取；注意 `validLen>512` 时 KV 读比例上升 |
| `gpt_step` F32/FP16（A770，**待验证**） | 历史 DML 慢 5.7× | 0.6–1.2×（不划算） | **1.5–3.0×** | **2.5–5.5×** | 仅 `B>=4..8` 可掩盖每步 24 层 kernel launch 与 fence |
| `bert`（E5-2696v3 CPU, `seq=32`） | `~88.7 ms` | **1.6–1.9×** | **2.4–3.2×** | **3.0–4.2×** | 1.197 GB 权重摊薄，达 Haswell AVX2 计算瓶颈 |
| `gpt_encoder`（A770, `L=32..141`） | `6.1–10.8 ms` | **1.4–1.7×** | **1.8–2.5×** | **2.2–3.2×** | launch/staging 摊薄 + `L` 增大提升 GEMM 效率 |
| `vocoder`（A770, `T=440`） | `72.1 ms` | **1.0–1.1×** | **1.0–1.05×** | **≤1.0×** | 已接近算力上限，且 workspace 线性膨胀 |

> **关键洞察**：在 V5 全链路中，**`gpt_step` CPU INT8 `B=4/8` + `cfm_step`（CFG `B=2` 与 FP16/F32 跨请求 batch）** 叠加，理论上可在不劣化单句实时性的前提下，把整机吞吐从 ~3.7× 实时（`RTF 0.27`）推升至 **~10–15× 实时**（**估算**，具体以第 5 节实验实测为准）。

---

## 三、API 与服务端调度器设计

### 3.1 端点兼容性与显式 Batch API

1. **现有端点保持 100% 向后兼容**：
   - `POST /v1/audio/speech`（[OpenAIAudioController.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Web/Controllers/OpenAIAudioController.cs#L76)）：无破坏性改动；接入透明微批（默认关闭 `BatchEnabled: false`，开启后空载零延迟直通）。
     - *附带瓶颈提示*：该端点目前将结果重采样到 24 kHz，且 `mp3/opus/aac/flac` 会逐请求拉起外部 `ffmpeg` 子进程（[OpenAIAudioController.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Web/Controllers/OpenAIAudioController.cs#L244-L296)）；高并发批量压测时应限流 `ffmpeg` 并发度或推荐使用 `wav`/`pcm` 或异步编码池，避免 `ffmpeg` 反客为主。
   - `POST /api/tts/predict`：同上，接入透明微批。
   - `GET /api/tts/predict-stream`、`POST /api/tts/stream/create`、`GET /api/tts/stream/{id}`（[TtsController.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Web/Controllers/TtsController.cs)）：保持流式契约不变；**流式首块 SLA 优先**，不被非流式微批聚合窗口阻塞。
2. **新增显式 Batch API（建议与透明微批共存）**：
   - `POST /api/tts/batch`（及 SDK `AstraTtsSdk.PredictBatchAsync`）：一次接收 `items: [{ id, text, avatarId, referenceId, speed, sampleSteps, cfgRate, ... }]`（建议上限 64 条/请求）。
   - 返回模式：`format=ndjson`（流式，单条完成即推，内存友好且首条快）或 `zip`/`json`（聚合返回，适合离线配音/有声书）。
   - 显式 API 的优势：客户端天然给出完整 batch，**无需等待 `BatchWaitMs` 聚合窗**，调度器可按 `(modelId, sampleSteps, cfgRate, 长度)` 做最优打包。
   - 两者底层**共用同一个 `ModelBatchScheduler`**。

### 3.2 调度器拓扑：Per-Model Batch Pool（非全局混批）

```
HTTP / OpenAI / Batch API / CLI
              │
     TtsModelPoolRouter  (按 v2:<modelId> / v1:<modelId> 隔离)
              │
    ┌─────────┴──────────┐
    ▼                    ▼
PoolSlot (V5, 48k)   PoolSlot (v2ProPlus, 32k)
├─ G2P/Frontend 并发池（受 PoolCapacity 约束）
├─ SharedModelResources（ReuseMemory=true）
│   ├─ ModelBatchScheduler (High: 流式 / Normal: 非流式+Batch)
│   ├─ GptStepBatcher     (continuous batching, CPU 共享权重 + 每槽 KV)
│   ├─ BertBatcher        (动态拼批, maxTokens 预算)
│   └─ CfmBatcher         (按 cfg/t/frame-budget 聚合, 走 Vulkan SyncRoot)
└─ 全局 GpuAdmissionGate（跨模型池显存预算与防 OOM 协调）
```

- **为何必须 per-model**：不同 `models_v2/<id>` 权重、采样率（32k vs 48k）与架构（V5 vs v2ProPlus）不同，无法合并进同一个张量。
- **跨池协同**：当 V5 池与 v2ProPlus 池同时活跃并共用同一块 A770 时，由轻量的全局 `GpuAdmissionGate`（公平轮询 + 估算 VRAM 预算）防止两个池同时发起最大批引发 OOM 或长尾抖动。

### 3.3 队列限制、超时、取消、公平性与防抖动策略

- **动态聚合窗口（零空载税）**：
  - 队列深度为 0 且执行器空闲时 **立即发射（0 ms 等待）**。
  - 有并发积压时：流式 `High` 队列 `BatchWaitStreamMs = 1–3 ms`（不劣化 TTFT），非流式 `Normal` 队列 `BatchWaitMs = 10–25 ms`；一旦达到 `MaxBatchSize` 或 `MaxBatchTokens/Frames` 预算立即触发。
  - **高优先级抢占/配额**：每调度 1 批时优先填满 `High` 队列，仅用剩余槽位顺带打包 `Normal` 队列（或设 `MaxConsecutiveHighBatches = 4` 防低优先级饿死）。
- **基于 Budget 而非固定 `B`**：
  - `cfm_step` 用 `MaxBatchFrames`（如 F32 `1536–2048` 帧、FP16 `2560–3200` 帧），避免 `8 × 832 = 6656` 帧导致单批延迟暴涨至 ~400 ms 并拖垮同批短句 TTFT。
  - `gpt_step` 按 `MaxBatchSlots`（默认 `4` 或 `8`）与 `ActiveKvMemoryBudget`。
- **公平性与防队头阻塞**：
  - 按 `avatarId`（或 API key / tenant）做 **DRR（Deficit Round Robin）** 出队，防止单个大 `/api/tts/batch` 占满槽位。
  - `cfm_step` 按长度桶或相近帧数排序聚批（减少 attention 与 `WorkGroupID.z` 尾部空转）。
  - `gpt_step` 的 `sampling`（`TopK` / `Temperature` / EOS）按槽独立处理，**完成即出槽并立即补入新请求**。
- **队列限制、超时与取消**：
  - `MaxQueueDepth`（如 `64`）超过时直接快速失败：**HTTP `429 Too Many Requests`** + `Retry-After`。
  - `QueueTimeoutMs`（如 `10–30 s`）超时返回 **HTTP `503 Service Unavailable`**。
  - 链接 `HttpContext.RequestAborted`：出队前取消**直接丢弃零算力消耗**；入批执行中取消则仅将该槽标记 `cancelled`（不连累同批其他请求，返回后不进入下一步/释放 KV 槽）。
  - **单槽异常隔离**：校验失败（`TtsValidationException`）在前端入队前拦回 400；批内单槽数值异常（如 NaN）不崩溃其他请求。
- **推荐新增配置项（全部默认向后兼容，不开启时零行为变化）**：
  - `BatchEnabled`（默认 `false`）、`BatchMaxSize`（默认 `4`）、`BatchMaxFrames`（默认 `1536`）、`BatchWaitMs`（默认 `10`）、`BatchWaitStreamMs`（默认 `2`）、`BatchMaxQueueDepth`（默认 `64`）、`BatchQueueTimeoutMs`（默认 `15000`）、`BatchCfmCfg`（默认 `true`，仅 `cfg > 0` 生效）、`GlobalGpuMemoryBudgetMb`。

---

## 四、分阶段实施计划（M0 → M3）、风险与回滚

### M0：基准与探针（2–3 天，零生产改动）
- 在 `test_outputs/` 下构建 scratch 基准，实测：
  1. `cfm_step` `B=1/2/4/8`（`[B*T, C]` 压平代理 + `T=173/632`）在 Vulkan F32 与 FP16-mixed 下的 ms/样本 与 VRAM。
  2. `gpt_step` INT8 `B=1/2/4/8`（CPU 共享 `Packed4` 权重微基准）及 Vulkan F32/FP16 `B=1/2/4/8/16` 对比。
  3. `bert` `B=1/2/4/8`、`vocoder`/`SoVITS` 并发/批扩展性、`PoolCapacity=2/4` 下当前 `SyncRoot` 与 CPU 线程池争用基线。
- **产出**：决定 M3 是否立项 Vulkan `gpt_step` 与 `cfm_step` FP16 批加速的量化依据。

### M1：低风险算子与请求内批处理（1–2 周）
- **M1a（V5 `cfm_step` CFG `B=2`）**：新增可选 `StepPair(x, t, statCond, negCond)` 接口（保留旧 `Step` 签名），在 `VulkanV5CfmStep` / `SafetensorsV5CfmStep` 内部将两次同 `(x, t)` 调用合并：`attn_norm` 只算 1 次、Linear 用 `M=2*T`、attention/conv31 用 `gl_WorkGroupID.z = 0/1`。仅 `cfg > 1e-5f` 生效；`cfg == 0` 路径零开销。
- **M1b（CPU `gpt_step` + `bert` 批算子）**：
  - `SafetensorsGptStep` 新增 `StepBatch(slots)`（共享 `Packed4` 权重、每槽独立 KV cache + `WriteIdx`，`Step` 单槽路径保留并复用同套权重）。
  - `SafetensorsBertEncoder` 新增 `EncodeBatch`（压平 `[sumT, 1024]` + per-item attention）。
- **M1c（Vulkan 并发与资源安全治理）**：把 per-module batcher 挂入 `SharedModelResources`（而非每租约争抢 `VulkanContext.SyncRoot`）；确保 `VulkanStaging` 按整批字节预留。

### M2：服务端调度器与 Batch API（1–2 周）
- 在 `TtsModelPoolRouter.PoolSlot` 接入 `ModelBatchScheduler`（高/低双优先级、DRR、frame/slot budget、429/503、取消与隔离、可观测性指标：`queue_depth`, `batch_size_hist`, `wait_ms`, `gpu_util_ms`, `cancelled_before_run`）。
- 上线 `POST /api/tts/batch` 与 `AstraTtsSdk.PredictBatchAsync`；`OpenAIAudioController` 与 `TtsController` 接入可选透明微批（feature flag `BatchEnabled` 默认 `false`）。
- `InferStream` 接入 `GptStepBatcher`（continuous batching），实现多路流式在单一 `StepWorkerPool` 上并发推进。

### M3：跨请求真张量 Batching 与深度优化（2–4 周，数据驱动）
- 按 M0 结论推进：`VulkanV5CfmStep.StepBatch`（变长 Ragged `offsets[]` + `WorkGroupID.z`；若 FP16 CoopMat 在 `sumT >= 1264` 领先 F32 ≥ 2.5×，再评估为 batch 路径单独启用 `fp16_io_f32`）。
- 若 M0 验证 Vulkan `gpt_step` 在 `B>=4..8` 反超 CPU INT8，则新增 `VulkanGptStep` + Paged KV Cache（否则长期维持 CPU INT8 `StepBatch` + A770 专跑声学模型，天然实现 **CPU AR 与 GPU 声学零争用异构流水线！**）。
- 可选：`v5_encp` / `SoVITS enc_p` 变长批、Vulkan 双缓冲 CommandBuffer + Transfer 队列重叠、`ffmpeg` 编码池限流/托管 MP3 替代调研。

### 主要风险与回滚方案

| 风险 | 影响 | 缓解与回滚 |
| :--- | :--- | :--- |
| 批内数值漂移（尤其 FP16 / 饱和 INT8） | 音频破音或 CER 上升 | 严格 parity 门禁（F32 `rel<2e-5`、FP16 `rel<2e-4`、`gpt_step` topk 50/50）；`BatchCfmCfg` / `VulkanPrecision` 独立开关一键回退 |
| `conv_pos k=31` 或 conv1d 跨样本泄漏 | 句首/句尾爆音 | 优先用 `gl_WorkGroupID.z` 物理隔离；若拼帧必做两层间二次清零；单测验证“批结果 vs 逐条结果”一致 |
| 并发下显存 OOM / `VulkanStaging` UAF | `ErrorDeviceLost` | 全局 `GpuAdmissionGate` + `MaxBatchFrames`；沿用 `_retired` 延迟回收；超限自动拆批降级为 `B=1` |
| 透明微批拖慢单用户首块延迟 | 流式 TTFT 退化 | 空载 `0 ms` 直通；`High/Normal` 双队列隔离；`BatchEnabled=false` 随时回退 |
| CPU 线程池超订阅（`StepWorkerPool` × `NativeBlas`） | 吞吐反降、长尾抖动 | 批调度收敛为单池执行；限制 `NativeBlas` 与 `StepWorkerPool` 核分配并允许绑核隔离 |
| OpenAI `ffmpeg` 并发成为新瓶颈 | 服务端 CPU 打满 | 限制 `ffmpeg` 并发信号量或提供 `wav`/`pcm` 无转码直出提示 |

---

## 五、下一步具体实验、预期指标与验收标准

| 实验（建议置于 `test_outputs/agy_batch_m0/`） | 输入配置 | 核心测量指标 | 预期指标 / Go-No-Go 阈值 |
| :--- | :--- | :--- | :--- |
| 1. `cfm_batch_bench` | `T=173/632`, `B=1/2/4/8`, F32 & FP16-mixed，压平 `[B*T,C]` 代理 + 单 `t` CFG `B=2` | GPU timestamp ms/样本、TFLOPS、VRAM 增量 | **Go**: CFG `B=2` 相对 `2×B=1` 提速 **≥1.5×**；`T=173 B=4` ≥2.0×；FP16 `B=4 @632` ≥2.2×；parity F32 `rel<2e-5` / FP16 `rel<2e-4` |
| 2. `gpt_step_batch_bench` | CPU INT8 `B=1/2/4/8`（`validLen=128/512/900`）+ Vulkan F32/FP16 `B=1/2/4/8/16` | step ms/样本、总 tok/s、CPU 占用、内存带宽 | **Go (CPU)**: `B=4` 总 tok/s ≥ **2.5×** 且 topk **50/50**、KV maxabs 不退化；**Go (GPU 立项)**: `B=8` 总 tok/s 反超 CPU `B=8` **≥1.3×**，否则坚持 CPU INT8 |
| 3. `bert_batch_bench` | CPU `seq=32/64`, `B=1/2/4/8` | ms/样本、总句/s、`hidden_states` maxabs | **Go**: `B=4` ≥ **2.2×** 且 maxabs `<=1e-4` |
| 4. `voc_sovits_batch_probe` | A770 `vocoder T=160/440`, `SoVITS codes=32/128`, `B=1/2/4` | ms/样本、VRAM 峰值 | 预期 `T=440` 加速 **<1.15×**（确认放弃大帧张量 batch）；短窗若 ≥1.4× 再记录备选 |
| 5. `pool_contention_bench` | 现代码 `PoolCapacity=1/2/4`，`ReuseMemory=true`，V5 Vulkan F32 并发 4/8 路 | 吞吐（音频秒/秒）、TTFT P50/P95、CPU 负载 | 量化现状 `SyncRoot` 串行与 `StepWorkerPool` 抢核损失，作为 M2 对比基线 |
| 6. `e2e_batch_sim`（M2 验收） | 4/8/16 路并发，混合 4s 短句与 20s 长句（80 字），流式 + 非流式 + 取消混合 | 吞吐（音频秒/秒）、流式 P50/P95 TTFT、429/503 行为、VRAM 峰值、ASR CER | **验收**: 8 路并发下吞吐 ≥ **2.0×–3.0×** 基线、流式 P95 TTFT 劣化 **≤15%**、全量取消零泄漏/零崩溃、ASR **CER = 0.000**、`ASTRATTS_VK_VALIDATION=1` **0 Validation Error**、既有单测全部通过 |

---

## 关键源码参考索引
- 请求路由与池：[TtsModelPoolRouter.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Core/Core/TtsModelPoolRouter.cs)、[TtsEnginePool.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Core/Core/TtsEnginePool.cs)、[AstraTtsSdk.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Core/Core/AstraTtsSdk.cs)
- 服务端控制器：[OpenAIAudioController.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Web/Controllers/OpenAIAudioController.cs)、[TtsController.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Web/Controllers/TtsController.cs)、[StreamSessionManager.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Web/Services/StreamSessionManager.cs)
- V5 CFG 与流式调度：[InferenceEngineV2.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Core/Core/InferenceEngineV2.cs#L1468-L1767)、[InferenceEngineV2.V5Streaming.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Core/Core/InferenceEngineV2.V5Streaming.cs)
- Vulkan 上下文与模型：[VulkanContext.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Core/VulkanContext.cs)、[VulkanRuntime.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Core/VulkanRuntime.cs)、[VulkanV5CfmStep.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Models/VulkanV5CfmStep.cs)、[VulkanV5Vocoder.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Models/VulkanV5Vocoder.cs)、[VulkanV5Encp.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Models/VulkanV5Encp.cs)、[VulkanGptEncoder.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Models/VulkanGptEncoder.cs)、[VulkanSovits.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Vulkan/Models/VulkanSovits.cs)
- CPU 原生实现与线程池：[SafetensorsGptStep.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Inference/SafetensorsGptStep.cs)、[SafetensorsBertEncoder.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Inference/SafetensorsBertEncoder.cs)、[SafetensorsV5CfmStep.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Inference/SafetensorsV5CfmStep.cs)、[NativeBlas.cs](file:///E:/RiderProjects/AstraTTS/AstraTTS.Inference/NativeBlas.cs)


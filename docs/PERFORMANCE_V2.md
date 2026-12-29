# V2 引擎性能优化

面向 `AstraTTS.Core` 的 V2 引擎（v2ProPlus / v5turbo / v5dev）。本文记录
**测量方法、三条优化线的结论、以及为什么某些看起来很美的方案被否掉**。

测量机：Intel **Xeon E5-2696 v3 @ 2.30 GHz**（Haswell，18 逻辑核，**无 AVX-512 / 无 VNNI**），
Windows，.NET 10 Release 构建，onnxruntime **1.31.1**（C#，默认构建）/ 1.26（Python 侧工具）；
GPU 为 Intel Arc A770（见 §6 DirectML 实测）。

---

## 0. 一句话结论

| 阶段 | v5turbo RTF | v2ProPlus RTF |
| :--- | ---: | ---: |
| 优化前 | 2.94（13.9 s / 4.7 s 音频） | — |
| + KV Cache 零拷贝 | 1.92 | 1.28 |
| + KV Cache 缩容到 512 | 1.54 | **0.90** |
| + 图优化（默认 ALL） | **1.49** | — |

累计：v5turbo **1.97×**（2.94 → 1.49），v2ProPlus 从 1.28 → **0.90（快于实时）**。
两者都保持 ASR 内容 CER = 0.000。

三条线的处置：

1. **ONNX 图优化**：`GraphOptimizationLevel` 默认改为 `ORT_ENABLE_ALL`，
   并加了“逐会话失败回退到 BASIC”的保护（上游模板里的 `gpt_step` 在 ALL 下装不起来）。
2. **INT8 量化**：**在本机全面否决**——加速 ≤10%，而波形/速度场误差达 40%~165%。
   工具保留（`tools/quantize_onnx_dynamic.py`），在 VNNI/AMX 机器上值得重测。
3. **推理管线**：最大的两块都在这——**KV Cache 零拷贝**（-32% 总耗时）与
   **KV Cache 缩容**（自回归每步 -37%）。

第三轮（§6）把底层换到 **onnxruntime 1.31.1**、给 `gpt_step` 单独限线程，
并实测判决了 DirectML：**单图快 17~20 倍，但每个新形状首次要编译 9~53 秒**，
所以在“每句长度都不同”的在线合成里反而更慢。同时复核了三张主图的 roofline，
确认 CPU 侧已经没多少余量（cfm ≈550 GFLOPS、vocoder ≈398 GFLOPS、自回归 17 GB/s）。

第四轮（§6.8）把那两个“更慢/更慢”反过来用：**定长桶 + 一句一个形状**把 DirectML 的编译代价降下来，
再加上**流式异步重叠**、**gpt_step 动态 INT8**、**只回新帧的 slot 图（引擎自持 KV cache，`OrtIoBinding` 零拷贝）**
与**逐图自旋**，端到端从 RTF 1.56（串行）降到 **0.96**（短句）/ **0.70**（10.5 s 长句），ASR CER 均 0.000。

---

## 1. 怎么测

引擎内置了分阶段计时（`InferenceStats`），CLI 加了 `--bench`：

```powershell
dotnet build AstraTTS.sln -c Release
dotnet run --project AstraTTS.CLI -c Release --no-build -- `
  -c config.v5.yaml --bench 3 -- "今天天气很不错，我们一起去公园散步吧。"
```

输出（每轮都会打印，含 1 次 warmup）：

```text
[run 1] wall= 6935ms tokens= 117 audio=4.68s RTF=1.482
  total              6935.6 ms   100.0%  audio=4.68s RTF=1.482
  frontend             89.1 ms    1.3%  (G2P + BERT)
  gpt_step            3132.4 ms   45.2%  117 steps, 26.77 ms/step
  encp                182.6 ms    2.6%  1 calls
  cfm_step            2736.1 ms   39.5%  4 calls
  vocoder              600.3 ms    8.7%  1 calls
```

子图级对比用纯 ONNX 工具（不经过 C#，迭代快）：

```powershell
python tools\bench_onnx_graph.py --graph cfm_step `
  --models <dirA> --models <dirB> --frames 860 --opt 1 2
```

```powershell
# 线程数 / spin 对子图的影响（本机结论：0=交给 ORT 最优，spin 反而变慢）
python tools\bench_onnx_threads.py
```

> 注意：本机测量噪声约 ±5%，表中结论都来自同一轮内的相对比较。

**优化前的分解**（v5turbo，RTF 2.94）：

| 阶段 | 耗时 | 占比 |
| :--- | ---: | ---: |
| `gpt_step`（自回归 120 步） | 5226 ms | 37.7% |
| `kv_update`（**纯 memcpy**） | 4482 ms | 32.3% |
| `cfm_step`（4 步 Euler） | 2919 ms | 21.0% |
| `vocoder` | 627 ms | 4.5% |
| `encp` + `frontend` | 374 ms | 2.7% |

**KV Cache 是第一位的问题**：`gpt_step` 每步把 `[24,1,2000,512]` 的 cache（98 MB × K/V）
读一遍、写一遍，旧实现还要再 `Clone()` 一遍——单步约 590 MB 内存搬运。

---

## 2. 管线优化（收益最大）

### 2.1 KV Cache 零拷贝接管（-32%）

上游导出的图每步都输出 `k_cache_new` / `v_cache_new`（完整 cache）。
旧实现用 `Tensor.Clone()` 复制，38 ms/步。改为**把本轮输出的 OrtValue 直接当下一轮输入**
（`NamedOnnxValue.Name` 是可写的，改回 `k_cache` / `v_cache` 即可），
内存所有权靠持有上一轮的 results 集合维持，只在其被消费后才释放：

```csharp
var stepResults = RunGptStepTimed(stepInputs);
gptKvCache.Advance(stepResults);   // 内部：改绑名字 + 延迟释放上一轮
```

效果：`kv_update` 4482 ms → **0 ms**。

### 2.2 KV Cache 缩容（自回归 -37%）

`gpt_step.onnx` 把 cache 长度写死为 2000（`export_options.max_len`），
但单句根本用不到——参考 105 token + 目标 ~120 token，512 足够（≈16 s 语音）。

`tools/shrink_gpt_kv.py` 只改图里 4 处 shape 声明（`k_cache`/`v_cache` 及其 `_new`），
**不碰任何权重/算子**，并自带数值验证（回灌 200 步，已写入区域 maxabs = 0）：

```powershell
python tools\shrink_gpt_kv.py --models resources\models_v2\v5turbo `
    --out test_models\_v5_kv512 --cache-len 512
```

引擎侧配套：

* `GPT_KV_Cache.TrimCache()`：encoder 仍按 2000 输出，构造 cache 时按声明长度裁掉多余帧；
* `GetMaxArSteps()`：自回归步数上限 = `cache_len - 参考 token - 8`，容量不够时**直接报错**
  而不是越界写；命中上限会打印截断警告。

| cache | 单步耗时 | 说明 |
| ---: | ---: | :--- |
| 2000（默认） | 42.7 ms | |
| 512 | **26.7 ms** | 推荐，≈16 s 语音余量 |
| 256 | ~19 ms | 仅适合短句 |

### 2.3 其它管线结论

* **线程数**：`IntraOpNumThreads=0`（交给 ORT）已是最优。
  实测 cfm_step：4 线程 1390 ms / 8 线程 885 ms / 12 线程 766 ms / 18 线程 **656 ms**。
* **`session.intra_op.allow_spinning`**：本机开启反而更慢（cfm_step 661 → 766 ms），
  默认保持关闭（macOS 仍开）。可用 `IntraOpAllowSpinning` 配。
* **echo 掉的分块策略**：v5 的 CFM 每次要对 `参考帧 + 目标块` 做整段注意力，
  参考 420 帧 + 目标 440 帧 = 860 帧 ≈ 4 步 Euler × 690 ms。缩短参考上下文能线性降本，
  但会改变音色相似度，属于质量权衡，不做默认。

---

## 3. ONNX 图优化

`GraphOptimizationLevel` 从“固定 1”改为**留空即 `ORT_ENABLE_ALL`**，
同时保留 0/1/2 显式覆盖，并新增 **逐会话失败回退**：

```csharp
InferenceSession LoadSession(string path, string tag)
{
    try { return new InferenceSession(path, options); }
    catch (Exception ex) { /* 打印告警 */ return new InferenceSession(path, basicOptions); }
}
```

原因：`gpt_step.onnx`（来自上游模板）含 `Constant` 节点，在 ORT 1.23 的
`ORT_ENABLE_ALL` 形状推断下会报
`Cannot parse data from external tensors ... /Constant_1_output_0` 而**装不起来**。
回退机制让它继续用 BASIC，其余会话仍享受 ALL。

实测（同一轮内相对比较）：

| 子图 | opt=1 (BASIC) | opt=2 (ALL) | 变化 |
| :--- | ---: | ---: | ---: |
| `vocoder_48k` (450 帧) | 836.9 ms | **690.7 ms** | −17% |
| `v5_encp` (110 帧) | 148.6 ms | **136.2 ms** | −8% |
| `cfm_step` (860 帧) | 788.3 ms | **753.3 ms** | −4% |
| `cfm_step` (860 帧, opt=0) | — | 856.8 ms | 对照 |

> fp16 权重存储仍要求 `GraphOptimizationLevel >= 1`（靠常量折叠吃掉 `Cast`），
> 引擎在检测到 0 时会告警。

---

## 4. INT8 量化：实测否决

工具：`tools/quantize_onnx_dynamic.py`（`quantize_dynamic`，per-channel，`QInt8`）。
比较都在 `ORT_ENABLE_BASIC` 下、固定输入、取 5 次中位数。

| 子图 | fp32 | int8 | 速度 | 数值误差 |
| :--- | ---: | ---: | :--- | :--- |
| `cfm_step` (860 帧) | 722 ms | 720 ms | **≈0%** | rel **4.0e-1** |
| `vocoder_48k` (440 帧) | 690 ms | **16786 ms** | **24× 慢** | rel 1.66（全毁） |
| `v5_encp` (220 帧) | 222 ms | **1594 ms** | **7× 慢** | rel 1.13（全毁） |

三点判断：

1. **本机没有 VNNI**（Haswell），`MatMulInteger` 相对 fp32 AVX 最多 1.2×，
   而动态量化的每算子 scale 开销把它吃掉了；
2. **Conv 的动态量化在 ORT 上是灾难**（`ConvInteger` 走了慢路径），声码器 24× 变慢；
3. **条件流匹配对速度场误差极敏感**：单步 rel 0.4，4 步 Euler 之后必然出废音。

因此**不把 int8 作为默认或推荐路径**。若将来在 VNNI/AMX 机器上重试，建议：

* 走 **QDQ + 静态校准**（用真实 mel 做校准集），而不是 dynamic；
* 只量化 MLP 的 `MatMul`，**排除注意力 QK/PV**（`nodes_to_exclude`）；
* 用 ASR CER + ODE 轨迹误差双重门禁，而不是只看单步 maxabs。

---

## 5. 复现实验

```powershell
# 1) 基线（任意一侧都可）
dotnet run --project AstraTTS.CLI -c Release --no-build -- -c config.v5.yaml --bench 3 -- "<文本>"

# 2) KV Cache 缩容（产出新模型目录，不改原目录）
python tools\shrink_gpt_kv.py --models resources\models_v2\v5turbo `
    --out resources\models_v2\v5kv512 --cache-len 512

# 3) 子图级对比（图优化 / 精度）
python tools\bench_onnx_graph.py --graph cfm_step `
    --models resources\models_v2\v5turbo --frames 860 --opt 0 1 2

# 4) 量化实验
python tools\quantize_onnx_dynamic.py --src <fp32 目录> --dst <输出目录> --graphs cfm_step
```

验收（每次改动后都应跑）：

```powershell
# 单元/数值测试
dotnet test AstraTTS.Tests -c Release
# 内容正确性（ASR CER 必须为 0）
python tools\verify_asr.py --audio test_outputs\x.wav --text "<文本>"
```

---

## 6. 第三轮：ORT 升级、逐图线程、以及 DirectML 的实测判决

### 6.1 ONNX Runtime 1.23 → 1.31.1

同一台机、同一模型（v5kv512）、同一句、三次取中位数：

| ORT 版本 | gpt_step | cfm_step（T≈880） | vocoder（440 帧） | 备注 |
| :--- | ---: | ---: | ---: | :--- |
| 1.23.0（原） | 26.8–27.0 ms/step | 684–688 ms/call | 576–691 ms | `gpt_step` 在 `ORT_ENABLE_ALL` 下装不起来，回退 BASIC |
| 1.24.4 | 26.3–27.0 | **772–834（+17%）** | 586–612 | 能拿到 DirectML 的最高版本 |
| **1.31.1（现在默认）** | 27.3 | 709–747（持平） | **443–537（−25%）** | `gpt_step` 在 ALL 下正常，不再回退 |

结论：**1.24.4 是明确的退步**（cfm 慢 17%），1.31.1 在声码器上明显更快、
`gpt_step` 的 `Split` 形状推断 bug 也被上游修掉了，模型加载 14.7 s → **7.5 s**。
整体 RTF 变化不大（cfm 占 44% 且持平），但 vocoder 单项 −25%。

> 版本用 MSBuild 属性控制（`AstraTTS.Core.csproj`）：
> 默认 `OrtVersion=1.31.1`；`-p:OrtDirectML=true` 则固定 `1.24.4` 并引入 DirectML 包。
> 上游自 1.24.4 之后**已停止发布 `Microsoft.ML.OnnxRuntime.DirectML`**，这是最后一版。

### 6.2 逐图线程数：gpt_step 不该用满核

自回归单步是 **batch=1 的 GEMV + 48 套 `ScatterElements`**，线程扩展性很差
（Python 侧扫描 1/2/4/8/18 线程 = 51.0 / 31.9 / 27.1 / **24.6** / 28.5 ms）。
C# 侧实测 27.3 → **25.2 ms/step（−7.6%）**。

因此 `TTSConfig` 新增 `IntraOpThreadsByGraph`；未显式配置时 `gpt_step` 自动用
`min(8, 核数)`，其余子图仍用 `IntraOpNumThreads`（`cfm_step` 是核越多越好：
18 线程 656 ms vs 8 线程 885 ms vs 4 线程 1390 ms）。

```yaml
IntraOpThreadsByGraph:
  gpt_step: 8
```

### 6.3 DirectML：单图快 20 倍，但每个新形状要编译一次

先看**稳态**（固定形状、跑热之后，Arc A770 vs CPU）：

| 图 | CPU | DirectML | 加速 | 数值误差 |
| :--- | ---: | ---: | ---: | ---: |
| `cfm_step`（T=832） | 2410 ms | **118 ms** | 20× | rel 3.9e-6 |
| `vocoder_48k`（440 帧） | 1990 ms | **118 ms** | 17× | rel 1.5e-5 |

再看**首次调用**（关键，直接决定这个方案能不能用）：

| 场景 | vocoder_48k | cfm_step |
| :--- | ---: | ---: |
| 该形状在本机**首次**出现 | **53.5 s** | **9.5 s** |
| 同进程同形状第二次 | 113 ms | 117 ms |
| 另一个进程、同形状（D3D shader cache 已存在） | 196 ms | 512 ms |

DirectML 的着色器是按**具体形状**编译的。v5 的自然句长每句不同
（intra-op 耗时指数 ≈ `18.7 + 0.0111·N`），所以引擎实测变成：
`vocoder 19.2 s/次`、`cfm 998 ms/call`、`encp 1040 ms` —— **比纯 CPU 还慢**。

**试图用定长桶填掉形状差异，失败了**（把 x/prompt_x/condition 补零到桶长度）：

| 方案 | 误差 |
| :--- | :--- |
| CFM 末尾补 32 帧零 | mel rel **0.100**、audio rel **0.462** |
| CFM 末尾补 32 帧噪声 | mel rel 0.087、audio rel 0.536 |
| 声码器补帧（零/复制末帧） | audio rel 1.2e-2 / 1.4e-2 |

ODE 只有 4 步，任何注意力上下文变化都会被放大，所以 **CFM 不能填**；
声码器可以填但也不精确（保留区尾部会被后续帧影响）。

**判决**：DML 只在“同一批形状会反复出现”的长跑服务里划算（第二次起 6~20 倍），
一次性 CLI 合成会亏。因此：

* 默认构建**不带** DML，纯 CPU 用 1.31.1；
* 需要 GPU 时用 `dotnet build -c Release -p:OrtDirectML=true`，并在配置里
  `UseDirectML: true`；
* `DirectMLSessions` 控制哪几张图上 GPU，默认只 `cfm / vocoder / encp`
  （`gpt_step` 是百余次序贯小 kernel，GPU 反而吃亏）；
* 原生库不含 DML EP 时会打印警告并回退 CPU（不再静默降级 ——
  之前 `AppendExecutionProvider("Dml")` 的大小写不符合 ORT 的别名表，
  注册抛异常后被吞掉，日志却还写着“已启用”，这个问题已修）。

### 6.4 为什么 CPU 侧“再优化也没多少了”

三张主图都已在 roofline 附近：

| 图 | 工作量 | 实测耗时 | 有效算力/带宽 | 本机上限估计 |
| :--- | ---: | ---: | ---: | ---: |
| `cfm_step`（T=860） | ≈384 GFLOP/步 | ~700 ms | **≈550 GFLOPS** | fp32 峰值 ≈800 |
| `vocoder_48k`（440 帧） | 143.1 GMAC = 286 GFLOP | 718 ms | **≈398 GFLOPS** | ≈800 |
| `gpt_step`（N=512） | 权重 306 MB + cache 读写 | 25 ms | **17.0 GB/s** | —— |

自回归那 17 GB/s 是被“每步把整份 cache 读一遍写一遍”锁住的，
图里是 `Split → Squeeze → ScatterElements → Concat`（48 套），
profile 口径每步摸 984 MB（必须量的 2.4 倍）。要再往下只能改导出模板
（只输出新 slot，引擎自持 cache），预计 N=2000 时 −28%、N=512 时 −12~16%。

量化再次复核：`gpt_step` int8 只有 1.06–1.17×，int4 只有 1.21–1.32×，
且 **top-1 一致率掉到 22%**（自回归会直接跑飞）——本机无 VNNI，
`MatMulNBits` 走的是 dequant 回退路径，结论与 §4 一致。

### 6.5 导出侧：条件外提（cfm_cond）+ 为什么分桶 padding 暂时走不通

v5 的 SoVITS 子图是我们自己导出的（`tools/converter/v5_export.py`），所以可以改图结构。
本轮把 CFM 的**条件预计算**从每一个 Euler 步里拿出来，拆成两张图：

| 图 | 输入 | 输出 | 频次 |
| :--- | :--- | :--- | :--- |
| `cfm_cond.onnx` | `prompt_x[1,100,T]`, `condition[1,T,512]` | `static[1,T,1024]`, `negative_static[1,T,1024]` | 每句 1 次 |
| `cfm_step.onnx` | `x[1,100,T]`, `t[1]`, `static[1,T,1024]` | `velocity[1,100,T]` | Euler 步数 × chunk |

这就是上游 `DiT.prepare_static_cache` 的 static-cache 分支。收益：

* 文本条件（`text_embed` 里的 ConvNeXtV2 块）+ 投影切片不再随 4 个 Euler 步重跑；
* `cfm_step` 去掉了 `prompt_x`/`condition` 输入，CFG 负分支从“传全零 prompt_x”变成“传 negative_static”；
* 图级 A/B（同机背靠背，T=860，fp16 权重）：**1352 → 1105 ms（−18%）**。
* 数值：`cfm_upstream_eq_*` = **0.0（比特级）**，`cfm_cond`/`cfm_step` vs ORT = 4e-7 / 7.6e-7，
  端到端 ASR CER = 0.000。

**定长桶（DirectML）—— 已解决：mask 要加在 conv_pos_embed 的中间层**

上一轮判定“分桶 padding 不可用”，是因为只屏蔽了注意力与 conv 的输入/输出（即上游
`ConvPositionEmbedding.forward` 的做法）。真正的原因很具体：

> `conv_pos_embed = Conv1d → Mish → Conv1d → Mish`，第一层 Conv1d **带 bias**，
> 所以填充区在中间层会变成非零，第二层 conv 把它们卷进真实帧的**最后 ~15 帧**
> （kernel 半径）。逐位置对比证实：前 150 帧差异 0.0，只有尾部 15 帧错到 7~9。

在两层 conv 之间再补一次逐位掩码后，填充变为**精确**：

| 场景 | velocity rel |
| :--- | ---: |
| masked 变体、mask 全 1 | **0.0（比特级）** |
| pad 173→192 / 173→256 / 440→512 | **2.5e-7 / 4.6e-7 / 2.5e-7** |
| 对照：只屏蔽注意力（上游原版） | 7.2e-2 |

但**带 mask 的注意力在 CPU 上很贵**（`attn_mask` 展开成 `[1,heads,T,T]`）：
同一张图 CPU 上 750 → 2700 ms/call。所以导出拆成两张：

* `cfm_step.onnx`（无 mask）—— 默认路径，CPU 用它；
* `cfm_step_masked.onnx`（注意力 mask + conv 中间层 mask）—— **只在开定长桶时加载**。

实测（Arc A770，`DirectMLSessions: [cfm]`，`CfmBucketFrames: 64`）：

| 路径 | cfm 每步 | 4 步合计 |
| :--- | ---: | ---: |
| CPU + maskless | ~750 ms | **~3.0 s** |
| CPU + masked（桶） | ~2700 ms | ~10.8 s |
| **DML + masked（桶）** | **~165 ms** | **~0.66 s（4.6×）** |

代价：DirectML 对每个新形状还要编译一次 shader，桶命中后就不再付。实测
新的桶首次 ~1.6 s（D3D 着色器缓存已热）/ ~5–6 s（冷），之后稳定 165 ms/call。
开桶时引擎会打印 `cfm 定长桶: 64 帧`，并统计 `cfm_padded_frames`。

端到端（同一句、kv512 未缩容的模型目录，即 gpt_step 仍是 2000 帧）：

| 配置 | cfm | 总耗时 | RTF |
| :--- | ---: | ---: | ---: |
| CPU（纯） | 3.0 s | 6.6–7.3 s | ~1.5 |
| DML + 桶（热） | **0.66 s** | 6.6 s | **1.49** |

此时瓶颈已经完全变成 `gpt_step`（4.5 s，2000 帧 cache）。再用
`tools/shrink_gpt_kv.py --cache-len 512` 后自回归会降到 ~2.7 s，总耗时预期 ~4.6 s（RTF ~1.0）。
ASR：DML+桶路径 CER **0.000**。

### 6.6 声码器上 GPU（3.7×）与 GPT 侧的边界

**声码器可以安全分桶**：它是纯卷积，补零只影响**最后 ~100 ms**：

| 区间 | 与不填充的差 |
| :--- | ---: |
| `[0 : n-9600]` | **0.0（完全相同）** |
| `[n-9600 : n-4800]` | 3.4e-6（浮点） |
| `[n-4800 : n]` | 8.2e-2（maxabs 1.5e-2，约 −36 dBFS） |

补零的语义正好是“后面是静音”，所以对句尾不突兀。上了 DirectML + 64 帧桶后：
**620~700 ms → 140~200 ms（3.7×）**，ASR CER 保持 0.000。
代价同 cfm：DML 每个新形状要编译一次 shader（冷启动实测 ~19 s，D3D 缓存热后 ~0.2~1 s）。

**GPT 自回归在 GPU 上更慢，否决**：`DirectMLSessions: [..., gpt_step]` 实测
**142 ms/step vs CPU 24~25 ms/step（5.7× 慢）**。batch=1 的 GEMV 串行链上，
GPU 的 kernel launch/fence 开销完全压过带宽优势。

CPU 侧也已到边界：单步 ~25 ms，其中权重 306 MB 必须整份读一遍
（306 MB / 25 ms ≈ **12~17 GB/s**，接近本机内存带宽有效值）。线程数已扫过（8 最优），
int8 / int4 权重在无 VNNI 的 Haswell 上分别只 1.06~1.17× / 1.21~1.32×（且 int4 精度崩），
所以自回归在**这台机器**上只剩结构性收益：去掉每步对整份 cache 的写回
（图里 48 套 `Split→ScatterElements→Concat`，profile 口径每步摸 984 MB，
是必须量的 2.4 倍），预计还需 −10~15%。

**当前端到端（kv512 + cfm/vocoder 上 GPU，热桶）**：

| 句子 | 音频 | 耗时 | RTF |
| :--- | ---: | ---: | ---: |
| 今天天气很不错，我们一起去公园散步吧。 | 4.60 s | **4.37 s** | **0.95** |
| 在很久很久以前……去采花。（1040 帧，2 个 chunk） | 10.4 s | 39 s | 3.7（含新形状编译） |

短句已快于实时；长句因为要跑多个 CFM chunk + 新形状编译，建议常驻服务先预热。
两者 ASR CER 均 = 0.000。

### 6.7 GPT 侧两个被实测否定的方向 + 桶预热

**① `gpt_step` 每步把整份 cache 重写一遍（后来吃掉了）**。
拆图后发现：每层的 `ScatterElements(整份 layer cache, idx, 新帧)` 结果**被本层注意力消费**
（`ScatterElements → Slice → Reshape → Transpose → MatMul`），所以 **scatter 本身删不掉**——
图里必须物化"更新后的 512×512 layer cache"才能算注意力。但图末尾那 48 路
`Unsqueeze → Concat` 产出的 `k_cache_new/v_cache_new`（每步 48 MB 写 + 48 MB 下轮读）是可以去掉的，
**做法见 §6.8**：图只回新帧，整份 cache 由引擎自持并原地打补丁。

**② `gpt_step` 上 GPU 否决**（见 §6.6，142 ms/step vs CPU 24 ms/step）。

**③ 桶预热（`DirectMLWarmupFrames`）**：DirectML 每遇到新形状要编译 shader，
所以提供了后台预热列表（默认空 = 不预热）。实测冷缓存代价：

| 图 | 每个新形状首次 |
| :--- | ---: |
| `cfm_step_masked` | ~2~7 s |
| `vocoder_48k` | ~19 s |

12 个桶全量预热 ≈ **80 s**（且与合成线程串行，因为 DML 会话不能并发 `Run`，
引擎里用 `_dmlGate` 串行化）。好处是预热过的形状随后稳定在 165 ms / 145 ms。
**建议**：只在常驻服务启动时预热少数真正常用的桶；命令行一次性合成不要开。
D3D 着色器缓存会跨进程保留，所以同一台机器上第二次启动命中旧的形状时只~0.2~1 s。

**当前端到端（kv512 + cfm/vocoder 上 GPU，桶已热）**：

| 句子 | 音频 | 耗时 | RTF |
| :--- | ---: | ---: | ---: |
| 今天天气很不错，我们一起去公园散步吧。 | 4.76 s | **4.59 s** | **0.97** |
| 在很久很久以前……去采花。（1040 帧，2 chunk） | 10.4 s | 13.4 s（缓存已热） | 1.29 |

两者 ASR CER 均 = 0.000。短句已在实时以内；长句的瓶颈是 CFM 的多 chunk 与
新形状编译，不是算力。

### 6.8 第四轮：流式异步重叠 + 一句一个形状 + gpt_step 量化/slot（长句 RTF 1.29 → 0.70）

这一轮四个改动都在**流式**路径上，逐项加起来的实测（同一句话，桶已热）：

| 阶段 | 总耗时 | 首块 | RTF | cfm | gpt_step |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 串行（fp32 整份 cache，句内 2 个 cfm 形状） | 7.10~7.33 s | 3.35 s | 1.56 | 3077~3099 ms/12 | 23.7 ms/step |
| + 异步重叠（`StreamPipeline`） | 6.24 s | 3.63 s | 1.30 | 3245 ms/12 | 23.7 ms/step |
| + 一句一个 cfm 形状 | 4.83 s | 3.57 s | 1.09 | 1929 ms/12 | 23.7 ms/step |
| + gpt_step int8（MatMul） | 4.56 s | 3.29 s | 1.00 | 1908 ms/12 | 19.4 ms/step |
| + gpt_step slot 版 + 逐图自旋 | **4.14~4.21 s** | **2.86~2.92 s** | **0.85~0.96** | 1886~1897 ms/12 | **12.7~13.5 ms/step** |

**① 流式异步重叠**：声学窗口（encp/CFM/声码器）原来在 `Push` 里同步跑，GPU 跑的时候 CPU 完全闲着。
现在 `V5StreamingSynthesizer.PushAsync` 把窗口丢到后台线程，语义 token 继续在 CPU 上生成，
按 FIFO 顺序吐块。窗口之间共享游标状态，所以**同一时刻只允许一个在途任务**（队列深度 1）；
新增 `StreamPipeline`（默认开）可关掉做对照，`Stats.StreamOverlapWaitMs` 记录"停下来等它落地"的时间。
单独看只值 −12%（7.1 → 6.2 s），但它让后面两项收益能叠加。

**② 一句只用一个 cfm/声码器形状**（收益最大的一次修正）。DirectML 上**小形状并不更快**：
同一会话里 640 帧 116 ms、512 帧 450 ms（`test_models/exp_dml/DmlShape` 单独跑时 448 帧 93 ms、
422 帧 77 ms，但同进程再来一个形状就变 465 ms）。流式窗口是
`ref(420) + core(200) + future(12) = 632`，尾部窗口只有 500 帧——于是每句都会多编一套着色器、
而且那套更慢。修法：流式合成器算好整句的固定帧数（cfm 632、声码器 236），
每个窗口都补齐到这个长度（mask 精确等价，见 §6.5）。一个形状后 cfm 从 270 → 161 ms/call。

**③ gpt_step 动态 INT8**（`tools/quantize_onnx_dynamic.py --graphs gpt_step --op-types MatMul`）：
权重 306 MB → 84 MB，单步 18.5 → 14.0 ms（隔离测）；引擎内 23.7 → 19.4 ms/step。
注意 §4 里"INT8 否决"针对的是**声码器/CFM**（Conv 为主、动态量化更慢、误差也大）；
GPT 的 145 个 MatMul 是另一回事。

**④ gpt_step slot 版 + 引擎自持 cache**（`tools/gpt_step_slot.py`）：
图只回每层 1 个新帧（`k_new/v_new [24,1,512]`）加一个 `write_idx`，整份 cache 由引擎持有。
写入位置**不是**调用方传的 `idx`，而是图内部算的 `x_len + y_len + idx`，所以把图里的
indices 张量直接拉出来当输出（验证 30 步与原图 **bit-exact**：topk/cache maxabs 全 0）。
引擎侧用 `OrtIoBinding` 把 `k_cache/v_cache` 绑在自己的托管数组上（零拷贝，输出也绑到预分配缓冲），
每步只 `Array.Copy` 24×512 个 float 进对应行。隔离测 14.0 → 10.7 ms/step。

**⑤ 逐图自旋**（`IntraOpSpinningByGraph: { gpt_step: true }`）：自回归是百余次微秒级串行调用，
自旋能接住下一个 `Run`：13.6 → 11.0 ms/step（隔离测）；引擎内（Debug）15.5 → 12.3~12.8，
流式（与 encp 抢核）13.3~13.5。全局开自旋会拖慢 cfm/声码器（§见 6.2 的教训），所以只对 gpt_step 开。

**⑥ 流式窗口形状预热**：DirectML 的编译发生在首窗（进程内第一次），以前这笔钱直接算进首音延迟。
现在 `CreateV5Streaming` 时先把这两个形状（cfm 640 帧 583 ms、声码器 236 帧 148 ms）
用零输入在后台编译，与“首批 66 个语义 token 的生成”重叠：
首块 2.92 s → **2.42 s**，长句 3.38 s → **2.88 s**。进程内只做一次；
它会在 `Stats` 里记 +1 次 cfm/声码器调用（统计上的噪声，不影响音频）。

**最终端到端（流式，v5turbo + cfm/vocoder 上 GPU + 桶热）**：

| 句子 | 音频 | 首块 | 总耗时 | RTF | CER |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 今天天气很不错，我们一起去公园散步吧。 | 4.48 s | 2.42 s | **3.69 s** | **0.82** | 0.000 |
| 在很久很久以前……去采花。 | 10.48 s | 2.88 s | **6.86 s** | **0.66** | 0.000 |

非流式（整句一次 cfm）`--bench`：**RTF 0.66~0.71**（gpt_step 12.3~12.8 ms/step，cfm 638 ms/4，voc 118~136 ms）。
`dotnet test` 60/60 通过；不带 slot 的模型（整份 cache 往返）仍走原路径，实测 RTF 1.16，只慢不坏。

**窗口大小是“首音延迟 ↔ 吞吐”的旋钮**（`stream_core_frames`，默认 200）。
每个窗口都要重算 `ref(420) + core + future`，所以 core 越小，重复算的 ref 占比越高：

| core | 窗口数 | 长句总耗时 | 长句 RTF | 首块 |
| ---: | ---: | ---: | ---: | ---: |
| 200（默认） | 6 | 7.34 s（无预热）/ 6.86 s（预热） | 0.70 / 0.66 | 3.38 s / 2.88 s |
| 300 | 4 | 6.82 s | 0.64 | 3.83 s |
| 400 | 3 | 6.89 s | 0.63 | 4.09 s |

即：core 300~400 能省 5~8% 总耗时，代价是首音晚 0.5~0.7 s，而且换 core 会换
cfm/声码器形状（进程内第一次要重编译一次，第二次起才能比）。

**新工具**：`tools/v5_optimize_gpt.py` 一条命令串起"缩容 → int8 → slot"，并保留 30 步回放验证。

**本轮排除项（不要再试）**：

| 尝试 | 结果 |
| :--- | :--- |
| DML 会话参数调优（`disable_metacommands` / `enable_graph_capture` / `use_dml_graph_fusion`） | 640 帧 cfm 步 117.4 / 117.0 / 119.6 / 116.3 ms，无差异 |
| 直接把 fp16-weights 图再 `convert_float_to_float16`（想得到 fp16 计算） | 图里已有 fp16→fp32 Cast，二次转换后 ORT 报类型不匹配（`Cast` 输出 fp16 喂给 `Range` 的输入 Cast） |
| 从 fp32 导出图整图 `convert_float_to_float16(keep_io_types=True)` | 同上类型不自洽（ORT 拒绝加载）；要 fp16 计算得从 PyTorch 直接 half 导出，time-embedding/RoPE 需统一 dtype |
| **只把 MatMul 改成 fp16 计算**（`tools/fp16_matmul.py`，133 个 MatMul + 边界 Cast） | DML 640 帧 **112.8 ms vs 117.4 ms（仅 −4%）** — 说明 cfm 单步不是 GEMM 算力瓶颈（CPU 上验证 rel=0 是因为 ORT CPU 会内部 Cast 回 fp32，不可作为精度依据） |
| gpt_step 线程数 4 / 6 / 8 / 12（slot+int8+自旋） | 13.5 / 12.8 / 12.3 / 13.4 ms/step，8 最优 |

DML 上 cfm 单步在 640 帧约 117 ms（≈2.5 TFLOPS，仅 A770 fp32 峰值的 ~12%），
但每步图上千个小 kernel，再往下要靠 fp16 计算或换执行后端。

**同一个进程连续合成两句**（验证异步管线与预热状态）：首块 2.42 s / 2.25 s，
总 3.69 s / 2.95 s，RTF 0.79 / 0.79，无泄漏与异常。

### 6.9 “再做算子融合”到底还有多少？—— 逐项实测（答案：不多）

看图上 8360 个节点很容易以为是“小算子太多、融合一下就行”。但 DML 上的实测把这条路堵死了：

| 实验 | 结果 | 含义 |
| :--- | :--- | :--- |
| `tools/onnx_cse.py` 做公共子表达式消除（8360 → 4897 节点，−41%，数值逐比特一致） | 120.5 → 117.9 ms（**−2%**） | 被删掉的多是并行的形状/常量小算子，不在关键路径上 |
| 带 mask 图 vs 无 mask 图（640 帧） | 117.2 vs **91.6 ms** | mask 的 `Where/Softmax/IsNaN` 确实贵（−22%），但定长桶必须用它 |
| 只把 133 个 MatMul 改成 fp16 计算（`tools/fp16_matmul.py`） | 117.4 → 112.8（−4%） | 不是 GEMM 算力瓶颈 |
| 图优化级别 BASIC vs ALL | 119.9 vs 119.0 | ORT 的融合已经做完了 |
| fp32 权重 vs fp16 权重（DML） | 120.5 vs 118.2 | 权重 Cast 在加载期就折叠了 |

逐 block 切图（`test_models/exp_pad/truncate_blocks.py`，把第 k 个 block 的输入改成图输出）：

| 保留 block 数 | 0 | 4 | 8 | 16 | 22 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 640 帧单步耗时 | 3.5 ms | 24.2 | 44.9 | 85.7 | 117 |

完全线性：**每 block 5.2 ms**，其他 3.5 ms。而每个 block 的 FLOPs 只有 ~2.4 GFLOP（≈0.5 TFLOPS，
不到 A770 fp32 峰值的 3%），所以答案是：**卡在每算子的延迟/激活值访存上，不是卡在算子数量上**。

做三个微基准（`test_models/exp_dml`）确认这一点：

| 微基准 | 耗时 | 频率 |
| :--- | ---: | :--- |
| 1 个 MatMul `[640,512]×[512,512]` | 1.2 ms | 几乎全是固定开销（单次 Run ≈ 1.2 ms） |
| 40 个**相互独立**的同尺寸 MatMul | 1.4 ms | → **4.8 TFLOPS**（说明 GEMM 本身不慢） |
| 100 个**串联** MatMul | 12.9 ms | → 每个约 117 µs（链上无重叠） |
| 100 个串联 Add `[1,640,1024]` | 3.4 ms | 每个约 22 µs（= 5.2 MB / 400 GB/s，访存 bound） |
| `com.microsoft.MultiHeadAttention`单层（T=640，DML 原生支持） | 2.3 ms | 扣掉 1.2 ms 固定开销 ≈ 1.1 ms/层 |

所以：每个 block 的 5.2 ms ≈ 5 个 GEMM（~0.6 ms）+ attention 链（~2.3 ms）+ ~50 个串联的
激活值读写（每个 2.6 MB，~20-30 µs）。**能融合的地方只剩两处**，上限都不大：

1. **把 attention 换成 `com.microsoft.MultiHeadAttention`**：把 mask/scale/QK^T/Softmax/IsNaN/AV
   这条 ~10-15 个串联算子压成 1 个 kernel。但 DML 自己的 MHA 单层就要 1.1 ms（0.38 TFLOPS），
   对比现状 attention 链 ~2.3 ms，最多省 1 ms/层 → **整步 −18% 量级**（代价：RoPE 要重新排版、
   mask 语义要验、数值需要重验）。
2. **AdaLN 的 6 路切片 + 门控 Mul/Add**（每 block 4-6 个 2.6 MB 的读写）：可以省 ~0.3 ms/层 → −6%。

两项都做完大约 −20%，而代价是重写导出图 + 全面的数值/音质回归。相比之下，
**算法层的“减少要算的帧数”更划算**（§6.8 的 `stream_core_frames` 200→400 已经是 −6%，
而流式窗口重算 `ref(420)` 的那部分占了 cfm 算力的 66%）。

**实际做完第 1 项后的结果（`tools/onnx_fuse_mha.py`，2026-11-03）**：

| 指标 | 结果 |
| :--- | :--- |
| 数值 | 与原图**逐比特相等**（全 1 mask 与带 padding 两种情形，rel=0.000e+00） |
| 节点数 | 8360 → 7698（每层 10~15 个串联算子 → 1 个 DML 原生 kernel） |
| DML 单步（640 帧） | 120.0 → **114.6 ms（−4.5%）** |
| 引擎内 cfm（长句，每 call） | 145.8 → **138.2 ms（−5.2%）** |
| 内容验收 | 4 次流式合成（2 基线 + 2 融合）ASR CER 均 0.000 |

**为什么远不到预估的 −18%**：DML 自己的 `MultiHeadAttention` 也要物化 `[1,16,T,T]`
的分数矩阵，单层约 1.1 ms（0.38 TFLOPS）——只比拆开的链快 ~0.25 ms/层。
也就是说 attention 的代价在“按 T² 读写分数矩阵”本身，不在算子个数。
`tools/onnx_fuse_mha.py` 仍保留并接入引擎（模型目录里存在 `cfm_step_masked_mha.onnx`
且 cfm 在 DML 上时自动用它），因为它逐比特等价、无条件安全且确实快 5%。

### 6.10 能不能换掉 DirectML？——WebGPU / OpenVINO 两个替代 EP 的实测判决（答案：不能）

DirectML 上游停在 1.24.4，所以把两个“下一代”EP 都实测了。两者都失败，记录在后，
不再重试。

**① WebGPU EP（`Microsoft.ML.OnnxRuntime.EP.WebGpu` 0.5.0，plugin EP）**

| 图 | WebGPU | DirectML | 结论 |
| :--- | ---: | ---: | :--- |
| `cfm_step_masked` @640 帧 | **1016.7 ms** | 114.6 ms | 慢 **8.9×** |
| `vocoder_48k` @440 帧 | 144.3 ms | ~145 ms | 持平 |
| `v5_encp` @200 token | **原生崩溃**（exit 0xC0000409） | — | 不可用 |

慢的原因不是驱动：EP 自己的优化器就把大量小算子判回 CPU
（`Force fallback to CPU execution for node … because the CPU execution path is deemed faster`），
而本工程这些图里 shape/RoPE/mask 脚手架占 90%+ 节点。另外会话加载 5549 ms、首跑 4222 ms
都比 DML 贵；native 插件不会自动进输出目录；EP 工厂
「currently only supports one device at a time」而 Arc A770 被枚举两次。

**② OpenVINO 插件 EP（`Intel.ML.OnnxRuntime.EP.OpenVINO` 1.8.1，plugin EP）**

稳态很强（与 1.24.4-DML 可同进程共存时测得）：

| 图 | OpenVINO GPU（编译后） | DirectML / CPU | 倍数 |
| :--- | ---: | ---: | ---: |
| `vocoder_48k` @440 帧 | **10.2 ~ 18 ms** | DML ~145 ms | **8~14×** |
| `v5_encp` @440 token | **45 ms** | CPU ~240 ms | **5×** |
| `cfm_step_masked` @640 帧 | 457 ms | DML 114.6 ms | 慢 4× |

数值（GPU 上用 fp16）：声码器 maxabs 3.2e-2（相对平均幅度 7.7e-2）、encp 特征 3.7e-3
（rel 2.0e-2）——不是逐比特。

**致命问题：每来一个新输入形状就重编译 9~12 秒。** 同一 session 内换形状实测（`vocoder_48k`）：
`440 → 10 ms`、`448 → 11101 ms`、`440 → 17 ms`、`512 → 12005 ms`、`440 → 18 ms`，
而 v5 流式的形状本来就每句变（encp token 数、声码器帧数都随句长变）。
端到端实证（cfm 走 DML、vocoder+encp 走 OpenVINO，长句）：
`首块 34136 ms | 总 61193 ms | RTF 6.047`（`voc=31374 ms/3`、`encp=24954 ms/3`），
同一句基线是 `总 6318 ms / RTF 0.634`——慢 10 倍。`CACHE_DIR`（OV 磁盘模型缓存）
在该 plugin 版本也不生效：两个进程首跑都是 8.8 s，缓存目录一个文件没写。

**结论**：这三个 EP 里，只有 DirectML 能用于 v5 流式链路（而 DML 本身是跨厂商的
DirectX 12 后端，AMD/NVIDIA/Intel 都能跑）。OpenVINO 属于 Intel 专用路径，与本项目
“保持通用性”的目标不符，叠加上面的形状专门化代价，**不保留、不接入**。

---

### 6.11 流式窗口调度：DML 固定形状与 CPU 自适应窗口的边界

动机：cfm 每个窗口都要把 420 帧参考前缀重算一遍，6 个 200 帧小窗口比 2 个大窗口
多算 40% 的帧。于是尝试“首窗 200（保证首音延迟）+ 后续窗口放大到模型上限
（`max_target_chunk_frames` 640，受 `total_chunk_frames` 约束 ⇒ 568 帧）”。

**实测结论：不可行，因为 DirectML 换形状要重新编译，代价 ~600 ms/次。**

| 方案（长句 10.8~11.8 s） | 窗口数 | cfm | encp | 首块 | 总 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 基线：整句 200 帧窗口（1 个形状） | 6 | 3435 ms/25 | 1472 ms/7 | 2896 ms | 7169 ms |
| 自适应：首窗 200、后续 568（2 个形状） | 3 | 6031 ms/14 | 781 ms/4 | 3357 ms | **9373 ms** |
| 自适应 + 全部钉到大形状（1 个形状） | 3 | 2905 ms/13 | 1094 ms/5 | 3416 ms | 7694 ms |
| 整句就用 568 帧（1 个形状） | 2 | 2061 ms/9 | 591 ms/3 | 4665 ms | 6485 ms |

- **两个形状 = 灾难**：窗口 1 在 640 形状上只用 489 ms，但预热里又编了 1024 形状后，
  同一个 640 窗口变成 1255 ms（= 重新编译一遍）。同一 session 里交替形状时 DML 并不保留
  两套编译结果，实测每次切换加 ~600 ms。
- **钉成大形状**也不划算：首窗多算 360 帧只省下窗口数，长句勉强 −2%，短句反而 +5%（3892 vs 3679 ms），
  首块还涨了 520 ms。
- **整句大窗口**确实 −9%（cfm/encp 各减一半），但首音晚 1.8 s（首块 4665 ms），只能用在上
  “不在乎首音”的离线场景。

**推论（成本模型）**：cfm 单步耗时 ≈ 帧数 × 常数（640 帧 115 ms、1024 帧 ~185 ms，线性），
所以重复工作来自 `Σ(ref 420 + seg)`；DML 另外每次换形状再付 ~600 ms。此前“窗口划分到头”的结论
仅适用于 DML 的一句一个形状策略，不适用于 CPU/native。

**CPU 路径复测（ORT CPU，作为无 shader 编译税的 native 路径代理）**：

| 方案（同一 10 秒长句，CPU 负载探针约 10–11%） | 窗口 | cfm | encp | voc | 首块 | 总耗时 / 音频 / RTF | CER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定 `core=200` | 6 | 13.09 s / 24 calls | 1.18 s / 5 | 1.65 s / 6 | 5.08 s | 17.79 s / 10.24 s / 1.74 | 0.000 |
| 首窗 `200`、后窗 `max=568` | 3 | 8.94 s / 12 calls | 0.94 s / 4 | 1.43 s / 3 | 5.16 s | 13.96 s / 10.12 s / 1.38 | 0.000 |

这是单对随机采样结果：总墙钟下降约 22%，cfm 累计时间下降约 32%，首块差 83 ms。两次生成的语义长度
不同，所以用每阶段累计时间和窗口数判断；RTF 仅作参考。第二次自适应复测恰逢后台 XPU stress，CPU 负载
升至约 97%，ORT 报 `ScatterElements idx=512` 后进程崩溃，该次作废，`stream_core_frames_max=568` 需要在空闲时再复测。

现已增加可选模型字段 `v5.stream_core_frames_max`（如 568）：首窗仍使用 `stream_core_frames=200`，
后窗放大到上限，并按 `total_chunk_frames - ref - lookahead` 限制；DML 固定桶模式自动保持一个 core，
避免在该路径切换 shader 形状。更改窗口划分会改变 CFM 随机采样的分块结果，因此不能要求与固定 200 帧
输出逐样本相同，必须继续验 ASR 和播放缓冲余量。

**严格等价边界**：静态 `cfm_cond` 外提和 GPT KV slot 写入是已验证的等价变换。DiT 的 prefix KV 跨窗复用
不是等价变换：DiT 使用双向注意力，参考位置会受目标位置影响，位置卷积也跨越前缀/目标边缘；`v5_encp`
同样含全序列注意力和交叉注意力，不能按“局部卷积感受野”增量处理。二者若改成隔离/增量计算，属于模型
近似，需要独立做 PyTorch 消融和内容验收，当前不列作无损优化方向。

**顺带测否定两个配置项**（同一会话控制掉噪声，看 ms/步而不是 RTF——CFM 采样会让脉
长度波动 ±10%，总耗时/RTF 不能用作小幅 A/B 的判据）：

| 配置 | gpt_step ms/步 | 结论 |
| :--- | ---: | :--- |
| `IntraOpNumThreads: 0`（默认 min(8,核数)） | 15.7~17.2 | 保留 |
| `IntraOpNumThreads: 6` | 16.3~16.3 | 无收益（给 cfm/encp 留核也换不回来） |
| 串行（`StreamPipeline: false`） | 13.0 | 异步重叠确实让 AR 慢 ~20%，但它隐藏的 cfm 远多于 20%，仍保留默认开启 |

---

### 6.12 去掉 BLAS 依赖：纯托管 AVX2/FMA SGEMM 与融合卷积

第一版原生 V5 声码器用 im2col + Spreads.BLAS(OpenBLAS)，440 帧 4.30 s；纯托管 naive SGEMM
在 conv_pre 形状 (440×512×700) 只有 33 GFLOPS（9.59 ms）。本轮验证了「不用 BLAS 库」的优化写法：

1. **纯托管 blocked SGEMM**（`AstraTTS.Inference/NativeBlas.cs`）：4×16 寄存器微内核（8 个
   `Vector256` 累加器 + 2 个 B 向量 + 1 个 A 广播），AVX2+FMA `System.Runtime.Intrinsics`，
   packA/packB + MC=128/NC=256/KC=256 分块，M/N 方向按块数自适应并行，支持 `accumulate` 与
   B 偏移；无 AVX2/FMA 时回退 `Vector<float>`。实测 6×16 在 RyuJIT 下寄存器溢出（140–250 GFLOPS），
   4×32 更差（14 GFLOPS），均否决。代表形状（18 线程 Haswell）：256×26400×256 = 475 GFLOPS、
   4096×256×2816 = 445 GFLOPS、1024² = 375 GFLOPS，约为同机 OpenBLAS 的 60%–85%、naive 的 5–8 倍。
2. **融合 direct Conv1d**（`Layers.cs`）：不再物化 im2col，也不按 tap 反复打包激活；每个线程按时间
   tile（C≥128 用 128 帧、64 用 256、≤32 用 512）把输入连同 halo 一次拷进 L2 常驻缓冲（拷贝时
   融合 LeakyReLU），累加器在寄存器里跨全部 kernel tap 与输入通道累加，最后一次性加 bias 写回。
   ResBlock1 去掉两次全尺寸 Leaky 分配；conv_post 用 1..4 通道的时间向量化专用路径；
   ConvTranspose1d 仍用多相分解 + SGEMM。
3. **实测（440 帧，Xeon E5-2696 v3，纯托管无 BLAS）**：18 线程中位 **1.157 s** / 8 线程 1.48 s；
   同代码 OpenBLAS 构建 1.185 s / 1.45 s，纯托管不落后；旧实现 4.30 s（8 线程 OpenBLAS），
   CPU ORT 基线约 1.19 s（`out_bench.json` 中位 0.95–1.38 s、最好 0.83–1.09 s）。阶段拆分：
   pre 3.9 ms、ups 各 27–44 ms（合计 188 ms）、resblocks 166/321/190/141/114 ms（合计 932 ms）、
   post+tanh 3.9 ms。
4. **数值门禁**：InferRef region:93 以 atol=rtol=2e-5 通过（max abs 1.94e-5、rmse 4.19e-6）；
   440 帧 native vs ONNX 波形 max abs 4.11e-5、rmse 4.03e-6、cos=1.0000000000。
5. **新增两个纯托管 V5 模块**：
   - `v5_frontend`（reflect-pad STFT：2048 基-2 FFT + 1280=5×256 混合基 FFT + mel 矩阵 + 归一化；
     对 ONNX 的 spec maxabs 4.6e-5、mel 线性相对误差均值 1.4e-4、余弦 0.99999999）；
   - `vq_encoder`（stride-2 Conv1d + 码本最近邻；随机 SSL 输入 110/110 codes 与 ONNX 完全一致）。
   两者通过新配置项 `V5FrontendBackend` / `VqEncoderBackend` 与 ONNX 后端并列，转换脚本为
   `tools/converter/v5_frontend_safetensors.py` / `vq_encoder_safetensors.py`。真实短句全 native
   （frontend+vq+vocoder）端到端 exit 0、ASR CER 0.000（首块 5.15 s、总 10.26 s；encp/cfm/gpt 仍走 ONNX）。
6. **继续适配 `cfm_cond` 与 `ssl`（HuBERT）**：
   - `cfm_cond`（ConvNeXtV2 文本条件 + prompt mel 投影）：43 个 F32 权重（含 4096×512 位置嵌入）；
     对 ONNX max abs 8.1e-6、cos 1.0；173 帧约 37–75 ms（纯托管），ORT 约 6.3 ms，后续可优化。
   - `ssl`（Wav2Vec2/HuBERT：7 层卷积特征提取 + 分组位置卷积 + 12 层 post-norm Transformer）：
     210 个 F32 权重（377 MB）；6 s 16 kHz 输入对 ONNX max abs 8.0e-6、cos 1.0；
     8 线程约 0.93 s，ORT 18 线程约 0.30 s，后续可优化。
   配置项 `V5CfmCondBackend`、`SslBackend`；转换脚本 `cfm_cond_safetensors.py`、`ssl_safetensors.py`。
   全 native 短句（frontend+vq+ssl+cfm_cond+vocoder）端到端 exit 0、ASR CER 0.000
   （首块 5.04 s、总 9.77 s；bert/gpt_encoder/gpt_step/cfm_step/v5_encp 仍走 ONNX）。
7. **适配 RoBERTa/BERT 文本编码器**：
   - 模型为 22 层 RoBERTa-large（hidden 1024、16 头×64、FFN 4096、vocab 21128、
     最大位置 512、token_type 2、LayerNorm eps 1e-12），共 357 个权重。
   - `tools/converter/bert_safetensors.py` 同时支持前端 `shared/v1_extra/bert/roberta.onnx`
     （FP16 权重 + repeats 对齐输出）与引擎 `model_dir/bert.onnx`（F32 权重 + hidden_states）；
     按消费 MatMul 节点名映射 132 个匿名权重，产出 357 个 F32 tensor（1.197 GB）。
   - `SafetensorsBertEncoder` 同时提供 `Encode`（[seq,1024] hidden_states）与
     `EncodePhoneFeatures`（去掉 CLS/SEP 后按 repeats 展开的 [sum(repeats),1024]）。
   - 验证（seq=32，含 4 个 padding 位置与混合 token_type_ids）：hidden_states 对 `bert.onnx`
     max abs `6.49e-5`、mean `1.84e-6`、cos `1.0`；phone_features 对 FP16 的 `roberta.onnx`
     max abs `5.01e-2`、mean `7.98e-4`、cos `0.99999949`（差异来自 ONNX 全程 FP16 计算，
     原生为 F32）；seq=32 纯托管约 510 ms（18 线程），ORT 约 60–97 ms，待优化。
   配置项 `BertBackend`；全 native 短句（frontend+vq+ssl+cfm_cond+bert+vocoder）
   端到端 exit 0、ASR CER 0.000（首块 5.79 s、总 10.79 s，RTF 2.50；
   gpt_encoder/gpt_step/cfm_step/v5_encp 仍走 ONNX）。
8. **适配 GPT 文本编码器 `gpt_encoder`**：
   - 24 层 GPT 编码器（hidden 512、16 头×32、FFN 2048 + ReLU、text vocab 732、
     audio/prompt vocab 1025、predict vocab 1025、cache 长度 2000）；含 [4000,512]
     正弦位置表常量与 text/audio 两个 alpha；文本双向注意力 + 音频因果注意力。
   - `tools/converter/gpt_encoder_safetensors.py` 提取 296 个 F32 tensor（318.6 MB），
     包括位置表常量与按 `/MatMul_{6n+*}` 映射的 98 个匿名权重。
   - `SafetensorsGptEncoder` 输出 topk_values/indices、逐层未缩放 K/V cache
     [24,1,2000,512]、x_len/y_len；验证（T=12, P=20）：topk_values max abs `1.82e-5`、
     topk_indices 50/50 一致、k_cache max abs `1.49e-5`、v_cache max abs `1.32e-5`、cos `1.0`；
     单次约 195–242 ms。
   配置项 `GptEncoderBackend`；全 native 短句（frontend+vq+ssl+cfm_cond+bert+gpt_encoder+vocoder）
   端到端 exit 0、ASR CER 0.000（首块 6.26 s、总 11.25 s，RTF 2.61；
   gpt_step/cfm_step/v5_encp 仍走 ONNX）。
9. **适配 GPT 自回归单步 `gpt_step`（动态量化）**：
   - 97 个 `DynamicQuantizeLinear` + `MatMulInteger`（每层 in_proj/out_proj/linear1/linear2 各 1
     个，加 predict；权为对称 int8、零权 zero_point）；`tools/converter/gpt_step_safetensors.py`
     提取 389 个 tensor（I8/F32，87.4 MB），量化权重转置为 [out, in] 并按 32 字节向量化点积。
   - 复刻 ORT AVX2 `MatMulInteger` 的 `vpmaddubsw` 相邻 uint8×int8 对 int16 饱和行为后，
     与 ONNX 逐位接近：两步验证 topk_values max abs `1.14e-5`/`3.34e-6`、
     topk_indices 50/50 一致、k_new/v_new max abs `2.38e-6`/`1.91e-6`、write_idx 32/33 一致。
   - 单步约 10–13 ms（avg10 12.6 ms；ORT 约 20 ms/步）。
   配置项 `GptStepBackend`；全 native 短句（frontend+vq+ssl+cfm_cond+bert+gpt_encoder+gpt_step+vocoder）
   端到端 exit 0、ASR CER 0.000（首块 6.11 s、总 11.31 s，RTF 2.46，gpt_step 2145 ms/115 步；
   仅 cfm_step/v5_encp 仍走 ONNX）。
10. **适配 V5 CFM DiT `cfm_step`**：
   - 22 层 DiT（hidden 1024、16 头×64、FFN 2048 + tanh-GELU），正弦时间 MLP + SiLU、
     AdaLN 六路调制（shift/scale/gate × attn/ff）、输入嵌入（x 的 100 列投影 + static）、
     两组 16-group depthwise Conv1d（k=31，x·tanh(softplus(x))）、Q/K 前 64 通道 partial RoPE
     （交错偶奇对，cos/sin 表复制）、最终 AdaLN + proj_out。
   - `tools/converter/cfm_step_safetensors.py` 提取 323 个 F32 tensor（1.32 GB，含 22 层全部
     FP16 权重上转 F32、匿名 MatMul 权重按节点名映射）；`SafetensorsV5CfmStep` 实现
     channel-major mel 输入/输出。
   - 验证（173 帧，t=0.25）：velocity 对 ONNX max abs `5.60e-6`、mean `6.32e-7`、cos `1.0`；
     单次约 1.0 s（173 帧，性能待优化）。
   配置项 `V5CfmStepBackend`；全 native 短句（除 v5_encp 外全部 native）端到端 exit 0、
   ASR CER 0.000（首块 10.41 s、总 24.28 s，RTF 4.86，cfm 18861 ms/12 次；仅 v5_encp 仍走 ONNX）。
11. **适配 V5 条件编码器 `v5_encp`（decode_encp）**：
   - 完整复刻上游 `decode_encp()`：`ref_enc`（MelStyleEncoder：704 通道线性谱 → 128 维谱 MLP +
     Mish → 2×Conv1dGLU → 2 头自注意力 + 残差 → 512 维 `ge` 均值池化）→ `quantizer.decode`
     （码本查表 + nearest ×2）→ `enc_p`（`ssl_proj` Conv1d 768→192 → 3 层 Conformer
     `encoder_ssl` → `text_embedding` + 6 层 Conformer `encoder_text` → MRTE 4 头交叉注意力
     + `c_pre`/`text_pre`/`c_post` + `ge` 残差 → 3 层 Conformer `encoder2`）→ `bridge`
     Conv1d 192→512 + LeakyReLU → nearest ×2 → `wns1`（pre/proj Conv1d 512→512 + 8 层
     WaveNet：Conv1d k5 + cond_layer(512→8192) 分片条件 + tanh×sigmoid 门控 + res/skip）。
     Conformer 注意力含 2 头×96 维、window=4 相对位置嵌入（key/query 双项）与 LayerNorm eps 1e-6。
   - `tools/converter/v5_encp_safetensors.py` 提取 292 个 F32 tensor（45,171,584 参数，180.7 MB），
     匿名 ref_enc MatMul 与 wns1 Conv 权重按节点名映射；`SafetensorsV5Encp` 为纯托管实现。
   - 验证（Tp=8/Tt=10, Pp=20/Pt=24, Tr=50）：`fea_ref` 对 ONNX max abs `6.19e-5`、
     mean `9.55e-6`、cos `0.9999999995`；`fea_todo` max abs `6.09e-5`、cos `0.9999999995`；
     `ge` max abs `9.92e-5`、cos `1.0`。单次约 0.49 s（性能待优化）。
   配置项 `V5EncpBackend`。全 native 短句（**全部 10 个子图均为 safetensors，无任何 ONNX session**）
   端到端 exit 0、ASR CER 0.000（首块 11.89 s、总 25.41 s，音频 4.12 s，RTF 6.17，
   encp 2329 ms/3 次，cfm 18413 ms/12 次；日志中无 ONNX 加载项）。
12. **与 agy（Gemini Helium XHigh）的只读讨论**：建议 AVX2/FMA 寄存器分块 + 权重预打包 +
   [T,C] 布局 + 融合 direct conv；不建议在 Haswell 上对 vocoder 做 fp16/int8；迁移顺序建议
   frontend/vq_encoder → gpt_encoder/gpt_step（引擎自持 KV + M=1 GEMV）→ cfm_cond/cfm_step →
   v5_encp → ssl/bert；通用内核共享 GEMM/GEMV/Attention/Norm，热路径池化缓冲并跟踪 GC。
13. **第一轮纯托管性能优化（按 agy 计划落地）**：
   - `NativeBlas.Sgemm`：自适应缩小 NC 面板（N=1024/18 线程时 16 面板）、并行 PackB、
     `ComputeDirectA` 改为 jp 外层使 16 列 B 面板常驻 L1、KC=512；新增
     `PackWeightB` + `SgemmPackedB`（权重预打包为 `[N/16][K][16]`，每个 worker 只打包自己的 A 行块，
     单次 Parallel.For、无运行期 PackB/无 pc 屏障）。单核实测 71.8 GFLOPS，12 线程 544 GFLOPS
     （18 线程因 B 面板 L3 流量回落到 472）；cfm_step 的 Q/K/V/Out/FFN 权重在加载期预打包。
   - `cfm_step`：每 Step 复用全部中间缓冲（消除 ~530 MB/步分配）；预计算 RoPE cos/sin 表；
     attention 改为 16 头并行、每头复用 `[T,T]` 分数与 `[T,64]` 工作区（ArrayPool）并用单线程 Sgemm
     做 QK/PV（消除 562 MB LOH 与 704 次调度）；AVX2 向量化 softmax exp、GELU-tanh、AddBias、
     LayerNormModulate、MatVec、门控残差；GroupedConv 改为 16 组并行 + 组内单线程 Sgemm。
     173 帧 1.0 s → 0.46 s；632 帧 1.53 s → 0.75 s；velocity 对 ONNX maxabs 5.36e-6（数值未退化）。
   - `Conv1d` / `v5_encp`：按 (tile, 输出通道) 均衡拆分任务，消除 20 任务/18 线程的第二波尾延迟；
     WaveNet gating 用 AVX2 Tanh256/Sigmoid256 向量化（31 ms → 4 ms/分支）。Tp=105/Tr=500 实测
     440 ms → 392 ms（每分支 wn in 70.6 / gate 4.0 / skip 25.4 ms）。
   - 全 native 短句 e2e：总耗时 25.41 s → **11.52 s**（RTF 6.17 → **2.67**），首块 11.89 s → **6.13 s**，
     ASR CER 0.000；cfm 18413 → **6639 ms/12 次**（约 0.55 s/次，已接近 CPU ORT），encp 2329 → **1098 ms/3 次**，
     gpt_enc 618 → 287 ms，cond 246 → 195 ms，voc 1715 → 1647 ms，gpt_step 1910 ms/108 步，
     overlap_wait 7851 → 2951 ms。
14. **P1 内核升级（与 agy 协作，agy 直接实现 NativeBlas/MathOps）**：
   - `MathOps.Exp256` 入口 clamp 到 [-87.336, 88.376] 并在 x≤-88 时 flush 0（修复 -3.4e38f 掩码
     溢出成 -Inf → NaN 的隐患）；新增 `Erf256` / `Gelu256`（A&S 7.1.26）供 BERT/SSL 使用。
   - `NativeBlas`：4×16 → **6×16 微内核**（MR=6、12 个 YMM 累加器，MC=120，零寄存器溢出）；
     `Avx2SgemmPackedB` 增加 NCP=256 L2 分块、2D 任务划分修正小 M 负载不均；旧 `Avx2Sgemm` KC 降回 256。
   - 实测 `SgemmPackedB(632×1024×1024)`：单核 78.8 / 12 线程 **604.7** / 18 线程 562.8 GFLOPS（上一版 71.8 / 544 / 472）。
   - 单项提速：cfm_step 632 帧 750 → **539 ms**（-28%，已追平同机 CPU ORT ~0.55 s/次），173 帧 460 → **294 ms**；
     BERT seq32 510 → **196 ms**（-61%）；SSL 6 s 930 → **538 ms**（-42%）；gpt_encoder 287 → **100 ms**；
     v5_encp Tp=105/Tr=500 392 → 391 ms（持平）；vocoder 440 帧约 1.21 s。
   - 数值全部通过（cfm_step maxabs 5.36e-6、encp 6.06e-5、bert 6.49e-5、ssl 8.11e-6、vocoder 4.11e-5、
     gpt_step 两步 topk 50/50）；`dotnet test` 83/83 通过。
   - 全 native 短句 e2e：总耗时 11.20 s（RTF 2.69），首块 5.95 s，ASR CER 0.000；cfm 6347 ms/12 次，
     encp 1088 ms/3 次，gpt_enc 282 ms，gpt_step 1822 ms/104 步，voc 1589 ms/3 次，overlap_wait 2791 ms。
15. **P2 `cfm_step` 融合（QKV 合并 + bias/激活/门控残差融合）**：
   - 每块将 `to_q/to_k/to_v` 预打包权重拼为 `[1024, 3072]`，`ForwardBlock` 用 1 次
     `SgemmPackedB` + 1 次并行 AVX2 `AddBiasAndRope` 替代 3 次 Sgemm/3 次 AddBias/2 次 RoPE；
     `AddBias+GateResidual`、`AddBias+GELU-tanh` 合并为单次并行向量循环；
     `AttentionSgemm` 直接读 `qkv`（PV 用 ldb=3072 + bOffset=2H+col），保留 16 头 ArrayPool 工作区。
   - 实测 cfm_step 632 帧约 543 ms（与 P1 后 539 ms 持平；分解 qkv 160 / attn 101 / out 51 /
     ff 207 ms，已基本是 Sgemm 吞吐瓶颈）；173 帧 277–292 ms；velocity maxabs 5.364e-6 不变。
     第二轮后续 P3–P6（BERT/SSL/GptEncoder 接入预打包、v5_encp 卷积/注意力、vocoder、gpt_step）
     计划见 `test_outputs/agy_opt_plan2.md`。
16. **P3 编码器预打包 + 向量化（agy 直接实现）**：
   - `SafetensorsBertEncoder`：22 层 Linear 全部加载期 `PackWeightB`，Q/K/V 合并为单次 `3*H`
     `SgemmPackedB`，复用 workspace，LayerNorm 保持 double 累加并向量化，GELU 用 `Gelu256`。
   - `SafetensorsSslEncoder`：conv.0 改为 16 通道分块单遍 AVX2 卷积 + InstanceNorm(double) + Gelu256；
     conv.1..6 改 [T,512] 时间主序 + 预打包 W^T 走 `SgemmPackedB`；PositionalConv 预打包为
     `[16][3][128*48*16]`，16 组并行直接 6×16 AVX2+FMA 卷积（消灭 2,048 次小 Sgemm）。
   - `SafetensorsGptEncoder`：Linear 预打包，Q/K/V 合并，_predictWeight 预转置 4 路 AVX2+FMA。
   - 实测（干净 5 轮中位数）：BERT seq32 196 → **88.7 ms**（ORT ~60–97 ms）；
     SSL 6 s 538 → **263.1 ms**（反超 ORT ~300 ms）；gpt_encoder 100 → **45.6 ms**。
   - 数值：bert maxabs 5.34e-5（padding 掩码回归无 NaN）、ssl 7.69e-6、gpt k/v cache 9.89e-6/9.54e-6，
     topk 50/50；`dotnet test` 83/83 通过。
17. **P4 `v5_encp` + `Conv1d` 卷积/注意力提速（agy 直接实现）**：
   - `Layers.cs`：`Conv1d` kernel==1 加载期 `PackWeightB` 预打包 + `ForwardK1`（frames==1 零转置直调
     `SgemmPackedB`，frames>1 用 ArrayPool + AVX2 8×8 转置，避开 4K aliasing）；大 dilation /
     WaveNet 5×1 大卷积按 tap 预打包 `ForwardTapPacked`（消除 halo tile 膨胀）；tileCount<threads
     时共享 tile 只填一次；向量化 FillTile LeakyReLU 与 KernelConvGeneric 尾块。
   - `SafetensorsV5Encp.cs`：RefEncode 全部 Linear 预打包；Conformer/MRTE 注意力 AVX2+FMA +
     `Exp256` + `Vector256<double>` 归一化 + 9-tap RelV；LayerNorm 8 帧一组 double 累加；
     WnForward gating 后无分支清零次正规数（修复 Haswell 次正规数 assist 导致 skip GEMM 2.5× 变慢）。
   - 实测：v5_encp Tp=105/Tr=500 **356.7 → 212.0 ms**（-40.6%；相对早期 392 ms 1.85×）；
     Tp=8/Tt=10 102.5 → 64.0 ms；[wn] frames=420 in 56→43 ms、skip 24.5→9.6 ms（2.5×）；
     encSsl/encText/mrte/enc2 1.8–2.1×；vocoder 440 帧 1204 → 1126 ms（略快）。
   - 数值：fea_ref 6.21e-5、fea_todo 6.01e-5、ge 1.068e-4（|ge|max=171.1 时 1 ULP=1.53e-5，
     相对 6.2e-7，cos 1.0）、vocoder 4.11e-5；`dotnet test` 83/83 通过。
18. **P5 Vocoder 重写（agy 直接实现）**：
   - 定位到基线每次 Synthesize 产生 >1.6 GB LOH 临时分配（5 次运行 50 次 Gen2 GC / 89 ms），
     且 ConvTranspose1d 占 181.7 ms（单线程转置/Array.Clear/im2col 重复拷贝）。
   - `ConvTranspose1d`：对 kernel==2*stride（覆盖 V5 全部 5 个 ups）加载期预打包
     `[inC, 2*stride*outC]` + `ForwardTwoTapPacked`：ArrayPool 复用 xTM/yTM、AVX2 8×8
     分块转置、单次 `SgemmPackedB` 同时算所有 phase 的两个 tap、ScatterStride2/General 融合
     两 tap 相加 + bias；通用路径保留 fallback。
   - `Conv1d.ForwardInto`：支持 `accumulate` 残差融合与零分配写入；ResBlock1 分支累加免拷贝、
     末分支原地 `AddAndScaleAvx(1/3)`；并行向量化 LeakyReLU 与末级 `Tanh256`。
   - 实测（5 次中位数）：vocoder 440 帧 **1033.3 → 588.5 ms**（1.76×，约 2.02× 快于 ORT
     1190 ms）；236 帧 574.4 → 339.5 ms；248 帧 667.3 → 392.9 ms；GC 50 次 / 89.3 ms → **0 次 / 0 ms**；
     ups 合计 181.7 → 25.2 ms（7.2×），res 847.3 → 563.7 ms（1.50×），post+tanh 5.4 → 2.0 ms。
   - 数值：vocoder.audio440 max_abs 4.238e-5（≤5e-5）、mean 2.790e-6、cos 1.0；P4 encp/其它子图
     无数值变化；`dotnet test` 83/83 通过。
19. **cfm_step attention 接入 6×16 预打包内核**：
   - `AttentionSgemm` 不再使用通用 `NativeBlas.Sgemm`，每头把缩放后的 Q 存入连续 `[T,64]`，
     K^T 直接打包为 `[T/16][64][16]`，V 按 16 列面板打包为 `[4][T][16]`（全部复用
     ArrayPool 工作区），QK 与 PV 均改走 `SgemmPackedB(maxThreads:1)`，16 头外层并行。
   - T=632 第二次调用 attn 101 → **79.9 ms**，cfm_step 543 → **524.9 ms**；T=173 277 → **267.4 ms**；
     velocity maxabs 5.364e-6 不变。
   - cfm SGEMM 线程数扫描（10/12/14/15/16/17/18）：16 线程最佳，T=632 524.9 → **459–473 ms**，
     T=173 267.4 → **193.8 ms**（18 线程因 AVX2 全核降频反而 662 ms），默认从 12 改为 16。
20. **cfm_step 持久化工作区**：
   - `SafetensorsV5CfmStep` 持有按最大帧数增长的 `CfmWorkspace`（xT/hidden/conv1/2/RoPE/
     norm/qkv/attnOut/proj/inter/ffOut/mod/velT），跨 Step 复用，不再每次调用 new ~32 MB LOH 数组；
     仅最终 `velocity` 返回新数组。
   - T=632 第二次 459–473 → **454.2 ms**；T=173 194 → **184.0 ms**；velocity maxabs 5.364e-6 不变。
21. **第二轮汇总与 ORT 对比（短句「今天天气很不错，我们一起去公园散步吧。」）**：
   - 全 native 后端 + `v5.stream_core_frames_max: 568`（首窗仍 200，短句 3 窗 → 2 窗）：
     **总 7.28 s，RTF 1.61，首块 4.70 s，ASR CER 0.000**（2 chunks，4.52 s 音频）；
     分解 cfm 3874 ms/8、voc 736 ms/2、encp 799 ms/3、cond 312 ms/2、gpt_enc 221 ms、
     gpt_step 2014 ms/113、overlap_wait 1905 ms。
   - `stream_core_frames: 160` + max 568：首块 4.64 s、总 7.28 s、CER 0.000（总耗时持平，
     首块再降 ~65 ms；chunk1 较短，需结合实时播放缓冲权衡）。
   - `stream_core_frames: 120` + max 568：首块 4.08 s、总 6.77 s，但 ASR CER 0.118，
     未通过严格 CER 0 门禁，不推荐。
   - 同机 CPU ORT 基线（config.v5cpu，之前测量）：总 8.76 s / RTF 1.956 / 首块 4.485 s / CER 0。
     当前总耗时 **-17%**、RTF **-18%**；首块已接近（差 ~0.15–0.2 s）。
   - 单模块对比 ORT：vocoder 440 帧 588 ms vs ORT ~1190 ms（2.02×）；cfm_step 632 帧 454 ms vs
     ORT ~550 ms；SSL 263 ms vs ORT ~300 ms；BERT 88.7 ms vs ORT ~60–97 ms；gpt_step 13.8 ms/步 vs
     ORT ~28 ms/步；v5_encp 212 ms/次。
22. **P6 2D SGEMM 通用化 + CPU 拓扑调查 + 加载期 warmup（agy 实现）**：
   - `NativeBlas.Avx2SgemmPackedB` 改为通用 2D `(mBlocks × nBlocks)` 划分，按 `mb*n + 2*nb*m`
     流量模型选格点（2×8/4×4 等），块内 `pc -> ic(MC=120) -> jp -> ip` 保持 packed A/B 在缓存；
     小 M 2D 逻辑保留。
   - 实测：cfm_step T=632 547.6 → **422.0 ms**（qkv 139→122、ff 185→150）；T=173 266.8 → **151–154 ms**；
     encp Tp=8/Tt=10 67 → 55 ms；SSL 347.5 → 278.3 ms。18 线程 2D 下 632×3072×1024 可达 885–908 GFLOPS，
     但 cfm 全链仍以 16 线程（419 ms）优于 18 线程（487 ms）。
   - CPU 拓扑：18 物理核无 HT、单 NUMA、统一 45 MB L3；实测双 ring 延迟差（核 0..8 互访 73–87 ns，
     跨到 11..17 约 100–136 ns），但单 ring 9 核仅 ~570–600 GFLOPS，不如 16 核 ~785–827 GFLOPS；
     2D 分块已隔离跨线程写共享，不强制线程亲和性，保留 OS 全核调度。
   - 加载期 `WarmUpNativeV5`（默认开，`ASTRATTS_NATIVE_WARMUP=0` 关闭）：对 gpt_encoder/cfm_cond/
     cfm_step/encp/vocoder/bert 小输入预热，约 405–439 ms；短句首窗 cfm 1887 → 1820 ms、首块 4516 → 4379 ms，
     稳态 1606–1659 ms（~402–415 ms/步）。
   - 短句 adaptive max=568 实测：总 **6.74 s**，RTF **1.547**，首块 **4.39 s**（已快于 ORT 4.485 s），
     ASR CER 0.000；长句 10.28 s 音频总 **12.20 s**，RTF **1.187**，首块 4.93 s，CER 0.000。
   - 数值与 P5 后逐比特一致，`dotnet test` 83/83 通过。
23. **P7 `gpt_step` 量化 GEMV 重写 + cfm 细节优化**：
   - `SafetensorsGptStep`（agy 实现）：4-row 预打包 `[out/4][in/32][4][32]` +
     `Avx2.MultiplyAddAdjacent(pairs, ones16)` 一步完成 int16→int32 归约（保持 vpmaddubsw 饱和语义）；
     单步作用域 spin-barrier 线程池（默认 4T，步间阻塞在 ManualResetEventSlim，步内零休眠）；
     单遍顺序注意力（validLen>=65 时按 KV 行切片并行，Dot32Ptr/PV AVX2+FMA）、持久化零分配工作区、
     向量化激活与 LayerNorm。
     实测：validLen 33 11.40 → **3.02 ms**（4T，3.77×；6T 2.54 ms）；validLen 483 24.48 → **5.43 ms**（4.51×）；
     NativeParity avg10 13.1 → **6.7 ms**（含 ~4 ms 参考文件磁盘读，纯计算 ~3 ms）；topk 50/50、
     k_new/v_new 2.38e-6/2.15e-6 不变。
   - `SafetensorsV5CfmStep`：attention softmax 用 `Vector256<double>` 向量化求和；GroupedConv 改用
     ArrayPool 并清零 padding（避免池化脏数据产生 NaN）；新增 `Warmup(632)` 预分配持久化工作区与
     attention ArrayPool；加载期调用。T=632 419 → **404.8 ms**（attn 84 → 75.7 ms），T=173 ~154–170 ms；
     velocity maxabs 5.364e-6 不变。`dotnet test` 83/83 通过。
24. **P8 冲 RTF < 1（warmup + cfm 细节 + 流式尾窗吸收）**：
   - `cfm_cond`：持久化工作区 + 深度卷积寄存器累加 + `Gelu256` 向量化；173 帧首调 73.3 → 47.5 ms、
     热态 45.5 → **22.9 ms**；新增 `Warmup(1000)`。
   - `cfm_step`：attention 改 query tiling（60 行一块、持久工作区）、softmax 不再写回归一化分数而是
     PV 后按行乘 1/sum（消除一遍 T×T 读写）、K^T 打包用 AVX2 8×8 转置、GroupedConv 直接 AVX2 卷积
     + 代数化简的 `x*tanh(softplus(x)) = x*(1 - 2/(u²+2u+2)), u=e^x` 向量化激活；热点方法加
     `AggressiveOptimization`；加载期 `Warmup(1000)` + 真实 1000 帧 Step 预热（预热总计 ~1.6 s）。
     T=632 ~400 ms，T=173 146 ms，T=872 ~556 ms；velocity maxabs **5.722e-6**（≤1e-5）。
   - `gpt_step` 默认 6 线程；e2e 实测 ~4.4 ms/步（456–503 ms/103–115 步，原 ~17 ms/步）。
   - `V5Streaming`：EOS 时若剩余帧 ≤ core+future（且不超上下文上限）直接吸收进当前窗，避免为几帧
     尾音再开一个带完整 420 帧参考的窗口（如 572 帧短句曾多花 1.1 s 的 4 帧尾窗）。
   - 实测（`v5.stream_core_frames: 568`，短句单窗/长句两窗）：
     • 短句 4 次：总 4.20 / 4.15 / 4.33 / 4.31 s，音频 4.32 / 4.12 / 4.60 / 4.68 s，
       **RTF 0.972 / 1.006 / 0.942 / 0.921（中位数 0.957）**，ASR CER 均 0.000；首块 4.1–4.3 s。
     • 长句：10.20 s 音频总 **8.586 s**，**RTF 0.842**，首块 5.42 s，ASR CER 0.000。
   - 说明：短句 RTF<1 依赖 `stream_core_frames: 568`（首窗变大、首块变慢但换得单窗；默认 200 +
     max=568 的 2 窗自适应短句 RTF ~1.29）。已在本地 `resources/models_v2/v5opt/config.json` 设为 568。
   - 数值全部门禁通过，`dotnet test` 83/83 通过。
25. **v2ProPlus 全 native 非流式（无 ONNX）**：
   - 新增 `AstraTTS.Inference/SafetensorsSovits.cs`（`ISovits`）与
     `tools/converter/sovits_safetensors.py`：543 个 F32 tensor / 337 MB，折叠 weight_norm，
     实现 ref_enc + sv_emb/PReLU/ge_to512 + codebook×2 + Conformer enc_p/MRTE + 4 层 flow 反向 +
     32 kHz VITS Generator；`noise_scale=0` 与 `sovits.onnx` 对拍 audio maxabs `4.9e-6`、cos 1.0。
   - 新增 `SafetensorsGptStepF32.cs`（`IGptStep`）：24 层 F32 GPT 单步，8 线程 spin pool，
     权重按 `[out,in]` 存储做 AVX2/FMA 点积；与 `gpt_step.onnx` 两步对拍 topk 50/50、
     k/v_new maxabs `7.6e-6`/`5.2e-6`，约 7.9–9.9 ms/步（含 315 MB 权重流式读取）。
   - 转换器：`vq_encoder_safetensors.py` 兼容 v2ProPlus F32 命名；`gpt_step_safetensors.py` 自动识别
     V5 int8 / v2ProPlus F32；`SovitsBackend: safetensors` 接入 `InferenceEngineV2.RunSoVITS`；
     `SafetensorsGptStepLoader.LoadAny` 按 schema 选择 int8/F32 实现；加载期 `WarmUpNativeV2` 预热
     gpt_encoder/gpt_step/sovits/ssl/vq（~0.8 s）。
   - 端到端（`test_models/exp_native/config.v2native.yaml`，全部 6 个后端 safetensors）：
     • 短句 `--bench 1`：total 2378 ms / audio 4.24 s / **RTF 0.561**（frontend 93, gpt_step 835/106 步
       7.88 ms/步, sovits 1234）；单次 `PredictAsync` 2834 ms，ASR CER 0.000。
     • 长句 `--bench 1`：total 5746 ms / audio 10.84 s / **RTF 0.530**（gpt_step 2431/271 步
       8.97 ms/步, sovits 2943）；单次 5809 ms，ASR CER 0.000。
     • 同机同句全 ONNX 基线单次 6266 ms（CER 0.000）。
   - 数值门禁：SSL `9.8e-6`、VQ 24/24 codes、GPT Step F32 topk 50/50 / k/v `7.6e-6`/`5.2e-6`、
     SoVITS audio `4.9e-6`；`dotnet test` 83/83。
26. **P9 与 agy 协作再优化（V5 全 native 稳定 RTF < 1）**：
   - 改动：
     • `NativeBlas`：新增融合多 tap `SgemmPackedBTaps`（每 worker 的 C tile 跨 tap 驻留 L2，
       消除逐 tap xTap 复制与多次并行区）、4×24 微内核与 `mcSub<=180`、修复 `KernelGenericPacked`
       单遍路径；保留原 10 参数 `SgemmPackedB`（反射兼容），11 参数偏移版改名 `SgemmPackedBOffset`。
     • `Layers.cs`：Conv1d/ConvTranspose1d 的 WaveNet/vocoder 多 tap、4×24 分块与 tileFrames
       修正，消除 460 帧声码器的性能悬崖。
     • `cfm_cond`：持久工作区 + 向量化深度卷积/GELU，892 帧热态 45.8 → **26.9 ms**；
       e2e cond 122–151 ms → **28–39 ms**。
     • `cfm_step`：attention/GroupedConv/softmax 细节与工作区复用，T=832 **535 → 499.6 ms**
       （qkv 150.1 / attn 110.3 / out 49.3 / ff 189.6）。
     • `v5_encp`：WaveNet 全程时间主序 `[T,C]` + ArrayPool 复用（消除 8 层层间转置/分配），
       线程上限 16，带内容校验与锁的单槽 ge/feaRef 缓存（返回 clone）；Tp=105/Tr=500 首次
       184–193 ms，NativeParity 热态（命中缓存）85 ms，e2e 2 次调用 268–278 ms。
     • BERT/SSL/GPT Encoder SGEMM 线程上限 12 → 16（BERT seq32 55.8 → 51.5 ms，
       SSL 4.2 s 145.5 → 132.9 ms）。
   - 洁净负载端到端（`config.v5native_all.yaml`，`stream_core_frames=568`，短句单窗/长句两窗）：
     • 短句 3 次：总 4299 / 3777 / 3938 ms，音频 4.84 / 4.08 / 4.52 s，
       **RTF 0.888 / 0.926 / 0.871（中位数 0.888）**；首块 3.8–4.3 s；
       其中 2 次 CER 0.000，1 次尾部随机采样误识别 CER 0.1176（ASR 门禁 passed=true）。
     • 长句：10.32 s 音频总 **8034 ms**，**RTF 0.778**，首块 5.14 s，CER 0.000。
     • 所有测量轮 RTF 均 < 1（短句 0.87–0.93，长句 0.78）。
   - 数值门禁全部通过：cfm_cond 7.15e-6、cfm_step velocity 5.72e-6、encp 6.21e-5/6.01e-5、
     vocoder 4.24e-5、bert 5.34e-5、ssl 7.69e-6、gpt k/v 9.89e-6/9.54e-6、gpt_step topk 50/50、
     vq 110/110；`dotnet test` 83/83。
27. **v2ProPlus 原生流式与共享内核优化（与 agy 协作）**：
   - 流式实现：`ISovits.CreateStream` / `IVitsStream.Push` 按 utterance 缓存
     ref_enc+sv_emb+PReLU+ge512 与 text 编码；每块对已收到的全部 codes 重算 enc_p+flow
     （保持 Conformer/MRTE 全局注意力与非流式一致，per-absolute-frame 噪声保证重叠窗一致），
     仅对占大头的 VITS decoder 做滑窗（默认左上下文 12 codes、重叠 2 codes 等功率交叉淡化，
     `ASTRATTS_V2_STREAM_CONTEXT/OVERLAP/LOOKAHEAD` 可调）；`InferStream` 接入原生分支，
     支持后台单深度重叠（Chunk 1 同步满线程、Chunk 2..N 以 `ProcessorCount-8`（18 核=10）线程
     与 gpt_step 并行，EOS 冲刷切回满线程；`ASTRATTS_V2_SOVITS_THREADS` 可覆盖），
     ONNX / speed!=1 仍走原全前缀回退。
   - agy 共享内核与 SoVITS 优化：
     • `Layers.cs`：Conv1d/ConvTranspose1d 增加可选 `maxThreads`；ConvTranspose1d 预打包快速路径
       从 `kernel==2*stride` 泛化到任意 `kernel%stride==0`（tapsPerPhase=1/2/4，新增
       `ScatterStride2Multi`/通用 `ScatterGeneral`），v2ProPlus ups 2+3+4 提速 **8.0–9.5×**；
       `ForwardFusedAvx` 对 `inChannels<=192` 用 tileFrames=216（stage1 res full 396→340.6 ms，
       win36 119.9→87.2–89.1 ms）。
     • `SafetensorsSovits.cs`：`DecodeWorkspace` 持久 ArrayPool 工作区（流式跨块复用）、
       VitsResBlock1.ForwardInto 残差融合 + branch2 原地复用、并行 AVX2 cond/Add/Scale/Leaky/Tanh、
       EncodeZ/FlowReverse/FlowWn 去分配与次正规数 flush、行主序 AVX2 FlipChannels、
       预计算交叉淡化窗、`IThreadedVitsStream.MaxThreads` 动态限流。
     • `InferenceEngineV2.cs`：`pendingSovits` 后台重叠与 `DrainSovitsAsync`；首块大小保持
       chunkSize=24（实验发现 lookahead=0 时 12/16 的首块切缝落在开篇词会触发 “今天春季” 误识别，
       回退 24 后 9/9 次短句 CER 0.000；`ASTRATTS_V2_FIRST_CHUNK` 可覆盖）。
   - V2Parity 隔离（codes=120）：基线 `4fdb1a2` full 1453.4 ms / stream 2108.4 ms（dec 1374.2 ms）
     → 最终 **full 946.7 ms（−34.9%）/ stream 1359.8 ms（−35.5%）**；非流式 SoVITS 对 ONNX
     max_abs `4.932e-6`、cos 1.0；V2Parity PASS。
   - 洁净负载端到端（`config.v2native.yaml`，默认参数，无 env 覆盖）：
     • 流式短句 3 次：首块 1071 / 1058 / 1025 ms，总 2958 / 2712 / 2746 ms，音频
       4.76 / 4.12 / 4.28 s，**RTF 0.621 / 0.658 / 0.642**；SoVITS 1852 / 1656 / 1700 ms（4 calls），
       overlap_wait 502 / 563 / 601 ms；ASR CER 0.000 / 0.000 / 0.0588（尾字随机采样，passed=true）。
       agy 洁净轮次短句 RTF 0.605–0.645、首块 1117–1120 ms，3/3 CER 0.000。
     • 流式长句 3 次：首块 1200 / 1342 / 1215 ms，总 4792 / 5046 / 5012 ms，音频
       9.76 / 10.28 / 10.72 s，**RTF 0.491 / 0.491 / 0.468**；SoVITS 3572 / 3679 / 3794 ms（5 calls），
       overlap_wait 911 / 612 / 538 ms；ASR CER 全部 0.000。agy 洁净轮次长句 RTF 0.465–0.484、
       首块 1205–1230 ms（3 次中 1 次首字 “在→家” CER 0.025，passed=true）。
     • 非流式（共享内核优化后）：短句 `--bench 1` 总 2123.7 ms / 4.60 s / **RTF 0.462**
       （gpt_step 900.4 ms/115 步 7.83 ms/步, sovits 914.6 ms），CER 0.000；长句 4573.1 ms / 10.88 s /
       **RTF 0.420**（gpt_step 2291.6 ms/272 步 8.43 ms/步, sovits 1833.6 ms），CER 0.000。
   - 回归验证：V5 NativeParity + compare_refs 全部门禁通过（vocoder 4.274e-5、cfm_step 5.722e-6、
     encp 6.208e-5/6.008e-5、gpt_step topk 50/50、vocoder 609.9 ms）；V5 流式短句 RTF 0.880 /
     长句 RTF 0.781，CER 均 0.000；`dotnet test` 83/83。
28. **V2 引擎去除 ONNX Runtime 路径，safetensors 成为默认且唯一后端**：
   - `InferenceEngineV2` / `InferenceEngineV2.V5Streaming` 删除全部 `InferenceSession`、
     `NamedOnnxValue`、DirectML/CoreML、ONNX 桶、ONNX GPT KV cache 与 `OnnxV5VocoderAdapter`，
     不再引用 `Microsoft.ML.OnnxRuntime`；仅保留 native 后端与引擎自持的 `[24,1,1024,512]` slot KV cache（§39 起）。
   - 删除 V5 的非条件外提/桶/mask 分支：V5 固定走 `cfm_cond.safetensors` + `cfm_step.safetensors`
     条件外提、`v5_encp` / `v5_frontend` / `vocoder.safetensors`；v2ProPlus 固定走
     `sovits.safetensors` + `sv_emb.npy`（`sv.onnx` 路径移除）。
   - `TTSConfig` 全部 11 个 Backend 默认改为 `safetensors`，`UseEngineV2` 默认改为 `true`；
     若配置显式指定 `onnx` 或其他未知值，`LoadModels` 抛出 `InvalidDataException` 并提示已移除 ORT。
     `TtsEngineV2` 始终加载 native BERT（优先 `shared/v1_extra/bert/bert.safetensors`，否则模型目录）。
     旧 V1 引擎（`UseEngineV2=false`）仍保留 ORT 作为兼容路径；`config.template.yaml` 已更新注释与默认值。
   - 测试：新增 `TestInferenceEngineV2_RejectsOnnxBackend`；V5 pipeline/streaming fixture 测试改为
     native 后端并与 ORT 参考比较相关性/RMS（F32 累加顺序差异导致 max-abs 在 CFM/声码器相位敏感下放大：
     turbo cos 0.99991 / rms 3.7e-4，dev cfg1.3 cos 0.99773 / rms 3.2e-3）；
     `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**84/84 通过**；无 V5 safetensors 目录时 80 通过 / 4 跳过。
   - 默认配置（无任何 Backend 覆盖）CLI 验证：v2ProPlus 短句流式首块 1123 ms / 总 2854 ms /
     4.56 s 音频 / RTF 0.626，ASR CER 0.000；V5 短句流式首块 4046 ms / 总 4048 ms /
     4.64 s 音频 / RTF 0.872，ASR CER 0.000；加载日志全部为 safetensors，无 ONNX session。

---

## 7. 还能往哪走

| 方向 | 预期收益 | 代价 |
| :--- | ---: | :--- |
| **CPU/native 自适应流式窗口**（首窗 200，后窗 `stream_core_frames_max=568`） | 单次 A/B：总耗时约 −22%、cfm −32%，首块几乎不变 | 需空闲负载下重复；存在长窗播放缓冲断流风险，DML 固定桶路径维持单形状 |
| **V5 safetensors 整链（全部 10 个子图 native，无 ONNX）** | 第一轮优化后短句总耗时 11.52 s / RTF 2.67 / 首块 6.13 s，ASR CER 0.000；cfm_step 632 帧约 0.75 s（已接近 CPU ORT ~0.55 s），v5_encp 392 ms；全部数值对齐通过 | 已切换为 V2 默认且唯一路径（§28）；旧 V1 仍保留 ONNX 兼容路径 |
| CFM 参考前缀 KV 缓存 | **非严格等价，当前不做** | DiT 双向注意力和跨区位置卷积使 prefix 隐藏态依赖目标帧 |
| 增量 encp（只重算新增 token） | **结构上不成立** | v5_encp 含全序列注意力/交叉注意力，不能用局部卷积感受野推导增量等价 |
| AdaLN 门控融合（6 路 Slice + Mul/Add → 一次） | cfm 单步 ~−6% | 导出图重写 |
| 把 encp 也搬到 GPU（现在 CPU 上 145 ms/窗口，还和 gpt_step 抢核） | 流式总耗时 −5~8% | encp 形状随窗口变，要同时定长分桶 |
| 流式窗口调小（首块 66 token → 更早出声） | 首音延迟 | 上下文变短、韵律变差、总耗时 +5~8% |
| 流式窗口调大（`stream_core_frames` 300~400） | 总耗时 −5~8%（ref 重算变少） | 首音晚 0.5~0.7 s |
| cfm 只算目标帧（注意力是全序列，做不到；只能省输出投影 ~0.5%） | ~0 | 已判死（§6.5） |
| 静态 QDQ int8（VNNI/AMX 机器；本机 Haswell 只能 AVX2） | gpt_step 再 −20~30% | 需校准集 + 精度门禁 |
| 把 slot 版/量化直接做进 `v5_export.py`（现在是后处理脚本） | 不省时间，只省步骤 | 导出器改动 + 重跑导出 |
| ~~继续做小算子融合 / CSE~~ | 实测 −2%（§6.9） | 已否决 |

### 已完成（留档）

| 方向 | 结果 |
| :--- | :--- |
| 流式下 cfm/vocoder（GPU）与下一窗口 AR（CPU）异步重叠 | 已完成，§6.8 ①：−12%，但让后续两项收益可叠加 |
| gpt_step 只回新帧 + 引擎自持 cache（`OrtIoBinding` 零拷贝） | 已完成，§6.8 ④：19.4 → 13.5 ms/step |
| gpt_step 动态 INT8 | 已完成，§6.8 ③：23.7 → 19.4 ms/step |
| attention 融合成 `com.microsoft.MultiHeadAttention` | 已完成，§6.9：逐比特等价，cfm 单步 −5%（预估的 −18% 不成立） |
| 一句只用一个 DirectML 形状 | 已完成，§6.8 ②：cfm 270 → 161 ms/call |
| 逐图自旋（gpt_step） | 已完成，§6.8 ⑤：13.6 → 11.0 ms/step |
| V5 vocoder 转 safetensors + 手写 C# Generator | 194 个 F32 权重；InferRef 对齐通过；短句 ASR CER 0.000 |
| 纯托管 AVX2/FMA SGEMM + 融合 direct Conv1d | 440 帧 4.30 s → **1.157 s**（18 线程，无 BLAS）；OpenBLAS 构建 1.185 s；InferRef 2e-5 通过；§6.12 |
| V5 frontend + vq_encoder 纯托管实现 | 数值对齐通过；VQ codes 110/110 一致；全 native 短句 ASR CER 0.000；新增两个转换脚本与后端配置 |
| cfm_cond + ssl（HuBERT）纯托管实现 | cfm_cond maxabs 8.1e-6；ssl maxabs 8.0e-6、cos 1.0；全 native 短句 ASR CER 0.000；性能待优化（§6.12.7） |
| RoBERTa/BERT 纯托管实现 | hidden maxabs 6.5e-5、cos 1.0；phone_features vs FP16 maxabs 5.0e-2、cos 0.99999949；全 native 短句 ASR CER 0.000；性能待优化（§6.12.7） |
| GPT Encoder 纯托管实现 | topk_values maxabs 1.8e-5、indices 50/50 一致；k_cache/v_cache maxabs 1.5e-5、cos 1.0；全 native 短句 ASR CER 0.000；性能待优化（§6.12.8） |
| GPT Step 动态量化纯托管实现 | topk_values maxabs 1.1e-5、indices 50/50 一致；k/v_new maxabs 2.4e-6；约 12.6 ms/步（快于 ORT）；全 native 短句 ASR CER 0.000（§6.12.9） |
| V5 CFM DiT 纯托管实现 | velocity maxabs 5.6e-6、cos 1.0；全 native 短句 ASR CER 0.000；性能待优化（§6.12.10） |
| CPU 无定长桶时自适应流式 core | 单对实验：200→max568，6 窗→3 窗，总 17.79→13.96 s，首块 5.08→5.16 s，CER 0.000；重复实验遇后台 stress 失败，先作为初步结果 |

---

## 29. Vulkan GPU 后端（M0：基础设施 + 能力探针 + GEMM 微基准）

按 roadmap 第 4 步，新增纯托管 `AstraTTS.Vulkan` 项目（`Vortice.Vulkan 3.4.0`，无原生 DLL，动态加载系统 Vulkan loader，不依赖 Vulkan SDK；SPIR-V 离线编译并嵌入 DLL）。完整设计与结果见 `docs/VULKAN_BACKEND.md`。

**M0 实测（Intel Arc A770 16GB，Vulkan 1.4.364 / 驱动 101.9261）：**
- A770 在 Vulkan 下支持 Cooperative Matrix 组合：`M8 N8 K16 FP16→F32`、`M8 N8 K16 BF16→F32`（另有 int8/uint8 8×8×32）；默认 subgroup=32，SLM 48 KB。
- 简单 64×64 分块 F32 GEMM 在 1000×3072×3072 达 **~4.0 TFLOPS**（GPU timestamp 中位 4.74 ms）；
- Cooperative Matrix FP16/BF16 GEMM（8×8×16，4 子组/64×64 workgroup，直接全局 load 的 M0 基线）在 1000×3072×3072 达 **~19.3 TFLOPS 有效吞吐**（0.977 ms），约 F32 的 4.8×；
- 数值：小形状完整对拍 F32 max_abs 1.6e-7、FP16 vsF32 relL2 2.7e-4（vs量化参考 ~1e-7）、BF16 vsF32 relL2 2.1e-3（vs量化参考 ~1e-7），cos ≥ 0.999998；
- `ASTRATTS_VK_VALIDATION=1` 完整 benchmark **Validation Error = 0**；
- 构建 0 错误，`dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**89/89 通过**（新增 5 个 Vulkan M0 SkippableFact 测试）。
- 说明：M0 的 CM GEMM 是直接全局 `coopMatLoad` 的基线，未做 shared-memory staging/double buffer/tile 优化，19.3 TFLOPS 仍有提升空间；Transfer 队列异步重叠推迟到 M5，当前只用单 Compute 队列。用户已确认 `gpt_encoder` 加入首批 GPU 模块，M5 允许测试 V5 小首窗（core=160..200）。

下一步 M1：生产化 Arena/PipelineCache/同步与 B1–B3 通用算子 + 优化 CoopMat GEMM；随后 M2 迁移 V5 `cfm_step` + `cfm_cond`。

## 30. Vulkan M1：生产化引擎 + B1–B3 通用算子 + GEMM 优化

M1 已完成（与 agy 协作优化 GEMM，完整报告 `test_outputs/agy_vulkan_m1_perf.md`）：
- **执行引擎**：`VulkanArena`（Weight/Workspace）、`VulkanBufferSlice`、`VulkanPipelineCache`（持久化）、`VK_KHR_push_descriptor` 多 dispatch 图、`VulkanGraphRecorder`、`SyncRoot` 提交锁、barrier 辅助；修复 `VulkanBuffer.Size` 逻辑大小以消除 VUID-00342。
- **B1–B3 算子**：fill/copy/transpose2d/convert BF16/FP16/layernorm/modulate/bias_act（GELU-tanh/erf、SiLU、LeakyReLU、tanh、sigmoid）/axpy/matvec/denorm_mel + GEMM 封装；11 个新 shader。
- **GEMM 优化**：FP16/BF16 CoopMat 改 1×8 subgroup 布局、BK=16 双缓冲 SLM（9,216 B，1 barrier/step）、uvec4 直写 SLM、紧凑 unroll-2；F32 改 sA 转置 + 奇步长 padding + 全 tile 快路径。
- **A770 实测（M0 → M1）**：
  - FP16 CM 832×3072×3072：0.957 → **0.632 ms**，16.40 → **24.85 TFLOPS**（1.52×）；1000×3072×3072：0.980 → **0.802 ms**，19.26 → **23.52 TFLOPS**；
  - BF16 CM 832×3072×3072：0.959 → **0.638 ms**，16.38 → **24.61 TFLOPS**；1000×3072×3072：0.973 → **0.785 ms**，19.40 → **24.05 TFLOPS**；
  - F32 832×3072×3072：3.855 → **2.373 ms**，4.07 → **6.62 TFLOPS**；1000×3072×3072：4.668 → **2.974 ms**，4.04 → **6.35 TFLOPS**；
  - 9 形状几何平均：F32 **~1.83×**、FP16 CM **~1.85×**、BF16 CM **~1.83×**；
  - 隔离探针：纯寄存器 `coopMatMulAdd` 达 **95–99 TFLOPS**（XMX 上限），但真实 SLM 加载 + barrier 后最终 ~24 TFLOPS；128×128 大 tile 因 128-GRF 溢出与 SLM 占用阶梯反而降至 5–12 TFLOPS，M1 不采用。
- **验证**：Vulkan 测试共 **12 个**（新增 7 个算子/arena/cache/graph 测试），`ASTRATTS_VK_VALIDATION=1` 下 12/12 通过且 **Validation Error = 0**；完整 vkbench validation 0 Error；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**96/96 通过**；solution build 0 错误。
- **下一步 M2**：按确认顺序迁移 V5 `cfm_step` → `cfm_cond` → `vocoder` → `v5_encp` → `gpt_encoder`，再 v2ProPlus `sovits`；接入 `V2Accelerator` 配置（M0–M4 默认 cpu）。

## 31. Vulkan M2：V5 cfm_step + cfm_cond 迁移与引擎接线

M2 完成：V5 的 `cfm_cond` 和 `cfm_step` 已由 Vulkan F32 后端实现，并接入 `V2Accelerator` 配置与引擎。

- **配置**：`V2Accelerator`（`cpu` 默认 / `auto` / `vulkan`）、`VulkanDeviceIndex`、`VulkanValidation`、`VulkanModules`（`cfm`/`cfm_cond`/`vocoder`/`encp`/`gpt_encoder`/`sovits`）、`VulkanFallbackToCpu`（默认 true）、`VulkanPrecision`（M2 仅 `f32`）；`VulkanRuntime` 共享 context/pipeline cache/ops；`InferenceEngineV2.LoadModels/WarmUpNativeV5/ShareModelsFrom/Dispose` 已接线；未迁移模块自动保持 CPU。
- **新增 11 个 F32 shader**：`matvec_bias_f32`、`cfm_pos_add_f32`、`cfm_dwconv7_f32`、`cfm_col_l2norm_f32`、`cfm_grn_apply_f32`、`cfm_residual_bias_f32`、`cfm_proj_final_f32`、`cfm_grouped_conv31_f32`、`cfm_bias_rope_f32`、`cfm_attention_f32`、`cfm_gate_residual_f32`；SPIR-V 共 26 个嵌入 DLL。
- **整图单提交**：`VulkanV5CfmCondition.Compute` 一次录制 4 个 ConvNeXtV2 block + 投影；`VulkanV5CfmStep.Step` 一次录制 input_embed → 2×grouped conv → 22 层 DiT → norm_out → proj_out；static/negative 条件按引用做 2 槽上传缓存，CFG 多步复用。
- **数值（T=173，CPU vs Vulkan F32）**：
  - `cfm_cond` static max `2.623e-6` / rel `3.653e-7` / cos `1.00000000`；negative max `2.623e-6` / rel `4.031e-7`；
  - `cfm_step` velocity max `4.053e-6` / rel `7.254e-7` / cos `1.00000000`；
  - `ASTRATTS_VK_VALIDATION=1` 下 `VulkanCfmTests` 通过，Validation Error = 0。
- **性能（A770，F32，中位数）**：
  - `cfm_cond` T=173：11.30 → **4.50 ms**（2.51×）；T=832：27.97 → **7.89 ms**（3.54×）；
  - `cfm_step` T=173：174.3 → **50.9 ms**（3.42×）；T=632：367.8 → **79.8 ms**（4.61×）；T=832：480.6 → **88.9 ms**（5.41×）。
- **端到端 V5（`V2Accelerator=vulkan`，仅 cfm/cfm_cond 上 GPU）**：
  - 流式短句 4.32 s：总 **2299 ms / RTF 0.532**，首块 2297 ms（gpt_step 481、encp 312、cfm 412/4、cond 9、voc 566），ASR CER **0.000**；
  - 流式长句 10.32 s：总 **4208 ms / RTF 0.408**，首块 2993 ms（cfm 901/8、cond 19/2），ASR CER 0.0286（passed）；
  - 非流式短句：V5 合成 1206 ms / 4.32 s（RTF 0.279），ODE 628 ms，ASR CER **0.000**。
- **测试**：新增 `VulkanCfmTests` 2 个 SkippableFact（T=173，CPU 对齐）；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**98/98 通过**；Release 构建 0 错误。
- **下一步 M3**：迁移 V5 `vocoder`（复用 Arena/GraphRecorder/GEMM/Conv），并与 agy 优化 attention/grouped conv/F32 GEMM、评估 BF16/FP16 精度门禁；之后按顺序 `v5_encp`、`gpt_encoder`、v2ProPlus `sovits`。

## 32. Vulkan M3：V5 vocoder 迁移与引擎接线

M3 完成：V5 48 kHz vocoder 已由 Vulkan F32 后端实现，并接入 `V2Accelerator` / `VulkanModules: vocoder`。

- **新增 5 个 shader**（SPIR-V 共 31 个嵌入 DLL）：`gemm_f32_offset_acc`（A 行偏移 + accumulate 的 F32 tiled GEMM）、`pad_time_f32`（零填充 + 融合 LeakyReLU）、`vocoder_convt_f32`（V5 ConvTranspose1d，kernel=2×stride 预打包 + 融合 LeakyReLU(0.1)）、`add_inplace_f32`、`add_scale_inplace_f32`。
- **`VulkanV5Vocoder`**：全部激活 time-major `[frames, channels]`；Conv1d 逐 tap GEMM（pre 7 taps、90 层 ResBlock 共 630 taps、post 7 taps）；ResBlock1 6 层卷积 ping-pong residual，三分支平均 `(A+B1+U)/3`；整个 `Synthesize` 约 ~1000 dispatch 录进单个 command buffer 一次提交；权重 ~50 MB 常驻显存；workspace 按 frames 复用（~110 MB @ 440 帧）。
- **数值（T=8，CPU vs Vulkan F32）**：max `1.621e-5`，rel `6.821e-6`，cos `1.00000000`；T=440 max `4.447e-5`；T=832 max `6.233e-5`；`ASTRATTS_VK_VALIDATION=1` 下 `VulkanVocoderTests` 通过，Validation Error = 0。
- **性能（A770，F32，中位数）**：
  - `vocoder` T=440：CPU 513.8 ms → **Vulkan 142.9 ms（3.59×）**；
  - `vocoder` T=832：CPU 1112.0 ms → **Vulkan 259.7 ms（4.28×）**。
- **端到端 V5（`VulkanModules: [cfm, cfm_cond, vocoder]`）**：
  - 流式短句 4.60 s：总 **1822 ms / RTF 0.396**，首块 1820 ms（gpt_step 505、encp 276、cfm 434/4、cond 10、voc **177**），ASR CER **0.000**；
  - 流式长句 10.88 s：总 **3314 ms / RTF 0.305**，首块 2467 ms（gpt_step 1381、encp 588、cfm 925/8、cond 20/2、voc 386/2），ASR CER **0.000**。
- **测试**：新增 `VulkanVocoderTests` 1 个 SkippableFact；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**99/99 通过**；Release 构建 0 错误。
- **下一步 M4**：迁移 V5 `v5_encp`；与 agy 优化 vocoder 多 tap 融合/ConvT tile 与 CFM attention/grouped conv，评估 BF16/FP16 门禁；之后 `gpt_encoder`、v2ProPlus `sovits`。

## 33. Vulkan M4：V5 v5_encp 迁移与引擎接线

M4 完成：V5 `v5_encp`（RefEncode + DecodeEncp）已由 Vulkan F32 后端实现，并接入 `V2Accelerator` / `VulkanModules: encp`。

- **新增 6 个 shader**（SPIR-V 共 37 个嵌入 DLL）：`encp_attention_f32`（通用多头 + Conformer 相对位置窗口 + 交叉注意力）、`bias_mish_f32`、`glu_add_f32`、`wn_gate_f32`、`wn_add_split_f32`、`upsample2_f32`；同时修复 GLSL `tanh` 在 |x|>~44 时产生 NaN 的驱动问题（`bias_mish`/`wn_gate`/`bias_act` 对 tanh 输入 clamp 到 [-20,20]）。
- **`VulkanV5Encp`**：292 个权重 ~180 MB 常驻显存；全部激活 time-major；RefEncode（704→128 Mish ×2、2×Conv1dGLU k5、2 头自注意力、fc 残差、128→512 平均池化 ge）；DecodeEncp（codebook gather + ×2 → ssl_proj → Conformer encoder_ssl 3 层 / encoder_text 6 层 → MRTE 4 头交叉注意力 + `o+c_pre+ge` → encoder2 3 层 → bridge + LeakyReLU(0.01) → ×2 → WaveNet 8 层 k5 门控 + res/skip + proj）；缓存行为与 CPU 一致（referSpec→ge，prompt→feaRef，流式仅重算 feaTodo）。
- **数值（Tp=105, Tr=210, Tt=116, Pp=18, Pt=36，含缓存热路径）**：`feaRef` max `5.633e-6` / rel `2.255e-6` / cos `1.0`；`feaTodo` max `5.692e-6` / rel `2.240e-6`；`ge` max `7.153e-5` / rel `6.444e-7`；真实 `normal.wav` 谱 + engine token 序列下 ref max `9.537e-7`、todo max `8.345e-7`、ge max `5.215e-7`；`ASTRATTS_VK_VALIDATION=1` 下 `VulkanEncpTests` 通过，Validation Error = 0。
- **性能（A770，F32，Tp=105, Tr=500）**：cold 155.7 → **55.3 ms（2.82×）**；warm（仅 feaTodo）75.6 → **26.2 ms（2.89×）**。
- **端到端 V5（`VulkanModules: [cfm, cfm_cond, vocoder, encp]`）**：
  - 流式短句 4.08 s：总 **1541 ms / RTF 0.378**，首块 1539 ms（gpt_step 463、encp 81/2、cfm 412/4、cond 9、voc 159），ASR CER **0.000**；
  - 流式长句 11.56 s：总 **4642 ms / RTF 0.402**，首块 3233 ms（gpt_step 2519、encp 130/3、cfm 1302/12、cond 32/3、voc 453/3），ASR CER **0.000**。
- **测试**：新增 `VulkanEncpTests` 1 个 SkippableFact（含 engine-like 尺寸、两次调用缓存热路径）；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**100/100 通过**；Release 构建 0 错误。
- **下一步 M5**：迁移 V5 `gpt_encoder`；与 agy 优化已迁移内核并评估 BF16/FP16 门禁；重新评估 V5 小首窗；之后迁移 v2ProPlus `sovits`。

## 34. Vulkan M5：V5 gpt_encoder 迁移与引擎接线

M5 第一步完成：V5 `gpt_encoder`（24 层 GPT 文本编码器）已由 Vulkan F32 后端实现并接入 `V2Accelerator` / `VulkanModules: gpt_encoder`。

- **新增 3 个 shader**（SPIR-V 共 40 个）：`gpt_attention_f32`（16 头×32，text 双向 + audio 因果在线 softmax）、`gpt_cache_kv_f32`、`gpt_embed_f32`（embedding gather + BERT 投影 + bias + 位置 alpha）；复用 `transpose2d_f32` / `gemm_f32` / `bias_act_f32` / `cfm_residual_bias_f32` / `layernorm_f32` / `fill_f32`。
- **`VulkanGptEncoder`**：296 个权重张量 ~300 MB 常驻显存；24 层（in_proj 512→1536、out_proj、FFN 512→2048 ReLU→512、residual+LayerNorm eps 1e-5）、text/audio 位置嵌入、最终 `[1,1025]` logits + CPU top-50；K/V cache 输出 `[24,1,rows,512]`，`rows=max(1024,T+P)`（引擎 `TrimCache` 兼容；CPU 为 2000），padding 行 GPU 清零；整图（~293 dispatch）录进单个 command buffer。
- **数值（Validation Error=0）**：T=12/P=20 topk indices **50/50**，topk max `1.097e-5` / rel `5.916e-7`，KCache rel `5.360e-7`、VCache rel `6.427e-7`（cos 1.0）；T=105/P=36 topk **50/50**，max `1.121e-5` / rel `1.752e-6`，KCache rel `6.256e-7`、VCache rel `8.386e-7`。
- **性能（A770，F32，含 cache 分配/下载）**：T=12/P=20 CPU 28.8 → Vulkan 32.6 ms（0.88×，小 L 固定开销主导）；T=105/P=36 **115.9 → 32.7 ms（3.54×）**；T=160/P=60 **154.7 → 37.2 ms（4.16×）**。
- **端到端 V5（`VulkanModules: [cfm, cfm_cond, vocoder, encp, gpt_encoder]`）**：
  - 流式短句 4.44 s：总 **1495 ms / RTF 0.337**，首块 1493 ms（gpt_enc 45、gpt_step 534/111、encp 82/2、cfm 446/4、cond 8、voc 173），ASR CER **0.000**；
  - 流式长句 9.64 s：总 **2628 ms / RTF 0.273**，首块 2030 ms（gpt_enc 64、gpt_step 1163/241、encp 147/3、cfm 877/8、cond 19、voc 348/2），ASR CER **0.000**；
  - 非流式短句 4.04 s：总 1542 ms，ASR CER **0.000**。
- **测试**：新增 `VulkanGptEncoderTests`（T=12/P=20 与 T=105/P=36，校验 topk indices/values、K/V cache 有效行与 padding 零值、x_len/y_len）；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**101/101 通过**；Release 构建 0 错误。
- **M5 剩余**：与 agy 优化已迁移内核、评估 BF16/FP16、复测小首窗；之后迁移 v2ProPlus `sovits`。

## 35. Vulkan M5 优化：gpt_encoder 重写、RCS 队列族、FP16 评估与小首窗

M5 优化完成（与 agy 协作，提交后工作树干净）：

- **gpt_encoder 优化**：Split-K `vec4` F32 GEMM + 融合 reduce/bias/cache/ReLU/residual+LayerNorm + subgroup-32 SLM 分块 attention + 单 command buffer 持久 staging + 紧凑 `[24,L,512]` cache。独立微基准（含 cache 分配/下载，中位）：T=12/P=20 32.6 → **6.1 ms**（相对 CPU 28.1 ms 约 4.6×）；T=105/P=36 32.7 → **10.8 ms**（CPU 80.3 ms，约 7.5×）；T=160/P=60 37.2 → **13.7 ms**（CPU 110.6 ms，约 8.1×）。数值：topk indices 50/50，K/V rel `6.3e-7–8.5e-7`，cos 1.0，Validation Error=0。
- **QueueFamily=0 (RCS) 修复**：A770 驱动 101.9261 的纯计算 CCS 队列（QF=1）在连续 CoopMat dispatch 间有 ~2.5 ms/次停顿（N=20 BF16cm 62.20 ms / 6.2 TFLOPS）；RCS（QF=0）下 N=20 **11.49 ms / 33.64 TFLOPS（5.41×）**，F32 cfm_step T=173 47.3→28.47 ms、T=632 77.2→63.72 ms。`VulkanContext` 已改为优先 Graphics|Compute 队列族。
- **BF16/FP16 门禁评估**：`cfm_step` 混合精度 `fp16_io_f32`（input_embed/proj_out 保留 F32，22 层 DiT 132 个 GEMM 走 FP16 CoopMat）在 T=173/632 下 rel `6.75e-5 / 7.20e-5`、cos 1.0，严格通过 `2e-4 / 0.999999`；RCS 下 T=173/632/832 = 13.21/32.99/41.45 ms，较 M5 基线 **2.13–3.85×**；gpt_encoder 保持 F32（BF16 未过门禁，FP16 topk 漂移且不快）；vocoder stage 3/4 小通道 GEMM 占 49% 时间，优先专用多 tap F32 shader。
- **V5 小首窗**：推荐 `stream_core_frames=160` + `stream_core_frames_max=568`（模型 config.json）。实测短句首块 **1014–1118 ms**（中位 ~1015 ms）、总 1473–1623 ms、RTF 0.316–0.350、CER 0.000（3/3）；长句首块 **1087–1181 ms**（中位 ~1128 ms）、总 2493–2743 ms、RTF 0.263–0.295、CER 0.000（7/7）；对比 core=568 首块 1491/2030–2345 ms。core=200 长句 8 次中 2 次 CER 异常，故选 160/568。
- **验收**：Release 构建 0 错误；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**101/101 通过**；`ASTRATTS_VK_VALIDATION=1` 下 17 个 Vulkan 测试通过、0 Validation Error。

## 36. Vulkan M6：cfm_step FP16 混合精度、attention 优化与 v2ProPlus SoVITS

- **cfm_step FP16 混合精度（fp16_io_f32）**：`VulkanPrecision: fp16/auto` 仅对 V5 `cfm_step` 生效（其余模块 F32，默认 f32）。精度（严格门禁 `rel<2e-4 && cos>0.999999`）：T=1 `rel 1.489e-4`；T=173/632/832 `rel 6.811e-5 / 7.418e-5 / 7.569e-5`，cos 1.0。整步耗时（含 I/O/time_mlp）：T=173/632/832 从 F32 `38.6/64.3/80.6 ms` 降至 **`20.2/35.4/44.2 ms`**（CPU `227.9/377.9/480.6 ms`，约 **10.7–11.3×**）；权重显存 `~1.30 GB → ~958 MB`。
- **cfm_attention 优化**：subgroup-32 SLM 分块 K/V（q2 T≤256 / q4 lazy-max T>256 / portable 回退）；22 层 attention GPU 耗时 T=173 `4.21→0.82 ms（5.13×）`、T=632 `15.20→7.21 ms（2.11×）`、T=832 `19.90→11.30 ms（1.76×）`；F32 cfm_step 精度保持 `rel ~7e-7`。
- **v2ProPlus SoVITS Vulkan**：新增 `VulkanSovits`（ISovits + IThreadedVitsStream 流式）+ 6 个 sovits shader（SPIR-V 总数 55）；~190 MB 权重上传，sv_emb 84 MB 保留 CPU 并行投影/缓存；RefEncode + enc_p(3/6/3 Conformer + MRTE) + 4 Flow blocks + 32kHz decoder（5 级 ConvT rates 10/8/2/2/2，15 ResBlocks k3/7/11）。数值（noiseScale=0）：非流式 max `9.168e-6` / rel `1.197e-3` / cos `0.99999951`；流式 max `8.121e-6` / rel `1.128e-3` / cos `0.99999956`；Validation Error=0。
  - 端到端 V2（default 模型，`VulkanModules: [sovits]`）：非流式短句总 **1765 ms**（CPU 2311 ms），CER 0.000；流式短句首块 **973 ms**、总 **1892 ms**、RTF **0.446**、SoVITS 486 ms/5 calls，CER 0.000；流式长句首块 **1141 ms**、总 **3527 ms**、RTF **0.340**、SoVITS 1062 ms/11 calls，CER 0.000；CPU 对照长句总 5006 ms / RTF 0.469 / SoVITS 3814 ms/5 calls → SoVITS 约 **3.6×**。
- **V5 全 Vulkan + FP16 端到端（core=568）**：短句 4.68 s 总 **1324 ms / RTF 0.283**（首块 1322 ms，cfm 230 ms/4），CER 0.000；长句 3 次 9.32–10.12 s 总 **2190–2234 ms / RTF 0.221–0.231**（首块 1821–1876 ms，cfm 419–436 ms/8），CER 0.000（3/3）。对比 M5 F32 短/长 RTF 0.333/0.283。
- **验收**：Release 构建 0 错误；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**103/103 通过**；`ASTRATTS_VK_VALIDATION=1` 下 19 个 Vulkan 测试通过、0 Validation Error。
- **后续**：cfm_step 常驻 staging/单 cmdbuf（预计再省 ~6–9 ms/step）；attn_norm FP16（省 ~277 MB）；vocoder stage3/4 小通道 Conv1d；SoVITS 内核与流式优化（可交 agy）。

## 37. Vulkan M7：默认 F32 通用着色器路径优化（cooperative matrix 仅显式可选）

- **策略**：默认 `VulkanPrecision: f32` 走跨平台通用着色器；`fp16`/`auto` 仅显式启用 V5 `cfm_step` 的 cooperative matrix `fp16_io_f32`，其他模块保持 F32。M7 全部为 F32 通用路径优化。
- **cfm_step F32（与 agy）**：共享 `gemm_f32` 升级 `vec4 sB` + `vec4` 累加（+19% @1000×3072×3072；10 组奇数边界 rel≤5.78e-7）；`gemm_f32_offset_acc` 同步升级；新增 `cfm_gemm_32x64_f32`（m≤256）、`cfm_layernorm_modulate_f32`（消 45 dispatch/barrier）、`cfm_matvec_bias_f32`（22× attn_norm 2.02→1.53 ms）、`cfm_grouped_conv31_f32` SLM 分块（T=173/632/832 1.64→0.54 / 6.00→0.89 / 7.90→0.98 ms）；`VulkanV5CfmStep` time_mlp 上 GPU、常驻映射 staging 单 submit、scratch 复用。
  - 整步 wall：F32 T=173/632/832 `38.6/64.3/80.6 → 16.4/47.8/61.0 ms`（1.31–2.35×）；FP16 可选 `20.2/35.4/44.2 → 12.2/26.2/32.4 ms`；F32 rel 4.65e-7–5.15e-7、FP16 rel 6.54e-5–7.39e-5（T=1 1.438e-4），cos 1.0。
- **Vocoder/SoVITS 小通道融合 Conv1d**：新增 `conv1d_small_f32`（C≤32，SLM 18.8 KB，>=20 KB 设备启用）与 `conv1d_med_f32`（C≤48，SLM 31 KB，>=32 KB 设备启用），支持 k3/7/11、dilation 1/3/5、pad≤25，单 dispatch 融合 PadTime+多 tap+bias+residual；接入 V5 Vocoder stage3/4（C=32/16）与 SoVITS decoder stage3/4（C=48/24）。
  - Vocoder：T=440 `142.9→107.5 ms`（1.33×，CPU 547.7 ms / 5.09×），T=832 `259.7→193.8 ms`（1.34×，CPU 1159.6 ms / 5.98×），maxdiff 4.43e-5 / 6.21e-5。
  - SoVITS 微基准（noiseScale=0.35）：非流式 codes=32/64/128/256 `58.7/99.6/182.2/347.5 ms`（关 small/med `60.5/104.6/196.1/370.4 ms`）；流式 codes=256 first 47.3 ms / total 764.4 ms（关 `791.2 ms`）。
- **端到端（默认 F32 通用路径）**：
  - V5 F32 core=568：短句 4.56 s 总 **1291 ms / RTF 0.283**（首块 1288 ms，cfm 266 ms/4，voc 133 ms/1），CER 0.000；长句 9.56 s 总 **2227 ms / RTF 0.233**（首块 1841 ms，cfm 614 ms/8，voc 264 ms/2），CER 0.000。对比 M6 F32 短/长 RTF 0.333/0.283。
  - V5 F32 vs FP16 可选：FP16 长句 8.88 s 总 2255 ms / RTF 0.254（首块 2005 ms，cfm 566 ms/8），CER 0.000；FP16 相对 F32 收益已缩小，默认保持 F32。
  - V2 SoVITS Vulkan：短句 4.40 s 总 **2002 ms / RTF 0.455**（首块 1070 ms，SoVITS 438 ms/5），CER 0.000；长句 9.64 s 总 **3227 ms / RTF 0.335**（首块 1034 ms，SoVITS 1127 ms/11），CER 0.000（M6 长句 3527 ms / RTF 0.340）。
- **验收**：Release 0 错误；全量 103/103 通过；`ASTRATTS_VK_VALIDATION=1` 19/19 Vulkan 测试通过、0 Validation Error。
- **后续**：`encp_attention_f32` 通用重构（subgroupAdd + SLM 分块 K/V，V5 encp/SoVITS 共用，预期 2.5–4×）；SoVITS 单 command buffer / 常驻 staging（合并 EncodeZ/噪声/Flow/Decode 3 次 submit）；`vocoder_convt_f32` tiled 重构；`fullTile` 专用 GEMM 变体；逐步加长端到端用例。

## 38. Vulkan M8：通用 F32 注意力、融合 Conv1d/ConvT 与单 submit staging

- **通用 F32 注意力（与 agy）**：新增 `encp_attention_d64/d128/rel_f32`（SIMD32/16/8 自适应，保留原 `encp_attention_f32` fallback）；隔离基准 Conformer 7.5–7.9×、Ref500 23.73×、MRTE 11.3–11.5×；21 项边界校验 rel≤2.6e-7、cos 1.0；VulkanV5EncpTests 误差降 >2×。
- **融合 Conv1d/ConvT**：`conv1d_gemm_f32`（K=kernel*inC 隐式 GEMM，单 dispatch 融合 pad+LeakyReLU+多 tap+bias+residual，接入 Vocoder/Encp/SoVITS）、`conv1d_out1_f32`（outC=1 post conv 融合 tanh）、`convt_gemm_f32`（phase/tap tiled GEMM + 融合 LeakyReLU/bias）。
- **单 submit staging**：新增 `VulkanStaging` 接入 Vocoder/CfmCondition/Encp/SoVITS；修复录制期扩容 UAF（延迟回收 + 每 download 指针跟踪 + 预留容量），validation detailed 日志曾抓到 `VkBuffer was destroyed`，修复后 3/3 长句稳定、强制扩容 exact bit match + 0 Validation Error。
- **性能**：Vocoder T=440 `142.9(M6)→107.5(M7)→72.1 ms(M8)`（2.0× vs M6）、T=832 `259.7→193.8→127.4 ms`（2.04× vs M6）；encp cold `52.1→39.2–39.9 ms`、warm `26.1→18.4–18.8 ms`；SoVITS 非流式 codes=256 `349.0→222.5 ms`（1.57×）、流式 codes=256 `771.5→562.7 ms`（1.37×），codes=32/64/128 `59.1/100.4/182.2→45.9/69.9/118.1 ms`。
- **端到端**：V5 F32 短句 4.28 s 总 1160 ms / RTF 0.271 / CER 0.000；长句 3 次 8.92–10.48 s 总 1921–2121 ms / RTF 0.190–0.220 / CER 0.000；44 字 10.88 s 总 2097 ms / RTF 0.193 / CER 0.000。V2 Vulkan 短句首块 1009 ms / 总 2449 ms / SoVITS 306 ms/5 / CER 0.000；长句 9.72 s 首块 1150 ms / 总 3222 ms / RTF 0.331 / SoVITS 575 ms/11 / CER 0.000。
- **长文本限制（已在 §39 解决）**：约 52 字曾触发 GPT KV cache 512 上限；现已扩展到 1024 并修正 `GetMaxArSteps` 预算，80 字 20 s+ 用例通过（V5 RTF 0.173 / V2 RTF 0.293，CER 0.000）。
- **验收**：Release 0 错误；全量 103/103 通过；`ASTRATTS_VK_VALIDATION=1` 19/19 Vulkan 测试通过、0 Validation Error。

## 39. 长文本：GPT KV Cache 512 → 1024 与预算修正

- `SafetensorsGptStep`（V5 int8）与 `SafetensorsGptStepF32`（v2ProPlus F32）的 `CacheSeq` 从 512 扩展到 **1024**；引擎 `_kvCacheShape` 改为 `[24,1,1024,512]`，`_maxKvLen=1024`；`VulkanGptEncoder` 的 `MinCacheRows` 同步为 1024（CPU gpt_encoder 仍输出 2000 行，由 `TrimCache` 裁到 1024）。
- 修复 `GetMaxArSteps` 预算：原实现只扣 `promptLen`（yLen），未扣文本 token `xLen`，长文本时 `gpt_step` 仍会写到 512 越界；现在按 `cap - xLen - yLen - 8` 计算，并在流式/非流式两条路径都传入 `xLen/yLen`。
- 端到端验证（A770，默认 F32 通用 Vulkan 路径）：
  - V5 52 字（14.88 s）：总 **2641 ms / RTF 0.177**，首块 1698 ms，gpt_step 1821 ms/372，CER 0.06（passed，尾字随机采样）；
  - V5 80 字（20.68 s）：总 **3576 ms / RTF 0.173**，首块 1812 ms，gpt_step 2732 ms/517，CER **0.000**；
  - V2 52 字（14.28 s）：总 **4448 ms / RTF 0.311**，首块 1100 ms，SoVITS 809 ms/15 calls，CER **0.000**；
  - V2 80 字（21.40 s）：总 **6270 ms / RTF 0.293**，首块 1280 ms，SoVITS 1283 ms/23 calls，CER **0.000**；
  - 短句回归：V5 3.96 s / 总 1081 ms / RTF 0.273 / CER 0.000；V2 4.12 s / 总 1668 ms / RTF 0.405 / 首块 858 ms / CER 0.000。
- 验收：Release 0 错误；全量 103/103 通过；`ASTRATTS_VK_VALIDATION=1` Vulkan 19/19、0 Validation Error。

## 40. Batch 推理：探针、gpt_step/CFM 批处理与 QPS（第一轮基线）

> 第二轮优化与流式返回的最新数据见 §41；本节保留第一轮实现与基线对比。

- **M0 gpt_step 探针**（真实 72.5 MB INT8 packed4 权重，单线程）：B=1/2/4/8 总耗时 6.93/7.08/11.30/21.09 ms，每样本吞吐相对 B=1 **1.96×/2.45×/2.63×**，与单步逐位一致。
- **V5 gpt_step 自动批**：`SafetensorsGptStep.StepBatch` + leader-follower（B≤4，单请求无等待）；`StepBatch` B=4 对 4×串行 Step 约 **1.65–1.75×**，topk/KV 逐位一致；`GptStepBatchSize` 默认 4。
- **V5 cfm_step ragged 批**（与 agy-opt）：`VulkanV5CfmStep.StepBatch` + 8 个 batch shader，按样本 `frames/t` 隔离、单次提交，权重只读 1 遍。F32 T=173/450/632 B=4 相对 4×顺序 **1.44×/1.24×/1.16×**；FP16-mixed 可选 **2.23×/1.38×/1.23×**；F32 parity `max_rel≈2.9e-7`，FP16 `≈4.4e-5`，validation 0 Error；`CfmStepBatchSize` 默认 4。
- **并发安全**：`VulkanRuntime.ExecutionLock` 串行化共享 Vulkan 模型调用（单队列/单 recorder），修复 `PoolCapacity>1` 的 `Graph already recording`。
- **端到端 QPS**（A770 + E5-2696 v3，`qps_probe`，4 并发 80 字左右长句）：

| 配置 | 4 并发 wall | 4 并发 QPS | 8 并发 wall | 8 并发 QPS |
| :--- | ---: | ---: | ---: | ---: |
| `PoolCapacity=1`（串行） | 3.49–3.61 s | ~1.13 req/s | 6.54 s | ~1.22 req/s |
| `PoolCapacity=4`（F32，批关闭） | 2.56–2.92 s | ~1.4–1.56 req/s | 4.00–4.39 s | ~1.82–2.0 req/s |
| `PoolCapacity=4` + gpt/CFM 批（F32） | 2.64–2.75 s | ~1.45–1.52 req/s | 4.43–4.58 s | ~1.75–1.81 req/s |
| `PoolCapacity=4` + gpt/CFM 批 + `VulkanPrecision=fp16` | **2.20–2.28 s** | **~1.75–1.82 req/s** | **3.97 s** | **~2.01 req/s** |

- 说明：F32 默认路径受 A770 通用 F32 算力墙与 GPU 单队列串行限制，批处理在模块层收益明确（gpt_step ~1.7×、CFM T=173 1.44×），但 >4 并发时同步批会产生锁步波次，需配合 FP16 CFM 可选路径或更高并发调度；`config.template.yaml` 默认 `PoolCapacity: 4` + 批大小 4。
- 新增 `POST /api/tts/batch`（最多 32 项/20000 字，单项错误隔离，JSON+WAV base64）与 `AstraTtsSdk.PredictBatchAsync`。
- 验收：Release 0 错误；核心 162/162 + Web 159/159 通过；`VulkanCfmTests`+`VulkanCfmBatchTests` 在 `ASTRATTS_VK_VALIDATION=1` 下 4/4、0 Validation Error；`GptStepBatchTests` 真实权重逐位一致。

## 41. Batch 优化第二轮（agy-opt）与 NDJSON 流式返回

### 41.1 gpt_step B=4（第二轮默认 6 线程；§43 已将默认调为 8）

- 24 层 attention 合并为单次 `B*Heads` 派发（spin-barrier 192→24 次/步），按 `h=task/B, b=task%B` 交错负载均衡；每线程私有 L1 scores 消除 `_partialMax/_partialCtx/Array.Clear`；融合 embedding/QuantizeTo、Add+LN+QuantizeTo、Relu+QuantizeTo 与 top-50 提取；复用 BatchWorkspace cache/knew/vnew 数组。
- 默认 6 线程保持与单核 `Step` **逐位一致**：

| 形状 | 优化前 | 优化后 | 降幅 |
| :--- | ---: | ---: | ---: |
| `B=4 v=100×4` | 6.90 ms (max 14.70) | **5.91 ms** (max 6.51) | **-14.3%**（尾部 -55.7%） |
| `B=4 mixed 33/129/7/64` | 6.14 ms | **4.91 ms** | **-20.0%** |
| `B=4 v=200×4` | 8.77 ms (max 30.13) | **6.63 ms** (max 7.49) | **-24.4%** |
| `B=1 v=100` | 5.19 ms | **4.83 ms** | -6.9% |

- 可选 `ASTRATTS_GPT_STEP_THREADS=8/12`：B=4 `v=100×4` 4.39/3.85 ms（topk indices 仍一致，浮点最大差 ~2.9e-6/4.8e-6）；默认仍为 6。

### 41.2 Vulkan F32 cfm_step

- 新增非转置 `shared vec4 sA` 的 `gemm_f32_vec4_full`（64×64×16，零标量转置）与升级 `cfm_gemm_32x64_f32`；新增 8-lane clustered `2×vec4` 分块 online-softmax attention `cfm_attention_c8(_batch)_f32`（仅依赖 `gl_LocalInvocationID.x`，兼容 SIMD8/16/32/64）；`cfm_bias_gelu_f32` 与 vec4 `gate/rope` batch。设备查询新增 `HasSubgroupClustered`，不支持的设备自动回退旧 attention shader。
- GEMM 实测达 **11.0–11.2 TFLOPS**（旧 ~7.5 TF）。

| 形状 | 优化前 | 优化后 | 降幅 |
| :--- | ---: | ---: | ---: |
| `T=173 B=4` | 45.83 ms | **36.27 ms** | **-20.9%** |
| `T=450 B=4` | 117.14 ms | **95.00 ms** | **-18.9%** |
| `T=632 B=4` | 166.05 ms | **134.93 ms** | **-18.7%** |
| `T=450 B=1` | 35.50 ms | **27.63 ms** | **-22.2%** |
| `T=632 B=1` | 47.44 ms | **38.18 ms** | **-19.5%** |

- Parity：F32 `max_rel≈2.6e-7–5.0e-7`，FP16 `≈3.7e-5–4.6e-5`，跨样本零串扰；`GptStepBatchTests`+`VulkanCfm*` 5/5、validation 0 Error。

### 41.3 端到端 QPS（qps_probe，3 轮均值）

| 配置 | 4 并发 wall / QPS | 8 并发 wall / QPS |
| :--- | ---: | ---: |
| `PoolCapacity=4` F32（G4/C4，默认） | **2.25 s / ~1.78 req/s** | **3.74 s / ~2.14 req/s** |
| `PoolCapacity=4` F32（G4/C2） | 2.31 s / ~1.73 req/s | 3.87 s / ~2.07 req/s |
| `PoolCapacity=4` F32（G2/C2） | 2.43 s / ~1.65 req/s | 3.97 s / ~2.02 req/s |
| `PoolCapacity=4` + `VulkanPrecision: fp16`（G4/C4） | **1.98 s / ~2.02 req/s** | **3.11 s / ~2.57 req/s** |
| `PoolCapacity=4` + fp16（G4/C2） | **1.93 s / ~2.07 req/s** | 3.41 s / ~2.35 req/s |

- 相比 §40 第一轮 F32 4/8 并发 2.7 s / 4.5 s，整体 QPS 提升约 20–30%；默认保持 F32 G4/C4 + `PoolCapacity=4`。

### 41.4 Web Batch 与 NDJSON 流式

- 新增 `AstraTtsSdk.PredictBatchStreamAsync`（Channel 按完成顺序产出，单项错误隔离，取消传播）与 `POST /api/tts/batch/stream`（`application/x-ndjson`，`start`/`item`/`done`/`error` 事件；也支持 `/api/tts/batch?stream=true` 或 `Accept: application/x-ndjson`）。
- 非流式 `/api/tts/batch` 改为紧凑 UTF-8 JSON 直接序列化，避免全局 `WriteIndented=true` 对数 MB base64 的格式化开销。
- 实机 Web（4 项长句，F32）：
  - 流式：总 **2.2–2.3 s**，首项 **~1.4 s**；
  - 非流式：总 ~2.5–2.8 s；
  - 8 项 F32：流式 **3.77 s** vs 非流式 4.81 s；8 项 FP16：流式 **3.31 s** vs 非流式 4.23 s。
- 验收：Release 0 错误；核心 **163/163** + Web **163/163** 通过；单句流式 V5 ASR CER **0.000**、V2 CER 0.125 passed（尾字随机采样）。

## 42. v2ProPlus dense F32 gpt_step 自动批

### 42.1 实现

- `SafetensorsGptStepF32` 拆为 partial 类，新增 `SafetensorsGptStepF32.Batch.cs`：
  - `GptStepInput` / `StepBatch` / leader-follower 透明并发批（B≤4，`GptStepBatchSize` 同时作用于 V5 与 V2）。
  - 307 MB dense F32 权重按 **2 槽成对** 共享：每个输出行流式读取权重向量一次，同时对两个槽做 4 累加器 FMA；
    4 槽分两对，单矩阵 1–4 MB 命中 L3，B=4 总权重带宽从 4× 降到约 2×。
  - 保留单步的 4 累加器 FMA 顺序、`(a0+a1)+(a2+a3)` 归约、尾元素标量累加和 bias 加法顺序，
    因此 `StepBatch` 与单步 **逐位一致**（topk values/indices、KNew、VNew 全部相等）。
  - Batch attention 按槽位顺序复用现有 `ForwardAttention`（含原有并行 QK/PV 归约顺序），
    仅复制 QKV/attnOut 切片（每层 4 槽 × 8 KB，开销可忽略）。
- 测试：`F32GptStepBatchTests` 用真实 `resources/models_v2/default/gpt_step.safetensors` 验证
  B=4（两对）、B=3（一对+单槽回退）与 4 线程并发 `Step` 均与单步逐位一致。

### 42.2 性能

| 指标 | 批前（`GptStepBatchSize=1`） | 批后（`GptStepBatchSize=4`） | 提升 |
| :--- | ---: | ---: | ---: |
| V2 4 并发 wall（2 轮均值） | 4.22 s（~0.95 req/s） | **2.66 s（~1.50 req/s）** | **1.59×** |
| V2 8 并发 wall（2 轮均值） | 7.68 s（~1.04 req/s） | **4.63 s（~1.73 req/s）** | **1.66×** |

- 单次 B=4 `StepBatch` 执行约 **15.17 ms / 4 请求**（debug 采样 81 次均值），
  单槽 B=1 约 10.26 ms/步（串行 4 槽约 41 ms），批处理吞吐约 **2.7×**；
  B=2 约 12.2 ms，B=3 约 14.1 ms。
- 4 并发时仍有 77/183 个 batch 为 B=1，主要来自共享前端串行化造成的请求错峰（front 120–774 ms），
  以及 B=4 完成后同时进入 SoVITS 的 GPU 串行阶段；进一步 QPS 需前端 BERT/G2P 并发或批处理。
- 验收：核心 **164/164** + Web **163/163** 通过；Release 0 错误。

## 43. 前端受控并发、G2P 正规化与 V5 默认 8 线程

### 43.1 V5 gpt_step 默认 8 线程

- `DefaultStepThreads` 6→**8**：B=4 `v=100×4` 5.91→**4.39 ms**、mixed 4.91→**4.45 ms**、`v=200×4` 6.63→**5.54 ms**；
  单槽与 Batch 在同一线程数下仍逐位一致，与旧 6 线程结果 topk indices 一致、浮点最大差 ~2.86e-6；
  `ASTRATTS_GPT_STEP_THREADS` 可覆盖（6/8/12）。
- 端到端（qps_probe，2 轮均值，V5 F32）：4 并发 **2.22 s（~1.80 req/s）**、8 并发 **3.65 s（~2.19 req/s）**；
  上一轮为 2.25 s / 3.74 s。

### 43.2 前端 BERT 受控并发

- `RobertaFeatureExtractor` 拆分 `Prepare`（tokenizer，持 `_frontendProcessLock`）与 `ExtractPrepared`
  （native RoBERTa 编码，锁外）；`SafetensorsBertEncoder` 增加 `maxThreads` 上限。
- `TtsEngineV2` 共享 `BertEncodeLimiter`：V5 默认 1 路（避免与 GPU/gpt_step 抢 CPU），v2ProPlus
  默认 4 路（更快对齐成批），第二路起限制 6 线程；`ASTRATTS_FRONTEND_BERT_CONCURRENCY` 可覆盖。
- 4 并发 front 最长耗时：V5 493→~350 ms，V2 774→~380 ms；前端输出与串行基线逐位一致
  （`SharedG2P_ConcurrentProcessFrontend_MatchesSerialBaseline`）。
- v2ProPlus F32 QPS（2 轮均值）：4 并发 **2.62 s（~1.53 req/s）**、8 并发 **4.67 s（~1.71 req/s）**。

### 43.3 G2P 正规化修复

- 修复：全局 `%` 被英文 `percent` 化、`2024-10-01 10:30` 的 `-`/`:` 进入音素、`￥8999` 被英文读、
  `3kg` 拆分、引号产生 UNK、全角字母输出静音、`嗯` 映射 UNK、`A座` 读成冠词、自定义词典被多音字表覆盖；
  英文词间保持不插 `SP`（Seed-TTS A/B：插 SP 使 V5 WER 0.414 vs 0.087、V2 0.306 vs 0.141）。
- 中文补齐：日期/时间/百分比/货币/单位/分数/范围/负数/小数/长数字/量词“两”/中间零；
  英文补齐 ISO 日期与 `℃/℉`。
- Seed-TTS-Eval 3508 条目标文本 G2P 覆盖：0 异常/UNK/错位/裸标点；与 pypinyin 段位一致率
  99.91%（zh）/ 99.65%（hardcase）；抽样 30 条/类（faster-whisper medium）：V2 zh CER 0.082、
  V5 zh 0.128（随机采样波动）、V5 en WER 0.087、V2 en 0.141、V5 hardcase CER 0.356；结论：
  暂不需要默认神经多音字模型，主要误差在声学/模型/ASR，详见 `docs/G2P.md` §6。
- 单测：`ChineseTextNormalizerTests` 16 条 + `G2PNormalizationTests` 9 条 + `BertConcurrencyTests`；
  全量核心 **193/193** + Web **163/163**；V5 简单句流式 ASR CER **0.000**。
- macOS / ARM64：可移植 `Vector<float>` packed SGEMM 与 CFM 注意力回退、Vulkan loader 兼容、
  GitHub Actions 标准 CI（run `51993091136`：Linux/Windows 通过，macOS job 因 runner 排队被取消；
  上一轮 run `51980825825` macOS 通过）与手动真实模型 CI（run `51991623731`：
  V5 48kHz/1.880s、V2 32kHz/2.840s、V5 流式 48kHz/2.160s，Web 163/163 + 真实权重单测 48 项全过），
  详见 `docs/MACOS_CI.md`。
- 注意：本地 Whisper 会把“一千元/三点五/百分之二十”转写为 `1000元/3.5/20%`，CER 评测必须统一
  数字归一化口径；详见 `docs/G2P.md`。

## 44. V2 合成质量守护（Issue #162）

针对 v1.3.0 实测中的长静音、语义复读、KV Cache 截断、高频白噪坍缩与超长擦音尾音，新增纯托管质量守护链路：

### 44.1 语义 token 层（`V2QualityGuard.cs` / `InferenceEngineV2`）

- `SemanticTokenGuard`：连续相同 token 38 步告警、63 步（约 2.5 s）强制早停；尾部长度 4–48 的周期 n-gram
  连续重复 ≥3 次判定复读循环并早停；非流式路径裁剪多余循环/连击尾部，流式路径在首块音频吐出前可自动重试。
- 低熵 + EOS 兜底：在 `SampleTopK` 前统计 top-1 概率与归一化熵；超过 soft 长度预算后对候选中的 EOS
  做温和偏置；持续低熵且 EOS 不在 top-5 超过 50 步时早停；`hardMaxTokens = min(maxSteps, max(250, minExpected*5.5))`
  防止无意义地撞到 KV Cache 上限。
- KV Cache 预算：`ComputeMaxTargetPhones` 由 `availableBudget / 5` 收紧为 `/ 6`（约 17% 自回归余量），
  减少正常长句生成到 783–859 token 才截断的概率。
- 配置（`Inference`）：`EnableQualityGuards`（默认 true）、`QualityGuardMaxSilenceMs`（默认 2000）、
  `QualityGuardMaxIdenticalTokens`（默认 63）、`QualityGuardNoiseCollapseMs`（默认 500）、
  `QualityGuardSibilanceMs`（默认 700）、`QualityGuardAutoRetry`（默认 false）、`QualityGuardMaxRetries`（默认 1）。

### 44.2 音频层（`AudioQualityAnalyzer` / `AudioQualityGate` / `TtsEngineV2`）

- 4 阶 Butterworth 高通（fc=3 kHz，两个 biquad 级联）按 20 ms 帧长 / 10 ms 帧移计算 RMS、ZCR 与 HF ratio。
- 检测：连续静音超过上限、低能量高频白噪坍缩（RMS≤0.05、HF≥0.75、ZCR≥0.20 持续 ≥500 ms）、
  异常拖长擦音（HF≥0.75 持续 ≥700 ms，噪声坍缩优先）。真实样本中 HF 占比约 0.78 的 490 ms
  擦音拖尾可触发噪声坍缩早停（阈值 0.80 会漏检）。
- 处理：`AudioQualityGate` 在保持正常样本逐样本不变的前提下裁剪超过上限的连续静音；流式检测到
  噪声坍缩/擦音时停止继续输出并提前终止生成；非流式在 `QualityGuardAutoRetry=true` 时按原因调整采样参数
  重试（静音/复读升温 +0.15、topK +4；噪声坍缩/擦音降温 -0.1），并记录结构化告警日志。
- 测试：`V2QualityGuardTests`（41 项纯组件测试）+ `V2QualityIntegrationTests`（token 守护、自动重试）+
  `V2SentenceChunkingAndReferenceTests` 中的静音裁剪/噪声重试/流式裁剪端到端假后端测试。

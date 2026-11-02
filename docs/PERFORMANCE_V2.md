# V2 引擎性能优化

面向 `AstraTTS.Core` 的 V2 引擎（v2ProPlus / v5turbo / v5dev）。本文记录
**测量方法、三条优化线的结论、以及为什么某些看起来很美的方案被否掉**。

测量机：Intel **Xeon E5-2696 v3 @ 2.30 GHz**（Haswell，18 逻辑核，**无 AVX-512 / 无 VNNI**），
Windows，.NET 10 Release 构建，onnxruntime 1.23（C#）/ 1.26（Python 侧工具）。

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

## 6. 还能往哪走

| 方向 | 预期收益 | 代价 |
| :--- | ---: | :--- |
| 重导 `cfm_step`，把文本 conditioner / rope 缓存外提 | cfm −4%（单步内）| 需要改导出器 + 重新验证 |
| 重导 `gpt_step`，输出只写新 slot（而非整份 cache） | 自回归再 −40% | 需要改上游导出模板 |
| DirectML / GPU 执行提供器 | 数倍 | 本机 Python 无 DML，只能在 C# 侧验证 |
| 静态 QDQ int8（VNNI 机器） | 1.5~2.5× | 需校准集 + 精度门禁 |
| 首个音频块前移（流式窗口调小） | 首音延迟 | 上下文变短、韵律变差 |

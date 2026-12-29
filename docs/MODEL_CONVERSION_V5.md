# AstraTTS V5 真实模型转换与接入指南

本文取代此前基于玩具实现的 V5 文档。所有数字都来自真实权重
`gsv-v5-pretrained/s2Gv5turbo.pth`（766,406,144 B）+ `vocoder.pth`（57,761,163 B）。

- 架构与 CFM 原理：`docs/GSV_V5_NATIVE_ONNX_RESEARCH.md`
- 交接与验收报告：`docs/V5_REAL_MODEL_INTEGRATION.md`

---

## 1. 一句话结论

| 验收项 | 结果 |
| :--- | :--- |
| 使用真实 v5 权重完成转换 | ✅ 状态字典 `missing=0 / unexpected=0` |
| 转换后的 ONNX 与 PyTorch 数值对齐 | ✅ 相对误差 3e-7 ~ 1.6e-4（见 §7） |
| 能实际推理出可听语音 | ✅ 48 kHz，波形与上游逐步等价 |
| ASR 内容与输入文本一致 | ✅ 5/5 用例 CER = 0（见 §8） |
| 转换入口统一 | ✅ `tools/converter/v2_converter.py` → `v5_export.py` |

---

## 2. 与 v2 的关键差异（决定「不能模板注入」）

v5 **不是** v2 换权重，而是换掉了整个声学解码器：

| 项 | v2ProPlus | v5 |
| :--- | :--- | :--- |
| `sovits.onnx` | VITS posterior + flow + 内嵌 `dec` | **不存在**，改为 3 张新子图 |
| 声学模型 | Normalizing Flow | CFM（DiT，22 层，dim 1024，16 头） |
| 声学 mel | 不涉及 | 100 bins @32 kHz, hop 320（≈100 fps） |
| 声码器 | 图内 `dec` | 独立 `Generator`，上采样 480× → 48 kHz |
| 条件输入 | `pred_semantic + text_seq + refer_spec + sv_emb` | `prompt/target semantic + phones + refer_spec` → `fea_ref / fea_todo / ge` |

因此 `inject_weights_to_onnx()` 的模板注入路径**完全不适用于 v5**：
v2 模板图的拓扑里没有 DiT、没有 480× 声码器、也没有 `wns1` 这段 8 层 WN 编码器。

真实统计（与 `s2Gv5turbo.pth` 一致）：

```
SynthesizerTrnV3 总参数        381.5 M
  cfm (DiT)                    335.8 M
  wns1                          29.7 M
  enc_p                         14.2 M
  ssl_proj                       1.2 M
  ref_enc                        0.57 M
  bridge                         0.10 M
  linear_mel                     0.05 M
Generator (48 kHz 声码器)       57.8 MB 权重
```

---

## 3. 转换入口

```powershell
# v5turbo / v5dev（推荐：显式声明版本；可选传 --gpt 注入微调 GPT 权重）
python tools\converter\v2_converter.py `
    --sovits  test_models\gsv-v5-pretrained\s2Gv5turbo.pth `
    --vocoder test_models\gsv-v5-pretrained\vocoder.pth `
    --out     resources\models_v2\v5turbo `
    --model_version v5turbo `
    --templates resources\models_v2\default
    # 如需保留微调角色的自定义 GPT 韵律，追加：--gpt <custom_gpt.ckpt>

# v2ProPlus（原路径不变，需提供说话人嵌入来源）
python tools\converter\v2_converter.py --gpt <gpt.ckpt> --sovits <sovits.pth> --ref_audio <reference.wav> --out <dir>
# 说话人嵌入替代方式：--sv_emb <path/to/sv_emb.npy>（传入已有嵌入）或 --allow_template_sv_emb（显式回退复制模板嵌入）
```

> **native safetensors 自动生成**：`v2_converter.py` 默认在 ONNX 导出后调用
> `tools/converter/native_safetensors.py`，为 v2ProPlus / v5 自动生成 V2 引擎所需的全部
> `.safetensors` 并校验产物（`--no_native` 可只保留 ONNX；也可单独运行
> `python tools/converter/native_safetensors.py --model-dir <dir> --format v5 --vocoder <vocoder.pth>`）。
> Web「模型转换」页同样走该流程，并在成功后校验必需 `.safetensors` 与 `sv_emb.npy`。

### 3.1 版本识别规则

`v5_export.detect_version()` **不靠文件名、不靠文件大小**，只检查结构特征：

- 存在 `cfm.estimator.proj_out.weight` 且形状为 `[100, 1024]`；
- 存在 `ssl_proj.weight` 且形状为 `[768, 768, 2]`（25 Hz 语义码）。

`v5turbo` 与 `v5dev` 的权重结构完全相同（都是 `use_step_embedding=False` 的 `CFMV5`），
checkpoint 的 `config.model` 里也**没有** `version` 字段（`s2Gv5turbo.pth` 实测如此），所以：

- `--model_version v5turbo|v5dev` 显式声明时以参数为准，但仍会校验上述结构特征；
- 未声明时默认按 `v5turbo`（4 步 / CFG 0.0）处理并打印警告；
- **两张变体导出的 ONNX 图完全相同**，区别只落在 `config.json` 的
  `export_options.sample_steps / cfg_rate` 默认值（4/0.0 vs 32/1.30）。

### 3.1.1 会明确拒绝的 checkpoint

| 类型 | 判别依据 | 行为 |
| :--- | :--- | :--- |
| v2 / v2ProPlus | 缺 `cfm.estimator.proj_out.weight` 或 `ssl_proj` 形状不符 | 报错，提示走模板注入流程 |
| **v3 / v4** | 存在 `cfm.estimator.d_embed.*`（`use_step_embedding=True`） | 报错「这是 v3/v4 带 step-embedding 的 checkpoint」 |

v3/v4 和 v5 共享同一个 DiT 主干与 CFM 头（都有 `cfm.estimator.proj_out.weight [100,1024]`
与 `ssl_proj.weight [768,768,2]`），因此不能只用这两个特征判别；
`d_embed` 参数的有无是可靠的分界线。

> 双保险：`v2_converter.py` 在不带 `--model_version` 时也会先用 `detect_version()` 探测，
> 命中 v5 结构就自动走真实导出路径，不会退回模板注入。

### 3.2 上游依赖

导出器需要 GPT-SoVITS 上游源码（`module.models` / `module.models_v5` / `f5_tts` 的 DiT）。
自动探测顺序：`--upstream` → `%GPT_SOVITS_UPSTREAM%` → `%TEMP%/GPT-SoVITS-upstream`。

额外 Python 依赖（`x_transformers` 链）：

```powershell
python -m pip install --no-deps x_transformers loguru win32-setctime rotary_embedding_torch einx frozendict torch_einops_utils
```

`tools/converter/v5_converter.py` 已降级为废弃转发壳，**不再提供任何随机初始化玩具模型**。

---

## 4. 产物与张量契约

输出目录（`resources/models_v2/<avatar>/`）：

```
config.json            v5 元数据 + 子图文件名 + 权重 SHA256 + 数值校验记录
v5_frontend.onnx        0.3 MB   参考音频前端
vq_encoder.onnx         7.5 MB   语义码编码
v5_encp.onnx          174.1 MB   条件编码器（decode_encp）
cfm_cond.onnx                    CFM 条件预计算（text_embed + 投影，每块执行一次）
cfm_step.onnx        1290.5 MB   DiT 单步速度场（fp32，默认无掩码路径）
cfm_step_masked.onnx             DiT 单步速度场（带 padding mask，定长桶专用，如 DirectML）
vocoder_48k.onnx       55.1 MB   48 kHz 声码器
bert.onnx / ssl.onnx / gpt_encoder.onnx / gpt_step.onnx / sv_emb.npy   共享资产（复制）
```

所有时间轴都是**真实动态轴**（不同长度均已用 ORT 复跑验证）。

### 4.1 `v5_frontend.onnx`

| 方向 | 名称 | 形状 | 说明 |
| :--- | :--- | :--- | :--- |
| in | `wav` | `f32 [1, N]` | 32 kHz 单声道 |
| out | `refer_spec` | `f32 [1, 1025, T]` | `sqrt(re²+im²+1e-8)`，reflect pad 704，Hann(2048)，hop 640 |
| out | `refer_mel` | `f32 [1, 100, T]` | `norm_spec(log(clamp(mel,1e-5)))`，reflect pad 480，Hann(1280)，hop 320 |

用一张图替代 C# 侧的 FFT 近似，彻底消除谱前端数值偏差。

### 4.2 `vq_encoder.onnx`（与 v2 契约保持一致）

| 方向 | 名称 | 形状 |
| :--- | :--- | :--- |
| in | `ssl_content` | `f32 [1, 768, T]` |
| out | `codes` | `i64 [1, 1, T/2]` |

### 4.3 `v5_encp.onnx`

| 方向 | 名称 | 形状 |
| :--- | :--- | :--- |
| in | `prompt_semantic` | `i64 [1, 1, Tp]` |
| in | `prompt_phones` | `i64 [1, Pp]` |
| in | `target_semantic` | `i64 [1, 1, Tt]` |
| in | `target_phones` | `i64 [1, Pt]` |
| in | `refer_spec` | `f32 [1, 1025, Tr]` |
| out | `fea_ref` | `f32 [1, 512, 4·Tp]` |
| out | `fea_todo` | `f32 [1, 512, 4·Tt]` |
| out | `ge` | `f32 [1, 512, 1]` |

内部即真实 `decode_encp()`：`ref_enc` → `quantizer.decode` → `×2` → `enc_p`
（`ssl_proj` / `encoder_ssl` / `text_embedding+encoder_text` / `mrte` / `encoder2`）
→ `bridge` → `×2` → `wns1`。

`speed` 被**折叠为 1.0**：AstraTTS 与 v2 路径一致，用 `StretchSemanticTokens` 在语义码上做变速，
这样 `y_lengths1 = 4·T+1 ≥ fea 长度`，`wns1` 的 mask 恒为全 1，可以安全省略。

### 4.4 CFM 子图（`cfm_cond.onnx` / `cfm_step.onnx` / `cfm_step_masked.onnx`）

CFM 导出拆分了静态条件预计算与单步速度场（对应上游 `DiT.prepare_static_cache`）：

#### 4.4.1 `cfm_cond.onnx`

| 方向 | 名称 | 形状 | 说明 |
| :--- | :--- | :--- | :--- |
| in | `prompt_x` | `f32 [1, 100, T]` | 全零张量 + 前 `prompt_len` 帧 = prompt |
| in | `condition` | `f32 [1, T, 512]` | `cat(fea, target).T` |
| out | `static` | `f32 [1, T, 1024]` | 正分支预计算静态条件（供 ODE 各步复用） |
| out | `negative_static` | `f32 [1, T, 1024]` | CFG 负分支预计算静态条件（对应全零 `prompt_x`） |

`text_embed` 内的 ConvNeXtV2 含 GRN（跨帧全局响应归一化），因此 `cfm_cond.onnx` 必须在**真实长度 `T`** 上先算一次，不能随定长桶 padding 一起拉伸。

#### 4.4.2 `cfm_step.onnx`（默认无掩码路径）

| 方向 | 名称 | 形状 | 说明 |
| :--- | :--- | :--- | :--- |
| in | `x` | `f32 [1, 100, T]` | 当前带噪 mel |
| in | `t` | `f32 [1]` | 当前时间 `i/steps` |
| in | `static` | `f32 [1, T, 1024]` | `cfm_cond.onnx` 产出的 `static` 或 `negative_static` |
| out | `velocity` | `f32 [1, 100, T]` | 单步速度场 |

**没有** `semantic` / `prompt_mel` / `spk_emb` / `x_lens` / `mask` 输入：
语义码与参考条件已由 `v5_encp` + `cfm_cond` 折算进 `static`，无掩码默认路径中 `x_lens ≡ T` 使 attention mask 恒为全 1（避免向注意力传递 `[1, heads, T, T]` 掩码矩阵带来的额外开销）。

#### 4.4.3 `cfm_step_masked.onnx`（定长桶 padding 专用）

| 方向 | 名称 | 形状 | 说明 |
| :--- | :--- | :--- | :--- |
| in | `x` | `f32 [1, 100, T]` | 当前带噪 mel（右侧补零至桶长 `T`） |
| in | `t` | `f32 [1]` | 当前时间 `i/steps` |
| in | `static` | `f32 [1, T, 1024]` | `cfm_cond.onnx` 产出的条件张量（右侧补零至桶长 `T`） |
| in | `mask` | `f32 [1, T]` | 有效帧为 `1.0`、填充帧为 `0.0`（图内按 `mask > 0.5` 生效） |
| out | `velocity` | `f32 [1, 100, T]` | 单步速度场 |

仅用于需要定长桶 padding 的场景（例如 DirectML 避免频繁重编着色器），在注意力 key-padding 与 `conv_pos_embed` 两层卷积之间均施加掩码；默认非分桶路径仍使用 `cfm_step.onnx`。

### 4.5 `vocoder_48k.onnx`

| 方向 | 名称 | 形状 |
| :--- | :--- | :--- |
| in | `mel` | `f32 [1, 100, T]`（**已反归一化**的 log-mel） |
| out | `audio` | `f32 [1, 1, 480·T]` @ 48 kHz |

`Generator(initial_channel=100, upsample_rates=[10,6,2,2,2], upsample_kernel_sizes=[20,12,4,4,4],
upsample_initial_channel=512, resblock_kernel_sizes=[3,7,11], gin_channels=0, is_bias=True)`，
加载顺序必须是先 `remove_weight_norm()` 再 `load_state_dict()`。

---

## 5. `config.json` 新增字段

```jsonc
{
  "data": { "sampling_rate": 32000, "hop_length": 640, "n_mel_channels": 128, ... },
  "model": { "version": "v5turbo", "semantic_frame_rate": "25hz", "freeze_quantizer": true },
  "export_options": {
    "max_len": 2000, "opset_version": 18,
    "sample_steps": 4,            // v5dev 为 32
    "cfg_rate": 0.0,              // v5dev 为 1.30
    "graphs": {
      "frontend": "v5_frontend.onnx",
      "vq_encoder": "vq_encoder.onnx",
      "encp": "v5_encp.onnx",
      "cfm_step": "cfm_step.onnx",
      "cfm_step_masked": "cfm_step_masked.onnx",
      "cfm_cond": "cfm_cond.onnx",
      "vocoder": "vocoder_48k.onnx"
    },
    "precision": "fp16-weights", // fp32 | fp16-weights（默认）
    "weights": { "sovits_sha256": "...", "vocoder_sha256": "..." },
    "numeric_check": { "cfm_step_80": 1.1e-06, ... }
  },
  "v5": {
    "temperature": 0.875, "reference_frames": 500, "rolling_tail_frames": 32,
    "max_target_chunk_frames": 640, "total_chunk_frames": 1000,
    "semantic_frames_per_token": 4, "spec_min": -12.0, "spec_max": 2.0,
    "refer_sampling_rate": 32000, "refer_spec_channels": 1025,
    "refer_style_channels": 704, "mel_channels": 100,
    "vocoder_upsample": 480, "output_sampling_rate": 48000,
    // 窗口式流式（对应上游 TTS.py 的四个 streaming_* 参数）
    "stream_core_frames": 200, "stream_lookahead_frames": 12,
    "stream_overlap_frames": 4, "stream_holdback_frames": 50,
    "stream_left_context_frames": 24
  }
}
```

C# 侧对应 `AstraTTS.Core.Config.V2ModelConfig`（`V5` / `ExportOptions.Graphs`）。
`sampling_rate` 仍是 32 kHz（v5 checkpoint 自己的数据配置），**实际输出采样率**取自
`v5.output_sampling_rate`；`InferenceEngineV2.SamplingRate` 对 v5 返回 48000。

---

## 6. C# 运行时链路

### 6.1 参考音频预处理（`TtsEngineV2.PrepareReference`）

```
参考 wav ──16 kHz──▶ ssl.onnx ──▶ vq_encoder.onnx ──▶ prompt_semantic (25 Hz)
        ──32 kHz──▶ v5_frontend.onnx ──▶ refer_spec[1,1025,Tr] + refer_mel[1,100,Tm]
参考文本 ──G2P──▶ prompt_phones（与 v2 的 _refPhoneIds 同源）
        └──▶ engine.SetV5Prompt(prompt_semantic, prompt_phones, refer_spec, refer_mel)
```

**不要再**用 48 kHz、不要用 `hop 512`、不要用 C# 自己实现的简化 FFT。
v5 的参考声学特征固定 32 kHz，48 kHz 只用于最终输出。

### 6.2 合成（`InferenceEngineV2.RunV5Synthesis`）

```
1. v5_encp(prompt_semantic, prompt_phones, target_semantic, target_phones, refer_spec)
       → fea_ref[512,Tr], fea_todo[512,Tt], ge
2. refFrames = min(fea_ref 帧数, refer_mel 帧数); 各取最后 min(refFrames, 500) 帧
3. 按 chunk = min(1000 - kept, 640) 分块：
       chunk 0   : prompt = 原始参考 mel      , features = 原始参考 fea
       chunk i>0 : prompt = 原参考前段+滚动 32 帧 mel, features = 原参考前段+滚动 32 帧 fea
       condition = cat(features, target).T      （[1, T, 512]）
       static, negative_static = cfm_cond(prompt_x, condition)  （每块执行一次）
       ODE：x = randn*0.875, 前 prompt_len 帧清零；每步 v=cfm_step(x, t, static)
             若 cfg>1e-5，再用 negative_static 跑一次 cfm_step(x, t, negative_static) 做 CFG 修正
             丢弃 prompt 区（[..., prompt_len:]）得到本块 mel
4. 拼接 → 反归一化 (x+1)/2*(2-(-12))+(-12) → vocoder_48k.onnx → 48 kHz PCM
```

`RunSoVITS()` 在 `IsV5` 时直接转调 `RunV5Synthesis()`，因此 `PredictAsync` /
`InferStream` 的调用签名不需要额外参数。语速仍由 `StretchSemanticTokens` 在语义码上处理。

### 6.3 流式（`V5StreamingSynthesizer`）

v5 **有**真正的窗口式流式，逐行移植自上游 `TTS_infer_pack/streaming.py::stream_v5_windows`。
位置：`AstraTTS.Core/Core/InferenceEngineV2.V5Streaming.cs`（`partial class InferenceEngineV2`）。

**关键点：**CFM 是整句条件流匹配，上游明确禁止对 v3/v4/v5 做「逐块声码器」式的增量推理。
窗口式流式的做法不是增量推理，而是**每来一批语义 token 就整体重跑一次 `decode_encp`，
但只提交「核心窗口 + 前视 + 提前量」已经到齐的声学帧**，再把每块声码器输出与上一块留出的
尾部做线性交叉淡化。对外表现为「延迟固定、算力随已生成文本增长」。

100 Hz 声学帧网格上的窗口参数（`V5Config`，默认值等于上游 `TTS.py` 的默认值）：

| 字段 | 默认 | 上游等价参数 | 作用 |
| :--- | ---: | :--- | :--- |
| `StreamCoreFrames` | 200 | `streaming_chunk_seconds=2.0` | 每次提交的核心帧数 |
| `StreamLookaheadFrames` | 12 | `streaming_lookahead_seconds=0.12` | 提供给非因果注意力的尾部上下文 |
| `StreamOverlapFrames` | 4 | `streaming_overlap_seconds=0.04` | 交叉淡化帧数（4×480 = 1920 样本） |
| `StreamHoldbackFrames` | 50 | `gpt_streaming_lookahead_seconds=0.5` | 等待语义 token 的提前量 |
| `StreamLeftContextFrames` | 24 | 硬编码 `max(24, fade)` | 声码器重算的历史帧数下限 |

一个窗口的流程（与上游逐行对应）：

```text
needed_tokens = ceil((cursor + core + future + holdback) / 4)       # 不足则直接返回空
fea_todo      = encp(截至目前的全部 token)                          # 整体重跑
safe_end      = finished ? total : total - future - holdback
while cursor + core <= safe_end (或 finished):
    prompt   = ref_mel[:prefix] + history[-32:]        # cursor>0 时；首块直接用 ref_mel
    features = ref_features[:prefix] + fea_todo[cursor-32:cursor]
    mu       = cat(features, fea_todo[cursor:end+future])              # [T,512]
    generated= cfm(mu, prompt) 去掉 prompt 区
    audio    = vocoder(denorm(cat(history[-24:], generated)))
    current  = audio[历史帧数*480 : ...]                                # 裁掉历史区域
    block    = crossfade(pending, 上一块尾部) + current[:-overlap]
    history  = cat(history, generated[:core])[-32:]
```

`InferStream` 的 v5 分支每步都调 `Push()`（token 不够时内部提前返回，不做多余计算），
EOS 时以 `finished:true` 冲刷剩余的不足一窗的帧。

**异步重叠（`StreamPipeline`，默认开）**：窗口本身很重（encp + 4 步 CFM + 声码器），
以前是同步跑的，GPU 干活时 CPU 完全停着。现在 `PushAsync` 把窗口丢到后台线程，
语义 token 继续生成，块按 FIFO 顺序交出。窗口之间共享游标状态，所以
**同一时刻只允许一个在途任务**（队列深度 1）；`Stats.StreamOverlapWaitMs` 记录
"停下来等它落地"的时间（越接近 0 说明 CPU 侧完全压住了声学侧）。
开 DirectML 时引擎还会把一句话里所有窗口的 cfm/声码器长度补齐到同一个形状
（DirectML 上小形状并不更快，反而会多编一套着色器），见 `docs/PERFORMANCE_V2.md` §6.8 ②。

**注意：**

1. CFM 从随机噪声出发，**同一句话的流式结果与整句合成不会逐样本相同**（声学帧划分一致）；
2. 首块需要约 `(200+12+50)/4 ≈ 66` 个语义 token，CPU 上这大约对应 2 s 音频；
3. 音频一旦产出就无法回退，所以 v5 流式**不做整句重试**（`MaxRetries` 对 v5 无效）；
4. 短句（不足一窗）行为与整句合成基本一致，只是多一次 `pending` 冲刷。

---

## 7. 数值验证

### 7.0 导出精度（fp16 权重）

`--precision {fp32,fp16-weights}`，默认 **`fp16-weights`**。

含义：**权重以 fp16 存储，所有算子仍为 fp32**。实现方式是把 float32 initializer 改写成 fp16，
并在使用处前置一个 `Cast(fp16→fp32)` 节点（保留原张量名）。因为 v5 的 SoVITS 权重本来就是
fp16 转出的（`info: fp16 converted from ...`），这一转换对 `cfm_step` 是**逐位无损**的。

| 子图 | fp32 | fp16-weights | 实测 |
| :--- | ---: | ---: | :--- |
| `vq_encoder.onnx` | 7.5 MB | 3.8 MB | 完全一致 |
| `v5_encp.onnx` | 174.1 MB | 88.0 MB | fea rel 5.0e-5 |
| `cfm_step.onnx` | 1290.5 MB | 650.1 MB | velocity rel 1.1e-6 / 1.3e-6 |
| `vocoder_48k.onnx` | 55.1 MB | 55.1 MB | **不压缩**（权重原生 fp32） |
| **合计** | **1527.4 MB** | **797.2 MB** | — |

被排除的两个子图（`FP16_WEIGHT_SKIP`）：

* `vocoder_48k.onnx`：`vocoder.pth` 原生 fp32，舍入后波形相对误差 ~1.2e-2，不可接受；
* `v5_frontend.onnx`：只有 0.3 MB，由 STFT 窗与 mel 滤波器组成，没必要承担精度损失。

**运行时硬约束：**需要 ORT 在加载时把 `Cast(fp16→fp32)` 常量折叠，即
`GraphOptimizationLevel >= 1`。若配成 0，每次推理都会重新展开完整 fp32 权重副本
（`cfm_step` 有 362 个 initializer），内存与耗时都会爆炸。引擎启动时会检测并在控制台告警。

被否决的方案：**全 fp16 计算**（`convert_float_to_float16`）。它在 `v5_encp` / `cfm_step`
上直接加载失败（`Type parameter (T) of Optype (Mul) bound to different types`），
在能加载的子图上 ORT CPU 反而慢约 2×，且需要逐执行提供器（尤其 DirectML）重新验证。
作为后续工作保留。

### 7.0.1 子图校验（fp16-weights 默认导出）

| 校验 | 形状 | 最大相对误差 |
| :--- | :--- | ---: |
| `v5_frontend.refer_spec` | `[1,1025,50]` / `[1,1025,68]` | 2.9e-7 / 3.5e-7 |
| `v5_frontend.refer_mel` | `[1,100,100]` / `[1,100,137]` | 1.6e-4 / 1.4e-4 |
| `vq_encoder.codes` | `[1,1,100]` / `[1,1,166]` | 完全一致 |
| `v5_encp.fea_ref / fea_todo / ge` | 两组长度 | 5.0e-5 / 6.4e-5 / 1.7e-7 |
| `cfm_step.velocity` | `[1,100,80]` / `[1,100,173]` | 1.1e-6 / 1.3e-6 |
| `cfm_step` vs 上游 `DiT(static_cache)` | pos+neg 各两组 | 4.0e-7 ~ 1.5e-6 |
| `vocoder_48k.audio` | `[1,1,28800]` / `[1,1,62880]` | 2.8e-5 / 3.3e-5 |

> V5 导出校验与离线验证脚本（`tools/verify_v5_pipeline.py`、`tools/verify_v5_streaming.py`）
> 默认均与**未舍入的原始 FP32 PyTorch 权重**对比，以真实暴露 FP32→FP16 权重量化漂移；
> 如需仅隔离分块/流式算法差异，可在验证脚本中传入 `--reference-precision match-export`
> 按 `config.json` 精度对参考模型做 FP16 舍入。

导出器内置硬性校验，任一不过即转换失败（结果写入 `config.json` 的 `numeric_check`）。

整链路等价性（分块 + 滚动尾部 + ODE + 声码器）：

```powershell
python tools\verify_v5_pipeline.py       # → mel rel 5.3e-7, 波形 maxabs 2.8e-6
```

C# 侧等价性：覆盖两个场景（`tools/v5_make_fixture.py` 生成）

| 场景 | steps | cfg | chunk 数 | 样本数 | C# vs 上游 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `turbo_4step_cfg0` | 4 | 0.0 | 3（滚动尾部） | 768 000 | rel 1.3e-4 |
| `dev_8step_cfg13` | 8 | 1.3 | 3 | 633 600 | rel 2.5e-4 |

第二个场景专门覆盖 **CFG 负分支**（C# 用全零 `prompt_x` 跑第二次 `cfm_step`）与非默认步数。

### 7.1 流式等价性

流式有两层验证，把「算法对不对」和「ONNX 数值差」拆开：

```powershell
python tools\verify_v5_streaming.py
```

| 层 | 做法 | 结果（4 step / 260 token / 6 块 / 10.40 s） |
| :--- | :--- | :--- |
| **算法层** | `tools/v5_stream_ref.py` 驱动**上游 PyTorch 组件**，重放上游捕获的 CFM 噪声 | **int16 maxdiff = 0（逐样本完全一致）** |
| **实现层** | 同一份算法换成 ONNX Runtime 组件 | SNR **51 dB**，err_rms 3.3 / 32767 |

实现层之所以不追求逐样本相同：fp16 权重存储 + 浮点求和顺序差异，在「几乎重合的两条波形」
上做逐样本 maxdiff 会被最陡膡部放大到几百个量化级，所以改用 SNR / RMS 判据。

C# 侧（`V5StreamingParityTests`，fixture 由 `tools/v5_make_stream_fixture.py` 生成）：

```powershell
$env:ASTRATTS_V5_MODELS="E:\RiderProjects\AstraTTS\resources\models_v2\v5turbo"
$env:ASTRATTS_V5_STREAM_FIXTURE="E:\RiderProjects\AstraTTS\test_models\v5_stream_fixture"
python tools\v5_make_stream_fixture.py
dotnet test AstraTTS.Tests --filter "FullyQualifiedName~V5StreamingParityTests"
```

| 场景 | 块数 | 分块样本数 | CFM 调用 | C# vs 参考 |
| :--- | ---: | :--- | ---: | ---: |
| `stream_turbo` | 4 | 94080 / 96000 / 96000 / 97920 | 4 | **rel 5.8e-5** |

测试同时断言：分块边界逐一相等、噪声消耗次数相等、`EmittedSamples` 与总样本数相等
（即窗口推进、交叉淡化、EOS 冲刷都没有错位）。

### 7.1.1 示例命令

```powershell
# 整句合成
python tools\verify_v5_pipeline.py
# 流式
$env:PYTHONIOENCODING='utf-8'
dotnet run --project AstraTTS.CLI -c Debug -c config.v5.yaml -o test_outputs\v5_stream.wav --debug -s -- "<text>"
```

```powershell
$env:ASTRATTS_V5_MODELS="E:\RiderProjects\AstraTTS\resources\models_v2\v5turbo"
$env:ASTRATTS_V5_FIXTURE="E:\RiderProjects\AstraTTS\test_models\v5_fixture"
python tools\v5_make_fixture.py
dotnet test AstraTTS.Tests --filter "FullyQualifiedName~V5PipelineParityTests"
```

`InferenceEngineV2.NoiseSource` 是仅供该测试使用的确定性噪声注入点。

### 7.2 采样参数校验

`RunV5Synthesis` 复刻上游 `validate_v5_sampling()`：

- `steps` 必须是 `4 / 8 / 16 / 32`，否则 `ArgumentOutOfRangeException`；
- `cfg` 必须是 `[0, 2]` 内的有限值，否则 `ArgumentOutOfRangeException`。

Web API 在控制器层提前返回 `400 Bad Request`，不会打穿到 500。

---

## 8. ASR 内容验收

```powershell
powershell -ExecutionPolicy Bypass -File tools\v5_acceptance.ps1
```

用 `faster-whisper medium` 转写，文本经全半角/去标点/繁简归一化后按字/拉丁分文种计算 CER。
参考音频：`resources/avatars/v5turbo/references/normal.wav`（"良宵方始，不必心急。"）。

| 用例 | 文本 | 采样率 | 时长 | CER |
| :--- | :--- | ---: | ---: | ---: |
| `zh_short` | 今天天气很不错，我们一起去公园散步吧。 | 48 kHz | 4.88 s | **0.000** |
| `zh_long` | 在很久很久以前，…（多 chunk） | 48 kHz | 10.96 s | **0.000** |
| `zh_mixed` | 你好，我是 AstraTTS，很高兴认识你。 | 48 kHz | 6.36 s | **0.000**（CJK 分文种） |
| `zh_number` | 请把音量调到百分之五十。 | 48 kHz | 2.96 s | **0.000**（Whisper 写作 50%） |
| `en_simple` | The quick brown fox jumps over the lazy dog. | 48 kHz | 3.48 s | **0.000** |

> `zh_mixed` 的整串 CER 偏高只因为 Whisper 把 `AstraTTS` 拼成了别的缩写；
> 中文部分逐字一致，因此脚本同时给出 CJK-only CER 与拉丁-only CER 并取最优。
> `zh_number` 的替代期望 `请把音量调到50%` 体现了 Whisper 的数字归一化行为。

---

## 9. 已知限制

1. **fp16 计算未启用**：默认导出是 `fp16-weights`（权重 fp16、计算 fp32），
   `cfm_step` 从 1.29 GB 降到 650 MB 且 velocity 保持 1e-6 级；**全 fp16 算子**尚未接入：
   它在 `v5_encp` / `cfm_step` 上加载失败，在 ORT CPU 上还慢约 2×，
   需要逐执行提供器（DirectML 需要 C# 侧验证）重新评估。
2. **`v5dev` 无公开权重**：导出器完全支持（32 步 / CFG 1.30），且与 `v5turbo` 导出的图完全相同，
   但尚未在真实 `s2Gv5dev.pth` 上做音频验收。
3. **GPT 自定义注入与共享回退**：上游 GPT-SoVITS 的 T2S GPT 在 v2/v3/v4/v5 之间共享同一架构与
   732 条 `symbol_to_id` 符号表（与 `resources/models_v2/default/config.json` 实测完全一致）。
   - **省略 `--gpt`（共享回退）**：`gpt_encoder.onnx` / `gpt_step.onnx` 与 `bert/ssl/sv_emb` 会直接从
     `--templates` 复制，`config.json` 的 `export_options.weights.gpt_source` 记录为 `"shared_template"`；
   - **传入 `--gpt <ckpt>`（自定义注入）**：转换器会先校验 `.ckpt` 完整性、732 条 `symbol_to_id` 兼容性
     （若存在）以及模板 `gpt_step.onnx` 未经 INT8 量化，再将自定义权重注入 `gpt_encoder.onnx` 与
     `gpt_step.onnx` 并由 `native_safetensors.py` 生成对应的 `.safetensors`；`config.json` 的
     `export_options.weights` 会记录 `gpt_source: "custom"`、`gpt` 文件名及 `gpt_sha256`。
     若需对注入后的 `gpt_step.onnx` 做 INT8/slot 优化，可另行运行 `tools/v5_optimize_gpt.py`。
4. **不生成 `sovits.onnx`**：v5 模型目录里没有也不应该有 `sovits.onnx`；
   引擎在 `IsV5` 时不会尝试加载它。
5. **参考音频长度**：上游要求 3~10 s（`48000 ≤ len(16k) ≤ 160000`）。
   `AudioHelper.ReadWav` 最多读 60 s，需要调用方自行保证参考长度合理。
6. **v3 / v4 未接入**：`detect_version()` 会明确拒绝，不会把 v4 误当 v5 导出。
7. **流式不做整句重试**：音频一旦产出无法回退，v5 流式路径忽略 `MaxRetries`；
   若 AR 提前 EOS 出现漏字，需要调用方重新合成（与非流式行为不同）。
8. **流式在 CPU 上实时性**：首块需 ~66 个语义 token，且每次窗口都要重跑 `encode_encp`
   与一次 4 步 ODE；纯 CPU 串行时 RTF 约 2~3。开声学窗口异步重叠 + 把 cfm/声码器放 GPU 后，
   实测 RTF 0.96（4.4 s 短句）/ 0.70（10.5 s 长句），见 `docs/PERFORMANCE_V2.md` §6.8。
   首块延迟仍由窗口大小决定，想更快得调小 `StreamCoreFrames`（代价是上下文变短）。
9. **双 worker 串行**：`stream_v5_windows` 的 hybrid 窗口调度（`StreamingWindowSchedule`）
   未移植，AstraTTS 只用固定窗口模式（上游默认也是 `fixed`）。
10. **gpt_step 的 int8/slot 版是后处理产物**：`tools/v5_optimize_gpt.py` 把导出的模型目录
   做"cache 缩容 → 动态 INT8（MatMul）→ slot 图改写"三步（带 30 步回放验证），
   产出的目录引擎会自动识别（`gpt_step` 有 `k_new` 输出即 slot 模式，KV cache 由引擎自持）。
   纯 fp32 + 整份 cache 的旧目录依然可直接用，只是自回归慢 45%左右。
11. **cfm 的 attention 融合是可选（DML 专项）优化**：`tools/onnx_fuse_mha.py` 把
    `cfm_step_masked.onnx` 每层的 QK^T/scale/mask/Softmax/NaN 修复/P@V 换成
    一个 `com.microsoft.MultiHeadAttention`（逐比特相等，节点 8360→7698），
    产出 `cfm_step_masked_mha.onnx`；引擎在 cfm 跑 DirectML 时优先加载它（快 ~5%）。
12. **Safetensors 原生后端（V2 引擎默认且唯一路径）**：`v2_converter.py` 会自动调用
    `tools/converter/native_safetensors.py` 生成并校验 `.safetensors`（含 v5 的 `vocoder.pth` →
    `vocoder.safetensors`）；`AstraTTS.Inference` 不依赖 ORT，目前覆盖以下模块：
    - `vocoder.safetensors`：`tools/converter/v5_vocoder_safetensors.py`（从可信 `vocoder.pth` 转换），
      `V5VocoderBackend: safetensors`；
    - `v5_frontend.safetensors`：`tools/converter/v5_frontend_safetensors.py`（从 `v5_frontend.onnx`
      提取 Hann 窗与 mel 滤波器），`V5FrontendBackend: safetensors`；
    - `vq_encoder.safetensors`：`tools/converter/vq_encoder_safetensors.py`（兼容 V5 FP16 与
      v2ProPlus F32 两种 `vq_encoder.onnx` 命名/精度，输出运行时 F32），`VqEncoderBackend: safetensors`；
    - `cfm_cond.safetensors`：`tools/converter/cfm_cond_safetensors.py`（从 `cfm_cond.onnx` 提取
      ConvNeXtV2 权重与 4096×512 位置嵌入），`V5CfmCondBackend: safetensors`；
    - `ssl.safetensors`：`tools/converter/ssl_safetensors.py`（从 `ssl.onnx` 提取 HuBERT/Wav2Vec2
      的 210 个 F32 权重，约 377 MB），`SslBackend: safetensors`；
    - `bert.safetensors`：`tools/converter/bert_safetensors.py`（从 `roberta.onnx` 或 `bert.onnx`
      提取 22 层 RoBERTa 的 357 个 F32 权重，约 1.20 GB），`BertBackend: safetensors`；
      优先从 `shared/v1_extra/bert/bert.safetensors` 加载（供前端文本特征），也可放在模型目录。
    - `gpt_encoder.safetensors`：`tools/converter/gpt_encoder_safetensors.py`（从 `gpt_encoder.onnx`
      提取 24 层 GPT 编码器 296 个 F32 权重/位置表，约 319 MB），`GptEncoderBackend: safetensors`；
    - `gpt_step.safetensors`：`tools/converter/gpt_step_safetensors.py`（自动识别 V5 的 389 个
      I8/F32 动态量化权重或 v2ProPlus 的 292 个 F32 权重；v2ProPlus 权重按 `[out,in]` 存储供
      F32 GEMV，约 315 MB），`GptStepBackend: safetensors`；
    - `cfm_step.safetensors`：`tools/converter/cfm_step_safetensors.py`（从 `cfm_step.onnx`
      提取 22 层 DiT 的 323 个 F32 tensor，约 1.32 GB），`V5CfmStepBackend: safetensors`；
    - `v5_encp.safetensors`：`tools/converter/v5_encp_safetensors.py`（从 `v5_encp.onnx`
      提取 decode_encp 的 292 个 F32 tensor，约 45.17 M 参数 / 180.7 MB），`V5EncpBackend: safetensors`。
    - `sovits.safetensors`（v2ProPlus）：`tools/converter/sovits_safetensors.py`（从 `sovits.onnx`
      提取并折叠 weight_norm 后共 543 个 F32 tensor / 84.3 M 参数 / 337 MB），`SovitsBackend: safetensors`；
      纯托管实现 `SafetensorsSovits` 覆盖 MelStyleEncoder ref_enc + sv_emb/PReLU/ge_to512、
      codebook 查表 ×2、Conformer enc_p + MRTE、4 层 weight-norm ResidualCouplingBlock flow、
      VITS Generator（32 kHz）。与 ONNX（`noise_scale=0`）对拍：ge maxabs `1.1e-5`、ge512 `1.8e-5`、
      enc_p m/logs `9.3e-6`/`8.3e-7`、flow out、decoder 全部一致，最终 audio maxabs `4.9e-6`、cos 1.0；
      GPT Step F32 两步 topk indices 50/50 一致、k/v_new maxabs `7.6e-6`/`5.2e-6`；
      SSL `9.8e-6`、VQ 24/24 codes 一致。

    构建时不再需要 BLAS 库：默认是纯托管 AVX2/FMA SGEMM + 融合 direct Conv1d（无 AVX2/FMA
    时回退 `Vector<float>`）；`-p:AstraTTSNativeBlas=true` 只为其它 Sgemm 路径引入通用 OpenBLAS。
    验证：vocoder InferRef region:93 以 `atol=rtol=2e-5` 通过（max abs `1.94e-5`），440 帧
    native vs ONNX max abs `4.11e-5`；frontend spec maxabs `4.6e-5`、mel 余弦 `0.99999999`；
    vq_encoder 随机输入 110/110 codes 与 ONNX 一致；cfm_cond maxabs `8.1e-6`；ssl maxabs `8.0e-6`、
    余弦 `1.0`；bert hidden_states maxabs `6.49e-5`、余弦 `1.0`，phone_features 对 FP16 ONNX
    maxabs `5.01e-2`、余弦 `0.99999949`；gpt_encoder topk_values maxabs `1.82e-5`、indices 50/50 一致、
    k_cache/v_cache maxabs `1.49e-5`/`1.32e-5`、余弦 `1.0`；gpt_step 两步 topk_values maxabs
    `1.14e-5`/`3.34e-6`、indices 50/50 一致、k/v_new maxabs `2.38e-6`/`1.91e-6`；cfm_step velocity
    maxabs `5.60e-6`、余弦 `1.0`；v5_encp fea_ref/fea_todo maxabs `6.19e-5`/`6.09e-5`、ge maxabs
    `9.92e-5`；全 native 短句 ASR CER 0.000。440 帧声码器 18 线程中位约 `1.16 s`
    （纯托管，对比 CPU ORT 约 `1.19 s`，旧 im2col 实现 `4.30 s`）；gpt_step 约 `12.6 ms/步`
    （快于 ORT 约 20 ms/步）；cfm_cond/ssl/bert/gpt_encoder/cfm_step/v5_encp 当前仍比 ORT 慢，待后续优化。
    V5 的 10 个子图（frontend/vq_encoder/ssl/cfm_cond/cfm_step/bert/gpt_encoder/gpt_step/v5_encp/vocoder）
    均已支持 safetensors 后端；V2 引擎已移除 ONNX Runtime 路径，默认且仅支持 safetensors
    （模型目录必须含对应 `.safetensors`，旧配置中显式写 `onnx` 会直接报错；旧 V1 引擎仍保留 ORT）。
    v2ProPlus 的 6 个子图（ssl/vq_encoder/bert/gpt_encoder/gpt_step F32/sovits）同样默认 safetensors；
    V2ProPlus 需要模型目录下的 `sv_emb.npy`（`sv.onnx` 推理路径已移除）。
    模型目录放入对应 `.safetensors`，并配置 `SslBackend/BertBackend/VqEncoderBackend/GptEncoderBackend/
    GptStepBackend/SovitsBackend: safetensors` 后，非流式 `PredictAsync` 与流式 `PredictStreamAsync`
    全程不创建任何 ONNX session。实测（`test_models/exp_native/config.v2native.yaml`，短句
    “今天天气很不错，我们一起去公园散步吧。”）：非流式 `--bench 1` 总 2123.7 ms / 音频 4.60 s /
    **RTF 0.462**（gpt_step 900.4 ms/115 步, sovits 914.6 ms），长句 4573.1 ms / 10.88 s /
    **RTF 0.420**，ASR CER 均为 0.000；同机同句全 ONNX 基线单次 6266 ms。
    流式（`--stream-file`，默认参数）：短句首块 1.03–1.07 s、总 2.71–2.96 s / 4.12–4.76 s /
    **RTF 0.62–0.66**；长句首块 1.20–1.34 s、总 4.79–5.05 s / 9.76–10.72 s / **RTF 0.47–0.49**；
    ASR 绝大多数轮次 CER 0.000（偶发单字随机采样误差 0.025–0.0588，ASR 门禁 passed=true）。
    流式实现：`ISovits.CreateStream` / `IVitsStream.Push` 缓存音色/文本条件，每块全前缀重算
    enc_p+flow、仅对 VITS decoder 做左上下文 12 codes + 2 codes 等功率交叉淡化的滑窗；引擎以
    单深度后台任务将 Chunk 2..N 与 gpt_step 重叠（Chunk 1 同步满线程，EOS 冲刷满线程），
    共享 `Layers.cs` 的 ConvTranspose1d 多 tap 快路径与 `inChannels<=192` tileFrames=216 优化
    使 decoder 与 ups 2–4 显著提速（详见 `docs/PERFORMANCE_V2.md` §27）。
    v2ProPlus native 转换产物在 `resources/models_v2/default/`（vq/ssl/gpt_encoder/gpt_step/sovits.safetensors；
    BERT 复用 `resources/shared/v1_extra/bert/bert.safetensors`）。
    `v5_frontend` 的 mel 在线性幅度上平均相对误差约 `1.4e-4`（float32 FFT 舍入），不影响 ASR 验收。

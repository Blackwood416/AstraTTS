# GPT-SoVITS V5 原生 ONNX 预研与接入设计（已实现）

> **历史预研文档（已归档）**：V2 引擎现已移除 ONNX Runtime 路径，当前运行时架构见 `docs/ARCHITECTURE.md`。
> 本文档记录上游 GPT-SoVITS v5 的真实结构、ONNX 解耦设计与 AstraTTS 的接入方式。
> 早期版本曾把 `cfm_step` 描述成 `semantic + prompt_mel + spk_emb` 输入、把声码器
> 描述成 BigVGAN/Vocos、把 v5 声学谱描述成 48 kHz/hop 512，这些都是错的，现已全部纠正。

配套文档：
- 转换与验收细节：`docs/MODEL_CONVERSION_V5.md`
- 交接与完成报告：`docs/V5_REAL_MODEL_INTEGRATION.md`

---

## 一、GSV v5 的真实架构跃迁

与 v1/v2ProPlus（VITS 变分自编码器 + 可逆流耦合）相比，v5 换掉了整个声学解码器：

| 维度 | v2ProPlus | v5 (`v5turbo` / `v5dev`) |
| :--- | :--- | :--- |
| G2P / BERT / 自回归 GPT | 不变 | **不变**（同一套 symbols、同一个 T2S GPT） |
| 语义码 | 25 Hz RVQ (`ssl_proj` k=2 s=2 → 1024 bins) | **不变**（25 Hz，`ssl_proj.weight [768,768,2]`） |
| 声学模型 | VITS posterior/flow `dec` | **CFM 条件流匹配 + DiT 主干** |
| 声学谱 | 1025-bin 线性谱 @32 kHz | **100-bin log-mel @32 kHz, hop 320**（`mel_fn_v4`） |
| 声码器 | 内嵌于 `vits_model.dec` | **独立 `Generator`（HiFiGAN 变体）** |
| 输出采样率 | 32 kHz | **48 kHz**（`Generator` 上采样 10·6·2·2·2 = 480） |

关键事实（全部来自真实权重 `s2Gv5turbo.pth` 与上游 `module/models.py`）：

- `SynthesizerTrnV3(..., version="v5turbo")` 在 `version in {"v5dev","v5turbo"}` 时建立
  `CFMV5(100, DiT(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4,
  use_step_embedding=False))`。
- `ref_enc = MelStyleEncoder(704, style_vector_dim=512)`，输入是
  `refer_spec[:, :704]`——即**前 704 个线性谱通道**（不超过 1025）。
- 参考谱与参考 mel 是**两套完全不同的特征**，不能混用：
  - `refer_spec`：32 kHz，`n_fft=2048, hop=640, win=2048, center=False`，**幅度谱（无 log）**，1025 × T；
  - `refer_mel`：32 kHz，`n_fft=1280, hop=320, win=1280, n_mels=100, fmin=0, fmax=None, center=False`，
    `log(clamp(x,1e-5))` 后线性映射到 `[-1, 1]`（`spec_min=-12, spec_max=2`）。
- 48 kHz 只出现在**最终波形**；v5 的声学参考谱/目标 mel 全部是 32 kHz。
- `v5turbo` 默认 4 步、CFG 0.0；`v5dev` 默认 32 步、CFG 1.30；合法步数 `4/8/16/32`，CFG ∈ [0, 2]。
- 噪声温度 `0.875`；参考上下文上限 500 帧；单块目标上限 640 帧；总上下文 1000 帧；滚动尾部 32 帧。

---

## 二、条件流匹配（CFM）

### 1. 速度场与条件

DiT 学习速度场 $v_\theta(x_t, t, c)$，条件 `c` 由两部分拼成（`condition` 即 `mu`）：

```
mu = cat((features, target), dim=-1)        # [1, 512, T]   512 = DiT text_dim
condition = mu.transpose(2, 1)              # [1, T, 512]
```

其中 `features` 是 `decode_encp()` 产出的**参考**声学特征（来自参考语义码 + 参考音素 + `ge`），
`target` 是**目标**声学特征（来自 GPT 语义码 + 目标音素 + 同一个 `ge`）。

> 注意：`semantic`、`prompt_mel`、`spk_emb` **不**是 CFM 的输入。语义码必须先经过
> `decode_encp()` 的 `quantizer.decode → enc_p → bridge → ×2 → wns1` 才能进入 CFM。

### 2. 单步 Euler 积分（`CFMV5.inference`）

```
x   = randn(1, 100, T) * 0.875            # 噪声温度固定 0.875
x[..., :prompt_len] = 0                    # prompt 区强制清零
prompt_x = zeros(1, 100, T); prompt_x[..., :prompt_len] = prompt
for i in range(steps):                     # 4 / 8 / 16 / 32
    t = i / steps
    v = estimator(x, prompt_x, x_lens, t, condition)
    if cfg > 1e-5:
        v_neg = estimator(x, zeros_like(prompt_x), x_lens, t, condition)
        v = v + cfg * (v - v_neg)
    x = x + (1/steps) * v
    x[..., :prompt_len] = 0
```

`x_lens` 恒等于 `T`（`lengths = full((B,), mu.shape[1])`），因此 attention mask 恒为全 1，
在导出的图里可以安全省略，得到完全动态的时间轴。

### 3. CFG 负分支的等价化简

上游 `drop_audio_cond=True` 只影响 `prepare_static_cache()` 里的
`negative_condition = Linear(cat((zeros_like(cond), text_embed)))`，其中 `cond` 就是 `prompt_x`。
换句话说：**负分支 ≡ 用全零 `prompt_x` 再跑一次同一个 estimator**。
因此只需要一张 `cfm_step.onnx`，C# 侧多调一次即可，不需要 335 MB 权重翻倍。

### 4. 分块续接（`synthesize_v5_mel`）

参考 mel 与参考 feature 先按共同长度对齐，再只保留**最后 500 帧**；目标按
`min(1000 - 参考帧数, 640)` 切块：

- 第 0 块：`prompt = 原始参考 mel`，`features = 原始参考 feature`；
- 后续块：`prompt = 原始参考前段 + 上一块生成 mel 的最后 32 帧`，
  `features = 原始参考前段 + 上一块 target feature 的最后 32 帧`；
- 每块输出 `[..., prompt_len:]`（丢掉 prompt 区），拼接即得目标 mel。

---

## 三、AstraTTS 的原生 ONNX 解耦设计

设计原则：**外层 C# 调度 ODE 步进 + 内层纯无状态 ONNX**，不把循环塞进 ONNX `Loop` 算子
（易触发内存爆炸与跨平台调度异常）。

```
【文本前端 & G2P】 文本 → G2P → Phone IDs → bert.onnx / roberta.onnx
【自回归语义解码】 (BERT + Phones + Prompt) → gpt_encoder.onnx + gpt_step.onnx (KV Cache) → 语义序列
【参考音频特征】   参考 wav@32k → v5_frontend.onnx → refer_spec[1,1025,T] + refer_mel[1,100,T]
                  参考 wav@16k → ssl.onnx → vq_encoder.onnx → prompt_semantic
【条件编码】       v5_encp.onnx(prompt/target semantic+phones, refer_spec) → fea_ref / fea_todo / ge
【CFM ODE 循环】   C# 层：cfm_step.onnx × steps（含 CFG 负分支）→ mel_norm [1,100,T]
【反归一化+声码器】 (x+1)/2*14-12 → vocoder_48k.onnx → 48 kHz PCM
```

真实子图契约见 `docs/MODEL_CONVERSION_V5.md` 第 4 节。

### 为什么不用「整句一个大 ONNX」

- 步数 `4/8/16/32` 是用户可调参数，硬编码会失去 turbo/dev 的差异；
- 分块数随文本长度动态变化，ONNX 侧需要 `Loop`/`If`，ORT 各执行提供器支持度不一；
- 单图会把 335 MB DiT 与 57 MB 声码器绑死，无法单独替换/量化/跳过。

### 算子跨平台性

`cfm_step.onnx` 内部只有 Linear / Conv1d / LayerNorm / SiLU / Mish / GELU(tanh) /
`scaled_dot_product_attention` / RoPE 的 cos-sin 与旋转。没有任何自定义算子，
在 CPU（已验证）、DirectML、CoreML 上都是标准算子集。

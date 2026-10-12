# GPT-SoVITS v5 (Flow Matching 48kHz) 原生 ONNX 演进与预研方案

本文档记录关于上游 GPT-SoVITS (GSV) v5 核心技术变革的深度调研、数学原理、ONNX 原生导出解耦方案以及在 AstraTTS C# (.NET 10) 运行时的接入设计。

---

## 一、GSV v5 核心架构跃迁

与 v1/v2ProPlus（基于 VITS 变分自编码器与可逆流耦合层）相比，GSV v5 发生了根本性的声学建模变革：

| 维度 | v2ProPlus (现有 AstraTTS V2) | v5 (最新上游版本) |
| :--- | :--- | :--- |
| **采样率** | 32,000 Hz | **48,000 Hz** (广播级超清音质) |
| **声学模型** | VITS (Normalizing Flow + CVAE) | **CFM (Conditional Flow Matching 条件流匹配)** |
| **声学输出** | 潜变量 $z$ 直接经 HiFiGAN 解码 | 生成 48kHz 梅尔频谱图 (Mel-Spectrogram) |
| **独立声码器** | 内嵌于 VITS 单一前向计算图 | 采用现代高保真声码器 (BigVGAN-v2 / Vocos 变体) |
| **自回归 GPT** | 语义离散 Token 预测 | 扩容词表与多尺度上下文建模 |

---

## 二、条件流匹配 (CFM) 数学推导与推理过程

### 1. 连续时间常微分方程 (ODE)
流匹配定义了一个从初始高斯白噪声分布 $p_0(x) = \mathcal{N}(0, I)$ 到真实目标梅尔谱分布 $p_1(x)$ 的概率路径。模型学习速度场（Velocity Field）：
$$\frac{d x_t}{d t} = v_\theta(x_t, t, c)$$
其中：
- $x_t$ 为 $t \in [0, 1]$ 时刻的梅尔特征；
- $t$ 为连续时间标量步长；
- $c$ 为条件向量（包含 GPT 预测的语义序列、参考音频 Prompt 梅尔谱、说话人嵌入）。

### 2. 推理阶段数值积分 (ODE Integration)
在合成推理阶段，从 $x_0 \sim \mathcal{N}(0, I)$ 开始，通过 $N$ 步欧拉法（Euler Method）或中点法（Midpoint Method）完成数值积分：
$$x_{t + \Delta t} = x_t + \Delta t \cdot v_\theta(x_t, t, c), \quad \Delta t = \frac{1}{N}$$

---

## 三、AstraTTS 原生 ONNX 解耦设计

为避免在单个庞大 ONNX 模型内部封装不透明的循环控制流（Loop Operator 易引起内存爆炸与跨平台调度异常），AstraTTS 采用**“外层 C# 调度 ODE 步进 + 内层纯无状态 ONNX”**的设计哲学：

```
【文本前端 & G2P】
 文本 ──▶ G2P ──▶ Phone IDs ──▶ roberta.onnx (BERT)

【自回归语义解码 (GPT)】
 (BERT + Phones + Prompt) ──▶ gpt_encoder.onnx + gpt_step.onnx (KV Cache)
                                  │
                                  ▼
                             语义序列 (Semantic Tokens)

【条件流匹配 ODE 循环 (C# 外层控制)】
  x_0 ~ N(0, I) ──┐
                  ▼
  ┌──▶ For step = 0 to N-1 (t = step / N):
  │        │
  │        ▼
  │    cfm_step.onnx (预测单步速度场 v_t)
  │    Inputs: x_t, t, prompt_mel, semantic_tokens, spk_emb
  │    Output: v_t [1, n_mels, T]
  │        │
  │        ▼
  └──  x_{t+dt} = x_t + dt * v_t
                  │
                  ▼ (循环完成)
           目标梅尔谱图 [1, n_mels, T_mel]

【现代神经声码器 (48kHz)】
 目标梅尔谱图 ──▶ vocoder_48k.onnx ──▶ 48kHz PCM 波形
```

---

## 四、v5 原生 ONNX 子模型签名契约预研

### 1. `cfm_step.onnx` (单步速度场预测器)
- **Inputs**:
  - `x`: `float32 [1, 100, mel_len]` (当前带噪梅尔谱)
  - `t`: `float32 [1]` (当前时间标量，范围在 [0.0, 1.0])
  - `semantic`: `int64 [1, sem_len]` (GPT 语义离散 Token)
  - `prompt_mel`: `float32 [1, 100, prompt_len]` (参考音频前置梅尔谱)
  - `spk_emb`: `float32 [1, 512]` (说话人识别嵌入向量)
- **Outputs**:
  - `v`: `float32 [1, 100, mel_len]` (速度向量场)

### 2. `vocoder_48k.onnx` (48kHz 神经声码器)
- **Inputs**:
  - `mel`: `float32 [1, 100, mel_len]` (CFM 积分还原后的目标梅尔频谱)
- **Outputs**:
  - `audio`: `float32 [1, 1, time]` (48,000Hz 原始高保真音频)

---

## 五、C# 引擎接入规划（`TtsEngineV5.cs` 伪代码雏形）

```csharp
public async Task<float[]> SynthesizeV5Async(string text, string refAudioPath, int odeSteps = 10)
{
    // 1. 文本前端与 GPT 自回归解码
    var semanticTokens = await GenerateSemanticTokensAsync(text, refAudioPath);

    // 2. 初始化高斯噪声 x_0
    int melFrames = CalculateMelFrames(semanticTokens.Length);
    float[] currentMel = GenerateGaussianNoise(1, 100, melFrames);

    float dt = 1.0f / odeSteps;

    // 3. C# 调度 ODE 积分循环 (纯 CPU / GPU 零内存泄漏)
    for (int step = 0; step < odeSteps; step++)
    {
        float t = step * dt;
        float[] velocity = RunCfmStepSession(currentMel, t, semanticTokens, refMel, spkEmb);

        // 欧拉步进更新
        for (int i = 0; i < currentMel.Length; i++)
        {
            currentMel[i] += dt * velocity[i];
        }
    }

    // 4. 声码器生成 48kHz 音频
    float[] audio48k = RunVocoderSession(currentMel);
    return audio48k;
}
```

- **架构优势**：
  - **动态步数控制**：用户可在配置中自由调整 `OdeSteps: 4`（超低延迟实时对话）或 `OdeSteps: 16`（精品有声书高保真模式）；
  - **算子完全跨平台**：`cfm_step` 内部全为标准 Conv / Transformer 算子，无任何特殊动态算子，在 Windows DirectML、macOS Metal/CPU、Linux 均可稳定高效运行。
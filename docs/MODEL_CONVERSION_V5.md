# GPT-SoVITS v5 模型转换与部署规范 (AstraTTS V5 Native ONNX)

本指南面向模型训练者与开发者，详细说明如何使用 `tools/converter/v5_converter.py` 将上游微调好的 **GPT-SoVITS v5 (Flow Matching 48kHz)** 权重转换并导出为 AstraTTS 原生 ONNX 模型包，以及如何在 AstraTTS C# 引擎中加载与运行。

---

## 1. 架构跃迁与设计思想

GPT-SoVITS v5 相比于 v1/v2ProPlus（基于 VITS Normalizing Flow + CVAE）进行了根本性的声学架构演进：

| 特性 | V2ProPlus (现有版本) | V5 (最新版本) |
| :--- | :--- | :--- |
| **音频采样率** | 32,000 Hz | **48,000 Hz** (广播级超保真音质) |
| **声学核心** | VITS 变分自编码器 + 可逆流耦合层 | **CFM (条件流匹配，Conditional Flow Matching)** |
| **声码器架构** | 内嵌 HiFiGAN 单一静态图 | **独立 48kHz 神经声码器 (BigVGAN-v2 / Vocos 演化)** |
| **梅尔频道数** | 128 | **100** |
| **帧移 (Hop Length)** | 640 (~50 fps) | **512 (~93.75 fps)** |
| **语义帧率** | 25Hz / 50Hz | **25Hz** (每语义帧对应 1920 个 48kHz 音频采样) |
| **推理步数可调性** | 固定单步前向传播 | **动态可调 (Euler ODE 积分，4 ~ 16 步)** |

### AstraTTS 解耦哲学：外层 C# 调度 + 内层纯无状态 ONNX
为避免将庞大且复杂的常微分方程（ODE）积分循环硬编码进单个 ONNX 内部（易在 DirectML 或 macOS 上引发 `Loop` 算子崩溃或显存泄漏），AstraTTS 采用**解耦设计**：
1. **`cfm_step.onnx`**：纯无状态神经网络，接收当前带噪梅尔谱 $x_t$ 与时间步标量 $t$，预测速度向量场 $v_t$；
2. **C# 外层调度**：C# 引擎控制欧拉积分步进：
   $$x_{t + \Delta t} = x_t + \Delta t \cdot v_t, \quad \Delta t = \frac{1}{N}$$
3. **`vocoder_48k.onnx`**：将最终生成的干净梅尔频谱 $x_1$ 一次性还原为 48kHz 高保真波形。

同时，转换器也支持导出封装版 **`sovits.onnx`**，保持与现有 V2 引擎单模型接口的最大兼容性。

---

## 2. 模型包目录结构 (Model Bundle Specification)

导出的 V5 模型包存放于 `resources/models_v2/<avatar_or_model_name>/`（例如测试模型位于 `resources/models_v2/test_v5/`），标准文件清单如下：

```
resources/models_v2/test_v5/
├── config.json           # 模型元数据、48kHz 声学参数与动态符号表 (>= 700 符号)
├── cfm_step.onnx         # [解耦模式] 单步流匹配速度场预测模型 (float32)
├── vocoder_48k.onnx      # [解耦模式] 48kHz 神经声码器上采样模型 (512x)
├── sovits.onnx           # [封装模式] 端到端语义到 48kHz PCM 波形生成模型
├── gpt_encoder.onnx      # 自回归文本前缀与 KV-Cache 初始化模型
├── gpt_step.onnx         # 自回归单步语义离散 Token 生成模型
├── bert.onnx             # 多语言文本特征提取模型 (Chinese RoBERTa 等)
├── ssl.onnx              # 语音自监督特征提取模型 (HuBERT)
├── vq_encoder.onnx       # 离散语义代码提取模型
└── sv_emb.npy            # 说话人识别嵌入向量 (512 或 20480 维 float32)
```

---

## 3. 子模型输入输出签名规范 (I/O Contracts)

### (1) `cfm_step.onnx` (单步速度场预测器)
- **输入张量**:
  - `x`: `float32 [batch, 100, mel_len]`（当前时间步带噪梅尔谱，动态时间维度 `mel_len`）
  - `t`: `float32 [batch]` 或 `float32 [1]`（时间标量步长，取值范围 $[0.0, 1.0]$）
  - `semantic`: `int64 [batch, sem_len]`（自回归 GPT 预测的离散语义 Token）
  - `prompt_mel`: `float32 [batch, 100, prompt_len]`（参考音频梅尔频谱 Prompt）
  - `spk_emb`: `float32 [batch, 512]`（说话人特征向量）
- **输出张量**:
  - `v`: `float32 [batch, 100, mel_len]`（当前时刻梅尔谱的速度场预测向量）

### (2) `vocoder_48k.onnx` (48kHz 神经声码器)
- **输入张量**:
  - `mel`: `float32 [batch, 100, mel_len]`（流匹配积分收敛后的完整目标梅尔频谱）
- **输出张量**:
  - `audio`: `float32 [batch, 1, time]`（48,000 Hz 原始 PCM 音频，满足 $\text{time} = 512 \times \text{mel\_len}$）

### (3) `sovits.onnx` (封装模式端到端模型)
- **输入张量**:
  - `pred_semantic`: `int64 [batch, 1, sem_len]`（合成目标的语义 Token）
  - `text_seq`: `int64 [batch, text_len]`（音素/文本 ID 序列）
  - `refer_spec`: `float32 [batch, 1025, ref_len]`（参考音频线性频谱图）
  - `noise_scale`: `float32 [1]`（噪声尺度因子，典型值为 0.35）
  - `speed`: `float32 [1]`（可选，语速控制因子，默认 1.0）
  - `sv_emb`: `float32 [batch, sv_dim]`（可选，说话人向量，支持 512 或 20480 维）
- **输出张量**:
  - `audio`: `float32 [batch, 1, time]`（48,000 Hz 原始 PCM 音频，满足 $\text{time} = 1920 \times \text{sem\_len}$）

---

## 4. 转换器使用指南 (`tools/converter/v5_converter.py`)

### 命令行参数一览

| 参数 | 必需 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--gpt` | 是* | `None` | 训练好的 GPT 检查点文件路径 (`.ckpt` 或 `.pth`) |
| `--sovits` | 是* | `None` | 训练好的 SoVITS v5 检查点文件路径 (`.pth`) |
| `--out` | 否 | `resources/models_v2/test_v5` | ONNX 模型包输出目录 |
| `--templates` | 否 | `resources/models_v2/default` | 共享底座模型与模板目录 |
| `--ref_audio` | 否 | `None` | 可选参考音频路径，用于提取目标音色 `sv_emb.npy` |
| `--sample_steps` | 否 | `4` | CFM ODE 欧拉积分步数（推荐: 4 步极速实时，16 步极致音质） |
| `--cfg_rate` | 否 | `0.0` | 无分类器指导强度 (Classifier-Free Guidance) |
| `--export_mode` | 否 | `both` | 导出模式：`decoupled` (CFM + 声码器), `encapsulated` (单一 sovits), 或 `both` |
| `--create_test_model` | 否 | `False` | 自动生成完整且轻量的测试 V5 模型包（无需外部检查点） |

*\*注：指定 `--create_test_model` 时，无需提供 `--gpt` 与 `--sovits`。*

---

### 典型转换场景与示例

#### 场景 A: 转换自定义训练的 GSV v5 检查点（解耦 + 封装全导出）
```bash
python tools/converter/v5_converter.py \
    --gpt path/to/my_char_gpt.ckpt \
    --sovits path/to/my_char_sovits.pth \
    --out resources/models_v2/my_character_v5 \
    --ref_audio references/my_character_prompt.wav \
    --sample_steps 4 \
    --export_mode both
```

#### 场景 B: 仅导出解耦流匹配与 48kHz 声码器（针对 C# 流式合成）
```bash
python tools/converter/v5_converter.py \
    --gpt path/to/my_char_gpt.ckpt \
    --sovits path/to/my_char_sovits.pth \
    --out resources/models_v2/my_character_decoupled \
    --export_mode decoupled \
    --sample_steps 4
```

#### 场景 C: 一键生成测试 V5 模型包（供单元测试与 CI/CD 验证）
```bash
python tools/converter/v5_converter.py --create_test_model --out resources/models_v2/test_v5
```

---

## 5. Python 编程接口 (Programmatic API)

除了 CLI 之外，转换器支持在 Python 脚本或自动化流水线中直接调用：

```python
from tools.converter.v5_converter import create_test_v5_model, convert_v5

# 1. 编程方式创建测试模型包
created_files = create_test_v5_model(
    output_dir="resources/models_v2/test_v5",
    sample_steps=4,
    cfg_rate=0.0,
    export_mode="both"
)
print("Created files:", created_files.keys())

# 2. 编程方式转换真实检查点
convert_v5(
    gpt_path="checkpoints/gpt.ckpt",
    sovits_path="checkpoints/sovits.pth",
    out_dir="resources/models_v2/avatar_v5",
    sample_steps=4,
    export_mode="both"
)
```

---

## 6. 模型验证与排错 (Verification & Diagnostics)

在生成或转换模型后，可使用以下脚本全面校验模型完整性、动态轴与推理输出：

```python
import os, json, numpy as np, onnx, onnxruntime as ort

model_dir = "resources/models_v2/test_v5"

# 1. 验证 config.json
with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
assert cfg["data"]["sampling_rate"] == 48000
assert cfg["model"]["version"] == "v5"
assert len(cfg["symbol_to_id"]) >= 700

# 2. 验证所有 ONNX 模型
for f in os.listdir(model_dir):
    if f.endswith(".onnx"):
        path = os.path.join(model_dir, f)
        m = onnx.load(path)
        onnx.checker.check_model(m)
        sess = ort.InferenceSession(path)
        print(f"Verified {f}: OK")
```

---

## 7. AstraTTS C# 引擎集成指南

在 C# 客户端或服务端引擎中，加载与调度 V5 模型的伪代码流程：

```csharp
// 1. 初始化会话
var cfmSession = new InferenceSession("resources/models_v2/test_v5/cfm_step.onnx", sessionOptions);
var vocSession = new InferenceSession("resources/models_v2/test_v5/vocoder_48k.onnx", sessionOptions);

// 2. 调度外层 ODE 欧拉积分
int sampleSteps = config.ExportOptions?.SampleSteps ?? 4;
float dt = 1.0f / sampleSteps;

// 初始化高斯白噪声梅尔谱: [1, 100, melFrames]
float[] currentMel = GenerateGaussianNoise(1, 100, melFrames);

for (int step = 0; step < sampleSteps; step++)
{
    float t = step * dt;
    // 运行单步速度场预测
    float[] velocity = RunCfmStep(cfmSession, currentMel, t, semanticTokens, promptMel, spkEmb);
    
    // 欧拉步进
    for (int i = 0; i < currentMel.Length; i++)
    {
        currentMel[i] += dt * velocity[i];
    }
}

// 3. 神经声码器还原 48kHz 波形
float[] pcm48k = RunVocoder(vocSession, currentMel);
```

通过此方案，开发者能够平滑将现有 AstraTTS 系统从 V2 架构迁移升级至拥有 48kHz 超清广播级音质与极速流匹配的 GPT-SoVITS v5。

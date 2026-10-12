# AstraTTS V2 原生模型张量契约规范 (Model Tensor Specification)

本规范详细定义 AstraTTS V2 原生引擎（基于 GPT-SoVITS_minimal_inference 架构）所要求的 7 个 ONNX 子模型的输入输出张量（Tensor）契约、数据类型与维度形状定义。

---

## 一、模型全景总览

| 模型文件名 | 功能描述 | 核心输入 | 核心输出 |
| :--- | :--- | :--- | :--- |
| `ssl.onnx` | HuBERT 特征提取器 | 16kHz 音频波形 [1, T] | 帧级隐层状态 [1, 768, T_ssl] |
| `bert.onnx` | 文本语义表征 (RoBERTa) | Token IDs [1, seq_len] | 语义特征 [1, seq_len, 1024] |
| `vq_encoder.onnx` | 语义向量量化 (VQ) | SSL 特征 [1, 768, T_ssl] | 离散提示词序列 [1, 1, T_ssl] |
| `gpt_encoder.onnx` | GPT 条件编码器 | 音素 + 提示词 + BERT | 初始 Top-K 候选、KV-Cache、长度 |
| `gpt_step.onnx` | GPT 单步自回归解码器 | 当前 Token + 历史 KV-Cache | 下一步 Top-K、更新后 KV-Cache |
| `sovits.onnx` | VITS 声学解码声码器 | 目标语义序列 + 文本 + 参考梅尔谱 + 说话人嵌入 | 32kHz 原始音频波形 [1, 1, T_wav] |
| `sv.onnx` | ERes2NetV2 说话人识别 (可选) | 16kHz 音频波形 [1, T] | 说话人向量 `sv_emb` [1, 20480] |

---

## 二、子模型张量契约详细定义

### 1. `ssl.onnx` (HuBERT 16kHz)
- **Inputs**:
  - `audio`: `float32 [1, time]` （归一化在 [-1.0, 1.0] 的 16000Hz 单声道音频）
- **Outputs**:
  - `last_hidden_state`: `float32 [1, 768, time]` （时间步下采样比为 320）

### 2. `bert.onnx` (RoBERTa Feature Extractor)
- **Inputs**:
  - `input_ids`: `int64 [1, seq_len]`
  - `attention_mask`: `int64 [1, seq_len]`
  - `token_type_ids`: `int64 [1, seq_len]`
- **Outputs**:
  - `hidden_states`: `float32 [1, seq_len, 1024]`

### 3. `vq_encoder.onnx` (Vector Quantization)
- **Inputs**:
  - `ssl_content`: `float32 [1, 768, time]` （来自 `ssl.onnx`）
- **Outputs**:
  - `codes`: `int64 [1, 1, time]` （离散语义 token 序列）

### 4. `gpt_encoder.onnx` (Autoregressive Prefix Encoder)
- **Inputs**:
  - `phoneme_ids`: `int64 [1, text_len]` （目标合成文本与参考文本合并后的音素 ID）
  - `prompts`: `int64 [1, prompt_len]` （参考音频的 VQ Codes）
  - `bert_feature`: `float32 [1, 1024, text_len]` （转置后的文本 BERT 表征）
- **Outputs**:
  - `topk_values`: `float32 [1, 50]` （首个预测 token 的候选概率对数）
  - `topk_indices`: `int64 [1, 50]` （首个预测 token 的候选 ID）
  - `k_cache`: `float32 [layers=24, batch=1, max_len=2000, head_dim=512]` （已编码的 Key 缓存）
  - `v_cache`: `float32 [layers=24, batch=1, max_len=2000, head_dim=512]` （已编码的 Value 缓存）
  - `x_len`: `int64 [1]` （文本序列有效长度）
  - `y_len`: `int64 [1]` （参考音频 prompt 有效长度）

### 5. `gpt_step.onnx` (Single-Step AR KV Decoder)
- **Inputs**:
  - `samples`: `int64 [1, 1]` （上一步采样的 Token ID）
  - `k_cache`: `float32 [24, batch=1, max_len=2000, head_dim=512]`
  - `v_cache`: `float32 [24, batch=1, max_len=2000, head_dim=512]`
  - `x_len`: `int64 [1]`
  - `y_len`: `int64 [1]`
  - `idx`: `int64 [1]` （当前解码步长索引）
- **Outputs**:
  - `topk_values`: `float32 [1, 50]`
  - `topk_indices`: `int64 [1, 50]`
  - `k_cache_new`: `float32 [24, 1, 2000, 512]` （写入新步长后的 K 缓存）
  - `v_cache_new`: `float32 [24, 1, 2000, 512]` （写入新步长后的 V 缓存）

### 6. `sovits.onnx` (VITS Acoustic Generator)
- **Inputs**:
  - `pred_semantic`: `int64 [1, 1, sem_len]` （GPT 自回归生成的语义 Token 序列）
  - `text_seq`: `int64 [1, text_len]` （目标合成文本的音素 ID）
  - `refer_spec`: `float32 [1, 1025, ref_len]` （参考音频通过 STFT 提取的线性梅尔频谱）
  - `sv_emb`: `float32 [1, 20480]` （说话人身份表征向量；若模型目录下有预计算的 `sv_emb.npy` 则直接复用）
  - `noise_scale`: `float32 [1]` （采样噪声缩放因子，通常为 0.35f 左右）
  - *(可选参数)* `speed`: `float32 [1]` （语速缩放因子）
- **Outputs**:
  - `audio`: `float32 [1, 1, time]` （32000Hz 原始时域语音波形，范围在 [-1.0, 1.0]）

### 7. `sv.onnx` (ERes2NetV2 说话人编码器，可选)
- **Inputs**:
  - `audio_16k`: `float32 [1, time]` （16000Hz 参考音频）
- **Outputs**:
  - `sv_emb`: `float32 [1, 20480]`

---

## 三、模型配置文件 `config.json` 规范

每个 V2 模型目录下必须包含一份由导出工具生成的 `config.json`，供 C# 运行时解析动态超参：

```json
{
  "data": {
    "sampling_rate": 32000,
    "filter_length": 2048,
    "hop_length": 640,
    "win_length": 2048,
    "n_speakers": 300
  },
  "model": {
    "version": "v2ProPlus",
    "semantic_frame_rate": "25hz"
  },
  "export_options": {
    "max_len": 2000,
    "dynamic_axes": true
  },
  "symbol_to_id": {
    "_": 0,
    "a": 1,
    "b": 2
  }
}
```
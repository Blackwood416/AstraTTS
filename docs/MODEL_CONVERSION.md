# AstraTTS 模型转换与资产制作指南

本文档介绍如何将官方 GPT-SoVITS 微调训练产出的模型权重（`.ckpt` 与 `.pth`）转换为 AstraTTS 所需的模型格式。

> **V2 引擎已移除 ONNX Runtime**：`v2_converter.py` 默认会先导出 ONNX，再自动调用 `native_safetensors.py` 生成全部 `.safetensors` 并校验产物；V2 引擎运行时只读取 `.safetensors`。ONNX 仅作为转换中间产物/调试兼容保留。

---

## 一、环境准备

推荐使用项目自带的嵌入式环境（`tools/converter/runtime`）或系统已有的 Python 3.10+ 环境：

```bash
pip install torch onnx onnxsim numpy soundfile safetensors
```

---

## 二、V2 原生模型转换指南 (推荐 / v2ProPlus)

针对 GPT-SoVITS **v2ProPlus** 训练产出的权重文件：

### 1. 转换命令

V2ProPlus 转换需要提供说话人嵌入来源（推荐通过 `--ref_audio` 从参考音频实时提取 `sv_emb.npy`，也支持通过 `--sv_emb` 传入已有嵌入文件，或 `--allow_template_sv_emb` 显式回退复制模板嵌入）：

```bash
python tools/converter/v2_converter.py \
  --gpt "path/to/character_gpt.ckpt" \
  --sovits "path/to/character_sovits.pth" \
  --ref_audio "path/to/reference.wav" \
  --out "resources/models_v2/my_avatar" \
  --templates "resources/models_v2/default"
```

> **关于 `--ref_audio` 预处理**：`v2_converter.py` 内置纯 NumPy 的 Kaiser 窗 sinc 带限抗混叠重采样器（支持 32 kHz / 44.1 kHz / 48 kHz 等任意采样率转 16 kHz）与 Kaldi 兼容 80-bin FBank 特征提取（与 `torchaudio.compliance.kaldi.fbank` 默认参数对齐），**无需额外安装 `torchaudio` 或 `scipy`**，并会在 `config.json` 的 `provenance.sv_emb` 中写入 `feature_pipeline: "kaldi_fbank_80_v1"` 与 `resampler: "bandlimited_sinc_16k"` 溯源标记。

### 2. 转换产物结构

转换完成后，目标目录（如 `resources/models_v2/my_avatar/`）将包含以下完整文件：
- `config.json`：由 SoVITS 权重与元数据生成的动态超参数配置（含 732 个音素的 `symbol_to_id`）
- `sovits.safetensors`：更新了目标音色权重的 VITS 声学解码声码器（V2 引擎必需）
- `vq_encoder.safetensors`：语义离散量化器
- `gpt_encoder.safetensors`：自回归语义前置编码器
- `gpt_step.safetensors`：单步自回归 KV-Cache 步进解码器（v2ProPlus 为 F32 schema）
- `ssl.safetensors`：HuBERT 基础模型（共享继承）
- `bert.safetensors`：RoBERTa 基础模型（共享继承；引擎优先读取 `shared/v1_extra/bert/bert.safetensors`）
- `sv_emb.npy`：说话人嵌入向量（通过 `--ref_audio` 计算，或由 `--sv_emb` / `--allow_template_sv_emb` 指定；V2 引擎运行时直接加载该预计算向量）
- 同名 `.onnx` 文件：转换中间产物/调试兼容（V2 引擎不加载）；`--no_native` 可跳过 safetensors 生成

也可对已导出的 ONNX 模型目录单独补跑原生转换：

```bash
python tools/converter/native_safetensors.py --model-dir resources/models_v2/my_avatar --format v2
```

### 3. 在 AstraTTS 中启用新角色

在 `config.yaml` 中将引擎指向 V2，并添加新 Avatar：

```yaml
UseEngineV2: true
DefaultAvatarId: my_avatar

Avatars:
- Id: my_avatar
  Name: 我的角色
  Description: '基于 v2ProPlus 训练的角色模型'
  DefaultReferenceId: default
  References:
  - Id: default
    Name: 参考音频
    AudioPath: "path/to/reference.wav"
    Text: "参考音频对应的文字内容"
    Language: zh
```

---

## 三、V1 引擎模型转换指南 (历史兼容)

若仍需转换基于 Genie-TTS 模板的 V1 模型：

```bash
python tools/converter/v1_converter.py \
  --ckpt "path/to/character.ckpt" \
  --pth "path/to/character.pth" \
  --shells "tools/converter/templates" \
  --out "resources/models_v1/my_avatar"
```

---

## 四、模型优化与量化

V2/V5 引擎直接加载 `.safetensors`，不需要再对 ONNX 做 simplify/quantize；V5 `gpt_step` 的 int8 slot 格式由 `gpt_step_safetensors.py` 自动识别。旧的 `AstraTTS.Core/scripts/simplify_models.py` / `quantize_models.py` 仅适用于历史 V1 ONNX 模型。

---

## 五、常见问题排查

1. **Missing 'PK' header 警告**：
   部分 GPT-SoVITS WebUI 导出的 SoVITS 权重未写入标准 Zip PK 头。转换工具内置了内存自动修补机制，通常无需人工处理。
2. **符号表长度不匹配**：
   V2 引擎启动时会通过 `Symbols.LoadDynamicSymbols(modelConfig.SymbolToId)` 自动加载模型专有的符号表，确保训练扩展的特殊音素不丢失。
3. **`verify_model_dir.py` 提示 `provenance.sv_emb` 缺少或版本不匹配 `feature_pipeline` 警告**：
   旧版 `v2_converter.py --ref_audio` 使用线性插值重采样和非 Kaldi 滤波器组，会导致 `sv_emb.npy` 音色漂移。校验工具会对此类旧模型包发出警告（不会强制失败以保持向后兼容）。建议直接用最新版 `v2_converter.py` 配合原始参考音频重新转换并校验：

   ```bash
   python tools/converter/v2_converter.py \
     --gpt "path/to/character_gpt.ckpt" \
     --sovits "path/to/character_sovits.pth" \
     --ref_audio "path/to/reference.wav" \
     --out "resources/models_v2/my_avatar" \
     --templates "resources/models_v2/default"

   python tools/converter/verify_model_dir.py resources/models_v2/my_avatar --format v2
   ```
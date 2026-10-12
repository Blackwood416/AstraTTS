# AstraTTS 模型转换与资产制作指南

本文档介绍如何将官方 GPT-SoVITS 微调训练产出的模型权重（`.ckpt` 与 `.pth`）转换为 AstraTTS 所需的 ONNX 格式。

---

## 一、环境准备

推荐使用项目自带的嵌入式环境（`tools/converter/runtime`）或系统已有的 Python 3.10+ 环境：

```bash
pip install torch onnx onnxsim numpy soundfile
```

---

## 二、V2 原生模型转换指南 (推荐 / v2ProPlus)

针对 GPT-SoVITS **v2ProPlus** 训练产出的权重文件：

### 1. 转换命令

```bash
python tools/converter/v2_converter.py \
  --gpt "path/to/character_gpt.ckpt" \
  --sovits "path/to/character_sovits.pth" \
  --out "resources/models_v2/my_avatar" \
  --templates "resources/models_v2/default"
```

### 2. 转换产物结构

转换完成后，目标目录（如 `resources/models_v2/my_avatar/`）将包含以下完整文件：
- `config.json`：由 SoVITS 权重与元数据生成的动态超参数配置（含 732 个音素的 `symbol_to_id`）
- `sovits.onnx`：更新了目标音色权重的 VITS 声学解码声码器
- `vq_encoder.onnx`：语义离散量化器
- `gpt_encoder.onnx`：自回归语义前置编码器
- `gpt_step.onnx`：单步自回归 KV-Cache 步进解码器
- `ssl.onnx`：HuBERT 基础模型（共享继承）
- `bert.onnx`：RoBERTa 基础模型（共享继承）
- `sv.onnx`：ERes2NetV2 说话人识别模型（若模板存在则自动继承）
- `sv_emb.npy`：预计算说话人嵌入向量（若提供了 `--ref_audio` 参数）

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

1. **图结构简化与常量折叠 (onnxsim)**：
   ```bash
   python AstraTTS.Core/scripts/simplify_models.py \
     --input_dir "resources/models_v2/my_avatar" \
     --output_dir "resources/models_v2/my_avatar_opt"
   ```
2. **CPU 动态 INT8 量化 (需测试音质)**：
   ```bash
   python AstraTTS.Core/scripts/quantize_models.py \
     --input_dir "resources/models_v2/my_avatar" \
     --output_dir "resources/models_v2/my_avatar_int8"
   ```

---

## 五、常见问题排查

1. **Missing 'PK' header 警告**：
   部分 GPT-SoVITS WebUI 导出的 SoVITS 权重未写入标准 Zip PK 头。转换工具内置了内存自动修补机制，通常无需人工处理。
2. **符号表长度不匹配**：
   V2 引擎启动时会通过 `Symbols.LoadDynamicSymbols(modelConfig.SymbolToId)` 自动加载模型专有的符号表，确保训练扩展的特殊音素不丢失。
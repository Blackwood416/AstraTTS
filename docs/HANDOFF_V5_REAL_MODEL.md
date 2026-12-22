# AstraTTS V5 真实模型接入 Handoff

> **历史交接文档（已归档）**：当前架构请见 `docs/ARCHITECTURE.md`，工程化状态见 `docs/ENGINEERING.md`。
>
> **状态：已完成。** 本文件是接手时的任务交接记录，里面的「当前状态」章节描述的是接手前的情况。
> 实际的修复内容、数值/ASR 验收结果与复核命令见 `docs/V5_REAL_MODEL_INTEGRATION.md`，
> 转换契约见 `docs/MODEL_CONVERSION_V5.md`。
>
> 接手后另完成两项（详见 `V5_REAL_MODEL_INTEGRATION.md` §8）：
> **fp16 权重导出**（子图 1527 MB → 797 MB，已是默认）与
> **窗口式真流式**（移植上游 `stream_v5_windows`，算法层与上游逐样本一致）。

## 1. 当前状态

- 工作目录：`E:\RiderProjects\AstraTTS`
- 分支：`main`
- `HEAD`：`dedb8f7 feat(v5): 支持 GPT-SoVITS v5 条件流匹配 (CFM 48kHz) 推理闭环与模型转换工具`
- `git status`：`## main...origin/main [ahead 7]`
- 当前只有未跟踪目录 `test_models/`，本轮没有产生已跟踪代码改动。
- 上一轮真实会话 `01a15966-7fe4-71e3-92a1-6bfd07cb4e4b` 因上下文耗尽中断。用户随后明确要求停止继续实现，改由其他 agent 接手。

用户此前给出的目标原文：

> 将 v5 模型转换逻辑融入 v2_converter，因为 v5 也跑在 v2 引擎上，找实际模型真实运行转换和推理，找 ASR 验证音频内容而不是靠能量判断。

验收标准不是“有非空音频”或“有 48kHz 采样率”，而是：

1. 使用真实 GPT-SoVITS v5 权重完成转换。
2. 转换后的 ONNX 能实际推理出可听语音。
3. 用 ASR 识别生成音频，文本内容与输入文本一致或高度接近。
4. v5 转换入口位于 `tools/converter/v2_converter.py`，不要继续维护两套互相矛盾的转换器。

## 2. 已下载的真实 v5 资产

目录：`test_models/gsv-v5-pretrained/`

| 文件 | 大小 | 状态 |
| --- | ---: | --- |
| `s2Gv5turbo.pth` | 766,406,144 bytes | 已下载，zip/PK 格式 |
| `vocoder.pth` | 57,761,163 bytes | 已下载，`OrderedDict`，194 个权重 |

下载来源（上一轮会话确认）：

- Hugging Face 仓库：`lj1995/GPT-SoVITS`
- 固定 revision：`8f8857563c040d542de108a2c18b0425abd6c9c5`
- 路径：`gsv-v5-pretrained/s2Gv5turbo.pth`
- 路径：`gsv-v5-pretrained/vocoder.pth`

注意：

- `test_models/` 当前未被 `.gitignore` 忽略，且文件约 824 MB。不要把这两个权重提交到仓库；后续要么移动到 `%TEMP%`，要么把 `test_models/` 加入 `.gitignore`。
- SHA256 尚未计算。不要在没有校验的情况下假定文件完整；可用 PowerShell `Get-FileHash` 补做。

`s2Gv5turbo.pth` 的关键检查结果：

- 顶层键：`scaler_state_dict`, `weight`, `config`, `info`
- `weight` 约 681 个张量
- 顶层权重前缀统计：
  - `cfm`: 363
  - `enc_p`: 235
  - `wns1`: 55
  - `ref_enc`: 18
  - `quantizer`: 4
  - `ssl_proj`: 2
  - `bridge`: 2
  - `linear_mel`: 2
- `lora_rank` 为 `None`
- `info` 为类似：`fp16 converted from final_G_20018400_60_G_207000_40.pth; aligned to s2Gv4.pth keys`
- 代表性形状：
  - `enc_p.ssl_proj.weight`: `[192, 768, 1]`
  - `ssl_proj.weight`: `[768, 768, 2]`
  - `linear_mel.weight`: `[100, 512, 1]`
  - `cfm.estimator.proj_out.weight`: `[100, 1024]`

结论：这看起来是完整的 v5 SoVITS 状态字典，而不是需要另行合并的 LoRA 文件；但必须显式设置 `version="v5turbo"`，不要仅依赖文件大小或文件名判断版本。

`vocoder.pth` 的键以 `conv_pre`、`ups.*`、`resblocks.*`、`conv_post` 为主，匹配上游 `Generator` 声码器。

## 3. 当前代码的真实问题

### 3.1 `tools/converter/v5_converter.py` 目前是占位/玩具实现

该文件中的：

- `CFMStepModel`
- `Vocoder48kModel`
- `SoVITSV5Model`

都是很小的随机初始化测试网络，不是上游真实 v5 架构。`create_test_v5_model()` 会生成这些玩具模型；`convert_v5()` 在模板缺失时也会导出随机初始化模型，甚至生成 dummy SSL/BERT/GPT/VQ 模型。

因此：

- `resources/models_v2/test_v5/` 里的 `cfm_step.onnx`（约 737 KB）、`vocoder_48k.onnx`（约 350 KB）、`sovits.onnx`（约 1.26 MB）不是真实 v5 模型。
- `test_outputs/test_v5_output_48k.wav` 是玩具模型的输出，不能作为真实 v5 验收证据。
- `AstraTTS.Tests/V2EngineTests.cs` 中的 `TestInferenceEngineV2_V5Synthesis_48kHzAudio` 只验证非空、能保存 WAV，属于形状测试，不是内容测试。

### 3.2 `tools/converter/v2_converter.py` 还没有 v5 分支

当前 `convert_v2()` 只做：

- 加载 GPT/SoVITS checkpoint
- 生成 v2ProPlus 配置
- 通过 `inject_weights_to_onnx()` 把权重按名字塞进 v2 模板
- 复制共享模型

它没有真实 v5 模型实例化、v5 子模型导出或 v5 版本识别。

### 3.3 C# 引擎当前按错误的 v5 张量契约实现

`AstraTTS.Core/Core/InferenceEngineV2.cs` 中：

- `LoadModels()` 会加载 `sovits.onnx`、`cfm_step.onnx`、`vocoder_48k.onnx`
- `RunSoVITS()` 在 `_isV5` 时转到 `RunCfmOde()`
- `RunCfmOde()` 假设 `cfm_step.onnx` 输入是：
  - `x`
  - `t`
  - `semantic`
  - `prompt_mel`
  - `spk_emb`

这与真实 v5 CFM 不一致。真实 v5 单步速度场需要：

- `x`: `[B, 100, T]`
- `prompt_x`: `[B, 100, T]`
- `x_lens`: `[B]`
- `t`: `[B]`
- `condition` / `mu`: `[B, T, 512]`

真实 CFM 不接收当前这种 `semantic + prompt_mel + spk_emb` 组合。语义码和参考音频必须先通过 v5 `decode_encp()` 变成 `fea_ref`、`fea_todo` 和 `ge`，然后拼接成 CFM 的 `mu`。

此外当前 `RunCfmOde()` 还有这些错误：

- `melLen = predSemantic.Length * 3.75` 是错误估算。真实长度应来自 `decode_encp()` 的 `fea_todo` 时间维。
- 噪声温度按 1.0 处理；真实 v5 是 `0.875`。
- CFG 参数只被读取，没有执行负条件分支；真实 v5 在 `cfg > 1e-5` 时会用 `drop_audio_cond=True` 再跑一次 estimator。
- 没有传入 `prompt_x`、`x_lens`、`condition`。
- `RunSoVITS()` 没有把参考语义码、参考音素、参考 mel 传给 v5 路径。

### 3.4 参考音频预处理参数错误

`AstraTTS.Core/Core/TtsEngineV2.cs` 的 `PrepareReference()` 当前：

- 以 `_engine.SamplingRate` 读取参考音频；v5 最终输出是 48 kHz，但 v5 声学参考谱应使用 32 kHz。
- `ComputeSpectrogram()` 使用 `fftSize=2048`、`hopLength=512`，这是错误的 v5 线性谱参数。
- 没有单独计算 v5 的 100 通道、32 kHz、`n_fft=1280`、`hop=320` 参考 mel。
- `ComputeSpectrogram()` 的 padding 和 Hann 窗与上游 `torch.stft` 不完全一致；真实 v5 参考谱需要 reflect padding 和周期性 Hann 窗。

### 3.5 当前文档包含错误契约

`docs/MODEL_CONVERSION_V5.md` 和 `docs/GSV_V5_NATIVE_ONNX_RESEARCH.md` 中的以下描述需要修正：

- 把 `cfm_step` 描述成 `semantic + prompt_mel + spk_emb` 输入。
- 把 v5 mel 描述成 48 kHz、hop 512、93.75 fps、512x vocoder。
- 把 `sovits.onnx` 描述成简单的 1920x 上采样。

真实 v5 的关键参数见下一节。

## 4. 上游真实 v5 结构

本地上游 checkout：

```text
C:\Users\Administrator\AppData\Local\Temp\GPT-SoVITS-upstream
```

- Git HEAD：`b4570b8`
- sparse checkout：`/GPT_SoVITS/`, `/docs/`, `/README.md`, `/requirements.txt`
- 关键文件：
  - `GPT_SoVITS/module/models.py`
  - `GPT_SoVITS/module/models_v5.py`
  - `GPT_SoVITS/module/v5_inference.py`
  - `GPT_SoVITS/TTS_infer_pack/TTS.py`
  - `GPT_SoVITS/f5_tts/model/backbones/dit.py`
  - `GPT_SoVITS/f5_tts/model/modules.py`

### 4.1 模型结构

`SynthesizerTrnV3` 在 `version in {"v5dev", "v5turbo"}` 时创建：

```python
dit = DiT(
    dim=1024,
    depth=22,
    heads=16,
    ff_mult=2,
    text_dim=512,
    conv_layers=4,
    use_step_embedding=False,
)
self.cfm = CFMV5(100, dit)
```

`CFMV5` 继承 `CFM`，关键常量：

- `V5_TEMPERATURE = 0.875`
- `V5_REFERENCE_FRAMES = 500`
- `V5_ROLLING_TAIL_FRAMES = 32`
- `V5_MAX_TARGET_CHUNK_FRAMES = 640`
- `V5_TOTAL_CHUNK_FRAMES = 1000`
- `v5turbo` 默认 `4` 步、CFG `0.0`
- `v5dev` 默认 `32` 步、CFG `1.30`
- 合法步数：`4, 8, 16, 32`
- 合法 CFG：有限值且 `0 <= cfg <= 2`

### 4.2 真实推理链路

上游 `TTS.py` 的 v5 路径：

1. `prompt_semantic_tokens` 和 `prompt_phones` 先通过：

```python
fea_ref, ge = self.vits_model.decode_encp(
    prompt_semantic_tokens,
    prompt_phones,
    refer_audio_spec,
)
```

2. 参考音频重采样到 32 kHz，使用 `mel_fn_v4`：

```python
n_fft = 1280
win_size = 1280
hop_size = 320
num_mels = 100
sampling_rate = 32000
fmin = 0
fmax = None
```

3. 参考 mel 做归一化：

```python
spec_min = -12
spec_max = 2
norm_spec(x) = (x - spec_min) / (spec_max - spec_min) * 2 - 1
```

4. 目标语义码通过：

```python
fea_todo, _ = self.vits_model.decode_encp(
    semantic_tokens,
    phones,
    refer_audio_spec,
    ge,
    speed,
)
```

5. 调用 `synthesize_v5_mel()`：

```python
mel = synthesize_v5_mel(
    self.vits_model,
    fea_ref,
    fea_todo,
    mel2.to(self.precision),
    sample_steps,
    cfg_rate,
)
```

6. 反归一化并送入真实 `Generator` 声码器：

```python
self.vocoder(denorm_spec(mel).to(self.precision))[0, 0]
```

### 4.3 `synthesize_v5_mel()` 的真实逻辑

核心逻辑位于 `module/models_v5.py`：

- 参考 mel 和参考 feature 取共同长度，然后只保留最后 500 帧。
- 目标按最多 640 帧切块；总上下文上限 1000 帧。
- 第一块：
  - `prompt = original_mel`
  - `features = original_features`
- 后续块：
  - prompt 使用原参考前缀 + 上一块最后 32 帧滚动 mel
  - features 使用原参考前缀 + 上一块最后 32 帧目标 feature
- 构造：

```python
mu = torch.cat((features, target), dim=-1).transpose(2, 1)
lengths = torch.full((mu.shape[0],), mu.shape[1], dtype=torch.long)
generated = model.cfm.inference(
    mu,
    lengths,
    prompt,
    steps,
    inference_cfg_rate=cfg,
)[..., prompt.shape[-1]:]
```

- 将生成块拼接，最后得到目标 mel。

### 4.4 真实 CFM 单步

`CFMV5.inference()` 的核心：

```python
x = torch.randn(B, 100, T) * 0.875
x[..., :prompt_len] = 0
prompt_x = zeros_like(x)
prompt_x[..., :prompt_len] = prompt
condition = mu.transpose(2, 1)   # [B, T, 512]

cache = estimator.prepare_static_cache(prompt_x, x_lens, condition)

for index in range(steps):
    time = torch.full((B,), index * (1.0 / steps))
    velocity, text_embedding, _ = estimator(
        x,
        prompt_x,
        x_lens,
        time,
        None,
        condition,
        drop_audio_cond=False,
        drop_text=False,
        static_cache=cache,
        infer=True,
        text_cache=text_cache,
    )
    velocity = velocity.transpose(2, 1)
    if cfg > 1e-5:
        negative, _, _ = estimator(
            x,
            prompt_x,
            x_lens,
            time,
            None,
            condition,
            drop_audio_cond=True,
            drop_text=False,
            static_cache=cache,
            infer=True,
            text_cache=text_cache,
        )
        negative = negative.transpose(2, 1)
        velocity = velocity + cfg * (velocity - negative)
    x = x + (1.0 / steps) * velocity
    x[..., :prompt_len] = 0
```

因此，导出的 `cfm_step.onnx` 应该封装“单步 estimator”，而不是当前的 `semantic/prompt_mel/spk_emb` 玩具网络。

### 4.5 真实声码器

上游 v5/v4 声码器初始化参数：

```python
Generator(
    initial_channel=100,
    resblock="1",
    resblock_kernel_sizes=[3, 7, 11],
    resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    upsample_rates=[10, 6, 2, 2, 2],
    upsample_initial_channel=512,
    upsample_kernel_sizes=[20, 12, 4, 4, 4],
    gin_channels=0,
    is_bias=True,
)
```

上采样倍率：

```text
10 * 6 * 2 * 2 * 2 = 480
```

即：

- 声学 mel 帧率约 100 Hz（32 kHz / hop 320）
- 每个 mel 帧输出 480 个 48 kHz 采样
- 输出采样率 48,000 Hz

不要继续使用“hop 512 / 512x / 93.75 Hz”的旧描述。

## 5. 建议的后续实现顺序

### 第一步：建立可用的上游 Python 环境

当前系统 Python：

- Python 3.13.11
- torch 2.14.0+xpu
- CUDA 不可用
- onnx 1.20.1
- onnxruntime 1.26.0
- numpy 2.2.6

系统 Python 已有 `transformers`、`librosa`、`soundfile`、`torchaudio`、`faster_whisper`、`peft`、`yaml`、`einops`、`scipy`。

当前上游导入失败于：

```text
ModuleNotFoundError: No module named 'x_transformers'
```

下一步应先补齐 `x_transformers`，或者把上游依赖安装到独立 venv。不要在项目源码里硬塞上游全部依赖。

导入测试建议：

```powershell
$repo = Join-Path $env:TEMP 'GPT-SoVITS-upstream'
python -c "import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + '/GPT_SoVITS'); from module.models import SynthesizerTrnV3; print('ok')" $repo
```

注意：所有命令都必须使用 PowerShell。不要使用 `shell: "bash"`，不要走 WSL。

当前机器 WSL 未安装，错误形如：

```text
HCS_E_HYPERV_NOT_INSTALLED
```

这不是代码错误，是 shell 选错。

### 第二步：在 `v2_converter.py` 中加入真实 v5 分支

建议把 `v5_converter.py` 改成兼容入口或删除其玩具实现，统一由 `v2_converter.py` 调用：

```text
convert_v2(...)
  -> detect checkpoint version
  -> if v5turbo/v5dev: convert_v5_real(...)
  -> else: existing v2 template injection path
```

版本识别不要只看文件名。至少检查：

- checkpoint `config.model.version`
- 权重键是否包含 `cfm.estimator.*`
- `cfm.estimator.time_embed.*`
- `cfm.estimator.proj_out.weight.shape == [100, 1024]`
- `ssl_proj.weight.shape == [768, 768, 2]`

当前 `s2Gv5turbo.pth` 的 `config.model` 没有 `version`，因此必须允许显式参数：

```text
--model_version v5turbo
```

### 第三步：真实加载 PyTorch 模型

建议流程：

1. `torch.load(sovits_path, map_location="cpu", weights_only=False)`
2. 读取 `hps = ckpt["config"]`
3. 强制设置：

```python
hps["model"]["version"] = "v5turbo"   # 或 v5dev
hps["model"]["semantic_frame_rate"] = "25hz"
hps["model"]["freeze_quantizer"] = True
```

4. 实例化：

```python
vits = SynthesizerTrnV3(
    hps["data"]["filter_length"] // 2 + 1,
    hps["train"]["segment_size"] // hps["data"]["hop_length"],
    n_speakers=hps["data"]["n_speakers"],
    version="v5turbo",
    **hps["model"],
)
```

5. `vits.load_state_dict(ckpt["weight"], strict=False)`，但必须检查关键缺失键，不能静默接受大规模缺失。
6. `vits.eval()`。
7. 真实加载 `vocoder.pth` 到上游 `Generator`，并 `remove_weight_norm()`。

不要再用 `inject_weights_to_onnx()` 把 v5 权重塞进 v2 `sovits.onnx` 模板。

### 第四步：导出真实 ONNX 子模型

至少需要：

1. `cfm_step.onnx`
   - 输入：`x`, `prompt_x`, `x_lens`, `t`, `condition`
   - 输出：单步 velocity
   - 动态轴：时间维、可选 batch
   - 需要与 PyTorch 单步结果做数值对齐

2. `vocoder_48k.onnx`
   - 输入：`mel [B,100,T]`
   - 输出：`audio [B,1,T*480]`
   - 必须从真实 `Generator` 导出

3. `v5_condition_encoder.onnx` 或 `sovits.onnx`
   - 输入建议：
     - `prompt_semantic`
     - `prompt_phones`
     - `target_semantic`
     - `target_phones`
     - `refer_spec`
     - `speed`
   - 输出：
     - `fea_ref`
     - `fea_todo`
     - `ge`
   - 该模型内部调用真实 `decode_encp()`

4. `vq_encoder.onnx`
   - 如果现有 v2 `vq_encoder.onnx` 与 v5 的 `ssl_proj/quantizer` 不一致，必须从 v5 权重重新导出。

如果先做端到端封装，也可以导出固定步数的完整 v5 模型；但不要把动态 ODE 循环硬编码成不可配置的单一步数。

### 第五步：修正 C# 契约

建议新增或重构：

```csharp
RunV5Synthesis(
    long[] promptSemantic,
    long[] promptPhones,
    long[] targetSemantic,
    long[] targetPhones,
    float[,] referSpec,       // 32 kHz 线性谱，1025 x T
    float[,] referMel,        // 32 kHz 100-band mel，归一化后
    int sampleSteps,
    float cfgRate,
    float speed)
```

或者给 `RunSoVITS()` 增加 v5 重载，把 `_promptCodes`、`_refPhoneIds`、`_referMel` 传进去。

关键修正：

- 用真实 `fea_todo` 长度，不要用 `predSemantic.Length * 3.75`。
- 用 `prompt_x` 和 `condition`，不要用 `semantic/prompt_mel/spk_emb`。
- 噪声温度使用 `0.875`。
- CFG 大于 0 时执行负条件分支。
- `prompt_len` 来自真实参考 mel 帧数，并裁剪到最后 500 帧。
- 目标切块遵循 `640` 帧上限、`1000` 帧总上下文、`32` 帧 rolling tail。
- 输出 48 kHz 由真实 vocoder 的 `480x` 上采样产生。

### 第六步：修正参考音频预处理

在 `TtsEngineV2.PrepareReference()` 中为 v5 增加独立路径：

1. 16 kHz 音频给 SSL/HuBERT。
2. 32 kHz 音频给 v5 线性参考谱：
   - `n_fft = 2048`
   - `hop = 640`
   - `win = 2048`
   - `sample_rate = 32000`
   - `center = false`
   - reflect padding
   - 输出 `1025 x T`
3. 32 kHz 音频给 v5 mel：
   - `n_fft = 1280`
   - `hop = 320`
   - `win = 1280`
   - `n_mels = 100`
   - `fmin = 0`
   - `fmax = null`
   - 归一化到 `[-1, 1]`
4. 48 kHz 只用于最终输出和播放，不要用于 v5 参考声学谱。

建议不要在 C# 里继续用简化 FFT 近似；优先实现与上游 `torch.stft` 一致的 reflect padding + periodic Hann 窗，或者把谱前端导出成 ONNX。

## 6. ASR 验证要求

系统已缓存：

- `C:\Users\Administrator\.cache\huggingface\hub\models--Systran--faster-whisper-medium`
- `C:\Users\Administrator\.cache\huggingface\hub\models--Systran--faster-whisper-small`

建议最终验收：

1. 用真实参考音频和真实文本生成音频。
2. 用 `faster-whisper` 转写。
3. 对中文文本做去标点、去空格、简繁/全半角归一化后比较。
4. 同时记录：
   - 采样率
   - 时长
   - ASR 文本
   - 字符错误率或至少关键内容包含关系
5. 不要把“能量非零”“48 kHz 文件存在”作为内容正确性的证据。

## 7. 当前已知阻塞/风险

- `test_models` 只有 v5 SoVITS + vocoder，没有 v5 GPT `.ckpt`。
- 上游 `GPT_SoVITS/pretrained_models/` 当前是空的，只有 `.gitignore`。
- 现有 `resources/models_v2/default` 的 GPT/BERT/SSL/VQ 是 v2 资产，能否直接复用于 v5 必须先做张量契约验证，不能假定兼容。
- v5 的 `refer_spec` 和 `refer_mel` 是两套不同特征，不能混用。
- v5 的 `cfg` 与 `sample_steps` 默认值随 `v5turbo`/`v5dev` 不同。
- 真实 ONNX 导出可能受 `x_transformers.RotaryEmbedding`、`scaled_dot_product_attention`、动态时间轴和 ONNX opset 影响；需要逐步导出并用 ORT 做数值对齐。
- 当前 `s2Gv5turbo.pth` 是 `PK` 头，上游通用版本探测按文件大小可能误判为 v3；必须显式指定 `v5turbo`，并验证 `CFMV5` 分支。

## 8. 接手时的第一组命令

```powershell
Set-Location E:\RiderProjects\AstraTTS
git status --short --branch
Get-ChildItem -Force test_models\gsv-v5-pretrained |
    Select-Object Name, Length, LastWriteTime

$repo = Join-Path $env:TEMP 'GPT-SoVITS-upstream'
git -C $repo rev-parse --short HEAD
Get-ChildItem -LiteralPath (Join-Path $repo 'GPT_SoVITS\module') |
    Where-Object { $_.Name -match 'v5|models' } |
    Select-Object Name, Length
```

先确认：

1. `test_models` 两个权重仍在。
2. 上游 checkout 仍在。
3. `x_transformers` 是否已补齐。
4. 当前工作区没有其他 agent 写入的未预期改动。

完成上述确认后，再开始真实 v5 模型加载与导出。不要继续扩展 `v5_converter.py` 的玩具网络。

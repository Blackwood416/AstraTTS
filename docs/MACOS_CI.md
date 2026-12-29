# macOS 兼容与 GitHub Actions 验证

本文档记录 2026-12-27 的 macOS 兼容改造、GitHub Actions CI 以及实机/CI 验证结果。
目标平台以 **Apple Silicon（osx-arm64）** 为主；Linux x64 / Windows x64 继续作为矩阵中的回归平台。

---

## 1. 改造内容

### 1.1 ARM64 / 非 AVX2 的可移植 CPU 回退

V2Engine 的纯托管推理内核原先大量依赖 AVX2/FMA 快路径；Apple Silicon 只有 NEON，
`Avx2.IsSupported` / `Fma.IsSupported` 为 false。本轮补齐并验证了非 AVX2 路径：

- **`NativeBlas.PortableSgemmPackedB`**（`AstraTTS.Inference/NativeBlas.cs`）
  - 原 `SgemmPackedBOffset` 的非 AVX2 回退是逐输出元素标量点积，CFM/SoVITS/encp/BERT 会慢到不可用。
  - 新实现使用 `System.Numerics.Vector<float>`（ARM64 上由 NEON 加速），每次处理 4 行 × 8 列，
    复用 B 向量并连续读取 packed 权重，同时保留 `accumulate` / `aOffset` / 线程切分。
  - `NativeInferenceKernelTests` 增加 `kernel=1` 的 `Conv1d` 用例，覆盖 packed-B 回退。
- **`SafetensorsV5CfmStep.AttentionScalar`**（`AstraTTS.Inference/SafetensorsV5CfmStep.cs`）
  - 改为可移植 `Vector<float>` 注意力：4 个 query 一块，复用 K/V 向量加载，QK^T 与 P@V
    都按向量宽度展开；避免长帧数下 O(T²) 标量注意力成为 macOS CPU 推理瓶颈。
- 其余内核（BERT / GPT encoder / SSL / SoVITS / encp / CFM cond / vocoder / gpt_step）
  的 x86 intrinsic 调用均保留 `HasAvx2Fma` / `Avx2.IsSupported` 守卫；非 AVX2 走
  `Vector<float>` 或标量回退。`gpt_step` 与 F32 `gpt_step` 的 batch 在非 AVX2 下走标量/pair 回退，
  仍与单步逐位一致。
- 本地用 `DOTNET_EnableAVX2=0` / `DOTNET_EnableAVX=0` / `DOTNET_EnableFMA=0`
  （以及在 x64 上进一步用 `DOTNET_EnableHWIntrinsic=0`）验证了回退路径：
  - `V5PipelineParityTests` 2/2 通过（CPU 回退约 4m36s；AVX2 正常路径为秒级）。
  - `NativeInferenceKernelTests` 26/26（含 `DOTNET_EnableHWIntrinsic=0`，新增 `SgemmPackedBTaps` 越界 shift 与 `ManagedSgemm` 仅清零输出区回归用例）。
  - `F32GptStepBatchTests`、`GptStepBatchTests` 在 `DOTNET_EnableHWIntrinsic=0`、`ASTRATTS_GPT_STEP_THREADS=3` 下通过。
  - CLI 端到端：V2 短句合成约 3.5s；V5 短句合成约 9s（模型加载约 14s，CFM ODE 约 7.4s）。
  - 结论：macOS ARM64 无 AVX2 时可正确推理，但 CPU 性能明显低于 AVX2 桌面路径；
    需要 GPU 加速时可尝试 MoltenVK/Vulkan（见 1.2）。
- **真实模型 CI 首轮暴露并修复的 ARM64 问题**：
  - `SafetensorsGptStep.Batch.cs` 的 5 处按槽位 `_pool.Dispatch(tid => if (tid >= B) return; ...)` 在
    低核 macOS runner（3 核，`ThreadCount=3 < B=4`）下第 4 槽未执行，导致 `StepBatch` 返回 `null`。
    已改为 `for (int b = tid; b < B; b += threads)` 跨步循环，并同步修正 `QScale/QZp/QBuf` 槽位下标；
    在本地以 `ASTRATTS_GPT_STEP_THREADS=1/2/3/8` 验证逐位一致。
  - `NativeBlas.SgemmPackedBTaps` 非 AVX2 回退对 `shift < -m`（膨胀卷积短序列）未钳制上界，
    `Array.Clear` 会越过 `tmp` 租用长度抛 `IndexOutOfRangeException`；已改为 `Math.Clamp(-shift, 0, m)` /
    `Math.Clamp(m - shift, 0, m)`。
  - `NativeBlas.ManagedSgemm` 在 `accumulate=false` 时由 `Array.Clear(c)` 改为只清零 `[0..m, 0..n)`
    输出区域（保留池化缓冲/子矩阵切片相邻数据）；`BackendName` 在 ARM64 返回 `managed portable` 而非
    `managed AVX2/FMA`。
  - `SafetensorsGptStep` / `SafetensorsGptStepF32` 的 `Dispose` 在 `DisposeBatch()` 后等待 `_stepLock`
    再释放 `_pool`，避免与在途 `StepSingleCore`/`StepBatchCore` 竞态；`StepBatch` 边界检查改为
    `inputs.Count > _maxBatchSize || inputs.Count > 4`，防止 `Load(path, 1/2)` 仍接受 4 项显式批。
  - `tools/verify_wav.py` 补齐截断 chunk、`block_align`、`channels/sample_rate`、数据对齐、非有限样本
    与 `--max-peak` 校验；CI 增加 `--max-duration 15`、`2>&1 | tee` 捕获失败原因。
  - `MixedLanguageG2PTests.TestJapaneseCustomDict` 改为自建临时词典并用 `{ja TEST_JP}` 强制走日语路由，
    不再依赖 `resources/shared/custom_dict.txt` 中被注释掉的测试条目（resources-minimal.zip 中这些条目是注释）。
  - 以上修复经 agy-opt 与 debug-agy 只读审查复核（报告在 `test_outputs/agy_macos_review.md`、
    `test_outputs/debug_macos_review.md`，未入库）。

### 1.2 Vulkan / MoltenVK 兼容

- 新增 `AstraTTS.Vulkan/Core/VulkanLoader.cs`：按平台尝试 loader：
  - Windows：`vulkan-1.dll`
  - macOS：`libvulkan.1.dylib`、`libvulkan.dylib`、`/opt/homebrew/lib/...`、`/usr/local/lib/...`
  - Linux：`libvulkan.so.1`、`libvulkan.so`
  - 全部失败时返回明确错误，`InferenceEngineV2` 在 `VulkanFallbackToCpu=true`（默认）下回退 CPU。
- **macOS 实例创建**：若 loader 暴露 `VK_KHR_portability_enumeration`，创建实例时启用该扩展并设置
  `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`（MoltenVK 枚举设备所需）。
- **API 版本钳制**：`app.apiVersion` 取 `min(1.3, loaderVersion)`，避免向只支持 Vulkan 1.2 的
  MoltenVK 请求 1.3 导致实例创建失败。
- **Shader 目标版本（Vulkan 1.3 / SPIR-V 1.6，暂缓 Vulkan 1.2 / SPIR-V 1.5）**：
  曾尝试将所有内嵌计算着色器（`AstraTTS.Vulkan/Shaders/spv/*.spv`）以 `--target-env=vulkan1.2` 编译为
  SPIR-V 1.5，但在 Intel Arc Windows 驱动上多个 CFM subgroup 着色器（matvec/attention 等）出现严重数值错误
  （SPIR-V 1.5 与 1.6 指令相同，仅模块版本头不同即触发驱动 JIT 错误）。因此当前恢复为 `--target-env=vulkan1.3`
  / SPIR-V 1.6，保证 Windows A770 Vulkan 路径正确；MoltenVK/Vulkan 1.2 的 SPIR-V 1.5 兼容留待驱动修复或
  非 subgroup 替代实现后再启用。CI 单元测试会校验全部内嵌 `.spv` 的 SPIR-V 魔数与版本上限（≤1.6，不依赖 GPU）。
- **设备特性链按版本/扩展裁剪**：
  - `VkPhysicalDeviceVulkan11Features` / `Vulkan12Features` 仅在设备 API ≥ 1.2 时加入 `pNext`；
  - `Vulkan13Features` 仅在设备 API ≥ 1.3 时加入；
  - `VK_KHR_cooperative_matrix` / `VK_KHR_shader_bfloat16` 特性结构仅在设备暴露对应扩展时加入；
  - `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` 仅在设备支持 `VK_KHR_cooperative_matrix`
    时调用（否则函数指针在 MoltenVK 上不可用）；
  - 设备暴露 `VK_KHR_portability_subset` 时在 `vkCreateDevice` 中启用。
- 默认 F32 通用 shader 路径不依赖 cooperative matrix；MoltenVK 可用时仍受
  `VK_KHR_push_descriptor` 支持情况影响：若缺少该扩展，多派发图会抛出
  `NotSupportedException`，默认 `VulkanFallbackToCpu=true` 会回退 CPU。
- **注意**：CI 的 macOS runner 未安装 MoltenVK/Vulkan loader，因此 Vulkan 测试在 macOS CI 中
  自动跳过；Vulkan 设备路径仍以 Windows/Linux + 真实 GPU 测试为准。macOS 用户如启用 Vulkan，
  可安装 `molten-vk` + `vulkan-loader`（例如 `brew install molten-vk vulkan-loader`），
  并确保 loader 在默认搜索路径或设置 `DYLD_LIBRARY_PATH`。该路径属于 best-effort，
  未在本轮 CI 中做实机 GPU 数值验收。

### 1.3 音频与 CLI 的 macOS 细节

- `AstraTTS.CLI` 的 `UnixAudioPlayer` 不再只依赖精简的 `PATH`：
  按 `PATH` → `/opt/homebrew/bin` → `/usr/local/bin` → `/usr/bin` → `/bin` 查找
  `ffplay` / `sox play` / `afplay`（Linux 继续尝试 `pw-play` / `paplay` / `aplay`）。
  `.app` 从 Finder 启动时也能找到 Homebrew ffmpeg；未安装 ffplay 时使用 `afplay` 文件回退。
- `AstraTTS.Web` 的 `OpenAIAudioController.FindFfmpeg()` 同样增加 `/opt/homebrew/bin`、
  `/usr/local/bin` 查找，便于从 Finder 启动的服务使用 mp3/opus/aac/flac 输出。
- 移除 CLI `Main` 上不准确的 `[SupportedOSPlatform("windows")]` 标注（方法本身是跨平台的）。

### 1.4 测试在无资源目录时可跳过

仓库不包含 `resources/`（G2P 词典与模型约 160MB，完整资源约 1.2GB）。此前 G2P 相关测试
在干净 checkout 上会因 Jieba/词典文件缺失而失败。本轮改为：

- `ChineseG2PTests`、`G2PNormalizationTests`、`MixedLanguageG2PTests`、`JapaneseG2PTests`
  在资源文件缺失时通过 `SkippableFact` / `SkippableTheory` + `Skip.If` 跳过；
- `JapaneseG2PTests` 的词典查找改用 `Path.Combine`（兼容 `/`），支持 `ASTRATTS_SHARED_DIR`；
- 干净 checkout（无 `resources/`、无模型）测试结果：
  - Linux（run `51993091136`）：核心 **124 passed / 69 skipped / 193**，Web **163/163**；
  - Windows（run `51993091136`）：核心 **124 passed / 69 skipped / 193**，Web **163/163**；
  - macOS 标准 job：早期 run `51993091136` 在队列等待约 15 分钟后被 GitHub 取消（当时使用 `macos-latest` 未分配到 runner）；
    前一轮标准 run `51980825825` 为 122 passed / 69 skipped / 191（新增 2 个 `NativeInferenceKernelTests`
    后预期 124/69/193），macOS ARM64 的构建/Web 163/发布/真实权重单测已由真实模型 run `51991623731` 覆盖。
    后续标准 CI 已改为固定 `macos-15` 并缓存下载 G2P 资源（见 1.5）；
  - 带真实资源与模型时（本地 Windows）：核心 **193/193**，Web **163/163**。

### 1.5 GitHub Actions CI（标准矩阵）

`.github/workflows/ci.yml`：

- 触发：`push`（仅 `main`，忽略 `docs/**` / `*.md` / `**/*.md`）、`pull_request`（同样忽略纯文档改动）、
  `workflow_dispatch`：
  - `real_models`（`boolean`，默认 `false`）：设为 `true` 时仅运行 `macos-real-model`，不重复跑标准矩阵；
  - `macos_runner`（`choice`，可选 `macos-15` / `macos-14` / `macos-latest`，默认 `macos-15`）：
    手动触发时覆盖 `macos-arm64` 与 `macos-real-model` 的 runner 镜像标签；`push` / `pull_request` 始终默认固定使用 `macos-15`。
- 并发组按 `inputs.real_models` 拆为 `standard` / `real-models`，避免手动真实模型验证与普通 CI 互相取消；
  `linux-x64` / `windows-x64` 与 `macos-real-model` 设置 `timeout-minutes: 30`，`macos-arm64` 标准 job 设置 `timeout-minutes: 45`（兼容 arm64 + x64 双架构发布与 DMG 打包校验）。
- 矩阵：`linux-x64`（`ubuntu-latest`）、`windows-x64`（`windows-latest`）、`macos-arm64`（默认固定 `macos-15`，`workflow_dispatch` 可由 `macos_runner` 覆盖）。
- 每个平台：
  1. `Setup .NET 10`（`10.0.x`，开启 NuGet 缓存）、`dotnet restore` / `dotnet build -c Release`；
  2. **G2P 资源缓存与下载**：使用 `actions/cache@v4`（key 为 `g2p-resources-${{ env.RESOURCES_RELEASE_VERSION }}`，当前为 `1.2.2`）
     缓存 `resources/shared/g2p` 与 `resources/shared/custom_dict.txt`；缓存未命中时自动从 Release `1.2.2` 下载 `resources-minimal.zip`
     并解压校验中/英/日词典存在；
  3. 依次运行核心（`ASTRATTS_REQUIRE_G2P_RESOURCES=1`）、Web 与 CLI（`ASTRATTS_REQUIRE_G2P_RESOURCES=1`）三套 `dotnet test`，
     并执行 CLI `--help` / 非法参数 / `--g2p-dump --json` 冒烟校验；失败时上传 `TestResults/**` artifact（`test-results-<platform>`）；
  4. Linux/Windows 额外以 `DOTNET_EnableHWIntrinsic=0`、`DOTNET_EnableAVX=0`、`DOTNET_EnableAVX2=0`、
     `DOTNET_EnableFMA=0` 运行 `Category=PortableCpu` 回归测试，防止非 AVX2 回退路径退化；
  5. macOS 额外执行 `./publish-mac.sh arm64` 与 `./publish-mac.sh x64` 及打包校验：
     - `publish-mac-arm64`：校验 `astra-server` / `astra-cli` / `config.yaml` 以及 `libopenjtalk-lang.dylib` /
       `libtokenizers_proto.dylib` / `libonnxruntime.dylib` 存在，并运行 `./publish-mac-arm64/astra-cli --help` 冒烟；
     - `publish-mac-x64`：校验 `astra-server` / `astra-cli` / `config.yaml`（含 `UseEngineV2: true`）/
       `config.template.yaml` / `init-env-mac.sh` 以及 `libopenjtalk-lang.dylib` / `libtokenizers_proto.dylib` 存在，
       并用 `file` 校验二进制为 Mach-O `x86_64`；
     - 执行 `./pack-release.sh`，校验 `arm64` 与 `x64` 的 `AstraTTS-*-macOS-<arch>.tar.gz`（含 `astra-server` /
       `astra-cli` / `config.yaml` / `init-env-mac.sh`）及 `.dmg` 产物均非空；
     - 通过 `hdiutil attach` 只读挂载 `arm64` DMG，校验 `AstraTTS.app` 目录、`Applications` 软链接、
       `plutil -lint Info.plist`、`Contents/MacOS/AstraTTS` 可执行且 `bash -n` 语法通过，以及内置
       `astra-server` / `astra-cli` / `config.yaml`，并在 `EXIT` 时通过 `hdiutil detach` 自动卸载清理。

历史标准 CI 记录（run `51993091136`，2026-12-27，当时使用 `macos-latest` 且未接入 G2P 缓存）：

| Job | 结果 | 说明 |
| :--- | :--- | :--- |
| `linux-x64` | ✅ success | 核心 124 pass / 69 skip / 193，Web 163 pass，fallback 26/26 |
| `windows-x64` | ✅ success | 核心 124 pass / 69 skip / 193，Web 163 pass，fallback 26/26 |
| `macos-arm64` | ⚠️ cancelled | 排队约 15 分钟未分配到 `macos-latest` runner，被 GitHub 取消；macOS 构建/Web 163/发布/真实权重单测由 run `51991623731` 覆盖；上一轮标准 run `51980825825` 的 macOS job 为 success |

> **说明**：后续多次运行（如 `52315208804`、`52313915173`、`52300820997`、`52299849733` 及 `main` 分支 `52334998456`）
> 再次出现 `macos-latest`（映射到容量受限的 `macos-26-arm64` 池）排队约 15 分钟零步骤执行即被取消的问题，
> 因此标准矩阵与 `macos-real-model` 均已默认固定为 `macos-15`。

### 1.6 macOS ARM64 真实模型 CI（手动，按需触发）

为满足“在 macOS CI 上跑真实模型”的需求，新增 `macos-real-model` job（`workflow_dispatch` 且
`real_models=true` 时运行，标准矩阵自动跳过，仅占 1 个 macOS runner，默认使用 `macos-15`，可通过 `macos_runner` 覆盖）：

```bash
# 使用默认固定镜像（macos-15）运行真实模型验证
gh workflow run ci.yml --repo Blackwood416/AstraTTS --ref main -f real_models=true

# 在不修改 ci.yml 的前提下临时测试其他 macOS runner 镜像（如 macos-14 或 macos-latest）
gh workflow run ci.yml --repo Blackwood416/AstraTTS --ref main -f real_models=true -f macos_runner=macos-latest
```

资源来源：
- 共享 G2P/BERT：从 Release `1.2.2` 下载 `resources-minimal.zip`（约 1.23GB），只解压
  `shared/g2p`、`shared/v1_extra/bert`（含 tokenizer 与 `roberta.onnx`）与 `custom_dict.txt`，
  在 runner 上安装 `onnx/numpy/safetensors` 并运行 `tools/converter/bert_safetensors.py`
  生成 `shared/v1_extra/bert/bert.safetensors`（约 8s）。
- V5/V2 native 模型：新增 GitHub Release **`ci-models-v1`**，包含 19 个资产（共 3.74GB）：
  `v5opt__*`（9 个 safetensors + config.json + 参考 wav，2.27GB）与 `default__*`
  （5 个 safetensors + config.json + sv_emb.npy + 参考 wav，1.29GB）。仅真实模型 job 按需下载，
  不进入仓库与标准 CI。

真实模型 job 步骤（全部在 macOS ARM64 runner，CPU 可移植回退路径，3 核）：
1. 下载/转换上述资源到 `resources/`，运行 `tools/converter/verify_model_dir.py` 校验 V5/V2 模型目录并下载预构建 V5 parity fixtures；
2. `dotnet test` Web 测试（163/163）；
3. 执行 `./publish-mac.sh arm64` 发布 Web + CLI 到 `publish-mac-arm64`，
   校验 `astra-server` / `astra-cli` / `config.yaml` 与 3 个 dylib，链接 `publish-mac-arm64/resources -> resources` 并运行 `--help`；
4. 真实模型 CLI 非流式合成：`config.ci-v5.yaml`（V5 v5opt）与 `config.ci-v2.yaml`（v2ProPlus default）
   各合成“今天天气不错。”，`tools/verify_wav.py` 校验采样率/声道/时长/峰值/RMS/文件完整性；
5. 真实模型 CLI 流式合成（V5 `--stream-file`）并校验 WAV；
6. 真实权重单测分 7 组串行执行（控内存）：`GptStepBatchTests`、`F32GptStepBatchTests`、
   `BertConcurrencyTests`、`ConcurrentBackendSafetyTests`、G2P 四类测试、`V5PipelineParityTests` 与 `V5StreamingParityTests`；
7. 写 `$GITHUB_STEP_SUMMARY`（资源大小、WAV 指标、测试结果）并上传 artifact
   `macos-real-model-audio`（3 个 WAV、指标与测试日志，保留 7 天）。

真实模型 CI 成功结果（run **`51991623731`**，2026-12-27，head `0f22941`，总耗时约 11 分钟）：

| 项目 | 结果 |
| :--- | :--- |
| V5 CLI 非流式 | 合成 54.9s（3 核 ARM64 CPU 回退），WAV **48000Hz** 1ch 1.880s peak 0.9138 rms 0.1544 |
| V2 CLI 非流式 | 合成 38.4s，WAV **32000Hz** 1ch 2.840s peak 0.9233 rms 0.1586 |
| V5 CLI 流式 | 首块 53.8s，WAV **48000Hz** 1ch 2.160s peak 0.9192 rms 0.1926（CPU 回退 RTF 24.9） |
| Web 测试 | 163/163 通过 |
| 真实权重单测 | GptStep/F32 batch 3 项、BertConcurrency 1 项、ConcurrentBackendSafety 6 项、G2P 38 项全部通过（0 failed/0 skipped） |
| 发布产物 | `astra-server`/`astra-cli` 可执行，3 个 dylib 存在，`astra-cli --help` 通过 |
| Artifact | `macos-real-model-audio`（约 1.05MB，含 3 个 WAV + 指标/测试日志） |

该 job 首轮运行（`51985644433`）暴露了低核 ARM64 下 `gpt_step` 批量 `ThreadCount < B` 空引用与
`resources-minimal.zip` 中 `custom_dict.txt` 测试条目被注释导致 G2P 测试失败，均已修复并在
run `51991623731` 验证通过。

---

## 2. 已知限制与后续

1. **真实模型 CI 为手动按需 job**：需下载约 4.9GB 资源，3 核 macOS runner 上总耗时约 11 分钟
   （CPU 回退 V5 合成 ~55s、流式 RTF ~25），因此不随 push/PR 自动运行；资源已托管在 Release
   `ci-models-v1`，不会占用仓库体积。后续可加缓存或直接把 `bert.safetensors` 也放进 Release 省去转换。
2. **Apple Silicon CPU 性能**：非 AVX2 回退正确但比 AVX2 慢（V5 CFM 500 帧约 1.5s/步，AVX2 为
   数十毫秒级；真实模型 CI 上 V5 合成 ~55s）；agy 审查指出非 AVX2 的 `QuantizedMatMulBatch` /
   `F32MatMulBatch` 仍为单线程标量、`AttentionScalar` 目前未被调用（实际走 `AttentionSgemm`），
   后续可为 ARM64 增加 NEON/AdvSimd 专用 micro-kernel 与并行回退，或依赖 MoltenVK Vulkan。
3. **Intel Mac（osx-x64）**：`Microsoft.ML.OnnxRuntime 1.31.1` 不包含 `osx-x64` 原生库，
   因此 V1 ONNX 引擎在 Intel Mac 上不可用；V2 纯托管 native safetensors 路径不依赖 ORT，
   可在 osx-x64 构建运行。标准 CI 已覆盖 `osx-arm64` 与 `osx-x64` 的 `./publish-mac.sh` 发布、
   Mach-O 架构与 `UseEngineV2: true` 配置检查，以及双架构 `.tar.gz` / `.dmg` 打包（并在 arm64 runner 上挂载校验 arm64 DMG）；
   运行时单元测试与 `macos-real-model` 仍在 `osx-arm64` 上执行。
4. **MoltenVK**：未在 CI 安装/验收；需要 `VK_KHR_push_descriptor` 才能走多派发 Vulkan 图，
   否则应保持默认 CPU 回退或使用 `VulkanFallbackToCpu: true`。
5. **分发签名/公证**：`publish-mac.sh` / `pack-mac-dmg.sh` 会剥离 quarantine 属性，但正式对外分发
   仍需 Apple Developer 签名与 notarization；第三方 dylib 需随包或通过系统 loader 提供。
6. **macOS runner 固定版本（`macos-15`）的权衡与升级时机**：
   - 固定 `macos-15` 可避开 `macos-latest`（当前指向容量紧张的 `macos-26-arm64`）导致的 15 分钟排队取消，
     保障 PR 与 `main` 分支稳定执行 `.NET 10` 测试、发布与 DMG 校验；
   - 代价是不会自动跟随 GitHub 默认镜像滚动升级，当 `macos-15` 进入弃用周期或需要验证新版本 macOS / Xcode /
     工具链兼容性时，需手动迁移固定标签；
   - 迁移前可通过 `workflow_dispatch` 的 `macos_runner` 输入（如 `macos-latest` 或 `macos-14`）分别验证标准矩阵与
     `macos-real-model`，确认新镜像排队容量稳定且全流程通过后再更新 `.github/workflows/ci.yml` 中的默认标签。

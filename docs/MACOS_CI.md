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
  - `NativeInferenceKernelTests` 24/24（含 `DOTNET_EnableHWIntrinsic=0`）。
  - `F32GptStepBatchTests`、`GptStepBatchTests` 在 `DOTNET_EnableHWIntrinsic=0` 下通过。
  - CLI 端到端：V2 短句合成约 3.5s；V5 短句合成约 9s（模型加载约 14s，CFM ODE 约 7.4s）。
  - 结论：macOS ARM64 无 AVX2 时可正确推理，但 CPU 性能明显低于 AVX2 桌面路径；
    需要 GPU 加速时可尝试 MoltenVK/Vulkan（见 1.2）。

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
  - Linux/macOS：核心 **122 passed / 69 skipped / 191**，Web **163/163**；
  - Windows：核心 **134 passed / 57 skipped / 191**，Web **163/163**；
  - 带真实资源与模型时（本地）：核心 **191/191**，Web **163/163**。

### 1.5 GitHub Actions CI

新增 `.github/workflows/ci.yml`：

- 触发：`push`（任意分支）、`pull_request`、`workflow_dispatch`。
- 矩阵：`linux-x64`（ubuntu-latest）、`windows-x64`（windows-latest）、`macos-arm64`（macos-latest）。
- 每个平台：
  1. `dotnet restore` / `dotnet build -c Release`；
  2. `dotnet test` 核心与 Web 测试；
  3. Linux/Windows 额外以 `DOTNET_EnableHWIntrinsic=0`、`DOTNET_EnableAVX=0`、`DOTNET_EnableAVX2=0`、
     `DOTNET_EnableFMA=0` 运行 `NativeInferenceKernelTests`，防止回退路径退化；
  4. macOS 额外执行 `dotnet publish`（osx-arm64，self-contained）发布 Web + CLI，校验
     `astra-server` / `astra-cli` 可执行文件、`libopenjtalk-lang.dylib` / `libtokenizers_proto.dylib` /
     `libonnxruntime.dylib` 存在，并运行 `./publish-mac-arm64/astra-cli --help` 冒烟。

CI 运行结果（run `51980825825`，2026-12-27）：

| Job | 结果 | 说明 |
| :--- | :--- | :--- |
| `linux-x64` | ✅ success | 核心 122 pass / 69 skip，Web 163 pass，fallback 24/24 |
| `windows-x64` | ✅ success | 核心 134 pass / 57 skip，Web 163 pass，fallback 24/24 |
| `macos-arm64` | ✅ success | 核心 122 pass / 69 skip，Web 163 pass，osx-arm64 publish + dylib 校验 + CLI `--help` |

---

## 2. 已知限制与后续

1. **macOS 实机模型推理未在 CI 中跑**：模型/G2P 资源体积过大（`resources-minimal.zip` 约 1.2GB），
   CI 仅验证构建、无资源单测、ARM64 可移植内核测试和发布产物；本地已用 x64 禁 AVX2 端到端验证
   V5/V2 回退推理。后续可选加一个手动触发的 macOS 实机推理 job，从 Release 下载资源包。
2. **Apple Silicon CPU 性能**：非 AVX2 回退正确但比 AVX2 慢（V5 CFM 500 帧约 1.5s/步，AVX2 为
   数十毫秒级）；后续可为 ARM64 增加 NEON 专用 micro-kernel / 批处理，或依赖 MoltenVK Vulkan。
3. **Intel Mac（osx-x64）**：`Microsoft.ML.OnnxRuntime 1.31.1` 不包含 `osx-x64` 原生库，
   因此 V1 ONNX 引擎在 Intel Mac 上不可用；V2 纯托管 native safetensors 路径不依赖 ORT，
   可在 osx-x64 构建运行。本轮 CI 仅覆盖 `osx-arm64`。
4. **MoltenVK**：未在 CI 安装/验收；需要 `VK_KHR_push_descriptor` 才能走多派发 Vulkan 图，
   否则应保持默认 CPU 回退或使用 `VulkanFallbackToCpu: true`。
5. **分发签名/公证**：`publish-mac.sh` / `pack-mac-dmg.sh` 会剥离 quarantine 属性，但正式对外分发
   仍需 Apple Developer 签名与 notarization；第三方 dylib 需随包或通过系统 loader 提供。

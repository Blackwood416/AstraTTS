# AstraTTS V2Engine Vulkan 后端

> 状态：**M8（通用 F32 路径：subgroup 注意力 7.5–23.7×、融合隐式 GEMM Conv1d/ConvT、单 submit staging；cooperative matrix 仍仅 `VulkanPrecision: fp16/auto` 显式可选）**
> 设计评审稿：`test_outputs/agy_vulkan_plan.md`（本地）  
> 基线：`b8ef6c9`（V2Engine 已移除 ONNX Runtime，默认 safetensors）  
> 目标硬件：Intel Xeon E5-2696 v3 18C + Intel Arc A770 16GB（Vulkan 1.4.364 / 驱动 101.9261）

## 1. 已确认的方案决策

- 新增独立纯托管类库 `AstraTTS.Vulkan`（引用 `AstraTTS.Inference`），Core/Tests 直接引用；`AstraTTS.Inference` 保持零 NuGet 依赖，CPU `Safetensors*` 实现作为回退。
- 绑定：`Vortice.Vulkan 3.4.0`（单轻量 NuGet 包，无原生 DLL），`Native/` 薄封装保留后续替换自写 P/Invoke 的可能；运行时仅动态加载系统 Vulkan loader，不依赖 Vulkan SDK。
- Shader：GLSL compute + `glslc` 离线编译，预编译 `.spv` 提交并嵌入 DLL；`ASTRATTS_VK_SHADER_DIR` 可覆盖为 loose `.spv` 热重载。
- 执行模式：整模块 GPU 图驻留（权重 `WeightArena` + 中间张量 `WorkspaceArena`），单次 command buffer 提交；动态形状按真实维度 dispatch，无定长桶。
- 配置（M2 接入）：`V2Accelerator: cpu | auto | vulkan` 与现有 `*Backend: safetensors` 正交；M0–M4 默认 `cpu`，M5/M6 全门禁通过后再默认 `auto`；默认保留 CPU 原始权重快照（`VulkanReleaseCpuWeights: false`）。
- 精度：M1–M4 先用 F32 对齐门禁，同时验证 BF16/FP16 Cooperative Matrix；运行期按 BF16 CoopMat → FP16 CoopMat → F32 分层。
- 用户已确认：**`gpt_encoder` 加入首批 GPU 模块**；M5 允许重新测试 V5 小首窗 `stream_core_frames=160..200`（首块延迟目标 0.8–1.1 s）。
- 默认 GPU 模块集：V5 `cfm_step + cfm_cond + vocoder + v5_encp + gpt_encoder`，v2ProPlus `sovits`；`gpt_step` 保持 CPU（batch=1 串行，历史 DML 慢 5.7×）；`bert` / `vq` / `v5_frontend` 默认不上 GPU。

## 2. M0 已实现内容

项目：`AstraTTS.Vulkan/`

- `Core/VulkanProbe.cs` / `Core/VulkanDeviceQuery.cs`：实例创建、物理设备能力探测（属性、扩展、队列族、内存类型/堆、Vulkan 1.1/1.2/1.3 特性、Cooperative Matrix 属性组合、Subgroup 属性）。
- `Core/VulkanContext.cs`：Vulkan 1.3 实例/设备创建、Compute 队列选择、命令池/命令缓冲/Fence、内存类型选择、可选 Khronos Validation Layer。
- `Core/VulkanBuffer.cs`：设备本地/主机可见缓冲、staging 上传/下载、管线屏障。
- `Core/VulkanShaderLibrary.cs`：嵌入 SPIR-V 加载 + `ASTRATTS_VK_SHADER_DIR` 热重载。
- `Core/VulkanComputePipeline.cs`：计算管线、DescriptorSetLayout/Pool/Set、push constants、绑定与 dispatch 录制。
- `Shaders/src/*.comp` → `Shaders/spv/*.spv`（嵌入 DLL）：
  - `vec_add.comp`
  - `gemm_f32.comp`（64×64 分块，16×16 线程，每线程 4×4，SLM 8.5 KB）
  - `gemm_fp16_cm.comp`（8×8×16 Cooperative Matrix，4 子组 × 32×32，workgroup 64×64）
  - `gemm_bf16_cm.comp`（同上，BF16）
- `tools/compile_vulkan_shaders.ps1` / `.sh`：离线重编全部 shader。
- `AstraTTS.Tests/VulkanM0Tests.cs`：5 个可跳过测试（探针、vec_add、F32/FP16/BF16 GEMM 小形状数值对拍）。

## 3. A770 能力探测结果（实测）

| 项目 | 实测 |
|---|---|
| 设备 | Intel Arc A770 16GB，Vulkan API 1.4.364，驱动 101.9261，离散 GPU |
| 队列族 | 0: Graphics+Compute+Transfer ×1；1: Compute ×4；2: Transfer ×2；3: VideoDecode ×2 |
| 显存 | Heap 0 15.88 GiB DeviceLocal；Heap 1 31.95 GiB（type1 host-coherent，type2 host-cached，type3 ReBAR DeviceLocal+HostVisible+HostCoherent） |
| Subgroup | min 8 / max 32 / **默认 32**，支持 `VK_EXT_subgroup_size_control` |
| SLM / WG | 49152 B / 1024 invocations |
| 扩展 | `VK_KHR_cooperative_matrix`、`VK_KHR_shader_bfloat16`、`VK_KHR_shader_float16_int8`、`VK_KHR_16bit_storage`、`VK_KHR_8bit_storage`、`VK_KHR_push_descriptor`、`VK_EXT_memory_budget`、`VK_KHR_synchronization2`、`VK_EXT_subgroup_size_control` 均存在 |
| Cooperative Matrix 组合（Vulkan） | **M8 N8 K16 FP16→F32**；**M8 N8 K16 BF16→F32**；M8 N8 K32 UINT8→UINT32；M8 N8 K32 SINT8→SINT32；scope=Subgroup，saturating=false |

注意：A770 在 Vulkan 下暴露的 FP16/BF16 Cooperative Matrix 是 **8×8×16**（不是 16×16×16）；A/B 矩阵类型维度分别为 A: 8×16、B: 16×8，accumulator: 8×8。

## 4. M0 数值与性能结果

环境：Release，A770，10 次中位数（3 次 warmup），GPU 时间为 timestamp query（`timestampPeriod=52.083332 ns`）；误差对 sampled rows 与 double CPU 参考比较。`vsQ` 为对量化后输入的参考（隔离 kernel 算术误差），`vsF32` 为对原始 F32 输入的参考（包含输入量化误差）。

### 4.1 小形状数值对拍（37×53×19，完整输出）

| 精度 | vs F32 max_abs | vs F32 rel L2 | cos |
|---|---:|---:|---:|
| F32 | 1.607e-7 | 8.134e-8 | 1.000000 |
| FP16 CoopMat | 3.522e-4 | 2.713e-4 | 1.000000 |
| BF16 CoopMat | 2.574e-3 | 2.067e-3 | 0.999998 |

对量化后参考，FP16/BF16 kernel 的 rel L2 约 1e-7（F32 累加，误差仅来自累加顺序）。

### 4.2 GEMM 微基准（选摘，完整日志见 `test_outputs/vk_m0_bench.log`）

| 精度 | M×N×K | GPU 中位 ms | 有效 TFLOPS | vsF32 rel L2 | vsF32 cos | vsQ rel L2 |
|---|---|---:|---:|---:|---:|---:|
| F32 | 632×1024×1024 | 0.760 | 1.74 | 5.727e-7 | 1.000000 | 5.727e-7 |
| F32 | 832×2048×2048 | 1.642 | 4.25 | 8.051e-7 | 1.000000 | 8.051e-7 |
| F32 | 1000×3072×3072 | 4.736 | 3.99 | 1.003e-6 | 1.000000 | 1.003e-6 |
| FP16 CM | 632×1024×1024 | 0.378 | 3.50 | 2.620e-4 | 1.000000 | 3.539e-7 |
| FP16 CM | 832×2048×2048 | 0.648 | 10.77 | 2.589e-4 | 1.000000 | 5.979e-7 |
| FP16 CM | 1000×3072×3072 | 0.977 | **19.33** | 2.594e-4 | 1.000000 | 8.570e-7 |
| BF16 CM | 632×1024×1024 | 0.383 | 3.46 | 2.094e-3 | 0.999998 | 1.815e-7 |
| BF16 CM | 832×2048×2048 | 0.650 | 10.74 | 2.084e-3 | 0.999998 | 2.814e-7 |
| BF16 CM | 1000×3072×3072 | 0.977 | **19.31** | 2.099e-3 | 0.999998 | 3.635e-7 |

- 最大形状上 FP16/BF16 CoopMat 有效吞吐约 **19.3 TFLOPS**，约为 F32 分块 GEMM（~4.0 TFLOPS）的 **4.8×**；这确认 Vulkan Cooperative Matrix 路径已在 A770 上工作（XMX/IGC 路径）。
- 当前 M0 CoopMat kernel 是直接全局 `coopMatLoad` + 4×4 accumulator 的基线，未做 shared-memory staging/double buffer、更大 tile、L2 swizzle，也未优化 FP32 kernel；19.3 TFLOPS 仍有明显提升空间，M1/M2 继续优化。
- 正确性：F32/FP16/BF16 小形状对拍全部通过；`vec_add` max_abs=0。

### 4.3 验证层与带宽探针

- `ASTRATTS_VK_VALIDATION=1` 跑完整 M0 benchmark：**Validation Error = 0**。
- 粗糙带宽探针（64 MiB，5 次中位，含 host copy 或 submit/wait）：
  - type0 DeviceLocal + staging copy engine：H2D ≈ 4.6 GB/s（含 host memcpy 到 staging），D2H ≈ 10.5 GB/s；
  - ReBAR type3（DeviceLocal|HostVisible|HostCoherent）mapped：H2D host memcpy ≈ 9.3 GB/s；mapped D2H 读极慢（未缓存 BAR 读，应避免，D2H 使用 host-cached type2 staging）。
- 目前 M0 只创建单 Compute 队列；Transfer 队列异步重叠按计划推迟到 M5。

## 5. 测试与构建

- `dotnet build AstraTTS.sln -c Release --no-restore -m:1 /nodeReuse:false`：0 错误。
- `dotnet test AstraTTS.Tests/AstraTTS.Tests.csproj -c Release --no-restore --no-build`（`ASTRATTS_V5_MODELS=v5opt`）：**89/89 通过**（新增 5 个 Vulkan M0 测试；无 Vulkan 环境自动 skip）。
- 无 Vulkan SDK 构建机可直接构建：`.spv` 已提交并嵌入 `AstraTTS.Vulkan.dll`；只有修改 shader 时需要 `glslc`。

## 6. M1 完成内容与结果

### 6.1 生产化执行引擎（C#）

- `Core/VulkanArena.cs`：设备本地 bump arena（WeightArena 持久保留、WorkspaceArena reset；256B 对齐；增长时按需拷贝旧数据）。
- `Core/VulkanBufferSlice.cs`：buffer 子区间（描述符 offset/range），配合 arena 使用；修正 `VulkanBuffer.Size` 为逻辑请求大小，避免 descriptor range 超过 VkBuffer 实际大小（Validation VUID-00342）。
- `Core/VulkanPipelineCache.cs`：持久化 VkPipelineCache（默认 `%LOCALAPPDATA%/AstraTTS/vk_cache/`，可用 `ASTRATTS_VK_CACHE_DIR` 覆盖；损坏/失败不影响执行）。
- `Core/VulkanComputePipeline.cs`：支持 `VK_KHR_push_descriptor`（A770 可用，多 dispatch 单 command buffer 无需频繁更新描述符集）；无 push descriptor 时回退 descriptor set；支持 pipeline cache 与 buffer slice。
- `Kernels/VulkanOperatorLibrary.cs`：B1–B3 通用算子管线缓存与封装：
  - B1：`Fill`、`Copy`、`Transpose2D`、`ConvertF32ToBf16`、`ConvertF32ToFp16`、`DenormMel`；
  - B2：`GemmF32`（任意 M/N/K 边界）、`GemmFp16Cm` / `GemmBf16Cm`（padded M/N%64=0、K%16=0）、`MatVec`；
  - B3：`LayerNorm`、`Modulate`（x*(1+scale)+shift）、`BiasAct`（None / GELU-tanh / GELU-erf / SiLU / LeakyReLU / Tanh / Sigmoid）、`Axpy`（残差/缩放加）。
- `Kernels/VulkanGraphRecorder.cs`：多 dispatch 录制进单个 command buffer，中间自动 `ComputeBarrier`，一次 submit+wait；无 push descriptor 设备仅允许单 dispatch。
- `VulkanContext`：增加 `SyncRoot` 提交锁、`Execute`、`MemoryBarrier`/`ComputeBarrier`；设备特性按实际探测结果启用（不再无条件打开 coopmat/BF16/vulkanMemoryModel），扩展按存在性启用（含 `VK_KHR_push_descriptor`）。
- 新增 11 个算子 shader（`fill_f32`、`copy_f32`、`transpose2d_f32`、`convert_f32_to_bf16`、`convert_f32_to_fp16`、`layernorm_f32`、`modulate_f32`、`bias_act_f32`、`axpy_f32`、`matvec_f32`、`denorm_mel_f32`），均已嵌入 DLL；`tools/compile_vulkan_shaders.*` 统一加 `glslc -O`。

### 6.2 M1 GEMM 优化（agy 实现，A770）

优化后的 `gemm_fp16_cm.comp` / `gemm_bf16_cm.comp`：
- subgroup 布局改为 **1×8**（`local_size_x=256`，8 个 SG 沿 N 排布；每 SG 1 个 B tile + 8 个 A tile + 8 个 F32 acc）；
- `BK=16` **双缓冲 SLM**（9,216 B；A 无 padding，B +32 B padding 避 bank conflict），每 K=16 仅 1 次 barrier；
- `uvec4` 直写 SLM（tid 0..127 载 A，128..255 载 B，避免 IGC 128-GRF 溢出）；紧凑 unroll-2 循环；
- F32 GEMM 改为 `sA[16][65]` 转置 + `sB[16][65]` 奇步长 padding、全 tile 无分支快路径 + `fma`，保留任意边界检查。

实测（`vkbench`，10 次中位，3 次 warmup，GPU timestamp；M0→M1）：

| 精度 | 代表形状 | M0 GPU ms / TFLOPS | M1 GPU ms / TFLOPS | 提速 | 数值 |
|---|---|---:|---:|---:|---|
| FP16 CM | 832×3072×3072 | 0.957 / 16.40 | **0.632 / 24.85** | **1.52×** | vsQ 8.5e-7, cos 1.0 |
| FP16 CM | 1000×3072×3072 | 0.980 / 19.26 | **0.802 / 23.52** | **1.22×** | vsQ 8.6e-7, cos 1.0 |
| BF16 CM | 832×3072×3072 | 0.959 / 16.38 | **0.638 / 24.61** | **1.50×** | vsQ 3.7e-7, cos 0.999998 |
| BF16 CM | 1000×3072×3072 | 0.973 / 19.40 | **0.785 / 24.05** | **1.24×** | vsQ 3.6e-7, cos 0.999998 |
| F32 | 832×3072×3072 | 3.855 / 4.07 | **2.373 / 6.62** | **1.62×** | vsF32 1.0e-6, cos 1.0 |
| F32 | 1000×3072×3072 | 4.668 / 4.04 | **2.974 / 6.35** | **1.57×** | vsF32 1.0e-6, cos 1.0 |

9 个形状几何平均提速：F32 **~1.83×**、FP16 CM **~1.85×**、BF16 CM **~1.83×**。

**天花板剖析**：隔离探针测得纯寄存器 `coopMatMulAdd` 在 1000×3072×3072 可达 **95–99 TFLOPS**（XMX 硬件上限），但加入真实 SLM/全局加载与 barrier 后：SLM `coopMatLoad` + dpas 无 barrier ~55.7 TFLOPS；仅保留每 BK=32 两次 barrier 降至 ~30.6 TFLOPS；真实 global→SLM + 双 barrier + dpas ~25.8 TFLOPS，最终 1×8 双缓冲方案 ~24 TFLOPS。大 tile（128×128/64×128/128×64/128×256）因 IGC `128-GRF` 溢出悬崖和 SLM 48 KB 占用阶梯全部大幅落后（5–12 TFLOPS），因此 M1 不新增 128×128 变体。

### 6.3 测试与验证（M1）

- 新增 `AstraTTS.Tests/VulkanOperatorTests.cs`：7 个 SkippableFact（arena、pipeline cache 持久化、Fill/Copy/Axpy/Transpose/MatVec、Convert BF16/FP16、Denorm+GEMM wrapper、GraphRecorder 多 dispatch、LayerNorm/Modulate/BiasAct 全部激活）；Vulkan 测试共 **12 个**，与 `VulkanM0Tests` 同属 `[Collection("Vulkan")]` 串行执行（避免多实例并行触发 validation/driver 挂起）。
- `ASTRATTS_VK_VALIDATION=1` 跑 12 个 Vulkan 测试：**Validation Error = 0**；`ASTRATTS_VK_VALIDATION=1` 跑完整 vkbench：**Validation Error = 0**（修复 buffer range VUID-00342 后）。
- `dotnet build AstraTTS.sln -c Release`：0 错误；`dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）：**96/96 通过**。
- 算子正确性：LayerNorm cols 37/300、Modulate、BiasAct 全部激活、Axpy、MatVec、Transpose、Convert 奇偶长度、GEMM F32/FP16/BF16 小形状全部通过；F32 GEMM 边界用例 22/22 PASS（agy edge_check）。

## 7. M2：V5 CFM（cfm_step + cfm_cond）Vulkan 迁移

### 7.1 实现范围

- 新增 `AstraTTS.Vulkan/Core/VulkanRuntime.cs`：共享 VulkanContext + PipelineCache + OperatorLibrary，供多个模型后端复用同一队列。
- 新增 `AstraTTS.Vulkan/Kernels/VulkanCfmOps.cs`：CFM 专用算子录制辅助（全部通过 `VulkanGraphRecorder` 录进单个 command buffer，一次 submit）。
- 新增 11 个 F32 shader（总计 26 个嵌入 SPIR-V）：
  - `matvec_bias_f32`（MatVec + bias，用于 time MLP 的 AdaLN/norm_out 调制）；
  - `cfm_pos_add_f32`（condition + pos_embed）；
  - `cfm_dwconv7_f32`（cfm_cond depthwise conv k=7 pad 3）；
  - `cfm_col_l2norm_f32` + `cfm_grn_apply_f32`（ConvNeXtV2 GRN：列 L2 norm → 通道均值归一化 → gamma/beta + residual）；
  - `cfm_residual_bias_f32`（x + pw2 + bias）；
  - `cfm_proj_final_f32`（negative = text + bias；static = melProj + negative）；
  - `cfm_grouped_conv31_f32`（DiT grouped conv k=31 pad 15，16 组×64 通道，融合 bias + x·tanh(softplus(x)) + residual）；
  - `cfm_bias_rope_f32`（Q/K/V bias + Q/K 前 64 通道 interleaved partial RoPE，rope_freq 由权重常驻显存）；
  - `cfm_attention_f32`（16 头×64 维在线 softmax 注意力；Q 预乘 0.125，128 线程/workgroup，64×128 共享内存存 Q 避免 bank conflict，K/V 在 warp 内广播）；
  - `cfm_gate_residual_f32`（hidden + gate·(proj+bias)）。
- 新增 `VulkanV5CfmCondition`（`IV5CfmCondition`）：43 个权重张量上传后常驻 WeightArena（~30 MB）；一次 `Compute` 录制 4 个 ConvNeXtV2 block + 投影共约 45 个 dispatch 的整图，下载 static/negative 返回。
- 新增 `VulkanV5CfmStep`（`IV5CfmStep`）：323 个权重张量（~1.3 GB）上传后常驻显存；`Step` 把 input_embed → 2×grouped conv → 22 层 DiT → norm_out → proj_out 全部录进**一个 command buffer 一次提交**；static/negative 条件按数组引用 + 帧数做 2 槽上传缓存（CFG 多步交替复用，避免每步重传 4 MB）。time embedding MLP 在 CPU 计算（1.3M FMA/step，很小）后上传 4 KB；x/velocity 转置在 CPU 完成（100×T）。
- 配置接入（`TTSConfig` + `config.template.yaml`）：`V2Accelerator`（`cpu` 默认 / `auto` / `vulkan`）、`VulkanDeviceIndex`、`VulkanValidation`、`VulkanModules`（`cfm` / `cfm_cond` / `vocoder` / `encp` / `gpt_encoder` / `sovits`；留空用默认集合）、`VulkanFallbackToCpu`（默认 true）、`VulkanPrecision`（M2 仅支持 `f32`，其他值按 fallback 策略回退 CPU 或报错）。
- `InferenceEngineV2.LoadModels` 在显式 `vulkan`/`auto` 且启用 cfm/cfm_cond 时创建共享 `VulkanRuntime`，并行加载两个 Vulkan 后端；加载/初始化失败且 `VulkanFallbackToCpu=true` 时自动回退 CPU native。`WarmUpNativeV5`、`ShareModelsFrom`、`Dispose` 均已接线；M2 未迁移的模块保持 CPU 并自动忽略。

### 7.2 数值对齐（T=173，CPU vs Vulkan F32）

| 模块 | max abs | rel L2 | cos |
|---|---:|---:|---:|
| `cfm_cond` static | `2.623e-6` | `3.653e-7` | `1.00000000` |
| `cfm_cond` negative | `2.623e-6` | `4.031e-7` | `1.00000000` |
| `cfm_step` velocity | `4.053e-6` | `7.254e-7` | `1.00000000` |

`ASTRATTS_VK_VALIDATION=1` 下 `VulkanCfmTests`（T=173）通过，**Validation Error = 0**。

### 7.3 性能（A770，F32；`test_outputs/vkcfmbench`）

| 模块 | T | CPU native | Vulkan F32 | 提速 |
|---|---:|---:|---:|---:|
| `cfm_cond` | 173 | 11.30 ms | **4.50 ms** | **2.51×** |
| `cfm_cond` | 832 | 27.97 ms | **7.89 ms** | **3.54×** |
| `cfm_step` | 173 | 174.3 ms | **50.9 ms** | **3.42×** |
| `cfm_step` | 632 | 367.8 ms | **79.8 ms** | **4.61×** |
| `cfm_step` | 832 | 480.6 ms | **88.9 ms** | **5.41×** |

端到端（`config.v5vulkan.yaml`，`V2Accelerator: vulkan`，`VulkanModules: [cfm, cfm_cond]`，其余模块 CPU native）：

- **V5 流式短句**（4.32 s 音频）：总 2299 ms，**RTF 0.532**，首块 2297 ms；gpt_step 481 ms / 108 步、encp 312 ms / 2、cfm 412 ms / 4、cond 9 ms / 1、vocoder 566 ms / 1；ASR CER **0.000**。
- **V5 流式长句**（10.32 s 音频）：总 4208 ms，**RTF 0.408**，首块 2993 ms；cfm 901 ms / 8（cfmShape 1000/884）、cond 19 ms / 2；ASR CER 0.0286（1 字误差，`passed=true`）。
- **V5 非流式短句**：V5 合成 1206 ms / 4.32 s（RTF 0.279），ODE 628 ms；ASR CER **0.000**。

### 7.4 M2 已知优化空间（M3 起）

- `cfm_attention_f32` 目前是每查询线程的在线 softmax（每 block 每 head 读 K/V 广播），可用 tiled FlashAttention（共享内存 K/V 分块 + 多查询复用）进一步压缩；
- `cfm_grouped_conv31_f32` 每输出线程循环 31×64 FMA，可改为分组共享内存 + 寄存器 tile；
- GEMM 目前走 F32（A770 ~6.6 TFLOPS），后续可按精度门禁评估 BF16/FP16 CoopMat（M1 实测 ~24.6–24.9 TFLOPS）；
- 下一步按确认顺序迁移 `vocoder` → `v5_encp` → `gpt_encoder`，再 v2ProPlus `sovits`；M2 中 `vocoder` / `encp` / `gpt_encoder` 仍为 CPU。

## 8. M3：V5 48 kHz vocoder 迁移

### 8.1 实现范围

- 新增 `AstraTTS.Vulkan/Kernels/VulkanVocoderOps.cs` 与 5 个 F32 shader（SPIR-V 共 31 个）：
  - `gemm_f32_offset_acc`：在优化 F32 tiled GEMM 基础上增加 `aRowOffset`（从 padding 后输入的偏移行读取 A）和 `accumulate` 标志，用于 Conv1d 的逐 tap GEMM；
  - `pad_time_f32`：time-major 输入零填充 + 融合输入前 LeakyReLU（`slope` 参数；1.0 表示不激活）；
  - `vocoder_convt_f32`：V5 专用 ConvTranspose1d（kernel = tapsPerPhase × stride，V5 全部为 2 taps/phase），权重预打包为 `[stride][taps][C_in][C_out]`，按输出相位直接计算，输入侧融合 LeakyReLU(0.1)；
  - `add_inplace_f32` / `add_scale_inplace_f32`：三分支残差平均融合。
- 新增 `VulkanV5Vocoder`（`IV5Vocoder`）：
  - 权重 194 个张量预打包后常驻 WeightArena（~50 MB）；Conv1d 权重按 tap 打包为 `[tap][in][out]` 并对齐 256 B 方便 descriptor offset；
  - 激活全部采用 **time-major `[frames, channels]`** 布局：conv_pre 输入在 CPU 从 `[100, frames]` 转置上传；Conv1d 通过 `pad_time_f32` + 逐 tap `gemm_f32_offset_acc` 完成（每层 kernel 3/7/11 → 3/7/11 次 GEMM）；ResBlock1 6 层卷积用 `cur/alt` ping-pong 做 residual 累加，三分支结果 `(A+B1+U)/3`；
  - 每个 stage：`ConvT`（融合 LeakyReLU 0.1）→ branch0/branch1/branch2（branch2 原地复用 ups 输出）→ 平均；最后 `LeakyReLU(0.01)` 融合进 pad + `conv_post` 7 taps GEMM + bias + tanh；
  - 整个 `Synthesize` 录制约 ~1000 个 dispatch 到**一个 command buffer 一次提交**；workspace 按 frames 复用（~110 MB @ 440 帧，~246 MB @ 1000 帧）。
- 引擎接线：`VulkanModules` 中的 `vocoder` 在 V5 下加载 `VulkanV5Vocoder`；加载/初始化失败按 `VulkanFallbackToCpu` 回退 CPU native；`WarmUpNativeV5` 增加 Vulkan vocoder 预热（Warmup(1000) + 16 帧合成编译管线）。M3 仍仅支持 `VulkanPrecision: f32`。

### 8.2 数值对齐（T=8，CPU vs Vulkan F32）

| 模块 | max abs | rel L2 | cos |
|---|---:|---:|---:|
| `vocoder` | `1.621e-5` | `6.821e-6` | `1.00000000` |

T=440 时 max abs `4.447e-5`；T=832 时 max abs `6.233e-5`。`ASTRATTS_VK_VALIDATION=1` 下 `VulkanVocoderTests` 通过，**Validation Error = 0**。

### 8.3 性能（A770，F32，中位数）

| 模块 | T | CPU native（18 线程） | Vulkan F32 | 提速 |
|---|---:|---:|---:|---:|
| `vocoder` | 440 | 513.8 ms | **142.9 ms** | **3.59×** |
| `vocoder` | 832 | 1112.0 ms | **259.7 ms** | **4.28×** |

端到端 V5（`V2Accelerator: vulkan`，`VulkanModules: [cfm, cfm_cond, vocoder]`，其余模块 CPU native）：

- **流式短句**（4.60 s 音频）：总 **1822 ms，RTF 0.396**，首块 1820 ms；gpt_step 505 ms/115 步、encp 276 ms/2、cfm 434 ms/4、cond 10 ms/1、vocoder **177 ms/1**（M2 时 CPU vocoder 566 ms）；ASR CER **0.000**。
- **流式长句**（10.88 s 音频）：总 **3314 ms，RTF 0.305**，首块 2467 ms；gpt_step 1381 ms/272 步、encp 588 ms/3、cfm 925 ms/8、cond 20 ms/2、vocoder **386 ms/2**；ASR CER **0.000**。

### 8.4 M3 已知优化空间（M4 起）

- Conv1d 当前逐 tap GEMM（每合成约 644 个 GEMM dispatch + ~300 个辅助 dispatch），可考虑融合多 tap（类似 CPU `SgemmPackedBTaps`）减少 dispatch 与重复读 A；
- `vocoder_convt_f32` 是每输出线程的直算卷积（权重在 L2 复用），可改为分块 GEMM/共享内存 tile；
- 与 agy 协作优化 vocoder/attention/grouped conv，并评估 BF16/FP16 数值门禁；
- 下一步按顺序迁移 `v5_encp` → `gpt_encoder`，再 v2ProPlus `sovits`。

## 9. M4：V5 v5_encp 迁移

### 9.1 实现范围

- 新增 `AstraTTS.Vulkan/Kernels/VulkanEncpOps.cs` 与 6 个 F32 shader（SPIR-V 共 37 个）：
  - `encp_attention_f32`：通用多头注意力（支持 Q/K 长度不等与 Conformer 相对位置窗口 W=4；8 query/workgroup、128 线程、shared Q/归约/relBias，在线 softmax；同时用于 Ref 自注意力、Conformer 自注意力和 MRTE 交叉注意力）；
  - `bias_mish_f32`（bias + Mish）、`glu_add_f32`（Conv1dGLU 残差）、`wn_gate_f32`（WaveNet tanh×sigmoid 门控 + subnormal flush）、`wn_add_split_f32`（WaveNet res/skip 分流累加）、`upsample2_f32`（nearest ×2）。
- **修复 GLSL tanh 溢出**：A770 驱动的 `tanh(x)` 在 |x| 较大（约 >44）时产生 NaN；`bias_mish_f32`、`wn_gate_f32` 与 `bias_act_f32` 的 Tanh 分支均对输入 clamp 到 [-20,20]（float 下 tanh(20)=1，数值等价）。
- 新增 `VulkanV5Encp`（`IV5Encp`）：
  - 292 个权重张量预打包后常驻 WeightArena（~180 MB）；全部激活 time-major `[frames, channels]`；
  - **RefEncode**：704→128 Mish → 128→128 Mish → 2×Conv1dGLU(k5) → 2 头×64 自注意力（scale 1/√128）→ fc 残差 → 128→512 → 时间平均得 `ge`（在 CPU 以 double 求均值）；
  - **DecodeEncp**：quantizer codebook gather + nearest ×2 与 text embedding gather 在 CPU 完成并上传；`ssl_proj` k1 → `encoder_ssl`(3 层 Conformer) / `encoder_text`(6 层) → MRTE（c_pre/text_pre、4 头×128 交叉注意力、`o + c_pre + ge`、c_post）→ `encoder2`(3 层) → bridge + LeakyReLU(0.01) → upsample ×2 → WaveNet（`cond_layer(ge)` 得 8192 维门控，8 层 k5 in_layers + 门控 + res/skip + proj）；
  - Conformer：Q/K/V/O k1 Conv、相对位置注意力（emb_rel_k/v，W=4）、k3 FFN + ReLU、两次 LayerNorm(eps 1e-6)；
  - 缓存与 CPU 后端一致：referSpec 内容 → ge，prompt tokens → feaRef；流式时仅重算 feaTodo；
  - 每次 Compute 分配 3 个 command buffer（RefEncode、feaRef、feaTodo），权重/workspace 复用；引擎 `VulkanModules: encp` 加载并在 `WarmUpNativeV5` 预热。

### 9.2 数值对齐（Tp=105, Tr=210, Tt=116, Pp=18, Pt=36，含缓存热路径）

| 输出 | max abs | rel L2 | cos |
|---|---:|---:|---:|
| `feaRef` | `5.633e-6` | `2.255e-6` | `1.00000000` |
| `feaTodo` | `5.692e-6` | `2.240e-6` | `1.00000000` |
| `ge` | `7.153e-5` | `6.444e-7` | `1.00000000` |

真实 `normal.wav` 前端谱（specLen=210，值域 0.0001–311.84）与 engine token 序列下：ref max `9.537e-7`，todo max `8.345e-7`，ge max `5.215e-7`。`ASTRATTS_VK_VALIDATION=1` 下 `VulkanEncpTests` 通过，**Validation Error = 0**。

### 9.3 性能（A770，F32，中位数；Tp=105, Tr=500）

| 场景 | CPU native（18 线程） | Vulkan F32 | 提速 |
|---|---:|---:|---:|
| cold（ref+feaRef+feaTodo） | 155.7 ms | **55.3 ms** | **2.82×** |
| warm（仅 feaTodo） | 75.6 ms | **26.2 ms** | **2.89×** |

端到端 V5（`V2Accelerator: vulkan`，`VulkanModules: [cfm, cfm_cond, vocoder, encp]`）：

- **流式短句**（4.08 s 音频）：总 **1541 ms，RTF 0.378**，首块 1539 ms；gpt_step 463 ms/102 步、encp **81 ms/2**、cfm 412 ms/4、cond 9 ms/1、vocoder 159 ms/1；ASR CER **0.000**。
- **流式长句**（11.56 s 音频）：总 **4642 ms，RTF 0.402**，首块 3233 ms；gpt_step 2519 ms/289 步、encp **130 ms/3**、cfm 1302 ms/12、cond 32 ms/3、vocoder 453 ms/3；ASR CER **0.000**。

### 9.4 M4 已知优化空间（M5 起）

- 与 agy 协作优化已迁移的 CFM/vocoder/encp 内核（attention、Conv1d 多 tap 融合、ConvT tile、GEMM 精度）；
- `encp_attention_f32` 的 7 步共享归约可换 subgroup shuffle / tiled K/V；
- 评估 BF16/FP16 数值门禁；下一步迁移 `gpt_encoder`，再 v2ProPlus `sovits`；按用户确认在 M5 重新评估 V5 小首窗（`stream_core_frames=160..200`）。

## 10. M5：V5 gpt_encoder 迁移

### 10.1 实现范围

- 初始实现：`AstraTTS.Vulkan/Kernels/VulkanGptOps.cs`、`Models/VulkanGptEncoder.cs` 与 3 个 F32 shader（后续优化新增 6 个，SPIR-V 共 46 个；优化后架构见 10.5）：
  - `gpt_attention_f32`：GPT 16 头×32 专用注意力（text 查询双向 attend text，audio 查询因果 attend [0, qi]，在线 softmax）；
  - `gpt_cache_kv_f32`：把 packed QKV [L,1536] 的 K/V 原始行拷入每层 cache slice；
  - `gpt_embed_f32`：融合 text/audio embedding gather + BERT 投影输出 + bias + alpha×位置表；
  - 复用已有 `transpose2d_f32`（BERT [1024,T] → [T,1024]）、`gemm_f32`、`bias_act_f32`（ReLU 用 LeakyRelu param=0）、`cfm_residual_bias_f32`、`layernorm_f32`、`fill_f32`。
- `VulkanGptEncoder`（`IGptEncoder`）：
  - 296 个权重张量（~300 MB；safetensors 318.6 MB）常驻 WeightArena；全部激活 time-major `[L, C]`；
  - 24 层 GPT：in_proj 512→1536 + bias、attention、out_proj + bias + residual + LayerNorm1、FFN 512→2048 ReLU→512 + bias + residual + LayerNorm2（eps 1e-5）；
  - 输入 embedding：text = textEmb[id] + bertProj(bert) + bertBias + textAlpha×posTable[t]；audio = audioEmb[id] + audioAlpha×posTable[p]；
  - 最终从最后一个 hidden row 用 `gemm_f32` 算 [1,1025] logits，CPU 端与 CPU 后端同逻辑选 top-50；
  - K/V cache 输出布局 `[24, 1, rows, 512]`，`rows = max(512, T+P)`（CPU 为 2000；引擎 `TrimCache` 已支持任意 `rows >= 512`）；优化后改为紧凑 `[24,L,512]` GPU cache + CPU 并行 scatter/padding 清零；
  - 初始全部 24 层 + embedding + predict 录进单个 command buffer 一次提交；优化后仍为单 command buffer，并合入 H2D/D2H 传输。
- 引擎接线：`VulkanModules: gpt_encoder`（兼容 `gpt_enc`）支持 V5 与 v2ProPlus；`VulkanPrecision` 非 f32 时统一回退；加载失败按 `VulkanFallbackToCpu` 回退；`WarmUpNativeV2/V5` 预热。

### 10.2 数值对齐（`ASTRATTS_VK_VALIDATION=1`，Validation Error = 0；优化后版本）

| T/P | topk indices | topk max abs / rel | KCache max / rel / cos | VCache max / rel / cos |
|---|---:|---|---|---|
| 12 / 20 | **50/50** | `1.240e-5` / `6.785e-7` | `9.537e-6` / `6.298e-7` / `1.0` | `7.629e-6` / `7.336e-7` / `1.0` |
| 105 / 36 | **50/50** | `1.264e-5` / `1.700e-6` | `1.717e-5` / `6.596e-7` / `1.0` | `1.144e-5` / `8.466e-7` / `1.0` |

### 10.3 性能（A770，F32，优化后独立微基准中位数，含 cache 分配/下载）

| T / P | CPU native | 优化前 Vulkan | **优化后 Vulkan** | 相对优化前 | 相对 CPU |
|---|---:|---:|---:|---:|---:|
| 12 / 20（L=32） | 28.1 ms | 32.6 ms（0.88×） | **6.1 ms** | **5.3×** | **~4.6×** |
| 105 / 36（L=141） | 80.3 ms | 32.7 ms（3.54×） | **10.8 ms** | **3.0×** | **~7.5×** |
| 160 / 60（L=220） | 110.6 ms | 37.2 ms（4.16×） | **13.7 ms** | **2.7×** | **~8.1×** |

> 注：`vkcfmbench` 的 gpt 段先执行了 3 次 CPU `Encode`（每次分配约 196 MB LOH），紧随其后的 Vulkan 计时受 GC/LOH 影响偏高；上表来自独立进程的 7 次中位数。

### 10.4 端到端 V5（`VulkanModules: [cfm, cfm_cond, vocoder, encp, gpt_encoder]`，RCS 队列族）

- **流式短句**（core=568，4.48 s）：总 **1493 ms，RTF 0.333**，首块 1491 ms；gpt_enc **29 ms**、gpt_step 520 ms/112、encp 106 ms/2、cfm 453 ms/4、cond 12 ms/1、voc 166 ms/1；ASR CER **0.000**。
- **流式长句**（core=568，10.64 s）：总 **3012 ms，RTF 0.283**，首块 2345 ms；gpt_enc **34 ms**、gpt_step 1226 ms/266、encp 161 ms/3、cfm 1335 ms/8、cond 24 ms/2、voc 373 ms/2；ASR CER **0.000**。
- 全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）：**101/101 通过**；`ASTRATTS_VK_VALIDATION=1` 下全部 17 个 Vulkan 测试通过，Validation Error = 0；Release 构建 0 错误。

### 10.5 M5 优化细节（与 agy 协作）

- **gpt_encoder 生产优化**（6 个新 shader，SPIR-V 总数 46）：
  - 单 command buffer 一次提交（含 H2D/D2H），持久映射 staging buffer（零 per-call VkBuffer 分配）；紧凑 `[24,L,512]` GPU cache（取消 2×24 MB Fill），CPU 并行 scatter + padding 清零；
  - Split-K `vec4` F32 GEMM（`gpt_gemm_vec4_sk_64x64_f32` / `32x64`），融合 reduce+bias+compact K/V cache、reduce+bias+ReLU、reduce+residual+bias+LayerNorm（`subgroupAdd`，兼容 subgroup 8..64）；
  - subgroup-32 SLM 分块 K/V 注意力（`BK=32`，在线 softmax；非 32 自动回退 portable shader）；predict 权重预转置走 `matvec_f32`；
  - 每层 9 dispatch（原 12），总 ~220 dispatch（原 293）；L=32 的 24 层 GEMM 20.8→3.3 ms（6.4×）。
- **关键驱动发现：QueueFamily=0（Graphics+Compute/RCS）**：A770 驱动 101.9261 的纯计算 CCS 队列（QueueFamily=1）在连续 cooperative-matrix dispatch 之间有 ~2.5 ms/次停顿（N=20 BF16cm 62.20 ms / 6.2 TFLOPS）；切到 RCS 后 N=20 降至 **11.49 ms / 33.64 TFLOPS（5.41×）**，F32 图也免费加速（cfm_step T=173 47.3→28.47 ms，T=632 77.2→63.72 ms）。`VulkanContext` 已改为优先选择 Graphics|Compute 队列族（无 Graphics 时回退纯计算），17 个 Vulkan 测试 0 Validation Error。
- **BF16/FP16 数值门禁评估（原型，尚未接入生产）**：
  - `cfm_step`：`fp16_io_f32`（仅 `input_embed`/`proj_out` 保留 F32，22 层 DiT 的 132 个 GEMM 用 FP16 CoopMat）在 T=173/632 下 rel L2 `6.75e-5 / 7.20e-5`、cos `1.00000000`，严格通过 `2e-4 / 0.999999` 门禁；RCS 下 `T=173 13.21 ms / T=632 32.99 ms / T=832 41.45 ms`，较 M5 基线提速 **2.13–3.85×**，权重显存减半；
  - `gpt_encoder`：BF16 未过门禁；FP16 虽过 rel 门禁但 topk indices 漂移到 43–48/50，且 RCS 下 F32 更快或持平（L=32 2.40 vs 5.39 ms、L=141 5.85 vs 6.10 ms、L=220 7.98 vs 6.75 ms），**保持 F32**；
  - `vocoder`：stage 3/4（C=32/16）占 Conv1d GEMM 时间约 49%（51/104 ms），主要问题是 64×64 tile 50–75% 空转；下一步优先做小通道多 tap 直算 F32 shader，stage 0/1/2 再评估 FP16。
- **V5 小首窗复测**（本地临时将 `resources/models_v2/v5opt/config.json` 的 `stream_core_frames=160`、`stream_core_frames_max=568`；测试后已恢复仓库测试所需 568）：
  - 短句 3 次：首块 **1014–1118 ms（中位 ~1015 ms）**，总 1473–1623 ms，RTF 0.316–0.350，ASR CER **0.000（3/3）**；
  - 长句 7 次：首块 **1087–1181 ms（中位 ~1128 ms）**，总 2493–2743 ms，RTF 0.263–0.295，ASR CER **0.000（7/7）**；
  - 对比 core=568：短句首块 1491 ms、长句首块 2030–2345 ms；core=200/max=568 长句 8 次中 2 次 CER 异常（0.2857/0.0571），故推荐 **160/568**。

### 10.6 M5 剩余项

- 将 `cfm_step` `fp16_io_f32` 接入生产（`VulkanPrecision: fp16/auto` 或专用选项），并优化已成为头号瓶颈的 `cfm_attention_f32`（T=632 占 15.1/32.9 ms）；
- vocoder stage 3/4 小通道多 tap F32 Conv1d 直算；
- 迁移 v2ProPlus `sovits` 到 Vulkan。

## 11. M5 剩余项（M6 已完成）

- `cfm_step` FP16 混合精度生产接入与 `cfm_attention` 优化：见第 12 节；
- vocoder stage 3/4 专用 Conv1d：仍待优化（见 12.5）；
- v2ProPlus `sovits` 迁移到 Vulkan：见 12.2。

## 12. M6：cfm_step FP16 混合精度、attention 优化与 v2ProPlus SoVITS

### 12.1 `VulkanV5CfmStep` FP16 混合精度（fp16_io_f32）与 `cfm_attention` 优化

- **API**：保留 `Load(path, runtime)` 默认 `"f32"`；新增 `Load(path, runtime, string precision)` 支持 `"f32"` / `"fp16"`（`"bf16"` 抛出 `NotSupportedException`）；新增 `SupportsFp16Mixed(VulkanDeviceInfo)`；`ComputeBackend` 为 `Vulkan F32` 或 `Vulkan FP16-mixed`。
- **fp16_io_f32**：`input_embed.proj` 与 `proj_out` 保持 F32；22 层 DiT 共 132 个 GEMM 走 `gemm_fp16_cm`（权重加载期 clamp [-65504,65504] 转 FP16，F32 累加）；LayerNorm/Modulate/RoPE/Attention/Conv/GELU/Gate 保持 F32；`pad_f32_to_fp16` 对激活 clamp + 零填充至 64 行对齐；支持任意 `T>=1`。权重显存：F32 1400 MiB 预留（实占 ~1.30 GB）→ FP16-mixed 1024 MiB 预留（实占 ~958 MB：554 MB F32 attn_norm + 369 MB FP16 DiT + ~35 MB conv/io）。
- **数值门禁（真实 v5opt vs CPU F32，严格 `rel<2e-4 && cos>0.999999`）**：

| T | max abs | rel L2 | cos |
|---:|---:|---:|---:|
| 1 | `8.118e-5` | `1.489e-4` | `0.99999999` |
| 173 | `7.491e-4` | `6.811e-5` | `1.00000000` |
| 632 | `8.669e-4` | `7.418e-5` | `1.00000000` |
| 832 | `6.771e-4` | `7.569e-5` | `1.00000000` |

- **`cfm_attention` 优化**：subgroup-32 SLM 分块 K/V（`local_size_x=512`, `BK=16`, `vec2` 合并访存，预乘 `0.125*log2(e)`）；`T<=256` 走 2 queries/SG（`cfm_attention_f32`），`T>256` 走 4 queries/SG + lazy-max online softmax（`cfm_attention_q4_f32`）；非 32 subgroup 或 maxWG<512 回退 `cfm_attention_portable_f32`。22 层 back-to-back attention GPU 耗时：T=173 `4.21→0.82 ms（5.13×）`、T=632 `15.20→7.21 ms（2.11×）`、T=832 `19.90→11.30 ms（1.76×）`；F32 cfm_step 精度保持 `rel 7.13e-7..7.25e-7`。
- **整步 cfm_step 耗时（含 H2D/D2H/CPU time_mlp，7 次中位）**：

| T | CPU | Vulkan F32 | Vulkan FP16-mixed | vs CPU |
|---:|---:|---:|---:|---:|
| 173 | 227.9 ms | 38.6 ms | **20.2 ms** | **11.3×** |
| 632 | 377.9 ms | 64.3 ms | **35.4 ms** | **10.7×** |
| 832 | 480.6 ms | 80.6 ms | **44.2 ms** | **10.9×** |

- **引擎接线**：`VulkanPrecision: f32（默认）/ fp16 / auto`；`fp16`/`auto` 仅作用于 V5 `cfm_step`（其余 Vulkan 模块保持 F32）；设备不支持时按 `VulkanFallbackToCpu` 先回退 Vulkan F32 再回退 CPU；`WarmUpNativeV5` 无需修改（自动编译/缓存 FP16 管线并预分配 padded workspace）。

### 12.2 v2ProPlus SoVITS Vulkan 后端（非流式 + 流式）

- **新增**：`AstraTTS.Vulkan/Models/VulkanSovits.cs`（实现 `ISovits`，内部 `SovitsStream : IThreadedVitsStream`）、`Kernels/VulkanSovitsOps.cs`、6 个新 shader（SPIR-V 总数 55）：`sovits_flip_f32`、`sovits_split_half_f32`、`sovits_sub_half_f32`、`sovits_wn_gate_f32`、`sovits_wn_add_split_f32`、`sovits_add_cond_f32`；复用 `encp_attention_f32` / `bias_mish_f32` / `glu_add_f32` / `vocoder_convt_f32` / `pad_time_f32` / `gemm_f32` / `gemm_f32_offset_acc` 等。
- **实现**：全部激活 time-major `[T,C]`；权重 ~190 MB 上传常驻（WeightArena 320 MiB），`sv_emb.weight`（1024×20480，~84 MB）保留 CPU 并行投影并缓存；codebook/text embedding gather、ge 均值（double）、PReLU、ge_to512、Gaussian 噪声（非流式 seed 0x5EED1234；流式按绝对帧确定性 Box-Muller，与 CPU 完全一致）在 CPU 完成；
  - `RefEncode`：704→128 Mish×2 → 2×Conv1dGLU(k5) → 2 头×64 自注意力（scale 1/√128）→ fc 残差 → 128→1024 → double 均值 ge1024；加 sv + PReLU + ge512；缓存 spec/svEmb 与 textSeq；
  - `enc_p`：codebook ×2 → ssl_proj → 3 层 Conformer encoder_ssl → MRTE（4 头×128 交叉注意力 + `o+c_pre+ge512`）→ 6 层 encoder_text / 3 层 encoder2 → proj 192→384 → 噪声得 z；
  - `flow`：4 个 ResidualCoupling block（Flip + pre k1 96→192 + WaveNet 4 层 k5 192 通道 + cond ge1024→1536 + post k1 192→96 减法）；
  - `decoder`：conv_pre k7 192→768 + cond ge1024→768；5 级 ConvT（rates 10/8/2/2/2，kernels 20/16/8/2/2，taps 2/2/4/1/1）与 15 个三分支 ResBlock（k3/7/11，dilation 1/3/5）三分支平均；LeakyReLU(0.01) + conv_post k7 24→1 + tanh；输出 32 kHz。
  - 流式 `SovitsStream` 与 CPU 版同算法：全前缀 EncodeZ + 仅 decoder 滑窗 + 重叠交叉淡化（`ASTRATTS_V2_STREAM_CONTEXT/OVERLAP/LOOKAHEAD` 默认 12/2/0）；`MaxThreads` 属性兼容引擎。
- **引擎接线**：`VulkanModules: sovits`（V2 默认模块集合已含 sovits）；`VulkanFallbackToCpu` 回退 `SafetensorsSovits`；`WarmUpNativeV2` 调用 `VulkanSovits.Warmup()`；`ShareModelsFrom`/`Dispose` 复用现有路径。
- **数值对齐（`ASTRATTS_VK_VALIDATION=1`，Validation Error = 0）**：随机 codes=12/phones=8/refFrames=32/svEmb，noiseScale=0：
  - 非流式：len=15360，max `9.168e-6`，rel `1.197e-3`，cos `0.99999951`；
  - 流式（两次 Push + overlap crossfade）：len=15360，max `8.121e-6`，rel `1.128e-3`，cos `0.99999956`。
- **端到端 v2ProPlus（`resources/models_v2/default`，`VulkanModules: [sovits]`）**：
  - 非流式短句（4.40 s）：总 **1765 ms**，ASR CER **0.000**；CPU native 对照 2311 ms（CER 0.000）；
  - 流式短句（4.24 s）：首块 **973 ms**，总 **1892 ms，RTF 0.446**，SoVITS **486 ms/5 calls**，ASR CER **0.000**；
  - 流式长句（10.36 s）：首块 **1141 ms**，总 **3527 ms，RTF 0.340**，SoVITS **1062 ms/11 calls**，ASR CER **0.000**；CPU native 对照：首块 1181 ms、总 5006 ms、RTF 0.469、SoVITS 3814 ms/5 calls（CER 0.000）→ SoVITS 约 **3.6×**，总耗时 RTF 0.469→0.340。

### 12.3 端到端 V5（全部 Vulkan + `VulkanPrecision: fp16`，core=568）

- **流式短句**（4.68 s）：总 **1324 ms，RTF 0.283**，首块 1322 ms；gpt_enc 28 ms、gpt_step 543 ms/117、encp 129 ms/2、cfm **230 ms/4**、cond 15 ms/1、voc 174 ms/1；ASR CER **0.000**。
- **流式长句**（3 次，9.32–10.12 s）：总 **2190–2234 ms，RTF 0.221–0.231**，首块 **1821–1876 ms**；gpt_enc 33–35 ms、gpt_step 1210–1362 ms/240–253、encp 183–209 ms/3、cfm **419–436 ms/8**、cond 21–27 ms/2、voc 342–363 ms/2；ASR CER **0.000（3/3）**（另一次早先运行 CER 0.0286 但 passed）。
- 对比 M5 F32（同 core=568）：短句 RTF 0.333 → **0.283**；长句 RTF 0.283 → **0.221–0.231**，cfm 耗时约减半。

### 12.4 测试与验收

- Release 构建：0 错误；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）：**103/103 通过**（新增 `VulkanCfmStep_Fp16Mixed_MatchesCpu` 与 `VulkanSovitsTests`）。
- `ASTRATTS_VK_VALIDATION=1` 下全部 **19** 个 Vulkan 测试通过，**Validation Error = 0**。

### 12.5 M6 后续优化方向

- `VulkanV5CfmStep.Step()` 仍有 3 次独立 staging 分配/提交 + CPU time_mlp（约 7–10 ms/step）：改常驻映射 staging + 单 command buffer 有望压到 ~12 / 26 / 34 ms；
- `attn_norm.weight` 554 MB F32 若改 FP16 + `matvec_fp16_bias` 可再省 ~277 MB 显存；
- vocoder stage 3/4（C=32/16）小通道多 tap F32 直算 Conv1d（占 conv GEMM 约 49%）；
- SoVITS：与 agy 优化 Vulkan 内核（Conformer attention、decoder ResBlock/ConvT、多 tap 融合、流式调用次数/窗口开销）；
- V5 默认配置是否将 `VulkanPrecision` 切为 `auto`（当前默认仍 `f32`）与 `stream_core_frames=160/568` 推荐配置的落地评估。

## 13. M7：默认 F32 通用着色器路径优化（cooperative matrix 保持显式可选）

> 方向确认：`VulkanPrecision: f32` 为默认且优先优化的通用着色器路径（跨平台）；cooperative matrix 仅在显式 `fp16` / `auto` 时用于 V5 `cfm_step`，其余模块始终 F32。M7 全部为 F32 通用路径优化。

### 13.1 cfm_step F32 通用路径（与 agy 协作）

- **共享 `gemm_f32.comp`**：`sA[16][65]` + 打包 `shared vec4 sB[16][16]`（SLM 8,256 B），`vec4` 累加器；保持 `float[]` SSBO / push constant / 任意 M/N/K 边界接口。10 组奇数边界（1×1×1 到 130×131×100）vs double 参考 `rel <= 5.78e-7`；热态 1000×3072×3072 7.41–7.53 TFLOPS（M6 基线 6.31 TFLOPS，+19%）。
- **`gemm_f32_offset_acc.comp`**：同步升级为相同 `sA[16][65]` + `vec4 sB[16][16]` + `vec4` 累加器布局，保留 `aRowOffset` / `accumulate` / 任意边界；用于 Vocoder / SoVITS / encp 多 tap Conv1d。
- **新增/优化 cfm 专用 shader**：
  - `cfm_gemm_32x64_f32`：`m <= 256` 的小 T 路径（BM=32/BN=64/BK=16，vec4 SSBO）。
  - `cfm_grouped_conv31_f32`：SLM 分块 + 权重 `[g,tap,k,o]` 预打包 + 融合 bias/Mish/可选 residual；T=173/632/832 `1.64→0.54 ms`（3.04×）/ `6.00→0.89 ms`（6.71×）/ `7.90→0.98 ms`（8.05×）。
  - `cfm_layernorm_modulate_f32`：融合 LayerNorm(gamma=1,beta=0)+AdaLN Modulate，消除 45 次 dispatch/barrier。
  - `cfm_matvec_bias_f32`：vec4 + subgroupAdd MatVec+bias+可选 SiLU；22× `attn_norm` `2.02→1.53 ms`。
- **`VulkanV5CfmStep`**：`time_mlp` 移到 GPU（移除 CPU 1.38 ms/step 标量 MatVec）；常驻映射 upload/download staging + 单次 `vkQueueSubmit`；复用 scratch；高水位 workspace 视图；F32 `RecordLinearF32` 按 `m<=256` 走 32×64、其余走 64×64。
- **cfm_step 整步 wall（7 次中位，含 H2D/D2H + time_mlp + 转置）**：

| T | 精度 | M6 | **M7** | 相对 M6 |
|---:|---|---:|---:|---:|
| 173 | F32 | 38.6 ms | **16.4 ms** | 2.35× |
| 632 | F32 | 64.3 ms | **47.8 ms** | 1.34× |
| 832 | F32 | 80.6 ms | **61.0 ms** | 1.33× |
| 173 | FP16 可选 | 20.2 ms | **12.2 ms** | 1.65× |
| 632 | FP16 可选 | 35.4 ms | **26.2 ms** | 1.35× |
| 832 | FP16 可选 | 44.2 ms | **32.4 ms** | 1.36× |

- **数值门禁**：F32 `rel 4.65e-7..5.15e-7`、cos 1.0（T=1/173/632/832）；FP16 可选 `rel 1.438e-4（T=1）/ 6.539e-5 / 7.192e-5 / 7.389e-5`、cos 1.0；Validation Error=0。

### 13.2 V5 Vocoder / v2ProPlus SoVITS 小通道多 tap 融合 Conv1d

- **新增 `conv1d_small_f32`**（C<=32，SLM ~18.8 KB；设备 `maxComputeSharedMemorySize >= 20 KB` 才启用）：一个 dispatch 替代 `PadTime + kernel×GemmOffsetAcc + BiasAct/ResidualBias`；输入 tile 一次载入 SLM（融合边界零填充 + LeakyReLU），权重按 tap 流式载入 SLM，支持 kernel 3/7/11、dilation 1/3/5、pad<=25；每线程最多 2 输出通道 × 4 时间行；可选 residual 融合。
- **新增 `conv1d_med_f32`**（C<=48，SLM ~31 KB；设备 SLM >= 32 KB 才启用）：每线程 3 输出通道槽，用于 SoVITS decoder stage3（C=48）。
- **接入**：V5 Vocoder stage3/4（C=32/16，k3/7/11）；SoVITS decoder stage3/4（C=48/24，k3/7/11）；低 SLM 设备自动回退原 generic 路径。
- **Vocoder 性能（`vkcfmbench`，A770 F32）**：

| T | CPU | M6 Vulkan | **M7 Vulkan** | 相对 M6 | maxdiff |
|---:|---:|---:|---:|---:|---:|
| 440 | 547.7 ms | 142.9 ms | **107.5 ms** | **1.33×** | 4.43e-5 |
| 832 | 1159.6 ms | 259.7 ms | **193.8 ms** | **1.34×** | 6.21e-5 |

- **SoVITS 微基准**（`noiseScale=0.35`, phones=36, refFrames=500，A770 F32；仅比较 small/med conv 开关，共享 GEMM 同为 M7 版）：
  - 非流式 codes=32/64/128/256：`58.7 / 99.6 / 182.2 / 347.5 ms`（关闭 small/med 为 `60.5 / 104.6 / 196.1 / 370.4 ms`，约 5–8% 提升）。
  - 流式 codes=64：first `50.7 ms` / total `172.6 ms`；codes=256：first `47.3 ms` / total `764.4 ms`（关闭 small/med 为 `177.2 / 791.2 ms`）。

### 13.3 端到端验证（A770，默认通用 F32 路径）

- **V5 全 Vulkan F32（`VulkanPrecision: f32`，core=568）**：
  - 短句（4.56 s）：总 **1291 ms，RTF 0.283**，首块 1288 ms；gpt_enc 28 ms、gpt_step 546 ms/114、encp 99 ms/2、cfm 266 ms/4、cond 8 ms/1、voc 133 ms/1；ASR CER **0.000**。
  - 长句（9.56 s）：总 **2227 ms，RTF 0.233**，首块 1841 ms；gpt_enc 35 ms、gpt_step 1138 ms/239、encp 178 ms/3、cfm 614 ms/8、cond 23 ms/2、voc 264 ms/2；ASR CER **0.000**。
  - 对比 M6 F32（短/长 RTF 0.333/0.283）→ 通用 F32 路径已与 M6 FP16 可选路径相当。
- **V5 全 Vulkan + `VulkanPrecision: fp16`（可选）**：长句（8.88 s）总 **2255 ms，RTF 0.254**，首块 2005 ms；cfm 566 ms/8；CER **0.000**（FP16 收益已明显缩小，默认保持 F32 通用路径）。
- **v2ProPlus Vulkan SoVITS（`VulkanModules: [sovits]`）**：
  - 短句（4.40 s）：首块 1070 ms、总 **2002 ms，RTF 0.455**、SoVITS **438 ms/5 calls**，CER **0.000**。
  - 长句（9.64 s）：首块 1034 ms、总 **3227 ms，RTF 0.335**、SoVITS **1127 ms/11 calls**，CER **0.000**（M6：3527 ms / RTF 0.340 / 1062 ms/11 calls）。

### 13.4 验收与后续

- Release 构建 0 错误；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**103/103 通过**；`ASTRATTS_VK_VALIDATION=1` 下 **19/19 Vulkan 测试通过、0 Validation Error**。
- **下一步（按收益排序）**：
  1. `encp_attention_f32` 通用重构：用 subgroupAdd + SLM 分块 K/V 替代每 key 7 步 shared 归约/barrier（V5 encp 与 SoVITS Conformer/MRTE/RefEncode 共用，预计 2.5–4×）；
  2. SoVITS 单 command buffer / 常驻映射 staging（把 EncodeZ、噪声、Flow、Decode 的 3 次 submit 合并，流式避免 z 往返）；
  3. `vocoder_convt_f32` 按 `(T_in tile, phase, C_out tile)` 重构，减少 SoVITS 高通道 ConvT 重复输入读取/LeakyReLU；
  4. Vocoder stage0–2 / SoVITS stage0–2 大通道多 tap：`gemm_f32_offset_acc` 已获 +31–40% 预期收益；可继续做 `fullTile` 专用 GEMM 变体（当前任意边界分支比原型低约 15%）；
  5. 逐渐加长端到端用例（短→长→多句 20–30 s）验证 RTF/CER 与流式接缝稳定性。

## 14. M8：通用 F32 注意力、融合 Conv1d/ConvT 与单 submit staging

### 14.1 通用 F32 注意力（与 agy 协作；V5 encp 与 v2ProPlus SoVITS 共享）

- 新增 3 个 subgroup 优化 shader（保持 `encp_attention_f32` 为通用 fallback）：
  - `encp_attention_d64_f32`：`window==0 && headDim==64`（RefEncode），16 q/WG、BK=16 SLM K/V、vec2；
  - `encp_attention_d128_f32`：`window==0 && headDim==128`（MRTE cross-attn），16 q/WG、vec4；
  - `encp_attention_rel_f32`：`headDim<=96` 且支持任意 `window>=0`（Conformer W=4），8 q/WG、on-the-fly relK/relV、SLM 12.5 KB。
- 解决 Intel IGC 隐式 SIMD16 降级：shader 内按 `gl_SubgroupSize` 分流（SIMD32 零内循环 barrier；SIMD16/8 单 barrier ping-pong；其他设备回退原版）；`VulkanEncpOps.Attention` 按设备 subgroup/SLM/对齐条件运行时分派。
- 隔离 GPU timestamp 基准（9-run 中位）：Conformer 105/210/500/532 `0.4286→0.0571`（7.51×）/ `0.8324→0.1052`（7.91×）/ `1.9253→0.2449`（7.86×）/ `2.0467→0.2658`（7.70×）；Ref500 `1.8871→0.0795 ms`（**23.73×**）；MRTE210 `0.1382→0.0122 ms`（**11.30×**）、MRTE532 `0.2707→0.0236 ms`（11.47×）。
- 精度：21 项边界校验（Tq/Tk=1、交叉、奇数、window 0/1/4/8、d48/64/80/96/97/127/128）vs CPU rel `≤2.60e-7`、cos 1.0；VulkanV5EncpTests 误差较 M7 降低 >2×（todo rel 1.095e-6，ge rel 2.299e-7）。

### 14.2 融合 F32 Conv1d / ConvT（通用隐式 GEMM）

- **`conv1d_gemm_f32`**：要求 `inC % 16 == 0`，把 Conv1d 写成 `K = kernel * inC` 的隐式 GEMM（每 16-K 块恰好落在一个 tap 内），单 dispatch 融合：raw 输入边界零填充 + LeakyReLU、多 tap 累加、bias、可选 residual；沿用 `sA[16][65] + vec4 sB[16][16]` 布局与任意 N/T 边界。接入 V5 vocoder ResBlock stage0–2、V5 encp 全部 Conv/Conformer/WaveNet（inC%16 且 activation None）、SoVITS 全部 RecordConv/ResBlock stage0–2；取代 `PadTime + kernel×GemmOffsetAcc + BiasAct/Residual`。
- **`conv1d_out1_f32`**：`outC == 1` 最终 post conv（V5 vocoder 16→1 k7 tanh、SoVITS decPost 24→1 k7 tanh）；128 帧/WG，输入 tile + 全 tap 权重驻留 SLM（~14 KB，跨平台 16 KB 内），融合 leaky/bias/tanh。
- **`convt_gemm_f32`**：ConvTranspose1d 按 `(phase, tap)` 分派 tiled GEMM（M=T_in, N=C_out, K=C_in），融合输入边界 + LeakyReLU、首 tap bias、phase-strided 输出行；替代原逐元素朴素 ConvT。
- **单 submit staging（`VulkanStaging`）**：常驻映射 upload/download staging 把 H2D/D2H 与 compute 录进同一 command buffer（每个 graph 1 次 `vkQueueSubmit`），接入 V5 Vocoder / V5 CfmCondition / V5 Encp / SoVITS；`Begin(reserveUploadBytes, reserveDownloadBytes)` 提前预留容量。
- **关键修复（debug-agy）**：发现并修复 `VulkanStaging` 录制期扩容 UAF——同一 command buffer 多次 Upload/Download 时若中途扩容并立即销毁旧 staging `VkBuffer`，已录制的 `vkCmdCopyBuffer` 引用已释放显存，导致间歇 `ErrorDeviceLost` / `ErrorOutOfDeviceMemory`（validation detailed 日志抓到 `VkBuffer was destroyed` VUID）。修复：旧缓冲移入 `_retired` 延迟到下一次 `Begin()`（上一 submit 完成后）回收；`_downloads` 记录各自 `BasePtr/Offset/Size`；倍增扩容并预留总容量。修复后 V5 长句 3/3 稳定、`debug_m8` 强制扩容/大 frames 校验 exact bit match + 0 Validation Error。

### 14.3 性能结果（A770，默认 F32 通用路径）

- **Vocoder**（m8bench 7-run 中位，含 warmup）：T=440 M6 `142.9` → M7 `107.5` → **M8 `72.1 ms`**（2.0× vs M6；CPU 534.5 ms / 7.4×）；T=832 M6 `259.7` → M7 `193.8` → **M8 `127.4 ms`**（2.04× vs M6；CPU 1157.5 ms / 9.1×）。
- **V5 encp**：cold `52.1`（M7）→ **`39.2–39.9 ms`**（CPU ~167 ms / 4.2–5.0×）；warm `26.1` → **`18.4–18.8 ms`**（CPU ~75 ms / 4.0×）。
- **v2ProPlus SoVITS 微基准**（noiseScale=0.35, phones=36, refFrames=500，M7 `8b00424` → M8）：
  - 非流式 codes=32/64/128/256：`59.1/100.4/182.2/349.0` → **`45.9/69.9/118.1/222.5 ms`**（**1.29×–1.57×**）；
  - 流式 codes=64：first `50.6→39.1 ms`、total `173.0→130.0 ms`；codes=256：first `47.5→36.8 ms`、total `771.5→562.7 ms`（1.30×–1.37×）。
- **cfm_step（保持 M7）**：F32 T=173/632/832 `16.3/47.0/60.8 ms`；FP16 可选 `12.5/26.3/32.6 ms`。

### 14.4 端到端与加长用例

- **V5 全 Vulkan F32（core=568）**：
  - 短句 4.28 s：总 **1160 ms，RTF 0.271**，首块 1158 ms；gpt_enc 13 ms、gpt_step 530 ms/107、encp 49 ms/2、cfm 255 ms/4、cond 5 ms/1、voc 94 ms/1；ASR CER **0.000**。
  - 长句 3 次（8.92–10.48 s）：总 **1921–2121 ms，RTF 0.190–0.220**，首块 **1594–1777 ms**；CER **0.000（3/3）**。
  - 中等加长（44 字，10.88 s）：总 **2097 ms，RTF 0.193**，首块 1591 ms；CER **0.000**。
- **v2ProPlus Vulkan SoVITS**：
  - 短句 4.52 s：首块 1009 ms、总 2449 ms、RTF 0.542、SoVITS **306 ms/5 calls**，CER **0.000**；
  - 长句 9.72 s：首块 1150 ms、总 **3222 ms，RTF 0.331**、SoVITS **575 ms/11 calls**（M7 1127 ms，约 2×），CER **0.000**。
- **长文本上限发现（非 M8 回归）**：约 52 字输入（V5/V2）触发既有 GPT KV cache 上限 `cache write position 512 out of range [0, 512)`（native gpt_step 固定 `[24,1,512,512]`）；后续若需 20–30 s 长句应扩展 gpt_step cache 容量/修正 `GetMaxArSteps` 对 `xLen+yLen` 的预算。
- **验收**：Release 0 错误；全量 `dotnet test`（`ASTRATTS_V5_MODELS=v5opt`）**103/103 通过**；`ASTRATTS_VK_VALIDATION=1` **19/19 Vulkan 测试通过、0 Validation Error**；`debug_m8` 强制 staging 扩容/大 frames parity 通过。

### 14.5 后续方向

- 扩展 GPT KV cache（512→1024/2000）或修正 `GetMaxArSteps` 预算，支持 20–30 s 长句并继续加长端到端测试；
- SoVITS/V5 Encoder 进一步单 submit 串联（EncodeZ→Flow→Decode 合并、GPU 噪声）；
- Vocoder/SoVITS stage0–2 `fullTile` 专用 GEMM 变体、ConvT 多 phase 融合；
- `VulkanReleaseCpuWeights` 低内存策略与 Linux/多卡验证。

### 14.6 长文本：KV Cache 扩展到 1024

- `SafetensorsGptStep` / `SafetensorsGptStepF32` `CacheSeq=1024`，引擎 `[24,1,1024,512]`；`VulkanGptEncoder` `MinCacheRows=1024`（CPU 2000 行由 `TrimCache` 裁剪）；修复 `GetMaxArSteps` 同时扣除 `xLen+yLen`。
- 80 字（约 20–21 s）端到端：V5 总 **3576 ms / RTF 0.173**，首块 1812 ms，CER **0.000**；V2 总 **6270 ms / RTF 0.293**，首块 1280 ms，SoVITS 1283 ms/23 calls，CER **0.000**。52 字与短句均回归通过（CER 0.000；V5 52 字 CER 0.06 passed）。
- 全量 103/103 通过；Vulkan validation 19/19、0 Validation Error。

### 14.7 CFM DiT ragged 批处理（B≤4）

- `VulkanV5CfmStep.StepBatch` 支持 B=2..4 变长帧/不同 `t`，8 个新 batch shader（matvec_bias_batch、grouped_conv31_batch、bias_rope_batch、layernorm_modulate_batch、gate_residual_batch、attention/attention_q4/attention_portable_batch），权重只读 1 遍，conv/attention 用 `gl_WorkGroupID.z` 物理隔离。
- F32 T=173/450/632 B=4 相对 4×顺序 **1.44×/1.24×/1.16×**；FP16-mixed 可选 **2.23×/1.38×/1.23×**；F32 `max_rel≈2.6e-7–2.9e-7`，FP16 `≈3.7e-5–4.4e-5`，跨样本零串扰；VRAM B=4 T=632 增量 F32 ~+119 MiB / FP16 ~+128 MiB。
- 透明并发批：`VulkanV5CfmStep.Step` 内置 leader-follower（`CfmStepBatchSize` 1..4，默认 4；单请求无等待），与 `VulkanRuntime.ExecutionLock` 配合保证共享模型并发安全。
- 测试：`AstraTTS.Tests/VulkanCfmBatchTests.cs`（B=2 same-t / B=4 diff-t / B=1 委托 / B=3 跨样本零串扰），`ASTRATTS_VK_VALIDATION=1` 0 Validation Error。

### 14.8 Batch 第二轮 F32 内核优化（agy-opt）

- **GEMM**：新增 `gemm_f32_vec4_full`（`BM=64, BN=64, BK=16`，非转置 `shared vec4 sA[64][5]` + `sB[16][16]`，仅 9.2 KB SLM，workgroup-uniform fullTile 零分支快路径 + M%64 尾块）；升级 `cfm_gemm_32x64_f32` 同步非转置 `vec4 sA`。`cfm_step` 按 `m<=256` / 16B 对齐且 K%16、N%64 路由，其他形状回退 `gemm_f32`。实测 F32 GEMM ~11.0–11.2 TFLOPS（旧 ~7.5 TF）。
- **Attention**：新增 `cfm_attention_c8(_batch)_f32`（256 线程/WG，32 个 8-lane cluster，每 lane `2×vec4`，`subgroupClusteredAdd(...,8)`，2 Q/cluster、`BK=32`、`sub_k=8` 分块 online softmax）；索引只依赖 `gl_LocalInvocationID.x` 兼容 SIMD8/16/32/64。`VulkanDeviceQuery` 增加 `HasSubgroupClustered`，运行时要求 `SubgroupSize>=8 && SubgroupSize%8==0 && HasSubgroupClustered && MaxComputeWorkGroupInvocations>=256`，否则自动回退旧 attention shader。
- **小算子**：`cfm_bias_gelu_f32`（cols=2048 专用 vec4 1 WG/行）、`cfm_gate_residual_batch_f32`（vec4 1 WG/行）、`cfm_bias_rope_batch_f32`（vec4、消除 barrier）。
- **性能（cfm_prof2 wall）**：T=173/450/632 B=4：`45.83→36.27`（-20.9%）/ `117.14→95.00`（-18.9%）/ `166.05→134.93`（-18.7%）；B=1 T=450 `35.50→27.63`（-22.2%）。
- **验收**：`GptStepBatchTests`+`VulkanCfm*` 5/5、validation 0 Error；F32 max_rel ≤5.0e-7，FP16 ≤4.6e-5，跨样本零串扰。

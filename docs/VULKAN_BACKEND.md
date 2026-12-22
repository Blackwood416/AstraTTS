# AstraTTS V2Engine Vulkan 后端

> 状态：**M1（生产化执行引擎 + B1–B3 通用算子 + CoopMat GEMM 优化）已完成**  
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

## 7. 下一步（M2）

按用户确认的首批模块顺序：V5 `cfm_step` → `cfm_cond` → `vocoder` → `v5_encp` → `gpt_encoder`，随后 v2ProPlus `sovits`。M2 重点：
- 接入 `V2Accelerator: cpu | auto | vulkan` / `VulkanModules` / `VulkanPrecision` / `VulkanFallbackToCpu` 等配置（M0–M4 默认 cpu，显式启用）。
- 实现 CFM 专用算子（AdaLN、RoPE、FlashSDPA、GroupedConv1d k=31、GRN）与权重预打包/上传；整模块单 command buffer 图；`cfm_step` 先 F32 对齐门禁再评估 BF16/FP16 CoopMat。
- 继续评估 `VK_EXT_subgroup_size_control`（requiredSubgroupSize=8/16）与权重 ColumnMajor 预重排，冲击更高 XMX 利用率；`gpt_encoder` 纳入首批 GPU 模块。

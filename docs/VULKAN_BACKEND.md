# AstraTTS V2Engine Vulkan 后端

> 状态：**M0（基础设施 + 能力探针 + GEMM 微基准）已完成**  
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

## 6. 下一步（M1）

1. 生产化执行引擎：`WeightArena` / `WorkspaceArena`、PipelineCache 持久化、Vulkan 1.3 `synchronization2` barrier、描述符/管线缓存、设备丢失/OOM 错误处理。
2. 优化 Cooperative Matrix GEMM：shared-memory staging + double buffer、更大 subgroup tile、L2 友好 workgroup swizzle；同时保留 F32 分块 GEMM。
3. 实现 B1–B3 通用算子：Transpose、LayerNorm/AdaLN、GELU-tanh/erf、SiLU、MatVec、融合 bias/act/residual，并补全 SkippableFact 单测集。
4. M2 起按 V5 `cfm_step` → `cfm_cond` → `vocoder` → `v5_encp` → `gpt_encoder` → v2ProPlus `sovits` 的顺序迁移。

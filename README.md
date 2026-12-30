# AstraTTS

<p align="center">
  <img src="images/banner.svg" alt="AstraTTS Banner" width="400">
</p>

<p align="center">
  <strong>🎙️ 高性能跨平台 TTS (Text-to-Speech) 引擎</strong>
</p>

<p align="center">
  基于 .NET 10 与原生 safetensors / Vulkan 的高性能跨平台语音合成解决方案，支持流式输出、并发推理与多音色管理（V2 引擎无 ONNX Runtime 依赖，V1 保留兼容）。
</p>

<p align="center">
  <a href="./README_EN.md">English</a> | 简体中文
</p>

<p align="center">
  <a href="https://jq.qq.com/?_wv=1027&k=yvN60wYc"><img src="https://img.shields.io/badge/QQ%E7%BE%A4-1083409411-blue?style=flat-square&logo=qq"></a>
</p>

> [!IMPORTANT]
> **重要说明**：由于核心模型体积较大且 Git LFS 开销较高，项目现已**停止使用 Git LFS**。核心资源（`resources-minimal`）现已移至 [GitHub Releases](https://github.com/Blackwood416/AstraTTS/releases) 独立托管。**从源码构建或使用 Docker 的用户，请务必手动下载资源包并解压至项目根目录。**

---

## 📢 新版本 v1.3.0 发布！

AstraTTS v1.3.0 是 V2 引擎完成去 ONNX 后的首个正式版本，也是首个提供 Vulkan GPU 后端、原生批处理与全链路流式能力的版本。

### ✨ 新增与性能
- 🧩 **V2 全面去 ONNX**：V5 全部 10 个子图与 v2ProPlus 全部 6 个子图均已迁移为纯托管
  `.safetensors` 推理（`AstraTTS.Inference`），V2 引擎已移除 ONNX Runtime 路径；仅 V1 保留 ONNX Runtime 兼容。
- ⚡ **Vulkan GPU 后端（AstraTTS.Vulkan）**：默认通用 F32 着色器路径，支持 V5
  `cfm_step`/`cfm_cond`/`vocoder`/`v5_encp`/`gpt_encoder` 与 v2ProPlus `sovits`；
  cooperative matrix FP16 为可选加速。
- 🚀 **批处理与流式**：V5 gpt_step / CFM ragged 批处理、按模型分组与长度分桶调度；V5 窗口式流式
  （上游 `stream_v5_windows` 移植）+ v2ProPlus 增量原生 SoVITS 流式；支持 1024-slot GPT KV cache 长文本。
- 🛠️ **工程化**：按请求切换音色/参考音频、SDK/引擎池生命周期、OpenAI Audio 兼容端点
  （`/v1/audio/speech` 原生格式与 SSE、`/v1/models`、`/v1/models/{model}`）、模型目录校验与
  WebUI 转换器、管理端点保护、流式会话管理、G2P 规范化与转换器严格验证/INT8 自定义 GPT 支持。
- 📄 详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)、[docs/PERFORMANCE_V2.md](docs/PERFORMANCE_V2.md)、
  [docs/VULKAN_BACKEND.md](docs/VULKAN_BACKEND.md)、[docs/ENGINEERING.md](docs/ENGINEERING.md)、[docs/BATCH_API.md](docs/BATCH_API.md)。

### ⚠️ 行为与兼容性变更
- 原生 `/api/tts/*` 端点鉴权默认收紧：无密钥时非直连回环/反代请求返回 403；配置 `OpenAIApiKey` 时所有原生端点会要求密钥。
- OpenAI `/v1/*` 端点鉴权同步收紧：`OpenAIApiKey` 为空时回退 `TtsApiKey`（以及启用管理端点时的 `AdminApiKey`），全空时仅允许本机直连回环请求，非回环/反代/Docker 网桥请求返回 403。
- 音色 `Avatar.ModelId` 与参考音频路径严格限制在配置的模型/音色目录内，不再接受外部绝对路径；非法资源 ID 返回 400。
- OpenAI `/v1/audio/speech` 改为流式输出：移除 `X-Audio-Duration` 响应头，`X-Synthesis-Time` 表示首块延迟，WAV 流使用未知长度（`0xFFFFFFFF`）头。
- 默认启用 `SentencePauseMs=200` / `BoundaryFadeMs=10`（可设为 0 关闭）；V1 流式末句不再额外追加 200ms 静音。
- 旧 V5 模型目录重转时若缺少新版 parity/验证元数据，请显式使用 `--no-strict`（或重新验证后再发布）。
- 其余历史版本记录见 GitHub Releases。

---

## v1.2.2 历史版本

新增 macOS 支持，来自 [#3](https://github.com/Blackwood416/AstraTTS/pull/3)，感谢 [Domination888](https://github.com/Domination888) 提交的 PR。

## v1.2.1 更新日志

AstraTTS v1.2.1 带来了全面的部署优化和体验升级，特别是针对 Linux 与容器化环境的支持。

### ✨ 新增功能与改进
- 🐳 **原生 Docker 支持** - 提供极简优化的 Dockerfile 部署，基于 `.NET 10 (Ubuntu Noble)` 和原生 Python 环境构建。一键启动，免除环境配置烦恼，针对国内网络环境已默认启用清华源加速。
- 🔄 **WebUI 快速重置** - Web 管理面板新增一键重置功能，方便用户随时初始化或恢复打乱的全局配置，优化调试体验。
- 🐧 **Linux 音频适配** - Linux 环境下自带 CLI 的音频播放组件实现了智能静默认降级处理（`pw-play` -> `paplay` -> `aplay`），提升不同发行版兼容性。
- 🚀 **全面支持 v2ProPlus 及并发增强** - 继续保留并优化对于 GPT-SoVITS V2ProPlus 架构模型的并行加载能力及并发合成处理。

---

## ✨ 项目特性

- 🚀 **高性能推理** - V2 引擎使用纯托管 AVX2/FMA 原生内核与可选 Vulkan 计算着色器；V1 引擎保留 ONNX Runtime 兼容。
- ⚖️ **高并发支持** - 内置推理池设计，支持多路并发合成，充分利用多核 CPU 资源。
- 🎵 **流式输出** - 毫秒级首包延迟，支持边合成边播放，告别卡顿。
- 🎚️ **48 kHz 高保真 (v5)** - V2 引擎支持 GPT-SoVITS v5 条件流匹配（CFM）模型，输出 48 kHz 音频，支持窗口式流式合成与原生 safetensors 推理。
- 🎭 **可视化管理** - 强大的 WebUI 面板，涵盖音色管理、模型转换与参数调节。

<table>
  <tr>
    <td align="center">
      <img src="images/webui_light_theme.png" width="300" alt="WebUI Light Theme" /><br/>
      <b>合成实验室（亮色主题）</b>
    </td>
    <td align="center">
      <img src="images/voice_manager_light_theme.png" width="300" alt="Voice Manager Light Theme" /><br/>
      <b>音色库管理（亮色主题）</b>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="images/webui_dark_theme.png" width="300" alt="WebUI Dark Theme" /><br/>
      <b>控制中心（暗色主题）</b>
    </td>
    <td align="center">
      <img src="images/model_converter_dark_theme.png" width="300" alt="Model Converter Dark Theme" /><br/>
      <b>模型转换（暗色主题）</b>
    </td>
  </tr>
</table>

- 🐧 **多平台支持** - 原生支持 Windows 10/11，并已实现 Linux (如 Ubuntu, Arch, WSL) 与 macOS (Apple Silicon / Intel) 的完整兼容。
- 🌐 **多语言支持** - 完善的中/英、中/日双语混读支持（三语混合尚在开发中）。
- 🔄 **热重载** - 配置项可以在服务运行时即刻生效。

---

## 📦 安装与部署指南

### 1. 整合包极速体验 (Windows / Linux / macOS)
推荐国内用户通过 **夸克网盘** 下载完整的环境整合包（内含所有运行环境与默认模型）。
- **获取链接**: [https://pan.quark.cn/s/416fa9f65f3b](https://pan.quark.cn/s/416fa9f65f3b)
- **提取码**: `y8Wx`

#### 对于 Windows 用户 (`-win-x64.zip`)：
1. **下载并解压** 整合包。
2. **启动 Web 控制面板**: 运行 `astra-server.exe`。
3. **访问界面**: 浏览器打开 `http://localhost:5000`。
   - 在“模型转换”页可导入 SoVITS 模型。
   - 在“音色库管理”页可上传参考音频并调整参数。
4. **命令行单次播音**: 运行 `astra-cli.exe` 进行本地低延迟朗读。

#### 对于 Linux 用户 (`-linux-x64.tar.gz`)：
1. **下载并直接解压**: `tar -xzvf AstraTTS-v*-linux-x64.tar.gz`
2. **初始化模型转换环境**: 
   - Linux 环境由于未内嵌数百 MB 的 Python 构建环境，需要手动初始化依赖。
   - 在解压后的根目录运行：`./init-env.sh` (此脚本将在 `tools/converter/.venv` 下自动搭建所需的轻量级虚拟环境)。
3. **启动引擎**:
   - `chmod +x astra-server && ./astra-server` 即可启动 Web 服务。
   - 本地体验可以同样执行 `./astra-cli "测试"`（CLI 位置参数即待合成文本）。

#### 对于 macOS 用户 (`-macOS-arm64.dmg` / `-macOS-x64.dmg` 或 `.tar.gz`)：

支持 Apple Silicon (M1/M2/M3/M4) 与 Intel Mac；V1 与 V2 CPU 推理均可用（V2 Vulkan 需系统 Vulkan 驱动，未启用时自动回退 CPU）。

**方式 A：DMG 安装包（推荐）**
1. **下载** 与你的 Mac 架构对应的 `AstraTTS-v*-macOS-arm64.dmg`（Apple Silicon）或 `-macOS-x64.dmg`（Intel）。
2. **双击挂载** DMG，将 `AstraTTS.app` 拖入 `Applications`。
3. **首次启动**：在 `Applications` 中右键 `AstraTTS.app` → "打开" 以绕过 Gatekeeper（仅首次需要）。Web 控制面板会自动在浏览器打开。
4. **可选**：安装 `ffmpeg` 以获得低延迟流式播放：`brew install ffmpeg`。

**方式 B：tar.gz 整合包**
1. **下载并解压**：`tar -xzvf AstraTTS-v*-macOS-arm64.tar.gz`
2. **解除 quarantine**：`xattr -dr com.apple.quarantine .`
3. **初始化模型转换环境（可选）**：`./init-env-mac.sh`（自动检测/安装 ffmpeg、搭建 Python 虚拟环境）。
4. **启动引擎**：
   - Web 服务：`./astra-server`，浏览器访问 `http://localhost:5000`。
   - CLI 体验：`./astra-cli "你好世界"`。

> 注意：macOS 上 V1 与 V2 CPU 推理均可用；Vulkan 需要系统提供 Vulkan 驱动（如 MoltenVK），未启用时自动回退 CPU。

### 2. Docker 部署 (推荐服务器使用)
项目内置了多阶段构建的 `Dockerfile`，提供四个运行目标：
- **`slim`（默认）**：基于 `.NET 10` 运行时，内置 `ffmpeg`（支持 OpenAI `/v1/audio/speech` 默认 MP3 输出）与 `curl`（内置 `/healthz` 健康检查），不含 Python/PyTorch 及 GPU 驱动，镜像体积最小，适合纯 CPU 生产推理部署。
- **`full`（可选，`--target full`）**：在 `slim` 基础上额外安装 `python3` 与 `/opt/venv` 转换依赖（含 CPU 版 `torch` 及 V5 转换所需的 `x_transformers`/`loguru`/`rotary_embedding_torch`/`einx`/`frozendict`/`torch_einops_utils`），适合需要在 CPU 容器内使用 WebUI 模型转换的场景；导出 V5 模型时仍需挂载上游 GPT-SoVITS 源码目录。
- **`vulkan`（可选，`--target vulkan`）**：在 `slim` 基础上额外安装 `libvulkan1` 与 `mesa-vulkan-drivers`，预创建 UID `1654` 可写的着色器缓存目录 `/app/vk_cache` 并默认设置 `ASTRATTS_VK_CACHE_DIR=/app/vk_cache`，适合 Linux 服务器上的 Intel / AMD / NVIDIA Vulkan GPU 推理部署。
- **`full-vulkan`（可选，`--target full-vulkan`）**：在 `vulkan` 基础上叠加 `python3`、`/opt/venv` 与上述 V5 转换依赖，适合同时需要 GPU Vulkan 推理与容器内 WebUI 模型转换的场景。

容器默认以**非 root 用户 `app`（UID `1654`）**运行，且镜像不再内置模型文件，需在运行时通过 `-v` 挂载宿主机资源目录：

- **模型资源获取**: 由于核心模型体积较大，项目不再通过 Git LFS 托管。请前往 [GitHub Releases](https://github.com/Blackwood416/AstraTTS/releases) 下载 `resources-minimal.zip`，解压后通过 `-v` 挂载到容器的 `/app/resources`。

```bash
# 1. 克隆代码仓库
git clone https://github.com/Blackwood416/AstraTTS.git
cd AstraTTS

# 2. 准备模型资源（从 GitHub Releases 下载并解压至 ./resources-minimal）
wget https://github.com/Blackwood416/AstraTTS/releases/latest/download/resources-minimal.zip
unzip resources-minimal.zip
rm resources-minimal.zip

# 3. 构建 Docker 镜像（默认构建 slim 推理镜像；无需提前下载 resources-minimal 即可构建）
docker build -t astratts-server:latest .

# 如需在容器内使用 WebUI 模型转换（含 Python 与 /opt/venv 依赖），请构建 full 目标：
# docker build --target full -t astratts-server:full .

# 如需在 Linux 宿主机启用 Vulkan GPU 加速（精简推理镜像 / 含转换器的完整镜像）：
# docker build --target vulkan -t astratts-server:vulkan .
# docker build --target full-vulkan -t astratts-server:full-vulkan .

# 4. 配置宿主机目录权限并运行容器
# 容器以 UID 1654（app 用户）运行：
# - 若需通过 WebUI 上传参考音频、修改音色或转换模型，请赋予 UID 1654 写权限：
sudo chown -R 1654:1654 ./resources-minimal
docker run -d --name astratts \
  -p 5000:5000 \
  -e ASTRATTS_ADMIN_API_KEY=<your-strong-key> \
  -v ./resources-minimal:/app/resources \
  astratts-server:latest

# 若仅做只读推理（无需 WebUI 写入资源目录），可使用 :ro 只读挂载而无需修改宿主机属主：
# docker run -d --name astratts -p 5000:5000 -e ASTRATTS_ADMIN_API_KEY=<your-strong-key> -v ./resources-minimal:/app/resources:ro astratts-server:latest
# 如使用完整的 V2/V5 资源目录，将上述 ./resources-minimal 替换为 ./resources，并挂载自定义 config.yaml：
# 若需通过 WebUI 保存配置修改，请赋予宿主机 config.yaml UID 1654 写权限（例如 sudo chown 1654:1654 ./config.yaml）；
# 如希望在 Docker 中启用临时文件原子替换写入，可挂载一个 UID 1654 可写的配置目录并通过 -e ASTRATTS_CONFIG=/app/config/config.yaml 指定路径。
```

#### 国内网络加速构建（可选）
`Dockerfile` 默认使用官方上游源（`mcr.microsoft.com`、Ubuntu 官方源、PyPI、PyTorch CPU 源）。中国大陆环境可通过 `--build-arg` 按需传入镜像源，无需修改 `Dockerfile`：

```bash
docker build \
  --build-arg REGISTRY=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/mcr.microsoft.com \
  --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
  -t astratts-server:latest .

# 构建 full 目标时可同时指定 PyPI 与 PyTorch CPU 镜像源：
docker build --target full \
  --build-arg REGISTRY=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/mcr.microsoft.com \
  --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
  --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  --build-arg PYTORCH_WHEEL_INDEX=https://mirrors.aliyun.com/pytorch-wheels/cpu \
  -t astratts-server:full .

# 构建 vulkan 或 full-vulkan 目标同样支持 APT_MIRROR 等国内镜像源参数：
docker build --target vulkan \
  --build-arg REGISTRY=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/mcr.microsoft.com \
  --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
  -t astratts-server:vulkan .

docker build --target full-vulkan \
  --build-arg REGISTRY=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/mcr.microsoft.com \
  --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
  --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  --build-arg PYTORCH_WHEEL_INDEX=https://mirrors.aliyun.com/pytorch-wheels/cpu \
  -t astratts-server:full-vulkan .
```

#### Vulkan GPU 加速部署（Linux 宿主机）
仓库内置了可直接运行的 Compose 模板 `docker-compose.vulkan.yml`，支持 Intel / AMD（`/dev/dri` 直通）与 NVIDIA（NVIDIA Container Toolkit）两种 Linux GPU 部署方式，并自动挂载持久化命名卷 `astratts_vk_cache:/app/vk_cache` 以跨容器重启保留编译后的 SPIR-V 着色器管线缓存（避免每次重启冷编译）。

> 说明：Docker GPU 直通仅适用于 Linux 服务器宿主机（不支持 Windows / macOS Docker Desktop）。镜像不内置 NVIDIA 闭源用户态驱动（需由宿主机 NVIDIA Container Toolkit 注入以匹配内核驱动版本）；若未传入 GPU 设备，`vulkan` 镜像仍可正常启动并按 `VulkanFallbackToCpu` 自动回退至 CPU 推理。注意 `mesa-vulkan-drivers` 包含 `lavapipe` 软件 Vulkan ICD：建议保持 `VulkanDeviceIndex: -1` 自动选择硬件 GPU；若显式设为 `0` 等索引，可能在无 GPU 宿主机上选中软件设备，请通过启动日志 `[V2] Vulkan 运行时已创建：<name>` 确认实际设备。

**1. 准备 V2 / V5 配置文件（开启 Vulkan）**

复制 `config.template.yaml` 为 `./config.yaml`（若需 WebUI 修改配置，执行 `sudo chown 1654:1654 ./config.yaml`），并取消注释或调整 Vulkan 段落：

```yaml
V2Accelerator: vulkan            # auto（检测到 Vulkan 即启用，失败自动回退 CPU）| vulkan
VulkanDeviceIndex: -1            # -1 = 自动选择独显；0 = 第一块设备
VulkanModules: [cfm, cfm_cond, vocoder, encp, gpt_encoder, sovits]
VulkanFallbackToCpu: true        # 无可用 GPU 或初始化失败时回退至 CPU
VulkanPrecision: f32             # f32 | fp16 | auto（支持时 cfm_step 启用 fp16）
```

**2. Intel / AMD GPU（`/dev/dri` 直通 + UID 1654 设备组权限）**

容器以非 root 用户 `app`（UID `1654`）运行，访问 `/dev/dri/renderD*` 需要将宿主机的 `render` 与 `video` 组 ID 传入容器。先在宿主机查询 GID：

```bash
# 查询宿主机 render / video 组 ID（也可通过 stat -c '%g' /dev/dri/renderD128 确认渲染节点属组）
export RENDER_GID="$(getent group render | cut -d: -f3)"
export VIDEO_GID="$(getent group video | cut -d: -f3)"
export ASTRATTS_ADMIN_API_KEY="<your-strong-key>"

# 使用 Compose 模板启动（自动构建 vulkan 目标并挂载 astratts_vk_cache:/app/vk_cache）
# 若需在容器内进行模型转换，可附加 ASTRATTS_DOCKER_TARGET=full-vulkan
docker compose -f docker-compose.vulkan.yml --profile dri up -d --build
```

对应的 `docker run` 等效命令：

```bash
docker run -d --name astratts-vulkan \
  -p 5000:5000 \
  --device /dev/dri:/dev/dri \
  --group-add "${RENDER_GID}" \
  --group-add "${VIDEO_GID}" \
  -e ASTRATTS_ADMIN_API_KEY="<your-strong-key>" \
  -e ASTRATTS_VK_CACHE_DIR=/app/vk_cache \
  -v ./resources:/app/resources \
  -v ./config.yaml:/app/config.yaml \
  -v astratts_vk_cache:/app/vk_cache \
  astratts-server:vulkan
```

**3. NVIDIA GPU（NVIDIA Container Toolkit）**

请先在 Linux 宿主机安装 NVIDIA 驱动与 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。Vulkan 驱动加载需要 `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`：

```bash
export ASTRATTS_ADMIN_API_KEY="<your-strong-key>"
docker compose -f docker-compose.vulkan.yml --profile nvidia up -d --build
```

对应的 `docker run` 等效命令：

```bash
docker run -d --name astratts-vulkan-nvidia \
  -p 5000:5000 \
  --gpus all \
  -e ASTRATTS_ADMIN_API_KEY="<your-strong-key>" \
  -e ASTRATTS_VK_CACHE_DIR=/app/vk_cache \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  -v ./resources:/app/resources \
  -v ./config.yaml:/app/config.yaml \
  -v astratts_vk_cache:/app/vk_cache \
  astratts-server:vulkan
```

容器启动后，在浏览器访问 `http://localhost:5000`，在右上角 **「API Key」** 对话框中填入并保存启动时设置的 `ASTRATTS_ADMIN_API_KEY` 即可使用完整的 Web 控制面板（Docker 网桥转发流量在容器内属于非本机回环地址，未设置管理密钥时管理端点会返回 `403`）。Docker 健康状态可通过 `GET /healthz` 自动探测。`resources-minimal` 只包含 V1 模型，容器默认使用 `config.template.v1.yaml`（V1 引擎）；如需 V2/V5，请挂载完整 `resources` 并将 `config.yaml` 切换为 `config.template.yaml`（V2 引擎）。若单文件挂载宿主机 `config.yaml` 并希望通过 WebUI 保存配置，需确保该文件对容器内 UID 1654 可写（`sudo chown 1654:1654 ./config.yaml`）；如需临时文件原子替换写入，请改为挂载可写配置目录并设置环境变量 `ASTRATTS_CONFIG`（如 `/app/config/config.yaml`）。配置热重载、音色库管理以及模型转换脚本均已随镜像提供（容器内执行模型转换需使用 `full` / `full-vulkan` 镜像，V5 上游依赖见下文）。

### 3. 局域网访问 (跨设备使用)

如果你想在同一局域网下的其他手机或电脑上访问 Web 控制面板，请先配置管理密钥（设置环境变量 `ASTRATTS_ADMIN_API_KEY` 或在 `config.yaml` 中设置 `AdminApiKey`），再使用 ASP.NET 自带的命令行参数 `--urls` 监听所有网络接口（`AdminApiKey` 留空时，非本机回环或代理转发请求访问管理端点会返回 `403`）：

- **Windows (PowerShell)**:
  ```powershell
  $env:ASTRATTS_ADMIN_API_KEY="<your-strong-key>"
  .\astra-server.exe --urls "http://0.0.0.0:5000"
  ```
- **Linux / macOS**:
  ```bash
  ASTRATTS_ADMIN_API_KEY="<your-strong-key>" ./astra-server --urls "http://0.0.0.0:5000"
  ```

启动后，在其他设备的浏览器中输入这台电脑的局域网 IP 地址即可访问（例如 `http://192.168.1.100:5000`），并在页面右上角 **「API Key」** 对话框中填入相同的密钥。

### 4. 运行时环境变量参考

| 环境变量 | 说明 | 优先级与行为 |
| :--- | :--- | :--- |
| `ASTRATTS_ADMIN_API_KEY` | 管理端点 API Key（用于 WebUI 及 `/api/tts/*` 管理接口鉴权） | 非空（去除首尾空白）时在内存中覆盖 `config.yaml` 的 `AdminApiKey`，**不会持久化写回磁盘**。优先级：`ASTRATTS_ADMIN_API_KEY` > `config.yaml` 中的 `AdminApiKey` > 留空（仅允许本机直连回环地址，Docker 网桥/局域网/代理转发请求返回 HTTP 403）。 |
| `ASTRATTS_OPENAI_API_KEY` | OpenAI 兼容端点（`/v1/audio/speech`、`/v1/models`）API Key | 非空（去除首尾空白）时在内存中覆盖 `config.yaml` 的 `OpenAIApiKey`，**不会持久化写回磁盘**。优先级：`ASTRATTS_OPENAI_API_KEY` > `config.yaml` 中的 `OpenAIApiKey` > 回退 `TtsApiKey`（及启用管理端点时的 `AdminApiKey`） > 均留空时仅允许本机直连回环地址（Docker 网桥/局域网/代理转发请求返回 HTTP 403）。 |
| `ASTRATTS_CONFIG` | 指定配置文件路径（不存在时自动创建默认配置） | 优先级：CLI `-c` / `--config` > `ASTRATTS_CONFIG` > 当前工作目录 `./config.yaml` / `./config.json` > 程序目录 `<AppDir>/config.yaml` / `<AppDir>/config.json`。 |
| `ASTRATTS_PORT` | 回退监听端口（合法整数 `1-65535`，绑定为 `http://127.0.0.1:<port>`） | 优先级：CLI `--urls` > `ASPNETCORE_URLS`（注：Docker 镜像默认设置 `ASPNETCORE_URLS=http://+:5000`） > `ASTRATTS_PORT` > ASP.NET Core 默认值（`http://localhost:5000`）。 |
| `ASTRATTS_VK_CACHE_DIR` | Vulkan SPIR-V 管线着色器缓存目录 | 未设置时默认写入 `LocalApplicationData/AstraTTS/vk_cache`。`vulkan` / `full-vulkan` Docker 镜像默认设置为 `/app/vk_cache`（由 UID `1654` 拥有），建议挂载持久化卷以避免重启后冷编译。 |

---

## 📦 项目结构

- **AstraTTS.Core**: 核心 SDK，包含混合 G2P 引擎、RoBERTa/Hubert 特征提取器及高性能各版本推理引擎。
- **AstraTTS.CLI**: 命令行交互工具。Windows 下支持低延迟 WASAPI 播放；Linux 下通过管道适配 `aplay`/`paplay`/`pw-play` 等音频后端。
- **AstraTTS.Web**: 后端 Web 服务，集成全套 WebUI 管理功能，支持在 Linux 服务器 headless 部署。

---

## 🔧 引擎与模型支持

V2 引擎面向 GPT-SoVITS 原生模型，已支持 v2ProPlus 与 v5；默认配置模板 `config.template.yaml` 启用 V2（`DefaultAvatarId: default` → `resources/models_v2/default`）。旧 V1 引擎（ONNX Runtime）保留兼容，`resources-minimal` 发布包使用 `config.template.v1.yaml`。

| 特性 | V1 引擎 (兼容) | V2 引擎 (当前主路径) |
| :--- | :--- | :--- |
| **项目来源** | 基于 [Genie-TTS](https://github.com/High-Logic/Genie-TTS) | 基于 [GPT-SoVITS-Minimal](https://github.com/GPT-SoVITS-Devel/GPT-SoVITS_minimal_inference) + GPT-SoVITS 官方 v5 |
| **状态** | ✅ 稳定 | ✅ `v2ProPlus` / `v5` 已跑通并通过 ASR 内容验收 |
| **支持模型** | v2ProPlus 导出的 `vits.onnx`（模型克隆） | `v2ProPlus` / `v5turbo` / `v5dev`（safetensors） |
| **语种能力** | ✅ 中日混读 / 中英混读 | ✅ 中英（默认）、中英日（`Languages` 配置） |
| **采样参数** | ❌ 确定性生成 | ✅ TopK / Temp / NoiseScale；v5 另有 Euler 步数与 CFG |
| **流式能力** | ✅ | ✅ v2：按 token 分块；v5：窗口式（上游 `stream_v5_windows` 移植） |
| **并发能力** | ✅ Inference Pool | ✅ Inference Pool |

> v3 / v4 模型不在支持范围内：转换器会用 `cfm.estimator.d_embed.*` 签名区分并**明确拒绝**，
> 不会把 v4 误当 v5 导出。

### V2 引擎支持的具体模型

| 版本 | 输出采样率 | 模型目录必需文件 | 说明 |
| :--- | ---: | :--- | :--- |
| `v2ProPlus` | 32 kHz | `ssl.safetensors` `bert.safetensors`（或 shared BERT）`gpt_encoder.safetensors` `gpt_step.safetensors` `sovits.safetensors` `vq_encoder.safetensors` `sv_emb.npy` `config.json` | V2 引擎为纯托管 safetensors，无 ONNX Runtime |
| `v5turbo` | **48 kHz** | `ssl/bert/gpt_encoder/gpt_step/vq_encoder.safetensors` + `v5_frontend.safetensors` `cfm_cond.safetensors` `cfm_step.safetensors` `v5_encp.safetensors` `vocoder.safetensors` `config.json` | 推荐 4 步 / CFG 0；预训练零样本 |
| `v5dev` | **48 kHz** | 同 `v5turbo` | 推荐 32 步 / CFG 1.3（需官方权重） |

v5 复用 v2 的 GPT / BERT / HuBERT 子图（上游 v2→v5 只换 SoVITS + 声码器），但两点必须注意：

1. `vq_encoder` 必须从 **v5 checkpoint** 重新导出（量化器被重训过）；
2. v5 不需要也不应该存在 `sovits.safetensors`，引擎在 v5 模式下不会尝试加载它。

> V2 引擎加载 `DefaultAvatarId` 对应的单个 `resources/models_v2/{DefaultAvatarId}` 模型目录；同一模型目录下已支持按请求切换 `AvatarId` / `ReferenceId`（参考音频/文本）。按请求切换不同 `models_v2/<id>` 权重目录尚未实现（需切换 `DefaultAvatarId` 并重载）。

---

#### 📂 模型与资源目录

资源结构（1.1.x+ 版本）：

```text
resources/
├── models_v1/                   # V1 引擎模型 (扁平化)
│   └── {avatarId}/              # 核心 vits.onnx 存放处
├── models_v2/                   # V2 引擎模型（safetensors 原生）
│   ├── default/                 # v2ProPlus：ssl/bert/gpt_encoder/gpt_step/
│   │                            #   vq_encoder/sovits.safetensors + sv_emb.npy + config.json
│   └── v5opt/                   # v5：上述共享子图 + v5_frontend/cfm_cond/cfm_step/
│                                #   v5_encp/vocoder.safetensors + config.json
│                                #   转换器默认同时产出 ONNX（调试/兼容）与 safetensors
├── shared/                      # 基础库
│   ├── g2p/                     # 日语/中/英字典及模型
│   ├── v1_extra/                # 通用 Bert/Hubert 组件
├── avatars/                     # 角色音色库
│   └── {avatarId}/              # 参考音频目录
```

---

## 🔁 模型转换

有两种方式：**WebUI 的「模型转换」页**（支持 V1 / v2ProPlus / v5turbo / v5dev），或直接命令行。

> v5 导出需要 `transformers` / `librosa` / `soundfile` / `x_transformers` 等上游依赖；
> 整合包内置 Python runtime 包含 torch/onnx/numpy 并提供纯 Python safetensors 写入回退，
> 但 v5 导出仍需在页面的「Python 解释器」里指定完整 Python（页面会自动探测并提示缺哪些包），
> 或直接用命令行。v2ProPlus 转换可直接使用内置 runtime。

### WebUI 页面

1. 「转换目标」选需要转换的格式；
2. 按需填写 GPT 权重、SoVITS 权重、v5 额外的 48 kHz 声码器、目标音色 ID；
3. 可选填 Python 解释器（v2/v5）与 GPT-SoVITS 上游源码目录；
4. 点「开始转换」，转换日志实时流式输出；成功后可直接导入参考音频。

> V2/V5 模型转换后会自动调用 `tools/converter/native_safetensors.py` 生成全部 `.safetensors` 并校验产物；
> Web 转换成功后还会检查必需文件是否齐全。引擎选择由全局 `UseEngineV2` 决定（默认 true）。

### v2ProPlus

```powershell
python tools\converter\v2_converter.py `
  --gpt    <your_gpt.ckpt> `
  --sovits <your_sovits.pth> `
  --out    resources\models_v2\<avatarId>
```

> `--ref_audio` 参数已保留但当前未自动计算 `sv_emb.npy`；请将对应音色的 `sv_emb.npy` 放入模型目录，或从模板目录复制（`native_safetensors.py` 在缺失时会显式提示/复制模板 `sv_emb.npy`）。
> 如只需 ONNX（调试），可加 `--no_native`；跳过转换后校验可加 `--skip-verify`。
> 单独校验已有模型目录：
> `python tools/converter/verify_model_dir.py resources/models_v2/v5opt`（支持 `--json`）。

### v5turbo / v5dev

```powershell
# s2Gv5turbo.pth + vocoder.pth 需自行从上游 GPT-SoVITS 获取
python tools\converter\v2_converter.py `
  --sovits  s2Gv5turbo.pth `
  --vocoder vocoder.pth `
  --model_version v5turbo `
  --out     resources\models_v2\v5turbo
```

要点：

- `v2_converter.py` 是**唯一转换入口**：默认先导出 ONNX，再自动调用 `native_safetensors.py` 生成 V2 引擎所需的全部 `.safetensors`（`--no_native` 可只保留 ONNX）。省略 `--model_version` 时会自动探测 v5 checkpoint 并路由到 v5 导出器。
- `--templates` 默认自动探测 `resources/models_v2/default`（也支持从仓库根目录或任意目录调用）。
  v2/v5 都依赖其中的 `bert` / `ssl` / `gpt_encoder` / `gpt_step` 等共享子图，目录缺失会直接报错，
  不会静默产出一个无法加载的模型目录。
- 转换器从上游 GPT-SoVITS 的模块类实例化并导出，**缺失/多余权重即失败**，并内置
  ONNX Runtime ↔ PyTorch 数值门禁（子图逐元素对齐），任一不过即转换失败。
- v5 导出需要访问上游源码：`--upstream <GPT-SoVITS 仓库>`，或设置环境变量
  `GPT_SOVITS_UPSTREAM`，或把仓库放到 `%TEMP%/GPT-SoVITS-upstream`。
- `--precision {fp32,fp16-weights}`（默认 `fp16-weights`）：权重存 fp16、计算仍为 fp32，
  子图总体积 1527 MB → 797 MB。该模式要求运行时 `GraphOptimizationLevel >= 1`（默认即是）。
- 转换完成后按 `config.template.yaml` 在 `Avatars` 里添加对应音色，并把参考音频放进
  `resources/avatars/{avatarId}/references/`。

更多细节：[docs/MODEL_CONVERSION_V5.md](docs/MODEL_CONVERSION_V5.md)（v5）、
[docs/MODEL_CONVERSION.md](docs/MODEL_CONVERSION.md)（v2）。

---

## 🎛️ v5 采样与流式调参

| 位置 | 参数 | 说明 |
| :--- | :--- | :--- |
| `config.yaml` → `Inference` | `SampleSteps` / `CfgRate` | 全局默认，v1/v2 忽略 |
| Web `POST /api/tts/predict` | body `sampleSteps` / `cfgRate` | 单次覆盖 |
| Web `GET /api/tts/predict-stream` | query `sampleSteps` / `cfgRate` | 单次覆盖 |
| 模型 `config.json` → `v5` | `stream_core_frames` / `stream_lookahead_frames` / `stream_overlap_frames` / `stream_holdback_frames` | v5 流式窗口（默认 200/12/4/50 帧，等于上游默认值） |

- `SampleSteps` 合法值 `4 / 8 / 16 / 32`；`CfgRate` 合法范围 `[0, 2]`，非法值 Web API 返回 `400`。
- `v5turbo` 推荐 `4 / 0.0`；`v5dev` 推荐 `32 / 1.3`。`CfgRate > 1e-5` 时每步多跑一次
  负条件分支，耗时约翻倍。
- 流式窗口越小首音越快、上下文越短；约束是 `参考帧 + 核心窗口 + 前视 ≤ 1000` 帧。
  默认首块需要约 66 个语义 token（≈2 秒音频）才开始出声。

---

## ⚙️ 配置文件说明 (`config.yaml`)

新版本全面转向 YAML 格式。以下为核心配置项示例（完整说明见 `config.template.yaml`）：

```yaml
ResourcesDir: "resources"      # 资源位置
DefaultAvatarId: "default"     # 默认音色

# 性能配置
IntraOpNumThreads: 0           # 0 为自动线程数
InterOpNumThreads: 1           # 算子间并行

# 引擎与推理
UseEngineV2: true              # V2 引擎（纯托管 safetensors）；V1 请设 false
Speed: 1.0                     # 默认语速
StreamingMode: true            # 开启流式

# v5 采样参数（v1/v2 忽略）
Inference:
  SampleSteps: 4               # 合法值 4/8/16/32（turbo 4，dev 32）
  CfgRate: 0.0                 # [0, 2]（turbo 0.0，dev 1.3）

# 管理端点安全（可选）
EnableAdminEndpoints: true    # false 时禁用 /config、avatars 写、fs/*、converter/*
AdminApiKey: ""               # 非空时需 Authorization: Bearer <key> 或 X-Admin-Key: <key>
OpenAIApiKey: ""              # 非空时 /v1/* 需 Bearer / X-Api-Key / X-Admin-Key；留空回退 TtsApiKey（及启用时的 AdminApiKey），全空仅放行直连回环
# AllowedBrowseRoots:          # fs/browse 允许的根目录白名单（不配 = 不限制）
#   - "resources"
# ConverterPython: ""         # 自定义转换器 Python 解释器路径（需加入白名单）
# WebUI 顶栏「API Key」可保存 AdminApiKey（localStorage）并自动附加 X-Admin-Key。

# 生产 HTTP 安全加固（通过 AstraTTS.Web/appsettings.Production.json 或环境变量覆盖）：
# - AllowedHosts: 生产环境建议限制为实际域名（如 AllowedHosts="tts.example.com"），默认 "*"
# - Security__EnableApiDocs: 生产默认 false（关闭 /openapi 与 /scalar）；Development 模式默认开启
# - Kestrel__Limits__MaxRequestBodySize: 请求体上限字节数（默认 1048576 = 1 MiB，超限返回 413）
# - RateLimiting__Enabled / PermitLimit / WindowSeconds / QueueLimit: 合成端点按 IP 限流（默认 60 次/60 秒，超限返回 429；/healthz 与 /readyz 豁免）
# - 生产环境下未处理 HTTP 500 自动脱敏，仅在服务端日志保留完整堆栈

# 音色定义
Avatars:
- Id: default
  Name: "我的音色"
  # ModelId: "v5opt"          # 可选：显式指定 models_v2/<ModelId>；否则存在 models_v2/<Id> 时用 Id，否则回退 DefaultAvatarId
  References:
  - Id: normal
    AudioPath: "ref.wav"
    Language: "zh"             # 指定参考音频语种
```

---

## 🚀 开发者快速开始 (从源码构建)

### 运行环境
- .NET 10.0 SDK。
- **Windows**: 10/11 (x64/arm64)。
- **Linux**: 支持基于 x86_64 或 ARM64 的主流发行版（如 Ubuntu 22.04+, Arch Linux, WSL2）。
  - **Linux 依赖**: 需要安装 `dotnet-runtime-10.0`。
  - **Linux 播音**: CLI 模式下推荐安装 `alsa-utils` (`aplay`) 或 `pulseaudio` (`paplay`)。
- **macOS**: macOS 11 (Big Sur) 及以上，支持 Apple Silicon (arm64) 与 Intel (x64)。
  - **macOS 播音**: CLI 流式播放推荐 `brew install ffmpeg`（提供 `ffplay`）。系统自带 `afplay` 仅支持非流式播放。
  - V2 CPU 后端跨平台可用；Vulkan 需系统提供 Vulkan 驱动（未启用时自动使用 CPU）。

### 构建与发布
- **Windows**: 运行 `publish.ps1`。
- **Linux**: 运行 `publish-linux.sh`。
- **macOS**: 运行 `publish-mac.sh`（自动检测架构，可选传 `arm64` / `x64`）。
  - 生成 `.tar.gz` 整合包：`./pack-release.sh`
  - 生成 `.dmg` 安装包：`./pack-mac-dmg.sh`（需在 macOS 主机上执行）
- **GPU 加速（Vulkan）**：V2 引擎使用 `AstraTTS.Vulkan`，配置 `V2Accelerator: vulkan`（或 `auto`）并选择 `VulkanModules`；
  默认 `VulkanPrecision: f32` 通用着色器路径，`fp16/auto` 仅用于 V5 `cfm_step` 的 cooperative matrix 可选加速。
  无 Vulkan 设备或加载失败时按 `VulkanFallbackToCpu` 回退 CPU。旧 V1 引擎仍可选 DirectML 构建
  `dotnet build -c Release -p:OrtDirectML=true`（与 V2 无关）。

### 用 v5 模型跑通第一句

1. 按上文「模型转换」把 v5 产物导出到 `resources\models_v2\v5opt`（推荐目录名；或使用已有的 `v5opt`）。
2. 新建一个指向该模型的配置（以仓库根目录为工作目录）：

```yaml
# config.v5.yaml（在仓库根目录下运行）
ResourcesDir: "resources"
UseEngineV2: true
DefaultAvatarId: "v5opt"

Avatars:
  - Id: "v5opt"
    Name: "V5 Turbo"
    UseEngineV2: true
    DefaultReferenceId: "normal"
    References:
      - Id: "normal"
        AudioPath: "normal.wav"            # → resources/avatars/v5opt/references/normal.wav
        Text: "良宵方始，不必心急。"          # 参考音频的文本，必须与音频内容一致
        Language: "zh"
```

> `AudioPath` 写相对于 `resources/avatars/{avatarId}/references/` 的文件名；
> `Text` 是参考音频的**逐字文本**，G2P 会用它在参考音频上算 prompt 音素，写错会直接影响音质。

3. 把参考音频（建议 3~10 秒）放到 `resources/avatars/v5opt/references/normal.wav`，然后：

```powershell
# 整句合成 → 48 kHz WAV
dotnet run --project AstraTTS.CLI -c Debug -- -c config.v5.yaml -o test_outputs\v5.wav --debug -- "今天天气很不错。"

# 窗口式流式（-s）
dotnet run --project AstraTTS.CLI -c Debug -- -c config.v5.yaml -o test_outputs\v5_stream.wav --debug -s -- "今天天气很不错。"
```

> 首次运行会加载原生 safetensors 权重并做 warmup；V5 全 native / Vulkan 路径的实测
> RTF、首块延迟与 ASR CER 见 [docs/PERFORMANCE_V2.md](docs/PERFORMANCE_V2.md) 与
> [docs/VULKAN_BACKEND.md](docs/VULKAN_BACKEND.md)。
> 流式写文件可用 `--stream-file test_outputs\v5_stream.wav`（不播放）；
> `--bench` 输出分阶段耗时，`--json` / `--bench-json` 可输出机器可读结果。

## ⌨️ CLI 常用参数

```powershell
# 位置参数即文本；-c 配置，-O 输出路径
astra-cli -c config.yaml -O out.wav -- "今天天气很不错。"

# 指定音色/参考与采样参数
astra-cli -c config.yaml --avatar default --ref normal --speed 1.1 --top-k 15 --temperature 1.0 -- "你好"

# 流式写文件（不播放）与分阶段性能测试
astra-cli -c config.yaml --stream-file out_stream.wav -- "你好"
astra-cli -c config.yaml --bench 3 -- "你好"
astra-cli -c config.yaml --bench 3 --json -- "你好"          # stdout 纯 JSON
astra-cli -c config.yaml --bench 3 --bench-json bench.json -- "你好"
```

- 支持 `--avatar`、`--ref`、`--speed`（0.5–2.0）、`--noise`（0–2）、`--temperature`（(0,2]）、
  `--top-k`（1–50）、`--chunk-size`（1–256）、`--sample-steps`（4/8/16/32）、`--cfg`（0–2），
  均支持 `--flag value` 与 `--flag=value`。
- 成功/help/交互 `/exit` 退出码 0；参数错误、配置/初始化失败、合成失败返回 1。

## 🌐 服务端接口（节选）

- 健康/就绪：`GET /healthz`、`GET /readyz`
- 模型目录：`GET /api/tts/models`、`GET /api/tts/models/{id}`、`GET /api/tts/models/current`、
  `POST /api/tts/models/{id}/verify`（管理员）
- OpenAI 兼容：`POST /v1/audio/speech`、`GET /v1/models`（支持 `OpenAIApiKey`，见 `docs/OPENAI_AUDIO_API.md`）
- 批量合成：`POST /api/tts/batch`（最多 32 项/20000 字，单项错误隔离，返回每项 WAV base64；
  配合 `PoolCapacity: 4` 与 `GptStepBatchSize`/`CfmStepBatchSize` 提高 QPS；
  `VulkanPrecision: fp16` 可进一步提升 GPU 吞吐）；流式 NDJSON 返回使用
  `POST /api/tts/batch/stream` 或 `/api/tts/batch?stream=true`（详见 `docs/BATCH_API.md`）
- 同一服务可按音色路由不同模型目录（`Avatar.ModelId` 或 `models_v2/<avatarId>`），默认模型启动加载，其余首次请求惰性加载。

## 📚 文档索引

| 文档 | 内容 |
| :--- | :--- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 当前架构：V2 原生 safetensors/Vulkan、前端、流式与生命周期 |
| [docs/PERFORMANCE_V2.md](docs/PERFORMANCE_V2.md) | V2 引擎性能优化：CPU/Vulkan、流式、长文本与 ORT 对比 |
| [docs/MODEL_SPECIFICATION.md](docs/MODEL_SPECIFICATION.md) | V2 模型张量规范契约 |
| [docs/MODEL_CONVERSION.md](docs/MODEL_CONVERSION.md) | V2 / v2ProPlus 转换指南 |
| [docs/MODEL_CONVERSION_V5.md](docs/MODEL_CONVERSION_V5.md) | v5 转换指南（张量契约、fp16、流式、验收） |
| [docs/V5_REAL_MODEL_INTEGRATION.md](docs/V5_REAL_MODEL_INTEGRATION.md) | v5 真实模型接入报告（含可复现命令） |
| [docs/GSV_V5_NATIVE_ONNX_RESEARCH.md](docs/GSV_V5_NATIVE_ONNX_RESEARCH.md) | v5 原生 ONNX 演进预研（历史记录） |
| [docs/VULKAN_BACKEND.md](docs/VULKAN_BACKEND.md) | Vulkan GPU 后端（M0–M8：模块、性能、验证） |
| [docs/ENGINEERING.md](docs/ENGINEERING.md) | 工程化状态：SDK/池生命周期、资源引用计数、Web/安全、CLI、模型校验、转换器与测试 |
| [docs/OPENAI_AUDIO_API.md](docs/OPENAI_AUDIO_API.md) | OpenAI Audio 兼容端点（/v1/audio/speech、/v1/models） |
| [docs/BATCH_API.md](docs/BATCH_API.md) | Batch 合成 API（JSON 批量、NDJSON 流式返回、SDK 与性能建议） |
| [docs/G2P.md](docs/G2P.md) | G2P 前端链路、文本正规化修复、多音字/Seed-TTS-Eval 改进方案 |
| [docs/BATCH_INFERENCE_RESEARCH.md](docs/BATCH_INFERENCE_RESEARCH.md) | Batch 推理设计研究（请求级调度、CFG B=2、gpt_step continuous batching、分阶段规划） |
| [docs/MAC_COMPATIBILITY_CHANGES.md](docs/MAC_COMPATIBILITY_CHANGES.md) | macOS 兼容性改造记录（v1.2.2 历史） |
| [docs/MACOS_CI.md](docs/MACOS_CI.md) | V2Engine macOS/ARM64 可移植回退、Vulkan loader 兼容与 GitHub Actions CI 验证 |

## 📄 许可证
MIT License

## 🙏 致谢
- [Genie-TTS](https://github.com/High-Logic/Genie-TTS) - V1 推理引擎核心架构参考。
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) - V2 引擎算法来源。
- [GPT-SoVITS Minimal Inference](https://github.com/GPT-SoVITS-Devel/GPT-SoVITS_minimal_inference) - V2 C# 推理实现参考。
- [ONNX Runtime](https://onnxruntime.ai/) - V1 兼容引擎的推理后端（V2 已移除 ORT 依赖）。
- [NAudio](https://github.com/naudio/NAudio) - .NET 音频处理。
- [wasapi_relink](https://github.com/Litttlefish/wasapi_relink) - WASAPI 低延迟优化辅助组件。
- [BreakingBad (AI-Hobbyist)](https://www.ai-hobbyist.com/thread-1143-1-1.html) - 整合包内置默认模型来源。

## 💕 贡献者
<a href="https://github.com/Domination888"> 
<img src="https://avatars.githubusercontent.com/u/191233038?s=64&v=4" alt="Domination888">
</a>

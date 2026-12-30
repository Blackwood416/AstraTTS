# AstraTTS

<p align="center">
  <img src="images/banner.svg" alt="AstraTTS Banner" width="400">
</p>

<p align="center">
  <strong>🎙️ High-Performance Cross-Platform TTS (Text-to-Speech) Engine</strong>
</p>

<p align="center">
  A high-performance cross-platform speech synthesis solution based on .NET 10 with native safetensors / Vulkan (V2 has no ONNX Runtime dependency; V1 remains compatible).
</p>

<p align="center">
  English | <a href="./README.md">中文</a>
</p>

<p align="center">
  <a href="https://jq.qq.com/?_wv=1027&k=yvN60wYc"><img src="https://img.shields.io/badge/QQ%E7%BE%A4-1083409411-blue?style=flat-square&logo=qq"></a>
</p>

> [!IMPORTANT]
> **Important Notice**: Due to the large size of core models and high Git LFS overhead, this project has **stopped using Git LFS**. Core resources (`resources-minimal`) have been moved to [GitHub Releases](https://github.com/Blackwood416/AstraTTS/releases) for independent hosting. **Users building from source or using Docker must manually download the resource package and extract it to the project root directory.**

---

## 📢 New Version v1.3.0 Released!

AstraTTS v1.3.0 is the first release after the V2 engine removed ONNX Runtime, and the first with a Vulkan GPU backend, native batching, and full native streaming.

### ✨ Features & Performance
- 🧩 **V2 fully de-ONNX**: all 10 V5 subgraphs and all 6 v2ProPlus subgraphs run on pure managed
  `.safetensors` inference (`AstraTTS.Inference`); the V2 engine has removed its ONNX Runtime path, while V1 keeps ONNX Runtime for compatibility.
- ⚡ **Vulkan GPU backend (`AstraTTS.Vulkan`)**: generic F32 shader path by default for V5
  `cfm_step`/`cfm_cond`/`vocoder`/`v5_encp`/`gpt_encoder` and v2ProPlus `sovits`; cooperative-matrix FP16 is opt-in.
- 🚀 **Batching & streaming**: V5 gpt_step / CFM ragged batching, route-grouped and length-bucketed dispatch; V5 windowed streaming (port of upstream `stream_v5_windows`) and incremental native SoVITS streaming for v2ProPlus; 1024-slot GPT KV cache for long text.
- 🛠️ **Engineering**: per-request avatar/reference switching, SDK/pool lifecycle, OpenAI Audio-compatible endpoints
  (`/v1/audio/speech` native formats + SSE, `/v1/models`, `/v1/models/{model}`), model catalog verification and WebUI converter,
  admin endpoint protection, streaming session management, G2P normalization improvements, and strict converter verification/INT8 custom GPT support.
- 📄 See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PERFORMANCE_V2.md](docs/PERFORMANCE_V2.md),
  [docs/VULKAN_BACKEND.md](docs/VULKAN_BACKEND.md), [docs/ENGINEERING.md](docs/ENGINEERING.md), [docs/BATCH_API.md](docs/BATCH_API.md).

### ⚠️ Behavior & Compatibility Changes
- Native `/api/tts/*` endpoints now enforce API-key authentication by default: non-loopback/proxy requests without a key return 403; configuring `OpenAIApiKey` also requires a key for all native endpoints.
- OpenAI `/v1/*` endpoints now enforce the same fail-closed posture: when `OpenAIApiKey` is empty, authentication falls back to `TtsApiKey` (and `AdminApiKey` when admin endpoints are enabled); with all keys empty only direct loopback requests are allowed, and non-loopback/proxy/Docker-bridge requests return 403.
- `Avatar.ModelId` and reference audio paths are confined to configured model/avatar directories; external absolute paths are rejected and invalid resource IDs return 400.
- OpenAI `/v1/audio/speech` now streams responses: `X-Audio-Duration` is removed, `X-Synthesis-Time` reports first-chunk latency, and streaming WAV uses unknown-length (`0xFFFFFFFF`) headers.
- Defaults now enable `SentencePauseMs=200` / `BoundaryFadeMs=10` (set to 0 to disable); V1 streaming no longer appends an extra 200ms tail on the final sentence.
- Re-converting older V5 model directories without the new parity/verification metadata requires `--no-strict` (or re-verification before publishing).
- Historical release notes are available in GitHub Releases.

---

## v1.2.2 Historical Release

Added macOS support, from [#3](https://github.com/Blackwood416/AstraTTS/pull/3); thanks to [Domination888](https://github.com/Domination888) for the PR.

## v1.2.1 Changelog

AstraTTS v1.2.1 brings comprehensive deployment optimizations and experience upgrades, particularly for Linux and containerized environments.

### ✨ New Features & Improvements
- 🐳 **Native Docker Support** - Includes a streamlined Dockerfile for deployment, built on `.NET 10 (Ubuntu Noble)` and a native Python environment. Extremely fast and easy zero-config startup setup. Dependencies like `apt` and `pip` are pre-configured to use Tsinghua mirrors by default for network acceleration in mainland China.
- 🔄 **WebUI Quick Reset** - The Web management dashboard now features a one-click reset option, making it convenient for users to initialize or restore disorganized global configurations, optimizing the debugging experience.
- 🐧 **Linux Audio Adaptation** - The audio playback component in the CLI for Linux environments now features intelligent silent fallback handling (`pw-play` -> `paplay` -> `aplay`), significantly improving compatibility across different distributions.
- 🚀 **Full v2ProPlus & Concurrency Support** - Continues to maintain and optimize parallel loading capabilities and concurrent synthesis processing for models based on the GPT-SoVITS V2ProPlus architecture.

---

## ✨ Features

- 🚀 **High-Performance Inference** - V2 uses pure managed AVX2/FMA kernels and optional Vulkan compute shaders; V1 keeps ONNX Runtime compatibility.
- ⚖️ **High Concurrency Support** - Built-in inference pool design allows simultaneous processing of multiple synthesis requests, fully utilizing multi-core CPU resources.
- 🎵 **Streaming Output** - Millisecond-level first-chunk latency, supporting "play-while-synthesizing" to say goodbye to stuttering.
- 🎚️ **48 kHz High Fidelity (v5)** - The V2 engine supports GPT-SoVITS v5 conditional flow matching (CFM) models with 48 kHz output, windowed streaming synthesis and native safetensors inference.
- 🎭 **Visual Management** - Powerful WebUI dashboard covering voice bank management, model conversion, and parameter tuning.

<table>
  <tr>
    <td align="center">
      <img src="images/webui_light_theme.png" width="300" alt="WebUI Light Theme" /><br/>
      <b>Synthesis Lab(Light Theme)</b>
    </td>
    <td align="center">
      <img src="images/voice_manager_light_theme.png" width="300" alt="Voice Manager Light Theme" /><br/>
      <b>Voice Manager(Light Theme)</b>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="images/webui_dark_theme.png" width="300" alt="WebUI Dark Theme" /><br/>
      <b>Control Center(Dark Theme)</b>
    </td>
    <td align="center">
      <img src="images/model_converter_dark_theme.png" width="300" alt="Model Converter Dark Theme" /><br/>
      <b>Model Converter(Dark Theme)</b>
    </td>
  </tr>
</table>

- 🐧 **Multi-Platform Support** - Native support for Windows 10/11, with full compatibility achieved for Linux (such as Ubuntu, Arch, WSL) and macOS (Apple Silicon / Intel).
- 🌐 **Multi-Language Support** - Robust support for ZH-EN and ZH-JA bilingual mixing (trilingual mixing is still in development).
- 🔄 **Hot Reload** - Configuration changes can take effect immediately while the service is running.

---

## 📦 Installation and Deployment Guide

### 1. Portable Package Quick Start (Windows / Linux / macOS)
For users in mainland China, it is highly recommended to download the fully integrated environment packages (containing all runtime environments and default models) via **Quark Drive**.
- **Download Link**: [https://pan.quark.cn/s/416fa9f65f3b](https://pan.quark.cn/s/416fa9f65f3b)
- **Access Code**: `y8Wx`

#### For Windows Users (`-win-x64.zip`):
1. **Download and Extract** the integration package.
2. **Start Web Dashboard**: Run `astra-server.exe`.
3. **Access Interface**: Open `http://localhost:5000` in your browser.
   - Use the "Converter" tab to import your SoVITS models.
   - Use the "Avatars" tab to upload reference audios and tune parameters.
4. **CLI Single Playback**: Run `astra-cli.exe` for local low-latency reading.

#### For Linux Users (`-linux-x64.tar.gz`):
1. **Download and Directly Extract**: `tar -xzvf AstraTTS-v*-linux-x64.tar.gz`
2. **Initialize Converter Environment**: 
   - Because the Linux environment does not embed the hundreds of MBs required for the Python build environment, you need to manually initialize the dependencies.
   - Run in the extracted root directory: `./init-env.sh` (this script will automatically set up the required lightweight virtual environment under `tools/converter/.venv`).
3. **Start the Engine**:
   - Web service: `./astra-server` and visit `http://localhost:5000` in your browser.
   - For local CLI testing, run `./astra-cli "Testing"` (positional argument is the text).

#### For macOS Users (`-macOS-arm64.dmg` / `-macOS-x64.dmg` or `.tar.gz`):

Supports Apple Silicon (M1/M2/M3/M4) and Intel Macs; both V1 and V2 CPU inference are available (V2 Vulkan needs a system Vulkan driver and falls back to CPU otherwise).

**Method A: DMG Installer (Recommended)**
1. **Download** the `AstraTTS-v*-macOS-arm64.dmg` (Apple Silicon) or `-macOS-x64.dmg` (Intel) corresponding to your Mac architecture.
2. **Double-click to mount** the DMG, and drag `AstraTTS.app` into `Applications`.
3. **First-time startup**: Right-click `AstraTTS.app` in `Applications` → "Open" to bypass Gatekeeper (only required for the first run). The Web control panel will automatically open in your browser.
4. **Optional**: Install `ffmpeg` for low-latency streaming playback: `brew install ffmpeg`.

**Method B: tar.gz Portable Package**
1. **Download and Extract**: `tar -xzvf AstraTTS-v*-macOS-arm64.tar.gz`
2. **Clear Quarantine**: `xattr -dr com.apple.quarantine .`
3. **Initialize Converter Environment (Optional)**: `./init-env-mac.sh` (automatically detects/installs ffmpeg and sets up a Python virtual environment).
4. **Start the Engine**:
   - Web Service: `./astra-server`, and visit `http://localhost:5000` in your browser.
   - CLI Experience: `./astra-cli "Hello World"`.

> Note: V2 CPU inference is cross-platform; Vulkan acceleration requires a system Vulkan driver and falls back to CPU when unavailable.

### 2. Docker Deployment (Recommended for Servers)
The project includes a multi-stage `Dockerfile` with four runtime targets:
- **`slim` (default)**: Built on `.NET 10` runtime with `ffmpeg` (for OpenAI `/v1/audio/speech` default MP3 output) and `curl` (for the built-in `/healthz` `HEALTHCHECK`), without Python/PyTorch or GPU drivers. Compact and recommended for CPU-only production serving.
- **`full` (optional, `--target full`)**: Extends `slim` with `python3` and `/opt/venv` converter dependencies (CPU `torch` plus the V5 packages `x_transformers`, `loguru`, `rotary_embedding_torch`, `einx`, `frozendict`, and `torch_einops_utils`) for running the WebUI model converter inside a CPU container; V5 export still requires mounting the upstream GPT-SoVITS source directory.
- **`vulkan` (optional, `--target vulkan`)**: Extends `slim` with `libvulkan1` and `mesa-vulkan-drivers`, pre-creates a UID `1654`-writable `/app/vk_cache` shader cache directory, and sets `ASTRATTS_VK_CACHE_DIR=/app/vk_cache` for Intel, AMD, and NVIDIA Vulkan GPU inference on Linux hosts.
- **`full-vulkan` (optional, `--target full-vulkan`)**: Combines `vulkan` with `python3`, `/opt/venv`, and the V5 converter dependencies above for hosts that need both Vulkan GPU serving and in-container WebUI model conversion.

The container runs as the **non-root `app` user (UID `1654`)** and does not bake model weights into the image; mount your host model directory via `-v` at runtime:

- **Resource Acquisition**: Due to the large size of core models, they are no longer hosted via Git LFS. Download `resources-minimal.zip` from [GitHub Releases](https://github.com/Blackwood416/AstraTTS/releases), extract it, and mount it to `/app/resources`.

```bash
# 1. Clone the repository
git clone https://github.com/Blackwood416/AstraTTS.git
cd AstraTTS

# 2. Prepare model resources (download and extract into ./resources-minimal)
wget https://github.com/Blackwood416/AstraTTS/releases/latest/download/resources-minimal.zip
unzip resources-minimal.zip
rm resources-minimal.zip

# 3. Build the Docker image (defaults to the slim target; builds cleanly without pre-downloading resources-minimal)
docker build -t astratts-server:latest .

# To include Python and /opt/venv for in-container WebUI model conversion, build the full target:
# docker build --target full -t astratts-server:full .

# For Vulkan GPU acceleration on Linux hosts (slim serving or full converter + Vulkan):
# docker build --target vulkan -t astratts-server:vulkan .
# docker build --target full-vulkan -t astratts-server:full-vulkan .

# 4. Set host directory permissions and run the container
# The container runs as UID 1654 (app user):
# - If you need WebUI writes (uploading reference audio, managing avatars, converting models), grant UID 1654 ownership:
sudo chown -R 1654:1654 ./resources-minimal
docker run -d --name astratts \
  -p 5000:5000 \
  -e ASTRATTS_ADMIN_API_KEY=<your-strong-key> \
  -v ./resources-minimal:/app/resources \
  astratts-server:latest

# For read-only inference (no WebUI writes to the resources folder), mount with :ro instead of changing ownership:
# docker run -d --name astratts -p 5000:5000 -e ASTRATTS_ADMIN_API_KEY=<your-strong-key> -v ./resources-minimal:/app/resources:ro astratts-server:latest
# For a full V2/V5 resources directory, replace ./resources-minimal with ./resources and mount your config.yaml.
# If you bind-mount a single config.yaml and want WebUI edits to persist, grant UID 1654 write access (e.g. sudo chown 1654:1654 ./config.yaml).
# For atomic temp-file config saves in Docker, mount a UID 1654-writable config directory and set ASTRATTS_CONFIG (e.g. -e ASTRATTS_CONFIG=/app/config/config.yaml).
```

#### Optional Mainland China Mirror Overrides
By default, `Dockerfile` uses official upstream registries (`mcr.microsoft.com`, Ubuntu, PyPI, and PyTorch CPU wheels). Operators in mainland China can pass mirror build arguments without editing `Dockerfile`:

```bash
docker build \
  --build-arg REGISTRY=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/mcr.microsoft.com \
  --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
  -t astratts-server:latest .

# When building the full target, also override PyPI and PyTorch CPU wheel indexes:
docker build --target full \
  --build-arg REGISTRY=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/mcr.microsoft.com \
  --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
  --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  --build-arg PYTORCH_WHEEL_INDEX=https://mirrors.aliyun.com/pytorch-wheels/cpu \
  -t astratts-server:full .

# Mirror overrides also apply to the vulkan and full-vulkan targets:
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

#### Vulkan GPU Deployment (Linux Hosts)
A ready-to-run Compose template is provided in `docker-compose.vulkan.yml` for both Intel/AMD (`/dev/dri` passthrough) and NVIDIA (NVIDIA Container Toolkit) Linux hosts. It mounts a persistent named volume (`astratts_vk_cache:/app/vk_cache`) so compiled SPIR-V pipeline caches survive container restarts without cold recompilation.

> Note: GPU passthrough applies to Linux server hosts only (Windows and macOS Docker Desktop GPU passthrough are out of scope). Proprietary NVIDIA user-space drivers are intentionally not bundled in the image; the NVIDIA Container Toolkit injects matching host driver ICDs at runtime. If no GPU device is passed through, the `vulkan` image still starts cleanly and falls back to CPU according to `VulkanFallbackToCpu`. Note that `mesa-vulkan-drivers` includes the `lavapipe` software Vulkan ICD: keep `VulkanDeviceIndex: -1` for automatic hardware GPU selection; an explicit index such as `0` may select the software device on GPU-less hosts. Check the startup log `[V2] Vulkan 运行时已创建：<name>` to confirm the active device.

**1. Configure Vulkan in `config.yaml`**

Copy `config.template.yaml` to `./config.yaml` (run `sudo chown 1654:1654 ./config.yaml` if you want WebUI config edits to persist) and enable Vulkan:

```yaml
V2Accelerator: vulkan            # auto (use Vulkan when available, else CPU) | vulkan
VulkanDeviceIndex: -1            # -1 = auto-select discrete GPU; 0 = first device
VulkanModules: [cfm, cfm_cond, vocoder, encp, gpt_encoder, sovits]
VulkanFallbackToCpu: true        # fall back to CPU when no GPU is passed or init fails
VulkanPrecision: f32             # f32 | fp16 | auto (uses fp16 for cfm_step when supported)
```

**2. Intel / AMD GPUs (`/dev/dri` + UID 1654 Group Permissions)**

Because the container runs as non-root user `app` (UID `1654`), it needs the host `render` and `video` group IDs to open `/dev/dri/renderD*`. Discover your host GIDs and start the `dri` profile:

```bash
# Discover host render and video GIDs (or check stat -c '%g' /dev/dri/renderD128)
export RENDER_GID="$(getent group render | cut -d: -f3)"
export VIDEO_GID="$(getent group video | cut -d: -f3)"
export ASTRATTS_ADMIN_API_KEY="<your-strong-key>"

# Start with Compose (set ASTRATTS_DOCKER_TARGET=full-vulkan if you also need converter deps)
docker compose -f docker-compose.vulkan.yml --profile dri up -d --build
```

Equivalent `docker run` command:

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

**3. NVIDIA GPUs (NVIDIA Container Toolkit)**

Install the host NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) first. Vulkan ICD injection requires `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`:

```bash
export ASTRATTS_ADMIN_API_KEY="<your-strong-key>"
docker compose -f docker-compose.vulkan.yml --profile nvidia up -d --build
```

Equivalent `docker run` command:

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

After the container starts, open `http://localhost:5000` in your browser and enter the same `ASTRATTS_ADMIN_API_KEY` value in the WebUI top-right **API Key** dialog to use the full Web management dashboard (traffic routed through Docker bridge networking arrives from a non-loopback address inside the container, so admin endpoints return HTTP `403` when no admin key is configured). Docker health status is probed automatically via `GET /healthz`. `resources-minimal` contains V1 models only and the container defaults to `config.template.v1.yaml` (V1 engine); for V2/V5, mount your full `resources` directory and switch `config.yaml` to `config.template.yaml`. If you bind-mount a single `config.yaml` file and want WebUI config edits to persist, ensure UID 1654 has write access (`sudo chown 1654:1654 ./config.yaml`); operators who want atomic temp-file saves in Docker can mount a writable config directory and point `ASTRATTS_CONFIG` to it (for example `-e ASTRATTS_CONFIG=/app/config/config.yaml`). Config hot-reloading and voice bank management work in both images, while in-container model conversion requires the `full` or `full-vulkan` target.

### 3. LAN Access (Cross-Device Usage)

If you want to access the Web dashboard from other phones or computers on the same local network, configure an admin key first (via `ASTRATTS_ADMIN_API_KEY` or `AdminApiKey` in `config.yaml`), then use ASP.NET's built-in `--urls` argument to bind all network interfaces (when `AdminApiKey` is empty, non-loopback or proxy-forwarded requests to admin endpoints return HTTP `403`):

- **Windows (PowerShell)**:
  ```powershell
  $env:ASTRATTS_ADMIN_API_KEY="<your-strong-key>"
  .\astra-server.exe --urls "http://0.0.0.0:5000"
  ```
- **Linux / macOS**:
  ```bash
  ASTRATTS_ADMIN_API_KEY="<your-strong-key>" ./astra-server --urls "http://0.0.0.0:5000"
  ```

After starting, open this computer's LAN IP address in the browser on another device (for example, `http://192.168.1.100:5000`) and enter the same key in the top-right **API Key** dialog.

### 4. Runtime Environment Variables

| Variable | Description | Precedence & Behavior |
| :--- | :--- | :--- |
| `ASTRATTS_ADMIN_API_KEY` | Admin endpoint API key (used by WebUI and `/api/tts/*` admin endpoints) | When non-empty (trimmed), overrides `AdminApiKey` from `config.yaml` in memory **without persisting secrets to disk**. Precedence: `ASTRATTS_ADMIN_API_KEY` > `config.yaml` `AdminApiKey` > empty (direct loopback only; Docker bridge, LAN, and proxy-forwarded requests receive HTTP 403). |
| `ASTRATTS_OPENAI_API_KEY` | API key for OpenAI-compatible endpoints (`/v1/audio/speech`, `/v1/models`) | When non-empty (trimmed), overrides `OpenAIApiKey` from `config.yaml` in memory **without persisting secrets to disk**. Precedence: `ASTRATTS_OPENAI_API_KEY` > `config.yaml` `OpenAIApiKey` > fallback to `TtsApiKey` (and `AdminApiKey` when `EnableAdminEndpoints=true`) > empty (direct loopback only; Docker bridge, LAN, and proxy-forwarded requests receive HTTP 403). |
| `ASTRATTS_CONFIG` | Path to the configuration file (auto-created with defaults if missing) | Precedence: CLI `-c` / `--config` > `ASTRATTS_CONFIG` > `./config.yaml` / `./config.json` (current working directory) > `<AppDir>/config.yaml` / `<AppDir>/config.json`. |
| `ASTRATTS_PORT` | Fallback loopback port (integer `1-65535`, binds `http://127.0.0.1:<port>`) | Precedence: CLI `--urls` > `ASPNETCORE_URLS` (note: the Docker image sets `ASPNETCORE_URLS=http://+:5000`) > `ASTRATTS_PORT` > ASP.NET Core default (`http://localhost:5000`). |
| `ASTRATTS_VK_CACHE_DIR` | Directory for persistent Vulkan SPIR-V pipeline caches | Defaults to `LocalApplicationData/AstraTTS/vk_cache` when unset. The `vulkan` and `full-vulkan` Docker images default this to `/app/vk_cache` (owned by UID `1654`); mount a persistent volume there to avoid cold shader recompilation across restarts. |

---

## 📦 Project Structure

- **AstraTTS.Core**: Core SDK, containing the hybrid G2P engine, RoBERTa/Hubert feature extractors, and high-performance inference engines for various versions.
- **AstraTTS.CLI**: Command-line interactive tool. Supports low-latency WASAPI playback on Windows; piped adaptation for `aplay`/`paplay`/`pw-play` audio backends on Linux.
- **AstraTTS.Web**: Backend Web service, integrating the full suite of WebUI management functions, supporting headless deployment on Linux servers.

---

## 🔧 Engines & Model Support

AstraTTS uses the **V1 Engine (Recommended)** by default; the V2 engine targets native
GPT-SoVITS models and already supports v2ProPlus and v5.

| Feature | V1 Engine (Recommended) | V2 Engine |
| :--- | :--- | :--- |
| **Origin** | Based on [Genie-TTS](https://github.com/High-Logic/Genie-TTS) | Based on [GPT-SoVITS-Minimal](https://github.com/GPT-SoVITS-Devel/GPT-SoVITS_minimal_inference) + upstream GPT-SoVITS v5 |
| **Status** | ✅ Stable | ✅ `v2ProPlus` / `v5` verified end-to-end with ASR content checks |
| **Models** | `vits.onnx` exported from v2ProPlus (voice cloning) | `v2ProPlus` / `v5turbo` / `v5dev` |
| **Languages** | ✅ ZH-JA mix / ZH-EN mix | ✅ ZH-EN (default), ZH-EN-JA (via `Languages`) |
| **Sampling** | ❌ Deterministic | ✅ TopK / Temp / NoiseScale; v5 additionally exposes Euler steps and CFG |
| **Streaming** | ✅ | ✅ v2: token chunks; v5: windowed (port of upstream `stream_v5_windows`) |
| **Concurrency** | ✅ Inference Pool | ✅ Inference Pool |

> v3 / v4 models are out of scope: the converter distinguishes them via the
> `cfm.estimator.d_embed.*` signature and **rejects them explicitly** instead of
> silently exporting a v4 checkpoint as v5.

### Models supported by the V2 engine

| Version | Output rate | Required files in the model directory | Notes |
| :--- | ---: | :--- | :--- |
| `v2ProPlus` | 32 kHz | `ssl/bert/gpt_encoder/gpt_step/vq_encoder/sovits.safetensors` + `sv_emb.npy` + `config.json` | Pure managed safetensors (no ONNX Runtime) |
| `v5turbo` / `v5opt` | **48 kHz** | `ssl/bert/gpt_encoder/gpt_step/vq_encoder.safetensors` + `v5_frontend/cfm_cond/cfm_step/v5_encp/vocoder.safetensors` + `config.json` | Recommend 4 steps / CFG 0; zero-shot pretrained |
| `v5dev` | **48 kHz** | Same as `v5turbo` | Recommend 32 steps / CFG 1.3 (needs official weights) |

v5 reuses the v2 GPT / BERT / HuBERT subgraphs (upstream v2→v5 only swaps SoVITS + vocoder),
but note two things:

1. `vq_encoder.onnx` **must be re-exported from the v5 checkpoint** (the quantizer was retrained);
2. a v5 model directory must not contain `sovits.onnx`, and the engine never tries to load it in v5 mode.

---

#### 📂 Model and Resource Directories

Resource structure (v1.1.x+):

```text
resources/
├── models_v1/                   # V1 Engine Models (Flattened)
│   └── {avatarId}/              # Core vits.onnx location
├── models_v2/                   # V2 Engine Models
│   ├── {avatarId}/              # v2ProPlus: sovits.onnx, etc.
│   └── v5opt/                   # v5: native safetensors (frontend/cfm_cond/cfm_step/encp/vocoder)
│                                #     plus shared GPT/BERT/HuBERT and config.json
├── shared/                      # Base Resources
│   ├── g2p/                     # JA/ZH/EN dictionaries & models
│   ├── v1_extra/                # Common Bert/Hubert components
├── avatars/                     # Voice Library
│   └── {avatarId}/              # Reference audio directory
```

---

## 🔁 Model Conversion

Two ways: the **WebUI "Converter" page** (supports V1 / v2ProPlus / v5turbo / v5dev) or the CLI.

> v5 export needs upstream dependencies (`transformers` / `librosa` / `soundfile` /
> `x_transformers`), while the Python runtime bundled in the portable package only ships
> torch/onnx. Use the "Python interpreter" field on the page to point at a full Python
> (the page probes it and lists missing packages), or just use the CLI.

### WebUI

1. Pick the target under "转换目标";
2. Fill in the GPT checkpoint, SoVITS checkpoint, the extra 48 kHz vocoder for v5, and the avatar ID;
3. Optionally set the Python interpreter (v2/v5) and the upstream GPT-SoVITS source directory;
4. Click "开始转换" — the log streams live, and you can import reference audio afterwards.

> v2 / v5 models require `UseEngineV2` on the avatar entry (tick "V2 engine" in the voice manager).

### v2ProPlus

```powershell
python tools\converter\v2_converter.py `
  --gpt    <your_gpt.ckpt> `
  --sovits <your_sovits.pth> `
  --out    resources\models_v2\<avatarId> `
  --ref_audio <ref.wav>
```

### v5turbo / v5dev

```powershell
# s2Gv5turbo.pth + vocoder.pth must be obtained from upstream GPT-SoVITS
python tools\converter\v2_converter.py `
  --sovits  s2Gv5turbo.pth `
  --vocoder vocoder.pth `
  --model_version v5turbo `
  --out     resources\models_v2\v5turbo
```

Key points:

- `v2_converter.py` is the **single entry point**. When `--model_version` is omitted it
  auto-detects a v5 checkpoint and routes it to the v5 exporter.
- `--templates` defaults to auto-detecting `resources/models_v2/default` (works from the
  repository root or any other CWD). Both v2 and v5 need the shared `bert` / `ssl` /
  `gpt_encoder` / `gpt_step` subgraphs from it, so a missing directory is a hard error
  instead of silently producing an unloadable model directory.
- The converter instantiates the real upstream GPT-SoVITS modules, so **any missing or
  unexpected weight aborts the export**, and it embeds an ONNX Runtime ↔ PyTorch numerical
  gate (element-wise per subgraph) that also aborts on failure.
- v5 export needs the upstream source tree: pass `--upstream <repo>`, set
  `GPT_SOVITS_UPSTREAM`, or place the repo at `%TEMP%/GPT-SoVITS-upstream`.
- `--precision {fp32,fp16-weights}` (default `fp16-weights`): weights stored in fp16, math
  still fp32; subgraph total 1527 MB → 797 MB. This mode requires
  `GraphOptimizationLevel >= 1` at runtime (which is the default).
- After conversion, register the voice in `Avatars` (see `config.template.yaml`) and put the
  reference audio under `resources/avatars/{avatarId}/references/`.
- Native conversion runs `verify_model_dir.py` automatically after a full conversion
  (`--skip-verify` to skip); validate an existing directory standalone with
  `python tools/converter/verify_model_dir.py resources/models_v2/v5opt` (`--json` supported).

More: [docs/MODEL_CONVERSION_V5.md](docs/MODEL_CONVERSION_V5.md) (v5),
[docs/MODEL_CONVERSION.md](docs/MODEL_CONVERSION.md) (v2).

---

## 🎛️ v5 Sampling & Streaming Tuning

| Where | Parameter | Notes |
| :--- | :--- | :--- |
| `config.yaml` → `Inference` | `SampleSteps` / `CfgRate` | Global default, ignored by v1/v2 |
| Web `POST /api/tts/predict` | body `sampleSteps` / `cfgRate` | Per-request override |
| Web `GET /api/tts/predict-stream` | query `sampleSteps` / `cfgRate` | Per-request override |
| Model `config.json` → `v5` | `stream_core_frames` / `stream_lookahead_frames` / `stream_overlap_frames` / `stream_holdback_frames` | v5 streaming window (defaults 200/12/4/50 frames, same as upstream) |

- `SampleSteps` must be `4 / 8 / 16 / 32`; `CfgRate` must be within `[0, 2]`.
  Invalid values are rejected by the Web API with `400`.
- `v5turbo` recommends `4 / 0.0`; `v5dev` recommends `32 / 1.3`. With `CfgRate > 1e-5`
  every step runs an extra negative-condition branch, roughly doubling the cost.
- Smaller streaming windows mean faster first audio but shorter context; the constraint is
  `reference + core + lookahead <= 1000` frames. The default first block needs ~66 semantic
  tokens (≈2 s of audio) before anything is emitted.

---

## ⚙️ Configuration Guide (`config.yaml`)

The new version has fully transitioned to YAML format. Below is an example of core configuration items (see `config.template.yaml` for full details):

```yaml
ResourcesDir: "resources"      # Resource location
DefaultAvatarId: "default"     # Default voice

# Performance Settings
IntraOpNumThreads: 0           # 0 for automatic thread count
InterOpNumThreads: 1           # Inter-operator parallelism

# Engine & Inference
UseEngineV2: true              # V2 engine (managed safetensors); set false for V1
Speed: 1.0                     # Default speed
StreamingMode: true            # Enable streaming

# v5 sampling (ignored by v1/v2)
Inference:
  SampleSteps: 4               # 4/8/16/32 (turbo 4, dev 32)
  CfgRate: 0.0                 # [0, 2] (turbo 0.0, dev 1.3)

# Admin endpoint security (optional)
EnableAdminEndpoints: true    # false disables /config, avatar writes, fs/*, converter/*
AdminApiKey: ""               # when set, require Authorization: Bearer <key> or X-Admin-Key: <key>
OpenAIApiKey: ""              # when set, /v1/* requires Bearer / X-Api-Key / X-Admin-Key; falls back to TtsApiKey (and enabled AdminApiKey); direct loopback only if all empty
# AllowedBrowseRoots:          # allowed roots for fs/browse (unset = unrestricted)
#   - "resources"
# ConverterPython: ""         # custom converter Python path (must be whitelisted)
# The WebUI top-bar API Key button stores AdminApiKey in localStorage and sends X-Admin-Key.

# Production HTTP hardening (override via AstraTTS.Web/appsettings.Production.json or env vars):
# - AllowedHosts: restrict to your production domain(s) (e.g. AllowedHosts="tts.example.com"); default "*"
# - Security__EnableApiDocs: false by default in Production (/openapi & /scalar return 404); enabled in Development
# - Kestrel__Limits__MaxRequestBodySize: max request body bytes (default 1048576 = 1 MiB; returns HTTP 413)
# - RateLimiting__Enabled / PermitLimit / WindowSeconds / QueueLimit: per-IP synthesis throttling (default 60/60s -> HTTP 429; /healthz & /readyz exempt)
# - Unhandled HTTP 500 responses are redacted outside Development while full traces remain in server logs

# Voice Definitions
Avatars:
- Id: default
  Name: "My Voice"
  # ModelId: "v5opt"          # optional: explicit models_v2/<ModelId>; else models_v2/<Id> if present, else DefaultAvatarId
  References:
  - Id: normal
    AudioPath: "ref.wav"
    Language: "zh"             # Specify reference audio language
```

---

## 🚀 Developer Quick Start (Building from Source)

### Runtime Environment
- .NET 10.0 SDK.
- **Windows**: 10/11 (x64/arm64).
- **Linux**: Supports major distributions based on x86_64 or ARM64 (e.g., Ubuntu 22.04+, Arch Linux, WSL2).
  - **Linux Dependencies**: Needs `dotnet-runtime-10.0` installed.
  - **Linux Playback**: In CLI mode, it's recommended to install `alsa-utils` (`aplay`) or `pulseaudio` (`paplay`).
- **macOS**: macOS 11 (Big Sur) or above, supporting Apple Silicon (arm64) and Intel (x64).
  - **macOS Playback**: For CLI streaming playback, `brew install ffmpeg` is recommended (provides `ffplay`). The system-default `afplay` only supports non-streaming playback.
  - The V2 CPU backend is cross-platform; Vulkan requires a system Vulkan driver and falls back to CPU when unavailable.

### Build & Publish
- **Windows**: Run `publish.ps1`.
- **Linux**: Run `publish-linux.sh`.
- **macOS**: Run `publish-mac.sh` (automatically detects architecture, optionally pass `arm64` / `x64`).
  - Generate `.tar.gz` package: `./pack-release.sh`
  - Generate `.dmg` installer: `./pack-mac-dmg.sh` (needs to be executed on a macOS host).
- **GPU acceleration (Vulkan)**: the V2 engine uses `AstraTTS.Vulkan`; set `V2Accelerator: vulkan`
  (or `auto`) and choose `VulkanModules`. The default `VulkanPrecision: f32` runs the generic
  shader path; `fp16/auto` is an opt-in cooperative-matrix path for V5 `cfm_step` only.
  It falls back to CPU when no Vulkan device is available or loading fails (`VulkanFallbackToCpu`).
  The legacy V1 engine still supports an optional DirectML build via `-p:OrtDirectML=true`
  (unrelated to V2).

### Synthesize your first sentence with a v5 model

1. Export the v5 artifacts into `resources/models_v2/v5opt` (recommended; or use the existing `v5opt`).
2. Create a config pointing at that model (run from the repository root):

```yaml
# config.v5.yaml (run from the repository root)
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
        AudioPath: "normal.wav"        # → resources/avatars/v5opt/references/normal.wav
        Text: "The transcript of the reference clip."   # must match the audio word by word
        Language: "en"
```

> `AudioPath` is a file name relative to `resources/avatars/{avatarId}/references/`.
> `Text` is the **verbatim transcript** of that clip; G2P uses it to derive the prompt
> phonemes, so a wrong transcript directly degrades quality.

3. Put a reference clip (3–10 s recommended) at
   `resources/avatars/v5opt/references/normal.wav`, then:

```powershell
# Whole-sentence synthesis → 48 kHz WAV
dotnet run --project AstraTTS.CLI -c Debug -- -c config.v5.yaml -o test_outputs\v5.wav --debug -- "Hello from AstraTTS."

# Windowed streaming (-s)
dotnet run --project AstraTTS.CLI -c Debug -- -c config.v5.yaml -o test_outputs\v5_stream.wav --debug -s -- "Hello from AstraTTS."
```

> The first run loads native safetensors weights and warms up. See
> [docs/PERFORMANCE_V2.md](docs/PERFORMANCE_V2.md) and [docs/VULKAN_BACKEND.md](docs/VULKAN_BACKEND.md)
> for measured RTF, first-chunk latency and ASR CER on native/Vulkan paths.
> Use `--stream-file test_outputs\v5_stream.wav` for streaming to file (no playback);
> `--bench` prints stage timings and `--json` / `--bench-json` emits machine-readable results.

## ⌨️ Common CLI Options

```powershell
# Positional argument is the text; -c config, -O output path
astra-cli -c config.yaml -O out.wav -- "Hello from AstraTTS."

# Avatar/reference and sampling overrides
astra-cli -c config.yaml --avatar default --ref normal --speed 1.1 --top-k 15 --temperature 1.0 -- "Hello"

# Streaming to file (no playback) and staged benchmark
astra-cli -c config.yaml --stream-file out_stream.wav -- "Hello"
astra-cli -c config.yaml --bench 3 -- "Hello"
astra-cli -c config.yaml --bench 3 --json -- "Hello"          # pure JSON on stdout
astra-cli -c config.yaml --bench 3 --bench-json bench.json -- "Hello"
```

- Options: `--avatar`, `--ref`, `--speed` (0.5–2.0), `--noise` (0–2), `--temperature` ((0,2]),
  `--top-k` (1–50), `--chunk-size` (1–256), `--sample-steps` (4/8/16/32), `--cfg` (0–2);
  both `--flag value` and `--flag=value` are accepted.
- Exit code 0 for success/help/interactive `/exit`; 1 for parse/range errors, config/init failures
  and synthesis failures.

## 🌐 Server Endpoints (selection)

- Health/readiness: `GET /healthz`, `GET /readyz`
- Model catalog: `GET /api/tts/models`, `GET /api/tts/models/{id}`, `GET /api/tts/models/current`,
  `POST /api/tts/models/{id}/verify` (admin)
- OpenAI-compatible: `POST /v1/audio/speech`, `GET /v1/models` (supports `OpenAIApiKey`, see `docs/OPENAI_AUDIO_API.md`)
- Batch synthesis: `POST /api/tts/batch` (up to 32 items / 20000 chars, per-item error isolation, WAV base64 per item;
  pair with `PoolCapacity: 4` and `GptStepBatchSize`/`CfmStepBatchSize` for higher QPS; `VulkanPrecision: fp16` further improves GPU throughput);
  streaming NDJSON via `POST /api/tts/batch/stream` or `/api/tts/batch?stream=true` (see `docs/BATCH_API.md`)
- Per-avatar model routing: `Avatar.ModelId` or `models_v2/<avatarId>`; the default model loads at startup, others lazily on first request.

## 📚 Documentation Index

| Document | Contents |
| :--- | :--- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Current architecture: V2 native safetensors/Vulkan, frontend, streaming and lifecycle |
| [docs/PERFORMANCE_V2.md](docs/PERFORMANCE_V2.md) | V2 performance: CPU/Vulkan, streaming, long text and ORT comparison |
| [docs/MODEL_SPECIFICATION.md](docs/MODEL_SPECIFICATION.md) | V2 model tensor contracts |
| [docs/MODEL_CONVERSION.md](docs/MODEL_CONVERSION.md) | V2 / v2ProPlus conversion guide |
| [docs/MODEL_CONVERSION_V5.md](docs/MODEL_CONVERSION_V5.md) | v5 conversion guide (contracts, fp16, streaming, verification) |
| [docs/V5_REAL_MODEL_INTEGRATION.md](docs/V5_REAL_MODEL_INTEGRATION.md) | v5 real-model integration report with reproducible commands |
| [docs/GSV_V5_NATIVE_ONNX_RESEARCH.md](docs/GSV_V5_NATIVE_ONNX_RESEARCH.md) | v5 native ONNX research notes (historical) |
| [docs/VULKAN_BACKEND.md](docs/VULKAN_BACKEND.md) | Vulkan GPU backend (M0-M8) |
| [docs/ENGINEERING.md](docs/ENGINEERING.md) | Engineering status: SDK/pool lifecycle, resource refcounting, Web/security, CLI, model verifier, converters, tests |
| [docs/OPENAI_AUDIO_API.md](docs/OPENAI_AUDIO_API.md) | OpenAI Audio-compatible endpoints (/v1/audio/speech, /v1/models) |
| [docs/BATCH_API.md](docs/BATCH_API.md) | Batch synthesis API (JSON batch, NDJSON streaming, SDK and performance notes) |
| [docs/G2P.md](docs/G2P.md) | G2P pipeline, normalization fixes, polyphone / Seed-TTS-Eval plan |
| [docs/BATCH_INFERENCE_RESEARCH.md](docs/BATCH_INFERENCE_RESEARCH.md) | Batch inference design research (request scheduling, CFG B=2, gpt_step continuous batching, phased plan) |
| [docs/MAC_COMPATIBILITY_CHANGES.md](docs/MAC_COMPATIBILITY_CHANGES.md) | macOS compatibility changes (v1.2.2 historical) |
| [docs/MACOS_CI.md](docs/MACOS_CI.md) | V2Engine macOS/ARM64 portable fallback, Vulkan loader compatibility and GitHub Actions CI validation |

## 📄 License
MIT License

## 🙏 Acknowledgments
- [Genie-TTS](https://github.com/High-Logic/Genie-TTS) - Core architecture reference for the V1 inference engine.
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) - Algorithm source for the V2 engine.
- [GPT-SoVITS Minimal Inference](https://github.com/GPT-SoVITS-Devel/GPT-SoVITS_minimal_inference) - C# inference implementation reference for V2.
- [ONNX Runtime](https://onnxruntime.ai/) - Inference backend for the legacy V1 engine (removed from V2).
- [NAudio](https://github.com/naudio/NAudio) - .NET audio processing.
- [wasapi_relink](https://github.com/Litttlefish/wasapi_relink) - WASAPI low-latency helper component.
- [BreakingBad (AI-Hobbyist)](https://www.ai-hobbyist.com/thread-1143-1-1.html) - Source of the built-in default models for the integration package.

## 💕 Contributors
<a href="https://github.com/Domination888"> 
<img src="https://avatars.githubusercontent.com/u/191233038?s=64&v=4" alt="Domination888">
</a>

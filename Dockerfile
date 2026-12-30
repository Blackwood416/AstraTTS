# ==========================================
# Global Build Arguments
# ==========================================
ARG REGISTRY=mcr.microsoft.com

# ==========================================
# Stage 1: Build .NET Web Project
# ==========================================
FROM ${REGISTRY}/dotnet/sdk:10.0 AS build
WORKDIR /src

# Copy all referenced .csproj files first for layer-cached restore
COPY ["AstraTTS.Web/AstraTTS.Web.csproj", "AstraTTS.Web/"]
COPY ["AstraTTS.Core/AstraTTS.Core.csproj", "AstraTTS.Core/"]
COPY ["AstraTTS.Inference/AstraTTS.Inference.csproj", "AstraTTS.Inference/"]
COPY ["AstraTTS.Vulkan/AstraTTS.Vulkan.csproj", "AstraTTS.Vulkan/"]
RUN dotnet restore "AstraTTS.Web/AstraTTS.Web.csproj"

# Copy remaining source code and publish Web project
COPY . .
WORKDIR "/src/AstraTTS.Web"
RUN dotnet publish "AstraTTS.Web.csproj" -c Release -o /app/publish /p:UseAppHost=false

# Prepare default config templates and cross-platform converter scripts
WORKDIR "/src"
RUN cp config.template.yaml /app/publish/config.template.yaml && \
    cp config.template.v1.yaml /app/publish/config.template.v1.yaml && \
    cp config.template.v1.yaml /app/publish/config.yaml && \
    mkdir -p /app/publish/tools/converter && \
    find tools/converter -maxdepth 1 -type f -name '*.py' ! -name 'test_*.py' -exec cp {} /app/publish/tools/converter/ \; && \
    cp -r tools/converter/templates /app/publish/tools/converter/

# ==========================================
# Stage 2: Hardened Runtime Base (.NET 10 + ffmpeg + curl)
# ==========================================
FROM ${REGISTRY}/dotnet/aspnet:10.0 AS runtime-base
WORKDIR /app

# Optional apt mirror override (e.g. mirrors.tuna.tsinghua.edu.cn); untouched by default
ARG APT_MIRROR=""
RUN if [ -n "${APT_MIRROR}" ]; then \
        MIRROR_HOST="$(echo "${APT_MIRROR}" | sed -E 's|^https?://||; s|/$||')"; \
        for f in /etc/apt/sources.list.d/ubuntu.sources /etc/apt/sources.list; do \
            [ -f "$f" ] && sed -i "s|archive.ubuntu.com|${MIRROR_HOST}|g; s|security.ubuntu.com|${MIRROR_HOST}|g; s|ports.ubuntu.com|${MIRROR_HOST}|g" "$f"; \
        done; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ffmpeg \
        curl \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy published application artifacts
COPY --from=build /app/publish .

# Create empty mount point for model resources and grant non-root app user (UID 1654) write access
RUN mkdir -p /app/resources && \
    chown -R app:app /app/resources /app/config.yaml

# Expose HTTP port and configure ASP.NET Core listener
EXPOSE 5000
ENV ASPNETCORE_URLS=http://+:5000

# Run as built-in non-root user (app, UID 1654)
USER app

# Liveness probe against /healthz (returns 200 even before models are mounted/warmed up)
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:5000/healthz || exit 1

ENTRYPOINT ["dotnet", "astra-server.dll"]

# ==========================================
# Stage 3: Vulkan Runtime Base (adds Vulkan loader + Mesa ICDs + shader cache)
# ==========================================
FROM runtime-base AS runtime-vulkan
USER root

# Inherits APT_MIRROR configuration applied in runtime-base
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libvulkan1 \
        mesa-vulkan-drivers \
    && apt-get clean && rm -rf /var/lib/apt/lists/* && \
    mkdir -p /app/vk_cache && \
    chown -R app:app /app/vk_cache

# Predictable persistent mount point for VulkanPipelineCache SPIR-V caches
ENV ASTRATTS_VK_CACHE_DIR=/app/vk_cache

USER app

# ==========================================
# Stage 4: Full Runtime (adds Python + /opt/venv model converter deps)
# Build with: docker build --target full -t astratts-server:full .
# ==========================================
FROM runtime-base AS full
USER root

ARG PIP_INDEX_URL=""
ARG PYTORCH_WHEEL_INDEX=""

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

RUN PIP_ARGS="--no-cache-dir"; \
    if [ -n "${PIP_INDEX_URL}" ]; then \
        PIP_ARGS="${PIP_ARGS} -i ${PIP_INDEX_URL}"; \
    fi; \
    pip install ${PIP_ARGS} \
        onnx onnxruntime onnxsim numpy safetensors transformers librosa soundfile && \
    if [ -n "${PYTORCH_WHEEL_INDEX}" ]; then \
        case "${PYTORCH_WHEEL_INDEX}" in \
            */simple|*/simple/|*/whl/*) \
                pip install --no-cache-dir torch --index-url "${PYTORCH_WHEEL_INDEX}" ;; \
            *) \
                pip install ${PIP_ARGS} torch -f "${PYTORCH_WHEEL_INDEX}" ;; \
        esac; \
    else \
        pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; \
    fi && \
    pip install ${PIP_ARGS} --no-deps \
        x_transformers loguru rotary_embedding_torch einx frozendict torch_einops_utils && \
    /opt/venv/bin/python3 -c "import torch, onnx, onnxruntime, numpy, safetensors, transformers, librosa, soundfile, x_transformers, loguru, rotary_embedding_torch, einx, frozendict, torch_einops_utils; assert torch.version.cuda is None"

USER app

# ==========================================
# Stage 5: Full Vulkan Runtime (converter deps + Vulkan GPU support)
# Build with: docker build --target full-vulkan -t astratts-server:full-vulkan .
# Keep the converter dependency block below in sync with stage 4 (full).
# ==========================================
FROM runtime-vulkan AS full-vulkan
USER root

ARG PIP_INDEX_URL=""
ARG PYTORCH_WHEEL_INDEX=""

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

RUN PIP_ARGS="--no-cache-dir"; \
    if [ -n "${PIP_INDEX_URL}" ]; then \
        PIP_ARGS="${PIP_ARGS} -i ${PIP_INDEX_URL}"; \
    fi; \
    pip install ${PIP_ARGS} \
        onnx onnxruntime onnxsim numpy safetensors transformers librosa soundfile && \
    if [ -n "${PYTORCH_WHEEL_INDEX}" ]; then \
        case "${PYTORCH_WHEEL_INDEX}" in \
            */simple|*/simple/|*/whl/*) \
                pip install --no-cache-dir torch --index-url "${PYTORCH_WHEEL_INDEX}" ;; \
            *) \
                pip install ${PIP_ARGS} torch -f "${PYTORCH_WHEEL_INDEX}" ;; \
        esac; \
    else \
        pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; \
    fi && \
    pip install ${PIP_ARGS} --no-deps \
        x_transformers loguru rotary_embedding_torch einx frozendict torch_einops_utils && \
    /opt/venv/bin/python3 -c "import torch, onnx, onnxruntime, numpy, safetensors, transformers, librosa, soundfile, x_transformers, loguru, rotary_embedding_torch, einx, frozendict, torch_einops_utils; assert torch.version.cuda is None"

USER app

# ==========================================
# Stage 6: Slim Vulkan Runtime (no Python/PyTorch, adds Vulkan GPU support)
# Build with: docker build --target vulkan -t astratts-server:vulkan .
# ==========================================
FROM runtime-vulkan AS vulkan

# ==========================================
# Stage 7: Default Slim Runtime (no Python/PyTorch, CPU-only)
# Build with: docker build -t astratts-server:slim .
# ==========================================
FROM runtime-base AS slim

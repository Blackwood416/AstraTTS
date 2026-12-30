#!/bin/bash

# ==========================================
# AstraTTS 统一发布脚本 (Linux 版)
# 用法:
#   ./publish-linux.sh              # 自动检测主机架构 (x86_64 -> x64, aarch64/arm64 -> arm64)
#   ./publish-linux.sh x64          # 强制构建 linux-x64
#   ./publish-linux.sh arm64        # 强制构建 linux-arm64
# ==========================================

set -euo pipefail

# 解析架构参数
ARCH_ARG="${1:-auto}"
if [ "$ARCH_ARG" = "auto" ]; then
    HOST_ARCH=$(uname -m)
    case "$HOST_ARCH" in
        arm64|aarch64) RID="linux-arm64" ;;
        x86_64)        RID="linux-x64" ;;
        *)             RID="linux-x64" ;;
    esac
elif [ "$ARCH_ARG" = "x64" ] || [ "$ARCH_ARG" = "x86_64" ]; then
    RID="linux-x64"
elif [ "$ARCH_ARG" = "arm64" ] || [ "$ARCH_ARG" = "aarch64" ]; then
    RID="linux-arm64"
else
    echo "❌ 未识别的架构参数: $ARCH_ARG (合法值: auto | x64 | arm64)" >&2
    exit 1
fi

PublishDir="publish-linux-${RID#linux-}"

echo "🚀 目标平台: $RID"
echo "📂 输出目录: $PublishDir"

if [ -d "$PublishDir" ]; then
    echo "🧹 正在清理旧的发布目录..."
    rm -rf "$PublishDir"
fi

# 检查 dotnet
if ! command -v dotnet &> /dev/null; then
    echo "❌ 未检测到 dotnet。请先安装 .NET 10 SDK: https://dotnet.microsoft.com/download" >&2
    exit 1
fi

echo "🚀 开始发布 AstraTTS.Web (astra-server)..."
dotnet publish AstraTTS.Web/AstraTTS.Web.csproj -c Release -r "$RID" --self-contained true -o "$PublishDir" /p:PublishSingleFile=false /p:AllowMissingPrunePackageData=true

echo "🚀 开始发布 AstraTTS.CLI (astra-cli)..."
dotnet publish AstraTTS.CLI/AstraTTS.CLI.csproj -c Release -r "$RID" --self-contained true -o "$PublishDir" /p:PublishSingleFile=false /p:AllowMissingPrunePackageData=true

# 清理旧的 config.json (如果残留)
rm -f "$PublishDir/config.json"

# 复制必要资源
echo "📦 正在复制资源文件..."
if [ -f "config.template.yaml" ]; then
    cp "config.template.yaml" "$PublishDir/config.template.yaml"
    if [ -f "config.template.v1.yaml" ]; then
        cp "config.template.v1.yaml" "$PublishDir/config.template.v1.yaml"
        cp "config.template.v1.yaml" "$PublishDir/config.yaml"
    else
        cp "config.template.yaml" "$PublishDir/config.yaml"
    fi
fi

if [ -d "resources-minimal" ]; then
    echo "📦 正在复制资源文件 (minimal)..."
    cp -r resources-minimal "$PublishDir/resources"
fi

if [ -d "tools" ]; then
    echo "📦 正在复制工具目录..."
    mkdir -p "$PublishDir/tools/converter"
    # 复制运行时转换脚本（排除测试脚本与 CI requirements）
    find tools/converter -maxdepth 1 -type f -name '*.py' ! -name 'test_*.py' -exec cp {} "$PublishDir/tools/converter/" \;
    if [ -d "tools/converter/templates" ]; then
        cp -r tools/converter/templates "$PublishDir/tools/converter/templates"
    fi
    # 删除 Windows 专用的 Python 运行时 (为了在 Linux 环境下精简体积)
    if [ -d "$PublishDir/tools/converter/runtime" ]; then
        echo "🧹 正在清理 Windows Python 运行时..."
        rm -rf "$PublishDir/tools/converter/runtime"
    fi
fi

# 拷贝 Linux 初始化脚本
if [ -f "init-env.sh" ]; then
    cp init-env.sh "$PublishDir/init-env.sh"
    chmod +x "$PublishDir/init-env.sh"
fi

echo "✅ 发布完成！输出目录: $PublishDir"
chmod +x "$PublishDir/astra-server"
chmod +x "$PublishDir/astra-cli"

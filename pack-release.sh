#!/bin/bash

# AstraTTS 资源与发布整合打包脚本 (Linux & macOS)
# 自动检测可用的 publish-* 目录并打包
#
# 用法:
#   ./pack-release.sh [VERSION] [RELEASE_DIR]
#   默认从 VERSION 文件读取版本号并添加 v 前缀, RELEASE_DIR=releases

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERSION_FILE="$SCRIPT_DIR/VERSION"

RAW_VERSION="${1:-}"
if [ -z "$RAW_VERSION" ]; then
    if [ ! -f "$VERSION_FILE" ]; then
        echo "❌ 错误: 未找到版本文件 $VERSION_FILE，请传入版本参数。" >&2
        exit 1
    fi
    RAW_VERSION="$(tr -d '[:space:]' < "$VERSION_FILE")"
fi

if [ -z "$RAW_VERSION" ]; then
    echo "❌ 错误: 版本号不能为空。" >&2
    exit 1
fi

VERSION="v${RAW_VERSION#v}"
RELEASE_DIR="${2:-releases}"

mkdir -p "$RELEASE_DIR"
RELEASE_DIR_ABS="$(cd "$RELEASE_DIR" && pwd)"

echo "📦 开始打包 AstraTTS $VERSION 发布文件..."

# ----------- 1. 打包 Linux 整合包 (x64 / arm64 / legacy) -----------
pack_linux() {
    local arch="$1"          # x64 / arm64
    local arch_label="$2"    # x64 / arm64 (用于文件名)
    local pub_dir="publish-linux-$arch"
    if [ ! -d "$pub_dir" ]; then
        return
    fi

    local linux_tar="$RELEASE_DIR/AstraTTS-$VERSION-linux-$arch_label.tar.gz"
    local linux_tar_abs="$RELEASE_DIR_ABS/AstraTTS-$VERSION-linux-$arch_label.tar.gz"
    rm -f "$linux_tar"
    echo -e "\n正在压缩 Linux ($arch_label) 整合包 -> $linux_tar ..."

    if [ -f "init-env.sh" ]; then
        cp init-env.sh "$pub_dir/"
        chmod +x "$pub_dir/init-env.sh"
    fi

    (cd "$pub_dir" && tar -czf "$linux_tar_abs" ./*)

    echo "✅ Linux ($arch_label) 整合包 (.tar.gz) 打包完成！"
}

pack_linux "x64" "x64"
pack_linux "arm64" "arm64"

if [ -d "publish-linux" ]; then
    LINUX_TAR="$RELEASE_DIR/AstraTTS-$VERSION-linux64.tar.gz"
    LINUX_TAR_ABS="$RELEASE_DIR_ABS/AstraTTS-$VERSION-linux64.tar.gz"
    rm -f "$LINUX_TAR"
    echo -e "\n正在压缩 Linux (legacy publish-linux) 整合包 -> $LINUX_TAR ..."

    if [ -f "init-env.sh" ]; then
        cp init-env.sh publish-linux/
        chmod +x publish-linux/init-env.sh
    fi

    (cd publish-linux && tar -czf "$LINUX_TAR_ABS" ./*)

    echo "✅ Linux 整合包 (.tar.gz) 打包完成！"
fi

if [ ! -d "publish-linux-x64" ] && [ ! -d "publish-linux-arm64" ] && [ ! -d "publish-linux" ]; then
    echo -e "\n⚠️  未找到 publish-linux-* 或 publish-linux 目录，跳过 Linux 打包。提示: 请先运行 ./publish-linux.sh"
fi

# ----------- 2. 打包 macOS 整合包 (arm64) -----------
pack_mac() {
    local arch="$1"          # arm64 / x64
    local arch_label="$2"    # arm64 / x64 (用于文件名)
    local pub_dir="publish-mac-$arch"
    if [ ! -d "$pub_dir" ]; then
        return
    fi

    local mac_tar="$RELEASE_DIR/AstraTTS-$VERSION-macOS-$arch_label.tar.gz"
    local mac_tar_abs="$RELEASE_DIR_ABS/AstraTTS-$VERSION-macOS-$arch_label.tar.gz"
    rm -f "$mac_tar"
    echo -e "\n正在压缩 macOS ($arch_label) 整合包 -> $mac_tar ..."

    if [ -f "init-env-mac.sh" ]; then
        cp init-env-mac.sh "$pub_dir/"
        chmod +x "$pub_dir/init-env-mac.sh"
    fi

    (cd "$pub_dir" && tar -czf "$mac_tar_abs" ./*)

    echo "✅ macOS ($arch_label) 整合包打包完成！"
}

pack_mac "arm64" "arm64"
pack_mac "x64" "x64"

if [ ! -d "publish-mac-arm64" ] && [ ! -d "publish-mac-x64" ]; then
    echo -e "\n⚠️  未找到 publish-mac-* 目录，跳过 macOS 打包。提示: 请先运行 ./publish-mac.sh"
fi

# ----------- 3. 打包 macOS DMG (仅在 macOS 主机且有 publish-mac-* 目录时) -----------
if [ -f "pack-mac-dmg.sh" ]; then
    if [ -d "publish-mac-arm64" ] || [ -d "publish-mac-x64" ]; then
        if [ "$(uname -s)" = "Darwin" ]; then
            echo -e "\n📦 正在生成 macOS .dmg 安装包..."
            chmod +x pack-mac-dmg.sh
            ./pack-mac-dmg.sh "$VERSION" "$RELEASE_DIR"
        else
            echo -e "\nℹ️  当前主机非 macOS ($(uname -s))，跳过 .dmg 打包。"
        fi
    fi
fi

# ----------- 4. 资源包 (resources-minimal) -----------
if [ -d "resources-minimal" ]; then
    RES_TAR="$RELEASE_DIR/AstraTTS-resources-minimal-$VERSION.tar.gz"
    rm -f "$RES_TAR"
    echo -e "\n正在压缩独立资源包 (resources-minimal) -> $RES_TAR ..."
    tar -czf "$RES_TAR" resources-minimal
    echo "✅ 独立资源包打包完成！"
fi

echo -e "\n🎉 所有打包作业均已进入: $(cd "$RELEASE_DIR" && pwd)"
echo -e "提示: 现在可以直接前往 Releases 页面上传 '$RELEASE_DIR' 内的文件了。"
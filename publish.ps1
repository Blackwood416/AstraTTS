# ==========================================
# AstraTTS 统一发布脚本 (Windows 版)
# 用法:
#   .\publish.ps1                              # 自动检测主机架构 (x64 / arm64)
#   .\publish.ps1 -Arch x64                    # 强制构建 win-x64 -> publish-win-x64
#   .\publish.ps1 -Arch arm64                  # 构建 win-arm64 -> publish-win-arm64 (缺少 openjtalk-lang.dll 时失败)
#   .\publish.ps1 -Arch arm64 -AllowMissingOpenJTalk  # 显式允许缺少 openjtalk-lang.dll 继续打包
# ==========================================

param(
    [string]$Arch = "auto",
    [switch]$AllowMissingOpenJTalk
)

$ErrorActionPreference = "Stop"

# 设置控制台输出编码
if (Get-Command chcp -ErrorAction SilentlyContinue) {
    chcp 65001 >$null
}
$OutputEncoding = [System.Text.Encoding]::UTF8
try {
    [Console]::InputEncoding = [System.Text.Encoding]::UTF8
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
    # 非交互式控制台环境可能不支持重设编码
}

Write-Host "--- AstraTTS 编译发布工具 ---" -ForegroundColor Cyan

$archKey = $Arch.Trim().ToLowerInvariant()
if ($archKey -eq "auto") {
    $hostArch = ""
    try {
        $hostArch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant()
    } catch {
        $procArch = if ($env:PROCESSOR_ARCHITECTURE) { $env:PROCESSOR_ARCHITECTURE } else { "AMD64" }
        $hostArch = $procArch.ToLowerInvariant()
    }
    switch ($hostArch) {
        { $_ -in @("arm64", "aarch64") } { $Runtime = "win-arm64" }
        default                          { $Runtime = "win-x64" }
    }
} elseif ($archKey -in @("x64", "amd64", "x86_64")) {
    $Runtime = "win-x64"
} elseif ($archKey -in @("arm64", "aarch64")) {
    $Runtime = "win-arm64"
} else {
    Write-Host "❌ 未识别的架构参数: $Arch (合法值: auto | x64 | arm64)" -ForegroundColor Red
    exit 1
}

$PublishDir = "publish-$Runtime"
Write-Host "🚀 目标平台: $Runtime" -ForegroundColor Cyan
Write-Host "📂 输出目录: $PublishDir" -ForegroundColor Cyan

if (Test-Path $PublishDir) {
    Write-Host "正在清理旧的发布目录..." -ForegroundColor Cyan
    Remove-Item -Path $PublishDir -Force -Recurse
}

Write-Host "🚀 开始发布 AstraTTS.Web (astra-server)..." -ForegroundColor Green
dotnet publish AstraTTS.Web/AstraTTS.Web.csproj -c Release -r $Runtime --self-contained true -o $PublishDir /p:PublishSingleFile=false /p:AllowMissingPrunePackageData=true
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ AstraTTS.Web 发布失败 (exit code: $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "🚀 开始发布 AstraTTS.CLI (astra-cli)..." -ForegroundColor Green
dotnet publish AstraTTS.CLI/AstraTTS.CLI.csproj -c Release -r $Runtime --self-contained true -o $PublishDir /p:PublishSingleFile=false /p:AllowMissingPrunePackageData=true
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ AstraTTS.CLI 发布失败 (exit code: $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}

# win-arm64 原生依赖检查：SharpOpenJTalk.Lang 2.0.3 缺少 win-arm64 的 openjtalk-lang.dll
if ($Runtime -eq "win-arm64") {
    $openJTalkDll = Get-ChildItem -Path $PublishDir -Filter "openjtalk-lang.dll" -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $openJTalkDll) {
        $missingMsg = "输出目录 '$PublishDir' 缺少 openjtalk-lang.dll：SharpOpenJTalk.Lang 2.0.3 未提供 win-arm64 原生 DLL，日语 G2P 在运行时将不可用。如确认需要继续构建不含日语 G2P 的 win-arm64 包，请显式传入 -AllowMissingOpenJTalk。"
        if ($AllowMissingOpenJTalk) {
            Write-Warning $missingMsg
        } else {
            Write-Host "❌ $missingMsg" -ForegroundColor Red
            exit 1
        }
    }
}

# 清理旧的 config.json (如果残留)
if (Test-Path "$PublishDir/config.json") {
    Remove-Item "$PublishDir/config.json" -Force
}

# 复制配置文件模板
if (Test-Path "config.template.yaml") {
    Write-Host "📦 正在复制配置文件..." -ForegroundColor Yellow
    Copy-Item "config.template.yaml" -Destination "$PublishDir/config.template.yaml"
    if (Test-Path "config.template.v1.yaml") {
        Copy-Item "config.template.v1.yaml" -Destination "$PublishDir/config.template.v1.yaml"
        # resources-minimal 只包含 V1 模型，默认 config.yaml 使用 V1 配置，避免开箱启动 V2 缺目录。
        Copy-Item "config.template.v1.yaml" -Destination "$PublishDir/config.yaml"
    } else {
        Copy-Item "config.template.yaml" -Destination "$PublishDir/config.yaml"
    }
}

# 复制最小化资源目录
if (Test-Path "resources-minimal") {
    Write-Host "📦 正在复制资源文件 (minimal)..." -ForegroundColor Yellow
    Copy-Item -Path "resources-minimal" -Destination "$PublishDir/resources" -Recurse -Force
}

# 复制工具目录：仅打包运行/模型转换所需的 tools/converter（含模板与内置 Python runtime），
# 不整目录复制 tools/，避免把 tools/seed_eval 及其 bin/obj 构建产物（约 300MB）带入发布包。
if (Test-Path "tools/converter") {
    Write-Host "📦 正在复制转换工具 (tools/converter)..." -ForegroundColor Yellow
    $converterDest = Join-Path $PublishDir "tools/converter"
    New-Item -ItemType Directory -Path $converterDest -Force | Out-Null
    Get-ChildItem -Path "tools/converter" -Force | Where-Object {
        $_.Name -ne "seed_eval" -and
        $_.Name -ne "__pycache__" -and
        $_.Name -ne "requirements-ci.txt" -and
        $_.Name -notlike "test_*.py" -and
        $_.Name -notlike "*.pyc"
    } | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination $converterDest -Recurse -Force
    }
}

Write-Host "`n✅ 发布完成！所有文件已整合至: $(Resolve-Path $PublishDir)" -ForegroundColor Green
Write-Host "运行提示:"
Write-Host "  - 运行 Web 服务: ./$PublishDir/astra-server.exe"
Write-Host "  - 运行 CLI 工具: ./$PublishDir/astra-cli.exe"

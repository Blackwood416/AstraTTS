# AstraTTS 资源与发布整合打包脚本
param(
    [string]$Version,
    [string]$ReleaseDir = "releases"
)

$ErrorActionPreference = "Stop"

# 设置控制台输出编码为 UTF8，防止中文乱码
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

if ([string]::IsNullOrWhiteSpace($Version)) {
    $versionFile = Join-Path $PSScriptRoot "VERSION"
    if (-not (Test-Path $versionFile -PathType Leaf)) {
        throw "未找到版本文件: $versionFile"
    }
    $rawVersion = (Get-Content -Path $versionFile -Raw).Trim()
    if ([string]::IsNullOrWhiteSpace($rawVersion)) {
        throw "版本文件内容为空: $versionFile"
    }
    $Version = "v$($rawVersion -replace '^v', '')"
} elseif (-not $Version.StartsWith("v")) {
    $Version = "v$Version"
}

if (!(Test-Path $ReleaseDir)) {
    New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null
}

$7z_exe = "7z"
if (!(Get-Command $7z_exe -ErrorAction SilentlyContinue)) {
    if (Test-Path "$env:ProgramFiles\7-Zip\7z.exe") {
        $7z_exe = "$env:ProgramFiles\7-Zip\7z.exe"
    } else {
        $7z_exe = $null
    }
}

function Compress-WithProgress {
    param([string]$SourcePath, [string]$DestinationPath)
    if ($7z_exe) {
        Write-Host "  👉 正在使用 7-Zip 进行高速压缩..." -ForegroundColor DarkCyan
        & $7z_exe a -tzip "$DestinationPath" "$SourcePath" -bso0 -bsp1
        if ($LASTEXITCODE -ne 0) {
            throw "7-Zip 压缩失败 (exit code: $LASTEXITCODE)"
        }
    } else {
        Write-Host "  ⚠️ 未检测到 7-Zip，正使用系统自带压缩 (较慢且无进度条，请耐心等待)..." -ForegroundColor DarkGray
        Compress-Archive -Path $SourcePath -DestinationPath $DestinationPath -Force
    }
}

Write-Host "📦 开始打包 AstraTTS $Version 发布文件..." -ForegroundColor Cyan

# 打包 Windows 整合包 (win-x64 / win-arm64 / legacy publish)
$winTargets = @(
    @{ Dir = "publish-win-x64";   Zip = "$ReleaseDir/AstraTTS-$Version-win-x64.zip";   Label = "Windows (win-x64)" },
    @{ Dir = "publish-win-arm64"; Zip = "$ReleaseDir/AstraTTS-$Version-win-arm64.zip"; Label = "Windows (win-arm64)" },
    @{ Dir = "publish";           Zip = "$ReleaseDir/AstraTTS-$Version-win64.zip";     Label = "Windows (legacy publish)" }
)

$packedWin = $false
foreach ($target in $winTargets) {
    if (Test-Path $target.Dir) {
        $winZip = $target.Zip
        if (Test-Path $winZip) { Remove-Item $winZip -Force }
        Write-Host "`n正在压缩 $($target.Label) 整合包 -> $winZip ..." -ForegroundColor Yellow
        Compress-WithProgress -SourcePath "$($target.Dir)\*" -DestinationPath $winZip
        Write-Host "✅ $($target.Label) 整合包打包完成！" -ForegroundColor Green
        $packedWin = $true
    }
}

if (-not $packedWin) {
    Write-Host "`n⚠️ 未找到 publish-win-* 或 publish 目录，跳过打包 Windows。提示: 请先运行 .\publish.ps1" -ForegroundColor Yellow
}

# 打包独立资源包 (resources-minimal)
if (Test-Path "resources-minimal") {
    $resZip = "$ReleaseDir/AstraTTS-resources-minimal-$Version.zip"
    if (Test-Path $resZip) { Remove-Item $resZip -Force }
    Write-Host "`n正在压缩独立资源包 (resources-minimal) -> $resZip ..." -ForegroundColor Yellow
    Compress-WithProgress -SourcePath "resources-minimal" -DestinationPath $resZip
    Write-Host "✅ 独立资源包打包完成！" -ForegroundColor Green
} else {
    Write-Host "`n⚠️ 未找到 resources-minimal 目录，跳过打包核心资源。" -ForegroundColor Yellow
}

Write-Host "`n🎉 所有打包作业均已完成进入: $(Resolve-Path $ReleaseDir)" -ForegroundColor Cyan

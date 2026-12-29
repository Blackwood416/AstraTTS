param(
    [string]$Glslc = $env:GLSLC,
    [string]$ShaderDir = (Join-Path $PSScriptRoot "..\AstraTTS.Vulkan\Shaders\src"),
    [string]$OutDir = (Join-Path $PSScriptRoot "..\AstraTTS.Vulkan\Shaders\spv")
)
$ErrorActionPreference = "Stop"
if (-not $Glslc) {
    $cmd = Get-Command glslc.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Glslc = $cmd.Source }
    elseif (Test-Path "C:\VulkanSDK") {
        $Glslc = Get-ChildItem "C:\VulkanSDK" -Directory | Sort-Object Name -Descending |
            ForEach-Object { Join-Path $_.FullName "Bin\glslc.exe" } |
            Where-Object { Test-Path $_ } | Select-Object -First 1
    }
}
if (-not $Glslc -or -not (Test-Path $Glslc)) { throw "glslc.exe not found; install the Vulkan SDK or pass -Glslc" }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$files = Get-ChildItem $ShaderDir -Filter "*.comp" | Sort-Object Name
if (-not $files) { throw "No .comp shaders found in $ShaderDir" }
foreach ($f in $files) {
    $out = Join-Path $OutDir ($f.BaseName + ".spv")
    # SPIR-V 1.5 (vulkan1.2) miscompiles subgroup reductions in several CFM shaders on the
    # Intel Windows driver; keep SPIR-V 1.6 (Vulkan 1.3) until a verified workaround exists.
    & $Glslc -O -fshader-stage=compute --target-env=vulkan1.3 $f.FullName -o $out
    if ($LASTEXITCODE -ne 0) { throw "glslc failed for $($f.Name)" }
    $hash = (Get-FileHash $out -Algorithm SHA256).Hash
    Write-Host ("{0} -> {1} ({2} bytes, sha256 {3})" -f $f.Name, (Split-Path $out -Leaf), (Get-Item $out).Length, $hash)
}

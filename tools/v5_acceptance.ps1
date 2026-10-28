# AstraTTS V5 real-model acceptance runner (ASCII-only; test cases live in
# tools/v5_acceptance_cases.json so this script stays encoding-safe).
#
# Usage: powershell -ExecutionPolicy Bypass -File tools/v5_acceptance.ps1

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

$outDir = 'test_outputs\v5_acceptance'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$casesPath = Join-Path $PSScriptRoot 'v5_acceptance_cases.json'
$cases = Get-Content $casesPath -Raw -Encoding utf8 | ConvertFrom-Json

$results = @()
foreach ($c in $cases) {
    $wav = Join-Path $outDir ("{0}.wav" -f $c.id)
    Write-Host "=== [$($c.id)] $($c.text)" -ForegroundColor Cyan

    $sw = [Diagnostics.Stopwatch]::StartNew()
    & dotnet run --project AstraTTS.CLI -c Debug --no-build -- -c config.v5.yaml -o $wav -- $c.text 2>&1 |
        Select-Object -Last 1 | ForEach-Object { Write-Host "    $_" }
    $sw.Stop()

    $json = Join-Path $outDir ("{0}.json" -f $c.id)
    $acceptArgs = @()
    if ($c.PSObject.Properties.Name -contains 'accept') {
        foreach ($a in $c.accept) { $acceptArgs += @('--accept', $a) }
    }
    & python tools/verify_asr.py --audio $wav --text $c.text --model medium `
        --language $c.language --json_out $json @acceptArgs | Out-Null

    $report = Get-Content $json -Raw -Encoding utf8 | ConvertFrom-Json
    $report | Add-Member -NotePropertyName wall_ms -NotePropertyValue $sw.ElapsedMilliseconds -Force
    $results += $report
}

$summary = Join-Path $outDir 'summary.json'
$results | ConvertTo-Json -Depth 5 | Set-Content -Path $summary -Encoding utf8

Write-Host ""
Write-Host "=== summary ===" -ForegroundColor Green
foreach ($r in $results) {
    $mark = if ($r.passed) { 'PASS' } else { 'FAIL' }
    Write-Host ("[{0}] {1,-10} sr={2} dur={3,6:N2}s cer={4,6:N3} wall={5,6}ms" -f `
        $mark, (Split-Path $r.audio -Leaf), $r.sample_rate, $r.duration_sec, $r.cer, $r.wall_ms)
    Write-Host ("        asr: {0}" -f $r.asr_text)
}

$fail = ($results | Where-Object { -not $_.passed }).Count
Write-Host ""
Write-Host ("passed {0}/{1}; details: {2}" -f ($results.Count - $fail), $results.Count, $summary)
if ($fail -gt 0) { exit 1 }

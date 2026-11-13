# Phase 2: extra seeds (43, 44) for the variant chosen per architecture by src/select_final.py.
# Reads results/selection.json, so run `py -m src.select_final` first. 4 runs in total.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase2.ps1          (same options as phase 1:
#   -DryRun, -Epochs N, -LogDir logs). Safe to restart: finished runs are skipped.
# Why more seeds: one seed is one random draw; seeds 42/43/44 let us report mean +- spread and build the
# seed ensemble (src/ensemble.py). Seed 42 already exists from phase 1.
param(
    [int]$Epochs = 0,
    [switch]$DryRun,
    [string]$LogDir = "logs",
    [int[]]$Seeds = @(43, 44),
    [string]$Selection = "results\selection.json"
)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
. (Join-Path $PSScriptRoot "_runlib.ps1")

$selPath = $Selection
if (-not (Test-Path $selPath)) {
    Write-Host "results\selection.json not found. Run phase 1, then: py -m src.select_final" -ForegroundColor Red
    exit 1
}
$sel = Get-Content $selPath -Raw | ConvertFrom-Json
$runs = foreach ($arch in @("cnn", "lstm")) {
    $c = $sel.chosen.$arch
    if ($null -eq $c) { Write-Host "no choice for $arch in selection.json" -ForegroundColor Red; continue }
    Write-Host "$arch -> $($c.run): $($c.args -join ' ')"
    foreach ($s in $Seeds) {
        [pscustomobject]@{ name = "$($c.run)_s$s"; args = @($c.args) + @("--seed", "$s") }
    }
}

$total = [System.Diagnostics.Stopwatch]::StartNew()
$summary = Invoke-TrainingRuns -Runs $runs -LogDir $LogDir -Epochs $Epochs -DryRun:$DryRun
Write-Host "Phase 2 total: $([math]::Round($total.Elapsed.TotalMinutes, 1)) min"

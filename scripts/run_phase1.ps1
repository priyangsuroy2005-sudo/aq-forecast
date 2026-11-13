# Phase 1: the 6-run feature ladder (cnn_a/b/c, lstm_a/b/c), seed 42, one after another.
# Run definitions live in scripts/phase1_runs.json (also read by src/select_final.py).
#
# Start from the project root in your own PowerShell window:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase1.ps1
# Options:
#   -DryRun            show what would run / be skipped, train nothing
#   -Epochs 25         pass --epochs 25 (default: config.yaml, 40 epochs with early stopping)
#   -Only cnn_a,lstm_a run a subset
#   -LogDir logs       where <run>.log and <run>.done go
# Safe to restart: finished runs are skipped (see _runlib.ps1 for what "finished" means).
param(
    [int]$Epochs = 0,
    [switch]$DryRun,
    [string[]]$Only = @(),
    [string]$LogDir = "logs"
)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)      # project root, wherever the script is started from
. (Join-Path $PSScriptRoot "_runlib.ps1")

# With `powershell -File`, "-Only cnn_a,lstm_a" arrives as ONE string, so split on commas ourselves.
$Only = @($Only | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$def = Get-Content (Join-Path $PSScriptRoot "phase1_runs.json") -Raw | ConvertFrom-Json
$runs = foreach ($r in $def.runs) {
    if ($Only.Count -and ($Only -notcontains $r.name)) { continue }
    [pscustomobject]@{ name = $r.name; args = @($r.args) + @("--seed", "$($def.seed)") }
}
if (-not $runs) { Write-Host "No runs selected." -ForegroundColor Red; exit 1 }

$total = [System.Diagnostics.Stopwatch]::StartNew()
$summary = Invoke-TrainingRuns -Runs $runs -LogDir $LogDir -Epochs $Epochs -DryRun:$DryRun
Write-Host "Phase 1 total: $([math]::Round($total.Elapsed.TotalMinutes, 1)) min"
if (-not $DryRun) { Write-Host "Next: py -m src.select_final   then   powershell -ExecutionPolicy Bypass -File scripts\run_phase2.ps1" }

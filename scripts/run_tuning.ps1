# v1.1 tuning: one-factor-at-a-time runs from scripts/tuning_runs.json (docs/V1_1_PROTOCOL.md), single seed 42,
# for cnn and lstm (7 runs each), one after another. Same runner as phase 1 (_runlib.ps1).
#
# Start from the project root in your own PowerShell window:
#   powershell -ExecutionPolicy Bypass -File scripts\run_tuning.ps1
# Options:
#   -DryRun            show what would run / be skipped, train nothing
#   -Epochs 25         pass --epochs 25 (default: config.yaml, 40 epochs with early stopping)
#   -Only cnn_base,lstm_fl1.5   run a subset (names = <arch>_<id> from tuning_runs.json)
#   -LogDir logs       where <run>.log and <run>.done go
#   -Confirm           run ONLY the confirmation run(s) listed as pending in results\tuning_selection.json
#                      (written by `py -m src.select_tuning`), then run `py -m src.select_tuning --confirm`
#   -AllowOverwrite    skip the check that the v1 outputs were moved to archive_v1_0\ (see _runlib.ps1)
# Safe to restart: finished runs are skipped (see _runlib.ps1 for what "finished" means).
param(
    [int]$Epochs = 0,
    [switch]$DryRun,
    [string[]]$Only = @(),
    [string]$LogDir = "logs",
    [switch]$Confirm,
    [switch]$AllowOverwrite
)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)      # project root, wherever the script is started from
. (Join-Path $PSScriptRoot "_runlib.ps1")
if (-not $DryRun) { Assert-V1Archived -AllowOverwrite:$AllowOverwrite }

$Only = @($Only | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$def = Get-Content (Join-Path $PSScriptRoot "tuning_runs.json") -Raw | ConvertFrom-Json

if ($Confirm) {
    $selPath = "results\tuning_selection.json"
    if (-not (Test-Path $selPath)) {
        Write-Host "$selPath not found. Run the tuning runs, then: py -m src.select_tuning" -ForegroundColor Red; exit 1
    }
    $sel = Get-Content $selPath -Raw | ConvertFrom-Json
    $runs = foreach ($arch in $def.architectures) {
        $a = $sel.architectures.$arch
        if ($null -eq $a -or $a.status -ne "needs_confirmation") {
            Write-Host "$arch : no confirmation run needed (status: $($a.status))"; continue
        }
        [pscustomobject]@{ name = "$($arch)_combined"; args = @($a.combined.args) + @("--seed", "$($def.seed)") }
    }
} else {
    $runs = foreach ($arch in $def.architectures) {
        foreach ($ch in $def.changes) {
            $name = "$($arch)_$($ch.id)"
            if ($Only.Count -and ($Only -notcontains $name)) { continue }
            [pscustomobject]@{ name = $name; args = @("--model", $arch) + @($def.common) + @($ch.args) + @("--seed", "$($def.seed)") }
        }
    }
}
if (-not $runs) { Write-Host "No runs selected." -ForegroundColor Yellow; exit 0 }

$total = [System.Diagnostics.Stopwatch]::StartNew()
$summary = Invoke-TrainingRuns -Runs @($runs) -LogDir $LogDir -Epochs $Epochs -DryRun:$DryRun
Write-Host "Tuning total: $([math]::Round($total.Elapsed.TotalMinutes, 1)) min"
if (-not $DryRun) {
    if ($Confirm) { Write-Host "Next: py -m src.select_tuning --confirm" }
    else { Write-Host "Next: py -m src.select_tuning   (validation cities only)" }
}

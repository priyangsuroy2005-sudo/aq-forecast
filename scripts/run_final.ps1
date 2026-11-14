# v1.1 final runs (docs/V1_1_PROTOCOL.md): seeds 42, 43, 44 for both architectures, for
#   - the configuration chosen by src/select_tuning.py (results\tuning_selection.json), and
#   - the v1 BASELINE configuration (the 'base' entry of scripts\tuning_runs.json = v1 method on the v1.1 split).
# Runs whose checkpoint already exists with a .done marker (also under another run name, e.g. the tuning run with
# seed 42) are skipped, so nothing identical is trained twice. Same logging and resume behaviour as phase 1.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_final.ps1            (options: -DryRun, -Epochs N,
#   -LogDir logs, -Seeds 42,43,44, -AllowOverwrite). Safe to restart.
param(
    [int]$Epochs = 0,
    [switch]$DryRun,
    [string]$LogDir = "logs",
    [int[]]$Seeds = @(42, 43, 44),
    [string]$Selection = "results\tuning_selection.json",
    [switch]$AllowOverwrite
)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
. (Join-Path $PSScriptRoot "_runlib.ps1")
if (-not $DryRun) { Assert-V1Archived -AllowOverwrite:$AllowOverwrite }

if (-not (Test-Path $Selection)) {
    Write-Host "$Selection not found. Run the tuning, then: py -m src.select_tuning" -ForegroundColor Red; exit 1
}
$sel = Get-Content $Selection -Raw | ConvertFrom-Json
$def = Get-Content (Join-Path $PSScriptRoot "tuning_runs.json") -Raw | ConvertFrom-Json
$base = $def.changes | Where-Object { $_.factor -eq "base" } | Select-Object -First 1

$runs = @()
$seen = @{}
foreach ($arch in $def.architectures) {
    $a = $sel.architectures.$arch
    if ($null -eq $a -or $null -eq $a.chosen) {
        Write-Host "$arch has no final choice in $Selection (status: $($a.status)). Finish the confirmation run and" -ForegroundColor Red
        Write-Host "run: py -m src.select_tuning --confirm" -ForegroundColor Red
        exit 1
    }
    Write-Host "$arch chosen -> $($a.chosen.name): $($a.chosen.args -join ' ')"
    $baseArgs = @("--model", $arch) + @($def.common) + @($base.args)
    foreach ($kind in @("chosen", "base")) {
        $trainArgs = if ($kind -eq "chosen") { @($a.chosen.args) } else { $baseArgs }
        foreach ($s in $Seeds) {
            $full = $trainArgs + @("--seed", "$s")
            $ck = Get-CheckpointPath $full
            if ($seen.ContainsKey($ck)) {                         # chosen == base: train it once
                Write-Host "  $arch $kind seed $s = same checkpoint as $($seen[$ck]) (listed once)" -ForegroundColor DarkGray
                continue
            }
            $name = "final_$($arch)_$($kind)_s$s"
            $seen[$ck] = $name
            $runs += [pscustomobject]@{ name = $name; args = $full }
        }
    }
}

$total = [System.Diagnostics.Stopwatch]::StartNew()
$summary = Invoke-TrainingRuns -Runs $runs -LogDir $LogDir -Epochs $Epochs -DryRun:$DryRun
Write-Host "Final runs total: $([math]::Round($total.Elapsed.TotalMinutes, 1)) min"
if (-not $DryRun) { Write-Host "Next (Prompt D): ensembles and the decision on the validation cities only." }

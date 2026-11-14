# Shared runner for run_phase1.ps1 / run_phase2.ps1 (dot-sourced; not meant to be run on its own).
# Windows PowerShell 5.1 compatible.
#
# Why each piece exists:
# - "Skip if finished": train.py saves the best-so-far checkpoint after EVERY improving epoch, so a
#   checkpoint file alone does not prove the run finished (an interrupted run leaves one too). A run is
#   therefore skipped only if its checkpoint exists AND a <run>.done marker written after a successful exit
#   exists AND that marker was made with the same --epochs setting. A half-finished run is retrained from
#   scratch (train.py always starts fresh and overwrites its own checkpoint).
# - cmd /c "... 2>&1": cmd merges Python's stderr into stdout BEFORE PowerShell sees it. In PS 5.1, piping
#   stderr of a native program directly would wrap every warning line in a red NativeCommandError.
# - py -u: unbuffered output, so log lines appear while an epoch finishes, not at the very end.
# - Every log line gets a [HH:mm:ss] prefix, so seconds per epoch can be read straight from the log.

# v1.1: is there ANY .done marker in $LogDir (whatever its run name) that recorded this checkpoint with the same
# epochs setting? Why: the same configuration + seed can appear under two run names (the tuning base run and the
# final baseline seed 42, or the chosen tuning run and the final seed 42). Training is deterministic, so retraining
# it would only cost time and overwrite an identical checkpoint.
function Find-DoneMarkerFor([string]$LogDir, [string]$Ckpt, [string]$EpochTag) {
    if (-not (Test-Path $LogDir)) { return $null }
    $full = [System.IO.Path]::GetFullPath($Ckpt)
    foreach ($f in Get-ChildItem -Path $LogDir -Filter "*.done" -ErrorAction SilentlyContinue) {
        try { $m = Get-Content $f.FullName -Raw | ConvertFrom-Json } catch { continue }
        if ($null -eq $m.checkpoint) { continue }
        try { $mfull = [System.IO.Path]::GetFullPath([string]$m.checkpoint) } catch { continue }
        if (($mfull -eq $full) -and ($m.epochs -eq $EpochTag)) { return $f.Name }
    }
    return $null
}

# v1.1 safety: the v1.1 base configuration has the SAME checkpoint name as v1's cnn_b / lstm_b seed 42. Training v1.1
# while the v1 checkpoints are still in checkpoints/ would overwrite them. Prompt C moves v1 outputs to archive_v1_0/.
function Assert-V1Archived([switch]$AllowOverwrite) {
    if ($AllowOverwrite) { return }
    if (-not (Test-Path "archive_v1_0")) {
        Write-Host "REFUSED: archive_v1_0\ does not exist. Move the v1 checkpoints/, results/ and data\processed\ into" -ForegroundColor Red
        Write-Host "archive_v1_0\ first (v1.1 runs would overwrite v1 checkpoints with the same name)." -ForegroundColor Red
        Write-Host "Override with -AllowOverwrite only if you are sure." -ForegroundColor Red
        exit 1
    }
}

function Get-CheckpointPath([string[]]$TrainArgs) {
    $p = & py -m src.ckpt_name @TrainArgs
    if ($LASTEXITCODE -ne 0) { throw "could not resolve checkpoint name for: $($TrainArgs -join ' ')" }
    return $p.Trim()
}

function Invoke-TrainingRuns {
    param(
        [Parameter(Mandatory)] [object[]]$Runs,       # objects with .name and .args (string[], incl. --seed)
        [string]$LogDir = "logs",
        [int]$Epochs = 0,                             # 0 = use config.yaml (40); >0 passes --epochs N
        [switch]$DryRun
    )
    New-Item -ItemType Directory -Force $LogDir | Out-Null
    $epochTag = if ($Epochs -gt 0) { "$Epochs" } else { "config" }
    $summary = @()

    foreach ($run in $Runs) {
        $name = $run.name
        $trainArgs = @($run.args)
        if ($Epochs -gt 0) { $trainArgs += @("--epochs", "$Epochs") }
        $log = Join-Path $LogDir "$name.log"
        $done = Join-Path $LogDir "$name.done"
        try { $ckpt = Get-CheckpointPath $run.args } catch { $ckpt = $null }

        if ($null -eq $ckpt) {
            Write-Host "[$name] FAILED: invalid arguments ($($run.args -join ' '))" -ForegroundColor Red
            $summary += [pscustomobject]@{run = $name; status = "FAILED (bad args)"; minutes = 0; checkpoint = ""}
            continue
        }
        if ((Test-Path $ckpt) -and (Test-Path $done)) {
            $marker = Get-Content $done -Raw | ConvertFrom-Json
            if ($marker.epochs -eq $epochTag) {
                Write-Host "[$name] skipped: already finished ($ckpt)" -ForegroundColor DarkGray
                $summary += [pscustomobject]@{run = $name; status = "skipped (done)"; minutes = 0; checkpoint = $ckpt}
                continue
            }
        }
        if (Test-Path $ckpt) {
            $other = Find-DoneMarkerFor $LogDir $ckpt $epochTag
            if ($null -ne $other) {
                Write-Host "[$name] skipped: same checkpoint already finished under $other ($ckpt)" -ForegroundColor DarkGray
                $summary += [pscustomobject]@{run = $name; status = "skipped (done as $($other -replace '\.done$',''))"; minutes = 0; checkpoint = $ckpt}
                continue
            }
        }
        if ((Test-Path $ckpt) -and -not (Test-Path $done)) {
            Write-Host "[$name] checkpoint exists but no .done marker -> earlier run was interrupted; retraining" -ForegroundColor Yellow
        }

        $cmdline = "py -u -m src.train " + (($trainArgs | ForEach-Object { "`"$_`"" }) -join " ")
        Write-Host "`n[$name] $cmdline" -ForegroundColor Cyan
        Write-Host "[$name] log: $log   checkpoint: $ckpt"
        if ($DryRun) {
            $summary += [pscustomobject]@{run = $name; status = "dry run"; minutes = 0; checkpoint = $ckpt}
            continue
        }

        Remove-Item $done -ErrorAction SilentlyContinue
        "[$((Get-Date).ToString('HH:mm:ss'))] START $cmdline" | Set-Content -Path $log -Encoding utf8
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        cmd /c "$cmdline 2>&1" | ForEach-Object {
            $line = "[$((Get-Date).ToString('HH:mm:ss'))] $_"
            Write-Host $line
            Add-Content -Path $log -Value $line -Encoding utf8
        }
        $code = $LASTEXITCODE
        $sw.Stop()
        $min = [math]::Round($sw.Elapsed.TotalMinutes, 1)
        "[$((Get-Date).ToString('HH:mm:ss'))] END exit code $code after $min min" | Add-Content -Path $log -Encoding utf8

        if ($code -eq 0 -and (Test-Path $ckpt)) {
            @{run = $name; checkpoint = $ckpt; epochs = $epochTag; finished = (Get-Date).ToString("s"); minutes = $min} |
                ConvertTo-Json | Set-Content -Path $done -Encoding utf8
            Write-Host "[$name] finished in $min min" -ForegroundColor Green
            $summary += [pscustomobject]@{run = $name; status = "finished"; minutes = $min; checkpoint = $ckpt}
        } else {
            Write-Host "[$name] FAILED (exit code $code). Last lines of $($log):" -ForegroundColor Red
            Get-Content $log -Tail 15 | ForEach-Object { Write-Host "    $_" -ForegroundColor Red }
            $summary += [pscustomobject]@{run = $name; status = "FAILED (exit $code)"; minutes = $min; checkpoint = $ckpt}
        }
    }

    Write-Host "`n===== SUMMARY =====" -ForegroundColor Cyan
    $summary | Format-Table run, status, minutes, checkpoint -AutoSize | Out-String -Width 220 | Write-Host
    $failed = @($summary | Where-Object { $_.status -like "FAILED*" })
    if ($failed.Count) { Write-Host "$($failed.Count) run(s) failed: $(($failed | ForEach-Object run) -join ', ')" -ForegroundColor Red }
    return $summary
}

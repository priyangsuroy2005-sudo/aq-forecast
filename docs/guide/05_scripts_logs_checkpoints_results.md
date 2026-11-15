# 05 Scripts, logs, checkpoints, results, archives and `.gitignore`

## 30-second explanation
Training runs are started by PowerShell scripts that read their run lists from JSON files. A run is skipped only if its checkpoint **and** a `.done` marker with the same epochs setting exist, so an interrupted run is retrained, never trusted. The v1.1 scripts refuse to start unless the v1 outputs were moved into `archive_v1_0/` first, because the v1.1 baseline has the same checkpoint name as v1's. Checkpoint names encode every setting. `results/` holds the v1.1 tables, figures, the decision file and the final report. Data, logs, caches, archives and non-final checkpoints are git-ignored.

---

## 1. `scripts/`

| File | What it runs | Flags |
|---|---|---|
| `_runlib.ps1` | Shared functions; dot-sourced, not run on its own. `Find-DoneMarkerFor`, `Assert-V1Archived`, `Get-CheckpointPath` (calls `py -m src.ckpt_name`), `Invoke-TrainingRuns` (the runner). | — |
| `phase1_runs.json` | v1 ladder: `cnn_a/b/c`, `lstm_a/b/c`, seed 42. a = `--residual --demean pressure,temperature,humidity`; b = a + `--window-scale`; c = b + `--future weather --future-noise 0.25`. Read by `run_phase1.ps1` and `select_final.py`. | — |
| `run_phase1.ps1` | v1: the 6 ladder runs. | `-Epochs N`, `-DryRun`, `-Only a,b`, `-LogDir logs` |
| `run_phase2.ps1` | v1: seeds 43 and 44 of the variant chosen per architecture in `results/selection.json`. | `-Epochs`, `-DryRun`, `-LogDir`, `-Seeds 43,44`, `-Selection` |
| `tuning_runs.json` | v1.1: `seed 42`, `margin 0.02`, `common = --residual --window-scale --demean pressure,temperature,humidity`, 7 changes: `base`, `fl1.5`, `fl5` (factor scale_floor), `lr3e-4`, `do0.3`, `wd1e-4`, `h32`; architectures cnn and lstm. | — |
| `run_tuning.ps1` | v1.1: 14 tuning runs (`<arch>_<id>`), or with `-Confirm` only the pending confirmation run(s) from `results/tuning_selection.json` (`<arch>_combined`). | `-DryRun`, `-Epochs`, `-Only`, `-LogDir`, `-Confirm`, `-AllowOverwrite` |
| `run_final.ps1` | v1.1: for each architecture, the **chosen** configuration (from `tuning_selection.json`) and the **base** configuration, seeds 42, 43, 44. A checkpoint already listed (chosen = base, or seed 42 already trained in tuning) is listed once. Run names `final_<arch>_<chosen|base>_s<seed>`. | `-Epochs`, `-DryRun`, `-LogDir`, `-Seeds 42,43,44`, `-Selection`, `-AllowOverwrite` |

### The resume rule (`Invoke-TrainingRuns`)
For each run:
1. Resolve the checkpoint path with `py -m src.ckpt_name <args>`. If the arguments are invalid, the run is FAILED (bad args).
2. **Skip** if the checkpoint exists **and** `logs/<run>.done` exists **and** the marker's `epochs` equals this call's epoch tag (`"config"` or the `-Epochs` number).
3. **v1.1:** also skip if **any** `.done` marker in the log folder recorded the same checkpoint with the same epoch tag (`Find-DoneMarkerFor`). Example: the tuning base run and the final baseline seed 42 are the same checkpoint. Training is deterministic, so retraining would only waste time.
4. If the checkpoint exists without a marker, the earlier run was interrupted and it is retrained from scratch.
5. Run `py -u -m src.train ...` through `cmd /c "... 2>&1"`. This avoids PowerShell 5.1 wrapping stderr lines as red errors. Every line gets a `[HH:mm:ss]` prefix and goes to the screen and to `logs/<run>.log`.
6. On exit code 0 with the checkpoint present, write `logs/<run>.done` as JSON: `run`, `checkpoint`, `epochs`, `finished`, `minutes`.
7. Print a summary table at the end.

**Why the marker:** `train.py` saves the best-so-far checkpoint after every improving epoch, so a checkpoint file alone does not prove a run finished.

### The archive guard (`Assert-V1Archived`)
`run_tuning.ps1` and `run_final.ps1` (not in `-DryRun`) stop with "REFUSED: archive_v1_0\ does not exist..." unless `archive_v1_0/` exists or `-AllowOverwrite` is given. Reason: the v1.1 base configuration has the same checkpoint name as v1's `cnn_b`/`lstm_b` seed 42, so v1.1 training would overwrite v1 checkpoints.

---

## 2. `logs/` (git-ignored; local only)
- `logs/<run>.log`: the full console output with timestamps, starting with `START <command>` and ending with `END exit code N after M min`.
- `logs/<run>.done`: the JSON marker above.
- **Naming:** v1 `cnn_a`, `cnn_b`, `cnn_c`, `lstm_a`, `lstm_b`, `lstm_c`, `cnn_b_s43`, ...; v1.1 tuning `cnn_base`, `cnn_fl1.5`, ..., `lstm_combined`; v1.1 final `final_cnn_chosen_s43`, `final_cnn_base_s44`, ...
- **Count:** there are 66 files locally, i.e. 33 runs. The v1 markers record an older local project folder (a OneDrive desktop copy) as the checkpoint path; `docs/V1_FACTS.md` explains that the training ran in a different folder.
- **Run times (from `.done`):**
  - v1 phase 1: 2026-11-13 12:10–13:17.
  - v1 phase 2: 15:05–15:13.
  - v1.1 tuning: 2026-11-14 20:15 to 2026-11-15 00:33 (including `lstm_combined`).
  - v1.1 final seeds: 00:50–02:43.

---

## 3. `checkpoints/`

### Decoding a file name
`<model>[_res][_ws][_fut[-n<x>]][_no-<groups>][_dm-<groups>][_lr<x>][_do<x>][_h<n>][_wd<x>][_fl<x>][_aug]_s<seed>.pt` (guide 02, §6.2).

Example: `lstm_res_ws_dm-pressure-temperature-humidity_h32_wd0.0001_fl1.5_s42.pt` decodes as:
- LSTM, residual target, window scaling;
- pressure, temperature and humidity demeaned;
- hidden 32, weight decay 0.0001, scale floor 1.5;
- seed 42 (lr 0.001 and dropout 0.1 are defaults, so they are not in the name).

### Tracked (shipped) checkpoints: the v1.1 final models = retrained v1 baseline configuration

| File | Role |
|---|---|
| `lstm_res_ws_dm-pressure-temperature-humidity_s42/s43/s44.pt` | **headline** ensemble (+ shrinkage applied post-hoc) and the **demo** model (no shrinkage) |
| `cnn_res_ws_dm-pressure-temperature-humidity_s42/s43/s44.pt` | the other final architecture |

### Local, git-ignored checkpoints (23 files in `checkpoints/` in total)

| Kind | Files |
|---|---|
| **v1.1 baseline** (the shipped six; seed 42 is also the tuning `base` run) | `{cnn,lstm}_res_ws_dm-pressure-temperature-humidity_s{42,43,44}` |
| **Tuned, chosen by `select_tuning`, 3 seeds** (lost amendment b) | `cnn_res_ws_dm-pressure-temperature-humidity_do0.3_s{42,43,44}`, `lstm_res_ws_dm-pressure-temperature-humidity_fl1.5_s{42,43,44}` |
| **Tuning-only, seed 42** | cnn: `_fl1.5`, `_fl5`, `_lr0.0003`, `_wd0.0001`, `_h32`; lstm: `_do0.3`, `_fl5`, `_lr0.0003`, `_wd0.0001`, `_h32` |
| **Confirmation run** (tuning-only) | `lstm_res_ws_dm-pressure-temperature-humidity_h32_wd0.0001_fl1.5_s42` |

v1 checkpoints (the `a`, `b` and `c` variants) are in `archive_v1_0/checkpoints/`.

---

## 4. `results/` (tracked files)

**H** = a headline file (the result or rule you quote). `<key>` = `<variant>_ens42-43-44`, with `_shrink` appended for shrunk versions.

| File family | Content | Made by |
|---|---|---|
| **H** `FINAL_RESULTS_v1_1.md` | the final report: decisions, validation and test tables, per seed, lead blocks, per city, onset, bootstrap, same_test, v1.0 comparison, findings, limitations | `src/tools/write_final_v1_1.py` |
| **H** `headline_decision_v1_1.txt` | validation-only decision (steps 8, 9a, 9b, 9c, DECISION) | `src/tools/decide_v1_1.py` |
| `tuning_selection.json` | tuning table, adopted settings, confirmation, chosen args, files opened | `src/select_tuning.py` |
| `train_log_<tag>.csv` (23) | per-epoch losses and the selection metric of every v1.1 training run | `src/train.py` |
| `ensemble_<key>_valcity.csv`, `..._same_test-heldout.csv`, blend `..._valcity/_same_test/_heldout.csv` | per-seed, mean-of-seeds and ensemble MAE + coverage. The `_do0.3` and `_fl1.5` files are the tuned ensembles used in amendment (b). | `src/ensemble.py`, `src/blend.py` |
| `calibration_<variant>.json` (lstm, cnn, blend) | CQR offsets (24 smoothed + raw), level, n, fitted on valcity | `src/calibrate.py` |
| `calibration_report_<variant>.csv` / `..._valcity.csv` | coverage and width before/after per group | `src/calibrate.py` |
| `shrink_<variant>.json` (lstm, cnn, blend) | 24 shrinkage weights (smoothed, raw, clipped), fitted on valcity | `src/shrink.py` |
| `event_metrics_<key>[_shrink].csv` | onset scores per group × threshold × rule | `src/event_metrics.py` |
| `lead_mae_<key>[_shrink].csv` | MAE for hours 1–12 / 13–24 / all | `src/event_metrics.py` |
| `per_city_<key>[_shrink].csv` | per-city MAE, bias, persistence MAE, skill | `src/event_metrics.py` |
| **H** `summary_table.csv/.md` | every variant ± shrink and the baselines × groups: MAE, RMSE, skill, coverage raw/calibrated, width, onset F1 at 55.5 | `src/compare_variants.py` |
| **H** `bootstrap_ci_v1_1.csv/.md` | day-block bootstrap intervals (see the label issue in guide 03, §10) | `src/bootstrap_ci.py --out bootstrap_ci_v1_1` |
| `mae_by_horizon_{heldout,valcity,same_test}.png`, `per_city_mae.png`, `example_forecast.png` | figures of the plain ensembles (LSTM main, CNN, blend) | `src/figures.py` |

**Git-ignored in `results/`:**
- `results/predictions/` (14 cached `.npz` files locally);
- `results/live_checks/`.

**Not present for v1.1:** `baseline_results.csv`, `deep_results*.csv` and `selection.json` (v1 versions are in `archive_v1_0/results/` and tag `v1.0`).

---

## 5. Archives (git-ignored, local only)
- **`archive_v1_0/`:** the v1 outputs, moved there before v1.1 training (the "Prompt C" step):
  - `checkpoints/`: 10 v1 checkpoints, a/b/c variants;
  - `results/`: v1 `FINAL_RESULTS.md`, `headline_decision.txt`, `selection.json`, `bootstrap_ci.*`, v1 tables, train logs, `predictions/`, `live_checks/`;
  - `data/processed/`: the v1 window files.
  - `write_final_v1_1.py` reads `archive_v1_0/results/summary_table.csv` for the v1.0 rows.
- **`archive_6city/`:** an earlier stage of the project, before v1.
  - `checkpoints/`: old naming `<tag>_seed42.pt`, e.g. `cnn_res_no-month_seed42.pt`.
  - `processed/`: old file names `train/val/test_seen/test_unseen.npz` (the `LEGACY_SETS` in `windows.py`).
  - `results/`: baseline/deep results and train logs.
  - **CHECK:** the name suggests the original 6 cities (beijing, los_angeles, london, lahore, bangkok, santiago, listed as "the original six" in `draw_test_cities.py`); this is not documented elsewhere.

---

## 6. What is git-ignored and why (`.gitignore`)

| Pattern | Why |
|---|---|
| `__pycache__/`, `*.py[cod]`, `*.egg-info/`, `.pytest_cache/`, `.ipynb_checkpoints/` | build and cache files |
| `.venv/`, `venv/`, `.env`, `.streamlit/secrets.toml` | environments and **secrets** (the API key) |
| `logs/`, `*.log`, `archive_*/` | local run logs and archives (large, personal paths) |
| `data/raw/*/*`, `data/interim/*`, `data/processed/*` (but `.gitkeep` kept) | data is large and can be re-downloaded; provider licences vary |
| `checkpoints/*` except the listed final files | only the final models are shipped |
| `results/*` except `*.csv`, `*.md`, `*.json`, `*.png`, `headline_decision.txt`, `headline_decision_v1_1.txt` | keep tables, figures and decision files |
| `results/predictions/`, `results/live_checks/` | caches and personal live checks |
| `.DS_Store`, `Thumbs.db`, `desktop.ini`, `.vscode/`, `.idea/`, `*.swp`, `*~` | OS and editor files |

**Known issues in `.gitignore`:**
- The comment still says "cnn_b, lstm_b: seeds 42/43/44; cnn_c, lstm_c: seed 42" (v1 wording).
- Two exceptions (`cnn_res_ws_fut_..._s42.pt`, `lstm_res_ws_fut_..._s42.pt`) name v1 future-weather checkpoints that are no longer in `checkpoints/` (they were deleted in commit `53eb4f8` and are in `archive_v1_0/`).

---

## Glossary for this part
- **Dot-sourcing:** `. file.ps1` runs a PowerShell file in the current scope, so its functions become available.
- **Epoch tag:** `"config"` (40 epochs from config.yaml) or the number given with `-Epochs`; stored in `.done`.
- **Dry run:** show what would run or be skipped, without training.
- **Chosen vs base (run_final):** the configuration picked by `select_tuning` vs the v1 baseline configuration.
- **Confirmation run:** `lstm_combined`, base + all three adopted LSTM settings.
- **Headline file:** a file whose numbers or rules the report quotes as the result.

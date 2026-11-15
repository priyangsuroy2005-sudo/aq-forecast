# 00 Overview: the whole project on one page

This guide was written on 2026-11-15 from the code on branch `v1.1` (tag `v1.1`, commit `6e33fb4`).
Every statement was checked against the files. Anything that could not be checked is marked **CHECK**.
All result numbers come from `results/FINAL_RESULTS_v1_1.md`, unless another file is named.

Guide files:

| File | Covers |
|---|---|
| `00_overview.md` | data flow, folder tree, v1.0 vs v1.1, glossary |
| `01_data_pipeline.md` | download, clean, features, split, windows, `utils`, the `data/` folders and the `.npz` arrays |
| `02_models_and_training.md` | loss, models, `train.py`, checkpoint names, window scaling, seeds |
| `03_evaluation.md` | baselines, metrics, ensemble, calibration, shrinkage, blend, bootstrap, selection, sanity checks, `src/tools/` |
| `04_app_and_live.md` | `live.py`, `forecast_weather.py`, the dashboard, `band_text.py` |
| `05_scripts_logs_checkpoints_results.md` | `scripts/`, `logs/`, `checkpoints/`, `results/`, archives, `.gitignore` |
| `06_tests.md` | every test, and the 9 sanity checks |
| `07_docs_and_protocol.md` | `docs/`, the pre-registration timeline, change log, known issues |
| `08_viva_questions.md` | 60+ examiner questions with short answers |

---

## 30-second explanation

The project forecasts hourly PM2.5 (fine particulate air pollution) for the next 24 hours, for any city.
- **Input:** the past 72 hours of PM2.5 and weather.
- **Output:** three curves, the 10th, 50th and 90th percentiles, so you get a best guess and an 80% band.
- **Models:** an LSTM and a dilated 1-D CNN (PyTorch), each trained with 3 seeds and averaged.
- **Test:** they are tested on whole cities never used for training or choosing (almaty, chicago, houston).
- **Result:** the pre-registered headline model beats "tomorrow = now" (persistence) by 13.2% MAE.
- **App:** a Streamlit dashboard turns a forecast into a US EPA health band and quotes official EPA/AirNow advice.

---

## 1. Data flow, step by step

All commands run from the project root. Every step reads `config.yaml` (via `src/utils.load_config`).

1. **`py -m src.tools.scan_cities`** (optional; run once before choosing cities).
   - Reads: the OpenAQ API (needs `OPENAQ_API_KEY`).
   - Writes: `docs/scan_results.csv`, an estimate of PM2.5 coverage per candidate city.
2. **`py -m src.download_pm25`**
   - Reads: `config.yaml` cities and dates, the OpenAQ v3 API.
   - Writes: `data/raw/pm25/<city>.csv` (`datetime,pm25`, UTC).
   - Cities that already have a file are skipped.
3. **`py -m src.download_weather`**
   - Reads: `config.yaml`, the Open-Meteo archive API (ERA5-based).
   - Writes: `data/raw/weather/<city>.csv` with 6 weather columns.
4. **`py -m src.tools.check_data`** (optional): prints rows, dates and median/max PM2.5 per city. Writes nothing.
5. **`py -m src.tools.draw_test_cities`**: run ONCE, before any v1.1 training.
   - Reads: `data/raw/pm25/*.csv` (row counts only) and `config.yaml`.
   - Writes: `docs/draw_log_v1_1.txt`.
   - The user then copied `held_out` and `val_cities` into `config.yaml` by hand.
6. **`py -m src.clean`**
   - Reads: `data/raw/pm25/<city>.csv` and `data/raw/weather/<city>.csv`.
   - Writes: `data/interim/<city>.csv`. This is the weather left-joined with PM2.5, with impossible values and 24-hour flat lines set to NaN, and gaps of 3 hours or less interpolated.
7. **`py -m src.windows`**
   - Reads: `data/interim/*.csv`.
   - Adds features (`src/features.py`) and splits by city and time (`src/split.py`).
   - Fits the scaler on the training slice only.
   - Writes: `data/processed/{train,same_val,same_test,valcity,heldout}.npz` and `data/processed/scaler.json`.
8. **`py -m src.sanity_checks`**
   - Reads: `data/interim`, `data/processed` (never `heldout.npz` windows), `checkpoints/`.
   - Prints PASS/FAIL for 9 checks. Must print "9/9 checks passed".
9. **Training**
   - Runs: `scripts/run_tuning.ps1`, then `py -m src.select_tuning`, then `scripts/run_final.ps1`. Each run calls `py -m src.train ...`.
   - Reads: `data/processed/train.npz`, `same_val.npz`, `valcity.npz`, `scaler.json`.
   - Writes: `checkpoints/<tag>.pt`, `results/train_log_<tag>.csv`, `logs/<run>.log` and `logs/<run>.done`.
   - `select_tuning` writes `results/tuning_selection.json`.
10. **Post-hoc, validation only.** Each tool runs with `--groups valcity` where it has the flag.
    - Runs: `src.ensemble`, `src.calibrate`, `src.shrink` and `src.blend`.
    - Reads: checkpoints and `valcity.npz`.
    - Writes: `results/predictions/*.npz` (cache), `results/ensemble_*`, `results/calibration_*` and `results/shrink_*`.
11. **`py -m src.tools.decide_v1_1`**
    - Reads: the validation predictions only. It patches `posthoc.load_group` so that opening `heldout` raises an error.
    - Writes: `results/headline_decision_v1_1.txt`, committed as `51d12be`.
12. **Test cities, scored once.**
    - Runs: `src.ensemble --groups same_test heldout`, `src.blend --groups heldout`, `src.event_metrics --shrink both`, `src.compare_variants --shrink both`, `src.bootstrap_ci --shrink both --out bootstrap_ci_v1_1` and `src.figures`.
    - Writes: `results/summary_table.*`, `event_metrics_*`, `lead_mae_*`, `per_city_*`, `bootstrap_ci_v1_1.*`, `mae_by_horizon_*.png`, `per_city_mae.png` and `example_forecast.png`.
13. **`py -m src.tools.write_final_v1_1`**
    - Reads: the result files above, plus `archive_v1_0/results/summary_table.csv` for the v1.0 rows.
    - Writes: `results/FINAL_RESULTS_v1_1.md`, from `src/tools/final_v1_1_template.md`.
14. **`py -m src.make_samples`** (optional)
    - Reads: `data/interim`.
    - Writes: `data/sample/{bangkok,lahore,santiago}.csv`, the offline demo files.
15. **`streamlit run src/app/dashboard.py`**
    - Reads: `checkpoints/` (the demo model), `config.yaml`, `results/headline_decision_v1_1.txt`, `results/FINAL_RESULTS_v1_1.md` and `data/sample/`.
    - In live mode it also calls the internet (Open-Meteo, and OpenAQ with the key).
    - Writes: nothing.
16. **`py -m src.live <city> [--save]` and `--check <file>`.** This is the command-line live mode.
    - With `--save`, it writes `results/live_checks/<city>_<time>.json`, which is git-ignored.

```
download_pm25 + download_weather -> clean -> windows -> train -> checkpoints/*.pt
                                                          |
             ensemble / calibrate / shrink / blend  <-----+-----> dashboard + live.py
                          |
       decide_v1_1 (validation only) -> test scoring -> write_final_v1_1 -> FINAL_RESULTS_v1_1.md
```

---

## 2. Folder tree (tracked files and folders; one line each)

```
aq-forecast/
├── .env.example                 documents the one secret, OPENAQ_API_KEY (never loaded automatically)
├── .gitignore                   what git ignores: data, logs, archives, non-final checkpoints, caches
├── LICENSE                      MIT licence; author line is a placeholder "[AUTHOR NAMES]"
├── README.md                    v1.1 project description, how to run, headline result, limitations
├── config.yaml                  all settings: 26 cities, dates, split, windows, cleaning, training, alerts, demo model
├── requirements.txt             8 pinned packages (matplotlib, numpy, pandas, PyYAML, requests, scikit-learn, streamlit, torch)
├── checkpoints/
│   ├── .gitkeep                 keeps the empty folder in git
│   ├── cnn_res_ws_dm-pressure-temperature-humidity_s42/43/44.pt    final CNN (v1 baseline configuration), 3 seeds
│   └── lstm_res_ws_dm-pressure-temperature-humidity_s42/43/44.pt   final LSTM = headline and demo model, 3 seeds
├── data/
│   ├── raw/pm25/.gitkeep        raw PM2.5 downloads go here (not committed)
│   ├── raw/weather/.gitkeep     raw weather downloads go here (not committed)
│   ├── interim/.gitkeep         cleaned hourly files go here (not committed)
│   ├── processed/.gitkeep       window files + scaler go here (not committed)
│   └── sample/                  bangkok.csv, lahore.csv, santiago.csv: 14 days + 24 weather-only rows (offline demo)
├── docs/
│   ├── ARCHITECTURE.md          one line per module
│   ├── CODE_INDEX.md            v1 code index (commit f8757ae); out of date for v1.1 changes
│   ├── V1_1_PROTOCOL.md         the v1.1 pre-registration + change log
│   ├── V1_FACTS.md              v1 facts collected 2026-11-14 (versions, window counts, runs, model size)
│   ├── V1_VERIFICATION_REPORT.md  v1 read-only verification report and its corrections
│   ├── draw_log.txt             v1 test-city draw (seed 2026 -> canberra, fairbanks)
│   ├── draw_log_v1_1.txt        v1.1 test-city draw (seed 2027 -> almaty, chicago, houston)
│   ├── scan_results.csv         estimated PM2.5 coverage of 37 candidate cities
│   ├── v1_verification_output.txt raw console output of the v1 test + sanity run
│   ├── figures/                 4 v1.0 figures used by the old README (example_forecast, mae_by_horizon_heldout/valcity, per_city_mae)
│   └── guide/                   this study guide
├── notebooks/
│   ├── 01_explore_data.ipynb    missingness / ranges per city from data/interim
│   └── 02_results_analysis.ipynb  early results notebook; reads files that no longer exist (CHECK: stale)
├── results/                     v1.1 tables, figures, decision file, final report (see guide 05)
├── scripts/
│   ├── _runlib.ps1              shared PowerShell runner: resume rule, .done markers, archive guard
│   ├── phase1_runs.json         v1 ladder definition (cnn/lstm a, b, c)
│   ├── run_phase1.ps1           v1: trains the 6 ladder runs (seed 42)
│   ├── run_phase2.ps1           v1: seeds 43, 44 of the variants in results/selection.json
│   ├── run_tuning.ps1           v1.1: 7 one-factor tuning runs per architecture (seed 42), -Confirm mode
│   ├── run_final.ps1            v1.1: chosen + baseline configurations, seeds 42, 43, 44
│   └── tuning_runs.json         v1.1 tuning definition (common flags + 7 changes)
├── src/
│   ├── __init__.py              empty package marker (1 line)
│   ├── utils.py                 paths, config loading + validation, seeding, device
│   ├── download_pm25.py         OpenAQ v3 downloader with retries
│   ├── download_weather.py      Open-Meteo archive downloader with retries
│   ├── clean.py                 merge, fault removal, short-gap interpolation
│   ├── features.py              input columns, drop/demean, window statistics, future block, time features
│   ├── split.py                 leave-city-out + time split into 5 groups
│   ├── windows.py               scaler + sliding windows -> .npz; latest_window for the app
│   ├── losses.py                pinball (quantile) loss
│   ├── models.py                LSTMForecaster, CNNForecaster, output decoding
│   ├── train.py                 training with early stopping on validation cities
│   ├── ckpt_name.py             prints the checkpoint path a train command would write
│   ├── evaluate.py              metrics, predict, load_checkpoint, evaluate every checkpoint
│   ├── baselines.py             persistence, same-hour-yesterday, ridge
│   ├── posthoc.py               shared post-hoc helpers, prediction cache, blend naming, metrics
│   ├── ensemble.py              seed ensemble table
│   ├── calibrate.py             CQR interval calibration
│   ├── shrink.py                shrinkage toward persistence (v1.1)
│   ├── blend.py                 fixed 50/50 CNN+LSTM blend (v1.1)
│   ├── event_metrics.py         onset warnings, lead blocks, per-city tables
│   ├── compare_variants.py      summary table of variants and baselines
│   ├── bootstrap_ci.py          day-block bootstrap of MAE difference to persistence
│   ├── figures.py               report figures
│   ├── select_final.py          v1 ladder selection rule
│   ├── select_tuning.py         v1.1 tuning selection rule
│   ├── sanity_checks.py         9 leakage/alignment/shape/determinism checks
│   ├── alerts.py                EPA bands, make_alert, onset_warnings
│   ├── forecast_weather.py      Open-Meteo forecast fetch (no longer imported by any code; see guide 04)
│   ├── live.py                  live forecast for any city + --save/--check
│   ├── make_samples.py          builds data/sample/ demo files
│   ├── app/__init__.py          empty package marker
│   ├── app/dashboard.py         Streamlit app (3 modes, 6 sections)
│   ├── app/band_text.py         quoted EPA/AirNow text, band colours, sources
│   └── tools/
│       ├── __init__.py          empty package marker
│       ├── check_data.py        per-city summary of raw files
│       ├── scan_cities.py       coverage scan of candidate cities
│       ├── draw_test_cities.py  seeded, run-once test-city draw
│       ├── decide_v1_1.py       writes the headline decision (validation only)
│       ├── write_final_v1_1.py  writes FINAL_RESULTS_v1_1.md from result files
│       └── final_v1_1_template.md  text template with {{placeholders}} for the tables
└── tests/
    ├── test_live.py             52 tests: live mode, clipping, save/check, demo model, band text, dashboard
    ├── test_v1_1.py             33 tests: v1.1 settings, scale floor, draw, shrinkage, tuning rule, augmentation
    ├── test_blend.py            16 tests: blend and the --groups split
    ├── test_bootstrap_ci.py     5 tests: day-block bootstrap
    └── fixtures/                fake API responses (JSON) + make_fake_responses.py that writes them
```

Untracked folders that exist locally, all git-ignored: `logs/`, `archive_v1_0/`, `archive_6city/`, `data/raw/*`, `data/interim/*`, `data/processed/*`, the non-final checkpoints, and `results/predictions/`. See guide 05.

---

## 3. v1.0 versus v1.1

| Topic | v1.0 (tag `v1.0`, commit `b7503c9`) | v1.1 (tag `v1.1`, commit `6e33fb4`) |
|---|---|---|
| Cities | 18 in total: 14 training, 2 validation (bangkok, santiago), 2 test (canberra, fairbanks); `docs/V1_FACTS.md` | 26 in total: 19 training, 4 validation (bangkok, santiago, canberra, fairbanks), 3 test (almaty, chicago, houston) |
| Test draw | `random.Random(2026).sample(pool, 2)`, `docs/draw_log.txt` | `random.Random(2027).sample(sorted pool, 3)`, the 18 v1 cities excluded, `docs/draw_log_v1_1.txt` |
| Model choice | 6-run "ladder" a < b < c (`select_final.py`, 2% rule, seed 42) | one-factor-at-a-time tuning (7 runs per architecture, seed 42, `select_tuning.py`), then 3-seed check (amendment b) |
| Final configuration | `b` = residual + window scaling + demeaned pressure/temperature/humidity | the same configuration: tuning gained less than 2% with 3 seeds |
| Window files | stored `pm_scale = max(std, 3)` | store raw `pm_std`; the floor is applied at use time, so it can be tuned (`--scale-floor`) |
| New post-processing | none | shrinkage toward persistence (`shrink.py`); fixed 50/50 blend (`blend.py`) |
| Test-city safety | the ensemble script printed held-out numbers with the validation numbers | `--groups` flags let validation outputs be produced and committed first |
| Headline | LSTM b ensemble: MAE 4.189 vs persistence 4.161 (skill −0.007) on canberra + fairbanks (FINAL_RESULTS_v1_1.md §3) | LSTM ensemble + shrinkage: MAE 6.706 vs persistence 7.722 (−13.2%) on almaty + chicago + houston |
| Dashboard model | headline ensemble from `results/headline_decision.txt` | plain LSTM ensemble (no shrinkage) from `config.yaml demo`, checked against `headline_decision_v1_1.txt` |
| Dashboard layout | chart + tables | 6 sections: headline card, hourly band strip + map, who is affected, what to do, confidence, about |
| Health text | short advice strings in `alerts.py` | exact EPA/AirNow quotes in `src/app/band_text.py` |
| Tests | 48 (`docs/V1_FACTS.md`) | 106 (52 + 33 + 16 + 5) |
| Sanity checks | 8 | 9 (check 8: the floor 3.0 reproduces v1 exactly) |

**Important:** the two versions use different test cities, so their numbers are not directly comparable (FINAL_RESULTS_v1_1.md §3).

---

## Glossary (every term used in this guide)

| Term | Meaning |
|---|---|
| **PM2.5** | Mass concentration of particles ≤ 2.5 µm, in µg/m³. The quantity forecast. |
| **µg/m³ (ug/m3)** | Micrograms per cubic metre. The unit of every error here. |
| **AQI / EPA band** | US EPA Air Quality Index categories for PM2.5. The limits used are in `src/alerts.py` (2024 breakpoints). |
| **OpenAQ** | Open air-quality data platform (API v3). The PM2.5 source; needs an API key. |
| **Open-Meteo** | Weather API: archive (ERA5-based, for training), forecast (for live mode) and geocoding. |
| **ERA5** | ECMWF reanalysis: past weather reconstructed from observations. |
| **Reanalysis** | A best estimate of past weather, not a forecast. |
| **Window** | One training example: 72 input hours (X) plus the next 24 hours (y). |
| **Lead hour (h)** | Hours after the last input hour, from 1 to 24. |
| **Stride** | Step between window starts: 3 hours (`config.yaml window.stride`). |
| **Quantile / percentile (q10, q50, q90)** | The values below which 10%, 50% and 90% of outcomes are expected. q50 is the median forecast. |
| **80% band / interval** | From q10 to q90. Nominally it contains the truth 80% of the time. |
| **Coverage** | The fraction of true values that fall inside the band. |
| **Pinball (quantile) loss** | The loss whose minimiser is the q-th quantile (`src/losses.py`). |
| **MAE** | Mean absolute error of q50, in µg/m³. |
| **RMSE** | Root mean squared error of q50. Weights large errors more. |
| **Skill vs X** | 1 − MAE / MAE_X. Above 0 means better than X. |
| **Persistence** | Baseline: every future hour equals the last observed value. |
| **Same-hour-yesterday** | Baseline: hour h equals the value 24 hours earlier. |
| **Ridge** | Linear regression with an L2 penalty (alpha 1.0) on the flattened 72 × 12 input window. |
| **LSTM** | Long short-term memory recurrent network. |
| **CNN (dilated 1-D)** | Convolutions along time with dilations 1, 2, 4, 8. |
| **Residual target** | Predict the change from the last observed PM2.5 (`--residual`). |
| **Window scaling** | Divide the change by `pm_scale = max(pm_std, floor)` of that window (`--window-scale`). |
| **pm_std** | Population standard deviation of the 72 raw input PM2.5 hours of a window. |
| **Floor (scale floor)** | The minimum `pm_scale` (default 3.0 µg/m³). Stops division by a tiny number. |
| **last_pm** | The raw PM2.5 at the last input hour t. |
| **Demeaning** | Subtracting the per-window time mean of a scaled feature (`--demean`). |
| **Future block / X_future** | ERA5 weather for hours t+1..t+24. Used only by `_fut` models, which are not final. |
| **Seed** | Random-number seed: 42, 43, 44. |
| **Ensemble** | Average of the three seeds' quantiles, then sorted. |
| **Blend** | Fixed 0.5/0.5 average of the CNN and LSTM ensembles (`blend_<A>__<B>`). |
| **Shrinkage** | q' = last_pm + w_h (q − last_pm), with per-hour weights fitted on the validation cities. |
| **CQR** | Conformalised quantile regression: per-hour additive widening or narrowing of the band. |
| **Leave-city-out** | Validation and test cities are never trained on. |
| **Group** | One of `train`, `same_val`, `same_test`, `valcity`, `heldout` (`src/split.py`). |
| **Validation city (valcity)** | Used for early stopping, tuning, calibration and shrinkage fitting. |
| **Held-out / test city (heldout)** | Used only once, for the final score. |
| **Early stopping / patience** | Stop when the validation metric has not improved for 6 epochs. |
| **Checkpoint** | A `.pt` file with weights plus every flag and the scaler. |
| **Tag (checkpoint)** | File name stem built by `make_tag`, e.g. `lstm_res_ws_dm-pressure-temperature-humidity_s42`. |
| **Variant** | Checkpoint name without the `_s<seed>` part. |
| **Onset event** | PM2.5 is below a threshold now and its true 24-hour maximum reaches it. |
| **Cautious rule (rule 2)** | Warn if the q90 maximum ≥ threshold. **Rule 1:** warn if the q50 maximum ≥ threshold. **Rule 2c:** rule 2 on the calibrated q90. |
| **Precision / recall / F1** | Warning quality: TP/(TP+FP), TP/(TP+FN), 2TP/(2TP+FP+FN). |
| **Day-block bootstrap** | Resample whole (city, day) blocks to get a 95% interval. |
| **Pre-registration** | Rules committed to git before results exist. |
| **Protocol** | `docs/V1_1_PROTOCOL.md`. |
| **Amendment (a), (b)** | The 2026-11-15 change-log entries: the blend, and the 3-seed check of the tuned configuration. |
| **Demo model** | The model shown by the dashboard: the plain LSTM ensemble (`config.yaml demo`). |
| **Headline model** | The pre-registered result model: LSTM ensemble + shrinkage. |
| **Clip at 0** | Negative forecast values are set to 0 µg/m³ in the app and live mode. |
| **.done marker** | JSON file in `logs/` written after a training run finishes successfully. |
| **SDG 3 / SDG 13** | UN Sustainable Development Goals: Good Health and Well-being; Climate Action. |

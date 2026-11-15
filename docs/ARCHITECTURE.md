# Architecture

One pipeline, run as Python modules from the project root (`py -m src.<module>`). Every step reads its settings
from `config.yaml` and writes files that the next step reads, so each step can be re-run on its own.

```
download_pm25 + download_weather -> clean -> windows -> train -> checkpoints/*.pt
                                                                    |
                                    evaluate + post-hoc tools  <----+----> dashboard (sample / CSV / live)
                                              |                                   |
                                          results/                       live.py (any city, now)
```

## 1. Data download
- `src/download_pm25.py`: hourly PM2.5 from OpenAQ v3 (sensors within 25 km, up to 4 averaged) → `data/raw/pm25/<city>.csv`.
- `src/download_weather.py`: hourly ERA5-based weather from the Open-Meteo archive → `data/raw/weather/<city>.csv`.
- `src/tools/scan_cities.py`: estimates PM2.5 coverage of candidate cities before downloading (→ `docs/scan_results.csv`).
- `src/tools/check_data.py`: per-city summary of the downloaded files.
- `src/tools/draw_test_cities.py`: seeded draw of the two test cities (→ `docs/draw_log.txt`).

## 2. Cleaning and features
- `src/clean.py`: joins weather and PM2.5, removes impossible values and 24 h flat lines, interpolates gaps ≤ 3 h → `data/interim/`.
- `src/features.py`: model input columns (PM2.5, weather, solar time, season, wind direction), feature drop/de-mean, per-window PM2.5 statistics, future-weather block.

## 3. Splits and windows
- `src/split.py`: leave-city-out split: training cities (by time 70/15/15), validation cities, held-out test cities.
- `src/windows.py`: scaler fitted on training data only; 72 h input / 24 h output windows → `data/processed/<group>.npz`.

## 4. Models and training
- `src/models.py`: LSTM and dilated 1-D CNN, both giving 10th/50th/90th percentiles for 24 hours; optional residual target, window scaling and future-weather input.
- `src/losses.py`: pinball (quantile) loss.
- `src/train.py`: training with early stopping on the validation cities (pinball loss in µg/m³); the checkpoint stores every flag and the scaler.
- `src/ckpt_name.py`: prints the checkpoint path a training command would write (used by the run scripts).
- `src/select_final.py`: the pre-registered rule that picks one variant per architecture from the phase-1 ladder.
- `scripts/run_phase1.ps1`, `scripts/run_phase2.ps1`, `scripts/_runlib.ps1`: restartable training runs with logs.

## 5. Evaluation
- `src/evaluate.py`: MAE, RMSE, interval coverage and high-pollution F1 for every checkpoint and window group.
- `src/baselines.py`: persistence, same-hour-yesterday and ridge regression baselines.
- `src/sanity_checks.py`: leakage, alignment, shape and determinism checks, plus (v1.1) proof that the default scale floor 3.0 reproduces v1 exactly (9 checks).

## 6. Post-hoc tools (no training)
- `src/posthoc.py`: shared loading and cached predictions (`results/predictions/`).
- `src/ensemble.py`: seed ensemble vs single seeds.
- `src/calibrate.py`: conformal calibration of the 80% interval, fitted on the validation cities.
- `src/event_metrics.py`: onset warnings, lead-time blocks and per-city tables.
- `src/compare_variants.py`: summary table of all variants and baselines.
- `src/bootstrap_ci.py`: day-block bootstrap interval of MAE(model) − MAE(persistence), from the cached ensemble predictions.
- `src/shrink.py` (v1.1): shrinkage toward persistence, one weight per lead hour fitted on the validation cities; `--shrink off|on|both` in compare_variants, event_metrics and bootstrap_ci.
- `src/blend.py` (v1.1): fixed 50/50 blend of two seed ensembles (average each quantile, then sort; no fitted weights), variant name `blend_<A>__<B>`, accepted by every post-hoc tool. It refuses to mix the held-out group with validation output.
- `--groups` (v1.1) in ensemble, calibrate, event_metrics and bootstrap_ci (compare_variants already had it): score only some groups, so validation numbers can be produced and committed before any test-city number. The default is all groups, as in v1.

## v1.1 tuning (docs/V1_1_PROTOCOL.md)
- `src/train.py` flags `--lr`, `--dropout`, `--hidden`, `--weight-decay`, `--scale-floor`, `--augment`: defaults reproduce v1 exactly; non-default values appear in the checkpoint name and are stored in the checkpoint.
- The window files store the raw `pm_std`; the scale floor is applied at use time from the checkpoint.
- `scripts/tuning_runs.json`, `scripts/run_tuning.ps1`: 7 one-factor-at-a-time runs per architecture, seed 42.
- `src/select_tuning.py`: the 2% adoption rule on validation-city MAE only, with one confirmation run if two or more settings are adopted; writes `results/tuning_selection.json`.
- `scripts/run_final.ps1`: the chosen configuration and the v1 baseline, seeds 42, 43, 44, both architectures.
- `src/tools/draw_test_cities.py`: v1.1 draw (seed 2027, 3 cities, v1 cities excluded); runs once (refuses a second run without `--force`).
- `src/figures.py`: report figures.
- `src/make_samples.py`: small demo CSVs in `data/sample/`.

## 7. Alerts, dashboard and live mode
- `src/alerts.py`: AQI category, advice and the onset-warning rule.
- `src/forecast_weather.py`: next-24-h weather from the Open-Meteo forecast API (future-weather models in the dashboard).
- `src/live.py`: any city by name: geocoding, recent OpenAQ sensors, last 96 h, recent weather, the same cleaning and window code, 3-seed headline ensemble; `--save` / `--check` to score a forecast afterwards.
- `src/app/dashboard.py`: Streamlit app with sample-file, CSV-upload and live modes, all using the demo model (config.yaml `demo`: the 3-seed baseline LSTM without shrinkage, checked against `results/headline_decision_v1_1.txt`). Page: 1 headline card (EPA band of the forecast peak, as colour and text), 2 chart over the EPA band zones with an hourly band strip, persistence toggle and map, 3-6 collapsible sections (who is affected, what to do, how confident, about). Raw 80% band, clip at 0, the cautious onset rule; uploaded CSVs need latitude and longitude.
- `src/app/band_text.py`: the quoted EPA/AirNow meaning and advice text per band (`BAND_TEXT`), band colours and source links.

## Tests
- `tests/test_live.py`: live mode, clipping, save/check and the dashboard (headless), using saved fake API responses in `tests/fixtures/`.
- `tests/test_bootstrap_ci.py`: the day-block bootstrap on synthetic data.
- `tests/test_v1_1.py`: the v1.1 training settings, scale floor, draw, shrinkage and tuning selection.
- `tests/test_blend.py`: the 50/50 blend and the `--groups` split (proves validation runs never open the held-out group).

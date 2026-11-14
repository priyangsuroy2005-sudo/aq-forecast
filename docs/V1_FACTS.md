# V1 facts

Collected on 2026-11-14 from the working copy at `c:\dev\aq-forecast`. This was a read-only check.

## Version control

| Item | Value |
|---|---|
| Commit (`git log -1`) | `f8757ae5ea6908929a39e763919c1c978d181468` |
| Commit date | Fri Nov 13 20:23:41 2026 +0530 |
| Commit message | "Initial commit: PM2.5 24-hour probabilistic forecaster" (the only commit) |
| Branch (`git branch`) | `main` (remote: `origin/main`) |
| Working tree | clean at the start of the check |

**Note on paths:**
- Training ran in a different folder, `C:\Users\rupar\OneDrive\Desktop\aq-forecast`. That path appears in `logs/*.done` and in the train log lines.
- The repository is now at `c:\dev\aq-forecast`.

## Python and packages

| Package | Installed | `requirements.txt` |
|---|---|---|
| Python | 3.14.7 (`C:\Users\rupar\AppData\Local\Python\pythoncore-3.14-64\python.exe`, global install, not a `.venv`) | (README: "Tested with Python 3.14") |
| torch | 2.15.0+cpu | 2.15.0 |
| numpy | 2.5.4 | 2.5.4 |
| pandas | 3.1.1 | 3.1.1 |
| scikit-learn | 1.9.1 | 1.9.1 |
| streamlit | 1.67.0 | 1.67.0 |
| pyyaml | 6.0.3 | 6.0.3 |
| matplotlib | 3.11.2 | 3.11.2 |
| requests | 2.34.2 | 2.34.2 |

Hardware: CPU only (`torch … +cpu`).

## config.yaml (full contents)

```yaml
# Central settings. Change things here, not inside the scripts.
seed: 42

dates:
  start: "2022-01-01"
  end: "2024-12-31"

# `candidates` = how many PM2.5 sensors near the city are downloaded (default 3).
# The downloader then keeps the (up to) 4 with the MOST hourly data and averages them.
cities:
  # --- original training cities
  - {name: beijing,      lat: 39.90,  lon: 116.40}
  - {name: los_angeles,  lat: 34.05,  lon: -118.24}
  - {name: london,       lat: 51.51,  lon: -0.13,    candidates: 20}
  - {name: lahore,       lat: 31.55,  lon: 74.34,    candidates: 20}
  # --- original held-out cities
  - {name: bangkok,      lat: 13.76,  lon: 100.50}
  - {name: santiago,     lat: -33.45, lon: -70.67}
  # --- NEW cities (chosen for variety: hemisphere, elevation, climate, pollution regime)
  - {name: dhaka,        lat: 23.81,  lon: 90.41,    candidates: 5}
  - {name: denver,       lat: 39.74,  lon: -104.99,  candidates: 5}
  - {name: medellin,     lat: 6.25,   lon: -75.56,   candidates: 5}
  - {name: canberra,     lat: -35.28, lon: 149.13,   candidates: 5}
  - {name: nairobi,      lat: -1.29,  lon: 36.82,    candidates: 5}
  - {name: lima,         lat: -12.05, lon: -77.04,   candidates: 5}
  - {name: warsaw,       lat: 52.23,  lon: 21.01,    candidates: 5}
  - {name: fairbanks,    lat: 64.84,  lon: -147.72,  candidates: 5}
  - {name: phoenix,      lat: 33.45,  lon: -112.07,  candidates: 5}
  - {name: chiang_mai,   lat: 18.79,  lon: 98.99,    candidates: 5}
  # --- extra cities (added to replace johannesburg and widen variety)
  - {name: seattle,      lat: 47.61,  lon: -122.33, candidates: 5}
  - {name: addis_ababa,  lat: 9.03,   lon: 38.74,   candidates: 5}
  # - {name: almaty,       lat: 43.24,  lon: 76.89,   candidates: 5}

# Whole cities never seen in training (the "unseen-city" test).
# After the seeded draw (random.Random(2026).sample(...)) ADD the two chosen new cities here,
# e.g. [bangkok, santiago, <draw 1>, <draw 2>]. Don't look at their results until the final evaluation.
held_out: [canberra, fairbanks]
val_cities: [bangkok, santiago]    # AFTER the draw: set val_cities: [bangkok, santiago] and held_out to the two drawn cities

window:
  input_hours: 72
  output_hours: 24
  stride: 3          # step between consecutive windows (was 2; 3 keeps training time sensible with more cities)

split:               # applied by TIME inside each training city (never random)
  train: 0.70
  val: 0.15          # remaining 0.15 = same-city future test

cleaning:
  min_pm25: 0
  max_pm25: 1000
  max_gap_hours: 3        # only gaps this short are interpolated
  flatline_hours: 24      # identical values for this long = sensor fault

quantiles: [0.1, 0.5, 0.9]

training:
  batch_size: 128
  lr: 0.001
  epochs: 40
  patience: 6
  hidden: 64
  layers: 2
  dropout: 0.1

alerts:
  high_threshold: 55.5    # ug/m3, used for the high-pollution precision/recall/F1
  # Onset-warning thresholds (ug/m3): US EPA lower bounds of "Unhealthy for Sensitive Groups" (35.5)
  # and "Unhealthy" (55.5). Used by src/event_metrics.py, compare_variants.py and the dashboard.
  onset_thresholds: [35.5, 55.5]
  calibration_level: 0.8  # target coverage of the q10..q90 interval after conformal calibration
```

## Lines of Python per file

These are physical lines. Three tool files have no final newline, so `wc -l` shows one fewer for them.

| File | Lines |
|---|---|
| src/__init__.py | 1 |
| src/alerts.py | 72 |
| src/baselines.py | 64 |
| src/bootstrap_ci.py | 152 |
| src/calibrate.py | 122 |
| src/ckpt_name.py | 24 |
| src/clean.py | 70 |
| src/compare_variants.py | 110 |
| src/download_pm25.py | 166 |
| src/download_weather.py | 76 |
| src/ensemble.py | 59 |
| src/evaluate.py | 168 |
| src/event_metrics.py | 124 |
| src/features.py | 92 |
| src/figures.py | 165 |
| src/forecast_weather.py | 50 |
| src/live.py | 540 |
| src/losses.py | 9 |
| src/make_samples.py | 57 |
| src/models.py | 144 |
| src/posthoc.py | 240 |
| src/sanity_checks.py | 278 |
| src/select_final.py | 129 |
| src/split.py | 37 |
| src/train.py | 256 |
| src/utils.py | 56 |
| src/windows.py | 183 |
| src/app/__init__.py | 1 |
| src/app/dashboard.py | 333 |
| src/tools/__init__.py | 1 |
| src/tools/check_data.py | 20 |
| src/tools/draw_test_cities.py | 55 |
| src/tools/scan_cities.py | 132 |
| **src total (33 files)** | **3,986** |
| tests/test_bootstrap_ci.py | 72 |
| tests/test_live.py | 645 |
| tests/fixtures/make_fake_responses.py | 107 |
| **tests total** | **824** |

## Reproducing v1 from scratch (Windows PowerShell, project root)

Read these first:
- Retraining **overwrites** the shipped checkpoints.
- The random seeds are fixed, so the weights are reproducible on the same software and hardware. Downloads are not: OpenAQ data can change after the fact.
- Do **not** re-run `src.tools.draw_test_cities`. The draw was made once, and running it again rewrites `docs/draw_log.txt` with a new date. Its result is already in `config.yaml`. To confirm the draw, recompute `random.Random(2026).sample(sorted pool, 2)` by hand; it gives ['canberra', 'fairbanks'].

```powershell
# 0. Environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
$env:OPENAQ_API_KEY="your_key_here"

# 1. Download
py -m src.download_pm25
py -m src.download_weather
py -m src.tools.check_data                      # optional summary

# 2. Clean
py -m src.clean

# 3. Windows (+ train-only scaler)
py -m src.windows
py -m src.sanity_checks                         # must end with "8/8 checks passed"

# 4. Baselines (writes results/baseline_results.csv; the reported baseline numbers come from the post-hoc tools)
py -m src.baselines

# 5. Train: phase 1 (6 runs, seed 42), selection, phase 2 (seeds 43, 44 of the chosen variants)
powershell -ExecutionPolicy Bypass -File scripts\run_phase1.ps1
py -m src.select_final
powershell -ExecutionPolicy Bypass -File scripts\run_phase2.ps1

# 6. Evaluate every checkpoint on every group (writes results/deep_results*.csv)
py -m src.evaluate
py -m src.evaluate --future-eval-noise 0.25

# 7. Ensemble (headline LSTM b and CNN b)
py -m src.ensemble --model lstm --variant res_ws_dm-pressure-temperature-humidity --seeds 42 43 44
py -m src.ensemble --model cnn  --variant res_ws_dm-pressure-temperature-humidity --seeds 42 43 44

# 8. Calibrate (fitted on valcity)
py -m src.calibrate --model lstm --variant res_ws_dm-pressure-temperature-humidity
py -m src.calibrate --model cnn  --variant res_ws_dm-pressure-temperature-humidity

# 9. Event metrics: ensembles, then the seed-42 ablation files that are also in results/
py -m src.event_metrics --model lstm --variant res_ws_dm-pressure-temperature-humidity
py -m src.event_metrics --model cnn  --variant res_ws_dm-pressure-temperature-humidity
py -m src.event_metrics --model cnn  --variant res_dm-pressure-temperature-humidity --seeds 42
py -m src.event_metrics --model cnn  --variant res_ws_dm-pressure-temperature-humidity --seeds 42
py -m src.event_metrics --model cnn  --variant res_ws_fut_dm-pressure-temperature-humidity --seeds 42
py -m src.event_metrics --model cnn  --variant res_ws_fut_dm-pressure-temperature-humidity --seeds 42 --future-eval-noise 0.25
py -m src.event_metrics --model lstm --variant res_dm-pressure-temperature-humidity --seeds 42
py -m src.event_metrics --model lstm --variant res_ws_dm-pressure-temperature-humidity --seeds 42
py -m src.event_metrics --model lstm --variant res_ws_fut_dm-pressure-temperature-humidity --seeds 42
py -m src.event_metrics --model lstm --variant res_ws_fut_dm-pressure-temperature-humidity --seeds 42 --future-eval-noise 0.25

# 10. Summary table and figures
py -m src.compare_variants --variants lstm_res_ws_dm-pressure-temperature-humidity cnn_res_ws_dm-pressure-temperature-humidity cnn_res_dm-pressure-temperature-humidity "cnn_res_ws_dm-pressure-temperature-humidity@42" cnn_res_ws_fut_dm-pressure-temperature-humidity lstm_res_dm-pressure-temperature-humidity "lstm_res_ws_dm-pressure-temperature-humidity@42" lstm_res_ws_fut_dm-pressure-temperature-humidity
py -m src.figures --variants lstm_res_ws_dm-pressure-temperature-humidity cnn_res_ws_dm-pressure-temperature-humidity

# 10b. Day-block bootstrap of MAE(model) - MAE(persistence) (reads the predictions cached by step 7)
py -m src.bootstrap_ci

# 11. Demo files and tests
py -m src.make_samples
py -m unittest discover -s tests
```

Notes on the commands:
- In step 9, the seed-42 ensemble-group commands for `res_ws` must pass `--seeds 42`; without it they use all three seeds.
- In step 9, the event-metrics commands for the ensembles run after calibrate, so rule 2c is included.
- Step 10's compare_variants command is copied verbatim from README §6.
- Step 6 (`src.evaluate`) is listed because the task asked for it. Its output files (`deep_results*.csv`) are **not** in `results/`, and no reported number depends on them.
- The run order used for v1 can be partly read from file times:
  - phase 1: 12:02–13:17;
  - `selection.json`: 14:58;
  - phase 2: 15:03–15:13;
  - ensemble CSVs: 15:28–15:29;
  - `headline_decision.txt`: 15:29;
  - calibration and event metrics: 15:30;
  - summary table: 15:32;
  - `FINAL_RESULTS.md`: 15:34 (all on 2026-11-13).

## Per-city PM2.5 missing after cleaning

Computed from `data/interim/<city>.csv` (share of the 26,304 hourly rows with no PM2.5 after cleaning and interpolation). `src/clean.py` prints this figure but does not save it.

| City | Role | Missing % | Hours with PM2.5 |
|---|---|---|---|
| addis_ababa | train | 11.2 | 23,363 |
| bangkok | validation | 10.1 | 23,650 |
| beijing | train | 8.7 | 24,008 |
| canberra | **test** | 7.6 | 24,312 |
| chiang_mai | train | 21.4 | 20,677 |
| denver | train | 8.0 | 24,199 |
| dhaka | train | 10.2 | 23,629 |
| fairbanks | **test** | 14.8 | 22,418 |
| lahore | train | 23.6 | 20,099 |
| lima | train | 17.6 | 21,663 |
| london | train | 6.6 | 24,575 |
| los_angeles | train | 6.4 | 24,610 |
| medellin | train | 33.9 | 17,382 |
| nairobi | train | 20.0 | 21,047 |
| phoenix | train | 6.6 | 24,580 |
| santiago | validation | 10.5 | 23,529 |
| seattle | train | 6.4 | 24,610 |
| warsaw | train | 15.7 | 22,174 |

All cities span 2022-01-01 00:00 to 2024-12-31 23:00 UTC.

## Window counts per group (from `data/processed/*.npz`)

| Group | Windows | Cities |
|---|---|---|
| train | 53,822 | 14 training cities |
| same_val | 15,360 | 14 training cities |
| same_test | 15,133 | 13 cities: **chiang_mai has none**, medellin has 272 |
| valcity | 12,087 | bangkok 5,187; santiago 6,900 |
| heldout | 11,086 | canberra 6,894; fairbanks 4,192 |

## Sensors kept per city

**Not recorded.**
- `src/download_pm25.py` prints the sensors it found, their row counts and how many it kept, but writes none of this to a file.
- No log of the download run is in the repository.
- The only bound in the code: at most `KEEP_BEST = 4` sensors per city, and at most 3 for cities without `candidates` (beijing, los_angeles, bangkok, santiago).
- `docs/scan_results.csv` has `sensors_found` and `sensors_with_data` from the earlier coverage scan. That scan sampled 3 months with a different limit (5 candidates), so its counts are not the sensors used in the downloaded data.

## Training runs

Sources:
- `logs/<run>.done` (minutes) and `logs/<run>.log`;
- `results/train_log_<tag>.csv` (epochs, best epoch);
- the `epoch` field saved in each checkpoint, which agrees with the CSV in every case.

Max epochs 40, patience 6. The selection metric is valcity pinball loss in µg/m³.

| Run | Checkpoint tag | Minutes | Epochs run | Best epoch | Best valcity pinball (µg/m³) | ≈ s / epoch |
|---|---|---|---|---|---|---|
| cnn_a | cnn_res_dm-pressure-temperature-humidity_s42 | 8.1 | 10 | 4 | 1.7511 | 49 |
| cnn_b | cnn_res_ws_dm-pressure-temperature-humidity_s42 | 13.9 | 14 | 8 | 1.4614 | 60 |
| cnn_c | cnn_res_ws_fut_dm-pressure-temperature-humidity_s42 | 10.1 | 9 | 3 | 1.4811 | 67 |
| lstm_a | lstm_res_dm-pressure-temperature-humidity_s42 | 12.6 | 9 | 3 | 1.8206 | 84 |
| lstm_b | lstm_res_ws_dm-pressure-temperature-humidity_s42 | 9.7 | 7 | **1** | 1.4509 | 83 |
| lstm_c | lstm_res_ws_fut_dm-pressure-temperature-humidity_s42 | 21.0 | 13 | 7 | 1.4423 | 97 |
| cnn_b_s43 | cnn_res_ws_dm-pressure-temperature-humidity_s43 | 2.0 | 7 | **1** | 1.4465 | 17 |
| cnn_b_s44 | cnn_res_ws_dm-pressure-temperature-humidity_s44 | 2.0 | 7 | **1** | 1.4493 | 17 |
| lstm_b_s43 | lstm_res_ws_dm-pressure-temperature-humidity_s43 | 2.3 | 9 | 3 | 1.4479 | 15 |
| lstm_b_s44 | lstm_res_ws_dm-pressure-temperature-humidity_s44 | 4.0 | 7 | **1** | 1.4815 | 34 |

Notes:
- **Four of the six headline-family checkpoints were saved after epoch 1:** lstm_b seeds 42 and 44, cnn_b seeds 43 and 44. Their valcity loss never improved after the first pass over the data; the run then waited the 6 patience epochs and stopped.
- Phase-2 epochs took about 15–35 s, against 50–100 s in phase 1, for the same model sizes. The logs do not record why (machine load is the likely cause).
- The `a` checkpoints exist locally but are git-ignored; they are not shipped.

## Model size

| Model | Parameters |
|---|---|
| CNN, no future weather (cnn_a, cnn_b) | 48,712 |
| CNN, future weather (cnn_c) | 92,872 |
| LSTM, no future weather (lstm_a, lstm_b) | 57,928 |
| LSTM, future weather (lstm_c) | 72,643 |

**CNN receptive field:**
- 4 dilated convolutions (kernel 3, dilations 1, 2, 4, 8), so 31 hours.
- The padding is symmetric (non-causal).
- The head uses the last time step plus the mean over all 72 steps.

## AQI bands in src/alerts.py

Listed exactly as in the code. `categorize()` returns the first band whose upper limit is ≥ the value.

| PM2.5 (µg/m³), upper limit inclusive | Category |
|---|---|
| ≤ 9.0 | Good |
| ≤ 35.4 | Moderate |
| ≤ 55.4 | Unhealthy for sensitive groups |
| ≤ 125.4 | Unhealthy |
| ≤ 225.4 | Very unhealthy |
| above 225.4 | Hazardous |

**Source:** US EPA 2024 PM2.5 AQI breakpoints, from the EPA fact sheet "Final Updates to the Air Quality Index (AQI) for Particulate Matter", February 2024, effective 6 May 2024.
- The project authors checked the values against that fact sheet and recorded the result in `results/FINAL_RESULTS.md` §9.
- The automated verification did not fetch the fact sheet itself.
- The `src/alerts.py` docstring now cites it. It previously said "as I remember them".

The onset thresholds in `config.yaml` (35.5 and 55.5) sit exactly one step above the 35.4 and 55.4 limits, so they are consistent with these bands.

How the bands are applied:
- The "expected category" uses the **mean** of the 24 hourly q50 values.
- The "worst case" uses the **max** hourly q90.
- EPA's PM2.5 AQI is defined on a 24-hour average concentration. The worst-case category applies 24-hour-average bands to a single hour, so it should be described as indicative.

The band values were not changed.

## Fixes made after the first verification (2026-11-14)

No model, training code, checkpoint, data file, `config.yaml` or existing number in `results/*.csv` was changed.

| File | Change |
|---|---|
| `results/FINAL_RESULTS.md` | The CNN skill for hours 13–24 is corrected from +1.6% to +1.5%. The headline-decision wording is changed and the CNN-better-on-held-out note added. The dashboard statement is updated. New §8 (day-block bootstrap) and §9 (limitations and cautions). |
| `results/headline_decision.txt` | Same rewording and note. The `DECISION:` line, which `live.py` parses, is unchanged. |
| `README.md` | Same rewording, the AQI source, the limitations, and the test count (48). |
| `docs/ARCHITECTURE.md` | Adds `bootstrap_ci.py` and the new test file, and describes the dashboard's rules. |
| `src/calibrate.py` | Docstring only: current coverage 79% / 85% / 83%, with the older figures marked as from an earlier model. |
| `src/alerts.py` | Docstring only: the EPA source and the 24-hour-average caveat. Band values unchanged. |
| `src/app/dashboard.py` | Every mode now shows the raw band and the same cautious onset rule (`alerts.onset_warnings`). Uploaded CSVs need latitude and longitude: the fields start empty, and a warning appears with no forecast until both are entered. |
| `src/bootstrap_ci.py` (new) | Day-block bootstrap. Writes `results/bootstrap_ci.csv` and `.md` (new files). |
| `tests/test_live.py` | 3 new dashboard tests. |
| `tests/test_bootstrap_ci.py` (new) | 5 tests on synthetic data. |

## Test and sanity-check run (2026-11-14)

Full output: [v1_verification_output.txt](v1_verification_output.txt).

- `py -m unittest discover -s tests`: **48 tests, OK** (40 original, 3 new dashboard tests, 5 bootstrap tests; no network, fake API responses).
- `py -m src.sanity_checks`: **8/8 checks passed**.
  - The output also has an argparse `usage: … error: --window-scale requires --residual` block. Check 6 triggers it on purpose to prove the CLI refuses that combination; it is not a failure.
  - The `server said 503; retry …` lines in the test output are also deliberate (a test of retry behaviour, with mocked sleeps).

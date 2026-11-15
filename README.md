# PM2.5 24-hour probabilistic forecasting for unseen cities

A deep-learning project (PyTorch) that reads the past 72 hours of PM2.5 and weather for a city and forecasts the
next 24 hours as 10th / 50th / 90th percentile curves, then turns that forecast into a health-risk category and an
early warning when pollution is about to rise above a threshold. Models are trained on 14 cities and tested on two
whole cities they never saw (Canberra and Fairbanks). A Streamlit dashboard runs offline on demo files and can also
forecast any city by name from the latest OpenAQ measurements.

Sustainable Development Goals: [SDG 3, Good Health and Well-being](https://sdgs.un.org/goals/goal3) (primary) and
[SDG 13, Climate Action](https://sdgs.un.org/goals/goal13) (secondary).

## Headline results

Held-out test cities (Canberra + Fairbanks, 11,086 forecast windows). Errors in µg/m³ over all 24 lead hours,
median forecast (q50). Skill = 1 − MAE_model / MAE_reference. Full tables: [results/FINAL_RESULTS.md](results/FINAL_RESULTS.md).

| Forecaster | MAE | RMSE | Skill vs persistence | Skill vs same-hour-yesterday | Skill vs ridge |
|---|---|---|---|---|---|
| **LSTM b ensemble (headline)** | **4.189** | **13.362** | **−0.007** | **+0.179** | **+0.251** |
| CNN b ensemble | 4.149 | 13.423 | +0.003 | +0.187 | +0.258 |
| baseline: persistence | 4.161 | 14.141 | 0 | | |
| baseline: same-hour-yesterday | 5.105 | 15.591 | −0.227 | | |
| baseline: ridge (trained on training cities) | 5.590 | 13.446 | −0.343 | | |

**In plain words: on overall MAE the model ties persistence** ("the next 24 hours equal the last observed value").
The headline LSTM is 0.7% worse, the CNN 0.3% better, and both gaps are smaller than the seed-to-seed spread.

- **Where it helps:**
  - It beats same-hour-yesterday by about 18% and ridge regression by about 25%.
  - It makes fewer large errors (RMSE 5.5% below persistence).
  - It is 5% better than persistence in Fairbanks, the more variable city.
  - Onset warnings are something persistence cannot do at all. The cautious rule (q90 reaches the threshold)
    catches 39–43% of onsets on the test cities with precision 0.46–0.57 (F1 0.42–0.49, against 0.40–0.41 for
    same-hour-yesterday).
- **Where it does not:**
  - It is 14% worse than persistence in Canberra, where clean, stable air makes persistence nearly unbeatable.
  - It loses in lead hours 1–12.
  - More than half of the onsets are still missed.
  - The interval calibration fitted on the validation cities did not transfer: it lowered held-out coverage of
    the headline model's 80% interval from 83% to 70%.

![MAE by lead hour on the held-out cities](docs/figures/mae_by_horizon_heldout.png)

## Project structure

```
aq-forecast/
├── config.yaml              cities, dates, splits, window sizes, cleaning rules, training and alert settings
├── requirements.txt         pinned dependencies
├── .env.example             the one secret this project needs (OPENAQ_API_KEY)
├── src/
│   ├── download_pm25.py     download_weather.py
│   ├── clean.py             features.py   split.py   windows.py
│   ├── models.py            losses.py     train.py   ckpt_name.py   select_final.py
│   ├── evaluate.py          baselines.py  sanity_checks.py
│   ├── posthoc.py           ensemble.py   calibrate.py   event_metrics.py   compare_variants.py   figures.py
│   ├── alerts.py            forecast_weather.py   live.py   make_samples.py   utils.py
│   ├── app/dashboard.py     Streamlit app
│   └── tools/               check_data.py   scan_cities.py   draw_test_cities.py
├── scripts/                 PowerShell training runners (phase 1 ladder, phase 2 extra seeds)
├── tests/                   unit tests + saved fake API responses (tests/fixtures/)
├── notebooks/               exploration and results notebooks
├── docs/                    ARCHITECTURE.md, draw_log.txt, scan_results.csv, figures/
├── data/sample/             small demo CSVs for the offline dashboard (raw/interim/processed are not committed)
├── checkpoints/             final models: cnn_b and lstm_b (seeds 42, 43, 44), cnn_c and lstm_c (seed 42)
└── results/                 result tables (.csv/.md), calibration and selection files (.json), figures (.png)
```

One line per module: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start (Windows PowerShell, from the project root)

Tested with Python 3.14 on Windows 11, CPU only.

### 1. Install
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
py -m pip install -r requirements.txt
```

### 2. Try it without any data or key
The repository ships the final checkpoints and three demo files, so the dashboard and tests work straight away:
```powershell
streamlit run src/app/dashboard.py     # sidebar "Input": Sample file or Upload CSV (offline)
py -m unittest discover -s tests -v    # 106 tests, no network (fake API responses, synthetic data)
```

### 3. Set the OpenAQ key (needed for downloading and for live mode)
Get a free key at [OpenAQ](https://explore.openaq.org/register). Set it in the same PowerShell window you run the commands in:
```powershell
$env:OPENAQ_API_KEY="your_key_here"
```
The code only reads this environment variable. `.env.example` documents it; no `.env` file is loaded automatically.

### 4. Download and prepare the data
```powershell
py -m src.download_pm25        # data/raw/pm25/<city>.csv  (safe to re-run: finished cities are skipped)
py -m src.download_weather     # data/raw/weather/<city>.csv
py -m src.tools.check_data     # rows, date range and PM2.5 summary per city
py -m src.clean                # data/interim/
py -m src.windows              # data/processed/ (windows + train-only scaler)
py -m src.sanity_checks        # leakage / alignment / shape checks: must print "9/9 checks passed"
```

### 5. Train
Training is not needed to use the shipped models. To retrain from scratch:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_phase1.ps1 -DryRun   # show the 6 phase-1 runs
powershell -ExecutionPolicy Bypass -File scripts\run_phase1.ps1           # cnn/lstm a, b, c with seed 42
py -m src.select_final                                                     # pre-registered choice -> results/selection.json
powershell -ExecutionPolicy Bypass -File scripts\run_phase2.ps1           # seeds 43 and 44 of the chosen variants
```
One model on its own (here lstm_b, seed 42):
```powershell
py -m src.train --model lstm --residual --demean pressure,temperature,humidity --window-scale --seed 42
```
**Warning:** a fresh clone has no `logs/*.done` markers, so the run scripts treat the shipped checkpoints as
unfinished and **retrain and overwrite them**. Use `-DryRun` first.

### 6. Evaluate
```powershell
py -m src.baselines            # results/baseline_results.csv
py -m src.evaluate             # results/deep_results.csv (every checkpoint, every group)
py -m src.ensemble      --model lstm --variant res_ws_dm-pressure-temperature-humidity --seeds 42 43 44
py -m src.calibrate     --model lstm --variant res_ws_dm-pressure-temperature-humidity
py -m src.event_metrics --model lstm --variant res_ws_dm-pressure-temperature-humidity
py -m src.figures --variants lstm_res_ws_dm-pressure-temperature-humidity cnn_res_ws_dm-pressure-temperature-humidity
```
Replace `lstm` by `cnn` for the other architecture. The summary table was built with:
```powershell
py -m src.compare_variants --variants lstm_res_ws_dm-pressure-temperature-humidity cnn_res_ws_dm-pressure-temperature-humidity cnn_res_dm-pressure-temperature-humidity "cnn_res_ws_dm-pressure-temperature-humidity@42" cnn_res_ws_fut_dm-pressure-temperature-humidity lstm_res_dm-pressure-temperature-humidity "lstm_res_ws_dm-pressure-temperature-humidity@42" lstm_res_ws_fut_dm-pressure-temperature-humidity
```
The `a` checkpoints (`cnn_res_dm-…`, `lstm_res_dm-…`) are not shipped, so that command and `src.select_final`
need phase 1 to be run first. Everything else above works with the shipped checkpoints once `data/processed/`
exists.

### 7. Dashboard
```powershell
streamlit run src/app/dashboard.py
```
- **Sample file / Upload CSV:** offline. The CSV needs hourly columns `datetime, pm25, temperature_2m,
  relative_humidity_2m, wind_speed_10m, wind_direction_10m, surface_pressure, precipitation`.
- **Live: type a city:** needs internet and the key (from `$env:OPENAQ_API_KEY` or pasted in the sidebar).

### 8. Live city mode (command line)
```powershell
py -m src.live Toronto                     # several matches: list printed, first used; --pick 2 for another
py -m src.live --lat 30.04 --lon 31.24     # or coordinates
py -m src.live Jakarta --save              # also save to results/live_checks/<city>_<time>.json
py -m src.live --check results/live_checks/<file>.json    # after the 24 h: compare with what was measured
```
- Live mode uses the 3-seed headline ensemble with the raw 80% band. Calibration is not applied because it did
  not transfer to unseen cities.
- Quantiles are clipped at 0 µg/m³.
- It refuses, with a clear message, when the newest reading is older than 6 h or the 72-hour window has gaps
  that cannot be filled.
- Live cities are not formally evaluated; only Canberra and Fairbanks are.

## Reproducibility
- **Seeds:**
  - `seed: 42` in `config.yaml` for phase 1.
  - The final models add seeds 43 and 44; ensembles average the three.
  - Results were produced on CPU.
- **Leave-city-out:**
  - Training cities are split by time (70% train / 15% validation / 15% same-city test), never at random.
  - Validation cities (Bangkok, Santiago) are never trained on; early stopping and model choice use them only.
  - Test cities (Canberra, Fairbanks) are never used for any choice. `load_config` refuses a city that is in
    both lists.
- **Seeded test-city draw:**
  - The two test cities were drawn by `src/tools/draw_test_cities.py` with
    `random.Random(2026).sample(pool, 2)`.
  - The pool was every new city with at least 17,000 hourly PM2.5 rows.
  - The draw ran before any model result was seen. The log is kept as evidence in
    [docs/draw_log.txt](docs/draw_log.txt).
- **Pre-registered choices:**
  - The variant ladder rule is in `src/select_final.py`, with its result in `results/selection.json` (v1.0: in tag `v1.0` and `archive_v1_0/`).
  - The headline architecture rule is in `results/headline_decision.txt` (v1.0: in tag `v1.0` and `archive_v1_0/`; v1.1: [results/headline_decision_v1_1.txt](results/headline_decision_v1_1.txt)).
  - The variant ladder rule reads only the validation cities (`select_final.py` never loads held-out windows).
  - The headline architecture was chosen by the pre-agreed rule on validation-city MAE. The ensemble script
    also computed held-out numbers in the same step, so the order cannot be proven from the files. On held-out
    data the CNN ensemble was slightly better than the LSTM, so the choice did not favour the held-out result.
- **No leakage:**
  - Scalers are fitted on training data only.
  - Per-window PM2.5 scaling uses only the 72 input hours.
  - `py -m src.sanity_checks` verifies this.
- **Data:**
  - Raw data are not in the repository.
  - OpenAQ and Open-Meteo data can be revised, so a fresh download may differ slightly from the one used here.

## Data sources and credits
- **[OpenAQ](https://openaq.org)**: PM2.5 measurements (API v3). OpenAQ aggregates data from many providers, each
  with its own licence and attribution requirements.
- **[Open-Meteo](https://open-meteo.com)**: weather through its historical (ERA5-based) and forecast APIs, plus
  geocoding.
- **ERA5 reanalysis**: Copernicus Climate Change Service (C3S), Hersbach et al. (2020), *The ERA5 global
  reanalysis*, Q. J. R. Meteorol. Soc.
- **AQI bands**: US EPA 2024 PM2.5 breakpoints, used in `src/alerts.py`. Source: EPA fact sheet "Final Updates
  to the Air Quality Index (AQI) for Particulate Matter", February 2024, effective 6 May 2024. The AQI is based on
  24-hour averages; the dashboard applies the bands to hourly forecasts, so its categories are indicative.

**Check each source's current terms of use and attribution rules before publishing results or using the data
commercially.**

## Limitations
- Only two test cities, and they behave very differently: the model loses 14% to persistence in Canberra and
  wins 5% in Fairbanks. Results for other cities may differ.
- Model choice rested on two validation cities. The single-seed ablation shows that their ranking does not carry
  over cleanly to the test cities.
- Interval calibration fitted on the validation cities does not transfer, so the dashboard shows the raw band
  in every mode.
- Over both test cities the day-block bootstrap interval of MAE(model) − MAE(persistence) includes zero for
  both architectures (results/FINAL_RESULTS.md §8). See §9 there for further cautions (barely-trained seeds,
  overlapping windows, sensors, AQI averaging).
- Future-weather variants were trained and scored with ERA5 reanalysis as a perfect forecast, softened with
  added noise. The models barely use this input.
- Live mode feeds Open-Meteo forecast-model weather into models trained on ERA5. It depends on OpenAQ sensors
  reporting within the last 6 hours.
- General guidance only, not medical advice.

## Roadmap (v2)
- **Boundary-layer height** (ERA5) as an input. Shallow mixing layers trap pollution and are a major driver of
  PM2.5 episodes.
- **Wildfire smoke:** satellite fire detections and smoke forecasts, to anticipate events like those in Fairbanks.
- **Imagery:** satellite aerosol optical depth to add spatial context beyond the nearest sensors.
- More test cities and more seeds, so that differences of a few percent can be judged properly.

## AI assistance
The code was developed with AI assistance (Claude, by Anthropic) and reviewed by the authors. The authors are
responsible for the design decisions, the experiments and the reported results.

## Authors
- *Name 1* (*role / contact*)
- *Name 2*

Course: Neural Network & Deep Learning (PCCCS582).

## License
MIT. See [LICENSE](LICENSE).

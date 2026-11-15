# PM2.5 24-hour probabilistic forecasting for unseen cities (v1.1)

A deep-learning project (PyTorch) that reads the past 72 hours of PM2.5 and weather for a city and forecasts the
next 24 hours as 10th / 50th / 90th percentile curves, then turns that forecast into a US EPA air-quality band and
an early warning when pollution is about to rise above a threshold. The models are tested on whole cities they
never saw during training. A Streamlit dashboard runs offline on demo files and can also forecast any city by name
from the latest OpenAQ measurements.

Sustainable Development Goals: [SDG 3, Good Health and Well-being](https://sdgs.un.org/goals/goal3) (primary) and
[SDG 13, Climate Action](https://sdgs.un.org/goals/goal13) (secondary).

**Versions.** This is v1.1. The first version is tag [`v1.0`](../../tree/v1.0) (14 training cities, tested on
Canberra and Fairbanks). v1.1 follows a protocol written and committed before any v1.1 result:
[docs/V1_1_PROTOCOL.md](docs/V1_1_PROTOCOL.md), with every later change logged at its end.

## Cities and split

26 cities, hourly data 2022-01-01 to 2024-12-31 (`config.yaml`). The split is by whole city:

| role | cities | used for |
|---|---|---|
| training (19) | beijing, los_angeles, london, lahore, dhaka, denver, medellin, nairobi, lima, warsaw, phoenix, chiang_mai, seattle, addis_ababa, salt_lake_city, sofia, krakow, sao_paulo, hanoi | training, split by time 70 / 15 / 15 (train / early-stopping check / "same city, later time" test) |
| validation (4) | bangkok, santiago, canberra, fairbanks | early stopping, tuning and every model choice; never trained on |
| test (3) | **almaty, chicago, houston** | scored once, after every choice was committed; never trained on, never used for choosing |

The three test cities were drawn at random (`random.Random(2027)`, from the 8 eligible new cities) before any v1.1
model was trained; the log is [docs/draw_log_v1_1.txt](docs/draw_log_v1_1.txt).

## Headline result

Test cities almaty + chicago + houston, 19,623 forecast windows. Errors in µg/m³ of the median forecast (q50),
pooled over all 24 lead hours. Skill = 1 − MAE / MAE of the reference. Interval = day-block bootstrap, 95%.
Full tables: [results/FINAL_RESULTS_v1_1.md](results/FINAL_RESULTS_v1_1.md).

| forecaster | MAE | RMSE | MAE − persistence [95% interval] | change vs persistence | skill vs yesterday | skill vs ridge | 80% interval coverage (raw) |
|---|---|---|---|---|---|---|---|
| **LSTM ensemble + shrinkage (pre-registered headline)** | **6.706** | **15.172** | **−1.016 [−1.098, −0.933]** | **−13.2% [−14.2, −12.1]** | **0.184** | **0.091** | **0.527** |
| LSTM ensemble, plain (no shrinkage) | 6.506 | 14.603 | −1.217 [−1.347, −1.095] | −15.8% [−17.4, −14.2] | 0.208 | 0.119 | 0.746 |
| CNN ensemble, plain | 6.936 | 15.751 | −0.787 [−0.916, −0.666] | −10.2% [−11.9, −8.6] | 0.156 | 0.060 | 0.726 |
| baseline: persistence | 7.722 | 17.748 | – | – | 0.060 | −0.046 | – |
| baseline: same hour yesterday | 8.214 | 17.804 | – | – | 0.000 | −0.113 | – |
| baseline: ridge regression | 7.381 | 14.208 | – | – | 0.101 | 0.000 | – |

"Ensemble" = the average of 3 seeds (42, 43, 44). Shrinkage pulls each forecast toward the last observed value, with
one weight per lead hour fitted on the validation cities.

**In plain words:**
- On the three test cities every model beats persistence ("the next 24 hours equal the last observed value"),
  in each city separately as well as pooled. The pre-registered headline is 13.2% better than persistence.
- **Tuning gave no reliable gain, so the final models use the v1 settings.** The single-seed tuning gains
  (CNN dropout 0.3: +2.5%; LSTM scale floor 1.5: +3.5%) shrank to +1.87% and +1.32% with 3 seeds, below the
  pre-registered 2% margin. The 50/50 CNN + LSTM blend gained only +0.13% on validation and was not used.
- **Shrinkage was chosen by the rule but made the test result worse.** Its +4.04% validation gain was in-sample.
  On the test cities the plain LSTM is better (6.506 against 6.706) and its 80% band covers 0.746 of the truth
  against 0.527 with shrinkage. The headline stays as decided, because the protocol forbids changes after the
  test; the plain LSTM is shown next to it for this reason, and it is the model the dashboard uses.
- Ridge regression has the lowest RMSE (14.208): the neural models win on typical hours, not on the largest errors.

![MAE by lead hour on the test cities](results/mae_by_horizon_heldout.png)

(The figure shows the plain ensembles; the figure tool cannot draw the shrinkage variant.)

## Project structure

```
aq-forecast/
├── config.yaml              cities, split, dates, windows, cleaning, training, alert and demo-model settings
├── requirements.txt         pinned dependencies
├── .env.example             the one secret this project needs (OPENAQ_API_KEY)
├── src/
│   ├── download_pm25.py     download_weather.py
│   ├── clean.py             features.py   split.py   windows.py
│   ├── models.py            losses.py     train.py   ckpt_name.py   select_tuning.py
│   ├── evaluate.py          baselines.py  sanity_checks.py
│   ├── posthoc.py           ensemble.py   calibrate.py   shrink.py   blend.py   event_metrics.py
│   ├── compare_variants.py  bootstrap_ci.py   figures.py
│   ├── alerts.py            forecast_weather.py   live.py   make_samples.py   utils.py
│   ├── app/                 dashboard.py (Streamlit), band_text.py (EPA/AirNow text)
│   └── tools/               check_data.py  scan_cities.py  draw_test_cities.py  decide_v1_1.py  write_final_v1_1.py
├── scripts/                 PowerShell training runners (run_tuning.ps1, run_final.ps1; v1: run_phase1/2.ps1)
├── tests/                   unit tests + saved fake API responses (tests/fixtures/)
├── docs/                    ARCHITECTURE.md, V1_1_PROTOCOL.md, draw logs, scan_results.csv
├── data/sample/             small demo CSVs for the offline dashboard (raw/interim/processed are not committed)
├── checkpoints/             final models: LSTM and CNN, v1 baseline configuration, seeds 42, 43, 44
└── results/                 FINAL_RESULTS_v1_1.md, headline_decision_v1_1.txt, tables (.csv/.md/.json), figures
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
py -m unittest discover -s tests -v    # no network needed (fake API responses, synthetic data)
```

### 3. Set the OpenAQ key (needed for downloading and for live mode)
Get a free key at [OpenAQ](https://explore.openaq.org/register) and set it in the same PowerShell window:
```powershell
$env:OPENAQ_API_KEY="your_key_here"
```
The code only reads this environment variable (the dashboard also accepts it pasted in the sidebar).
`.env.example` documents it; no `.env` file is loaded automatically.

### 4. Download and prepare the data
```powershell
py -m src.download_pm25        # data/raw/pm25/<city>.csv  (safe to re-run: finished cities are skipped)
py -m src.download_weather     # data/raw/weather/<city>.csv
py -m src.tools.check_data     # rows, date range and PM2.5 summary per city
py -m src.clean                # data/interim/
py -m src.windows              # data/processed/ (windows + train-only scaler)
py -m src.sanity_checks        # leakage / alignment / shape checks: must print "9/9 checks passed"
```
The test-city draw (`py -m src.tools.draw_test_cities`) has already been run once and refuses to run again;
re-drawing would defeat its purpose.

### 5. Train (not needed to use the shipped models)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_tuning.ps1 -DryRun   # list the 7 tuning runs per architecture
powershell -ExecutionPolicy Bypass -File scripts\run_tuning.ps1           # one-factor-at-a-time tuning, seed 42
py -m src.select_tuning                                                    # 2% rule on validation cities -> results/tuning_selection.json
powershell -ExecutionPolicy Bypass -File scripts\run_final.ps1            # chosen + baseline configuration, seeds 42 43 44
```
One model on its own (the final LSTM, seed 42):
```powershell
py -m src.train --model lstm --residual --demean pressure,temperature,humidity --window-scale --seed 42
```
Only the final baseline checkpoints are shipped. A fresh clone has no `logs/*.done` markers, so the run scripts
may **retrain and overwrite** the shipped checkpoints: use `-DryRun` first.

### 6. Evaluate
Validation cities first (no test-city data is opened), then the decision, then the test cities:
```powershell
$L = "lstm_res_ws_dm-pressure-temperature-humidity"
$C = "cnn_res_ws_dm-pressure-temperature-humidity"
$B = "blend_${C}__${L}"
py -m src.baselines
py -m src.ensemble  --model lstm --variant res_ws_dm-pressure-temperature-humidity --seeds 42 43 44 --groups valcity
py -m src.calibrate --model lstm --variant res_ws_dm-pressure-temperature-humidity --seeds 42 43 44 --groups valcity
py -m src.shrink    --model lstm --variant res_ws_dm-pressure-temperature-humidity --seeds 42 43 44
py -m src.tools.decide_v1_1        # writes results/headline_decision_v1_1.txt (validation only)
# test cities, scored once:
py -m src.ensemble  --model lstm --variant res_ws_dm-pressure-temperature-humidity --seeds 42 43 44 --groups same_test heldout
py -m src.event_metrics --model lstm --variant res_ws_dm-pressure-temperature-humidity --seeds 42 43 44 --shrink both
py -m src.compare_variants --variants $L $C $B --shrink both
py -m src.bootstrap_ci --variants $L $C $B --shrink both
py -m src.figures --variants $L $C $B
py -m src.tools.write_final_v1_1   # writes results/FINAL_RESULTS_v1_1.md
```
Replace `lstm` by `cnn` (or `blend` with `--variant $B`) for the other models. Every post-hoc tool takes
`--groups`, so validation numbers can be produced without touching the test cities.

## Dashboard

```powershell
streamlit run src/app/dashboard.py
```
For live mode, set the key first in the same window: `$env:OPENAQ_API_KEY="your_key_here"`.

Choose the mode in the sidebar under "Input":
- **Sample file** (offline): demo CSVs from `data/sample/`.
- **Upload CSV** (offline): hourly columns `datetime, pm25, temperature_2m, relative_humidity_2m,
  wind_speed_10m, wind_direction_10m, surface_pressure, precipitation`; it also asks for the latitude and longitude.
- **Live: type a city**: needs internet and `OPENAQ_API_KEY`. Uses the latest OpenAQ PM2.5 sensors within 25 km
  and Open-Meteo weather. It refuses, with a clear message, when the newest reading is older than 6 h or the
  72-hour window has gaps that cannot be filled.

Every mode uses the plain 3-seed LSTM ensemble with the raw 80% band (`config.yaml` `demo`, checked against
`results/headline_decision_v1_1.txt`), not the shrinkage headline; see the protocol change log for why. The page
shows the EPA band of the forecast peak, the hourly chart over the band colours, who is affected, what to do
(quoted EPA/AirNow text), how confident the forecast is, and data sources. Quantiles are clipped at 0 µg/m³.

Live mode from the command line:
```powershell
py -m src.live Toronto                     # several matches: list printed, first used; --pick 2 for another
py -m src.live --lat 30.04 --lon 31.24     # or coordinates
py -m src.live Jakarta --save              # also save to results/live_checks/<city>_<time>.json
py -m src.live --check results/live_checks/<file>.json    # after the 24 h: compare with what was measured
```

## Reproducibility
- **Rules first:** the protocol (commit d8fd0a6), the blend and decision amendments (commit d285de2) and the
  headline decision (`results/headline_decision_v1_1.txt`, commit 51d12be) were all committed before any
  test-city number existed. The test cities were then scored once (commit 254a993) and nothing was changed after.
- **Leave-city-out:** training cities are split by time, never at random; validation and test cities are never
  trained on; `load_config` refuses a city listed as both a validation and a test city.
- **No leakage:** scalers are fitted on training data only; per-window scaling uses only the 72 input hours;
  `py -m src.sanity_checks` verifies this.
- **Seeds:** 42, 43, 44, ensembles average the three; results were produced on CPU.
- **Data:** raw data are not in the repository. OpenAQ and Open-Meteo data can be revised, so a fresh download may
  differ slightly.

## Limitations
- **Three test cities**, one of them (almaty) with much higher pollution: its MAE is 13–15 µg/m³ against 3–4 in
  chicago and houston, so it dominates the pooled numbers, and every model forecasts too low there. A different
  draw could give a different picture.
- **On the validation cities the plain models only tie persistence** (plain LSTM +0.015 µg/m³, interval
  [−0.078, +0.108]). The gain on the test cities is not uniform across unseen cities.
- **Shrinkage was selected on an in-sample gain** and hurt on the test cities; it stays in the headline because
  the protocol forbids changing it afterwards.
- **The 80% intervals under-cover on new cities** (0.527 to 0.746 raw on the test cities), and calibration fitted
  on the validation cities did not transfer, so the dashboard shows the raw band.
- **Onset warnings are no better than "same hour yesterday" for the headline:** cautious-rule F1 0.575 at
  35.5 µg/m³ and 0.521 at 55.5 µg/m³, against 0.620 and 0.578. The plain LSTM ties yesterday at 35.5 (0.618) and
  beats it at 55.5 (0.629).
- **The bootstrap intervals are too narrow, not too wide:** neighbouring days overlap through the 72-hour input,
  and the choice of cities is not covered.
- **The validation cities include canberra and fairbanks**, whose v1.0 test results were already known.
- **Not comparable with v1.0:** the test and training cities differ, so the change from v1.0 cannot be credited
  to v1.1; no tuned setting was adopted.
- **Data:** OpenAQ ground sensors (up to four averaged within 25 km), gaps of up to 3 h interpolated, ERA5
  reanalysis weather for the past only. Live mode depends on sensors reporting within 6 h. EPA bands are defined
  for 24-hour averages and are applied here to hourly forecasts, so the categories are indicative.
- General guidance only, not medical advice.

## Data sources and credits
- **[OpenAQ](https://openaq.org)**: PM2.5 measurements (API v3). OpenAQ aggregates data from many providers, each
  with its own licence and attribution requirements.
- **[Open-Meteo](https://open-meteo.com)**: weather through its historical (ERA5-based) and forecast APIs, plus
  geocoding.
- **ERA5 reanalysis**: Copernicus Climate Change Service (C3S), Hersbach et al. (2020), *The ERA5 global
  reanalysis*, Q. J. R. Meteorol. Soc.
- **AQI bands and health text**: US EPA 2024 PM2.5 breakpoints ("Final Updates to the Air Quality Index (AQI) for
  Particulate Matter", February 2024) in `src/alerts.py`; EPA/AirNow band meanings and advice, quoted in
  `src/app/band_text.py` with their source links.

**Check each source's current terms of use and attribution rules before publishing results or using the data
commercially.**

## Roadmap (v2)
- **Boundary-layer height** (ERA5) as an input: shallow mixing layers trap pollution.
- **Wildfire smoke:** satellite fire detections and smoke forecasts.
- **Imagery:** satellite aerosol optical depth for spatial context beyond the nearest sensors.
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

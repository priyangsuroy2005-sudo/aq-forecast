# Final results: 24-hour PM2.5 forecasts for unseen cities

**Headline model:** LSTM, variant `b` (`lstm_res_ws_dm-pressure-temperature-humidity`). It is a 3-seed ensemble (seeds 42, 43, 44) with residual target, window scaling and de-meaned pressure, temperature and humidity. It uses no future weather.
**Other architecture (also reported):** the CNN with the same variant, also a 3-seed ensemble.

How the headline model was chosen:
- The variant (`b`) was chosen per architecture by `src/select_final.py`, on the validation cities only (Bangkok, Santiago), before training seeds 43 and 44.
- The headline architecture was chosen by the pre-agreed rule on validation-city MAE. The ensemble script also computed held-out numbers in the same step, so the order cannot be proven from the files. See `results/headline_decision.txt`.
  - LSTM 4.174 vs CNN 4.179 µg/m³.
  - That gap is 0.1%, so on validation the two are a statistical tie. The rule only breaks the tie.
  - On held-out data the CNN ensemble was slightly better than the LSTM (MAE 4.149 vs 4.189), so the choice did not favour the held-out result.

Test cities: **Canberra** and **Fairbanks**. No model, threshold or calibration was fitted on them, and nothing was changed after their numbers were seen.

Conventions:
- All errors are in µg/m³, over all 24 lead hours, using the median forecast (q50).
- Skill = 1 − MAE_model / MAE_reference. A positive value means the model is better.

---

## 1. Seed spread (single seeds vs ensemble)

| Model | Group | seed 42 | seed 43 | seed 44 | mean ± sd (n=3) | **Ensemble** |
|---|---|---|---|---|---|---|
| LSTM b (headline) | valcity | 4.240 | 4.288 | 4.310 | 4.279 ± 0.036 | **4.174** |
| LSTM b (headline) | heldout | 4.229 | 4.378 | 4.335 | 4.314 ± 0.076 | **4.189** |
| CNN b | valcity | 4.356 | 4.231 | 4.247 | 4.278 ± 0.068 | **4.179** |
| CNN b | heldout | 4.298 | 4.321 | 4.281 | 4.300 ± 0.020 | **4.149** |

- Ensembling lowers MAE by 0.10–0.15 µg/m³ (2.3–3.5%) compared with the average single seed, in both architectures and both groups.
- Seed-to-seed sd is 0.02–0.08 µg/m³. Differences between models smaller than about 0.1 µg/m³ are within this noise.

## 2. Main result: held-out cities (Canberra + Fairbanks, 11,086 windows)

| Forecaster | MAE | RMSE | Skill vs persistence | Skill vs same-hour-yesterday | Skill vs ridge |
|---|---|---|---|---|---|
| **LSTM b ensemble (headline)** | **4.189** | **13.362** | **−0.007** | **+0.179** | **+0.251** |
| CNN b ensemble | 4.149 | 13.423 | +0.003 | +0.187 | +0.258 |
| baseline: persistence | 4.161 | 14.141 | 0 | | |
| baseline: same-hour-yesterday | 5.105 | 15.591 | −0.227 | | |
| baseline: ridge (trained on training cities) | 5.590 | 13.446 | −0.343 | | |

**The headline model does not beat persistence on overall MAE in the unseen cities.** It is 0.028 µg/m³ (0.7%) worse.
- The CNN ensemble is 0.3% better than persistence. That gap is also within seed noise, so neither architecture really beats persistence on MAE.
- Both clearly beat same-hour-yesterday (about 18% lower MAE) and the ridge regression (about 25% lower MAE).
- On RMSE the headline model is 5.5% better than persistence (13.36 vs 14.14). It makes fewer very large misses, even though its typical error is no smaller.

## 3. Per city (held-out test cities; validation cities for context)

| Group | City | Windows | MAE model | Bias model (pred − truth) | MAE persistence | Skill vs persistence |
|---|---|---|---|---|---|---|
| heldout | **Canberra** | 6894 | 2.282 | +0.431 | 1.995 | **−0.144** |
| heldout | **Fairbanks** | 4192 | 7.325 | −0.226 | 7.723 | **+0.051** |
| valcity | Bangkok | 5187 | 3.992 | −0.260 | 4.015 | +0.006 |
| valcity | Santiago | 6900 | 4.311 | −0.349 | 3.908 | −0.103 |

(Headline LSTM ensemble.)

- The CNN ensemble shows the same pattern: Canberra −0.124 (bias +0.23), Fairbanks +0.057 (bias −0.90).
- In **Canberra** the air is usually clean and changes slowly, so "tomorrow = now" is very hard to beat. The model loses 14% there and over-forecasts slightly on average.
- In **Fairbanks**, with more variable pollution (winter inversions, wildfire smoke), the model is 5% better than persistence.

## 4. Lead time: hours 1–12 vs 13–24 (MAE)

| Group | Forecaster | Hours 1–12 | Hours 13–24 | All |
|---|---|---|---|---|
| heldout | **LSTM b ensemble** | 3.532 | 4.846 | 4.189 |
| heldout | CNN b ensemble | 3.475 | 4.823 | 4.149 |
| heldout | persistence | 3.423 | 4.899 | 4.161 |
| heldout | same-hour-yesterday | 5.063 | 5.147 | 5.105 |
| heldout | ridge | 5.066 | 6.113 | 5.590 |
| valcity | **LSTM b ensemble** | 2.951 | 5.397 | 4.174 |
| valcity | persistence | 2.607 | 5.302 | 3.954 |

Skill vs persistence on held-out:

| Model | Hours 1–12 | Hours 13–24 |
|---|---|---|
| LSTM | −3.2% | +1.1% |
| CNN | −1.5% | +1.5% |

- On valcity the model loses in both blocks: −13% in hours 1–12 and −2% in hours 13–24.
- The model's relative position improves with lead time, but the late-hour advantage on held-out cities is only about 1–2%.
- The per-hour curves are in `mae_by_horizon_heldout.png`.

## 5. Calibration of the 80% interval (q10–q90)

The CQR offsets were fitted on valcity only. Valcity coverage after calibration is therefore about 80% by construction (in-sample). **Held-out is the only fair test.**

| Model | Group | Coverage before | Coverage after | Width before (µg/m³) | Width after (µg/m³) |
|---|---|---|---|---|---|
| **LSTM b ensemble** | valcity (in-sample) | 84.6% | 79.8% | 15.80 | 14.63 |
| **LSTM b ensemble** | **heldout (fair test)** | **83.1%** | **69.8%** | 13.86 | 12.72 |
| CNN b ensemble | valcity (in-sample) | 83.3% | 79.8% | 14.92 | 14.16 |
| CNN b ensemble | **heldout (fair test)** | **86.7%** | **80.9%** | 14.73 | 13.98 |

- **For the headline LSTM, calibration made the held-out intervals worse.**
  - The raw interval was already close to nominal (83%).
  - Valcity said the intervals were too wide, so the early-hour offsets shrink them by about 1.5 µg/m³.
  - In Canberra and Fairbanks that shrinking drops coverage to 70%.
- For the CNN the same procedure happened to land on target (81%).
- What carries over is that the raw intervals are slightly conservative on unseen cities. The size of the correction does not carry over from two validation cities to two other cities.

## 6. Onset warnings

An onset event is a window where PM2.5 is below the threshold now (last observed value < threshold) but reaches it within the next 24 h. Only windows that start below the threshold are scored.

Rules and baselines:
- **rule 1**: q50 maximum ≥ threshold.
- **rule 2**: raw q90 maximum ≥ threshold.
- **rule 2c**: calibrated q90 maximum ≥ threshold.
- **Persistence** never warns by construction, so its recall is 0 and its precision is undefined.

### Event counts per city

| Group | City | Windows below 35.5 | Onsets ≥ 35.5 | Windows below 55.5 | Onsets ≥ 55.5 |
|---|---|---|---|---|---|
| heldout | Canberra | 6867 | 195 | 6877 | 104 |
| heldout | Fairbanks | 3950 | 605 | 4072 | 293 |
| valcity | Bangkok | 4379 | 565 | 5071 | 290 |
| valcity | Santiago | 4730 | 507 | 6125 | 400 |

### Held-out scores, headline LSTM b ensemble

| Threshold | Rule | Events | Warnings | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| 35.5 | rule 1 (q50) | 800 | 95 | 0.088 | 0.737 | 0.156 |
| 35.5 | rule 2 (raw q90) | 800 | 662 | 0.389 | 0.470 | **0.425** |
| 35.5 | rule 2c (calibrated q90) | 800 | 672 | 0.385 | 0.458 | 0.418 |
| 35.5 | persistence | 800 | 0 | 0.000 | n/a | 0.000 |
| 35.5 | same-hour-yesterday | 800 | 749 | 0.386 | 0.413 | 0.399 |
| 55.5 | rule 1 (q50) | 397 | 47 | 0.086 | 0.723 | 0.153 |
| 55.5 | rule 2 (raw q90) | 397 | 297 | 0.426 | 0.569 | **0.487** |
| 55.5 | rule 2c (calibrated q90) | 397 | 301 | 0.428 | 0.565 | **0.487** |
| 55.5 | persistence | 397 | 0 | 0.000 | n/a | 0.000 |
| 55.5 | same-hour-yesterday | 397 | 385 | 0.403 | 0.416 | 0.409 |

CNN b ensemble on held-out, F1 (rule 2 / rule 2c):

| Threshold | Rule 2 | Rule 2c |
|---|---|---|
| 35.5 | 0.430 | 0.433 |
| 55.5 | 0.466 | 0.473 |

Valcity, headline model:

| Threshold | F1 rule 2c | Recall rule 2c | F1 same-hour-yesterday |
|---|---|---|---|
| 35.5 | 0.502 | 0.785 | 0.375 |
| 55.5 | 0.458 | 0.743 | 0.326 |

Full tables, including tp/fp/fn: `event_metrics_*_ens42-43-44.csv`.

## 7. Ablation ladder on held-out cities

> **Single seed (42), NOT used for selection.** The ladder decision was made on valcity (see `results/selection.json`) before these numbers were computed. They are shown for transparency only.

| Variant (single seed 42) | Weather input | valcity MAE (used for selection) | heldout MAE | heldout RMSE | heldout skill vs persistence | heldout cov80 raw → calibrated |
|---|---|---|---|---|---|---|
| cnn_a (residual + de-mean) | none | 4.973 | **3.976** | 13.020 | **+0.044** | 77.7% → 28.8% |
| cnn_b (+ window scaling) *chosen* | none | 4.356 | 4.298 | 14.462 | −0.033 | 78.9% → 77.1% |
| cnn_c (+ future weather) | PERFECT (ERA5) | 4.437 | 4.060 | 13.283 | +0.024 | 79.9% → 75.6% |
| cnn_c (+ future weather) | REALISTIC (noise 0.25) | 4.442 | 4.063 | 13.285 | +0.024 | 80.0% → 75.7% |
| lstm_a (residual + de-mean) | none | 5.222 | 4.081 | 13.054 | +0.019 | 76.6% → 19.5% |
| lstm_b (+ window scaling) *chosen* | none | 4.240 | 4.229 | 13.862 | −0.017 | 83.5% → 68.8% |
| lstm_c (+ future weather) | PERFECT (ERA5) | 4.351 | 4.224 | 13.289 | −0.015 | 69.8% → 66.9% |
| lstm_c (+ future weather) | REALISTIC (noise 0.25) | 4.353 | 4.221 | 13.284 | −0.014 | 69.9% → 67.0% |

- On held-out, the single-seed **`a` variants have the lowest MAE**. Validation ranked them clearly worst (by 12–19%).
  - Their intervals cannot be calibrated across cities: valcity offsets shrink them to 20–29% coverage on held-out.
  - The validation ranking and the held-out ranking therefore disagree on MAE.
  - With two validation cities, two test cities and one seed per variant, this ranking is not reliable in either direction.
  - The selection was not revisited.
- Future weather (`c` vs `b`):
  - Perfect and realistic weather give almost identical scores. The models barely use the future-weather block.
  - On held-out, `c` is better than `b` for the CNN (−0.24 µg/m³) and the same for the LSTM. On valcity it was slightly worse for both.
  - There is no consistent gain.

## 8. How sure is "no better than persistence"? Day-block bootstrap

The 11,086 held-out windows are not independent: a window starts every 3 h and shares most hours with its neighbours. `src/bootstrap_ci.py` therefore resamples whole calendar days.
- Days are resampled within each city.
- 2000 resamples, seed 123.
- Inputs are the saved ensemble predictions; nothing was retrained.

Difference = MAE(model) − MAE(persistence) in µg/m³; negative means the model is better.

| Model | Group | Days | Difference | 95% interval |
|---|---|---|---|---|
| **LSTM b ensemble (headline)** | heldout, both cities | 1451 | **+0.028** | **[−0.078, +0.139]** |
| LSTM b ensemble | heldout, Canberra | 892 | +0.287 | [+0.181, +0.429] |
| LSTM b ensemble | heldout, Fairbanks | 559 | −0.398 | [−0.600, −0.212] |
| LSTM b ensemble | valcity, both cities | 1570 | +0.220 | [+0.183, +0.260] |
| CNN b ensemble | heldout, both cities | 1451 | −0.012 | [−0.139, +0.123] |
| CNN b ensemble | heldout, Canberra | 892 | +0.247 | [+0.120, +0.401] |
| CNN b ensemble | heldout, Fairbanks | 559 | −0.436 | [−0.699, −0.207] |
| CNN b ensemble | valcity, both cities | 1570 | +0.225 | [+0.183, +0.270] |

In plain words: over both test cities the interval includes zero for both models, so neither is distinguishable from persistence, while the city split is clear (reliably worse than persistence in Canberra and on the validation cities, reliably better in Fairbanks).

Full table: `bootstrap_ci.csv` / `bootstrap_ci.md`. Neighbouring days still overlap through the 72-hour input, so these intervals are, if anything, too narrow.

## 9. Limitations and cautions

- **Most headline checkpoints are barely trained.**
  - 4 of the 6 headline-family checkpoints were saved after epoch 1: LSTM b seeds 42 and 44, CNN b seeds 43 and 44.
  - Their validation-city loss never improved after the first epoch, and training stopped after the 6-epoch patience.
  - The other two were saved at epoch 3 (LSTM b seed 43) and epoch 8 (CNN b seed 42).
  - Source: `train_log_*.csv` and the `epoch` field in each checkpoint.
- **Seen cities, later time.** On the training cities' later data (same_test), ridge regression has a lower MAE than the headline LSTM ensemble: **10.87 vs 11.47 µg/m³**. The CNN ensemble scores 10.81 (`summary_table.csv`).
- **Sample size is smaller than the window counts suggest.**
  - Windows start every 3 hours and have a 72-hour input, so consecutive windows share 69 of 72 input hours.
  - The window counts (e.g. 11,086 held-out) are therefore not independent samples (see §8).
  - There are only 2 validation cities (Bangkok, Santiago) and 2 test cities (Canberra, Fairbanks).
- **Uneven same_test coverage.**
  - chiang_mai has no same_test windows.
  - medellin has only 272 same_test windows, and 33.9% of its hourly PM2.5 is missing after cleaning.
- **Sensors.**
  - Beijing, Los Angeles, Bangkok and Santiago average at most 3 sensors (the downloader's default number of candidates); the other cities up to 4.
  - The number of sensors actually kept per city was not recorded.
- **AQI bands.**
  - `src/alerts.py` uses the US EPA 2024 PM2.5 breakpoints. Source: EPA fact sheet "Final Updates to the Air Quality Index (AQI) for Particulate Matter", February 2024, effective 6 May 2024.
  - The bands are verified, but the dashboard applies them to hourly forecast values (the expected category uses the mean of the 24 hourly medians, the worst case uses the highest hourly q90).
  - The AQI is normally based on 24-hour averages, so the worst-case category is indicative only.
- **Known issue in a planning tool.** `src/tools/scan_cities.py` double-counts hours (Kathmandu shows 106.6% estimated coverage in `docs/scan_results.csv`). It was used only to shortlist candidate cities, not for any result.

---

## What the numbers show

- **On overall MAE in unseen cities, the model does not beat persistence.**
  - The headline LSTM ensemble is 0.7% worse than "the next 24 hours equal the last observed value".
  - The CNN ensemble is 0.3% better.
  - Both gaps are smaller than the seed-to-seed spread, so the honest summary is: no better than persistence on MAE.
- **It is much better than the other simple baselines.** MAE is about 18% lower than same-hour-yesterday and about 25% lower than the ridge regression.
- **It makes fewer large errors.** RMSE is 5.5% lower than persistence.
- **Where it helps and where it doesn't:**
  - It is 5% better than persistence in Fairbanks, the more variable city.
  - It is 14% worse in Canberra, where clean, stable air makes persistence nearly unbeatable.
  - It loses in hours 1–12 (−3%) and is roughly even to slightly better in hours 13–24 (+1%).
- **Onset warnings are where it adds something persistence cannot.**
  - Persistence can never warn of a coming exceedance.
  - The cautious q90 rule catches about 39–43% of onsets on held-out cities, with precision of 0.46–0.57. F1 is 0.42–0.49, against 0.40–0.41 for same-hour-yesterday.
  - That is a modest improvement, and more than half of the onsets are still missed.
  - The median-based rule is too timid for warnings: recall is under 10%.
- **Uncertainty intervals:**
  - The raw 80% intervals cover 83% on held-out cities, slightly conservative but usable.
  - The conformal calibration fitted on the validation cities **does not transfer** for the headline model. It lowers held-out coverage to 70%.
  - The dashboard and live mode therefore show the raw interval in every mode.
- **Limits:**
  - There are two test cities, and the results differ sharply between them.
  - Model choice rested on two validation cities. The ablation shows that their ranking does not carry over cleanly to the test cities.
  - Results for other cities may differ.

## Files

- `ensemble_*.csv`: single-seed and ensemble metrics.
- `headline_decision.txt`: the architecture decision.
- `calibration_*.json` and `calibration_report_*.csv`.
- `event_metrics_*.csv`, `lead_mae_*.csv`, `per_city_*.csv`.
- `summary_table.csv` and `.md`: all variants × groups.
- `bootstrap_ci.csv` and `.md`: day-block bootstrap intervals (§8).
- Figures:
  - `mae_by_horizon_{same_test,valcity,heldout}.png`
  - `per_city_mae.png`
  - `example_forecast.png` (Fairbanks, 2023-08-10 14:00 UTC)

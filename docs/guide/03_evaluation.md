# 03 Evaluation, post-hoc tools, selection, sanity checks and `src/tools/`

Files covered:
- **Evaluation:** `src/baselines.py`, `src/evaluate.py`, `src/posthoc.py`, `src/ensemble.py`, `src/calibrate.py`, `src/shrink.py`, `src/blend.py`, `src/event_metrics.py`, `src/alerts.py`, `src/bootstrap_ci.py`, `src/compare_variants.py`, `src/figures.py`.
- **Selection and checks:** `src/select_final.py`, `src/select_tuning.py`, `src/make_samples.py` (see guide 01), `src/sanity_checks.py` (detail in guide 06).
- **Tools:** everything in `src/tools/`.

## 30-second explanation
All evaluation is in µg/m³, on the median forecast (q50) for accuracy and on q10–q90 for the band.
- **Baselines:** persistence, same-hour-yesterday and ridge regression.
- **Post-hoc tools** never train. They load checkpoints, cache predictions in `results/predictions/`, and build:
  - seed ensembles;
  - a fixed 50/50 CNN+LSTM blend;
  - shrinkage toward persistence (weights fitted on the validation cities);
  - conformal interval calibration (fitted on the validation cities);
  - onset-warning scores and a day-block bootstrap interval.
- **Selection** uses only validation cities. The v1.1 decision script physically refuses to open the test-city file.

---

## 0. Every metric, with its formula as implemented

Notation: y = true PM2.5 (N windows × 24 hours), m = q50, lo = q10, hi = q90, p = persistence = `last_pm` repeated.

| Metric | Formula (code) | Where |
|---|---|---|
| **MAE** | mean over all windows and all 24 hours of \|m − y\| | `posthoc.mae`, `evaluate.compute_metrics` |
| **RMSE** | sqrt(mean((m − y)²)) | `posthoc.rmse` |
| **Skill vs X** | 1 − MAE_model / MAE_X (NaN if MAE_X = 0) | `posthoc.skill`; "skill vs yesterday/ridge" are computed the same way in `write_final_v1_1.py` |
| **MAE by lead hour** | mean over windows of \|m − y\|, per hour h | `evaluate.mae_by_horizon`, `figures.mae_by_horizon` |
| **80% coverage** | share of (window, hour) cells with lo ≤ y ≤ hi | `posthoc.coverage_width` |
| **Band width** | mean(hi − lo) | `posthoc.coverage_width` |
| **High-pollution precision/recall/F1** (evaluate.py only) | per (window, hour) cell: positive if ≥ 55.5; sklearn `precision_recall_fscore_support` | `evaluate.compute_metrics` |
| **Onset scores** | only windows with last_pm < thr. event = max_h y ≥ thr; warn = rule's max ≥ thr. recall = TP/(TP+FN); precision = TP/(TP+FP); F1 = 2TP/(2TP+FP+FN); NaN when the denominator is 0 | `posthoc.onset_scores` |
| **Bootstrap difference** | per window d_i = mean_h\|m−y\| − mean_h\|p−y\|; mean(d) = MAE_model − MAE_persistence; 95% interval from 2000 day-block resamples | `bootstrap_ci.day_block_bootstrap` |
| **Difference %** | 100 × diff / MAE_persistence (also for the interval ends) | `bootstrap_ci.run` |
| **Bias** | mean(m − y) per city; negative means the forecast is too low | `event_metrics.per_city_rows` |
| **Pinball (µg/m³)** | see guide 02 | `train.pinball_ugm3` |

Persistence can never warn of an onset: its "forecast maximum" is last_pm, which is below the threshold by construction. So its recall and F1 are 0 (FINAL_RESULTS_v1_1.md).

---

## 1. `src/baselines.py`
**30 s:** the three reference forecasters, scored on every group.

| Function | Signature → returns | What |
|---|---|---|
| `persistence` | `(X, out_len) -> (N, 24)` scaled | repeats the last scaled PM2.5 |
| `same_hour_yesterday` | `(X, out_len) -> (N, 24)` | `X[:, -24:, 0]`: hour h = the value 24 h earlier |
| `main` | `()` | fits `Ridge(alpha=1.0)` on `train.npz` (flattened 72 × 12 = 864 inputs → 24 scaled outputs); scores same_val, same_test, valcity and heldout; writes `results/baseline_results.csv` and `results/baseline_mae_by_horizon.csv`. Those two files are not in the repo; the reported baseline numbers come from `posthoc.baseline_predictions`. |

---

## 2. `src/evaluate.py`
**30 s:** the metrics, the prediction function used everywhere, the checkpoint loader, and a script that scores every checkpoint on every group.

`TEST_SETS = [train, same_val, same_test, valcity, heldout]`, `EVAL_NOISE_SEED = 123`.

| Function | Signature → returns | What |
|---|---|---|
| `load_scaler` | `() -> dict` | reads `data/processed/scaler.json` |
| `to_ugm3` | `(x, scaler)` | scaled PM2.5 → µg/m³ |
| `compute_metrics` | `(y_true, y_med, lo=None, hi=None, threshold=55.5) -> dict` | mae, rmse, coverage_80, precision, recall, f1, n |
| `mae_by_horizon` | `(y_true, y_med) -> (24,)` | MAE per lead hour |
| `prepare_inputs` | `(model, X)` | applies the checkpoint's own drop/demean |
| `predict` | `(model, X, device, batch=512, X_future=None, last_pm=None, pm_scale=None, scaler=None) -> (N,24,3)` µg/m³ | batched, no-grad; decodes with `to_ugm3_quantiles` (sorted) |
| `load_checkpoint` | `(path, cfg, device) -> (model, variant name)` | rebuilds the model from the checkpoint; attaches drop, demean, future, scaler, seed, scale_floor (3.0 if missing), hparams, augment |
| `main` | `(argv)` | `--future-eval-noise`, `--sets`; writes `results/deep_results[_fnoise..].csv` and `deep_mae_by_horizon[...].csv` (not in the repo for v1.1) |

---

## 3. `src/posthoc.py`
**30 s:** shared read-only helpers. Variant naming, the blend name, the prediction cache (keyed by checkpoint and window-file modification times), baseline predictions, metrics and markdown output.

Constants:
- `GROUPS = [same_test, valcity, heldout]`.
- `PRED_DIR = results/predictions`.
- `REALISTIC_NOISE = 0.25`.
- `BLEND_PREFIX = "blend_"`, `BLEND_SEP = "__"`, `BLEND_WEIGHTS = (0.5, 0.5)` (fixed by the protocol amendment).

| Function | Signature → returns | What |
|---|---|---|
| `weather_label` | `(n_future, noise) -> str` | readable weather label |
| `variant_name` | `(model, variant) -> str` | `--model cnn --variant res_ws` → `cnn_res_ws` |
| `parse_spec` | `(spec) -> (name, seeds or None)` | `name@42,43` syntax |
| `blend_name` | `(a, b) -> "blend_<a>__<b>"` | refuses nested blends |
| `is_blend`, `blend_parts` | | recognise and split a blend name |
| `blend_quantiles` | `(qa, qb, weights=(0.5,0.5))` | weighted average per quantile, then sort |
| `ckpt_mtimes` | `(name, seeds)` | the cache key (both parts for a blend) |
| `find_seeds` | `(name) -> [int]` | seeds with `<name>_s<digits>.pt`; the digit test stops `cnn` from matching `cnn_res_s42`, and a base name from matching a tuned `_fl5_s42` |
| `ckpt_path` | `(name, seed)` | `checkpoints/<name>_s<seed>.pt` |
| `members_label` | `(seeds)` | "ensemble of 3 seeds (42,43,44)" |
| `scaler`, `to_ugm3` | | global scaler, loaded once |
| `load_group` | `(group) -> dict` | npz arrays + `y_ug`, `past_ug`, `mtime`; cached in memory |
| `_predict_one` | `(path, g, noise)` | one checkpoint's forecast on one group (with its own floor) |
| `checkpoint_uses_future` | `(name, seed) -> int` | `n_future` of a checkpoint |
| `get_predictions` | `(name, seeds=None, noise=0.0, groups=GROUPS, verbose=True) -> dict` | per group: `q` = seed mean, re-sorted; `q_seeds` = each member. Uses the cache if checkpoint and data mtimes match, otherwise recomputes. A blend is built from the two ensembles. |
| `baseline_predictions` | `(group) -> {persistence, same_hour_yesterday, ridge}` (N, 24) µg/m³ | ridge is fitted on train and cached with the train file's mtime |
| `_ridge` | | fits `Ridge(alpha=1.0)` once |
| `mae`, `rmse`, `skill`, `coverage_width`, `onset_scores` | | section 0 |
| `fmt`, `write_markdown` | | table output without extra packages |

---

## 4. `src/ensemble.py`
**30 s:** averages the 3 seeds' quantile forecasts and reports per-seed, mean-of-seeds and ensemble MAE (plus coverage) per group.

| Function | Signature → returns | What |
|---|---|---|
| `check_groups` | `(groups) -> list` | valid groups, in canonical order |
| `ensemble_table` | `(P, groups) -> DataFrame` | rows "seed 42/43/44", "mean of single seeds", "ENSEMBLE" |
| `table_path` | `(P, groups)` | `results/ensemble_<key>.csv`, or `_<groups>` appended if not all three |
| `report` | `(P, groups)` | saves and prints |
| `main` | `(argv)` | `--model {cnn,lstm} --variant --seeds ... --future-eval-noise --groups` |

**Printed numbers:**
- **"mean of single seeds":** the average single-model MAE.
- **"ENSEMBLE":** the MAE of the averaged forecast. For the LSTM on the validation cities this is 4.068, against 4.174 for the mean of seeds (FINAL §1, per-seed table).

---

## 5. `src/calibrate.py` (CQR)
**30 s:** fits one additive correction per lead hour so that the q10–q90 band covers 80% on the validation cities. It is reported on the test cities as the fair check.

**Method (as implemented):**
1. Conformity score E = max(q10 − y, y − q90) per window and hour (E ≤ 0 means inside).
2. c_h = the empirical quantile at level ceil((n+1)·0.8)/n of E over the n validation windows (`method="higher"`). This is the split-conformal finite-sample correction.
3. Smooth c_h with a 5-point moving average (the window shrinks at the ends).
4. q10' = min(q10 − c_h, q50), q90' = max(q90 + c_h, q50); q50 is unchanged.

| Function | Signature → returns | What |
|---|---|---|
| `fit_offsets` | `(q, y, level=0.8, smooth=5) -> dict` | offsets (smoothed), offsets_raw, finite_sample_level, n_windows |
| `apply_calibration` | `(q, offsets)` | step 4 |
| `calibration_path`, `load_calibration` | | `results/calibration_<name>[_fnoise..].json` |
| `main` | `(argv)` | fits on valcity; writes the JSON and `calibration_report_<name>[_<groups>].csv` (coverage and width before/after per group, with a role column: IN-SAMPLE / seen cities / FAIR TEST) |

**v1.1 result:**
- **LSTM:** the band covered 0.746 raw and 0.727 calibrated on the test cities. Calibration did not help.
- **Shrunk headline:** 0.527 raw and 0.655 calibrated (FINAL §2, §4.4).
- **Dashboard:** therefore shows the raw band.
- **Validation file:** `finite_sample_level` = 0.80007 for n = 23,173 (the JSON file).

**Known issue:** the docstring still quotes v1 coverage numbers (79/85/83% → 70%) for "LSTM b". Those are v1.0 numbers, not v1.1 numbers.

---

## 6. `src/shrink.py` (v1.1)
**30 s:** pulls the forecast toward persistence by a learned amount per lead hour, fitted on the validation cities only.

**Method:** for each h, over all validation windows pooled:
- x = q50 − last_pm and t = y − last_pm;
- w_h = Σxt / Σx² (least squares through the origin; 0 if Σx² = 0);
- clip w_h to [0, 1], then smooth with a 3-point moving average;
- apply to all three quantiles: q' = last_pm + w_h (q − last_pm), clip at 0, sort.

| Function | Signature → returns | What |
|---|---|---|
| `fit_weights` | `(q50, y, last_pm, smooth=3) -> dict` | weights, weights_raw, weights_clipped, n_windows |
| `apply_shrink` | `(q, last_pm, weights) -> float32` | the formula; works on stacked seeds too |
| `shrink_path`, `load_shrink` | | `results/shrink_<name>[_fnoise..].json` |
| `with_shrink` | `(P, sh=None)` | applies shrinkage to a prediction dict; name gets `+shrink`; refuses weights fitted on other seeds or another noise setting |
| `shrink_modes` | `("off"/"on"/"both") -> [bool]` | used by `--shrink` |
| `main` | `(argv)` | predicts valcity only; refuses if `valcity.npz` holds non-validation cities; prints plain vs shrunk validation MAE (marked IN-SAMPLE) |

**v1.1 weights** (`headline_decision_v1_1.txt`): 0.43 at hour 1, rising to 0.70 at hours 21–24.
- **Validation:** 4.0678 → 3.9035 (+4.04%, in-sample).
- **Test cities:** it made the LSTM worse, 6.506 → 6.706 (FINAL §4.2).

---

## 7. `src/blend.py` (v1.1)
**30 s:** a fixed 0.5/0.5 average of two seed ensembles (CNN and LSTM), per quantile, then sorted. Nothing is fitted, so it cannot over-fit the validation cities.

| Function | Signature → returns | What |
|---|---|---|
| `safe_groups` | `(groups)` | refuses `heldout` together with any other group |
| `build` | `(a, b, seeds, groups=("valcity",), noise=0.0, verbose=True)` | `get_predictions(blend_name(a, b), ...)` |
| `main` | `(argv)` | `--a --b --seeds (42 43 44) --groups (default valcity) --future-eval-noise` |

**Result:** validation 4.0625 vs LSTM 4.0678 = +0.13%, below the 2% needed, so it was not the headline. On the test cities it scored 6.571 vs 6.506 for the LSTM (FINAL §1, §2).

---

## 8. `src/event_metrics.py`
**30 s:** does the model warn before air becomes unhealthy? Writes onset-warning tables (thresholds 35.5 and 55.5 µg/m³ from `config.yaml alerts.onset_thresholds`), MAE for hours 1–12 vs 13–24, and per-city MAE/bias/skill.

**Warning rules:**
- **Rule 1 "balanced":** q50 max ≥ threshold.
- **Rule 2 "cautious":** q90 max ≥ threshold.
- **Rule 2c:** rule 2 on the calibrated q90. It is omitted for +shrink, or when the calibration file was fitted on other seeds.
- **Baselines:** persistence and same-hour-yesterday.

| Function | Signature → returns | What |
|---|---|---|
| `onset_rows` | `(P, thresholds, groups, with_baselines=True, calibration=None)` | one row per group × threshold × rule (`onset_scores`) |
| `lead_block_rows` | `(P, groups)` | mae_h1_12, mae_h13_24, mae_all for model and baselines |
| `per_city_rows` | `(P, groups=("valcity","heldout"))` | n_windows, mae_model, bias_model, mae_persistence, skill |
| `report` | `(P, name, thresholds, shrunk=False, groups)` | writes `event_metrics_<key>[...].csv`, `lead_mae_<key>[...].csv`, `per_city_<key>[...].csv` |
| `main` | `(argv)` | `--model {cnn,lstm,blend} --variant --seeds --future-eval-noise --shrink --groups` |

**Headline test result:** cautious-rule F1 0.575 at 35.5 and 0.521 at 55.5, against same-hour-yesterday at 0.620 and 0.578 (FINAL §2).

---

## 9. `src/alerts.py`
**30 s:** the EPA PM2.5 bands (2024 breakpoints) and two functions that turn a forecast into a category and an onset warning.

**`BANDS`** (upper limit, name, short advice). `categorize` returns the first band whose limit is ≥ the value.

| Upper limit (µg/m³) | Category |
|---|---|
| 9.0 | Good |
| 35.4 | Moderate |
| 55.4 | Unhealthy for sensitive groups |
| 125.4 | Unhealthy |
| 225.4 | Very unhealthy |
| ∞ | Hazardous |

| Function | Signature → returns | What |
|---|---|---|
| `categorize` | `(pm25) -> (category, advice)` | band lookup |
| `make_alert` | `(median, upper, threshold=55.5) -> dict` | expected category from the **mean** of the 24 medians; worst case from the **max** of q90; message text. Used by `live.py` on the command line. |
| `onset_warnings` | `(last_pm, upper, thresholds, median=None) -> [dict]` | the **cautious rule**. Per threshold: if now ≥ threshold, "already above now (not an onset)"; else if max q90 ≥ threshold, WARNING from the first hour q90 reaches it (and says whether the median also does); else "no onset expected". Same definition as `event_metrics` rule 2. |

**Caveats (docstring):** the AQI is defined on 24-hour averages, but it is applied here to hourly forecasts, so the categories are indicative. "Not medical advice."

---

## 10. `src/bootstrap_ci.py`
**30 s:** a 95% interval for MAE(model) − MAE(persistence) that respects the strong overlap between windows. It resamples whole (city, day) blocks, stratified by city.

**Method:**
- Per window: d_i (section 0).
- Block = (city, UTC date of `end_time`).
- Per resample: within each city, draw that city's number of days with replacement, then take the window-weighted mean of d.
- Settings: 2000 resamples, `default_rng(123)`, re-seeded per row.
- Interval = 2.5th and 97.5th percentiles.
- It reads only the cached ensemble predictions; a stale or missing cache stops it.

| Function | Signature → returns | What |
|---|---|---|
| `scopes` | `(groups=("heldout","valcity"))` | heldout overall, each held-out city, valcity overall; `heldout.npz` is opened only if `heldout` is asked for |
| `day_block_bootstrap` | `(err_model, err_ref, city, day, n_boot=2000, seed=123, level=0.95) -> dict` | mean_diff, boot_mean, ci_low, ci_high, p_model_better (share of resamples < 0), n_windows, n_days |
| `load_cached_ensemble` | `(name, group, seeds)` | checks mtimes and alignment (`city`, `end_time`) |
| `run` | `(n_boot, seed, variants, seeds, shrink, groups) -> DataFrame` | all rows |
| `write_markdown` | `(df, path)` | readable summary |
| `main` | `(argv)` | `--n-boot --seed --variants --labels --seeds --shrink --out --groups` |

**How to read it:**
- **Negative difference:** the model is better.
- **Headline:** −1.016 [−1.098, −0.933] µg/m³, i.e. −13.2% [−14.2, −12.1].
- **Plain LSTM:** −1.217 [−1.347, −1.095] (FINAL §2).
- **"share of resamples with model better" = 1.00:** every resample favoured the model.

**Caveat:** neighbouring days still overlap through the 72-hour input, so the intervals are, if anything, too narrow.

**Known issue:** in `results/bootstrap_ci_v1_1.csv/.md` the plain LSTM rows carry the label "LSTM ensemble (headline)". The label was passed on the command line (`--labels "LSTM ensemble (headline)" "CNN ensemble" "50/50 blend" --shrink both --out bootstrap_ci_v1_1`, per the session log; the repository itself does not record the command, so **CHECK**). `--shrink both` then appends " +shrink" to it. `FINAL_RESULTS_v1_1.md` relabels it correctly, marking only the LSTM +shrink rows as headline.

---

## 11. `src/compare_variants.py`
**30 s:** one summary table of every variant (optionally +shrink) and the baselines, per group. Writes `results/summary_table.csv/.md`; `write_final_v1_1.py` builds the main FINAL tables from it.

| Function | Signature → returns | What |
|---|---|---|
| `variant_rows` | `(P, groups, thr, level)` | n, mae, rmse, skill, cov80_raw, width_raw, cov80_cal, width_cal, onset F1 at 55.5 (rules q50 and q90). The CQR offsets are fitted on valcity **of the same prediction set**, so for +shrink rows they are fitted after shrinkage. |
| `baseline_rows` | `(groups, thr)` | the same columns for the 3 baselines |
| `main` | `(argv)` | `--variants (spec[@seeds][+shrink]) --groups --realistic-noise --shrink` |

Future-weather variants are scored twice, tagged [PERFECT weather] and [REALISTIC weather]. No v1.1 final variant uses future weather.

---

## 12. `src/figures.py`
**30 s:** report figures at 200 dpi, in the Okabe-Ito colour-blind-safe palette with distinct line styles.

| Function | Signature → returns | What |
|---|---|---|
| `settings` | `(spec)` | prediction sets (plus realistic weather for `_fut`) |
| `short` | `(P)` | label |
| `mae_by_horizon` | `(all_sets, grp)` | `results/mae_by_horizon_<group>.png` |
| `per_city` | `(main_sets)` | `results/per_city_mae.png` (validation + held-out cities vs persistence) |
| `example_forecast` | `(P, thr, level, index=None)` | `results/example_forecast.png`: among held-out windows whose true 24 h **mean** ≥ 55.5, the one with the median 24 h mean (a typical polluted day); shows the **calibrated** band |
| `main` | `(argv)` | `--variants` (first = main model), `--example-index` |

**v1.1:**
- **Example:** almaty, 2024-02-27 14:00 UTC.
- **+shrink:** the tool cannot draw +shrink variants, so the headline is not in the figures (FINAL §2).

---

## 13. `src/select_final.py` (v1 only)
**30 s:** the v1 pre-registered ladder rule.
- **Ladder:** per architecture, a → b → c.
- **2% rule:** take the next step only if its validation MAE ≤ 0.98 × the current choice.
- **Future-weather variants:** decided with forecast noise 0.25.
- **Data:** reads `scripts/phase1_runs.json` and opens only `valcity.npz` (asserted).
- **Output:** writes `results/selection.json` (v1 file; in tag `v1.0` and `archive_v1_0/`).

| Function | What |
|---|---|
| `load_valcity(cfg)` | opens valcity only; asserts there are no other cities |
| `score(ckpt, vc, noise)` | (MAE, persistence MAE, uses_future) |
| `choose(ladder)` | applies the 2% rule; returns (chosen, reasons) |
| `main()` | runs everything; refuses if phase-1 checkpoints are missing |

Not used for v1.1, and its `a` checkpoints are not shipped.

## 14. `src/select_tuning.py` (v1.1)
**30 s:** applies the v1.1 tuning rule on validation-city MAE only.

**The rule:**
1. A single change is adopted if its MAE ≤ 0.98 × the base MAE.
2. If two values of one setting are adopted, only the better one counts.
3. With nothing adopted the base is kept. With one adopted, that run is final.
4. With two or more adopted, one confirmation run of base + all adopted changes is needed. The combination is kept only if it beats the best single run.

| Function | What |
|---|---|
| `load_spec` | reads `scripts/tuning_runs.json` |
| `run_list(spec)` | 7 runs per architecture with full args |
| `combined_args(spec, arch, adopted)` | args of the combined configuration |
| `decide(rows, margin=0.02)` | the rule above; status `final` or `needs_confirmation` |
| `confirm(decision, combined_mae)` | combined vs best single |
| `load_valcity(cfg)` | the only data file opened (asserted) |
| `score(ckpt, vc, cfg)` | (MAE, persistence MAE); refuses future-weather checkpoints |
| `command(args, seed)` | the exact training command |
| `main(argv)` | `--confirm`; writes `results/tuning_selection.json` with every file opened |

**v1.1 outcome (`results/tuning_selection.json`):**
- **CNN:** base 4.2356; only dropout 0.3 adopted (+2.5%), so the chosen setting is `--dropout 0.3`.
- **LSTM:** base 4.2120; floor 1.5 (+3.5%), weight decay 1e-4 (+2.4%) and hidden 32 (+3.3%) were adopted.
  - The confirmation run of the combination scored 4.0731, which is not below the best single run (floor 1.5, 4.0637).
  - So the chosen setting is `--scale-floor 1.5`.
- **Afterwards:** amendment (b) then compared 3-seed ensembles. The gains were cnn +1.87% and lstm +1.32%, both below 2%, so the baseline configuration was used for both (`headline_decision_v1_1.txt`).

---

## 15. `src/sanity_checks.py`
**30 s:** 9 checks for leakage, alignment, shape and determinism. Each prints PASS or FAIL, and the exit code is 1 if any fails. It never loads held-out windows (`group("heldout")` raises), although check 1 reads the held-out city names. Every check is explained in guide 06.

`check(name)` is a decorator that records PASS/FAIL. `group(g)` loads and caches a group and refuses heldout. `sample_windows(n, seed)` picks random windows from the train/same_val/same_test/valcity groups. `main()` runs all 9.

---

## 16. `src/tools/`

| File | 30-second purpose | Functions |
|---|---|---|
| `check_data.py` | Prints rows, start, end, median and max PM2.5, and weather rows per city from `data/raw`. Module-level script (no functions). | — |
| `scan_cities.py` | Before downloading: for 37 candidate cities, finds up to 5 sensors, samples 3 months (Oct 2022, Jun 2023, Feb 2024), keeps the 4 best, and estimates coverage %. Writes `docs/scan_results.csv` as it goes. | `sensor_hours(sensor_id, headers)` → set of hours with a reading ≥ 0; `scan_city(name, lat, lon, note, headers)` → row dict; `main()`. **Note:** coverage can exceed 100% (kathmandu 106.6) because the union counts distinct timestamp strings, which may not be exactly hourly. **CHECK.** |
| `draw_test_cities.py` | The seeded, run-once draw. Pool = config cities not in `--exclude` (default: the 18 v1 cities) with ≥ `--min-rows` (17000) PM2.5 rows. Draw = `random.Random(seed).sample(sorted pool, n)`. Writes the log and refuses a second run unless `--force`. | `build_parser`, `pm25_rows`, `eligible_pool`, `draw`, `log_text`, `main(argv, cfg, raw_dir)` |
| `decide_v1_1.py` | Writes `results/headline_decision_v1_1.txt` from validation numbers only. It monkey-patches `posthoc.load_group` to assert `g != "heldout"`. Steps: 8 (amendment b, tuned vs baseline), 9a (blend vs better architecture), 9b (shrinkage ≥ 2%), 9c (calibration report) and DECISION. | module-level script |
| `write_final_v1_1.py` | Fills `final_v1_1_template.md` with tables built from `summary_table.csv`, `lead_mae_*`, `per_city_*`, `event_metrics_*`, `bootstrap_ci_v1_1.csv`, `ensemble_*` and `archive_v1_0/results/summary_table.csv` (v1 rows). Asserts no `{{` remains. Writes `results/FINAL_RESULTS_v1_1.md`. | `nm`, `md`, `group_table`, `lead_table`, `city_table`, `onset_table`, `boot_table`, `seed_table`, `v1_table` |
| `final_v1_1_template.md` | The prose of FINAL_RESULTS_v1_1.md with placeholders `{{val}}`, `{{seed_val}}`, `{{test}}`, `{{seed_test}}`, `{{lead}}`, `{{city_test}}`, `{{onset}}`, `{{boot}}`, `{{same}}`, `{{v1}}`. | — |

**Known issue:** `write_final_v1_1.py` reads `archive_v1_0/results/summary_table.csv`, which is git-ignored. A fresh clone cannot regenerate the v1.0 comparison table (§3) without that archive.

---

## Glossary for this part
- **Post-hoc:** after training, with no weight changes.
- **Prediction cache:** `results/predictions/<key>_<group>.npz` with `q`, `q_seeds`, checkpoint mtimes, data mtime, city, end_time.
- **Stale cache:** the checkpoint or window file changed since the cache was written, so it is recomputed (or `bootstrap_ci` stops).
- **Conformity score:** how far outside the band a true value fell (negative = inside).
- **Finite-sample correction:** using level ceil((n+1)·0.8)/n instead of 0.8, to guarantee coverage under exchangeability.
- **Exchangeability:** the assumption that calibration and test data come from the same distribution. It fails across cities, which is why calibration did not transfer.
- **Least squares through the origin:** w = Σxt / Σx², a fit with no intercept.
- **Stratified bootstrap:** resampling within each city separately, so the city mix stays fixed.
- **In-sample:** scored on the same data used for fitting (valcity for shrinkage and calibration).
- **Ladder (v1):** variants a < b < c, each adding one feature.
- **One-factor-at-a-time (v1.1):** change one setting from the base per run, not a full grid.
- **Confirmation run:** one extra run of the combined adopted settings.

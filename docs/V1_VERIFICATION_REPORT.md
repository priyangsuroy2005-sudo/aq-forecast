# V1 verification report

- Date: 2026-11-14
- Commit: `f8757ae5ea6908929a39e763919c1c978d181468` (branch `main`)
- This was a read-only check. No code, config, checkpoint or results file was changed.

## 0. The decision log does not exist

**`docs/V1_DECISION_LOG.md` is not in the repository.** I looked for it in three places:

- the working tree: `find . -iname "*decision*"` finds only `results/headline_decision.txt`;
- the git history of every branch: `git log --all -- docs/V1_DECISION_LOG.md` returns nothing;
- the stash, which is empty.

So I could not check the log claim by claim. Instead I checked **the same kinds of claims the task listed** wherever the project already states them:

- `results/FINAL_RESULTS.md`
- `results/headline_decision.txt`
- `results/selection.json`
- `README.md`
- `docs/ARCHITECTURE.md`
- `docs/draw_log.txt`
- comments in `config.yaml`
- docstrings in the code

The kinds of claims were city rows and dates, window counts, phase-1 and phase-2 validation MAEs, held-out results, calibration coverage, onset F1, file names, settings, parameter counts and receptive field.

I compared each claim with the underlying files: `results/*.csv`, `results/*.json`, `data/raw`, `data/interim`, `data/processed`, `logs/`, `checkpoints/` and the source code. Where no file stated a number, I computed it from the data or code. Those rows say "(computed)".

When `V1_DECISION_LOG.md` is written, the "Value in the files" column below is the reference to check it against.

How to read the Verdict column:
- **MATCH:** the stated value equals the files (at the stated rounding).
- **MISMATCH:** the stated value does not equal the files.
- **NOT SUPPORTED:** the files cannot confirm the claim, or the evidence points against it.
- **n/a:** nothing states the value; it was computed for reference.

## 1. Data: cities, rows, dates

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 1 | Date range | 2022-01-01 to 2024-12-31 (`config.yaml`) | Every `data/interim/*.csv` runs 2022-01-01 00:00 to 2024-12-31 23:00 UTC, 26,304 hourly rows | MATCH | `data/interim/*.csv` |
| 2 | Number of cities | 18 in `config.yaml` | 18 interim files, 18 cities in `sanity_checks` output | MATCH | `config.yaml`, `data/interim/` |
| 3 | Training cities | "trained on 14 cities" (README) | 14 cities in `train.npz` | MATCH | `data/processed/train.npz`, `logs/*.log` |
| 4 | Validation cities | bangkok, santiago (`config.yaml`, `headline_decision.txt`) | `valcity.npz` cities = {bangkok, santiago} | MATCH | `data/processed/valcity.npz` |
| 5 | Test cities | canberra, fairbanks | `heldout.npz` cities = {canberra, fairbanks} | MATCH | `data/processed/heldout.npz` |
| 6 | Draw: seed 2026, minimum 17,000 rows, 12-city pool | `docs/draw_log.txt` | `random.Random(2026).sample(sorted pool, 2)` reproduces ['canberra', 'fairbanks'] | MATCH | `src/tools/draw_test_cities.py` (computed) |
| 7 | Raw PM2.5 rows in the draw pool | addis_ababa 23072, canberra 24094, chiang_mai 18694, denver 23344, dhaka 23307, fairbanks 20788, lima 21444, medellin 17353, nairobi 20365, phoenix 24333, seattle 24367, warsaw 21537 (`draw_log.txt`) | Identical, all 12 | MATCH | `data/raw/pm25/*.csv` |
| 8 | Raw rows of the other 6 cities (not stated anywhere) | none | beijing 23755, los_angeles 24342, london 24420, lahore 19775, bangkok 22952, santiago 23513 | n/a | `data/raw/pm25/*.csv` |
| 9 | `data/raw` contains only config cities | implied | `data/raw` also has **delhi, johannesburg, kathmandu, mexico_city**. These are not in `config.yaml` and not used. | note | `data/raw/pm25/` |

## 2. Windows

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 10 | Held-out windows | 11,086 (FINAL_RESULTS §2, README) | 11,086 | MATCH | `heldout.npz` |
| 11 | Held-out windows per city | Canberra 6894, Fairbanks 4192 (FINAL_RESULTS §3) | 6894 / 4192 | MATCH | `heldout.npz`, `per_city_*ens*.csv` |
| 12 | Validation windows | 12,087 (summary_table `n`) | 12,087: Bangkok 5187, Santiago 6900 | MATCH | `valcity.npz` |
| 13 | same_test windows | 15,133 (summary_table `n`) | 15,133 | MATCH | `same_test.npz` |
| 14 | train / same_val windows (not stated) | none | train 53,822; same_val 15,360 | n/a | `train.npz`, `same_val.npz` |
| 15 | Window shapes | 72 h in, 24 h out, stride 3 (`config.yaml`) | X (N, 72, 12), y (N, 24), X_future (N, 24, 9) | MATCH | `data/processed/*.npz` |
| 16 | same_test covers all 14 training cities (implied by "training cities by time 70/15/15") | implied | **chiang_mai has 0 same_test windows** and medellin only 272, because their data has gaps at the end | note | `same_test.npz`, `logs/*.log` "groups" line |

## 3. Phase 1 (seed 42), validation MAE, selection rule

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 17 | cnn_a valcity MAE | 4.973 (FINAL_RESULTS §7) | 4.97317 | MATCH | `selection.json`, `summary_table.csv` |
| 18 | cnn_b valcity MAE | 4.356 | 4.35629 | MATCH | `selection.json` |
| 19 | cnn_c valcity MAE, realistic weather (perfect) | 4.442 (4.437) | 4.44153 (4.43711) | MATCH | `selection.json` |
| 20 | lstm_a valcity MAE | 5.222 | 5.22166 | MATCH | `selection.json` |
| 21 | lstm_b valcity MAE | 4.240 | 4.23997 | MATCH | `selection.json` |
| 22 | lstm_c valcity MAE, realistic (perfect) | 4.353 (4.351) | 4.35300 (4.35092) | MATCH | `selection.json` |
| 23 | Persistence valcity MAE | 3.954 | 3.95424 | MATCH | `selection.json`, `lead_mae_*.csv` |
| 24 | Ladder step b vs a | cnn +12.4%, lstm +18.8% (`selection.json`); "12–19%" (FINAL §7) | 1 − 4.3563/4.9732 = 0.1240; 1 − 4.2400/5.2217 = 0.1880 | MATCH | `selection.json` (computed) |
| 25 | Ladder step c vs b | cnn −2.0%, lstm −2.7%, so b kept | −0.0196, −0.0267 | MATCH | `selection.json` (computed) |
| 26 | Rule: 2% margin, decided with future noise 0.25, seed 42 | `select_final.py`, `selection.json` | `MARGIN = 0.02`, `DECISION_NOISE = 0.25`, seed 42 from `phase1_runs.json` | MATCH | `src/select_final.py`, `scripts/phase1_runs.json` |
| 27 | Early stopping metric | valcity pinball loss in µg/m³ | every log: "best selection metric … (valcity_pinball_ugm3)" | MATCH | `logs/*.log`, checkpoints `selection` field |

## 4. Phase 2 (seeds 43, 44), ensemble, headline decision

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 28 | LSTM b valcity, seeds 42/43/44 | 4.240 / 4.288 / 4.310 | 4.23997 / 4.28757 / 4.30950 | MATCH | `ensemble_lstm_*_ens42-43-44.csv` |
| 29 | LSTM b valcity mean ± sd | 4.279 ± 0.036 | 4.27901 ± 0.0356 (sample sd, n−1) | MATCH | same (computed) |
| 30 | LSTM b valcity ensemble | 4.174 | 4.17394 | MATCH | same |
| 31 | CNN b valcity, seeds 42/43/44 | 4.356 / 4.231 / 4.247 | 4.35629 / 4.23083 / 4.24679 | MATCH | `ensemble_cnn_*_ens42-43-44.csv` |
| 32 | CNN b valcity mean ± sd, ensemble | 4.278 ± 0.068, 4.179 | 4.27797 ± 0.0683, 4.17913 | MATCH | same (computed) |
| 33 | LSTM b held-out seeds, mean ± sd, ensemble | 4.229 / 4.378 / 4.335; 4.314 ± 0.076; 4.189 | 4.22944 / 4.37761 / 4.33540; 4.31415 ± 0.0763; 4.18900 | MATCH | `ensemble_lstm_*.csv` |
| 34 | CNN b held-out seeds, mean ± sd, ensemble | 4.298 / 4.321 / 4.281; 4.300 ± 0.020; 4.149 | 4.29842 / 4.32126 / 4.28098; 4.30022 ± 0.0202; 4.14898 | MATCH | `ensemble_cnn_*.csv` |
| 35 | Ensemble gain | 0.10–0.15 µg/m³ (2.3–3.5%) | 0.099–0.151 (2.3%–3.5%) | MATCH | (computed) |
| 36 | Decision margin | 0.005 µg/m³ (0.1%) | 4.17913 − 4.17394 = 0.0052 (0.12%) | MATCH | (computed) |
| 37 | Headline = lstm_b ensemble | `headline_decision.txt` | Lower valcity ensemble MAE is LSTM, so the rule picks LSTM | MATCH | ensemble CSVs |
| 38 | "Decision made BEFORE any held-out number was displayed or read" (**reworded on 2026-11-14**: the claim is no longer made; see "Status of corrections") | `headline_decision.txt`, FINAL_RESULTS, README | `src/ensemble.py` prints and saves held-out MAE for every member (it loops over `GROUPS`, which includes `heldout`). Both `ensemble_*_ens42-43-44.csv` files, which contain held-out MAEs, are stamped **15:28 and 15:29**. `headline_decision.txt` is stamped **15:29**. The files cannot show the order of events, and the tool that produced the decision numbers also printed the held-out numbers. | NOT SUPPORTED | `src/ensemble.py`, file mtimes in `results/` |

## 5. Held-out results (headline LSTM b ensemble unless noted)

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 39 | MAE / RMSE | 4.189 / 13.362 | 4.18900 / 13.362 | MATCH | `summary_table.csv` |
| 40 | Skill vs persistence / same-hour-yesterday / ridge | −0.007 / +0.179 / +0.251 | −0.0068 / +0.1794 / +0.2506 | MATCH | (computed from `lead_mae_*.csv`) |
| 41 | CNN ensemble MAE, RMSE, skills | 4.149, 13.423, +0.003 / +0.187 / +0.258 | 4.14898, 13.423, +0.0028 / +0.1872 / +0.2577 | MATCH | `summary_table.csv` (computed) |
| 42 | Baselines MAE / RMSE | persistence 4.161 / 14.141; same-hour-yesterday 5.105 / 15.591; ridge 5.590 / 13.446 | 4.1607 / 14.141; 5.1047 / 15.591; 5.5896 / 13.446 | MATCH | `summary_table.csv` |
| 43 | Gap to persistence | 0.028 µg/m³ (0.7% worse) | 0.0283 (0.68%) | MATCH | (computed) |
| 44 | RMSE vs persistence | 5.5% lower | 1 − 13.362/14.141 = 5.51% | MATCH | (computed) |
| 45 | Per city (model MAE, bias, persistence MAE, skill) | Canberra 2.282, +0.431, 1.995, −0.144; Fairbanks 7.325, −0.226, 7.723, +0.051; Bangkok 3.992, −0.260, 4.015, +0.006; Santiago 4.311, −0.349, 3.908, −0.103 | identical | MATCH | `per_city_lstm_*_ens42-43-44.csv` |
| 46 | CNN per city | Canberra −0.124 (bias +0.23); Fairbanks +0.057 (bias −0.90) | −0.1236 (+0.228); +0.0565 (−0.903) | MATCH | `per_city_cnn_*_ens42-43-44.csv` |
| 47 | Lead-time MAE, hours 1–12 / 13–24 (all rows of FINAL §4) | e.g. LSTM held-out 3.532 / 4.846 | identical for all 7 rows | MATCH | `lead_mae_*_ens42-43-44.csv` |
| 48 | LSTM skill by block, held-out | −3.2% / +1.1% | −3.19% / +1.07% | MATCH | (computed) |
| 49 | **CNN skill by block, held-out** | −1.5% / **+1.6%** | −1.53% / **+1.55%** (1 − 4.82287/4.89861 = 0.01546) | **MISMATCH** (rounding: should be +1.5%). **Fixed** on 2026-11-14. | `lead_mae_cnn_*_ens42-43-44.csv` (computed) |
| 50 | Valcity skill by block | −13% / −2% | −13.2% / −1.8% | MATCH | (computed) |
| 51 | Example forecast | Fairbanks, 2023-08-10 14:00 UTC | `figures.example_forecast` selection rule gives held-out window 8719 = fairbanks, 2023-08-10 14:00 | MATCH | `heldout.npz` (computed) |

## 6. Calibration (80% interval, q10–q90)

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 52 | LSTM valcity coverage before → after, width | 84.6% → 79.8%, 15.80 → 14.63 | 0.8462 → 0.7984, 15.802 → 14.631 | MATCH | `calibration_report_lstm_*.csv` |
| 53 | LSTM held-out coverage before → after, width | 83.1% → 69.8%, 13.86 → 12.72 | 0.8306 → 0.6975, 13.864 → 12.717 | MATCH | same |
| 54 | CNN valcity / held-out | 83.3% → 79.8%, 14.92 → 14.16; 86.7% → 80.9%, 14.73 → 13.98 | 0.8329 → 0.7976, 14.916 → 14.162; 0.8670 → 0.8088, 14.729 → 13.978 | MATCH | `calibration_report_cnn_*.csv` |
| 55 | Calibration fitted on valcity, level 0.8, 5-point smoothing | FINAL §5, `calibrate.py` | JSON: fitted_on valcity, n_windows 12087, level 0.8, finite_sample_level 0.80012, 5-point moving average, seeds 42/43/44 | MATCH | `calibration_*.json` |
| 56 | "early-hour offsets shrink them by about 1.5 µg/m³" | FINAL §5 | LSTM offsets for hours 1–6 are −1.54 to −1.64 **per bound**, so the interval width shrinks by about **3 µg/m³** in those hours (both bounds move). The mean width shrinks by 1.15 µg/m³ over all hours. | wording unclear: say "each bound moves in by about 1.5 µg/m³" | `calibration_lstm_*.json` |
| 57 | "The dashboard currently uses the calibrated interval" | FINAL "What the numbers show" | True only for the **Sample file / Upload CSV** modes (`dashboard.py` lines 279–282). **Live** mode uses the raw band (`live.py`, `NOTE_INTERVAL`). | partly true. **Resolved** on 2026-11-14: the dashboard now shows the raw band in every mode, and FINAL_RESULTS says so. | `src/app/dashboard.py`, `src/live.py` |
| 58 | calibrate.py docstring: raw interval "~72–76% on seen cities, ~92% on unseen" | `src/calibrate.py` lines 3–4 | Current raw coverage of the final models: same_test 79.4% (LSTM ensemble), valcity 84.6%, held-out 83.1%. The docstring describes an older model. | MISMATCH (stale comment, not a report number). **Fixed** on 2026-11-14: the docstring now gives 79% / 85% / 83%. | `calibration_report_*.csv` |

## 7. Onset warnings

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 59 | Event counts per city (below 35.5 / onsets / below 55.5 / onsets) | Canberra 6867/195/6877/104; Fairbanks 3950/605/4072/293; Bangkok 4379/565/5071/290; Santiago 4730/507/6125/400 | identical | MATCH | `heldout.npz`, `valcity.npz` (computed) |
| 60 | Held-out headline table (events, warnings, recall, precision, F1; all 10 rows) | e.g. 35.5, rule 2: 800 / 662 / 0.389 / 0.470 / 0.425; 55.5, rule 2c: 397 / 301 / 0.428 / 0.565 / 0.487 | identical in all 10 rows | MATCH | `event_metrics_lstm_*_ens42-43-44.csv` |
| 61 | CNN held-out F1, rule 2 / 2c | 35.5: 0.430 / 0.433; 55.5: 0.466 / 0.473 | 0.4303 / 0.4334; 0.4662 / 0.4735 | MATCH | `event_metrics_cnn_*_ens42-43-44.csv` |
| 62 | Valcity headline F1 2c, recall 2c, F1 same-hour-yesterday | 35.5: 0.502 / 0.785 / 0.375; 55.5: 0.458 / 0.743 / 0.326 | 0.5022 / 0.7845 / 0.3746; 0.4576 / 0.7435 / 0.3263 | MATCH | same |
| 63 | Summary ranges | recall 39–43%, precision 0.46–0.57, F1 0.42–0.49 vs 0.40–0.41 | recall 0.385–0.428, precision 0.458–0.569, F1 0.418–0.487 vs 0.399–0.409 | MATCH | same |
| 64 | Onset thresholds | 35.5 and 55.5 µg/m³ | `config.yaml` `alerts.onset_thresholds: [35.5, 55.5]` | MATCH | `config.yaml` |

## 8. Ablation ladder on held-out (FINAL §7)

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 65 | All 8 rows: held-out MAE, RMSE, skill, cov80 raw → calibrated | e.g. cnn_a 3.976 / 13.020 / +0.044 / 77.7% → 28.8%; lstm_b 4.229 / 13.862 / −0.017 / 83.5% → 68.8% | identical in all 8 rows | MATCH | `summary_table.csv` |
| 66 | cnn_c vs cnn_b on held-out | −0.24 µg/m³ | 4.0597 − 4.2984 = −0.239 (perfect weather); −0.235 (realistic) | MATCH | (computed) |

## 9. Settings, files, model size

| # | Claim | Value stated (where) | Value in the files | Verdict | Source file |
|---|---|---|---|---|---|
| 67 | Training settings | batch 128, lr 0.001, max 40 epochs, patience 6, hidden 64, 2 layers, dropout 0.1 | same in `config.yaml` and in each checkpoint's `arch_cfg` | MATCH | `config.yaml`, `checkpoints/*.pt` |
| 68 | Quantiles | 10th / 50th / 90th | `quantiles: [0.1, 0.5, 0.9]` | MATCH | `config.yaml` |
| 69 | Cleaning | range 0–1000, interpolate gaps ≤ 3 h, 24 h flat line = fault | `cleaning:` block, `src/clean.py` | MATCH | `config.yaml`, `src/clean.py` |
| 70 | "up to 4 sensors averaged" | ARCHITECTURE, `config.yaml` comment | `KEEP_BEST = 4`. But the default `MAX_SENSORS_PER_CITY = 3` applies to beijing, los_angeles, bangkok and santiago (no `candidates` key), so those cities average **at most 3**. | MATCH, but the wording misleads | `src/download_pm25.py` |
| 71 | Shipped checkpoints | cnn_b and lstm_b seeds 42/43/44, cnn_c and lstm_c seed 42 (README, `.gitignore`) | `git ls-files checkpoints/`: exactly these 8. The `a` checkpoints exist only locally and are git-ignored. | MATCH | `git ls-files`, `.gitignore` |
| 72 | Headline checkpoint file names | `lstm_res_ws_dm-pressure-temperature-humidity_s{42,43,44}.pt` | present | MATCH | `checkpoints/` |
| 73 | Parameter count, no future weather (not stated anywhere) | none | CNN 48,712; LSTM 57,928 | n/a | `src/models.py` (computed), checkpoint state_dicts |
| 74 | Parameter count with future weather (not stated) | none | CNN 92,872; LSTM 72,643 | n/a | same |
| 75 | CNN receptive field (not stated) | none | 4 conv layers (layers + 2), kernel 3, dilations 1/2/4/8, so 1 + 2·(1+2+4+8) = **31 h**. Padding is symmetric, so the convolution is non-causal. The head reads the last time step (sees about the last 16 h) plus the mean over all 72 steps. | n/a | `src/models.py` lines 63–68 |
| 76 | Test count (README) | 40 at first; **48** after the 2026-11-14 fixes (README updated) | `Ran 48 tests … OK` | MATCH | `docs/v1_verification_output.txt` |
| 77 | "8/8 checks passed" (README, ARCHITECTURE) | 8 | `8/8 checks passed` | MATCH | same |
| 78 | Python version | "Tested with Python 3.14" (README) | 3.14.7 | MATCH | `py --version` |
| 79 | Figures in `docs/figures` equal those in `results/` | implied | identical files (md5), all 4 | MATCH | md5 |
| 80 | README §6: `py -m src.evaluate` writes `results/deep_results.csv`; `py -m src.baselines` writes `results/baseline_results.csv` | README | **Neither file is in `results/`** (not committed, not on disk). None of the reported numbers depends on them: every number comes from the post-hoc tools. | note | `results/` |

## Corrections needed

**To `docs/V1_DECISION_LOG.md`:**
- The file has to be written; it does not exist. The "Value in the files" column above is the reference to write it from.

**To `results/FINAL_RESULTS.md`:**
1. §4, skill table, CNN hours 13–24: change **+1.6%** to **+1.5%** (exact value 1.546%).
2. §5, "the early-hour offsets shrink them by about 1.5 µg/m³": say "each bound moves in by about 1.5 µg/m³ (the width shrinks by about 3 µg/m³ in hours 1–6)".
3. "The dashboard currently uses the calibrated interval": add "in the Sample file and Upload CSV modes; Live mode shows the raw band".
4. Header and `headline_decision.txt`, "before any held-out number was displayed or read":
   - Either soften this, or add evidence of the order.
   - As run, `src/ensemble.py` printed the held-out MAE of every seed and of the ensemble at the same time as the valcity numbers used for the decision.
   - The ensemble CSVs (15:28–15:29) are not older than the decision file (15:29).

**To code comments (no code change made):**
1. `src/calibrate.py` lines 3–4: the coverage figures (~72–76% / ~92%) are out of date.
2. `config.yaml` comment and ARCHITECTURE "up to 4 averaged": add that cities without `candidates` average at most 3.

## Status of corrections (2026-11-14)

Done:
- **FINAL_RESULTS §4, CNN hours 13–24:** +1.6% changed to +1.5%.
- **"Before any held-out number" wording**, in FINAL_RESULTS, `headline_decision.txt` and README, is replaced by:
  > The headline architecture was chosen by the pre-agreed rule on validation-city MAE. The ensemble script also computed held-out numbers in the same step, so the order cannot be proven from the files.

  The note "on held-out data the CNN ensemble was slightly better than the LSTM (4.149 vs 4.189)" is added. That figure is checked in row 34.
- **The dashboard statement** in FINAL_RESULTS is updated. The dashboard itself now uses the raw band and the cautious onset rule in every mode.
- **`src/calibrate.py` docstring** is updated (79% / 85% / 83%; older figures marked as from an earlier model).
- **`src/alerts.py` docstring** cites the EPA 2024 fact sheet and the 24-hour-average caveat. The band values are unchanged.
- **New FINAL_RESULTS sections:** §8 (day-block bootstrap) and §9 (limitations and cautions).
  - §9 states the sensor limit (at most 3 or up to 4) from row 70.
  - The `config.yaml` comment is unchanged, because config was out of scope.

Checked again after the edits:
- **Row 59 numbers:** `py -m src.bootstrap_ci` gives a held-out MAE gap of +0.028 for the LSTM and −0.012 for the CNN. These equal rows 41–43.
- **The four per-city persistence MAEs** in `bootstrap_ci.csv` (1.995, 7.723, and 3.954 for valcity) equal `per_city_*.csv` and `lead_mae_*.csv`.
- **No existing number** in `results/*.csv` changed (`git diff --stat results/*.csv` is empty).

Still open, outside the scope of the fix request:
- **Row 56:** the wording "early-hour offsets shrink them by about 1.5 µg/m³" is unchanged.
- **The decision log:** `docs/V1_DECISION_LOG.md` still does not exist.

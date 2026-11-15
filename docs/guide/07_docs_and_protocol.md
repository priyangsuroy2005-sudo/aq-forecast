# 07 Docs, the pre-registration timeline, the change log and known issues

## 30-second explanation
The project's honesty rests on **order**:
1. The v1.1 rules were committed to git (`docs/V1_1_PROTOCOL.md`).
2. Then the test cities were drawn at random and committed.
3. Then the models were trained and chosen on validation cities only.
4. The headline decision was committed.
5. Only then were the test cities scored, once.

Git commit times are the evidence. This file lists every doc, that timeline with exact hashes and times, the protocol's change-log entries, and every caveat found in the repository.

---

## 1. Every file in `docs/`

**Authorship:** all commits have the same single author (the repository owner). The README says the code was "developed with AI assistance (Claude, by Anthropic) and reviewed by the authors". Which files were drafted by the AI and which by hand is not recorded (**CHECK**).

| File | What it is | Added (commit, time +0530) | Last changed |
|---|---|---|---|
| `ARCHITECTURE.md` | one line per module, grouped by pipeline stage, plus tests | `f8757ae` 2026-11-13 20:23 | `181e548` 2026-11-15 11:51 |
| `CODE_INDEX.md` | v1 code index: every function in `src/` at commit `f8757ae` | `b7503c9` 2026-11-14 15:17 | same; **not updated for v1.1** (no shrink, blend, select_tuning, band_text) |
| `V1_1_PROTOCOL.md` | the v1.1 pre-registration: purpose, city split, baseline, what may be tuned, selection, what is reported, what is not allowed, fallback, change log | `7c3e034` 2026-11-14 15:25 (wrong content, see §4.1); real text `d8fd0a6` 19:46 | `53eb4f8` 2026-11-15 11:04 (deployment note) |
| `V1_FACTS.md` | facts about v1 collected 2026-11-14 (read-only): versions, full config, lines per file, how to reproduce, missingness, window counts, runs, model size, AQI bands, fixes, test run | `b7503c9` 2026-11-14 15:17 | same |
| `V1_VERIFICATION_REPORT.md` | read-only verification of v1 (2026-11-14) and the corrections made afterwards | `b7503c9` 2026-11-14 15:17 | same |
| `draw_log.txt` | v1 draw: made 2026-11-12 23:32, seed 2026, pool of 12 cities with ≥ 17000 rows, drawn canberra and fairbanks | `f8757ae` 2026-11-13 20:23 | same |
| `draw_log_v1_1.txt` | v1.1 draw: made 2026-11-14 19:47, seed 2027, n 3, the 18 v1 cities excluded, pool of 8 (almaty 20621, chicago 24359, hanoi 21348, houston 21059, krakow 21498, salt_lake_city 24319, sao_paulo 22340, sofia 22501 rows), drawn almaty, chicago, houston | `7546222` 2026-11-14 19:47 | same |
| `scan_results.csv` | output of `src/tools/scan_cities.py`: 37 candidates, sensors found / with data, estimated coverage % | `f8757ae` | same |
| `v1_verification_output.txt` | console output of the v1 test + sanity run (2026-11-14 14:53) | `b7503c9` | same |
| `figures/*.png` (4) | v1.0 figures used by the old README | `f8757ae` | same |
| `guide/` | this study guide | this commit | |

---

## 2. Pre-registration timeline (from `git log`, times in +0530)

| When | Commit / file | What |
|---|---|---|
| 2026-11-12 23:32 | `docs/draw_log.txt` (content) | v1 test draw (seed 2026) |
| 2026-11-13 12:10–15:13 | `logs/*.done` | v1 training runs (phase 1 and 2) |
| 2026-11-13 20:23:41 | `f8757ae` | "Initial commit: PM2.5 24-hour probabilistic forecaster" (v1 code + results) |
| 2026-11-14 15:17:47 | `b7503c9` (tag **v1.0**) | "v1 final fixes: honest wording, dashboard consistency, bootstrap CI, verification docs" |
| 2026-11-14 15:25:25 | `7c3e034` | "v1.1 protocol: rules fixed before any v1.1 result". **Mislabelled:** the file contained a list of AI prompts, not the protocol (§4.1). |
| 2026-11-14 19:46:31 | `d8fd0a6` | "v1.1 protocol: rules fixed before any v1.1 result": the real protocol, including the change-log entry of 2026-11-14 |
| 2026-11-14 19:46:45 | `a966c35` | "v1.1 code: tunable settings, scale floor at use time, draw tool, shrinkage, tuning harness" |
| 2026-11-14 19:47 (log) / 19:47:22 (commit) | `7546222` | "v1.1: test cities drawn (seed 2027), validation set fixed" (`draw_log_v1_1.txt` + `config.yaml`) |
| 2026-11-14 20:15 → 2026-11-15 00:33 | `logs/*.done` | v1.1 tuning runs, including the LSTM confirmation run |
| 2026-11-15 00:50 → 02:43 | `logs/*.done` | v1.1 final seeds 43 and 44 (chosen + base) |
| 2026-11-15 10:29:38 | `d285de2` | "v1.1: blend variant and decision rules (before any test-city result)": amendments (a) and (b), `src/blend.py`, `--groups` flags, `tests/test_blend.py` |
| 2026-11-15 10:39 (in file) / 10:40:06 (commit) | `51d12be` | "v1.1: headline decision (validation only)": `results/headline_decision_v1_1.txt` |
| 2026-11-15 10:50:53 | `254a993` | "v1.1: final results (test cities scored once)": `FINAL_RESULTS_v1_1.md` and all test tables |
| 2026-11-15 11:04:29 | `53eb4f8` | "v1.1: repo tidy and deployment note": v1 files removed from `results/`, checkpoints committed, tools copied to `src/tools/`, change-log deployment note |
| 2026-11-15 11:51:39 | `181e548` | "v1.1: dashboard output" (`band_text.py`, new layout, demo model) |
| 2026-11-15 13:55:48 | `6e33fb4` (tag **v1.1**, also `main`) | "v1.1: README" |

**Key order for the examiner:** protocol (19:46:31) → code (19:46:45) → draw (19:47:22) → first tuning run finished (20:15) → decision (10:40 next day) → test scoring (10:50). Every test-city number is in commit `254a993` or later.

Tag `v1.1` was first created on `53eb4f8` and then moved to `6e33fb4` (deleted and recreated) after the README commit. Tag `v1.0` was never moved.

---

## 3. The protocol (`docs/V1_1_PROTOCOL.md`) in brief
- **Purpose:** improve v1's unseen-city results by fixing training and selection. v1 problems named: 4 of 6 headline checkpoints were saved after epoch 1; the models only tied persistence; model choice was noisy. No new features or data sources.
- **City split:**
  - Training = the 14 v1 training cities + every eligible new city not drawn.
  - Validation = bangkok, santiago, canberra, fairbanks.
  - Test = 3 cities by `random.Random(2027).sample(sorted eligible new cities, 3)`, where eligible = ≥ 17,000 PM2.5 rows.
- **Baseline:** the v1 method retrained on the v1.1 split, seeds 42, 43, 44, LSTM and CNN.
- **What may be tuned (validation only, seed 42):**
  1. Scale floor 1.5/3.0/5.0.
  2. lr {0.001, 0.0003}, dropout {0.1, 0.3}, weight decay {0, 0.0001}, hidden {32, 64}; one factor at a time, at most 12 runs per architecture.
  3. Early stopping on mean validation pinball (µg/m³).
  4. Shrinkage toward persistence (a post-processing variant).
  5. Augmentation, if time allows. It was not run.
- **Selection:**
  - Lowest 3-seed ensemble validation MAE; a change must beat the baseline by ≥ 2%, otherwise the baseline stays.
  - Calibration is reported raw and calibrated.
  - "The dashboard uses the raw band unless calibration improves coverage on the test cities" (line 32).
- **Reported once on test cities:** MAE, RMSE, skill vs persistence/yesterday/ridge, hours 1–12 vs 13–24, per-city MAE and bias, 80% coverage, onset warnings at 35.5 and 55.5, day-block bootstrap, per-seed spread. Negative results are reported as they are.
- **Not allowed:** looking at test results before the configuration is fixed; re-running the draw; changing anything after the test, except logged changes.
- **Fallback:** if not finished by Sunday 8 pm, report v1.0 and describe v1.1 as future work.

### Change-log entries (verbatim summary)
1. **2026-11-14:** "mean pinball loss over the validation cities" means pooled over all windows, not an average of per-city means. Decided before any v1.1 training.
2. **2026-11-15 (before any v1.1 test-city result), amendment (a):** a fixed 50/50 blend of the chosen CNN and LSTM ensembles becomes a third headline candidate. It is the headline only if it beats the better single architecture by ≥ 2% on validation.
3. **2026-11-15, amendment (b):** per architecture, the tuned configuration is used only if its 3-seed validation ensemble beats the retrained baseline ensemble by ≥ 2%.
4. **2026-11-15 (after test scoring, deployment choice only, no result changed):** the demo dashboard uses the unshrunk baseline LSTM ensemble, because its raw 80% band covered 75% on the test cities against 53% for the headline with shrinkage.

---

## 4. Known issues and caveats found in the repository

### 4.1 The mislabelled commit `7c3e034`
- **The problem:** its message says "v1.1 protocol: rules fixed before any v1.1 result", but the file it added (`docs/V1_1_PROTOCOL.md`) starts with "# Claude Code prompts for v1.1 (improved v1, no new features)". It is a list of AI prompts (Prompt B, C, D), not the protocol.
- **The fix:** the real protocol replaced it 4 h 21 min later in `d8fd0a6` (19:46:31), with the same message.
- **Why it does not break the order:** both commits come before the code, the draw and any training.
- **Note:** `main` pointed at `7c3e034` until it was fast-forwarded to `6e33fb4`.

### 4.2 Pre-registration and selection
- **Timing of the amendments:**
  - Amendments (a) and (b) were committed at 10:29 on 2026-11-15, **after** the tuning runs and the final seeds had been trained (finished 02:43), but before any test-city result.
  - Amendment (b) restates protocol line 30 (the "3-seed-ensemble" rule) as an explicit check of tuned vs baseline.
  - The repository cannot prove whether validation ensemble scores were looked at between 02:43 and 10:29 (**CHECK**).
- **Shrinkage:** it was chosen on an **in-sample** validation gain (+4.04%) and hurt on the test cities (6.506 → 6.706). It stays in the headline because the protocol forbids changes after the test (FINAL §5).
- **Validation cities:** canberra and fairbanks had known v1.0 test results before v1.1 (FINAL §5).
- **Many variants scored:** many were scored on the test cities. Only the pre-registered headline should be quoted as "the" result (FINAL §5).
- **Tuning noise:** single-seed tuning; seed noise (0.09–0.15 µg/m³ on validation) is as large as the effects tuned (FINAL §4.5).
- **v1.0 order:** in v1.0, the order "decision before held-out numbers" cannot be proven, because the ensemble script printed held-out numbers in the same step (`docs/V1_VERIFICATION_REPORT.md`, README v1). The `--groups` flags were added in v1.1 to fix this.
- **v1 decision log:** `docs/V1_DECISION_LOG.md` never existed (`docs/V1_VERIFICATION_REPORT.md` §0).

### 4.3 Results and labels
- **Bootstrap label:** `results/bootstrap_ci_v1_1.csv/.md` label the plain LSTM rows "LSTM ensemble (headline)". The pre-registered headline is the +shrink row. `FINAL_RESULTS_v1_1.md` labels them correctly.
- **Figures:** they do not show the headline (+shrink); the figure tool cannot draw it (FINAL §2).
- **Bootstrap width:** the intervals are too narrow, not too wide (overlapping windows; the choice of cities is not covered).
- **Almaty:** it dominates the pooled numbers (MAE 13–15 vs 3–4 in chicago and houston).
- **Early stopping:** several final checkpoints stopped improving within a few epochs (best epochs 2–10, read from the checkpoints), as v1 did.

### 4.4 Stale text (code unchanged, wording out of date)
- **`src/calibrate.py` docstring:** quotes v1 coverage (79/85/83% → 70%) and "LSTM b". The v1.1 values are 0.746 → 0.727 for the LSTM on the test cities.
- **`src/live.py` docstring:** says "the final models (cnn_b / lstm_b)", which are v1 names.
- **`src/make_samples.py` docstring:** mentions a "Fetch forecast weather" button that no longer exists.
- **`src/forecast_weather.py`:** imported by nothing (guide 04, §4), but still listed in `docs/ARCHITECTURE.md` as used by the dashboard.
- **`docs/ARCHITECTURE.md`:** says the draw tool draws "the two test cities" (v1 wording) on line 19.
- **`docs/CODE_INDEX.md`:** describes v1 only.
- **`notebooks/02_results_analysis.ipynb`:** reads `baseline_results.csv`, `deep_results.csv` and the groups `test_seen`/`test_unseen`, which do not exist in v1.1 (**CHECK:** the notebook was not run for this guide).
- **`.gitignore`:** has a v1 comment and two exceptions for v1 future-weather checkpoints that are no longer in `checkpoints/`.
- **`docs/figures/`:** holds v1.0 figures; the v1.1 figures are in `results/`.

### 4.5 Reproducibility gaps
- **v1.0 comparison:** `src/tools/write_final_v1_1.py` reads `archive_v1_0/results/summary_table.csv` (git-ignored), so the v1.0 comparison table cannot be regenerated from a fresh clone.
- **Sensors:** the sensors kept per city are not recorded (`docs/V1_FACTS.md`).
- **Data revisions:** OpenAQ and Open-Meteo data can be revised, so a new download may differ (README).
- **Old paths:** `logs/*.done` of v1 contain an old local path (OneDrive folder), because training ran in another folder (`docs/V1_FACTS.md`).
- **Scan coverage:** `docs/scan_results.csv` shows a coverage above 100% for kathmandu (106.6) (**CHECK:** likely non-hourly timestamps counted in the union).
- **Authors:** the `LICENSE` copyright line ("[AUTHOR NAMES]") and the README authors ("*Name 1*", "*Name 2*") are placeholders.

---

## Glossary for this part
- **Pre-registration:** writing the analysis rules down (here: committing them to git) before seeing the results.
- **Amendment:** a logged change to the protocol, with a date and reason.
- **Deployment note:** a change log entry that affects only what the app shows, not any result.
- **Tag:** a named pointer to a commit (`v1.0`, `v1.1`).
- **Fast-forward:** moving a branch pointer forward along existing history without a merge commit.
- **In-sample gain:** an improvement measured on the same data the parameters were fitted on.

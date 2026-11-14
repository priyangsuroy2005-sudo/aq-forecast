# Claude Code prompts for v1.1 (improved v1, no new features)

Run these in the repo folder C:\dev\aq-forecast, in this order. Prompt A is the fix prompt I gave you earlier (honest wording, dashboard fixes, bootstrap script).
Prompt B (code changes) can run while the downloads run. Prompt C runs after the data is final and the draw is done. Prompt D is the final run.
None of them may touch results of the test cities before Prompt D.

---------------------------------------------------------------------------------------------------
## PROMPT B: code changes for v1.1 (no training, no downloads)
---------------------------------------------------------------------------------------------------

In the aq-forecast project, implement the v1.1 changes below. Read docs/V1_1_PROTOCOL.md first and follow it. Do NOT run downloads or any real training (only the quick tests named below). Keep every change behind a flag with the old behaviour as default, put every flag in the checkpoint and the checkpoint name (use src/ckpt_name.py), comment the "why", and keep all tests and `py -m src.sanity_checks` passing. Add unit tests for each new piece.

1. Tunable training settings. Add command-line flags to src/train.py: `--lr`, `--dropout`, `--hidden`, `--weight-decay` (Adam weight decay), `--scale-floor` (window-scale floor, default 3.0). Defaults come from config.yaml; add `weight_decay: 0.0` to the training block. All values must be saved in the checkpoint and appear in the file name only when they differ from the default.
2. Scale floor at use time. windows.py currently bakes the floor into `pm_scale`. Change it to store the raw standard deviation of the 72 input hours as `pm_std` and compute `pm_scale = max(pm_std, floor)` when loading in train, evaluate, ensemble, calibrate, live and the dashboard, using the floor stored in the checkpoint. Keep the 3.0 default so old behaviour is reproduced exactly (prove it: with floor 3.0 the first-batch loss and a prediction equal the old values).
3. Validation cities. Make sure everything works with any number of validation cities (we will use 4: bangkok, santiago, canberra, fairbanks) and any number of test cities (3). Early stopping and checkpoint choice use the mean pinball loss in µg/m3 over ALL windows of the validation cities (pooled), as before. Print the group lists at the start of every run.
4. Draw tool. Update src/tools/draw_test_cities.py: parameters `--seed` (default 2027), `--n` (default 3), and `--exclude` (the 18 cities already used in v1: beijing, los_angeles, london, lahore, bangkok, santiago, dhaka, denver, medellin, nairobi, lima, warsaw, fairbanks, phoenix, chiang_mai, seattle, addis_ababa, canberra). Pool = cities in config.yaml not excluded with at least 17,000 PM2.5 rows. Print the pool, the rejected ones, the draw, and the exact config lines to set (`held_out`, and that undrawn eligible new cities simply stay in the city list as training cities). Save to docs/draw_log_v1_1.txt. It must refuse to run twice unless `--force` is given, and print a warning that re-running defeats the purpose.
5. Shrinkage toward persistence: new src/shrink.py. Using saved ensemble predictions (src/ensemble.py output), fit one weight w_h per lead hour h = 1..24 on the VALIDATION cities only: minimise squared error of (y - last_pm) against w_h * (median - last_pm), clip w_h to [0, 1], smooth with a 3-point moving average. Apply q' = last_pm + w_h * (q - last_pm) to all three quantiles, then clip at 0 and keep quantiles sorted. Save weights to results/shrink_<variant>.json. Make src/compare_variants.py, src/event_metrics.py and src/bootstrap_ci.py able to score a variant with and without shrinkage (suffix `+shrink`), printing both. The weights are never fitted on test cities.
6. Tuning harness. Create scripts/tuning_runs.json and scripts/run_tuning.ps1 (resumable, skip runs whose checkpoint and .done marker exist, logs in logs/, a summary table at the end, same style as scripts/run_phase1.ps1). One-factor-at-a-time, single seed 42, for BOTH cnn and lstm, all with `--residual --window-scale --demean pressure,temperature,humidity`:
   - base (defaults)
   - scale floor 1.5, scale floor 5.0
   - lr 0.0003
   - dropout 0.3
   - weight decay 0.0001
   - hidden 32
   That is 7 runs per architecture.
7. Tuning selection: new src/select_tuning.py. It must load ONLY the validation-city windows (never the heldout group; print the files it opened). Per architecture: compute the validation-city MAE of the median forecast for each run; a single change is ADOPTED if it beats the base by at least 2%. The combined configuration is base plus all adopted changes. If there are adopted changes, the script prints the exact command for one extra confirmation run (single seed 42) of the combined configuration; after that run (re-run the script with `--confirm`) it keeps the combined configuration only if it beats the best single run, otherwise it keeps the best single run (or base if nothing was adopted). Write the chosen flags per architecture to results/tuning_selection.json and print the whole table.
8. Final-run scripts: scripts/run_final.ps1 reads results/tuning_selection.json and trains the chosen configuration for seeds 42, 43, 44 for both architectures, and ALSO retrains the v1 baseline configuration (the defaults) for seeds 42, 43, 44 for both architectures, same logging and resume behaviour.
9. Optional, do last and only if everything else is done and passing: `--augment` in train.py: during training only, multiply a window's PM2.5 (input and target, in µg/m3) by a random factor between 0.7 and 1.4 and recompute the scaled values, and add Gaussian noise of 2% of the window's PM2.5 std to the input PM2.5. Off by default. Add a test that the augmented window remains consistent (last_pm and pm_std scale by the same factor).

Then run: the unit tests, `py -m src.sanity_checks`, and `py -m src.train --model cnn --residual --window-scale --demean pressure,temperature,humidity --epochs 1 --seed 42` once as a smoke test (delete the checkpoint and log it creates). Finish by listing every file created or changed, and the exact commands I run next.

---------------------------------------------------------------------------------------------------
## PROMPT C: data is final, draw is done, prepare and tune (training of the tuning runs only)
---------------------------------------------------------------------------------------------------

The downloads are finished, I have run the draw, and config.yaml now has `held_out` (3 cities) and `val_cities` (4 cities). Do this in order and stop to tell me if anything fails:
1. Move the old v1 outputs out of the way so nothing is overwritten: create archive_v1_0/ and MOVE (not copy) checkpoints/, results/ and data/processed/ into it; recreate the three empty folders. Do not touch data/raw, docs/ or any code.
2. Run `py -m src.clean` then `py -m src.windows` and print the window counts per city and group (train, same_val, same_test, valcity, heldout). Flag any training city under 500 train windows. Do NOT print or save any score that involves the heldout group.
3. Run `py -m src.sanity_checks` and the unit tests; both must pass.
4. Time one epoch for cnn and lstm (then delete those checkpoints and logs) and estimate the total time of scripts/run_tuning.ps1 and of scripts/run_final.ps1. Tell me the commands to start the tuning in my own PowerShell window. Do NOT start it yourself.

---------------------------------------------------------------------------------------------------
## PROMPT D: final evaluation on the test cities (run ONCE, after tuning selection and the final runs)
---------------------------------------------------------------------------------------------------

Training for v1.1 is finished (scripts/run_final.ps1) and results/tuning_selection.json is fixed. Do NOT retrain and do NOT change any setting after seeing test results. Steps:
1. Ensemble (seeds 42, 43, 44) for: the chosen cnn, the chosen lstm, the baseline cnn and the baseline lstm (src.ensemble). Print validation-city numbers only.
2. DECISION STEP, validation cities only: the headline architecture is the chosen one with the lower validation-city ensemble MAE (with shrinkage fitted on the validation cities if it improves validation MAE by at least 2%, else without). Write the decision, with all validation numbers it used, to results/headline_decision_v1_1.txt BEFORE any test-city number is computed or printed.
3. Calibrate (src.calibrate) and fit shrinkage (src.shrink) on the validation cities only.
4. Only now score the test cities, once: event_metrics, compare_variants, bootstrap_ci (day-block 95% intervals for the difference to persistence, overall and per city) and figures, for the headline model, the other chosen architecture and both baselines, each with and without shrinkage. Show the per-seed spread.
5. Write results/FINAL_RESULTS_v1_1.md: validation table, test table (MAE, RMSE, skill vs persistence/yesterday/ridge, hours 1-12 vs 13-24, per-city MAE and bias, 80% coverage raw and calibrated, onset warnings at 35.5 and 55.5, bootstrap intervals), a side-by-side with the v1.0 numbers in archive_v1_0/results (clearly labelled as a different city split, not directly comparable), and a plain "what the numbers show" section with no overclaiming, including every negative result. Then a limitations section.
6. List every file created. No code changes.
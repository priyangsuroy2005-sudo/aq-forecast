# V1.1 protocol (written before any v1.1 result exists)

Commit this file on the `v1.1` branch before any v1.1 training. The commit time is the proof that the rules came first.
It replaces the earlier v2 draft. No new input features or data sources are added.

## Purpose
Improve the unseen-city results of v1 (tag `v1.0`) by fixing the training and selection procedure.
Problems seen in v1: early stopping on only two validation cities kept near-untrained checkpoints (4 of 6 headline checkpoints were saved after epoch 1),
the models only tie persistence on overall MAE, and the model choice was noisy.

## City split
- Training: the 14 v1 training cities, plus every newly downloaded eligible city that is not drawn as a test city.
- Validation (never trained on; early stopping and all tuning): bangkok, santiago, canberra, fairbanks.
- Test (never trained on, never used for choosing, scored once): 3 cities drawn by `random.Random(2027).sample(sorted eligible new cities, 3)`.
  Eligible = at least 17,000 hourly PM2.5 rows. The draw is run once after the downloads are final and before any v1.1 model is trained. Output: `docs/draw_log_v1_1.txt`.
- Candidate new cities come from `docs/scan_results.csv`, chosen before downloading.

## Baseline for comparison
The v1 method (residual output, window scaling with floor 3, demeaned pressure/temperature/humidity, hidden 64, 2 layers, dropout 0.1, lr 0.001, no weight decay), retrained on the v1.1 split with seeds 42, 43, 44, for LSTM and CNN. v1.0 numbers on the old split are never mixed with v1.1 numbers.

## What may be tuned (validation cities only, single seed 42 during tuning)
1. Window-scale floor: 1.5, 3.0, 5.0 µg/m3.
2. Regularisation and optimisation: learning rate {0.001, 0.0003}; dropout {0.1, 0.3}; weight decay {0, 0.0001}; hidden size {32, 64}.
   Tuned one factor at a time from the baseline (not a full grid), at most 12 single-seed runs per architecture.
3. Early stopping metric: the mean of the pinball loss in µg/m3 over the 4 validation cities (as in v1).
4. Shrinkage toward persistence: forecast = last observed + w_h x (model change), with one weight w_h per lead hour fitted on the validation cities (clipped to 0..1). Reported as a separate post-processing variant.
5. Augmentation (random rescaling of PM2.5 by a factor 0.7..1.4 and small Gaussian noise during training) only if time allows, as one extra variant.

## Selection
- The final configuration is chosen per architecture by the lowest 3-seed-ensemble validation MAE of the median forecast, and a more complex change must beat the baseline by at least 2%, otherwise the baseline is kept.
- The final configuration is retrained with seeds 42, 43, 44 and ensembled.
- Interval calibration is fitted on the 4 validation cities and reported both raw and calibrated; the dashboard uses the raw band unless calibration improves coverage on the test cities, which is only reported, not used for choosing.

## Reported on the test cities, once
MAE, RMSE, skill vs persistence, yesterday and ridge; MAE for hours 1-12 and 13-24; per-city MAE and bias; 80% coverage; onset warnings at 35.5 and 55.5 µg/m3; day-block bootstrap 95% interval for the difference to persistence; per-seed spread. Negative results are reported as they are. The v1.0 result is reported next to it as the first evaluation.

## Not allowed
Looking at test-city results before the final configuration is fixed. Re-running the draw. Changing a variant or this protocol after seeing test results; any later change is logged below with date and reason.

## Fallback
If the v1.1 pipeline is not finished by Sunday 8 pm, the report uses the frozen `v1.0` results and describes v1.1 as future work.

## Change log
- 2026-11-14: "mean pinball loss over the validation cities" means pooled over all windows of those cities (as in v1), not an average of per-city means. Decided before any v1.1 training.
- 2026-11-15 (before any v1.1 test-city result): added a fixed 50/50 blend of the chosen CNN ensemble and the chosen LSTM ensemble (average each quantile, then sort; no fitted weights) as a third headline candidate. Reason: the two architectures make different errors and blending needs no extra training. Rule: the blend becomes the headline model only if its validation-city ensemble MAE beats the better single-architecture ensemble by at least 2%; otherwise the better single architecture stays. Both are reported either way. Shrinkage, calibration and test scoring apply to it as to the other variants.
- 2026-11-15: per architecture, the tuned configuration is used for the final model only if its 3-seed validation-city ensemble MAE beats the retrained baseline ensemble by at least 2%; otherwise the baseline configuration is used for that architecture.
- 2026-11-15 (after test scoring, deployment choice only, no result changed): the demo dashboard uses the unshrunk baseline LSTM ensemble because its raw 80% band covered 75% on the test cities against 53% for the pre-registered headline with shrinkage. The headline model and all reported numbers are unchanged.
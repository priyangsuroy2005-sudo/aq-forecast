# v1.1 final results: 24-hour PM2.5 forecasts for unseen cities

All errors are in µg/m³. MAE is the error of the median forecast (q50), pooled over all windows and all 24 lead hours.
"Skill vs X" means 1 − MAE / MAE_X; above 0 means better than X. The rules were committed before any test-city number existed:
- the protocol: `docs/V1_1_PROTOCOL.md`, commit d8fd0a6;
- the amendments, the blend and the `--groups` split: commit d285de2;
- the headline decision: `results/headline_decision_v1_1.txt`, commit 51d12be.

The test cities (almaty, chicago, houston) were drawn with seed 2027 (`docs/draw_log_v1_1.txt`). They were scored once, after that commit, and nothing was changed afterwards.

## 1. What was decided, on the validation cities only

The validation cities are bangkok, canberra, fairbanks and santiago (23,173 windows).

| step | rule (2% margin) | result |
|---|---|---|
| tuning, one setting at a time, seed 42 | adopt a setting if it is ≥ 2% better than the base run | cnn: dropout 0.3 (+2.5%); lstm: scale floor 1.5 (+3.5%) |
| amendment (b), 3-seed ensembles | tuned configuration only if ≥ 2% better than the retrained baseline ensemble | cnn +1.87%, lstm +1.32% → **baseline configuration for both** |
| amendment (a), blend | the blend is the headline only if ≥ 2% better than the better single architecture | blend 4.0625 vs LSTM 4.0678 = +0.13% → **LSTM stays** |
| shrinkage | use it if validation MAE improves by ≥ 2% | 4.0678 → 3.9035 = +4.04% (in-sample) → **used** |
| calibration | fitted on the validation cities; dashboard shows the raw band unless calibration improves test coverage | reported both ways |

**Headline model:** the 3-seed LSTM ensemble with the v1 baseline configuration (residual target, window scaling, de-meaned pressure, temperature and humidity), plus shrinkage toward persistence. The other final architecture is the CNN with the same configuration. Because the final configurations equal the retrained baselines, the "final" and "retrained baseline" models are the same models.

### Validation-city table

These are the numbers the decisions used. The +shrink rows and the calibrated coverage are in-sample here.

{{val}}

### Per-seed spread, validation cities

{{seed_val}}

## 2. Test cities: almaty, chicago, houston (19,623 windows), scored once

{{test}}

The +shrink rows use shrinkage weights fitted on the validation cities. Their calibrated coverage uses offsets fitted on the validation cities after shrinkage.

### Per-seed spread, test cities

{{seed_test}}

### Lead time: hours 1–12 vs 13–24 (test cities)

{{lead}}

### Per city (test cities)

Bias is the mean of (forecast − truth); negative means the model forecasts too low.

{{city_test}}

### Onset warnings (test cities)

The windows scored are those that start below the threshold. An event means the true maximum of the next 24 h reaches the threshold.
- Rule 1 warns when the q50 maximum reaches the threshold.
- Rule 2, the cautious rule, warns when the q90 maximum reaches it.
- Rule 2c is rule 2 on the calibrated q90; it is not computed for +shrink.

Persistence can never warn here, so its F1 is 0 by construction.

{{onset}}

### Day-block bootstrap: MAE(model) − MAE(persistence)

The method resamples whole calendar days, stratified by city, 2000 times (numpy seed 123). The intervals are 95% intervals; a negative difference means the model is better. Neighbouring days still overlap through the 72-hour input, so the intervals are, if anything, too narrow. The valcity rows are in-sample for +shrink.

{{boot}}

### Seen cities, later time (same_test, 20,256 windows; not a test of unseen cities)

{{same}}

Figures (`results/`):
- `mae_by_horizon_heldout.png`, `mae_by_horizon_valcity.png` and `mae_by_horizon_same_test.png`;
- `per_city_mae.png`;
- `example_forecast.png`: almaty, 2024-02-27 14:00 UTC.

The figures show the plain ensembles: LSTM (main), CNN and blend. **The figure tool cannot draw +shrink variants, so the headline as decided (LSTM +shrink) is not in the figures.** Its numbers are in the tables above.

## 3. Side by side with v1.0: different cities, not directly comparable

v1.0 was tested on canberra and fairbanks; in v1.1 those two cities are validation cities. v1.1 is tested on almaty, chicago and houston, which have much higher and more variable pollution: persistence MAE is 7.72 here, against 4.16 in v1.0. v1.1 also trains on 19 cities instead of 14. The rows below therefore do **not** measure how much v1.1 improved on v1.0.

{{v1}}

The v1.1 LSTM without shrinkage uses exactly the v1.0 method, retrained on the v1.1 split, and reaches skill 0.158 on the new test cities. Most of the change from v1.0's skill of −0.007 therefore comes from the different cities and training set, not from anything tuned in v1.1: no tuned setting was adopted.

## 4. What the numbers show

1. **On the three new test cities, every model beats persistence clearly.**
   - The headline (LSTM +shrink) has MAE 6.706 against 7.722 for persistence: a difference of −1.016 µg/m³, 95% interval [−1.098, −0.933], or −13.2% [−14.2, −12.1].
   - It is better in each city: almaty −2.347 [−2.606, −2.109], chicago −0.365 [−0.421, −0.308], houston −0.493 [−0.574, −0.426].
   - It also beats same-hour-yesterday (skill 0.184) and ridge regression (skill 0.091) on MAE.
2. **Shrinkage made the test result worse, although the rule chose it.**
   - On validation it gave +4.0%, but that number is in-sample: the 24 weights were fitted on the same windows.
   - On the test cities the LSTM without shrinkage is better: 6.506 against 6.706 (+3.1% worse with shrinkage). Its difference to persistence is −1.217 [−1.347, −1.095], or −15.8%.
   - Shrinkage also hurt the blend (6.571 → 6.711) and on the seen cities (8.972 → 9.597 for the LSTM). It barely changed the CNN (6.936 → 6.930).
   - The headline stays as decided. The lesson is that a ≥ 2% rule applied to an in-sample gain is too weak a test for a fitted post-processing step.
3. **Shrinkage also destroys the 80% interval.** Coverage of the headline on the test cities is 0.527 raw and 0.655 calibrated, far below 80%. Shrinkage narrows the band (width 10.98 against 17.45) as well as the median. If intervals are shown, use those of the plain LSTM.
4. **The intervals are too narrow on the new cities, and calibration did not help.**
   - The plain LSTM covers 0.746 raw and 0.727 calibrated; the CNN 0.726 and 0.677; the blend 0.747 and 0.705.
   - The validation-city offsets did not transfer, as in v1.0. Under the protocol's display rule the dashboard shows the raw band.
5. **Tuning did not survive the move from one seed to three.**
   - The single-seed gains (cnn dropout 0.3 +2.5%; lstm scale floor 1.5 +3.5%) fell to +1.9% and +1.3% for the 3-seed ensembles, below the 2% margin.
   - The seed-to-seed spread on validation is 0.09–0.15 µg/m³, the same size as these gains.
6. **The blend added nothing.** It was +0.13% on validation and, on the test cities, slightly worse than the LSTM alone (6.571 against 6.506), though better than the CNN.
7. **Warnings of onset are no better than "same hour yesterday" for the headline.**
   - The cautious rule's F1 is 0.575 at 35.5 µg/m³ and 0.521 at 55.5 µg/m³, against 0.620 and 0.578 for same-hour-yesterday.
   - Shrinkage costs recall: 0.394 against 0.590 at 55.5 µg/m³ for the plain LSTM.
   - The plain LSTM's cautious rule ties yesterday at 35.5 µg/m³ (F1 0.618 vs 0.620) and beats it at 55.5 µg/m³ (0.629 vs 0.578). The CNN's is a little higher still (0.636 and 0.643).
   - The balanced rule (q50) almost never warns: recall 0.04–0.22.
8. **RMSE: ridge regression beats every neural model on the test cities.** Ridge reaches 14.208, against 14.603 for the plain LSTM and 15.172 for the headline. The models win on typical hours (MAE) but not on the large errors that RMSE weights most.
9. **Almaty dominates the pooled numbers.** Its MAE is 13–15 against 3–4 in chicago and houston, and every model under-forecasts there (bias −2.0 to −3.7). Hours 13–24 are harder than hours 1–12 for every forecaster; the headline's gain over persistence holds in both blocks (5.989 vs 6.773 and 7.424 vs 8.672).
10. **On the validation cities the plain models only tie persistence.** The LSTM is +0.015 [−0.078, +0.108], and the models lose in canberra and santiago. The gain on the test cities is therefore not uniform across unseen cities.

## 5. Limitations

- **Three test cities**, one with very high pollution (almaty), so the pooled result mostly reflects almaty. A different draw could give a different picture; validation already showed ties with persistence.
- **The bootstrap intervals are too narrow, not too wide.** Day blocks still overlap through the 72-hour input, and only sampling of days within these three cities is covered, not the choice of cities.
- **Shrinkage was selected on an in-sample gain**, and the test showed it was the wrong choice. It stays in the headline because the protocol forbids changing anything after the test.
- **The v1.1 validation cities include canberra and fairbanks**, whose v1.0 test results were already known before v1.1. They were not used for training, but the analyst had seen results for them.
- **Tuning used single-seed runs.** Seed noise is as large as the effects being tuned, so the one-factor search could have missed or invented 2% effects.
- **Many variants were scored on the test cities:** three models, each with and without shrinkage, with raw and calibrated intervals. Only the pre-registered headline should be quoted as "the" result. The others are reported for completeness and must not be picked after the fact.
- **The intervals under-cover on new cities** (0.53–0.75 against a nominal 0.80), and the calibration fitted on validation cities did not transfer.
- **The figure tool cannot draw +shrink variants**, so the headline is shown only in tables.
- **Data:** OpenAQ ground sensors (up to four averaged within 25 km), gaps of up to 3 h interpolated, and ERA5 reanalysis weather for the past only. No weather forecast is used, and thresholds follow US EPA 24-h categories applied to hourly values.
- **Compared with v1.0, the test cities and training cities are different**, so the improvement over v1.0 cannot be attributed to the v1.1 changes.

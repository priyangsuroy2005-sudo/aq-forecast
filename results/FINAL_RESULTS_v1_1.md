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

| model | MAE | RMSE | skill vs persistence | skill vs yesterday | skill vs ridge | 80% cov raw | width raw | 80% cov calibrated |
|---|---|---|---|---|---|---|---|---|
| LSTM | 4.068 | 10.354 | -0.004 | 0.283 | 0.215 | 0.817 | 13.076 | 0.800 |
| **LSTM +shrink** (headline) | 3.904 | 10.085 | 0.037 | 0.312 | 0.247 | 0.668 | 8.236 | 0.800 |
| CNN | 4.195 | 10.629 | -0.035 | 0.260 | 0.191 | 0.835 | 13.928 | 0.798 |
| CNN +shrink | 3.994 | 10.230 | 0.015 | 0.296 | 0.230 | 0.656 | 7.880 | 0.800 |
| 50/50 blend | 4.062 | 10.293 | -0.002 | 0.284 | 0.216 | 0.834 | 13.502 | 0.799 |
| 50/50 blend +shrink | 3.933 | 10.079 | 0.030 | 0.307 | 0.241 | 0.705 | 8.966 | 0.800 |
| baseline: persistence | 4.053 | 10.896 | 0.000 | 0.285 | 0.218 | – | – | – |
| baseline: same_hour_yesterday | 5.672 | 12.728 | -0.399 | 0.000 | -0.094 | – | – | – |
| baseline: ridge | 5.184 | 10.677 | -0.279 | 0.086 | 0.000 | – | – | – |

### Per-seed spread, validation cities

| model | seed 42 | seed 43 | seed 44 | range | mean of seeds | 3-seed ensemble |
|---|---|---|---|---|---|---|
| LSTM | 4.212 | 4.082 | 4.227 | 0.145 | 4.174 | 4.068 |
| CNN | 4.236 | 4.201 | 4.288 | 0.087 | 4.241 | 4.195 |
| 50/50 blend | 4.090 | 4.049 | 4.179 | 0.131 | 4.106 | 4.062 |

## 2. Test cities: almaty, chicago, houston (19,623 windows), scored once

| model | MAE | RMSE | skill vs persistence | skill vs yesterday | skill vs ridge | 80% cov raw | width raw | 80% cov calibrated |
|---|---|---|---|---|---|---|---|---|
| LSTM | 6.506 | 14.603 | 0.158 | 0.208 | 0.119 | 0.746 | 17.448 | 0.727 |
| **LSTM +shrink** (headline) | 6.706 | 15.172 | 0.132 | 0.184 | 0.091 | 0.527 | 10.981 | 0.655 |
| CNN | 6.936 | 15.751 | 0.102 | 0.156 | 0.060 | 0.726 | 18.593 | 0.677 |
| CNN +shrink | 6.930 | 15.488 | 0.103 | 0.156 | 0.061 | 0.476 | 10.390 | 0.636 |
| 50/50 blend | 6.571 | 14.767 | 0.149 | 0.200 | 0.110 | 0.747 | 18.021 | 0.705 |
| 50/50 blend +shrink | 6.711 | 15.081 | 0.131 | 0.183 | 0.091 | 0.552 | 11.908 | 0.651 |
| baseline: persistence | 7.722 | 17.748 | 0.000 | 0.060 | -0.046 | – | – | – |
| baseline: same_hour_yesterday | 8.214 | 17.804 | -0.064 | 0.000 | -0.113 | – | – | – |
| baseline: ridge | 7.381 | 14.208 | 0.044 | 0.101 | 0.000 | – | – | – |

The +shrink rows use shrinkage weights fitted on the validation cities. Their calibrated coverage uses offsets fitted on the validation cities after shrinkage.

### Per-seed spread, test cities

| model | seed 42 | seed 43 | seed 44 | range | mean of seeds | 3-seed ensemble |
|---|---|---|---|---|---|---|
| LSTM | 6.748 | 6.602 | 6.595 | 0.153 | 6.648 | 6.506 |
| CNN | 7.025 | 6.926 | 7.063 | 0.136 | 7.005 | 6.936 |
| 50/50 blend | 6.645 | 6.581 | 6.661 | 0.080 | 6.629 | 6.571 |

### Lead time: hours 1–12 vs 13–24 (test cities)

| forecaster | MAE h1-12 | MAE h13-24 | MAE all |
|---|---|---|---|
| LSTM +shrink | 5.989 | 7.424 | 6.706 |
| LSTM | 5.819 | 7.193 | 6.506 |
| CNN +shrink | 6.180 | 7.679 | 6.930 |
| CNN | 6.211 | 7.660 | 6.936 |
| 50/50 blend +shrink | 6.008 | 7.413 | 6.711 |
| 50/50 blend | 5.884 | 7.258 | 6.571 |
| baseline: persistence | 6.773 | 8.672 | 7.722 |
| baseline: same_hour_yesterday | 8.230 | 8.199 | 8.214 |
| baseline: ridge | 6.648 | 8.115 | 7.381 |

### Per city (test cities)

Bias is the mean of (forecast − truth); negative means the model forecasts too low.

| model | city | windows | MAE | bias (pred-truth) | MAE persistence | skill |
|---|---|---|---|---|---|---|
| LSTM +shrink | almaty | 6040 | 14.036 | -2.347 | 16.383 | 0.143 |
| LSTM | almaty | 6040 | 13.456 | -3.725 | 16.383 | 0.179 |
| CNN +shrink | almaty | 6040 | 14.476 | -1.957 | 16.383 | 0.116 |
| CNN | almaty | 6040 | 14.710 | -3.530 | 16.383 | 0.102 |
| 50/50 blend +shrink | almaty | 6040 | 14.008 | -2.410 | 16.383 | 0.145 |
| 50/50 blend | almaty | 6040 | 13.719 | -3.628 | 16.383 | 0.163 |
| LSTM +shrink | chicago | 7278 | 3.127 | -0.444 | 3.492 | 0.105 |
| LSTM | chicago | 7278 | 3.124 | -0.675 | 3.492 | 0.106 |
| CNN +shrink | chicago | 7278 | 3.241 | -0.041 | 3.492 | 0.072 |
| CNN | chicago | 7278 | 3.171 | -0.050 | 3.492 | 0.092 |
| 50/50 blend +shrink | chicago | 7278 | 3.140 | -0.253 | 3.492 | 0.101 |
| 50/50 blend | chicago | 7278 | 3.088 | -0.362 | 3.492 | 0.116 |
| LSTM +shrink | houston | 6305 | 3.816 | -0.051 | 4.309 | 0.114 |
| LSTM | houston | 6305 | 3.752 | -0.128 | 4.309 | 0.129 |
| CNN +shrink | houston | 6305 | 3.959 | 0.171 | 4.309 | 0.081 |
| CNN | houston | 6305 | 3.834 | 0.230 | 4.309 | 0.110 |
| 50/50 blend +shrink | houston | 6305 | 3.841 | 0.064 | 4.309 | 0.109 |
| 50/50 blend | houston | 6305 | 3.744 | 0.051 | 4.309 | 0.131 |

### Onset warnings (test cities)

The windows scored are those that start below the threshold. An event means the true maximum of the next 24 h reaches the threshold.
- Rule 1 warns when the q50 maximum reaches the threshold.
- Rule 2, the cautious rule, warns when the q90 maximum reaches it.
- Rule 2c is rule 2 on the calibrated q90; it is not computed for +shrink.

Persistence can never warn here, so its F1 is 0 by construction.

| threshold | rule | events | warnings | recall | precision | F1 |
|---|---|---|---|---|---|---|
| 35.5 | LSTM +shrink, rule 1 | 2115 | 166 | 0.075 | 0.952 | 0.139 |
| 35.5 | LSTM +shrink, rule 2 | 2115 | 1445 | 0.484 | 0.709 | 0.575 |
| 35.5 | baseline: persistence | 2115 | 0 | 0.000 | – | 0.000 |
| 35.5 | baseline: same_hour_yesterday | 2115 | 2116 | 0.620 | 0.620 | 0.620 |
| 35.5 | LSTM, rule 1 | 2115 | 312 | 0.136 | 0.923 | 0.237 |
| 35.5 | LSTM, rule 2 | 2115 | 2283 | 0.643 | 0.596 | 0.618 |
| 35.5 | LSTM, rule 2c | 2115 | 2294 | 0.643 | 0.593 | 0.617 |
| 35.5 | CNN +shrink, rule 1 | 2115 | 278 | 0.117 | 0.888 | 0.206 |
| 35.5 | CNN +shrink, rule 2 | 2115 | 1489 | 0.512 | 0.727 | 0.600 |
| 35.5 | CNN, rule 1 | 2115 | 551 | 0.221 | 0.849 | 0.351 |
| 35.5 | CNN, rule 2 | 2115 | 2339 | 0.670 | 0.605 | 0.636 |
| 35.5 | CNN, rule 2c | 2115 | 2328 | 0.666 | 0.605 | 0.634 |
| 35.5 | 50/50 blend +shrink, rule 1 | 2115 | 231 | 0.101 | 0.926 | 0.182 |
| 35.5 | 50/50 blend +shrink, rule 2 | 2115 | 1618 | 0.531 | 0.695 | 0.602 |
| 35.5 | 50/50 blend, rule 1 | 2115 | 417 | 0.176 | 0.892 | 0.294 |
| 35.5 | 50/50 blend, rule 2 | 2115 | 2300 | 0.658 | 0.605 | 0.631 |
| 35.5 | 50/50 blend, rule 2c | 2115 | 2285 | 0.654 | 0.605 | 0.629 |
| 55.5 | LSTM +shrink, rule 1 | 1413 | 63 | 0.040 | 0.889 | 0.076 |
| 55.5 | LSTM +shrink, rule 2 | 1413 | 724 | 0.394 | 0.769 | 0.521 |
| 55.5 | baseline: persistence | 1413 | 0 | 0.000 | – | 0.000 |
| 55.5 | baseline: same_hour_yesterday | 1413 | 1388 | 0.573 | 0.584 | 0.578 |
| 55.5 | LSTM, rule 1 | 1413 | 119 | 0.071 | 0.849 | 0.132 |
| 55.5 | LSTM, rule 2 | 1413 | 1239 | 0.590 | 0.673 | 0.629 |
| 55.5 | LSTM, rule 2c | 1413 | 1245 | 0.592 | 0.672 | 0.630 |
| 55.5 | CNN +shrink, rule 1 | 1413 | 98 | 0.059 | 0.857 | 0.111 |
| 55.5 | CNN +shrink, rule 2 | 1413 | 846 | 0.434 | 0.725 | 0.543 |
| 55.5 | CNN, rule 1 | 1413 | 248 | 0.132 | 0.754 | 0.225 |
| 55.5 | CNN, rule 2 | 1413 | 1462 | 0.655 | 0.633 | 0.643 |
| 55.5 | CNN, rule 2c | 1413 | 1454 | 0.653 | 0.635 | 0.644 |
| 55.5 | 50/50 blend +shrink, rule 1 | 1413 | 83 | 0.051 | 0.867 | 0.096 |
| 55.5 | 50/50 blend +shrink, rule 2 | 1413 | 894 | 0.459 | 0.726 | 0.563 |
| 55.5 | 50/50 blend, rule 1 | 1413 | 149 | 0.088 | 0.839 | 0.160 |
| 55.5 | 50/50 blend, rule 2 | 1413 | 1334 | 0.621 | 0.658 | 0.639 |
| 55.5 | 50/50 blend, rule 2c | 1413 | 1329 | 0.619 | 0.658 | 0.638 |

### Day-block bootstrap: MAE(model) − MAE(persistence)

The method resamples whole calendar days, stratified by city, 2000 times (numpy seed 123). The intervals are 95% intervals; a negative difference means the model is better. Neighbouring days still overlap through the 72-hour input, so the intervals are, if anything, too narrow. The valcity rows are in-sample for +shrink.

| model | group | city | days | MAE model | MAE persistence | diff | interval (ug/m3) | difference % |
|---|---|---|---|---|---|---|---|---|
| LSTM ensemble | heldout | all (almaty+chicago+houston) | 2483 | 6.506 | 7.722 | -1.217 | [-1.347, -1.095] | -15.8% [-17.4, -14.2] |
| LSTM ensemble | heldout | almaty | 768 | 13.456 | 16.383 | -2.927 | [-3.316, -2.570] | -17.9% [-20.2, -15.7] |
| LSTM ensemble | heldout | chicago | 918 | 3.124 | 3.492 | -0.368 | [-0.459, -0.270] | -10.6% [-13.2, -7.7] |
| LSTM ensemble | heldout | houston | 797 | 3.752 | 4.309 | -0.557 | [-0.675, -0.457] | -12.9% [-15.7, -10.6] |
| LSTM ensemble | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 4.068 | 4.053 | +0.015 | [-0.078, +0.108] | +0.4% [-1.9, +2.7] |
| LSTM ensemble +shrink **(headline)** | heldout | all (almaty+chicago+houston) | 2483 | 6.706 | 7.722 | -1.016 | [-1.098, -0.933] | -13.2% [-14.2, -12.1] |
| LSTM ensemble +shrink **(headline)** | heldout | almaty | 768 | 14.036 | 16.383 | -2.347 | [-2.606, -2.109] | -14.3% [-15.9, -12.9] |
| LSTM ensemble +shrink **(headline)** | heldout | chicago | 918 | 3.127 | 3.492 | -0.365 | [-0.421, -0.308] | -10.5% [-12.1, -8.8] |
| LSTM ensemble +shrink **(headline)** | heldout | houston | 797 | 3.816 | 4.309 | -0.493 | [-0.574, -0.426] | -11.4% [-13.3, -9.9] |
| LSTM ensemble +shrink **(headline)** | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 3.904 | 4.053 | -0.149 | [-0.215, -0.087] | -3.7% [-5.3, -2.1] |
| CNN ensemble | heldout | all (almaty+chicago+houston) | 2483 | 6.936 | 7.722 | -0.787 | [-0.916, -0.666] | -10.2% [-11.9, -8.6] |
| CNN ensemble | heldout | almaty | 768 | 14.710 | 16.383 | -1.673 | [-2.067, -1.304] | -10.2% [-12.6, -8.0] |
| CNN ensemble | heldout | chicago | 918 | 3.171 | 3.492 | -0.322 | [-0.375, -0.265] | -9.2% [-10.7, -7.6] |
| CNN ensemble | heldout | houston | 797 | 3.834 | 4.309 | -0.475 | [-0.591, -0.363] | -11.0% [-13.7, -8.4] |
| CNN ensemble | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 4.195 | 4.053 | +0.142 | [+0.062, +0.230] | +3.5% [+1.5, +5.7] |
| CNN ensemble +shrink | heldout | all (almaty+chicago+houston) | 2483 | 6.930 | 7.722 | -0.793 | [-0.880, -0.713] | -10.3% [-11.4, -9.2] |
| CNN ensemble +shrink | heldout | almaty | 768 | 14.476 | 16.383 | -1.907 | [-2.181, -1.655] | -11.6% [-13.3, -10.1] |
| CNN ensemble +shrink | heldout | chicago | 918 | 3.241 | 3.492 | -0.251 | [-0.281, -0.223] | -7.2% [-8.0, -6.4] |
| CNN ensemble +shrink | heldout | houston | 797 | 3.959 | 4.309 | -0.350 | [-0.422, -0.286] | -8.1% [-9.8, -6.6] |
| CNN ensemble +shrink | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 3.994 | 4.053 | -0.059 | [-0.112, -0.005] | -1.5% [-2.8, -0.1] |
| 50/50 blend | heldout | all (almaty+chicago+houston) | 2483 | 6.571 | 7.722 | -1.151 | [-1.278, -1.036] | -14.9% [-16.5, -13.4] |
| 50/50 blend | heldout | almaty | 768 | 13.719 | 16.383 | -2.664 | [-3.046, -2.314] | -16.3% [-18.6, -14.1] |
| 50/50 blend | heldout | chicago | 918 | 3.088 | 3.492 | -0.404 | [-0.475, -0.332] | -11.6% [-13.6, -9.5] |
| 50/50 blend | heldout | houston | 797 | 3.744 | 4.309 | -0.565 | [-0.683, -0.465] | -13.1% [-15.8, -10.8] |
| 50/50 blend | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 4.062 | 4.053 | +0.009 | [-0.075, +0.094] | +0.2% [-1.9, +2.3] |
| 50/50 blend +shrink | heldout | all (almaty+chicago+houston) | 2483 | 6.711 | 7.722 | -1.012 | [-1.101, -0.925] | -13.1% [-14.3, -12.0] |
| 50/50 blend +shrink | heldout | almaty | 768 | 14.008 | 16.383 | -2.375 | [-2.662, -2.108] | -14.5% [-16.2, -12.9] |
| 50/50 blend +shrink | heldout | chicago | 918 | 3.140 | 3.492 | -0.352 | [-0.395, -0.308] | -10.1% [-11.3, -8.8] |
| 50/50 blend +shrink | heldout | houston | 797 | 3.841 | 4.309 | -0.468 | [-0.551, -0.400] | -10.9% [-12.8, -9.3] |
| 50/50 blend +shrink | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 3.933 | 4.053 | -0.120 | [-0.182, -0.060] | -3.0% [-4.5, -1.5] |

### Seen cities, later time (same_test, 20,256 windows; not a test of unseen cities)

| model | MAE | RMSE | skill vs persistence | skill vs yesterday | skill vs ridge | 80% cov raw | width raw | 80% cov calibrated |
|---|---|---|---|---|---|---|---|---|
| LSTM | 8.972 | 21.148 | 0.257 | 0.216 | 0.073 | 0.792 | 29.123 | 0.777 |
| **LSTM +shrink** (headline) | 9.597 | 22.261 | 0.206 | 0.161 | 0.009 | 0.562 | 18.311 | 0.674 |
| CNN | 9.557 | 21.692 | 0.209 | 0.164 | 0.013 | 0.773 | 29.724 | 0.733 |
| CNN +shrink | 10.285 | 23.800 | 0.149 | 0.101 | -0.063 | 0.510 | 16.837 | 0.645 |
| 50/50 blend | 9.072 | 20.801 | 0.249 | 0.207 | 0.063 | 0.792 | 29.424 | 0.758 |
| 50/50 blend +shrink | 9.708 | 22.389 | 0.196 | 0.151 | -0.003 | 0.588 | 19.522 | 0.675 |
| baseline: persistence | 12.080 | 28.870 | 0.000 | -0.056 | -0.248 | – | – | – |
| baseline: same_hour_yesterday | 11.438 | 25.707 | 0.053 | 0.000 | -0.182 | – | – | – |
| baseline: ridge | 9.679 | 20.863 | 0.199 | 0.154 | 0.000 | – | – | – |

Figures (`results/`):
- `mae_by_horizon_heldout.png`, `mae_by_horizon_valcity.png` and `mae_by_horizon_same_test.png`;
- `per_city_mae.png`;
- `example_forecast.png`: almaty, 2024-02-27 14:00 UTC.

The figures show the plain ensembles: LSTM (main), CNN and blend. **The figure tool cannot draw +shrink variants, so the headline as decided (LSTM +shrink) is not in the figures.** Its numbers are in the tables above.

## 3. Side by side with v1.0: different cities, not directly comparable

v1.0 was tested on canberra and fairbanks; in v1.1 those two cities are validation cities. v1.1 is tested on almaty, chicago and houston, which have much higher and more variable pollution: persistence MAE is 7.72 here, against 4.16 in v1.0. v1.1 also trains on 19 cities instead of 14. The rows below therefore do **not** measure how much v1.1 improved on v1.0.

| release | test cities | model | MAE | RMSE | skill vs persistence | 80% cov raw |
|---|---|---|---|---|---|---|
| v1.0 | canberra, fairbanks | LSTM | 4.189 | 13.362 | -0.007 | 0.831 |
| v1.0 | canberra, fairbanks | CNN | 4.149 | 13.423 | 0.003 | 0.867 |
| v1.0 | canberra, fairbanks | baseline: persistence | 4.161 | 14.141 | 0.000 | – |
| v1.0 | canberra, fairbanks | baseline: ridge | 5.590 | 13.446 | -0.343 | – |
| v1.1 | almaty, chicago, houston | LSTM | 6.506 | 14.603 | 0.158 | 0.746 |
| v1.1 | almaty, chicago, houston | LSTM +shrink (headline) | 6.706 | 15.172 | 0.132 | 0.527 |
| v1.1 | almaty, chicago, houston | CNN | 6.936 | 15.751 | 0.102 | 0.726 |
| v1.1 | almaty, chicago, houston | baseline: persistence | 7.722 | 17.748 | 0.000 | – |
| v1.1 | almaty, chicago, houston | baseline: ridge | 7.381 | 14.208 | 0.044 | – |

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

# Day-block bootstrap: MAE(model) - MAE(persistence)

> 2000 resamples of whole calendar days (UTC date of the forecast time), stratified by city, numpy seed 123. Errors in ug/m3, q50, all 24 lead hours.
> Negative = the model has LOWER MAE than persistence. 95% interval = 2.5th..97.5th percentile.
> Neighbouring days still overlap through the 72 h input, so the intervals are, if anything, too narrow.
> Source: src/bootstrap_ci.py, from the cached ensemble predictions (no retraining).

| model | group | city | days | windows | MAE model | MAE persistence | difference | 95% interval | difference % | share of resamples with model better |
|---|---|---|---|---|---|---|---|---|---|---|
| LSTM b ensemble (headline) | heldout | all (canberra+fairbanks) | 1451 | 11086 | 4.189 | 4.161 | +0.028 | [-0.078, +0.139] | +0.7% | 0.31 |
| LSTM b ensemble (headline) | heldout | canberra | 892 | 6894 | 2.282 | 1.995 | +0.287 | [+0.181, +0.429] | +14.4% | 0.00 |
| LSTM b ensemble (headline) | heldout | fairbanks | 559 | 4192 | 7.325 | 7.723 | -0.398 | [-0.600, -0.212] | -5.1% | 1.00 |
| LSTM b ensemble (headline) | valcity | all (bangkok+santiago) | 1570 | 12087 | 4.174 | 3.954 | +0.220 | [+0.183, +0.260] | +5.6% | 0.00 |
| CNN b ensemble | heldout | all (canberra+fairbanks) | 1451 | 11086 | 4.149 | 4.161 | -0.012 | [-0.139, +0.123] | -0.3% | 0.56 |
| CNN b ensemble | heldout | canberra | 892 | 6894 | 2.241 | 1.995 | +0.247 | [+0.120, +0.401] | +12.4% | 0.00 |
| CNN b ensemble | heldout | fairbanks | 559 | 4192 | 7.286 | 7.723 | -0.436 | [-0.699, -0.207] | -5.7% | 1.00 |
| CNN b ensemble | valcity | all (bangkok+santiago) | 1570 | 12087 | 4.179 | 3.954 | +0.225 | [+0.183, +0.270] | +5.7% | 0.00 |

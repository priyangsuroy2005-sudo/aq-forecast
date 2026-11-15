# Day-block bootstrap: MAE(model) - MAE(persistence)

> 2000 resamples of whole calendar days (UTC date of the forecast time), stratified by city, numpy seed 123. Errors in ug/m3, q50, all 24 lead hours.
> Negative = the model has LOWER MAE than persistence. 95% interval = 2.5th..97.5th percentile.
> Neighbouring days still overlap through the 72 h input, so the intervals are, if anything, too narrow.
> Source: src/bootstrap_ci.py, from the cached ensemble predictions (no retraining).

| model | group | city | days | windows | MAE model | MAE persistence | difference | 95% interval | difference % | share of resamples with model better |
|---|---|---|---|---|---|---|---|---|---|---|
| LSTM ensemble (headline) | heldout | all (almaty+chicago+houston) | 2483 | 19623 | 6.506 | 7.722 | -1.217 | [-1.347, -1.095] | -15.8% | 1.00 |
| LSTM ensemble (headline) | heldout | almaty | 768 | 6040 | 13.456 | 16.383 | -2.927 | [-3.316, -2.570] | -17.9% | 1.00 |
| LSTM ensemble (headline) | heldout | chicago | 918 | 7278 | 3.124 | 3.492 | -0.368 | [-0.459, -0.270] | -10.6% | 1.00 |
| LSTM ensemble (headline) | heldout | houston | 797 | 6305 | 3.752 | 4.309 | -0.557 | [-0.675, -0.457] | -12.9% | 1.00 |
| LSTM ensemble (headline) | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 23173 | 4.068 | 4.053 | +0.015 | [-0.078, +0.108] | +0.4% | 0.37 |
| LSTM ensemble (headline) +shrink | heldout | all (almaty+chicago+houston) | 2483 | 19623 | 6.706 | 7.722 | -1.016 | [-1.098, -0.933] | -13.2% | 1.00 |
| LSTM ensemble (headline) +shrink | heldout | almaty | 768 | 6040 | 14.036 | 16.383 | -2.347 | [-2.606, -2.109] | -14.3% | 1.00 |
| LSTM ensemble (headline) +shrink | heldout | chicago | 918 | 7278 | 3.127 | 3.492 | -0.365 | [-0.421, -0.308] | -10.5% | 1.00 |
| LSTM ensemble (headline) +shrink | heldout | houston | 797 | 6305 | 3.816 | 4.309 | -0.493 | [-0.574, -0.426] | -11.4% | 1.00 |
| LSTM ensemble (headline) +shrink | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 23173 | 3.904 | 4.053 | -0.149 | [-0.215, -0.087] | -3.7% | 1.00 |
| CNN ensemble | heldout | all (almaty+chicago+houston) | 2483 | 19623 | 6.936 | 7.722 | -0.787 | [-0.916, -0.666] | -10.2% | 1.00 |
| CNN ensemble | heldout | almaty | 768 | 6040 | 14.710 | 16.383 | -1.673 | [-2.067, -1.304] | -10.2% | 1.00 |
| CNN ensemble | heldout | chicago | 918 | 7278 | 3.171 | 3.492 | -0.322 | [-0.375, -0.265] | -9.2% | 1.00 |
| CNN ensemble | heldout | houston | 797 | 6305 | 3.834 | 4.309 | -0.475 | [-0.591, -0.363] | -11.0% | 1.00 |
| CNN ensemble | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 23173 | 4.195 | 4.053 | +0.142 | [+0.062, +0.230] | +3.5% | 0.00 |
| CNN ensemble +shrink | heldout | all (almaty+chicago+houston) | 2483 | 19623 | 6.930 | 7.722 | -0.793 | [-0.880, -0.713] | -10.3% | 1.00 |
| CNN ensemble +shrink | heldout | almaty | 768 | 6040 | 14.476 | 16.383 | -1.907 | [-2.181, -1.655] | -11.6% | 1.00 |
| CNN ensemble +shrink | heldout | chicago | 918 | 7278 | 3.241 | 3.492 | -0.251 | [-0.281, -0.223] | -7.2% | 1.00 |
| CNN ensemble +shrink | heldout | houston | 797 | 6305 | 3.959 | 4.309 | -0.350 | [-0.422, -0.286] | -8.1% | 1.00 |
| CNN ensemble +shrink | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 23173 | 3.994 | 4.053 | -0.059 | [-0.112, -0.005] | -1.5% | 0.98 |
| 50/50 blend | heldout | all (almaty+chicago+houston) | 2483 | 19623 | 6.571 | 7.722 | -1.151 | [-1.278, -1.036] | -14.9% | 1.00 |
| 50/50 blend | heldout | almaty | 768 | 6040 | 13.719 | 16.383 | -2.664 | [-3.046, -2.314] | -16.3% | 1.00 |
| 50/50 blend | heldout | chicago | 918 | 7278 | 3.088 | 3.492 | -0.404 | [-0.475, -0.332] | -11.6% | 1.00 |
| 50/50 blend | heldout | houston | 797 | 6305 | 3.744 | 4.309 | -0.565 | [-0.683, -0.465] | -13.1% | 1.00 |
| 50/50 blend | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 23173 | 4.062 | 4.053 | +0.009 | [-0.075, +0.094] | +0.2% | 0.40 |
| 50/50 blend +shrink | heldout | all (almaty+chicago+houston) | 2483 | 19623 | 6.711 | 7.722 | -1.012 | [-1.101, -0.925] | -13.1% | 1.00 |
| 50/50 blend +shrink | heldout | almaty | 768 | 6040 | 14.008 | 16.383 | -2.375 | [-2.662, -2.108] | -14.5% | 1.00 |
| 50/50 blend +shrink | heldout | chicago | 918 | 7278 | 3.140 | 3.492 | -0.352 | [-0.395, -0.308] | -10.1% | 1.00 |
| 50/50 blend +shrink | heldout | houston | 797 | 6305 | 3.841 | 4.309 | -0.468 | [-0.551, -0.400] | -10.9% | 1.00 |
| 50/50 blend +shrink | valcity | all (bangkok+canberra+fairbanks+santiago) | 3021 | 23173 | 3.933 | 4.053 | -0.120 | [-0.182, -0.060] | -3.0% | 1.00 |

# Summary: variants x groups

> All errors in ug/m3. skill = 1 - MAE/MAE_persistence (same group).
> [PERFECT weather] rows use ERA5 reanalysis as the next-24-h weather forecast: an upper bound that real deployment cannot reach. [REALISTIC weather] rows add forecast noise 0.25*h/24 (seed 123). Quote REALISTIC numbers as the expected real-world skill.
> cov80_cal: conformal offsets fitted on valcity (so valcity is in-sample); heldout is the fair test.
> onset F1 at 55.5 ug/m3, scored on windows that start below the threshold. Persistence never warns there, so its recall and F1 are 0 by construction (precision undefined).
> valcity was used for checkpoint selection and calibration; report heldout as the unseen-city result.
> +shrink rows: forecast pulled toward the last observed value with per-hour weights fitted on valcity only (src/shrink.py), so their valcity numbers are in-sample.

| variant | members | future_weather | group | n | mae | rmse | skill_vs_persistence | cov80_raw | width_raw | cov80_cal | width_cal | onset_f1_q50_55.5 | onset_f1_q90_55.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lstm_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | same_test | 20256 | 8.972 | 21.148 | 0.257 | 0.792 | 29.123 | 0.777 | 28.932 | 0.225 | 0.616 |
| lstm_res_ws_dm-pressure-temperature-humidity+shrink | ensemble of 3 seeds (42,43,44) | no future weather | same_test | 20256 | 9.597 | 22.261 | 0.206 | 0.562 | 18.311 | 0.674 | 20.669 | 0.164 | 0.558 |
| cnn_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | same_test | 20256 | 9.557 | 21.692 | 0.209 | 0.773 | 29.724 | 0.733 | 28.974 | 0.220 | 0.572 |
| cnn_res_ws_dm-pressure-temperature-humidity+shrink | ensemble of 3 seeds (42,43,44) | no future weather | same_test | 20256 | 10.285 | 23.800 | 0.149 | 0.510 | 16.837 | 0.645 | 19.707 | 0.133 | 0.513 |
| blend_cnn_res_ws_dm-pressure-temperature-humidity__lstm_res_ws_dm-pressure-temperature-humidity | 50/50 blend of two ensemble of 3 seeds (42,43,44) | no future weather | same_test | 20256 | 9.072 | 20.801 | 0.249 | 0.792 | 29.424 | 0.758 | 28.802 | 0.213 | 0.596 |
| blend_cnn_res_ws_dm-pressure-temperature-humidity__lstm_res_ws_dm-pressure-temperature-humidity+shrink | 50/50 blend of two ensemble of 3 seeds (42,43,44) | no future weather | same_test | 20256 | 9.708 | 22.389 | 0.196 | 0.588 | 19.522 | 0.675 | 21.412 | 0.154 | 0.553 |
| baseline: persistence | - | no future weather | same_test | 20256 | 12.080 | 28.870 | 0.000 | n/a | n/a | n/a | n/a | 0.000 | n/a |
| baseline: same_hour_yesterday | - | no future weather | same_test | 20256 | 11.438 | 25.707 | 0.053 | n/a | n/a | n/a | n/a | 0.537 | n/a |
| baseline: ridge | - | no future weather | same_test | 20256 | 9.679 | 20.863 | 0.199 | n/a | n/a | n/a | n/a | 0.369 | n/a |
| lstm_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | valcity | 23173 | 4.068 | 10.354 | -0.004 | 0.817 | 13.076 | 0.800 | 12.884 | 0.060 | 0.472 |
| lstm_res_ws_dm-pressure-temperature-humidity+shrink | ensemble of 3 seeds (42,43,44) | no future weather | valcity | 23173 | 3.904 | 10.085 | 0.037 | 0.668 | 8.236 | 0.800 | 10.594 | 0.030 | 0.440 |
| cnn_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | valcity | 23173 | 4.195 | 10.629 | -0.035 | 0.835 | 13.928 | 0.798 | 13.178 | 0.116 | 0.462 |
| cnn_res_ws_dm-pressure-temperature-humidity+shrink | ensemble of 3 seeds (42,43,44) | no future weather | valcity | 23173 | 3.994 | 10.230 | 0.015 | 0.656 | 7.880 | 0.800 | 10.751 | 0.066 | 0.414 |
| blend_cnn_res_ws_dm-pressure-temperature-humidity__lstm_res_ws_dm-pressure-temperature-humidity | 50/50 blend of two ensemble of 3 seeds (42,43,44) | no future weather | valcity | 23173 | 4.062 | 10.293 | -0.002 | 0.834 | 13.502 | 0.799 | 12.880 | 0.076 | 0.467 |
| blend_cnn_res_ws_dm-pressure-temperature-humidity__lstm_res_ws_dm-pressure-temperature-humidity+shrink | 50/50 blend of two ensemble of 3 seeds (42,43,44) | no future weather | valcity | 23173 | 3.933 | 10.079 | 0.030 | 0.705 | 8.966 | 0.800 | 10.857 | 0.043 | 0.437 |
| baseline: persistence | - | no future weather | valcity | 23173 | 4.053 | 10.896 | 0.000 | n/a | n/a | n/a | n/a | 0.000 | n/a |
| baseline: same_hour_yesterday | - | no future weather | valcity | 23173 | 5.672 | 12.728 | -0.399 | n/a | n/a | n/a | n/a | 0.356 | n/a |
| baseline: ridge | - | no future weather | valcity | 23173 | 5.184 | 10.677 | -0.279 | n/a | n/a | n/a | n/a | 0.250 | n/a |
| lstm_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | heldout | 19623 | 6.506 | 14.603 | 0.158 | 0.746 | 17.448 | 0.727 | 17.256 | 0.132 | 0.629 |
| lstm_res_ws_dm-pressure-temperature-humidity+shrink | ensemble of 3 seeds (42,43,44) | no future weather | heldout | 19623 | 6.706 | 15.172 | 0.132 | 0.527 | 10.981 | 0.655 | 13.339 | 0.076 | 0.521 |
| cnn_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | heldout | 19623 | 6.936 | 15.751 | 0.102 | 0.726 | 18.593 | 0.677 | 17.843 | 0.225 | 0.643 |
| cnn_res_ws_dm-pressure-temperature-humidity+shrink | ensemble of 3 seeds (42,43,44) | no future weather | heldout | 19623 | 6.930 | 15.488 | 0.103 | 0.476 | 10.390 | 0.636 | 13.260 | 0.111 | 0.543 |
| blend_cnn_res_ws_dm-pressure-temperature-humidity__lstm_res_ws_dm-pressure-temperature-humidity | 50/50 blend of two ensemble of 3 seeds (42,43,44) | no future weather | heldout | 19623 | 6.571 | 14.767 | 0.149 | 0.747 | 18.021 | 0.705 | 17.399 | 0.160 | 0.639 |
| blend_cnn_res_ws_dm-pressure-temperature-humidity__lstm_res_ws_dm-pressure-temperature-humidity+shrink | 50/50 blend of two ensemble of 3 seeds (42,43,44) | no future weather | heldout | 19623 | 6.711 | 15.081 | 0.131 | 0.552 | 11.908 | 0.651 | 13.799 | 0.096 | 0.563 |
| baseline: persistence | - | no future weather | heldout | 19623 | 7.722 | 17.748 | 0.000 | n/a | n/a | n/a | n/a | 0.000 | n/a |
| baseline: same_hour_yesterday | - | no future weather | heldout | 19623 | 8.214 | 17.804 | -0.064 | n/a | n/a | n/a | n/a | 0.578 | n/a |
| baseline: ridge | - | no future weather | heldout | 19623 | 7.381 | 14.208 | 0.044 | n/a | n/a | n/a | n/a | 0.413 | n/a |

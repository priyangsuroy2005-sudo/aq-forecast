# Summary: variants x groups

> All errors in ug/m3. skill = 1 - MAE/MAE_persistence (same group).
> [PERFECT weather] rows use ERA5 reanalysis as the next-24-h weather forecast: an upper bound that real deployment cannot reach. [REALISTIC weather] rows add forecast noise 0.25*h/24 (seed 123). Quote REALISTIC numbers as the expected real-world skill.
> cov80_cal: conformal offsets fitted on valcity (so valcity is in-sample); heldout is the fair test.
> onset F1 at 55.5 ug/m3, scored on windows that start below the threshold. Persistence never warns there, so its recall and F1 are 0 by construction (precision undefined).
> valcity was used for checkpoint selection and calibration; report heldout as the unseen-city result.

| variant | members | future_weather | group | n | mae | rmse | skill_vs_persistence | cov80_raw | width_raw | cov80_cal | width_cal | onset_f1_q50_55.5 | onset_f1_q90_55.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lstm_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | same_test | 15133 | 11.465 | 26.791 | 0.161 | 0.794 | 41.372 | 0.723 | 40.209 | 0.175 | 0.579 |
| cnn_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | same_test | 15133 | 10.815 | 24.672 | 0.208 | 0.803 | 39.299 | 0.754 | 38.548 | 0.174 | 0.572 |
| cnn_res_dm-pressure-temperature-humidity | single seed (42) | no future weather | same_test | 15133 | 10.119 | 22.971 | 0.259 | 0.762 | 30.617 | 0.496 | 25.948 | 0.210 | 0.566 |
| cnn_res_ws_dm-pressure-temperature-humidity | single seed (42) | no future weather | same_test | 15133 | 10.312 | 23.484 | 0.245 | 0.760 | 32.742 | 0.746 | 32.670 | 0.253 | 0.569 |
| cnn_res_ws_fut_dm-pressure-temperature-humidity [PERFECT weather] | single seed (42) | PERFECT future weather (ERA5 reanalysis used as forecast) | same_test | 15133 | 10.006 | 23.370 | 0.267 | 0.772 | 32.891 | 0.744 | 32.637 | 0.250 | 0.584 |
| cnn_res_ws_fut_dm-pressure-temperature-humidity [REALISTIC weather] | single seed (42) | REALISTIC future weather (ERA5 + forecast noise 0.25) | same_test | 15133 | 10.014 | 23.384 | 0.267 | 0.773 | 32.938 | 0.745 | 32.691 | 0.247 | 0.582 |
| lstm_res_dm-pressure-temperature-humidity | single seed (42) | no future weather | same_test | 15133 | 10.433 | 24.034 | 0.236 | 0.783 | 30.535 | 0.438 | 24.043 | 0.186 | 0.539 |
| lstm_res_ws_dm-pressure-temperature-humidity | single seed (42) | no future weather | same_test | 15133 | 12.495 | 29.759 | 0.085 | 0.775 | 43.856 | 0.692 | 42.400 | 0.141 | 0.568 |
| lstm_res_ws_fut_dm-pressure-temperature-humidity [PERFECT weather] | single seed (42) | PERFECT future weather (ERA5 reanalysis used as forecast) | same_test | 15133 | 9.958 | 23.173 | 0.271 | 0.753 | 30.698 | 0.739 | 30.799 | 0.312 | 0.591 |
| lstm_res_ws_fut_dm-pressure-temperature-humidity [REALISTIC weather] | single seed (42) | REALISTIC future weather (ERA5 + forecast noise 0.25) | same_test | 15133 | 9.968 | 23.194 | 0.270 | 0.753 | 30.671 | 0.739 | 30.787 | 0.316 | 0.591 |
| baseline: persistence | - | no future weather | same_test | 15133 | 13.657 | 32.576 | 0.000 | n/a | n/a | n/a | n/a | 0.000 | n/a |
| baseline: same_hour_yesterday | - | no future weather | same_test | 15133 | 12.548 | 28.705 | 0.081 | n/a | n/a | n/a | n/a | 0.531 | n/a |
| baseline: ridge | - | no future weather | same_test | 15133 | 10.871 | 23.360 | 0.204 | n/a | n/a | n/a | n/a | 0.367 | n/a |
| lstm_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | valcity | 12087 | 4.174 | 6.747 | -0.056 | 0.846 | 15.802 | 0.798 | 14.631 | 0.073 | 0.456 |
| cnn_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | valcity | 12087 | 4.179 | 6.755 | -0.057 | 0.833 | 14.916 | 0.798 | 14.162 | 0.072 | 0.454 |
| cnn_res_dm-pressure-temperature-humidity | single seed (42) | no future weather | valcity | 12087 | 4.973 | 7.763 | -0.258 | 0.916 | 23.866 | 0.800 | 19.099 | 0.312 | 0.410 |
| cnn_res_ws_dm-pressure-temperature-humidity | single seed (42) | no future weather | valcity | 12087 | 4.356 | 6.970 | -0.102 | 0.812 | 14.719 | 0.799 | 14.647 | 0.162 | 0.432 |
| cnn_res_ws_fut_dm-pressure-temperature-humidity [PERFECT weather] | single seed (42) | PERFECT future weather (ERA5 reanalysis used as forecast) | valcity | 12087 | 4.437 | 6.897 | -0.122 | 0.819 | 15.320 | 0.799 | 15.064 | 0.172 | 0.444 |
| cnn_res_ws_fut_dm-pressure-temperature-humidity [REALISTIC weather] | single seed (42) | REALISTIC future weather (ERA5 + forecast noise 0.25) | valcity | 12087 | 4.442 | 6.900 | -0.123 | 0.819 | 15.350 | 0.799 | 15.102 | 0.173 | 0.443 |
| lstm_res_dm-pressure-temperature-humidity | single seed (42) | no future weather | valcity | 12087 | 5.222 | 7.984 | -0.321 | 0.925 | 24.488 | 0.799 | 17.686 | 0.074 | 0.411 |
| lstm_res_ws_dm-pressure-temperature-humidity | single seed (42) | no future weather | valcity | 12087 | 4.240 | 6.867 | -0.072 | 0.854 | 16.365 | 0.798 | 14.893 | 0.045 | 0.453 |
| lstm_res_ws_fut_dm-pressure-temperature-humidity [PERFECT weather] | single seed (42) | PERFECT future weather (ERA5 reanalysis used as forecast) | valcity | 12087 | 4.351 | 6.791 | -0.100 | 0.807 | 14.091 | 0.801 | 14.191 | 0.296 | 0.464 |
| lstm_res_ws_fut_dm-pressure-temperature-humidity [REALISTIC weather] | single seed (42) | REALISTIC future weather (ERA5 + forecast noise 0.25) | valcity | 12087 | 4.353 | 6.790 | -0.101 | 0.807 | 14.076 | 0.801 | 14.191 | 0.303 | 0.465 |
| baseline: persistence | - | no future weather | valcity | 12087 | 3.954 | 6.647 | 0.000 | n/a | n/a | n/a | n/a | 0.000 | n/a |
| baseline: same_hour_yesterday | - | no future weather | valcity | 12087 | 6.192 | 9.361 | -0.566 | n/a | n/a | n/a | n/a | 0.326 | n/a |
| baseline: ridge | - | no future weather | valcity | 12087 | 5.657 | 8.123 | -0.431 | n/a | n/a | n/a | n/a | 0.289 | n/a |
| lstm_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | heldout | 11086 | 4.189 | 13.362 | -0.007 | 0.831 | 13.864 | 0.698 | 12.717 | 0.153 | 0.487 |
| cnn_res_ws_dm-pressure-temperature-humidity | ensemble of 3 seeds (42,43,44) | no future weather | heldout | 11086 | 4.149 | 13.423 | 0.003 | 0.867 | 14.729 | 0.809 | 13.978 | 0.141 | 0.466 |
| cnn_res_dm-pressure-temperature-humidity | single seed (42) | no future weather | heldout | 11086 | 3.976 | 13.020 | 0.044 | 0.777 | 9.617 | 0.288 | 5.139 | 0.125 | 0.420 |
| cnn_res_ws_dm-pressure-temperature-humidity | single seed (42) | no future weather | heldout | 11086 | 4.298 | 14.462 | -0.033 | 0.789 | 12.092 | 0.771 | 12.021 | 0.183 | 0.486 |
| cnn_res_ws_fut_dm-pressure-temperature-humidity [PERFECT weather] | single seed (42) | PERFECT future weather (ERA5 reanalysis used as forecast) | heldout | 11086 | 4.060 | 13.283 | 0.024 | 0.799 | 11.420 | 0.756 | 11.167 | 0.163 | 0.408 |
| cnn_res_ws_fut_dm-pressure-temperature-humidity [REALISTIC weather] | single seed (42) | REALISTIC future weather (ERA5 + forecast noise 0.25) | heldout | 11086 | 4.063 | 13.285 | 0.024 | 0.800 | 11.446 | 0.757 | 11.200 | 0.154 | 0.398 |
| lstm_res_dm-pressure-temperature-humidity | single seed (42) | no future weather | heldout | 11086 | 4.081 | 13.054 | 0.019 | 0.766 | 10.445 | 0.195 | 4.532 | 0.076 | 0.415 |
| lstm_res_ws_dm-pressure-temperature-humidity | single seed (42) | no future weather | heldout | 11086 | 4.229 | 13.862 | -0.017 | 0.835 | 14.307 | 0.688 | 12.869 | 0.120 | 0.468 |
| lstm_res_ws_fut_dm-pressure-temperature-humidity [PERFECT weather] | single seed (42) | PERFECT future weather (ERA5 reanalysis used as forecast) | heldout | 11086 | 4.224 | 13.289 | -0.015 | 0.698 | 10.461 | 0.669 | 10.563 | 0.174 | 0.444 |
| lstm_res_ws_fut_dm-pressure-temperature-humidity [REALISTIC weather] | single seed (42) | REALISTIC future weather (ERA5 + forecast noise 0.25) | heldout | 11086 | 4.221 | 13.284 | -0.014 | 0.699 | 10.451 | 0.670 | 10.567 | 0.186 | 0.434 |
| baseline: persistence | - | no future weather | heldout | 11086 | 4.161 | 14.141 | 0.000 | n/a | n/a | n/a | n/a | 0.000 | n/a |
| baseline: same_hour_yesterday | - | no future weather | heldout | 11086 | 5.105 | 15.591 | -0.227 | n/a | n/a | n/a | n/a | 0.409 | n/a |
| baseline: ridge | - | no future weather | heldout | 11086 | 5.590 | 13.446 | -0.343 | n/a | n/a | n/a | n/a | 0.261 | n/a |

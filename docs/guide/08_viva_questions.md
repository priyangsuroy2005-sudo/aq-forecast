# 08 Likely viva questions, with short answers

## 30-second explanation
There are 72 questions, grouped by topic. Every answer uses only facts in the repository, and the source file is named in brackets. Numbers come from `results/FINAL_RESULTS_v1_1.md` (shortened to **FINAL**) unless another file is named. "Test cities" = almaty, chicago and houston.

---

## A. Problem and SDG

1. **What does the project do?**
   It forecasts hourly PM2.5 for the next 24 hours from the past 72 hours of PM2.5 and weather, as 10th/50th/90th percentiles. It then turns the forecast into an EPA health band and an onset warning. [README.md]

2. **Why forecast quantiles instead of one number?**
   The band (q10–q90) shows uncertainty. The cautious warning rule uses q90, so a warning can come even when the median stays below the threshold. [src/models.py, src/alerts.py]

3. **Which SDGs?**
   SDG 3, Good Health and Well-being (primary), and SDG 13, Climate Action (secondary). [README.md; dashboard section 6]

4. **Why "unseen cities"?**
   The goal is a model that works for a city it was never trained on, such as any city typed into live mode. That is why validation and test cities are whole cities left out of training. [src/split.py docstring]

5. **What is the headline result in one sentence?**
   On the three test cities, the pre-registered LSTM ensemble with shrinkage has MAE 6.706 against 7.722 for persistence: −1.016 µg/m³, 95% interval [−1.098, −0.933], or −13.2% [−14.2, −12.1]. [FINAL §4.1]

## B. Data

6. **Where does the data come from?**
   PM2.5 comes from OpenAQ v3 ground sensors within 25 km, with up to 4 averaged. Weather comes from the Open-Meteo archive (ERA5-based). Both are hourly, 2022-01-01 to 2024-12-31. [src/download_pm25.py, src/download_weather.py, config.yaml]

7. **How many cities, and how are they split?**
   26 cities: 19 training, 4 validation (bangkok, santiago, canberra, fairbanks) and 3 test (almaty, chicago, houston). [config.yaml, README.md]

8. **How were the test cities chosen?**
   By `random.Random(2027).sample(sorted pool, 3)`. The pool was the config cities with ≥ 17,000 PM2.5 rows, excluding the 18 v1 cities. That left 8 eligible cities, and the draw gave almaty, chicago and houston. The tool refuses to run twice. [docs/draw_log_v1_1.txt, src/tools/draw_test_cities.py]

9. **How is the data cleaned?**
   - PM2.5 below 0 or above 1000 µg/m³ is set to NaN.
   - 24 or more identical consecutive values (a stuck sensor) are set to NaN.
   - Gaps of up to 3 hours are linearly interpolated; longer gaps stay missing.
   - Any window touching a gap is dropped.

   [src/clean.py, src/windows.py]

10. **How many windows are there?**
    Train 72,961; same_val 21,272; same_test 20,256; validation cities 23,173; test cities 19,623. [data/processed/*.npz shapes; FINAL §1–2]

11. **What is a window exactly?**
    72 hourly input rows × 12 features, plus the next 24 hours of PM2.5 as the target. A window starts every 3 hours (stride 3). [config.yaml, src/windows.py]

12. **How are training cities split by time, and why not randomly?**
    The first 70% of hours go to training, the next 15% to same_val and the last 15% to same_test. A random split would let the model see the future of the same period. [src/split.py]

13. **What is in a `.npz` file?**
    `X` (N, 72, 12), `y` (N, 24), `city`, `end_time`, `last_pm`, `pm_std` and `X_future` (N, 24, 9) — all float32 except city and end_time — plus `future_cols`. [src/windows.py; guide 01]

## C. Features

14. **What are the 12 inputs?**
    PM2.5, temperature, humidity, wind speed, surface pressure, precipitation, the sine and cosine of wind direction, the sine and cosine of the hour, and the sine and cosine of the month. [src/features.py FEATURE_COLS]

15. **Why sine and cosine?**
    So that hour 23 sits next to hour 0, and December next to January (cyclical encoding). The same applies to wind direction (359° next to 0°). [src/features.py add_features]

16. **What is special about the hour and month features?**
    The hour is local **solar** time (UTC + longitude/15). The month is a **hemisphere-adjusted** season, shifted by 6 months when latitude < 0. So hour 12 is solar noon and season 0 is mid-winter everywhere. [src/features.py add_features]

17. **What does "demean pressure, temperature, humidity" mean?**
    Each of those features has its own mean over the 72 hours subtracted, so only changes within the window remain. The final models use it. [src/features.py demean_features; checkpoint names `_dm-...`]

18. **How is scaling done without leakage?**
    The mean and std per feature are fitted on the training slices of the training cities only. Sanity check 2 refits them and compares. [src/windows.py fit_scaler; src/sanity_checks.py]

## D. Architecture

19. **Describe the LSTM.**
    A 2-layer LSTM (12 → 64 hidden units, dropout 0.1 between layers). The last time step goes into Linear(64 → 72), reshaped to 24 hours × 3 quantiles. It has 57,928 parameters. [src/models.py; guide 02]

20. **Describe the CNN.**
    4 dilated 1-D convolutions along time (kernel 3, dilations 1, 2, 4, 8, 64 channels, ReLU, dropout 0.1). The last step is concatenated with the time mean (128 values) and fed to Linear(128 → 72). It has 48,712 parameters and a receptive field of 31 hours. [src/models.py; docs/V1_FACTS.md]

21. **What is the "residual" output?**
    The network predicts the change from the last observed PM2.5, not the level. [src/models.py; train flag `--residual`]

22. **What is window scaling?**
    - Target: (y − last_pm) / pm_scale, with pm_scale = max(std of the 72 input hours, 3.0).
    - Forecast: last_pm + pm_scale × output.
    - Effect: windows from clean and polluted cities look alike to the network.

    [src/models.py training_target / to_ugm3_quantiles; src/features.py]

23. **Why the floor of 3.0?**
    Very clean, near-constant windows would otherwise be divided by almost 0, which blows up the targets. [src/features.py scale_from_std docstring]

24. **How do you stop quantiles from crossing?**
    The three outputs are sorted after decoding to µg/m³ (`torch.sort`), so q10 ≤ q50 ≤ q90 always. [src/models.py to_ugm3_quantiles]

25. **Do the final models use future weather?**
    No. The `_fut` variants (ERA5 as a "perfect forecast", softened with noise) existed in v1 and were not chosen. The final checkpoints have `n_future = 0`. [checkpoints; src/live.py demo_models refuses future-weather models]

## E. Loss and training

26. **Which loss and why?**
    The pinball (quantile) loss, mean of max(q·e, (q−1)·e) with e = y − prediction. It is minimised by the q-th quantile, so the three outputs learn q10, q50 and q90. [src/losses.py]

27. **Optimiser and settings?**
    Adam, lr 0.001, weight decay 0, batch 128, up to 40 epochs, gradient-norm clipping at 1.0. [config.yaml; src/train.py]

28. **How does early stopping work?**
    After each epoch, it computes the pinball loss in µg/m³ on **all validation-city windows pooled**. It keeps the best checkpoint and stops after 6 epochs without improvement. [src/train.py; protocol change log 2026-11-14]

29. **Why measure the selection metric in µg/m³?**
    Different flags give outputs in different units (scaled vs normalised deltas). Decoding to µg/m³ makes every model comparable. [src/train.py pinball_ugm3 docstring]

30. **What is stored in a checkpoint?**
    The weights plus every flag, the scaler, the architecture config, hparams, scale floor, validation cities, selection metric, best value and epoch. The app can rebuild the model from the file alone. [src/train.py; src/evaluate.py load_checkpoint]

31. **How are checkpoint names built?**
    Every switch appears in the name: `_res`, `_ws`, `_dm-...`, plus `_lr`, `_do`, `_h`, `_wd`, `_fl` and `_aug` only when they differ from the defaults, and `_s<seed>`. Two set-ups can never overwrite each other. [src/train.py make_tag; src/ckpt_name.py]

32. **How is training made reproducible?**
    `set_seed` seeds Python, NumPy and torch. Sanity check 7 shows the same seed gives the same first-batch loss twice. The ensemble uses seeds 42, 43 and 44. [src/utils.py; src/sanity_checks.py]

33. **What did tuning try?**
    One factor at a time from the baseline, seed 42, 7 runs per architecture: scale floor 1.5 and 5.0, lr 0.0003, dropout 0.3, weight decay 0.0001, hidden 32. [scripts/tuning_runs.json]

34. **What did tuning find?**
    - CNN: only dropout 0.3 passed 2% (+2.5%).
    - LSTM: floor 1.5 (+3.5%), weight decay (+2.4%) and hidden 32 (+3.3%) passed. Their combination (4.0731) did not beat floor 1.5 alone (4.0637), so floor 1.5 was chosen.
    - With 3 seeds the gains fell to +1.87% (CNN) and +1.32% (LSTM), below 2%, so **both final models use the v1 settings**.

    [results/tuning_selection.json; results/headline_decision_v1_1.txt]

## F. Leakage and evaluation design

35. **List your leakage safeguards.**
    - Whole cities left out for validation and test.
    - Time-ordered split inside training cities.
    - Train-only scalers.
    - Window statistics from the 72 input hours only.
    - `train.py` never opens `heldout.npz`.
    - `--groups` flags and `decide_v1_1.py` refuse the test file.
    - `config.yaml` validation refuses a city in two roles.
    - 9 sanity checks.

    [src/split.py, src/windows.py, src/train.py, src/tools/decide_v1_1.py, src/utils.py, src/sanity_checks.py]

36. **What are the three baselines?**
    Persistence (the last value repeated), same-hour-yesterday (the value 24 h earlier), and ridge regression (alpha 1.0) on the flattened 72 × 12 window, trained on training windows. [src/baselines.py, src/posthoc.py]

37. **How is skill defined?**
    1 − MAE_model / MAE_reference. Above 0 means better than the reference. [src/posthoc.py skill]

38. **What does the validation set do, and what does the test set do?**
    Validation cities are used for early stopping, tuning, the decision, shrinkage weights and calibration. Test cities are scored once, after the decision was committed. [src/split.py; docs/V1_1_PROTOCOL.md]

39. **How do you prove the decision came before the test numbers?**
    By git order: decision `51d12be` (10:40:06) comes before the results commit `254a993` (10:50:53), and the decision file says no heldout number was computed. `decide_v1_1.py` patches `load_group` to raise on "heldout". [git log; results/headline_decision_v1_1.txt; src/tools/decide_v1_1.py]

40. **Why a day-block bootstrap?**
    Windows start every 3 hours and span 96 hours, so neighbours share most of their hours. Resampling single windows would give far too narrow intervals, so whole (city, day) blocks are resampled, stratified by city, 2000 times (seed 123). [src/bootstrap_ci.py]

## G. Results

41. **Test-city results for the headline and the plain LSTM?**
    - Headline (with shrinkage): MAE 6.706, RMSE 15.172, skill vs persistence 0.132.
    - Plain LSTM: MAE 6.506, RMSE 14.603, skill 0.158, difference to persistence −1.217 [−1.347, −1.095], or −15.8%.

    [FINAL §2]

42. **Does it beat every baseline?**
    On MAE, yes. Headline skill is 0.184 vs same-hour-yesterday and 0.091 vs ridge. On RMSE, no: ridge has 14.208, the best of all. [FINAL §2, §4.8]

43. **Is the gain consistent across the test cities?**
    Yes. Headline vs persistence: almaty −2.347 [−2.606, −2.109], chicago −0.365 [−0.421, −0.308], houston −0.493 [−0.574, −0.426]. [FINAL §4.1]

44. **How does error change with lead time?**
    Hours 13–24 are harder for every forecaster. The headline gives 5.989 (hours 1–12) and 7.424 (hours 13–24), against persistence 6.773 and 8.672. [FINAL §2 lead-time table]

45. **LSTM or CNN?**
    The LSTM is better: on validation 4.068 vs 4.195, on test 6.506 vs 6.936. [FINAL §1–2]

46. **Did the seed ensemble help?**
    Yes. LSTM on validation: the mean of single seeds was 4.174 and the 3-seed ensemble 4.068. On test: 6.648 vs 6.506. [FINAL per-seed tables]

47. **How does v1.1 compare with v1.0?**
    It is not directly comparable: the test cities differ (v1.0: canberra and fairbanks, persistence MAE 4.161; v1.1: persistence MAE 7.722). The v1.1 plain LSTM uses exactly the v1.0 method, so most of the change comes from the different cities and training set. [FINAL §3]

## H. Negative results

48. **What did not work?**
    - Tuning (no reliable gain).
    - The blend (+0.13% on validation, below 2%).
    - Shrinkage on the test cities (worse).
    - Calibration transfer (did not help coverage).
    - Onset warnings for the headline (no better than same-hour-yesterday).

    [FINAL §4]

49. **Why did shrinkage hurt on the test cities?**
    Its +4.04% validation gain was in-sample: the 24 weights were fitted on the same windows. On the test cities, the LSTM went from 6.506 to 6.706 (+3.1% worse). The lesson: a ≥ 2% rule on an in-sample gain is too weak a test for a fitted post-processing step. [FINAL §4.2]

50. **Then why is the headline still the shrunk model?**
    The protocol forbids changing anything after seeing the test numbers. The plain LSTM is reported next to it, not substituted. [docs/V1_1_PROTOCOL.md "Not allowed"; FINAL §4.2]

51. **Are the onset warnings useful?**
    - **Headline:** limited. Cautious-rule F1 0.575 at 35.5 and 0.521 at 55.5 µg/m³, against 0.620 and 0.578 for same-hour-yesterday.
    - **Plain LSTM:** ties yesterday at 35.5 (0.618) and beats it at 55.5 (0.629).
    - **Balanced rule:** almost never warns (recall 0.04–0.22).

    [FINAL §4.7]

52. **On the validation cities, does the model beat persistence?**
    No, it only ties. The plain LSTM difference is +0.015 [−0.078, +0.108], so the gain is not uniform across unseen cities. [FINAL §4.10]

## I. Calibration and shrinkage

53. **How does your calibration (CQR) work?**
    - **Score:** E = max(q10 − y, y − q90).
    - **Offset:** per lead hour, c_h = the ceil((n+1)·0.8)/n quantile of E over the validation windows, smoothed over 5 hours.
    - **Apply:** q10 − c_h and q90 + c_h; q50 unchanged.

    [src/calibrate.py]

54. **Did calibration work?**
    On the test cities, no. The plain LSTM covered 0.746 raw and 0.727 calibrated. The validation offsets did not transfer, so the dashboard shows the raw band, as the protocol's display rule requires. [FINAL §4.4; docs/V1_1_PROTOCOL.md line 32]

55. **Why might conformal calibration fail here?**
    Its guarantee assumes calibration and test data are exchangeable, but different cities have different distributions. This is inferred from the method; the repo states only that the offsets "did not transfer". [src/calibrate.py; FINAL §4.4]

56. **How is shrinkage fitted?**
    Per lead hour, w_h = Σ(x·t)/Σ(x²) with x = q50 − last_pm and t = y − last_pm, over all validation windows. It is clipped to [0, 1], smoothed over 3 hours, and applied as q' = last_pm + w_h (q − last_pm), clipped at 0. The weights run from 0.43 (hour 1) to 0.70 (hours 21–24). [src/shrink.py; results/headline_decision_v1_1.txt]

57. **What did shrinkage do to the interval?**
    It narrowed the band (width 10.98 vs 17.45 µg/m³) and dropped test coverage to 0.527 raw. [FINAL §4.3]

## J. The app

58. **What does the dashboard show?**
    1. A headline card with the EPA band of the forecast peak (median).
    2. An hourly chart over the EPA band colours with a labelled strip, a persistence toggle and a map.
    3. Who is affected.
    4. What to do.
    5. How confident the forecast is.
    6. About (sources, limits, SDGs, not medical advice).

    [src/app/dashboard.py]

59. **Which model does the dashboard use, and why not the headline?**
    The plain 3-seed LSTM ensemble, without shrinkage. Its raw band covered 75% on the test cities, against 53% with shrinkage. This is logged as a deployment-only change. `live.py` checks that the `config.yaml demo` model is the headline variant. [config.yaml demo; src/live.py demo_model_spec; protocol change log]

60. **What are the three modes?**
    Sample file (offline), Upload CSV (offline; needs latitude and longitude), and Live: type a city (needs internet and `OPENAQ_API_KEY`). [src/app/dashboard.py]

61. **How does live mode turn a city name into a forecast?**
    1. Geocode with Open-Meteo.
    2. Find OpenAQ sensors within 25 km that reported in the last 6 h (up to 4).
    3. Fetch the last 96 h and average them.
    4. Fetch recent weather (`past_days=4`).
    5. Apply the same cleaning and window code as training.
    6. Run the 3-seed ensemble, sort and clip at 0.

    [src/live.py]

62. **When does live mode refuse to forecast?**
    When there is no key, no recent sensor, a newest reading older than 6 h, a PM2.5 gap over 3 h in the 72-hour window, missing weather, or no network. The message always suggests the CSV upload. [src/live.py build_window, find_recent_sensors]

63. **Where do the health texts come from?**
    Band meanings are quoted exactly from AirNow "AQI Basics". Advice and sensitive groups are quoted from EPA's "Air Quality Guide for Particle Pollution" (Feb 2023). The µg/m³ band limits come from the EPA fact sheet of Feb 2024 (in `alerts.py`). A test checks every string. [src/app/band_text.py; tests/test_live.py TestBandText]

64. **Why clip at 0?**
    PM2.5 cannot be negative. Clipping is applied before display, the band and the onset rule, and it keeps the quantiles sorted. [src/live.py clip_quantiles]

65. **Can you check a live forecast later?**
    Yes. `py -m src.live <city> --save` stores it; `--check <file>` after 24 h compares it with what the same sensors measured. It needs ≥ 18 measured hours and reports MAE, persistence MAE and coverage, noting that one city and one day is an anecdote. [src/live.py]

## K. Testing

66. **How is the code tested?**
    106 unit tests: live 52, v1.1 33, blend 16, bootstrap 5. They need no network (fake API responses, sockets blocked) and include headless dashboard runs with Streamlit `AppTest`. There are also 9 sanity checks on real data. [tests/; src/sanity_checks.py]

67. **Name three sanity checks and what they prevent.**
    - **Check 1:** no training window comes from a validation or test city (prevents city leakage).
    - **Check 3:** windows align with timestamps and values recomputed from the cleaned data (prevents off-by-one target shifts).
    - **Check 8:** floor 3.0 reproduces v1 bit for bit (prevents the v1.1 refactor from changing results).

    [src/sanity_checks.py; guide 06]

68. **How do you know the test cities were never used during tuning or the decision?**
    - `select_tuning.py` and `select_final.py` open only `valcity.npz` and assert no test city is in it.
    - `train.py` takes heldout names from the config without opening the file.
    - `test_blend.py` and `test_v1_1.py` prove the validation runs never call `load_group("heldout")`.

    [src/select_tuning.py; tests/test_blend.py; tests/test_v1_1.py]

## L. Ethics and limits

69. **Main limitations?**
    - Only three test cities, dominated by almaty.
    - Bootstrap intervals too narrow.
    - Shrinkage chosen on an in-sample gain.
    - Validation cities with known v1 results.
    - Single-seed tuning.
    - Many variants scored.
    - Intervals under-cover (0.53–0.75).
    - Data limits: sensors averaged, gaps interpolated, ERA5 past weather only, EPA 24-hour bands applied to hourly values.

    [FINAL §5]

70. **Is it safe to use for health decisions?**
    It gives general guidance only, not medical advice. Live cities are not formally evaluated; only the three test cities are. Live mode feeds forecast-model weather into models trained on ERA5. [dashboard section 6; README limitations; src/live.py notes]

71. **Data licences?**
    OpenAQ aggregates many providers with their own licences. Open-Meteo is free for non-commercial use. ERA5 must be cited (Hersbach et al., 2020). The README says to check each source's terms before publishing. [README.md; src/download_weather.py docstring]

## M. What next

72. **What would you do next?**
    The README roadmap (v2) lists:
    - boundary-layer height from ERA5 as an input;
    - wildfire smoke (satellite fire detections and smoke forecasts);
    - satellite aerosol optical depth;
    - more test cities and more seeds, so few-percent differences can be judged.

    Also from FINAL §4.2: a stronger test than an in-sample 2% rule for fitted post-processing. [README.md Roadmap; FINAL §4.2]

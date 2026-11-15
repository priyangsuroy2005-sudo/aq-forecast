# 06 Tests and sanity checks

## 30-second explanation
There are 106 unit tests in 4 files (52 + 33 + 16 + 5), run with `py -m unittest discover -s tests -v`. They need no network and no real data.
- **No network:** live-mode tests replace `requests.get` with saved fake API answers and block every non-local socket.
- **No real data:** v1.1 and blend tests build synthetic windows and checkpoints in temporary folders.
- **Dashboard:** dashboard tests run the real Streamlit page headless with `AppTest`.
- **Sanity checks:** separately, `py -m src.sanity_checks` runs 9 checks on the real cleaned data and window files to prove there is no leakage and that v1 is reproduced exactly.

Test counts come from `grep -c "def test_"` per file.

---

## 1. `tests/test_live.py` (52 tests)

**Test harness:**
- `FAKE_NOW = 2026-11-13 12:20`, `FAKE_KEY = "test-key-not-real"`.
- `setUpModule` patches `socket.connect` so that only loopback is allowed, makes `download_pm25.time.sleep` instant, and sets the fake key.
- `FakeResponse` stands in for `requests.Response`.
- `FakeAPI` routes URLs to `tests/fixtures/*.json`, records calls, and allows per-URL overrides (errors, HTTP codes).
- `fake_api(**override)` returns the FakeAPI and a `mock.patch("requests.get", ...)`.

| Class / test | Checks | Why it matters |
|---|---|---|
| **TestGeocode** | | step 1 |
| `test_several_matches_give_pick_list_fields` | Toronto gives several places with name, region, country, lat, lon, label | the app's pick list needs these |
| `test_single_match` | Jakarta gives one place | no needless pick list |
| `test_unknown_name` | clear "No place called" error | the user knows what went wrong |
| `test_too_short` | < 2 letters refused | avoids junk queries |
| `test_offline` | connection error gives a message mentioning the CSV upload | graceful offline behaviour |
| **TestSensors** | | step 2 |
| `test_keeps_recent_pm25_sensors_nearest_first` | stale and undated sensors dropped; nearest first | live mode must use recent local data |
| `test_limit` | at most `limit` sensors | bounded downloads |
| `test_none_recent` | clear error when no recent sensor exists | |
| `test_missing_key` | clear "No OpenAQ API key" | the most common user error |
| `test_bad_key` | 401/403 gives "rejected the API key" | |
| `test_server_down_after_retries` | 503 is retried (by `download_pm25._get`) and then reported | the retry logic is shared with the downloader |
| **TestFetchHours** | | step 3 |
| `test_average_across_sensors_by_timestamp` | values averaged per timestamp | same rule as `download_pm25` |
| `test_one_failing_sensor_is_skipped` | others still used | robustness |
| `test_all_failing` | clear error | |
| **TestWeather** | | step 4 |
| `test_request_and_columns` | request parameters and the 6 columns match the training weather | same inputs as training |
| `test_http_error` | the HTTP reason is shown | |
| `test_offline` | clear error | |
| **TestBuildWindow** | (loads one demo checkpoint once) | step 5 |
| `test_window_shape_and_quality` | X shape (1, 72, 12), end time, quality numbers | correct input to the model |
| `test_same_cleaning_as_clean_py` | out-of-range values removed and interpolated as in clean.py | train/serve consistency |
| `test_refuses_stale_data` | last reading 8.3 h old is refused, with a CSV hint | no forecasts from stale data |
| `test_refuses_unfixable_gap` | a gap > 3 h is refused | no invented data |
| `test_refuses_missing_weather` | missing weather is refused | |
| **TestPredictCity** | | step 6 |
| `test_full_pipeline_raw_band` | 3-seed ensemble, 24 sorted hours, raw band, no calibration | the end-to-end contract |
| `test_ambiguous_name_asks_for_pick` | `AmbiguousPlace` with candidates | |
| `test_lat_lon` | coordinates work instead of a name | |
| `test_no_input` | neither name nor coordinates gives a clear error | |
| **TestClipAtZero** | | |
| `test_clip_quantiles` | negatives become 0, order kept | PM2.5 cannot be negative |
| `test_forecast_and_alerts_use_clipped_values` | forecast, `make_alert` and `onset_warnings` all see clipped values | one consistent number everywhere |
| **TestSaveAndCheck** | (temporary folder; `write_record` gives q50 = 30, band 26..34) | `--save` / `--check` |
| `test_save_writes_forecast_json` | all fields in `<city>_<time>.json` | later checking needs them |
| `test_check_scores_against_measured_hours` | MAE, persistence MAE and coverage equal an independent computation (`measured_after`) | the check is correct |
| `test_check_refuses_before_24h_passed` | too early is refused | no scoring of the future |
| `test_check_refuses_when_too_many_hours_missing` | fewer than 18 measured hours is refused | fair score |
| `test_check_refuses_when_sensor_has_no_data` | | |
| `test_check_bad_files` | missing or malformed file gives a clear error | |
| `test_cli_save_then_check` | command line saves, checks, and refuses a too-early check | CLI works |
| **TestOnset** | | |
| `test_cautious_rule_on_q90` | warns when q90 reaches a threshold not yet exceeded; "already above" case | the single onset rule |
| **TestDemoModel** | | demo model choice |
| `test_reads_v1_1_decision_and_demo_entry` | `DECISION_FILE` is `headline_decision_v1_1.txt`; spec = the LSTM variant, seeds [42, 43, 44] | the app shows the right model |
| `test_refuses_a_demo_model_that_is_not_the_headline_variant` | a CNN `demo` entry raises "not the unshrunk headline" | no silent model swap |
| `test_headline_without_shrinkage_is_used_directly` | a decision file without shrink needs no config | general rule |
| `test_coverage_is_read_from_the_report_not_typed` | coverage read from FINAL_RESULTS_v1_1.md rounds to 75; None for a missing file | the page never shows a typed-in number |
| **TestBandText** | | EPA text |
| `test_an_entry_for_every_band` | one BAND_TEXT and BAND_STYLE entry per `alerts.BANDS` band | no missing band |
| `test_every_string_is_the_exact_quoted_text` | every meaning, advice and sensitive-group string equals `EXPECTED_MEANING` / `EXPECTED_ADVICE` / `EXPECTED_SENSITIVE`, and the 3 URLs | no accidental rewording of health advice |
| `test_band_for_a_peak_value_matches_alerts` | `band_of` equals `alerts.categorize` at every boundary and on random values | one source of truth for the limits |
| **TestDashboard** | (Streamlit `AppTest`, no network) | |
| `test_sample_mode_still_works_offline` | every sample city, demo ensemble, all six sections, with the network blocked | the offline demo always works |
| `test_sample_mode_clips_at_zero` | negative predictions are clipped; the headline band comes from the clipped median | |
| `test_headline_band_is_the_band_of_the_peak_median` | peak 60 gives "Unhealthy", the quoted meaning and advice, and an onset warning at 55.5 | the card shows the right band |
| `test_notes_and_coverage_from_the_report` | section 5 coverage note and section 6 notes present | honest notes |
| `test_sample_mode_uses_cautious_rule_and_raw_band` | `alerts.onset_warnings` used; no calibration | the evaluated rule only |
| `test_upload_requires_coordinates` | no silent 0,0; a warning and no forecast | wrong coordinates would corrupt solar-time and season inputs |
| `test_upload_forecasts_after_coordinates_entered` | works once lat/lon are entered | |
| `test_live_mode_with_fake_api` | pick list, forecast, notes, data quality | live page end-to-end |
| `test_live_mode_offline_shows_clear_message` | clear error, no crash | |

**Fixtures (`tests/fixtures/`):**
- `make_fake_responses.py` writes `geocode_toronto.json` (3 matches), `geocode_jakarta.json` (1 match) and `geocode_empty.json`.
- `locations.json`: 2 recent locations, 1 stale, 1 without dates.
- `sensor_1001/1002_hours.json`: the 96 h before "now".
- `sensor_100X_hours_after.json`: the 24 forecast hours, for `--check`.
- `weather.json`: `past_days=4` + 1 forecast day.
- Everything is built around `NOW = 2026-11-13 12:20`.

---

## 2. `tests/test_v1_1.py` (33 tests)

Synthetic data in temporary folders. One test reads a shipped checkpoint if present.

| Class / test | Checks | Why |
|---|---|---|
| **TestScaleFloor** | | |
| `test_pm_std_is_raw_std_of_input_hours` | pm_std = population std of the 72 h; last_pm = last value | the v1.1 window statistic |
| `test_floor_3_bit_exact_with_v1_formula` | `max(pm_std, 3.0)` == v1's `max(std_float64, 3.0)` in float32, bit for bit | v1 reproduced exactly |
| `test_other_floors` | floors 1.5 and 5.0 give max(std, floor) | tuning works |
| `test_pm_scale_from_new_and_v1_files` | new files: max(pm_std, floor); v1 files exact for floor ≥ 3, refused below | no silent wrong numbers |
| `test_torch_floor_matches_numpy` | `pm_scale_t` == `scale_from_std` | training = evaluation |
| **TestTrainingSettings** | | |
| `test_defaults_come_from_config` | no flags gives config/v1 defaults and no name suffix | v1 names unchanged |
| `test_explicit_defaults_do_not_change_the_name` | passing a default explicitly gives the same checkpoint | no duplicates |
| `test_non_defaults_appear_in_the_name` | each override adds exactly its suffix | runs never overwrite each other |
| `test_names_stay_separable_by_posthoc` | `find_seeds(base)` does not pick up `<base>_fl5_s42` | ensembles use the right files |
| `test_invalid_settings_are_refused` | bad lr/dropout/hidden/wd, floor without window scaling | |
| `test_model_cfg_changes_architecture` | hidden/dropout overrides reach the model and `arch_cfg` | checkpoint rebuilds correctly |
| `test_v1_checkpoint_loads_with_floor_3` | old checkpoints without `scale_floor` load with 3.0 | backward compatibility |
| **TestTrainEndToEnd** | | |
| `test_settings_reach_optimizer_model_and_checkpoint` | one epoch with every v1.1 setting on 4 validation cities: optimiser, model, checkpoint and name agree | |
| `test_validation_metric_pools_all_windows` | the early-stopping metric = pinball over all validation windows pooled, for 2, 4 and 6 cities | protocol change log 2026-11-14 |
| `test_v1_window_files_refuse_small_floor_and_augment` | clear refusal | |
| **TestAugment** | | |
| `test_window_stays_consistent` | last_pm and pm_std scale with the same factor a ∈ [0.7, 1.4]; other features untouched | consistent targets |
| `test_noise_is_small_input_only_and_inputs_unchanged` | target not noisy; noise std ≈ 2% of pm_std; inputs not modified | |
| **TestConfigGroups** | | |
| `test_any_number_of_cities_and_unknown_names` | 4 validation + 3 test is fine; an unknown listed city is refused | v1.1 config |
| **TestDraw** | | |
| `test_draw_rule_pool_and_log` | pool = not excluded and ≥ 17000 rows; draw = `random.Random(2027).sample(sorted pool, 3)`; log saved | the draw is the stated rule |
| `test_refuses_second_run_unless_forced` | a second run refused; `--force` gives the same result and warns | no re-drawing |
| `test_too_small_pool` | clear error | |
| `test_v1_draw_reproduced` | the v1 settings give canberra, fairbanks | v1 draw verifiable |
| **TestShrink** | | |
| `test_fit_recovers_known_weight_and_clips` | known w recovered; clipped to [0, 1]; smoothing | the fit is correct |
| `test_apply` | w = 1 leaves the forecast unchanged; w = 0 gives persistence; clip at 0; sorted; works on q_seeds | |
| `test_with_shrink_checks_seeds_and_missing_weights` | refuses weights from other seeds; explains a missing file | |
| `test_modes` | off/on/both | |
| **TestSelectTuning** | | |
| `test_spec_has_seven_runs_per_architecture` | `tuning_runs.json`: 7 runs × 2, common v1 flags, seed 42 | |
| `test_nothing_adopted_keeps_base` | 1.25% better is not enough | the 2% rule |
| `test_exactly_two_percent_is_adopted` | MAE = 0.98 × base counts | boundary |
| `test_one_adopted_is_final_without_confirmation` | | |
| `test_two_values_of_one_setting_count_once` | floor 1.5 and 5 count as one setting | |
| `test_two_settings_need_confirmation_then_confirm` | combined kept only if it beats the best single run | |
| `test_select_tuning_never_opens_heldout` | the loader opens `valcity.npz` only and refuses a test city | no test leakage in tuning |

---

## 3. `tests/test_blend.py` (16 tests)

`FakeWorld` fakes window groups, checkpoints and the model, and records every `posthoc.load_group` call, so the tests can prove `heldout` is never opened.

| Class / test | Checks |
|---|---|
| **TestBlendQuantiles** | |
| `test_lies_between_its_two_inputs` | every blended quantile lies between A and B |
| `test_quantiles_stay_sorted_even_for_unsorted_inputs` | output sorted |
| `test_identical_inputs_give_identical_output` | A blended with A gives A |
| `test_shape_mismatch_refused` | ValueError |
| `test_weights_are_fixed_not_fitted` | `BLEND_WEIGHTS == (0.5, 0.5)` |
| `test_name_round_trip` | `blend_name` / `is_blend` / `blend_parts` |
| **TestBlendScript** | |
| `test_validation_output_never_opens_heldout` | default `--groups valcity` never loads heldout |
| `test_heldout_cannot_be_mixed_with_validation` | `[valcity, heldout]` and `[same_test, heldout]` refused |
| `test_blend_equals_average_of_the_two_ensembles` | the formula |
| `test_same_cache_format_as_ensemble` | other tools can read it |
| `test_find_seeds_of_a_blend_is_the_intersection` | an extra seed of one part is ignored |
| `test_bootstrap_reads_the_blend_and_valcity_scope_skips_heldout` | |
| `test_shrink_and_calibration_accept_the_blend` | |
| `test_blend_script_source_has_no_default_heldout` | source contains `default=["valcity"]` |
| **TestGroupsFlags** | |
| `test_check_groups_order_and_errors` | canonical order; unknown group refused |
| `test_bootstrap_scopes_without_heldout_never_open_it` | `scopes(["valcity"])` never calls `load_group("heldout")` |

**Why it matters:** these tests are the evidence that validation-only numbers (the decision) could be produced before any test-city number existed.

---

## 4. `tests/test_bootstrap_ci.py` (5 tests)

| Test | Checks |
|---|---|
| `test_constant_shift_is_exact` | model always exactly 1 better gives difference and both bounds −1 |
| `test_interval_covers_true_difference_and_is_reproducible` | noisy data with true +0.3: the interval contains it; same seed gives the same numbers |
| `test_resamples_whole_days_not_windows` | when all windows of a day share one difference, the interval is much wider than a window-level standard error |
| `test_stratified_by_city` | the city mix stays fixed (a city at 2 and a city at 0 always average to exactly 1) |
| `test_bad_input` | mismatched lengths or empty input raise ValueError |

---

## 5. The 9 sanity checks (`py -m src.sanity_checks`), in plain words

They run on the real `data/interim` and `data/processed` files. Held-out windows are never loaded (`group("heldout")` raises); check 1 reads only the city names of `heldout.npz`.

| # | In plain words | Failure it prevents |
|---|---|---|
| 1 | No training-group window (train, same_val, same_test) comes from a test or validation city; `valcity` holds only validation cities, `heldout` only test cities. | Training on the cities later reported as "unseen". |
| 2 | Re-fitting the scaler on the training slices gives exactly the saved scaler; the scaler saw only training cities and no row after each city's training slice; a deliberately leaky refit (adding valcity) differs, which proves the check is sensitive; the future scaler also equals a train-only refit. | Normalisation statistics leaking information from validation or test data. |
| 3 | For 30 random windows, X ends exactly at `end_time`, the 24 target hours are `end_time+1h..+24h`, and X, y and X_future equal values recomputed independently from `data/interim`. | Off-by-one errors: predicting the past, or training on shifted targets. |
| 4 | The saved `future_cols` equal `FUTURE_COLS` and contain no "pm"; changing a city's PM2.5 leaves `X_future` unchanged but changes X. | Future PM2.5 sneaking into the "weather" input. |
| 5 | For 10 random windows, `last_pm` and `pm_std` equal values recomputed from the 72 input hours only. | Window scaling using target-period information. |
| 6 | Every model/flag combination (cnn/lstm × residual × window-scale × future) gives (B, 24, 3) outputs and sorted µg/m³ quantiles; window-scale without residual is refused by `build_model` and by the CLI. | Shape bugs and crossing quantiles. |
| 6b | With the new flags off, the LSTM and CNN have the same parameter names, initial weights and outputs as re-implemented old code, for the same seed. | Silent changes to the baseline model. |
| 7 | The same seed gives the same first-batch loss twice, for cnn and lstm. | Non-reproducible training. |
| 8 | With floor 3.0, `pm_scale` of every train and valcity window equals the v1 formula bit for bit; a first-batch loss equals the v1 path; a trained window-scale checkpoint's prediction on 512 valcity windows is identical with v1 and v1.1 scaling. | The v1.1 change (raw `pm_std` + floor at use time) altering v1 results. |

The final line must read "9/9 checks passed". The exit code is 1 if any check fails.

---

## Glossary for this part
- **Unit test:** a small automatic check of one behaviour (`unittest`).
- **Mock / patch:** temporarily replacing a function, e.g. `requests.get`, with a fake.
- **Fixture:** saved input data for tests (`tests/fixtures/`).
- **AppTest:** Streamlit's tool to run a page without a browser.
- **Loopback:** a network connection to the same machine (127.0.0.1), which is allowed.
- **Sensitive check:** a check shown to fail on deliberately wrong input, which proves it can detect the problem.
- **Bit-exact:** identical down to every bit of the floating-point number.

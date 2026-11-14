# Code index (v1)

Written from the code at commit `f8757ae`. Every `.py` file under `src/` is listed with:
- one sentence on its purpose;
- each function and class, with signature, inputs, outputs and a plain description.

Private helpers (names starting with `_`) are included. Line counts are in [V1_FACTS.md](V1_FACTS.md).

Units:
- "µg/m³" means real PM2.5 concentration.
- "scaled" means after the global train-only scaler: (x − mean) / std.

Contents:
- [src/utils.py](#srcutilspy)
- Data: [download_pm25](#srcdownload_pm25py) · [download_weather](#srcdownload_weatherpy) · [clean](#srccleanpy) · [features](#srcfeaturespy) · [split](#srcsplitpy) · [windows](#srcwindowspy)
- Models and training: [models](#srcmodelspy) · [losses](#srclossespy) · [train](#srctrainpy) · [ckpt_name](#srcckpt_namepy) · [select_final](#srcselect_finalpy)
- Evaluation: [evaluate](#srcevaluatepy) · [baselines](#srcbaselinespy) · [sanity_checks](#srcsanity_checkspy)
- Post-hoc: [posthoc](#srcposthocpy) · [ensemble](#srcensemblepy) · [calibrate](#srccalibratepy) · [event_metrics](#srcevent_metricspy) · [compare_variants](#srccompare_variantspy) · [bootstrap_ci](#srcbootstrap_cipy) · [figures](#srcfigurespy) · [make_samples](#srcmake_samplespy)
- Alerts and apps: [alerts](#srcalertspy) · [forecast_weather](#srcforecast_weatherpy) · [live](#srclivepy) · [app/dashboard](#srcappdashboardpy)
- Tools: [tools/check_data](#srctoolscheck_datapy) · [tools/draw_test_cities](#srctoolsdraw_test_citiespy) · [tools/scan_cities](#srctoolsscan_citiespy)
- [Command-line options](#command-line-options)

---

## `src/__init__.py`, `src/app/__init__.py`, `src/tools/__init__.py`
Package markers. `src/tools/__init__.py` has a docstring only ("One-off helper scripts…"). There is no code in any of them.

## `src/utils.py`
Shared paths, config loading with a leakage guard, seeding and device choice.

**Constants:** `ROOT`, `RAW_PM25`, `RAW_WEATHER`, `INTERIM`, `PROCESSED`, `CHECKPOINTS`, `RESULTS`. These are `Path`s under the project root.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `validate_config(cfg)` | config dict | the same dict | Raises `ValueError` if a city is in both `held_out` and `val_cities`. |
| `load_config(path=None)` | optional path (default `ROOT/config.yaml`) | config dict | Reads the YAML file and validates it. |
| `set_seed(seed)` | int | None | Seeds Python `random`, NumPy and PyTorch (CPU and CUDA). |
| `get_device()` | none | `torch.device` | CUDA if available, otherwise CPU. |

## `src/download_pm25.py`
Downloads hourly PM2.5 per configured city from the OpenAQ v3 API to `data/raw/pm25/<city>.csv` (`datetime,pm25`, UTC). It averages the best sensors.

**Constants:**
- `BASE`: the OpenAQ v3 URL.
- `PM25_PARAMETER_ID = 2`.
- `MAX_SENSORS_PER_CITY = 3`: default number of candidate sensors.
- `KEEP_BEST = 4`.
- `CHUNK_MONTHS = 6`.
- `RETRIES = 6`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `_get(path, params, headers)` | API path, query dict, headers containing `X-API-Key` | parsed JSON | GET with up to 6 retries. Retries network errors, HTTP 408, 429 and 5xx, with waits growing from 5 s. Raises `RuntimeError` when it gives up and `HTTPError` on other 4xx codes. |
| `_utc(value)` | string or None | tz-aware `Timestamp` or None | Parses a timestamp as UTC; returns None if parsing fails. |
| `find_sensors(lat, lon, start, end, headers, limit=3)` | coordinates, ISO date range, headers, max count | list of `(sensor_id, location_name)` | Finds PM2.5 sensors within 25 km. Drops locations with no overlap with [start, end]. Sorts by days of overlap, longest first. |
| `_chunks(start, end)` | date range | list of `(from, to)` ISO strings | Splits the range into 6-month pieces. |
| `fetch_sensor_hours(sensor_id, start, end, headers)` | sensor id, range, headers | DataFrame `datetime,pm25` | Pages through `/sensors/{id}/hours` (1000 rows per page), chunk by chunk. Keeps non-null values. Raises if any chunk fails. |
| `main()` | none (reads `config.yaml` and `OPENAQ_API_KEY`) | writes CSVs | For each city not yet downloaded: finds up to `candidates` sensors, fetches them, keeps the `KEEP_BEST` sensors with the most rows, averages them by timestamp and saves. The number of sensors kept is printed only, not saved. |

## `src/download_weather.py`
Downloads hourly ERA5-based weather per city from the Open-Meteo archive API to `data/raw/weather/<city>.csv`.

**Constants:**
- `URL`.
- `VARS`: temperature_2m, relative_humidity_2m, wind_speed_10m, wind_direction_10m, surface_pressure, precipitation.
- `RETRIES = 6`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `fetch_city(city, cfg)` | city dict (`name, lat, lon`), config | DataFrame `datetime + VARS` | One archive request for the configured date range (timezone GMT). Retries network errors, 408, 429 and 5xx. |
| `main()` | none | writes CSVs | Downloads every city that has no file yet, pausing 3 s between cities, and lists the cities that failed. |

## `src/clean.py`
Merges weather and PM2.5 per city, removes faulty PM2.5 and interpolates short gaps. Writes `data/interim/<city>.csv`.

**Constant:** `WEATHER_COLS` (the six weather variables).

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `_read_hourly(path, value_cols)` | CSV path or buffer, column list | DataFrame indexed by naive-UTC hour | Parses `datetime` as UTC, removes the timezone, sorts, and resamples to 1 h (mean). |
| `clean_pm25(s, cfg)` | PM2.5 Series; the `cleaning` config block | cleaned Series | Sets values outside [min_pm25, max_pm25] to NaN. Sets runs of identical values lasting ≥ `flatline_hours` to NaN. |
| `fill_short_gaps(df, max_gap)` | DataFrame, int hours | DataFrame | For each column, linearly interpolates only interior NaN runs of length ≤ `max_gap`. Longer gaps stay NaN. |
| `clean_city(name, cfg)` | city name, config | hourly DataFrame (weather + pm25) | Left-joins PM2.5 onto the weather time axis, cleans PM2.5, then fills short gaps in every column. |
| `main()` | none | writes interim CSVs | Cleans each city and prints hours and % PM2.5 missing after cleaning. The percentage is not saved. |

## `src/features.py`
Defines the exact model input columns and the feature operations: drop, de-mean, per-window PM2.5 statistics, future-weather block, and time and wind features.

**Constants:**
- `FEATURE_COLS`: 12 input columns, `pm25` first.
- `TARGET_INDEX = 0`.
- `DROP_GROUPS`: month, pressure, temperature, humidity, hour.
- `DEMEAN_GROUPS`: pressure, temperature, humidity.
- `PM_SCALE_FLOOR = 3.0`.
- `FUTURE_ABS`, `FUTURE_DELTA`, `FUTURE_TIME`.
- `FUTURE_COLS`: 9 columns. An assert checks that no PM column is among them.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `drop_features(X, groups)` | scaled array (..., 12), list of group names | copy of X | Sets the columns of the named groups to 0 (ablation). |
| `demean_features(X, groups)` | scaled windows (N, T, F), list of groups | copy of X | Subtracts each listed feature's own mean over the time axis of each window. |
| `window_pm_stats(pm_past)` | raw PM2.5 of the input hours (..., 72) | `(last_pm, pm_scale)` float32 | `last_pm` = the last input value. `pm_scale` = max(population std of the 72 values, 3.0). Uses only past hours. |
| `future_block(feat_arrays, t_pos, out_len)` | dict column → 1-D array; index of the last input hour per window; 24 | (N, 24, 9) float32, unscaled | For lead hours 1..24, takes wind speed, precipitation and wind direction sin/cos as absolute values. Takes humidity, temperature and pressure as changes from hour t. Adds the hour sin/cos. |
| `add_features(df, lat=0, lon=0)` | hourly DataFrame (UTC index), coordinates | DataFrame with 6 new columns | Adds wind-direction sin/cos. Adds hour sin/cos in local **solar** time (UTC + lon/15). Adds month sin/cos as a hemisphere-adjusted season (shifted 6 months when lat < 0). |

## `src/split.py`
Leave-city-out split into the five window groups.

**Constant:** `GROUPS = ["train", "same_val", "same_test", "valcity", "heldout"]`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `split_cities(frames, cfg)` | dict city → time-indexed DataFrame; config | dict group → dict city → DataFrame | `held_out` cities go to `heldout` and `val_cities` to `valcity`. Every other city is cut by time: first 70% to `train`, next 15% to `same_val`, last 15% to `same_test`. |

## `src/windows.py`
Fits the train-only scalers and builds the 72 h → 24 h sliding windows. Writes `data/processed/<group>.npz` and `scaler.json`.

**Constant:** `LEGACY_SETS` (old file names, used only for a warning).

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `fit_scaler(train_frames)` | dict city → training-slice DataFrame | dict `mean, std, columns, fit_rows` | Mean and std of each of the 12 features over the training slices only; std 0 is replaced by 1. Records the first and last timestamp used per city. |
| `apply_scaler(df, scaler)` | DataFrame, scaler | scaled DataFrame of `FEATURE_COLS` | (x − mean) / std. |
| `fit_future_scaler(train_future_blocks)` | list of (N, 24, 9) raw future blocks from training windows | dict `mean, std, columns` | Pooled mean and std per future column. |
| `apply_future_scaler(Xf_raw, fscaler)` | raw future block, scaler | scaled float32 block | (x − mean) / std. |
| `build_windows(feat_df, scaler, in_len, out_len, stride)` | one city slice with features; scaler; 72, 24, 3 | dict `X, y, last_pm, pm_scale, Xf_raw, end_time`, or None if the slice is too short | Builds every window starting at a multiple of `stride` (in hours). Drops any window with a NaN in X, y or the future block. y is scaled PM2.5 for hours t+1..t+24. |
| `latest_window(df, scaler, in_len, out_len=24, lat=0, lon=0, need_future=False)` | raw hourly DataFrame, scaler, sizes, coordinates, flag | dict `X (1,72,12), index, last_pm, pm_scale, X_future, future_mode` | The newest usable input window, used by the dashboard and live mode. With `need_future`, it uses the 24 weather rows after the last PM2.5 row ("forecast" mode). If those rows are missing, it steps back 24 h ("hindcast" mode). Raises `ValueError` if the 72 h are not complete. |
| `main()` | none | writes `.npz` files and `scaler.json` | Loads the interim files, adds features, splits, fits the scaler on `train`, builds the windows, fits the future scaler on the training windows, saves everything, and prints window counts and the median `pm_scale` per city. |

## `src/models.py`
The two quantile forecasters, the factory that builds them, unit conversion and the future-weather noise.

**Constants:** `DEC_HIDDEN = 64`, `MLP_WIDTH = 128`.

**`class LSTMForecaster(nn.Module)`**
- `__init__(n_features, hidden, layers, out_len, n_q, dropout=0.1, residual=False, window_scale=False, n_future=0)`
- Encoder: an LSTM (hidden 64, 2 layers in v1).
- Without future weather: a linear head maps the last hidden state to 24 × 3 outputs.
- With future weather: a 1-layer LSTM decoder reads the 24 future-weather steps, starting from the encoder's final (h, c), and a per-step linear head gives 3 quantiles.
- `forward(x, x_future=None)`: (B, 72, F) → (B, 24, 3). If `residual` is on and `window_scale` is off, it adds the last scaled PM2.5 value.

**`class CNNForecaster(nn.Module)`**
- `__init__` has the same arguments.
- `layers + 2` (= 4) blocks of Conv1d(kernel 3, dilation 1, 2, 4, 8, symmetric padding) → ReLU → Dropout, 64 channels.
- Features: the conv output at the last time step concatenated with its mean over time (128 values).
- Without future weather: a linear head gives 24 × 3. With it: an MLP over [features, flattened future block].
- `forward(x, x_future=None)`: (B, 24, 3). Residual is handled as in the LSTM.
- Receptive field of one output step: 31 h.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `build_model(name, n_features, cfg, residual=False, window_scale=False, n_future=0)` | `"lstm"` or `"cnn"`, sizes from `cfg["training"]`, flags | model | Raises if `window_scale` is set without `residual`, or the name is unknown. |
| `to_ugm3_quantiles(out, last_pm, pm_scale, scaler, window_scale)` | raw output (B, H, Q) tensor; (B,) tensors | (B, H, Q) µg/m³, sorted along Q | Window scale: last_pm + pm_scale · out. Otherwise: inverse global scaler. Sorting stops the quantiles from crossing. |
| `training_target(y_scaled, last_pm, pm_scale, scaler, window_scale)` | scaled target, per-window statistics | target in the network's own units | Window scale: (y_raw − last_pm) / pm_scale. Otherwise y unchanged. |
| `future_noise_std(out_len, noise)` | 24, factor | (24,) array | Std grows linearly with lead hour: `noise · h / 24`. |
| `add_future_noise_torch(xf, noise)` | scaled future tensor, factor | tensor | Training only: Gaussian noise with that std profile (global torch RNG). |
| `add_future_noise_numpy(xf, noise, seed=123)` | scaled future array, factor, seed | array | Evaluation: the same noise with a fixed seed. |

Parameter counts (12 inputs, v1 config):
- CNN 48,712; LSTM 57,928.
- With future weather: CNN 92,872; LSTM 72,643.

## `src/losses.py`
Quantile (pinball) loss.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `pinball_loss(pred, target, quantiles)` | (B, H, Q) predictions, (B, H) target, list of q | scalar tensor | Mean of max(q·e, (q−1)·e) with e = target − pred. |

## `src/train.py`
Trains one quantile forecaster with early stopping on the validation cities. It saves the best checkpoint and a per-epoch CSV log.

**Constants:**
- `DEFAULT_FUTURE_NOISE = 0.25`.
- `FUTURE_LABEL`: the text stored in checkpoints that use future weather.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `build_parser()` | none | `ArgumentParser` | Defines the CLI (see [options](#train)). |
| `parse_args(argv=None)` | argument list | namespace | Parses the arguments and validates them: `--window-scale` needs `--residual`; noise ≥ 0; drop and demean group names are checked. Turns `drop` and `demean` into lists. |
| `make_tag(model, residual, window_scale, future, future_noise, drop, demean, seed)` | flags | string, e.g. `lstm_res_ws_dm-pressure-temperature-humidity_s42` | The file-name tag; every flag is visible in it. |
| `load_group(name, drop=(), demean=())` | group name, ablations | tuple of tensors `(X, y, last_pm, pm_scale, X_future)` | Loads `data/processed/<name>.npz` and applies drop and demean. Fills in defaults if a field is missing. |
| `group_cities(cfg)` | config | dict group → sorted city list | Reads city names from the window files. `heldout` is taken from config, so the held-out file is never opened. |
| `forward(model, X, Xf, use_future)` | model, inputs | output tensor | Calls the model with or without the future block. |
| `batch_loss(model, batch, ctx, device, train)` | model, batch tuple, context dict | scalar loss | Adds training noise to the future block when training. Builds the target in model units and returns the pinball loss. |
| `run_epoch(model, loader, ctx, device, optimizer=None)` | model, loader, context, optimiser | mean loss (float) | One pass over the data. When an optimiser is given it trains, with gradient clipping at 1.0. |
| `pinball_ugm3(model, loader, ctx, device)` | as above | mean pinball loss in µg/m³ | Converts outputs to µg/m³ first, so all variants are comparable. This is the early-stopping metric on valcity. |
| `prepare(args, cfg, device)` | args, config, device | context dict (scaler, flags, model, Adam optimiser, train / same_val / valcity loaders, sizes) | Everything needed to train. Also used by `sanity_checks`. |
| `first_batch_loss(argv)` | CLI argument list | float | Loss of the first training batch of a freshly seeded run, on CPU. Used by the determinism check. |
| `main(argv=None)` | CLI arguments | writes the checkpoint and log | Checks that no validation or test city is in `train.npz`, then trains up to `epochs`. Each epoch it logs train loss, same_val loss (model units and µg/m³), valcity µg/m³ and the selection metric. It saves the checkpoint whenever the selection metric improves by more than 1e-5, and stops after `patience` epochs without improvement. |

**Checkpoint contents:**
- model name, `state_dict`, `n_features`;
- the flags `residual`, `window_scale`, `future`, `n_future`, `future_noise`, `future_cols`, `future_label`, `drop`, `demean`;
- `seed`, `tag`, the full `scaler`;
- `arch_cfg` (training, window, quantiles);
- `selection`, `best`, `epoch`.

## `src/ckpt_name.py`
Prints the checkpoint path that a given `src.train` command would write, using train.py's own `parse_args` and `make_tag`. Nothing is loaded or trained.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `checkpoint_for(argv)` | train CLI argument list | `Path` | The seed defaults to `config.yaml`'s seed. When run as a script it prints the path for `sys.argv[1:]`. |

## `src/select_final.py`
The pre-registered rule that picks one variant per architecture from the phase-1 ladder (a < b < c), using validation cities only.

**Constants:**
- `RUNS_FILE` = `scripts/phase1_runs.json`.
- `MARGIN = 0.02`.
- `DECISION_NOISE = 0.25`.
- `RULE`: the rule as text.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `load_valcity(cfg)` | config | dict of arrays | Loads `valcity.npz` and asserts it holds only validation cities. |
| `score(ckpt, vc, noise)` | checkpoint path, valcity arrays, future noise | `(mae, mae_persistence, uses_future)` | MAE of q50 over all 24 h in µg/m³, and persistence MAE, on valcity. |
| `choose(ladder)` | list of dicts with `name` and `mae`, in order a, b, c | `(chosen_name, reasons)` | Moves to the next step only if its MAE ≤ 0.98 × the current choice's MAE. |
| `main()` | none | prints; writes `results/selection.json` | Scores the 6 phase-1 checkpoints. Future-weather variants are scored with noise 0.25, plus a perfect-weather score for information only. Applies the rule per architecture. |

## `src/evaluate.py`
Shared metric and prediction functions, plus a CLI that scores every checkpoint on every window group.

**Constants:**
- `TEST_SETS`: all five groups.
- `EVAL_NOISE_SEED = 123`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `load_scaler()` | none | dict | Reads `data/processed/scaler.json`. |
| `to_ugm3(x, scaler)` | scaled PM2.5 | µg/m³ | Inverse of the global scaler for PM2.5. |
| `compute_metrics(y_true, y_med, lo=None, hi=None, threshold=55.5)` | (N, H) arrays in µg/m³ | dict `mae, rmse, [coverage_80], precision, recall, f1, n` | Point errors, interval coverage, and hour-level exceedance precision, recall and F1 of the median at the threshold (sklearn). |
| `mae_by_horizon(y_true, y_med)` | (N, H) arrays | (H,) array | MAE per lead hour. |
| `prepare_inputs(model, X)` | loaded model, scaled windows | windows | Applies the drop and demean stored in the checkpoint. |
| `predict(model, X, device, batch=512, X_future=None, last_pm=None, pm_scale=None, scaler=None)` | model, inputs | (N, H, Q) µg/m³, sorted | Batched inference plus `to_ugm3_quantiles`. Raises if a future-weather model gets no `X_future`. |
| `load_checkpoint(path, cfg, device)` | `.pt` path, fallback config, device | `(model, variant_name)` | Rebuilds the model from the checkpoint's own flags and sizes. Attaches `drop, demean, future, future_label, scaler, seed`. The variant name is the tag without `_s<seed>`. |
| `main(argv=None)` | CLI | writes `results/deep_results[_fnoise<x>].csv` and `deep_mae_by_horizon[...].csv` | Evaluates every `checkpoints/*.pt` on each requested group and prints the means over seeds. |

## `src/baselines.py`
Persistence, same-hour-yesterday and ridge-regression baselines.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `persistence(X, out_len)` | scaled windows | (N, 24) scaled | Repeats the last observed PM2.5. |
| `same_hour_yesterday(X, out_len)` | scaled windows | (N, 24) scaled | The last 24 input hours (the value 24 h before each target hour). |
| `main()` | none | writes `results/baseline_results.csv` and `baseline_mae_by_horizon.csv` | Fits `Ridge(alpha=1)` on the flattened training windows and scores the three baselines on same_val, same_test, valcity and heldout. |

## `src/sanity_checks.py`
Eight leakage, alignment, shape and determinism checks. It recomputes quantities independently from `data/interim` and never loads the held-out windows. Exit code 1 if any check fails.

**Module-level state (built at import):**
- `CFG`, `HELD`, `VALC`, `SCALER`;
- `FRAMES`: the interim files with features added;
- `SPLITS`;
- `RESULTS`: a list of (name, passed).

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `check(name)` | check title | decorator | Wraps a check: records PASS or FAIL and prints the message or a traceback. |
| `group(g)` | group name | dict of arrays | Loads a window group (cached). Refuses `heldout`. |
| `sample_windows(n, seed)` | count, seed | list of `(group, index)` | Random windows from train, same_val, same_test and valcity. |
| `no_city_leak()` | none | message | **Check 1:** no validation or test city appears in train, same_val or same_test; valcity and heldout contain only their own cities. |
| `scaler_train_only()` | none | message | **Check 2:** the saved input and future scalers equal a refit on the training slices; the fit rows end before same_val; a leaky refit differs (sensitivity test). |
| `alignment()` | none | message | **Check 3:** for 30 random windows, X, y and X_future equal values recomputed from interim at the right timestamps. |
| `no_pm_in_future()` | none | message | **Check 4:** no future column is PM-derived; changing PM2.5 leaves X_future unchanged. |
| `pm_stats_past_only()` | none | message | **Check 5:** `last_pm` and `pm_scale` of 10 windows equal values recomputed from the 72 input hours. |
| `shapes()` | none | message | **Check 6:** all 12 valid model and flag combinations give (B, 24, 3) with sorted quantiles. The 4 window-scale-without-residual combinations are refused by the model and the CLI. The CLI refusal prints an argparse "usage … error" line to stderr, which is expected. |
| `unchanged_when_off()` | none | message | **Check 6b:** with the new flags off, the models equal re-implementations of the original LSTM and CNN (same weights and outputs). |
| `determinism()` | none | message | **Check 7:** the same seed gives the same first-batch loss twice (CNN and LSTM). |
| `main()` | none | exit code | Runs all checks and prints `n/8 checks passed`. |

## `src/posthoc.py`
Shared helpers for the post-hoc tools: loading, cached ensemble predictions, baselines and metrics. Read-only on checkpoints and data. Caches go in `results/predictions/`.

**Constants:**
- `GROUPS = ["same_test", "valcity", "heldout"]`.
- `GROUP_TITLES`.
- `PRED_DIR`.
- `REALISTIC_NOISE = 0.25`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `weather_label(n_future, noise)` | ints/floats | string | "no future weather", "PERFECT …" or "REALISTIC …". |
| `variant_name(model, variant)` | `"cnn"`, `"res_ws"` | `"cnn_res_ws"` | Joins model and suffix; also accepts a full name. |
| `parse_spec(spec)` | `"name@42,43"` | `(name, [42, 43])` or `(name, None)` | Parses a variant spec. |
| `find_seeds(name)` | variant name | sorted list of ints | Seeds for which `<name>_s<seed>.pt` exists (digits only after `_s`). |
| `ckpt_path(name, seed)` | name, seed | `Path` | The checkpoint path. |
| `members_label(seeds)` | list | string | "ensemble of 3 seeds (42,43,44)" or "single seed (42)". |
| `scaler()` | none | dict | The global scaler, loaded once. |
| `to_ugm3(x)` | scaled PM2.5 | µg/m³ | Inverse scaling. |
| `load_group(group)` | group name | dict of arrays plus `y_ug`, `past_ug`, `mtime` | Loads the window file once and adds the truth and past PM2.5 in µg/m³. |
| `_predict_one(path, g, noise)` | checkpoint, group dict, noise | `((N, 24, 3) µg/m³, n_future)` | Predicts with one checkpoint on CPU; adds evaluation noise for future-weather models. |
| `checkpoint_uses_future(name, seed)` | name, seed | int | `n_future` stored in the checkpoint. |
| `get_predictions(name, seeds=None, noise=0.0, groups=GROUPS, verbose=True)` | variant, seeds (default: all found), noise | dict `name, seeds, key, noise, n_future, members, weather, groups{g: {q, q_seeds}}` | Per-seed forecasts, plus the ensemble = mean over seeds, re-sorted. Cached per group and invalidated when a checkpoint or window file changes (mtime). |
| `baseline_predictions(group, out_len=24)` | group | dict `persistence, same_hour_yesterday, ridge` → (N, 24) µg/m³ | Ridge is fitted on training windows only and cached against the train file's mtime. |
| `_ridge()` | none | fitted `Ridge` | Fitted once on `train.npz`. |
| `mae(y, p)` / `rmse(y, p)` | arrays | float | Point errors. |
| `skill(mae_model, mae_persist)` | floats | float | 1 − model / persistence; NaN if persistence is 0. |
| `coverage_width(y, lo, hi)` | arrays | `(coverage, mean_width)` | Interval coverage and width. |
| `onset_scores(y, last_pm, warn_max, thr)` | truth (N, 24), last_pm (N,), forecast max (N,), threshold | dict `windows_below_thr, events, warnings, tp, fp, fn, recall, precision, f1` | Scores only windows with last_pm < thr. An event is the true 24-h max ≥ thr; a warning is `warn_max` ≥ thr. |
| `fmt(x, nd=3)` | value | string | Table formatting; NaN becomes "n/a". |
| `write_markdown(df, path, title, notes=())` | DataFrame, path | writes a file | A plain markdown table with notes. |

## `src/ensemble.py`
Seed ensemble against single seeds (post-hoc).

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `main(argv=None)` | CLI | writes `results/ensemble_<key>.csv` | For same_test, valcity and heldout: each seed's MAE and coverage, the mean of the single-seed MAEs, and the ensemble MAE and coverage. **This also prints held-out numbers.** |

## `src/calibrate.py`
Conformalised quantile regression (CQR) of the 80% interval. One additive offset per lead hour, fitted on valcity only. For the final model the offsets did not transfer to the held-out cities, so the apps do not use them.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `fit_offsets(q, y, level=0.8, smooth=5)` | (N, H, 3) forecasts, (N, H) truth | dict `offsets` (smoothed), `offsets_raw`, `level`, `finite_sample_level`, `n_windows`, `smoothing` | Conformity score E = max(q10 − y, y − q90). Takes the ⌈(n+1)·0.8⌉/n quantile per hour, then a 5-point moving average. |
| `apply_calibration(q, offsets)` | forecasts, offsets list or dict | new array | q10 − c, q90 + c, q50 unchanged, with q10 ≤ q50 ≤ q90 enforced. |
| `calibration_path(name, noise=0.0)` | variant, noise | `Path` | `results/calibration_<name>[_fnoise<x>].json`. |
| `load_calibration(name, noise=0.0)` | variant, noise | dict or None | Reads the saved calibration. |
| `main(argv=None)` | CLI | writes the JSON and `calibration_report_<name>.csv` | Fits on valcity and reports coverage and width before and after for each group. |

## `src/event_metrics.py`
Onset-warning scores, lead-time blocks (hours 1–12 and 13–24) and per-city tables (post-hoc).

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `onset_rows(P, thresholds, groups=GROUPS, with_baselines=True, calibration=None)` | predictions dict, thresholds, optional calibration | DataFrame | Rules: 1 (q50 max), 2 (q90 max), 2c (calibrated q90 max, if a calibration is given), persistence, same-hour-yesterday. Scored with `onset_scores` for each group and threshold. |
| `lead_block_rows(P, groups=GROUPS)` | predictions | DataFrame | MAE for hours 1–12, hours 13–24 and all hours, for the model q50 and the three baselines. |
| `per_city_rows(P, groups=("valcity", "heldout"))` | predictions | DataFrame | Per city: number of windows, model MAE, bias (pred − truth), persistence MAE, skill. |
| `main(argv=None)` | CLI | writes `event_metrics_<key>.csv`, `lead_mae_<key>.csv`, `per_city_<key>.csv` | Uses the saved calibration only if it was fitted on the same seeds. |

## `src/compare_variants.py`
Builds the summary table of all variants and baselines × groups.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `variant_rows(P, groups, thr, level)` | predictions, groups, 55.5, 0.8 | list of dicts | MAE, RMSE, skill, raw and calibrated coverage and width, onset F1 for q50 and q90 at 55.5. It **re-fits** the CQR offsets on valcity for this exact setting. |
| `baseline_rows(groups, thr)` | groups, threshold | list of dicts | The same columns for the three baselines; NaN for interval columns. |
| `main(argv=None)` | CLI | writes `results/summary_table.csv` and `.md` | Future-weather variants are scored twice: perfect weather and noise 0.25. |

## `src/bootstrap_ci.py`
Day-block bootstrap interval of MAE(model) − MAE(persistence), from the cached ensemble predictions only (no retraining, no inference).

**Constants:**
- `N_BOOT = 2000`, `SEED = 123`, `LEVEL = 0.95`.
- `SEEDS = [42, 43, 44]`.
- `VARIANTS`: the headline LSTM b and CNN b ensembles.
- `SCOPES`: heldout overall, Canberra, Fairbanks, and valcity overall.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `day_block_bootstrap(err_model, err_ref, city, day, n_boot=2000, seed=123, level=0.95)` | per-window errors (N,) for model and reference; block labels city and day (N,) | dict `mean_diff, boot_mean, ci_low, ci_high, p_model_better, n_windows, n_days` | Groups windows into (city, day) blocks. In each resample it draws, within each city, that city's number of days with replacement, then takes the window-weighted mean difference. The interval is the percentile interval. Raises `ValueError` on empty input or mismatched lengths. |
| `load_cached_ensemble(name, group, seeds=SEEDS)` | variant, group | (N, 24, 3) µg/m³ | Reads `results/predictions/<name>_ens42-43-44_<group>.npz`. Stops if the file is missing or stale (checkpoint or window mtimes changed), or not aligned with the window file. |
| `run(n_boot=2000, seed=123)` | none | DataFrame | All 8 rows: 2 models × 4 scopes. Per window: the 24-h mean absolute error of q50 and of persistence (last observed value). A day is the UTC date of `end_time`. Adds MAEs and percentage columns. |
| `write_markdown(df, path)` | table, path | writes a file | `results/bootstrap_ci.md`. |
| `main(argv=None)` | CLI | writes `results/bootstrap_ci.csv` and `.md` | Options `--n-boot` (2000) and `--seed` (123). |

## `src/figures.py`
The report figures, at 200 dpi, using the Okabe-Ito palette.

**Constants:** `OKABE_ITO`, `BASE_STYLE`, `DPI = 200`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `settings(spec)` | variant spec | list of prediction dicts | Perfect weather, plus realistic weather if the variant uses future weather. |
| `short(P)` | predictions dict | string | Legend label. |
| `mae_by_horizon(all_sets, grp)` | all variants, group | path of `mae_by_horizon_<grp>.png` | MAE per lead hour for the models and the three baselines. |
| `per_city(main_sets)` | the first variant's sets | path of `per_city_mae.png` | Grouped bars: model against persistence for each validation and held-out city. |
| `example_forecast(P, thr, level, index=None)` | predictions, threshold, level, optional window index | `(path, city, t0)` | Among held-out windows whose true 24-h mean is ≥ thr, takes the one with the median 24-h mean. Plots the past 72 h, the truth, q50 and the calibrated band (the calibration is re-fitted on valcity). |
| `main(argv=None)` | CLI | writes 5 PNGs | All figures. |

## `src/make_samples.py`
Builds the offline demo CSVs in `data/sample/`: 14 days of history plus 24 weather-only rows.

**Constants:** `SAMPLE`, `HISTORY_H = 336`, `FUTURE_H = 24`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `build(city, in_len)` | city, 72 | `(DataFrame, forecast_time)` | Picks the latest hour T such that the 72 h up to T have no PM2.5 gap and 24 h of weather follow. Cuts the history and appends 24 rows with empty pm25. |
| `main(argv=None)` | CLI | writes `data/sample/<city>.csv` | Default cities: bangkok, lahore, santiago. |

## `src/alerts.py`
Turns forecasts into AQI health categories, advice, and the onset-warning rule.

**Constant:** `BANDS`, a list of `(upper limit in µg/m³, category, advice)`. These are the US EPA 2024 PM2.5 breakpoints (EPA fact sheet, February 2024, effective 6 May 2024). See [V1_FACTS.md §AQI bands](V1_FACTS.md#aqi-bands-in-srcalertspy).

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `categorize(pm25)` | float in µg/m³ | `(category, advice)` | The first band whose upper limit is ≥ the value. |
| `make_alert(median, upper, threshold=55.5)` | 24 hourly q50 values and 24 hourly q90 values in µg/m³ | dict `expected_category, worst_case_category, message` | Expected category = band of the **mean** q50. Worst case = band of the **max** q90. Adds a "possible high pollution around hour +k" note if the q90 max ≥ the threshold. |
| `onset_warnings(last_pm, upper, thresholds, median=None)` | last observed value, q90 series, thresholds, optional q50 | list of dicts `threshold, now, q90_max, warning, status` | Cautious rule: warn if PM2.5 is below the threshold now and the q90 reaches it. Reports the first hour it does. |

## `src/forecast_weather.py`
Next-24-h weather from the Open-Meteo **forecast** API, for the dashboard's "Fetch forecast weather" button.

| Item | Inputs | Output | What it does |
|---|---|---|---|
| `class ForecastUnavailable(Exception)` | none | none | Raised for any failure to get a usable forecast. |
| `parse_response(js, start, hours=24)` | API JSON, first hour, count | DataFrame (24 × `WEATHER_COLS`) | Reindexes to exactly the hours wanted; raises if any value is missing. |
| `fetch_forecast(lat, lon, start, hours=24, timeout=15)` | coordinates, first future hour (naive UTC) | DataFrame | One request with `start_hour`/`end_hour`, timezone GMT. |

## `src/live.py`
Live mode: a forecast for any city by name or coordinates. It uses the latest OpenAQ sensors and Open-Meteo weather, the same cleaning and window code as training, and the 3-seed headline ensemble with the **raw** (uncalibrated) band clipped at 0. It can also save a forecast and score it 24 h later.

**Constants:**
- URLs.
- `SEARCH_RADIUS_M = 25000`, `MAX_SENSORS = 4`, `MAX_AGE_HOURS = 6`, `HISTORY_HOURS = 96`, `TIMEOUT = 15`.
- `DECISION_FILE`, `LIVE_CHECKS`, `MIN_CHECK_HOURS = 18`, `ISO`.
- `NOTE_*`, `CSV_HINT`.

| Item | Inputs | Output | What it does |
|---|---|---|---|
| `class LiveError(Exception)` | message | none | A user-facing error, shown as-is. |
| `class AmbiguousPlace(LiveError)` | `query, candidates` | none | Several geocoding matches; carries `.candidates`. |
| `_now(now=None)` | optional time | naive-UTC `Timestamp` | The current time, or a fixed time for tests. |
| `_openaq_headers(key=None)` | optional key | headers dict | Uses `OPENAQ_API_KEY` if no key is given; raises `LiveError` if there is none. |
| `_openaq_http_error(e)` | `HTTPError` | `LiveError` | Clear message for 401 and 403, generic message otherwise. |
| `haversine_km(lat1, lon1, lat2, lon2)` | coordinates | float km | Great-circle distance. |
| `geocode(name, count=5)` | place name | list of dicts `name, country, region, lat, lon, population, label` | Open-Meteo geocoding. Raises on a name shorter than 2 characters, no match, or a network error. |
| `find_recent_sensors(lat, lon, key=None, now=None, max_age_hours=6, limit=4)` | coordinates | list of dicts `sensor_id, location, distance_km, last_utc` | PM2.5 sensors within 25 km that reported within 6 h, nearest first. |
| `fetch_last_hours(sensor_ids, hours=96, key=None, now=None)` | sensor ids | `(DataFrame datetime,pm25, info)` | The last 96 h, averaged across sensors by timestamp. |
| `fetch_hours_between(sensor_ids, start, end, key=None, what=None)` | ids, naive-UTC range | `(DataFrame, {rows_per_sensor, failed})` | Uses `download_pm25.fetch_sensor_hours`. A failing sensor is skipped; raises if all fail. |
| `fetch_recent_weather(lat, lon, past_days=4)` | coordinates | DataFrame `datetime + VARS` | Open-Meteo forecast API including the past 4 days. |
| `_hourly(df, cols)` | DataFrame, columns | hourly DataFrame | Runs `clean._read_hourly` on an in-memory CSV. |
| `_longest_run(mask)` | boolean Series | int | Longest run of True. |
| `build_window(pm, wx, model, cfg=None, lat=0, lon=0, now=None)` | PM2.5 and weather frames, loaded model | dict `X, last_pm, pm_scale, index, past_pm, interpolated, quality{…}` | The same cleaning as `clean.py`, then `latest_window` for the 72 h ending at the newest usable PM2.5 hour, then `prepare_inputs`. Refuses data older than 6 h, unfillable gaps or missing weather. |
| `headline_models()` | none | dict `variant, seeds, models` | Reads the variant and seeds from `results/headline_decision.txt` with a regex and loads the 3 checkpoints once. Refuses future-weather models. |
| `clip_quantiles(q)` | array | array | max(q, 0). |
| `forecast_from_data(pm, wx, lat, lon, place=None, sensors=None, fetch_info=None, now=None)` | already-fetched data | result dict `place, times_utc, q10, q50, q90, q_seeds, past_pm, interpolated, last_pm, quality, sensors, fetch_info, model, band, notes` | Ensemble mean over seeds, sorted, then clipped. |
| `predict_city(name=None, lat=None, lon=None, pick=None, key=None, now=None)` | name or coordinates | result dict | The full pipeline. Raises `AmbiguousPlace` if several places match and no `pick` is given. |
| `_slug(text)` | string | string | Safe file-name slug. |
| `forecast_record(res, now=None)` | result dict | JSON-ready dict | Everything `--check` needs later. |
| `save_forecast(res, out_dir=None, now=None)` | result | `Path` | Writes `results/live_checks/<city>_<UTC time>.json`. |
| `load_record(path)` | path | `(rec, times, q, sensor_ids, last_obs)` | Validates a saved forecast. |
| `check_forecast(path, key=None, now=None, min_hours=18, cfg=None)` | saved file | dict `record, table, n_hours, n_forecast, mae_q50, mae_persistence, coverage_80, fetch_info` | Re-fetches the same sensors for the forecast hours and applies range and flat-line rules (no interpolation). Needs at least 18 measured hours and the full 24 h to have passed. |
| `_print_check(path, key=None, min_hours=18)` | path | prints | CLI output for `--check`. |
| `main(argv=None)` | CLI | prints; may write JSON | Forecast, alert and onset warning; `--save`, `--check`. |

## `src/app/dashboard.py`
Streamlit app with three input modes: Sample file, Upload CSV and Live. Most of the file is top-level script code that runs on each Streamlit rerun.

Since 2026-11-14, every mode follows the same rules:
- it shows the **raw** q10–q90 band;
- it uses **one** onset rule, the evaluated cautious rule (`alerts.onset_warnings`);
- an uploaded CSV gets no default coordinates.

**Constants:** `ONSET_NOTE`, `COORDS_NOTE` (on-screen explanations).

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `onset_table(last_pm, q50, q90)` | last observed value, 24 hourly q50 values, 24 hourly q90 values | DataFrame with columns `threshold (µg/m³), now (µg/m³), q50 max, q90 max, onset warning` | Calls `alerts.onset_warnings` for each `config.yaml` onset threshold. `q50 max` is for information only and does not affect the warning. Used by every mode. |
| `get_model(ckpt_path)` | path | `(model, variant)` | `load_checkpoint`, cached per session. |
| `cached_geocode(name)` | name | list | `live.geocode`, cached for 10 min. |
| `cached_sensors(lat, lon, _key)` | coordinates, key | list | `live.find_recent_sensors`, cached for 10 min. |
| `cached_hours(sensor_ids, _key)` | tuple of ids, key | tuple | `live.fetch_last_hours`, cached for 10 min. |
| `cached_weather(lat, lon)` | coordinates | DataFrame | `live.fetch_recent_weather`, cached for 10 min. |
| `cached_headline_models()` | none | dict | `live.headline_models`, cached. |
| `live_step(label, fn, *args)` | label, function, arguments | result or None | Runs one step under a spinner and shows `st.error` on failure. |
| `render_live()` | none | draws the page | Search, pick, sensors, PM2.5, weather, model, forecast. Shows the chart with the **raw** band, the alert, `onset_table(...)` and the data-quality box. |

**Top-level flow (Sample and Upload modes):**
1. Choose a checkpoint and a file.
   - Sample cities take their coordinates from `config.yaml`.
   - Uploads (and unknown sample names) start with **empty** latitude and longitude fields. Until both are entered, the app shows `COORDS_NOTE` as a warning and makes no forecast.
2. `clean_pm25` and `fill_short_gaps`, then `latest_window`.
3. Optionally fetch forecast weather.
4. `predict`, then clip at 0. **No calibration is applied**; the caption shows `live.NOTE_INTERVAL`.
5. Chart, alert (worst case from the raw q90), `ONSET_NOTE` and `onset_table(...)`.

## `src/tools/check_data.py`
Prints a per-city summary of the raw files: PM2.5 rows, start and end date, median and max PM2.5, and weather rows. Top-level script; no functions, no options.

## `src/tools/draw_test_cities.py`
The seeded draw of the two test cities.

**Constants:**
- `ORIGINAL_SIX`;
- `MIN_ROWS = 17000`;
- `SEED = 2026`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `main()` | none | prints; **overwrites `docs/draw_log.txt`** | Pool = config cities outside the original six with at least 17,000 raw PM2.5 rows. Draw = `random.Random(2026).sample(sorted pool, 2)`. |

## `src/tools/scan_cities.py`
Estimates OpenAQ PM2.5 coverage for 37 candidate cities from three sample months.

**Constants:**
- `OUT` = `docs/scan_results.csv`.
- `START`, `END`.
- `SAMPLE_MONTHS`: Oct 2022, Jun 2023, Feb 2024.
- `TOTAL_HOURS = 2160`.
- `CANDIDATE_SENSORS = 5`, `KEEP_BEST = 4`.
- `CANDIDATES`.

| Function | Inputs | Output | What it does |
|---|---|---|---|
| `sensor_hours(sensor_id, headers)` | sensor id, headers | set of UTC-hour strings | Hours with a reading ≥ 0 in the sample months. Only the first 1000 results per month are read (no paging). |
| `scan_city(name, lat, lon, note, headers)` | city information | dict `city, lat, lon, sensors_found, sensors_with_data, est_coverage_pct, note` | Coverage = size of the union of the 4 best sensors' hour sets ÷ 2160. Hour strings in different formats are counted separately, which is why kathmandu shows **106.6%** in `scan_results.csv`. |
| `main()` | none | writes `docs/scan_results.csv` | Scans every candidate and saves after each city. |

---

## Command-line options

All commands run from the project root with `py -m <module>`.

### train
`py -m src.train`

| Option | Type / default | Meaning |
|---|---|---|
| `--model` | `lstm` \| `cnn`, default `lstm` | Architecture. |
| `--seed` | int, default `config.yaml` `seed` (42) | Random seed (`_s<N>` in the file name). |
| `--epochs` | int, default `training.epochs` (40) | Maximum number of epochs. |
| `--residual` | flag | Predict the change from the last observed PM2.5 (`_res`). |
| `--window-scale` | flag; needs `--residual` | Per-window target scaling (y − last_pm) / pm_scale (`_ws`). |
| `--future` | `none` \| `weather`, default `none` | Also feed the next 24 h of ERA5 weather (`_fut`). |
| `--future-noise` | float ≥ 0, default 0.25 | Training-only noise on the future block, std = noise·h/24. A value other than 0.25 gives the tag `_fut-n<x>`. |
| `--drop` | comma list from month, pressure, temperature, humidity, hour | Zero those features (`_no-…`). |
| `--demean` | comma list from pressure, temperature, humidity | Subtract the per-window mean (`_dm-…`). |

`py -m src.ckpt_name` takes the same options and prints the checkpoint path.

### evaluate
`py -m src.evaluate`

| Option | Default | Meaning |
|---|---|---|
| `--future-eval-noise` | 0.0 | Noise factor on future weather at test time (0 = perfect ERA5). Output files get the suffix `_fnoise<x>`. |
| `--sets` | `train,same_val,same_test,valcity,heldout` | Groups to evaluate. |

### live
`py -m src.live`

| Option | Default | Meaning |
|---|---|---|
| `name` (positional, optional) | none | City name, e.g. `Toronto`. |
| `--pick` | None | Which match to use if several places match (1 = first; the CLI uses 1 if none is given). |
| `--lat`, `--lon` | None | Coordinates instead of a name. |
| `--save` | off | Save the forecast to `results/live_checks/<city>_<time>.json`. |
| `--check JSON` | None | Score a saved forecast after its 24 h have passed. |
| `--min-hours` | 18 | For `--check`: measured hours needed out of 24. |

Needs `OPENAQ_API_KEY`.

### Tools
- `py -m src.tools.check_data`: no options.
- `py -m src.tools.draw_test_cities`: no options. Overwrites `docs/draw_log.txt`; it was meant to be run only once.
- `py -m src.tools.scan_cities`: no options. Needs `OPENAQ_API_KEY`; overwrites `docs/scan_results.csv`.

### Other modules with options (for completeness)

| Module | Options |
|---|---|
| `src.ensemble` | `--model {cnn,lstm}` (required), `--variant` (default ""), `--seeds N …` (required), `--future-eval-noise` (0.0) |
| `src.calibrate` | `--model` (required), `--variant`, `--seeds N …` (default: all found), `--future-eval-noise` |
| `src.event_metrics` | `--model` (required), `--variant`, `--seeds N …` (default: all found), `--future-eval-noise` |
| `src.compare_variants` | `--variants SPEC …` (required), `--groups` (default same_test valcity heldout), `--realistic-noise` (0.25) |
| `src.figures` | `--variants SPEC …` (required; the first is the main model), `--example-index` (None) |
| `src.bootstrap_ci` | `--n-boot` (2000), `--seed` (123) |
| `src.make_samples` | `--cities` (default bangkok lahore santiago) |
| `src.download_pm25`, `src.download_weather`, `src.clean`, `src.windows`, `src.baselines`, `src.select_final`, `src.sanity_checks` | no options |

### PowerShell run scripts
- `scripts/run_phase1.ps1`: `-Epochs N` (0 = config), `-DryRun`, `-Only run1,run2`, `-LogDir logs`.
- `scripts/run_phase2.ps1`: `-Epochs`, `-DryRun`, `-LogDir`, `-Seeds 43,44`, `-Selection results\selection.json`.

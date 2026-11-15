# 01 Data pipeline: download → clean → features → split → windows

Files covered: `src/utils.py`, `src/download_pm25.py`, `src/download_weather.py`, `src/clean.py`, `src/features.py`,
`src/split.py`, `src/windows.py`, plus `src/make_samples.py` (demo data) and the `data/` folders.
Related tools (`src/tools/check_data.py`, `scan_cities.py`, `draw_test_cities.py`) are in guide 03, section 13.

## 30-second explanation
Two downloaders fetch hourly PM2.5 (OpenAQ) and hourly weather (Open-Meteo ERA5 archive) for 26 cities from 2022-01-01 to 2024-12-31.
- `clean.py` joins them, removes impossible values and 24-hour flat lines, and fills only short gaps (≤ 3 h).
- `windows.py` adds time and wind features, splits cities into training / validation / test (training cities also split by time), and fits the scaler on training data only.
- It then cuts 72-hour-in / 24-hour-out windows every 3 hours and saves them as `.npz` arrays.
- Nothing about a window's future and nothing from validation or test cities is used to scale the inputs.

---

## `config.yaml` keys used by this part

| Key | Value | Used by |
|---|---|---|
| `seed` | 42 | `train.py` default seed |
| `dates.start`, `dates.end` | "2022-01-01", "2024-12-31" | both downloaders |
| `cities` (name, lat, lon, optional `candidates`) | 26 entries | downloaders, `clean`, `windows`, `split` (via `utils.city_groups`), `features.add_features` (lat/lon) |
| `held_out` | [almaty, chicago, houston] | `split`, `utils.validate_config` |
| `val_cities` | [bangkok, santiago, canberra, fairbanks] | `split`, `utils.validate_config` |
| `window.input_hours` | 72 | `windows` |
| `window.output_hours` | 24 | `windows` |
| `window.stride` | 3 | `windows` |
| `split.train`, `split.val` | 0.70, 0.15 (the rest, 0.15, is `same_test`) | `split` |
| `cleaning.min_pm25`, `max_pm25` | 0, 1000 | `clean.clean_pm25` |
| `cleaning.max_gap_hours` | 3 | `clean.fill_short_gaps` |
| `cleaning.flatline_hours` | 24 | `clean.clean_pm25` |

The `candidates` values are 20 for london and lahore, 10 for almaty, krakow, houston, sao_paulo and hanoi, and 5 for the other new cities. beijing, los_angeles, bangkok and santiago have none, so they use the default of 3.

---

## `src/utils.py`
**30 s:** shared paths (`ROOT`, `RAW_PM25`, `RAW_WEATHER`, `INTERIM`, `PROCESSED`, `CHECKPOINTS`, `RESULTS`), config loading with leak checks, and seeding. Every script imports it.

| Function | Signature → returns | What and why |
|---|---|---|
| `validate_config` | `(cfg) -> cfg` | Raises `ValueError` if a city is in both `held_out` and `val_cities`, or if a listed city is missing from `cities`. Why: either mistake would silently leak test data or drop a city. |
| `city_groups` | `(cfg) -> {"train", "validation", "test"}` | City lists by role. Training = every city not listed in either list. |
| `print_groups` | `(cfg) -> None` | Prints the three lists. Called at the start of evaluation and post-hoc runs. |
| `load_config` | `(path=None) -> dict` | Reads `config.yaml` with `yaml.safe_load` and validates it. |
| `set_seed` | `(seed) -> None` | Seeds Python `random`, NumPy, `torch.manual_seed` and `torch.cuda.manual_seed_all`. |
| `get_device` | `() -> torch.device` | CUDA if available, otherwise CPU. The results were produced on CPU (README). |

---

## `src/download_pm25.py`
**30 s:** for each city, finds OpenAQ v3 PM2.5 sensors within 25 km, downloads their hourly values in 6-month chunks, keeps the (up to) 4 sensors with the most rows, and averages them per timestamp into `data/raw/pm25/<city>.csv` (`datetime,pm25`, UTC). It needs `OPENAQ_API_KEY`.

Constants: `BASE = "https://api.openaq.org/v3"`, `PM25_PARAMETER_ID = 2`, `MAX_SENSORS_PER_CITY = 3` (the default number of candidates), `KEEP_BEST = 4`, `CHUNK_MONTHS = 6`, `RETRIES = 6`.

| Function | Signature → returns | What and why |
|---|---|---|
| `_get` | `(path, params, headers) -> dict` | GET with up to 6 tries. On a network exception it waits 5·(attempt+1) s; on HTTP 408, 429 or ≥ 500 it waits twice that. Other HTTP errors raise at once. After 6 failures it raises `RuntimeError`. Why: the API is flaky, and one failure should not lose a city. |
| `_utc` | `(value) -> Timestamp or None` | Parses a UTC time; returns `None` on failure. |
| `find_sensors` | `(lat, lon, start, end, headers, limit=3) -> [(sensor_id, location_name)]` | Calls `/locations` (radius 25000 m, PM2.5 only, limit 100) and ranks sensors by how many days of [start, end] their location covers. Locations with no overlap are skipped. Returns the top `limit`. |
| `_chunks` | `(start, end) -> [(from, to)]` | Splits the date range into 6-month pieces. |
| `fetch_sensor_hours` | `(sensor_id, start, end, headers) -> DataFrame[datetime, pm25]` | Pages through `/sensors/{id}/hours` (1000 per page, 0.3 s pause), dropping `None` values. Raises if any chunk fails. |
| `main` | `() -> None` | Requires the key (`SystemExit` otherwise). Skips cities whose file exists. If the sensor search fails, it prints a message and goes on to the next city. A failing sensor is reported and skipped. If no data is found, it prints advice. Otherwise it sorts frames by length, keeps 4, concatenates, and takes the `groupby(datetime).mean()`. |

**Failure handling:**
- **Retries:** network errors, rate limits and server errors are retried.
- **Skipping:** finished cities are skipped on re-run.
- **Partial sensors:** one bad sensor does not stop the city.
- **Manual fallback:** the docstring says you can drop in your own CSV.

**Note:** sensors are ranked by their location's date range when chosen, but the final 4 are chosen by actual row count. The kept sensors are not written to any file (`docs/V1_FACTS.md`, "Sensors kept per city: Not recorded").

---

## `src/download_weather.py`
**30 s:** downloads hourly ERA5-based weather from `https://archive-api.open-meteo.com/v1/archive` for each city and date range, with `timezone=GMT`, into `data/raw/weather/<city>.csv`.

`VARS = [temperature_2m, relative_humidity_2m, wind_speed_10m, wind_direction_10m, surface_pressure, precipitation]`, `RETRIES = 6`.

| Function | Signature → returns | What and why |
|---|---|---|
| `fetch_city` | `(city, cfg) -> DataFrame` | One request (timeout 120 s). It retries network errors and HTTP 408, 429 and ≥ 500, waiting 10·(attempt+1) s. It renames `time` to `datetime`. |
| `main` | `() -> None` | Skips existing files and sleeps 3 s between cities. Failed cities are listed at the end ("Run the script again"). |

---

## `src/clean.py`
**30 s:** per city, left-joins PM2.5 onto the hourly weather, sets impossible values and sensor flat lines to NaN, and interpolates only short gaps. Writes `data/interim/<city>.csv`.

`WEATHER_COLS` = the 6 weather variables above.

| Function | Signature → returns | What and why |
|---|---|---|
| `_read_hourly` | `(path, value_cols) -> DataFrame` | Reads a CSV, parses `datetime` as UTC, makes it timezone-naive, sorts, and resamples to 1 h with `.mean()`. Used again by `live.py`, so live data goes through exactly the same parsing. |
| `clean_pm25` | `(s, cfg) -> Series` | (1) Values < `min_pm25` (0) or > `max_pm25` (1000) become NaN. (2) Runs of identical consecutive values of length ≥ `flatline_hours` (24) become NaN. Why: a stuck sensor repeats one value. |
| `fill_short_gaps` | `(df, max_gap) -> DataFrame` | For every column, NaN runs of length ≤ `max_gap` (3) are filled by linear interpolation (`limit_area="inside"`, so not at the ends). Longer gaps stay NaN, and the windows that touch them are dropped later. |
| `clean_city` | `(name, cfg) -> DataFrame` | `weather.join(pm, how="left")`, then `clean_pm25`, then `fill_short_gaps`. The weather timeline defines the hours. |
| `main` | `() -> None` | Cleans every city; a missing raw file is reported and skipped. Prints the % of PM2.5 missing after cleaning. |

---

## `src/features.py`
**30 s:** defines the exact 12 model input columns (PM2.5 must be first), feature ablations (drop/demean), per-window PM2.5 statistics for window scaling, the future-weather block, and the cyclical time features.

**`FEATURE_COLS` (12, in this order):** `pm25, temperature_2m, relative_humidity_2m, wind_speed_10m, surface_pressure, precipitation, wind_dir_sin, wind_dir_cos, hour_sin, hour_cos, month_sin, month_cos`. `TARGET_INDEX = 0`.

Raw `wind_direction_10m` is not an input; only its sine and cosine are.

**Constants:**
- `DROP_GROUPS`: month, pressure, temperature, humidity, hour.
- `DEMEAN_GROUPS`: pressure, temperature, humidity.
- `PM_SCALE_FLOOR = 3.0`.
- `FUTURE_ABS = [wind_speed_10m, precipitation, wind_dir_sin, wind_dir_cos]`.
- `FUTURE_DELTA = [relative_humidity_2m, temperature_2m, surface_pressure]`, stored as the change from hour t, with a `d_` prefix.
- `FUTURE_TIME = [hour_sin, hour_cos]`.
- `FUTURE_COLS` has 9 names, and an `assert` checks that none contains "pm".

| Function | Signature → returns | What and why |
|---|---|---|
| `drop_features` | `(X, groups) -> X copy` | Sets the listed feature groups to 0 in scaled data (ablation). Not used by the final models. |
| `demean_features` | `(X, groups) -> X copy` | Subtracts each listed feature's mean over the window's time axis. The final models demean pressure, temperature and humidity. Why: absolute pressure depends on altitude, so a new city at another altitude would look out of range; the change within the window does not. **CHECK:** that reason is inferred and not written in the code. |
| `window_pm_std` | `(pm_past) -> (last_pm, pm_std)` float32 | Last input value, and the population std (ddof 0) of the 72 raw input hours. Uses the past only. |
| `scale_from_std` | `(pm_std, floor=3.0) -> pm_scale` | `max(pm_std, floor)` in float32. The docstring proves it is bit-exact with v1 for floor 3.0. |
| `window_pm_stats` | `(pm_past, floor=3.0) -> (last_pm, pm_scale)` | The v1 interface, kept for callers that want the floored scale. |
| `pm_scale_from` | `(arrays, floor=3.0) -> pm_scale` | For a loaded window file. New files: `max(pm_std, floor)`. Old v1 files (only `pm_scale`): exact for floor ≥ 3, and raises `ValueError` for a smaller floor. No PM fields at all: returns ones. |
| `future_block` | `(feat_arrays, t_pos, out_len) -> (N, out_len, 9)` | Unscaled future weather for lead hours 1..24: absolute values for `FUTURE_ABS` and `FUTURE_TIME`, and changes from hour t for `FUTURE_DELTA`. |
| `add_features` | `(df, lat=0.0, lon=0.0) -> df copy` | Adds `wind_dir_sin/cos` from degrees. Hour features use **local solar time** = UTC hour + lon/15. Month features use a **hemisphere-adjusted season**: month − 1, plus 6 when lat < 0, mod 12. Why: hour 12 is solar noon everywhere, and season 0 is mid-winter in both hemispheres. |

---

## `src/split.py`
**30 s:** puts every city's hourly frame into one of 5 groups. Test cities go entirely to `heldout` and validation cities to `valcity`. Every other city is cut by time: the first 70% to `train`, the next 15% to `same_val`, the last 15% to `same_test`. It is never random, so the future never leaks into the past.

`GROUPS = ["train", "same_val", "same_test", "valcity", "heldout"]`.

| Function | Signature → returns | What and why |
|---|---|---|
| `split_cities` | `(frames, cfg) -> {group: {city: DataFrame}}` | Calls `validate_config` first. Cut points: `i = int(n·0.70)`, `j = int(n·0.85)`. |

---

## `src/windows.py`
**30 s:** builds the training data.
- Adds features and splits.
- Fits the input scaler (mean/std per feature) on the `train` group only.
- Cuts sliding windows (72 in, 24 out, stride 3) per city slice, dropping any window with a NaN.
- Fits a second scaler for the future block on training windows only.
- Saves one compressed `.npz` per group plus `scaler.json`.
- `latest_window` builds one window from the end of a file, for the app and live mode.

`LEGACY_SETS = ["val", "test_seen", "val_unseen", "test_unseen"]`: old file names. It only warns if these are found.

| Function | Signature → returns | What and why |
|---|---|---|
| `fit_scaler` | `(train_frames) -> dict` | `mean`, `std` (pandas, ddof 1; any std of 0 is replaced by 1), `columns`, and `fit_rows` = first and last timestamp per training city. `sanity_checks` uses `fit_rows` to prove no later row was used. |
| `apply_scaler` | `(df, scaler) -> DataFrame` | (x − mean) / std on `FEATURE_COLS`. |
| `fit_future_scaler` | `(train_future_blocks) -> dict` | Mean/std of each of the 9 future columns over all training windows and lead hours (NumPy, ddof 0). |
| `apply_future_scaler` | `(Xf_raw, fscaler) -> float32` | Scales the future block. |
| `build_windows` | `(feat_df, scaler, in_len, out_len, stride) -> dict or None` | `asfreq("1h")`, then `sliding_window_view` for X (N, 72, 12) and y (N, 24) (scaled PM2.5), raw `last_pm` and `pm_std`, the unscaled future block, and `end_time` = timestamp of the last input hour. Keeps only windows with no NaN in X, y or the future block. Returns `None` if the slice is shorter than 96 h. |
| `latest_window` | `(df, scaler, in_len, out_len=24, lat=0, lon=0, need_future=False, floor=3.0) -> dict` | With `need_future=False` (what the app and live mode use), the window is the last 72 rows. With `True`, it ends at the last PM2.5 value: "forecast" mode if 24 future weather rows exist, otherwise "hindcast" mode, which steps back 24 h. Raises `ValueError` if the 72 hours are not all present. Returns `X` (1, 72, 12), `index`, `last_pm`, `pm_std`, `pm_scale` (with the model's floor), `X_future`, `future_mode`. |
| `main` | `() -> None` | Runs the whole build and prints the window count per group and the median `pm_std` per city. |

**Leakage rules enforced here (docstring):**
- Both scalers are fitted on the training slice only.
- `last_pm` and `pm_std` use only the window's own 72 input hours.
- `X_future` holds weather only.

---

## `src/make_samples.py`
**30 s:** cuts small offline demo files for the dashboard from `data/interim`. Each has 14 days (336 rows) of history plus 24 extra rows with weather only (`pm25` empty).

| Function | Signature → returns | What and why |
|---|---|---|
| `build` | `(city, in_len) -> (DataFrame, forecast time)` | Picks the latest hour T such that all 72 input hours up to T have PM2.5 and 24 weather hours follow. |
| `main` | `(argv=None)` | `--cities` (default bangkok lahore santiago). Writes `data/sample/<city>.csv`. |

**Note:**
- The docstring mentions a "Fetch forecast weather" button. The current dashboard has no such button and ignores the rows after the last PM2.5 value (`dashboard.py` line 395).
- The sample files were committed in the first commit `f8757ae` (v1 data).

---

## What is inside each `data/` folder

| Folder | Committed? | Content |
|---|---|---|
| `data/raw/pm25/` | only `.gitkeep` | `<city>.csv` with `datetime,pm25` (UTC, e.g. `2022-01-01 00:00:00+00:00,7.0`). Locally there are 30 files: 26 config cities plus `delhi`, `johannesburg`, `kathmandu`, `mexico_city` left over from earlier city lists. |
| `data/raw/weather/` | only `.gitkeep` | `<city>.csv` with `datetime` (e.g. `2022-01-01T00:00`) and the 6 weather columns. 30 files locally. |
| `data/interim/` | only `.gitkeep` | `<city>.csv` with `datetime`, the 6 weather columns and `pm25` (cleaned). 26 files locally, written 2026-11-14 19:51. |
| `data/processed/` | only `.gitkeep` | `train.npz`, `same_val.npz`, `same_test.npz`, `valcity.npz`, `heldout.npz`, `scaler.json` (written 2026-11-14 19:51). |
| `data/sample/` | yes | `bangkok.csv`, `lahore.csv`, `santiago.csv`: 360 rows each (336 history + 24 weather-only). Columns: `datetime, pm25` + 6 weather. |

### `.npz` arrays (read from the local files; heldout counts from FINAL_RESULTS_v1_1.md)

| Array | Shape | dtype | Meaning |
|---|---|---|---|
| `X` | (N, 72, 12) | float32 | scaled inputs, columns = `FEATURE_COLS` |
| `y` | (N, 24) | float32 | scaled PM2.5 of hours t+1..t+24 |
| `city` | (N,) | `<U14` (`<U9` in valcity) | city name per window |
| `end_time` | (N,) | datetime64[us] | UTC timestamp of the last input hour t |
| `last_pm` | (N,) | float32 | raw PM2.5 at hour t (µg/m³) |
| `pm_std` | (N,) | float32 | raw std of the 72 input hours (µg/m³) |
| `X_future` | (N, 24, 9) | float32 | scaled future weather (ERA5) for t+1..t+24 |
| `future_cols` | (9,) | `<U22` | names of the `X_future` columns |

| Group | N (windows) |
|---|---|
| train | 72,961 |
| same_val | 21,272 |
| same_test | 20,256 |
| valcity | 23,173 |
| heldout | 19,623 (almaty 6,040, chicago 7,278, houston 6,305) |

`scaler.json` has the keys `mean`, `std`, `columns`, `fit_rows` (per training city: first and last timestamp) and `future` (`mean`, `std`, `columns`). Example: the training mean of PM2.5 is 26.83 µg/m³ (local file).

---

## Glossary for this part
- **Sensor / location (OpenAQ):** a location is a station; it has one or more sensors, one per pollutant.
- **Chunk:** a 6-month piece of the download range.
- **Flat line:** 24 or more identical consecutive PM2.5 values, treated as a sensor fault.
- **Short gap:** a run of ≤ 3 missing hours, filled by linear interpolation.
- **Solar time:** UTC + longitude/15 hours, so noon is when the sun is highest.
- **Hemisphere-adjusted season:** months shifted by 6 in the southern hemisphere.
- **Scaler:** the per-feature mean and std from training data, used as (x − mean)/std.
- **`sliding_window_view`:** a NumPy function that makes overlapping windows without copying.
- **Hindcast mode:** using the file's own past weather as a "perfect forecast" (demo only).
- **Legacy files:** v1-era window files named `val`, `test_seen`, `val_unseen`, `test_unseen`.

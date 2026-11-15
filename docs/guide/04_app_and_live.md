# 04 The app and live mode

Files covered: `src/live.py`, `src/forecast_weather.py`, `src/app/dashboard.py`, `src/app/band_text.py` (and the parts of `src/alerts.py` they use).

## 30-second explanation
`live.py` turns a city name into a 24-hour forecast:
1. Geocode the name (Open-Meteo).
2. Find OpenAQ PM2.5 sensors within 25 km that reported in the last 6 hours.
3. Download their last 96 hours and average them.
4. Download recent weather (Open-Meteo forecast API with `past_days=4`).
5. Clean and window the data with **the same code as training**.
6. Run the 3-seed LSTM ensemble, average, sort and clip at 0.

The Streamlit dashboard shows that forecast, or one made from a sample or uploaded CSV, as six sections:
- an EPA-coloured headline card for the forecast peak;
- an hourly chart and band strip with a map;
- who is affected and what to do (exact EPA/AirNow quotes);
- how confident the forecast is;
- data sources and limits.

---

## 1. Which model the app shows (the demo model)
- `results/headline_decision_v1_1.txt` names the pre-registered **headline**: `lstm_res_ws_dm-pressure-temperature-humidity (3-seed ensemble, seeds 42 43 44) + shrinkage toward persistence`.
- The app shows the **same ensemble without shrinkage**, with the raw 80% band. Reason (protocol change log, 2026-11-15, deployment note): on the test cities the raw band covered 75% without shrinkage, against 53% with it (FINAL §2: 0.746 vs 0.527).
- `config.yaml demo`: `variant: lstm_res_ws_dm-pressure-temperature-humidity`, `seeds: [42, 43, 44]`, `shrink: false`, `band: raw`.
- `live.demo_model_spec()` reads the decision file with the regex `HEADLINE_RE`.
  - If the headline has no shrinkage, it is used directly.
  - Otherwise `config.yaml demo.variant` must equal the headline variant with `shrink` false, or it raises `LiveError`, instead of silently showing another model.
- No result file is changed by this choice. It is presentation only.

## 2. Clipping at 0
`live.clip_quantiles(q)` = `np.maximum(q, 0)`.
- It runs inside `ensemble_forecast`, so every mode, the band, the onset rule and the headline card use clipped values.
- Clipping is monotone, so q10 ≤ q50 ≤ q90 stays true.
- Tested by `TestClipAtZero` and `test_sample_mode_clips_at_zero`.

---

## 3. `src/live.py`

**Constants:**
- `GEOCODE_URL`, `FORECAST_URL`.
- `SEARCH_RADIUS_M = 25000`, `MAX_SENSORS = 4`, `MAX_AGE_HOURS = 6`, `HISTORY_HOURS = 96`, `TIMEOUT = 15`.
- `DECISION_FILE = results/headline_decision_v1_1.txt`, `FINAL_RESULTS_FILE = results/FINAL_RESULTS_v1_1.md`.
- `LIVE_CHECKS = results/live_checks`, `MIN_CHECK_HOURS = 18`.

**Notes shown to users:**
- `NOTE_UNSEEN`: names the test cities from `config.yaml`.
- `NOTE_INTERVAL`: "Interval is the raw model band (80% nominal); calibration did not transfer to unseen test cities."
- `NOTE_WEATHER`: forecast-model weather vs ERA5 in training.
- `NOTE_MODEL`: "This page shows the plain 3-seed LSTM ensemble; the pre-registered headline in the report adds shrinkage toward persistence."
- `CSV_HINT`: points the user to the Upload CSV mode.

| Function / class | Signature → returns | What and why |
|---|---|---|
| `LiveError` | exception | a problem the user can act on; its message is shown as-is |
| `AmbiguousPlace(query, candidates)` | `LiveError` | several geocoding matches; carries `candidates` for a pick list |
| `_now` | `(now=None) -> naive UTC Timestamp` | tests pass a fixed time |
| `_openaq_headers` | `(key=None)` | uses the key or `OPENAQ_API_KEY`; raises a clear "No OpenAQ API key..." error |
| `_openaq_http_error` | `(e) -> LiveError` | 401/403 → "rejected the API key"; other codes → request failed |
| `haversine_km` | `(lat1, lon1, lat2, lon2)` | great-circle distance (R = 6371 km) |
| `geocode` | `(name, count=5) -> [place dict]` | Open-Meteo geocoding; needs ≥ 2 letters; returns name, country, region, lat, lon, population, label; clear errors when offline, the answer is unreadable, or nothing is found |
| `find_recent_sensors` | `(lat, lon, key=None, now=None, max_age_hours=6, limit=4)` | OpenAQ `/locations` (radius 25 km, PM2.5, limit 1000) via `download_pm25._get` (same retries); keeps locations whose `datetimeLast` is ≤ 6 h old; sorts nearest first (ties: most recent); at most 4 |
| `fetch_last_hours` | `(sensor_ids, hours=96, key=None, now=None)` | last 96 h up to `now` floored to the hour |
| `fetch_hours_between` | `(sensor_ids, start, end, key=None, what=None)` | `download_pm25.fetch_sensor_hours` per sensor, concat, `groupby(datetime).mean()`, exactly like the downloader; failing sensors are skipped and reported |
| `fetch_recent_weather` | `(lat, lon, past_days=4)` | Open-Meteo forecast API, the same 6 variables, timezone GMT, `forecast_days=1` |
| `_hourly` | `(df, cols)` | passes data through `clean._read_hourly` (same parsing as training) |
| `_longest_run` | `(mask) -> int` | longest run of True, used in the error text |
| `build_window` | `(pm, wx, model, cfg=None, lat=0, lon=0, now=None) -> dict` | weather LEFT JOIN PM2.5, cut at the last complete hour, `clean_pm25` and `fill_short_gaps`. Refuses if the last usable PM2.5 hour is > 6 h old, or if the 72 h window still has missing PM2.5 or weather. Then `windows.latest_window(need_future=False, floor=model.scale_floor)` and `evaluate.prepare_inputs`. Returns X, last_pm, pm_scale, index, past_pm, interpolated mask, and quality (last reading, age, hours interpolated, hours removed, window start/end). |
| `HEADLINE_RE` | regex | parses "headline model: X (3-seed ensemble, seeds 42 43 44)..." |
| `demo_model_spec` | `(cfg=None, decision_file=None) -> (variant, seeds)` | section 1 |
| `raw_coverage_on_test_cities` | `(path=None, model_label="LSTM") -> float or None` | reads the "## 2. Test cities" table of FINAL_RESULTS_v1_1.md, row "LSTM", column "80% cov raw" → 0.746. Returns None if missing, so the page never shows a typed-in number. |
| `demo_models` (alias `headline_models`) | `() -> {variant, seeds, models}` | loads the 3 checkpoints once (cached in `_MODELS`); refuses future-weather models |
| `ensemble_forecast` | `(models, window_fn) -> (q (24,3), q_seeds (S,24,3), last window)` | each model builds its own window (own scaler and floor), predicts, then: mean → sort → clip at 0 |
| `clip_quantiles` | `(q)` | section 2 |
| `forecast_from_data` | `(pm, wx, lat, lon, place=None, sensors=None, fetch_info=None, now=None) -> dict` | steps 5 and 6 without network. Returns place, times_utc, q10/q50/q90, q_seeds, past_pm, interpolated, last_pm, quality, sensors, model label, band "raw q10-q90 (uncalibrated)", notes. |
| `predict_city` | `(name=None, lat=None, lon=None, pick=None, key=None, now=None)` | the full pipeline (steps 1–6); raises `AmbiguousPlace` if several places match and no `pick` is given |
| `_slug` | `(text)` | safe file name |
| `forecast_record` | `(res, now=None) -> dict` | JSON record: city, lat/lon, model, made_at, last observed, sensors, 24 forecast rows, notes |
| `save_forecast` | `(res, out_dir=None, now=None) -> Path` | `results/live_checks/<city>_<YYYYmmddTHHMMZ>.json` |
| `load_record` | `(path)` | validates a saved file |
| `check_forecast` | `(path, key=None, now=None, min_hours=18, cfg=None) -> dict` | after the 24 h: fetches what the **same sensors** measured, applies `clean_pm25` (no interpolation); refuses if too early or fewer than 18 measured hours; returns the per-hour table, MAE(q50), persistence MAE and 80% coverage |
| `_print_check` | `(path, key=None, min_hours=18)` | prints the check, and says "one city and 24 hours is a single anecdote" |
| `main` | `(argv)` | command line: `name`, `--pick`, `--lat`, `--lon`, `--save`, `--check JSON`, `--min-hours`. Prints sensors, last reading, the 24-row table, `alerts.make_alert` message, `alerts.onset_warnings`, notes. |

### How a city name becomes a forecast (one line per step)
1. `geocode("Toronto")` gives up to 5 places. The CLI uses the first, or `--pick N`; the app shows a select box.
2. `find_recent_sensors(lat, lon)` gives up to 4 PM2.5 sensors within 25 km that reported within 6 h.
3. `fetch_last_hours(ids)` gives 96 h of hourly PM2.5, averaged across sensors per timestamp.
4. `fetch_recent_weather(lat, lon)` gives the past 4 days of hourly weather.
5. `build_window(...)` applies the same cleaning, solar-time/season features, the checkpoint's scaler, demeaning, last_pm and pm_scale, giving X (1, 72, 12).
6. `ensemble_forecast(models, ...)` runs the 3 seeds, decodes to µg/m³, averages, sorts and clips at 0, giving 24 × (q10, q50, q90).

---

## 4. `src/forecast_weather.py`
**30 s:** fetches the next 24 h of weather from the Open-Meteo forecast API (same variables and units as training) and raises `ForecastUnavailable` on any problem. It was written for a "Fetch forecast weather" button used by future-weather models.

| Function / class | Signature → returns | What |
|---|---|---|
| `ForecastUnavailable` | exception | no usable forecast |
| `parse_response` | `(js, start, hours=24) -> DataFrame` | checks all `WEATHER_COLS` for every hour |
| `fetch_forecast` | `(lat, lon, start, hours=24, timeout=15)` | the request |

**Status:** a search of the repository (`grep forecast_weather`) finds no import of this module in `src/` or `tests/`. The final models do not use future weather and the current dashboard has no such button, so the module is unused in v1.1. `docs/ARCHITECTURE.md` still lists it.

---

## 5. `src/app/band_text.py`
**30 s:** presentation-only text for each EPA band. Every sentence is quoted **exactly** from EPA/AirNow, and `tests/test_live.py::TestBandText` checks every string.

**Where each string comes from:**

| Field | Source |
|---|---|
| `meaning` | AirNow, "AQI Basics", https://www.airnow.gov/aqi/aqi-basics/ |
| `advice` (list of (who, [sentences])) | EPA, "Air Quality Guide for Particle Pollution", February 2023 (EPA-452/F-23-002), https://www.airnow.gov/sites/default/files/2023-03/air-quality-guide-for-particle-pollution_0.pdf |
| `sensitive_groups` | the same 2023 guide: "Sensitive groups include people with heart or lung disease, older adults, children and teenagers" |
| µg/m³ band limits | **not here**; they stay in `src/alerts.py` (EPA fact sheet, February 2024, effective 6 May 2024): https://www.epa.gov/system/files/documents/2024-02/pm-naaqs-air-quality-index-fact-sheet.pdf |

`SOURCES_NOTE` = "The 2023 guide gives AQI ranges only; the µg/m³ limits come from the 2024 fact sheet."

**Objects:**
- **`BAND_TEXT`:** keyed by the EPA band names "Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy" and "Hazardous".
- **`BAND_STYLE`:** standard AQI colours and short labels: Good #00E400 "G", Moderate #FFFF00 "M", USG #FF7E00 "USG", Unhealthy #FF0000 "U", Very Unhealthy #8F3F97 "VU", Hazardous #7E0023 "H". The text colour is black or white for contrast, and the short label means a cell is never identified by colour alone.
- **`SOURCES`:** 3 (title, URL) pairs.

| Function | Signature → returns | What |
|---|---|---|
| `band_key` | `(category) -> key` | case-insensitive match. `alerts.py` writes "Unhealthy for sensitive groups" and "Very unhealthy" in lower case. |
| `band_of` | `(pm25) -> key` | `band_key(alerts.categorize(pm25)[0])`, so the band choice is always that of `alerts.py` |

---

## 6. `src/app/dashboard.py`
**30 s:** a Streamlit page with a sidebar radio "Input" offering three modes. All three use the demo ensemble and render the same six sections.

**Module-level set-up:**
- Reads `config.yaml`; sets `H = 24`, `CITY_COORDS` and `TEST_CITIES` (from `held_out`).
- Page title "PM2.5 Early Warning".
- Notes: `ONSET_NOTE`, `COORDS_NOTE`, `AQI_NOTE`, `FIRST_HOURS_NOTE`.
- `COVERAGE = live.raw_coverage_on_test_cities()`.

### The three modes
1. **Sample file** (offline):
   - choose `data/sample/<city>.csv`; lat/lon are pre-filled from `config.yaml`;
   - clean with `clean_pm25` + `fill_short_gaps`;
   - cut at the last PM2.5 value, since the model uses past weather only;
   - `sample_window(model)` = `latest_window(need_future=False, floor=model.scale_floor)` + `prepare_inputs`, then `live.ensemble_forecast`.
2. **Upload CSV** (offline):
   - same as Sample file, but latitude and longitude start **empty**;
   - until both are entered, `COORDS_NOTE` is shown and no forecast is made, because there is no silent 0,0 (lat/lon drive the solar-time and season features).
3. **Live: type a city:**
   - a text box and "Search" button, then a select box if several places match;
   - the API key comes from `OPENAQ_API_KEY` or a password field in the sidebar;
   - each step runs through `live_step`, which shows a clear error and stops instead of crashing;
   - API calls are cached 10 minutes (`st.cache_data(ttl=600)`); the models are cached as a resource.

### The six sections (`render_forecast(fc, mode, extra)`)
1. **"1. Next 24 hours"** (`headline_card`):
   - **Card:** a coloured card with the EPA band of the **peak of the median** (`band_of(max(q50))`), the quoted meaning, the peak value and time (hour +k), and the current value with its band.
   - **Summary line:** "Forecast peak band: **X** · peak … at hour +k · now …".
   - **Onset warnings:** an `st.warning` for each onset warning, the `ONSET_NOTE` caption, and the onset table (`onset_table`, which uses `alerts.onset_warnings`, the cautious rule on the raw q90; "q50 max" is shown for information only).
2. **"2. Hour by hour"** (`strip_and_map`):
   - **Toggle:** `st.toggle("Compare with persistence")`.
   - **Chart** (`forecast_chart`): EPA band zones as shaded backgrounds, the observed last 72 h (× marks interpolated hours), the raw 80% band, the median, the optional persistence line, and an EPA band legend outside the plot.
   - **Band strip:** a strip of 24 coloured cells labelled G/M/USG/U/VU/H, one per hour.
   - **Map:** `st.map` of the location.
3. **"3. Who is affected"** (expander, open): the band meaning and the sensitive groups.
4. **"4. What to do"** (expander, open): the quoted advice for the peak band, per group.
5. **"5. How confident is this"** (expander, closed):
   - **Width:** mean band width and the width at the peak hour.
   - **Wide-band note:** shown if the mean width > the mean median.
   - **Notes:** `FIRST_HOURS_NOTE` and `coverage_note()` ("On the three test cities, the raw 80% band covered 75% of observed values (nominal 80%)", with the number read from FINAL_RESULTS_v1_1.md); `NOTE_INTERVAL`.
6. **"6. About this forecast"** (expander, closed):
   - **Background:** data sources, the model and `NOTE_MODEL`.
   - **Limits:** PM2.5 only; forecast-model weather vs ERA5; only Almaty, Chicago or Houston are formally evaluated.
   - **Notices:** `AQI_NOTE`, SDG 3 / SDG 13, "Not medical advice", source links + `SOURCES_NOTE`.
   - **Mode-specific extra:** live mode shows data quality (sensors, distances, last report, interpolated/removed hours) and the forecast table; sample/upload mode shows the last 7 days of input data.

| Function | What |
|---|---|
| `cached_geocode`, `cached_sensors`, `cached_hours`, `cached_weather` | 10-minute caches of the live steps |
| `cached_demo_models` | `live.demo_models()` loaded once |
| `onset_table(last_pm, q50, q90)` | DataFrame + warnings from `alerts.onset_warnings` |
| `live_step(label, fn, *args)` | runs with a spinner; shows errors; returns None on failure |
| `coverage_note()` | section 5 sentence |
| `headline_card(fc)` | section 1; returns the band |
| `forecast_chart(fc, compare)` | matplotlib figure (section 2) |
| `strip_and_map(fc, mode)` | section 2 |
| `who_affected(band)`, `what_to_do(band)`, `how_confident(fc)`, `about(fc, extra)` | sections 3–6 |
| `render_forecast(fc, mode, extra)` | calls all six |
| `render_live()` | the live-mode page |
| `sample_window(model)`, `input_data()` | sample/upload helpers (defined at module level after the mode choice) |

**Unchanged rules (docstring):**
- every quantile is clipped at 0;
- the single onset rule is `alerts.onset_warnings`;
- the band limits come from `src/alerts.py`;
- the health text comes from `band_text.py`;
- calibration is never applied.

**Launch:**

```powershell
streamlit run src/app/dashboard.py
```

For live mode, set `$env:OPENAQ_API_KEY="your_key"` in the same window first.

---

## Glossary for this part
- **Geocoding:** turning a place name into latitude/longitude.
- **Location age:** the time since an OpenAQ location's `datetimeLast`.
- **Last complete hour:** `now` floored to the hour, minus 1 h.
- **Interpolated hour:** a missing PM2.5 hour filled because its gap was ≤ 3 h.
- **Demo model vs headline model:** see section 1.
- **`st.cache_data` / `st.cache_resource`:** Streamlit caches for data (copied) and objects such as models (shared).
- **Expander:** a collapsible section in Streamlit.
- **AppTest:** Streamlit's headless test runner (used in the tests).
- **Hindcast:** a forecast made for a past time using known later weather (demo only; not used by the v1.1 app).

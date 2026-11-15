"""Live mode: a 24-hour PM2.5 forecast for ANY city typed by name, from the latest real measurements.

Steps (one function each, so each can fail with its own clear message and be tested on its own):
  1. geocode(name)                    Open-Meteo geocoding -> up to 5 candidate places (the app shows a pick list)
  2. find_recent_sensors(lat, lon)    OpenAQ v3 /locations: PM2.5 sensors within 25 km that reported in the last 6 h
  3. fetch_last_hours(sensor_ids)     OpenAQ /sensors/{id}/hours, last 96 h, averaged across sensors by timestamp
  4. fetch_recent_weather(lat, lon)   Open-Meteo forecast API, past_days=4 (the PAST weather of the input window)
  5. build_window(...)                the SAME cleaning (src/clean.py) and feature/scaling code (src/windows.py)
                                      as training, for the last 72 complete hours; refuses if data are too old/gappy
  6. predict_city(...)                3-seed ensemble of the DEMO model (demo_model_spec)

Which model (v1.1): results/headline_decision_v1_1.txt names the pre-registered headline, the baseline LSTM
3-seed ensemble PLUS shrinkage toward persistence. The demo (dashboard + live mode) shows the same ensemble WITHOUT
shrinkage: config.yaml "demo" names it, and demo_model_spec() checks that it is the decision file's headline
variant (docs/V1_1_PROTOCOL.md change log 2026-11-15: its raw 80% band covered 75% on the test cities against 53%
with shrinkage). No result file is changed by this choice.

Why the band is NOT calibrated here: the conformal offsets in results/calibration_*.json were fitted on the
validation cities and did not improve coverage on the test cities (results/FINAL_RESULTS_v1_1.md). For a city
nobody has evaluated, the raw q10..q90 band is the more honest choice.

Why only past weather is needed: the final models (cnn_b / lstm_b) were trained without the future-weather
block. Their input is the past 72 h of PM2.5 + weather + time features only.

All quantiles are clipped at 0 ug/m3 (PM2.5 cannot be negative) before they are shown or used for the
alert level and the onset rule. Clipping keeps q10 <= q50 <= q90.

Command line (needs OPENAQ_API_KEY):
  py -m src.live Toronto                     forecast (or: --lat 43.7 --lon -79.4)
  py -m src.live Toronto --save              ... and save it to results/live_checks/<city>_<time>.json
  py -m src.live --check results/live_checks/<file>.json
                                             after the 24 h have passed: compare with what was measured
"""
import argparse
import io
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src import download_pm25
from src.clean import WEATHER_COLS, _read_hourly, clean_pm25, fill_short_gaps
from src.download_weather import VARS as WEATHER_VARS
from src.utils import CHECKPOINTS, RESULTS, load_config

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PM25_PARAMETER_ID = download_pm25.PM25_PARAMETER_ID
SEARCH_RADIUS_M = 25000
MAX_SENSORS = 4
MAX_AGE_HOURS = 6
HISTORY_HOURS = 96
TIMEOUT = 15
DECISION_FILE = RESULTS / "headline_decision_v1_1.txt"
FINAL_RESULTS_FILE = RESULTS / "FINAL_RESULTS_v1_1.md"
LIVE_CHECKS = RESULTS / "live_checks"
MIN_CHECK_HOURS = 18
ISO = "%Y-%m-%dT%H:%M:%SZ"

# The evaluated test cities come from config.yaml (v1: canberra, fairbanks; v1.1: the 3 drawn cities).
NOTE_UNSEEN = ("Unseen city, not formally evaluated; the evaluated unseen (test) cities are "
               + ", ".join(c.replace("_", " ").title() for c in (load_config().get("held_out") or [])) + ".")
NOTE_INTERVAL = "Interval is the raw model band (80% nominal); calibration did not transfer to unseen test cities."
NOTE_WEATHER = "weather = Open-Meteo forecast model; training used ERA5"
NOTE_MODEL = ("This page shows the plain 3-seed LSTM ensemble; the pre-registered headline in the report adds "
              "shrinkage toward persistence.")
CSV_HINT = ("You can still get a forecast with the 'Upload CSV' mode, using your own hourly data "
            "(columns datetime, pm25, " + ", ".join(WEATHER_COLS) + ").")


class LiveError(Exception):
    """A problem the user can understand and act on. The message is shown as-is in the app / CLI."""


class AmbiguousPlace(LiveError):
    """Several places match the name; `candidates` is the list from geocode() for a pick list."""

    def __init__(self, query, candidates):
        self.candidates = candidates
        super().__init__(f"{len(candidates)} places match '{query}': "
                         + "; ".join(f"{i + 1}. {c['label']}" for i, c in enumerate(candidates)))


def _now(now=None):
    """Current time as a naive UTC Timestamp (the convention of all project data). Tests pass a fixed `now`."""
    if now is None:
        return pd.Timestamp.now(tz="UTC").tz_localize(None)
    now = pd.Timestamp(now)
    return now.tz_convert("UTC").tz_localize(None) if now.tzinfo else now


def _openaq_headers(key=None):
    key = key or os.environ.get("OPENAQ_API_KEY")
    if not key:
        raise LiveError("No OpenAQ API key. In PowerShell run  $env:OPENAQ_API_KEY=\"your_key\"  and then start "
                        "the app/command again in the SAME window. " + CSV_HINT)
    return {"X-API-Key": key}


def _openaq_http_error(e):
    code = getattr(getattr(e, "response", None), "status_code", "?")
    if code in (401, 403):
        return LiveError(f"OpenAQ rejected the API key (HTTP {code}). Check OPENAQ_API_KEY.")
    return LiveError(f"OpenAQ request failed (HTTP {code}). " + CSV_HINT)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two latitude/longitude points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def geocode(name, count=5):
    """Up to `count` places named `name`: dicts with name, country, region, lat, lon, label.
    Open-Meteo orders results by relevance/population, so the first one is the usual meaning."""
    name = (name or "").strip()
    if len(name) < 2:
        raise LiveError("Type at least 2 letters of a city name.")
    try:
        r = requests.get(GEOCODE_URL, params={"name": name, "count": count, "language": "en", "format": "json"},
                         timeout=TIMEOUT)
        r.raise_for_status()
        js = r.json()
    except requests.exceptions.RequestException as e:
        raise LiveError(f"Could not reach the Open-Meteo geocoding service ({type(e).__name__}). "
                        "Check the internet connection. " + CSV_HINT) from e
    except ValueError as e:
        raise LiveError("The geocoding service sent an unreadable answer. Try again in a minute.") from e
    out = []
    for p in js.get("results") or []:
        if p.get("latitude") is None or p.get("longitude") is None:
            continue
        region, country = p.get("admin1") or "", p.get("country") or ""
        out.append({"name": p.get("name", name), "country": country, "region": region,
                    "lat": float(p["latitude"]), "lon": float(p["longitude"]), "population": p.get("population"),
                    "label": ", ".join(x for x in (p.get("name", name), region, country) if x)})
    if not out:
        raise LiveError(f"No place called '{name}' was found. Check the spelling or try the English name.")
    return out


def find_recent_sensors(lat, lon, key=None, now=None, max_age_hours=MAX_AGE_HOURS, limit=MAX_SENSORS):
    """PM2.5 sensors within 25 km whose location reported within `max_age_hours`, nearest first (ties: most
    recent first), at most `limit`. Uses download_pm25._get, so retries behave exactly like the downloader."""
    headers, now = _openaq_headers(key), _now(now)
    try:
        data = download_pm25._get("/locations", {"coordinates": f"{lat:.4f},{lon:.4f}", "radius": SEARCH_RADIUS_M,
                                                 "parameters_id": PM25_PARAMETER_ID, "limit": 1000}, headers)
    except requests.exceptions.HTTPError as e:
        raise _openaq_http_error(e) from e
    except Exception as e:
        raise LiveError(f"Could not reach OpenAQ ({e}). " + CSV_HINT) from e
    locations, found = data.get("results", []), []
    for loc in locations:
        last = download_pm25._utc((loc.get("datetimeLast") or {}).get("utc"))
        if last is None or pd.isna(last):
            continue
        last = last.tz_convert("UTC").tz_localize(None)
        if (now - last) > pd.Timedelta(hours=max_age_hours):
            continue
        c = loc.get("coordinates") or {}
        dist = haversine_km(lat, lon, c["latitude"], c["longitude"]) if c.get("latitude") is not None \
            else float(loc.get("distance") or 0) / 1000
        for s in loc.get("sensors", []):
            if (s.get("parameter") or {}).get("id") == PM25_PARAMETER_ID:
                found.append({"sensor_id": int(s["id"]), "location": loc.get("name") or "?",
                              "distance_km": round(dist, 1), "last_utc": last})
    if not found:
        raise LiveError(f"No PM2.5 sensor within {SEARCH_RADIUS_M // 1000} km has reported in the last "
                        f"{max_age_hours} h (OpenAQ lists {len(locations)} PM2.5 location(s) nearby, none recent). "
                        "Live mode needs a recent local measurement. " + CSV_HINT)
    found.sort(key=lambda s: (s["distance_km"], -s["last_utc"].value))
    return found[:limit]


def fetch_last_hours(sensor_ids, hours=HISTORY_HOURS, key=None, now=None):
    """Hourly PM2.5 of the last `hours` hours, averaged across sensors by timestamp exactly like
    download_pm25.main (same fetch_sensor_hours -> _get, same concat + groupby mean).
    Returns (DataFrame datetime,pm25 ; info dict with rows per sensor and failures)."""
    end = _now(now).floor("h")
    return fetch_hours_between(sensor_ids, end - pd.Timedelta(hours=hours), end, key=key,
                               what=f"the last {hours} h")


def fetch_hours_between(sensor_ids, start, end, key=None, what=None):
    """Hourly PM2.5 from `start` to `end` (naive UTC), averaged across sensors by timestamp (as download_pm25)."""
    headers = _openaq_headers(key)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    what = what or f"{start:%Y-%m-%d %H:00}..{end:%Y-%m-%d %H:00} UTC"
    frames, rows, failed = [], {}, {}
    for sid in sensor_ids:
        try:
            df = download_pm25.fetch_sensor_hours(sid, start.strftime(ISO), end.strftime(ISO), headers)
        except requests.exceptions.HTTPError as e:
            code = getattr(e.response, "status_code", None)
            if code in (401, 403):
                raise _openaq_http_error(e) from e
            failed[sid] = f"HTTP {code}"
            continue
        except Exception as e:
            failed[sid] = type(e).__name__
            continue
        rows[sid] = len(df)
        if len(df):
            frames.append(df)
    if not frames:
        raise LiveError(f"None of the {len(sensor_ids)} sensor(s) returned PM2.5 values for {what} "
                        f"({failed or 'all empty'}). " + CSV_HINT)
    df = pd.concat(frames)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.groupby("datetime", as_index=False)["pm25"].mean()
    return df, {"rows_per_sensor": rows, "failed": failed}


def fetch_recent_weather(lat, lon, past_days=4):
    """Hourly weather from the Open-Meteo FORECAST API including the last `past_days` days, same variables
    as src/download_weather.py, timezone GMT. Returns DataFrame (datetime + those columns) - the same format as
    data/raw/weather/<city>.csv. Note: these are forecast-model values, while training used ERA5 reanalysis."""
    try:
        r = requests.get(FORECAST_URL, params={"latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER_VARS),
                                               "past_days": past_days, "forecast_days": 1, "timezone": "GMT"},
                         timeout=TIMEOUT)
        js = r.json()
    except requests.exceptions.RequestException as e:
        raise LiveError(f"Could not reach the Open-Meteo weather service ({type(e).__name__}). " + CSV_HINT) from e
    except ValueError as e:
        raise LiveError("The Open-Meteo weather service sent an unreadable answer. Try again in a minute.") from e
    if r.status_code != 200:
        raise LiveError(f"Open-Meteo weather request failed (HTTP {r.status_code}: {js.get('reason', '')}).")
    try:
        df = pd.DataFrame(js["hourly"]).rename(columns={"time": "datetime"})
    except (KeyError, TypeError, ValueError) as e:
        raise LiveError("Open-Meteo weather answer has no hourly data.") from e
    missing = [c for c in WEATHER_VARS if c not in df]
    if missing:
        raise LiveError(f"Open-Meteo weather answer lacks {missing}.")
    return df[["datetime"] + WEATHER_VARS]


def _hourly(df, cols):
    """Run the frame through clean._read_hourly itself (via an in-memory CSV), so timestamps are parsed, made
    naive-UTC and resampled to 1 h by exactly the code that built the training data."""
    return _read_hourly(io.StringIO(df.to_csv(index=False)), cols)


def _longest_run(mask):
    runs = (mask != mask.shift()).cumsum()
    return int(mask.groupby(runs).sum().max()) if mask.any() else 0


def build_window(pm, wx, model, cfg=None, lat=0.0, lon=0.0, now=None):
    """Model input for the last 72 complete hours ending at the most recent usable PM2.5 hour.

    pm: DataFrame datetime,pm25 (from fetch_last_hours);  wx: DataFrame from fetch_recent_weather.
    Same steps as src/clean.py (weather LEFT JOIN pm25, range + flat-line rules, interpolate gaps <= max_gap_hours)
    and windows.latest_window (add_features, the checkpoint's own scaler); then the checkpoint's demean/drop
    settings (evaluate.prepare_inputs). last_pm / pm_scale (window scaling) come from latest_window too.
    Raises LiveError if the newest PM2.5 hour is older than 6 h or the 72 h contain a gap that cannot be filled.
    """
    from src.evaluate import prepare_inputs
    from src.windows import latest_window
    cfg = cfg or load_config()
    in_len, out_len, cl = cfg["window"]["input_hours"], cfg["window"]["output_hours"], cfg["cleaning"]
    now = _now(now)
    last_complete = now.floor("h") - pd.Timedelta(hours=1)

    df = _hourly(wx, WEATHER_COLS).join(_hourly(pm, ["pm25"]), how="left")
    df = df.loc[:last_complete]
    raw_pm = df["pm25"].copy()
    df["pm25"] = clean_pm25(df["pm25"], cl)
    after_rules = df["pm25"].copy()
    df = fill_short_gaps(df, cl["max_gap_hours"])

    t_last = df["pm25"].last_valid_index()
    if t_last is None:
        raise LiveError("No PM2.5 reading of the last 96 h is usable after cleaning (range "
                        f"{cl['min_pm25']}-{cl['max_pm25']} ug/m3, no {cl['flatline_hours']} h flat line). " + CSV_HINT)
    age_h = (now - (t_last + pd.Timedelta(hours=1))) / pd.Timedelta(hours=1)
    if age_h > MAX_AGE_HOURS:
        raise LiveError(f"The most recent usable PM2.5 hour is {t_last:%Y-%m-%d %H:00} UTC, {age_h:.1f} h ago. "
                        f"Live mode needs a reading from the last {MAX_AGE_HOURS} h. " + CSV_HINT)

    idx = pd.date_range(t_last - pd.Timedelta(hours=in_len - 1), t_last, freq="h")
    block = df.reindex(idx)
    problems = []
    miss = block["pm25"].isna()
    if miss.any():
        problems.append(f"PM2.5 is missing for {int(miss.sum())} of the {in_len} hours "
                        f"{idx[0]:%Y-%m-%d %H:00}..{idx[-1]:%Y-%m-%d %H:00} UTC (longest gap {_longest_run(miss)} h; "
                        f"only gaps of up to {cl['max_gap_hours']} h are filled)")
    wx_miss = {c: int(block[c].isna().sum()) for c in WEATHER_COLS if block[c].isna().any()}
    if wx_miss:
        problems.append(f"weather is missing in that window (hours per variable: {wx_miss})")
    if problems:
        raise LiveError("Cannot build the 72-hour input window: " + "; ".join(problems) + ". " + CSV_HINT)

    win = latest_window(df.loc[:t_last], model.scaler, in_len, out_len, lat=lat, lon=lon, need_future=False,
                        floor=getattr(model, "scale_floor", 3.0))   # v1.1: the model's own window-scale floor
    interp = block["pm25"].notna() & after_rules.reindex(idx).isna()
    removed = raw_pm.reindex(idx).notna() & after_rules.reindex(idx).isna()
    return {"X": prepare_inputs(model, win["X"]), "last_pm": win["last_pm"], "pm_scale": win["pm_scale"],
            "index": idx, "past_pm": block["pm25"], "interpolated": interp,
            "quality": {"last_reading_utc": t_last, "age_hours": round(age_h, 1),
                        "hours_interpolated": int(interp.sum()), "hours_removed_by_cleaning": int(removed.sum()),
                        "window_start_utc": idx[0], "window_end_utc": idx[-1]}}


_MODELS = {}


HEADLINE_RE = re.compile(r"headline model:\s+([\w.-]+)\s+\(3-seed ensemble, seeds ([\d ]+)\)(.*)")


def demo_model_spec(cfg=None, decision_file=None):
    """(variant, seeds) of the model the dashboard and live mode show.

    Reads the pre-registered headline from results/headline_decision_v1_1.txt. If that headline has no
    post-processing (no shrinkage), it is used as it is. Otherwise the decision file does not name an unshrunk
    model, so config.yaml "demo" names it; it must be the decision file's headline variant (same checkpoints,
    without the shrinkage step), otherwise this refuses instead of silently showing another model."""
    cfg = cfg or load_config()
    path = Path(decision_file) if decision_file else DECISION_FILE
    if not path.exists():
        raise LiveError(f"{path} not found: the v1.1 headline decision has not been written.")
    m = HEADLINE_RE.search(path.read_text(encoding="utf-8"))
    if not m:
        raise LiveError(f"Could not read the headline model from {path}.")
    variant, seeds, rest = m.group(1), [int(s) for s in m.group(2).split()], m.group(3)
    if "shrink" not in rest:
        return variant, seeds
    demo = cfg.get("demo") or {}
    if not demo.get("variant"):
        raise LiveError(f"The headline in {path.name} adds shrinkage; set config.yaml demo.variant to the unshrunk "
                        "ensemble the dashboard should show.")
    if demo["variant"] != variant or demo.get("shrink"):
        raise LiveError(f"config.yaml demo ({demo['variant']}, shrink={demo.get('shrink')}) is not the unshrunk "
                        f"headline ensemble {variant} named in {path.name}.")
    return demo["variant"], [int(s) for s in demo.get("seeds", seeds)]


def raw_coverage_on_test_cities(path=None, model_label="LSTM"):
    """Raw 80% band coverage of the plain model on the test cities, as a fraction, read from the test table of
    results/FINAL_RESULTS_v1_1.md (row `model_label`, column '80% cov raw'). None if the file or number is missing,
    so the page never shows a number that is not in the report."""
    path = Path(path) if path else FINAL_RESULTS_FILE
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    sec = re.search(r"^## 2\. Test cities.*?(?=^## 3\.)", text, re.S | re.M)
    if not sec:
        return None
    header = None
    for line in sec.group(0).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else None
        if not cells:
            continue
        if header is None and "80% cov raw" in cells:
            header = cells
        elif header and cells[0] == model_label:
            try:
                return float(cells[header.index("80% cov raw")])
            except (ValueError, IndexError):
                return None
    return None


def demo_models():
    """The 3 seed checkpoints of the demo model (demo_model_spec), loaded once."""
    if "hm" in _MODELS:
        return _MODELS["hm"]
    import torch
    from src.evaluate import load_checkpoint
    variant, seeds = demo_model_spec()
    paths = [CHECKPOINTS / f"{variant}_s{s}.pt" for s in seeds]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise LiveError(f"Missing checkpoints for the headline model: {missing}")
    models = [load_checkpoint(p, load_config(), torch.device("cpu"))[0] for p in paths]
    if any(mm.n_future for mm in models):
        raise LiveError("The headline model needs future weather; live mode supports past-weather models only.")
    _MODELS["hm"] = {"variant": variant, "seeds": seeds, "models": models}
    return _MODELS["hm"]


headline_models = demo_models   # old name, kept for callers written before v1.1


def ensemble_forecast(models, window_fn):
    """Seed-ensemble forecast: window_fn(model) -> dict with X, last_pm, pm_scale (each model may use its own scaler
    and floor). Returns (q (24, 3) seed-averaged, sorted, clipped at 0; q_seeds (S, 24, 3); last window)."""
    import torch
    from src.evaluate import predict
    qs, w = [], None
    for model in models:
        w = window_fn(model)
        qs.append(predict(model, w["X"], torch.device("cpu"), last_pm=w["last_pm"], pm_scale=w["pm_scale"])[0])
    return clip_quantiles(np.sort(np.mean(qs, axis=0), axis=-1)), np.stack(qs), w


def clip_quantiles(q):
    """PM2.5 cannot be negative: clip every quantile at 0 ug/m3. Applied before display, the alert level and the
    onset rule. Clipping is monotone, so sorted quantiles stay sorted (q10 <= q50 <= q90)."""
    return np.maximum(np.asarray(q, dtype=float), 0.0)


def forecast_from_data(pm, wx, lat, lon, place=None, sensors=None, fetch_info=None, now=None):
    """Steps 5 + 6 on already-fetched data (no network): ensemble forecast + metadata."""
    cfg = load_config()
    hm = demo_models()
    q, q_seeds, w = ensemble_forecast(hm["models"], lambda model: build_window(pm, wx, model, cfg, lat, lon, now))
    t_last = w["quality"]["last_reading_utc"]
    return {"place": place or {"label": f"{lat:.3f}, {lon:.3f}", "lat": lat, "lon": lon},
            "times_utc": pd.date_range(t_last + pd.Timedelta(hours=1), periods=len(q), freq="h"),
            "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, -1],
            "q_seeds": q_seeds,
            "past_pm": w["past_pm"], "interpolated": w["interpolated"], "last_pm": float(w["last_pm"][0]),
            "quality": w["quality"], "sensors": sensors or [], "fetch_info": fetch_info or {},
            "model": f"{hm['variant']} (ensemble of seeds {','.join(map(str, hm['seeds']))})",
            "band": "raw q10-q90 (uncalibrated)",
            "notes": [NOTE_UNSEEN, NOTE_INTERVAL, NOTE_WEATHER, NOTE_MODEL]}


def predict_city(name=None, lat=None, lon=None, pick=None, key=None, now=None):
    """Full pipeline. Give a city `name` (if several places match, pass `pick` = 1-based index, otherwise
    AmbiguousPlace is raised with the candidates) OR `lat` + `lon`."""
    if name:
        places = geocode(name)
        if len(places) > 1 and pick is None:
            raise AmbiguousPlace(name, places)
        i = (pick or 1) - 1
        if not 0 <= i < len(places):
            raise LiveError(f"pick must be between 1 and {len(places)}")
        place = places[i]
    elif lat is not None and lon is not None:
        place = {"label": f"{lat:.3f}, {lon:.3f}", "lat": float(lat), "lon": float(lon)}
    else:
        raise LiveError("Give a city name or both latitude and longitude.")
    sensors = find_recent_sensors(place["lat"], place["lon"], key=key, now=now)
    pm, info = fetch_last_hours([s["sensor_id"] for s in sensors], key=key, now=now)
    wx = fetch_recent_weather(place["lat"], place["lon"])
    return forecast_from_data(pm, wx, place["lat"], place["lon"], place, sensors, info, now)


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "place"


def forecast_record(res, now=None):
    """JSON-ready record of a forecast: everything --check needs later (sensors, last observed value)."""
    place = res["place"]
    return {"kind": "aq-forecast live forecast", "version": 1,
            "city": place.get("name") or place["label"], "place_label": place["label"],
            "country": place.get("country", ""), "region": place.get("region", ""),
            "lat": round(float(place["lat"]), 5), "lon": round(float(place["lon"]), 5),
            "model": res["model"], "band": res["band"], "made_at_utc": _now(now).strftime(ISO),
            "last_observed_utc": pd.Timestamp(res["quality"]["last_reading_utc"]).strftime(ISO),
            "last_observed_pm25": round(float(res["last_pm"]), 3),
            "sensors": [{"sensor_id": int(s["sensor_id"]), "location": s.get("location", "?"),
                         "distance_km": float(s.get("distance_km", float("nan")))} for s in res["sensors"]],
            "forecast": [{"time_utc": t.strftime(ISO), "q10": round(float(a), 3), "q50": round(float(b), 3),
                          "q90": round(float(c), 3)}
                         for t, a, b, c in zip(res["times_utc"], res["q10"], res["q50"], res["q90"])],
            "notes": res.get("notes", [])}


def save_forecast(res, out_dir=None, now=None):
    """Write the forecast to <out_dir>/<city>_<YYYYmmddTHHMMZ>.json (default results/live_checks/)."""
    rec = forecast_record(res, now)
    out_dir = Path(out_dir) if out_dir else LIVE_CHECKS
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_slug(rec['city'])}_{_now(now):%Y%m%dT%H%MZ}.json"
    path.write_text(json.dumps(rec, indent=1))
    return path


def load_record(path):
    """Read and validate a forecast file saved with --save."""
    path = Path(path)
    if not path.exists():
        raise LiveError(f"File not found: {path}")
    try:
        rec = json.loads(path.read_text())
        times = pd.to_datetime([f["time_utc"] for f in rec["forecast"]], utc=True).tz_localize(None)
        q = {k: np.array([f[k] for f in rec["forecast"]], dtype=float) for k in ("q10", "q50", "q90")}
        sensor_ids = [int(s["sensor_id"]) for s in rec["sensors"]]
        last_obs = float(rec["last_observed_pm25"])
    except (ValueError, KeyError, TypeError) as e:
        raise LiveError(f"{path.name} is not a forecast saved with `py -m src.live <city> --save` "
                        f"({type(e).__name__}: {e}).") from e
    if len(times) == 0 or not sensor_ids:
        raise LiveError(f"{path.name} has no forecast hours or no sensors, so it cannot be checked.")
    return rec, times, q, sensor_ids, last_obs


def check_forecast(path, key=None, now=None, min_hours=MIN_CHECK_HOURS, cfg=None):
    """Compare a saved forecast with the PM2.5 measured afterwards by the SAME sensors (averaged by timestamp,
    then the same range/flat-line rules as clean.py, no interpolation: only real measurements are scored).
    Refuses if the forecast period has not fully passed, or fewer than `min_hours` hours were measured.
    Returns the per-hour table and MAE(q50), persistence MAE (last observed value repeated) and 80% coverage."""
    cfg = cfg or load_config()
    rec, times, q, sensor_ids, last_obs = load_record(path)
    now, end = _now(now), times[-1] + pd.Timedelta(hours=1)
    if now < end:
        wait = (end - now) / pd.Timedelta(hours=1)
        raise LiveError(f"Too early to check: the forecast runs until {end:%Y-%m-%d %H:00} UTC and it is now "
                        f"{now:%Y-%m-%d %H:%M} UTC. Please try again in {wait:.1f} h or later "
                        "(OpenAQ often publishes hourly values 1-3 h late, so a little extra wait helps).")
    pm, info = fetch_hours_between(sensor_ids, times[0], end, key=key, what="the 24 forecast hours")
    s = pm.assign(datetime=pd.to_datetime(pm["datetime"], utc=True).dt.tz_localize(None)) \
        .set_index("datetime")["pm25"].sort_index()
    actual = clean_pm25(s, cfg["cleaning"]).reindex(times)
    ok = actual.notna().to_numpy()
    n = int(ok.sum())
    if n < min_hours:
        missing = [f"{t:%m-%d %H:00}" for t in times[~ok]]
        raise LiveError(f"Only {n} of the {len(times)} forecast hours have a measured PM2.5 value from sensors "
                        f"{sensor_ids} (missing: {', '.join(missing)}); at least {min_hours} are needed for a fair "
                        "score. If the forecast ended recently, OpenAQ may not have published them yet: please "
                        "try again in a few hours.")
    a = actual.to_numpy()
    inside = np.where(ok, (a >= q["q10"]) & (a <= q["q90"]), np.nan)
    table = pd.DataFrame({"time_utc": times, "q10": q["q10"], "q50": q["q50"], "q90": q["q90"], "actual": a,
                          "inside_band": [None if not k else bool(v) for k, v in zip(ok, inside)]})
    return {"record": rec, "table": table, "n_hours": n, "n_forecast": len(times),
            "mae_q50": float(np.abs(q["q50"][ok] - a[ok]).mean()),
            "mae_persistence": float(np.abs(last_obs - a[ok]).mean()),
            "coverage_80": float(np.nanmean(inside)), "fetch_info": info}


def _print_check(path, key=None, min_hours=MIN_CHECK_HOURS):
    try:
        r = check_forecast(path, key=key, min_hours=min_hours)
    except LiveError as e:
        raise SystemExit(f"Cannot check this forecast yet: {e}")
    rec, t = r["record"], r["table"]
    print(f"{rec['place_label']}  ({rec['lat']:.3f}, {rec['lon']:.3f})")
    print(f"model: {rec['model']}, made {rec['made_at_utc']}, last observed {rec['last_observed_pm25']:.1f} ug/m3 "
          f"at {rec['last_observed_utc']}; sensors {[s['sensor_id'] for s in rec['sensors']]}")
    if r["fetch_info"].get("failed"):
        print(f"sensors that failed now (not used): {r['fetch_info']['failed']}")
    out = pd.DataFrame({"time_utc": t["time_utc"].dt.strftime("%Y-%m-%d %H:00"),
                        **{k: t[k].round(1) for k in ("q10", "q50", "q90", "actual")},
                        "in_band": t["inside_band"].map({True: "yes", False: "NO", None: "missing"})})
    print(out.to_string(index=False))
    print(f"\nscored hours: {r['n_hours']} of {r['n_forecast']}")
    print(f"MAE of q50:                     {r['mae_q50']:.2f} ug/m3")
    print(f"persistence MAE (last value):   {r['mae_persistence']:.2f} ug/m3")
    print(f"80% band coverage (q10..q90):   {100 * r['coverage_80']:.0f}%")
    print("NOTE: one city and 24 hours is a single anecdote, not an evaluation.")


def main(argv=None):
    """Command line: forecast a city, or save / check a forecast."""
    from src.alerts import make_alert, onset_warnings
    ap = argparse.ArgumentParser(description="Live 24-h PM2.5 forecast for any city (needs OPENAQ_API_KEY).")
    ap.add_argument("name", nargs="?", help="city name, e.g. Toronto")
    ap.add_argument("--pick", type=int, default=None, help="which match to use if several places match (1 = first)")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--save", action="store_true", help="save the forecast to results/live_checks/ for --check")
    ap.add_argument("--check", metavar="JSON", help="score a forecast saved with --save, after its 24 h passed")
    ap.add_argument("--min-hours", type=int, default=MIN_CHECK_HOURS,
                    help=f"--check: measured hours needed out of 24 (default {MIN_CHECK_HOURS})")
    args = ap.parse_args(argv)
    if args.check:
        return _print_check(args.check, min_hours=args.min_hours)
    cfg = load_config()
    try:
        try:
            res = predict_city(args.name, args.lat, args.lon, pick=args.pick)
        except AmbiguousPlace as e:
            print("Several places match:")
            for i, c in enumerate(e.candidates, 1):
                print(f"  {i}. {c['label']}  ({c['lat']:.3f}, {c['lon']:.3f})")
            print("Using 1 (pass --pick N for another).\n")
            res = predict_city(args.name, pick=1)
    except LiveError as e:
        raise SystemExit(f"Cannot make a live forecast: {e}")

    qd = res["quality"]
    print(f"{res['place']['label']}  ({res['place']['lat']:.3f}, {res['place']['lon']:.3f})")
    print(f"model: {res['model']}, band: {res['band']}")
    print("sensors used:")
    for s in res["sensors"]:
        rows = res["fetch_info"].get("rows_per_sensor", {}).get(s["sensor_id"], "failed")
        print(f"  {s['sensor_id']:>9}  {s['distance_km']:5.1f} km  last {s['last_utc']:%Y-%m-%d %H:%M} UTC  "
              f"rows {rows}  {s['location']}")
    print(f"last PM2.5 hour: {qd['last_reading_utc']:%Y-%m-%d %H:00} UTC ({qd['age_hours']} h ago), "
          f"now {res['last_pm']:.1f} ug/m3; hours interpolated in the 72 h input: {qd['hours_interpolated']}")
    print(pd.DataFrame({"time_utc": res["times_utc"].strftime("%Y-%m-%d %H:00"),
                        **{k: np.round(res[k].astype(float), 1) for k in ("q10", "q50", "q90")}})
          .to_string(index=False))
    print("\n" + make_alert(res["q50"], res["q90"], cfg["alerts"]["high_threshold"])["message"])
    print("Onset warning (cautious rule: 90th percentile reaches the threshold while it is below it now):")
    for w in onset_warnings(res["last_pm"], res["q90"], cfg["alerts"]["onset_thresholds"], median=res["q50"]):
        print(f"  {w['threshold']:g} ug/m3: {w['status']}")
    print("\n" + "\n".join("NOTE: " + n for n in res["notes"]))
    if args.save:
        path = save_forecast(res)
        shown = path.relative_to(RESULTS.parent) if path.is_relative_to(RESULTS.parent) else path
        print(f"\nsaved -> {shown}\nAfter {res['times_utc'][-1] + pd.Timedelta(hours=1):%Y-%m-%d %H:00} UTC "
              f"(better: a few hours later) check it with:  py -m src.live --check {shown}")


if __name__ == "__main__":
    main()

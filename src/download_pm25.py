"""Download hourly PM2.5 for each city in config.yaml into data/raw/pm25/<city>.csv

Output format (UTC):  datetime,pm25

Uses the OpenAQ v3 API, which needs a free API key:
    PowerShell:   $env:OPENAQ_API_KEY="your_key"        (press Enter, THEN run the script)
    Mac/Linux:    export OPENAQ_API_KEY=your_key

Run:  py -m src.download_pm25        (safe to re-run: finished cities are skipped)

Robustness (v2): network errors (timeouts, DNS failures, dropped connections) are retried,
requests are split into 6-month chunks so one failure never loses a whole city, and sensors
are ranked by how much of your date range they cover. Each sensor prints its own row count
so you can see exactly where data is missing.

If the API keeps failing, skip this script: put your own CSV (columns `datetime,pm25`, hourly,
UTC, ug/m3) in data/raw/pm25/<city>.csv. Everything downstream only needs that file.
"""
import os
import time

import pandas as pd
import requests

from src.utils import RAW_PM25, load_config

BASE = "https://api.openaq.org/v3"
PM25_PARAMETER_ID = 2
MAX_SENSORS_PER_CITY = 3
KEEP_BEST = 4
CHUNK_MONTHS = 6
RETRIES = 6


def _get(path, params, headers):
    """GET with retries for timeouts, DNS/connection errors, rate limits and server errors."""
    last = None
    for attempt in range(RETRIES):
        wait = 5 * (attempt + 1)
        try:
            r = requests.get(f"{BASE}{path}", params=params, headers=headers, timeout=(15, 120))
        except requests.exceptions.RequestException as e:
            last = e
            print(f"    network problem ({type(e).__name__}); retry {attempt + 1}/{RETRIES} in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code in (408, 429) or r.status_code >= 500:
            last = f"HTTP {r.status_code}"
            print(f"    server said {r.status_code}; retry {attempt + 1}/{RETRIES} in {wait * 2}s")
            time.sleep(wait * 2)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Gave up on {path} after {RETRIES} tries: {last}")


def _utc(value):
    try:
        return pd.to_datetime(value, utc=True)
    except Exception:
        return None


def find_sensors(lat, lon, start, end, headers, limit=MAX_SENSORS_PER_CITY):
    """Return up to `limit` PM2.5 sensors, longest-running inside [start, end] first."""
    data = _get("/locations", {
        "coordinates": f"{lat},{lon}", "radius": 25000,
        "parameters_id": PM25_PARAMETER_ID, "limit": 100,
    }, headers)
    t0, t1 = _utc(start), _utc(end)
    found = []
    for loc in data.get("results", []):
        first = _utc((loc.get("datetimeFirst") or {}).get("utc"))
        last = _utc((loc.get("datetimeLast") or {}).get("utc"))
        if first is not None and last is not None:
            overlap_days = (min(last, t1) - max(first, t0)).total_seconds() / 86400
            if overlap_days <= 0:
                continue
        else:
            overlap_days = 0
        for s in loc.get("sensors", []):
            if s.get("parameter", {}).get("id") == PM25_PARAMETER_ID:
                found.append((overlap_days, s["id"], loc.get("name", "?")))
    found.sort(key=lambda x: -x[0])
    return [(sid, name) for _, sid, name in found[:limit]]


def _chunks(start, end):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out, cur = [], s
    while cur < e:
        nxt = min(cur + pd.DateOffset(months=CHUNK_MONTHS), e)
        out.append((cur.strftime("%Y-%m-%dT%H:%M:%SZ"), nxt.strftime("%Y-%m-%dT%H:%M:%SZ")))
        cur = nxt
    return out


def fetch_sensor_hours(sensor_id, start, end, headers):
    """All hourly values for one sensor. Raises if any chunk could not be fetched."""
    rows = []
    for c_from, c_to in _chunks(start, end):
        page = 1
        while True:
            data = _get(f"/sensors/{sensor_id}/hours", {
                "datetime_from": c_from, "datetime_to": c_to, "limit": 1000, "page": page,
            }, headers)
            results = data.get("results", [])
            for r in results:
                if r.get("value") is not None:
                    rows.append((r["period"]["datetimeFrom"]["utc"], r["value"]))
            if len(results) < 1000:
                break
            page += 1
            time.sleep(0.3)
        time.sleep(0.3)
    return pd.DataFrame(rows, columns=["datetime", "pm25"])


def main():
    """Download hourly PM2.5 for every city in config.yaml that is not downloaded yet."""
    cfg = load_config()
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        raise SystemExit("Set OPENAQ_API_KEY first (see the docstring at the top of this file).")
    headers = {"X-API-Key": key}
    RAW_PM25.mkdir(parents=True, exist_ok=True)
    start, end = cfg["dates"]["start"] + "T00:00:00Z", cfg["dates"]["end"] + "T23:00:00Z"

    for city in cfg["cities"]:
        out = RAW_PM25 / f"{city['name']}.csv"
        if out.exists():
            print(f"skip {city['name']} (already downloaded)")
            continue
        try:
            sensors = find_sensors(city["lat"], city["lon"], start, end, headers,
                                   limit=city.get("candidates", MAX_SENSORS_PER_CITY))
        except Exception as e:
            print(f"{city['name']}: could not search for sensors ({e}). Re-run later.")
            continue
        print(f"{city['name']}: {len(sensors)} sensors with data in the date range")
        frames = []
        for sid, name in sensors:
            try:
                df = fetch_sensor_hours(sid, start, end, headers)
            except Exception as e:
                print(f"  sensor {sid} ({name}): FAILED ({e})")
                continue
            print(f"  sensor {sid} ({name}): {len(df)} hourly rows")
            if len(df):
                frames.append(df)
        if not frames:
            print(f"  no usable data for {city['name']}. Re-run if you saw network errors, "
                  f"otherwise replace this city or supply a CSV manually.")
            continue
        frames.sort(key=len, reverse=True)
        frames = frames[:KEEP_BEST]
        print(f"  keeping the {len(frames)} best sensors (rows: {[len(f) for f in frames]})")
        df = pd.concat(frames)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.groupby("datetime", as_index=False)["pm25"].mean()
        df.to_csv(out, index=False)
        print(f"  saved {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()

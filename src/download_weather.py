"""Download hourly weather per city from Open-Meteo (ERA5-based) into data/raw/weather/<city>.csv

Output format (UTC):  datetime,temperature_2m,relative_humidity_2m,wind_speed_10m,
                      wind_direction_10m,surface_pressure,precipitation

Check Open-Meteo's terms of use (free for non-commercial use) and cite it in your report.

Robustness (v2): connection resets, timeouts and rate-limit/server errors are retried with waiting,
a city that still fails is reported and skipped (re-run the script to retry it), and there is a short
pause between cities. Run:  py -m src.download_weather   (finished cities are skipped)
"""
import time

import pandas as pd
import requests

from src.utils import RAW_WEATHER, load_config

URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "wind_direction_10m", "surface_pressure", "precipitation"]
RETRIES = 6


def fetch_city(city, cfg):
    """Download hourly ERA5-based weather for one city from the Open-Meteo archive API."""
    last = None
    for attempt in range(RETRIES):
        wait = 10 * (attempt + 1)
        try:
            r = requests.get(URL, params={
                "latitude": city["lat"], "longitude": city["lon"],
                "start_date": cfg["dates"]["start"], "end_date": cfg["dates"]["end"],
                "hourly": ",".join(VARS), "timezone": "GMT",
            }, timeout=120)
        except requests.exceptions.RequestException as e:
            last = type(e).__name__
            print(f"    {city['name']}: network problem ({last}); retry {attempt + 1}/{RETRIES} in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code in (408, 429) or r.status_code >= 500:
            last = f"HTTP {r.status_code}"
            print(f"    {city['name']}: server said {r.status_code}; retry {attempt + 1}/{RETRIES} in {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        df = pd.DataFrame(r.json()["hourly"]).rename(columns={"time": "datetime"})
        return df
    raise RuntimeError(f"gave up after {RETRIES} tries ({last})")


def main():
    """Download weather for every city in config.yaml that is not downloaded yet."""
    cfg = load_config()
    RAW_WEATHER.mkdir(parents=True, exist_ok=True)
    failed = []
    for city in cfg["cities"]:
        out = RAW_WEATHER / f"{city['name']}.csv"
        if out.exists():
            print(f"skip {city['name']} (already downloaded)")
            continue
        try:
            df = fetch_city(city, cfg)
        except Exception as e:
            print(f"{city['name']}: FAILED ({e}). Re-run the script later to retry.")
            failed.append(city["name"])
            continue
        df.to_csv(out, index=False)
        print(f"{city['name']}: saved {len(df)} rows -> {out}")
        time.sleep(3)
    if failed:
        print(f"\nNot downloaded yet: {failed}. Run the script again.")


if __name__ == "__main__":
    main()

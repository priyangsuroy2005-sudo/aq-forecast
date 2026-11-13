"""Build the offline demo files in data/sample/ from data/interim/ (read-only on interim).

Each sample = 14 days of hourly history (PM2.5 + weather) followed by 24 EXTRA rows that contain only
weather (pm25 empty). Those 24 rows play the role of the "weather for the next 24 h" that a
future-weather model needs. In this demo they are ERA5 reanalysis (i.e. the weather that really happened,
a perfect forecast); the dashboard says so. In real use they would come from a weather forecast
(the dashboard's "Fetch forecast weather" button).

The forecast time T is the latest hour such that all 72 input hours up to T have a PM2.5 value (no gaps,
so the demo never fails on missing data) and 24 h of weather exist after it.

Run:  py -m src.make_samples              (default cities: bangkok lahore santiago)
      py -m src.make_samples --cities canberra fairbanks
"""
import argparse

import pandas as pd

from src.clean import WEATHER_COLS
from src.utils import INTERIM, ROOT, load_config

SAMPLE = ROOT / "data" / "sample"
HISTORY_H, FUTURE_H = 14 * 24, 24


def build(city, in_len):
    """Cut a short demo CSV (history + next 24 h of weather) from one city's interim data."""
    df = pd.read_csv(INTERIM / f"{city}.csv", index_col=0, parse_dates=True).asfreq("1h")
    ok_input = df["pm25"].notna().astype(int).rolling(in_len).sum() == in_len
    last_ok = len(df) - 1 - FUTURE_H
    cands = [i for i in range(last_ok, HISTORY_H, -1) if ok_input.iloc[i]]
    if not cands:
        raise SystemExit(f"{city}: no usable forecast time found")
    t = cands[0]
    hist = df.iloc[t - HISTORY_H + 1:t + 1][["pm25"] + WEATHER_COLS]
    fut = df.iloc[t + 1:t + 1 + FUTURE_H][WEATHER_COLS].copy()
    fut.insert(0, "pm25", float("nan"))
    out = pd.concat([hist, fut])
    out.index.name = "datetime"
    return out, df.index[t]


def main(argv=None):
    """Write the demo files in data/sample/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", default=["bangkok", "lahore", "santiago"])
    args = ap.parse_args(argv)
    in_len = load_config()["window"]["input_hours"]
    SAMPLE.mkdir(parents=True, exist_ok=True)
    for c in args.cities:
        out, t = build(c, in_len)
        out.to_csv(SAMPLE / f"{c}.csv")
        print(f"{c}: {len(out)} rows, last PM2.5 at {t} UTC, + {FUTURE_H} h weather-only rows -> data/sample/{c}.csv")


if __name__ == "__main__":
    main()

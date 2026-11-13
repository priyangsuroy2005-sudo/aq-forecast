"""Print a per-city summary of the downloaded raw files (rows, date range, median/max PM2.5, weather rows).

Run from the project root:  py -m src.tools.check_data
"""
import pandas as pd
from src.utils import load_config, RAW_PM25, RAW_WEATHER

cfg = load_config()
print(f"{'city':14s} {'pm25 rows':>10s} {'start':>11s} {'end':>11s} {'median':>7s} {'max':>7s} {'weather rows':>13s}")
for c in cfg["cities"]:
    n = c["name"]
    p, w = RAW_PM25 / f"{n}.csv", RAW_WEATHER / f"{n}.csv"
    if not p.exists():
        print(f"{n:14s} NO PM2.5 FILE")
        continue
    df = pd.read_csv(p, parse_dates=["datetime"])
    wr = len(pd.read_csv(w)) if w.exists() else 0
    print(f"{n:14s} {len(df):10d} {str(df['datetime'].min())[:10]:>11s} {str(df['datetime'].max())[:10]:>11s} "
          f"{df['pm25'].median():7.1f} {df['pm25'].max():7.0f} {wr:13d}")
    
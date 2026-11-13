"""Merge PM2.5 + weather per city, remove faults, fill short gaps -> data/interim/<city>.csv

Run:  python -m src.clean
"""
import numpy as np
import pandas as pd

from src.utils import INTERIM, RAW_PM25, RAW_WEATHER, load_config

WEATHER_COLS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                "wind_direction_10m", "surface_pressure", "precipitation"]


def _read_hourly(path, value_cols):
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
    return df.set_index("datetime").sort_index()[value_cols].resample("1h").mean()


def clean_pm25(s, cfg):
    """Set impossible values and flat-line sensor faults to NaN (rules from config.yaml)"""
    s = s.copy()
    s[(s < cfg["min_pm25"]) | (s > cfg["max_pm25"])] = np.nan
    runs = (s != s.shift()).cumsum()
    run_len = s.groupby(runs).transform("size")
    s[(run_len >= cfg["flatline_hours"]) & s.notna()] = np.nan
    return s


def fill_short_gaps(df, max_gap):
    """Interpolate only NaN runs of length <= max_gap; longer gaps stay missing."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        isna = s.isna()
        groups = (isna != isna.shift()).cumsum()
        gap_len = isna.groupby(groups).transform("sum")
        interp = s.interpolate(limit_area="inside")
        out[col] = s.where(~(isna & (gap_len <= max_gap)), interp)
    return out


def clean_city(name, cfg):
    """Merge weather and PM2.5 for one city, clean PM2.5 and fill short gaps."""
    pm = _read_hourly(RAW_PM25 / f"{name}.csv", ["pm25"])
    wx = _read_hourly(RAW_WEATHER / f"{name}.csv", WEATHER_COLS)
    df = wx.join(pm, how="left")
    df["pm25"] = clean_pm25(df["pm25"], cfg["cleaning"])
    df = fill_short_gaps(df, cfg["cleaning"]["max_gap_hours"])
    return df


def main():
    """Clean every city in config.yaml and write data/interim/<city>.csv."""
    cfg = load_config()
    INTERIM.mkdir(parents=True, exist_ok=True)
    for city in cfg["cities"]:
        name = city["name"]
        try:
            df = clean_city(name, cfg)
        except FileNotFoundError as e:
            print(f"{name}: missing raw file ({e.filename}), skipping")
            continue
        missing = df["pm25"].isna().mean() * 100
        print(f"{name}: {len(df)} hours, {missing:.1f}% PM2.5 missing after cleaning")
        df.to_csv(INTERIM / f"{name}.csv")


if __name__ == "__main__":
    main()

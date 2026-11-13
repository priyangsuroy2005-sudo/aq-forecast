"""Write the saved FAKE API responses used by tests/test_live.py (no network involved).

The JSON files mimic the real response formats of:
  Open-Meteo geocoding   geocode_toronto.json (3 matches), geocode_jakarta.json (1 match), geocode_empty.json
  OpenAQ v3 /locations   locations.json   (2 recent PM2.5 locations, 1 stale one, 1 without dates)
  OpenAQ /sensors/{id}/hours   sensor_1001_hours.json, sensor_1002_hours.json  (96 h before "now")
                               sensor_100X_hours_after.json  (the 24 forecast hours, for --check)
  Open-Meteo forecast    weather.json     (past_days=4 + forecast_days=1, timezone GMT)
All are built around a fixed "now" = 2026-11-13 12:20 UTC (FAKE_NOW in test_live.py).

Re-generate (only needed if you change this script):   py tests/fixtures/make_fake_responses.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NOW = pd.Timestamp("2026-11-13 12:20")
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "wind_direction_10m", "surface_pressure", "precipitation"]


def save(name, obj):
    """Write one fixture as JSON."""
    (HERE / name).write_text(json.dumps(obj, indent=1))


def geo(name, admin1, country, lat, lon, pop):
    """One fake geocoding result."""
    return {"id": int(abs(lat * 1000)) * 1000 + int(abs(lon)), "name": name, "latitude": lat, "longitude": lon,
            "elevation": 100.0, "country": country, "admin1": admin1, "population": pop, "timezone": "UTC"}


def main():
    """Write all fake API responses."""
    save("geocode_toronto.json", {"results": [
        geo("Toronto", "Ontario", "Canada", 43.70011, -79.4163, 2600000),
        geo("Toronto", "Ohio", "United States", 40.46423, -80.60091, 5000),
        geo("Toronto", "New South Wales", "Australia", -33.01427, 151.59729, 5000)],
        "generationtime_ms": 0.5})
    save("geocode_jakarta.json", {"results": [
        geo("Jakarta", "Jakarta", "Indonesia", -6.21462, 106.84513, 8540121)], "generationtime_ms": 0.5})
    save("geocode_empty.json", {"generationtime_ms": 0.3})

    def iso(t):
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")

    def loc(lid, name, lat, lon, last, sensors):
        return {"id": lid, "name": name, "coordinates": {"latitude": lat, "longitude": lon},
                "datetimeFirst": {"utc": "2020-01-01T00:00:00Z"} if last else None,
                "datetimeLast": {"utc": iso(last), "local": iso(last)} if last else None,
                "sensors": [{"id": sid, "name": f"{p} ug/m3", "parameter": {"id": pid, "name": p, "units": "ug/m3"}}
                            for sid, pid, p in sensors]}
    save("locations.json", {"meta": {"found": 4}, "results": [
        loc(11, "Far station", 43.80, -79.33, NOW.floor("h") - pd.Timedelta(hours=2),
            [(1002, 2, "pm25"), (5002, 3, "o3")]),
        loc(10, "Near station", 43.67, -79.40, NOW.floor("h") - pd.Timedelta(hours=1),
            [(1001, 2, "pm25"), (5001, 7, "no2")]),
        loc(12, "Stale station", 43.66, -79.45, NOW - pd.Timedelta(days=2), [(1003, 2, "pm25")]),
        loc(13, "Undated station", 43.75, -79.48, None, [(1004, 2, "pm25")]),
    ]})

    hours = pd.date_range(NOW.floor("h") - pd.Timedelta(hours=96), NOW.floor("h") - pd.Timedelta(hours=1), freq="h")
    k = np.arange(len(hours))
    base = 18 + 8 * np.sin(2 * np.pi * k / 24) + 0.15 * k
    gap = {pd.Timestamp("2026-11-12 05:00"), pd.Timestamp("2026-11-12 06:00")}
    only_a = {pd.Timestamp("2026-11-11 10:00"), pd.Timestamp("2026-11-11 11:00")}

    def hours_json(values, skip):
        res = []
        for t, v in zip(hours, values):
            if t in skip:
                continue
            res.append({"value": round(float(v), 1), "parameter": {"id": 2, "name": "pm25", "units": "ug/m3"},
                        "period": {"label": "1hour", "interval": "01:00:00",
                                   "datetimeFrom": {"utc": iso(t), "local": iso(t)},
                                   "datetimeTo": {"utc": iso(t + pd.Timedelta(hours=1)),
                                                  "local": iso(t + pd.Timedelta(hours=1))}}})
        return {"meta": {"found": len(res)}, "results": res}
    save("sensor_1001_hours.json", hours_json(base, gap))
    save("sensor_1002_hours.json", hours_json(base + 4, gap | only_a))

    hours = pd.date_range(NOW.floor("h"), periods=24, freq="h")
    k = np.arange(24)
    after = 30 + 6 * np.sin(2 * np.pi * k / 24)
    both_miss, b_miss = {pd.Timestamp("2026-11-14 03:00")}, {pd.Timestamp("2026-11-13 20:00")}
    save("sensor_1001_hours_after.json", hours_json(after - 1, both_miss))
    save("sensor_1002_hours_after.json", hours_json(after + 1, both_miss | b_miss))

    wt = pd.date_range(NOW.normalize() - pd.Timedelta(days=4), NOW.normalize() + pd.Timedelta(hours=23), freq="h")
    j = np.arange(len(wt))
    hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in wt],
              "temperature_2m": np.round(5 + 4 * np.sin(2 * np.pi * j / 24), 1).tolist(),
              "relative_humidity_2m": (70 + (j % 10)).tolist(),
              "wind_speed_10m": np.round(8 + 3 * np.cos(2 * np.pi * j / 30), 1).tolist(),
              "wind_direction_10m": ((j * 7) % 360).tolist(),
              "surface_pressure": np.round(1010 + 2 * np.sin(2 * np.pi * j / 48), 1).tolist(),
              "precipitation": [0.0 if i % 17 else 0.4 for i in j]}
    save("weather.json", {"latitude": 43.7, "longitude": -79.42, "timezone": "GMT",
                          "hourly_units": {v: "?" for v in ["time"] + VARS}, "hourly": hourly})
    print(f"wrote fake responses to {HERE}")


if __name__ == "__main__":
    main()

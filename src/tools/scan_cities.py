"""Scan many candidate cities on OpenAQ and ESTIMATE their PM2.5 coverage before downloading anything big.

Run (from the project root, with OPENAQ_API_KEY set on its own line first):
    py -m src.tools.scan_cities

For each candidate city it:
  1. finds PM2.5 sensors within 25 km (same search as download_pm25.py),
  2. samples 3 months (Oct 2022, Jun 2023, Feb 2024) from the 5 longest-running sensors,
  3. keeps the 4 sensors with the most data (what download_pm25.py would keep),
  4. reports the share of those sampled hours that have at least one reading ("est_coverage_pct").

Takes roughly 15-25 minutes. Safe to stop with Ctrl+C: results are saved to docs/scan_results.csv as it goes.
This is an ESTIMATE from 3 sample months. After choosing cities, run the real download and
`py -m src.tools.check_data`.
"""
import os
import sys
import time

import pandas as pd

from src.download_pm25 import _get, find_sensors
from src.utils import ROOT

OUT = ROOT / "docs" / "scan_results.csv"

START, END = "2022-01-01T00:00:00Z", "2024-12-31T23:00:00Z"
SAMPLE_MONTHS = [("2022-10-01", "2022-11-01"), ("2023-06-01", "2023-07-01"), ("2024-02-01", "2024-03-01")]
TOTAL_HOURS = 31 * 24 + 30 * 24 + 29 * 24
CANDIDATE_SENSORS = 5
KEEP_BEST = 4

CANDIDATES = [
    ("hanoi",         21.03,  105.85, "Asia, humid subtropical, high PM"),
    ("ho_chi_minh",   10.78,  106.70, "Asia, tropical monsoon"),
    ("jakarta",       -6.21,  106.85, "S. Hemisphere, tropical, high PM"),
    ("seoul",         37.57,  126.98, "E. Asia, temperate, dense network"),
    ("taipei",        25.03,  121.57, "Subtropical island"),
    ("ulaanbaatar",   47.92,  106.92, "Extreme cold, heating smog, 1300 m"),
    ("kathmandu",     27.72,   85.32, "High elevation basin, 1400 m"),
    ("dhaka",         23.81,   90.41, "Very high PM, delta"),
    ("chiang_mai",    18.79,   98.99, "Seasonal biomass burning"),
    ("almaty",        43.24,   76.89, "Mountain city, winter heating, 800 m"),
    ("dubai",         25.20,   55.27, "Desert, hot, dust"),
    ("addis_ababa",    9.03,   38.74, "Very high elevation, 2350 m"),
    ("nairobi",       -1.29,   36.82, "S. Hemisphere, highland, 1800 m"),
    ("kampala",        0.35,   32.58, "Equatorial, 1200 m"),
    ("accra",          5.60,   -0.19, "West Africa, harmattan dust"),
    ("lagos",          6.52,    3.38, "West Africa, tropical, large"),
    ("johannesburg", -26.20,   28.05, "S. Hemisphere, highveld, 1750 m"),
    ("cape_town",    -33.92,   18.42, "S. Hemisphere, Mediterranean"),
    ("warsaw",        52.23,   21.01, "Europe, coal heating winters"),
    ("krakow",        50.06,   19.94, "Europe, famous winter smog"),
    ("milan",         45.46,    9.19, "Po Valley basin smog"),
    ("sofia",         42.70,   23.32, "Balkans, heating smog"),
    ("reykjavik",     64.15,  -21.94, "Subarctic, very clean"),
    ("denver",        39.74, -104.99, "High elevation, 1600 m"),
    ("salt_lake_city",40.76, -111.89, "Winter inversions, 1300 m"),
    ("chicago",       41.88,  -87.63, "Continental, cold winters"),
    ("houston",       29.76,  -95.37, "Humid subtropical, industrial"),
    ("phoenix",       33.45, -112.07, "Desert, hot, dust"),
    ("seattle",       47.61, -122.33, "Wildfire smoke, maritime"),
    ("fairbanks",     64.84, -147.72, "Extreme cold, wood smoke"),
    ("bogota",         4.71,  -74.07, "Very high elevation, 2600 m"),
    ("medellin",       6.25,  -75.56, "Tropical valley, 1500 m"),
    ("lima",         -12.05,  -77.04, "S. Hemisphere, coastal desert"),
    ("sao_paulo",    -23.55,  -46.63, "S. Hemisphere, huge city"),
    ("sydney",       -33.87,  151.21, "S. Hemisphere, temperate, clean"),
    ("auckland",     -36.85,  174.76, "S. Hemisphere, oceanic, very clean"),
    ("canberra",     -35.28,  149.13, "S. Hemisphere, inland 850 m"),
]


def sensor_hours(sensor_id, headers):
    """Set of UTC hours (strings) with a valid reading inside the 3 sample months."""
    hours = set()
    for a, b in SAMPLE_MONTHS:
        data = _get(f"/sensors/{sensor_id}/hours", {
            "datetime_from": a + "T00:00:00Z", "datetime_to": b + "T00:00:00Z", "limit": 1000}, headers)
        for r in data.get("results", []):
            v = r.get("value")
            if v is not None and v >= 0:
                hours.add(r["period"]["datetimeFrom"]["utc"])
        time.sleep(0.2)
    return hours


def scan_city(name, lat, lon, note, headers):
    """Estimate PM2.5 coverage for one candidate city from three sample months."""
    sensors = find_sensors(lat, lon, START, END, headers, limit=CANDIDATE_SENSORS)
    sets = []
    for sid, _ in sensors:
        try:
            sets.append(sensor_hours(sid, headers))
        except Exception as e:
            print(f"    sensor {sid} failed ({e})")
    sets.sort(key=len, reverse=True)
    best = sets[:KEEP_BEST]
    union = set().union(*best) if best else set()
    return {"city": name, "lat": lat, "lon": lon, "sensors_found": len(sensors),
            "sensors_with_data": sum(1 for s in sets if s),
            "est_coverage_pct": round(100 * len(union) / TOTAL_HOURS, 1), "note": note}


def main():
    """Scan every candidate city and save docs/scan_results.csv."""
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        sys.exit("Set OPENAQ_API_KEY first (on its own line, press Enter, then run this script).")
    headers = {"X-API-Key": key}
    rows = []
    for name, lat, lon, note in CANDIDATES:
        try:
            r = scan_city(name, lat, lon, note, headers)
        except Exception as e:
            print(f"{name}: FAILED ({e})")
            r = {"city": name, "lat": lat, "lon": lon, "sensors_found": 0, "sensors_with_data": 0,
                 "est_coverage_pct": 0.0, "note": note + " [scan failed]"}
        rows.append(r)
        print(f"{name:16s} sensors={r['sensors_found']:2d} with_data={r['sensors_with_data']:2d} "
              f"est_coverage={r['est_coverage_pct']:5.1f}%   {note}")
        pd.DataFrame(rows).to_csv(OUT, index=False)

    df = pd.DataFrame(rows).sort_values("est_coverage_pct", ascending=False)
    df.to_csv(OUT, index=False)
    print("\n=== Ranked by estimated coverage (also saved to docs/scan_results.csv) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
    
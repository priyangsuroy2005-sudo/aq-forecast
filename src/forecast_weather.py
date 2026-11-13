"""Fetch the next 24 h of weather from the Open-Meteo FORECAST API (used by the dashboard button).

Same variable names and units as the ERA5 archive used for training (Open-Meteo defaults: °C, %, km/h,
degrees, hPa, mm), timezone GMT -> UTC timestamps like the training data, so no conversion is needed.
Any problem (offline, API error, date outside the forecast range, missing values) raises
ForecastUnavailable; the dashboard then falls back to the sample file's weather and says so.
"""
import pandas as pd

from src.clean import WEATHER_COLS

URL = "https://api.open-meteo.com/v1/forecast"


class ForecastUnavailable(Exception):
    """Raised when no usable Open-Meteo forecast could be fetched."""
    pass


def parse_response(js, start, hours=24):
    """Open-Meteo JSON -> DataFrame (hours rows, WEATHER_COLS) for start .. start+hours-1 (UTC)."""
    try:
        df = pd.DataFrame(js["hourly"]).rename(columns={"time": "datetime"})
    except (KeyError, TypeError, ValueError) as e:
        raise ForecastUnavailable(f"unexpected response ({js.get('reason', e) if isinstance(js, dict) else e})")
    df["datetime"] = pd.to_datetime(df["datetime"])
    want = pd.date_range(start, periods=hours, freq="h")
    df = df.set_index("datetime").reindex(want)
    missing = [c for c in WEATHER_COLS if c not in df]
    if missing or df[WEATHER_COLS].isna().any().any():
        raise ForecastUnavailable(f"forecast does not cover {want[0]}..{want[-1]} UTC completely")
    return df[WEATHER_COLS]


def fetch_forecast(lat, lon, start, hours=24, timeout=15):
    """start: first future hour (UTC, naive Timestamp). Returns DataFrame indexed by UTC hour."""
    import requests
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(hours=hours - 1)
    try:
        r = requests.get(URL, params={
            "latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER_COLS), "timezone": "GMT",
            "start_hour": start.strftime("%Y-%m-%dT%H:%M"), "end_hour": end.strftime("%Y-%m-%dT%H:%M"),
        }, timeout=timeout)
        js = r.json()
    except Exception as e:
        raise ForecastUnavailable(f"could not reach Open-Meteo ({type(e).__name__})")
    if r.status_code != 200:
        raise ForecastUnavailable(f"Open-Meteo said HTTP {r.status_code}: {js.get('reason', '')}")
    return parse_response(js, start, hours)

"""Streamlit demo: input -> preprocessing -> prediction -> raw 80% band -> alert + onset warning.

Run from the project root:   streamlit run src/app/dashboard.py     (works fully offline with data/sample/)

Input: a CSV with hourly rows and columns
  datetime, pm25, temperature_2m, relative_humidity_2m, wind_speed_10m,
  wind_direction_10m, surface_pressure, precipitation
For models trained with --future weather, rows AFTER the last PM2.5 value (pm25 empty) are read as the
weather for the next 24 h. The samples (src/make_samples.py) contain such rows taken from ERA5 reanalysis;
the optional "Fetch forecast weather" button replaces them with a live Open-Meteo forecast.

"Live: type a city" mode (src/live.py): geocode a typed name, take the latest OpenAQ PM2.5 measurements and
Open-Meteo weather, and forecast with the 3-seed ensemble of the headline model (results/headline_decision.txt).
Needs internet and an OpenAQ key (OPENAQ_API_KEY, or paste it in the sidebar). The other modes stay offline.

The same rules apply in every mode:
- Band: the RAW q10..q90 interval. The conformal calibration fitted on the validation cities made held-out
  coverage worse for the headline model (83% -> 70%, results/FINAL_RESULTS.md section 5), so it is not applied.
- Onset warning: the evaluated cautious rule (alerts.onset_warnings): PM2.5 is below the threshold now and the
  90th-percentile forecast reaches it.
- Uploaded CSVs: latitude and longitude must be entered; they drive the solar-time and season features.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import live
from src.alerts import make_alert, onset_warnings
from src.clean import WEATHER_COLS, clean_pm25, fill_short_gaps
from src.evaluate import load_checkpoint, predict
from src.features import demean_features, drop_features
from src.forecast_weather import ForecastUnavailable, fetch_forecast
from src.utils import CHECKPOINTS, ROOT, get_device, load_config
from src.windows import latest_window

cfg = load_config()
H = cfg["window"]["output_hours"]
CITY_COORDS = {c["name"]: (c["lat"], c["lon"]) for c in cfg["cities"]}
st.set_page_config(page_title="PM2.5 Early Warning", layout="wide")
st.title("PM2.5 24-hour forecast with health-risk alert")
st.caption("SDG 3 (Good Health and Well-being) | SDG 13 (Climate Action)")


@st.cache_resource
def get_model(ckpt_path):
    """Load a checkpoint once per session."""
    return load_checkpoint(ckpt_path, cfg, get_device())


@st.cache_data(ttl=600, show_spinner=False)
def cached_geocode(name):
    """geocode() cached for 10 minutes."""
    return live.geocode(name)


@st.cache_data(ttl=600, show_spinner=False)
def cached_sensors(lat, lon, _key):
    """find_recent_sensors() cached for 10 minutes."""
    return live.find_recent_sensors(lat, lon, key=_key)


@st.cache_data(ttl=600, show_spinner=False)
def cached_hours(sensor_ids, _key):
    """fetch_last_hours() cached for 10 minutes."""
    return live.fetch_last_hours(list(sensor_ids), key=_key)


@st.cache_data(ttl=600, show_spinner=False)
def cached_weather(lat, lon):
    """fetch_recent_weather() cached for 10 minutes."""
    return live.fetch_recent_weather(lat, lon)


@st.cache_resource(show_spinner="Loading the headline model (3 seeds)...")
def cached_headline_models():
    """The three headline-model checkpoints, loaded once."""
    return live.headline_models()


ONSET_NOTE = ("Onset warning (cautious rule, as evaluated in results/FINAL_RESULTS.md section 6): PM2.5 is still "
              "below the threshold now and the 90th-percentile forecast reaches it within 24 h.")
COORDS_NOTE = ("Enter the city's latitude and longitude in the sidebar. The model uses local solar time (from the "
               "longitude) and the season (from the latitude); with missing or wrong coordinates these input features "
               "would be wrong, so no forecast is made until both are entered.")


def onset_table(last_pm, q50, q90):
    """One onset table for every mode, built with alerts.onset_warnings (the evaluated cautious rule).
    'q50 max' is shown for information only; it does not change the warning."""
    ws = onset_warnings(last_pm, q90, cfg["alerts"]["onset_thresholds"], median=q50)
    return pd.DataFrame([{"threshold (µg/m³)": w["threshold"], "now (µg/m³)": w["now"],
                          "q50 max": round(float(np.max(q50)), 1), "q90 max": w["q90_max"],
                          "onset warning": w["status"]} for w in ws])


def live_step(label, fn, *args):
    """Run one step; on failure show a clear message (and that the offline modes still work) and return None."""
    try:
        with st.spinner(label):
            return fn(*args)
    except live.LiveError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"{label.rstrip('.')} failed unexpectedly ({type(e).__name__}: {e}). {live.CSV_HINT}")
    return None


def render_live():
    """Draw the 'Live: type a city' page."""
    st.subheader("Live: type a city")
    st.info(live.NOTE_UNSEEN)
    key = os.environ.get("OPENAQ_API_KEY") or st.sidebar.text_input(
        "OpenAQ API key", type="password", help="Or set OPENAQ_API_KEY before starting Streamlit.") or None

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    query = c1.text_input("City name", key="live_query", placeholder="e.g. Toronto, Jakarta, Cairo")
    if c2.button("Search", key="live_search", use_container_width=True):
        st.session_state.pop("live_places", None)
        places = live_step("Looking up the place...", cached_geocode, query)
        if places:
            st.session_state["live_places"] = places
    places = st.session_state.get("live_places")
    if not places:
        st.caption("Type a city name and press Search. Needs internet and an OpenAQ API key; "
                   "the 'Sample file' and 'Upload CSV' modes work offline.")
        return

    if len(places) > 1:
        i = st.selectbox(f"{len(places)} places match - pick one", range(len(places)), key="live_pick",
                         format_func=lambda j: f"{places[j]['name']} | {places[j]['region'] or '-'} | "
                                               f"{places[j]['country']}  ({places[j]['lat']:.2f}, {places[j]['lon']:.2f})")
    else:
        i = 0
    place = places[i]
    lat, lon = round(place["lat"], 4), round(place["lon"], 4)
    st.write(f"**{place['label']}** ({lat:.3f}, {lon:.3f})")

    if not key:
        st.error("No OpenAQ API key: paste it in the sidebar, or set OPENAQ_API_KEY before starting Streamlit. "
                 + live.CSV_HINT)
        return
    sensors = live_step("Finding PM2.5 sensors that reported in the last 6 h...", cached_sensors, lat, lon, key)
    if not sensors:
        return
    got = live_step("Downloading the last 96 h of PM2.5...", cached_hours,
                    tuple(s["sensor_id"] for s in sensors), key)
    if not got:
        return
    pm, fetch_info = got
    wx = live_step("Downloading recent weather (Open-Meteo)...", cached_weather, lat, lon)
    if wx is None:
        return
    if live_step("Loading the model...", cached_headline_models) is None:
        return
    res = live_step("Cleaning, building the 72 h window and forecasting...", live.forecast_from_data,
                    pm, wx, lat, lon, place, sensors, fetch_info)
    if res is None:
        return

    q10, q50, q90, fut = res["q10"], res["q50"], res["q90"], res["times_utc"]
    st.subheader(f"24-hour forecast - {res['model']}")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    past, interp = res["past_pm"], res["interpolated"]
    ax.plot(past.index, past.values, color="#000000", label="observed (sensor average)")
    if interp.any():
        ax.scatter(past.index[interp], past[interp], s=14, color="#E69F00", zorder=3, label="interpolated hour")
    ax.fill_between(fut, q10, q90, color="#56B4E9", alpha=0.4, label="raw 10th-90th percentile")
    ax.plot(fut, q50, color="#0072B2", lw=2, label="forecast (median)")
    for thr, ls in zip(cfg["alerts"]["onset_thresholds"], ["--", "-."]):
        ax.axhline(thr, ls=ls, c="#D55E00", lw=1, label=f"{thr:g} µg/m³ threshold")
    ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_xlabel("time (UTC)"); ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=8)
    st.pyplot(fig)
    st.caption(live.NOTE_INTERVAL)

    alert = make_alert(q50, q90, cfg["alerts"]["high_threshold"])
    (st.error if alert["expected_category"] not in ("Good", "Moderate") else st.success)(alert["message"])
    st.write(f"Expected category: **{alert['expected_category']}** | worst plausible hour: "
             f"**{alert['worst_case_category']}** (from the raw 90th percentile)")
    st.write(ONSET_NOTE)
    st.table(onset_table(res["last_pm"], q50, q90))

    qd, rows = res["quality"], res["fetch_info"].get("rows_per_sensor", {})
    with st.container(border=True):
        st.markdown("**Data quality**")
        st.markdown("\n".join(
            f"- sensor {s['sensor_id']} ({s['location']}): **{s['distance_km']:.1f} km** away, last report "
            f"{s['last_utc']:%Y-%m-%d %H:%M} UTC, {rows.get(s['sensor_id'], 'no')} hourly values fetched"
            for s in res["sensors"]))
        failed = res["fetch_info"].get("failed")
        if failed:
            st.markdown(f"- sensors that failed to download (not used): {failed}")
        st.markdown(f"- last PM2.5 reading: **{qd['last_reading_utc']:%Y-%m-%d %H:00} UTC** "
                    f"({qd['age_hours']} h ago), {res['last_pm']:.1f} µg/m³\n"
                    f"- input window: {qd['window_start_utc']:%Y-%m-%d %H:00} to "
                    f"{qd['window_end_utc']:%Y-%m-%d %H:00} UTC (72 h)\n"
                    f"- hours interpolated in the window: **{qd['hours_interpolated']}** "
                    f"(gaps of at most {cfg['cleaning']['max_gap_hours']} h); hours removed by the range/flat-line "
                    f"rules: {qd['hours_removed_by_cleaning']}")
        st.caption(live.NOTE_WEATHER)
    with st.expander("Forecast table (UTC)"):
        st.dataframe(pd.DataFrame({"time (UTC)": fut, "q10": q10, "q50": q50, "q90": q90}).round(1),
                     hide_index=True)
    st.caption("General guidance only, not medical advice. AQI bands: see src/alerts.py.")


source = st.sidebar.radio("Input", ["Sample file", "Upload CSV", "Live: type a city"])
if source == "Live: type a city":
    st.sidebar.caption("Model: 3-seed ensemble of the headline model (results/headline_decision.txt); "
                       "the checkpoint selector applies to the other modes.")
    render_live()
    st.stop()

ckpts = sorted(CHECKPOINTS.glob("*.pt"))
if not ckpts:
    st.error("No trained model found in checkpoints/. Run `python -m src.train` first.")
    st.stop()
ckpt = st.sidebar.selectbox("Model checkpoint", ckpts, format_func=lambda p: p.name)
model, variant = get_model(ckpt)

samples = sorted((ROOT / "data" / "sample").glob("*.csv"))
city = None
if source == "Sample file" and samples:
    choice = st.sidebar.selectbox("City file", samples, format_func=lambda p: p.stem)
    raw, city = pd.read_csv(choice), choice.stem
elif source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV", type="csv")
    if up is None:
        st.info("Upload a CSV to continue.")
        st.stop()
    raw = pd.read_csv(up)
else:
    st.warning("No files in data/sample/. Run `py -m src.make_samples`, or upload a CSV.")
    st.stop()

# Sample files of configured cities get their coordinates from config.yaml. Anything else (uploads, unknown
# sample names) starts EMPTY: no silent 0,0 default, because lat/lon drive the solar-time and season features.
lat0, lon0 = CITY_COORDS.get(city, (None, None))
lat = st.sidebar.number_input("Latitude", value=lat0, min_value=-90.0, max_value=90.0, key=f"lat_{city}",
                              placeholder="required, e.g. 28.61",
                              help="city centre; used for the season (southern hemisphere = shifted 6 months)")
lon = st.sidebar.number_input("Longitude", value=lon0, min_value=-180.0, max_value=180.0, key=f"lon_{city}",
                              placeholder="required, e.g. 77.21", help="city centre; used for local solar time")
if lat is None or lon is None:
    st.warning(COORDS_NOTE)
    st.stop()

raw["datetime"] = pd.to_datetime(raw.iloc[:, 0] if "datetime" not in raw else raw["datetime"])
raw = raw.set_index("datetime").sort_index()
st.subheader("1. Input data (last 7 days)")
st.dataframe(raw.tail(168))

df = raw[["pm25"] + WEATHER_COLS].copy()
df["pm25"] = clean_pm25(df["pm25"], cfg["cleaning"])
df = fill_short_gaps(df, cfg["cleaning"]["max_gap_hours"])
st.subheader("2. After preprocessing")
st.write(f"Removed impossible/flat-line PM2.5 values, interpolated gaps of at most "
         f"{cfg['cleaning']['max_gap_hours']} h, added time and wind-direction features, then scaled.")

weather_note = None
if not model.n_future:
    df = df.loc[:df["pm25"].last_valid_index()]
else:
    t_last = df["pm25"].last_valid_index()
    weather_note = "weather for next 24 h (reanalysis in this demo)"
    key = f"fc_{city}_{t_last}_{lat}_{lon}"
    if st.sidebar.button("Fetch forecast weather (Open-Meteo)"):
        try:
            st.session_state[key] = fetch_forecast(lat, lon, t_last + pd.Timedelta(hours=1), H)
        except ForecastUnavailable as e:
            st.session_state[key] = None
            st.warning(f"Live forecast not available: {e}. Falling back to the weather rows in the file "
                       f"(reanalysis). Note: a live forecast only exists for recent data, not for the 2024 samples.")
    fc = st.session_state.get(key)
    if fc is not None:
        df = pd.concat([df.loc[:t_last], fc.assign(pm25=np.nan)[["pm25"] + WEATHER_COLS]])
        weather_note = "weather for next 24 h (live Open-Meteo forecast)"

try:
    win = latest_window(df, model.scaler, cfg["window"]["input_hours"], H, lat=lat, lon=lon,
                        need_future=bool(model.n_future), floor=model.scale_floor)
except ValueError as e:
    st.error(str(e))
    st.stop()
idx = win["index"]
if model.n_future:
    if win["future_mode"] == "forecast":
        st.info(f"This model also uses the NEXT 24 h of weather: {weather_note}.")
    else:
        st.warning("This model also uses the NEXT 24 h of weather, but the file has none after its last PM2.5 "
                   "value. HINDCAST demo: the input ends 24 h before the end of the file and the file's own "
                   "weather (ERA5 reanalysis) is used as a PERFECT weather forecast.")

X = drop_features(win["X"], model.drop) if model.drop else win["X"]
X = demean_features(X, model.demean) if model.demean else X
pred = predict(model, X, get_device(), X_future=win["X_future"],
               last_pm=win["last_pm"], pm_scale=win["pm_scale"])
band_label = "raw 10th-90th percentile"
pred = live.clip_quantiles(pred)
lo, med, hi = pred[0, :, 0], pred[0, :, 1], pred[0, :, -1]
future = pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=len(med), freq="h")

st.subheader("3. 24-hour forecast")
fig, ax = plt.subplots(figsize=(10, 3.5))
hist = df["pm25"].loc[:idx[-1]].tail(72)
ax.plot(hist.index, hist.values, color="#000000", label="observed")
if win["future_mode"] == "hindcast":
    actual = df["pm25"].loc[future[0]:future[-1]]
    ax.plot(actual.index, actual.values, color="#999999", ls=":", label="observed (hidden from model)")
ax.fill_between(future, lo, hi, color="#56B4E9", alpha=0.4, label=band_label)
ax.plot(future, med, color="#0072B2", lw=2, label="forecast (median)")
for thr, ls in zip(cfg["alerts"]["onset_thresholds"], ["--", "-."]):
    ax.axhline(thr, ls=ls, c="#D55E00", lw=1, label=f"{thr:g} µg/m³ threshold")
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_ylim(bottom=0); ax.legend(loc="upper left", fontsize=8)
st.pyplot(fig)
st.caption(live.NOTE_INTERVAL)

alert = make_alert(med, hi, cfg["alerts"]["high_threshold"])
st.subheader("4. Alert")
(st.error if alert["expected_category"] not in ("Good", "Moderate") else st.success)(alert["message"])
st.write(f"Expected category: **{alert['expected_category']}** | worst plausible hour: "
         f"**{alert['worst_case_category']}** (from the raw 90th percentile)")

st.write(ONSET_NOTE)
st.table(onset_table(float(win["last_pm"][0]), med, hi))
st.caption("General guidance only, not medical advice. AQI bands: see src/alerts.py.")

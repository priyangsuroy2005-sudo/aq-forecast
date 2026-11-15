"""Streamlit demo: a 24-hour PM2.5 forecast with the EPA band, who is affected, what to do and how confident it is.

Run from the project root:   streamlit run src/app/dashboard.py     (sample mode works fully offline)

Model (every mode): the 3-seed baseline LSTM ensemble WITHOUT shrinkage, raw 80% band (src/live.py demo_models:
config.yaml "demo", checked against results/headline_decision_v1_1.txt). The pre-registered headline in the report
adds shrinkage toward persistence; see docs/V1_1_PROTOCOL.md change log 2026-11-15 for why the demo does not.

Modes:
- Sample file / Upload CSV: hourly rows with columns datetime, pm25, temperature_2m, relative_humidity_2m,
  wind_speed_10m, wind_direction_10m, surface_pressure, precipitation (rows after the last PM2.5 value are ignored:
  the demo model uses past weather only). Uploaded CSVs need latitude and longitude (solar time and season inputs).
- Live: type a city (src/live.py): latest OpenAQ PM2.5 + Open-Meteo weather; needs internet and OPENAQ_API_KEY.

Page, top to bottom: 1 headline card (band of the forecast PEAK of the median), 2 chart + hourly band strip + map,
3-6 collapsible: who is affected, what to do, how confident, about. Unchanged rules: every quantile is clipped at
0 ug/m3, and the single onset rule is alerts.onset_warnings (the cautious rule on the raw 90th percentile).
Band limits: src/alerts.py. Health text: src/app/band_text.py (quoted EPA/AirNow text only).
"""
import html
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Patch, Rectangle

from src import live
from src.alerts import BANDS, onset_warnings
from src.app.band_text import BAND_STYLE, BAND_TEXT, SOURCES, SOURCES_NOTE, band_key, band_of
from src.clean import WEATHER_COLS, clean_pm25, fill_short_gaps
from src.evaluate import prepare_inputs
from src.utils import ROOT, load_config
from src.windows import latest_window

cfg = load_config()
H = cfg["window"]["output_hours"]
CITY_COORDS = {c["name"]: (c["lat"], c["lon"]) for c in cfg["cities"]}
TEST_CITIES = [c.replace("_", " ").title() for c in (cfg.get("held_out") or [])]
st.set_page_config(page_title="PM2.5 Early Warning", layout="wide")
st.title("PM2.5 24-hour forecast with health-risk band")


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


@st.cache_resource(show_spinner="Loading the model (3 seeds)...")
def cached_demo_models():
    """The three checkpoints of the demo model, loaded once."""
    return live.demo_models()


ONSET_NOTE = ("Onset check (cautious rule, as evaluated in the report): PM2.5 is still below the threshold now and "
              "the raw 90th-percentile forecast reaches it within 24 h.")
COORDS_NOTE = ("Enter the city's latitude and longitude in the sidebar. The model uses local solar time (from the "
               "longitude) and the season (from the latitude); with missing or wrong coordinates these input features "
               "would be wrong, so no forecast is made until both are entered.")
AQI_NOTE = "Hourly values are compared with the EPA PM2.5 AQI bands; the AQI is normally a 24-hour average"
FIRST_HOURS_NOTE = "Forecasts for the first hours are close to simply repeating the last measured value."
COVERAGE = live.raw_coverage_on_test_cities()


def onset_table(last_pm, q50, q90):
    """One onset table for every mode, built with alerts.onset_warnings (the evaluated cautious rule).
    'q50 max' is shown for information only; it does not change the warning."""
    ws = onset_warnings(last_pm, q90, cfg["alerts"]["onset_thresholds"], median=q50)
    return pd.DataFrame([{"threshold (µg/m³)": w["threshold"], "now (µg/m³)": w["now"],
                          "q50 max": round(float(np.max(q50)), 1), "q90 max": w["q90_max"],
                          "onset warning": w["status"]} for w in ws]), ws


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


def coverage_note():
    """Section 5 coverage sentence; the number is read from results/FINAL_RESULTS_v1_1.md, never typed here."""
    if COVERAGE is None:
        return "The test-city coverage of the 80% band could not be read from results/FINAL_RESULTS_v1_1.md."
    return (f"On the three test cities, the raw 80% band covered {100 * COVERAGE:.0f}% of observed values "
            "(nominal 80%).")


# ------------------------------------------------------------------------------------------------- 1. headline card
def headline_card(fc):
    """Band of the forecast PEAK of the median, as colour AND text, with peak, current value and onset warning."""
    q50 = fc["q50"]
    k = int(np.argmax(q50))
    peak, t_peak = float(q50[k]), fc["times"][k]
    band = band_of(peak)
    style, text = BAND_STYLE[band], BAND_TEXT[band]
    st.subheader("1. Next 24 hours")
    st.markdown(
        f'<div style="background:{style["color"]};color:{style["text"]};padding:14px 18px;border-radius:8px;'
        f'border:2px solid #333333">'
        f'<div style="font-size:0.95em">Forecast peak in the next 24 h (median), EPA band:</div>'
        f'<div style="font-size:1.9em;font-weight:700">{html.escape(band)}</div>'
        f'<div style="margin:4px 0 8px 0">{html.escape(text["meaning"])}</div>'
        f'<div><b>Peak:</b> {peak:.1f} µg/m³ at {t_peak:%Y-%m-%d %H:00} UTC (hour +{k + 1}) &nbsp;|&nbsp; '
        f'<b>Now:</b> {fc["last_pm"]:.1f} µg/m³ ({html.escape(band_of(fc["last_pm"]))})</div></div>',
        unsafe_allow_html=True)
    st.markdown(f"Forecast peak band: **{band}** · peak {peak:.1f} µg/m³ at hour +{k + 1} · "
                f"now {fc['last_pm']:.1f} µg/m³")
    table, ws = onset_table(fc["last_pm"], q50, fc["q90"])
    for w in ws:
        if w["warning"]:
            st.warning(f"Onset warning at {w['threshold']:g} µg/m³ ({band_of(w['threshold'])}): {w['status']}.")
    st.caption(ONSET_NOTE)
    st.table(table)
    return band


# ------------------------------------------------------------------------------------- 2. chart, hourly strip, map
def forecast_chart(fc, compare):
    """Median + raw 80% band over the EPA band zones, optional persistence line, one coloured cell per hour."""
    times, q10, q50, q90, past = fc["times"], fc["q10"], fc["q50"], fc["q90"], fc["past"]
    top = max(12.0, float(np.nanmax([past.max() if len(past) else 0, q90.max(), fc["last_pm"]])) * 1.15)
    fig, (ax, sx) = plt.subplots(2, 1, figsize=(10, 4.6), gridspec_kw={"height_ratios": [5, 0.7]})
    lower, handles = 0.0, []
    for limit, cat, _ in BANDS:
        b = band_key(cat)
        if lower < top:
            ax.axhspan(lower, min(limit, top), color=BAND_STYLE[b]["color"], alpha=0.22, lw=0)
        handles.append(Patch(color=BAND_STYLE[b]["color"], alpha=0.6, label=f"{BAND_STYLE[b]['short']} = {b}"))
        lower = limit
    if len(past):
        ax.plot(past.index, past.values, color="#000000", lw=1.5, label="observed (last 72 h)")
    interp = fc.get("interpolated")
    if interp is not None and interp.any():
        ax.scatter(past.index[interp], past[interp], s=14, color="#444444", marker="x", zorder=3,
                   label="interpolated hour")
    ax.fill_between(times, q10, q90, color="#0072B2", alpha=0.25, label="raw 80% band (10th-90th percentile)")
    ax.plot(times, q50, color="#0072B2", lw=2.2, label="forecast (median)")
    if compare:
        ax.plot(times, np.full(len(times), fc["last_pm"]), color="#000000", ls="--", lw=1.5,
                label="persistence (last observed value repeated)")
    ax.set_ylim(0, top)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_xlabel("time (UTC)")
    leg1 = ax.legend(loc="upper left", fontsize=7)
    ax.add_artist(leg1)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6.5, title="EPA bands",
              title_fontsize=7, frameon=False)
    for h, v in enumerate(q50):
        b = band_of(v)
        sx.add_patch(Rectangle((h, 0), 1, 1, facecolor=BAND_STYLE[b]["color"], edgecolor="white"))
        sx.text(h + 0.5, 0.5, BAND_STYLE[b]["short"], ha="center", va="center", fontsize=6,
                color=BAND_STYLE[b]["text"])
    sx.set_xlim(0, len(q50))
    sx.set_ylim(0, 1)
    sx.set_yticks([])
    sx.set_xticks(np.arange(0, len(q50), 3) + 0.5, [f"+{h + 1}" for h in range(0, len(q50), 3)], fontsize=7)
    sx.set_xlabel("hour ahead: EPA band of the median forecast", fontsize=8)
    fig.tight_layout()
    return fig


def strip_and_map(fc, mode):
    """Section 2: chart with the persistence toggle, the hourly band table and the location map."""
    st.subheader("2. Hour by hour")
    compare = st.toggle("Compare with persistence", key=f"persist_{mode}",
                        help="Overlay what simply repeating the last observed value would forecast.")
    fig = forecast_chart(fc, compare)
    st.pyplot(fig)
    plt.close(fig)
    if fc.get("lat") is not None and fc.get("lon") is not None:
        st.caption(f"Location: {fc['label']} ({fc['lat']:.3f}, {fc['lon']:.3f})")
        st.map(pd.DataFrame({"lat": [float(fc["lat"])], "lon": [float(fc["lon"])]}), zoom=8, height=260)


# --------------------------------------------------------------------------------------------- 3-6. expanders
def who_affected(band):
    with st.expander("3. Who is affected", expanded=True):
        st.markdown(BAND_TEXT[band]["meaning"])
        st.markdown(BAND_TEXT[band]["sensitive_groups"])


def what_to_do(band):
    with st.expander("4. What to do", expanded=True):
        st.markdown(f"For the forecast peak band, **{band}** (EPA Air Quality Guide for Particle Pollution):")
        lines = []
        for who, sentences in BAND_TEXT[band]["advice"]:
            body = " ".join(sentences)
            lines.append(f"- **{who}:** {body}" if who else f"- {body}")
        st.markdown("\n".join(lines))


def how_confident(fc):
    with st.expander("5. How confident is this", expanded=False):
        width = fc["q90"] - fc["q10"]
        k = int(np.argmax(fc["q50"]))
        st.markdown(f"- Width of the 80% band: **{width.mean():.1f} µg/m³** on average over the 24 hours, "
                    f"{width[k]:.1f} µg/m³ at the peak hour. The band runs from the raw 10th to the raw 90th "
                    "percentile of the forecast.")
        if width.mean() > max(float(fc["q50"].mean()), 1e-9):
            st.markdown("- The band is wide compared with the forecast itself: the real values could be well above "
                        "or below the median line.")
        st.markdown(f"- {FIRST_HOURS_NOTE}")
        st.markdown(f"- {coverage_note()}")
        st.caption(live.NOTE_INTERVAL)


def about(fc, extra=None):
    with st.expander("6. About this forecast", expanded=False):
        st.markdown(
            "- Data: PM2.5 from OpenAQ ground sensors; weather from Open-Meteo.\n"
            f"- Model: {fc['model']}: a 3-seed ensemble (seeds 42, 43, 44) of the baseline LSTM, raw 80% band.\n"
            f"- {live.NOTE_MODEL}\n"
            "- Limits: PM2.5 only. In live mode the weather comes from a forecast model (Open-Meteo), while "
            "training used ERA5 reanalysis. An unseen city is not formally evaluated unless it is "
            + (", ".join(TEST_CITIES[:-1]) + " or " + TEST_CITIES[-1] if len(TEST_CITIES) > 1
               else "".join(TEST_CITIES)) + ".\n"
            f"- {AQI_NOTE}.\n"
            "- SDG 3 (Good Health and Well-being) | SDG 13 (Climate Action)\n"
            "- Not medical advice.")
        st.markdown("Sources: " + " · ".join(f"[{name}]({url})" for name, url in SOURCES))
        st.caption(SOURCES_NOTE)
        if extra:
            extra()


def render_forecast(fc, mode, extra=None):
    """The whole result page for one forecast (every mode)."""
    band = headline_card(fc)
    strip_and_map(fc, mode)
    who_affected(band)
    what_to_do(band)
    how_confident(fc)
    about(fc, extra)


# ------------------------------------------------------------------------------------------------------ live mode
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
    if live_step("Loading the model...", cached_demo_models) is None:
        return
    res = live_step("Cleaning, building the 72 h window and forecasting...", live.forecast_from_data,
                    pm, wx, lat, lon, place, sensors, fetch_info)
    if res is None:
        return

    fc = {"label": place["label"], "lat": lat, "lon": lon, "times": res["times_utc"], "q10": res["q10"],
          "q50": res["q50"], "q90": res["q90"], "last_pm": res["last_pm"], "past": res["past_pm"],
          "interpolated": res["interpolated"], "model": res["model"]}

    def data_quality():
        qd, rows = res["quality"], res["fetch_info"].get("rows_per_sensor", {})
        st.markdown("**Data quality (live)**")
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
        st.markdown("**Forecast table (UTC)**")
        st.dataframe(pd.DataFrame({"time (UTC)": res["times_utc"],
                                   **{k: np.round(res[k].astype(float), 1) for k in ("q10", "q50", "q90")}}),
                     hide_index=True)

    render_forecast(fc, "live", data_quality)


# ------------------------------------------------------------------------------------------- sample / upload mode
source = st.sidebar.radio("Input", ["Sample file", "Upload CSV", "Live: type a city"])
st.sidebar.caption("Model: 3-seed baseline LSTM ensemble without shrinkage, raw 80% band "
                   "(config.yaml demo; results/headline_decision_v1_1.txt).")
if source == "Live: type a city":
    render_live()
    st.stop()

try:
    hm = cached_demo_models()
except live.LiveError as e:
    st.error(str(e))
    st.stop()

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
df = raw[["pm25"] + WEATHER_COLS].copy()
df["pm25"] = clean_pm25(df["pm25"], cfg["cleaning"])
df = fill_short_gaps(df, cfg["cleaning"]["max_gap_hours"])
df = df.loc[:df["pm25"].last_valid_index()]          # the demo model uses past weather only


def sample_window(model):
    """The same window code as training (latest_window + the checkpoint's own scaler, floor and demean)."""
    w = latest_window(df, model.scaler, cfg["window"]["input_hours"], H, lat=lat, lon=lon, need_future=False,
                      floor=model.scale_floor)
    return {**w, "X": prepare_inputs(model, w["X"])}


try:
    q, _, win = live.ensemble_forecast(hm["models"], sample_window)
except ValueError as e:
    st.error(str(e))
    st.stop()
idx = win["index"]
fc = {"label": city or "uploaded file", "lat": lat, "lon": lon,
      "times": pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=len(q), freq="h"),
      "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, -1], "last_pm": float(win["last_pm"][0]),
      "past": df["pm25"].loc[:idx[-1]].tail(72),
      "model": f"{hm['variant']} (ensemble of seeds {','.join(map(str, hm['seeds']))})"}


def input_data():
    st.markdown("**Input data (last 7 days) and preprocessing**")
    st.caption(f"Removed impossible/flat-line PM2.5 values, interpolated gaps of at most "
               f"{cfg['cleaning']['max_gap_hours']} h, added time and wind-direction features, then scaled.")
    st.dataframe(raw.tail(168))


render_forecast(fc, source.split()[0].lower(), input_data)

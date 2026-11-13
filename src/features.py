"""Feature engineering. FEATURE_COLS defines the exact model input; pm25 MUST stay first."""
import numpy as np

FEATURE_COLS = [
    "pm25",
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "surface_pressure", "precipitation",
    "wind_dir_sin", "wind_dir_cos",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
]
TARGET_INDEX = 0

DROP_GROUPS = {"month": ["month_sin", "month_cos"], "pressure": ["surface_pressure"],
               "temperature": ["temperature_2m"], "humidity": ["relative_humidity_2m"],
               "hour": ["hour_sin", "hour_cos"]}


def drop_features(X, groups):
    """Return a copy of scaled array X (..., len(FEATURE_COLS)) with the features in `groups` set to 0."""
    X = X.copy()
    for g in groups:
        for col in DROP_GROUPS[g]:
            X[..., FEATURE_COLS.index(col)] = 0.0
    return X


DEMEAN_GROUPS = {"pressure": ["surface_pressure"], "temperature": ["temperature_2m"],
                 "humidity": ["relative_humidity_2m"]}


def demean_features(X, groups):
    """Return a copy of scaled windows X (N, T, F) with each listed feature's per-window time mean subtracted."""
    X = X.copy()
    for g in groups:
        for col in DEMEAN_GROUPS[g]:
            i = FEATURE_COLS.index(col)
            X[..., i] -= X[..., i].mean(axis=-1, keepdims=True)
    return X


PM_SCALE_FLOOR = 3.0


def window_pm_stats(pm_past):
    """pm_past: (..., input_hours) RAW PM2.5 (ug/m3) of the INPUT hours only.

    Returns (last_pm, pm_scale). Only the past 72 h are used, so nothing about the target leaks in.
    std uses ddof=0 (population std of those 72 values). No parameter is fitted on any dataset:
    each window is scaled by its own history, so a dirty city (std ~ 50) and a clean city (std ~ 3)
    produce targets of similar size and the loss is no longer dominated by the dirtiest cities.
    """
    pm_past = np.asarray(pm_past, dtype="float64")
    last_pm = pm_past[..., -1]
    pm_scale = np.maximum(pm_past.std(axis=-1), PM_SCALE_FLOOR)
    return last_pm.astype("float32"), pm_scale.astype("float32")


FUTURE_ABS = ["wind_speed_10m", "precipitation", "wind_dir_sin", "wind_dir_cos"]
FUTURE_DELTA = ["relative_humidity_2m", "temperature_2m", "surface_pressure"]
FUTURE_TIME = ["hour_sin", "hour_cos"]
FUTURE_COLS = FUTURE_ABS + [f"d_{c}" for c in FUTURE_DELTA] + FUTURE_TIME
assert not any("pm" in c for c in FUTURE_COLS), "PM2.5 leaked into FUTURE_COLS"


def future_block(feat_arrays, t_pos, out_len):
    """Unscaled future covariates for windows whose LAST INPUT HOUR is row t_pos.

    feat_arrays: dict column -> 1-D numpy array (rows = consecutive hours, from add_features()).
    t_pos:       int array (N,) row index of the last input hour t of each window.
    Returns (N, out_len, len(FUTURE_COLS)); lead hour h=1..out_len uses row t_pos + h.
    """
    t_pos = np.asarray(t_pos)
    rows = t_pos[:, None] + np.arange(1, out_len + 1)[None, :]
    parts = [feat_arrays[c][rows] for c in FUTURE_ABS]
    parts += [feat_arrays[c][rows] - feat_arrays[c][t_pos][:, None] for c in FUTURE_DELTA]
    parts += [feat_arrays[c][rows] for c in FUTURE_TIME]
    return np.stack(parts, axis=-1).astype("float32")


def add_features(df, lat=0.0, lon=0.0):
    """Add cyclical time and wind-direction features. The index is UTC; the hour features use the
    city's local SOLAR time (UTC + lon/15 h) and the month features are hemisphere-adjusted seasons
    (shifted by 6 months when lat < 0), so hour 12 = solar noon and season 0 = January in the north /
    July in the south (both mid-winter) everywhere. Column names are unchanged (note this in the report)."""
    df = df.copy()
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_dir_sin"], df["wind_dir_cos"] = np.sin(rad), np.cos(rad)
    hour = (df.index.hour + df.index.minute / 60 + lon / 15) % 24
    season = (df.index.month - 1 + (6 if lat < 0 else 0)) % 12
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * season / 12), np.cos(2 * np.pi * season / 12)
    return df

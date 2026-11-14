"""Normalise (train statistics only) and build sliding windows -> data/processed/<group>.npz

Groups (see split.py): train, same_val, same_test, valcity, heldout.
Each .npz holds (N = number of windows):
  X          (N, input_hours, n_features)  scaled inputs (past 72 h, PM2.5 + weather + time)
  y          (N, output_hours)             scaled PM2.5 target (next 24 h)
  city       (N,)                          city name
  end_time   (N,)                          timestamp (UTC) of the LAST input hour t
  last_pm    (N,)                          RAW PM2.5 (ug/m3) at hour t                  [Change C]
  pm_std     (N,)                          std of RAW PM2.5 over the 72 input h (ug/m3) [v1.1]
             v1 files stored pm_scale = max(std, 3) instead. Since v1.1 the floor is applied when loading:
             pm_scale = max(pm_std, floor), floor from the checkpoint (features.pm_scale_from), so the floor
             can be tuned without rebuilding the windows.
  X_future   (N, output_hours, n_future)   scaled weather for hours t+1..t+24           [Change G]
  future_cols (n_future,)                  names of the X_future columns
scaler.json stores mean/std of the inputs (and, under "future", of X_future) so values can be converted back.

LEAKAGE RULES enforced here:
- Both scalers are fit on the TRAINING cities' TRAINING slice only (never same_val/same_test/valcity/heldout).
- last_pm / pm_std use only that window's own 72 input hours (nothing is fitted on any dataset).
- X_future contains weather only (no PM2.5). It is ERA5 reanalysis = a "perfect" weather forecast.

Run:  python -m src.windows
"""
import json

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.features import (FEATURE_COLS, FUTURE_ABS, FUTURE_COLS, FUTURE_DELTA, PM_SCALE_FLOOR, TARGET_INDEX,
                          add_features, future_block, scale_from_std, window_pm_std)
from src.split import GROUPS, split_cities
from src.utils import INTERIM, PROCESSED, load_config

LEGACY_SETS = ["val", "test_seen", "val_unseen", "test_unseen"]


def fit_scaler(train_frames):
    """Mean/std of every input feature over the TRAINING slices only. Also records which rows were used
    (first/last timestamp per city) so sanity_checks.py can prove no later (val/test) row was included."""
    data = pd.concat([f[FEATURE_COLS] for f in train_frames.values()])
    mean, std = data.mean().to_numpy().copy(), data.std().to_numpy().copy()
    std[std == 0] = 1.0
    fit_rows = {c: [str(f.index[0]), str(f.index[-1])] for c, f in train_frames.items()}
    return {"mean": mean.tolist(), "std": std.tolist(), "columns": FEATURE_COLS, "fit_rows": fit_rows}


def apply_scaler(df, scaler):
    """Scale features with a fitted scaler."""
    out = df[FEATURE_COLS].copy()
    out[:] = (out.to_numpy() - np.array(scaler["mean"])) / np.array(scaler["std"])
    return out


def fit_future_scaler(train_future_blocks):
    """Mean/std of each future covariate, pooled over all training windows and all 24 lead hours.
    Same idea as fit_scaler: statistics come from training windows only."""
    data = np.concatenate(train_future_blocks).reshape(-1, len(FUTURE_COLS)).astype("float64")
    mean, std = data.mean(axis=0), data.std(axis=0)
    std[std == 0] = 1.0
    return {"mean": mean.tolist(), "std": std.tolist(), "columns": FUTURE_COLS}


def apply_future_scaler(Xf_raw, fscaler):
    """Scale a future-weather block with its fitted scaler."""
    return ((Xf_raw - np.array(fscaler["mean"])) / np.array(fscaler["std"])).astype("float32")


def build_windows(feat_df, scaler, in_len, out_len, stride):
    """All windows of one city slice. Returns a dict of arrays (future block still UNSCALED, because the
    future scaler can only be fitted after the training windows exist)."""
    df = feat_df.asfreq("1h")
    n = len(df) - in_len - out_len + 1
    if n <= 0:
        return None
    scaled = apply_scaler(df, scaler).to_numpy(dtype="float32")
    starts = np.arange(0, n, stride)
    t_pos = starts + in_len - 1
    X = sliding_window_view(scaled, in_len, axis=0)[starts].transpose(0, 2, 1)
    y = sliding_window_view(scaled[:, TARGET_INDEX], out_len)[starts + in_len]
    pm_raw = df["pm25"].to_numpy(dtype="float64")
    last_pm, pm_std = window_pm_std(sliding_window_view(pm_raw, in_len)[starts])
    cols = {c: df[c].to_numpy(dtype="float64") for c in df.columns}
    Xf_raw = future_block(cols, t_pos, out_len)
    ok = (~np.isnan(X).any(axis=(1, 2)) & ~np.isnan(y).any(axis=1) & ~np.isnan(Xf_raw).any(axis=(1, 2)))
    return {"X": np.ascontiguousarray(X[ok]), "y": np.ascontiguousarray(y[ok]),
            "last_pm": last_pm[ok], "pm_std": pm_std[ok], "Xf_raw": Xf_raw[ok],
            "end_time": df.index.values[t_pos][ok]}


def latest_window(df, scaler, in_len, out_len=24, lat=0.0, lon=0.0, need_future=False, floor=PM_SCALE_FLOOR):
    """Most recent input window for one city, ready for a model (used by the dashboard and live mode).
    floor: window-scale floor of the model that will use the window (checkpoint `scale_floor`; v1 = 3.0).

    need_future=False: old behaviour - the last `in_len` rows of the file.
    need_future=True : the input ends at the last hour with an observed PM2.5. If the file has the next
      `out_len` hours of weather after that (a real weather forecast pasted in), that is the future block
      ("forecast" mode). Otherwise we step back `out_len` hours and use the file's own ERA5 weather as a
      perfect forecast ("hindcast" mode) - only for demos, and the dashboard says so.
    """
    feats = add_features(df, lat=lat, lon=lon).asfreq("1h")
    mode = None
    if not need_future:
        end = len(feats) - 1
    else:
        end = feats.index.get_loc(feats["pm25"].last_valid_index())
        nxt = feats.iloc[end + 1:end + 1 + out_len]
        if len(nxt) == out_len and not nxt[FUTURE_ABS + FUTURE_DELTA].isna().any().any():
            mode = "forecast"
        else:
            end, mode = end - out_len, "hindcast"
    scaled = apply_scaler(feats, scaler).iloc[max(end - in_len + 1, 0):end + 1]
    if len(scaled) < in_len or scaled.isna().any().any():
        where = "at the end of the data" if mode != "hindcast" else \
            f"ending {out_len} h before the end of the file (hindcast mode: no future weather rows in the file)"
        raise ValueError(f"Need {in_len} consecutive hours with no missing values {where}.")
    last_pm, pm_std = window_pm_std(feats["pm25"].to_numpy()[end - in_len + 1:end + 1][None])
    out = {"X": scaled.to_numpy(dtype="float32")[None], "index": scaled.index,
           "last_pm": last_pm, "pm_std": pm_std, "pm_scale": scale_from_std(pm_std, floor), "X_future": None, "future_mode": mode}
    if need_future:
        cols = {c: feats[c].to_numpy(dtype="float64") for c in feats.columns}
        Xf = future_block(cols, np.array([end]), out_len)
        if np.isnan(Xf).any():
            raise ValueError(f"Need {out_len} hours of weather after the input window.")
        out["X_future"] = apply_future_scaler(Xf, scaler["future"])
    return out


def main():
    """Build the window files (data/processed/<group>.npz) and the scaler."""
    cfg = load_config()
    w = cfg["window"]
    frames = {}
    for city in cfg["cities"]:
        path = INTERIM / f"{city['name']}.csv"
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            frames[city["name"]] = add_features(df, lat=city["lat"], lon=city["lon"])
    if not frames:
        raise SystemExit("No cleaned files in data/interim. Run `python -m src.clean` first.")

    splits = split_cities(frames, cfg)
    scaler = fit_scaler(splits["train"])

    built = {g: {} for g in GROUPS}
    for g, city_frames in splits.items():
        for city, df in city_frames.items():
            b = build_windows(df, scaler, w["input_hours"], w["output_hours"], w["stride"])
            if b is not None and len(b["X"]):
                built[g][city] = b

    scaler["future"] = fit_future_scaler([b["Xf_raw"] for b in built["train"].values()])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED / "scaler.json", "w") as f:
        json.dump(scaler, f)

    legacy = [s for s in LEGACY_SETS if (PROCESSED / f"{s}.npz").exists()]
    if legacy:
        print(f"WARNING: old-style files {legacy} in data/processed are no longer used (new names: {GROUPS}).")

    for g in GROUPS:
        if not built[g]:
            (PROCESSED / f"{g}.npz").unlink(missing_ok=True)
            print(f"{g:10s} windows:       0  (no cities)")
            continue
        parts = list(built[g].items())
        cat = lambda k: np.concatenate([b[k] for _, b in parts])
        city = np.concatenate([np.array([c] * len(b["X"])) for c, b in parts])
        np.savez_compressed(
            PROCESSED / f"{g}.npz", X=cat("X"), y=cat("y"), city=city, end_time=cat("end_time"),
            last_pm=cat("last_pm"), pm_std=cat("pm_std"),
            X_future=apply_future_scaler(cat("Xf_raw"), scaler["future"]), future_cols=np.array(FUTURE_COLS))
        print(f"{g:10s} windows: {len(city):7d}  cities: {sorted(built[g])}")

    print("\nmedian pm_std (ug/m3) per city, over all its windows (pm_scale = max(pm_std, floor) at use time):")
    per_city = {}
    for g in GROUPS:
        for c, b in built[g].items():
            kind = "train city" if g in ("train", "same_val", "same_test") else g
            per_city.setdefault((c, kind), []).append(b["pm_std"])
    for (c, kind), arrs in sorted(per_city.items(), key=lambda kv: -np.median(np.concatenate(kv[1]))):
        print(f"  {c:14s} {kind:10s} {np.median(np.concatenate(arrs)):7.2f}")


if __name__ == "__main__":
    main()

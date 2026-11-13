"""Leakage, alignment and shape checks. Prints PASS/FAIL per check; exit code 1 if anything fails.

Run (after src.clean and src.windows):   py -m src.sanity_checks

Where possible each check RECOMPUTES the quantity with independent code from the cleaned data
(data/interim) and compares with what windows.py saved, instead of trusting the pipeline's own functions.
The held-out test windows are never loaded here (only their city names are read).
"""
import json
import sys
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.features import FEATURE_COLS, FUTURE_COLS, PM_SCALE_FLOOR, add_features
from src.models import build_model, to_ugm3_quantiles
from src.split import split_cities
from src.utils import INTERIM, PROCESSED, load_config, set_seed
from src.windows import build_windows, fit_future_scaler, fit_scaler

RESULTS = []
CHECK_GROUPS = ["train", "same_val", "same_test", "valcity"]


def check(name):
    """Decorator that registers a named sanity check and records PASS/FAIL."""
    def wrap(fn):
        def run():
            try:
                msg = fn()
                RESULTS.append((name, True))
                print(f"PASS  {name}" + (f"  -- {msg}" if msg else ""))
            except Exception as e:
                RESULTS.append((name, False))
                print(f"FAIL  {name}  -- {type(e).__name__}: {e}")
                traceback.print_exc(limit=2)
        return run
    return wrap


CFG = load_config()
HELD, VALC = set(CFG.get("held_out") or []), set(CFG.get("val_cities") or [])
with open(PROCESSED / "scaler.json") as f:
    SCALER = json.load(f)
FRAMES = {}
for c in CFG["cities"]:
    p = INTERIM / f"{c['name']}.csv"
    if p.exists():
        FRAMES[c["name"]] = add_features(pd.read_csv(p, index_col=0, parse_dates=True), lat=c["lat"], lon=c["lon"])
SPLITS = split_cities(FRAMES, CFG)
_cache = {}


def group(g):
    """Load a window group (cached); refuses the heldout group."""
    if g == "heldout":
        raise RuntimeError("sanity checks must not load heldout windows")
    if g not in _cache:
        d = np.load(PROCESSED / f"{g}.npz")
        _cache[g] = {k: d[k] for k in d.files}
    return _cache[g]


def sample_windows(n, seed):
    """Pick n random (group, index) windows from the checked groups."""
    rng = np.random.default_rng(seed)
    picks = []
    for _ in range(n):
        g = CHECK_GROUPS[rng.integers(len(CHECK_GROUPS))]
        picks.append((g, int(rng.integers(len(group(g)["y"])))))
    return picks


@check("1. no train/same_val/same_test window comes from a held_out or val city")
def no_city_leak():
    """Validation and test cities never appear in the training groups."""
    city = lambda g: set(np.load(PROCESSED / f"{g}.npz")["city"].tolist())
    for g in ["train", "same_val", "same_test"]:
        bad = city(g) & (HELD | VALC)
        assert not bad, f"{g} contains {bad}"
    assert city("valcity") <= VALC, "valcity contains a non-validation city"
    assert city("heldout") <= HELD, "heldout contains a non-held-out city"
    return f"train cities = {sorted(city('train'))}"


@check("2. scalers + pm_scale fitted without val/test/held-out data")
def scaler_train_only():
    """The saved scaler equals a refit on the training cities only."""
    ref = fit_scaler(SPLITS["train"])
    assert np.allclose(ref["mean"], SCALER["mean"]) and np.allclose(ref["std"], SCALER["std"]), \
        "saved input scaler differs from a train-only refit"
    assert set(SCALER["fit_rows"]) == set(SPLITS["train"]), "scaler fitted on a non-training city"
    for c, (_, last) in SCALER["fit_rows"].items():
        assert pd.Timestamp(last) < SPLITS["same_val"][c].index[0], f"{c}: scaler saw same_val rows"
    leaky = fit_scaler({**SPLITS["train"], **SPLITS["valcity"]})
    assert not np.allclose(leaky["mean"], SCALER["mean"]), "check is not sensitive"
    w = CFG["window"]
    blocks = [b["Xf_raw"] for df in SPLITS["train"].values()
              if (b := build_windows(df, SCALER, w["input_hours"], w["output_hours"], w["stride"])) is not None]
    fref = fit_future_scaler(blocks)
    assert np.allclose(fref["mean"], SCALER["future"]["mean"], atol=1e-6) and \
        np.allclose(fref["std"], SCALER["future"]["std"], atol=1e-6), "future scaler differs from train-only refit"
    return f"input+future scaler match train-only refit; pm_scale floor = {PM_SCALE_FLOOR} (constant, not fitted)"


@check("3. alignment: X ends at end_time, X_future rows = end_time+1h..+24h (30 random windows)")
def alignment():
    """Saved windows match the cleaned hourly data at the right timestamps."""
    in_len, out_len = CFG["window"]["input_hours"], CFG["window"]["output_hours"]
    m, s = np.array(SCALER["mean"]), np.array(SCALER["std"])
    fm, fs = np.array(SCALER["future"]["mean"]), np.array(SCALER["future"]["std"])
    one_h = pd.Timedelta(hours=1)
    for g, i in sample_windows(30, seed=0):
        d = group(g)
        city, T = str(d["city"][i]), pd.Timestamp(d["end_time"][i])
        df = FRAMES[city]
        past = df.loc[T - (in_len - 1) * one_h:T]
        fut = df.loc[T + one_h:T + out_len * one_h]
        assert len(past) == in_len and past.index[-1] == T, f"{city} {T}: input block does not end at end_time"
        expected = pd.date_range(T + one_h, periods=out_len, freq="h")
        assert fut.index.equals(expected), f"{city} {T}: future rows are not end_time+1h..+{out_len}h"
        assert np.allclose((past[FEATURE_COLS].to_numpy() - m) / s, d["X"][i], atol=1e-4), f"{city} {T}: X mismatch"
        assert np.allclose((fut["pm25"].to_numpy() - m[0]) / s[0], d["y"][i], atol=1e-4), f"{city} {T}: y mismatch"
        now = df.loc[T]
        cols = []
        for name in FUTURE_COLS:
            if name.startswith("d_"):
                cols.append(fut[name[2:]].to_numpy() - now[name[2:]])
            else:
                cols.append(fut[name].to_numpy())
        ref = (np.stack(cols, axis=-1) - fm) / fs
        assert np.allclose(ref, d["X_future"][i], atol=1e-4), f"{city} {T}: X_future mismatch"
    return "30/30 windows match timestamps and values"


@check("4. X_future contains no PM2.5-derived column")
def no_pm_in_future():
    """The future-weather block never contains PM2.5."""
    names = [str(n) for n in group("train")["future_cols"]]
    assert names == FUTURE_COLS, f"saved future_cols {names} != FUTURE_COLS"
    assert not any("pm" in n.lower() for n in names), f"PM column in {names}"
    city, df = next(iter(SPLITS["train"].items()))
    w = CFG["window"]
    a = build_windows(df, SCALER, w["input_hours"], w["output_hours"], w["stride"])
    df2 = df.copy()
    df2["pm25"] = df2["pm25"] * 3.0 + 50.0
    b = build_windows(df2, SCALER, w["input_hours"], w["output_hours"], w["stride"])
    assert np.array_equal(a["Xf_raw"], b["Xf_raw"]), "X_future changed when PM2.5 changed"
    assert not np.allclose(a["X"], b["X"]), "check is not sensitive (PM change did not reach X)"
    return f"columns = {names}; X_future unchanged when PM2.5 of {city} is altered"


@check("5. last_pm / pm_scale use only the 72 input hours (10 windows recomputed from cleaned data)")
def pm_stats_past_only():
    """last_pm and pm_scale use only the 72 input hours."""
    in_len = CFG["window"]["input_hours"]
    one_h = pd.Timedelta(hours=1)
    for g, i in sample_windows(10, seed=1):
        d = group(g)
        city, T = str(d["city"][i]), pd.Timestamp(d["end_time"][i])
        raw = pd.read_csv(INTERIM / f"{city}.csv", index_col=0, parse_dates=True)["pm25"]
        past = raw.loc[T - (in_len - 1) * one_h:T].to_numpy()
        assert len(past) == in_len
        assert np.isclose(d["last_pm"][i], past[-1], rtol=1e-5), f"{city} {T}: last_pm"
        assert np.isclose(d["pm_scale"][i], max(past.std(), PM_SCALE_FLOOR), rtol=1e-5), f"{city} {T}: pm_scale"
    return "10/10 match"


@check("6. shapes: (cnn,lstm) x residual x window-scale x future -> (B,24,3), sorted quantiles")
def shapes():
    """Every model/flag combination gives outputs of the expected shape."""
    from src.train import parse_args
    B, H = 5, CFG["window"]["output_hours"]
    ok, rejected = 0, 0
    for name in ["cnn", "lstm"]:
        for res in [False, True]:
            for ws in [False, True]:
                for fut in [False, True]:
                    nf = len(FUTURE_COLS) if fut else 0
                    if ws and not res:
                        try:
                            build_model(name, len(FEATURE_COLS), CFG, residual=res, window_scale=ws, n_future=nf)
                            raise AssertionError(f"{name} window_scale without residual was accepted")
                        except ValueError:
                            rejected += 1
                        continue
                    m = build_model(name, len(FEATURE_COLS), CFG, residual=res, window_scale=ws, n_future=nf).eval()
                    x = torch.randn(B, CFG["window"]["input_hours"], len(FEATURE_COLS))
                    xf = torch.randn(B, H, nf) if fut else None
                    raw = m(x, xf) if fut else m(x)
                    q = to_ugm3_quantiles(raw, torch.rand(B) * 100, torch.rand(B) * 20 + 3, SCALER, ws)
                    assert raw.shape == (B, H, 3) and q.shape == (B, H, 3), f"{name} res={res} ws={ws} fut={fut}"
                    assert (q.diff(dim=-1) >= 0).all(), "quantiles cross"
                    ok += 1
    try:
        parse_args(["--window-scale"])
        raise AssertionError("CLI accepted --window-scale without --residual")
    except SystemExit:
        pass
    return f"{ok} valid combos OK; {rejected} window-scale-without-residual combos correctly refused (model + CLI)"


@check("6b. with flags off the models are identical to the old code (same seed -> same weights/outputs)")
def unchanged_when_off():
    """With the new flags off, the models equal the original code."""
    class OldLSTM(nn.Module):
        def __init__(s, n_features, hidden, layers, out_len, n_q, dropout=0.1, residual=False):
            super().__init__()
            s.out_len, s.n_q, s.residual = out_len, n_q, residual
            s.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
            s.head = nn.Linear(hidden, out_len * n_q)

        def forward(s, x):
            out, _ = s.lstm(x)
            out = s.head(out[:, -1]).view(-1, s.out_len, s.n_q)
            return out + x[:, -1:, 0:1] if s.residual else out

    class OldCNN(nn.Module):
        def __init__(s, n_features, hidden, layers, out_len, n_q, dropout=0.1, residual=False):
            super().__init__()
            s.out_len, s.n_q, s.residual = out_len, n_q, residual
            blocks, ch = [], n_features
            for i in range(layers + 2):
                d = 2 ** i
                blocks += [nn.Conv1d(ch, hidden, 3, padding=d, dilation=d), nn.ReLU(), nn.Dropout(dropout)]
                ch = hidden
            s.conv = nn.Sequential(*blocks)
            s.head = nn.Linear(hidden * 2, out_len * n_q)

        def forward(s, x):
            h = s.conv(x.transpose(1, 2))
            out = s.head(torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1)).view(-1, s.out_len, s.n_q)
            return out + x[:, -1:, 0:1] if s.residual else out

    t = CFG["training"]
    kw = dict(n_features=len(FEATURE_COLS), hidden=t["hidden"], layers=t["layers"],
              out_len=CFG["window"]["output_hours"], n_q=len(CFG["quantiles"]), dropout=t["dropout"])
    x = torch.randn(4, CFG["window"]["input_hours"], len(FEATURE_COLS))
    for name, Old in [("lstm", OldLSTM), ("cnn", OldCNN)]:
        for res in [False, True]:
            set_seed(7); old = Old(**kw, residual=res).eval()
            set_seed(7); new = build_model(name, len(FEATURE_COLS), CFG, residual=res).eval()
            so, sn = old.state_dict(), new.state_dict()
            assert list(so) == list(sn), f"{name}: parameter names changed"
            assert all(torch.equal(so[k], sn[k]) for k in so), f"{name}: initial weights changed"
            assert torch.equal(old(x), new(x)), f"{name} residual={res}: outputs changed"
    return "lstm + cnn, residual on/off: identical parameters and outputs"


@check("7. determinism: same seed -> same first-batch loss twice")
def determinism():
    """The same seed gives the same first-batch loss."""
    from src.train import first_batch_loss
    out = []
    for model in ["cnn", "lstm"]:
        argv = ["--model", model, "--residual", "--window-scale", "--future", "weather", "--seed", "42"]
        a, b = first_batch_loss(argv), first_batch_loss(argv)
        assert a == b, f"{model}: {a} != {b}"
        out.append(f"{model} {a:.6f}")
    return "; ".join(out) + " (each reproduced exactly)"


def main():
    """Run all sanity checks and print a PASS/FAIL summary."""
    print(f"cities in data: {sorted(FRAMES)}\nheld_out: {sorted(HELD)}  val_cities: {sorted(VALC)}\n")
    for fn in [no_city_leak, scaler_train_only, alignment, no_pm_in_future, pm_stats_past_only,
               shapes, unchanged_when_off, determinism]:
        fn()
    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

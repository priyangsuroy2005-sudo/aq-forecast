"""F: interval calibration by conformalised quantile regression (CQR), post-hoc, no training.

Problem: the nominal 80% interval (q10..q90) may not cover 80%. For the final headline model (LSTM b, 3-seed
ensemble) the raw coverage is 79% on seen cities (same_test), 85% on the validation cities and 83% on the held-out
test cities (results/calibration_report_lstm_res_ws_dm-pressure-temperature-humidity.csv). An earlier model had
~72-76% on seen and ~92% on unseen cities, which is why this tool was written. CQR adjusts the width with one
additive offset per lead hour, learnt from data the model was NOT trained on. For the final model the
validation-city offsets did NOT transfer (held-out coverage 83% -> 70%), so the dashboard and live mode show the
raw band.

Method (fitted ONLY on the valcity group = whole validation cities):
 1. conformity score per window and lead hour h:  E = max(q10 - y, y - q90)
    E <= 0 means y was inside the interval (by |E|), E > 0 means it was outside (by E).
 2. c_h = the ceil((n+1)*0.8)/n empirical quantile of E over the n valcity windows. The "+1" is the
    finite-sample correction of split conformal prediction: with exchangeable data it guarantees at least
    80% coverage. c_h < 0 means the interval was too wide and is SHRUNK.
 3. smooth c_h over h with a 5-point moving average (window shrinks at hours 1-2 and 23-24), because
    neighbouring lead hours should need similar corrections and this removes sampling noise.
 4. q10' = q10 - c_h, q90' = q90 + c_h, q50 unchanged; then q10' <= q50 <= q90' is enforced.

Honesty: valcity is the fitting set, so its coverage AFTER is ~80% by construction (in-sample).
same_test is a different kind of data (seen cities). Only `heldout` is a fair test of calibration.

Usage:  py -m src.calibrate --model cnn --variant res_ws_fut [--seeds 42 43 44] [--future-eval-noise 0.25]
        v1.1: --model blend --variant blend_<A>__<B>   (the 50/50 blend of src/blend.py)
              --groups valcity   predict + report only these groups (default all three, as in v1); the fit always
                                 uses valcity, so this fits the calibration without touching the test cities.
Saves   results/calibration_<name>[_fnoise<x>].json  and  results/calibration_report_<name>[...].csv
Import  from src.calibrate import apply_calibration, load_calibration   (dashboard / alerts)
"""
import argparse
import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from src.utils import RESULTS, load_config


def fit_offsets(q, y, level=0.8, smooth=5):
    """q: (N, H, 3) ug/m3 forecasts, y: (N, H) truth. Returns dict with per-hour offsets (raw + smoothed)."""
    E = np.maximum(q[..., 0] - y, y - q[..., 2])
    n = len(E)
    lev = min(1.0, math.ceil((n + 1) * level) / n)
    raw = np.quantile(E, lev, axis=0, method="higher")
    k = smooth // 2
    smoothed = np.array([raw[max(0, h - k):h + k + 1].mean() for h in range(len(raw))])
    return {"offsets": smoothed.tolist(), "offsets_raw": raw.tolist(), "level": level,
            "finite_sample_level": lev, "n_windows": int(n), "smoothing": f"{smooth}-point moving average"}


def apply_calibration(q, offsets):
    """q: (..., H, 3) ug/m3 quantile forecasts; offsets: list/array of H values or a calibration dict.
    Returns a new array: q10 - c_h, q50 unchanged, q90 + c_h, with q10 <= q50 <= q90 guaranteed."""
    c = np.asarray(offsets["offsets"] if isinstance(offsets, dict) else offsets, dtype="float32")
    q = np.array(q, dtype="float32", copy=True)
    q[..., 0] = np.minimum(q[..., 0] - c, q[..., 1])
    q[..., 2] = np.maximum(q[..., 2] + c, q[..., 1])
    return q


def calibration_path(name, noise=0.0):
    """Path of the calibration JSON file for a variant (and forecast-noise level)."""
    return RESULTS / (f"calibration_{name}" + (f"_fnoise{noise:g}" if noise else "") + ".json")


def load_calibration(name, noise=0.0):
    """The saved calibration for a variant (e.g. 'cnn_res_ws_fut'), or None if calibrate.py was not run."""
    p = calibration_path(name, noise)
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def main(argv=None):
    """Fit the interval calibration on valcity for one variant and report coverage per group."""
    from src.posthoc import GROUPS, coverage_width, get_predictions, load_group, variant_name
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cnn", "lstm", "blend"])
    ap.add_argument("--variant", default="", help="checkpoint suffix without the seed, e.g. res_ws_fut")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: all seeds found (ensemble)")
    ap.add_argument("--future-eval-noise", type=float, default=0.0)
    ap.add_argument("--groups", nargs="+", default=GROUPS, help="groups to report (default: all three)")
    args = ap.parse_args(argv)
    level = load_config()["alerts"].get("calibration_level", 0.8)
    from src.ensemble import check_groups
    groups = check_groups(args.groups)

    name = variant_name(args.model, args.variant)
    P = get_predictions(name, args.seeds, noise=args.future_eval_noise,
                        groups=[g for g in GROUPS if g in groups or g == "valcity"])
    vc = load_group("valcity")
    cal = fit_offsets(P["groups"]["valcity"]["q"], vc["y_ug"], level)
    cal.update(variant=name, members=P["members"], seeds=P["seeds"], future_weather=P["weather"],
               future_eval_noise=P["noise"], fitted_on="valcity",
               val_cities=sorted(set(vc["city"].tolist())), date=dt.date.today().isoformat())
    path = calibration_path(name, P["noise"])
    RESULTS.mkdir(exist_ok=True)
    with open(path, "w") as f:
        json.dump(cal, f, indent=2)

    rows = []
    for grp in groups:
        y, q = load_group(grp)["y_ug"], P["groups"][grp]["q"]
        qc = apply_calibration(q, cal)
        cb, wb = coverage_width(y, q[..., 0], q[..., 2])
        ca, wa = coverage_width(y, qc[..., 0], qc[..., 2])
        role = {"valcity": "IN-SAMPLE (fitting set)", "same_test": "seen cities (not a fair calibration test)",
                "heldout": "FAIR TEST (unseen cities)"}[grp]
        rows.append({"group": grp, "role": role, "coverage_before": cb, "coverage_after": ca,
                     "width_before_ug": wb, "width_after_ug": wa})
    df = pd.DataFrame(rows)
    report = str(path).replace("calibration_", "calibration_report_").replace(".json", "")
    df.to_csv(report + ("" if groups == GROUPS else "_" + "-".join(groups)) + ".csv", index=False)

    print(f"variant {name} | {P['members']} | {P['weather']}")
    print(f"fitted on valcity {cal['val_cities']}, n={cal['n_windows']}, level {level} "
          f"(finite-sample {cal['finite_sample_level']:.4f})")
    print("offsets c_h (ug/m3, smoothed), hours 1..24:\n  " + " ".join(f"{c:.2f}" for c in cal["offsets"]))
    print(df.round(3).to_string(index=False))
    print("\nONLY 'heldout' is a fair test of calibration: valcity was used to fit the offsets (its ~80% "
          "is guaranteed by construction), and same_test cities were also seen in training.")
    print(f"-> {path}")


if __name__ == "__main__":
    main()

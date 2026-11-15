"""Future-weather ablation helper / summary table (post-hoc, no training).

For each variant (single checkpoint or ensemble) and group prints and saves: MAE, RMSE, skill vs
persistence, 80% coverage + width raw and calibrated, onset F1 at 55.5 ug/m3 (both warning rules).
Baselines (persistence, same-hour-yesterday, ridge) are added as reference rows.

Variants that read future weather are scored TWICE and labelled in the variant name AND a column:
  [PERFECT weather]   = ERA5 reanalysis used as the forecast (upper bound, not achievable in deployment)
  [REALISTIC weather] = ERA5 + Gaussian forecast noise 0.25*h/24 (fixed seed 123)
Calibration: CQR offsets are fitted on valcity under the SAME weather setting as the row (so valcity is
in-sample; heldout is the fair test).

Usage:  py -m src.compare_variants --variants cnn lstm_res cnn_res_ws_fut cnn_res_ws_fut@42
        (a name uses all seeds found = ensemble; name@42,43 picks seeds)
        v1.1: a 50/50 blend (src/blend.py) is passed like any ensemble: blend_<A>__<B>[@42,43,44][+shrink]
        --groups valcity scores only the validation cities (the calibration is always fitted on valcity)
v1.1 shrinkage toward persistence (src/shrink.py, weights fitted on the validation cities):
        --shrink off (default, v1 behaviour) | on | both   -> rows named "<variant>+shrink"
        or add "+shrink" to one spec, e.g. lstm_res_ws_dm-pressure-temperature-humidity+shrink
Writes  results/summary_table.csv and results/summary_table.md
"""
import argparse

import pandas as pd

from src.calibrate import apply_calibration, fit_offsets
from src.posthoc import (GROUPS, REALISTIC_NOISE, RESULTS, baseline_predictions, coverage_width, get_predictions,
                         load_group, mae, onset_scores, parse_spec, rmse, skill, write_markdown)
from src.shrink import shrink_modes, with_shrink
from src.utils import load_config, print_groups

SHORT = {0: "[PERFECT weather]", 1: "[REALISTIC weather]"}


def variant_rows(P, groups, thr, level):
    """Summary-table rows (accuracy, interval and onset scores) for one variant, per group."""
    tag = "" if not P["n_future"] else (" " + SHORT[0] if P["noise"] == 0 else " " + SHORT[1])
    cal = fit_offsets(P["groups"]["valcity"]["q"], load_group("valcity")["y_ug"], level)
    rows = []
    for grp in groups:
        g = load_group(grp)
        y, q = g["y_ug"], P["groups"][grp]["q"]
        qc = apply_calibration(q, cal)
        m, mp = mae(y, q[..., 1]), mae(y, baseline_predictions(grp)["persistence"])
        cr, wr = coverage_width(y, q[..., 0], q[..., 2])
        cc, wc = coverage_width(y, qc[..., 0], qc[..., 2])
        rows.append({"variant": P["name"] + tag, "members": P["members"], "future_weather": P["weather"],
                     "group": grp, "n": len(y), "mae": m, "rmse": rmse(y, q[..., 1]), "skill_vs_persistence": skill(m, mp),
                     "cov80_raw": cr, "width_raw": wr, "cov80_cal": cc, "width_cal": wc,
                     f"onset_f1_q50_{thr:g}": onset_scores(y, g["last_pm"], q[..., 1].max(1), thr)["f1"],
                     f"onset_f1_q90_{thr:g}": onset_scores(y, g["last_pm"], q[..., 2].max(1), thr)["f1"]})
    return rows


def baseline_rows(groups, thr):
    """Summary-table rows for the persistence and same-hour-yesterday baselines, per group."""
    rows = []
    for grp in groups:
        g = load_group(grp)
        b = baseline_predictions(grp)
        mp = mae(g["y_ug"], b["persistence"])
        for name, p in b.items():
            f1 = onset_scores(g["y_ug"], g["last_pm"], p.max(1), thr)["f1"]
            rows.append({"variant": f"baseline: {name}", "members": "-", "future_weather": "no future weather",
                         "group": grp, "n": len(p), "mae": mae(g["y_ug"], p), "rmse": rmse(g["y_ug"], p),
                         "skill_vs_persistence": skill(mae(g["y_ug"], p), mp),
                         "cov80_raw": float("nan"), "width_raw": float("nan"), "cov80_cal": float("nan"),
                         "width_cal": float("nan"), f"onset_f1_q50_{thr:g}": f1, f"onset_f1_q90_{thr:g}": float("nan")})
    return rows


def main(argv=None):
    """Build the variant comparison table (summary_table.csv / .md)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, help="e.g. cnn_res_ws_fut lstm_res_ws_fut@42")
    ap.add_argument("--groups", nargs="+", default=GROUPS)
    ap.add_argument("--realistic-noise", type=float, default=REALISTIC_NOISE)
    ap.add_argument("--shrink", default="off", choices=["off", "on", "both"],
                    help="score each variant without (off), with (on) or with and without (both) shrinkage")
    args = ap.parse_args(argv)
    cfg = load_config()
    print_groups(cfg)
    thr, level = 55.5, cfg["alerts"].get("calibration_level", 0.8)

    rows = []
    for spec in args.variants:
        forced = spec.endswith("+shrink")
        name, seeds = parse_spec(spec[:-len("+shrink")] if forced else spec)
        modes = [True] if forced else shrink_modes(args.shrink)
        settings = [get_predictions(name, seeds, noise=0.0)]
        if settings[0]["n_future"]:
            settings.append(get_predictions(name, seeds, noise=args.realistic_noise))
        for P in settings:
            for shrunk in modes:
                rows += variant_rows(with_shrink(P) if shrunk else P, args.groups, thr, level)
    rows += baseline_rows(args.groups, thr)
    order = {g: i for i, g in enumerate(args.groups)}
    df = pd.DataFrame(rows).sort_values("group", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)

    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "summary_table.csv", index=False)
    notes = [
        "All errors in ug/m3. skill = 1 - MAE/MAE_persistence (same group).",
        "[PERFECT weather] rows use ERA5 reanalysis as the next-24-h weather forecast: an upper bound that "
        "real deployment cannot reach. [REALISTIC weather] rows add forecast noise "
        f"{args.realistic_noise:g}*h/24 (seed 123). Quote REALISTIC numbers as the expected real-world skill.",
        "cov80_cal: conformal offsets fitted on valcity (so valcity is in-sample); heldout is the fair test.",
        f"onset F1 at {thr:g} ug/m3, scored on windows that start below the threshold. "
        "Persistence never warns there, so its recall and F1 are 0 by construction (precision undefined).",
        "valcity was used for checkpoint selection and calibration; report heldout as the unseen-city result.",
    ]
    if any("+shrink" in v for v in df["variant"]):
        notes.append("+shrink rows: forecast pulled toward the last observed value with per-hour weights fitted on "
                     "valcity only (src/shrink.py), so their valcity numbers are in-sample.")
    write_markdown(df, RESULTS / "summary_table.md", "Summary: variants x groups", notes)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for grp in args.groups:
        print(f"\n=== {grp} ===")
        print(df[df.group == grp].drop(columns=["group", "members", "future_weather"]).round(3).to_string(index=False))
    print("\n" + "\n".join("NOTE: " + n for n in notes))
    print("-> results/summary_table.csv, results/summary_table.md")


if __name__ == "__main__":
    main()

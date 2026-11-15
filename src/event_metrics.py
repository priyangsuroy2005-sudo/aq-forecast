"""Onset-warning metrics and detail tables (post-hoc, no training).

Why: average MAE hides what matters for health warnings - did we warn BEFORE air turned unhealthy?
An ONSET event is a window where PM2.5 is still below a threshold now (last observed < thr) but the true
maximum of the next 24 h reaches it. Thresholds come from config.yaml alerts.onset_thresholds
(35.5 = US EPA "Unhealthy for Sensitive Groups", 55.5 = "Unhealthy").

Warning rules (applied to the forecast maximum over the 24 h):
  rule 1 "balanced": q50 max >= thr      rule 2 "cautious": q90 max >= thr (more recall, more false alarms)
  rule 2c: as rule 2 on the CALIBRATED q90 (added when results/calibration_<variant>.json exists; this is
           what the dashboard uses)
Baselines: persistence (forecast = last value, so its max is < thr by definition -> recall 0, shown anyway)
and same-hour-yesterday. Scores use only windows that start below thr (see posthoc.onset_scores).

Also: MAE for lead hours 1-12 vs 13-24, and per-city MAE / bias / persistence MAE / skill for the
validation and held-out cities.

Uses the ensemble of all seeds found for the variant (cached by src.ensemble), or the single checkpoint
if only one seed exists.
Usage:  py -m src.event_metrics --model cnn --variant res_ws_fut [--seeds ...] [--future-eval-noise 0.25]
        [--shrink off|on|both]   v1.1: also/only score the variant with shrinkage toward persistence
                                 (src/shrink.py; files get the suffix _shrink, printed as "<variant>+shrink").
                                 The calibrated rule 2c is left out for +shrink (its offsets were fitted without it).
        [--groups valcity]       v1.1: score only these groups (default all three, as in v1); file names then get
                                 the suffix _<group>[-<group>], so validation tables can be written before test ones.
        --model blend --variant blend_<A>__<B>   v1.1: the 50/50 blend of src/blend.py
"""
import argparse

import pandas as pd

from src.calibrate import apply_calibration, load_calibration
from src.posthoc import (GROUPS, RESULTS, baseline_predictions, get_predictions, load_group, mae, onset_scores,
                         skill, variant_name)
from src.shrink import shrink_modes, with_shrink
from src.utils import load_config, print_groups


def onset_rows(P, thresholds, groups=GROUPS, with_baselines=True, calibration=None):
    """calibration: optional saved CQR offsets; adds rule 2 on the CALIBRATED q90 (what the dashboard shows)."""
    rows = []
    for grp in groups:
        g = load_group(grp)
        y, lp, q = g["y_ug"], g["last_pm"], P["groups"][grp]["q"]
        rules = {"model rule 1: q50 max >= thr (balanced)": q[..., 1].max(axis=1),
                 "model rule 2: q90 max >= thr (cautious)": q[..., 2].max(axis=1)}
        if calibration is not None:
            rules["model rule 2c: calibrated q90 max >= thr"] = apply_calibration(q, calibration)[..., 2].max(axis=1)
        if with_baselines:
            b = baseline_predictions(grp)
            rules["baseline: persistence"] = b["persistence"].max(axis=1)
            rules["baseline: same_hour_yesterday"] = b["same_hour_yesterday"].max(axis=1)
        for thr in thresholds:
            for rule, wmax in rules.items():
                rows.append({"group": grp, "threshold_ug": thr, "rule": rule, **onset_scores(y, lp, wmax, thr)})
    return pd.DataFrame(rows)


def lead_block_rows(P, groups=GROUPS):
    """MAE for lead hours 1-12 and 13-24, per group."""
    rows = []
    for grp in groups:
        y = load_group(grp)["y_ug"]
        preds = {"model (q50)": P["groups"][grp]["q"][..., 1], **baseline_predictions(grp)}
        for name, p in preds.items():
            rows.append({"group": grp, "forecaster": name, "mae_h1_12": mae(y[:, :12], p[:, :12]),
                         "mae_h13_24": mae(y[:, 12:], p[:, 12:]), "mae_all": mae(y, p)})
    return pd.DataFrame(rows)


def per_city_rows(P, groups=("valcity", "heldout")):
    """Per-city MAE, bias, persistence MAE and skill, per group."""
    rows = []
    for grp in groups:
        g = load_group(grp)
        med, pers = P["groups"][grp]["q"][..., 1], baseline_predictions(grp)["persistence"]
        for c in sorted(set(g["city"].tolist())):
            m = g["city"] == c
            mm, mp = mae(g["y_ug"][m], med[m]), mae(g["y_ug"][m], pers[m])
            rows.append({"group": grp, "city": c, "n_windows": int(m.sum()), "mae_model": mm,
                         "bias_model": float((med[m] - g["y_ug"][m]).mean()),
                         "mae_persistence": mp, "skill_vs_persistence": skill(mm, mp)})
    return pd.DataFrame(rows)


def main(argv=None):
    """Write the onset, lead-block and per-city tables for one variant."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cnn", "lstm", "blend"])
    ap.add_argument("--variant", default="")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: all seeds found")
    ap.add_argument("--future-eval-noise", type=float, default=0.0)
    ap.add_argument("--shrink", default="off", choices=["off", "on", "both"],
                    help="score without (off, v1), with (on) or with and without (both) shrinkage toward persistence")
    ap.add_argument("--groups", nargs="+", default=GROUPS, help="groups to score (default: all three)")
    args = ap.parse_args(argv)
    cfg = load_config()
    print_groups(cfg)
    thresholds = cfg["alerts"]["onset_thresholds"]
    from src.ensemble import check_groups
    groups = check_groups(args.groups)

    name = variant_name(args.model, args.variant)
    P0 = get_predictions(name, args.seeds, noise=args.future_eval_noise, groups=groups)
    for shrunk in shrink_modes(args.shrink):
        if shrunk:
            print("\n" + "=" * 100)
        report(with_shrink(P0) if shrunk else P0, name, thresholds, shrunk, groups)


def report(P, name, thresholds, shrunk=False, groups=GROUPS):
    """Compute, save and print the onset / lead-block / per-city tables for one prediction set."""
    head = f"variant {P['name']} | {P['members']} | {P['weather']}"
    cal = None if shrunk else load_calibration(name, P["noise"])
    if shrunk:
        head += "\n(+shrink: calibrated rule 2c omitted, the calibration offsets were fitted without shrinkage)"
    elif cal is not None and sorted(cal.get("seeds", [])) != sorted(P["seeds"]):
        head += (f"\n(calibration file was fitted on seeds {cal.get('seeds')}, not {P['seeds']}: "
                 "calibrated rule 2c omitted)")
        cal = None
    elif cal is None:
        head += "\n(no results/calibration file for this variant: run src.calibrate to add the calibrated rule)"
    groups = list(groups)
    ev, lead = onset_rows(P, thresholds, groups=groups, calibration=cal), lead_block_rows(P, groups)
    city = per_city_rows(P, [g for g in ("valcity", "heldout") if g in groups])
    for df in (ev, lead, city):
        df.insert(0, "variant", P["name"])   # == name for the plain variant (v1 files unchanged)
        df.insert(1, "members", P["members"])
        df.insert(2, "future_weather", P["weather"])
    RESULTS.mkdir(exist_ok=True)
    suffix = "" if groups == GROUPS else "_" + "-".join(groups)
    ev.to_csv(RESULTS / f"event_metrics_{P['key']}{suffix}.csv", index=False)
    lead.to_csv(RESULTS / f"lead_mae_{P['key']}{suffix}.csv", index=False)
    city.to_csv(RESULTS / f"per_city_{P['key']}{suffix}.csv", index=False)

    pd.set_option("display.width", 200)
    drop = ["variant", "members", "future_weather"]
    print(head)
    print("\n== Onset warnings (scored on windows that start below the threshold) ==")
    print(ev.drop(columns=drop + ["tp", "fp", "fn"]).round(3).to_string(index=False))
    print("   precision/F1 'NaN' = the rule never warned (persistence by construction).")
    print("\n== MAE by lead-time block (ug/m3) ==")
    print(lead.drop(columns=drop).round(2).to_string(index=False))
    print("\n== Per-city (validation + held-out cities), ug/m3; bias = mean(pred - truth) ==")
    print(city.drop(columns=drop).round(2).to_string(index=False))
    print(f"\n-> results/event_metrics_{P['key']}{suffix}.csv, lead_mae_{P['key']}{suffix}.csv, "
          f"per_city_{P['key']}{suffix}.csv")


if __name__ == "__main__":
    main()

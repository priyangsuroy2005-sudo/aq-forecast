"""D: seed ensembling (post-hoc, no training).

Why: networks trained with different random seeds make partly independent errors. Averaging their
quantile forecasts cancels some of that noise, so the ensemble is usually at least as good as the
average single model and much more stable from run to run - for free, using checkpoints we already have.

Usage:  py -m src.ensemble --model cnn --variant res_ws_fut --seeds 42 43 44
        (--variant is the checkpoint name without model and seed; a full name like cnn_res_ws_fut also works)
        add --future-eval-noise 0.25 to build the ensemble under realistic weather-forecast error.
        v1.1: --groups valcity   predict, print and save ONLY these groups (default: all three, as in v1), so the
              validation numbers can be produced and committed before any test-city number exists.

Saves results/predictions/<name>_ens<seeds>_<group>.npz  (q = ensemble (N,24,3), q_seeds = each member)
and results/ensemble_<name>_ens<seeds>.csv with single-seed and ensemble MAE per group
(with --groups other than all three: results/ensemble_<name>_ens<seeds>_<group>[-<group>].csv).
"""
import argparse

import pandas as pd

from src.posthoc import (GROUPS, RESULTS, coverage_width, get_predictions, load_group, mae, variant_name)


def check_groups(groups):
    """Valid, de-duplicated groups in the canonical order."""
    bad = [g for g in groups if g not in GROUPS]
    if bad:
        raise SystemExit(f"unknown group(s) {bad}; choose from {GROUPS}")
    return [g for g in GROUPS if g in groups]


def ensemble_table(P, groups):
    """Per-seed, mean-of-seeds and ENSEMBLE MAE / 80% coverage for each group in `groups`."""
    rows = []
    for grp in groups:
        y = load_group(grp)["y_ug"]
        qs, q = P["groups"][grp]["q_seeds"], P["groups"][grp]["q"]
        singles = []
        for i, s in enumerate(P["seeds"]):
            singles.append(mae(y, qs[i][..., 1]))
            rows.append({"group": grp, "member": f"seed {s}", "mae": singles[-1],
                         "coverage_80": coverage_width(y, qs[i][..., 0], qs[i][..., 2])[0]})
        rows.append({"group": grp, "member": "mean of single seeds", "mae": sum(singles) / len(singles),
                     "coverage_80": float("nan")})
        rows.append({"group": grp, "member": "ENSEMBLE", "mae": mae(y, q[..., 1]),
                     "coverage_80": coverage_width(y, q[..., 0], q[..., 2])[0]})
    df = pd.DataFrame(rows)
    df.insert(0, "variant", P["name"])
    df["future_weather"] = P["weather"]
    return df


def table_path(P, groups):
    """results/ensemble_<key>.csv for all groups (v1 name), else with the groups appended."""
    return RESULTS / (f"ensemble_{P['key']}" + ("" if list(groups) == GROUPS else "_" + "-".join(groups)) + ".csv")


def report(P, groups):
    """Save and print the ensemble table; returns it."""
    df = ensemble_table(P, groups)
    RESULTS.mkdir(exist_ok=True)
    out = table_path(P, groups)
    df.to_csv(out, index=False)
    print(f"variant {P['name']} | {P['members']} | {P['weather']} | groups {groups}")
    print(df.drop(columns=["variant", "future_weather"]).round(3).to_string(index=False))
    if len(P["seeds"]) == 1:
        print("NOTE: only one seed given - the 'ensemble' equals that single model.")
    print(f"-> {out}\n-> predictions cached in results/predictions/{P['key']}_<group>.npz")
    return df


def main(argv=None):
    """Report per-seed, mean and seed-ensemble scores for one variant."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cnn", "lstm"])
    ap.add_argument("--variant", default="", help="checkpoint suffix without the seed, e.g. res_ws_fut")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--future-eval-noise", type=float, default=0.0)
    ap.add_argument("--groups", nargs="+", default=GROUPS,
                    help="groups to predict and report (default: same_test valcity heldout)")
    args = ap.parse_args(argv)
    groups = check_groups(args.groups)

    name = variant_name(args.model, args.variant)
    P = get_predictions(name, args.seeds, noise=args.future_eval_noise, groups=groups)
    report(P, groups)


if __name__ == "__main__":
    main()

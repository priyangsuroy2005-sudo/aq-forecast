"""v1.1 tuning selection (docs/V1_1_PROTOCOL.md). Validation cities ONLY; the held-out test windows are never opened.

Input:  scripts/tuning_runs.json (the one-factor-at-a-time runs, single seed 42), their checkpoints, and
        data/processed/valcity.npz (the ONLY data file opened; every file opened is printed).
Score:  validation-city MAE of the median forecast (q50), all 24 lead hours, ug/m3, all validation windows pooled.

Rule per architecture (fixed before any v1.1 result exists):
  1. A single change is ADOPTED if its MAE <= (1 - 2%) x the base MAE.
  2. Combined configuration = base + all adopted changes. If two values of the same setting are adopted (e.g. scale
     floor 1.5 and 5.0) only the better one goes in.
  3. Nothing adopted        -> keep base.
     One setting adopted    -> the combined configuration IS that single run (no extra run needed).
     Two or more adopted    -> ONE confirmation run of the combined configuration (single seed 42) is needed. The
       script prints the exact command; after the run, `py -m src.select_tuning --confirm` keeps the combined
       configuration only if its MAE is lower than the best single run, otherwise the best single run.
Why the confirmation run: settings that each help alone can interact badly; one extra run checks the combination
instead of assuming the gains add up.

Output: results/tuning_selection.json (chosen train arguments per architecture, without --seed) + the full table.
Usage:  py -m src.select_tuning              (status per architecture: final or needs_confirmation)
        py -m src.select_tuning --confirm    (after the confirmation run(s))
"""
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd
import torch

from src.ckpt_name import checkpoint_for
from src.utils import PROCESSED, RESULTS, ROOT, load_config, print_groups

SPEC_FILE = ROOT / "scripts" / "tuning_runs.json"
OUT_FILE = RESULTS / "tuning_selection.json"
OPENED = []


def load_spec(path=SPEC_FILE):
    """The tuning run definitions."""
    OPENED.append(str(path))
    return json.loads(path.read_text())


def run_list(spec):
    """Every tuning run: dicts with name, arch, id, factor, change (extra args) and args (full train args, no seed)."""
    runs = []
    for arch in spec["architectures"]:
        for ch in spec["changes"]:
            runs.append({"name": f"{arch}_{ch['id']}", "arch": arch, "id": ch["id"], "factor": ch["factor"],
                         "change": list(ch["args"]), "args": ["--model", arch] + spec["common"] + list(ch["args"])})
    return runs


def combined_args(spec, arch, adopted_changes):
    """Train arguments (no seed) of base + the given change args, in the order of tuning_runs.json."""
    args = ["--model", arch] + list(spec["common"])
    for ch in adopted_changes:
        args += list(ch)
    return args


def decide(rows, margin=0.02):
    """rows: one architecture's runs, dicts with id, factor, change, args, mae (base has factor 'base').
    Returns dict: base_mae, table (rows + gain + adopted), adopted ids, combined change list, status, chosen id or
    None, best_single id, reasons."""
    base = next(r for r in rows if r["factor"] == "base")
    table, reasons = [], []
    for r in rows:
        gain = 1 - r["mae"] / base["mae"]
        adopted = r["factor"] != "base" and r["mae"] <= (1 - margin) * base["mae"]
        table.append({**r, "gain_vs_base": gain, "adopted": adopted})
        if r["factor"] != "base":
            reasons.append(f"{r['id']}: {gain:+.1%} vs base -> {'ADOPTED' if adopted else 'not adopted'} "
                           f"(needs >= {margin:.0%})")
    best_per_factor = {}
    for r in table:
        if r["adopted"] and (r["factor"] not in best_per_factor or r["mae"] < best_per_factor[r["factor"]]["mae"]):
            best_per_factor[r["factor"]] = r
    adopted = [r for r in table if r["factor"] in best_per_factor and best_per_factor[r["factor"]] is r]
    best_single = min(table, key=lambda r: r["mae"])
    out = {"base_mae": base["mae"], "table": table, "adopted": [r["id"] for r in adopted],
           "combined_changes": [r["change"] for r in adopted], "best_single": best_single["id"], "reasons": reasons}
    if not adopted:
        out.update(status="final", chosen=base["id"])
        reasons.append("nothing adopted -> keep base")
    elif len(adopted) == 1:
        out.update(status="final", chosen=adopted[0]["id"])
        reasons.append(f"one setting adopted -> {adopted[0]['id']} (the combined configuration is that run)")
    else:
        out.update(status="needs_confirmation", chosen=None)
        reasons.append(f"{len(adopted)} settings adopted ({', '.join(out['adopted'])}) -> one confirmation run of the "
                       "combined configuration is needed")
    return out


def confirm(decision, combined_mae):
    """After the confirmation run: keep the combined configuration only if it beats the best single run.
    Returns (chosen, reason) where chosen is 'combined' or the id of the best single run."""
    best = next(r for r in decision["table"] if r["id"] == decision["best_single"])
    if combined_mae < best["mae"]:
        return "combined", f"combined {combined_mae:.4f} < best single {best['id']} {best['mae']:.4f} -> combined"
    return best["id"], f"combined {combined_mae:.4f} >= best single {best['id']} {best['mae']:.4f} -> {best['id']}"


def load_valcity(cfg):
    """The ONLY data file opened. Guard: validation cities only, no test city."""
    path = PROCESSED / "valcity.npz"
    OPENED.append(str(path))
    d = np.load(path)
    cities = set(d["city"].tolist())
    assert cities <= set(cfg.get("val_cities") or []), f"valcity.npz contains non-validation cities: {cities}"
    assert not cities & set(cfg.get("held_out") or []), "held-out city found in valcity.npz"
    return {k: d[k] for k in d.files}


def score(ckpt, vc, cfg):
    """(MAE of q50, persistence MAE) on all validation windows pooled, ug/m3."""
    from src.evaluate import load_checkpoint, predict, prepare_inputs, to_ugm3
    from src.features import pm_scale_from
    OPENED.append(str(ckpt))
    model, _ = load_checkpoint(ckpt, cfg, torch.device("cpu"))
    if model.n_future:
        raise SystemExit(f"{ckpt.name}: tuning runs must not use future weather")
    q = predict(model, prepare_inputs(model, vc["X"]), torch.device("cpu"), last_pm=vc["last_pm"],
                pm_scale=pm_scale_from(vc, model.scale_floor))
    y = to_ugm3(vc["y"], model.scaler)
    return float(np.abs(q[..., 1] - y).mean()), float(np.abs(vc["last_pm"][:, None] - y).mean())


def command(args, seed):
    """The exact training command for these arguments."""
    return "py -m src.train " + " ".join(args + ["--seed", str(seed)])


def main(argv=None):
    """Score the tuning runs on the validation cities and write results/tuning_selection.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="score the combined confirmation run(s) and finalise")
    args = ap.parse_args(argv)
    cfg = load_config()
    OPENED.append(str(ROOT / "config.yaml"))
    print_groups(cfg)
    spec = load_spec()
    seed, margin = spec["seed"], spec.get("margin", 0.02)
    vc = load_valcity(cfg)
    runs = run_list(spec)
    missing = [f"{r['name']} ({checkpoint_for(r['args'] + ['--seed', str(seed)]).name})" for r in runs
               if not checkpoint_for(r["args"] + ["--seed", str(seed)]).exists()]
    if missing:
        raise SystemExit("Missing tuning checkpoints (finish scripts/run_tuning.ps1 first): " + ", ".join(missing))

    out = {"rule": "per architecture: a single change is adopted if its validation MAE <= (1 - margin) x base; "
                   "combined = base + adopted (best value per setting); >= 2 adopted -> one confirmation run, "
                   "combined kept only if it beats the best single run",
           "margin": margin, "seed": seed, "metric": "validation-city MAE of q50, 24 lead hours, pooled (ug/m3)",
           "val_cities": sorted(set(vc["city"].tolist())), "n_windows": int(len(vc["y"])),
           "date": dt.date.today().isoformat(), "architectures": {}}
    all_rows = []
    for arch in spec["architectures"]:
        rows = []
        for r in [r for r in runs if r["arch"] == arch]:
            ck = checkpoint_for(r["args"] + ["--seed", str(seed)])
            m, mp = score(ck, vc, cfg)
            rows.append({**r, "checkpoint": ck.name, "mae": m, "mae_persistence": mp})
        dec = decide(rows, margin)
        info = {"status": dec["status"], "base_mae": dec["base_mae"], "adopted": dec["adopted"],
                "best_single": dec["best_single"], "reasons": dec["reasons"],
                "table": [{k: r[k] for k in ("name", "id", "factor", "args", "checkpoint", "mae", "mae_persistence",
                                              "gain_vs_base", "adopted")} for r in dec["table"]]}
        by_id = {r["id"]: r for r in dec["table"]}
        if dec["status"] == "final":
            info["chosen"] = {"name": by_id[dec["chosen"]]["name"], "args": by_id[dec["chosen"]]["args"]}
        else:
            c_args = combined_args(spec, arch, dec["combined_changes"])
            c_ck = checkpoint_for(c_args + ["--seed", str(seed)])
            info["combined"] = {"name": f"{arch}_combined", "args": c_args, "checkpoint": c_ck.name,
                                "command": command(c_args, seed)}
            if args.confirm and c_ck.exists():
                c_mae, c_mp = score(c_ck, vc, cfg)
                pick, why = confirm(dec, c_mae)
                info["combined"].update(mae=c_mae, gain_vs_base=1 - c_mae / dec["base_mae"])
                info["reasons"].append("confirmation: " + why)
                info["status"] = "final"
                info["chosen"] = ({"name": f"{arch}_combined", "args": c_args} if pick == "combined"
                                  else {"name": by_id[pick]["name"], "args": by_id[pick]["args"]})
                rows.append({"name": f"{arch}_combined", "arch": arch, "id": "combined", "factor": "combined",
                             "checkpoint": c_ck.name, "mae": c_mae, "mae_persistence": c_mp,
                             "gain_vs_base": 1 - c_mae / dec["base_mae"], "adopted": pick == "combined"})
            else:
                info["chosen"] = None
                if args.confirm:
                    info["reasons"].append(f"--confirm given but {c_ck.name} does not exist yet")
        out["architectures"][arch] = info
        for r in rows:
            g = r.get("gain_vs_base", 1 - r["mae"] / dec["base_mae"])
            ad = r.get("adopted", next((t["adopted"] for t in dec["table"] if t["id"] == r["id"]), False))
            all_rows.append({"arch": arch, "run": r["name"], "factor": r["factor"], "mae": r["mae"],
                             "mae_persistence": r["mae_persistence"], "gain_vs_base": g,
                             "adopted": "yes" if ad else "", "checkpoint": r["checkpoint"]})
    out["files_opened"] = list(dict.fromkeys(OPENED))
    RESULTS.mkdir(exist_ok=True)
    OUT_FILE.write_text(json.dumps(out, indent=2))

    pd.set_option("display.width", 250)
    print(f"\nValidation cities only: {out['val_cities']} ({out['n_windows']} windows). Held-out windows NOT opened.")
    print(pd.DataFrame(all_rows).round(4).to_string(index=False))
    for arch, info in out["architectures"].items():
        print(f"\n{arch}: " + " | ".join(info["reasons"]))
        if info["chosen"]:
            print(f"  CHOSEN: {info['chosen']['name']}: {command(info['chosen']['args'], seed)}")
        else:
            print(f"  PENDING: run the confirmation, then `py -m src.select_tuning --confirm`:\n"
                  f"    {info['combined']['command']}\n"
                  f"    (or: powershell -ExecutionPolicy Bypass -File scripts\\run_tuning.ps1 -Confirm)")
    print("\nfiles opened:\n  " + "\n  ".join(out["files_opened"]))
    print(f"-> {OUT_FILE}")


if __name__ == "__main__":
    main()

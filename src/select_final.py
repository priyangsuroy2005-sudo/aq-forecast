"""Model-selection rule for the phase-1 ladder. FIXED BEFORE ANY RESULTS ARE SEEN.

Why fix it now: if we chose the rule after looking at the numbers, we could (even unconsciously) pick
whatever rule favours the result we hoped for. Writing it down first keeps the choice honest.

Data: ONLY the validation cities (valcity group). The held-out test cities are never loaded or printed
here: they are kept for the single, final evaluation of the chosen models.

Score per checkpoint: MAE of the median forecast (q50) over all 24 lead hours, in ug/m3, on every valcity
window, plus skill vs persistence = 1 - MAE / MAE_persistence (persistence = last observed value).
Variants with the future-weather block are DECIDED on their score with forecast noise 0.25 (realistic
weather-forecast error, fixed seed 123); their perfect-weather (ERA5) score is printed for information only.

Rule per architecture, ladder a < b < c (each step adds one feature, i.e. more complexity):
  start with a; for each next step (b, then c): take it only if its MAE <= (1 - 2%) x MAE of the variant
  currently chosen. So a more complex model must beat the simpler chosen one by at least 2%; otherwise the
  simpler one is kept (Occam's razor + protection against noise between single-seed runs).

Usage:  py -m src.select_final        -> prints the ladder, writes results/selection.json
"""
import datetime as dt
import json

import numpy as np
import pandas as pd
import torch

from src.ckpt_name import checkpoint_for
from src.features import pm_scale_from
from src.evaluate import EVAL_NOISE_SEED, load_checkpoint, predict, prepare_inputs, to_ugm3
from src.models import add_future_noise_numpy
from src.utils import PROCESSED, RESULTS, ROOT, load_config

RUNS_FILE = ROOT / "scripts" / "phase1_runs.json"
MARGIN = 0.02
DECISION_NOISE = 0.25
RULE = ("per architecture, ladder a<b<c: start at a; move to the next step only if its valcity MAE (q50, "
        "ug/m3; future variants with forecast noise 0.25) is <= (1 - 0.02) x the MAE of the currently "
        "chosen variant; otherwise keep the simpler one")


def load_valcity(cfg):
    """The ONLY data file this script opens. Guard: it must contain validation cities and nothing else."""
    d = np.load(PROCESSED / "valcity.npz")
    cities = set(d["city"].tolist())
    assert cities <= set(cfg["val_cities"]), f"valcity.npz contains non-validation cities: {cities}"
    assert not cities & set(cfg["held_out"]), "held-out city found in valcity.npz"
    return {k: d[k] for k in d.files}


def score(ckpt, vc, noise):
    """MAE (q50, all 24 h, ug/m3) and persistence MAE on valcity for one checkpoint and weather setting."""
    model, _ = load_checkpoint(ckpt, load_config(), torch.device("cpu"))
    Xf = add_future_noise_numpy(vc["X_future"], noise, seed=EVAL_NOISE_SEED) if model.n_future else None
    q = predict(model, prepare_inputs(model, vc["X"]), torch.device("cpu"), X_future=Xf,
                last_pm=vc["last_pm"], pm_scale=pm_scale_from(vc, model.scale_floor))
    y = to_ugm3(vc["y"], model.scaler)
    mae = float(np.abs(q[..., 1] - y).mean())
    mae_p = float(np.abs(vc["last_pm"][:, None] - y).mean())
    return mae, mae_p, bool(model.n_future)


def choose(ladder):
    """ladder: list of dicts with 'name', 'mae' in order a, b, c. Returns (chosen name, reasons)."""
    cur, reasons = ladder[0], [f"{ladder[0]['name']}: start of ladder"]
    for nxt in ladder[1:]:
        need = cur["mae"] * (1 - MARGIN)
        gain = 1 - nxt["mae"] / cur["mae"]
        if nxt["mae"] <= need:
            reasons.append(f"{nxt['name']}: {gain:+.1%} vs {cur['name']} (>= 2%) -> TAKEN")
            cur = nxt
        else:
            reasons.append(f"{nxt['name']}: {gain:+.1%} vs {cur['name']} (< 2%) -> keep {cur['name']}")
    return cur["name"], reasons


def main():
    """Apply the pre-registered selection rule and write results/selection.json."""
    cfg = load_config()
    spec = json.loads(RUNS_FILE.read_text())
    vc = load_valcity(cfg)
    rows, missing = [], []
    for r in spec["runs"]:
        ckpt = checkpoint_for(r["args"] + ["--seed", str(spec["seed"])])
        if not ckpt.exists():
            missing.append(f"{r['name']} ({ckpt.name})")
            continue
        mae_dec, mae_p, fut = score(ckpt, vc, DECISION_NOISE)
        mae_perf = score(ckpt, vc, 0.0)[0] if fut else mae_dec
        rows.append({"run": r["name"], "arch": r["arch"], "step": r["step"], "args": r["args"],
                     "checkpoint": ckpt.name, "future_weather": fut,
                     "mae": mae_dec, "skill": 1 - mae_dec / mae_p,
                     "scored_with": "REALISTIC weather (noise 0.25)" if fut else "no future weather",
                     "mae_perfect_info_only": mae_perf if fut else float("nan"),
                     "mae_persistence": mae_p})
    if missing:
        raise SystemExit("Missing phase-1 checkpoints (finish scripts/run_phase1.ps1 first): " + ", ".join(missing))

    chosen, out_ladder = {}, []
    for arch in ["cnn", "lstm"]:
        ladder = sorted([{**r, "name": r["run"]} for r in rows if r["arch"] == arch], key=lambda r: r["step"])
        name, reasons = choose(ladder)
        pick = next(r for r in ladder if r["name"] == name)
        chosen[arch] = {"run": name, "args": pick["args"], "checkpoint_seed42": pick["checkpoint"],
                        "valcity_mae": pick["mae"], "reasons": reasons}
        out_ladder += [{k: v for k, v in r.items() if k != "name"} for r in ladder]

    df = pd.DataFrame(out_ladder)
    df["chosen"] = df["run"].isin([c["run"] for c in chosen.values()]).map({True: "<== CHOSEN", False: ""})
    pd.set_option("display.width", 220)
    print(f"Validation cities only: {sorted(set(vc['city'].tolist()))}  ({len(vc['y'])} windows). "
          "Held-out cities are not loaded.\n")
    print(df[["run", "scored_with", "mae", "skill", "mae_perfect_info_only", "mae_persistence", "chosen"]]
          .round(3).to_string(index=False))
    print("\n(mae_perfect_info_only = perfect ERA5 weather; information only, NOT used for the decision)")
    for arch, c in chosen.items():
        print(f"\n{arch}: " + " | ".join(c["reasons"]))
        print(f"  -> {c['run']}: py -m src.train {' '.join(c['args'])}")

    RESULTS.mkdir(exist_ok=True)
    out = {"rule": RULE, "margin": MARGIN, "decision_future_eval_noise": DECISION_NOISE,
           "metric": "valcity MAE of q50 over 24 lead hours (ug/m3)", "seed": spec["seed"],
           "val_cities": sorted(set(vc["city"].tolist())), "date": dt.date.today().isoformat(),
           "chosen": chosen, "ladder": df.drop(columns=["chosen"]).to_dict(orient="records")}
    (RESULTS / "selection.json").write_text(json.dumps(out, indent=2))
    print("\n-> results/selection.json")


if __name__ == "__main__":
    main()

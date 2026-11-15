"""Shrinkage toward persistence (post-hoc, no training). v1.1, docs/V1_1_PROTOCOL.md "What may be tuned" item 4.

Why: on unseen cities v1 only tied persistence ("the next 24 h equal the last observed value"). If the predicted
CHANGE from now is right in direction but too large, pulling it back toward the last value lowers the error.
How much to pull back is learnt per lead hour, on the VALIDATION cities only, so no test city is ever used.

Method, for each lead hour h = 1..24 (all windows of all validation cities pooled):
  x = median_h - last_pm      (the model's predicted change)
  t = y_h      - last_pm      (the change that really happened)
  w_h = argmin sum (t - w x)^2 = sum(x t) / sum(x x)      (least squares through the origin; 0 if sum(x x) = 0)
  w_h is clipped to [0, 1]   (0 = pure persistence, 1 = the model unchanged; no extrapolation beyond the model)
  then smoothed over h with a 3-point moving average (window shrinks at hours 1 and 24), because neighbouring lead
  hours should need similar weights and this removes sampling noise.
Applied to all three quantiles:  q' = last_pm + w_h (q - last_pm),  then clipped at 0 ug/m3 and re-sorted so
q10 <= q50 <= q90. (Since 0 <= w_h, the order is already kept; the sort is a guard.)

Input: the saved ensemble predictions of src.ensemble (results/predictions/), valcity group only.
Output: results/shrink_<variant>[_fnoise<x>].json with the 24 weights and what they were fitted on.
Use:  from src.shrink import load_shrink, with_shrink   -> scored variant name gets the suffix "+shrink"
      (src.compare_variants, src.event_metrics and src.bootstrap_ci accept --shrink off|on|both).

Usage:  py -m src.shrink --model lstm --variant res_ws_dm-pressure-temperature-humidity [--seeds 42 43 44]
        py -m src.shrink --model blend --variant blend_<A>__<B>      (v1.1 blend, src/blend.py)
"""
import argparse
import datetime as dt
import json

import numpy as np

from src.utils import RESULTS, load_config, print_groups

SMOOTH = 3


def fit_weights(q50, y, last_pm, smooth=SMOOTH):
    """q50, y: (N, H) ug/m3; last_pm: (N,). Returns dict with 'weights' (H, clipped + smoothed), 'weights_raw'
    (H, least-squares, before clipping), 'weights_clipped' (H, before smoothing) and 'n_windows'."""
    q50, y = np.asarray(q50, dtype="float64"), np.asarray(y, dtype="float64")
    lp = np.asarray(last_pm, dtype="float64")[:, None]
    x, t = q50 - lp, y - lp
    num, den = (x * t).sum(axis=0), (x * x).sum(axis=0)
    raw = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    clipped = np.clip(raw, 0.0, 1.0)
    k = smooth // 2
    smoothed = np.array([clipped[max(0, h - k):h + k + 1].mean() for h in range(len(clipped))])
    return {"weights": smoothed.tolist(), "weights_raw": raw.tolist(), "weights_clipped": clipped.tolist(),
            "smoothing": f"{smooth}-point moving average", "n_windows": int(len(y))}


def apply_shrink(q, last_pm, weights):
    """q: (..., N, H, Q) ug/m3 (a single forecast set or stacked seeds); last_pm: (N,); weights: (H,) or the dict
    from fit_weights / load_shrink. Returns float32 q' = last_pm + w_h (q - last_pm), clipped at 0, sorted on Q."""
    w = np.asarray(weights["weights"] if isinstance(weights, dict) else weights, dtype="float32")
    q = np.asarray(q, dtype="float32")
    lp = np.asarray(last_pm, dtype="float32")[:, None, None]
    out = lp + w[:, None] * (q - lp)
    return np.sort(np.maximum(out, 0.0), axis=-1).astype("float32")


def shrink_path(name, noise=0.0):
    """results/shrink_<name>[_fnoise<x>].json"""
    return RESULTS / (f"shrink_{name}" + (f"_fnoise{noise:g}" if noise else "") + ".json")


def load_shrink(name, noise=0.0):
    """Saved shrinkage weights of a variant, or None if src.shrink was not run for it."""
    p = shrink_path(name, noise)
    return json.loads(p.read_text()) if p.exists() else None


def with_shrink(P, sh=None):
    """Prediction dict from posthoc.get_predictions -> the same with shrinkage applied to every group present
    (ensemble 'q' and every member in 'q_seeds'). Name gets '+shrink', cache key '_shrink'.
    Refuses weights fitted on other seeds or another weather setting."""
    from src.posthoc import load_group
    sh = sh if sh is not None else load_shrink(P["name"], P["noise"])
    if sh is None:
        raise SystemExit(f"No {shrink_path(P['name'], P['noise']).name}: run `py -m src.shrink` for {P['name']} first "
                         "(it fits the weights on the validation cities only).")
    if sorted(sh.get("seeds", [])) != sorted(P["seeds"]) or float(sh.get("future_eval_noise", 0.0)) != P["noise"]:
        raise SystemExit(f"shrink weights for {P['name']} were fitted on seeds {sh.get('seeds')} / noise "
                         f"{sh.get('future_eval_noise')}, not {P['seeds']} / {P['noise']}. Re-run src.shrink.")
    out = {**P, "name": P["name"] + "+shrink", "key": P["key"] + "_shrink", "shrink": sh, "groups": {}}
    for grp, gq in P["groups"].items():
        lp = load_group(grp)["last_pm"]
        out["groups"][grp] = {"q": apply_shrink(gq["q"], lp, sh), "q_seeds": apply_shrink(gq["q_seeds"], lp, sh)}
    return out


def shrink_modes(choice):
    """--shrink off|on|both -> list of booleans (False = plain variant, True = +shrink)."""
    return {"off": [False], "on": [True], "both": [False, True]}[choice]


def main(argv=None):
    """Fit the per-hour shrinkage weights on the validation cities and save them."""
    from src.posthoc import get_predictions, load_group, mae, variant_name
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cnn", "lstm", "blend"],
                    help="blend: --variant blend_<A>__<B> (the 50/50 blend of src/blend.py)")
    ap.add_argument("--variant", default="", help="checkpoint suffix without the seed")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: all seeds found (ensemble)")
    ap.add_argument("--future-eval-noise", type=float, default=0.0)
    args = ap.parse_args(argv)
    cfg = load_config()
    print_groups(cfg)

    name = variant_name(args.model, args.variant)
    # ONLY the validation group is predicted / loaded here; test cities are never touched.
    P = get_predictions(name, args.seeds, noise=args.future_eval_noise, groups=["valcity"])
    vc = load_group("valcity")
    cities = set(vc["city"].tolist())
    if not cities <= set(cfg.get("val_cities") or []) or cities & set(cfg.get("held_out") or []):
        raise SystemExit(f"valcity.npz holds {sorted(cities)}, which are not exactly validation cities. Refusing.")
    sh = fit_weights(P["groups"]["valcity"]["q"][..., 1], vc["y_ug"], vc["last_pm"])
    sh.update(variant=name, members=P["members"], seeds=P["seeds"], future_weather=P["weather"],
              future_eval_noise=P["noise"], fitted_on="valcity", val_cities=sorted(cities),
              date=dt.date.today().isoformat())
    path = shrink_path(name, P["noise"])
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(sh, indent=2))

    q = P["groups"]["valcity"]["q"]
    qs = apply_shrink(q, vc["last_pm"], sh)
    print(f"variant {name} | {P['members']} | {P['weather']}")
    print(f"fitted on validation cities {sorted(cities)}, n={sh['n_windows']} windows")
    print("weights w_h (clipped, smoothed), hours 1..24:\n  " + " ".join(f"{w:.2f}" for w in sh["weights"]))
    print(f"validation MAE (q50): plain {mae(vc['y_ug'], q[..., 1]):.3f} -> +shrink {mae(vc['y_ug'], qs[..., 1]):.3f}"
          f"   persistence {mae(vc['y_ug'], np.repeat(vc['last_pm'][:, None], q.shape[1], axis=1)):.3f}")
    print("NOTE: this validation number is IN-SAMPLE (the weights were fitted on these windows).")
    print(f"-> {path}")


if __name__ == "__main__":
    main()

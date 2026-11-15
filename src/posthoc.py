"""Shared helpers for the post-hoc tools (ensemble, calibrate, event_metrics, compare_variants, figures).

READ-ONLY: these tools only read checkpoints/ and data/processed/; they never train or change a model.
Predictions are cached in results/predictions/ so later steps do not recompute them. Each cache file stores
the modification times of the checkpoints and window file it came from: if training later overwrites a
checkpoint (or windows are rebuilt), the cache is detected as stale and recomputed automatically.

Naming used everywhere:
  variant name = checkpoint name without the seed, e.g. "cnn_res_ws_fut"   (file: cnn_res_ws_fut_s42.pt)
  variant spec = name, optionally with seeds: "cnn_res_ws_fut@42,43,44". Without "@", all seeds found are used.
  groups       = same_test (training cities, later time), valcity (validation cities), heldout (test cities)
  blend name   = "blend_<A>__<B>" (v1.1, src/blend.py): fixed 50/50 average of the ensembles of variants A and B,
                 accepted everywhere a variant name is (get_predictions builds it from A's and B's predictions).
"""
import json

import numpy as np

from src.utils import CHECKPOINTS, PROCESSED, RESULTS, load_config

GROUPS = ["same_test", "valcity", "heldout"]
GROUP_TITLES = {"same_test": "seen cities, later time (same_test)",
                "valcity": "validation cities (valcity; used for model choice + calibration)",
                "heldout": "unseen test cities (heldout)"}
PRED_DIR = RESULTS / "predictions"
REALISTIC_NOISE = 0.25

def weather_label(n_future, noise):
    """Readable label for the kind of future weather a variant was scored with."""
    if not n_future:
        return "no future weather"
    if noise == 0:
        return "PERFECT future weather (ERA5 reanalysis used as forecast)"
    return f"REALISTIC future weather (ERA5 + forecast noise {noise:g})"


def variant_name(model, variant):
    """--model cnn --variant res_ws_fut  ->  cnn_res_ws_fut.  Also accepts a full name or ''/'base'."""
    if variant in (None, "", "base", "none"):
        return model
    return variant if variant == model or variant.startswith(model + "_") else f"{model}_{variant}"


def parse_spec(spec):
    """'cnn_res_ws_fut@42,43' -> ('cnn_res_ws_fut', [42, 43]);  'cnn_res_ws_fut' -> (name, None)."""
    if "@" in spec:
        name, seeds = spec.split("@", 1)
        return name, [int(s) for s in seeds.split(",") if s]
    return spec, None


BLEND_PREFIX, BLEND_SEP = "blend_", "__"
BLEND_WEIGHTS = (0.5, 0.5)   # fixed by the protocol amendment of 2026-11-15: no fitted weights


def blend_name(a, b):
    """Variant name of the 50/50 blend of variants a and b (single underscores only inside a and b)."""
    if BLEND_SEP in a or BLEND_SEP in b or is_blend(a) or is_blend(b):
        raise ValueError(f"cannot blend {a!r} and {b!r} (nested blends / '__' in a name are not supported)")
    return f"{BLEND_PREFIX}{a}{BLEND_SEP}{b}"


def is_blend(name):
    """True for a blend variant name (blend_<A>__<B>)."""
    return name.startswith(BLEND_PREFIX) and BLEND_SEP in name


def blend_parts(name):
    """'blend_<A>__<B>' -> (A, B)."""
    a, b = name[len(BLEND_PREFIX):].split(BLEND_SEP, 1)
    return a, b


def blend_quantiles(qa, qb, weights=BLEND_WEIGHTS):
    """(..., 3) quantile forecasts of two models -> weighted average of each quantile, re-sorted (float32).
    With 0.5/0.5 every quantile lies between the two inputs; identical inputs return the input."""
    qa, qb = np.asarray(qa, dtype="float32"), np.asarray(qb, dtype="float32")
    if qa.shape != qb.shape:
        raise ValueError(f"blend inputs differ in shape: {qa.shape} vs {qb.shape}")
    return np.sort(weights[0] * qa + weights[1] * qb, axis=-1).astype("float32")


def ckpt_mtimes(name, seeds):
    """Modification times of the checkpoints behind a variant (both components for a blend): the cache key."""
    if is_blend(name):
        a, b = blend_parts(name)
        return np.concatenate([ckpt_mtimes(a, seeds), ckpt_mtimes(b, seeds)])
    return np.array([ckpt_path(name, s).stat().st_mtime for s in seeds])


def find_seeds(name):
    """Seeds with a checkpoint <name>_s<seed>.pt. The digit test stops 'cnn' from matching 'cnn_res_s42'.
    For a blend: the seeds both components have."""
    if is_blend(name):
        a, b = blend_parts(name)
        return sorted(set(find_seeds(a)) & set(find_seeds(b)))
    out = []
    for p in CHECKPOINTS.glob(f"{name}_s*.pt"):
        rest = p.stem[len(name) + 2:]
        if rest.isdigit():
            out.append(int(rest))
    return sorted(out)


def ckpt_path(name, seed):
    """Checkpoint path for a variant name and seed."""
    return CHECKPOINTS / f"{name}_s{seed}.pt"


def members_label(seeds):
    """Readable label for a single seed or a seed ensemble."""
    return f"ensemble of {len(seeds)} seeds ({','.join(map(str, seeds))})" if len(seeds) > 1 \
        else f"single seed ({seeds[0]})"


_scaler = None


def scaler():
    """The global train-only scaler (loaded once)."""
    global _scaler
    if _scaler is None:
        with open(PROCESSED / "scaler.json") as f:
            _scaler = json.load(f)
    return _scaler


def to_ugm3(x):
    """Scaled PM2.5 back to ug/m3."""
    s = scaler()
    return x * s["std"][0] + s["mean"][0]


_groups = {}


def load_group(group):
    """Window arrays of one group + the truth in ug/m3. Cached in memory (files are only read)."""
    if group not in _groups:
        d = np.load(PROCESSED / f"{group}.npz")
        g = {k: d[k] for k in d.files}
        g["y_ug"] = to_ugm3(g["y"])
        g["past_ug"] = to_ugm3(g["X"][:, :, 0])
        g["mtime"] = (PROCESSED / f"{group}.npz").stat().st_mtime
        _groups[group] = g
    return _groups[group]


def _predict_one(path, g, noise):
    """(N, 24, 3) ug/m3 forecasts of one checkpoint on one group (sorted quantiles)."""
    import torch
    from src.evaluate import EVAL_NOISE_SEED, load_checkpoint, predict, prepare_inputs
    from src.models import add_future_noise_numpy
    from src.features import pm_scale_from
    model, _ = load_checkpoint(path, load_config(), torch.device("cpu"))
    Xf = add_future_noise_numpy(g["X_future"], noise, seed=EVAL_NOISE_SEED) if model.n_future else None
    # v1.1: the floor belongs to the checkpoint (pm_scale = max(pm_std, floor)); v1 checkpoints -> 3.0
    return predict(model, prepare_inputs(model, g["X"]), torch.device("cpu"), X_future=Xf,
                   last_pm=g["last_pm"], pm_scale=pm_scale_from(g, model.scale_floor)), model.n_future


def checkpoint_uses_future(name, seed):
    """Number of future-weather features a checkpoint was trained with (0 = none). Blend: the larger of the two."""
    if is_blend(name):
        return max(checkpoint_uses_future(p, seed) for p in blend_parts(name))
    import torch
    ck = torch.load(ckpt_path(name, seed), map_location="cpu", weights_only=False)
    return int(ck.get("n_future", 0))


def get_predictions(name, seeds=None, noise=0.0, groups=GROUPS, verbose=True):
    """Ensemble (or single-seed) forecasts for a variant. Returns a dict with per-group
    'q' (N,24,3) = seed-averaged, re-sorted quantiles and 'q_seeds' (S,N,24,3) = each member's forecast."""
    seeds = sorted(seeds) if seeds else find_seeds(name)
    if not seeds:
        raise SystemExit(f"No checkpoints found for variant '{name}' (expected {CHECKPOINTS}/{name}_s<seed>.pt)")
    parts = blend_parts(name) if is_blend(name) else (name,)
    missing = [(p, s) for p in parts for s in seeds if not ckpt_path(p, s).exists()]
    if missing:
        raise SystemExit(f"Missing checkpoints for {name}: {missing}")
    n_future = checkpoint_uses_future(name, seeds[0])
    noise = noise if n_future else 0.0
    key = f"{name}_{'ens' if len(seeds) > 1 else 'seed'}{'-'.join(map(str, seeds))}" + \
          (f"_fnoise{noise:g}" if noise else "")
    mtimes = ckpt_mtimes(name, seeds)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = {"name": name, "seeds": seeds, "key": key, "noise": noise, "n_future": n_future,
           "members": members_label(seeds), "weather": weather_label(n_future, noise), "groups": {}}
    if is_blend(name):
        out["members"] = f"50/50 blend of two {members_label(seeds)}"
        out["blend_of"] = list(parts)
    for grp in groups:
        g = load_group(grp)
        cache = PRED_DIR / f"{key}_{grp}.npz"
        if cache.exists():
            c = np.load(cache)
            if np.array_equal(c["ckpt_mtimes"], mtimes) and float(c["data_mtime"]) == g["mtime"]:
                out["groups"][grp] = {"q": c["q"], "q_seeds": c["q_seeds"]}
                continue
            if verbose:
                print(f"  cache {cache.name} is stale (checkpoint or windows changed) -> recomputing")
        if is_blend(name):
            # 50/50 blend: the ensemble forecast is the blend of the two ENSEMBLE forecasts; each "member" is the
            # blend of the two members with the same seed (used only for the per-seed spread).
            A, B = (get_predictions(p, seeds, noise=noise, groups=[grp], verbose=verbose)["groups"][grp]
                    for p in parts)
            q = blend_quantiles(A["q"], B["q"])
            q_seeds = blend_quantiles(A["q_seeds"], B["q_seeds"])
        else:
            q_seeds = np.stack([_predict_one(ckpt_path(name, s), g, noise)[0] for s in seeds])
            q = np.sort(q_seeds.mean(axis=0), axis=-1).astype("float32")
        np.savez_compressed(cache, q=q, q_seeds=q_seeds.astype("float32"), seeds=np.array(seeds),
                            ckpt_mtimes=mtimes, data_mtime=g["mtime"], noise=noise,
                            city=g["city"], end_time=g["end_time"])
        out["groups"][grp] = {"q": q, "q_seeds": q_seeds}
    return out


def baseline_predictions(group, out_len=24):
    """Persistence, same-hour-yesterday and ridge forecasts (N, 24) in ug/m3 (no future weather used).
    Ridge is fit on the TRAINING windows only and cached with the train file's mtime."""
    from src.baselines import same_hour_yesterday
    g = load_group(group)
    preds = {"persistence": np.repeat(g["last_pm"][:, None], out_len, axis=1),
             "same_hour_yesterday": to_ugm3(same_hour_yesterday(g["X"], out_len))}
    tr_path = PROCESSED / "train.npz"
    cache = PRED_DIR / f"baseline_ridge_{group}.npz"
    if cache.exists() and float(np.load(cache)["train_mtime"]) == tr_path.stat().st_mtime \
            and float(np.load(cache)["data_mtime"]) == g["mtime"]:
        preds["ridge"] = np.load(cache)["pred"]
    else:
        preds["ridge"] = to_ugm3(_ridge().predict(g["X"].reshape(len(g["X"]), -1))).astype("float32")
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, pred=preds["ridge"], train_mtime=tr_path.stat().st_mtime, data_mtime=g["mtime"])
    return preds


_ridge_model = None


def _ridge():
    global _ridge_model
    if _ridge_model is None:
        from sklearn.linear_model import Ridge
        tr = np.load(PROCESSED / "train.npz")
        _ridge_model = Ridge(alpha=1.0).fit(tr["X"].reshape(len(tr["X"]), -1), tr["y"])
    return _ridge_model


def mae(y, p):
    """Mean absolute error."""
    return float(np.abs(p - y).mean())


def rmse(y, p):
    """Root mean squared error."""
    return float(np.sqrt(((p - y) ** 2).mean()))


def skill(mae_model, mae_persist):
    """1 - MAE_model / MAE_persistence: 0 = no better than 'tomorrow = now', 1 = perfect, < 0 = worse."""
    return float(1 - mae_model / mae_persist) if mae_persist > 0 else float("nan")


def coverage_width(y, lo, hi):
    """Share of values inside [lo, hi] and the mean interval width."""
    return float(((y >= lo) & (y <= hi)).mean()), float((hi - lo).mean())


def onset_scores(y, last_pm, warn_max, thr):
    """Onset event = currently below thr (last observed < thr) AND the true max of the next 24 h >= thr.
    Scored only on windows that START below thr, because an onset warning is only meaningful then
    (if it is already above, the alert is simply 'it is high now').
    warn_max: (N,) forecast max over the 24 h used by a warning rule; warning = warn_max >= thr."""
    eligible = last_pm < thr
    event = (y.max(axis=1) >= thr)[eligible]
    warn = (warn_max >= thr)[eligible]
    tp, fp, fn = int((event & warn).sum()), int((~event & warn).sum()), int((event & ~warn).sum())
    rec = tp / (tp + fn) if tp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return {"windows_below_thr": int(eligible.sum()), "events": int(event.sum()), "warnings": int(warn.sum()),
            "tp": tp, "fp": fp, "fn": fn, "recall": rec, "precision": prec, "f1": f1}


def fmt(x, nd=3):
    """Format a number for a table (n/a for NaN)."""
    if isinstance(x, float):
        return "n/a" if np.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def write_markdown(df, path, title, notes=()):
    """Plain markdown table (no extra dependency like `tabulate`)."""
    lines = [f"# {title}", ""] + [f"> {n}" for n in notes] + ([""] if notes else [])
    cols = list(df.columns)
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join("---" for _ in cols) + "|")
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

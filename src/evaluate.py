"""Metrics + evaluation of trained checkpoints on every window group, reported separately.

Groups: train, same_val, same_test (training cities, by time), valcity (validation cities - used for model
choice, so NOT an unbiased test), heldout (test cities, the honest unseen-city score).
All metrics are in ug/m3 (model outputs are converted back first with to_ugm3_quantiles).

Models with --future weather are fed ERA5 weather for the next 24 h = a PERFECT weather forecast. Use
--future-eval-noise 0.25 to score the same checkpoint with realistic forecast error; report both numbers.

Run:  python -m src.evaluate                           (perfect future weather)
      python -m src.evaluate --future-eval-noise 0.25  (noisy future weather, fixed seed 123)
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src.features import PM_SCALE_FLOOR, TARGET_INDEX, demean_features, drop_features, pm_scale_from
from src.utils import CHECKPOINTS, PROCESSED, RESULTS, get_device, load_config, print_groups

TEST_SETS = ["train", "same_val", "same_test", "valcity", "heldout"]
EVAL_NOISE_SEED = 123


def load_scaler():
    """Load the global train-only scaler saved by src.windows."""
    with open(PROCESSED / "scaler.json") as f:
        return json.load(f)


def to_ugm3(x, scaler):
    """Scaled PM2.5 -> ug/m3 (inverse of the global train-only scaler)."""
    return x * scaler["std"][TARGET_INDEX] + scaler["mean"][TARGET_INDEX]


def compute_metrics(y_true, y_med, lo=None, hi=None, threshold=55.5):
    """y_*: (N, H) in ug/m3. lo/hi: optional interval bounds (e.g. 10th/90th percentile)."""
    err = y_med - y_true
    m = {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean()))}
    if lo is not None and hi is not None:
        m["coverage_80"] = float(((y_true >= lo) & (y_true <= hi)).mean())
    t, p = (y_true >= threshold).ravel(), (y_med >= threshold).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(t, p, average="binary", zero_division=0)
    m.update(precision=float(prec), recall=float(rec), f1=float(f1), n=int(len(y_true)))
    return m


def mae_by_horizon(y_true, y_med):
    """Mean absolute error for each lead hour (one value per column)."""
    return np.abs(y_med - y_true).mean(axis=0)


def prepare_inputs(model, X):
    """Apply the same input ablations the model was trained with (stored in the checkpoint)."""
    X = drop_features(X, model.drop) if model.drop else X
    return demean_features(X, model.demean) if model.demean else X


def predict(model, X, device, batch=512, X_future=None, last_pm=None, pm_scale=None, scaler=None):
    """Returns (N, H, Q) quantile forecasts IN ug/m3, sorted so quantiles never cross.
    Works for every flag combination: the checkpoint's flags (on `model`) decide how outputs are decoded."""
    import torch
    from src.models import to_ugm3_quantiles
    scaler = scaler if scaler is not None else model.scaler
    n = len(X)
    last_pm = np.zeros(n, "float32") if last_pm is None else last_pm
    pm_scale = np.ones(n, "float32") if pm_scale is None else pm_scale
    if model.n_future and X_future is None:
        raise ValueError("this checkpoint was trained with --future weather: X_future is required")
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, n, batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(device)
            raw = model(xb, torch.from_numpy(np.ascontiguousarray(X_future[i:i + batch])).to(device)) \
                if model.n_future else model(xb)
            q = to_ugm3_quantiles(raw, torch.from_numpy(last_pm[i:i + batch]).to(device),
                                  torch.from_numpy(pm_scale[i:i + batch]).to(device), scaler, model.window_scale)
            out.append(q.cpu().numpy())
    return np.concatenate(out)


def load_checkpoint(path, cfg, device):
    """Rebuild the exact model from the checkpoint alone (flags, sizes, scaler). `cfg` is only a fallback
    for checkpoints written before these fields existed."""
    import torch
    from src.models import build_model
    ck = torch.load(path, map_location=device, weights_only=False)
    arch = ck.get("arch_cfg", cfg)
    residual, window_scale = ck.get("residual", False), ck.get("window_scale", False)
    n_future = ck.get("n_future", 0)
    model = build_model(ck["model"], ck["n_features"], arch, residual=residual, window_scale=window_scale,
                        n_future=n_future).to(device)
    model.load_state_dict(ck["state_dict"])
    model.drop = ck.get("drop", [])
    model.demean = ck.get("demean", [])
    model.future = ck.get("future", "none")
    model.future_label = ck.get("future_label", "")
    model.scaler = ck.get("scaler") or load_scaler()
    model.seed = ck.get("seed")
    # v1.1: window-scale floor and tuning settings travel with the checkpoint. Checkpoints written before v1.1
    # have no such fields; they were all trained with the v1 floor 3.0.
    model.scale_floor = float(ck.get("scale_floor", PM_SCALE_FLOOR))
    model.hparams = ck.get("hparams", {})
    model.augment = bool(ck.get("augment", False))
    tag = ck.get("tag")
    if tag is None:
        tag = ck["model"] + ("_res" if residual else "") + \
              (("_no-" + "-".join(model.drop)) if model.drop else "") + \
              (("_dm-" + "-".join(model.demean)) if model.demean else "")
    name = tag.rsplit("_s", 1)[0] if ck.get("tag") else tag
    return model, name


def main(argv=None):
    """Evaluate every checkpoint on every window group and write the deep_results CSV files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--future-eval-noise", type=float, default=0.0,
                    help="std factor of Gaussian noise on future weather at test time (0 = perfect ERA5 forecast)")
    ap.add_argument("--sets", default=",".join(TEST_SETS), help="comma-separated groups to evaluate")
    args = ap.parse_args(argv)
    from src.models import add_future_noise_numpy

    cfg = load_config()
    print_groups(cfg)
    device = get_device()
    thr = cfg["alerts"]["high_threshold"]
    noise = args.future_eval_noise
    rows, horizon_rows = [], []

    for ckpt in sorted(CHECKPOINTS.glob("*.pt")):
        model, name = load_checkpoint(ckpt, cfg, device)
        seed = model.seed if model.seed is not None else ckpt.stem.split("seed")[-1]
        if model.n_future:
            weather = "ERA5 perfect forecast" if noise == 0 else f"ERA5 + forecast noise {noise:g}"
        else:
            weather = "none"
        for set_name in [s for s in args.sets.split(",") if s]:
            path = PROCESSED / f"{set_name}.npz"
            if not path.exists():
                continue
            d = np.load(path)
            Xf = None
            if model.n_future:
                Xf = add_future_noise_numpy(d["X_future"], noise, seed=EVAL_NOISE_SEED)
            pred = predict(model, prepare_inputs(model, d["X"]), device, X_future=Xf,
                           last_pm=d["last_pm"] if "last_pm" in d.files else None,
                           pm_scale=pm_scale_from(d, model.scale_floor))
            y = to_ugm3(d["y"], model.scaler)
            lo, med, hi = pred[..., 0], pred[..., 1], pred[..., -1]
            m = compute_metrics(y, med, lo, hi, thr)
            rows.append({"model": name, "seed": seed, "set": set_name, "future_weather": weather, **m})
            for h, v in enumerate(mae_by_horizon(y, med), start=1):
                horizon_rows.append({"model": name, "seed": seed, "set": set_name, "future_weather": weather,
                                     "hour": h, "mae": v})

    if not rows:
        raise SystemExit("No checkpoints or test sets found. Run windows.py and train.py first.")
    RESULTS.mkdir(exist_ok=True)
    suffix = "" if noise == 0 else f"_fnoise{noise:g}"
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"deep_results{suffix}.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(RESULTS / f"deep_mae_by_horizon{suffix}.csv", index=False)
    print(df.to_string(index=False))
    print("\nNOTE: models with future weather use ERA5 reanalysis as a PERFECT 24 h weather forecast"
          + ("." if noise == 0 else f", here with added forecast noise {noise:g} (seed {EVAL_NOISE_SEED})."))
    print("\nMean over seeds:")
    print(df.groupby(["model", "future_weather", "set"])[["mae", "rmse", "coverage_80", "f1"]].mean().round(3))


if __name__ == "__main__":
    main()

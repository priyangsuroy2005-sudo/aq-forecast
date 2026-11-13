"""Train a quantile forecaster with early stopping on whole VALIDATION CITIES (leave-city-out).

Run:  python -m src.train --model lstm --seed 42
      python -m src.train --model cnn  --seed 42 --residual --window-scale --future weather

Flags (all switchable for ablations; all stored in the checkpoint and in the file name):
  --residual           predict the change from the last observed PM2.5                       -> _res
  --window-scale       per-window scaling of the PM2.5 output (Change C; needs --residual)    -> _ws
  --future weather     feed the next 24 h of (ERA5 = perfect-forecast) weather (Change G)     -> _fut
  --future-noise 0.25  training-only noise on the future block (std grows with lead hour)     -> _fut-n<x> if not 0.25
  --seed N                                                                                    -> _s<N>
"""
import argparse
import csv
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.features import DEMEAN_GROUPS, DROP_GROUPS, TARGET_INDEX, demean_features, drop_features
from src.losses import pinball_loss
from src.models import add_future_noise_torch, build_model, to_ugm3_quantiles, training_target
from src.utils import CHECKPOINTS, PROCESSED, RESULTS, get_device, load_config, set_seed

DEFAULT_FUTURE_NOISE = 0.25
FUTURE_LABEL = "ERA5 reanalysis weather used as a PERFECT 24 h forecast"


def build_parser():
    """Command-line options of the training script."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lstm", choices=["lstm", "cnn"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--residual", action="store_true", help="predict change from last observed PM2.5")
    ap.add_argument("--window-scale", action="store_true",
                    help="per-window PM2.5 scaling: target = (y - last_pm) / pm_scale (requires --residual)")
    ap.add_argument("--future", default="none", choices=["none", "weather"],
                    help="'weather' = also feed the known weather of the next 24 h")
    ap.add_argument("--future-noise", type=float, default=DEFAULT_FUTURE_NOISE,
                    help="TRAINING-only Gaussian noise on scaled future weather, std = noise*h/24 at lead hour h")
    ap.add_argument("--drop", default="", help=f"comma-separated feature groups to zero out: {','.join(DROP_GROUPS)}")
    ap.add_argument("--demean", default="",
                    help=f"comma-separated features to make relative to their window mean: {','.join(DEMEAN_GROUPS)}")
    return ap


def parse_args(argv=None):
    """Parse and validate the training options."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.window_scale and not args.residual:
        ap.error("--window-scale requires --residual (the scaled target is a change from last_pm)")
    if args.future_noise < 0:
        ap.error("--future-noise must be >= 0")
    args.drop = [g for g in args.drop.split(",") if g]
    bad = [g for g in args.drop if g not in DROP_GROUPS]
    if bad:
        ap.error(f"unknown --drop group(s) {bad}; choose from {list(DROP_GROUPS)}")
    args.demean = [g for g in args.demean.split(",") if g]
    bad = [g for g in args.demean if g not in DEMEAN_GROUPS]
    if bad:
        ap.error(f"unknown --demean group(s) {bad}; choose from {list(DEMEAN_GROUPS)}")
    return args


def make_tag(model, residual, window_scale, future, future_noise, drop, demean, seed):
    """File-name tag. Every switch is visible, so two different setups can never overwrite each other."""
    tag = model + ("_res" if residual else "") + ("_ws" if window_scale else "")
    if future == "weather":
        tag += "_fut" + ("" if future_noise == DEFAULT_FUTURE_NOISE else f"-n{future_noise:g}")
    if drop:
        tag += "_no-" + "-".join(drop)
    if demean:
        tag += "_dm-" + "-".join(demean)
    return f"{tag}_s{seed}"


def load_group(name, drop=(), demean=()):
    """Load one window group as tensors (X, y, last_pm, pm_scale, X_future). Input-feature ablations
    (drop/demean) are applied here exactly as evaluate.py applies them at test time."""
    d = np.load(PROCESSED / f"{name}.npz")
    X = d["X"]
    if drop:
        X = drop_features(X, drop)
    if demean:
        X = demean_features(X, demean)
    n = len(X)
    Xf = d["X_future"] if "X_future" in d.files else np.zeros((n, 0, 0), "float32")
    lp = d["last_pm"] if "last_pm" in d.files else np.zeros(n, "float32")
    ps = d["pm_scale"] if "pm_scale" in d.files else np.ones(n, "float32")
    return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (X, d["y"], lp, ps, Xf))


def group_cities(cfg):
    """City names per group, read from the window files (= what is really in the data). heldout is taken
    from config.yaml so train.py never opens the held-out test file at all."""
    out = {}
    for g in ["train", "same_val", "same_test", "valcity"]:
        p = PROCESSED / f"{g}.npz"
        out[g] = sorted(set(np.load(p)["city"].tolist())) if p.exists() else []
    out["heldout"] = sorted(cfg.get("held_out") or [])
    return out


def forward(model, X, Xf, use_future):
    """Run the model with or without the future-weather input."""
    return model(X, Xf) if use_future else model(X)


def batch_loss(model, batch, ctx, device, train):
    """Pinball loss in the model's own units (normalised deltas when --window-scale)."""
    X, y, lp, ps, Xf = (t.to(device) for t in batch)
    if ctx["use_future"] and train:
        Xf = add_future_noise_torch(Xf, ctx["future_noise"])
    target = training_target(y, lp, ps, ctx["scaler"], ctx["window_scale"])
    return pinball_loss(forward(model, X, Xf, ctx["use_future"]), target, ctx["quantiles"])


def run_epoch(model, loader, ctx, device, optimizer=None):
    """One pass over a data loader; trains if an optimizer is given. Returns the mean loss."""
    model.train(optimizer is not None)
    total, n = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            loss = batch_loss(model, batch, ctx, device, train=optimizer is not None)
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(batch[0])
            n += len(batch[0])
    return total / n


@torch.no_grad()
def pinball_ugm3(model, loader, ctx, device):
    """Mean pinball loss in ug/m3 after converting back (and sorting quantiles). Units are the same for
    every flag combination, so this number can compare models; used for checkpoint selection."""
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        X, y, lp, ps, Xf = (t.to(device) for t in batch)
        q = to_ugm3_quantiles(forward(model, X, Xf, ctx["use_future"]), lp, ps, ctx["scaler"], ctx["window_scale"])
        y_raw = y * ctx["scaler"]["std"][TARGET_INDEX] + ctx["scaler"]["mean"][TARGET_INDEX]
        total += pinball_loss(q, y_raw, ctx["quantiles"]).item() * len(X)
        n += len(X)
    return total / n


def prepare(args, cfg, device):
    """Everything needed to train: data loaders, model, optimiser, context. Shared with sanity_checks.py."""
    with open(PROCESSED / "scaler.json") as f:
        scaler = json.load(f)
    use_future = args.future == "weather"
    tr = load_group("train", args.drop, args.demean)
    if use_future and tr[4].shape[1] == 0:
        raise SystemExit("--future weather needs X_future in the window files. Re-run `python -m src.windows`.")
    va = load_group("same_val", args.drop, args.demean)
    has_vc = (PROCESSED / "valcity.npz").exists()
    vc = load_group("valcity", args.drop, args.demean) if has_vc else None
    bs = cfg["training"]["batch_size"]
    model = build_model(args.model, tr[0].shape[2], cfg, residual=args.residual, window_scale=args.window_scale,
                        n_future=tr[4].shape[2] if use_future else 0).to(device)
    return {
        "scaler": scaler, "use_future": use_future, "window_scale": args.window_scale,
        "future_noise": args.future_noise, "quantiles": cfg["quantiles"], "model": model,
        "opt": torch.optim.Adam(model.parameters(), lr=cfg["training"]["lr"]),
        "tr_loader": DataLoader(TensorDataset(*tr), batch_size=bs, shuffle=True),
        "va_loader": DataLoader(TensorDataset(*va), batch_size=512),
        "vc_loader": DataLoader(TensorDataset(*vc), batch_size=512) if has_vc else None,
        "n_features": tr[0].shape[2], "n_future": tr[4].shape[2] if use_future else 0,
    }


def first_batch_loss(argv):
    """Loss of the very first training batch for a fresh seeded run (used by the determinism check)."""
    args, cfg = parse_args(argv), load_config()
    set_seed(args.seed if args.seed is not None else cfg["seed"])
    ctx = prepare(args, cfg, torch.device("cpu"))
    ctx["model"].train()
    return batch_loss(ctx["model"], next(iter(ctx["tr_loader"])), ctx, torch.device("cpu"), train=True).item()


def main(argv=None):
    """Train one model and save the best checkpoint and the training log."""
    args = parse_args(argv)
    cfg = load_config()
    seed = args.seed if args.seed is not None else cfg["seed"]
    epochs = args.epochs or cfg["training"]["epochs"]

    groups = group_cities(cfg)
    print("groups | " + " | ".join(f"{g}: {', '.join(c) or '-'}" for g, c in groups.items()))
    leaked = set(groups["train"]) & (set(cfg.get("held_out") or []) | set(cfg.get("val_cities") or []))
    if leaked:
        raise SystemExit(f"LEAK: held-out/validation cities {sorted(leaked)} found in train.npz. Re-run src.windows.")

    set_seed(seed)
    device = get_device()
    ctx = prepare(args, cfg, device)
    model, opt = ctx["model"], ctx["opt"]
    has_vc = ctx["vc_loader"] is not None
    if not has_vc:
        print("WARNING: no val_cities windows (valcity.npz missing) -> falling back to the old behaviour: "
              "early stopping on the same-city validation slice (same_val).")
    if ctx["use_future"]:
        print(f"future weather: {FUTURE_LABEL}; training noise = {args.future_noise} * h/24")

    CHECKPOINTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    tag = make_tag(args.model, args.residual, args.window_scale, args.future, args.future_noise,
                   args.drop, args.demean, seed)
    ckpt = CHECKPOINTS / f"{tag}.pt"
    log_path = RESULTS / f"train_log_{tag}.csv"
    selection = "valcity_pinball_ugm3" if has_vc else "same_val_loss"
    best, bad = float("inf"), 0

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "same_val_loss", "same_val_pinball_ugm3",
                         "valcity_pinball_ugm3", "selection"])
        for epoch in range(1, epochs + 1):
            tr = run_epoch(model, ctx["tr_loader"], ctx, device, opt)
            va = run_epoch(model, ctx["va_loader"], ctx, device)
            va_ug = pinball_ugm3(model, ctx["va_loader"], ctx, device)
            vc_ug = pinball_ugm3(model, ctx["vc_loader"], ctx, device) if has_vc else None
            sel = vc_ug if has_vc else va
            writer.writerow([epoch, tr, va, va_ug, "" if vc_ug is None else vc_ug, sel]); f.flush()
            vc_txt = f"{vc_ug:.3f}" if has_vc else "n/a"
            print(f"epoch {epoch:3d}  train {tr:.4f}  same_val {va:.4f} ({va_ug:.3f} ug)  "
                  f"valcity {vc_txt} ug  selection {sel:.4f}")
            if sel < best - 1e-5:
                best, bad = sel, 0
                torch.save({
                    "model": args.model, "state_dict": model.state_dict(), "n_features": ctx["n_features"],
                    "residual": args.residual, "window_scale": args.window_scale,
                    "future": args.future, "n_future": ctx["n_future"], "future_noise": args.future_noise,
                    "future_cols": ctx["scaler"]["future"]["columns"] if ctx["use_future"] else [],
                    "future_label": FUTURE_LABEL if ctx["use_future"] else "",
                    "drop": args.drop, "demean": args.demean, "seed": seed, "tag": tag,
                    "scaler": ctx["scaler"],
                    "arch_cfg": {"training": cfg["training"], "window": cfg["window"], "quantiles": cfg["quantiles"]},
                    "selection": selection, "best": best, "epoch": epoch,
                }, ckpt)
            else:
                bad += 1
                if bad >= cfg["training"]["patience"]:
                    print("early stopping")
                    break
    print(f"best selection metric {best:.4f} ({selection}) -> {ckpt}")


if __name__ == "__main__":
    main()

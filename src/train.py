"""Train a quantile forecaster with early stopping on whole VALIDATION CITIES (leave-city-out).

Run:  python -m src.train --model lstm --seed 42
      python -m src.train --model cnn  --seed 42 --residual --window-scale --future weather

Flags (all switchable for ablations; all stored in the checkpoint and in the file name):
  --residual           predict the change from the last observed PM2.5                       -> _res
  --window-scale       per-window scaling of the PM2.5 output (Change C; needs --residual)    -> _ws
  --future weather     feed the next 24 h of (ERA5 = perfect-forecast) weather (Change G)     -> _fut
  --future-noise 0.25  training-only noise on the future block (std grows with lead hour)     -> _fut-n<x> if not 0.25
  --seed N                                                                                    -> _s<N>
v1.1 tuning settings. Defaults come from config.yaml (training block) and the v1 floor 3.0, so a run without them
is exactly a v1 run. Each appears in the file name ONLY when it differs from the default, so v1 names are unchanged:
  --lr X               Adam learning rate                                                     -> _lr<X>
  --dropout X          dropout of the LSTM / CNN blocks                                       -> _do<X>
  --hidden N           hidden size (LSTM units / CNN channels)                                -> _h<N>
  --weight-decay X     Adam weight decay (L2 penalty)                                         -> _wd<X>
  --scale-floor X      window-scale floor in ug/m3: pm_scale = max(pm_std, X) (needs --window-scale) -> _fl<X>
  --augment            training-only PM2.5 rescaling (x0.7..1.4) + 2% input noise (see augment_batch) -> _aug

Early stopping / checkpoint choice: mean pinball loss in ug/m3 over ALL windows of the validation cities pooled
(valcity.npz; any number of validation cities). The city groups are printed at the start of every run.
"""
import argparse
import copy
import csv
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.features import (DEMEAN_GROUPS, DROP_GROUPS, PM_SCALE_FLOOR, TARGET_INDEX, demean_features,
                          drop_features)
from src.losses import pinball_loss
from src.models import add_future_noise_torch, build_model, to_ugm3_quantiles, training_target
from src.utils import CHECKPOINTS, PROCESSED, RESULTS, get_device, load_config, set_seed

DEFAULT_FUTURE_NOISE = 0.25
FUTURE_LABEL = "ERA5 reanalysis weather used as a PERFECT 24 h forecast"
# Augmentation settings (v1.1, only with --augment). Why: the model sees 14+ cities only; rescaling a window's
# PM2.5 by a random factor shows it the same shapes at other pollution levels (a cleaner or dirtier city), and the
# small noise discourages copying the last value exactly. The ranges are fixed by docs/V1_1_PROTOCOL.md.
AUG_LOW, AUG_HIGH, AUG_NOISE = 0.7, 1.4, 0.02
# Tunable settings: CLI name -> (key in config.yaml training block, file-name prefix, type)
HPARAMS = {"lr": ("lr", "lr", float), "dropout": ("dropout", "do", float), "hidden": ("hidden", "h", int),
           "weight_decay": ("weight_decay", "wd", float)}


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
    # v1.1 tuning settings (None = default from config.yaml / the v1 floor)
    ap.add_argument("--lr", type=float, default=None, help="Adam learning rate (default: config training.lr)")
    ap.add_argument("--dropout", type=float, default=None, help="dropout (default: config training.dropout)")
    ap.add_argument("--hidden", type=int, default=None, help="hidden size (default: config training.hidden)")
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="Adam weight decay (default: config training.weight_decay, 0.0 if missing)")
    ap.add_argument("--scale-floor", type=float, default=None,
                    help=f"window-scale floor in ug/m3, pm_scale = max(pm_std, floor) (default {PM_SCALE_FLOOR}; "
                         "needs --window-scale)")
    ap.add_argument("--augment", action="store_true",
                    help=f"TRAINING-only: PM2.5 x U({AUG_LOW},{AUG_HIGH}) per window + input noise of "
                         f"{AUG_NOISE:g} x the window's PM2.5 std")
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
    if args.lr is not None and args.lr <= 0:
        ap.error("--lr must be > 0")
    if args.dropout is not None and not 0 <= args.dropout < 1:
        ap.error("--dropout must be in [0, 1)")
    if args.hidden is not None and args.hidden < 1:
        ap.error("--hidden must be >= 1")
    if args.weight_decay is not None and args.weight_decay < 0:
        ap.error("--weight-decay must be >= 0")
    if args.scale_floor is not None:
        if args.scale_floor <= 0:
            ap.error("--scale-floor must be > 0")
        if not args.window_scale and args.scale_floor != PM_SCALE_FLOOR:
            # Without window scaling pm_scale is never used, so a different floor would only create a duplicate
            # model under a different name.
            ap.error("--scale-floor only has an effect with --window-scale")
    return args


def resolve_hparams(args, cfg):
    """Effective tuning settings of a run: the CLI value if given, otherwise the default (config.yaml / v1)."""
    t = cfg["training"]
    hp = {}
    for name, (key, _, typ) in HPARAMS.items():
        v = getattr(args, name, None)
        default = t.get(key, 0.0) if key == "weight_decay" else t[key]
        hp[name] = typ(default if v is None else v)
    floor = getattr(args, "scale_floor", None)
    hp["scale_floor"] = float(PM_SCALE_FLOOR if floor is None else floor)
    hp["augment"] = bool(getattr(args, "augment", False))
    return hp


def hparam_overrides(args, cfg):
    """Only the tuning settings that DIFFER from the defaults, as {name: value} (used for the file name)."""
    hp, default = resolve_hparams(args, cfg), resolve_hparams(argparse.Namespace(), cfg)
    return {k: v for k, v in hp.items() if v != default[k]}


def make_tag(model, residual, window_scale, future, future_noise, drop, demean, seed, overrides=None):
    """File-name tag. Every switch is visible, so two different setups can never overwrite each other.
    `overrides` = hparam_overrides(...): only non-default v1.1 settings appear, so every v1 name is unchanged."""
    tag = model + ("_res" if residual else "") + ("_ws" if window_scale else "")
    if future == "weather":
        tag += "_fut" + ("" if future_noise == DEFAULT_FUTURE_NOISE else f"-n{future_noise:g}")
    if drop:
        tag += "_no-" + "-".join(drop)
    if demean:
        tag += "_dm-" + "-".join(demean)
    ov = overrides or {}
    for name, (_, prefix, typ) in HPARAMS.items():
        if name in ov:
            tag += f"_{prefix}{ov[name]:g}" if typ is float else f"_{prefix}{ov[name]}"
    if "scale_floor" in ov:
        tag += f"_fl{ov['scale_floor']:g}"
    if ov.get("augment"):
        tag += "_aug"
    return f"{tag}_s{seed}"


def group_has_pm_std(name):
    """True if the window file was built by v1.1 windows.py (raw pm_std), False for v1 files (pm_scale only)."""
    return "pm_std" in np.load(PROCESSED / f"{name}.npz").files


def load_group(name, drop=(), demean=()):
    """Load one window group as tensors (X, y, last_pm, pm_std, X_future). Input-feature ablations
    (drop/demean) are applied here exactly as evaluate.py applies them at test time.

    The 4th tensor is the RAW std of the 72 input hours; the floor is applied per run in batch_loss / pinball_ugm3
    (pm_scale = max(pm_std, floor)). v1 files only have pm_scale = max(std, 3): it is returned in its place, which
    gives exactly the same pm_scale for any floor >= 3 (prepare() refuses smaller floors and --augment for them)."""
    d = np.load(PROCESSED / f"{name}.npz")
    X = d["X"]
    if drop:
        X = drop_features(X, drop)
    if demean:
        X = demean_features(X, demean)
    n = len(X)
    Xf = d["X_future"] if "X_future" in d.files else np.zeros((n, 0, 0), "float32")
    lp = d["last_pm"] if "last_pm" in d.files else np.zeros(n, "float32")
    ps = d["pm_std"] if "pm_std" in d.files else (d["pm_scale"] if "pm_scale" in d.files else np.ones(n, "float32"))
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


def pm_scale_t(pm_std, floor):
    """Torch version of features.scale_from_std: max(pm_std, floor) (bit-exact with v1 for floor 3.0)."""
    return torch.clamp(pm_std, min=float(floor))


def augment_batch(X, y, last_pm, pm_std, scaler, low=AUG_LOW, high=AUG_HIGH, noise=AUG_NOISE):
    """TRAINING-ONLY augmentation of one batch (uses torch's global RNG -> reproducible with set_seed).

    Per window: draw a ~ U(low, high) and multiply its RAW PM2.5 (ug/m3) by a, for the 72 input hours AND the 24
    target hours; then add Gaussian noise with std = noise x (the window's new pm_std) to the INPUT PM2.5 only.
    Scaled values are recomputed with the global scaler. last_pm and pm_std are scaled by the same a (they describe
    the rescaled clean window; the noise is input jitter, not a new observation), so the window-scale target
    (y - last_pm) / max(pm_std, floor) stays consistent.
    Returns (X', y', last_pm', pm_std', a). Inputs are not modified."""
    m, s = scaler["mean"][TARGET_INDEX], scaler["std"][TARGET_INDEX]
    a = low + (high - low) * torch.rand(len(X), dtype=X.dtype, device=X.device)
    new_std = pm_std * a
    raw_in = (X[..., TARGET_INDEX] * s + m) * a[:, None]
    if noise > 0:
        raw_in = raw_in + torch.randn_like(raw_in) * (noise * new_std)[:, None]
    X2 = X.clone()
    X2[..., TARGET_INDEX] = (raw_in - m) / s
    y2 = ((y * s + m) * a[:, None] - m) / s
    return X2, y2, last_pm * a, new_std, a


def batch_loss(model, batch, ctx, device, train):
    """Pinball loss in the model's own units (normalised deltas when --window-scale)."""
    X, y, lp, pstd, Xf = (t.to(device) for t in batch)
    if train and ctx.get("augment"):
        X, y, lp, pstd, _ = augment_batch(X, y, lp, pstd, ctx["scaler"])
    if ctx["use_future"] and train:
        Xf = add_future_noise_torch(Xf, ctx["future_noise"])
    ps = pm_scale_t(pstd, ctx.get("scale_floor", PM_SCALE_FLOOR))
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
    every flag combination, so this number can compare models; used for checkpoint selection.
    It is the mean over ALL windows of the loader pooled (for valcity: all validation cities together)."""
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        X, y, lp, pstd, Xf = (t.to(device) for t in batch)
        ps = pm_scale_t(pstd, ctx.get("scale_floor", PM_SCALE_FLOOR))
        q = to_ugm3_quantiles(forward(model, X, Xf, ctx["use_future"]), lp, ps, ctx["scaler"], ctx["window_scale"])
        y_raw = y * ctx["scaler"]["std"][TARGET_INDEX] + ctx["scaler"]["mean"][TARGET_INDEX]
        total += pinball_loss(q, y_raw, ctx["quantiles"]).item() * len(X)
        n += len(X)
    return total / n


def model_cfg(cfg, hp):
    """Copy of the config with the run's hidden size / dropout / lr / weight decay in the training block. It is
    stored in the checkpoint as arch_cfg, so evaluate.load_checkpoint rebuilds exactly this architecture."""
    c = copy.deepcopy(cfg)
    c["training"].update(hidden=hp["hidden"], dropout=hp["dropout"], lr=hp["lr"], weight_decay=hp["weight_decay"])
    return c


def prepare(args, cfg, device):
    """Everything needed to train: data loaders, model, optimiser, context. Shared with sanity_checks.py."""
    with open(PROCESSED / "scaler.json") as f:
        scaler = json.load(f)
    hp = resolve_hparams(args, cfg)
    legacy = not group_has_pm_std("train")
    if legacy and (hp["scale_floor"] < PM_SCALE_FLOOR or hp["augment"]):
        raise SystemExit("These window files were built by v1 (pm_scale only, no pm_std). A scale floor below "
                         f"{PM_SCALE_FLOOR} or --augment needs pm_std: re-run `python -m src.windows`.")
    use_future = args.future == "weather"
    tr = load_group("train", args.drop, args.demean)
    if use_future and tr[4].shape[1] == 0:
        raise SystemExit("--future weather needs X_future in the window files. Re-run `python -m src.windows`.")
    va = load_group("same_val", args.drop, args.demean)
    has_vc = (PROCESSED / "valcity.npz").exists()
    vc = load_group("valcity", args.drop, args.demean) if has_vc else None
    bs = cfg["training"]["batch_size"]
    mcfg = model_cfg(cfg, hp)
    model = build_model(args.model, tr[0].shape[2], mcfg, residual=args.residual, window_scale=args.window_scale,
                        n_future=tr[4].shape[2] if use_future else 0).to(device)
    return {
        "scaler": scaler, "use_future": use_future, "window_scale": args.window_scale,
        "future_noise": args.future_noise, "quantiles": cfg["quantiles"], "model": model,
        "opt": torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]),
        "tr_loader": DataLoader(TensorDataset(*tr), batch_size=bs, shuffle=True),
        "va_loader": DataLoader(TensorDataset(*va), batch_size=512),
        "vc_loader": DataLoader(TensorDataset(*vc), batch_size=512) if has_vc else None,
        "n_features": tr[0].shape[2], "n_future": tr[4].shape[2] if use_future else 0,
        "hparams": hp, "scale_floor": hp["scale_floor"], "augment": hp["augment"], "arch_cfg": mcfg,
        "legacy_windows": legacy,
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
    print(f"         {len(groups['train'])} training, {len(groups['valcity'])} validation, "
          f"{len(groups['heldout'])} test cities (test windows are never opened here)")
    leaked = set(groups["train"]) & (set(cfg.get("held_out") or []) | set(cfg.get("val_cities") or []))
    if leaked:
        raise SystemExit(f"LEAK: held-out/validation cities {sorted(leaked)} found in train.npz. Re-run src.windows.")
    missing_vc = set(cfg.get("val_cities") or []) - set(groups["valcity"])
    if groups["valcity"] and missing_vc:
        raise SystemExit(f"val_cities {sorted(missing_vc)} have no windows in valcity.npz. Re-run src.windows.")

    set_seed(seed)
    device = get_device()
    ctx = prepare(args, cfg, device)
    model, opt = ctx["model"], ctx["opt"]
    hp = ctx["hparams"]
    print("settings | " + ", ".join(f"{k}={v}" for k, v in hp.items())
          + (" | window files: v1 (pm_scale)" if ctx["legacy_windows"] else ""))
    has_vc = ctx["vc_loader"] is not None
    if not has_vc:
        print("WARNING: no val_cities windows (valcity.npz missing) -> falling back to the old behaviour: "
              "early stopping on the same-city validation slice (same_val).")
    if ctx["use_future"]:
        print(f"future weather: {FUTURE_LABEL}; training noise = {args.future_noise} * h/24")

    CHECKPOINTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    tag = make_tag(args.model, args.residual, args.window_scale, args.future, args.future_noise,
                   args.drop, args.demean, seed, hparam_overrides(args, cfg))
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
                    "arch_cfg": {"training": ctx["arch_cfg"]["training"], "window": cfg["window"],
                                 "quantiles": cfg["quantiles"]},
                    # v1.1: every tuning setting, so the run can be identified and re-scored exactly
                    "hparams": hp, "scale_floor": hp["scale_floor"], "augment": hp["augment"],
                    "val_cities": groups["valcity"],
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

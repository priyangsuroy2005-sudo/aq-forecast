"""Day-block bootstrap of the MAE difference: model ensemble minus persistence (post-hoc, no training).

Why: the window counts in FINAL_RESULTS.md (e.g. 11,086 held-out windows) are not independent samples. Windows
start every 3 h and each spans 72 + 24 h, so neighbouring windows share most of their hours. Resampling single
windows would give far too narrow intervals. Here whole calendar DAYS are resampled instead.

Method:
- Per window i: d_i = mean over the 24 lead hours of |q50 - y|  minus  the same for persistence (last observed
  PM2.5 repeated). Mean of d_i = MAE_model - MAE_persistence (every window has 24 hours). Negative = model better.
- Block = (city, UTC calendar date of the forecast time, i.e. the window's last input hour `end_time`).
- One resample: within EACH city, draw that city's number of days with replacement (so the city mix stays fixed),
  and take the window-weighted mean of d over the drawn days.
- 2000 resamples, numpy default_rng(123) (re-seeded for every row, so each row is reproducible on its own).
  95% interval = 2.5th and 97.5th percentiles of the resampled differences.
- Caveat: windows on neighbouring days still overlap (72 h inputs), so day blocks reduce but do not remove the
  dependence; the intervals are still somewhat optimistic.

Data: ONLY the cached ensemble predictions in results/predictions/ (written by src.ensemble) and the window files.
Nothing is recomputed; if a cache file is missing or stale the script stops and says so.

Scopes: the heldout group overall, each held-out city on its own (any number of test cities), and the valcity
group overall.

Usage:  py -m src.bootstrap_ci                       (v1: the two v1 headline ensembles)
        py -m src.bootstrap_ci --variants <name> <name> [--labels "..." "..."] [--seeds 42 43 44]
        py -m src.bootstrap_ci --shrink both          v1.1: also score "<variant>+shrink" (src/shrink.py weights)
        --out bootstrap_ci_v1_1                       output base name in results/ (default bootstrap_ci)
        --groups valcity                              v1.1: only these scopes (default heldout + valcity, as in v1)
        a v1.1 blend is passed like any ensemble:     --variants blend_<A>__<B>
Writes  results/bootstrap_ci.csv and results/bootstrap_ci.md
"""
import argparse

import numpy as np
import pandas as pd

from src.posthoc import PRED_DIR, RESULTS, ckpt_mtimes, load_group
from src.shrink import apply_shrink, load_shrink, shrink_modes, shrink_path

N_BOOT = 2000
SEED = 123
LEVEL = 0.95
SEEDS = [42, 43, 44]
VARIANTS = [("LSTM b ensemble (headline)", "lstm_res_ws_dm-pressure-temperature-humidity"),
            ("CNN b ensemble", "cnn_res_ws_dm-pressure-temperature-humidity")]


def scopes(groups=("heldout", "valcity")):
    """(group, city or None): heldout overall, every held-out city, valcity overall (cities read from the files).
    v1.1 --groups: only the scopes of these groups (the held-out file is not opened without 'heldout')."""
    out = []
    if "heldout" in groups:
        held = sorted(set(load_group("heldout")["city"].tolist()))
        out += [("heldout", None)] + [("heldout", c) for c in held]
    if "valcity" in groups:
        out.append(("valcity", None))
    return out


def day_block_bootstrap(err_model, err_ref, city, day, n_boot=N_BOOT, seed=SEED, level=LEVEL):
    """Bootstrap the mean of (err_model - err_ref) by resampling whole (city, day) blocks, stratified by city.

    err_model, err_ref: (N,) per-window errors (here: mean absolute error over the 24 lead hours, ug/m3).
    city, day:          (N,) block labels (any hashable values; day = calendar date).
    Returns dict: mean_diff (observed), boot_mean, ci_low, ci_high, p_model_better (share of resamples < 0),
    n_windows, n_days.
    """
    em, er = np.asarray(err_model, dtype="float64"), np.asarray(err_ref, dtype="float64")
    city, day = np.asarray(city), np.asarray(day)
    if not (len(em) == len(er) == len(city) == len(day)) or len(em) == 0:
        raise ValueError("err_model, err_ref, city and day must be non-empty and the same length")
    d = em - er
    blocks = pd.DataFrame({"city": city, "day": day, "d": d}).groupby(["city", "day"], sort=True)["d"]
    sums, counts = blocks.sum(), blocks.count()
    block_city = sums.index.get_level_values("city").to_numpy()
    s, c = sums.to_numpy(), counts.to_numpy()

    rng = np.random.default_rng(seed)
    tot_s, tot_c = np.zeros(n_boot), np.zeros(n_boot)
    for cy in pd.unique(block_city):
        idx = np.flatnonzero(block_city == cy)
        draw = idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))]
        tot_s += s[draw].sum(axis=1)
        tot_c += c[draw].sum(axis=1)
    boot = tot_s / tot_c
    a = (1 - level) / 2
    return {"mean_diff": float(d.mean()), "boot_mean": float(boot.mean()),
            "ci_low": float(np.quantile(boot, a)), "ci_high": float(np.quantile(boot, 1 - a)),
            "p_model_better": float((boot < 0).mean()), "n_windows": int(len(d)), "n_days": int(len(s))}


def load_cached_ensemble(name, group, seeds=SEEDS):
    """(N, 24, 3) ensemble forecast from results/predictions/<name>_ens<seeds>_<group>.npz. Stops if the cache is
    missing or no longer matches the checkpoints / window file (this script never recomputes predictions)."""
    key = f"{name}_ens{'-'.join(map(str, seeds))}"
    path = PRED_DIR / f"{key}_{group}.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `py -m src.ensemble --model ... --seeds {' '.join(map(str, seeds))}` "
                         "first (this script only reads saved predictions).")
    c = np.load(path)
    g = load_group(group)
    mtimes = ckpt_mtimes(name, seeds)     # both components for a v1.1 blend (blend_<A>__<B>)
    if not np.array_equal(c["ckpt_mtimes"], mtimes) or float(c["data_mtime"]) != g["mtime"]:
        raise SystemExit(f"{path.name} is stale (checkpoints or windows changed since it was written). "
                         "Re-run src.ensemble.")
    if not (np.array_equal(c["city"], g["city"]) and np.array_equal(c["end_time"], g["end_time"])):
        raise SystemExit(f"{path.name} is not aligned with data/processed/{group}.npz")
    return c["q"]


def run(n_boot=N_BOOT, seed=SEED, variants=VARIANTS, seeds=SEEDS, shrink="off", groups=("heldout", "valcity")):
    """All rows of the table: each (label, variant) [and its +shrink version] x heldout overall / per held-out
    city / valcity overall."""
    rows = []
    jobs = []
    for label, name in variants:
        for shrunk in shrink_modes(shrink):
            sh = None
            if shrunk:
                sh = load_shrink(name)
                if sh is None:
                    raise SystemExit(f"No {shrink_path(name).name}: run `py -m src.shrink` for {name} first.")
                if sorted(sh.get("seeds", [])) != sorted(seeds):
                    raise SystemExit(f"{shrink_path(name).name} was fitted on seeds {sh.get('seeds')}, not {seeds}.")
            jobs.append((label + (" +shrink" if shrunk else ""), name, name + ("+shrink" if shrunk else ""), sh))
    for label, name, shown, sh in jobs:
        for group, only_city in scopes(groups):
            g = load_group(group)
            q = load_cached_ensemble(name, group, seeds)
            q50 = (apply_shrink(q, g["last_pm"], sh) if sh is not None else q)[..., 1]
            y = g["y_ug"]
            err_m = np.abs(q50 - y).mean(axis=1)
            err_p = np.abs(g["last_pm"][:, None] - y).mean(axis=1)
            day = pd.to_datetime(g["end_time"]).normalize().to_numpy()
            m = np.ones(len(y), bool) if only_city is None else (g["city"] == only_city)
            if not m.any():
                raise SystemExit(f"no {group} windows for city {only_city}")
            r = day_block_bootstrap(err_m[m], err_p[m], g["city"][m], day[m], n_boot=n_boot, seed=seed)
            mae_p = float(err_p[m].mean())
            rows.append({"model": label, "variant": shown, "group": group,
                         "city": only_city or "all (" + "+".join(sorted(set(g["city"].tolist()))) + ")",
                         "mae_model": float(err_m[m].mean()), "mae_persistence": mae_p, **r,
                         "rel_diff_pct": 100 * r["mean_diff"] / mae_p,
                         "ci_low_pct": 100 * r["ci_low"] / mae_p, "ci_high_pct": 100 * r["ci_high"] / mae_p,
                         "n_boot": n_boot, "seed": seed})
    return pd.DataFrame(rows)


def write_markdown(df, path):
    """Short readable summary of the bootstrap table."""
    lines = ["# Day-block bootstrap: MAE(model) - MAE(persistence)", "",
             f"> {int(df['n_boot'].iloc[0])} resamples of whole calendar days (UTC date of the forecast time), "
             f"stratified by city, numpy seed {int(df['seed'].iloc[0])}. Errors in ug/m3, q50, all 24 lead hours.",
             "> Negative = the model has LOWER MAE than persistence. 95% interval = 2.5th..97.5th percentile.",
             "> Neighbouring days still overlap through the 72 h input, so the intervals are, if anything, too narrow.",
             "> Source: src/bootstrap_ci.py, from the cached ensemble predictions (no retraining).", "",
             "| model | group | city | days | windows | MAE model | MAE persistence | difference | 95% interval "
             "| difference % | share of resamples with model better |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['model']} | {r['group']} | {r['city']} | {r['n_days']} | {r['n_windows']} | "
                     f"{r['mae_model']:.3f} | {r['mae_persistence']:.3f} | {r['mean_diff']:+.3f} | "
                     f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['rel_diff_pct']:+.1f}% | "
                     f"{r['p_model_better']:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    """Compute the table and write results/bootstrap_ci.csv and .md."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="ensemble variant names (default: the two v1 headline ensembles)")
    ap.add_argument("--labels", nargs="+", default=None, help="display names, one per variant (default: the name)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="ensemble seeds (default 42 43 44)")
    ap.add_argument("--shrink", default="off", choices=["off", "on", "both"],
                    help="also/only score each variant with shrinkage toward persistence (src/shrink.py)")
    ap.add_argument("--out", default="bootstrap_ci", help="output base name in results/ (default bootstrap_ci)")
    ap.add_argument("--groups", nargs="+", default=["heldout", "valcity"], choices=["heldout", "valcity"],
                    help="scopes to bootstrap (default both, as in v1; 'valcity' alone never opens the test cities)")
    args = ap.parse_args(argv)
    from src.utils import load_config, print_groups
    print_groups(load_config())
    if args.variants:
        labels = args.labels or args.variants
        if len(labels) != len(args.variants):
            ap.error("--labels needs one label per variant")
        variants = list(zip(labels, args.variants))
    else:
        variants = VARIANTS
    df = run(args.n_boot, args.seed, variants, args.seeds, args.shrink, args.groups)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"{args.out}.csv", index=False)
    write_markdown(df, RESULTS / f"{args.out}.md")
    pd.set_option("display.width", 220)
    print(df[["model", "group", "city", "n_days", "n_windows", "mean_diff", "ci_low", "ci_high",
              "p_model_better"]].round(3).to_string(index=False))
    print(f"-> results/{args.out}.csv, results/{args.out}.md")


if __name__ == "__main__":
    main()

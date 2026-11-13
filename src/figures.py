"""Report figures (post-hoc, no training). All saved to results/ at 200 dpi.

  mae_by_horizon_<group>.png  MAE vs lead hour 1..24, model(s) vs persistence / yesterday / ridge
  per_city_mae.png            grouped bars: model vs persistence for every validation + held-out city
  example_forecast.png        one high-pollution day in a held-out city: past 72 h, truth, q50, calibrated band

Colours: Okabe-Ito palette (distinguishable with the common forms of colour blindness); line styles and
markers differ too, so the plots also work in grey-scale print.
Models that read future weather: solid line = PERFECT weather (ERA5), dashed = REALISTIC (ERA5 + noise).

Usage:  py -m src.figures --variants cnn_res_ws_fut lstm_res_ws_fut     (the FIRST variant is the main model)
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibrate import apply_calibration, fit_offsets
from src.posthoc import (GROUP_TITLES, GROUPS, REALISTIC_NOISE, RESULTS, baseline_predictions, get_predictions,
                         load_group, parse_spec)
from src.utils import load_config

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
BASE_STYLE = {"persistence": ("#000000", ":", "o"), "same_hour_yesterday": ("#E69F00", "-.", "s"),
              "ridge": ("#56B4E9", "--", "^")}
DPI = 200


def settings(spec):
    """Prediction sets to draw for one variant: perfect weather, plus realistic if it uses future weather."""
    name, seeds = parse_spec(spec)
    out = [get_predictions(name, seeds, noise=0.0)]
    if out[0]["n_future"]:
        out.append(get_predictions(name, seeds, noise=REALISTIC_NOISE))
    return out


def short(P):
    """Short display label for a variant."""
    if not P["n_future"]:
        return f"{P['name']} ({P['members']})"
    w = "PERFECT weather" if P["noise"] == 0 else f"REALISTIC weather, noise {P['noise']:g}"
    return f"{P['name']} [{w}] ({P['members']})"


def mae_by_horizon(all_sets, grp):
    """Plot MAE per lead hour for the models and baselines in one group."""
    y = load_group(grp)["y_ug"]
    hours = np.arange(1, y.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, sets in enumerate(all_sets):
        for P in sets:
            err = np.abs(P["groups"][grp]["q"][..., 1] - y).mean(axis=0)
            ax.plot(hours, err, color=OKABE_ITO[i % 4], lw=2, ls="-" if P["noise"] == 0 else "--", label=short(P))
    for name, p in baseline_predictions(grp).items():
        c, ls, mk = BASE_STYLE[name]
        ax.plot(hours, np.abs(p - y).mean(axis=0), color=c, ls=ls, marker=mk, ms=3, lw=1.2, label=f"baseline: {name}")
    ax.set(xlabel="lead hour (h after the last observation)", ylabel="MAE of median forecast (µg/m³)",
           title=f"MAE by lead hour: {GROUP_TITLES[grp]}", xticks=[1, 6, 12, 18, 24])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    fig.set_size_inches(8, 6)
    fig.tight_layout()
    path = RESULTS / f"mae_by_horizon_{grp}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def per_city(main_sets):
    """Plot the per-city MAE of the main model against persistence."""
    labels, bars = [], {short(P): [] for P in main_sets}
    bars["baseline: persistence"] = []
    for grp in ("valcity", "heldout"):
        g = load_group(grp)
        pers = baseline_predictions(grp)["persistence"]
        for c in sorted(set(g["city"].tolist())):
            m = g["city"] == c
            labels.append(f"{c}\n({'validation' if grp == 'valcity' else 'held-out test'})")
            for P in main_sets:
                bars[short(P)].append(np.abs(P["groups"][grp]["q"][m][..., 1] - g["y_ug"][m]).mean())
            bars["baseline: persistence"].append(np.abs(pers[m] - g["y_ug"][m]).mean())
    x, k = np.arange(len(labels)), len(bars)
    wd = 0.8 / k
    colours = OKABE_ITO[:len(main_sets)] + ["#999999"]
    hatches = ["", "//", ".."]
    fig, ax = plt.subplots(figsize=(max(7, 2 * len(labels)), 4.5))
    for j, (lab, vals) in enumerate(bars.items()):
        b = ax.bar(x + (j - (k - 1) / 2) * wd, vals, wd, label=lab, color=colours[j], hatch=hatches[j % 3],
                   edgecolor="white")
        ax.bar_label(b, fmt="%.1f", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set(ylabel="MAE (µg/m³)", title="Per-city MAE: unseen cities (validation + held-out test)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = RESULTS / "per_city_mae.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def example_forecast(P, thr, level, index=None):
    """One high-pollution day in the held-out cities. Default: among windows whose true 24-h MEAN reaches
    `thr` (a whole polluted day, not a one-hour spike), the one with the median 24-h mean = a typical
    polluted day. The single worst day is usually an extreme outlier (e.g. wildfire smoke) and would not
    represent the model's normal behaviour. Fallbacks: 24-h max >= thr, then all windows."""
    g = load_group("heldout")
    if index is not None:
        i = index
    else:
        tmean, tmax = g["y_ug"].mean(axis=1), g["y_ug"].max(axis=1)
        cand = np.flatnonzero(tmean >= thr)
        if not len(cand):
            cand = np.flatnonzero(tmax >= thr)
        if not len(cand):
            cand = np.arange(len(tmean))
        i = int(cand[np.argsort(tmean[cand])[len(cand) // 2]])
    cal = fit_offsets(P["groups"]["valcity"]["q"], load_group("valcity")["y_ug"], level)
    q = apply_calibration(P["groups"]["heldout"]["q"][i:i + 1], cal)[0]
    t0 = pd.Timestamp(g["end_time"][i])
    past_h, fut_h = np.arange(-g["past_ug"].shape[1] + 1, 1), np.arange(1, q.shape[0] + 1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(past_h, g["past_ug"][i], color="#000000", lw=1.5, label="observed, past 72 h (model input)")
    ax.plot(fut_h, g["y_ug"][i], color="#000000", lw=1.5, ls="--", marker="o", ms=3, label="observed, next 24 h (truth)")
    ax.fill_between(fut_h, q[:, 0], q[:, 2], color="#56B4E9", alpha=0.4, label="calibrated 10th-90th percentile")
    ax.plot(fut_h, q[:, 1], color="#0072B2", lw=2, label="forecast median (q50)")
    ax.axhline(thr, color="#D55E00", ls="-.", lw=1.2, label=f"threshold {thr:g} µg/m³ (EPA 'Unhealthy')")
    ax.axvline(0.5, color="grey", lw=0.8)
    ax.set(xlabel=f"hours relative to forecast time ({t0:%Y-%m-%d %H:%M} UTC)", ylabel="PM2.5 (µg/m³)",
           title=f"Example forecast, unseen test city {g['city'][i]}: {short(P)}")
    ax.title.set_fontsize(9)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = RESULTS / "example_forecast.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path, str(g["city"][i]), t0


def main(argv=None):
    """Draw all report figures into results/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, help="first = main model")
    ap.add_argument("--example-index", type=int, default=None, help="heldout window index for example_forecast.png")
    args = ap.parse_args(argv)
    cfg = load_config()
    level = cfg["alerts"].get("calibration_level", 0.8)
    all_sets = [settings(s) for s in args.variants]
    RESULTS.mkdir(exist_ok=True)
    for grp in GROUPS:
        print("->", mae_by_horizon(all_sets, grp))
    print("->", per_city(all_sets[0]))
    path, city, t0 = example_forecast(all_sets[0][-1], cfg["alerts"]["high_threshold"], level, args.example_index)
    print(f"-> {path}  ({city}, forecast made at {t0} UTC; {all_sets[0][-1]['weather']})")


if __name__ == "__main__":
    main()

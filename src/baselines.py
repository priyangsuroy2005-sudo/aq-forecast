"""Baselines that the deep models must beat (all evaluated in ug/m3).

 - persistence:        every future hour = last observed PM2.5
 - same_hour_yesterday: forecast hour h = PM2.5 at the same hour of the previous day
 - ridge:              linear regression on the flattened input window

Run:  python -m src.baselines
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.evaluate import compute_metrics, load_scaler, mae_by_horizon, to_ugm3
from src.features import TARGET_INDEX
from src.utils import PROCESSED, RESULTS, load_config


def persistence(X, out_len):
    """Persistence baseline: repeat the last observed PM2.5 for every forecast hour."""
    last = X[:, -1, TARGET_INDEX]
    return np.repeat(last[:, None], out_len, axis=1)


def same_hour_yesterday(X, out_len):
    """Same-hour-yesterday baseline: the forecast for hour h is the value 24 h before it."""
    pm = X[:, :, TARGET_INDEX]
    return pm[:, -24:][:, :out_len]


def main():
    """Score both baselines on every window group and write results/baseline_results.csv."""
    cfg = load_config()
    out_len, thr = cfg["window"]["output_hours"], cfg["alerts"]["high_threshold"]
    scaler = load_scaler()
    train = np.load(PROCESSED / "train.npz")
    ridge = Ridge(alpha=1.0).fit(train["X"].reshape(len(train["X"]), -1), train["y"])

    rows, horizon_rows = [], []
    for set_name in ["same_val", "same_test", "valcity", "heldout"]:
        path = PROCESSED / f"{set_name}.npz"
        if not path.exists():
            continue
        d = np.load(path)
        X, y = d["X"], to_ugm3(d["y"], scaler)
        preds = {
            "persistence": persistence(X, out_len),
            "same_hour_yesterday": same_hour_yesterday(X, out_len),
            "ridge": ridge.predict(X.reshape(len(X), -1)),
        }
        for name, p in preds.items():
            p = to_ugm3(p, scaler)
            rows.append({"model": name, "set": set_name, **compute_metrics(y, p, threshold=thr)})
            for h, v in enumerate(mae_by_horizon(y, p), start=1):
                horizon_rows.append({"model": name, "set": set_name, "hour": h, "mae": v})

    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "baseline_results.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(RESULTS / "baseline_mae_by_horizon.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

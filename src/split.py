"""Leakage-safe splits (leave-city-out validation).

Three kinds of city, chosen in config.yaml:
- `held_out` (TEST cities): every window goes to `heldout`. Never trained on, never used to pick a model;
  looked at only in the final evaluation -> honest "unseen city" score.
- `val_cities` (VALIDATION cities): every window goes to `valcity`. Never trained on; used ONLY for early
  stopping and best-checkpoint choice. Because these are whole unseen cities, the model is chosen for how
  well it generalises to new cities - which is exactly what we claim in the report.
- every other city (TRAINING cities) is cut by TIME (never randomly, so the future never leaks into the past):
  first 70% -> `train`, next 15% -> `same_val`, last 15% -> `same_test`.
  `same_val` / `same_test` are only reported as the "same-city future" result.
"""
from src.utils import validate_config

GROUPS = ["train", "same_val", "same_test", "valcity", "heldout"]


def split_cities(frames, cfg):
    """frames: dict city -> DataFrame (time-indexed). Returns dict group -> dict city -> DataFrame."""
    validate_config(cfg)
    held_out = set(cfg["held_out"] or [])
    val_cities = set(cfg.get("val_cities") or [])
    out = {g: {} for g in GROUPS}
    tr, va = cfg["split"]["train"], cfg["split"]["val"]
    for city, df in frames.items():
        if city in held_out:
            out["heldout"][city] = df
            continue
        if city in val_cities:
            out["valcity"][city] = df
            continue
        n = len(df)
        i, j = int(n * tr), int(n * (tr + va))
        out["train"][city] = df.iloc[:i]
        out["same_val"][city] = df.iloc[i:j]
        out["same_test"][city] = df.iloc[j:]
    return out

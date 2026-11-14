"""Shared helpers: paths, config loading, seeding, device."""
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_PM25 = ROOT / "data" / "raw" / "pm25"
RAW_WEATHER = ROOT / "data" / "raw" / "weather"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"


def validate_config(cfg):
    """Fail early and loudly on settings that would silently leak test data.

    A city in BOTH held_out (final test) and val_cities (early stopping / model choice) would mean we
    pick the model on the very cities we later report as "unseen" -> the unseen-city score would be
    optimistic. So this is a hard error, raised the moment the config is read by ANY script.
    """
    held_out = set(cfg.get("held_out") or [])
    val_cities = set(cfg.get("val_cities") or [])
    both = sorted(held_out & val_cities)
    if both:
        raise ValueError(
            f"config.yaml error: {both} listed in BOTH `held_out` (test cities) and `val_cities` "
            f"(validation cities). A city can be in only one of them - remove it from one list.")
    # v1.1: the lists can have any length (4 validation, 3 test cities). A misspelt name would otherwise silently
    # drop a city from its group (and leave it out of every split), so every listed city must be in `cities`.
    known = {c["name"] for c in cfg.get("cities") or []}
    unknown = sorted((held_out | val_cities) - known) if known else []
    if unknown:
        raise ValueError(f"config.yaml error: {unknown} in `held_out`/`val_cities` but not in `cities`.")
    return cfg


def city_groups(cfg):
    """City lists by role from config.yaml: train (everything not listed), validation, test."""
    held, val = list(cfg.get("held_out") or []), list(cfg.get("val_cities") or [])
    train = [c["name"] for c in cfg.get("cities") or [] if c["name"] not in set(held) | set(val)]
    return {"train": train, "validation": val, "test": held}


def print_groups(cfg):
    """Print the city groups from config.yaml (done at the start of every training / evaluation run)."""
    g = city_groups(cfg)
    print(f"cities (config.yaml) | train ({len(g['train'])}): {', '.join(g['train']) or '-'} | "
          f"validation ({len(g['validation'])}): {', '.join(g['validation']) or '-'} | "
          f"test ({len(g['test'])}): {', '.join(g['test']) or '-'}")


def load_config(path=None):
    """Read config.yaml (or another path) and validate it."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        return validate_config(yaml.safe_load(f))


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """CUDA if available, otherwise CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

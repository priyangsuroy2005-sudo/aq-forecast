"""Seeded draw of the TEST cities (never trained on, never used for model choice).

Run ONCE, after all downloads are final and BEFORE any model of this version is trained:
    py -m src.tools.draw_test_cities                      (v1.1 defaults: seed 2027, 3 cities)

Rule (docs/V1_1_PROTOCOL.md, decided in advance, based only on data availability, never on results):
  pool = cities in config.yaml that are NOT in --exclude and have >= --min-rows hourly PM2.5 rows (data/raw/pm25)
  draw = random.Random(seed).sample(sorted pool, n)
The pool, the rejected cities, the draw and the config lines to set are printed and saved to --out
(default docs/draw_log_v1_1.txt; keep it for the report).

Why it refuses to run twice: a draw that can be repeated until it gives a "nice" test set is not a random draw.
If the log already exists the script stops; --force overrides that (and the warning is printed again).

v1 history: the v1 draw (seed 2026, 2 cities, pool = cities outside the original six) is kept in docs/draw_log.txt
and is reproduced by:  py -m src.tools.draw_test_cities --seed 2026 --n 2
    --exclude beijing,los_angeles,london,lahore,bangkok,santiago --out docs/draw_log.txt --force
"""
import argparse
import datetime
import random
from pathlib import Path

import pandas as pd

from src.utils import RAW_PM25, ROOT, load_config

V1_CITIES = ["beijing", "los_angeles", "london", "lahore", "bangkok", "santiago", "dhaka", "denver", "medellin",
             "nairobi", "lima", "warsaw", "fairbanks", "phoenix", "chiang_mai", "seattle", "addis_ababa", "canberra"]
V1_1_VAL_CITIES = ["bangkok", "santiago", "canberra", "fairbanks"]
MIN_ROWS = 17000
SEED = 2027
N = 3
OUT = ROOT / "docs" / "draw_log_v1_1.txt"
WARNING = ("WARNING: run this draw ONCE. Re-running it (e.g. with --force, another seed or another pool) until the "
           "test cities look convenient defeats its purpose: the test set would no longer be a random draw.")


def build_parser():
    """Command-line options of the draw."""
    ap = argparse.ArgumentParser(description="Seeded draw of the test cities (run once).")
    ap.add_argument("--seed", type=int, default=SEED, help=f"random.Random seed (default {SEED})")
    ap.add_argument("--n", type=int, default=N, help=f"number of test cities (default {N})")
    ap.add_argument("--exclude", default=",".join(V1_CITIES),
                    help="comma-separated cities that may not be drawn (default: the 18 v1 cities)")
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS, help=f"minimum hourly PM2.5 rows (default {MIN_ROWS})")
    ap.add_argument("--out", default=str(OUT), help="log file (default docs/draw_log_v1_1.txt)")
    ap.add_argument("--force", action="store_true", help="run even if the log already exists (see the warning)")
    return ap


def pm25_rows(name, raw_dir=None):
    """Number of hourly PM2.5 rows in data/raw/pm25/<name>.csv (0 if not downloaded)."""
    path = (raw_dir or RAW_PM25) / f"{name}.csv"
    return len(pd.read_csv(path)) if path.exists() else 0


def eligible_pool(cfg, exclude, min_rows, raw_dir=None):
    """(pool, rejected): lists of (name, rows) for the config cities not in `exclude`, split by min_rows."""
    pool, rejected = [], []
    for c in cfg["cities"]:
        name = c["name"]
        if name in exclude:
            continue
        rows = pm25_rows(name, raw_dir)
        (pool if rows >= min_rows else rejected).append((name, rows))
    return sorted(pool), sorted(rejected)


def draw(pool_names, seed, n):
    """The draw itself: random.Random(seed).sample(sorted names, n), returned sorted for display."""
    return sorted(random.Random(seed).sample(sorted(pool_names), n))


def log_text(seed, n, exclude, min_rows, pool, rejected, chosen, cfg):
    """The text printed and saved: inputs, pool, draw and the exact config lines."""
    undrawn = [p for p, _ in pool if p not in chosen]
    val = [c for c in V1_1_VAL_CITIES if c in {x["name"] for x in cfg["cities"]}]
    lines = [f"Draw made {datetime.datetime.now():%Y-%m-%d %H:%M}, seed {seed}, n {n}, min rows {min_rows}",
             "Rule: random.Random(seed).sample(sorted eligible pool, n)",
             f"Excluded (already used, {len(exclude)}): " + ", ".join(sorted(exclude)),
             f"Eligible pool ({len(pool)}; name, PM2.5 rows): " + (", ".join(f"{p} ({r})" for p, r in pool) or "none"),
             "Not eligible (fewer rows or not downloaded): "
             + (", ".join(f"{p} ({r})" for p, r in rejected) or "none"),
             f"DRAWN TEST CITIES: {chosen}",
             "",
             "Now set these lines in config.yaml:",
             f"  held_out: [{', '.join(chosen)}]",
             f"  val_cities: [{', '.join(val)}]",
             "Undrawn eligible new cities simply stay in the `cities` list as TRAINING cities: "
             + (", ".join(undrawn) or "none") + ".",
             ("Remove the not-eligible cities from `cities` (otherwise they become training cities with sparse data): "
              + ", ".join(p for p, _ in rejected)) if rejected else "No city needs to be removed.",
             "",
             WARNING]
    return "\n".join(lines)


def main(argv=None, cfg=None, raw_dir=None):
    """Draw the test cities and save the log. `cfg` / `raw_dir` can be injected by tests."""
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    print(WARNING)
    if out.exists() and not args.force:
        raise SystemExit(f"\nREFUSED: {out} already exists, so the draw has been made. Its result is final. "
                         "(--force overrides this; read the warning above first.)")
    if args.n < 1:
        raise SystemExit("--n must be >= 1")
    cfg = cfg or load_config()
    exclude = {e.strip() for e in args.exclude.split(",") if e.strip()}
    pool, rejected = eligible_pool(cfg, exclude, args.min_rows, raw_dir)
    if len(pool) < args.n:
        raise SystemExit(f"Only {len(pool)} eligible cities, need at least {args.n}. Pool: {pool}; "
                         f"not eligible: {rejected}")
    if len(pool) == args.n:
        print(f"NOTE: the pool has exactly {args.n} cities, so the 'draw' takes all of them (no randomness).")
    chosen = draw([p for p, _ in pool], args.seed, args.n)
    text = log_text(args.seed, args.n, exclude, args.min_rows, pool, rejected, chosen, cfg)
    print("\n" + text)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\n(saved to {out})")
    return chosen


if __name__ == "__main__":
    main()

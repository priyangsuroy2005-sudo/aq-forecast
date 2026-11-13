"""Seeded draw of the 2 fresh TEST cities (never trained on, never used for model choice).

Run ONCE, after all downloads are final and BEFORE looking at any model results:
    py -m src.tools.draw_test_cities

Rule (decided in advance, based only on data availability, never on results):
  pool = cities in config.yaml that are NOT one of the original six and have >= MIN_ROWS hourly PM2.5 rows
  draw = random.Random(SEED).sample(sorted pool, 2)
The pool, the seed and the result are printed and saved to docs/draw_log.txt (keep it for the report).
"""
import datetime
import random

import pandas as pd

from src.utils import RAW_PM25, ROOT, load_config

ORIGINAL_SIX = {"beijing", "los_angeles", "london", "lahore", "bangkok", "santiago"}
MIN_ROWS = 17000
SEED = 2026


def main():
    """Draw the two test cities and save the log to docs/draw_log.txt."""
    cfg = load_config()
    pool, rejected = [], []
    for c in cfg["cities"]:
        name = c["name"]
        if name in ORIGINAL_SIX:
            continue
        path = RAW_PM25 / f"{name}.csv"
        rows = len(pd.read_csv(path)) if path.exists() else 0
        (pool if rows >= MIN_ROWS else rejected).append((name, rows))
    pool.sort()
    if len(pool) < 3:
        raise SystemExit(f"Only {len(pool)} eligible new cities; need at least 3. Pool: {pool}")
    chosen = sorted(random.Random(SEED).sample([n for n, _ in pool], 2))

    lines = [f"Draw made {datetime.datetime.now():%Y-%m-%d %H:%M}, seed {SEED}, min rows {MIN_ROWS}",
             "Eligible pool (name, PM2.5 rows): " + ", ".join(f"{n} ({r})" for n, r in pool),
             "Not eligible (remove from config.yaml or fix their data): "
             + (", ".join(f"{n} ({r})" for n, r in rejected) or "none"),
             f"DRAWN TEST CITIES: {chosen}",
             "",
             "Now set these two lines in config.yaml:",
             f"  held_out: {chosen}",
             "  val_cities: [bangkok, santiago]"]
    text = "\n".join(lines)
    print(text)
    (ROOT / "docs" / "draw_log.txt").write_text(text + "\n")
    print("\n(saved to docs/draw_log.txt)")


if __name__ == "__main__":
    main()
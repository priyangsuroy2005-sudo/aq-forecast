"""Unit tests for src/bootstrap_ci.py on synthetic data (no checkpoints, no data files, no network).

Run from the project root:   py -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from src.bootstrap_ci import day_block_bootstrap


def synthetic(n_days=60, per_day=8, cities=("a", "b")):
    """Windows labelled by city and day (per_day windows per day, like stride 3 h)."""
    city = np.repeat(np.array(cities), n_days * per_day)
    day = np.tile(np.repeat(np.arange(n_days), per_day), len(cities))
    return city, day


class TestDayBlockBootstrap(unittest.TestCase):
    def test_constant_shift_is_exact(self):
        """If the model is always exactly 1 better, the difference and both bounds are -1."""
        city, day = synthetic()
        ref = np.random.default_rng(0).uniform(2, 10, len(city))
        r = day_block_bootstrap(ref - 1.0, ref, city, day, n_boot=500)
        for k in ("mean_diff", "boot_mean", "ci_low", "ci_high"):
            self.assertAlmostEqual(r[k], -1.0, places=9, msg=k)
        self.assertEqual(r["p_model_better"], 1.0)
        self.assertEqual((r["n_windows"], r["n_days"]), (960, 120))

    def test_interval_covers_true_difference_and_is_reproducible(self):
        """Noisy data with true difference +0.3: interval contains it; same seed -> same numbers."""
        city, day = synthetic()
        rng = np.random.default_rng(1)
        ref = rng.uniform(2, 10, len(city))
        model = ref + 0.3 + rng.normal(0, 1, len(city))
        a = day_block_bootstrap(model, ref, city, day, n_boot=2000, seed=123)
        b = day_block_bootstrap(model, ref, city, day, n_boot=2000, seed=123)
        self.assertEqual(a, b)
        self.assertLess(a["ci_low"], 0.3)
        self.assertGreater(a["ci_high"], 0.3)
        self.assertLess(a["ci_low"], a["mean_diff"])
        self.assertLess(a["mean_diff"], a["ci_high"])

    def test_resamples_whole_days_not_windows(self):
        """All windows of a day share one difference (+1 or -1 by day). Resampling whole days must give a much wider
        interval than the window-level standard error would suggest."""
        city, day = synthetic(n_days=20, per_day=50, cities=("a",))
        d = np.where(day % 2 == 0, 1.0, -1.0)
        r = day_block_bootstrap(d, np.zeros_like(d), city, day, n_boot=2000)
        self.assertAlmostEqual(r["mean_diff"], 0.0)
        window_level_halfwidth = 1.96 * d.std() / np.sqrt(len(d))
        self.assertGreater((r["ci_high"] - r["ci_low"]) / 2, 3 * window_level_halfwidth)

    def test_stratified_by_city(self):
        """City mix stays fixed: a city with constant difference 2 and one with 0 always average to exactly 1
        when both cities have the same number of windows per day."""
        city, day = synthetic(n_days=30, per_day=4)
        d = np.where(city == "a", 2.0, 0.0)
        r = day_block_bootstrap(d, np.zeros_like(d), city, day, n_boot=300)
        self.assertAlmostEqual(r["ci_low"], 1.0)
        self.assertAlmostEqual(r["ci_high"], 1.0)

    def test_bad_input(self):
        """Mismatched lengths or empty input raise ValueError."""
        with self.assertRaises(ValueError):
            day_block_bootstrap([1, 2], [1], ["a", "a"], [0, 0])
        with self.assertRaises(ValueError):
            day_block_bootstrap([], [], [], [])


if __name__ == "__main__":
    unittest.main()

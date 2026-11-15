"""Unit tests for the v1.1 50/50 blend (src/blend.py, src/posthoc.py blend support) and the --groups output split.

Synthetic data only: the window groups, checkpoints and model predictions are faked in a temporary folder, and
every call to posthoc.load_group is recorded, so the tests can prove the held-out group is never opened.

Run from the project root:   py -m unittest discover -s tests -v
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src import blend, bootstrap_ci, ensemble, posthoc
from src.posthoc import blend_name, blend_parts, blend_quantiles, is_blend

A = "cnn_res_ws_dm-pressure-temperature-humidity_do0.3"
B = "lstm_res_ws_dm-pressure-temperature-humidity_fl1.5"
SEEDS = [42, 43, 44]


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def sorted_q(rng, shape):
    """Random sorted quantile forecasts (..., 3) in ug/m3."""
    return np.sort(rng.gamma(2.0, 10.0, size=shape + (3,)), axis=-1).astype("float32")


class TestBlendQuantiles(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.qa, self.qb = sorted_q(rng, (200, 24)), sorted_q(rng, (200, 24))

    def test_lies_between_its_two_inputs(self):
        q = blend_quantiles(self.qa, self.qb)
        lo, hi = np.minimum(self.qa, self.qb), np.maximum(self.qa, self.qb)
        self.assertTrue(np.all(q >= lo - 1e-5) and np.all(q <= hi + 1e-5))
        np.testing.assert_allclose(q, 0.5 * self.qa + 0.5 * self.qb, rtol=1e-6)   # exact 50/50 average

    def test_quantiles_stay_sorted_even_for_unsorted_inputs(self):
        rng = np.random.default_rng(1)
        qa, qb = rng.normal(20, 10, (100, 24, 3)), rng.normal(20, 10, (100, 24, 3))   # deliberately unsorted
        q = blend_quantiles(qa, qb)
        self.assertTrue(np.all(np.diff(q, axis=-1) >= 0))
        self.assertTrue(np.all(np.diff(blend_quantiles(self.qa, self.qb), axis=-1) >= 0))

    def test_identical_inputs_give_identical_output(self):
        np.testing.assert_array_equal(blend_quantiles(self.qa, self.qa), self.qa)

    def test_shape_mismatch_refused(self):
        with self.assertRaises(ValueError):
            blend_quantiles(self.qa, self.qb[:10])

    def test_weights_are_fixed_not_fitted(self):
        self.assertEqual(posthoc.BLEND_WEIGHTS, (0.5, 0.5))

    def test_name_round_trip(self):
        n = blend_name(A, B)
        self.assertTrue(n.startswith("blend_") and is_blend(n) and not is_blend(A))
        self.assertEqual(blend_parts(n), (A, B))
        with self.assertRaises(ValueError):
            blend_name(n, A)                    # no nested blends


class FakeWorld:
    """Fake window groups + checkpoints + model so posthoc.get_predictions runs without data or torch models."""
    N = 60

    def __init__(self, tmp):
        rng = np.random.default_rng(7)
        self.tmp, self.opened = Path(tmp), []
        (self.tmp / "ck").mkdir()
        (self.tmp / "pred").mkdir()
        (self.tmp / "res").mkdir()
        self.groups = {}
        for i, g in enumerate(posthoc.GROUPS):
            cities = np.array([f"{g}_c{k % 2}" for k in range(self.N)])
            t = np.array([np.datetime64("2024-01-01T00") + np.timedelta64(3 * k, "h") for k in range(self.N)])
            self.groups[g] = {"y_ug": rng.gamma(2.0, 10.0, (self.N, 24)).astype("float32"),
                              "last_pm": rng.gamma(2.0, 10.0, self.N).astype("float32"),
                              "city": cities, "end_time": t, "mtime": 1000.0 + i}
        for name in (A, B):
            for s in SEEDS:
                (self.tmp / "ck" / f"{name}_s{s}.pt").write_bytes(b"")

    def load_group(self, g):
        self.opened.append(g)
        return self.groups[g]

    def predict_one(self, path, g, noise):
        seed = sum(map(ord, Path(path).stem)) + int(g["mtime"])
        return sorted_q(np.random.default_rng(seed), (len(g["y_ug"]), 24)), 0

    def patches(self):
        return [mock.patch.object(posthoc, "CHECKPOINTS", self.tmp / "ck"),
                mock.patch.object(posthoc, "PRED_DIR", self.tmp / "pred"),
                mock.patch.object(posthoc, "load_group", self.load_group),
                mock.patch.object(posthoc, "_predict_one", self.predict_one),
                mock.patch.object(posthoc, "checkpoint_uses_future", lambda name, seed: 0),
                mock.patch.object(ensemble, "load_group", self.load_group),
                mock.patch.object(ensemble, "RESULTS", self.tmp / "res"),
                mock.patch.object(bootstrap_ci, "load_group", self.load_group),
                mock.patch.object(bootstrap_ci, "PRED_DIR", self.tmp / "pred")]


class TestBlendScript(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.w = FakeWorld(self._tmp.name)
        self.stack = contextlib.ExitStack()
        for p in self.w.patches():
            self.stack.enter_context(p)

    def tearDown(self):
        self.stack.close()
        self._tmp.cleanup()

    def test_validation_output_never_opens_heldout(self):
        with quiet():
            blend.main(["--a", A, "--b", B, "--seeds", "42", "43", "44"])          # default --groups valcity
        self.assertIn("valcity", self.w.opened)
        self.assertNotIn("heldout", self.w.opened)
        saved = sorted(p.name for p in (self.w.tmp / "pred").glob("blend_*"))
        self.assertEqual(saved, [f"{blend_name(A, B)}_ens42-43-44_valcity.npz"])
        self.assertTrue((self.w.tmp / "res" / f"ensemble_{blend_name(A, B)}_ens42-43-44_valcity.csv").exists())

    def test_heldout_cannot_be_mixed_with_validation(self):
        for groups in (["valcity", "heldout"], ["same_test", "heldout"]):
            with self.assertRaises(SystemExit), quiet():
                blend.main(["--a", A, "--b", B, "--groups", *groups])
        self.assertNotIn("heldout", self.w.opened)

    def test_blend_equals_average_of_the_two_ensembles(self):
        with quiet():
            P = blend.build(A, B, SEEDS, ["valcity"])
            Pa = posthoc.get_predictions(A, SEEDS, groups=["valcity"])
            Pb = posthoc.get_predictions(B, SEEDS, groups=["valcity"])
        qa, qb, q = Pa["groups"]["valcity"]["q"], Pb["groups"]["valcity"]["q"], P["groups"]["valcity"]["q"]
        np.testing.assert_allclose(q, 0.5 * qa + 0.5 * qb, rtol=1e-6)
        self.assertTrue(np.all(q >= np.minimum(qa, qb) - 1e-5) and np.all(q <= np.maximum(qa, qb) + 1e-5))
        self.assertEqual(P["groups"]["valcity"]["q_seeds"].shape, (3, FakeWorld.N, 24, 3))   # per-seed spread kept
        self.assertEqual(P["blend_of"], [A, B])

    def test_same_cache_format_as_ensemble(self):
        with quiet():
            blend.build(A, B, SEEDS, ["valcity"])
            posthoc.get_predictions(A, SEEDS, groups=["valcity"])
        fb = np.load(self.w.tmp / "pred" / f"{blend_name(A, B)}_ens42-43-44_valcity.npz")
        fa = np.load(self.w.tmp / "pred" / f"{A}_ens42-43-44_valcity.npz")
        self.assertEqual(set(fb.files), set(fa.files))
        self.assertEqual(len(fb["ckpt_mtimes"]), 6)           # both components' checkpoints guard the cache

    def test_find_seeds_of_a_blend_is_the_intersection(self):
        (self.w.tmp / "ck" / f"{A}_s45.pt").write_bytes(b"")
        self.assertEqual(posthoc.find_seeds(blend_name(A, B)), SEEDS)

    def test_bootstrap_reads_the_blend_and_valcity_scope_skips_heldout(self):
        with quiet():
            blend.build(A, B, SEEDS, ["valcity"])
            df = bootstrap_ci.run(n_boot=50, variants=[("blend", blend_name(A, B))], groups=["valcity"])
        self.assertEqual(list(df["group"]), ["valcity"])
        self.assertNotIn("heldout", self.w.opened)

    def test_shrink_and_calibration_accept_the_blend(self):
        from src.calibrate import apply_calibration, fit_offsets
        from src.shrink import fit_weights, with_shrink
        with quiet():
            P = blend.build(A, B, SEEDS, ["valcity"])
        g = self.w.groups["valcity"]
        q = P["groups"]["valcity"]["q"]
        sh = fit_weights(q[..., 1], g["y_ug"], g["last_pm"])
        sh.update(seeds=SEEDS, future_eval_noise=0.0)
        with mock.patch("src.posthoc.load_group", self.w.load_group):
            S = with_shrink(P, sh)
        self.assertEqual(S["name"], blend_name(A, B) + "+shrink")
        qc = apply_calibration(q, fit_offsets(q, g["y_ug"]))
        self.assertTrue(np.all(np.diff(qc, axis=-1) >= 0))
        self.assertNotIn("heldout", self.w.opened)

    def test_blend_script_source_has_no_default_heldout(self):
        src = (Path(__file__).resolve().parents[1] / "src" / "blend.py").read_text(encoding="utf-8")
        self.assertIn('default=["valcity"]', src)


class TestGroupsFlags(unittest.TestCase):
    def test_check_groups_order_and_errors(self):
        self.assertEqual(ensemble.check_groups(["heldout", "valcity"]), ["valcity", "heldout"])
        with self.assertRaises(SystemExit):
            ensemble.check_groups(["test"])

    def test_bootstrap_scopes_without_heldout_never_open_it(self):
        opened = []
        with mock.patch.object(bootstrap_ci, "load_group", lambda g: opened.append(g)):
            self.assertEqual(bootstrap_ci.scopes(["valcity"]), [("valcity", None)])
        self.assertEqual(opened, [])


if __name__ == "__main__":
    unittest.main()

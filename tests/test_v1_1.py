"""Unit tests for the v1.1 changes (docs/V1_1_PROTOCOL.md), on synthetic data in temporary folders.

Covers: tunable training settings + checkpoint names, the scale floor applied at use time (pm_std), any number of
validation cities, the test-city draw, shrinkage toward persistence, the tuning selection rule and augmentation.
No network, no real data needed (one test reads a shipped checkpoint if present).

Run from the project root:   py -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from src import train as T
from src.features import (FEATURE_COLS, FUTURE_COLS, PM_SCALE_FLOOR, pm_scale_from, scale_from_std,
                          window_pm_stats, window_pm_std)
from src.utils import CHECKPOINTS, load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
BASE_ARGS = ["--model", "cnn", "--residual", "--window-scale", "--demean", "pressure,temperature,humidity"]


def quiet():
    """Silence the prints of the scripts under test."""
    return contextlib.redirect_stdout(io.StringIO())


# --------------------------------------------------------------------------------------------- scale floor (pm_std)
class TestScaleFloor(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.pm = np.concatenate([rng.uniform(0, 200, (50, 72)), np.full((5, 72), 7.0),          # constant windows
                                  7.0 + rng.normal(0, 0.5, (20, 72))])                              # std < 3

    def test_pm_std_is_raw_std_of_input_hours(self):
        """pm_std = population std of the 72 input hours, last_pm = last input value."""
        lp, sd = window_pm_std(self.pm)
        np.testing.assert_array_equal(lp, self.pm[:, -1].astype("float32"))
        np.testing.assert_allclose(sd, self.pm.std(axis=-1), rtol=1e-6)
        self.assertTrue((sd[50:] < 3).all())

    def test_floor_3_bit_exact_with_v1_formula(self):
        """max(pm_std, 3.0) equals v1's max(std_float64, 3.0) rounded to float32, bit for bit."""
        v1 = np.maximum(self.pm.std(axis=-1), 3.0).astype("float32")      # the v1 code, re-implemented
        _, sd = window_pm_std(self.pm)
        np.testing.assert_array_equal(scale_from_std(sd, 3.0), v1)
        np.testing.assert_array_equal(window_pm_stats(self.pm)[1], v1)

    def test_other_floors(self):
        """Floor 1.5 / 5.0 = max(std, floor)."""
        _, sd = window_pm_std(self.pm)
        for f in (1.5, 5.0):
            np.testing.assert_array_equal(scale_from_std(sd, f), np.maximum(sd, np.float32(f)))

    def test_pm_scale_from_new_and_v1_files(self):
        """New files: max(pm_std, floor). v1 files (pm_scale only): exact for floor >= 3, refused below."""
        _, sd = window_pm_std(self.pm)
        new = {"pm_std": sd, "y": np.zeros((len(sd), 24))}
        old = {"pm_scale": scale_from_std(sd, 3.0), "y": np.zeros((len(sd), 24))}
        for f in (3.0, 5.0):
            np.testing.assert_array_equal(pm_scale_from(new, f), pm_scale_from(old, f))
        np.testing.assert_array_equal(pm_scale_from(new, 1.5), np.maximum(sd, np.float32(1.5)))
        with self.assertRaisesRegex(ValueError, "Re-run"):
            pm_scale_from(old, 1.5)
        np.testing.assert_array_equal(pm_scale_from({"y": np.zeros((3, 24))}), np.ones(3, "float32"))

    def test_torch_floor_matches_numpy(self):
        """train.pm_scale_t (torch) == features.scale_from_std (numpy)."""
        _, sd = window_pm_std(self.pm)
        for f in (1.5, 3.0, 5.0):
            np.testing.assert_array_equal(T.pm_scale_t(torch.from_numpy(sd), f).numpy(), scale_from_std(sd, f))


# ------------------------------------------------------------------------------- training settings + checkpoint name
class TestTrainingSettings(unittest.TestCase):
    def test_defaults_come_from_config(self):
        """Without flags every setting is the config / v1 default and nothing is added to the name."""
        a = T.parse_args(BASE_ARGS)
        hp = T.resolve_hparams(a, CFG)
        t = CFG["training"]
        self.assertEqual(hp, {"lr": t["lr"], "dropout": t["dropout"], "hidden": t["hidden"],
                              "weight_decay": t.get("weight_decay", 0.0), "scale_floor": PM_SCALE_FLOOR,
                              "augment": False})
        self.assertEqual(T.hparam_overrides(a, CFG), {})
        self.assertEqual(T.make_tag("cnn", True, True, "none", 0.25, [], ["pressure", "temperature", "humidity"], 42),
                         "cnn_res_ws_dm-pressure-temperature-humidity_s42")

    def test_explicit_defaults_do_not_change_the_name(self):
        """Passing a default value explicitly gives the same checkpoint as not passing it."""
        from src.ckpt_name import checkpoint_for
        plain = checkpoint_for(BASE_ARGS + ["--seed", "42"])
        same = checkpoint_for(BASE_ARGS + ["--seed", "42", "--lr", str(CFG["training"]["lr"]), "--scale-floor", "3",
                                           "--hidden", str(CFG["training"]["hidden"]), "--weight-decay", "0"])
        self.assertEqual(plain, same)
        self.assertEqual(plain.name, "cnn_res_ws_dm-pressure-temperature-humidity_s42.pt")

    def test_non_defaults_appear_in_the_name(self):
        """Each non-default setting adds its own suffix (and only that one)."""
        from src.ckpt_name import checkpoint_for
        cases = {("--scale-floor", "1.5"): "_fl1.5", ("--scale-floor", "5.0"): "_fl5", ("--lr", "0.0003"): "_lr0.0003",
                 ("--dropout", "0.3"): "_do0.3", ("--weight-decay", "0.0001"): "_wd0.0001", ("--hidden", "32"): "_h32",
                 ("--augment",): "_aug"}
        names = set()
        for extra, suffix in cases.items():
            n = checkpoint_for(BASE_ARGS + list(extra) + ["--seed", "42"]).name
            self.assertEqual(n, f"cnn_res_ws_dm-pressure-temperature-humidity{suffix}_s42.pt")
            names.add(n)
        self.assertEqual(len(names), len(cases))
        all_ = checkpoint_for(BASE_ARGS + ["--lr", "0.0003", "--dropout", "0.3", "--hidden", "32", "--weight-decay",
                                           "0.0001", "--scale-floor", "1.5", "--augment", "--seed", "43"]).name
        self.assertEqual(all_, "cnn_res_ws_dm-pressure-temperature-humidity_lr0.0003_do0.3_h32_wd0.0001_fl1.5_aug_s43.pt")

    def test_names_stay_separable_by_posthoc(self):
        """posthoc.find_seeds('<base name>') must not pick up a tuned checkpoint like <base>_fl5_s42."""
        from src import posthoc
        with tempfile.TemporaryDirectory() as d, mock.patch.object(posthoc, "CHECKPOINTS", Path(d)):
            for n in ["cnn_res_ws_s42", "cnn_res_ws_s43", "cnn_res_ws_fl5_s42", "cnn_res_ws_h32_s44"]:
                (Path(d) / f"{n}.pt").touch()
            self.assertEqual(posthoc.find_seeds("cnn_res_ws"), [42, 43])
            self.assertEqual(posthoc.find_seeds("cnn_res_ws_fl5"), [42])

    def test_invalid_settings_are_refused(self):
        """Bad values and a floor without window scaling are refused by the CLI."""
        for extra in (["--lr", "0"], ["--dropout", "1.0"], ["--hidden", "0"], ["--weight-decay", "-1"],
                      ["--scale-floor", "0"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                T.parse_args(BASE_ARGS + extra)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            T.parse_args(["--model", "cnn", "--scale-floor", "1.5"])

    def test_model_cfg_changes_architecture(self):
        """hidden / dropout overrides reach the model (and are what the checkpoint stores as arch_cfg)."""
        from src.models import build_model
        hp = T.resolve_hparams(T.parse_args(BASE_ARGS + ["--hidden", "32", "--dropout", "0.3"]), CFG)
        mc = T.model_cfg(CFG, hp)
        self.assertEqual((mc["training"]["hidden"], mc["training"]["dropout"]), (32, 0.3))
        self.assertEqual(CFG["training"]["hidden"], 64, "the shared config must not be modified")
        m = build_model("cnn", len(FEATURE_COLS), mc, residual=True, window_scale=True)
        self.assertEqual(m.conv[0].out_channels, 32)
        self.assertEqual(m.conv[2].p, 0.3)

    @unittest.skipUnless((CHECKPOINTS / "lstm_res_ws_dm-pressure-temperature-humidity_s42.pt").exists(),
                         "shipped v1 checkpoint not present")
    def test_v1_checkpoint_loads_with_floor_3(self):
        """Checkpoints written before v1.1 have no scale_floor field: they load with the v1 floor 3.0."""
        from src.evaluate import load_checkpoint
        m, name = load_checkpoint(CHECKPOINTS / "lstm_res_ws_dm-pressure-temperature-humidity_s42.pt", CFG,
                                  torch.device("cpu"))
        self.assertEqual((m.scale_floor, m.augment, name),
                         (3.0, False, "lstm_res_ws_dm-pressure-temperature-humidity"))


# ------------------------------------------------- end-to-end training on tiny synthetic windows, 4 validation cities
def make_processed(folder, with_pm_std=True, n_val_cities=4, seed=0):
    """Tiny window files (train / same_val / valcity) + scaler.json in `folder`."""
    rng = np.random.default_rng(seed)
    F, H, Ff = len(FEATURE_COLS), 24, len(FUTURE_COLS)

    def group(cities, n_per):
        n = n_per * len(cities)
        X = rng.normal(0, 1, (n, 72, F)).astype("float32")
        raw = np.abs(X[..., 0] * 20 + 30)
        d = {"X": X, "y": rng.normal(0, 1, (n, H)).astype("float32"),
             "city": np.repeat(np.array(cities), n_per), "end_time": np.zeros(n, "datetime64[ns]"),
             "last_pm": raw[:, -1].astype("float32"), "X_future": np.zeros((n, H, Ff), "float32"),
             "future_cols": np.array(FUTURE_COLS)}
        if with_pm_std:
            d["pm_std"] = raw.std(axis=-1).astype("float32")
        else:
            d["pm_scale"] = np.maximum(raw.std(axis=-1), 3.0).astype("float32")
        return d

    val = ["v1", "v2", "v3", "v4", "v5", "v6"][:n_val_cities]
    for g, cities, n in [("train", ["a", "b"], 40), ("same_val", ["a", "b"], 10), ("valcity", val, 8)]:
        np.savez(Path(folder) / f"{g}.npz", **group(cities, n))
    scaler = {"mean": [30.0] + [0.0] * (F - 1), "std": [20.0] + [1.0] * (F - 1), "columns": FEATURE_COLS,
              "future": {"mean": [0.0] * Ff, "std": [1.0] * Ff, "columns": FUTURE_COLS}}
    (Path(folder) / "scaler.json").write_text(json.dumps(scaler))
    return val


class TestTrainEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.proc, self.ck, self.res = base / "processed", base / "checkpoints", base / "results"
        for p in (self.proc, self.ck, self.res):
            p.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _patch(self, val_cities):
        cfg = {**CFG, "val_cities": val_cities, "held_out": ["t1", "t2", "t3"],
               "training": {**CFG["training"], "batch_size": 16, "patience": 1}}
        return [mock.patch.object(T, "PROCESSED", self.proc), mock.patch.object(T, "CHECKPOINTS", self.ck),
                mock.patch.object(T, "RESULTS", self.res), mock.patch.object(T, "load_config", lambda: cfg)]

    def test_settings_reach_optimizer_model_and_checkpoint(self):
        """One epoch with every v1.1 setting on 4 validation cities: optimiser, model, checkpoint and name agree."""
        val = make_processed(self.proc, n_val_cities=4)
        argv = BASE_ARGS + ["--lr", "0.0003", "--dropout", "0.3", "--hidden", "32", "--weight-decay", "0.0001",
                            "--scale-floor", "1.5", "--augment", "--epochs", "1", "--seed", "7"]
        ps = self._patch(val)
        with ps[0], ps[1], ps[2], ps[3], quiet() as out:
            ctx = T.prepare(T.parse_args(argv), T.load_config(), torch.device("cpu"))
            g = ctx["opt"].param_groups[0]
            self.assertEqual((g["lr"], g["weight_decay"]), (0.0003, 0.0001))
            self.assertEqual(ctx["model"].conv[0].out_channels, 32)
            T.main(argv)
        text = out.getvalue()
        self.assertIn("valcity: v1, v2, v3, v4", text)
        self.assertIn("4 validation", text)
        files = list(self.ck.glob("*.pt"))
        self.assertEqual([f.name for f in files],
                         ["cnn_res_ws_dm-pressure-temperature-humidity_lr0.0003_do0.3_h32_wd0.0001_fl1.5_aug_s7.pt"])
        ck = torch.load(files[0], map_location="cpu", weights_only=False)
        self.assertEqual(ck["hparams"], {"lr": 0.0003, "dropout": 0.3, "hidden": 32, "weight_decay": 0.0001,
                                         "scale_floor": 1.5, "augment": True})
        self.assertEqual((ck["scale_floor"], ck["augment"], ck["val_cities"]), (1.5, True, val))
        self.assertEqual(ck["arch_cfg"]["training"]["hidden"], 32)
        from src.evaluate import load_checkpoint
        m, _ = load_checkpoint(files[0], CFG, torch.device("cpu"))
        self.assertEqual((m.scale_floor, m.conv[0].out_channels), (1.5, 32))

    def test_validation_metric_pools_all_windows(self):
        """Early stopping metric = mean pinball (ug/m3) over ALL validation windows pooled, any number of cities."""
        for n_val in (2, 4, 6):
            val = make_processed(self.proc, n_val_cities=n_val, seed=n_val)
            ps = self._patch(val)
            with ps[0], ps[1], ps[2], ps[3]:
                cfg = T.load_config()
                ctx = T.prepare(T.parse_args(BASE_ARGS + ["--seed", "1"]), cfg, torch.device("cpu"))
                pooled = T.pinball_ugm3(ctx["model"], ctx["vc_loader"], ctx, torch.device("cpu"))
                X, y, lp, pstd, Xf = T.load_group("valcity", [], ["pressure", "temperature", "humidity"])
                city = np.load(self.proc / "valcity.npz")["city"]
                per_window_sum = 0.0
                for c in val:
                    m = torch.from_numpy(city == c)
                    sub = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X[m], y[m], lp[m], pstd[m], Xf[m]),
                                                      batch_size=5)
                    per_window_sum += T.pinball_ugm3(ctx["model"], sub, ctx, torch.device("cpu")) * int(m.sum())
                self.assertAlmostEqual(pooled, per_window_sum / len(city), places=5)

    def test_v1_window_files_refuse_small_floor_and_augment(self):
        """v1 files (no pm_std) cannot give a floor below 3 or augmentation: clear refusal, not wrong numbers."""
        val = make_processed(self.proc, with_pm_std=False)
        ps = self._patch(val)
        with ps[0], ps[1], ps[2], ps[3]:
            for extra in (["--scale-floor", "1.5"], ["--augment"]):
                with self.assertRaisesRegex(SystemExit, "pm_std"):
                    T.prepare(T.parse_args(BASE_ARGS + extra), T.load_config(), torch.device("cpu"))
            ctx = T.prepare(T.parse_args(BASE_ARGS + ["--scale-floor", "5"]), T.load_config(), torch.device("cpu"))
            self.assertTrue(ctx["legacy_windows"])


# ------------------------------------------------------------------------------------------------------ augmentation
class TestAugment(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.scaler = {"mean": [30.0] + [0.0] * 11, "std": [20.0] + [1.0] * 11}
        raw_in = torch.rand(64, 72) * 100
        self.X = torch.randn(64, 72, 12)
        self.X[..., 0] = (raw_in - 30) / 20
        self.y = torch.randn(64, 24)
        self.lp = raw_in[:, -1].clone()
        self.std = raw_in.std(dim=1, unbiased=False)

    def test_window_stays_consistent(self):
        """Without noise: last_pm and pm_std scale by the same factor as the input and target PM2.5, and last_pm is
        still the last input value; other features untouched; factor in [0.7, 1.4]."""
        X2, y2, lp2, sd2, a = T.augment_batch(self.X, self.y, self.lp, self.std, self.scaler, noise=0.0)
        self.assertTrue(((a >= 0.7) & (a <= 1.4)).all())
        raw_in2 = X2[..., 0] * 20 + 30
        torch.testing.assert_close(lp2 / self.lp, a)
        torch.testing.assert_close(sd2 / self.std, a)
        torch.testing.assert_close(raw_in2[:, -1], lp2, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(raw_in2.std(dim=1, unbiased=False), sd2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close((y2 * 20 + 30), (self.y * 20 + 30) * a[:, None], rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(X2[..., 1:], self.X[..., 1:])

    def test_noise_is_small_input_only_and_inputs_unchanged(self):
        """With 2% noise: target not noisy, last_pm / pm_std still exactly a x original, noise std ~ 2% of pm_std."""
        X0, y0 = self.X.clone(), self.y.clone()
        X2, y2, lp2, sd2, a = T.augment_batch(self.X, self.y, self.lp, self.std, self.scaler)
        torch.testing.assert_close(self.X, X0)
        torch.testing.assert_close(self.y, y0)
        torch.testing.assert_close(lp2 / self.lp, a)
        torch.testing.assert_close(sd2 / self.std, a)
        torch.testing.assert_close((y2 * 20 + 30), (y0 * 20 + 30) * a[:, None], rtol=1e-5, atol=1e-4)
        resid = (X2[..., 0] * 20 + 30) - (X0[..., 0] * 20 + 30) * a[:, None]
        ratio = (resid.std(dim=1) / sd2).mean().item()
        self.assertAlmostEqual(ratio, 0.02, delta=0.004)


# -------------------------------------------------------------------------------------------------- utils / config
class TestConfigGroups(unittest.TestCase):
    def test_any_number_of_cities_and_unknown_names(self):
        """4 validation + 3 test cities are fine; a listed city missing from `cities` is refused."""
        from src.utils import city_groups
        cities = [{"name": n} for n in ["a", "b", "c", "d", "e", "f", "g", "h", "i"]]
        cfg = {"cities": cities, "val_cities": ["a", "b", "c", "d"], "held_out": ["e", "f", "g"]}
        validate_config(cfg)
        self.assertEqual(city_groups(cfg), {"train": ["h", "i"], "validation": ["a", "b", "c", "d"],
                                            "test": ["e", "f", "g"]})
        with self.assertRaisesRegex(ValueError, "not in `cities`"):
            validate_config({**cfg, "held_out": ["e", "f", "zz"]})
        with self.assertRaisesRegex(ValueError, "BOTH"):
            validate_config({**cfg, "held_out": ["a"]})


# ------------------------------------------------------------------------------------------------------------- draw
class TestDraw(unittest.TestCase):
    def setUp(self):
        from src.tools import draw_test_cities as D
        self.D = D
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = Path(self.tmp.name) / "pm25"
        self.raw.mkdir()
        rows = {"chicago": 20000, "sofia": 18000, "hanoi": 17000, "krakow": 25000, "almaty": 9000,
                "houston": 22000, "bangkok": 24000, "canberra": 24000}       # v1 cities have data too
        for n, r in rows.items():
            pd.DataFrame({"datetime": range(r), "pm25": 1.0}).to_csv(self.raw / f"{n}.csv", index=False)
        names = list(rows) + ["sao_paulo"]                                     # sao_paulo: not downloaded
        self.cfg = {"cities": [{"name": n} for n in names]}
        self.out = Path(self.tmp.name) / "draw_log_v1_1.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *extra):
        with quiet() as out:
            chosen = self.D.main(["--out", str(self.out), *extra], cfg=self.cfg, raw_dir=self.raw)
        return chosen, out.getvalue()

    def test_draw_rule_pool_and_log(self):
        """Pool = not excluded and >= 17000 rows; draw = random.Random(2027).sample(sorted pool, 3); log saved."""
        chosen, text = self._run()
        pool = sorted(["chicago", "sofia", "hanoi", "krakow", "houston"])
        self.assertEqual(chosen, sorted(random.Random(2027).sample(pool, 3)))
        self.assertFalse({"bangkok", "canberra"} & set(chosen))
        log = self.out.read_text()
        self.assertIn(f"held_out: [{', '.join(chosen)}]", log)
        self.assertIn("val_cities: [bangkok, canberra]", log)          # only the val cities present in this config
        self.assertIn("almaty (9000)", log)
        self.assertIn("sao_paulo (0)", log)
        self.assertIn("stay in the `cities` list as TRAINING cities", log)
        self.assertIn("WARNING", text)

    def test_refuses_second_run_unless_forced(self):
        """A second run is refused (the log exists); --force runs again with the same result and warns."""
        chosen, _ = self._run()
        with self.assertRaisesRegex(SystemExit, "REFUSED"), quiet():
            self.D.main(["--out", str(self.out)], cfg=self.cfg, raw_dir=self.raw)
        again, text = self._run("--force")
        self.assertEqual(again, chosen)
        self.assertIn("defeats its purpose", text)

    def test_too_small_pool(self):
        """Fewer eligible cities than --n: clear error."""
        with self.assertRaisesRegex(SystemExit, "need at least 6"), quiet():
            self.D.main(["--out", str(self.out), "--n", "6"], cfg=self.cfg, raw_dir=self.raw)

    def test_v1_draw_reproduced(self):
        """The same rule with the v1 settings gives the v1 test cities (docs/draw_log.txt)."""
        v1_pool = ["addis_ababa", "canberra", "chiang_mai", "denver", "dhaka", "fairbanks", "lima", "medellin",
                   "nairobi", "phoenix", "seattle", "warsaw"]
        self.assertEqual(self.D.draw(v1_pool, 2026, 2), ["canberra", "fairbanks"])


# ---------------------------------------------------------------------------------------------------------- shrink
class TestShrink(unittest.TestCase):
    def test_fit_recovers_known_weight_and_clips(self):
        """y - last = w (median - last) exactly -> w recovered; out-of-range weights clipped to [0, 1]; smoothing."""
        from src.shrink import fit_weights
        rng = np.random.default_rng(0)
        lp = rng.uniform(5, 50, 500)
        q50 = lp[:, None] + rng.normal(0, 5, (500, 24))
        true_w = np.linspace(0.2, 0.8, 24)
        y = lp[:, None] + true_w * (q50 - lp[:, None])
        f = fit_weights(q50, y, lp)
        np.testing.assert_allclose(f["weights_raw"], true_w, atol=1e-9)
        expected = [true_w[max(0, h - 1):h + 2].mean() for h in range(24)]
        np.testing.assert_allclose(f["weights"], expected, atol=1e-9)
        y_neg = lp[:, None] - 2 * (q50 - lp[:, None])
        y_big = lp[:, None] + 3 * (q50 - lp[:, None])
        self.assertTrue(np.allclose(fit_weights(q50, y_neg, lp)["weights"], 0.0))
        self.assertTrue(np.allclose(fit_weights(q50, y_big, lp)["weights"], 1.0))
        self.assertEqual(fit_weights(np.tile(lp[:, None], 24), y, lp)["weights"], [0.0] * 24)   # no predicted change

    def test_apply(self):
        """w=1 -> unchanged (after clip/sort); w=0 -> persistence; formula, clip at 0, sorted, works for q_seeds."""
        from src.shrink import apply_shrink
        rng = np.random.default_rng(1)
        lp = rng.uniform(0, 30, 50).astype("float32")
        q = np.sort(lp[:, None, None] + rng.normal(0, 10, (50, 24, 3)), axis=-1).astype("float32")
        np.testing.assert_allclose(apply_shrink(q, lp, np.ones(24)), np.maximum(q, 0), atol=1e-5)
        np.testing.assert_allclose(apply_shrink(q, lp, np.zeros(24)), np.repeat(lp[:, None, None], 24, 1).repeat(3, 2))
        w = np.linspace(0, 1, 24)
        out = apply_shrink(q, lp, {"weights": w.tolist()})
        expect = np.sort(np.maximum(lp[:, None, None] + w[None, :, None] * (q - lp[:, None, None]), 0), axis=-1)
        np.testing.assert_allclose(out, expect, atol=1e-5)
        self.assertTrue((out >= 0).all() and (np.diff(out, axis=-1) >= 0).all())
        seeds = np.stack([q, q + 1])
        self.assertEqual(apply_shrink(seeds, lp, w).shape, (2, 50, 24, 3))

    def test_with_shrink_checks_seeds_and_missing_weights(self):
        """with_shrink refuses weights from other seeds and explains a missing weights file."""
        from src import shrink as S
        P = {"name": "x", "seeds": [42, 43, 44], "noise": 0.0, "key": "x_ens42-43-44", "groups": {}}
        with self.assertRaisesRegex(SystemExit, "seeds"):
            S.with_shrink(P, {"weights": [1] * 24, "seeds": [42], "future_eval_noise": 0.0})
        with mock.patch.object(S, "load_shrink", lambda name, noise=0.0: None):
            with self.assertRaisesRegex(SystemExit, "py -m src.shrink"):
                S.with_shrink(P)
        lp = np.array([10.0, 20.0], "float32")
        q = np.full((2, 24, 3), 30.0, "float32")
        P["groups"] = {"valcity": {"q": q, "q_seeds": q[None]}}
        with mock.patch("src.posthoc.load_group", lambda g: {"last_pm": lp}):
            out = S.with_shrink(P, {"weights": [0.5] * 24, "seeds": [44, 43, 42], "future_eval_noise": 0.0})
        self.assertEqual((out["name"], out["key"]), ("x+shrink", "x_ens42-43-44_shrink"))
        np.testing.assert_allclose(out["groups"]["valcity"]["q"][:, 0, 1], [20.0, 25.0])

    def test_modes(self):
        """--shrink off|on|both."""
        from src.shrink import shrink_modes
        self.assertEqual((shrink_modes("off"), shrink_modes("on"), shrink_modes("both")),
                         ([False], [True], [False, True]))


# ------------------------------------------------------------------------------------------------- tuning selection
def rows(maes):
    """One architecture's tuning rows from {id: mae} (ids/factors as in scripts/tuning_runs.json)."""
    factor = {"base": "base", "fl1.5": "scale_floor", "fl5": "scale_floor", "lr3e-4": "lr", "do0.3": "dropout",
              "wd1e-4": "weight_decay", "h32": "hidden"}
    change = {"base": [], "fl1.5": ["--scale-floor", "1.5"], "fl5": ["--scale-floor", "5.0"],
              "lr3e-4": ["--lr", "0.0003"], "do0.3": ["--dropout", "0.3"], "wd1e-4": ["--weight-decay", "0.0001"],
              "h32": ["--hidden", "32"]}
    return [{"id": i, "factor": factor[i], "change": change[i], "args": ["--model", "cnn"] + change[i], "mae": m}
            for i, m in maes.items()]


class TestSelectTuning(unittest.TestCase):
    def setUp(self):
        from src import select_tuning as ST
        self.ST = ST
        self.base = {"base": 4.0, "fl1.5": 3.99, "fl5": 4.1, "lr3e-4": 3.95, "do0.3": 4.0, "wd1e-4": 4.2, "h32": 3.97}

    def test_spec_has_seven_runs_per_architecture(self):
        """scripts/tuning_runs.json: 7 runs for cnn and 7 for lstm, all with the common v1 flags, seed 42."""
        spec = self.ST.load_spec()
        runs = self.ST.run_list(spec)
        self.assertEqual(len(runs), 14)
        self.assertEqual(spec["seed"], 42)
        for r in runs:
            self.assertEqual(r["args"][2:6], ["--residual", "--window-scale", "--demean",
                                              "pressure,temperature,humidity"])
            T.parse_args(r["args"] + ["--seed", "42"])                      # every run is a valid train command

    def test_nothing_adopted_keeps_base(self):
        """No change beats base by >= 2% (3.95 is only 1.25% better) -> base, final."""
        d = self.ST.decide(rows(self.base))
        self.assertEqual((d["status"], d["chosen"], d["adopted"]), ("final", "base", []))

    def test_exactly_two_percent_is_adopted(self):
        """Boundary: MAE == 0.98 x base counts as adopted."""
        d = self.ST.decide(rows({**self.base, "h32": 4.0 * 0.98}))
        self.assertEqual((d["status"], d["chosen"]), ("final", "h32"))

    def test_one_adopted_is_final_without_confirmation(self):
        """One setting adopted -> that single run is the combined configuration."""
        d = self.ST.decide(rows({**self.base, "do0.3": 3.8}))
        self.assertEqual((d["status"], d["chosen"], d["adopted"]), ("final", "do0.3", ["do0.3"]))

    def test_two_values_of_one_setting_count_once(self):
        """Floor 1.5 and 5.0 both adopted -> only the better floor; still a single setting -> final."""
        d = self.ST.decide(rows({**self.base, "fl1.5": 3.8, "fl5": 3.7}))
        self.assertEqual((d["status"], d["chosen"], d["adopted"]), ("final", "fl5", ["fl5"]))

    def test_two_settings_need_confirmation_then_confirm(self):
        """Two settings adopted -> confirmation run of base + both; combined kept only if it beats the best single."""
        d = self.ST.decide(rows({**self.base, "lr3e-4": 3.8, "h32": 3.7, "fl1.5": 3.85, "fl5": 3.9}))
        self.assertEqual(d["status"], "needs_confirmation")
        self.assertEqual(sorted(d["adopted"]), ["fl1.5", "h32", "lr3e-4"])
        self.assertEqual(self.ST.combined_args({"common": ["--residual"]}, "cnn", d["combined_changes"]),
                         ["--model", "cnn", "--residual", "--scale-floor", "1.5", "--lr", "0.0003", "--hidden", "32"])
        self.assertEqual(self.ST.confirm(d, 3.6)[0], "combined")
        self.assertEqual(self.ST.confirm(d, 3.7)[0], "h32")              # a tie is not a win
        self.assertEqual(self.ST.confirm(d, 3.9)[0], "h32")

    def test_select_tuning_never_opens_heldout(self):
        """The script's data loader opens valcity.npz only and refuses a test city in it."""
        import inspect
        src = inspect.getsource(self.ST)
        self.assertNotIn('"heldout', src)
        self.assertNotIn("'heldout", src)
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "valcity.npz", city=np.array(["v1", "t1"]), y=np.zeros((2, 24)))
            with mock.patch.object(self.ST, "PROCESSED", Path(d)), self.assertRaises(AssertionError):
                self.ST.load_valcity({"val_cities": ["v1"], "held_out": ["t1"]})


if __name__ == "__main__":
    unittest.main()

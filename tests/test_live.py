"""Unit tests for src/live.py (and the live mode of src/app/dashboard.py) using SAVED FAKE API responses.

No real network calls: requests.get is replaced by a router that answers from tests/fixtures/*.json, and every
socket connect() raises, so a forgotten real call fails loudly instead of reaching the internet.

Run from the project root:   py -m unittest discover -s tests -v
"""
import json
import socket
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import requests

from src import download_pm25, live
from src.alerts import onset_warnings
from src.download_weather import VARS as WEATHER_VARS
from src.utils import load_config

FIX = Path(__file__).resolve().parent / "fixtures"
FAKE_NOW = pd.Timestamp("2026-11-13 12:20")
FAKE_KEY = "test-key-not-real"
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    return json.loads((FIX / name).read_text())


class FakeResponse:
    """Minimal stand-in for requests.Response."""
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        """Return the payload (or raise it if it is an exception)."""
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        """Raise HTTPError for 4xx/5xx, like requests."""
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}", response=self)


class FakeAPI:
    """Stands in for requests.get. Records every call; `override` lets a test force an answer per URL part."""

    def __init__(self, override=None):
        self.calls, self.override = [], override or {}

    def __call__(self, url, params=None, headers=None, timeout=None, **kw):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        for part, answer in self.override.items():
            if part in url:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        if url == live.GEOCODE_URL:
            name = params["name"].lower()
            f = FIX / f"geocode_{name}.json"
            return FakeResponse(_load(f.name) if f.exists() else _load("geocode_empty.json"))
        if url == live.FORECAST_URL:
            return FakeResponse(_load("weather.json"))
        if url.startswith(download_pm25.BASE):
            if headers.get("X-API-Key") != FAKE_KEY:
                return FakeResponse({"detail": "unauthorized"}, 401)
            path = url[len(download_pm25.BASE):]
            if path == "/locations":
                return FakeResponse(_load("locations.json"))
            if path.startswith("/sensors/") and path.endswith("/hours"):
                after = "_after" if params["datetime_from"] >= "2026-11-13T12:00:00Z" else ""
                f = FIX / f"sensor_{path.split('/')[2]}_hours{after}.json"
                return FakeResponse(_load(f.name)) if f.exists() else FakeResponse({"detail": "not found"}, 404)
        raise AssertionError(f"unexpected request in a test: {url}")


_real_connect = socket.socket.connect
LOCAL = ("127.0.0.1", "::1", "localhost")


def _no_network(sock, address, *a, **k):
    """Only loopback is allowed (asyncio/Streamlit use a local socket pair); anything else = a real request."""
    host = address[0] if isinstance(address, tuple) else address
    if host not in LOCAL:
        raise RuntimeError(f"a test tried to open a real network connection to {address}")
    return _real_connect(sock, address, *a, **k)


_patches = []


def setUpModule():
    """Block real network access, skip retry waits and set a fake API key."""
    for p in (mock.patch.object(socket.socket, "connect", _no_network),
              mock.patch.object(download_pm25, "time", SimpleNamespace(sleep=lambda s: None)),
              mock.patch.dict("os.environ", {"OPENAQ_API_KEY": FAKE_KEY})):
        p.start()
        _patches.append(p)


def tearDownModule():
    """Undo the patches from setUpModule."""
    for p in _patches:
        p.stop()


def fake_api(**override):
    """A FakeAPI and a patch that installs it as requests.get."""
    api = FakeAPI(override)
    return api, mock.patch("requests.get", api)


class TestGeocode(unittest.TestCase):
    """Step 1: geocoding."""
    def test_several_matches_give_pick_list_fields(self):
        """Several matches come back with the fields for a pick list."""
        api, p = fake_api()
        with p:
            places = live.geocode("Toronto")
        self.assertEqual(len(places), 3)
        self.assertEqual(places[0]["label"], "Toronto, Ontario, Canada")
        self.assertEqual({"name", "country", "region", "lat", "lon", "label"} - set(places[1]), set())
        self.assertEqual(api.calls[0]["params"]["count"], 5)

    def test_single_match(self):
        """A unique name gives one place."""
        _, p = fake_api()
        with p:
            places = live.geocode("Jakarta")
        self.assertEqual([c["country"] for c in places], ["Indonesia"])

    def test_unknown_name(self):
        """An unknown name gives a clear error."""
        _, p = fake_api()
        with p, self.assertRaisesRegex(live.LiveError, "No place called 'Qwxyz'"):
            live.geocode("Qwxyz")

    def test_too_short(self):
        """Names shorter than 2 letters are refused."""
        with self.assertRaisesRegex(live.LiveError, "at least 2 letters"):
            live.geocode(" a ")

    def test_offline(self):
        """No network gives a clear error that mentions the CSV upload."""
        _, p = fake_api(**{"geocoding": requests.exceptions.ConnectionError("down")})
        with p, self.assertRaisesRegex(live.LiveError, "Could not reach the Open-Meteo geocoding.*Upload CSV"):
            live.geocode("Toronto")


class TestSensors(unittest.TestCase):
    """Step 2: finding recent PM2.5 sensors."""
    def test_keeps_recent_pm25_sensors_nearest_first(self):
        """Stale and undated sensors are dropped; nearest first."""
        api, p = fake_api()
        with p:
            s = live.find_recent_sensors(43.70011, -79.4163, now=FAKE_NOW)
        self.assertEqual([x["sensor_id"] for x in s], [1001, 1002])
        self.assertLess(s[0]["distance_km"], s[1]["distance_km"])
        self.assertEqual([x["distance_km"] for x in s], [3.6, 13.1])
        prm = api.calls[0]["params"]
        self.assertEqual((prm["radius"], prm["parameters_id"]), (25000, 2))

    def test_limit(self):
        """At most `limit` sensors are returned."""
        _, p = fake_api()
        with p:
            self.assertEqual(len(live.find_recent_sensors(43.7, -79.4, now=FAKE_NOW, limit=1)), 1)

    def test_none_recent(self):
        """No recent sensor gives a clear error."""
        _, p = fake_api()
        with p, self.assertRaisesRegex(live.LiveError, "No PM2.5 sensor within 25 km .* last 6 h"):
            live.find_recent_sensors(43.7, -79.4, now=FAKE_NOW + pd.Timedelta(days=1))

    def test_missing_key(self):
        """A missing API key gives a clear error."""
        with mock.patch.dict("os.environ", {"OPENAQ_API_KEY": ""}), \
                self.assertRaisesRegex(live.LiveError, "No OpenAQ API key"):
            live.find_recent_sensors(43.7, -79.4)

    def test_bad_key(self):
        """A rejected API key gives a clear error."""
        _, p = fake_api()
        with p, self.assertRaisesRegex(live.LiveError, "rejected the API key"):
            live.find_recent_sensors(43.7, -79.4, key="wrong", now=FAKE_NOW)

    def test_server_down_after_retries(self):
        """Server errors are retried by download_pm25._get, then reported."""
        api, p = fake_api(**{"/locations": FakeResponse({}, 503)})
        with p, self.assertRaisesRegex(live.LiveError, "Could not reach OpenAQ"):
            live.find_recent_sensors(43.7, -79.4, now=FAKE_NOW)
        self.assertEqual(len(api.calls), download_pm25.RETRIES)


class TestFetchHours(unittest.TestCase):
    """Step 3: downloading and averaging PM2.5 hours."""
    def test_average_across_sensors_by_timestamp(self):
        """Values are averaged across sensors per timestamp."""
        api, p = fake_api()
        with p:
            df, info = live.fetch_last_hours([1001, 1002], now=FAKE_NOW)
        a = pd.DataFrame(_load("sensor_1001_hours.json")["results"])
        t0 = a["period"].iloc[0]["datetimeFrom"]["utc"]
        self.assertEqual(api.calls[0]["params"]["datetime_from"], "2026-11-09T12:00:00Z")
        self.assertEqual(info["rows_per_sensor"], {1001: 94, 1002: 92})
        row = df[df["datetime"] == pd.Timestamp(t0)]
        self.assertAlmostEqual(float(row["pm25"].iloc[0]), a["value"].iloc[0] + 2, places=6)
        t_a = pd.Timestamp("2026-11-11 10:00", tz="UTC")
        a_val = a.loc[pd.to_datetime(a["period"].map(lambda q: q["datetimeFrom"]["utc"])) == t_a, "value"]
        self.assertAlmostEqual(float(df.loc[df["datetime"] == t_a, "pm25"].iloc[0]), float(a_val.iloc[0]))
        self.assertEqual(len(df), 94)

    def test_one_failing_sensor_is_skipped(self):
        """One failing sensor does not stop the others."""
        _, p = fake_api()
        with p:
            df, info = live.fetch_last_hours([1001, 9999], now=FAKE_NOW)
        self.assertEqual(info["failed"], {9999: "HTTP 404"})
        self.assertEqual(len(df), 94)

    def test_all_failing(self):
        """All sensors failing gives a clear error."""
        _, p = fake_api()
        with p, self.assertRaisesRegex(live.LiveError, "None of the 1 sensor"):
            live.fetch_last_hours([9999], now=FAKE_NOW)


class TestWeather(unittest.TestCase):
    """Step 4: recent weather."""
    def test_request_and_columns(self):
        """Request parameters and returned columns match the training weather."""
        api, p = fake_api()
        with p:
            wx = live.fetch_recent_weather(43.7, -79.4)
        prm = api.calls[0]["params"]
        self.assertEqual((prm["past_days"], prm["timezone"]), (4, "GMT"))
        self.assertEqual(prm["hourly"].split(","), WEATHER_VARS)
        self.assertEqual(list(wx.columns), ["datetime"] + WEATHER_VARS)
        self.assertEqual(len(wx), 120)

    def test_http_error(self):
        """An HTTP error is reported with its reason."""
        _, p = fake_api(**{"api.open-meteo.com": FakeResponse({"error": True, "reason": "bad lat"}, 400)})
        with p, self.assertRaisesRegex(live.LiveError, "HTTP 400: bad lat"):
            live.fetch_recent_weather(999, 0)

    def test_offline(self):
        """No network gives a clear error."""
        _, p = fake_api(**{"api.open-meteo.com": requests.exceptions.Timeout()})
        with p, self.assertRaisesRegex(live.LiveError, "Could not reach the Open-Meteo weather"):
            live.fetch_recent_weather(43.7, -79.4)


class TestBuildWindow(unittest.TestCase):
    """Step 5: cleaning and building the 72-hour window."""
    @classmethod
    def setUpClass(cls):
        """Fetch the fake data and load one headline checkpoint once."""
        api, p = fake_api()
        with p:
            cls.pm, _ = live.fetch_last_hours([1001, 1002], now=FAKE_NOW)
            cls.wx = live.fetch_recent_weather(43.7, -79.4)
        cls.model = live.headline_models()["models"][0]
        cls.cfg = load_config()

    def test_window_shape_and_quality(self):
        """Window shape, end time and data-quality numbers."""
        w = live.build_window(self.pm, self.wx, self.model, self.cfg, 43.7, -79.4, now=FAKE_NOW)
        self.assertEqual(w["X"].shape[:2], (1, 72))
        self.assertFalse(np.isnan(w["X"]).any())
        q = w["quality"]
        self.assertEqual(q["last_reading_utc"], pd.Timestamp("2026-11-13 11:00"))
        self.assertEqual(q["window_start_utc"], pd.Timestamp("2026-11-10 12:00"))
        self.assertEqual(q["hours_interpolated"], 2)
        self.assertAlmostEqual(q["age_hours"], 0.3, places=1)

    def test_same_cleaning_as_clean_py(self):
        """Out-of-range values are removed and interpolated as in clean.py."""
        bad = self.pm.copy()
        bad.loc[bad.index[-5], "pm25"] = 5000
        w = live.build_window(bad, self.wx, self.model, self.cfg, 43.7, -79.4, now=FAKE_NOW)
        self.assertEqual(w["quality"]["hours_removed_by_cleaning"], 1)
        self.assertEqual(w["quality"]["hours_interpolated"], 3)

    def test_refuses_stale_data(self):
        """A last reading older than 6 h is refused."""
        with self.assertRaisesRegex(live.LiveError, r"most recent usable PM2.5 hour .*8.3 h ago.*Upload CSV"):
            live.build_window(self.pm, self.wx, self.model, self.cfg, now=FAKE_NOW + pd.Timedelta(hours=8))

    def test_refuses_unfixable_gap(self):
        """A PM2.5 gap longer than max_gap_hours is refused."""
        t = pd.to_datetime(self.pm["datetime"])
        gap = (t >= pd.Timestamp("2026-11-12 10:00", tz="UTC")) & (t < pd.Timestamp("2026-11-12 16:00", tz="UTC"))
        with self.assertRaisesRegex(live.LiveError, r"PM2.5 is missing for 6 of the 72 hours.*longest gap 6 h"):
            live.build_window(self.pm[~gap], self.wx, self.model, self.cfg, now=FAKE_NOW)

    def test_refuses_missing_weather(self):
        """Missing weather in the window is refused."""
        wx = self.wx.copy()
        wx.loc[60:70, "surface_pressure"] = np.nan
        with self.assertRaisesRegex(live.LiveError, "weather is missing .*surface_pressure"):
            live.build_window(self.pm, wx, self.model, self.cfg, now=FAKE_NOW)


class TestPredictCity(unittest.TestCase):
    """Step 6: the full forecast."""
    def test_full_pipeline_raw_band(self):
        """3-seed headline ensemble, 24 sorted hours, raw band, no calibration."""
        api, p = fake_api()
        with p, mock.patch("src.calibrate.apply_calibration", side_effect=AssertionError("calibration used")), \
                mock.patch("src.calibrate.load_calibration", side_effect=AssertionError("calibration used")):
            res = live.predict_city("Toronto", pick=1, now=FAKE_NOW)
        hm = live.headline_models()
        self.assertTrue(hm["variant"].startswith("lstm_res_ws"))
        self.assertEqual(hm["seeds"], [42, 43, 44])
        self.assertEqual(res["q_seeds"].shape[0], 3)
        for k in ("q10", "q50", "q90"):
            self.assertEqual(len(res[k]), 24)
        self.assertTrue((res["q10"] <= res["q50"]).all() and (res["q50"] <= res["q90"]).all())
        self.assertEqual(res["times_utc"][0], pd.Timestamp("2026-11-13 12:00"))
        np.testing.assert_allclose(res["q50"], np.maximum(np.sort(res["q_seeds"].mean(0), -1)[:, 1], 0), rtol=1e-6)
        self.assertIn(live.NOTE_INTERVAL, res["notes"])
        self.assertIn(live.NOTE_UNSEEN, res["notes"])
        self.assertEqual([s["sensor_id"] for s in res["sensors"]], [1001, 1002])
        self.assertTrue(all(np.isfinite(res["q50"])) and res["q50"].min() > 0)

    def test_ambiguous_name_asks_for_pick(self):
        """An ambiguous name raises AmbiguousPlace with the candidates."""
        _, p = fake_api()
        with p, self.assertRaises(live.AmbiguousPlace) as ctx:
            live.predict_city("Toronto", now=FAKE_NOW)
        self.assertEqual(len(ctx.exception.candidates), 3)

    def test_lat_lon(self):
        """Coordinates work instead of a name."""
        _, p = fake_api()
        with p:
            res = live.predict_city(lat=43.70011, lon=-79.4163, now=FAKE_NOW)
        self.assertEqual(len(res["q50"]), 24)

    def test_no_input(self):
        """Neither name nor coordinates gives a clear error."""
        with self.assertRaisesRegex(live.LiveError, "city name or both latitude"):
            live.predict_city()


def negative_predict(model, X, device, **kw):
    """Stand-in for evaluate.predict that returns impossible negative PM2.5 (shape (1, 24, 3), ug/m3)."""
    q10 = np.full(24, -8.0)
    q50 = np.linspace(-3.0, 2.0, 24)
    q90 = np.linspace(-1.0, 40.0, 24)
    return np.stack([q10, q50, q90], -1)[None].astype("float32")


class TestClipAtZero(unittest.TestCase):
    """Quantiles are clipped at 0 ug/m3."""
    def test_clip_quantiles(self):
        """Negative values become 0 and the order is kept."""
        q = live.clip_quantiles([[-3.0, -1.0, 2.0], [1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(q, [[0, 0, 2], [1, 2, 3]])
        self.assertTrue((np.diff(q, axis=-1) >= 0).all())

    def test_forecast_and_alerts_use_clipped_values(self):
        """Forecast, alert and onset rule all see clipped values."""
        from src.alerts import make_alert
        _, p = fake_api()
        with p:
            pm, _ = live.fetch_last_hours([1001, 1002], now=FAKE_NOW)
            wx = live.fetch_recent_weather(43.7, -79.4)
        with mock.patch("src.evaluate.predict", negative_predict):
            res = live.forecast_from_data(pm, wx, 43.7, -79.4, now=FAKE_NOW)
        for k in ("q10", "q50", "q90"):
            self.assertGreaterEqual(res[k].min(), 0.0, k)
        self.assertEqual(res["q10"].max(), 0.0)
        self.assertEqual(res["q50"][0], 0.0)
        self.assertTrue((res["q10"] <= res["q50"]).all() and (res["q50"] <= res["q90"]).all())
        self.assertEqual(make_alert(res["q50"], res["q90"])["expected_category"], "Good")
        w = onset_warnings(5.0, res["q90"], [35.5], median=res["q50"])[0]
        self.assertEqual(w["q90_max"], 40.0)
        self.assertTrue(w["warning"])
        self.assertEqual(res["q90"][0], 0.0)
        self.assertFalse(onset_warnings(0.0, res["q90"][:1], [0.5])[0]["warning"])


AFTER_TIMES = pd.date_range("2026-11-13 12:00", periods=24, freq="h")
CHECK_NOW = pd.Timestamp("2026-11-14 14:00")


def measured_after():
    """What the fake sensors 'measured' in the 24 forecast hours, averaged by timestamp (independent of live.py)."""
    vals = {}
    for sid in (1001, 1002):
        for r in _load(f"sensor_{sid}_hours_after.json")["results"]:
            t = pd.Timestamp(r["period"]["datetimeFrom"]["utc"]).tz_localize(None)
            vals.setdefault(t, []).append(r["value"])
    return pd.Series({t: np.mean(v) for t, v in vals.items()}).reindex(AFTER_TIMES)


def write_record(folder, last_obs=25.0, sensors=(1001, 1002)):
    """A saved forecast with simple known numbers: q50 = 30, band 26..34."""
    rec = {"kind": "aq-forecast live forecast", "version": 1, "city": "Toronto",
           "place_label": "Toronto, Ontario, Canada", "lat": 43.70011, "lon": -79.4163, "model": "test",
           "band": "raw", "made_at_utc": "2026-11-13T12:20:00Z", "last_observed_utc": "2026-11-13T11:00:00Z",
           "last_observed_pm25": last_obs,
           "sensors": [{"sensor_id": s, "location": "x", "distance_km": 1.0} for s in sensors],
           "forecast": [{"time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "q10": 26.0, "q50": 30.0, "q90": 34.0}
                        for t in AFTER_TIMES]}
    path = Path(folder) / "toronto_test.json"
    path.write_text(json.dumps(rec))
    return path


class TestSaveAndCheck(unittest.TestCase):
    """--save and --check."""
    def setUp(self):
        """Create a temporary folder."""
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        """Remove the temporary folder."""
        self._tmp.cleanup()

    def test_save_writes_forecast_json(self):
        """--save writes all fields to <city>_<time>.json."""
        _, p = fake_api()
        with p:
            res = live.predict_city("Toronto", pick=1, now=FAKE_NOW)
        path = live.save_forecast(res, out_dir=self.tmp, now=FAKE_NOW)
        self.assertEqual(path.name, "toronto_20261113T1220Z.json")
        rec = json.loads(path.read_text())
        self.assertEqual((rec["city"], rec["lat"], rec["lon"]), ("Toronto", 43.70011, -79.4163))
        self.assertTrue(rec["model"].startswith("lstm_res_ws"))
        self.assertEqual(rec["made_at_utc"], "2026-11-13T12:20:00Z")
        self.assertEqual(len(rec["forecast"]), 24)
        self.assertEqual(rec["forecast"][0]["time_utc"], "2026-11-13T12:00:00Z")
        self.assertEqual(rec["forecast"][-1]["time_utc"], "2026-11-14T11:00:00Z")
        self.assertTrue(all(0 <= f["q10"] <= f["q50"] <= f["q90"] for f in rec["forecast"]))
        self.assertEqual([s["sensor_id"] for s in rec["sensors"]], [1001, 1002])
        self.assertAlmostEqual(rec["last_observed_pm25"], res["last_pm"], places=3)

    def test_check_scores_against_measured_hours(self):
        """--check computes MAE, persistence MAE and coverage correctly."""
        path = write_record(self.tmp, last_obs=25.0)
        api, p = fake_api()
        with p:
            r = live.check_forecast(path, now=CHECK_NOW)
        prm = api.calls[0]["params"]
        self.assertEqual((prm["datetime_from"], prm["datetime_to"]), ("2026-11-13T12:00:00Z", "2026-11-14T12:00:00Z"))
        self.assertEqual({c["url"].split("/")[-2] for c in api.calls}, {"1001", "1002"})
        y = measured_after()
        ok = y.notna()
        self.assertEqual(r["n_hours"], 23)
        np.testing.assert_allclose(r["table"]["actual"].to_numpy(), y.to_numpy())
        self.assertAlmostEqual(r["mae_q50"], float((y[ok] - 30).abs().mean()))
        self.assertAlmostEqual(r["mae_persistence"], float((y[ok] - 25).abs().mean()))
        self.assertAlmostEqual(r["coverage_80"], float(((y[ok] >= 26) & (y[ok] <= 34)).mean()))
        self.assertIsNone(r["table"].set_index("time_utc").loc[pd.Timestamp("2026-11-14 03:00"), "inside_band"])
        self.assertGreater(r["coverage_80"], 0)
        self.assertLess(r["coverage_80"], 1)

    def test_check_refuses_before_24h_passed(self):
        """--check refuses before the forecast period has ended."""
        path = write_record(self.tmp)
        api, p = fake_api()
        with p, self.assertRaisesRegex(live.LiveError, r"Too early.*2026-11-14 12:00 UTC.*try again in 0.5 h"):
            live.check_forecast(path, now=pd.Timestamp("2026-11-14 11:30"))
        self.assertEqual(api.calls, [])

    def test_check_refuses_when_too_many_hours_missing(self):
        """--check refuses when too few hours were measured."""
        path = write_record(self.tmp)
        _, p = fake_api()
        with p, self.assertRaisesRegex(live.LiveError, r"Only 23 of the 24 .*missing: 11-14 03:00.*try again"):
            live.check_forecast(path, now=CHECK_NOW, min_hours=24)

    def test_check_refuses_when_sensor_has_no_data(self):
        """--check refuses when the sensors return nothing."""
        path = write_record(self.tmp, sensors=(9999,))
        _, p = fake_api()
        with p, self.assertRaisesRegex(live.LiveError, "None of the 1 sensor.*the 24 forecast hours"):
            live.check_forecast(path, now=CHECK_NOW)

    def test_check_bad_files(self):
        """Missing or malformed files give a clear error."""
        with self.assertRaisesRegex(live.LiveError, "File not found"):
            live.check_forecast(self.tmp / "nope.json", now=CHECK_NOW)
        bad = self.tmp / "bad.json"
        bad.write_text('{"forecast": []}')
        with self.assertRaisesRegex(live.LiveError, "not a forecast saved with"):
            live.check_forecast(bad, now=CHECK_NOW)

    def test_cli_save_then_check(self):
        """The command line saves, checks, and refuses a too-early check."""
        import contextlib
        import io
        _, p = fake_api()
        out = io.StringIO()
        with p, mock.patch.object(live, "LIVE_CHECKS", self.tmp), contextlib.redirect_stdout(out), \
                mock.patch("src.live._now", lambda now=None: FAKE_NOW):
            live.main(["Toronto", "--save"])
        saved = list(self.tmp.glob("toronto_*.json"))
        self.assertEqual(len(saved), 1)
        self.assertIn("py -m src.live --check", out.getvalue())
        out = io.StringIO()
        with p, contextlib.redirect_stdout(out), mock.patch("src.live._now", lambda now=None: CHECK_NOW):
            live.main(["--check", str(saved[0])])
        text = out.getvalue()
        for s in ("MAE of q50", "persistence MAE", "80% band coverage", "scored hours: 23 of 24", "missing"):
            self.assertIn(s, text)
        with p, mock.patch("src.live._now", lambda now=None: FAKE_NOW), \
                self.assertRaisesRegex(SystemExit, "Cannot check this forecast yet: Too early"):
            live.main(["--check", str(saved[0])])


class TestOnset(unittest.TestCase):
    """Onset warning rule."""
    def test_cautious_rule_on_q90(self):
        """Warns when q90 reaches a threshold that is not yet exceeded."""
        w = onset_warnings(20.0, [30, 40, 60], [35.5, 55.5], median=[25, 30, 36])
        self.assertTrue(w[0]["warning"] and "hour +2" in w[0]["status"] and "median too" in w[0]["status"])
        self.assertTrue(w[1]["warning"] and "median stays below" in w[1]["status"])
        self.assertFalse(onset_warnings(40.0, [60], [35.5])[0]["warning"])
        self.assertFalse(onset_warnings(10.0, [20], [35.5])[0]["warning"])


class TestDemoModel(unittest.TestCase):
    """The dashboard/live model is read from results/headline_decision_v1_1.txt + config.yaml demo."""
    def test_reads_v1_1_decision_and_demo_entry(self):
        self.assertEqual(live.DECISION_FILE.name, "headline_decision_v1_1.txt")
        variant, seeds = live.demo_model_spec()
        text = live.DECISION_FILE.read_text(encoding="utf-8")
        self.assertIn(f"headline model: {variant}  (3-seed ensemble, seeds 42 43 44) + shrinkage", text)
        self.assertEqual((variant, seeds), ("lstm_res_ws_dm-pressure-temperature-humidity", [42, 43, 44]))
        self.assertFalse(load_config()["demo"]["shrink"])

    def test_refuses_a_demo_model_that_is_not_the_headline_variant(self):
        cfg = {**load_config(), "demo": {"variant": "cnn_res_ws_dm-pressure-temperature-humidity", "seeds": [42]}}
        with self.assertRaisesRegex(live.LiveError, "not the unshrunk headline"):
            live.demo_model_spec(cfg)
        with self.assertRaisesRegex(live.LiveError, "demo.variant"):
            live.demo_model_spec({**cfg, "demo": {}})

    def test_headline_without_shrinkage_is_used_directly(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "decision.txt"
            f.write_text("  headline model: lstm_x  (3-seed ensemble, seeds 1 2 3)\n", encoding="utf-8")
            self.assertEqual(live.demo_model_spec({"demo": {}}, f), ("lstm_x", [1, 2, 3]))
        with self.assertRaisesRegex(live.LiveError, "not found"):
            live.demo_model_spec(decision_file=Path(d) / "missing.txt")

    def test_coverage_is_read_from_the_report_not_typed(self):
        cov = live.raw_coverage_on_test_cities()
        self.assertIsNotNone(cov, "results/FINAL_RESULTS_v1_1.md has no raw coverage for the LSTM row")
        self.assertIn(f"| LSTM | ", live.FINAL_RESULTS_FILE.read_text(encoding="utf-8"))
        self.assertEqual(round(100 * cov), 75)
        self.assertIsNone(live.raw_coverage_on_test_cities(ROOT / "does_not_exist.md"))


EXPECTED_MEANING = {
    "Good": "Air quality is satisfactory, and air pollution poses little or no risk.",
    "Moderate": "...there may be a risk for some people, particularly those who are unusually sensitive to air "
                "pollution.",
    "Unhealthy for Sensitive Groups": "Members of sensitive groups may experience health effects. The general public "
                                      "is less likely to be affected.",
    "Unhealthy": "...members of sensitive groups may experience more serious health effects.",
    "Very Unhealthy": "Health alert: The risk of health effects is increased for everyone.",
    "Hazardous": "Health warning of emergency conditions: everyone is more likely to be affected.",
}
EXPECTED_ADVICE = {
    "Good": [(None, ["It's a great day to be active outside."])],
    "Moderate": [("Unusually sensitive people", ["Consider making outdoor activities shorter and less intense."]),
                 ("Everyone else", ["It's a good day to be active outside."])],
    "Unhealthy for Sensitive Groups": [
        ("Sensitive groups", ["Make outdoor activities shorter and less intense.",
                              "It's OK to be active outdoors, but take more breaks."]),
        ("People with asthma", ["Follow your asthma action plan and keep quick relief medicine handy."]),
        ("People with heart disease", ["Symptoms such as palpitations, shortness of breath, or unusual fatigue may "
                                       "indicate a serious problem."])],
    "Unhealthy": [("Sensitive groups", ["Avoid long or intense outdoor activities.",
                                        "Consider rescheduling or moving activities indoors."]),
                  ("Everyone else", ["Reduce long or intense activities.",
                                     "Take more breaks during outdoor activities."])],
    "Very Unhealthy": [("Sensitive groups", ["Avoid all physical activity outdoors.",
                                             "Reschedule to a time when air quality is better or move activities "
                                             "indoors."]),
                       ("Everyone else", ["Avoid long or intense activities.",
                                          "Consider rescheduling or moving activities indoors."])],
    "Hazardous": [("Everyone", ["Avoid all physical activity outdoors."]),
                  ("Sensitive groups", ["Remain indoors and keep activity levels low.",
                                        "Follow tips for keeping particle levels low indoors."])],
}
EXPECTED_SENSITIVE = "Sensitive groups include people with heart or lung disease, older adults, children and teenagers"


class TestBandText(unittest.TestCase):
    """src/app/band_text.py: one entry per EPA band, exact quoted text, band choice identical to src/alerts.py."""
    def test_an_entry_for_every_band(self):
        from src.alerts import BANDS
        from src.app.band_text import BAND_STYLE, BAND_TEXT, band_key
        self.assertEqual([band_key(cat) for _, cat, _ in BANDS], list(BAND_TEXT))
        self.assertEqual(set(BAND_STYLE), set(BAND_TEXT))

    def test_every_string_is_the_exact_quoted_text(self):
        from src.app.band_text import BAND_TEXT, SOURCES
        self.assertEqual(set(BAND_TEXT), set(EXPECTED_MEANING))
        for band, entry in BAND_TEXT.items():
            self.assertEqual(set(entry), {"meaning", "advice", "sensitive_groups"}, band)
            self.assertEqual(entry["meaning"], EXPECTED_MEANING[band], band)
            self.assertEqual([(w, list(s)) for w, s in entry["advice"]], EXPECTED_ADVICE[band], band)
            self.assertEqual(entry["sensitive_groups"], EXPECTED_SENSITIVE, band)
        self.assertEqual([u for _, u in SOURCES], [
            "https://www.airnow.gov/aqi/aqi-basics/",
            "https://www.airnow.gov/sites/default/files/2023-03/air-quality-guide-for-particle-pollution_0.pdf",
            "https://www.epa.gov/system/files/documents/2024-02/pm-naaqs-air-quality-index-fact-sheet.pdf"])

    def test_band_for_a_peak_value_matches_alerts(self):
        from src.alerts import BANDS, categorize
        from src.app.band_text import band_of
        self.assertEqual([lim for lim, _, _ in BANDS][:-1], [9.0, 35.4, 55.4, 125.4, 225.4])   # limits unchanged
        expected = {0.0: "Good", 9.0: "Good", 9.05: "Moderate", 35.4: "Moderate", 35.5: "Unhealthy for Sensitive "
                    "Groups", 55.4: "Unhealthy for Sensitive Groups", 55.5: "Unhealthy", 125.4: "Unhealthy",
                    125.5: "Very Unhealthy", 225.4: "Very Unhealthy", 225.5: "Hazardous", 900.0: "Hazardous"}
        for v, band in expected.items():
            self.assertEqual(band_of(v), band, v)
            self.assertEqual(band_of(v).lower(), categorize(v)[0].lower(), v)
        for v in np.random.default_rng(0).uniform(0, 400, 500):
            self.assertEqual(band_of(v).lower(), categorize(v)[0].lower())


class TestDashboard(unittest.TestCase):
    """Runs src/app/dashboard.py headless with Streamlit's AppTest (still no network)."""

    def setUp(self):
        """Clear Streamlit's data cache between tests."""
        import streamlit as st
        st.cache_data.clear()

    def _app(self):
        from streamlit.testing.v1 import AppTest
        return AppTest.from_file(str(ROOT / "src" / "app" / "dashboard.py"), default_timeout=120)

    @staticmethod
    def _text(at):
        return " ".join(m.value for m in list(at.markdown) + list(at.caption) + list(at.info) + list(at.warning))

    def test_sample_mode_still_works_offline(self):
        """Sample mode works offline for every sample city, with the demo ensemble and all six sections."""
        _, p = fake_api(**{"http": requests.exceptions.ConnectionError("offline")})
        with p:
            at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("Forecast peak band:", self._text(at))
        cities = at.sidebar.selectbox[0].options
        self.assertGreaterEqual(len(cities), 2)
        at.sidebar.selectbox[0].set_value(cities[-1])
        with p:
            at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("Forecast peak band:", self._text(at))
        self.assertEqual([s.value for s in at.subheader], ["1. Next 24 hours", "2. Hour by hour"])
        self.assertEqual([e.label for e in at.expander], ["3. Who is affected", "4. What to do",
                                                          "5. How confident is this", "6. About this forecast"])
        self.assertEqual([t.label for t in at.toggle], ["Compare with persistence"])
        at.toggle[0].set_value(True)
        with p:
            at.run()
        self.assertFalse(at.exception, at.exception)

    def test_sample_mode_clips_at_zero(self):
        """Sample mode clips negative forecasts at 0 (headline band from the clipped median)."""
        with mock.patch("src.evaluate.predict", negative_predict):
            at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        onset = at.table[0].value
        self.assertGreaterEqual(float(onset["q50 max"].min()), 0.0)
        self.assertEqual(float(onset["q90 max"].max()), 40.0)
        self.assertIn("Forecast peak band: **Good**", self._text(at))

    def test_headline_band_is_the_band_of_the_peak_median(self):
        """The card shows the alerts.py band of max(q50), as text, with the quoted meaning and advice."""
        from src.alerts import categorize
        from src.app.band_text import BAND_TEXT, band_key

        def peaky(model, X, device, **kw):
            q50 = np.full(24, 20.0)
            q50[9] = 60.0                                   # peak 60 ug/m3 at hour +10 -> Unhealthy
            return np.stack([q50 * 0.8, q50, q50 * 1.3], -1)[None].astype("float32")
        with mock.patch("src.evaluate.predict", peaky):
            at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        band = band_key(categorize(60.0)[0])
        self.assertEqual(band, "Unhealthy")
        text = self._text(at)
        self.assertIn(f"Forecast peak band: **{band}**", text)
        self.assertIn("peak 60.0", text)
        self.assertIn("at hour +10", text)
        self.assertIn(BAND_TEXT[band]["meaning"], text)
        self.assertIn(BAND_TEXT[band]["sensitive_groups"], text)
        for _, sentences in BAND_TEXT[band]["advice"]:
            for s in sentences:
                self.assertIn(s, text)
        self.assertTrue(any("Onset warning at 55.5" in w.value for w in at.warning))

    def test_notes_and_coverage_from_the_report(self):
        """Section 5 coverage note (number read from FINAL_RESULTS_v1_1.md) and the section 6 notes."""
        at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        text = self._text(at)
        cov = live.raw_coverage_on_test_cities()
        self.assertIsNotNone(cov)
        self.assertIn(f"On the three test cities, the raw 80% band covered {100 * cov:.0f}% of observed values "
                      "(nominal 80%).", text)
        for s in ("This page shows the plain 3-seed LSTM ensemble; the pre-registered headline in the report adds "
                  "shrinkage toward persistence.",
                  "Hourly values are compared with the EPA PM2.5 AQI bands; the AQI is normally a 24-hour average",
                  "SDG 3 (Good Health and Well-being) | SDG 13 (Climate Action)", "Not medical advice",
                  "OpenAQ", "Open-Meteo", "PM2.5 only", "Almaty, Chicago or Houston",
                  "https://www.airnow.gov/aqi/aqi-basics/",
                  "https://www.airnow.gov/sites/default/files/2023-03/air-quality-guide-for-particle-pollution_0.pdf",
                  "https://www.epa.gov/system/files/documents/2024-02/pm-naaqs-air-quality-index-fact-sheet.pdf",
                  "The 2023 guide gives AQI ranges only; the µg/m³ limits come from the 2024 fact sheet.",
                  "Forecasts for the first hours are close to simply repeating the last measured value."):
            self.assertIn(s, text)

    def test_sample_mode_uses_cautious_rule_and_raw_band(self):
        """Sample mode uses alerts.onset_warnings (no 'WATCH'/median rule) and never applies calibration."""
        with mock.patch("src.evaluate.predict", negative_predict), \
                mock.patch("src.calibrate.apply_calibration", side_effect=AssertionError("calibration applied")):
            at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        onset = at.table[0].value
        now = float(onset["now (µg/m³)"].iloc[0])
        q90 = live.clip_quantiles(negative_predict(None, None, None)[0, :, 2])
        q50 = live.clip_quantiles(negative_predict(None, None, None)[0, :, 1])
        expected = [w["status"] for w in onset_warnings(now, q90, load_config()["alerts"]["onset_thresholds"],
                                                        median=q50)]
        self.assertEqual(list(onset["onset warning"]), expected)
        self.assertFalse(any("WATCH" in s or "balanced rule" in s for s in onset["onset warning"]))
        text = " ".join(m.value for m in list(at.caption) + list(at.markdown))
        self.assertIn("calibration did not transfer", text)
        self.assertIn("raw 90th percentile", text)

    def _upload(self, at):
        """Switch to Upload CSV and upload the Bangkok demo file (read-only use of data/sample)."""
        at.sidebar.radio[0].set_value("Upload CSV").run()
        data = (ROOT / "data" / "sample" / "bangkok.csv").read_bytes()
        at.sidebar.file_uploader[0].set_value(("mycity.csv", data, "text/csv"))
        return at.run()

    def test_upload_requires_coordinates(self):
        """An uploaded CSV gets no silent 0,0: empty lat/lon, a clear warning and no forecast."""
        at = self._upload(self._app().run())
        self.assertFalse(at.exception, at.exception)
        self.assertIsNone(at.sidebar.number_input(key="lat_None").value)
        self.assertIsNone(at.sidebar.number_input(key="lon_None").value)
        self.assertTrue(any("latitude and longitude" in w.value for w in at.warning))
        self.assertNotIn("Forecast peak band:", self._text(at))

    def test_upload_forecasts_after_coordinates_entered(self):
        """Once both coordinates are entered, the uploaded CSV is forecast as usual."""
        at = self._upload(self._app().run())
        at.sidebar.number_input(key="lat_None").set_value(13.76)
        at.sidebar.number_input(key="lon_None").set_value(100.50)
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertFalse(any("latitude and longitude" in w.value for w in at.warning))
        self.assertIn("Forecast peak band:", self._text(at))

    def test_live_mode_with_fake_api(self):
        """Live mode shows the pick list, forecast, notes and data quality."""
        api, p = fake_api()
        with p, mock.patch("src.live._now", lambda now=None: FAKE_NOW):
            at = self._app().run()
            at.sidebar.radio[0].set_value("Live: type a city").run()
            at.text_input(key="live_query").input("Toronto")
            at.button(key="live_search").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.selectbox(key="live_pick").options), 3)
        text = " ".join(m.value for m in list(at.markdown) + list(at.caption) + list(at.info))
        self.assertIn("Unseen city, not formally evaluated", text)
        self.assertIn("calibration did not transfer", text)
        self.assertIn("training used ERA5", text)
        self.assertIn("3.6 km", text)
        self.assertIn("hours interpolated in the window: **2**", text)
        self.assertIn("Forecast peak band:", self._text(at))
        self.assertIn(live.NOTE_MODEL, self._text(at))

    def test_live_mode_offline_shows_clear_message(self):
        """Live mode offline shows a clear error, no crash."""
        _, p = fake_api(**{"http": requests.exceptions.ConnectionError("offline")})
        with p:
            at = self._app().run()
            at.sidebar.radio[0].set_value("Live: type a city").run()
            at.text_input(key="live_query").input("Toronto")
            at.button(key="live_search").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("Could not reach" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()

"""Checks of the alert rules and of the API, with the real models and data.

Run from the repository root: python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.api import app  # noqa: E402
from alerts import confidence, in_ten, level_of, limit_alerts  # noqa: E402
from service import get_service  # noqa: E402


class TestAlertRules(unittest.TestCase):
    def sent(self, letters):
        names = {"g": "green", "o": "orange", "r": "red"}
        h = pd.DataFrame({"date": pd.date_range("2024-01-04", periods=len(letters), freq="7D"),
                          "level": [names[c] for c in letters]})
        out = limit_alerts(h)
        return [(i, r) for i, r in enumerate(out["reason"]) if r]

    def test_levels(self):
        self.assertEqual([level_of(r) for r in (0.29, 0.3, 0.59, 0.6)], ["green", "orange", "orange", "red"])

    def test_one_alert_per_episode(self):
        self.assertEqual(self.sent("gooogog"), [(1, "new")])

    def test_worse_level_is_sent_at_once(self):
        self.assertEqual(self.sent("orroo"), [(0, "new"), (1, "worse")])

    def test_reminder_after_eight_weeks(self):
        self.assertEqual(self.sent("r" * 17), [(0, "new"), (8, "reminder"), (16, "reminder")])

    def test_new_episode_after_three_green_weeks(self):
        self.assertEqual(self.sent("rgggr"), [(0, "new"), (4, "new")])
        self.assertEqual(self.sent("rggr"), [(0, "new")])

    def test_words(self):
        self.assertEqual(in_ten(0.62), "about 6 in 10")
        self.assertEqual(confidence("red", {"a": 0.9, "b": 0.7, "c": 0.1})["confidence"], "medium")


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def get(self, url, code=200):
        r = self.client.get(url)
        self.assertEqual(r.status_code, code, r.text[:300])
        return r.json()

    def test_every_model_answers_for_every_parcel(self):
        for model in self.get("/health")["models"]:
            rows = self.get(f"/predictions?model={model}")
            self.assertEqual(len(rows), 24)
            self.assertTrue(all(0 <= r["risk"] <= 1 for r in rows))

    def test_map_matches_predictions(self):
        risks = {r["parcel_id"]: r["risk"] for r in self.get("/predictions?week=2024-06-15")}
        features = self.get("/parcels?week=2024-06-15")["features"]
        self.assertEqual({f["properties"]["parcel_id"]: f["properties"]["risk"] for f in features}, risks)

    def test_last_week_is_a_real_forecast(self):
        self.assertIsNone(self.get("/parcels/1")["outcome"])
        self.assertIsNotNone(self.get("/parcels/1?week=2024-06-15")["outcome"])

    def test_history_stops_at_the_chosen_week(self):
        h = self.get("/parcels/3/history?week=2024-06-15&weeks_back=10")
        self.assertEqual(len(h["series"]), 10)
        self.assertLessEqual(max(p["date"] for p in h["series"] + h["risk"]), "2024-06-15")

    def test_alerts_are_fewer_than_warnings(self):
        log = self.get("/alerts")
        self.assertEqual(log["alerts_sent"], sum(e["sent"] for e in log["entries"]))
        self.assertLess(log["alerts_sent"], log["weekly_warnings"])

    def test_bad_requests(self):
        self.get("/parcels/99", 404)
        self.get("/predictions?week=2019-01-01", 404)
        self.get("/predictions?model=nope", 422)

    def test_app_features_are_the_training_features(self):
        trained = pd.read_parquet(ROOT / "data/processed/features.parquet")
        live = trained[["parcel_id", "date"]].merge(get_service().features, on=["parcel_id", "date"])
        self.assertEqual(len(live), len(trained))
        cols = [c for c in trained if c in live and c not in ("parcel_id", "date", "y", "split")]
        np.testing.assert_allclose(live[cols], trained[cols], rtol=1e-9, atol=1e-9)

    def test_seasons_are_full_years_with_a_share_of_stress(self):
        seasons = self.client.get("/seasons").json()
        self.assertEqual(seasons[0]["season"], "2017/18")
        self.assertEqual(len(seasons), 8)
        self.assertTrue(all(0 <= s["stress_share"] <= 1 and s["rain_mm"] > 0 for s in seasons))

    def test_risk_matches_observed_frequency_on_test_seasons(self):
        d = get_service().predictions["logreg"]
        d = d[(d["split"] == "test") & ~d["stressed_now"]]
        self.assertAlmostEqual(d["risk"].mean(), d["y"].mean(), delta=0.1)


if __name__ == "__main__":
    unittest.main()

"""Quick checks of the pipeline code (a few seconds, no download, no full training).

Run from the repository root: python -m unittest discover -s tests
"""
import sys
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src/features", "src/models/baselines", "src/models/DL_models", "validation"):
    sys.path.insert(0, str(ROOT / folder))

from common import K, add_persistence, purge_end  # noqa: E402
from leadtime import lead_times  # noqa: E402
from neighbors import build_neighbors, load_parcels  # noqa: E402
from spatial_split import assert_no_leak, make_blocks, spatial_folds  # noqa: E402

try:
    import torch
    import DL_lib
    import run_DL
except (ImportError, OSError):      # not installed, or blocked by the system
    torch = None

FEATURES = ROOT / "data/processed/features.parquet"


class TestZonalStats(unittest.TestCase):
    def test_means_and_cloudy_dates(self):
        import xarray as xr
        from zonal_stats import zonal_means

        x, y = np.arange(10, 200, 20.0), np.arange(190, 0, -20.0)
        shape = (2, len(y), len(x))
        red, nir, swir = np.full(shape, 0.1), np.full(shape, 0.5), np.full(shape, 0.3)
        red[1, :5, :] = np.nan      # second date: clouds over the northern half
        ds = xr.Dataset({b: (("time", "y", "x"), v) for b, v in (("B04", red), ("B08", nir), ("B11", swir))},
                        coords={"time": pd.to_datetime(["2024-01-01", "2024-01-06"]), "y": y, "x": x})
        parcels = gpd.GeoDataFrame({"parcel_id": ["north", "south"]}, crs=32629,
                                   geometry=[box(0, 100, 100, 200), box(100, 0, 200, 100)])
        out = zonal_means(ds, parcels)
        self.assertEqual(out["parcel_id"].tolist(), ["north", "south", "south"])
        np.testing.assert_allclose(out["NDVI"], 0.4 / 0.6)
        np.testing.assert_allclose(out["NDMI"], 0.2 / 0.8)


class TestBaselineHelpers(unittest.TestCase):
    def test_purge_is_in_weeks(self):
        d = pd.DataFrame({"date": pd.date_range("2022-01-06", periods=10, freq="7D")})
        self.assertEqual(len(purge_end(d)), 10 - K)

    def test_persistence_uses_the_past_only(self):
        d = pd.DataFrame({"parcel_id": 1, "date": pd.date_range("2022-01-06", periods=6, freq="7D"),
                          "y": [1, 0, 0, 1, 1, 1]})
        self.assertEqual(add_persistence(d)["y_now"].tolist(), [1, 0, 0])


class TestSpatialSplit(unittest.TestCase):
    def test_no_neighbors_across_folds(self):
        parcels = load_parcels(ROOT / "data/parcels/parcels.parquet")
        self.assertEqual(set(parcels["parcel_id"]),
                         set(pd.read_parquet(FEATURES)["parcel_id"].astype(str)))
        blocks = make_blocks(parcels, n_blocks=5)
        for distance in (500, 1000):
            nb = build_neighbors(parcels, distance)
            tested = []
            for train, test in spatial_folds(blocks, nb):
                assert_no_leak(train, test, nb)
                self.assertFalse(set(train) & set(test))
                tested += test
            self.assertEqual(sorted(tested), sorted(parcels["parcel_id"]))


class TestLeadTime(unittest.TestCase):
    def setUp(self):
        n = 10
        self.meta = pd.DataFrame({"parcel_id": "1", "onset_row": 1,
                                  "date": pd.date_range("2024-01-04", periods=n, freq="7D")})
        self.y = np.array([0, 1, 1, 0, 0, 0, 0, 1, 1, 1])

    def leads(self, alarms, lookback):
        prob = np.zeros(len(self.y))
        prob[alarms] = 1.0
        return lead_times(self.meta, self.y, prob, 0.5, lookback=lookback)[0]["lead_weeks"].tolist()

    def test_lookback_zero_is_capped_at_the_horizon(self):
        self.assertEqual(self.leads([1, 5, 8], 0), [3.0, 2.0])

    def test_lookback_counts_earlier_alarms(self):
        self.assertEqual(self.leads([1, 5, 8], 4), [3.0, 5.0])

    def test_lookback_ignores_the_previous_episode(self):
        lead = self.leads([2], 6)          # only alarm: inside the first episode
        self.assertEqual(lead[0], 2.0)
        self.assertTrue(np.isnan(lead[1]))


@unittest.skipIf(torch is None, "PyTorch is not available")
class TestDeepLearning(unittest.TestCase):
    def test_train_save_and_reload(self):
        df = pd.read_parquet(FEATURES)
        df = df[df["parcel_id"].isin(sorted(df["parcel_id"].unique())[:6])]
        loaders, metas, pos_weight, scaler = DL_lib.build_loaders(df, T=16)
        self.assertEqual(len(scaler["mean"]), len(DL_lib.FEATS))
        for name in ("gru", "cnn"):
            kwargs, lr = DL_lib.load_config(name)
            DL_lib.set_seed(0)
            model = DL_lib.make_model(name, len(DL_lib.FEATS), **kwargs)
            best = DL_lib.fit(model, loaders, metas, pos_weight, lr=lr, max_epochs=1, verbose=False)
            self.assertEqual(len(model.history), 1)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.pt"
                torch.save({"name": name, "state_dict": model.state_dict(), "model_kwargs": kwargs,
                            "features": DL_lib.FEATS, "scaler": scaler,
                            "val_PR_AUC_onset": float(best)}, path)
                reloaded, _ = run_DL.load_model(path)
            np.testing.assert_allclose(DL_lib.predict(reloaded, loaders["test"]),
                                       DL_lib.predict(model, loaders["test"]), rtol=1e-5)


if __name__ == "__main__":
    unittest.main()

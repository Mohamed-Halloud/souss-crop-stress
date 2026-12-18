"""Data and models behind the API: loads everything once, then answers for any week, parcel and model.

Predictions are computed from the saved models of phases 4 and 5 (models/*.joblib, models/deep/*.pt),
on the weekly table data/processed/timeseries.parquet. That table goes 3 weeks further than the labeled
one, so the last weeks are real forecasts whose outcome is not known yet.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
for folder in ("app", "src/features", "src/models/baselines", "src/models/DL_models"):
    sys.path.insert(0, str(ROOT / folder))

from alerts import confidence, describe, level_of, limit_alerts  # noqa: E402
from common import NON_FEATURES, purge_end  # noqa: E402
from make_features import build_features  # noqa: E402

try:
    import torch
    from DL_lib import make_windows
    from run_DL import load_model
except (ImportError, OSError) as error:     # PyTorch missing or blocked: the tabular models still work
    torch = None
    print(f"WARNING: PyTorch is not available, GRU and CNN are disabled ({error})")

HORIZON_WEEKS = 3
FIRST_WEEK = "2024-01-01"     # only weeks the models never saw (train 2017-2022, val 2023)
MODEL_NAMES = {"cnn": "1D CNN", "gru": "GRU", "logreg": "Logistic regression",
               "rf": "Random forest", "hgb": "Gradient boosting"}
KEY = ["parcel_id", "date"]


def _weekly_table():
    """Weekly table with the normal NDMI (clim, sigma) of make_label.py, for all weeks."""
    ts = pd.read_parquet(ROOT / "data/processed/timeseries.parquet")
    labeled = pd.read_parquet(ROOT / "data/processed/labeled.parquet")
    ts["woy"] = ts["date"].dt.isocalendar().week.astype(int).clip(upper=52)
    normal = labeled.groupby(["parcel_id", "woy"], as_index=False)[["clim", "sigma"]].first()
    ts = ts.merge(normal, on=["parcel_id", "woy"], how="left")
    ts = ts.merge(labeled[KEY + ["y", "split"]], on=KEY, how="left")
    # normal NDVI of the training years, for the charts
    train = ts[ts["split"] == "train"]
    ndvi = train.groupby(["parcel_id", "woy"])["NDVI_s"].agg(["mean", "std"]).reset_index()
    ndvi.columns = ["parcel_id", "woy", "ndvi_normal", "ndvi_std"]
    ts = ts.merge(ndvi, on=["parcel_id", "woy"], how="left")
    return ts.sort_values(KEY).reset_index(drop=True)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class StressService:
    def __init__(self):
        self.weekly = _weekly_table()
        self.features = build_features(self.weekly)
        self.features["stressed_now"] = self.features["z_raw"] < -1.0
        self.features[["y", "split"]] = self.weekly[["y", "split"]]
        self.features = self.features.dropna(subset=[c for c in self.features if c not in ("y", "split")])
        self.geojson = json.loads((ROOT / "data/parcels/parcels.json").read_text(encoding="utf-8"))
        self.info = {int(f["properties"]["parcel_id"]): f["properties"] for f in self.geojson["features"]}
        self.predictions = {}
        for name, raw in self._raw_scores().items():
            self.predictions[name] = self._calibrate(raw)
        self.default_model = "cnn" if "cnn" in self.predictions else "logreg"
        main = self.predictions[self.default_model]
        self.weeks = sorted(main.loc[main["date"] >= FIRST_WEEK, "date"].unique())

    # ---------------- model scores ----------------
    def _raw_scores(self):
        """One table (parcel_id, date, score, spread) per model."""
        out = {}
        f = self.features
        if torch is not None:
            windows = f.assign(onset_row=1, y=f["y"].fillna(0))     # y is not used for predicting
            for name in ("cnn", "gru"):
                members = []
                for path in sorted((ROOT / "models/deep").glob(f"{name}_T*_seed*.pt")):
                    model, ckpt = load_model(path)
                    X, _, meta = make_windows(windows, T=ckpt["T"], feats=ckpt["features"])
                    scaler = ckpt["scaler"]
                    X = (X - np.array(scaler["mean"])) / np.array(scaler["std"])
                    with torch.no_grad():
                        logits = model(torch.from_numpy(X.astype(np.float32)))
                    members.append(torch.sigmoid(logits).numpy())
                if members:
                    out[name] = meta[KEY].assign(score=np.mean(members, axis=0))
        feats = [c for c in f.columns if c not in NON_FEATURES + ("stressed_now",)]
        for name in ("logreg", "rf", "hgb"):
            path = ROOT / f"models/{name}.joblib"
            if path.exists():
                out[name] = f[KEY].assign(score=joblib.load(path).predict_proba(f[feats])[:, 1])
        return out

    def _calibrate(self, raw):
        """Turn scores into risks that can be read as frequencies.

        The models are trained with class weights, so their raw scores are too high to be read as
        probabilities. A logistic curve fitted on 2023 (never used for training) corrects this.
        """
        d = raw.merge(self.features[KEY + ["stressed_now", "y", "split"]], on=KEY)
        X = np.c_[_logit(d["score"]), d["stressed_now"].astype(float)]
        val = purge_end(d[d["split"] == "val"]).index
        curve = LogisticRegression().fit(X[val], d.loc[val, "y"].astype(int))
        d["risk"] = curve.predict_proba(X)[:, 1]
        return d

    # ---------------- answers for the API ----------------
    def snap_week(self, week=None):
        """Latest available week on or before the requested day (the newest one by default)."""
        if week is None:
            return self.weeks[-1]
        earlier = [w for w in self.weeks if w <= pd.Timestamp(week)]
        if not earlier:
            raise ValueError(f"No prediction before {self.weeks[0].date()}")
        return earlier[-1]

    def at_week(self, week, model):
        d = self.predictions[model]
        return d[d["date"] == week].set_index("parcel_id")

    def parcel_status(self, parcel_id, week, model):
        row = self.at_week(week, model).loc[parcel_id]
        risks = {name: round(float(self.at_week(week, name).loc[parcel_id, "risk"]), 3)
                 for name in self.predictions}
        words = describe(row["risk"], row["stressed_now"])
        return {
            "parcel_id": parcel_id,
            "crop": self.info[parcel_id]["crop"],
            "area_ha": self.info[parcel_id]["area_ha"],
            "week": week.date(),
            "model": model,
            "risk": round(float(row["risk"]), 3),
            "stressed_now": bool(row["stressed_now"]),
            **words,
            **confidence(words["level"], risks),
            "model_risks": risks,
            # what really happened in the next 3 weeks, None while it is not known
            "outcome": None if pd.isna(row["y"]) else bool(row["y"]),
        }

    def all_status(self, week, model):
        return [self.parcel_status(pid, week, model) for pid in sorted(self.info)]

    def series(self, parcel_id, week, weeks_back):
        d = self.weekly[(self.weekly["parcel_id"] == parcel_id) & (self.weekly["date"] <= week)]
        d = d.tail(weeks_back)
        out = pd.DataFrame({
            "date": d["date"].dt.date,
            "ndvi": d["NDVI"], "ndvi_normal": d["ndvi_normal"],
            "ndmi": d["NDMI"], "ndmi_normal": d["clim"], "ndmi_stress_line": d["clim"] - d["sigma"],
            "rain_mm": d["precip_mm_7d"],
        }).round(4)
        return out.astype(object).where(out.notna(), None).to_dict("records")

    def risk_history(self, parcel_id, week, model):
        d = self.predictions[model]
        d = d[(d["parcel_id"] == parcel_id) & (d["date"] >= FIRST_WEEK) & (d["date"] <= week)]
        return [{"date": t.date(), "risk": round(float(r), 3), "level": level_of(r)}
                for t, r in zip(d["date"], d["risk"])]

    def alert_log(self, week, model, weeks_back):
        """Weekly level of every parcel in the last weeks, with the alerts that were really sent."""
        d = self.predictions[model]
        d = d[(d["date"] >= FIRST_WEEK) & (d["date"] <= week)].sort_values(KEY)
        d = d.assign(level=d["risk"].map(level_of))
        d = pd.concat([limit_alerts(g) for _, g in d.groupby("parcel_id")])
        return d[d["date"] > week - pd.Timedelta(weeks=weeks_back)]

    def seasons(self):
        """Rain and share of parcel-weeks in stress for each full season (September to August)."""
        d = self.weekly.dropna(subset=["split"]).copy()
        start = (d["date"] - pd.DateOffset(months=8)).dt.year     # Sept 2020 to Aug 2021 -> 2020
        d["stress"] = d["NDMI_s"] < d["clim"] - d["sigma"]
        rain = d.drop_duplicates("date").groupby(start)["precip_mm_7d"].agg(["sum", "size"])
        stress = d.groupby(start)["stress"].mean()
        return [{"season": f"{y}/{(y + 1) % 100:02d}", "rain_mm": round(float(rain.loc[y, "sum"])),
                 "stress_share": round(float(stress[y]), 3)} for y in rain.index if rain.loc[y, "size"] >= 51]

    def level_check(self, model):
        """What happened after each level on 2024-2025, for parcels that were not in stress yet."""
        d = self.predictions[model]
        d = d[(d["split"] == "test") & ~d["stressed_now"]]
        g = d.groupby(d["risk"].map(level_of))["y"].agg(["size", "mean"])
        return [{"level": level, "cases": int(g.loc[level, "size"]),
                 "stress_followed": round(float(g.loc[level, "mean"]), 3)}
                for level in ("green", "orange", "red") if level in g.index]


@lru_cache(maxsize=1)
def get_service():
    return StressService()

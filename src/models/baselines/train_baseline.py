"""Phase 4 baselines on the temporal split (train 2017-2022, val 2023, test 2024-2025).

Baselines:
  persistence        stress observed now -> stress in the next K weeks
  ndvi_threshold     simple NDVI rule: low NDVI anomaly (parcel / week-of-year normal) = stress
  ndmi_anomaly_rule  low raw NDMI anomaly (z_raw) = stress
  logreg, rf, hgb    trained on the window features of features.parquet (lags, diffs, 4-week stats)

Every threshold is chosen on val (max F1); all models are scored on exactly the same rows.
Run from the repository root: python src/models/baselines/train_baseline.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import NON_FEATURES, add_ndvi_anomaly, add_persistence, purge_end

SEED = 0

df = pd.read_parquet("data/processed/features.parquet")
df = add_persistence(df)
df = add_ndvi_anomaly(df, fit_mask=(df["split"] == "train").to_numpy())

FEATS = [c for c in df.columns if c not in NON_FEATURES]
# The last K weeks of train and val are purged (their targets fall in the next period),
# exactly as in the deep-learning and validation code.
tr = purge_end(df[df["split"] == "train"])
va = purge_end(df[df["split"] == "val"])
te = df[df["split"] == "test"]

models = {
    "logreg": make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, class_weight="balanced")),
    "rf": RandomForestClassifier(n_estimators=300, max_depth=7, min_samples_leaf=10,
                                 class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
    "hgb": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          class_weight="balanced", random_state=SEED),
}
for m in models.values():
    m.fit(tr[FEATS], tr["y"])


def scores(name, d):
    if name == "persistence":          # stress now -> stress at t+K
        return d["y_now"].to_numpy(dtype=float)
    if name == "ndvi_threshold":       # lower NDVI anomaly = higher stress score
        return -d["ndvi_z"].to_numpy()
    if name == "ndmi_anomaly_rule":    # lower raw NDMI anomaly = higher stress score
        return -d["z_raw"].to_numpy()
    return models[name].predict_proba(d[FEATS])[:, 1]


def best_threshold(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0.05, 0.95, 91)))
    return max(cands, key=lambda t: f1_score(y, s >= t, zero_division=0))


BASELINES = ["persistence", "ndvi_threshold", "ndmi_anomaly_rule", "logreg", "rf", "hgb"]

if __name__ == "__main__":
    rows = []
    for name in BASELINES:
        # every threshold is chosen on val only (persistence is binary, so 0.5)
        thr = 0.5 if name == "persistence" else best_threshold(va["y"], scores(name, va))
        for split_name, d in (("val", va), ("test", te)):
            for subset, dd in (("all", d), ("onset", d[d["onset_row"] == 1])):
                y, s = dd["y"].to_numpy(), scores(name, dd)
                if len(np.unique(y)) < 2:
                    continue
                pred = s >= thr
                rows.append({
                    "model": name, "split": split_name, "rows": subset,
                    "n": len(y), "positives": int(y.sum()), "base_rate": round(y.mean(), 3),
                    "PR_AUC": round(average_precision_score(y, s), 3),
                    "ROC_AUC": round(roc_auc_score(y, s), 3),
                    "precision": round(precision_score(y, pred, zero_division=0), 3),
                    "recall": round(recall_score(y, pred, zero_division=0), 3),
                })

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))

    Path("models").mkdir(exist_ok=True)
    for name, m in models.items():
        joblib.dump(m, f"models/{name}.joblib")
    res.to_csv("models/baseline_results.csv", index=False)

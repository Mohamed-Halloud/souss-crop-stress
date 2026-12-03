import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/features.parquet")
FEATS = [c for c in df.columns if c not in ("parcel_id", "date", "y", "split", "onset_row")]
tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))

models = {
    "logreg": make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, class_weight="balanced")),
    "hgb": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          class_weight="balanced", random_state=0),
}
for m in models.values():
    m.fit(tr[FEATS], tr["y"])

# scores: persistence baseline = "the current anomaly is the stress score"
def scores(name, d):
    if name == "persistence":
        return -d["z_raw"].to_numpy()
    return models[name].predict_proba(d[FEATS])[:, 1]

def best_threshold(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0.05, 0.95, 91)))
    return max(cands, key=lambda t: f1_score(y, s >= t, zero_division=0))

rows = []
for name in ["persistence", "logreg", "hgb"]:
    thr = 1.0 if name == "persistence" else best_threshold(va["y"], scores(name, va))
    for split_name, d in (("val", va), ("test", te)):
        for subset, dd in (("all", d), ("onset", d[d["onset_row"] == 1])):
            y, s = dd["y"].to_numpy(), scores(name, dd)
            if len(np.unique(y)) < 2:
                continue
            pred = s >= thr
            rows.append({
                "model": name, "split": split_name, "rows": subset, "n": len(y),
                "base_rate": round(y.mean(), 3),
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

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/features.parquet")
df["year"] = df["date"].dt.year
FEATS = [c for c in df.columns
         if c not in ("parcel_id", "date", "y", "split", "onset_row", "year")]

def make(name):
    if name == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          class_weight="balanced", random_state=0)

def recall_top(y, s, frac=0.2):
    k = max(1, int(len(y) * frac))
    return y[np.argsort(-s)[:k]].sum() / max(1, y.sum())

rows = []
for year in (2023, 2024, 2025):
    tr = df[df["year"] < year]
    te = df[(df["year"] == year) & (df["onset_row"] == 1)]
    y = te["y"].to_numpy()
    if len(np.unique(y)) < 2:
        continue
    scores = {"persistence": -te["z_raw"].to_numpy()}
    for name in ("logreg", "hgb"):
        m = make(name).fit(tr[FEATS], tr["y"])
        scores[name] = m.predict_proba(te[FEATS])[:, 1]
    for name, s in scores.items():
        rows.append({"year": year, "model": name, "n": len(y), "pos": int(y.sum()),
                     "base": round(y.mean(), 3),
                     "PR_AUC": round(average_precision_score(y, s), 3),
                     "ROC_AUC": round(roc_auc_score(y, s), 3),
                     "recall_top20": round(recall_top(y, s), 3)})

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
print("\nMean over years:")
print(res.groupby("model")[["PR_AUC", "ROC_AUC", "recall_top20"]].mean().round(3))
res.to_csv("models/expanding_results.csv", index=False)

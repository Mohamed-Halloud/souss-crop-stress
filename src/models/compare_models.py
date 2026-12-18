"""Phase 5 deliverable: comparison table and curves, baselines vs GRU vs 1D CNN.

Same test rows for every model: test period 2024-2025, onset rows (not stressed now), temporal split.
Needs the outputs of train_baseline.py (models/*.joblib) and run_DL.py (models/deep/*.pt).

Outputs:
  reports/model_comparison.md / .csv
  reports/figures/pr_roc_test_onset.png    PR and ROC curves
  reports/figures/training_curves.png      train loss and val PR-AUC per epoch (GRU and CNN)

Run from the repository root: python src/models/compare_models.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (average_precision_score, precision_recall_curve,  # noqa: E402
                             roc_auc_score, roc_curve)

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "baselines"), str(HERE / "DL_models")]
from common import NON_FEATURES, add_ndvi_anomaly, add_persistence  # noqa: E402
from DL_lib import build_loaders, predict  # noqa: E402
from run_DL import load_model  # noqa: E402

DEEP = Path("models/deep")
FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)
KEY = ["parcel_id", "date"]

df = pd.read_parquet("data/processed/features.parquet")

# ---------- baselines (same rows and features as train_baseline.py) ----------
b = add_persistence(df)
b = add_ndvi_anomaly(b, fit_mask=(b["split"] == "train").to_numpy())
feats = [c for c in b.columns if c not in NON_FEATURES]
te = b[(b["split"] == "test") & (b["onset_row"] == 1)].copy()
scores = {
    "persistence": te["y_now"].to_numpy(dtype=float),
    "ndvi_threshold": -te["ndvi_z"].to_numpy(),
    "ndmi_anomaly_rule": -te["z_raw"].to_numpy(),
}
for name in ("logreg", "rf", "hgb"):
    scores[name] = joblib.load(f"models/{name}.joblib").predict_proba(te[feats])[:, 1]
table = te[KEY + ["y"]].assign(**{f"p_{k}": v for k, v in scores.items()})

# ---------- deep models: one prediction per saved seed ----------
deep_seeds = {}
for path in sorted(DEEP.glob("*_seed*.pt")):
    model, ckpt = load_model(path)
    loaders, metas, _, _ = build_loaders(df, T=ckpt["T"], K=ckpt["K"], seed=ckpt["seed"])
    p = predict(model, loaders["test"])
    m = metas["test"].assign(p=p)
    m = m[m["onset_row"] == 1][KEY + ["p"]].rename(columns={"p": f"p_{path.stem}"})
    table = table.merge(m, on=KEY, how="inner")
    deep_seeds.setdefault(ckpt["name"], []).append(f"p_{path.stem}")
if not deep_seeds:
    sys.exit("ERROR: no models/deep/*.pt found. Run src/models/DL_models/run_DL.py first.")

y = table["y"].to_numpy()
rows = []
for name in scores:
    s = table[f"p_{name}"].to_numpy()
    rows.append({"model": name, "PR_AUC": average_precision_score(y, s),
                 "ROC_AUC": roc_auc_score(y, s), "PR_AUC_seed_std": np.nan})
for name, cols in deep_seeds.items():
    pr = [average_precision_score(y, table[c]) for c in cols]
    roc = [roc_auc_score(y, table[c]) for c in cols]
    rows.append({"model": name.upper(), "PR_AUC": np.mean(pr), "ROC_AUC": np.mean(roc),
                 "PR_AUC_seed_std": np.std(pr)})
res = pd.DataFrame(rows).sort_values("PR_AUC", ascending=False).round(3)
res.insert(1, "n_rows", len(y))
res.insert(2, "base_rate", round(float(y.mean()), 3))
res.to_csv("reports/model_comparison.csv", index=False)

# ---------- curves ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
curves = {k: table[f"p_{k}"] for k in scores}
for name, cols in deep_seeds.items():
    curves[name.upper()] = table[cols].mean(axis=1)    # mean probability of the seeds
for name, s in curves.items():
    style = "-" if name in ("GRU", "CNN") else "--"
    prec, rec, _ = precision_recall_curve(y, s)
    ax[0].plot(rec, prec, style, label=f"{name} ({average_precision_score(y, s):.2f})")
    fpr, tpr, _ = roc_curve(y, s)
    ax[1].plot(fpr, tpr, style, label=f"{name} ({roc_auc_score(y, s):.2f})")
ax[0].axhline(y.mean(), color="grey", lw=0.8, ls=":", label=f"base rate ({y.mean():.2f})")
ax[1].plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall, test 2024-2025, onset rows")
ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test 2024-2025, onset rows")
for a in ax:
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "pr_roc_test_onset.png", dpi=130)

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for path in sorted(DEEP.glob("*_history.csv")):
    h = pd.read_csv(path)
    ax[0].plot(h["epoch"], h["train_loss"], label=path.stem.replace("_history", ""))
    ax[1].plot(h["epoch"], h["val_PR_AUC_onset"], label=path.stem.replace("_history", ""))
ax[0].set(xlabel="epoch", ylabel="weighted BCE loss", title="Training loss")
ax[1].set(xlabel="epoch", ylabel="PR-AUC (onset rows)", title="Validation 2023 PR-AUC (early stopping)")
for a in ax:
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "training_curves.png", dpi=130)


def md(d):
    head = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "---|" * len(d.columns)
    return "\n".join([head, sep] + ["| " + " | ".join("n/a" if pd.isna(v) else str(v) for v in r) + " |"
                                   for r in d.itertuples(index=False)])


out = ["# Model comparison (Phase 5)", "",
       "Generated by `src/models/compare_models.py`. Temporal split: train 2017-2022, val 2023, "
       "test 2024-2025, all parcels. Every model is scored on exactly the same test rows "
       "(onset rows: parcels not in stress at time t). Deep models: mean over 3 seeds "
       "(`PR_AUC_seed_std` = spread over seeds). Thresholds and model choices use val only.", "",
       md(res), "",
       "![PR and ROC curves](figures/pr_roc_test_onset.png)", "",
       "![Training curves](figures/training_curves.png)", "",
       "These are temporal-split numbers. The final, strict numbers (unseen parcels and unseen season) "
       "are in `reports/validation_report.md`."]
Path("reports/model_comparison.md").write_text("\n".join(out), encoding="utf-8")
print(res.to_string(index=False))

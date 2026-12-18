"""Phase 5 tuning: hidden size and learning rate for the GRU and the 1D CNN (validation 2023 only).

The window length T was tuned before (T = 8, 12, 16, 24, 30; notes.md section 4, models/dl_T*_results.csv)
and is fixed here at T = 16. The test set is never used.

Rule: the default setting is kept unless another one beats its mean val PR-AUC by more than MARGIN.
Smaller gaps are within the seed spread (about 0.01 to 0.03) and count as ties.

Outputs:
  models/deep/tuning_results.csv   one row per model, size, lr and seed
  models/deep/best_config.json     chosen settings, read by run_DL.py and by the validation module
Run from the repository root: python src/models/DL_models/tune_DL.py
"""
import json
from pathlib import Path

import pandas as pd

from DL_lib import CONFIG_PATH, DEFAULT_CONFIG, build_loaders, fit, make_model, set_seed

T = 16
SEEDS = (0, 1, 2)
MARGIN = 0.03
LRS = (1e-3, 3e-3)
SIZES = {
    "gru": [{"hidden": h} for h in (16, 32, 64)],
    "cnn": [{"channels": c} for c in ([16, 32], [32, 64], [64, 128])],
}
OUT = Path("models/deep")

df = pd.read_parquet("data/processed/features.parquet")
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for name, grid in SIZES.items():
    for kw in grid:
        for lr in LRS:
            for seed in SEEDS:
                set_seed(seed)
                loaders, metas, pos_weight, _ = build_loaders(df, T=T, seed=seed)
                n_features = next(iter(loaders["train"]))[0].shape[2]
                model = make_model(name, n_features, **kw)
                best = fit(model, loaders, metas, pos_weight, lr=lr, verbose=False)
                rows.append({"model": name, "config": json.dumps(kw), "lr": lr, "seed": seed,
                             "epochs": len(model.history), "val_PR_AUC_onset": best})
                print(rows[-1])

res = pd.DataFrame(rows)
res.to_csv(OUT / "tuning_results.csv", index=False)
summary = (res.groupby(["model", "config", "lr"])["val_PR_AUC_onset"]
              .agg(["mean", "std"]).sort_values(["model", "mean"], ascending=[True, False]))
print("\nVal PR-AUC (onset rows), mean and std over seeds:\n", summary.round(3).to_string())

best_config = {}
for name in SIZES:
    means = summary.loc[name, "mean"]
    default = DEFAULT_CONFIG[name]
    reference = means[(json.dumps(default["model_kwargs"]), default["lr"])]
    (config, lr), top = means.idxmax(), means.max()
    if top > reference + MARGIN:
        best_config[name] = {"model_kwargs": json.loads(config), "lr": float(lr)}
    else:
        best_config[name] = default
    print(f"{name}: best {config} lr={lr} ({top:.3f}), default {reference:.3f} -> using {best_config[name]}")
CONFIG_PATH.write_text(json.dumps(best_config, indent=2), encoding="utf-8")

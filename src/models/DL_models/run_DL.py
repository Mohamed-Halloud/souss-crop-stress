"""Phase 5: train the GRU and the 1D CNN on the temporal split, log them and save them.

Outputs (folder models/deep/):
  <model>_T<T>_seed<s>.pt         weights + scaler + config, reloadable with load_model()
  <model>_T<T>_seed<s>_history.csv  train loss and val PR-AUC per epoch
  dl_T<T>_final_test_results.csv  val and test scores per model and seed

T = 16 comes from the window-length test (notes.md, section 4). Sizes and learning rates come from
models/deep/best_config.json (written by tune_DL.py), or from DEFAULT_CONFIG if it does not exist.
Run from the repository root: python src/models/DL_models/run_DL.py
"""
from pathlib import Path

import pandas as pd
import torch

from DL_lib import FEATS, build_loaders, evaluate, fit, load_config, make_model, set_seed

MODELS = ("gru", "cnn")
T = 16                       # window length in weeks
K = 3                        # horizon in weeks (inside the label)
SEEDS = (0, 1, 2)
EVAL_TEST = True
OUT = Path("models/deep")


def load_model(path):
    """Rebuild a saved model. Returns (model in eval mode, checkpoint dict with scaler and config)."""
    ckpt = torch.load(path, weights_only=True)
    model = make_model(ckpt["name"], len(ckpt["features"]), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


if __name__ == "__main__":
    df = pd.read_parquet("data/processed/features.parquet")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in MODELS:
        model_kwargs, lr = load_config(name)
        for seed in SEEDS:
            print(f"\n=== {name} | T={T} | {model_kwargs} | lr={lr} | seed {seed} ===")
            set_seed(seed)
            loaders, metas, pos_weight, scaler = build_loaders(df, T=T, K=K, seed=seed)
            n_features = next(iter(loaders["train"]))[0].shape[2]
            model = make_model(name, n_features, **model_kwargs)
            best_val = fit(model, loaders, metas, pos_weight, lr=lr)
            row = {"model": name, "seed": seed, "epochs": len(model.history),
                   "val_PR_AUC_onset": best_val}
            if EVAL_TEST:
                test = evaluate(model, loaders["test"], metas["test"])
                row.update({f"test_{k}": v for k, v in test.items()})
            rows.append(row)

            stem = OUT / f"{name}_T{T}_seed{seed}"
            torch.save({"name": name, "state_dict": model.state_dict(), "model_kwargs": model_kwargs,
                        "features": FEATS, "T": T, "K": K, "seed": seed, "lr": lr,
                        "scaler": scaler, "val_PR_AUC_onset": float(best_val)}, f"{stem}.pt")
            pd.DataFrame(model.history).to_csv(f"{stem}_history.csv", index=False)

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n", res.round(3).to_string(index=False))
    print("\nMean over seeds:\n", res.drop(columns="seed").groupby("model").mean().round(3).to_string())
    res.to_csv(OUT / f"dl_T{T}_final_test_results.csv", index=False)

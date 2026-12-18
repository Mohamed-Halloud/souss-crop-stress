"""Build the model features from the labeled table.

Input : data/processed/labeled.parquet   (make_label.py)
Output: data/processed/features.parquet  (used by baselines, deep models and validation)

Run from the repository root: python src/features/make_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

WEATHER_COLS = ["temp_c", "precip_mm_7d", "pet_mm_7d", "radiation_mj", "soil_moisture"]

# 1. LOAD DATA
df = (
    pd.read_parquet("data/processed/labeled.parquet")
    .sort_values(["parcel_id", "date"])
    .reset_index(drop=True)
)
df["date"] = pd.to_datetime(df["date"])

# Raw (unsmoothed) NDMI anomaly, using the training-years climatology and sigma.
# The smoothed NDMI_s is only used to build the label, never as an input.
df["z_raw"] = (df["NDMI"] - df["clim"]) / df["sigma"]
g = df.groupby("parcel_id", sort=False)

# 2. SATELLITE FEATURES
f = pd.DataFrame(index=df.index)
f["parcel_id"] = df["parcel_id"]
f["date"] = df["date"]
f["ndmi"] = df["NDMI"]
f["ndvi"] = df["NDVI"]
f["z_raw"] = df["z_raw"]

for lag in (1, 2, 4):
    f[f"z_lag{lag}"] = g["z_raw"].shift(lag)
for lag in (1, 2, 4):
    f[f"ndmi_diff{lag}"] = g["NDMI"].diff(lag)
f["ndvi_diff2"] = g["NDVI"].diff(2)

f["ndmi_mean4"] = g["NDMI"].transform(lambda s: s.rolling(4, min_periods=4).mean())
f["ndmi_std4"] = g["NDMI"].transform(lambda s: s.rolling(4, min_periods=4).std())

# 3. WEATHER FEATURES (ERA5-Land, one point, trailing windows only)
for col in WEATHER_COLS:
    f[col] = df[col]
for col, output in [("precip_mm_7d", "precip_4w"), ("pet_mm_7d", "pet_4w")]:
    f[output] = g[col].transform(lambda s: s.rolling(4, min_periods=4).sum())
f["soil_diff2"] = g["soil_moisture"].diff(2)

# 4. SEASONAL FEATURES
f["woy_sin"] = np.sin(2 * np.pi * df["woy"] / 52)
f["woy_cos"] = np.cos(2 * np.pi * df["woy"] / 52)

# 5. TARGET, SPLIT AND EVALUATION FLAG
f["y"] = df["y"]
f["split"] = df["split"]
# onset_row = 1 when the parcel is NOT in stress now (raw anomaly >= -1 sigma).
# Headline metrics are computed on these rows: predicting a new stress episode.
f["onset_row"] = (f["z_raw"] >= -1.0).astype(int)

# 6. REMOVE INCOMPLETE ROWS (the first 4 weeks of each parcel, because of lags)
f = f.replace([np.inf, -np.inf], np.nan)
print("\n=== MISSING VALUES BEFORE CLEANING ===")
print(f.isna().sum()[f.isna().sum() > 0])
f = f.dropna().reset_index(drop=True)

# 7. DIAGNOSTICS
print("\n=== FEATURE DATASET ===")
print("Shape:", f.shape)
print("Parcels:", f["parcel_id"].nunique())
print("Date range:", f["date"].min(), "to", f["date"].max())
print("\n=== TARGET RATE BY SPLIT ===")
print(f.groupby("split")["y"].agg(["size", "mean"]).round(3))
print("\n=== ONSET ROWS (not stressed now) ===")
print(f[f["onset_row"] == 1].groupby("split")["y"].agg(["size", "sum", "mean"]).round(3))

Path("data/processed").mkdir(parents=True, exist_ok=True)
f.to_parquet("data/processed/features.parquet", index=False)
print("\nSaved data/processed/features.parquet")

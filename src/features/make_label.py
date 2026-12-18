"""Build the stress label (rule in docs/label_definition.md) -> data/processed/labeled.parquet.

Run from the repository root: python src/features/make_label.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

TRAIN_END = "2022-12-31"
VAL_END = "2023-12-31"
Z_THR = -1.0      # stress if NDMI is more than 1 sigma below normal
K_WEEKS = 3       # horizon: stress within the next 3 weeks

df = (pd.read_parquet("data/processed/timeseries.parquet")
        .sort_values(["parcel_id", "date"]).reset_index(drop=True))
df["woy"] = df["date"].dt.isocalendar().week.astype(int).clip(upper=52)

# normal NDMI per parcel and week of year, from training years only
train = df[df["date"] <= TRAIN_END]
clim = train.groupby(["parcel_id", "woy"])["NDMI_s"].mean().unstack("woy")
clim = clim.reindex(columns=range(1, 53))
clim.columns.name = "woy"
clim = clim.interpolate(axis=1, limit_direction="both")

# circular 5-week smoothing so the seasonal curve is not noisy
ext = pd.concat([clim.iloc[:, -2:], clim, clim.iloc[:, :2]], axis=1)
clim_s = ext.T.rolling(5, center=True).mean().T.iloc[:, 2:-2]
clim_s.columns = clim.columns

clim_long = clim_s.stack().rename("clim").reset_index()
df = df.merge(clim_long, on=["parcel_id", "woy"], how="left")
df = df.sort_values(["parcel_id", "date"]).reset_index(drop=True)

df["anom"] = df["NDMI_s"] - df["clim"]
sigma = df[df["date"] <= TRAIN_END].groupby("parcel_id")["anom"].std().rename("sigma")
df = df.merge(sigma, on="parcel_id").sort_values(["parcel_id", "date"]).reset_index(drop=True)
df["z"] = df["anom"] / df["sigma"]
df["stress_now"] = (df["z"] < Z_THR).astype(int)

# target: stress in any of the next K weeks
g = df.groupby("parcel_id")["stress_now"]
future = pd.concat([g.shift(-i) for i in range(1, K_WEEKS + 1)], axis=1)
df["y"] = future.max(axis=1)
df.loc[future.isna().any(axis=1), "y"] = np.nan
df = df.dropna(subset=["y", "z"]).copy()
df["y"] = df["y"].astype(int)

df["split"] = np.where(df["date"] <= TRAIN_END, "train",
                np.where(df["date"] <= VAL_END, "val", "test"))

print(df.shape)
print("Stress rate per year:\n", df.groupby(df["date"].dt.year)["y"].mean().round(2))
print("Stress rate per split:\n", df.groupby("split")["y"].mean().round(2))
print("Stress rate per parcel:\n", df.groupby("parcel_id")["y"].mean().round(2))
print("Persistence baseline accuracy (predict y = stress_now):",
      round((df["y"] == df["stress_now"]).mean(), 3))

Path("data/processed").mkdir(parents=True, exist_ok=True)
df.to_parquet("data/processed/labeled.parquet", index=False)

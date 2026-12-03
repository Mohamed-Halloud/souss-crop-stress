import numpy as np
import pandas as pd
from pathlib import Path

df = (pd.read_parquet("data/processed/labeled.parquet")
        .sort_values(["parcel_id", "date"]).reset_index(drop=True))

# anomaly from RAW NDMI (NDMI_s is centered smoothing, it would leak the future)
df["z_raw"] = (df["NDMI"] - df["clim"]) / df["sigma"]
g = df.groupby("parcel_id")

f = pd.DataFrame({"parcel_id": df["parcel_id"], "date": df["date"]})
f["ndmi"] = df["NDMI"]
f["ndvi"] = df["NDVI"]
f["z_raw"] = df["z_raw"]
for lag in (1, 2, 4):
    f[f"z_lag{lag}"] = g["z_raw"].shift(lag)
for k in (1, 2, 4):
    f[f"ndmi_diff{k}"] = g["NDMI"].diff(k)
f["ndvi_diff2"] = g["NDVI"].diff(2)
f["ndmi_mean4"] = g["NDMI"].transform(lambda s: s.rolling(4, min_periods=2).mean())
f["ndmi_std4"] = g["NDMI"].transform(lambda s: s.rolling(4, min_periods=2).std())

# weather (already trailing 7-day values from build_dataset.py)
for c in ["temp_c", "precip_mm_7d", "pet_mm_7d", "radiation_mj", "soil_moisture"]:
    f[c] = df[c]
f["precip_4w"] = g["precip_mm_7d"].transform(lambda s: s.rolling(4, min_periods=1).sum())
f["pet_4w"] = g["pet_mm_7d"].transform(lambda s: s.rolling(4, min_periods=1).sum())
f["soil_diff2"] = g["soil_moisture"].diff(2)

# season
f["woy_sin"] = np.sin(2 * np.pi * df["woy"] / 52)
f["woy_cos"] = np.cos(2 * np.pi * df["woy"] / 52)

# target, split, and the "no stress right now" flag used for onset evaluation
f["y"] = df["y"]
f["split"] = df["split"]
f["onset_row"] = (df["z_raw"] >= -1.0).astype(int)

f = f.dropna().reset_index(drop=True)
print(f.shape)
print(f.groupby("split")["y"].agg(["size", "mean"]).round(3))
print("Onset rows per split:\n", f[f["onset_row"] == 1].groupby("split")["y"].agg(["size", "sum", "mean"]).round(3))

Path("data/processed").mkdir(parents=True, exist_ok=True)
f.to_parquet("data/processed/features.parquet", index=False)

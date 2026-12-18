"""Smooth the indices and add trailing 7-day weather -> data/processed/timeseries.parquet.

Run from the repository root: python src/features/build_dataset.py
"""
import pandas as pd
from pathlib import Path
from scipy.signal import savgol_filter

s2 = pd.read_parquet("data/interim/s2_clean.parquet").sort_values(["parcel_id", "date"])
era = pd.read_parquet("data/interim/era5_daily.parquet").sort_values("date")

# Savitzky-Golay smoothing per parcel (window = 5 weeks, polynomial order 2)
for col in ["NDVI", "NDMI"]:
    s2[col + "_s"] = (s2.groupby("parcel_id")[col]
                        .transform(lambda s: savgol_filter(s.to_numpy(), 5, 2)))

# Weather summarised over the 7 days ending at each date (no future data)
w = era.set_index("date")
weekly = pd.DataFrame({
    "temp_c": w["temp_c"].rolling("7D").mean(),
    "precip_mm_7d": w["precip_mm"].rolling("7D").sum(),
    "pet_mm_7d": w["pet_mm"].rolling("7D").sum(),
    "radiation_mj": w["radiation_mj"].rolling("7D").mean(),
    "soil_moisture": w["soil_moisture"].rolling("7D").mean(),
}).reset_index()

df = pd.merge_asof(s2.sort_values("date"), weekly, on="date", direction="backward")
df = df.sort_values(["parcel_id", "date"]).reset_index(drop=True)

print(df.shape, df["date"].min(), df["date"].max())
print(df.isna().sum())
print(df.head())

Path("data/processed").mkdir(parents=True, exist_ok=True)
df.to_parquet("data/processed/timeseries.parquet", index=False)

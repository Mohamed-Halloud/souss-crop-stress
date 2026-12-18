"""Merge yearly Sentinel-2 CSVs exported from Google Earth Engine -> data/interim/s2_series.parquet.

This is how the committed data/processed/timeseries.parquet was made. The path without any account is
download_s2.py + src/features/zonal_stats.py, which writes the same file. Use one or the other.

Run from the repository root: python src/data/merge_s2.py
"""
import sys

import pandas as pd
from pathlib import Path

files = sorted(Path("data/raw/s2").glob("s2_series_*.csv"))
print("Files found:", [f.name for f in files])
if not files:
    sys.exit("ERROR: no data/raw/s2/s2_series_<year>.csv. Use src/features/zonal_stats.py instead.")

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["date"] = pd.to_datetime(df["date"])

# overlapping tiles can give 2 rows for the same parcel and day: average them
df = (df.groupby(["parcel_id", "date"], as_index=False)[["NDVI", "NDMI"]]
        .mean()
        .sort_values(["parcel_id", "date"]))

print(df.shape, df["date"].min(), df["date"].max())
print(df.groupby("parcel_id").size())

Path("data/interim").mkdir(parents=True, exist_ok=True)
df.to_parquet("data/interim/s2_series.parquet", index=False)
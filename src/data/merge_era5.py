"""Merge the yearly ERA5-Land CSVs and convert the units -> data/interim/era5_daily.parquet.

Run from the repository root: python src/data/merge_era5.py
"""
import sys

import numpy as np
import pandas as pd
from pathlib import Path

files = sorted(Path("data/raw/era5").glob("era5_series_*.csv"))
print("Files found:", [f.name for f in files])
if not files:
    sys.exit("ERROR: no data/raw/era5/era5_series_<year>.csv. Run download_era5.py first.")

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)

out = pd.DataFrame({
    "date": df["date"],
    "temp_c": df["temperature_2m"] - 273.15,
    "dewpoint_c": df["dewpoint_temperature_2m"] - 273.15,
    "precip_mm": df["total_precipitation_sum"] * 1000,
    "pet_mm": df["potential_evaporation_sum"].abs() * 1000,
    "radiation_mj": df["surface_solar_radiation_downwards_sum"] / 1e6,
    "wind_ms": np.sqrt(df["u_component_of_wind_10m"] ** 2 + df["v_component_of_wind_10m"] ** 2),
    "soil_moisture": df["volumetric_soil_water_layer_1"],
})

print(out.shape, out["date"].min(), out["date"].max())
print(out.describe().T[["min", "mean", "max"]])
print("Missing values:\n", out.isna().sum())

Path("data/interim").mkdir(parents=True, exist_ok=True)
out.to_parquet("data/interim/era5_daily.parquet", index=False)

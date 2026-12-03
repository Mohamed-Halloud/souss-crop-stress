import pandas as pd
from pathlib import Path

files = sorted(Path("data/raw/s2").glob("s2_series_*.csv"))
print("Files found:", [f.name for f in files])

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
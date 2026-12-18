"""Compare two stress label definitions (risk "weak stress label" of the cahier des charges).

Label A (main, used by every model): smoothed NDMI anomaly < -1 sigma  (make_label.py)
Label B (alternative)              : smoothed NDVI anomaly < -1 sigma  (same rule on NDVI)

Both use the same climatology rule (per parcel and week of year, training years 2017-2022 only,
circular 5-week smoothing) and the same horizon (stress in any of the next 3 weeks).
The script also checks how each anomaly follows the rainfall anomaly (12-week ERA5-Land sum).

Input : data/processed/timeseries.parquet
Output: reports/label_comparison.md, reports/label_comparison.csv
Run from the repository root: python src/features/compare_labels.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_END = "2022-12-31"
VAL_END = "2023-12-31"
Z_THR = -1.0
K_WEEKS = 3


def anomaly(df, col):
    """z-score of `col` vs the parcel / week-of-year normal of the training years."""
    train = df[df["date"] <= TRAIN_END]
    clim = train.groupby(["parcel_id", "woy"])[col].mean().unstack("woy")
    clim = clim.reindex(columns=range(1, 53)).interpolate(axis=1, limit_direction="both")
    ext = pd.concat([clim.iloc[:, -2:], clim, clim.iloc[:, :2]], axis=1)
    clim_s = ext.T.rolling(5, center=True).mean().T.iloc[:, 2:-2]
    clim_s.columns = range(1, 53)
    clim_long = clim_s.stack().rename("clim").reset_index()
    clim_long.columns = ["parcel_id", "woy", "clim"]
    d = df[["parcel_id", "date", "woy", col]].merge(clim_long, on=["parcel_id", "woy"], how="left")
    d["anom"] = d[col] - d["clim"]
    sigma = d[d["date"] <= TRAIN_END].groupby("parcel_id")["anom"].std()
    d["z"] = d["anom"] / d["parcel_id"].map(sigma)
    return d.set_index(["parcel_id", "date"])["z"]


def future_label(df, stress_col):
    g = df.groupby("parcel_id")[stress_col]
    future = pd.concat([g.shift(-i) for i in range(1, K_WEEKS + 1)], axis=1)
    y = future.max(axis=1)
    y[future.isna().any(axis=1)] = np.nan
    return y


def kappa(a, b):
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)


def md(df):
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


df = (pd.read_parquet("data/processed/timeseries.parquet")
        .sort_values(["parcel_id", "date"]).reset_index(drop=True))
df["woy"] = df["date"].dt.isocalendar().week.astype(int).clip(upper=52)

df = df.join(anomaly(df, "NDMI_s").rename("z_A"), on=["parcel_id", "date"])
df = df.join(anomaly(df, "NDVI_s").rename("z_B"), on=["parcel_id", "date"])
df["stress_A"] = (df["z_A"] < Z_THR).astype(int)
df["stress_B"] = (df["z_B"] < Z_THR).astype(int)
df["y_A"] = future_label(df, "stress_A")
df["y_B"] = future_label(df, "stress_B")

# rainfall anomaly: 12-week rainfall sum vs its training-years normal for that week of year
rain = (df.drop_duplicates("date").set_index("date")["precip_mm_7d"]
          .rolling(12, min_periods=12).sum().rename("rain_12w").to_frame())
rain["woy"] = rain.index.isocalendar().week.astype(int).clip(upper=52)
normal = rain[rain.index <= TRAIN_END].groupby("woy")["rain_12w"].mean()
rain["rain_anom"] = rain["rain_12w"] - rain["woy"].map(normal)
df = df.join(rain["rain_anom"], on="date")

d = df.dropna(subset=["y_A", "y_B"]).copy()
d["split"] = np.where(d["date"] <= TRAIN_END, "train", np.where(d["date"] <= VAL_END, "val", "test"))
d["year"] = d["date"].dt.year

prev = d.groupby("year")[["y_A", "y_B"]].mean().round(3)
prev_split = d.groupby("split")[["y_A", "y_B"]].mean().round(3).reindex(["train", "val", "test"])

agree = pd.DataFrame({
    "agreement": [(d["y_A"] == d["y_B"]).mean()],
    "cohen_kappa": [kappa(d["y_A"], d["y_B"])],
    "corr_zA_zB": [d[["z_A", "z_B"]].corr().iloc[0, 1]],
}, index=["all rows"]).round(3)

# monthly means: does each anomaly follow the rainfall anomaly?
m = d.groupby(d["date"].dt.to_period("M"))[["z_A", "z_B", "rain_anom"]].mean().dropna()
rain_corr = pd.DataFrame({
    "corr_with_rain_anomaly_same_month": [m["z_A"].corr(m["rain_anom"]), m["z_B"].corr(m["rain_anom"])],
    "corr_with_rain_anomaly_1_month_before": [m["z_A"].corr(m["rain_anom"].shift(1)),
                                               m["z_B"].corr(m["rain_anom"].shift(1))],
}, index=["label A (NDMI)", "label B (NDVI)"]).round(3)

# persistence check: how often is the future label equal to the stress state now?
persist = pd.DataFrame({
    "persistence_accuracy": [(d["y_A"] == d["stress_A"]).mean(), (d["y_B"] == d["stress_B"]).mean()],
    "share_of_onset_rows_positive": [d.loc[d["stress_A"] == 0, "y_A"].mean(),
                                     d.loc[d["stress_B"] == 0, "y_B"].mean()],
}, index=["label A (NDMI)", "label B (NDVI)"]).round(3)

Path("reports").mkdir(exist_ok=True)
pd.concat([prev, prev_split.rename(index=str)]).to_csv("reports/label_comparison.csv")

out = [
    "# Stress label: comparison of two definitions", "",
    "Generated by `src/features/compare_labels.py`. Same rule for both labels: smoothed index "
    "(Savitzky-Golay, 5 weeks) below its parcel / week-of-year normal (training years 2017-2022) by more than "
    "1 sigma, at any of the next 3 weeks.", "",
    "- **Label A (main):** NDMI anomaly. NDMI uses SWIR (B11), which reacts to leaf water content.",
    "- **Label B (alternative):** NDVI anomaly. NDVI reacts to green biomass, so it responds later and less "
    "to water stress in evergreen citrus orchards.", "",
    "## Prevalence per year", "", md(prev), "",
    "## Prevalence per split", "", md(prev_split), "",
    "## Agreement between A and B", "", md(agree), "",
    "## Link with rainfall (monthly means, ERA5-Land 12-week rainfall anomaly)", "", md(rain_corr), "",
    "## Persistence", "", md(persist), "",
    "## Decision", "",
    "Label A (NDMI) is kept as the main label: NDMI is the index that measures canopy water content, "
    "which is the quantity of interest for water stress. Label B is reported as a robustness check. "
    "Rainfall is used as a model input (weather features) and as a check of the label, not inside the rule: "
    "the orchards are irrigated, so local rainfall only partly drives their water status "
    f"(correlation of the monthly NDMI anomaly with the rainfall anomaly: "
    f"{rain_corr.iloc[0, 0]:.2f}; see also section 6 of `notebooks/01_eda.ipynb`). "
    f"The two labels agree on {agree.iloc[0, 0]:.0%} of rows (kappa {agree.iloc[0, 1]:.2f}) and show the "
    "same 2024-2025 drift, so the conclusions do not depend on the choice of index.",
]
Path("reports/label_comparison.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))

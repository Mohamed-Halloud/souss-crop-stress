# Problem statement

## Context

Water is scarce in the Souss region. A farmer often sees water stress only when the canopy has already
changed, which is late to react. Sentinel-2 gives a free image every few days, and its short-wave
infrared band reacts to the water content of the leaves. The goal is to turn these images into an
early warning per parcel.

## Study area, crop and seasons

| Item | Choice |
|---|---|
| Area | Sebt El Guerdane, Souss region, Morocco (about 30.31 to 30.39 N, 8.95 to 9.11 W) |
| Parcels | 24 parcels, 1141 ha in total after removing a 10 m edge |
| Crop | Orchards, identified visually as citrus (not verified in the field) |
| Period | April 2017 to November 2025, weekly steps, 9 seasons |
| CRS | EPSG:32629 (WGS 84 / UTM zone 29N), 20 m grid |

## Task definition

For one parcel `p` and one week `t`:

| | Definition |
|---|---|
| Input | The last `T` weekly observations up to `t`. Deep models: `T = 16` weeks of NDVI, NDMI, raw NDMI anomaly and week of year. Baselines: values at `t`, lags and statistics over the last 4 weeks, and weather. |
| Output | A probability that `y = 1` |
| Target | `y = 1` if the parcel is in stress in at least one of the next `k = 3` weeks (21 days), else 0 |
| Stress | Smoothed NDMI more than 1 sigma below the normal value of this parcel for this week of year. Full rule in [label_definition.md](label_definition.md). |

## How success is measured

- **Metrics:** precision, recall and PR-AUC. ROC-AUC is added to compare splits with different base rates.
- **Rows that matter:** onset rows, where the parcel is not in stress at week `t`. Predicting that a
  stressed parcel stays stressed is easy and is not an early warning.
- **Floor:** persistence, a simple NDVI threshold, an NDMI anomaly rule, logistic regression, Random
  Forest and HistGradientBoosting.
- **Final numbers:** the strict split only, with unseen parcels and unseen seasons together.

## Out of scope

Irrigation recommendations, mobile app, sub-daily data and crop yield prediction.

## Roles

Taken from the commit history. Update this table if the split changes.

| Member | Main work |
|---|---|
| Ilyas Smain | Parcel preparation, Sentinel-2 download and raster checks (phase 2) |
| Mohamed Halloud | Repository, time series and label, baselines, deep learning, validation (phases 1, 3, 4, 5, 6) |

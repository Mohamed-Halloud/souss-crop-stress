# Label definition

## Task
Unit: one parcel on one weekly date t.
Input: trailing windows of NDMI and NDVI (Sentinel-2): 16 weeks for the deep models, up to 4 weeks plus weather (ERA5-Land) for the baselines.
Output: y = 1 if the parcel is in stress at any of the next 3 weeks (horizon about 21 days), else 0.

## Stress rule (proxy label)
- NDMI is smoothed with Savitzky-Golay (5 weeks, order 2) to remove noise. Smoothing is used only to define the label, never as a model input.
- Normal NDMI = mean of smoothed NDMI per parcel and week of year, computed on training years only (2017-2022), then smoothed over a circular 5-week window.
- Stress at week t: (NDMI_s - normal) / sigma < -1, where sigma is the training-period standard deviation of the anomaly of that parcel.

## Why this rule
- NDMI uses the SWIR band, which reacts to leaf water content, so it is closer to water stress than NDVI.
- Comparing a parcel with its own normal for the same week removes the seasonal cycle and the differences between parcels.
- An alternative label (same rule on NDVI) agrees on 87% of the rows (kappa 0.72), see `reports/label_comparison.md`.
- Rainfall is not inside the rule because the orchards are irrigated. It is used to check the label and as a model input.

## Split
Train 2017-2022, validation 2023, test 2024-2025 (by time, never random).

## Known limits
- No field measurements: the label is a satellite proxy, not measured water stress.
- Strong distribution shift: y = 1 on about 21% of the rows in train, 44% in val and 72% in test (2024-2025 drought).
- Label and features both come from NDMI, so the model partly forecasts a signal from its own past. Models are compared with a persistence baseline, especially on onset rows (no stress at time t).
- The Savitzky-Golay filter is centred, so the stress state of week t uses the NDMI of weeks t+1 and t+2. The 3-week purge between periods therefore leaves a 2-week overlap of the smoothing window at each boundary. The persistence baseline has the same small advantage.
- Weather comes from one ERA5-Land point (about 11 km pixels): all parcels share the same weather. Potential evaporation is biased high and is used only as a relative signal.
- Parcel crop type is identified visually (citrus), not verified in the field.

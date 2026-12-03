# Label definition

## Task
Unit: one parcel on one weekly date t.
Input: trailing windows (up to 4 weeks) of NDMI and NDVI (Sentinel-2) and weather (ERA5-Land).
Output: y = 1 if the parcel is in stress at any of the next 3 weeks (horizon about 21 days), else 0.

## Stress rule (proxy label)
- NDMI is smoothed with Savitzky-Golay (5 weeks, order 2) to remove noise. Smoothing is used only to define the label, never as a model input.
- Normal NDMI = mean of smoothed NDMI per parcel and week of year, computed on training years only (2017-2022), then smoothed over a circular 5-week window.
- Stress at week t: (NDMI_s - normal) / sigma < -1, where sigma is the training-period standard deviation of the anomaly of that parcel.

## Split
Train 2017-2022, validation 2023, test 2024-2025 (by time, never random).

## Known limits
- No field measurements: the label is a satellite proxy, not measured water stress.
- Strong distribution shift: stress is about 13% in train and about 51% in test (2024-2025 drought).
- Label and features both come from NDMI, so the model partly forecasts a signal from its own past. Models are compared with a persistence baseline, especially on onset rows (no stress at time t).
- Weather comes from one ERA5-Land point (about 11 km pixels): all parcels share the same weather. Potential evaporation is biased high and is used only as a relative signal.
- Parcel crop type is identified visually (citrus), not verified in the field.

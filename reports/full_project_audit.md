# Full Project Audit — Souss Crop Water Stress Detection

**Audit date:** 2026-12-18  
**Repository:** `C:\Users\INFINITY TECH\souss-crop-stress`  
**Scope:** Independent read-only audit of source code, configuration, documentation, processed data, reports, saved models, and validation artifacts.  
**Modification policy:** No source file, dataset, model, notebook, report input, or configuration file was modified. Only this requested report was created. `git status --short` was empty before and after the read-only checks.

---

## 1. Executive summary

The repository contains a substantial, coherent prototype: parcel preparation, Sentinel-2 acquisition code, feature engineering, three classical baselines, GRU and 1D CNN implementations, saved model artifacts, spatial/temporal validation scripts, and reports. This is not an empty or purely cosmetic project. The strongest evidence is that the saved baseline and deep-learning artifacts were loaded and used to reproduce the reported test metrics exactly, and the processed parquet tables are internally consistent.

However, the project has serious scientific and reproducibility defects. The prediction target is not measured agricultural water stress; it is a proxy derived from a NDMI anomaly. The label uses centred smoothing that sees future observations, and the 3-week label horizon crosses train/validation/test boundaries without a purge at label-generation time. The headline “onset” subset is defined with a different anomaly filter than the label. The Sentinel-2 raster/Zarr phase has no actual raster artifacts in the repository, cannot be validated from the available data, and fails in the current Windows environment because importing `zarr` triggers an Application Control DLL block. `requirements.txt` omits several libraries required by the documented workflow, so a clean install cannot execute the project as instructed. Validation is better than a random split but rests on only 24 correlated parcels, 5 tiny spatial blocks, highly overlapping windows, and incomplete strict-fold baselines.

The project is **technically functional in this prepared environment for downstream tabular/deep-learning reproduction**, but it is **not fully reproducible from a clean clone** and **not scientifically reliable enough for strong generalization claims**.

**Overall score: 67/100.**

---

## 2. Overall score and phase-by-phase scores

| Category | Weight | Score | Status |
|---|---:|---:|---|
| Phase 1 — Parcel preparation | 10 | **8** | **PASS** |
| Phase 2 — Sentinel-2 acquisition/processing | 15 | **8** | **PARTIAL** — code reviewed; raster data **NOT TESTED**; current environment execution **FAIL** |
| Phase 3 — Time series, labels, features | 15 | **9** | **PARTIAL** — artifacts consistent, but demonstrated leakage |
| Phase 4 — ML baselines | 15 | **12** | **PARTIAL** — execution/artifacts PASS; scientific interpretation conditional |
| Phase 5 — Deep learning | 15 | **11** | **PARTIAL** — execution/artifacts PASS; several execution paths incomplete |
| Phase 6 — Spatial and temporal validation | 20 | **14** | **PARTIAL** |
| Code quality and reproducibility | 10 | **5** | **FAIL** |
| **TOTAL** | **100** | **67** | **Intermediate academic prototype; not research-ready** |

The score awards credit for implemented and actually reproduced functionality, not merely for file presence. Uncertainty where validation was impossible is penalized.

---

## 3. Phase-by-phase detailed findings

### Phase 1 — Parcel preparation: 8/10 — PASS

#### Positive evidence

- The preparation code is real and reasonably defensive: geometry validation, reprojection to EPSG:32629, 10 m negative buffer, minimum-area filtering, duplicate removal by IoU, ID assignment, and split-part suffixing are implemented in `src/data/prepare_parcels.py:21-154`.
- Raw inputs are present: `data/parcels/parcels_raw.geojson` has 5 features and `data/parcels/parcels_raw23.geojson` has 24 features, both EPSG:4326.
- A read-only in-memory rerun of `read_inputs()` and `prepare()` from `src/data/prepare_parcels.py:47-64,101-154` reproduced the committed `parcels.parquet`: same 24 IDs, same crops, and maximum area difference `0.0 ha`.
- Direct verification of `data/parcels/parcels.parquet` found 24 polygon features, EPSG:32629, all geometries valid and non-empty, no duplicate IDs, no pairwise overlap, and total area 1141.079 ha.
- `data/parcels/parcels.geojson` and `data/parcels/parcels_shp/parcels.shp` both contain 24 valid parcels in EPSG:4326 with matching IDs.
- The problem definition is explicit about area, crop, period, CRS, horizon, and limitations in `docs/problem_statement.md:10-31`.

#### Weaknesses

- Crop type is visually assumed to be citrus and not field-verified: `docs/problem_statement.md:16`.
- Only 24 parcels from one region are available. This is a fundamental sample-size limitation for generalization.
- Missing CRS is silently assumed to be EPSG:4326 in `src/data/prepare_parcels.py:54-55` and `:102-103`.
- Overlaps are warned about but not fatal in `src/data/prepare_parcels.py:157-164`.
- Duplicate resolution depends on input order; the later polygon wins in `src/data/prepare_parcels.py:67-98`.
- Split parcels can receive IDs such as `P03_1` (`src/data/prepare_parcels.py:144-151`), while downstream zonal statistics converts numeric-looking IDs to integers (`src/features/zonal_stats.py:100-103`). This is a latent schema break.
- No field agronomy, irrigation, soil, management, or yield metadata accompanies the parcels.

#### Missing tests

- No automated regression test asserts that rerunning `prepare_parcels.py` reproduces the committed output byte-for-byte or geometry-for-geometry.
- No test validates the shapefile/GeoJSON/Parquet outputs against each other.
- No crop-label provenance test exists.

#### What would increase the score

Add field-verified crop and stress metadata, automated parcel-output regression tests, hard failure on unexpected CRS/overlaps, and a stable parcel-ID contract across all phases.

---

### Phase 2 — Sentinel-2 acquisition and processing: 8/15 — PARTIAL

#### Positive evidence — code review

- STAC acquisition targets Planetary Computer `sentinel-2-l2a` with B04, B08, B11 and SCL on a fixed EPSG:32629/20 m grid: `src/data/download_s2.py:10-17,27-39,70-90`.
- Baseline offset handling is implemented for post-2022-01-25 data: `src/data/download_s2.py:17-19,42-48`.
- SCL-based invalid-pixel masking uses classes 0, 1, 3, 8, 9, 10, 11: `src/data/download_s2.py:21-27,51-58`.
- Same-day tile merging via `groupby="solar_day"` and resampling choices are present: `src/data/download_s2.py:82-89`.
- Writes use a temporary directory and rename only after completion: `src/data/download_s2.py:94-101`.
- A raster QA script checks CRS, grid, resolution, bands, date ordering, reflectance range, brightness offsets, parcel pixel coverage, NDVI range, and monthly gaps: `src/data/check_s2.py:54-141`.
- The data README documents the intended acquisition chain and limitations honestly: `src/data/README.md:39-96`.

#### Verified environment/storage facts

- There are **no `.zarr` files or directories anywhere in the repository**. `data/raw/s2_rasters` exists but is empty, and `data/interim` does not exist.
- No tracked Zarr artifacts exist in Git.
- Therefore, **actual Zarr v2/v3 readability, raster grid validity, cloud-mask quality, reflectance values, and temporal coverage are NOT TESTED**. No claim about the existing stores can be verified from this repository.
- An isolated synthetic probe in the approved temporary directory showed that `import zarr` fails in the current environment:

  ```text
  ImportError: DLL load failed while importing zstd:
  An Application Control policy has blocked this file.
  ```

- `rasterio` imports successfully. `netCDF4` and `h5netcdf` are not installed. `scipy` and `xarray` import successfully. Thus GeoTIFF is the most immediately viable local alternative; NetCDF would require an additional backend. No conversion was performed.
- The committed `timeseries.parquet` was produced from Google Earth Engine CSV exports, not from the repository's Zarr path: `src/data/README.md:79-81`. This is a provenance break between code and final data.

#### Weaknesses

- The Zarr path in `download_s2.py` and `zonal_stats.py` cannot be executed in this environment as-is.
- `to_zarr()` is called without an explicit Zarr format/compression contract: `src/data/download_s2.py:99`. This makes format drift possible across library versions.
- Scene filtering uses scene-level cloud cover below 80% (`src/data/download_s2.py:70-77`), which is permissive.
- Cloud masking uses SCL only; haze and cloud edges remain possible, as acknowledged in `src/data/README.md:94`.
- Reflectance is clipped only at the lower bound: `src/data/download_s2.py:48`.
- The QA script samples only about 12 time slices per year (`src/data/check_s2.py:87`) and accepts up to two months without valid dates (`src/data/check_s2.py:129-131`).
- ERA5 weather comes from a single point shared by every parcel: `src/data/download_era5.py:18-67`; verified in the processed data as exactly one `temp_c` value per date across all parcels.
- PET is derived by `abs(potential_evaporation_sum) * 1000` in `src/data/merge_era5.py:32`, with sign convention hidden and accuracy acknowledged as limited in `docs/label_definition.md:27`.
- `merge_s2.py` and `zonal_stats.py` are two separate provenance paths with no schema-equivalence test.

#### Missing tests

- No recorded successful run of `check_s2.py`.
- No test opens any real Sentinel-2 raster.
- No test verifies B04/B08/B11/SCL values, CRS, grid alignment, or Zarr format/version.
- No test verifies that GEE-derived and Zarr-derived parcel series are equivalent.
- No clean-environment installation test.

#### What would increase the score

Commit or externally document a small validated raster sample, pin the Zarr format/codecs, verify readability in CI, add a successful `check_s2.py` log, and establish a single provenance path from acquisition to `timeseries.parquet`.

---

### Phase 3 — Time series, labels, and feature engineering: 9/15 — PARTIAL

#### Positive evidence

The processed table chain is internally consistent and was independently verified:

| Artifact | Rows | Parcels | Date range | Duplicate keys | Nulls |
|---|---:|---:|---|---:|---:|
| `data/processed/timeseries.parquet` | 10,800 | 24 | 2017-04-20 to 2025-11-27 | 0 | 0 |
| `data/processed/labeled.parquet` | 10,728 | 24 | 2017-04-20 to 2025-11-06 | 0 | 0 |
| `data/processed/features.parquet` | 10,632 | 24 | 2017-05-18 to 2025-11-06 | 0 | 0 |

- Weekly spacing is exactly 7 days for every parcel.
- `labeled.parquet` is `timeseries.parquet` minus the last 3 horizon weeks per parcel: 72 rows.
- `features.parquet` is `labeled.parquet` minus the first 4 lookback weeks per parcel: 96 rows.
- Shared values between tables have maximum absolute difference `0.0` for NDVI, NDMI, and all weather columns.
- `z_raw` recomputes exactly as `(NDMI - clim) / sigma`.
- Sigma is exactly the train-period anomaly standard deviation per parcel (max difference `0.0`), confirming the climatology fit is train-only: `src/features/make_label.py:18-40`.
- Split sizes are train 7,152, val 1,248, test 2,328, matching the documented temporal design in `docs/label_definition.md:19-20`.

#### Scientific and leakage findings

1. **The target is a proxy, not measured water stress.** Stress is defined as smoothed NDMI more than one sigma below the parcel/week-of-year normal: `src/features/make_label.py:9-12,18-42`. The limitation is honestly documented in `docs/label_definition.md:8-11,22-26`, but no field measurements validate it.

2. **Centred smoothing introduces future information.** Savitzky-Golay with window 5 is applied over each full parcel series in `src/features/build_dataset.py:12-15`. The state at week `t` therefore uses NDMI at roughly `t+1` and `t+2`. This is disclosed in `docs/label_definition.md:26`, but not fixed.

3. **The 3-week horizon crosses split boundaries without label-level purging.** Labels are created with `shift(-1..-3)` before the split is assigned in `src/features/make_label.py:40-53`. Independent verification found **144 distinct rows** whose future label window crosses a split boundary: 72 at the train/val boundary and 72 at the val/test boundary, representing 288 future-week references. The later purges in `common.py:35-37`, `DL_lib.py:56-72`, and `cnn_cv.py:35-51` remove 3 weeks from training windows but do not remove these boundary-crossing labels from the source table.

4. **Onset definition mismatch.** The label uses smoothed NDMI (`src/features/make_label.py:34-42`), but `onset_row` uses raw NDMI (`src/features/make_features.py:25,59-61`). Verification found 461 mismatched rows, 4.34% of `features.parquet`, where raw and smoothed stress states disagree. Headline onset metrics therefore do not exactly represent “not currently stressed under the label rule.”

5. **Mixed anomaly scale.** `z_raw` uses raw NDMI but a climatology and sigma derived from smoothed NDMI: `src/features/make_features.py:23-27` and `src/features/make_label.py:18-40`. This is internally reproducible but conceptually hybrid.

6. **Non-causal cleaning.** Cloud-drop and spike filters use centred rolling medians, and edge gaps are filled in both directions: `src/features/clean_s2.py:16-24,41-43`.

7. **Resampling uses `max()` within 7-day bins**, which biases values upward and changes temporal support: `src/features/clean_s2.py:20`.

8. **Duplicated label logic.** `src/features/compare_labels.py` recomputes the same climatology rule independently of `make_label.py`, creating drift risk.

9. **ISO week 53 is clipped into week 52**: `src/features/make_label.py:16`, distorting a small number of seasonal comparisons.

#### Missing tests

- No unit test for `make_label.py` verifying train-only climatology or boundary purging.
- No test that `onset_row` agrees with `stress_now`.
- No test that future label windows never cross splits.
- No test comparing Zarr-derived and GEE-derived time series.
- No validation of the proxy label against field observations or irrigation records.

#### What would increase the score

Use a causal or strictly trailing smoother, purge at least the combined smoothing-plus-horizon window before assigning splits, align onset and label stress definitions, and validate the NDMI proxy against independent agronomic observations.

---

### Phase 4 — ML baselines: 12/15 — PARTIAL

#### Positive evidence

- Three meaningful model families are trained: logistic regression, random forest, and histogram gradient boosting: `src/models/baselines/train_baseline.py:38-47`.
- Strong simple floors are included: persistence, NDVI anomaly threshold, and NDMI anomaly rule: `src/models/baselines/train_baseline.py:50-57,65`.
- Class imbalance is handled with class weights and PR-AUC is reported: `src/models/baselines/train_baseline.py:38-45,81-84`.
- Thresholds are selected on validation only: `src/models/baselines/train_baseline.py:60-72`.
- The last three weeks of train and validation are purged: `src/models/baselines/train_baseline.py:32-36`.
- An expanding-window evaluation exists for 2023, 2024, and 2025: `src/models/baselines/eval_expanding.py:42-69`.
- All three saved joblib models load successfully, their `feature_names_in_` matches the current 22-feature contract, and their metrics reproduce exactly from `data/processed/features.parquet`.

Verified test/onset metrics from `models/baseline_results.csv:5,9,13,17,21,25` and independent recomputation:

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| persistence | 0.322 | 0.655 |
| NDVI threshold | 0.356 | 0.671 |
| NDMI anomaly rule | 0.424 | 0.759 |
| logistic regression | 0.538 | 0.822 |
| random forest | 0.473 | 0.815 |
| HGB | 0.511 | 0.821 |

Base rate is 0.206 on 767 onset test rows with 158 positives. PR-AUC lift over base rate is therefore meaningful, and the learned models clearly beat persistence and simple rules on this temporal split.

#### Weaknesses

- Results inherit the Phase 3 label leakage and onset-definition mismatch.
- Hyperparameters are reasonable but fixed; no systematic tuning is implemented for baselines.
- Threshold candidates are restricted to validation score quantiles 5–95%: `src/models/baselines/train_baseline.py:61`.
- `add_ndvi_anomaly()` is fitted on all train rows before the final 3-week train purge: `src/models/baselines/train_baseline.py:29,34`. This is minor feature-fit leakage within train, but avoidable.
- Models are fitted at import time in `src/models/baselines/train_baseline.py:46-47`; importing the module has side effects.
- The diagnostics table in `reports/notes.md:42-56` used a 3-day purge and the script is explicitly absent: `reports/notes.md:44-45`. Those numbers are not reproducible.
- Documentation inconsistency: `reports/notes.md:120-121` reports ROC-AUC 0.824 for logreg/HGB, while `models/baseline_results.csv:17,25` and `reports/model_comparison.csv:3-4` give 0.822/0.821.
- `requirements.txt` omits scikit-learn, joblib, numpy, scipy, and other direct dependencies.

#### Missing tests

- No unit test for `best_threshold()`.
- No test that saved models match the current feature contract.
- No test reproducing `models/baseline_results.csv` from saved artifacts, although I verified this manually read-only.
- No threshold-stability or calibration analysis.

#### What would increase the score

Rebuild labels leakage-free, add baseline tuning and calibration, add artifact-contract tests, remove import-time training, and regenerate or delete unreproducible diagnostic tables.

---

### Phase 5 — Deep learning: 11/15 — PARTIAL

#### Positive evidence

- GRU, LSTM, and 1D CNN architectures are implemented in `src/models/DL_models/DL_lib.py:94-136`.
- Sliding windows are per-parcel and length 16 in the final run: `src/models/DL_models/DL_lib.py:38-53`, `src/models/DL_models/run_DL.py:19-22`.
- Scaler is fitted on purged training data only: `src/models/DL_models/DL_lib.py:56-72`.
- Weighted BCE, AdamW, gradient clipping, and early stopping on validation onset PR-AUC are implemented: `src/models/DL_models/DL_lib.py:165-197`.
- Three seeds are used and best weights are restored: `src/models/DL_models/run_DL.py:22,43-61`.
- Six checkpoints and six training-history files exist under `models/deep/`.
- All six checkpoints load and reproduce the reported metrics exactly on the current `features.parquet`.

Verified checkpoint metrics:

| Model | Seed | Val PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|---:|
| GRU | 0 | 0.483 | 0.520 | 0.820 |
| GRU | 1 | 0.455 | 0.510 | 0.811 |
| GRU | 2 | 0.426 | 0.497 | 0.814 |
| CNN | 0 | 0.516 | 0.564 | 0.834 |
| CNN | 1 | 0.539 | 0.570 | 0.835 |
| CNN | 2 | 0.519 | 0.570 | 0.841 |

- `reports/model_comparison.md:5-14` correctly summarizes the CNN at 0.568 PR-AUC and 0.837 ROC-AUC versus logreg 0.538/0.822.
- Tuning results exist for hidden sizes/channels and learning rates: `models/deep/tuning_results.csv`; config selection is in `src/models/DL_models/tune_DL.py:48-65`.
- Fixed seeds and deterministic mode are used: `src/models/DL_models/DL_lib.py:140-144`.

#### Weaknesses

- Results inherit Phase 3 label leakage.
- Full training was not rerun in this audit because it is expensive; execution evidence comes from saved artifacts and histories, not from a fresh end-to-end run.
- Window-length sweep CSVs exist (`models/dl_T8_results.csv`, `dl_T12_results.csv`, `dl_T16_results.csv`, `dl_T24_results.csv`, `dl_T30_results.csv`, `gru_T12_results.csv`) but no generating code is present. Only a docstring mentions them: `src/models/DL_models/tune_DL.py:3`.
- `models/dl_T16_final_test_results.csv` at repository root is stale and contains only 3 CNN rows; current `run_DL.py:67` writes to `models/deep/dl_T16_final_test_results.csv`.
- Saved scaler is dead payload: it is stored in checkpoints (`run_DL.py:58-60`) and loaded (`run_DL.py:27-33`), but inference rebuilds the scaler from current data (`compare_models.py:57`, `cnn_cv.py:48-51`). A data change could silently corrupt checkpoint evaluation.
- Checkpoints do not persist weight decay, batch size, patience, max epochs, or gradient clip.
- `torch.use_deterministic_algorithms(True, warn_only=True)` (`DL_lib.py:144`) does not guarantee cross-machine determinism.
- `evaluate()` has no one-class guard (`DL_lib.py:153-162`); `cnn_cv.py:16-31` needed a separate safe variant.
- LSTM is implemented and reported historically but unused in the final execution path: `run_DL.py:19`.
- Curves use mean seed probabilities while the table averages per-seed PR-AUC: `compare_models.py:73-90`; these are different estimators under one label.
- Deep models use only 5 features and the dataset has 24 parcels; the CNN's small advantage over logistic regression does not strongly justify architectural complexity.
- `requirements.txt` omits `torch`, scikit-learn, matplotlib, and joblib.

#### Missing tests

- No test reproducing the T-sweep from code.
- No test that checkpoint scaler/config is actually used in inference.
- No test for a one-class validation/test subset in `DL_lib.evaluate()`.
- No fresh full-training reproducibility test beyond the 1-epoch smoke test in `tests/test_core.py:104-124`.
- No test for saved hyperparameter completeness.

#### What would increase the score

Provide the missing sweep code, use the saved scaler or remove it, persist full training configuration, add artifact tests, and rerun training after leakage is fixed.

---

### Phase 6 — Spatial and temporal validation: 14/20 — PARTIAL

#### Positive evidence

- Temporal holdout is explicit: train 2017–2022, validation 2023, test 2024–2025 in `src/features/make_label.py:48-49` and `docs/label_definition.md:19-20`.
- Spatial blocking uses KMeans on parcel centroids and leave-one-block-out `GroupKFold`: `validation/spatial_split.py:7-21`.
- A neighbor buffer removes nearby train parcels, and `assert_no_leak()` checks every directed train/test neighbor pair: `validation/spatial_split.py:13-26`.
- The strict CNN validation rebuilds scalers from training parcels, uses training-parcel validation for early stopping, and re-seeds per fold/model: `validation/cnn_cv.py:35-88`.
- Random split is explicitly labeled leaky and shown only for comparison: `validation/run_validation.py:47-49`, `reports/validation_report.md:20-24`.
- Lead-time logic includes a previous-episode guard and unit tests: `validation/leadtime.py:33-54`, `tests/test_core.py:80-101`.
- Report metrics are reproducible from committed CSVs using `validation/make_report.py:29-42`.

Observed strict results from `reports/validation_report.md:13-18,26-34,64-69`:

| Scheme | PR-AUC | ROC-AUC | ROC std | Base rate |
|---|---:|---:|---:|---:|
| random, leaky | 0.597 | 0.902 | 0.024 | 0.126 |
| temporal only | 0.570 | 0.839 | n/a | 0.206 |
| strict D=500 | 0.572 | 0.786 | 0.094 | 0.259 |
| strict D=1000 | 0.570 | 0.781 | 0.098 | 0.259 |

Strict per-fold PR-AUC ranges from 0.423 to 0.643 with only 3–7 test parcels per fold. CNN versus HistGradientBoosting on the same strict folds is 0.572/0.786 versus 0.530/0.762.

#### Critical validation weaknesses

1. **Residual label leakage across boundaries.** Centred smoothing uses future observations, and label horizons cross split boundaries. The 3-week purge is insufficient for the centred 5-week smoother. This is acknowledged in `docs/label_definition.md:26` and `reports/notes.md:329-330`, but not mitigated.

2. **Overlapping sequences inflate apparent sample size.** Windows are generated with stride 1 in `DL_lib.py:38-53`. Fold test sets contain 291–679 windows, but these come from only 3–7 parcels over roughly 97 weeks. Lead-time statistics are also computed on overlapping windows. No episode-level clustering or de-overlap sensitivity analysis is performed.

3. **Strict-fold baselines are incomplete.** `validation/run_leadtime.py:52` runs only HistGradientBoosting; `validation/make_report.py:88-96` compares only CNN versus HistGB. Persistence, NDVI threshold, NDMI rule, logistic regression, and random forest are absent from the strict spatial fold comparison. This matters because the NDMI rule was strong in temporal/expanding tests.

4. **Expanding-window validation is only for baselines.** `src/models/baselines/eval_expanding.py` is outside phase 6 and not called by `run_validation.py` or `run_leadtime.py`. No expanding-window CNN or expanding-window strict-spatial scheme exists.

5. **Small, non-independent spatial blocks.** Five KMeans blocks from 24 correlated parcels cannot support strong geographic generalization claims. The report itself acknowledges this in `reports/notes.md:320-322`.

6. **Documentation contradicts computed buffer behavior.** `reports/notes.md:164-165`, `:217`, and `:321`, plus `reports/validation_report.md:24`, say the D=500 buffer removed few or no parcels. Independent recomputation found D=500 dropped one train parcel in folds 0–3; D=1000 dropped 1, 1, 2, 4, and 0 train parcels. The leakage assertions still pass, but the documentation is wrong.

7. **Leakage attribution is indicative, not causal.** `reports/validation_report.md:22` assigns 0.06 ROC-AUC to temporal leakage and 0.05 to spatial leakage, but the compared splits use different test sets and base rates. `reports/notes.md:211-212` acknowledges this caveat.

8. **Lead time is capped at 3 weeks** under `LOOKBACK_WEEKS=0` (`validation/leadtime.py:13-15`). The 4-week lookback raises mean lead to 3.62 weeks but keeps the same false-alarm rate; early alarms are counted as false alarms for the 3-week target, which is disclosed but limits interpretability.

9. **Threshold transfer is unstable.** False-alarm rate varies by fold from about 0.09 to 0.49 (`reports/notes.md:325`), undermining operational alert claims.

10. **Ablation on strict folds is weak.** The tabular “3 seeds” in `reports/tabular_spatial.csv` are identical because HistGradientBoosting is deterministic with fixed seeds; the reported seed mean is cosmetic.

#### Missing tests

- No test that label windows never cross split boundaries.
- No episode-level or blocked-bootstrap uncertainty analysis.
- No strict-fold persistence/NDMI/logreg/RF comparison.
- No expanding-window deep-learning validation.
- No sensitivity analysis to different KMeans block seeds or number of blocks.
- No test verifying report claims such as buffer removals.

#### What would increase the score

Rebuild leakage-free labels, evaluate all simple baselines on strict folds, cluster/weight overlapping windows by episode/parcel, repeat spatial partitioning across seeds, and correct buffer documentation.

---

## 4. Scientific and ML evaluation

### Is the prediction target clearly defined?

Yes, computationally. `docs/label_definition.md:3-11` and `src/features/make_label.py:9-12,34-46` define a parcel-week target as stress in any of the next 3 weeks, where stress is a smoothed NDMI anomaly below -1 sigma relative to a train-only parcel/week climatology.

Scientifically, it is only a **proxy**. There are no field measurements, irrigation logs, soil-moisture observations at parcel level, or stress labels. The project does not demonstrate prediction of actual agricultural water stress.

### Is the horizon meaningful?

Three weeks is operationally plausible, but the label definition makes “stress onset” the first `y=1` row plus 3 weeks (`validation/leadtime.py:3-8,41-45`). This is internally consistent, but the reported 3-week lead is capped by construction under the default lookback.

### Are features available at prediction time?

Mostly yes. Current and lagged raw NDVI/NDMI, `z_raw`, seasonal terms, and trailing weather are causal in direction. However:

- The label depends on centred-smoothed NDMI using future observations.
- `onset_row` uses raw NDMI while the label uses smoothed NDMI.
- `z_raw` mixes a raw numerator with smoothed-derived climatology/sigma.

### Is there future information leakage?

Yes. Three concrete paths:

1. Centred Savitzky-Golay smoothing over the full series: `src/features/build_dataset.py:12-15`.
2. Label horizons crossing split boundaries before split assignment: `src/features/make_label.py:40-53`; 144 distinct rows verified.
3. Centred rolling/interpolation during cleaning: `src/features/clean_s2.py:16-24,41-43`.

The project discloses the first path but does not fix it. The second and third are not fully mitigated.

### Are splits scientifically correct?

Partially. Temporal ordering is correct. Strict spatial folds correctly hold out whole blocks and enforce neighbor separation. But label boundaries are contaminated, blocks are tiny, and overlapping windows inflate sample size. Random splitting is correctly treated as a leaky diagnostic only.

### Are class distributions reported?

Yes. `models/baseline_results.csv` reports counts and base rates; `reports/model_comparison.md:5` reports the test base rate; `reports/validation_report.md:13-18` reports base rates by scheme; `reports/notes.md:190-200` reports per-fold base rates. This is a positive.

### Are metrics appropriate for imbalanced classification?

Largely yes. PR-AUC is primary, ROC-AUC is provided, base rates are reported, and PR lift is used when comparing schemes with different base rates. However, threshold-based precision/recall should be interpreted cautiously because thresholds are tuned on validation and transfer poorly across parcels.

### Are baselines sufficiently strong?

Yes for a prototype: persistence, NDVI and NDMI rules, logistic regression, random forest, and HGB are included. The omission of these simple baselines from strict spatial folds is a major gap.

### Are DL models justified by dataset size?

Weakly. There are 24 parcels and highly correlated weekly observations. CNN slightly outperforms logreg on the temporal split (0.568 vs 0.538 PR-AUC) and HistGB on strict folds (0.572 vs 0.530), but differences are within fold variability. GRU does not clearly beat baselines. The complexity is defensible as a comparative academic exercise, not as evidence that recurrence is necessary.

### Are limitations clearly documented?

Unusually good. `docs/label_definition.md:22-28` and `reports/notes.md:318-331` disclose the proxy label, distribution shift, smoothing leak, small folds, threshold instability, and validation uncertainty. Several specific documentation claims are nevertheless inaccurate, notably buffer removals.

---

## 5. Data leakage analysis

| Leakage source | Evidence | Severity | Status |
|---|---|---:|---|
| Centred Savitzky-Golay smoothing uses future NDMI/NDVI | `src/features/build_dataset.py:12-15`; disclosed at `docs/label_definition.md:26` | High | Documented, not fixed |
| Label horizon crosses train/val/test before split assignment | `src/features/make_label.py:40-53`; 144 distinct rows verified | High | Not fixed |
| Onset flag uses raw NDMI while label uses smoothed NDMI | `src/features/make_features.py:25,61` vs `make_label.py:34-42`; 461 rows, 4.34% | Medium-high | Not fixed |
| Centred rolling medians and two-sided interpolation during cleaning | `src/features/clean_s2.py:16-24,41-43` | Medium | Not fixed |
| Random row split leaks parcels/dates | `validation/cnn_cv.py:90-117` | High | Intentional diagnostic only |
| Same parcels in temporal train/val/test | `docs/label_definition.md:19-20`; `run_DL.py:36-67` | High | Addressed only in strict validation |
| Overlapping T=16 windows with stride 1 | `DL_lib.py:38-53` | Medium-high | Not addressed |
| Scaler fitted on train only | `DL_lib.py:56-72`; `cnn_cv.py:48-51` | Mitigated | Correct |
| Early stopping uses train-parcel validation only | `cnn_cv.py:78`; `validation/leadtime.py:61` | Mitigated | Correct in strict validation |
| Test threshold tuning | None found | Mitigated | Correct |

---

## 6. Reproducibility assessment

### What is reproducible in this environment

- Parcel preparation logic reproduces committed parcel attributes in memory.
- `python -B -m unittest discover -s tests -v` ran 8 tests in 2.685s; all passed.
- Saved baseline models reproduce `models/baseline_results.csv` exactly.
- Saved GRU/CNN checkpoints reproduce `models/deep/dl_T16_final_test_results.csv` exactly.
- Report aggregates reproduce from committed CSVs.
- Fixed seeds are used for DL models (`run_DL.py:22`, `DL_lib.py:140-144`) and spatial KMeans (`spatial_split.py:7-11`).

### What is not reproducible

- Sentinel-2 acquisition and raster QA: no raw rasters exist and `zarr` import fails in this environment.
- Full rebuild of `timeseries.parquet` from repository inputs: `data/interim` is absent and the committed series came from a separate GEE export path (`src/data/README.md:79-81`).
- T-length sweep: CSVs exist but generating code does not.
- Diagnostics table in `reports/notes.md:42-56`: script explicitly absent and used a 3-day purge.
- Clean-environment installation: `requirements.txt:1-13` omits `numpy`, `scikit-learn`, `scipy`, `joblib`, `torch`, and `matplotlib`, all directly imported by project code.
- Byte-for-byte DL reproducibility across machines: deterministic mode is `warn_only=True` and versions are unpinned.

### Environment and dependency verdict

**FAIL.** The documented command `python -m pip install -r requirements.txt` followed by the README workflow (`README.md:39-80`) cannot execute phases 4–6 on a clean machine. The current prepared environment has the missing packages, which is why artifacts could be verified, but that is not repository reproducibility.

Additional inconsistencies:

- `README.md:27` says parcel and processed data are in Git, but `.gitignore:6-7` excludes `parcels.parquet` and `parcels.geojson`.
- No lock file, Python patch pin, CUDA/CPU torch specification, or environment manifest.
- Many scripts use root-relative hard-coded paths and require execution from the repository root (`README.md:41`).
- `make_report.py:11-13,34-36` silently skips missing input CSVs, allowing a partial report to be generated.

---

## 7. Critical bugs

1. **Zarr import failure in the current Windows environment.** Verified error: `ImportError: DLL load failed while importing zstd: An Application Control policy has blocked this file.` This blocks `download_s2.py`, `zonal_stats.py`, and `check_s2.py` as written here.

2. **Incomplete `requirements.txt`.** Direct imports of scikit-learn, torch, matplotlib, joblib, numpy, and scipy are undeclared.

3. **Boundary-crossing labels.** The 3-week forward target is computed before split assignment; 72 train and 72 validation rows use future-period stress states.

4. **Centred smoothing leakage.** The label's smoothed NDMI uses future observations despite a 3-week purge.

5. **Onset/label inconsistency.** Onset is defined from raw NDMI while the label uses smoothed NDMI; 4.34% of rows disagree.

6. **Documentation contradicts validation behavior.** Reports claim D=500 removed no parcels, but independent recomputation shows one train parcel dropped in four of five folds.

7. **Missing provenance and code.** No raw rasters, no interim tables, no T-sweep generator, and an unreproducible diagnostics table.

---

## 8. Major weaknesses

- The target is a NDMI proxy, not measured water stress.
- Only 24 parcels from one region support all generalization claims.
- Strict spatial folds contain only 3–7 test parcels.
- Overlapping windows are treated as independent samples in headline row counts.
- Strict spatial validation omits persistence and NDMI/NDVI simple baselines.
- Expanding-window validation exists only for baselines, not DL or strict spatial folds.
- Weather is one ERA5 point shared by all parcels, so it has limited spatial information.
- CNN gains over strong baselines are small relative to fold uncertainty.
- Several result files are stale or orphaned (`models/dl_T16_final_test_results.csv`, T-sweep CSVs).
- Saved checkpoint scalers are not used during inference.
- Module-level side effects and bare imports make scripts fragile outside their intended launch context.

---

## 9. Minor improvements

- Pin package versions and add a CPU/GPU-specific torch installation path.
- Add `__init__.py` files or convert scripts into proper packages with CLI entry points.
- Replace hard-coded paths with configuration files and CLI arguments.
- Add structured logging instead of print statements.
- Remove or clearly archive stale result files.
- Add `pytest`/`unittest` coverage for label, feature, baseline, and report-generation functions.
- Correct ROC-AUC 0.824 values in `reports/notes.md:120-121` to the artifact-backed 0.822/0.821.
- Correct buffer-removal statements in `reports/notes.md` and `reports/validation_report.md`.
- Clarify that “mean over 3 seeds” for deterministic tabular CV is cosmetic.
- Add a manifest linking each report number to its generating script and input artifact.

---

## 10. Missing components

- Raw Sentinel-2 Zarr/GeoTIFF raster stores.
- Successful `check_s2.py` execution evidence.
- `data/interim/s2_series.parquet`, `s2_clean.parquet`, and `era5_daily.parquet`.
- Ground-truth water-stress measurements or irrigation records.
- Field-verified crop labels.
- Code that generated the T=8/12/16/24/30 result CSVs.
- Diagnostics script referenced in `reports/notes.md:44-45`.
- Strict-fold persistence, NDVI-rule, NDMI-rule, logreg, and RF results.
- Expanding-window DL validation.
- Episode-level or parcel-clustered uncertainty analysis.
- Clean-environment setup script or lock file.
- Artifact contract tests for saved models and checkpoints.

---

## 11. Exact file references

### Data and documentation

- `README.md:10-21` — phase status claims.
- `README.md:39-51` — install instructions and Smart App Control note.
- `README.md:53-87` — documented run order.
- `docs/problem_statement.md:10-31` — problem definition and metrics.
- `docs/label_definition.md:3-11` — label rule.
- `docs/label_definition.md:19-28` — split and known limitations.
- `.gitignore:4-10` — ignored raw/interim/parcels/models.
- `requirements.txt:1-13` — incomplete dependency list.

### Phase 1

- `src/data/prepare_parcels.py:21-44` — geometry/ID helpers.
- `src/data/prepare_parcels.py:47-64` — input reading.
- `src/data/prepare_parcels.py:67-98` — duplicate detection.
- `src/data/prepare_parcels.py:101-154` — geometry cleaning and area.
- `src/data/prepare_parcels.py:167-193` — outputs.

### Phase 2

- `src/data/download_s2.py:10-27` — bands, baseline offset, SCL classes.
- `src/data/download_s2.py:27-58` — grid, reflectance, masking.
- `src/data/download_s2.py:61-104` — STAC load and Zarr write.
- `src/data/check_s2.py:54-141` — raster QA.
- `src/data/merge_s2.py:13-30` — GEE CSV merge.
- `src/data/download_era5.py:18-67` — single-point ERA5 export.
- `src/data/merge_era5.py:17-38` — weather unit conversion.
- `src/data/README.md:79-90` — provenance and output caveats.

### Phase 3

- `src/features/zonal_stats.py:29-70` — rasterization and indices.
- `src/features/clean_s2.py:16-43` — non-causal cleaning.
- `src/features/build_dataset.py:12-27` — centred smoothing and weather merge.
- `src/features/make_label.py:18-42` — climatology, sigma, label.
- `src/features/make_label.py:40-53` — forward target and split.
- `src/features/make_features.py:23-67` — features and onset flag.
- `src/features/compare_labels.py:1-153` — duplicated label comparison.

### Phase 4

- `src/models/baselines/common.py:4-37` — constants, persistence, NDVI rule, purge.
- `src/models/baselines/train_baseline.py:25-47` — models and training.
- `src/models/baselines/train_baseline.py:60-85` — thresholding and metrics.
- `src/models/baselines/eval_expanding.py:42-69` — expanding-window evaluation.
- `models/baseline_results.csv:1-25` — baseline results.
- `models/expanding_results.csv:1-19` — expanding results.

### Phase 5

- `src/models/DL_models/DL_lib.py:16-72` — features, windows, split/scaler.
- `src/models/DL_models/DL_lib.py:94-136` — GRU/LSTM/CNN.
- `src/models/DL_models/DL_lib.py:140-197` — seeds, training, early stopping.
- `src/models/DL_models/run_DL.py:19-67` — final training and checkpoints.
- `src/models/DL_models/tune_DL.py:21-65` — tuning.
- `src/models/compare_models.py:37-80` — model comparison.
- `models/deep/dl_T16_final_test_results.csv:1-7` — saved DL scores.
- `models/deep/best_config.json:1-17` — chosen config.

### Phase 6

- `validation/spatial_split.py:7-26` — blocks, buffer, leak assertion.
- `validation/cnn_cv.py:16-88` — fold evaluation.
- `validation/cnn_cv.py:90-117` — deliberately leaky random split.
- `validation/leadtime.py:18-72` — threshold and lead time.
- `validation/run_validation.py:26-60` — split schemes and summary.
- `validation/run_leadtime.py:28-54` — strict rerun, lead time, tabular baseline.
- `validation/tabular_cv.py:15-35` — HGB strict baseline.
- `validation/make_report.py:29-98` — report generation.
- `reports/validation_report.md:13-69` — final validation numbers.
- `reports/notes.md:42-56,79-123,150-230,301-331` — experiment notes and limitations.

---

## 12. Test results and limitations

### Tests actually executed

1. **Unit test suite**

   ```text
   python -B -m unittest discover -s tests -v
   Ran 8 tests in 2.685s
   OK
   ```

   Covered helpers: zonal means, purge, persistence, spatial fold no-leak invariant, lead-time logic, and a 1-epoch DL save/reload smoke test (`tests/test_core.py:34-124`).

2. **Parcel artifact verification**

   - 24 valid polygons, EPSG:32629, zero duplicate IDs, zero overlaps, 1141.079 ha.
   - In-memory rerun of `prepare()` matched committed crop and area exactly.

3. **Processed data consistency**

   - Row counts, key subsets, date ranges, zero nulls, zero duplicate keys, exact value agreement across tables.
   - Train-only sigma verified.
   - 144 boundary-crossing label rows verified.
   - 461 onset/label mismatch rows verified.

4. **Saved model reproduction**

   - All three joblib baseline models loaded and reproduced PR-AUC/ROC-AUC exactly.
   - All six `.pt` checkpoints loaded and reproduced PR-AUC/ROC-AUC exactly.

5. **Environment probe**

   - `zarr` import fails with Application Control DLL block.
   - `rasterio` imports; `netCDF4` and `h5netcdf` are absent.

### Tests not executed

- Full `download_s2.py`, `check_s2.py`, `zonal_stats.py`, `clean_s2.py`, `build_dataset.py`, `make_label.py`, `make_features.py`, `train_baseline.py`, `eval_expanding.py`, `tune_DL.py`, `run_DL.py`, `compare_models.py`, and validation scripts were **not rerun**, because they would either require network/large data or overwrite existing artifacts.
- No real raster data validation was possible.
- No full DL retraining was performed.

---

## 13. Final readiness assessment

### Final verdict questions

1. **Is the project technically functional?**  
   Partially. The processed-data, baseline, DL inference, and validation-report layers function in this prepared environment. The Sentinel-2/Zarr layer does not execute here and cannot be validated from the repository.

2. **Are all six phases implemented?**  
   Yes, in the sense that code and artifacts exist for all six.

3. **Are all six phases successfully validated?**  
   No. Phases 4 and 5 are strongly validated through saved-artifact reproduction. Phase 1 is validated at the data-artifact level. Phases 2, 3, and 6 are only partially validated and contain unresolved leakage or evidence gaps.

4. **Is the data pipeline reproducible?**  
   No. A clean clone cannot install all dependencies from `requirements.txt`, lacks raw/interim raster data, and the Zarr import path fails in this environment.

5. **Are the ML experiments scientifically reliable?**  
   Only conditionally. Results are numerically genuine and reproducible from artifacts, but the target is a proxy and label/smoothing leakage affects interpretation.

6. **Is validation strong enough to support generalization claims?**  
   Not for strong claims. Strict spatial+temporal validation is a real strength, but 24 parcels, 5 tiny blocks, overlapping windows, incomplete strict baselines, and residual leakage limit the claim to “promising prototype evidence.”

7. **Is the project suitable for an academic PFE presentation?**  
   Yes, if presented honestly as an intermediate/advanced academic prototype with explicit limitations. It is not suitable as research-grade evidence of operational water-stress prediction.

8. **What are the five most critical problems?**  
   1. Proxy NDMI label rather than measured water stress.  
   2. Future-information leakage from centred smoothing and boundary-crossing label horizons.  
   3. Sentinel-2 raster/Zarr phase unverified and blocked in this environment.  
   4. Incomplete dependency specification and non-reproducible clean install.  
   5. Validation independence overstated: tiny blocks, overlapping windows, missing strict baselines, and documentation contradictions.

9. **What should I fix first?**  
   Rebuild the label pipeline so no label uses future observations and no label horizon crosses a split boundary: use a causal smoother or purge the combined smoothing-plus-horizon window before assigning splits. Then regenerate `labeled.parquet`, `features.parquet`, all models, and all validation metrics. After that, fix dependencies and make the raster provenance executable.

10. **What is the realistic overall score out of 100?**  
   **67/100.**

### Classification

**Intermediate level**, with advanced-academic surface area. It is not a research-oriented project because the central target is unvalidated, the pipeline is not cleanly reproducible, and the validation does not fully eliminate leakage or establish independent generalization.

---

## 14. Final note

The reported metrics are not fabricated: they were reproduced from saved artifacts. The issue is not result invention; it is that the results answer a narrower and leakier question than the project claims. The honest headline is: *a NDMI-anomaly-proxy early-warning prototype on 24 Moroccan orchard parcels, with promising but uncertainty-heavy strict spatial/temporal validation.* That framing is defensible. Claims of validated real water-stress detection or robust geographic generalization are not.

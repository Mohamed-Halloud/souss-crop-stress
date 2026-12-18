# Souss crop stress

Early warning of crop water stress for orchards in the Souss region (Morocco), from Sentinel-2 time
series. For each parcel and week, the models predict whether water stress will appear in the next 3 weeks.

- [Problem statement](docs/problem_statement.md): area, task, metrics, roles
- [Label definition](docs/label_definition.md) and [comparison of two labels](reports/label_comparison.md)
- [Modelling notes](reports/notes.md) and [validation report](reports/validation_report.md)

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Setup and problem definition | done |
| 2 | Parcels and Sentinel-2 download | done |
| 3 | NDVI / NDMI time series and label | done |
| 4 | Baselines | done |
| 5 | GRU and 1D CNN | code done, run the commands below to create the saved models and curves |
| 6 | Spatial and temporal validation | done, run the commands below to add the 4-week lookback lead time |
| 7 | Dashboard and alerts (`app/`) | not started |
| 8 | Seasonal refresh pipeline | not started |

## Layout

```
app/         dashboard (phase 7, empty for now)
data/        parcels/ and processed/ are in git, raw/ and interim/ are not
docs/        problem statement, label definition
models/      baseline models and scores, deep/ for the GRU and CNN
notebooks/   01_eda.ipynb, feature_eng.ipynb
reports/     validation report, notes, score tables, figures/
src/data/        parcels, Sentinel-2 and ERA5 download
src/features/    zonal statistics, cleaning, label, features
src/models/      baselines/, DL_models/, compare_models.py
tests/       quick checks of the code
validation/  spatial and temporal validation, lead time, report
```

## Install

Python 3.13. Run every command from the repository root.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux, macOS
python -m pip install -r requirements.txt
```

On Windows, Smart App Control can block the PyTorch and Zarr libraries ("An Application Control policy
has blocked this file"). Use another machine, or Colab, in that case.

## Run: models and validation

The weekly time series is in git, so this part needs no download.

```bash
# 1. parcels and quick checks
python src/data/prepare_parcels.py
python -m unittest discover -s tests

# 2. label and features
python src/features/make_label.py
python src/features/make_features.py
python src/features/compare_labels.py

# 3. baselines
python src/models/baselines/train_baseline.py
python src/models/baselines/eval_expanding.py

# 4. GRU and 1D CNN (tune_DL.py is the longest step)
python src/models/DL_models/tune_DL.py
python src/models/DL_models/run_DL.py
python src/models/compare_models.py

# 5. validation
python validation/neighbors.py
python validation/run_validation.py
python validation/run_leadtime.py
```

| Step | Main outputs |
|---|---|
| 2 | `data/processed/labeled.parquet`, `features.parquet`, `reports/label_comparison.md` |
| 3 | `models/*.joblib`, `models/baseline_results.csv`, `models/expanding_results.csv` |
| 4 | `models/deep/` (weights, logs, tuning), `reports/model_comparison.md`, `reports/figures/` |
| 5 | `reports/validation_report.md` and the CSV files it is built from |

## Run: rebuild the time series from raw data (optional)

Downloads several GB of imagery and needs a free Google Earth Engine account for the weather. See
[src/data/README.md](src/data/README.md).

## Reproducibility

Seeds are fixed (0, 1, 2 for the deep models). The baselines give the same scores on every run. Deep
model scores can differ slightly between machines and PyTorch versions.

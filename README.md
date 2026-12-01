# Souss crop stress

Phase 2 parcel preparation for the Souss crop-stress pipeline. The shared CRS for all projected data is EPSG:32629 (WGS 84 / UTM zone 29N).

## Layout

- `src/data/prepare_parcels.py` — merges and cleans raw parcel polygons.
- `src/data/clean_s2.py`, `src/data/merge_s2.py` — placeholders for the Sentinel-2 stage; no implementation yet.
- `data/parcels/parcels_raw.geojson`, `data/parcels/parcels_raw23.geojson` — raw polygon inputs (WGS84).
- `data/parcels/parcels.parquet` — generated parcel table, EPSG:32629.
- `data/parcels/parcels.geojson` — generated viewing copy, WGS84.
- `notebooks/explore_s2.ipynb` — empty exploration notebook.

## Install

Python 3.13 is used in this project.

```bash
python -m pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python src/data/prepare_parcels.py
```

Options:

```bash
python src/data/prepare_parcels.py --shrink 10 --min-area 0.5
python src/data/prepare_parcels.py --input data/parcels/parcels_raw.geojson data/parcels/parcels_raw23.geojson --outdir data/parcels
```

The script resolves its project root from its own location, so it also works when invoked by absolute path from another working directory.

## Output contract

`data/parcels/parcels.parquet` has exactly these columns:

| column | type | description |
| --- | --- | --- |
| `parcel_id` | string | unique parcel identifier |
| `crop` | string | crop class (`orchard` in the current inputs) |
| `area_ha` | float | post-shrink area in hectares |
| `geometry` | Polygon | valid, non-empty polygon in EPSG:32629 |

Duplicates with IoU >= 0.9 are collapsed; the later input wins and missing attributes are back-filled from the earlier one. Geometries are repaired, split into polygons, reprojected, shrunk by 10 m by default, and pieces under 0.5 ha are dropped.

`data/parcels/parcels.geojson` is the same table in WGS84 for map viewers.

## Not yet implemented

There is no raster ingestion yet: `data/raw/s2_rasters/s2_<year>.zarr` and `data/processed/timeseries.parquet` are expected by the shared contract but are not produced by this repository yet. The `clean_s2.py` and `merge_s2.py` modules are empty placeholders.

## Checks

```bash
python -m compileall -q app models src
python -m unittest discover
python src/data/prepare_parcels.py
```

No unit tests are present in the repository; the commands above verify syntax, discovery and the parcel stage.

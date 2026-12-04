## Data acquisition (Phase 2)

Prepares the orchard parcels and downloads cloud-masked Sentinel-2 rasters.
Run all commands from the repository root.

### Requirements

```bash
pip install geopandas shapely pyarrow pystac-client planetary-computer odc-stac xarray rioxarray zarr dask
```

(Also listed in `requirements.txt`.) No account is needed: Planetary Computer assets are signed automatically.

### Inputs

| File | Content |
|---|---|
| `data/parcels/parcels_raw.geojson` | First polygons, exported from GEE |
| `data/parcels/parcels_raw23.geojson` | Polygons added later at geojson.io |

Each feature has `parcel_id` and `crop`. Both files are merged.

### Run order

**1. Prepare the parcels**

```bash
python src/data/prepare_parcels.py
```

- Merges both files. A polygon present in both (overlap ≥ 90 %) is kept once; the later file wins.
- Fixes invalid geometry, splits MultiPolygons (`P03` becomes `P03_1`, `P03_2`), reprojects to EPSG:32629.
- Shrinks edges by 10 m (`--shrink`) and drops pieces under 0.5 ha (`--min-area`).
- Output: `data/parcels/parcels.parquet` (columns `parcel_id`, `crop`, `area_ha`, `geometry`) and `data/parcels/parcels.geojson` (WGS84, for viewing on geojson.io).

Read the printed warnings: removed parcels, overlaps, `unknown` crops.

**2. Download Sentinel-2 (one year first, then all)**

```bash
python src/data/download_s2.py --years 2023
python src/data/download_s2.py --years 2021 2022 2023 2024 2025
```

- Queries Planetary Computer (`sentinel-2-l2a`, scene cloud cover < 80 %, change with `--max-cloud`).
- Loads B04, B08, B11 and SCL on a 20 m grid in EPSG:32629. The grid is computed from the parcels, so it is identical every year.
- Scenes of the same day are merged into one image.
- Reflectance = (DN − 1000) / 10000 for dates from 2022-01-25 (processing baseline 04.00), DN / 10000 before. DN 0 is nodata.
- Pixels with SCL classes 0, 1, 3, 8, 9, 10, 11 (no data, defective, cloud shadow, cloud, cirrus, snow) are set to NaN. SCL itself is kept as `uint8`.
- Output: `data/raw/s2_rasters/s2_<year>.zarr`. Existing years are skipped; use `--overwrite` to redo one.

A full year takes several minutes, depending on the connection. Do not interrupt it: the file is written to a temporary folder and only renamed when the download is complete.

**3. Check the rasters**

```bash
python src/data/check_s2.py
```

Must end with `ALL CHECKS PASSED`. It checks at least 2 years, same CRS, grid and extent in every file, reflectance range, brightness consistency between years (baseline offset), valid dates per month and NDVI inside each parcel. The last table shows mean NDVI per parcel for one month (`--month`, default 5): compare a few parcels with the GEE series by hand.

### Outputs

| Path | In git? |
|---|---|
| `data/parcels/parcels.parquet`, `parcels.geojson` | yes |
| `data/raw/s2_rasters/s2_<year>.zarr` | **no** (large, listed in `.gitignore`) |

The rasters are regenerated with step 2, or shared outside git.

### Notes and limits

- Cloud masking uses the SCL layer only; thin haze and cloud edges can remain, so single dates can be noisy (smoothed in Phase 3).
- Parcels under about 2 ha have few pixels at 20 m and give noisier NDVI.
- Parcel IDs must keep the same type (string) in every table.
"""Zonal statistics: one NDVI / NDMI value per parcel and date from the Sentinel-2 Zarr files.

This is the open, reproducible path from the STAC download (download_s2.py) to the parcel time series:

    download_s2.py -> data/raw/s2_rasters/s2_<year>.zarr
    zonal_stats.py -> data/interim/s2_series.parquet     (parcel_id, date, NDVI, NDMI, valid_frac)
    clean_s2.py    -> data/interim/s2_clean.parquet
    build_dataset.py -> data/processed/timeseries.parquet

Indices (reflectance already cloud-masked with SCL by download_s2.py):
    NDVI = (B08 - B04) / (B08 + B04)
    NDMI = (B08 - B11) / (B08 + B11)   (also called NDWI of Gao, the water index of the cahier)

A parcel-date is kept only if at least --min-valid of its pixels are cloud free.

Run from the repository root: python src/features/zonal_stats.py
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

TARGET_CRS = "EPSG:32629"


def parcel_raster(parcels, ds):
    """Integer image: index+1 of the parcel covering each pixel centre, 0 elsewhere."""
    from rasterio import features
    from rasterio.transform import from_origin

    res_x = abs(float(ds.x.values[1] - ds.x.values[0]))
    res_y = abs(float(ds.y.values[1] - ds.y.values[0]))
    transform = from_origin(float(ds.x.values[0]) - res_x / 2,
                            float(ds.y.values[0]) + res_y / 2, res_x, res_y)
    shapes = [(g, i + 1) for i, g in enumerate(parcels.geometry)]
    return features.rasterize(shapes, out_shape=(ds.sizes["y"], ds.sizes["x"]),
                              transform=transform, fill=0, dtype="int32")


def zonal_means(ds, parcels, min_valid=0.5):
    """Mean NDVI / NDMI per parcel and date. ds has B04, B08, B11 (time, y, x)."""
    pid = parcel_raster(parcels, ds)
    red, nir, swir = (ds[b].values.astype("float64") for b in ("B04", "B08", "B11"))
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)
        ndmi = (nir - swir) / (nir + swir)
    dates = pd.DatetimeIndex(ds.time.values).normalize()

    rows = []
    for k, parcel_id in enumerate(parcels["parcel_id"]):
        m = pid == k + 1
        n_px = int(m.sum())
        if n_px == 0:
            print(f"WARNING: parcel {parcel_id} covers no pixel, skipped")
            continue
        v_ndvi, v_ndmi = ndvi[:, m], ndmi[:, m]
        ok = np.isfinite(v_ndvi) & np.isfinite(v_ndmi)
        frac = ok.sum(axis=1) / n_px
        with np.errstate(invalid="ignore"):
            mean_ndvi = np.where(ok, v_ndvi, 0).sum(axis=1) / ok.sum(axis=1)
            mean_ndmi = np.where(ok, v_ndmi, 0).sum(axis=1) / ok.sum(axis=1)
        keep = frac >= min_valid
        rows.append(pd.DataFrame({
            "parcel_id": str(parcel_id), "date": dates[keep],
            "NDVI": mean_ndvi[keep], "NDMI": mean_ndmi[keep], "valid_frac": frac[keep],
        }))
    return pd.concat(rows, ignore_index=True)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rasters", type=Path, default=root / "data/raw/s2_rasters")
    parser.add_argument("--parcels", type=Path, default=root / "data/parcels/parcels.parquet")
    parser.add_argument("--out", type=Path, default=root / "data/interim/s2_series.parquet")
    parser.add_argument("--min-valid", type=float, default=0.5,
                        help="minimum share of cloud-free pixels in the parcel")
    args = parser.parse_args()

    import xarray as xr

    files = sorted(args.rasters.glob("s2_*.zarr"))
    if not files:
        sys.exit(f"ERROR: no s2_<year>.zarr in {args.rasters}. Run download_s2.py first.")
    parcels = gpd.read_parquet(args.parcels).to_crs(TARGET_CRS).reset_index(drop=True)

    parts = []
    for f in files:
        ds = xr.open_zarr(f)
        part = zonal_means(ds, parcels, args.min_valid)
        print(f"{f.name}: {ds.sizes['time']} dates -> {len(part)} parcel-dates kept")
        parts.append(part)

    out = (pd.concat(parts, ignore_index=True)
             .groupby(["parcel_id", "date"], as_index=False)[["NDVI", "NDMI", "valid_frac"]].mean()
             .sort_values(["parcel_id", "date"]))
    ids = pd.to_numeric(out["parcel_id"], errors="coerce")
    if ids.notna().all():                      # ids 1..24: integers, as in the committed tables
        out["parcel_id"] = ids.astype("int64")
        out = out.sort_values(["parcel_id", "date"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"Saved {args.out}: {len(out)} rows, {out['parcel_id'].nunique()} parcels, "
          f"{out['date'].min().date()} to {out['date'].max().date()}")


if __name__ == "__main__":
    main()

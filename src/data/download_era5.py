"""Download daily ERA5-Land weather for the study area from Google Earth Engine, one CSV per year.

One point is used (centre of the parcels): ERA5-Land pixels are about 11 km wide, so all parcels
share the same weather. The CSV columns are the ones read by merge_era5.py.

A free Earth Engine account and Cloud project are needed. First time only: earthengine authenticate

Run from the repository root: python src/data/download_era5.py --project <your-ee-project>
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

COLLECTION = "ECMWF/ERA5_LAND/DAILY_AGGR"
BANDS = [
    "temperature_2m", "dewpoint_temperature_2m", "total_precipitation_sum",
    "potential_evaporation_sum", "surface_solar_radiation_downwards_sum",
    "u_component_of_wind_10m", "v_component_of_wind_10m", "volumetric_soil_water_layer_1",
]
SCALE_M = 11132  # native ERA5-Land pixel size


def study_point(parcels):
    """Longitude and latitude of the centre of the parcels' bounding box."""
    west, south, east, north = parcels.to_crs("EPSG:4326").total_bounds
    return (west + east) / 2, (south + north) / 2


def download_year(ee, point, year):
    images = ee.ImageCollection(COLLECTION).filterDate(f"{year}-01-01", f"{year + 1}-01-01").select(BANDS)
    table = images.getRegion(point, SCALE_M).getInfo()  # first row = column names
    df = pd.DataFrame(table[1:], columns=table[0])
    df.insert(0, "date", pd.to_datetime(df["time"], unit="ms").dt.strftime("%Y-%m-%d"))
    return df[["date"] + BANDS].sort_values("date")


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True, help="Google Cloud project used by Earth Engine")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2017, 2026)))
    parser.add_argument("--parcels", type=Path, default=root / "data/parcels/parcels.parquet")
    parser.add_argument("--outdir", type=Path, default=root / "data/raw/era5")
    args = parser.parse_args()

    if not args.parcels.exists():
        sys.exit(f"ERROR: {args.parcels} not found. Run prepare_parcels.py first.")

    import ee

    ee.Initialize(project=args.project)
    lon, lat = study_point(gpd.read_parquet(args.parcels))
    point = ee.Geometry.Point([lon, lat])

    args.outdir.mkdir(parents=True, exist_ok=True)
    for year in args.years:
        df = download_year(ee, point, year)
        path = args.outdir / f"era5_series_{year}.csv"
        df.to_csv(path, index=False)
        print(f"[{year}] {len(df)} days -> {path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Render a fixed-geometry hillshade from a GeoTIFF DEM (no PyVista).

Use this to see whether sharp/blurry patches exist in the raster itself
vs. only in the interactive 3D render.

Default light: azimuth 315°, altitude 45° (common GIS defaults).
DEM is reprojected to EPSG:3857 before slopes so hillshade is metric-correct.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rioxarray
import xdem
from PIL import Image

from utils import reproject_to_web_mercator


def main() -> int:
    parser = argparse.ArgumentParser(description="Export hillshade PNG from a DEM GeoTIFF.")
    parser.add_argument(
        "dem_path",
        type=Path,
        help="Path to extracted_dem.tif (or any single-band elevation GeoTIFF).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PNG path (default: <dem_stem>_hillshade_inspect.png next to DEM).",
    )
    parser.add_argument(
        "--azimuth",
        type=float,
        default=315.0,
        help="Sun azimuth in degrees (0=N, 90=E, clockwise). Default: 315.",
    )
    parser.add_argument(
        "--altitude",
        type=float,
        default=45.0,
        help="Sun altitude in degrees above horizon. Default: 45.",
    )
    args = parser.parse_args()

    dem_path = args.dem_path.expanduser().resolve()
    if not dem_path.is_file():
        print(f"Error: file not found: {dem_path}", file=sys.stderr)
        return 1

    out_path = args.output
    if out_path is None:
        out_path = dem_path.parent / f"{dem_path.stem}_hillshade_inspect.png"
    else:
        out_path = out_path.expanduser().resolve()

    print(f"Reading: {dem_path}")
    mosaic = rioxarray.open_rasterio(dem_path).squeeze(drop=True)

    nodata = mosaic.rio.nodata
    vals = mosaic.values.astype(np.float32)
    if nodata is not None:
        vals = np.where(np.isclose(vals, nodata), np.nan, vals)
    vals = np.where(vals <= -9000, np.nan, vals)
    mosaic = mosaic.copy()
    mosaic.values = vals

    print(f"  Shape: {mosaic.shape[1]} x {mosaic.shape[0]}  CRS: {mosaic.rio.crs}")

    dem_data = reproject_to_web_mercator(mosaic)
    if str(dem_data.rio.crs) != str(mosaic.rio.crs):
        print(f"  Reprojected to {dem_data.rio.crs} for hillshade")
    res_x, res_y = dem_data.rio.resolution()
    print(f"  Resolution (projected): {abs(res_x):.2f} m, {abs(res_y):.2f} m")

    dem = xdem.DEM.from_array(
        dem_data.values.squeeze(),
        transform=dem_data.rio.transform(),
        crs=dem_data.rio.crs,
    )

    print(f"Hillshade: azimuth={args.azimuth}°, altitude={args.altitude}°")
    hillshade = xdem.terrain.hillshade(
        dem,
        azimuth=args.azimuth,
        altitude=args.altitude,
    )
    hs = hillshade.data.squeeze().astype(np.float32)
    nan_count = np.isnan(hs).sum()
    if nan_count:
        print(f"  Hillshade NaN pixels: {nan_count:,}")
    hs = np.nan_to_num(hs, nan=np.nanmax(hs) if np.any(~np.isnan(hs)) else 1.0)

    hmin, hmax = float(hs.min()), float(hs.max())
    if hmax > hmin:
        u8 = ((hs - hmin) / (hmax - hmin) * 255.0).astype(np.uint8)
    else:
        u8 = np.full_like(hs, 128, dtype=np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="L").save(out_path)
    print(f"Saved: {out_path}")
    print()
    print("Interpretation:")
    print("  If this image shows the same sharp/blurry patches as the mesh render,")
    print("  the cause is in the DEM (source quality, mosaic seams, etc.), not PyVista.")
    print("  If this image looks uniformly detailed, the mesh pipeline is suspect.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

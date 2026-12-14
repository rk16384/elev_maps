#!/usr/bin/env python3
"""
Post-process a Pitkin LiDAR mosaic so it looks closer to USGS 3DEP 1 m style:

  smooth   — planar Gaussian blur in ground meters (mimics bilinear-smooth DEMS).
  match-grid — warp the Pitkin DEM onto the same grid/CRS as a USGS GeoTIFF
               (same sampling as your extract_dem backup; strongest match).

Examples:
  conda run -n rvt_env python pitkin_dem_postprocess.py smooth \\
    /path/extracted_dem.tif /path/extracted_dem_usgs_like.tif --sigma-m 1.0

  conda run -n rvt_env python pitkin_dem_postprocess.py match-grid \\
    /path/extracted_dem.tif /path/extracted_dem_usgs_backup.tif \\
    /path/pitkin_on_usgs_grid.tif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from dem_raster_utils import meters_per_pixel_from_raster, smooth_valid_gaussian


def cmd_smooth(args: argparse.Namespace) -> int:
    inp = args.input.expanduser().resolve()
    out = args.output.expanduser().resolve()
    with rasterio.open(inp) as src:
        px_x, px_y = meters_per_pixel_from_raster(src)
        data = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
            data = np.where(np.isclose(data, nodata), np.nan, data)
        data[data <= -9000] = np.nan
        smoothed = smooth_valid_gaussian(
            data, sigma_m=args.sigma_m, px_m_x=px_x, px_m_y=px_y
        )
        profile = src.profile.copy()
        profile.update(dtype="float32", nodata=np.nan, compress="lzw", tiled=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(smoothed, 1)
    print(f"Wrote {out}")
    return 0


def cmd_match_grid(args: argparse.Namespace) -> int:
    pitkin = args.pitkin.expanduser().resolve()
    reference = args.reference.expanduser().resolve()
    out = args.output.expanduser().resolve()
    with rasterio.open(reference) as ref:
        dst_crs = ref.crs
        dst_transform = ref.transform
        w, h = ref.width, ref.height
        kwargs = ref.meta.copy()
        kwargs.update(
            dtype="float32",
            count=1,
            nodata=np.nan,
            compress="lzw",
            tiled=True,
            BIGTIFF="IF_SAFER",
        )
        dest = np.empty((h, w), dtype=np.float32)
        with rasterio.open(pitkin) as src:
            data = src.read(1).astype(np.float32)
            src_nodata = src.nodata
            if src_nodata is not None and not (
                isinstance(src_nodata, float) and np.isnan(src_nodata)
            ):
                data = np.where(np.isclose(data, src_nodata), np.nan, data)
            data[~np.isfinite(data)] = np.nan
            reproject(
                source=data,
                destination=dest,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
        if args.sigma_m and args.sigma_m > 0:
            px_x, px_y = meters_per_pixel_from_raster(ref)
            dest = smooth_valid_gaussian(
                dest, sigma_m=args.sigma_m, px_m_x=px_x, px_m_y=px_y
            )
        out.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out, "w", **kwargs) as dst:
            dst.write(dest, 1)
    print(f"Wrote {out} (grid matches {reference.name})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Pitkin DEM → USGS-like postprocess")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("smooth", help="Gaussian smooth in ground meters")
    ps.add_argument("input", type=Path)
    ps.add_argument("output", type=Path)
    ps.add_argument(
        "--sigma-m",
        type=float,
        default=1.0,
        help="Gaussian sigma in meters (default 1.0, similar to USGS smoothness on 1 m data).",
    )
    ps.set_defaults(func=cmd_smooth)

    pm = sub.add_parser(
        "match-grid",
        help="Warp Pitkin DEM onto the same CRS/transform/size as a USGS GeoTIFF",
    )
    pm.add_argument("pitkin", type=Path)
    pm.add_argument("reference", type=Path, help="USGS (or any) GeoTIFF defining output grid")
    pm.add_argument("output", type=Path)
    pm.add_argument(
        "--sigma-m",
        type=float,
        default=0.0,
        help="Optional extra Gaussian smooth in meters after warp (0 = off).",
    )
    pm.set_defaults(func=cmd_match_grid)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

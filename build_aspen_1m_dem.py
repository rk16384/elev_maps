#!/usr/bin/env python3
"""
Build a 1m DEM for the Aspen polygon by merging multiple data sources:

  Priority 1: USGS 1m DEM tiles from Colorado AWS (clean, highest resolution)
  Priority 2: USGS 3m raster backup (clean, covers northern portion)
  Priority 3: Pitkin County 2016 LiDAR mosaic — despiked (fills remaining gaps)

The Pitkin LiDAR has severe vegetation/canopy noise (spikes up to 600m above
true ground). A median-deviation despike filter is applied before using it.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge as rio_merge
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.mask import mask as rio_mask
from scipy.ndimage import distance_transform_edt, median_filter
from shapely.geometry import shape, mapping, box
from shapely.ops import transform as shapely_transform
from pyproj import Transformer

from gb_paths import mountains_root

ASPEN_DIR = mountains_root() / "aspen"
TILES_DIR = ASPEN_DIR / "usgs_1m_tiles"
POLYGON_PATH = ASPEN_DIR / "polygon.json"
OUTPUT_PATH = ASPEN_DIR / "extracted_dem.tif"
WORK_DIR = ASPEN_DIR / "build_tmp"

PITKIN_PATH = ASPEN_DIR / "backuptifs" / "extracted_dem_usgs_style_1m.tif"
USGS_3M_PATH = ASPEN_DIR / "backuptifs" / "extracted_dem_usgs_backup_20260324_223126.tif"


def load_polygon():
    with open(POLYGON_PATH) as f:
        gj = json.load(f)
    return shape(gj["features"][0]["geometry"])


def collect_1m_tiles() -> list[Path]:
    tifs = sorted(
        p for p in TILES_DIR.iterdir()
        if p.suffix == ".tif" and not p.name.startswith("._")
    )
    scored = []
    for p in tifs:
        with rasterio.open(p) as src:
            data = src.read(1)
            valid = np.isfinite(data) & (data > -9000)
            pct = np.count_nonzero(valid) / data.size
        scored.append((pct, p))
    scored.sort(key=lambda x: -x[0])
    print("USGS 1m tiles (coverage order):")
    for pct, p in scored:
        print(f"  {p.name}  ({pct*100:.1f}% valid)")
    return [p for _, p in scored]


def merge_1m_tiles(tile_paths: list[Path]) -> Path:
    """Merge USGS 1m tiles into one raster in EPSG:26913."""
    print(f"\nMerging {len(tile_paths)} USGS 1m tiles...")
    srcs = [rasterio.open(p) for p in tile_paths]
    try:
        mosaic, out_transform = rio_merge(srcs, method="first")
    finally:
        for s in srcs:
            s.close()

    with rasterio.open(tile_paths[0]) as ref:
        meta = ref.meta.copy()
    meta.update({
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_transform,
        "compress": "lzw",
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
    })

    out = WORK_DIR / "usgs_1m_merged.tif"
    with rasterio.open(out, "w", **meta) as dst:
        dst.write(mosaic)

    with rasterio.open(out) as src:
        data = src.read(1)
        valid = np.isfinite(data) & (data > -9000)
        print(f"  Merged: {data.shape}, {np.count_nonzero(valid)/data.size*100:.1f}% valid")
    return out


def reproject_to_target(src_path: Path, dst_path: Path, dst_crs: str,
                        dst_transform=None, dst_width=None, dst_height=None,
                        resampling=Resampling.bilinear) -> Path:
    """Reproject a raster to a target CRS (and optionally a target grid)."""
    with rasterio.open(src_path) as src:
        if dst_transform is None:
            transform, width, height = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds
            )
        else:
            transform, width, height = dst_transform, dst_width, dst_height

        meta = src.meta.copy()
        meta.update({
            "crs": dst_crs,
            "transform": transform,
            "width": width,
            "height": height,
            "dtype": "float32",
            "nodata": np.nan,
            "compress": "lzw",
            "tiled": True,
            "BIGTIFF": "IF_SAFER",
        })

        dest = np.full((height, width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dest,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=dst_crs,
            resampling=resampling,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )

    with rasterio.open(dst_path, "w", **meta) as dst:
        dst.write(dest, 1)
    return dst_path


def clip_to_polygon_bbox(src_path: Path, polygon, dst_path: Path) -> Path:
    """Clip raster to polygon bbox in its native CRS."""
    with rasterio.open(src_path) as src:
        native_crs = str(src.crs)

    t = Transformer.from_crs("EPSG:4326", native_crs, always_xy=True)
    poly_proj = shapely_transform(t.transform, polygon)
    bbox = poly_proj.bounds
    pad = 100
    clip_box = box(bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)

    with rasterio.open(src_path) as src:
        out_image, out_transform = rio_mask(src, [mapping(clip_box)], crop=True)
        meta = src.meta.copy()
    meta.update({
        "height": out_image.shape[1],
        "width": out_image.shape[2],
        "transform": out_transform,
    })
    with rasterio.open(dst_path, "w", **meta) as dst:
        dst.write(out_image)

    with rasterio.open(dst_path) as src:
        data = src.read(1)
        valid = np.isfinite(data) & (data > -9000)
        print(f"  Clipped: {data.shape}, {np.count_nonzero(valid)/data.size*100:.1f}% valid")
    return dst_path


def despike_raster(path: Path, spike_threshold_m: float = 5.0,
                   median_kernel: int = 7) -> None:
    """
    Remove elevation spikes by replacing pixels that deviate more than
    spike_threshold_m from the local median (computed in a kernel x kernel window).
    Spikes are replaced with the local median value.
    """
    with rasterio.open(path) as src:
        data = src.read(1)
        meta = src.meta.copy()

    valid = np.isfinite(data)
    if not np.any(valid):
        return

    fill_val = float(np.nanmedian(data[valid]))
    filled = np.where(valid, data, fill_val)

    local_med = median_filter(filled, size=median_kernel)
    deviation = np.abs(data - local_med)
    spikes = valid & (deviation > spike_threshold_m)
    n_spikes = np.count_nonzero(spikes)
    n_valid = np.count_nonzero(valid)

    print(f"  Despike: {n_spikes:,} spikes detected ({n_spikes/max(1,n_valid)*100:.2f}% of valid pixels)")
    print(f"    threshold={spike_threshold_m}m, kernel={median_kernel}x{median_kernel}")

    data[spikes] = local_med[spikes]

    with rasterio.open(path, "w", **meta) as dst:
        dst.write(data, 1)


def fill_gaps_from_source(target_path: Path, source_path: Path, label: str) -> None:
    """Fill NaN gaps in target using values from source (reprojected to match target grid)."""
    with rasterio.open(target_path) as tgt:
        target_data = tgt.read(1)
        tgt_meta = tgt.meta.copy()
        tgt_transform = tgt.transform
        tgt_crs = str(tgt.crs)
        tgt_w, tgt_h = tgt.width, tgt.height

    gaps_before = np.count_nonzero(~np.isfinite(target_data))
    if gaps_before == 0:
        print(f"  {label}: no gaps to fill")
        return

    with rasterio.open(source_path) as src:
        fill = np.full((tgt_h, tgt_w), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=fill,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=tgt_transform,
            dst_crs=tgt_crs,
            resampling=Resampling.bilinear,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )

    fill[fill <= -9000] = np.nan
    target_data[target_data <= -9000] = np.nan

    gap_mask = ~np.isfinite(target_data)
    fill_valid = np.isfinite(fill)
    filled = gap_mask & fill_valid
    target_data[filled] = fill[filled]

    gaps_after = np.count_nonzero(~np.isfinite(target_data))
    print(f"  {label}: filled {np.count_nonzero(filled):,} pixels "
          f"({gaps_before - gaps_after:,} gaps closed, {gaps_after:,} remain)")

    with rasterio.open(target_path, "w", **tgt_meta) as dst:
        dst.write(target_data, 1)


def fill_gaps_from_source_despiked(target_path: Path, source_path: Path,
                                    label: str,
                                    spike_threshold_m: float = 5.0,
                                    median_kernel: int = 7) -> None:
    """
    Fill NaN gaps in target from source, but despike the source contribution
    before applying. Only gap pixels are affected — existing data is untouched.
    """
    with rasterio.open(target_path) as tgt:
        target_data = tgt.read(1)
        tgt_meta = tgt.meta.copy()
        tgt_transform = tgt.transform
        tgt_crs = str(tgt.crs)
        tgt_w, tgt_h = tgt.width, tgt.height

    gaps_before = np.count_nonzero(~np.isfinite(target_data))
    if gaps_before == 0:
        print(f"  {label}: no gaps to fill")
        return

    with rasterio.open(source_path) as src:
        fill = np.full((tgt_h, tgt_w), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=fill,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=tgt_transform,
            dst_crs=tgt_crs,
            resampling=Resampling.bilinear,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )

    fill[fill <= -9000] = np.nan

    # Despike the fill data in-place
    fill_valid = np.isfinite(fill)
    if np.any(fill_valid):
        fill_med_val = float(np.nanmedian(fill[fill_valid]))
        fill_tmp = np.where(fill_valid, fill, fill_med_val)
        local_med = median_filter(fill_tmp, size=median_kernel)
        deviation = np.abs(fill - local_med)
        spikes = fill_valid & (deviation > spike_threshold_m)
        n_spikes = np.count_nonzero(spikes)
        print(f"  {label}: despiked {n_spikes:,} noisy pixels in source "
              f"(threshold={spike_threshold_m}m)")
        fill[spikes] = local_med[spikes]

    target_data[target_data <= -9000] = np.nan
    gap_mask = ~np.isfinite(target_data)
    fill_valid = np.isfinite(fill)
    filled = gap_mask & fill_valid
    target_data[filled] = fill[filled]

    gaps_after = np.count_nonzero(~np.isfinite(target_data))
    print(f"  {label}: filled {np.count_nonzero(filled):,} pixels "
          f"({gaps_before - gaps_after:,} gaps closed, {gaps_after:,} remain)")

    with rasterio.open(target_path, "w", **tgt_meta) as dst:
        dst.write(target_data, 1)


def nearest_neighbor_fill(path: Path, max_dist_px: float = 20.0) -> None:
    """Fill remaining small gaps via nearest-neighbor interpolation."""
    with rasterio.open(path) as src:
        data = src.read(1)
        meta = src.meta.copy()

    invalid = ~np.isfinite(data)
    if not np.any(invalid):
        print("  No remaining gaps.")
        return

    dist, indices = distance_transform_edt(invalid, return_distances=True, return_indices=True)
    ni = indices[0].astype(np.intp)
    nj = indices[1].astype(np.intp)

    fill_mask = invalid & (dist <= max_dist_px)
    data[fill_mask] = data[ni[fill_mask], nj[fill_mask]]

    still_invalid = np.count_nonzero(~np.isfinite(data))
    print(f"  NN fill: {np.count_nonzero(fill_mask):,} pixels "
          f"(max_dist={max_dist_px}px), {still_invalid:,} gaps remain")

    with rasterio.open(path, "w", **meta) as dst:
        dst.write(data, 1)


def noise_report(path: Path) -> None:
    """Report noise statistics for the DEM."""
    with rasterio.open(path) as src:
        data = src.read(1)

    valid = np.isfinite(data)
    if not np.any(valid):
        return

    fill_val = float(np.nanmedian(data[valid]))
    filled = np.where(valid, data, fill_val)
    local_med = median_filter(filled, size=5)
    deviation = np.abs(data - local_med)

    dev_valid = deviation[valid]
    print(f"  Noise check (deviation from 5x5 median):")
    print(f"    P95: {np.percentile(dev_valid, 95):.2f}m, "
          f"P99: {np.percentile(dev_valid, 99):.2f}m, "
          f"Max: {dev_valid.max():.2f}m")
    for thresh in [5, 10, 50]:
        n = np.count_nonzero(valid & (deviation > thresh))
        print(f"    >  {thresh}m: {n:,} pixels ({n / np.count_nonzero(valid) * 100:.4f}%)")


def report(path: Path, polygon) -> None:
    """Print final DEM statistics."""
    from rasterio.features import geometry_mask

    with rasterio.open(path) as src:
        data = src.read(1)
        inside = ~geometry_mask([polygon], out_shape=data.shape,
                                transform=src.transform, invert=False)
        valid = np.isfinite(data)
        res_deg = abs(src.transform.a)
        res_m = res_deg * 111320 * math.cos(math.radians(39.13))

        valid_inside = np.count_nonzero(valid & inside)
        total_inside = np.count_nonzero(inside)

        print(f"\n{'=' * 60}")
        print(f"FINAL DEM: {path}")
        print(f"  Shape: {data.shape}")
        print(f"  CRS: {src.crs}")
        print(f"  Resolution: {res_deg:.8f} deg = {res_m:.2f} m/pixel")
        print(f"  Valid (total): {np.count_nonzero(valid):,}/{data.size:,} "
              f"({np.count_nonzero(valid) / data.size * 100:.1f}%)")
        print(f"  Valid (inside polygon): {valid_inside:,}/{total_inside:,} "
              f"({valid_inside / max(1, total_inside) * 100:.1f}%)")
        if np.any(valid):
            print(f"  Elevation range: {np.nanmin(data):.1f} to {np.nanmax(data):.1f} m")
        print(f"  File size: {os.path.getsize(path) / 1024 / 1024:.1f} MB")
        print(f"{'=' * 60}")


def main():
    print("=" * 60)
    print("Building 1m multi-source DEM for Aspen polygon")
    print("  (with Pitkin LiDAR despike)")
    print("=" * 60)

    polygon = load_polygon()
    WORK_DIR.mkdir(exist_ok=True)

    # --- Step 1: Merge USGS 1m tiles ---
    tile_paths = collect_1m_tiles()
    merged_1m = merge_1m_tiles(tile_paths)

    # --- Step 2: Clip merged 1m to polygon bbox ---
    print("\nClipping 1m mosaic to polygon bbox...")
    clipped_1m = clip_to_polygon_bbox(merged_1m, polygon,
                                       WORK_DIR / "usgs_1m_clipped.tif")

    # --- Step 3: Reproject to EPSG:4326 ---
    print("\nReprojecting 1m data to EPSG:4326...")
    reprojected_1m = reproject_to_target(
        clipped_1m, WORK_DIR / "usgs_1m_4326.tif", "EPSG:4326",
    )
    with rasterio.open(reprojected_1m) as src:
        data = src.read(1)
        valid = np.isfinite(data) & (data > -9000)
        print(f"  Reprojected: {data.shape}, "
              f"{np.count_nonzero(valid) / data.size * 100:.1f}% valid")

    # Copy to final output location
    print(f"\nWriting initial output to {OUTPUT_PATH}...")
    shutil.copy2(reprojected_1m, OUTPUT_PATH)

    # --- Step 4: Fill gaps from USGS 3m (clean, high priority) ---
    print("\nFilling gaps from USGS 3m backup (clean)...")
    if USGS_3M_PATH.exists():
        fill_gaps_from_source(OUTPUT_PATH, USGS_3M_PATH, "USGS 3m")
    else:
        print(f"  SKIP: {USGS_3M_PATH} not found")

    # --- Step 5: Fill remaining gaps from any other USGS backups ---
    backup_paths = sorted(ASPEN_DIR.glob("backuptifs/extracted_dem_usgs_backup_*.tif"))
    for bp in backup_paths:
        if bp.resolve() == USGS_3M_PATH.resolve():
            continue
        print(f"\nFilling gaps from {bp.name}...")
        fill_gaps_from_source(OUTPUT_PATH, bp, f"USGS backup ({bp.name})")

    # --- Step 6: Fill remaining gaps from Pitkin LiDAR (despiked) ---
    print("\nFilling gaps from Pitkin LiDAR (with despike filter)...")
    if PITKIN_PATH.exists():
        fill_gaps_from_source_despiked(
            OUTPUT_PATH, PITKIN_PATH, "Pitkin LiDAR (despiked)",
            spike_threshold_m=5.0,
            median_kernel=7,
        )
    else:
        print(f"  SKIP: {PITKIN_PATH} not found")

    # --- Step 7: NN gap fill for tiny remaining holes ---
    print("\nNearest-neighbor gap fill for tiny holes...")
    nearest_neighbor_fill(OUTPUT_PATH, max_dist_px=25.0)

    # --- Noise report ---
    print("\nPost-build noise report:")
    noise_report(OUTPUT_PATH)

    # --- Final report ---
    report(OUTPUT_PATH, polygon)

    # Cleanup large intermediate files
    print("\nCleaning up intermediate files...")
    for f in WORK_DIR.glob("*.tif"):
        try:
            f.unlink()
            print(f"  Removed {f.name}")
        except FileNotFoundError:
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())

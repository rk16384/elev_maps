#!/usr/bin/env python3
"""
Clean a DEM GeoTIFF using a configurable 3-stage pipeline:

  Stage 1 – Spike removal    (fast, median-based outlier replacement)
  Stage 2 – Bilateral filter  (edge-preserving smoothing, slow on large rasters)
  Stage 3 – Unsharp masking  (recover detail lost in Stage 2)

Edit the CONFIG block below to tune parameters, then run:

    python denoise_dem.py
    python denoise_dem.py --input /path/to/extracted_dem.tif
    python denoise_dem.py --input /path/to/extracted_dem.tif --output /path/to/cleaned.tif

The output is always a *new* file; the input is never modified.
A hillshade PNG is saved alongside the output for visual quality inspection.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds

from dem_raster_utils import (
    despike_dem,
    morphological_despike,
    denoise_bilateral_tiled,
    sharpen_unsharp,
    meters_per_pixel_from_raster,
)

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIG — edit these values, then re-run the script
# ═══════════════════════════════════════════════════════════════════════════════

# Default input DEM (used when --input is not provided on the command line).
# Absolute path or relative to the working directory.
# NOTE: For Aspen, use extracted_dem_usgs.tif (clean USGS 3DEP data).
#       The original extracted_dem.tif is heavily corrupted with canopy/vegetation errors.
DEFAULT_INPUT_DEM = (
    "/Volumes/sandisk1/data_cache/mountain_mesh_data/aspen/extracted_dem_usgs.tif"
)

# Output path.  "--output" on the command line overrides this.
# The input file is NEVER overwritten; if you accidentally set this to the
# same path the script will error before writing.
DEFAULT_OUTPUT_DEM = (
    "/Volumes/sandisk1/data_cache/mountain_mesh_data/aspen/extracted_dem_usgs_denoised.tif"
)

# Write a hillshade PNG next to the output for visual QA?
SAVE_HILLSHADE = True

# ── STAGE 1: SPIKE REMOVAL ───────────────────────────────────────────────────
# Two-phase approach for heavily corrupted data:
#   Phase A: Morphological opening/closing to remove large spike clusters
#            (fast even for large kernels, good for canopy removal)
#   Phase B: Median-based refinement for remaining isolated spikes
#
# MORPHO_KERNEL_PX
#   Diameter of the morphological structuring element in pixels.
#   Features narrower than this will be removed.
#   15–25 px at 1 m/px is good for canopy; 0 to skip morphological phase.
#   NOTE: Set to 0 for clean data (USGS 3DEP) — only needed for heavily corrupted data.
MORPHO_KERNEL_PX: int = 0  # disabled for clean USGS data

# DESPIKE_THRESHOLD_M
#   How many meters above/below the local median a pixel must be to count as a
#   spike and be replaced in the median refinement phase.
#     5 m  — safe default for steep terrain; catches hard LiDAR outliers
#     2 m  — aggressive; may flatten legitimate short cliff faces at 1 m/px
#   Set to None to skip median refinement entirely.
DESPIKE_THRESHOLD_M: float | None = 5.0

# DESPIKE_KERNEL_PX
#   Side length (pixels, must be odd) of the median neighbourhood.
#   At 1 m/px: 5 = 5 m window.  5–7 is good for clean data.
DESPIKE_KERNEL_PX: int = 5

# DESPIKE_MAX_PASSES
#   Maximum number of median despike iterations.
DESPIKE_MAX_PASSES: int = 5

# DESPIKE_MIN_SPIKES
#   Stop iterating when fewer than this many spikes are found.
DESPIKE_MIN_SPIKES: int = 1000

# ── STAGE 2: BILATERAL FILTER ────────────────────────────────────────────────
# Smooth noise on flat/low-slope areas while preserving sharp edges (cliffs,
# ridgelines).  Neighbours only share information if they are both spatially
# close AND have similar elevations.
#
# BILATERAL_SPATIAL_SIGMA_M
#   Spatial reach of the smoothing kernel in ground metres.
#   1–2 m  — very local, subtle smoothing, preserves almost all detail
#   2–3 m  — moderate (recommended starting point)
#   4–5 m  — broad smoothing, softer ridgelines but much less noise
#   Set to 0.0 to skip Stage 2 entirely.
BILATERAL_SPATIAL_SIGMA_M: float = 1.5  # subtle smoothing for clean data

# BILATERAL_RANGE_SIGMA_M
#   Elevation similarity gate in metres.  Two pixels only strongly influence
#   each other if their elevation difference is well below this value.
#   0.3–0.5 m — highly edge-sensitive; cliffs are very sharp, less smoothing
#   0.5–1.0 m — balanced (recommended starting point)
#   1.0–2.0 m — crosses slope breaks; blurrier ridge crests but smoother noise
BILATERAL_RANGE_SIGMA_M: float = 0.75

# ── STAGE 3: UNSHARP MASKING ─────────────────────────────────────────────────
# Add back fine detail that was softened by the bilateral pass.
# Formula:  out = denoised + SHARPEN_ALPHA * (denoised − blur(denoised))
#
# SHARPEN_ALPHA
#   Strength of the re-added detail.
#   0.0       — off (no sharpening)
#   0.2–0.4   — subtle recovery of ridgeline crispness (recommended)
#   0.6–0.8   — strong; will start to re-introduce noise if too high
SHARPEN_ALPHA: float = 0.2  # subtle sharpening

# SHARPEN_SIGMA_M
#   Blur radius (ground metres) for the "very smooth" reference used to
#   extract the detail signal.  Should be ~2–4× BILATERAL_SPATIAL_SIGMA_M.
#   Smaller values sharpen fine texture; larger values boost coarser features.
SHARPEN_SIGMA_M: float = 4.0

# ═══════════════════════════════════════════════════════════════════════════════
#  END OF CONFIG
# ═══════════════════════════════════════════════════════════════════════════════


def noise_stats(arr: np.ndarray, kernel: int = 5, label: str = "") -> None:
    """Print P95/P99/max absolute deviation from local median."""
    from scipy.ndimage import median_filter

    valid = np.isfinite(arr)
    fill = float(np.nanmedian(arr[valid])) if np.any(valid) else 0.0
    tmp = np.where(valid, arr, fill)
    med = median_filter(tmp, size=kernel, mode="reflect")
    dev = np.abs(arr - med)
    d = dev[valid]
    tag = f"[{label}] " if label else ""
    print(
        f"  {tag}noise (|val−local_median|): "
        f"P50={np.percentile(d, 50):.3f}m  "
        f"P95={np.percentile(d, 95):.3f}m  "
        f"P99={np.percentile(d, 99):.3f}m  "
        f"max={d.max():.3f}m  "
        f"spikes>{DESPIKE_THRESHOLD_M or 5}m: {int((d > (DESPIKE_THRESHOLD_M or 5)).sum()):,}"
    )


def save_hillshade(arr: np.ndarray, transform, crs, out_path: Path) -> None:
    """Save a hillshade PNG for visual quality inspection."""
    try:
        import rioxarray  # type: ignore
        import xarray as xr
        import xdem  # type: ignore
        from utils import reproject_to_web_mercator  # type: ignore
    except ImportError as e:
        print(f"  Hillshade skipped (missing dependency: {e})")
        return

    from PIL import Image

    da = xr.DataArray(arr[np.newaxis, :, :], dims=["band", "y", "x"])
    da = da.rio.write_crs(crs)
    da = da.rio.write_transform(transform)
    da = da.squeeze(drop=True)

    nodata_mask = ~np.isfinite(arr)
    vals = arr.copy()
    vals[nodata_mask] = np.nan
    da.values = vals

    dem_data = reproject_to_web_mercator(da)
    dem = xdem.DEM.from_array(
        dem_data.values.squeeze(),
        transform=dem_data.rio.transform(),
        crs=dem_data.rio.crs,
    )
    hs = xdem.terrain.hillshade(dem, azimuth=315.0, altitude=45.0)
    hs_arr = hs.data.squeeze().astype(np.float32)
    hs_arr = np.nan_to_num(hs_arr, nan=float(np.nanmax(hs_arr)) if np.any(np.isfinite(hs_arr)) else 1.0)
    hmin, hmax = hs_arr.min(), hs_arr.max()
    if hmax > hmin:
        u8 = ((hs_arr - hmin) / (hmax - hmin) * 255.0).astype(np.uint8)
    else:
        u8 = np.full_like(hs_arr, 128, dtype=np.uint8)
    Image.fromarray(u8, mode="L").save(out_path)
    print(f"  Hillshade saved: {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="3-stage DEM denoising: spike removal → bilateral filter → unsharp masking.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=None,
        metavar="DEM_PATH",
        help=(
            "Path to the input GeoTIFF DEM.  "
            f"Defaults to DEFAULT_INPUT_DEM in the CONFIG block ({DEFAULT_INPUT_DEM})."
        ),
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        metavar="OUT_PATH",
        help=(
            "Path for the denoised output GeoTIFF.  "
            f"Defaults to DEFAULT_OUTPUT_DEM in the CONFIG block ({DEFAULT_OUTPUT_DEM}).  "
            "The input file is NEVER overwritten."
        ),
    )
    parser.add_argument(
        "--no-hillshade",
        action="store_true",
        help="Skip saving the hillshade PNG (faster).",
    )
    args = parser.parse_args()

    input_path = (args.input or Path(DEFAULT_INPUT_DEM)).expanduser().resolve()
    output_path = (args.output or Path(DEFAULT_OUTPUT_DEM)).expanduser().resolve()

    if not input_path.is_file():
        print(f"Error: input DEM not found: {input_path}", file=sys.stderr)
        return 1
    if input_path == output_path:
        print("Error: output path is the same as input — refusing to overwrite.", file=sys.stderr)
        return 1

    save_hs = SAVE_HILLSHADE and not args.no_hillshade
    hs_path = output_path.with_name(output_path.stem + "_hillshade.png")

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    if save_hs:
        print(f"Hillshade: {hs_path}")
    print()

    # ── Load ──────────────────────────────────────────────────────────────────
    with rasterio.open(input_path) as src:
        arr = src.read(1).astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata
        transform = src.transform
        crs = src.crs
        px_m_x, px_m_y = meters_per_pixel_from_raster(src)

    if nodata is not None:
        if isinstance(nodata, float) and np.isnan(nodata):
            pass
        else:
            arr[arr == nodata] = np.nan
    arr[arr <= -9000] = np.nan

    px_m = (px_m_x + px_m_y) / 2.0
    print(f"DEM shape: {arr.shape[1]}×{arr.shape[0]}  pixel size: {px_m:.3f} m/px  CRS: {crs}")
    print(f"Valid pixels: {np.isfinite(arr).sum():,} / {arr.size:,}")
    print()
    print("Before denoising:")
    noise_stats(arr, label="raw")
    print()

    result = arr.copy()

    # ── Stage 1: Spike removal ────────────────────────────────────────────────
    t0 = time.time()
    
    # Phase A: Morphological opening/closing (fast, handles large clusters)
    if MORPHO_KERNEL_PX > 0:
        print(f"Stage 1a — morphological despike  (kernel={MORPHO_KERNEL_PX}px)")
        result = morphological_despike(result, kernel_size_px=MORPHO_KERNEL_PX)
        print(f"  Done  ({time.time()-t0:.1f}s)")
        noise_stats(result, label="after morpho")
        print()
    
    # Phase B: Median-based refinement for remaining isolated spikes
    if DESPIKE_THRESHOLD_M is not None:
        t1 = time.time()
        total_spikes = 0
        print(f"Stage 1b — median despike  (threshold={DESPIKE_THRESHOLD_M} m, kernel={DESPIKE_KERNEL_PX}px)")
        for pass_num in range(1, DESPIKE_MAX_PASSES + 1):
            result, n_spikes = despike_dem(
                result,
                threshold_m=DESPIKE_THRESHOLD_M,
                kernel_size_px=DESPIKE_KERNEL_PX,
            )
            total_spikes += n_spikes
            print(f"  Pass {pass_num}: replaced {n_spikes:,} spikes")
            if n_spikes < DESPIKE_MIN_SPIKES:
                print(f"  Stopping early (< {DESPIKE_MIN_SPIKES} spikes found)")
                break
        
        print(f"  Total replaced: {total_spikes:,} spike pixels  ({time.time()-t1:.1f}s)")
        noise_stats(result, label="after despike")
        print()
    
    print(f"Stage 1 total time: {time.time()-t0:.1f}s")
    print()

    # ── Stage 2: Bilateral filter ─────────────────────────────────────────────
    if BILATERAL_SPATIAL_SIGMA_M > 0.0:
        spatial_sigma_px = BILATERAL_SPATIAL_SIGMA_M / px_m
        t0 = time.time()
        print(
            f"Stage 2 — bilateral filter  "
            f"(spatial={BILATERAL_SPATIAL_SIGMA_M} m = {spatial_sigma_px:.1f} px,  "
            f"range={BILATERAL_RANGE_SIGMA_M} m)"
        )
        result = denoise_bilateral_tiled(
            result,
            spatial_sigma_px=spatial_sigma_px,
            range_sigma=BILATERAL_RANGE_SIGMA_M,
        )
        print(f"  Done  ({time.time()-t0:.1f}s)")
        noise_stats(result, label="after bilateral")
        print()
    else:
        print("Stage 2 — bilateral filter  SKIPPED (BILATERAL_SPATIAL_SIGMA_M = 0)")
        print()

    # ── Stage 3: Unsharp masking ──────────────────────────────────────────────
    if SHARPEN_ALPHA > 0.0:
        sharpen_sigma_px = SHARPEN_SIGMA_M / px_m
        t0 = time.time()
        print(
            f"Stage 3 — unsharp masking  "
            f"(alpha={SHARPEN_ALPHA},  sigma={SHARPEN_SIGMA_M} m = {sharpen_sigma_px:.1f} px)"
        )
        result = sharpen_unsharp(result, sigma_px=sharpen_sigma_px, alpha=SHARPEN_ALPHA)
        print(f"  Done  ({time.time()-t0:.1f}s)")
        noise_stats(result, label="after sharpen")
        print()
    else:
        print("Stage 3 — unsharp masking  SKIPPED (SHARPEN_ALPHA = 0)")
        print()

    # ── Write output ──────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(
        dtype="float32",
        nodata=np.nan,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    with rasterio.open(output_path, "w", **out_profile) as dst:
        write_arr = result.copy()
        write_arr[~np.isfinite(write_arr)] = np.nan
        dst.write(write_arr.astype(np.float32), 1)
    print(f"Saved: {output_path}")

    # ── Hillshade ─────────────────────────────────────────────────────────────
    if save_hs:
        print("Generating hillshade...")
        save_hillshade(result, transform, crs, hs_path)

    print()
    print("Done.  To use this DEM in interactive_mesh.py:")
    print(f'  python interactive_mesh.py aspen --dem-path "{output_path}"')
    print(f"  or set  \"dem_filename\": \"{output_path.name}\"  in mesh_settings.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

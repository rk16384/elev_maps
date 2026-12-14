"""Shared helpers for DEM arrays (nodata fill, denoising, sharpening)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    median_filter,
    grey_opening,
    grey_closing,
    minimum_filter,
    maximum_filter,
    generate_binary_structure,
    iterate_structure,
)


def fill_invalid_nearest(
    arr: np.ndarray,
    *,
    max_dist_px: float | None = None,
) -> np.ndarray:
    """
    Replace NaN/inf with the value at the nearest finite pixel (Euclidean
    distance in pixel space).

    Uses scipy's Euclidean distance transform: O(n) in raster size. Optional
    max_dist_px leaves pixels unchanged (still invalid) if the nearest finite
    sample is farther than that many pixels.
    """
    valid = np.isfinite(arr)
    if not np.any(~valid):
        return arr
    if not np.any(valid):
        return arr

    invalid = ~valid
    dist, indices = distance_transform_edt(
        invalid,
        return_distances=True,
        return_indices=True,
    )
    ni = indices[0].astype(np.intp, copy=False)
    nj = indices[1].astype(np.intp, copy=False)

    out = arr.copy()
    out[invalid] = arr[ni[invalid], nj[invalid]]

    if max_dist_px is not None:
        too_far = invalid & (dist > float(max_dist_px))
        out[too_far] = np.nan

    return out.astype(arr.dtype, copy=False)


def meters_per_pixel_from_affine(
    a: float,
    e: float,
    crs,
    *,
    center_lat: float | None = None,
) -> tuple[float, float]:
    """Approximate east/north pixel spacing in meters (|a|, |e| in CRS units)."""
    try:
        from pyproj import CRS as PyCRS

        pc = PyCRS.from_user_input(crs)
        if pc.is_geographic:
            if center_lat is None:
                raise ValueError("center_lat is required for geographic CRS")
            m_per_deg = 111320.0 * np.cos(np.radians(float(center_lat)))
            return abs(a) * m_per_deg, abs(e) * m_per_deg
        u = (pc.axis_info[0].unit_name or "metre").lower()
        m_per = 0.3048006096012192 if "foot" in u else 1.0
    except Exception:
        m_per = 1.0
    return abs(a) * m_per, abs(e) * m_per


def meters_per_pixel_from_raster(src) -> tuple[float, float]:
    """Pixel size in meters from a rasterio dataset (handles ftUS and geographic)."""
    lat_c = (src.bounds.bottom + src.bounds.top) / 2.0
    return meters_per_pixel_from_affine(
        src.transform.a, src.transform.e, src.crs, center_lat=lat_c
    )


def despike_dem(
    arr: np.ndarray,
    *,
    threshold_m: float,
    kernel_size_px: int = 5,
) -> tuple[np.ndarray, int]:
    """
    Remove elevation spikes by comparing each pixel to its local median.

    Any pixel where ``|value - local_median| > threshold_m`` is replaced with
    the local median.  NaN cells are excluded from the median calculation and
    are never replaced (they remain NaN).

    Args:
        arr: 2-D float32/float64 elevation array (values in meters).
        threshold_m: Maximum tolerated deviation from local median in meters.
            5 m is a safe starting point for 1 m LiDAR-derived DTMs; lower
            values (e.g. 2 m) are more aggressive.
        kernel_size_px: Side length of the local median window in pixels (must
            be odd).  At 1 m/px a value of 5 gives a 5 m neighbourhood.

    Returns:
        (despiked_array, spike_count) — the corrected array and the number of
        pixels that were replaced.
    """
    if kernel_size_px % 2 == 0:
        kernel_size_px += 1

    valid = np.isfinite(arr)
    fill = float(np.nanmedian(arr[valid])) if np.any(valid) else 0.0
    tmp = np.where(valid, arr, fill)

    med = median_filter(tmp, size=kernel_size_px, mode="reflect")
    spike_mask = valid & (np.abs(arr - med) > float(threshold_m))
    spike_count = int(spike_mask.sum())

    out = arr.copy()
    out[spike_mask] = med[spike_mask].astype(arr.dtype)
    return out, spike_count


def morphological_despike(
    arr: np.ndarray,
    *,
    kernel_size_px: int = 15,
) -> np.ndarray:
    """
    Remove spikes using morphological opening (erosion then dilation).

    This is much faster than median filtering for large kernels and is
    specifically designed to remove thin spikes (canopy, noise) while
    preserving broader terrain features.  The opening operation removes
    features narrower than the kernel size.

    For upward spikes (canopy above ground), opening removes them.
    For downward spikes (pits), closing (dilation then erosion) removes them.
    This function applies both: opening to remove peaks, then closing to
    remove pits, resulting in a smoothed "envelope" of the terrain.

    Args:
        arr: 2-D float array (metres).
        kernel_size_px: Diameter of the circular structuring element in pixels.
            Larger values remove broader spikes but may flatten real ridges.
            15–25 px at 1 m/px is a good starting point for canopy removal.

    Returns:
        Despiked array with same shape and dtype.  NaN cells preserved.
    """
    valid = np.isfinite(arr)
    fill = float(np.nanmedian(arr[valid])) if np.any(valid) else 0.0
    tmp = np.where(valid, arr, fill).astype(np.float64)

    # Opening removes upward spikes (canopy)
    opened = grey_opening(tmp, size=kernel_size_px)
    # Closing removes downward spikes (pits)
    closed = grey_closing(opened, size=kernel_size_px)

    return np.where(valid, closed, arr).astype(arr.dtype)


def denoise_bilateral_tiled(
    arr: np.ndarray,
    *,
    spatial_sigma_px: float,
    range_sigma: float,
    tile_size: int = 512,
    overlap: int = 64,
) -> np.ndarray:
    """
    Edge-preserving bilateral filter applied in overlapping tiles.

    Neighbours influence a pixel proportional to both their *spatial distance*
    (Gaussian with ``spatial_sigma_px``) and their *elevation similarity*
    (Gaussian with ``range_sigma`` in the same units as ``arr``, i.e. meters).
    Flat terrain gets smoothed strongly; cliffs and ridgelines whose elevation
    jumps exceed ``range_sigma`` are largely untouched.

    The full raster is processed in ``tile_size × tile_size`` tiles with
    ``overlap`` pixels of padding on each side.  Tiles are blended back with a
    linear ramp along the overlap zone to avoid seams.

    Args:
        arr: 2-D float array (metres).
        spatial_sigma_px: Gaussian width for spatial falloff in pixels.
            1–2 = very local; 3–5 = broader smoothing.
        range_sigma: Elevation difference (metres) at which a neighbour's
            weight drops to ~37 %.  Small (0.3–0.5 m) = very edge-sensitive,
            less noise reduction.  Large (1–2 m) = more smoothing, blurrier
            ridgelines.
        tile_size: Pixels per tile side (before padding).
        overlap: Pixels of overlap / blending on each edge.

    Returns:
        Denoised array, same shape and dtype as input.  NaN cells are preserved.
    """
    from skimage.restoration import denoise_bilateral  # type: ignore

    valid = np.isfinite(arr)
    fill = float(np.nanmedian(arr[valid])) if np.any(valid) else 0.0
    work = np.where(valid, arr, fill).astype(np.float64)

    nrows, ncols = work.shape
    out = np.zeros_like(work)
    weight = np.zeros_like(work)

    row_starts = list(range(0, nrows, tile_size))
    col_starts = list(range(0, ncols, tile_size))
    total = len(row_starts) * len(col_starts)

    for ti, r0 in enumerate(row_starts):
        r1 = min(r0 + tile_size, nrows)
        rp0 = max(r0 - overlap, 0)
        rp1 = min(r1 + overlap, nrows)

        for tj, c0 in enumerate(col_starts):
            c1 = min(c0 + tile_size, ncols)
            cp0 = max(c0 - overlap, 0)
            cp1 = min(c1 + overlap, ncols)

            tile = work[rp0:rp1, cp0:cp1]
            denoised = denoise_bilateral(
                tile,
                sigma_color=float(range_sigma),
                sigma_spatial=float(spatial_sigma_px),
                channel_axis=None,
            )

            # Linear-ramp blend weight (1 inside core, ramps to 0 at edges)
            h, w = rp1 - rp0, cp1 - cp0
            wr = np.ones((h, w), dtype=np.float64)
            top_pad = r0 - rp0
            bot_pad = rp1 - r1
            lft_pad = c0 - cp0
            rgt_pad = cp1 - c1
            if top_pad:
                wr[:top_pad, :] *= np.linspace(0, 1, top_pad)[:, None]
            if bot_pad:
                wr[-bot_pad:, :] *= np.linspace(1, 0, bot_pad)[:, None]
            if lft_pad:
                wr[:, :lft_pad] *= np.linspace(0, 1, lft_pad)[None, :]
            if rgt_pad:
                wr[:, -rgt_pad:] *= np.linspace(1, 0, rgt_pad)[None, :]

            out[rp0:rp1, cp0:cp1] += denoised * wr
            weight[rp0:rp1, cp0:cp1] += wr

            idx = ti * len(col_starts) + tj + 1
            if idx % max(1, total // 10) == 0 or idx == total:
                print(f"  bilateral: tile {idx}/{total}", flush=True)

    nonzero = weight > 0
    out[nonzero] /= weight[nonzero]

    result = np.where(valid, out, arr).astype(arr.dtype)
    return result


def sharpen_unsharp(
    arr: np.ndarray,
    *,
    sigma_px: float,
    alpha: float,
) -> np.ndarray:
    """
    Unsharp mask: recover fine detail lost during denoising.

    Formula::

        detail   = arr  -  gaussian(arr, sigma_px)
        sharpened = arr + alpha * detail

    The ``detail`` signal is the difference between the denoised surface and a
    very smooth version, i.e. the high-frequency terrain texture.  Adding a
    fraction (``alpha``) of this back recovers ridgeline crispness without
    re-introducing the broad noise removed by the bilateral pass.

    Args:
        arr: 2-D float array (metres), already denoised.
        sigma_px: Gaussian blur radius for the "very smooth" reference.
            Should be ~2–4× the bilateral spatial sigma.  Larger values
            boost coarser features; smaller values boost fine texture.
        alpha: Strength of the added detail.  0 = no sharpening.
            0.2–0.4 = subtle; 0.6–0.8 = strong (may re-introduce noise).

    Returns:
        Sharpened array, same shape and dtype.  NaN cells preserved.
    """
    valid = np.isfinite(arr)
    fill = float(np.nanmedian(arr[valid])) if np.any(valid) else 0.0
    tmp = np.where(valid, arr, fill).astype(np.float64)

    smooth = gaussian_filter(tmp, sigma=float(sigma_px))
    detail = tmp - smooth
    sharpened = tmp + float(alpha) * detail

    return np.where(valid, sharpened, arr).astype(arr.dtype)


def smooth_valid_gaussian(
    arr: np.ndarray,
    *,
    sigma_m: float,
    px_m_x: float,
    px_m_y: float,
) -> np.ndarray:
    """
    Gaussian smooth only valid (finite) cells; invalid stays invalid.

    sigma_m is standard deviation in **ground meters** (approximate). Converts
    to pixel sigma using pixel size so a ~1 m smooth matches USGS 3DEP-style
    bilinear appearance on 1 m LiDAR rasters.
    """
    valid = np.isfinite(arr)
    if not np.any(valid):
        return arr
    sig_x = float(sigma_m) / max(px_m_x, 1e-9)
    sig_y = float(sigma_m) / max(px_m_y, 1e-9)
    fill = float(np.nanmedian(arr[valid]))
    tmp = np.where(valid, arr, fill)
    sm = gaussian_filter(tmp, sigma=(sig_y, sig_x))
    out = np.where(valid, sm, arr)
    return out.astype(arr.dtype, copy=False)

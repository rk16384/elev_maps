"""Validate a merged DEM for print use. Exits non-zero if any check fails.

Usage:
    python validate_dem.py <dem.tif> --polygon polygon.json [--gpx-dir DIR]
        [--print-long-in 11 14] [--min-dpi 300] [--elev-range 500 4820]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from scipy.ndimage import median_filter

RESULTS: list[tuple[bool, str]] = []


def check(ok: bool, msg: str, warn_only: bool = False):
    tag = "PASS" if ok else ("WARN" if warn_only else "FAIL")
    print(f"[{tag}] {msg}")
    if not warn_only:
        RESULTS.append((ok, msg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dem")
    ap.add_argument("--polygon", required=True)
    ap.add_argument("--gpx-dir")
    ap.add_argument("--print-long-in", type=float, nargs="+", default=[11.0, 14.0])
    ap.add_argument("--min-dpi", type=float, default=300)
    ap.add_argument("--elev-range", type=float, nargs=2, default=[500, 4820])
    ap.add_argument("--peak-min", type=float, default=4700, help="max elevation must exceed this")
    a = ap.parse_args()
    dem_path = Path(a.dem)
    cache = dem_path.parent

    from shapely.geometry import shape
    gj = json.loads(Path(a.polygon).read_text())
    geom = gj["features"][0]["geometry"] if gj.get("type") == "FeatureCollection" else gj
    pb = shape(geom).bounds

    with rasterio.open(dem_path) as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        crs, b = src.crs, src.bounds
        h, w = arr.shape

    # 1. georeferencing / coverage
    check(crs is not None, f"CRS set ({crs})")
    db = transform_bounds(crs, "EPSG:4326", *b)
    tol = 1e-3
    covers = db[0] <= pb[0] + tol and db[1] <= pb[1] + tol and db[2] >= pb[2] - tol and db[3] >= pb[3] - tol
    check(covers, f"DEM bounds {tuple(round(v, 4) for v in db)} cover polygon {tuple(round(v, 4) for v in pb)}")

    # 2. nodata
    nan_frac = np.isnan(arr).mean()
    check(nan_frac < 0.001, f"nodata fraction {nan_frac * 100:.3f}% (< 0.1%)")

    # 3. plausible elevations
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    check(lo >= a.elev_range[0] and hi <= a.elev_range[1],
          f"elevation range {lo:.0f}..{hi:.0f} m within {a.elev_range}")
    check(hi >= a.peak_min, f"max elevation {hi:.0f} m >= {a.peak_min:.0f} m (summit captured)")

    # 4. spikes / pits vs 5x5 median
    filled = np.where(np.isnan(arr), np.nanmedian(arr), arr)
    dev = np.abs(filled - median_filter(filled, size=5))
    n_spike = int((dev > 300).sum())
    check(n_spike < 0.0001 * arr.size, f"{n_spike} pixels deviate >300 m from 5x5 median")

    # 5. resolution vs print size
    long_px = max(h, w)
    for inch in a.print_long_in:
        dpi = long_px / inch
        need = a.min_dpi if inch <= min(a.print_long_in) else a.min_dpi * 0.8
        check(dpi >= need, f"{long_px}px long edge -> {dpi:.0f} dpi at {inch:g} in (need >= {need:.0f})")
    gx = abs(b.right - b.left) / w
    print(f"       grid: {w} x {h} px, pixel {gx:.2f} CRS units")

    # 6. per-source coverage + agreement with GLO-30 reference
    smap = cache / "dem_source_map.tif"
    meta = cache / "dem_sources.json"
    if smap.exists() and meta.exists():
        names = json.loads(meta.read_text())["layers"]
        with rasterio.open(smap) as s:
            sid = s.read(1)
        for i, n in enumerate(names):
            print(f"       source {n:<9} {(sid == i).mean() * 100:5.1f}% of pixels")
        ref_p = cache / "dem_glo30_reference.tif"
        if ref_p.exists():
            with rasterio.open(ref_p) as r:
                ref = r.read(1).astype(np.float32); ref[ref == r.nodata] = np.nan
            for n in names:
                lp = cache / f"dem_layer_{n}.tif"
                if n == "glo30" or not lp.exists():
                    continue
                with rasterio.open(lp) as r:
                    lay = r.read(1).astype(np.float32); lay[lay == r.nodata] = np.nan
                d = lay - ref
                if np.isfinite(d).sum() < 1000:
                    continue
                med, mad = float(np.nanmedian(d)), float(np.nanmedian(np.abs(d)))
                check(abs(med) < 10 and mad < 15,
                      f"{n} vs GLO-30: median diff {med:+.1f} m, median |diff| {mad:.1f} m (datum/units ok)")

    # 7. GPX elevation agreement
    if a.gpx_dir:
        from tmb_segment_stats import list_gpx, read_gpx, sample_dem
        for f in list_gpx(Path(a.gpx_dir)):
            pts = read_gpx(f)
            ele = np.array([p[2] if p[2] is not None else np.nan for p in pts], dtype=float)
            d = sample_dem(pts, str(dem_path))
            inside = np.isfinite(d)
            check(inside.mean() > 0.99, f"{f.name}: {inside.mean() * 100:.1f}% of track inside DEM")
            if np.isfinite(ele).any():
                mad = float(np.nanmedian(np.abs(ele - d)))
                check(mad < 30, f"{f.name}: median |GPX ele - DEM| = {mad:.1f} m")

    n_fail = sum(1 for ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

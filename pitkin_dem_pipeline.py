#!/usr/bin/env python3
"""
Download Pitkin County 2016 classified LAS tiles by name, rasterize to 1 m GeoTIFFs,
optionally merge to one DEM for interactive_mesh.py.

LAS are hosted at (verified 2025):
  https://maps.pitkincounty.com/downloads/elevation/2016_LiDAR/Classified_LAS1.4/2016-{NAME}.las

There is no public per-tile GeoTIFF URL; LAS → DEM is done locally with laspy + numpy.

Example (test with 2 tiles only):
  conda run -n rvt_env python pitkin_dem_pipeline.py \\
    /Volumes/sandisk1/gradientbounds/mountains/aspen/polygon.json \\
    --output-dir /Volumes/sandisk1/gradientbounds/mountains/aspen/pitkin_work \\
    --max-tiles 2 \\
    --merge /Volumes/sandisk1/gradientbounds/mountains/aspen/extracted_dem_pitkin.tif

Full run for all intersecting tiles can be many GB of LAS and long runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rasterio
import requests
from affine import Affine
from rasterio import band
from rasterio.crs import CRS
from rasterio.merge import merge as rio_merge
from rasterio.warp import Resampling, calculate_default_transform, reproject

from pitkin_lidar_tiles import (
    FEATURESERVER_QUERY_URL,
    OUT_FIELDS_FEATURESERVER,
    load_union_polygon,
    query_intersecting_tiles,
)

LAS_BASE = (
    "https://maps.pitkincounty.com/downloads/elevation/2016_LiDAR/"
    "Classified_LAS1.4/2016-{name}.las"
)
US_SURVEY_FT_PER_M = 1.0 / 0.3048006096012192
M_PER_US_SURVEY_FT = 0.3048006096012192


def _wkt_from_las(las_header) -> str | None:
    for vlr in las_header.vlrs:
        s = getattr(vlr, "string", None)
        if s and "COMPD_CS" in s:
            return s
        if s and 'PROJCS[' in s:
            return s
    return None


def las_to_dem_geotiff(
    las_path: Path,
    tif_path: Path,
    *,
    resolution_meters: float = 1.0,
) -> None:
    """Write a single-band float32 GeoTIFF (elevation in meters). Ground class only (min z per cell)."""
    import laspy

    las = laspy.read(str(las_path))
    ground = np.isin(las.classification, (2,))
    if not np.any(ground):
        raise ValueError(f"No ground-class points in {las_path}")

    x = np.asarray(las.x)[ground]
    y = np.asarray(las.y)[ground]
    z = np.asarray(las.z)[ground]

    res_ft = resolution_meters * US_SURVEY_FT_PER_M
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    cols = int(np.ceil((xmax - xmin) / res_ft))
    rows = int(np.ceil((ymax - ymin) / res_ft))
    if cols <= 0 or rows <= 0:
        raise ValueError("Empty grid extent")

    ix = np.floor((x - xmin) / res_ft).astype(np.int32)
    iy = np.floor((y - ymin) / res_ft).astype(np.int32)
    ix = np.clip(ix, 0, cols - 1)
    iy = np.clip(iy, 0, rows - 1)

    grid = np.full((rows, cols), np.inf, dtype=np.float64)
    np.minimum.at(grid, (iy, ix), z)
    grid[np.isinf(grid)] = np.nan
    # iy=0 corresponds to ymin (south); GeoTIFF row 0 must be north (ymax) for this transform.
    grid = np.flipud(grid)
    elev_m = (grid * M_PER_US_SURVEY_FT).astype(np.float32)

    # Always use 2D EPSG:6428 metadata. Per-tile LAS VLR compound CRS strings differ (vertical
    # wording); gdalwarp then reprojects each source slightly differently → seams / wrong mosaic.
    # Pitkin 2016 LAS x/y are Colorado Central (ftUS); xmin/ymin and res_ft match that grid.
    crs = CRS.from_epsg(6428)
    transform = Affine.translation(xmin, ymax) * Affine.scale(res_ft, -res_ft)

    tif_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=np.nan,
        compress="lzw",
        tiled=True,
        BIGTIFF="IF_SAFER",
    ) as dst:
        dst.write(elev_m, 1)


# Per-attempt wall-clock cap so hung TLS sockets cannot block forever (see curl --max-time).
_CURL_MAX_TIME_SEC = 7200
_DOWNLOAD_RETRIES = 8
# Fallback when curl is unavailable
_REQUESTS_TIMEOUT = (120, 7200)


def _download_las_curl(url: str, tmp: Path) -> None:
    """Download with curl: enforces total time limit; more reliable than requests for huge LAS."""
    curl = shutil.which("curl")
    if not curl:
        raise FileNotFoundError("curl not found")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        curl,
        "-fsSL",
        "--retry",
        "3",
        "--retry-delay",
        "15",
        "--connect-timeout",
        "120",
        "--max-time",
        str(_CURL_MAX_TIME_SEC),
        "-o",
        str(tmp),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip() or f"curl exit {proc.returncode}"
        raise RuntimeError(msg)


def download_las(name: str, dest: Path, session: requests.Session) -> bool:
    url = LAS_BASE.format(name=name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, _DOWNLOAD_RETRIES + 1):
        try:
            r = session.head(url, timeout=120)
            if r.status_code != 200:
                print(f"  SKIP {name}: HEAD {r.status_code}", file=sys.stderr)
                return False
            expected = int(r.headers.get("Content-Length", 0) or 0)

            if tmp.exists():
                tmp.unlink()

            if shutil.which("curl"):
                _download_las_curl(url, tmp)
            else:
                with session.get(url, stream=True, timeout=_REQUESTS_TIMEOUT) as resp:
                    resp.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)

            if expected > 0 and tmp.stat().st_size != expected:
                raise OSError(
                    f"size mismatch: got {tmp.stat().st_size} expected {expected}"
                )

            tmp.replace(dest)
            return True

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            OSError,
            subprocess.CalledProcessError,
            FileNotFoundError,
            RuntimeError,
        ) as e:
            err = getattr(e, "stderr", None) or getattr(e, "stdout", None) or e
            print(f"  {name}: download attempt {attempt}/{_DOWNLOAD_RETRIES} failed: {err}", file=sys.stderr)
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if attempt < _DOWNLOAD_RETRIES:
                time.sleep(min(120, 5 * (2 ** (attempt - 1))))
            else:
                return False
    return False


# Single CRS for mosaic output: Pitkin LiDAR is Colorado Central (ftUS); per-tile LAS WKT
# strings can differ slightly (compound vs projected WKT), which breaks rio_merge.
_MERGE_DST_CRS = CRS.from_epsg(6428)


def _run_gdal(cmd: list[str], what: str) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or "").strip() or "(no stderr)"
        out = (r.stdout or "").strip() or "(no stdout)"
        raise RuntimeError(f"{what} failed (exit {r.returncode}): {' '.join(cmd)}\n{err}\n{out}")


def _crs_is_colorado_central_ftus(crs: CRS | None) -> bool:
    """True when CRS matches EPSG:6428 (2D), ignoring compound/WKT differences."""
    if crs is None:
        return False
    try:
        return CRS.from_epsg(6428).equals(crs)
    except Exception:
        return False


def merge_rasters(tifs: list[Path], out_path: Path) -> None:
    """Merge overlapping DEMs; prefer rasterio when tiles share EPSG:6428 (no gdalwarp resample)."""
    # macOS / exFAT may create AppleDouble "._*.tif" sidecars; never treat them as rasters.
    paths = sorted((p for p in tifs if not p.name.startswith("._")), key=lambda p: p.name)
    srcs = []
    try:
        for p in paths:
            srcs.append(rasterio.open(p))
        if srcs and all(_crs_is_colorado_central_ftus(s.crs) for s in srcs):
            mosaic, transform = rio_merge(srcs)
            meta = srcs[0].meta.copy()
            meta.update(
                {
                    "height": mosaic.shape[1],
                    "width": mosaic.shape[2],
                    "transform": transform,
                    "crs": _MERGE_DST_CRS,
                }
            )
            meta["compress"] = "lzw"
            meta["tiled"] = True
            meta["BIGTIFF"] = "IF_SAFER"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(out_path, "w", **meta) as dst:
                dst.write(mosaic)
            return
    except Exception:
        pass
    finally:
        for s in srcs:
            s.close()
        srcs = []

    gdalbuildvrt = shutil.which("gdalbuildvrt")
    gdalwarp = shutil.which("gdalwarp")
    if gdalbuildvrt and gdalwarp:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            vrt = Path(td) / "mosaic.vrt"
            _run_gdal(
                [
                    gdalbuildvrt,
                    "-allow_projection_difference",
                    "-resolution",
                    "highest",
                    str(vrt),
                    *[str(p) for p in paths],
                ],
                "gdalbuildvrt",
            )
            # -of GTiff: GDAL picks output driver from extension; paths like *.tif.new match nothing
            # and gdalwarp exits 1 with no message unless the format is set explicitly.
            _run_gdal(
                [
                    gdalwarp,
                    "-overwrite",
                    "-of",
                    "GTiff",
                    "-r",
                    "bilinear",
                    "-t_srs",
                    "EPSG:6428",
                    "-co",
                    "COMPRESS=LZW",
                    "-co",
                    "TILED=YES",
                    "-co",
                    "BIGTIFF=IF_SAFER",
                    str(vrt),
                    str(out_path),
                ],
                "gdalwarp",
            )
        return

    # No GDAL CLI: reproject each tile to EPSG:6428 (fixes differing WKT for same CRS), then merge.
    with tempfile.TemporaryDirectory() as td:
        aligned: list[Path] = []
        tmp = Path(td)
        for i, p in enumerate(paths):
            with rasterio.open(p) as src:
                dst_crs = _MERGE_DST_CRS
                transform, width, height = calculate_default_transform(
                    src.crs,
                    dst_crs,
                    src.width,
                    src.height,
                    *src.bounds,
                )
                profile = src.profile.copy()
                profile.update(
                    crs=dst_crs,
                    transform=transform,
                    width=width,
                    height=height,
                )
                out_tif = tmp / f"aligned_{i}.tif"
                with rasterio.open(out_tif, "w", **profile) as dst:
                    reproject(
                        source=band(src, 1),
                        destination=band(dst, 1),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=dst_crs,
                        resampling=Resampling.bilinear,
                        src_nodata=src.nodata,
                        dst_nodata=src.nodata,
                    )
                aligned.append(out_tif)

        srcs = [rasterio.open(p) for p in aligned]
        try:
            mosaic, transform = rio_merge(srcs)
            meta = srcs[0].meta.copy()
            meta.update(
                {
                    "height": mosaic.shape[1],
                    "width": mosaic.shape[2],
                    "transform": transform,
                }
            )
            meta["compress"] = "lzw"
            meta["tiled"] = True
            meta["BIGTIFF"] = "IF_SAFER"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(out_path, "w", **meta) as dst:
                dst.write(mosaic)
        finally:
            for s in srcs:
                s.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Pitkin LAS download + DEM mosaic pipeline.")
    parser.add_argument("geojson", type=Path, help="Polygon GeoJSON (same as pitkin_lidar_tiles).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for downloaded .las and per-tile .tif files.",
    )
    parser.add_argument(
        "--max-tiles",
        type=int,
        default=None,
        help="Process only the first N tiles (for testing).",
    )
    parser.add_argument(
        "--merge",
        type=Path,
        default=None,
        help="Optional path to write merged GeoTIFF (all per-tile DEMs).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Only rasterize: expect .las already under output-dir/las/.",
    )
    parser.add_argument(
        "--resolution-m",
        type=float,
        default=1.0,
        help="Grid resolution in meters (default 1).",
    )
    args = parser.parse_args()

    try:
        import laspy  # noqa: F401
    except ImportError:
        print("Install laspy: pip install laspy", file=sys.stderr)
        return 1

    out = args.output_dir.expanduser().resolve()
    las_dir = out / "las"
    tif_dir = out / "dem_tiles"
    las_dir.mkdir(parents=True, exist_ok=True)
    tif_dir.mkdir(parents=True, exist_ok=True)

    geom = load_union_polygon(args.geojson.expanduser().resolve())
    feats = query_intersecting_tiles(
        geom,
        query_url=FEATURESERVER_QUERY_URL,
        out_fields=OUT_FIELDS_FEATURESERVER,
    )
    names = [f["attributes"]["name"] for f in feats if f["attributes"].get("name")]
    if args.max_tiles is not None:
        names = names[: args.max_tiles]

    if not names:
        print("No tiles intersect the polygon.", file=sys.stderr)
        return 1

    print(f"Tiles to process: {len(names)}", file=sys.stderr)
    session = requests.Session()
    session.headers.update({"User-Agent": "elev_maps/1.0 (pitkin_dem_pipeline)"})

    tifs: list[Path] = []
    for i, name in enumerate(names, 1):
        las_path = las_dir / f"{name}.las"
        tif_path = tif_dir / f"{name}.tif"
        print(f"[{i}/{len(names)}] {name}", file=sys.stderr)

        if not args.skip_download:
            if not download_las(name, las_path, session):
                continue
        elif not las_path.exists():
            print(f"  Missing {las_path}, skip", file=sys.stderr)
            continue

        if tif_path.exists() and tif_path.stat().st_size > 0:
            print(f"  Using existing {tif_path.name}", file=sys.stderr)
            tifs.append(tif_path)
            continue

        try:
            las_to_dem_geotiff(
                las_path,
                tif_path,
                resolution_meters=args.resolution_m,
            )
        except Exception as e:
            print(f"  Rasterize failed: {e}", file=sys.stderr)
            continue
        tifs.append(tif_path)

    if not tifs:
        print("No DEM tiles produced.", file=sys.stderr)
        return 1

    print(f"Created {len(tifs)} tile DEMs under {tif_dir}", file=sys.stderr)

    if args.merge:
        print(f"Merging to {args.merge} ...", file=sys.stderr)
        merge_rasters(tifs, args.merge.expanduser().resolve())
        print(f"Done: {args.merge}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())

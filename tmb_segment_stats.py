"""Per-segment distance / vertical gain for a folder of GPX files (one per day).

Usage:
    python tmb_segment_stats.py <gpx_dir> -o tmb_segments.json [--dem dem.tif] [--imperial]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def read_gpx(path: Path) -> list[tuple[float, float, float | None]]:
    """Return [(lon, lat, ele|None), ...] for all trkpts."""
    root = ET.parse(path).getroot()
    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
    pts = []
    for p in root.iter(f"{ns}trkpt"):
        e = p.find(f"{ns}ele")
        pts.append((float(p.get("lon")), float(p.get("lat")),
                    float(e.text) if e is not None and e.text else None))
    return pts


def list_gpx(gpx_dir: Path) -> list[Path]:
    """GPX files in natural order; skips dotfiles (macOS ._ AppleDouble) and dirs."""
    files = []
    for f in sorted(gpx_dir.iterdir(), key=natural_key):
        if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in ("", ".gpx"):
            try:
                if b"<gpx" in f.read_bytes()[:1000]:
                    files.append(f)
            except OSError:
                pass
    return files


def haversine_km(pts) -> float:
    lon = np.radians([p[0] for p in pts]); lat = np.radians([p[1] for p in pts])
    dlat, dlon = np.diff(lat), np.diff(lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
    return float(6371.0088 * 2 * np.arcsin(np.sqrt(a)).sum())


def gain_m(ele: np.ndarray, hysteresis: float = 3.0, median: int = 5) -> float:
    """Elevation gain with median smoothing + hysteresis to reject GPS jitter."""
    ele = ele[np.isfinite(ele)]
    if ele.size < 2:
        return 0.0
    e = median_filter(ele, size=median, mode="nearest")
    gain, ref = 0.0, e[0]
    for v in e[1:]:
        if v >= ref + hysteresis:
            gain += v - ref; ref = v
        elif v <= ref - hysteresis:
            ref = v
    return gain


def sample_dem(pts, dem_path: str) -> np.ndarray:
    import rasterio
    from pyproj import Transformer
    with rasterio.open(dem_path) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = tr.transform([p[0] for p in pts], [p[1] for p in pts])
        vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype=float)
        if src.nodata is not None:
            vals[vals == src.nodata] = np.nan
    return vals


def compute(gpx_dir: Path, dem: str | None = None) -> list[dict]:
    segs = []
    for i, f in enumerate(list_gpx(gpx_dir), 1):
        pts = read_gpx(f)
        ele = np.array([p[2] if p[2] is not None else np.nan for p in pts], dtype=float)
        rec = {"index": i, "name": f"Day {i}", "file": str(f), "points": len(pts),
               "distance_km": round(haversine_km(pts), 2),
               "gain_m": round(gain_m(ele)), "loss_m": round(gain_m(-ele))}
        if dem:
            d = sample_dem(pts, dem)
            rec["gain_m_dem"] = round(gain_m(d, hysteresis=5.0))
            rec["gpx_vs_dem_median_abs_m"] = round(float(np.nanmedian(np.abs(ele - d))), 1)
        segs.append(rec)
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gpx_dir", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("tmb_segments.json"))
    ap.add_argument("--dem", help="optional DEM for gain cross-check")
    ap.add_argument("--imperial", action="store_true", help="table units mi / ft")
    a = ap.parse_args()
    segs = compute(a.gpx_dir, a.dem)
    units = "imperial" if a.imperial else "metric"
    a.out.write_text(json.dumps({"units": units, "segments": segs}, indent=2))
    tot_d = sum(s["distance_km"] for s in segs); tot_g = sum(s["gain_m"] for s in segs)
    for s in segs:
        extra = f"  dem-gain {s['gain_m_dem']:>5} m  |gpx-dem| {s['gpx_vs_dem_median_abs_m']} m" if a.dem else ""
        print(f"{s['name']:<7} {s['distance_km']:7.2f} km  {s['gain_m']:>5} m+{extra}")
    print(f"TOTAL   {tot_d:7.2f} km  {tot_g:>5} m+   -> {a.out}")


if __name__ == "__main__":
    main()

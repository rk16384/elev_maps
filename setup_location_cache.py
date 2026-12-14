#!/usr/bin/env python3
"""Copy reusable cache artifacts from one location to another.

Duplicates DEM and water caches with renamed filenames so a new location
config can regenerate hillshade/shadow/print artifacts without touching the
source location's outputs.

Usage:
    python setup_location_cache.py Utah Utah_hillshade --base-dir /Volumes/sandisk1
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _dem_files(cache_dir: Path, location: str) -> list[Path]:
    return sorted(cache_dir.glob(f"{location}_dem_*.tif"))


def copy_dem(src_dir: Path, dst_dir: Path, src_name: str, dst_name: str) -> None:
    src_files = _dem_files(src_dir, src_name)
    if not src_files:
        raise FileNotFoundError(f"No DEM cache found in {src_dir}")
    if len(src_files) > 1:
        print(f"Warning: multiple DEM files found, using {src_files[0].name}")

    src = src_files[0]
    dst = dst_dir / src.name.replace(f"{src_name}_dem_", f"{dst_name}_dem_", 1)
    if dst.exists():
        print(f"DEM already exists: {dst.name}")
        return
    print(f"Copying DEM ({src.stat().st_size / 1e9:.2f} GB)...")
    shutil.copy2(src, dst)
    print(f"  -> {dst}")


def copy_water(src_dir: Path, dst_dir: Path, src_name: str, dst_name: str) -> None:
    src_sub = src_dir / "water_features"
    if not src_sub.is_dir():
        print("No water_features subfolder; water will be fetched on first run.")
        return

    dst_sub = dst_dir / "water_features"
    dst_sub.mkdir(parents=True, exist_ok=True)

    copied = False
    for src in src_sub.glob(f"*{src_name}*.geojson"):
        dst = dst_sub / src.name.replace(src_name, dst_name)
        if dst.exists():
            print(f"Water cache already exists: {dst.name}")
            continue
        shutil.copy2(src, dst)
        print(f"Copied water: {dst.name}")
        copied = True

    if not copied:
        print("No water geojson files matched; water will be fetched on first run.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Duplicate location cache (DEM + water only).")
    parser.add_argument("source", help="Source location name (e.g. Utah)")
    parser.add_argument("dest", help="Destination location name (e.g. Utah_hillshade)")
    parser.add_argument("--base-dir", default="/Volumes/sandisk1")
    args = parser.parse_args()

    from gb_paths import maps_root
    cache_root = maps_root(args.base_dir)
    src_dir = cache_root / args.source
    dst_dir = cache_root / args.dest

    if not src_dir.is_dir():
        print(f"Error: source cache not found: {src_dir}")
        return 1

    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"Setting up cache: {src_dir.name} -> {dst_dir.name}")

    copy_dem(src_dir, dst_dir, args.source, args.dest)
    copy_water(src_dir, dst_dir, args.source, args.dest)

    print("\nSkipped (will be regenerated): hillshade, shadow, print artifacts")
    print(f"Ready to run: python maps_main.py {args.dest} --base-dir {args.base_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

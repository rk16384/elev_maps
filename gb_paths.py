"""Single source of truth for on-disk locations.

Layout on the drive (``base_dir`` defaults to /Volumes/sandisk1):

    <base_dir>/gradientbounds/
        mountains/<name>/            mesh data (polygon.json, mesh_settings.json, renders, ...)
            outputs/print_<name>_<W>x<H>.png
            mockups/<ratio>/         e.g. mockups/5x4/
        maps/<Location>/             map cache (DEM, hillshade, print artifacts, ...)
            outputs/print_<Location>_<W>x<H>.png
            mockups/<ratio>/
        frame_masks/<ratio>/        frame mask images for mockups
        maps/_shared/                caches shared across map locations
                                     (state_boundary/, water_features/)
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_BASE_DIR = Path("/Volumes/sandisk1")
GB_DIRNAME = "gradientbounds"


def base_dir(base: str | os.PathLike | None = None) -> Path:
    return Path(base or os.getenv("ELEV_MAPS_BASE_DIR") or DEFAULT_BASE_DIR)


def gb_root(base: str | os.PathLike | None = None) -> Path:
    return base_dir(base) / GB_DIRNAME


def mountains_root(base: str | os.PathLike | None = None) -> Path:
    return gb_root(base) / "mountains"


def maps_root(base: str | os.PathLike | None = None) -> Path:
    return gb_root(base) / "maps"


def maps_shared_dir(base: str | os.PathLike | None = None) -> Path:
    """Cache root for layers shared by all map locations (state boundaries, Great Lakes)."""
    return maps_root(base) / "_shared"


def frame_masks_root(base: str | os.PathLike | None = None) -> Path:
    """Frame mask images for room mockups, one folder per ratio (frame_masks/<ratio>/)."""
    return gb_root(base) / "frame_masks"


def outputs_dir(subject_dir: Path) -> Path:
    return Path(subject_dir) / "outputs"


def mockups_dir(subject_dir: Path) -> Path:
    return Path(subject_dir) / "mockups"


def print_filename(name: str, size_key: str, gpx: bool = False) -> str:
    """Common print name for mountains and maps: print_<name>_<W>x<H>.png."""
    return f"{'gpx_' if gpx else ''}print_{name}_{size_key}.png"

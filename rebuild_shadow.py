"""
Rebuild only the drop shadow for a location, without rerunning maps_main.py.

Uses the final DEM that maps_main.py saved to output/ (already filled, reprojected
and sized to the hillshade), recomputes the extrusion shadow with the location's
shadow_config, then rewrites:
    - the shadow cache (<location>_shadow_*.pkl and _shadow_offsets_*.pkl)
    - <location>_print_shadow.png
    - shadow_offsets / shadow_size in <location>_print_meta.json

Only for non-state maps: state maps mask the shadow with the state outline, which
is built inside maps_main.py.

Usage:
    python rebuild_shadow.py johnlauck
"""

from __future__ import annotations

import argparse
import json
import os
import pickle

import rioxarray
from PIL import Image

from map_data import MapData
from maps_main import _cap_print_long_edge, _shadow_to_print_rgba
from utils import create_extrusion_shadow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("location")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--dem", default=None, help="Final DEM to use (default: the one maps_main.py saved)")
    args = parser.parse_args()

    map_data = MapData(location_name=args.location, base_dir=args.base_dir)
    if map_data.location_type == "state":
        raise SystemExit("State maps mask the shadow with the state outline; rerun maps_main.py instead.")

    dem_path = args.dem
    if dem_path is None:
        b = map_data.location_polygon.bounds
        name = f"{map_data.location_name}_{b[0]:.3f}_{b[1]:.3f}_{b[2]:.3f}_{b[3]:.3f}_dem.tif"
        # maps_main.py writes to MapData.output_dir: 'output' (relative to where it ran)
        # unless make_output_dir() moved it to the drive's outputs folder.
        map_data.make_output_dir()
        candidates = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", name),
                      os.path.join("output", name),
                      os.path.join(map_data.output_dir, name)]
        found = [p for p in candidates if os.path.exists(p)]
        if not found:
            raise SystemExit("Final DEM not found in:\n  " + "\n  ".join(candidates)
                             + "\nRun maps_main.py once first, or pass --dem.")
        dem_path = max(found, key=os.path.getmtime)
    if not os.path.exists(dem_path):
        raise SystemExit(f"Final DEM not found: {dem_path}")

    print(f"Loading final DEM {dem_path}...")
    dem = rioxarray.open_rasterio(dem_path).squeeze()
    print(f"DEM {dem.shape[1]}x{dem.shape[0]} px")

    cfg = map_data.shadow_config
    print("Creating shadow...")
    shadow_img, shadow_offsets = create_extrusion_shadow(
        dem,
        light_elevation_deg=cfg["light_elevation_deg"],
        light_azimuth=cfg["light_azimuth"],
        scale=cfg["scale"],
        transparent_background=cfg["transparent_background"],
        state_mask=None,
    )
    del dem

    map_data.save_to_cache("shadow", shadow_img)
    with open(map_data.get_cache_path("shadow_offsets", ".pkl"), "wb") as f:
        pickle.dump(shadow_offsets, f)

    # Print artifacts: same capping as write_print_artifacts, against the hillshade's size.
    meta_path = os.path.join(map_data.cache_dir, f"{map_data.location_name}_print_meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    hs_size = tuple(meta.get("route_canvas_size") or (shadow_img.width - 2 * shadow_offsets[0],
                                                       shadow_img.height - 2 * shadow_offsets[1]))
    max_long_edge_px = int(float(map_data.common_config.get("max_print_long_in", 30.0))
                           * int(map_data.common_config.get("print_dpi", 300)))
    hs_print, shadow_rgba, offsets = _cap_print_long_edge(
        Image.new("L", hs_size), _shadow_to_print_rgba(shadow_img), shadow_offsets, max_long_edge_px)
    if meta.get("hillshade_size") and list(hs_print.size) != list(meta["hillshade_size"]):
        print(f"Warning: print hillshade is {meta['hillshade_size']} but this shadow expects "
              f"{list(hs_print.size)}; rerun maps_main.py if the shadow looks misaligned.")

    shadow_path = os.path.join(map_data.cache_dir, f"{map_data.location_name}_print_shadow.png")
    shadow_rgba.save(shadow_path)
    print(f"Saved print shadow: {shadow_path}")

    meta["shadow_offsets"] = list(offsets)
    meta["shadow_size"] = list(shadow_rgba.size)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Updated print metadata: {meta_path}")


if __name__ == "__main__":
    main()

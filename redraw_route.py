"""Redraw the GPX route + markers onto the St. George Marathon print hillshade
without regenerating the terrain. Base image: <loc>_hillshade_noRoute.png if
present (edit it by hand), else the cached hillshade .pkl. Route style comes from
route_config in location_configs.json. Run with the rvt_env python from the repo root."""
import ast, json, pickle, shutil, numpy as np
from PIL import Image, ImageDraw, ImageFont
src = open("maps_main.py").read()
ns = {"np": np, "Image": Image, "ImageDraw": ImageDraw, "ImageFont": ImageFont}
for n in ast.parse(src).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("load_gpx_track", "draw_route_on_hillshade", "_draw_mile_markers"):
        exec(ast.get_source_segment(src, n), ns)
d = "/Volumes/sandisk1/gradientbounds/maps/St. George Marathon/"; loc = "St. George Marathon"
meta = json.load(open(f"{d}{loc}_print_meta.json"))
class Dem:  # minimal stand-in for dem_data.rio
    class rio:
        @staticmethod
        def bounds(): return tuple(meta["dem_bounds"])
        class crs:
            @staticmethod
            def to_wkt(): return meta["dem_crs"]
rc = json.load(open("location_configs.json"))[loc]["route_config"]
import os
edited = f"{d}{loc}_hillshade_noRoute.png"  # hand-edited base (brightness/contrast etc.)
hs = (Image.open(edited).convert("RGB") if os.path.exists(edited)
      else Image.fromarray(pickle.load(open(f"{d}{loc}_hillshade_-113.826_37.073_-113.470_37.438.pkl", "rb"))))
out = ns["draw_route_on_hillshade"](hs, ns["load_gpx_track"](rc["gpx_path"]), Dem,
    color=tuple(rc["color"]), width=rc["line_width_px"], opacity=rc["opacity"],
    outline_color=tuple(rc["outline_color"]), outline_width=rc["outline_width_px"],
    mile_markers=rc["mile_markers"])
p = f"{d}{loc}_print_hillshade.png"
old = Image.open(p.replace(".png", "_noMarkers_bak.png"))
out = out.resize(old.size, Image.LANCZOS); out.putalpha(old.getchannel("A"))
out.save(p); print("saved", out.size)

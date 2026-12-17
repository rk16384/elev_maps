import json
import os
from pathlib import Path
from shapely.geometry import Polygon
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter, ImageOps
import xdem
from map_layers import ElevationLayer, WaterLayer, StateBoundaryLayer
from utils import reproject_to_web_mercator, create_extrusion_shadow, create_ray_traced_hillshade
import math
import os
import geopandas as gpd
from typing import Optional, Tuple
from map_data import MapData
import osm_layer
from route_overlay import RouteGeometry, load_gpx_track, render_route_layer
import circle_area
from config_io import CONFIG_PATH, dumps_config
import xarray
from affine import Affine
from rvt import vis as rvt_vis
from scipy.ndimage import gaussian_filter
from rasterio.fill import fillnodata
from rasterio.features import rasterize
import time as time

def create_debug_grid_image(hillshade_img, tiles, dem_crs, dem_transform):
    """
    Creates a transparent image with tile boundaries and numbers overlaid.
    """
    grid_img = Image.new('RGBA', hillshade_img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(grid_img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 40)
    except IOError:
        font = ImageFont.load_default()

    # Create a single GeoDataFrame for reprojection
    tile_geometries = [tile for tile in tiles]
    gdf = gpd.GeoDataFrame(geometry=tile_geometries, crs="EPSG:4326")
    gdf_proj = gdf.to_crs(dem_crs)

    for i, proj_geom in enumerate(gdf_proj.geometry):
        # Get bounds of the reprojected geometry
        minx, miny, maxx, maxy = proj_geom.bounds

        # Convert map coordinates to pixel coordinates
        # ~transform converts from world to pixel coordinates
        px_minx, px_miny = ~dem_transform * (minx, miny)
        px_maxx, px_maxy = ~dem_transform * (maxx, maxy)
        
        # Draw rectangle, ensuring coordinates are correctly ordered for PIL
        draw.rectangle(
            [min(px_minx, px_maxx), min(px_miny, px_maxy), max(px_minx, px_maxx), max(px_miny, px_maxy)],
            outline='red',
            width=3
        )
        # Draw tile number at the top-left corner of the pixel box
        draw.text((min(px_minx, px_maxx) + 10, min(px_miny, px_maxy) + 10), str(i + 1), fill='red', font=font)

    return grid_img


def rvt_combo_save(hillshade_data, filename):
    if hillshade_data.max() == hillshade_data.min():
        hillshade_uint8 = np.full_like(hillshade_data, 255, dtype=np.uint8)
    else:
        hillshade_uint8 = (
            (hillshade_data - hillshade_data.min())
            * 255
            / (hillshade_data.max() - hillshade_data.min())
        ).astype(np.uint8)

    hillshade = Image.fromarray(hillshade_uint8)
    hillshade.save(f"{filename}.png", format="PNG", optimize=True)


def test_rvt_combos(hillshade_data, prefix):

    # mean
    # hillshade = np.nanmean(hillshade_data, axis=0)
    # rvt_combo_save(hillshade, f"{prefix}_mean")
    # percentile 90
    # hillshade = np.percentile(hillshade_data, 90, axis=0)
    # rvt_combo_save(hillshade, f"{prefix}_percentile_90")
    # weighted mean
    primary = 0.6
    hillshade = primary*hillshade_data[0]
    num_to_divide = len(hillshade_data) - 1
    if num_to_divide > 0:
        muiltiply_factor = (1 - primary) / num_to_divide
        for i in range(1,len(hillshade_data)):
            hillshade += muiltiply_factor*hillshade_data[i]

    return hillshade

def rvt_hillshade(dem_array, res_x, res_y, sun_altitude, nr_directions=4):
    hillshade_data = rvt_vis.multi_hillshade(
            dem=dem_array.astype(np.float32),
            resolution_x=res_x,
            resolution_y=res_y,
            nr_directions=nr_directions,
            sun_elevation=sun_altitude,
        )
    return hillshade_data

def try_diff_rvt(dem_array, res_x, res_y):

    for nr_directions in [2, 4, 6, 8]:
        for sun_altitude in [15, 30, 45]:
            hillshade_data = rvt_hillshade(dem_array, res_x, res_y, sun_altitude, nr_directions)
            test_rvt_combos(hillshade_data, f"rvt_hillshade_nr_directions_{nr_directions}_sun_altitude_{sun_altitude}")

def norm_hillshade(dem, sun_azimuth, sun_altitude):
    hillshade = xdem.terrain.hillshade(
            dem,
            azimuth=sun_azimuth,
            altitude=sun_altitude,
        )
    hillshade_data = hillshade.data.squeeze()

    return hillshade_data


def _water_body_polygons_for_dem(water_layer, map_data):
    """Water-body polygons (lakes, reservoirs; not river lines) in the DEM's CRS.

    Overlapping features (NHD has small- and large-scale versions of the same lake)
    are merged, then split into separate bodies so each one gets its own level.
    """
    from shapely.ops import unary_union
    try:
        features = water_layer.get_water_features(
            polygon_geom=map_data.location_polygon,
            use_cache=map_data.use_cache_water,
            state_polygon=map_data.location_polygon,
            water_filter_config=map_data.location_config.get('water_filter_config', None),
            water_mask_config=map_data.location_config.get('water_mask_config', None),
        )
    except Exception as e:
        print(f"Could not load water features for nodata fill ({e}); interpolating everything.")
        return None
    if features is None or features.empty:
        return None
    features = features.to_crs(map_data.dem_data.rio.crs)
    polys = [g for g in features.geometry
             if g is not None and not g.is_empty and g.geom_type in ('Polygon', 'MultiPolygon')]
    if not polys:
        return None
    merged = unary_union(polys)
    return list(getattr(merged, 'geoms', [merged]))


def _water_surface_level(values):
    """Water surface elevation from DEM values under one water body.

    The surface is the most common value (DEMs store open water as one flat value);
    outlines can also cover higher shore or playa, so a median would sit too high.
    """
    if values.size > 5_000_000:
        values = values[:: values.size // 5_000_000]
    vals, counts = np.unique(np.round(values, 1), return_counts=True)
    return float(vals[np.argmax(counts)])


def _flatten_water_bodies(dem_values, transform, water_polygons):
    """Set every pixel under each water body to that body's flat surface level.

    Water is painted over these pixels later, so real or filled terrain there only
    adds shading artifacts (tile seams, steps) and shadows onto the shore. Flat
    water still catches cast shadows from nearby terrain.
    """
    from rasterio.windows import from_bounds, Window, transform as window_transform
    h, w = dem_values.shape
    full = Window(0, 0, w, h)
    total = 0
    for poly in sorted(water_polygons, key=lambda g: g.area, reverse=True):
        try:
            win = from_bounds(*poly.bounds, transform=transform).round_offsets().round_lengths()
            win = win.intersection(full)
        except Exception:
            continue  # outside the DEM
        r0, c0 = int(win.row_off), int(win.col_off)
        r1, c1 = r0 + int(win.height), c0 + int(win.width)
        if r1 <= r0 or c1 <= c0:
            continue
        sub = dem_values[r0:r1, c0:c1]
        mask = rasterize([poly], out_shape=sub.shape,
                         transform=window_transform(Window(c0, r0, c1 - c0, r1 - r0), transform),
                         fill=0, dtype=np.uint8).astype(bool)
        if not mask.any():
            continue
        under = sub[mask]
        valid = under[~np.isnan(under)]
        if valid.size:
            level = _water_surface_level(valid)
        else:
            # No data under this body at all: use the lowest nearby shore.
            ring = sub[~mask]
            ring = ring[~np.isnan(ring)]
            if not ring.size:
                continue
            level = float(np.percentile(ring, 5))
        sub[mask] = level
        total += int(mask.sum())
    if total:
        print(f"Flattened {total:,} pixels under {len(water_polygons)} water bodies to their surface levels")


def interpolate_dem_nodata(dem_data, location_polygon, max_search_distance=1000, water_polygons=None):
    """
    Interpolate NaN and -9999 nodata values within a boundary polygon.
    
    Args:
        dem_data: xarray DataArray with elevation data
        location_polygon: Shapely polygon defining the boundary (in EPSG:4326)
        max_search_distance: Maximum pixels to search for valid data during interpolation
        water_polygons: Optional water-body polygons in the DEM's CRS. Every pixel under
            each one is set to that body's flat surface level instead of interpolated.
    
    Returns:
        Updated dem_data with interpolated values inside the boundary
    """
    dem_values = dem_data.values.squeeze().astype(np.float32)
    
    # Treat -9999 as nodata
    nodata_mask = dem_values == -9999
    if nodata_mask.any():
        print(f"Converting {nodata_mask.sum():,} pixels with -9999 to NaN...")
        dem_values[nodata_mask] = np.nan
    
    # Treat values at or very close to 0.0 as nodata (use small threshold for float precision)
    zero_mask = np.abs(dem_values) < 0.0001
    if zero_mask.any():
        print(f"Converting {zero_mask.sum():,} pixels with ~0.0 elevation to NaN...")
        dem_values[zero_mask] = np.nan
    
    if water_polygons:
        _flatten_water_bodies(dem_values, dem_data.rio.transform(), water_polygons)

    nan_count_before = np.isnan(dem_values).sum()
    
    if nan_count_before > 0:
        print(f"Found {nan_count_before:,} NaN pixels in DEM, interpolating within boundary...")
        
        # Create a mask of pixels within the boundary
        transform = dem_data.rio.transform()
        dem_crs = dem_data.rio.crs
        
        # Reproject polygon to DEM CRS
        state_gdf = gpd.GeoDataFrame(geometry=[location_polygon], crs="EPSG:4326")
        state_gdf_proj = state_gdf.to_crs(dem_crs)
        polygon_proj = state_gdf_proj.geometry.iloc[0]
        
        # Rasterize the boundary to create a mask (1 = inside, 0 = outside)
        boundary_mask = rasterize(
            [(polygon_proj, 1)],
            out_shape=dem_values.shape,
            transform=transform,
            fill=0,
            dtype=np.uint8
        )
        
        # Identify NaN pixels inside the boundary that need filling
        interior_nan_mask = (boundary_mask == 1) & np.isnan(dem_values)
        interior_nan_count = interior_nan_mask.sum()
        print(f"  NaN pixels inside boundary: {interior_nan_count:,}")
        
        # Create working copy with outside-boundary pixels set to mean interior elevation
        # This gives fillnodata valid "edges" to interpolate from
        dem_work = dem_values.copy()
        interior_valid = (boundary_mask == 1) & ~np.isnan(dem_values)
        if interior_valid.any():
            mean_interior = np.nanmean(dem_values[boundary_mask == 1])
            # Set outside boundary to mean value (provides interpolation boundary)
            dem_work[boundary_mask == 0] = mean_interior
        
        # Now fillnodata only needs to fill interior gaps
        valid_data_mask = ~np.isnan(dem_work)
        
        dem_filled = fillnodata(
            dem_work,
            mask=valid_data_mask,
            max_search_distance=max_search_distance,
            smoothing_iterations=2  # smooth edges after interpolation
        )
        
        # Apply filled values only to interior NaN pixels, keep original elsewhere
        dem_values_new = np.where(
            interior_nan_mask,
            dem_filled,
            dem_values
        )

        
        nan_count_after = np.isnan(dem_values_new).sum()
        interior_nan_remaining = ((boundary_mask == 1) & np.isnan(dem_values_new)).sum()
        nan_filled = nan_count_before - nan_count_after
        print(f"Interpolated {nan_filled:,} NaN pixels")
        print(f"  Interior NaN remaining: {interior_nan_remaining:,}")
        print(f"  Outside boundary NaN: {nan_count_after - interior_nan_remaining:,}")
        dem_values = dem_values_new
    
    # Update the DEM data
    if len(dem_data.shape) == 3:
        dem_data.values[0] = dem_values
    else:
        dem_data.values[:] = dem_values
    
    return dem_data

     
import math
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import tempfile

try:
    import richdem as rd  # type: ignore[import]  # optional
except ImportError:
    rd = None

# Optional imports for advanced renderers; guard use inside functions.
try:
    import pyvista as pv
except ImportError:
    pv = None

# Mitsuba ships its own math stack; only import when needed to avoid startup cost.
try:
    import mitsuba as mi
except ImportError:
    mi = None


def _detect_system_ram_gb() -> float:
    """Total physical RAM in GiB. Portable across macOS/Linux; falls back to 16."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
    except (ValueError, AttributeError, OSError):
        return 16.0


def _available_render_memory_gb(blender_cfg: dict) -> float:
    """Estimate RAM (GiB) the Blender subprocess may safely use for its peak.

    On Apple Silicon the CPU and GPU share one memory pool and this parent
    process stays resident while Blender runs, so the budget is:

        total RAM  -  what we hold resident (RSS)  -  OS headroom

    We deliberately do NOT use psutil's ``available`` figure: on macOS most of
    the shortfall after loading a large DEM and writing debug rasters is
    *reclaimable* file cache, which the kernel evicts the moment Cycles asks for
    memory. Bounding by ``available`` therefore massively under-sizes the render
    (e.g. clamping a 48 Mpx render down to 14 Mpx). Subtracting our own RSS
    instead adapts to how much the pipeline is genuinely holding while leaving a
    fixed cushion for the OS and other apps.

    Config knobs (under ``blender_config``):
      - ``os_headroom_gb``   (default 4.0): cushion left for OS + other apps.
      - ``ram_reserve_gb``   (default 7.0): used only in the no-psutil fallback.
      - ``max_render_mem_gb``: optional hard cap on the returned budget.

    Result is clamped to ``[2 GB, total RAM]``.
    """
    total_gb = _detect_system_ram_gb()
    os_headroom = float(blender_cfg.get("os_headroom_gb", 4.0))
    try:
        import gc
        import psutil

        gc.collect()
        rss_gb = psutil.Process().memory_info().rss / (1024 ** 3)
        usable = total_gb - rss_gb - os_headroom
        source = (f"total {total_gb:.0f} GB - our RSS {rss_gb:.1f} GB "
                  f"- OS headroom {os_headroom:.1f} GB")
    except Exception:
        reserve_gb = float(blender_cfg.get("ram_reserve_gb", 7.0))
        usable = total_gb - reserve_gb
        source = f"static {total_gb:.0f} GB - {reserve_gb:.0f} GB reserve"

    max_cap = blender_cfg.get("max_render_mem_gb")
    if max_cap is not None:
        usable = min(usable, float(max_cap))

    usable = max(2.0, min(usable, total_gb))
    print(f"  Render memory budget source: {source} -> {usable:.1f} GB usable")
    return float(usable)


# Viewing-distance quality tiers for print-size guidance, keyed by DPI.
# 300 dpi = fine-art / handheld viewing; 180 dpi = recommended max for framed
# wall art; 120 dpi = large poster viewed from a distance.
_PRINT_QUALITY_TIERS = {
    "fine_art_300dpi": 300,
    "recommended_180dpi": 180,
    "poster_120dpi": 120,
}


def _recommend_print_size(px_w: int, px_h: int) -> dict:
    """Recommended print dimensions (inches) for a rendered pixel size.

    The rendered clay image is smooth-shaded relief, so its printable size is
    governed by its own pixel dimensions. Returns, per quality tier, the largest
    print that still meets that tier's DPI.
    """
    tiers = {}
    for name, dpi in _PRINT_QUALITY_TIERS.items():
        tiers[name] = {
            "dpi": dpi,
            "width_in": round(px_w / dpi, 1),
            "height_in": round(px_h / dpi, 1),
        }
    return {
        "render_pixels": {"width": int(px_w), "height": int(px_h),
                          "megapixels": round(px_w * px_h / 1e6, 1)},
        "tiers": tiers,
    }


def create_blender_hillshade(dem_data, hillshade_config: dict, output_dir: str,
                             building_relief: Optional[np.ndarray] = None,
                             water_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Render a clay/plaster hillshade using Blender Cycles.

    ``building_relief``: building heights in the DEM's horizontal units (see
    osm_layer.building_relief). The terrain is normalized to its own range, so these
    are added after normalization, at true proportion to the map's width.

    ``blender_config.cast_shadows``: ``"all"`` (default) or ``"buildings"``. With
    ``"buildings"`` the terrain is still shaded by slope but casts no shadows, so on a
    flat, heavily exaggerated city a few-meter rail embankment no longer throws a
    shadow hundreds of meters long. Only buildings cast shadows on land; the land's
    shadows on water (``water_mask``) are computed in numpy (sun_shadow.py) and
    darkened by ``land_shadow_on_water`` (0 = no shadow, 1 = black; default 0.40, which matches
    Blender's own shadowed-to-lit ratio for this clay material).

    Returns an HxWx3 uint8 RGB numpy array matching the DEM dimensions.
    """
    import json
    import re
    import subprocess

    BLENDER_PATH = "/Applications/Blender.app/Contents/MacOS/Blender"
    RENDER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender_clay_render.py")

    blender_cfg = hillshade_config.get("blender_config", {})

    dem_values = dem_data.values.squeeze().astype(np.float32)
    h, w = dem_values.shape
    print(f"  DEM shape: {h} x {w} ({h * w / 1e6:.1f} Mpx)")

    nan_mask = np.isnan(dem_values) | (dem_values < -9000)
    if nan_mask.any():
        valid = dem_values[~nan_mask]
        fill_val = float(np.nanmedian(valid)) if valid.size > 0 else 0.0
        dem_values[nan_mask] = fill_val

    vertical_exag = hillshade_config.get("vertical_exaggeration", 2.0)
    dem_values = dem_values * vertical_exag
    cast_shadows = blender_cfg.get("cast_shadows", "all")
    if cast_shadows not in ("all", "buildings"):
        raise ValueError(f"blender_config.cast_shadows must be 'all' or 'buildings', not {cast_shadows!r}")
    buildings_only = cast_shadows == "buildings"

    aspect_ratio_src = h / w  # rows / cols

    # --- Memory budget --------------------------------------------------------
    # Apple Silicon shares one unified memory pool between CPU and GPU, and this
    # parent process (DEM, masks, water) stays resident while Blender runs. Size
    # the mesh and render so their combined peak stays well under available RAM;
    # otherwise the OS OOM-kills Blender (exit -9) or Cycles fails to allocate
    # (exit 1). We budget off *live* free memory so the render grows to fill
    # whatever headroom exists (biggest safe image) instead of a fixed guess.
    ram_gb = _detect_system_ram_gb()
    usable_gb = _available_render_memory_gb(blender_cfg)
    # Empirical peak cost: ~0.9 KB per source mesh vertex (Blender mesh + Cycles
    # triangulation + BVH); ~80 B per output pixel (film + OpenImageDenoise).
    mesh_vertex_budget = int(usable_gb * 0.5 * (1024 ** 3) / 900)
    if buildings_only and building_relief is not None:
        # The shadow-casting copy of the buildings is a second mesh; share the budget.
        caster_frac = float(np.count_nonzero(building_relief)) / building_relief.size
        mesh_vertex_budget = int(mesh_vertex_budget / (1.0 + 1.3 * caster_frac))
    render_pixel_budget = int(usable_gb * 0.4 * (1024 ** 3) / 80)
    print(f"  System RAM: {ram_gb:.0f} GB | usable for Blender: ~{usable_gb:.1f} GB")
    print(f"  Budgets -> mesh: {mesh_vertex_budget / 1e6:.1f}M verts, "
          f"render: {render_pixel_budget / 1e6:.0f} Mpx")

    # --- Target render resolution from print/DPI requirement ------------------
    target_dpi = blender_cfg.get("target_dpi", 300)
    print_long_in = blender_cfg.get("target_print_long_in", 30.0)
    if "render_resolution_x" in blender_cfg:
        render_w = int(blender_cfg["render_resolution_x"])
        render_h = int(blender_cfg.get("render_resolution_y", round(render_w * aspect_ratio_src)))
    elif w >= h:
        render_w = int(round(target_dpi * print_long_in))
        render_h = int(round(render_w * aspect_ratio_src))
    else:
        render_h = int(round(target_dpi * print_long_in))
        render_w = int(round(render_h / aspect_ratio_src))
    print(f"  Requested render: {render_w} x {render_h} "
          f"({render_w * render_h / 1e6:.1f} Mpx) @ {target_dpi} dpi over {print_long_in}in")

    # The source DEM is the ceiling on real detail (the mesh never upsamples it),
    # so rendering more pixels than the DEM only supersamples and is then discarded
    # by the final resize-to-DEM. Cap the auto-sized render to the DEM footprint.
    if "render_resolution_x" not in blender_cfg and render_w * render_h > w * h:
        s = ((w * h) / (render_w * render_h)) ** 0.5
        render_w = max(1, int(render_w * s))
        render_h = max(1, int(render_h * s))
        print(f"  Capped render to DEM resolution: {render_w} x {render_h} "
              f"({render_w * render_h / 1e6:.1f} Mpx)")

    if render_w * render_h > render_pixel_budget:
        s = (render_pixel_budget / (render_w * render_h)) ** 0.5
        render_w = max(1, int(render_w * s))
        render_h = max(1, int(render_h * s))
        eff_dpi = max(render_w, render_h) / print_long_in
        print(f"  Render exceeds budget; clamped to {render_w} x {render_h} "
              f"({render_w * render_h / 1e6:.1f} Mpx, ~{eff_dpi:.0f} dpi)")

    # --- Mesh resolution: minimum necessary -----------------------------------
    # The relief is smooth-shaded, so mesh density never needs to exceed the output
    # resolution. Cap to the render size, an optional explicit max_mesh_dimension,
    # and the vertex budget; then downsample the DEM to exactly that size -- the
    # minimum DEM needed to feed the mesh.
    mesh_w, mesh_h = render_w, render_h
    max_mesh_dim = blender_cfg.get("max_mesh_dimension")
    if max_mesh_dim is not None and max(mesh_w, mesh_h) > max_mesh_dim:
        s = max_mesh_dim / max(mesh_w, mesh_h)
        mesh_w, mesh_h = int(mesh_w * s), int(mesh_h * s)
    pad_overhead = 1.21  # 5% edge padding on both sides => (1.1)^2
    if mesh_w * mesh_h * pad_overhead > mesh_vertex_budget:
        s = (mesh_vertex_budget / (mesh_w * mesh_h * pad_overhead)) ** 0.5
        mesh_w, mesh_h = int(mesh_w * s), int(mesh_h * s)
    mesh_w, mesh_h = min(mesh_w, w), min(mesh_h, h)  # never upsample the source DEM

    if building_relief is not None:
        building_relief = np.asarray(building_relief, dtype=np.float32).reshape(h, w)
    if (mesh_h, mesh_w) != (h, w):
        from scipy.ndimage import zoom as scipy_zoom

        dem_values = scipy_zoom(dem_values, (mesh_h / h, mesh_w / w), order=1, mode="nearest")
        if building_relief is not None:
            building_relief = scipy_zoom(building_relief, (mesh_h / h, mesh_w / w), order=0, mode="nearest")
        print(f"  Downsampled DEM/mesh: ({h},{w}) -> {dem_values.shape} "
              f"({dem_values.shape[0] * dem_values.shape[1] / 1e6:.2f}M verts)")

    elev_min = float(np.nanmin(dem_values))
    elev_max = float(np.nanmax(dem_values))
    elev_range = elev_max - elev_min
    if elev_range == 0:
        heightmap = np.zeros_like(dem_values)
    else:
        heightmap = (dem_values - elev_min) / elev_range

    terrain_heightmap = heightmap.copy() if buildings_only else None
    if building_relief is not None:
        # Blender maps heightmap 1.0 to z_scale * plane width, and the plane spans the
        # DEM's full width; buildings may rise above 1.0.
        map_width = w * abs(float(dem_data.rio.resolution()[0]))
        z_fraction = float(blender_cfg.get("z_scale", 0.25))
        heightmap = heightmap + building_relief / (map_width * z_fraction)
        print(f"  Buildings added: max {float(building_relief.max()) / (map_width * z_fraction):.2f} "
              f"x terrain range")

    mesh_h, mesh_w = heightmap.shape
    aspect_ratio = mesh_h / mesh_w

    pad_frac = 0.05
    pad_h = max(1, int(mesh_h * pad_frac))
    pad_w = max(1, int(mesh_w * pad_frac))
    heightmap = np.pad(heightmap, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    padded_h, padded_w = heightmap.shape
    print(f"  Padded heightmap: {mesh_h}x{mesh_w} -> {padded_h}x{padded_w} (pad {pad_h},{pad_w})")

    blender_output_dir = os.path.join(output_dir, "_blender_work")
    os.makedirs(blender_output_dir, exist_ok=True)

    heightmap_path = os.path.join(blender_output_dir, "_heightmap.npy")
    np.save(heightmap_path, heightmap)

    caster_mask_path = None
    land_light = None
    if buildings_only:
        if building_relief is not None:
            caster = np.pad(building_relief > 0, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
            caster_mask_path = os.path.join(blender_output_dir, "_caster_mask.npy")
            np.save(caster_mask_path, caster)
            print(f"  Shadows from buildings only: {int(caster.sum()):,} caster cells")
        else:
            print("  Shadows from buildings only, but there are no buildings: land casts no shadows")
        if water_mask is not None and np.any(water_mask):
            import sun_shadow
            z_fraction = float(blender_cfg.get("z_scale", 0.25))
            t_pad = np.pad(terrain_heightmap, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
            land_light = sun_shadow.light_fraction(
                t_pad * z_fraction * 10.0, 10.0 / (padded_w - 1),
                float(hillshade_config.get("sun_azimuth", 315)),
                float(hillshade_config.get("sun_altitude", 30)),
                float(blender_cfg.get("sun_angle", 8.0)),
            )[pad_h:pad_h + mesh_h, pad_w:pad_w + mesh_w]
            np.save(os.path.join(blender_output_dir, "_land_light.npy"), land_light)
            np.save(os.path.join(blender_output_dir, "_terrain_heightmap.npy"), t_pad)
        del terrain_heightmap

    render_config = {
        "output_dir": blender_output_dir,
        "heightmap_path": os.path.abspath(heightmap_path),
        "sun_azimuth": float(hillshade_config.get("sun_azimuth", 315)),
        "sun_elevation": float(hillshade_config.get("sun_altitude", 30)),
        "sun_intensity": blender_cfg.get("sun_intensity", 4.0),
        "sun_angle": blender_cfg.get("sun_angle", 8.0),
        "ambient_strength": blender_cfg.get("ambient_strength", 0.20),
        "base_color": blender_cfg.get("base_color", [0.85, 0.85, 0.85]),
        "roughness": blender_cfg.get("roughness", 0.8),
        "subsurface": blender_cfg.get("subsurface", 0.05),
        "z_scale": blender_cfg.get("z_scale", 0.25),
        "render_samples": blender_cfg.get("render_samples", 128),
        "use_denoiser": blender_cfg.get("use_denoiser", True),
        "render_resolution_x": render_w,
        "render_resolution_y": render_h,
        "tile_size": blender_cfg.get("tile_size", 2048),
        "save_grayscale": blender_cfg.get("save_grayscale", False),
        "caster_mask_path": os.path.abspath(caster_mask_path) if caster_mask_path else None,
        "cast_shadows": cast_shadows,
        "padding": {
            "original_h": mesh_h,
            "original_w": mesh_w,
            "pad_h": pad_h,
            "pad_w": pad_w,
        },
        "dem_metadata": {
            "original_shape": [mesh_h, mesh_w],
            "elev_min": elev_min,
            "elev_max": elev_max,
            "elev_range": elev_range,
            "aspect_ratio": aspect_ratio,
        },
    }

    config_path = os.path.join(blender_output_dir, "_render_config.json")
    with open(config_path, "w") as f:
        json.dump(render_config, f, indent=2)

    # The working dir is shared across locations (under output_dir), so a previous
    # render's output could otherwise be read back if Blender exits 0 without
    # producing a new image. Delete stale outputs so we only ever read a fresh render.
    for _stale in ("clay_render_rgb.png", "clay_render_grayscale.png"):
        _sp = os.path.join(blender_output_dir, _stale)
        if os.path.exists(_sp):
            os.remove(_sp)

    render_w = render_config["render_resolution_x"]
    render_h = render_config["render_resolution_y"]
    total_pixels = render_w * render_h
    mesh_verts = padded_h * padded_w
    render_s = total_pixels * 22.3e-6
    mesh_s = mesh_verts * 0.76e-6
    est_s = render_s + mesh_s + 5
    if est_s < 60:
        est_str = f"~{est_s:.0f}s"
    elif est_s < 3600:
        est_str = f"~{est_s / 60:.0f} min"
    else:
        est_str = f"~{est_s / 3600:.1f} hr"

    print(f"  Render resolution: {render_w} x {render_h} ({total_pixels / 1e6:.1f} Mpx)")
    print(f"  Mesh vertices: {mesh_verts:,}")
    print(f"  Estimated time: {est_str}")

    cmd = [BLENDER_PATH, "--background", "--python", RENDER_SCRIPT, "--", config_path]

    # Release our own transient buffers so the subprocess inherits maximum free
    # RAM. The heightmap is already persisted to disk; Blender reads it back.
    import gc

    del heightmap, dem_values
    gc.collect()

    t0 = time.time()
    progress_re = re.compile(r"PROGRESS elapsed=([\d.]+)s")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        universal_newlines=True,
    )
    for line in proc.stdout:
        elapsed = time.time() - t0
        line = line.rstrip()
        progress_match = progress_re.search(line)
        if progress_match:
            render_elapsed = float(progress_match.group(1))
            print(f"  [{elapsed:6.0f}s] Rendering... {render_elapsed:.0f}s elapsed", flush=True)
        elif any(
            k in line
            for k in [
                "Building mesh",
                "Mesh built",
                "Render completed",
                "Using GPU",
                "Heightmap shape",
                "Z range",
                "Rendering",
                "[",
                "Done",
            ]
        ):
            print(f"  [{elapsed:6.0f}s] {line.strip()}", flush=True)

    proc.wait()
    elapsed = time.time() - t0

    if proc.returncode != 0:
        raise RuntimeError(f"Blender exited with code {proc.returncode} after {elapsed:.1f}s")

    print(f"  Blender finished in {elapsed:.1f}s")

    rgb_path = os.path.join(blender_output_dir, "clay_render_rgb.png")
    if not os.path.exists(rgb_path):
        raise FileNotFoundError(f"Blender render output not found: {rgb_path}")

    rgb_img = Image.open(rgb_path)

    # No crop: blender_clay_render.setup_camera already frames only the unpadded
    # area (render_config["padding"]), so the padding never appears in the image.
    # Cropping again here zoomed the relief ~1.1x and misregistered it vs. the DEM.
    rw, rh = rgb_img.size
    print(f"  Render: ({rw},{rh}) (camera framed the unpadded area; no crop needed)")

    # --- Recommended max print size -------------------------------------------
    # The cropped render is the true resolution of the plaster image; the later
    # resize-to-DEM adds pixels but no detail. Base the guidance on these pixels.
    content_w, content_h = rgb_img.size
    recommendation = _recommend_print_size(content_w, content_h)
    rec_path = os.path.join(blender_output_dir, "print_recommendation.json")
    try:
        with open(rec_path, "w") as f:
            json.dump(recommendation, f, indent=2)
    except OSError:
        rec_path = None
    rec = recommendation["tiers"]["recommended_180dpi"]
    fine = recommendation["tiers"]["fine_art_300dpi"]
    poster = recommendation["tiers"]["poster_120dpi"]
    print("  " + "-" * 58)
    print(f"  RENDERED PLASTER RESOLUTION: {content_w} x {content_h} px "
          f"({recommendation['render_pixels']['megapixels']} Mpx)")
    print("  RECOMMENDED MAX PRINT SIZE:")
    print(f"    - Fine art  (300 dpi): {fine['width_in']}\" x {fine['height_in']}\"")
    print(f"    - Wall art  (180 dpi): {rec['width_in']}\" x {rec['height_in']}\"  <-- recommended")
    print(f"    - Poster    (120 dpi): {poster['width_in']}\" x {poster['height_in']}\"")
    if rec_path:
        print(f"  (saved to {rec_path})")
    print("  " + "-" * 58)

    if land_light is not None:
        # Darken water where the land shades it (the render only has building shadows).
        rw, rh = rgb_img.size
        light = np.asarray(Image.fromarray(land_light.astype(np.float32), "F").resize(
            (rw, rh), Image.Resampling.BILINEAR))
        wm = np.asarray(Image.fromarray(np.asarray(water_mask, dtype=bool).reshape(h, w).astype(np.uint8) * 255,
                                        "L").resize((rw, rh), Image.Resampling.NEAREST)) > 0
        dark = float(blender_cfg.get("land_shadow_on_water", 0.40))
        rgb = np.asarray(rgb_img.convert("RGB")).astype(np.float32)
        factor = 1.0 - dark * (1.0 - light[wm])
        rgb[wm] *= factor[:, None]
        rgb_img = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), "RGB")
        print(f"  Land shadows on water: {np.mean(light[wm] < 0.95):.1%} of water pixels shaded")

    result = np.array(rgb_img.convert("RGB")).astype(np.uint8)

    if result.shape[:2] != (h, w):
        rgb_img_resized = rgb_img.resize((w, h), Image.Resampling.LANCZOS)
        result = np.array(rgb_img_resized.convert("RGB")).astype(np.uint8)
        print(f"  Resized render from {rgb_img.size} to ({w}, {h}) to match DEM")

    print(f"  Blender hillshade shape: {result.shape}")
    return result


def create_hillshade(
    dem_data,
    sun_azimuth=315,
    sun_altitude=45,
    vertical_exaggeration=1.0,
    hillshade_type="og",
):
    from scipy.ndimage import gaussian_filter
    
    # Smooth DEM to remove micro-discontinuities that cause grid artifacts
    dem_values = dem_data.values.squeeze().astype(np.float32)
    nan_mask = np.isnan(dem_values)
    if nan_mask.any():
        dem_values[nan_mask] = np.nanmedian(dem_values)
    dem_values = gaussian_filter(dem_values, sigma=1.8)
    if nan_mask.any():
        dem_values[nan_mask] = np.nan
    
    # Update dem_data with smoothed values
    dem_data = dem_data.copy()
    dem_data.values = dem_values.reshape(dem_data.shape)

    dem = xdem.DEM.from_array(
        dem_data.values.squeeze(),
        transform=dem_data.rio.transform(),
        crs=dem_data.rio.crs,
    )

    if vertical_exaggeration != 1.0:
        dem.data = dem.data * vertical_exaggeration

    if hillshade_type == "rvt":
        # take 500x500 pixel subarray from the center of the dem
        dem_data = dem_data[12000:14000, 12000:14000]
        transform = dem_data.rio.transform()
        res_x = abs(transform.a)
        res_y = abs(transform.e)
        dem_array = np.nan_to_num(dem.data[12000:14000, 12000:14000].squeeze(), nan=np.nanmax(dem.data[12000:14000, 12000:14000]))
        try_diff_rvt(dem_array, res_x, res_y)
        hillshade_data = rvt_vis.multi_hillshade(
            dem=dem_array.astype(np.float32),
            resolution_x=res_x,
            resolution_y=res_y,
            nr_directions=4,
            sun_elevation=sun_altitude,
        )
        hillshade_data = np.asarray(hillshade_data, dtype=np.float32)
        hillshade_data = np.nanmean(hillshade_data, axis=0)
    elif hillshade_type == "og":
        hillshade = xdem.terrain.hillshade(
            dem,
            azimuth=sun_azimuth,
            altitude=sun_altitude,
        )
        hillshade_data = hillshade.data.squeeze()


    hillshade_data = np.nan_to_num(
        hillshade_data,
        nan=np.nanmax(hillshade_data),
    )

    if hillshade_data.max() == hillshade_data.min():
        hillshade_uint8 = np.full_like(hillshade_data, 255, dtype=np.uint8)
    elif hillshade_data.dtype == np.uint8:
        hillshade_uint8 = hillshade_data
    else:
        hillshade_uint8 = (
            (hillshade_data - hillshade_data.min())
            * 255
            / (hillshade_data.max() - hillshade_data.min())
        ).astype(np.uint8)

    return hillshade_uint8


def _water_shade_factor(hillshade_uint8, water_mask, strength):
    """Per-water-pixel brightness factor (0-1) from the hillshade under the water.

    With the lake flat in the DEM, the only variation in the hillshade there is cast
    shadow (e.g. from an island), so it is measured against the lit water surface.
    """
    under = hillshade_uint8[water_mask].astype(np.float32)
    if under.ndim == 2:  # RGB(A) pixels -> brightness
        under = under[:, :3].mean(axis=1)
    lit = float(np.percentile(under, 90)) if under.size else 0.0
    if lit <= 0:
        return None
    factor = np.clip(under / lit, 0.0, 1.0)
    return 1.0 - strength * (1.0 - factor)


def add_water_to_hillshade(hillshade_uint8, water_mask=None, water_color=70, gaussian_blur_sigma=0,
                           water_shadow_strength=0.0):
    """Paint water over the hillshade.

    water_shadow_strength (0-1): 0 paints a flat water color; above 0 darkens the water
    where the hillshade under it is in shadow (1 = full hillshade darkness).
    """
    is_rgb_water = isinstance(water_color, tuple) and len(water_color) == 3
    is_rgb_input = hillshade_uint8.ndim == 3 and hillshade_uint8.shape[2] == 3
    output_is_rgb = is_rgb_water or is_rgb_input

    shade = None
    if water_mask is not None and water_shadow_strength > 0:
        shade = _water_shade_factor(hillshade_uint8, water_mask, water_shadow_strength)
        if shade is not None:
            print(f"Darkening shadowed water (strength {water_shadow_strength}); "
                  f"{np.mean(shade < 0.95):.1%} of water pixels shaded")

    if not is_rgb_input and output_is_rgb:
        hillshade_uint8 = np.stack([hillshade_uint8] * 3, axis=-1)

    if water_mask is not None:
        if output_is_rgb:
            water_val = water_color if is_rgb_water else (water_color, water_color, water_color)
            if shade is not None:
                water_val = np.asarray(water_val, np.float32)[None, :] * shade[:, None]
                water_val = np.clip(np.rint(water_val), 0, 255).astype(np.uint8)
            hillshade_uint8[water_mask] = water_val
        else:
            if shade is not None:
                hillshade_uint8[water_mask] = np.clip(np.rint(water_color * shade), 0, 255).astype(np.uint8)
            else:
                hillshade_uint8[water_mask] = water_color

    if gaussian_blur_sigma > 0:
        from scipy.ndimage import gaussian_filter

        if output_is_rgb:
            hillshade_uint8 = gaussian_filter(
                hillshade_uint8, sigma=(gaussian_blur_sigma, gaussian_blur_sigma, 0)
            )
        else:
            hillshade_uint8 = gaussian_filter(hillshade_uint8, sigma=gaussian_blur_sigma)

    if output_is_rgb:
        return Image.fromarray(hillshade_uint8, "RGB")
    return Image.fromarray(hillshade_uint8)

def create_elevation_coloring(dem_data, 
                               water_mask=None,
                               water_color=(0, 0, 139),  # Default to dark blue
                               gaussian_blur_sigma=0,
                               vertical_exaggeration=1.0,
                               low_color: Optional[Tuple[int, int, int]] = None,
                               high_color: Optional[Tuple[int, int, int]] = None,
                               use_percentiles: bool = True,
                               percentile_range: Tuple[int, int] = (0.0001, 99),
                               color_method: str = 'grayscale'):
    """
    Create an elevation coloring map from DEM data with optional water mask.
    Can create a grayscale map or a custom color gradient map.
    """
    print("Creating elevation coloring...")
    elevation_data = dem_data.values.squeeze() * vertical_exaggeration

    # Create a mask of valid land elevation data ( > 0 and not NaN)
    valid_elevation_mask = (~np.isnan(elevation_data)) & (elevation_data > -1000)
    valid_elevation_data = elevation_data[valid_elevation_mask]

    if use_percentiles and len(valid_elevation_data) > 0:
        print(f"Using percentiles {percentile_range} for color scaling.")
        min_elev = np.percentile(valid_elevation_data, percentile_range[0])
        max_elev = np.percentile(valid_elevation_data, percentile_range[1])
    else:
        min_elev = np.nanmin(valid_elevation_data) if len(valid_elevation_data) > 0 else 0
        max_elev = np.nanmax(valid_elevation_data) if len(valid_elevation_data) > 0 else 1

    print(f"Elevation range for coloring: {min_elev:.2f}m to {max_elev:.2f}m")

    if color_method == 'gradient':
        # --- COLOR GRADIENT LOGIC ---
        print(f"Applying color gradient: {low_color} -> White -> {high_color}")
        mid_elev = (min_elev + max_elev) / 2
        mid_elev = np.mean(valid_elevation_data)
        
        # Create a white canvas
        output_image_data = np.full((elevation_data.shape[0], elevation_data.shape[1], 3), 255, dtype=np.uint8)

        # Interpolate colors only for the valid data points (this is fast)
        r_interp = np.interp(valid_elevation_data, [min_elev, mid_elev, max_elev], [low_color[0], 255, high_color[0]])
        g_interp = np.interp(valid_elevation_data, [min_elev, mid_elev, max_elev], [low_color[1], 255, high_color[1]])
        b_interp = np.interp(valid_elevation_data, [min_elev, mid_elev, max_elev], [low_color[2], 255, high_color[2]])

        # Use the mask to assign the interpolated color channels to the canvas
        output_image_data[valid_elevation_mask, 0] = r_interp.astype(np.uint8)
        output_image_data[valid_elevation_mask, 1] = g_interp.astype(np.uint8)
        output_image_data[valid_elevation_mask, 2] = b_interp.astype(np.uint8)

        if water_mask is not None:
            output_image_data[water_mask] = water_color

        if gaussian_blur_sigma > 0:
            from scipy.ndimage import gaussian_filter
            output_image_data = gaussian_filter(output_image_data, sigma=(gaussian_blur_sigma, gaussian_blur_sigma, 0))

        return Image.fromarray(output_image_data, 'RGB')
    elif color_method == 'grayscale':
        # --- GRAYSCALE LOGIC ---
        print("Applying grayscale elevation coloring.")
        
        # Interpolate colors across the entire 2D array
        normalized_data = np.interp(elevation_data, [min_elev, max_elev], [0, 255])

        # Start with a white canvas
        output_image_data = np.full(elevation_data.shape, 255, dtype=np.uint8)

        # Use the mask to place the colored pixels onto the canvas
        output_image_data[valid_elevation_mask] = normalized_data[valid_elevation_mask].astype(np.uint8)

        if water_mask is not None:
            gray_water_color = int(sum(water_color) / 3) if isinstance(water_color, tuple) else water_color
            output_image_data[water_mask] = gray_water_color

        if gaussian_blur_sigma > 0:
            from scipy.ndimage import gaussian_filter
            output_image_data = gaussian_filter(output_image_data, sigma=gaussian_blur_sigma)

        return Image.fromarray(output_image_data)

def create_land_mask_smart_water_detection(dem_data: xarray.DataArray, 
                                          elevation_threshold: float = -200.0,  # Much lower threshold
                                          flat_threshold: float = 0.1,
                                          min_flat_area_pixels: int = 100) -> np.ndarray:
    """
    Smart water detection that preserves low-lying land areas.
    """
    elevation = dem_data.values.squeeze()
    
    # Start with a very permissive elevation threshold (preserve low-lying land)
    land_mask = elevation > elevation_threshold  # -10m to preserve most land
    
    # Method 1: Remove areas that are exactly flat AND at or near sea level
    # Water typically has elevation = 0 or very close to 0
    sea_level_mask = np.abs(elevation) < 0.5  # Within 0.5m of sea level
    land_mask = land_mask & ~sea_level_mask
    
    # Method 2: Remove large flat areas that are likely water bodies
    # Use simple local variation to find flat areas
    diff_x = np.abs(np.diff(elevation, axis=1))
    diff_y = np.abs(np.diff(elevation, axis=0))
    
    # Pad to match original size
    diff_x = np.pad(diff_x, ((0, 0), (0, 1)), mode='edge')
    diff_y = np.pad(diff_y, ((0, 1), (0, 0)), mode='edge')
    
    # Areas with very small differences are likely flat
    local_variation = np.maximum(diff_x, diff_y)
    flat_mask = local_variation < flat_threshold
    
    # Only remove flat areas that are also near sea level (likely water)
    water_flat_mask = flat_mask & sea_level_mask
    
    # Remove small isolated flat areas (likely noise)
    from scipy.ndimage import binary_opening
    water_flat_mask = binary_opening(water_flat_mask, structure=np.ones((3,3)))
    
    land_mask = land_mask & ~water_flat_mask
    
    return land_mask

def create_printable_map(map_data: MapData,
                        title: str,
                        output_prefix: str,
                        width_inches: float = 5.0,
                        height_inches: float = 7.0,
                        margin_inches: float = 0.0625,
                        dpi: int = 600,
                        border: bool = False,
                        shadow: bool = True,
                        input_font: str = "Bodoni 72 OS",
                        font_index: int = 0,
                        use_title: bool = True,
                        brightness: float = 1.0) -> tuple[str, str]:
    """
    Create printable versions (PDF and high-res image) of a hillshade map with title and drop shadow.
    
    Args:
        map_data: MapData object containing all map data
        title: Map title text
        output_prefix: Prefix for output filenames (without extension)
        width_inches: Output width in inches
        height_inches: Output height in inches
        margin_inches: Margin between hillshade and edge in inches
        dpi: Output resolution in dots per inch
    
    Returns:
        tuple[str, str]: Paths to the generated PDF and image files
    """
    # Calculate dimensions in pixels
    width_px = int(width_inches * dpi)
    height_px = int(height_inches * dpi)
    margin_px = int(margin_inches * dpi)
    
    if shadow:
        shadow_width, shadow_height = map_data.shadow_img.size
        hillshade_width, hillshade_height = map_data.hillshade.size
        shadow_hillshade_ratio = shadow_width / hillshade_width
        combo_ratio = shadow_width / shadow_height
    else:
        # Resize hillshade to fit while maintaining aspect ratio
        combo_ratio = map_data.hillshade.width / map_data.hillshade.height

    # Create white background
    background = Image.new('RGB', (width_px, height_px), 'white')
    draw = ImageDraw.Draw(background)

    # Calculate title space (x% of height or minimum y inch)
    title_height_px = max(int(height_px * 0.06), int(.6 * dpi))
    #title_height_px = 0.01
    
    # Calculate available space for hillshade. The title band lives at the top and
    # provides the top spacing, so we only subtract a single (bottom) margin here.
    # This lets the map use the full height below the title instead of leaving a
    # second margin's worth of dead space.
    available_width = width_px - (2 * margin_px)
    available_height = height_px - title_height_px - margin_px
    
    available_ratio = available_width / available_height
    
    if combo_ratio > available_ratio:
        # Width limited
        combo_width = int(available_width)
        combo_height = int(combo_width / combo_ratio)
    else:
        # Height limited
        combo_height = int(available_height)
        combo_width = int(combo_height * combo_ratio)
    
    # Calculate scale factor from original shadow to fitted shadow
    if shadow:
        shadow_width_orig, shadow_height_orig = map_data.shadow_img.size
        hillshade_width_orig, hillshade_height_orig = map_data.hillshade.size
        scale_factor = combo_width / shadow_width_orig
        
        # Resize shadow to fit in available space
        shadow_img_resized = map_data.shadow_img.resize((combo_width, combo_height), Image.Resampling.LANCZOS)
        
        # Calculate hillshade size proportionally
        hillshade_width = int(hillshade_width_orig * scale_factor)
        hillshade_height = int(hillshade_height_orig * scale_factor)
        
        # Calculate scaled offsets (where hillshade sits within shadow)
        shadow_dem_offset_x = int(map_data.shadow_offsets[0] * scale_factor)
        shadow_dem_offset_y = int(map_data.shadow_offsets[1] * scale_factor)
    else:
        hillshade_width = combo_width
        hillshade_height = combo_height
    
    hillshade_resized = map_data.hillshade.resize((hillshade_width, hillshade_height), Image.Resampling.LANCZOS)

    # Brighten the hillshade before compositing. Applied here (pre-alpha) so the
    # brightness factor scales only the image, never the transparency mask.
    if brightness != 1.0:
        hillshade_resized = ImageEnhance.Brightness(hillshade_resized).enhance(brightness)

    state_mask_resized = None
    if map_data.location_mask is not None:
        # Convert numpy boolean mask to a PIL 'L' mode image for the alpha channel
        mask_img = Image.fromarray(map_data.location_mask.astype('uint8') * 255, 'L')
        state_mask_resized = mask_img.resize((hillshade_width, hillshade_height), Image.Resampling.NEAREST)

    # If transparent background is requested, use the state mask as the alpha channel
    if map_data.common_config['transparent_background'] and state_mask_resized:
        # Convert hillshade to RGBA to be able to add an alpha channel
        hillshade_resized = hillshade_resized.convert("RGBA")
        # Apply the mask to the alpha channel
        hillshade_resized.putalpha(state_mask_resized)
    
    # Horizontally center the hillshade. Vertically, anchor the map directly below
    # the reserved title band rather than centering it on the whole page. Centering
    # split the title/empty space evenly top and bottom, which left a large unused
    # gap beneath the map. Any leftover vertical slack (e.g. landscape maps shorter
    # than the available area) is centered within the region below the title.
    hillshade_x = (width_px - hillshade_width) // 2

    if shadow:
        leftover_v = max(available_height - combo_height, 0)
        shadow_y = title_height_px + leftover_v // 2
        # Shadow position is derived from hillshade position minus the offset
        shadow_x = hillshade_x - shadow_dem_offset_x
        hillshade_y = shadow_y + shadow_dem_offset_y

        # Paste shadow first (behind hillshade)
        background.paste(shadow_img_resized, (shadow_x, shadow_y))

        # Shadow hole-punch is low-res and can misalign vs hillshade; white-patch under
        # hillshade with a slightly dilated mask so no dark edge bleeds through.
        if state_mask_resized:
            from scipy.ndimage import binary_dilation

            mask_arr = np.array(state_mask_resized) > 0
            dilated = binary_dilation(mask_arr, iterations=3)
            dilated_mask = Image.fromarray((dilated * 255).astype(np.uint8), "L")
            white_patch = Image.new("RGB", (hillshade_width, hillshade_height), "white")
            background.paste(white_patch, (hillshade_x, hillshade_y), dilated_mask)
    else:
        leftover_v = max(available_height - hillshade_height, 0)
        hillshade_y = title_height_px + leftover_v // 2

    # Paste hillshade
    if border:
        border_width = int(hillshade_width / 500)
        bordered_hillshade = ImageOps.expand(hillshade_resized, border=border_width, fill='black')
        paste_mask = None
        if state_mask_resized:
            paste_mask = ImageOps.expand(state_mask_resized, border=border_width, fill=True)
        background.paste(bordered_hillshade, (hillshade_x - border_width, hillshade_y - border_width), paste_mask)
    else:
        if hillshade_resized.mode == 'RGBA':
            background.paste(hillshade_resized, (hillshade_x, hillshade_y), hillshade_resized)
        else:
            background.paste(hillshade_resized, (hillshade_x, hillshade_y), state_mask_resized)
    
    # Calculate font size based on available title space and title length
    # Start with a larger percentage of title height for shorter titles
    base_font_size = int(title_height_px * 0.7)  # Start larger than before
    
    # Try to find the optimal font size that fits within both width and height
    font = None
    font_size = base_font_size
    if not use_title:
        font_size = 0
    while font_size > 12:  # Don't go smaller than 12px
        try:
            font = ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{input_font}", font_size, index=font_index)
            title_bbox = draw.textbbox((0, 0), title, font=font)
            title_width = title_bbox[2] - title_bbox[0]
            title_height = title_bbox[3] - title_bbox[1]
            
            # Check both width and height constraints
            width_ok = title_width <= (width_px - 2 * margin_px)
            height_ok = title_height <= (title_height_px * 0.9)  # Leave 10% margin for vertical spacing
            
            if width_ok and height_ok:
                break
            font_size = int(font_size * 0.9)  # Reduce by 10% and try again
        except:
            # Fallback to default font if Bodoni not available
            print("Warning: Bodoni 72 Oldstyle font not found, falling back to default font")
            font = ImageFont.load_default()
            break
    
    # If we couldn't find a font that fits, use the smallest size and let it overflow
    if font is None:
        try:
            font = ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{input_font}.ttc", 12)
        except:
            font = ImageFont.load_default()
    
    # Add title
    if font:
        title_bbox = draw.textbbox((0, 0), title, font=font)
        title_width = title_bbox[2] - title_bbox[0]
        title_height = title_bbox[3] - title_bbox[1]
        title_x = (width_px - title_width) // 2
        # Vertically center the title within the reserved title band at the top.
        # Subtract title_bbox[1] so the glyph's actual top (not the bbox origin) is
        # what gets centered, keeping the text optically centered in the band.
        title_y = (title_height_px - title_height) // 2 - title_bbox[1]
        draw.text((title_x, title_y), title, fill=(100,100,100), font=font)
    
    # Save outputs
    pdf_path = f"{output_prefix}.pdf"
    png_path = f"{output_prefix}.png"
    jpeg_path = f"{output_prefix}.jpeg"
    
    # Save high-res PNG
    background.save(png_path, "PNG", dpi=(dpi, dpi))
    
    # Convert to RGB for JPEG and PDF saving if it has an alpha channel
    save_img = background
    if save_img.mode == 'RGBA':
        save_img = Image.new("RGB", background.size, (255, 255, 255))
        save_img.paste(background, mask=background.split()[3]) # 3 is the alpha channel
        
    save_img.save(jpeg_path, "JPEG", dpi=(dpi, dpi))
    
    # Save PDF
    save_img.save(pdf_path, "PDF", resolution=dpi)
    
    return pdf_path, png_path, jpeg_path


def _raster_width_height(raster) -> tuple[int, int]:
    if isinstance(raster, Image.Image):
        return raster.size
    shape = np.asarray(raster).shape
    return shape[1], shape[0]


def _resize_raster(raster, target_width: int, target_height: int):
    """Resize a numpy/MaskedArray/PIL raster to (width, height)."""
    cur_w, cur_h = _raster_width_height(raster)
    if cur_w == target_width and cur_h == target_height:
        return raster

    if isinstance(raster, Image.Image):
        return raster.resize((target_width, target_height), Image.Resampling.LANCZOS)

    from scipy.ndimage import zoom

    scale_y = target_height / cur_h
    scale_x = target_width / cur_w
    data = np.ma.getdata(raster) if hasattr(raster, "mask") else np.asarray(raster)
    if data.ndim == 3:
        resized = zoom(data, (scale_y, scale_x, 1), order=1)
    else:
        resized = zoom(data, (scale_y, scale_x), order=1)

    if hasattr(raster, "mask"):
        mask = np.ma.getmaskarray(raster)
        if mask.ndim == 3:
            mask = mask[..., 0]
        resized_mask = zoom(mask.astype(float), (scale_y, scale_x), order=0) > 0.5
        return np.ma.array(resized, mask=resized_mask)
    return resized


def _sync_cached_hillshade_to_dem(hillshade, dem_data):
    """Resize a cached hillshade when the working DEM was downsampled."""
    dem_h, dem_w = dem_data.values.squeeze().shape
    hs_w, hs_h = _raster_width_height(hillshade)
    if hs_w == dem_w and hs_h == dem_h:
        return hillshade
    print(
        f"Resizing cached hillshade from {hs_w}x{hs_h} to match working DEM {dem_w}x{dem_h}..."
    )
    return _resize_raster(hillshade, dem_w, dem_h)


def _sync_cached_shadow_to_dem(
    shadow_img,
    shadow_offsets,
    dem_data,
    original_hillshade_size: tuple[int, int],
):
    """Resize cached shadow/offsets to match a downsampled working DEM.

    Uses the pre-resize hillshade dimensions so shadow and hillshade stay aligned
    (shadow canvas is hillshade + padding on each side, per shadow_offsets).
    """
    orig_hs_w, orig_hs_h = original_hillshade_size
    dem_h, dem_w = dem_data.values.squeeze().shape
    scale_x = dem_w / orig_hs_w
    scale_y = dem_h / orig_hs_h
    sh_w, sh_h = shadow_img.size
    target_w = max(1, int(round(sh_w * scale_x)))
    target_h = max(1, int(round(sh_h * scale_y)))
    if (sh_w, sh_h) != (target_w, target_h):
        print(f"Resizing cached shadow from {sh_w}x{sh_h} to {target_w}x{target_h}...")
        shadow_img = shadow_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    if shadow_offsets:
        off_x, off_y = shadow_offsets
        shadow_offsets = (int(round(off_x * scale_x)), int(round(off_y * scale_y)))
    return shadow_img, shadow_offsets


def _shadow_to_print_rgba(shadow: Image.Image) -> Image.Image:
    """Convert an RGB shadow (gray on white) to RGBA with a soft alpha fade.

    White/near-white pixels become transparent so the blurred tail survives
    compositing without a hard cutoff line.
    """
    rgb = shadow.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    # Distance from white: 0 at white, 135 at mid-gray (120,120,120).
    alpha = (255 - np.max(arr, axis=2)).astype(np.uint8)
    rgba = np.dstack([arr, alpha])
    return Image.fromarray(rgba, "RGBA")


def _cap_print_long_edge(
    hillshade: Image.Image,
    shadow: Image.Image,
    shadow_offsets: tuple[int, int] | list[int] | None,
    max_long_edge_px: int,
) -> tuple[Image.Image, Image.Image, tuple[int, int]]:
    """Downscale print artifacts so the layout editor can load them in PIL."""
    hs_w, hs_h = hillshade.size
    sh_w, sh_h = shadow.size
    longest = max(hs_w, hs_h, sh_w, sh_h)
    if longest <= max_long_edge_px:
        off = tuple(shadow_offsets) if shadow_offsets else (0, 0)
        return hillshade, shadow, off

    scale = max_long_edge_px / longest
    new_hs = (
        max(1, int(round(hs_w * scale))),
        max(1, int(round(hs_h * scale))),
    )
    new_sh = (
        max(1, int(round(sh_w * scale))),
        max(1, int(round(sh_h * scale))),
    )
    print(
        f"Capping print artifacts from {longest}px long edge to {max_long_edge_px}px "
        f"({scale:.3f}x) for layout editor..."
    )
    hillshade = hillshade.resize(new_hs, Image.Resampling.LANCZOS)
    shadow = shadow.resize(new_sh, Image.Resampling.LANCZOS)
    off_x, off_y = shadow_offsets or (0, 0)
    return hillshade, shadow, (int(round(off_x * scale)), int(round(off_y * scale)))


def save_to_image(hillshade, filename: str, map_data: MapData = None):
    """
    Save a hillshade (NumPy array or PIL Image) to disk for debugging.
    """
    base_path = os.path.join(map_data.output_dir, f"{map_data.location_name}_{filename}")

    if isinstance(hillshade, Image.Image):
        hillshade_img = hillshade
    else:
        hillshade_img = Image.fromarray(np.asarray(hillshade))

    # PNG debug copy
    #hillshade_img.save(f"{base_path}.png", format="PNG", optimize=True)
    width, height = hillshade_img.size
    total_pixels = width * height
    print(f"{filename} original size: {width}x{height} ({total_pixels/1e6:.1f} Mpx)")
    max_pixels = 100_000_000
    if total_pixels > max_pixels:
        scale = math.sqrt(max_pixels / total_pixels)
        new_size = (int(width * scale), int(height * scale))
        hillshade_img = hillshade_img.resize(new_size, Image.Resampling.LANCZOS)
        print(f"Downscaled to: {new_size[0]}x{new_size[1]} ({new_size[0]*new_size[1]/1e6:.1f} Mpx")
        hillshade_img.save(f"{base_path}.png", format="PNG", optimize=True)

    # JPEG copy compatible with upload sites
    jpeg_img = hillshade_img.convert("RGB")
    jpeg_img.save(
        f"{base_path}.jpg",
        format="JPEG",
        quality=95,
        subsampling=0,      # keeps max detail, still baseline
        optimize=True
    )

    print(f"Saved debug images at {base_path}.png and {base_path}.jpg")
    print(f"{filename} size: {hillshade_img.size[0]}x{hillshade_img.size[1]}")

def generate_map(create_debug_grid=False,
                output_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"),
                map_data: MapData = None):
    """
    Generate a hillshade map for the given polygon coordinates or state name.
    Args:
        coordinates: List of (lat, lon) tuples defining the polygon in clockwise order
        state_name: Name of the state (e.g., 'Oregon')
        land_only: If True, clip state to landmass (no ocean/Great Lakes)
        location_name: Name for the location (used in cache filenames)
        resolution: Optional specific resolution in meters
        sun_azimuth: Sun direction in degrees (0=North, 90=East)
        sun_altitude: Sun elevation in degrees (0=horizon, 90=overhead)
        vertical_exaggeration: Factor to exaggerate elevation differences
        use_cache: Whether to use cached data
        include_water: Whether to include water features
        water_color: Grayscale color (0-255) for water features
        gaussian_blur_sigma: Sigma for Gaussian blur (0 for no blur)
        create_debug_grid: If True, overlay a numbered grid of tiles for debugging.
        output_dir: Directory to save output files
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    map_data.output_dir = output_dir
    
    # Create polygon from coordinates, swapping lat/lon to lon/lat
    #polygon = Polygon([(lon, lat) for lat, lon in coordinates])
    
    # Initialize layers
    #cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache", location_name)
    elevation_layer = ElevationLayer(cache_dir=map_data.cache_dir, location_name=map_data.location_name)
    water_layer = WaterLayer(cache_dir=map_data.cache_dir, location_name=map_data.location_name) if map_data.include_water else None
    
    # --- DEM DATA ---
    dem_from_cache = map_data.use_cache_dem and map_data.cache_exists('dem')
    if dem_from_cache:
        print("Loading DEM from cache...")
        map_data.dem_data = map_data.load_from_cache('dem')
        # Load metadata separately or reconstruct it
        map_data.metadata = {'resolution': 'cached', 'crs': map_data.dem_data.rio.crs}
        map_data.tiles = []  # Tiles not cached separately
    else:
        print("Fetching DEM data...")
        map_data.dem_data, map_data.metadata, map_data.tiles = elevation_layer.get_mosaic_dem(
            polygon_geom=map_data.location_polygon,
            use_cache=map_data.use_cache_dem,
            vertical_exaggeration=map_data.vertical_exaggeration,
            state_polygon=map_data.location_polygon,
            resolution_m=map_data.common_config.get("dem_resolution_m"),
        )
        
        if map_data.use_cache_dem:
            map_data.save_to_cache('dem', map_data.dem_data)
    
    # Interpolate NaN values within state boundary. This is slow on DEMs with
    # large nodata areas (e.g. a lake), so the filled result is cached separately.
    # The fill flattens water bodies, so it depends on which water polygons are used.
    water_mask_config = map_data.location_config.get('water_mask_config')
    if water_mask_config:
        import hashlib
        blob = json.dumps(water_mask_config, sort_keys=True).encode()
        map_data.cache_tags['dem_filled'] = "w" + hashlib.sha1(blob).hexdigest()[:8]
    if dem_from_cache and map_data.cache_exists('dem_filled'):
        print("Loading nodata-filled DEM from cache...")
        map_data.dem_data = map_data.load_from_cache('dem_filled')
    else:
        water_polygons = None
        if map_data.include_water and water_layer is not None:
            water_polygons = _water_body_polygons_for_dem(water_layer, map_data)
        map_data.dem_data = interpolate_dem_nodata(
            map_data.dem_data,
            map_data.location_polygon,
            max_search_distance=1000,
            water_polygons=water_polygons,
        )
        if map_data.use_cache_dem:
            map_data.save_to_cache('dem_filled', map_data.dem_data)
    
    # Check if DEM needs downsampling
    max_pixels = 24 * 30 * 300 * 300  # 50 million pixels (adjust as needed)
    dem_shape = map_data.dem_data.shape
    if len(dem_shape) == 3: 
        current_pixels = dem_shape[0] * dem_shape[1] * dem_shape[2]
    else:
        current_pixels = dem_shape[0] * dem_shape[1]
    
    if False: #current_pixels > max_pixels:
        print(f"DEM is very large ({current_pixels:,} pixels). Consider downsampling for better performance.")
        
        # Calculate downsampling factor
        downsample_factor = np.sqrt(current_pixels / max_pixels)
        print(f"Recommended downsampling factor: {downsample_factor}")
        #downsample_factor = 0
        
        # Ask user or use automatic downsampling
        if hasattr(map_data, 'auto_downsample') and map_data.auto_downsample:
            print(f"Auto-downsampling DEM by factor {downsample_factor}...")
            map_data.dem_data = downsample_dem(map_data.dem_data, factor=downsample_factor)
            print(f"Downsampled DEM shape: {map_data.dem_data.shape}")
            print(f"Downsampled DEM size: {map_data.dem_data.nbytes / 1024**3:.2f} GB")

   

    # Reproject DEM to Web Mercator for accurate distance calculations
    map_data.dem_data = reproject_to_web_mercator(map_data.dem_data)

    # Config-driven cap on the longest DEM edge (used by the Blender clay path to keep
    # mesh sizes manageable). Runs before the masks/shadow/water so everything stays
    # pixel-aligned with the hillshade.
    max_dem_dim = map_data.common_config.get("max_dem_dimension")
    if max_dem_dim is not None:
        dem_shape = map_data.dem_data.shape
        if len(dem_shape) == 3:
            _, dh, dw = dem_shape
        else:
            dh, dw = dem_shape
        longest = max(dh, dw)
        if longest > max_dem_dim:
            scale = max_dem_dim / longest
            nh, nw = int(dh * scale), int(dw * scale)
            map_data.dem_data = downsample_dem(map_data.dem_data, target_shape=(nh, nw))
            print(
                f"Early DEM downsample for max_dem_dimension={max_dem_dim}: "
                f"({dh},{dw}) -> ({nh},{nw})"
            )

    # Cap the working DEM to a print-derived resolution ceiling so downstream steps
    # (hillshade, masks, water) stay within memory and produce print-ready output.
    # The longest DEM edge is capped to max_print_long_in * print_dpi (default 30in x 300dpi = 9000px).
    # This yields roughly 30x20 @ 300 dpi ≈ 54 MP for a 2:3 aspect ratio.
    # Configurable via common_config keys; Blender path has its own memory-based budget.
    max_print_long_in = float(map_data.common_config.get("max_print_long_in", 30.0))
    print_dpi = int(map_data.common_config.get("print_dpi", 300))
    max_long_edge_px = int(max_print_long_in * print_dpi)
    
    dem_2d_shape = map_data.dem_data.values.squeeze().shape
    current_long_edge = max(dem_2d_shape[0], dem_2d_shape[1])
    current_pixels = dem_2d_shape[0] * dem_2d_shape[1]
    
    if current_long_edge > max_long_edge_px:
        downsample_factor = current_long_edge / max_long_edge_px
        print(f"Working DEM long edge is {current_long_edge}px; downsampling by {downsample_factor:.2f}x "
              f"to stay under {max_long_edge_px}px (for {max_print_long_in}in @ {print_dpi}dpi)...")
        map_data.dem_data = downsample_dem(map_data.dem_data, factor=downsample_factor)
        new_shape = map_data.dem_data.values.squeeze().shape
        print(f"Working DEM is now {new_shape[1]}x{new_shape[0]} ({new_shape[0]*new_shape[1]/1e6:.1f} MP)")

    # DEBUGsave dem data to image
    dem_values = map_data.dem_data.values.squeeze()
    # Normalize to 0-255
    dem_min, dem_max = np.nanmin(dem_values), np.nanmax(dem_values)
    dem_normalized = (dem_values - dem_min) / (dem_max - dem_min) * 255
    dem_normalized = np.nan_to_num(dem_normalized, nan=0).astype(np.uint8)
    save_to_image(dem_normalized, 'dem_data_debug', map_data)

    # --- STATE BOUNDARY/MASK ---
    if map_data.common_config['transparent_background'] and map_data.location_type == 'state':
        print("Creating state mask...")
        state_layer = map_data.location_layer
        map_data.location_mask = state_layer.create_state_mask(map_data.location_polygon, map_data.dem_data)
        # Use the new function to create a land mask
        land_mask = create_land_mask_smart_water_detection(map_data.dem_data, elevation_threshold=-1000)
        map_data.location_mask = map_data.location_mask & land_mask
        # Mask the DEM data itself
        map_data.dem_data = map_data.dem_data.where(map_data.location_mask)

        # save location mask to image
        save_to_image(map_data.location_mask, 'location_mask_debug', map_data)

    # NOTE: The drop shadow is generated *after* the hillshade (see the SHADOW
    # block below the hillshade section). The extrusion shadow is a multi-GB
    # raster; holding it resident while the Blender clay renderer runs as a
    # subprocess starves Cycles of unified memory and crashes it. Deferring it
    # keeps peak parent-process memory low during the render. Nothing between here
    # and there consumes the shadow, so the output is unchanged.

    # --- WATER MASK ---
    if map_data.include_water and water_layer is not None:
        print("Getting water mask...")
        
        # Get water filter config from location config
        water_filter_config = map_data.location_config.get('water_filter_config', None)
        
        # Use the original method that handles its own internal caching
        map_data.water_mask = water_layer.get_water_mask(
            polygon_geom=map_data.location_polygon,
            dem_data=map_data.dem_data,
            use_cache=map_data.use_cache_water,
            state_polygon=map_data.location_polygon,
            water_filter_config=water_filter_config,
            water_mask_config=map_data.location_config.get('water_mask_config', None),
        )

        # save water mask to image
        if map_data.water_mask is not None:
            save_to_image(map_data.water_mask, 'water_mask_debug', map_data)
        else:
            print("No water mask; rendering without water.")

    # --- OSM BRIDGES / BUILDINGS ---
    # Bare-earth DEMs have no bridge decks or buildings. Bridges become land at their
    # approaches' height (and stop being water); buildings are flattened to ground and
    # kept as a separate height raster that the renderer adds on its own scale.
    osm_cfg = osm_layer.osm_config(map_data.location_config)
    if osm_cfg["enabled"]:
        deck_mask, building_heights = osm_layer.apply_osm(map_data, water_mask=map_data.water_mask)
        if deck_mask is not None and map_data.water_mask is not None:
            map_data.water_mask = map_data.water_mask & ~deck_mask
        if building_heights is not None and osm_cfg["buildings"]:
            map_data.building_relief = osm_layer.building_relief(
                building_heights, map_data.dem_data.rio.transform(), map_data.dem_data.rio.crs,
                osm_cfg["building_exaggeration"])
        # The hillshade now depends on OSM settings too; keep its cache separate.
        map_data.cache_tags['hillshade'] = f"osm{osm_layer.config_tag(osm_cfg)}"

    # TEST ___________________
    # Debug: save raw DEM as image to check for artifacts
    # from PIL import Image
    # import numpy as np
    # dem_vals = map_data.dem_data.values.squeeze()
    # dem_norm = ((dem_vals - np.nanmin(dem_vals)) / (np.nanmax(dem_vals) - np.nanmin(dem_vals)) * 255).astype(np.uint8)
    # Image.fromarray(dem_norm).save("debug_dem_raw.png")


    cast_mode = (map_data.hillshade_config.get('blender_config') or {}).get('cast_shadows', 'all')
    if cast_mode != 'all':
        prev = map_data.cache_tags.get('hillshade')
        map_data.cache_tags['hillshade'] = f"{prev}_" if prev else ""
        map_data.cache_tags['hillshade'] += f"cast{cast_mode}"

    # --- HILLSHADE OR ELEVATION COLORING ---
    do_hillshade = map_data.common_config['do_hillshade']
    do_elevation_coloring = map_data.common_config['do_elevation_coloring']
    cached_hillshade_orig_size = None
    
    if do_hillshade:
        render_method = map_data.hillshade_config.get('render_method', 'og')

        if map_data.use_cache_hillshade and map_data.cache_exists('hillshade'):
            print("Loading hillshade from cache...")
            map_data.hillshade = map_data.load_from_cache('hillshade')
            cached_hillshade_orig_size = _raster_width_height(map_data.hillshade)
            map_data.hillshade = _sync_cached_hillshade_to_dem(
                map_data.hillshade, map_data.dem_data
            )
        elif render_method == 'blender':
            print("Creating hillshade (Blender clay renderer)...")
            try:
                map_data.hillshade = create_blender_hillshade(
                    dem_data=map_data.dem_data,
                    hillshade_config=map_data.hillshade_config,
                    output_dir=map_data.output_dir,
                    building_relief=map_data.building_relief,
                    water_mask=map_data.water_mask,
                )
                print("Blender hillshade created successfully")
            except Exception as e:
                print(f"Blender hillshade creation failed: {e}")
                import traceback
                traceback.print_exc()
                raise

            if map_data.use_cache_hillshade:
                map_data.save_to_cache('hillshade', map_data.hillshade)
        else:
            print("Creating hillshade...")
            try:
                hs_dem = map_data.dem_data
                if map_data.building_relief is not None:
                    # create_hillshade multiplies by the exaggeration; buildings keep their own scale.
                    ve = float(map_data.hillshade_config['vertical_exaggeration']) or 1.0
                    hs_dem = hs_dem + map_data.building_relief.reshape(hs_dem.shape) / ve
                map_data.hillshade = create_hillshade(
                    dem_data=hs_dem,
                    sun_azimuth=map_data.hillshade_config['sun_azimuth'],
                    sun_altitude=map_data.hillshade_config['sun_altitude'],
                    vertical_exaggeration=map_data.hillshade_config['vertical_exaggeration']
                )
                print("Hillshade created successfully")
            except Exception as e:
                print(f"Hillshade creation failed: {e}")
                import traceback
                traceback.print_exc()
                raise

            if map_data.use_cache_hillshade:
                map_data.save_to_cache('hillshade', map_data.hillshade)

        save_to_image(map_data.hillshade, 'hillshade_debug', map_data)

        # Brightness/contrast is applied in write_print_artifacts, on the
        # finished map but under the route (see hillshade_adjust.py).

        # Add water to hillshade
        if map_data.include_water:
            map_data.hillshade = add_water_to_hillshade(
                map_data.hillshade,
                map_data.water_mask,
                map_data.hillshade_config['water_color'],
                map_data.hillshade_config['gaussian_blur_sigma'],
                water_shadow_strength=map_data.hillshade_config.get('water_shadow_strength', 0.0),
            )
        else:
            if not isinstance(map_data.hillshade, Image.Image):
                map_data.hillshade = Image.fromarray(np.asarray(map_data.hillshade))

        save_to_image(map_data.hillshade, 'hillshade_water_debug', map_data)

    elif do_elevation_coloring:
        if map_data.use_cache_elevation_coloring and map_data.cache_exists('elevation_coloring'):
            print("Loading elevation coloring from cache...")
            map_data.hillshade = map_data.load_from_cache('elevation_coloring')
        else:
            print("Creating elevation coloring...")
            map_data.hillshade = create_elevation_coloring(
                dem_data=map_data.dem_data,
                water_mask=map_data.water_mask,
                water_color=map_data.elevation_coloring_config['water_color'],
                gaussian_blur_sigma=map_data.elevation_coloring_config['gaussian_blur_sigma'],
                vertical_exaggeration=map_data.elevation_coloring_config['vertical_exaggeration'],
                low_color=map_data.elevation_coloring_config['low_color'],
                high_color=map_data.elevation_coloring_config['high_color'],
                use_percentiles=map_data.elevation_coloring_config['use_percentiles'],
                color_method=map_data.elevation_coloring_config['color_method']
            )
            
            if map_data.use_cache_elevation_coloring:
                map_data.save_to_cache('elevation_coloring', map_data.hillshade)

    # --- SHADOW ---
    # Deferred to here (after the hillshade) so the multi-GB extrusion shadow is
    # not resident while the Blender clay renderer runs as a subprocess. Inputs
    # (dem_data, location_mask) are unchanged from earlier, so the result matches
    # the previous ordering exactly.
    if map_data.use_cache_shadow and map_data.cache_exists('shadow'):
        print("Loading shadow from cache...")
        map_data.shadow_img = map_data.load_from_cache('shadow')
        # Load shadow offsets separately
        shadow_offsets_path = map_data.get_cache_path('shadow_offsets', '.pkl')
        if os.path.exists(shadow_offsets_path):
            import pickle
            with open(shadow_offsets_path, 'rb') as f:
                map_data.shadow_offsets = pickle.load(f)
        map_data.shadow_img, map_data.shadow_offsets = _sync_cached_shadow_to_dem(
            map_data.shadow_img,
            map_data.shadow_offsets,
            map_data.dem_data,
            cached_hillshade_orig_size or _raster_width_height(map_data.hillshade),
        )
    else:
        print("Creating shadow...")
        map_data.shadow_img, map_data.shadow_offsets = create_extrusion_shadow(
            map_data.dem_data,
            light_elevation_deg=map_data.shadow_config['light_elevation_deg'],
            light_azimuth=map_data.shadow_config['light_azimuth'],
            scale=map_data.shadow_config['scale'],
            transparent_background=map_data.shadow_config['transparent_background'],
            state_mask=map_data.location_mask
        )
        
        map_data.save_to_cache('shadow', map_data.shadow_img)
        # Save shadow offsets separately
        shadow_offsets_path = map_data.get_cache_path('shadow_offsets', '.pkl')
        import pickle

        with open(shadow_offsets_path, 'wb') as f:
            pickle.dump(map_data.shadow_offsets, f)

    save_to_image(map_data.shadow_img, 'shadow_debug', map_data)

    # Apply transparency mask if requested
    if map_data.hillshade_config['transparent_background'] and map_data.location_mask is not None:
        # Ensure mask is the same size as the hillshade
        if map_data.location_mask.shape != (map_data.hillshade.height, map_data.hillshade.width):
             mask_img = Image.fromarray(map_data.location_mask.astype('uint8') * 255, 'L')
             mask_resized = mask_img.resize(map_data.hillshade.size, Image.Resampling.NEAREST)
             map_data.location_mask = np.array(mask_resized) > 0 # Convert back to boolean mask

        # Convert hillshade to RGBA and apply the mask to the alpha channel
        map_data.hillshade = map_data.hillshade.convert("RGBA")
        alpha_channel = np.where(map_data.location_mask, 255, 0).astype('uint8')
        map_data.hillshade.putalpha(Image.fromarray(alpha_channel, 'L'))

    if create_debug_grid and map_data.tiles is not None:
        map_data.debug_grid = create_debug_grid_image(
            hillshade_img=map_data.hillshade,
            tiles=map_data.tiles,
            dem_crs=map_data.dem_data.rio.crs,
            dem_transform=map_data.dem_data.rio.transform()
        )
        # Convert hillshade to RGBA to allow alpha compositing
        map_data.hillshade = Image.alpha_composite(map_data.hillshade.convert("RGBA"), map_data.debug_grid)

    # --- ROUTE OVERLAY ---
    # Drawn last so the polyline sits on top of the finished map. It is rendered
    # at DEM resolution and georeferenced via the DEM transform, so it scales
    # with the terrain when the printable map resizes the hillshade.
    route_config = map_data.location_config.get('route_config')
    if route_config and route_config.get('gpx_path'):
        gpx_path = route_config['gpx_path']
        if not os.path.isabs(gpx_path):
            gpx_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), gpx_path)
        if os.path.exists(gpx_path):
            route_config = {**route_config, 'gpx_path': gpx_path}
            map_data.route_geom = RouteGeometry.from_gpx(
                gpx_path, map_data.dem_data.rio.bounds(), map_data.dem_data.rio.crs.to_wkt())
            map_data.route_config = route_config
            print(f"Drawing route ({len(map_data.route_geom.uv)} points) from {gpx_path}...")
            # Route goes on its own layer so tone adjustments never touch it.
            map_data.route_overlay = render_route_layer(
                map_data.hillshade.size, map_data.route_geom, route_config)
            save_to_image(Image.alpha_composite(map_data.hillshade.convert("RGBA"), map_data.route_overlay),
                          'hillshade_route_debug', map_data)
        else:
            print(f"Route GPX not found, skipping route overlay: {gpx_path}")

    # Save basic outputs
    bbox = map_data.location_polygon.bounds
    output_base = f"{map_data.location_name}_{bbox[0]:.3f}_{bbox[1]:.3f}_{bbox[2]:.3f}_{bbox[3]:.3f}"
    
    map_data.dem_path = os.path.join(map_data.output_dir, f"{output_base}_dem.tif")
    map_data.hillshade_path = os.path.join(map_data.output_dir, f"{output_base}_hillshade.png")
    
    # Save DEM
    map_data.dem_data.rio.to_raster(map_data.dem_path)
    
    # Save basic hillshade
    map_data.hillshade.save(map_data.hillshade_path)
    
    # Write print-ready artifacts for the layout editor
    write_print_artifacts(map_data)
    
    print(f"Generated hillshade map at {map_data.hillshade_path}")
    print(f"DEM resolution: {map_data.metadata['resolution']}m")
    print(f"Image dimensions: {map_data.hillshade.size}")
    
    return map_data


def write_print_artifacts(map_data: MapData) -> None:
    """Write print-ready artifacts to the cache directory for the layout editor.
    
    Writes three files:
      - <location>_print_hillshade.png: Final RGBA hillshade with transparency
      - <location>_print_shadow.png: RGBA shadow image
      - <location>_print_meta.json: Metadata (shadow_offsets, sizes, aspect ratio)
    """
    location = map_data.location_name
    cache_dir = map_data.cache_dir

    max_print_long_in = float(map_data.common_config.get("max_print_long_in", 30.0))
    print_dpi = int(map_data.common_config.get("print_dpi", 300))
    max_long_edge_px = int(max_print_long_in * print_dpi)

    hillshade_rgba = map_data.hillshade.convert("RGBA")
    shadow_rgba = _shadow_to_print_rgba(map_data.shadow_img)
    offsets = tuple(map_data.shadow_offsets) if map_data.shadow_offsets else (0, 0)
    hillshade_rgba, shadow_rgba, offsets = _cap_print_long_edge(
        hillshade_rgba, shadow_rgba, offsets, max_long_edge_px
    )

    # Terrain without the route, and the route alone, so hillshade_adjust.py
    # can re-tone the terrain and put the route back on top.
    from hillshade_adjust import compose_print_hillshade
    base_path = os.path.join(cache_dir, f"{location}_print_hillshade_base.png")
    route_path = os.path.join(cache_dir, f"{location}_print_route.png")
    hillshade_rgba.save(base_path)
    # Water mask at print size, so brightness/contrast only re-tones the land.
    water_path = os.path.join(cache_dir, f"{location}_print_water.png")
    water_mask = getattr(map_data, "water_mask", None)
    if map_data.include_water and water_mask is not None:
        Image.fromarray(np.asarray(water_mask, dtype=bool).astype(np.uint8) * 255, "L").resize(
            hillshade_rgba.size, Image.Resampling.NEAREST).save(water_path)
    elif os.path.exists(water_path):
        os.remove(water_path)
    route_geom = getattr(map_data, "route_geom", None)
    if route_geom is not None:
        # Redrawn at print size (not resized) so it matches route_adjust.py exactly.
        scale = hillshade_rgba.width / map_data.hillshade.width
        render_route_layer(hillshade_rgba.size, route_geom, map_data.route_config, scale).save(route_path)
    elif os.path.exists(route_path):
        os.remove(route_path)
    hillshade_path = compose_print_hillshade(Path(cache_dir), location)
    print(f"Saved print hillshade: {hillshade_path}")

    shadow_path = os.path.join(cache_dir, f"{location}_print_shadow.png")
    shadow_rgba.save(shadow_path)
    print(f"Saved print shadow: {shadow_path}")
    
    # Build metadata
    hs_w, hs_h = hillshade_rgba.size
    sh_w, sh_h = shadow_rgba.size
    aspect_ratio = hs_w / hs_h if hs_h > 0 else 1.0
    
    meta = {
        "shadow_offsets": list(offsets),
        "hillshade_size": [hs_w, hs_h],
        "shadow_size": [sh_w, sh_h],
        "aspect_ratio": aspect_ratio,
        "location_name": location,
    }
    # Georeference so overlays (e.g. GPX routes) can map lon/lat to hillshade pixels.
    if map_data.dem_data is not None and map_data.dem_data.rio.crs is not None:
        meta["dem_bounds"] = list(map_data.dem_data.rio.bounds())
        meta["dem_crs"] = map_data.dem_data.rio.crs.to_string()
        # Size the route's pixel settings refer to (route_adjust.py scales from it).
        meta["route_canvas_size"] = list(map_data.hillshade.size)

    meta_path = os.path.join(cache_dir, f"{location}_print_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved print metadata: {meta_path}")

def get_state_bbox_and_mask(state_name, land_only=True, location_name="unnamed", base_dir: Optional[str] = None):
    """
    Get the state polygon, bounding box, and (optionally) a mask for a DEM.
    If dem_data is provided, returns the mask as well.
    """
    from gb_paths import maps_shared_dir
    cache_root = str(maps_shared_dir(base_dir))
    state_layer = StateBoundaryLayer(cache_dir=cache_root, location_name=location_name)
    state_polygon = state_layer.get_state_polygon(state_name, land_only=land_only)
    bbox = state_polygon.bounds

    return state_polygon, bbox, state_layer

from scipy.ndimage import zoom
import numpy as np

def downsample_dem(
    dem_data: xarray.DataArray,
    factor: float = None,
    target_shape: tuple[int, int] = None,
) -> xarray.DataArray:
    """
    Downsample DEM by factor or to target dimensions.
    
    Args:
        dem_data: Input DEM
        factor: Downsample factor (e.g., 2.0 halves dimensions, 1.5 reduces to ~67%)
        target_shape: Target (height, width) - takes precedence over factor if both provided
    
    Returns:
        Downsampled DEM
    """
    if factor is None and target_shape is None:
        return dem_data
    
    nodata_val = dem_data.rio.nodata
    if nodata_val is None and (dem_data.values == -9999).any():
        nodata_val = -9999.0
        dem_data = dem_data.rio.write_nodata(nodata_val)
        print(f"Setting nodata to {nodata_val} before downsampling")

    # float32 + exact compare: at ~575 MP a float64 copy plus np.isclose temporaries is >10 GB
    elevation = dem_data.values.squeeze().astype(np.float32)
    original_shape = elevation.shape

    if nodata_val is not None:
        nodata_mask = elevation == np.float32(nodata_val)
        elevation[nodata_mask] = np.nan
    else:
        nodata_mask = np.zeros_like(elevation, dtype=bool)

    if target_shape is not None:
        new_height, new_width = target_shape
        effective_factor_y = original_shape[0] / new_height
        effective_factor_x = original_shape[1] / new_width
    else:
        if factor <= 1.0:
            return dem_data
        new_height = int(original_shape[0] / factor)
        new_width = int(original_shape[1] / factor)
        effective_factor_y = effective_factor_x = factor

    print(f"Downsampling DEM from {original_shape} to ({new_height}, {new_width})...")

    elevation_downsampled = zoom(
        elevation,
        (new_height / original_shape[0], new_width / original_shape[1]),
        order=1,  # cubic interpolation (was order=0)
        mode="nearest",
        cval=np.nan,
    )

    if nodata_val is not None:
        elevation_downsampled[np.isnan(elevation_downsampled)] = nodata_val

    original_transform = dem_data.rio.transform()
    # Use average of x/y factors for transform scaling
    avg_factor = (effective_factor_y + effective_factor_x) / 2
    new_transform = Affine(
        original_transform.a * avg_factor,
        original_transform.b,
        original_transform.c,
        original_transform.d,
        original_transform.e * avg_factor,
        original_transform.f,
    )

    new_y_coords = np.linspace(dem_data.y.values[0], dem_data.y.values[-1], new_height)
    new_x_coords = np.linspace(dem_data.x.values[0], dem_data.x.values[-1], new_width)

    dem_downsampled = xarray.DataArray(
        elevation_downsampled,
        dims=("y", "x"),
        coords={"y": new_y_coords, "x": new_x_coords},
        attrs=dem_data.attrs,
    ).rio.write_crs(dem_data.rio.crs).rio.write_transform(new_transform)

    if nodata_val is not None:
        dem_downsampled = dem_downsampled.rio.write_nodata(nodata_val)

    return dem_downsampled

DEFAULT_ROUTE_TEMPLATE = "St. George Marathon"
# Water settings every newly created location starts with (see ensure_location_config).
NEW_MAP_WATER_DEFAULTS = {
    "include_water": True,
    "water_color": [0, 105, 105],
    "water_shadow_strength": 0.6,
}


def _read_polygon_json(path: str) -> list:
    """Return the outer ring of a GeoJSON polygon file as ``[lat, lon]`` pairs."""
    with open(path) as f:
        gj = json.load(f)
    circle = circle_area.read_circle(gj)  # polygon picker circle: center + east point
    if circle:
        return [[round(lat, 6), round(lon, 6)] for lon, lat in circle_area.circle_outline(*circle)]
    if gj.get("type") == "FeatureCollection":
        gj = gj["features"][0]
    if gj.get("type") == "Feature":
        gj = gj["geometry"]
    if gj.get("type") == "MultiPolygon":
        ring = gj["coordinates"][0][0]
    elif gj.get("type") == "Polygon":
        ring = gj["coordinates"][0]
    else:
        raise ValueError(f"{path}: expected a Polygon, got {gj.get('type')}")
    return [[round(lat, 6), round(lon, 6)] for lon, lat in ring]


def _bbox_from_track(track_lonlat: list, pad_frac: float) -> list:
    """Bounding box around a GPX track, padded by ``pad_frac`` of its span, as ``[lat, lon]`` pairs."""
    lons = [p[0] for p in track_lonlat]
    lats = [p[1] for p in track_lonlat]
    pad_lon = (max(lons) - min(lons)) * pad_frac
    pad_lat = (max(lats) - min(lats)) * pad_frac
    n, s = max(lats) + pad_lat, min(lats) - pad_lat
    e, w = max(lons) + pad_lon, min(lons) - pad_lon
    box = [[n, w], [n, e], [s, e], [s, w], [n, w]]
    return [[round(lat, 6), round(lon, 6)] for lat, lon in box]


def _append_config_entry(name: str, entry: dict) -> None:
    """Append ``entry`` under ``name`` to location_configs.json without reformatting the existing entries."""
    body = dumps_config(entry).replace('\n', '\n    ')

    with open(CONFIG_PATH) as f:
        text = f.read()
    close = text.rstrip().rfind('}')
    head = text[:close].rstrip()
    new_text = f'{head},\n    {json.dumps(name)}: {body}\n}}\n'
    json.loads(new_text)  # refuse to write a file that no longer parses
    with open(CONFIG_PATH, 'w') as f:
        f.write(new_text)


def ensure_location_config(location: str, base_dir: str, gpx: Optional[str] = None,
                           polygon: Optional[str] = None, total_miles: Optional[float] = None,
                           template: str = DEFAULT_ROUTE_TEMPLATE, pad: float = 0.15) -> None:
    """Create a location_configs.json entry for ``location`` on its first run.

    Does nothing if the entry already exists. Otherwise copies ``template`` and
    fills in, from the location's folder (<base_dir>/gradientbounds/maps/<location>/)
    unless given explicitly:
      gpx      the only *.gpx in the folder (none: no route overlay)
      polygon  polygon.json in the folder; without one, the GPX bounding box
               padded by ``pad`` of its span on every side
      total_miles  omitted unless given, so mile markers use the GPS distance
    """
    import copy
    from gb_paths import maps_root

    with open(CONFIG_PATH) as f:
        configs = json.load(f)
    if location in configs:
        if any(v is not None for v in (gpx, polygon, total_miles)):
            print(f"'{location}' already exists in location_configs.json; "
                  f"ignoring --gpx/--polygon/--total-miles. Edit the entry to change them.")
        return
    if template not in configs:
        raise SystemExit(f"Template '{template}' not found in location_configs.json")

    folder = maps_root(base_dir) / location
    print(f"'{location}' is not in location_configs.json; creating it from '{template}' "
          f"(location folder: {folder})")

    if gpx is None:
        found = sorted(p for p in folder.glob("*.gpx") if not p.name.startswith("._")) if folder.is_dir() else []
        if len(found) > 1:
            raise SystemExit(f"Several GPX files in {folder}; choose one with --gpx: "
                             + ", ".join(p.name for p in found))
        gpx = str(found[0]) if found else None
    if gpx is not None:
        gpx = os.path.abspath(os.path.expanduser(gpx))
        if not os.path.exists(gpx):
            raise SystemExit(f"GPX not found: {gpx}")

    if polygon is None and (folder / "polygon.json").exists():
        polygon = str(folder / "polygon.json")
    if polygon is not None:
        coordinates = _read_polygon_json(os.path.expanduser(polygon))
        print(f"  coordinates: from {polygon}")
    elif gpx is not None:
        coordinates = _bbox_from_track(load_gpx_track(gpx), pad)
        print(f"  coordinates: GPX bounding box padded {pad:.0%}")
    else:
        raise SystemExit(f"No polygon.json or GPX in {folder}; pass --polygon or --gpx "
                         f"so the map has a boundary.")

    entry = copy.deepcopy(configs[template])
    entry["type"] = "coordinates"
    entry["coordinates"] = coordinates
    # New maps get water on, with shadowed water, whatever the template had.
    hc = entry.setdefault("hillshade_config", {})
    hc.update(NEW_MAP_WATER_DEFAULTS)
    if gpx is not None:
        rc = entry.setdefault("route_config", {})
        rc["gpx_path"] = gpx
        mm = rc.setdefault("mile_markers", {})
        mm["miles"] = []
        if total_miles is not None:
            mm["total_miles"] = total_miles
        else:
            mm.pop("total_miles", None)
        print(f"  route: {gpx}"
              + (f" ({total_miles} mi)" if total_miles is not None else " (GPS distance)"))
    else:
        entry.pop("route_config", None)
        print("  route: none (no GPX)")

    _append_config_entry(location, entry)
    print(f"  saved '{location}' to {CONFIG_PATH}")


def main() -> int:
    """CLI entry point for map generation.
    
    Usage:
        python maps_main.py <Location>
        python maps_main.py Utah --base-dir /Volumes/sandisk1
        python maps_main.py "St. George Marathon" --debug-grid
    
    Generates hillshade/Blender maps and writes print-ready artifacts to the
    cache directory for use by maps_print_layout.py.
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate hillshade maps and print-ready artifacts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python maps_main.py Utah
    python maps_main.py "St. George Marathon" --base-dir /Volumes/sandisk1
    python maps_main.py Michigan --debug-grid

The generated artifacts are saved to <base_dir>/gradientbounds/maps/<location>/:
    <location>_print_hillshade.png  - Final RGBA hillshade
    <location>_print_shadow.png     - RGBA shadow image
    <location>_print_meta.json      - Metadata for the layout editor
        """
    )
    parser.add_argument(
        "location",
        help="Location name matching a key in location_configs.json (e.g. 'Utah', 'Michigan', 'St. George Marathon')"
    )
    parser.add_argument(
        "--base-dir",
        default="/Volumes/sandisk1",
        help="Base directory for cache and output (default: /Volumes/sandisk1)"
    )
    parser.add_argument(
        "--debug-grid",
        action="store_true",
        help="Overlay a numbered grid of DEM tiles for debugging"
    )
    parser.add_argument(
        "--no-adjust",
        action="store_true",
        help="Skip the brightness/contrast window at the end (saved settings still apply)"
    )
    first_run = parser.add_argument_group(
        "first run",
        "Used only when <location> is not yet in location_configs.json: the entry is "
        "created from --template and saved. By default the GPX and polygon.json are "
        "found in <base_dir>/gradientbounds/maps/<location>/.")
    first_run.add_argument("--gpx", help="Route GPX (default: the only *.gpx in the location folder)")
    first_run.add_argument("--polygon", help="GeoJSON boundary (default: polygon.json in the location "
                                             "folder, else the GPX bounding box)")
    first_run.add_argument("--total-miles", type=float,
                           help="Official race distance for mile markers (default: GPS distance)")
    first_run.add_argument("--template", default=DEFAULT_ROUTE_TEMPLATE,
                           help=f"Existing entry to copy render settings from (default: '{DEFAULT_ROUTE_TEMPLATE}')")
    first_run.add_argument("--pad", type=float, default=0.15,
                           help="Padding around the GPX bounding box when there is no polygon, "
                                "as a fraction of its span (default: 0.15)")
    args = parser.parse_args()

    ensure_location_config(args.location, args.base_dir, gpx=args.gpx, polygon=args.polygon,
                           total_miles=args.total_miles, template=args.template, pad=args.pad)

    print(f"Generating map for: {args.location}")
    print(f"Base directory: {args.base_dir}")
    
    map_data = MapData(location_name=args.location, base_dir=args.base_dir)
    
    map_data = generate_map(
        create_debug_grid=args.debug_grid,
        map_data=map_data
    )
    
    print("\n" + "=" * 60)
    print("Map generation complete!")
    print(f"Print artifacts written to: {map_data.cache_dir}")
    print("  - {}_print_hillshade.png".format(args.location))
    print("  - {}_print_shadow.png".format(args.location))
    print("  - {}_print_meta.json".format(args.location))
    print("\nNext step: run maps_print_layout.py to create print layouts")
    print("=" * 60)

    if not args.no_adjust:
        from hillshade_adjust import run_editor
        run_editor(args.location, Path(map_data.cache_dir))
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
"""OpenStreetMap buildings and bridges for city maps.

USGS 3DEP is bare earth: buildings, and bridge decks, are filtered out of it. This
module puts them back from OSM:

- **Bridges** become land at the height of their approaches, so a river or an
  expressway trench is crossed by the deck instead of showing a gap. Bridge pixels
  are also removed from the water mask.
- **Buildings** are flattened to their ground level in the DEM, and their heights
  are returned as a separate raster. Renderers add that raster on their own scale,
  because terrain is exaggerated far more than a building can be (see
  ``building_relief``).

Location config (``osm_config``), all optional except ``enabled``:

    "osm_config": {
        "enabled": true,
        "buildings": true,
        "bridges": true,
        "building_exaggeration": 1.0,   # 1.0 = true height vs. map width
        "default_building_height_m": 8.0,
        "level_height_m": 3.5,
        "bridge_kinds": ["highway", "railway"],
        "tiles": 4                       # Overpass requests per side of the bbox
    }

Features are cached per tile in ``<cache_dir>/osm_features/``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
from rasterio.features import rasterize
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, polygonize, unary_union

OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
RETRY_DELAYS = (5, 10, 20, 40, 60, 90, 120)
USER_AGENT = "elev-maps/1.0 (terrain poster renderer)"

DEFAULTS = {
    "enabled": False,
    "buildings": True,
    "bridges": True,
    "building_exaggeration": 1.0,
    "default_building_height_m": 8.0,
    "level_height_m": 3.5,
    "bridge_kinds": ["highway", "railway"],
    "tiles": 4,
}

# Deck widths (m) when the way has no width tag.
HIGHWAY_WIDTH_M = {
    "motorway": 24, "trunk": 20, "primary": 18, "secondary": 15, "tertiary": 13,
    "motorway_link": 9, "trunk_link": 9, "primary_link": 9, "secondary_link": 8, "tertiary_link": 8,
    "residential": 11, "unclassified": 11, "living_street": 9, "service": 7,
    "pedestrian": 6, "footway": 4, "cycleway": 4, "path": 3, "steps": 3, "bridleway": 3, "track": 4,
}
RAILWAY_WIDTH_M = 6.0           # per track
RAILWAY_TYPES = {"rail", "subway", "light_rail", "tram", "narrow_gauge", "monorail"}


def osm_config(location_config: dict) -> dict:
    return {**DEFAULTS, **(location_config.get("osm_config") or {})}


def config_tag(cfg: dict) -> str:
    """Short hash of the settings that change the rendered relief (for cache file names)."""
    keys = ("buildings", "bridges", "building_exaggeration", "default_building_height_m",
            "level_height_m", "bridge_kinds")
    blob = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- fetch

def _overpass(query: str, retries=RETRY_DELAYS) -> dict:
    last = None
    for attempt, delay in enumerate((0,) + tuple(retries)):
        if delay:
            print(f"    Overpass busy ({last}); retry {attempt}/{len(retries)} in {delay}s")
            time.sleep(delay)
        url = OVERPASS_ENDPOINTS[attempt % len(OVERPASS_ENDPOINTS)]
        try:
            r = requests.post(url, data={"data": query}, timeout=400,
                              headers={"User-Agent": USER_AGENT})
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code} from {url.split('/')[2]}"
        except (requests.RequestException, ValueError) as e:
            last = f"{type(e).__name__} from {url.split('/')[2]}"
    raise RuntimeError(f"Overpass failed after {len(retries) + 1} attempts: {last}")


def _ring(geom) -> list:
    return [(p["lon"], p["lat"]) for p in geom]


def _relation_polygon(el: dict):
    """Assemble a multipolygon relation from its member ways (``out geom``)."""
    outer, inner = [], []
    for m in el.get("members", []):
        if m.get("type") != "way" or not m.get("geometry"):
            continue
        coords = _ring(m["geometry"])
        if len(coords) >= 2:
            (inner if m.get("role") == "inner" else outer).append(LineString(coords))
    if not outer:
        return None
    shell = unary_union(list(polygonize(linemerge(outer))))
    if shell.is_empty:
        return None
    if inner:
        holes = unary_union(list(polygonize(linemerge(inner))))
        if not holes.is_empty:
            shell = shell.difference(holes)
    return shell if not shell.is_empty else None


def _elements_to_gdf(elements: list, kind: str) -> gpd.GeoDataFrame:
    rows = []
    for el in elements:
        tags = el.get("tags") or {}
        geom = None
        if el["type"] == "way" and el.get("geometry"):
            coords = _ring(el["geometry"])
            closed = len(coords) >= 4 and coords[0] == coords[-1]
            if kind == "building" or (kind == "bridge_area"):
                if closed:
                    geom = Polygon(coords)
            elif len(coords) >= 2:
                geom = LineString(coords)
        elif el["type"] == "relation":
            geom = _relation_polygon(el)
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        rows.append({"osm_id": f"{el['type'][0]}{el['id']}", "tags": json.dumps(tags), "geometry": geom})
    if not rows:
        return gpd.GeoDataFrame(columns=["osm_id", "tags", "geometry"], geometry="geometry", crs="EPSG:4326")
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def _tile_bboxes(bbox, n: int):
    w, s, e, nn = bbox
    dx, dy = (e - w) / n, (nn - s) / n
    for i in range(n):
        for j in range(n):
            yield (w + i * dx, s + j * dy, w + (i + 1) * dx, s + (j + 1) * dy)


class OSMLayer:
    def __init__(self, cache_dir: str, location_name: str):
        self.cache_dir = os.path.join(cache_dir, "osm_features")
        self.location_name = location_name
        os.makedirs(self.cache_dir, exist_ok=True)

    def _tile_path(self, kind: str, bbox) -> str:
        w, s, e, n = bbox
        return os.path.join(self.cache_dir, f"{kind}_{w:.4f}_{s:.4f}_{e:.4f}_{n:.4f}.geojson")

    def _fetch_tile(self, kind: str, body: str, bbox, label: str, depth: int = 0) -> list:
        """One tile, cached. A tile the servers can't answer is split in four (up to twice)."""
        path = self._tile_path(kind, bbox)
        if os.path.exists(path):
            print(f"  OSM {kind} tile {label} (cached)", flush=True)
            return [gpd.read_file(path)]
        w, s, e, n = bbox
        b = f"({s:.6f},{w:.6f},{n:.6f},{e:.6f})"
        query = f"[out:json][timeout:360];({body.replace('{bbox}', b)});out tags geom;"
        print(f"  OSM {kind} tile {label}...", flush=True)
        try:
            data = _overpass(query, retries=RETRY_DELAYS if depth >= 2 else RETRY_DELAYS[:3])
        except RuntimeError:
            if depth >= 2:
                raise
            print(f"  OSM {kind} tile {label}: splitting in four", flush=True)
            out = []
            for i, sub in enumerate(_tile_bboxes(bbox, 2), 1):
                out += self._fetch_tile(kind, body, sub, f"{label}.{i}", depth + 1)
            return out
        gdf = _elements_to_gdf(data.get("elements", []), kind)
        gdf.to_file(path, driver="GeoJSON")
        return [gdf]

    def _fetch(self, bbox, n_tiles: int, kind: str, body: str) -> gpd.GeoDataFrame:
        parts = []
        tiles = list(_tile_bboxes(bbox, n_tiles))
        for k, tile in enumerate(tiles, 1):
            parts += self._fetch_tile(kind, body, tile, f"{k}/{len(tiles)}")
        parts = [p for p in parts if not p.empty]
        if not parts:
            return _elements_to_gdf([], kind)
        gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs="EPSG:4326")
        return gdf.drop_duplicates(subset="osm_id").reset_index(drop=True)

    def get_buildings(self, bbox, n_tiles: int = 4) -> gpd.GeoDataFrame:
        body = ('way["building"]{bbox};way["building:part"]{bbox};'
                'relation["building"]["type"="multipolygon"]{bbox};'
                'relation["building:part"]["type"="multipolygon"]{bbox};')
        return self._fetch(bbox, n_tiles, "building", body)

    def get_bridges(self, bbox, kinds=("highway", "railway")) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        sel = "".join(f'way["bridge"]["bridge"!="no"]["{k}"]{{bbox}};' for k in kinds)
        lines = self._fetch(bbox, 1, "bridge", sel)
        areas = self._fetch(bbox, 1, "bridge_area",
                            'way["man_made"="bridge"]{bbox};relation["man_made"="bridge"]{bbox};')
        return lines, areas


# --------------------------------------------------------------------------- tags

def _tags(t) -> dict:
    """OSM tags from the cache's ``tags`` column (GeoJSON readers may already parse it)."""
    if isinstance(t, dict):
        return t
    if not t:
        return {}
    return json.loads(t)


_NUM = re.compile(r"[-+]?\d*\.?\d+")


def _parse_length_m(value) -> Optional[float]:
    if value is None:
        return None
    v = str(value).strip().lower().replace(",", ".")
    m = _NUM.search(v)
    if not m:
        return None
    x = float(m.group())
    if "ft" in v or "'" in v:
        x *= 0.3048
    return x if x > 0 else None


def building_height_m(tags: dict, cfg: dict) -> float:
    h = _parse_length_m(tags.get("height")) or _parse_length_m(tags.get("building:height"))
    if h:
        return min(h, 1000.0)
    levels = _parse_length_m(tags.get("building:levels"))
    if levels:
        roof = _parse_length_m(tags.get("roof:levels")) or 0.0
        return (levels + 0.5 * roof) * cfg["level_height_m"]
    return float(cfg["default_building_height_m"])


def bridge_width_m(tags: dict) -> float:
    w = _parse_length_m(tags.get("width"))
    if w and w < 80:
        return w
    if "railway" in tags:
        tracks = _parse_length_m(tags.get("tracks")) or 1
        return RAILWAY_WIDTH_M * tracks
    hw = tags.get("highway", "")
    base = HIGHWAY_WIDTH_M.get(hw, 8)
    lanes = _parse_length_m(tags.get("lanes"))
    if lanes and hw not in ("footway", "cycleway", "path", "steps", "pedestrian"):
        return max(base * 0.6, lanes * 3.5 + 3)
    return base


def _keep_bridge(tags: dict, kinds) -> bool:
    if tags.get("tunnel") or tags.get("indoor") in ("yes", "corridor"):
        return False  # e.g. Chicago's Pedway: tagged bridge but inside buildings
    if str(tags.get("layer", "1")).lstrip("-").isdigit() and int(tags.get("layer", "1")) < 0:
        return False
    if "railway" in kinds and tags.get("railway") in RAILWAY_TYPES:
        return True
    return "highway" in kinds and "highway" in tags


# --------------------------------------------------------------------------- raster

def _sample(dem: np.ndarray, transform, x: float, y: float, r: int = 2) -> float:
    col, row = ~transform * (x, y)
    row, col = int(row), int(col)
    h, w = dem.shape
    if not (0 <= row < h and 0 <= col < w):
        return np.nan
    win = dem[max(0, row - r):row + r + 1, max(0, col - r):col + r + 1]
    win = win[np.isfinite(win)]
    return float(np.median(win)) if win.size else np.nan


def _end_probe(line: LineString, at_start: bool, dist: float) -> Point:
    """A point ``dist`` beyond one end of ``line``, along its end segment."""
    coords = list(line.coords)
    (x0, y0), (x1, y1) = (coords[1], coords[0]) if at_start else (coords[-2], coords[-1])
    dx, dy = x1 - x0, y1 - y0
    n = math.hypot(dx, dy) or 1.0
    return Point(x1 + dx / n * dist, y1 + dy / n * dist)


def apply_bridges(dem: np.ndarray, transform, crs, lines: gpd.GeoDataFrame, areas: gpd.GeoDataFrame,
                  water_mask: Optional[np.ndarray], kinds) -> np.ndarray:
    """Raise bridge decks to their approaches' ground level, in place. Returns the deck mask."""
    deck_mask = np.zeros(dem.shape, dtype=bool)
    if lines is None or lines.empty:
        return deck_mask
    lines = lines[[_keep_bridge(_tags(t), kinds) for t in lines["tags"]]]
    if lines.empty:
        return deck_mask
    # Width in true meters: buffer in a local metric CRS, then move to the DEM's CRS.
    utm = lines.estimate_utm_crs()
    lu = lines.to_crs(utm)
    widths = np.array([bridge_width_m(_tags(t)) for t in lu["tags"]])
    lu["width"] = widths

    # Bridges are often split into several ways; merge consecutive pieces of the same
    # width class so the ends we sample are the real abutments, not mid-span joints.
    merged = []
    for w, grp in lu.groupby(np.round(widths)):
        m = linemerge(list(grp.geometry))
        for g in getattr(m, "geoms", [m]):
            merged.append((g, float(w)))
    pieces = gpd.GeoDataFrame({"width": [w for _, w in merged]},
                              geometry=[g for g, _ in merged], crs=utm)
    polys_utm = pieces.geometry.buffer(pieces["width"] / 2, cap_style="flat")
    probe_dist = np.maximum(pieces["width"].to_numpy(), 12.0)
    # Probes and lines in DEM CRS
    probes = []
    for g, d in zip(pieces.geometry, probe_dist):
        probes.append((_end_probe(g, True, d), _end_probe(g, False, d)))
    to_dem = lambda geoms: gpd.GeoSeries(geoms, crs=utm).to_crs(crs)
    lines_dem = to_dem(list(pieces.geometry))
    polys_dem = to_dem(list(polys_utm))
    p0 = to_dem([a for a, _ in probes])
    p1 = to_dem([b for _, b in probes])

    from rasterio.windows import from_bounds, Window, transform as wtransform
    H, W = dem.shape
    full = Window(0, 0, W, H)
    done = skipped = 0
    for line, poly, a, b in zip(lines_dem, polys_dem, p0, p1):
        z = []
        for p in (a, b):
            v = _sample(dem, transform, p.x, p.y)
            if np.isfinite(v) and water_mask is not None:
                col, row = ~transform * (p.x, p.y)
                if 0 <= int(row) < H and 0 <= int(col) < W and water_mask[int(row), int(col)]:
                    v = np.nan  # probe landed in water: not an approach
            z.append(v)
        if not np.isfinite(z).any():
            skipped += 1
            continue
        za, zb = (z[0], z[1]) if np.isfinite(z).all() else (np.nanmax(z),) * 2
        try:
            win = from_bounds(*poly.bounds, transform=transform).round_offsets().round_lengths().intersection(full)
        except Exception:
            continue
        r0, c0, hh, ww = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
        if hh <= 0 or ww <= 0:
            continue
        wt = wtransform(Window(c0, r0, ww, hh), transform)
        m = rasterize([poly], out_shape=(hh, ww), transform=wt, fill=0, dtype=np.uint8, all_touched=True).astype(bool)
        if not m.any():
            continue
        rr, cc = np.nonzero(m)
        xs, ys = wt * (cc + 0.5, rr + 0.5)
        t = shapely.line_locate_point(line, shapely.points(xs, ys), normalized=True)
        deck = za + (zb - za) * t
        sub = dem[r0:r0 + hh, c0:c0 + ww]
        cur = sub[rr, cc]
        sub[rr, cc] = np.where(np.isfinite(cur), np.maximum(cur, deck), deck)
        deck_mask[r0:r0 + hh, c0:c0 + ww] |= m
        done += 1

    # man_made=bridge outlines: exact deck footprints. Only use them to clear water;
    # their height comes from the way(s) on them, filled above.
    if areas is not None and not areas.empty:
        a = areas[areas.geom_type.isin(["Polygon", "MultiPolygon"])].to_crs(crs)
        if not a.empty:
            am = rasterize(a.geometry, out_shape=dem.shape, transform=transform, fill=0, dtype=np.uint8).astype(bool)
            fill = am & ~deck_mask
            if fill.any():
                # Fill area-only pixels from the nearest deck/land pixel.
                from scipy.ndimage import distance_transform_edt
                src = ~fill & np.isfinite(dem)
                if water_mask is not None:
                    src &= ~water_mask | deck_mask
                _, (ri, ci) = distance_transform_edt(~src, return_indices=True)
                dem[fill] = dem[ri[fill], ci[fill]]
            deck_mask |= am
    print(f"Bridges: {done} decks raised to their approaches ({skipped} skipped, no land at either end); "
          f"{int(deck_mask.sum()):,} px")
    return deck_mask


def apply_buildings(dem: np.ndarray, transform, crs, buildings: gpd.GeoDataFrame, cfg: dict,
                    exclude: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Flatten each footprint to its ground level (in place) and return building heights (m)."""
    if buildings is None or buildings.empty:
        return None
    b = buildings[buildings.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    tags = [_tags(t) for t in b["tags"]]
    b["height"] = [building_height_m(t, cfg) for t in tags]
    b["is_part"] = ["building:part" in t and "building" not in t for t in tags]

    # Outlines with 3D parts: the parts carry the tiers, so the outline only fills
    # gaps between them at the lowest part's height.
    parts = b[b["is_part"]]
    if not parts.empty:
        outlines = b[~b["is_part"]]
        # Parts often share edges with the outline, so match on a point inside each part.
        hits = outlines.sindex.query(parts.representative_point(), predicate="within")
        if hits.size:
            low = pd.Series(parts["height"].to_numpy()[hits[0]]).groupby(hits[1]).min()
            b.loc[outlines.index[low.index], "height"] = low.to_numpy()

    b = b.to_crs(crs).sort_values("height").reset_index(drop=True)  # tallest drawn last wins
    labels = rasterize(((g, i + 1) for i, g in enumerate(b.geometry)), out_shape=dem.shape,
                       transform=transform, fill=0, dtype=np.int32)
    if exclude is not None:
        labels[exclude] = 0
    inside = labels > 0
    if not inside.any():
        return None

    # Ground of each footprint: 20th percentile of the bare-earth DEM under it.
    # Bare-earth surfaces under buildings are interpolated and often lumpy.
    lab = labels[inside]
    val = dem[inside]
    ok = np.isfinite(val)
    lab_ok, val_ok = lab[ok], val[ok]
    order = np.lexsort((val_ok, lab_ok))
    lab_s, val_s = lab_ok[order], val_ok[order]
    n = len(b) + 1
    counts = np.bincount(lab_s, minlength=n)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ground = np.full(n, np.nan, dtype=np.float32)
    has = counts > 0
    ground[has] = val_s[starts[has] + (counts[has] * 0.2).astype(int)]
    g_px = ground[lab]
    dem[inside] = np.where(np.isfinite(g_px), g_px, val)

    heights = np.zeros(dem.shape, dtype=np.float32)
    heights[inside] = b["height"].to_numpy(dtype=np.float32)[lab - 1]
    tall = b.nlargest(3, "height")
    print(f"Buildings: {len(b):,} footprints, {int(inside.sum()):,} px; "
          f"tallest {tall['height'].round().astype(int).tolist()} m")
    return heights


def building_relief(heights_m: np.ndarray, dem_transform, dem_crs, exaggeration: float) -> np.ndarray:
    """Building heights in the DEM's horizontal units, at ``exaggeration`` x true proportion.

    Web Mercator stretches distances by 1/cos(lat), so a true-proportion height in
    Mercator units is the height divided by cos(lat).
    """
    scale = float(exaggeration)
    try:
        from pyproj import CRS, Transformer
        if CRS.from_user_input(dem_crs).to_epsg() == 3857:
            h, w = heights_m.shape
            x, y = dem_transform * (w / 2, h / 2)
            lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(x, y)[1]
            scale /= math.cos(math.radians(lat))
    except Exception:
        pass
    return heights_m * scale


def apply_osm(map_data, water_mask: Optional[np.ndarray] = None):
    """Fetch OSM features and burn them into ``map_data.dem_data`` (in place).

    Returns (deck_mask, building_heights_m), either of which may be None.
    """
    cfg = osm_config(map_data.location_config)
    if not cfg["enabled"]:
        return None, None
    dem_da = map_data.dem_data
    dem = np.array(dem_da.values.squeeze(), dtype=np.float32, copy=True)
    transform, crs = dem_da.rio.transform(), dem_da.rio.crs
    bbox = map_data.location_polygon.bounds
    layer = OSMLayer(map_data.cache_dir, map_data.location_name)

    deck_mask = heights = None
    if cfg["bridges"]:
        print("Fetching OSM bridges...")
        lines, areas = layer.get_bridges(bbox, kinds=cfg["bridge_kinds"])
        deck_mask = apply_bridges(dem, transform, crs, lines, areas, water_mask, cfg["bridge_kinds"])
    if cfg["buildings"]:
        print("Fetching OSM buildings...")
        buildings = layer.get_buildings(bbox, n_tiles=int(cfg["tiles"]))
        heights = apply_buildings(dem, transform, crs, buildings, cfg, exclude=water_mask)
    map_data.dem_data = dem_da.copy(data=dem.reshape(dem_da.shape).astype(dem_da.dtype))
    return deck_mask, heights

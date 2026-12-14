"""GPX route + mile-marker overlay, shared by maps_main.py and route_adjust.py.

Kept free of heavy imports (xdem, rvt, geopandas) so route_adjust.py starts fast.

Pixel sizes in route_config (line_width_px, radius_px, ...) are in *canvas*
pixels: the hillshade that maps_main.py draws on before the print-size cap.
Rendering at another size passes ``scale`` = target_px / canvas_px so the
route looks the same at any size (print PNG, small preview).

route_config keys:
    gpx_path          GPX file (track points, else route points, else waypoints)
    color             RGB line color
    outline_color     RGB outline under the line, or null for none
    line_width_px     line width (null: scales with the image)
    outline_width_px  total outline width (null: line width + ~60%)
    opacity           0-255
    mile_markers      dict below, or false/null for no markers at all

mile_markers keys (all optional):
    enabled           false hides all markers but keeps these settings
    show_miles        circles along the route (default: true, unless an explicit
                      "miles" list is given)
    interval          miles between circles (default 1)
    label_miles       mile number inside each circle (default true)
    radius_px         circle radius (default scales with line width)
    miles             explicit distances to mark instead of every interval, e.g. [13.1]
    skip              distances to leave out
    finish_gap_miles  drop interval circles this close to the finish (default 0.5)
    total_miles       scale GPS distance so the route measures exactly this
    fill / text_color / outline_color   RGB lists
    start_color       RGB; draws a plain dot at the start (null: no start dot)
    start_radius_px   start dot radius (default 0.8 x radius_px)
    show_finish       finish marker (default true)
    finish_label      text in the finish marker (default: total distance, e.g. "26.2";
                      "" for none)
    finish_radius_px  finish marker radius (default 0.8 x radius_px)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

METERS_PER_MILE = 1609.344


def load_gpx_track(gpx_path: str) -> list:
    """Parse a GPX file into an ordered list of ``(lon, lat)`` WGS84 tuples.

    Reads track points (``<trkpt>``) in document order across all tracks and
    segments; falls back to route points (``<rtept>``) then waypoints
    (``<wpt>``) if no track is present. Namespace-agnostic so it works with GPX
    from any exporter (Garmin, Strava, etc.).
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(gpx_path).getroot()

    def _tag(el):
        return el.tag.rsplit('}', 1)[-1]

    for kind in ("trkpt", "rtept", "wpt"):
        pts = [
            (float(el.get("lon")), float(el.get("lat")))
            for el in root.iter()
            if _tag(el) == kind and el.get("lat") is not None and el.get("lon") is not None
        ]
        if pts:
            return pts
    return []


class RouteGeometry:
    """A GPX route projected onto a map: normalized pixel positions + distances.

    ``bounds`` is (left, bottom, right, top) in ``crs``; the image spans exactly
    those bounds. Points are stored as fractions of image width/height so the
    same geometry renders at any size.
    """

    def __init__(self, route_lonlat: list, bounds, crs: str):
        from pyproj import Geod, Transformer

        self.lonlat = route_lonlat
        left, bottom, right, top = bounds
        tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        lons = np.array([p[0] for p in route_lonlat])
        lats = np.array([p[1] for p in route_lonlat])
        mx, my = tf.transform(lons, lats)
        self.uv = np.column_stack([(np.asarray(mx) - left) / (right - left),
                                   (top - np.asarray(my)) / (top - bottom)])
        if len(route_lonlat) > 1:
            seg_m = Geod(ellps="WGS84").inv(lons[:-1], lats[:-1], lons[1:], lats[1:])[2]
            self.cum_miles = np.concatenate([[0.0], np.cumsum(seg_m) / METERS_PER_MILE])
        else:
            self.cum_miles = np.zeros(len(route_lonlat))

    @property
    def gps_miles(self) -> float:
        return float(self.cum_miles[-1])

    @classmethod
    def from_gpx(cls, gpx_path: str, bounds, crs: str) -> "RouteGeometry":
        return cls(load_gpx_track(gpx_path), bounds, crs)


def _font(size: int):
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit_font(draw, label: str, r: float):
    """Largest sensible font for ``label`` inside a circle of radius ``r``."""
    size = max(1, int(r * (1.1 if len(label) == 1 else 0.95 if len(label) == 2 else 0.72)))
    font = _font(size)
    while size > 1:
        x0, y0, x1, y1 = draw.textbbox((0, 0), label, font=font)
        if x1 - x0 <= 1.6 * r and y1 - y0 <= 1.6 * r:
            break
        size = max(1, int(size * 0.9))
        font = _font(size)
    return font


def default_line_width(canvas_size) -> int:
    return max(3, round(max(canvas_size) / 900))


def default_marker_radius(line_width: float) -> int:
    return max(14, round(line_width * 2.2))


def mile_marker_positions(geom: RouteGeometry, cfg: dict) -> tuple[list, float]:
    """Return ([(distance_mi, label_or_None, is_finish), ...], total_miles)."""
    total = float(cfg.get("total_miles") or geom.gps_miles)
    explicit = cfg.get("miles") or []
    show_miles = cfg.get("show_miles", "miles" not in cfg)
    label_miles = cfg.get("label_miles", True)
    skip = [float(s) for s in cfg.get("skip", [])]

    markers = []
    if explicit:
        dists = [float(m) for m in explicit if 0 < float(m) < total]
    elif show_miles:
        step = float(cfg.get("interval", 1.0)) or 1.0
        gap = float(cfg.get("finish_gap_miles", 0.5))
        n = int(total / step + 1e-9)
        dists = [round(k * step, 6) for k in range(1, n + 1)]
        dists = [d for d in dists if total - d >= gap]
    else:
        dists = []
    for d in dists:
        if any(abs(d - s) < 1e-6 for s in skip):
            continue
        markers.append((d, f"{d:g}" if label_miles else None, False))

    if cfg.get("show_finish", True):
        label = cfg.get("finish_label")
        label = f"{round(total, 1):g}" if label is None else str(label)
        markers.append((total, label or None, True))
    return markers, total


def render_route_layer(size, geom: RouteGeometry, route_config: dict, scale: float = 1.0,
                       view=None) -> Image.Image:
    """Draw the route and markers on a transparent RGBA image of ``size``.

    ``view`` = (u0, v0, u1, v1) renders only that window of the map (fractions
    of width/height) into ``size``; ``scale`` is still output px per canvas px.
    """
    img = Image.new("RGBA", tuple(size), (0, 0, 0, 0))
    if len(geom.uv) < 2:
        return img
    draw = ImageDraw.Draw(img)
    w, h = img.size
    u0, v0, u1, v1 = view or (0.0, 0.0, 1.0, 1.0)
    pixels = [(float((u - u0) / (u1 - u0) * w), float((v - v0) / (v1 - v0) * h)) for u, v in geom.uv]
    canvas = (w / (u1 - u0) / scale, h / (v1 - v0) / scale)

    rc = route_config
    color = tuple(int(c) for c in rc.get("color", [220, 30, 30]))
    opacity = int(rc.get("opacity", 255))
    width_c = rc.get("line_width_px") or default_line_width(canvas)
    outline_c = rc.get("outline_width_px") or width_c + max(2, round(width_c * 0.6))
    outline_color = rc.get("outline_color")

    def _stroke(width_px, rgba):
        wpx = max(1, round(width_px * scale))
        draw.line(pixels, fill=rgba, width=wpx, joint="curve")
        r = wpx / 2.0
        for x, y in (pixels[0], pixels[-1]):
            draw.ellipse([x - r, y - r, x + r, y + r], fill=rgba)

    if outline_color is not None and outline_c > width_c:
        _stroke(outline_c, tuple(int(c) for c in outline_color) + (opacity,))
    _stroke(width_c, color + (opacity,))

    mm = rc.get("mile_markers")
    if mm and (not isinstance(mm, dict) or mm.get("enabled", True)):
        _draw_mile_markers(draw, geom, pixels, mm if isinstance(mm, dict) else {}, color, width_c, scale)
    return img


def _draw_mile_markers(draw, geom, pixels, cfg, line_color, line_width_c, scale):
    markers, total = mile_marker_positions(geom, cfg)
    cum = geom.cum_miles * (total / geom.gps_miles if geom.gps_miles > 0 else 1.0)

    radius_c = cfg.get("radius_px") or default_marker_radius(line_width_c)
    radius = radius_c * scale
    fill = tuple(cfg.get("fill", line_color)) + (255,)
    text_color = tuple(cfg.get("text_color", [255, 255, 255])) + (255,)
    ring = tuple(cfg.get("outline_color", [255, 255, 255])) + (255,)
    ring_w = max(1, round(max(2, round(radius_c * 0.14)) * scale))
    start_r = (cfg.get("start_radius_px") or radius_c * 0.8) * scale
    finish_r = (cfg.get("finish_radius_px") or radius_c * 0.8) * scale

    def _point_at(d):
        i = int(np.searchsorted(cum, d))
        i = min(max(i, 1), len(cum) - 1)
        seg = cum[i] - cum[i - 1]
        t = (d - cum[i - 1]) / seg if seg > 0 else 0.0
        (x1, y1), (x2, y2) = pixels[i - 1], pixels[i]
        return x1 + (x2 - x1) * t, y1 + (y2 - y1) * t

    def _circle(x, y, r, fill_rgba):
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill_rgba, outline=ring, width=ring_w)

    start = cfg.get("start_color")
    if start:
        _circle(*pixels[0], start_r, tuple(start) + (255,))

    for d, label, is_finish in markers:
        x, y = pixels[-1] if is_finish else _point_at(d)
        if is_finish:
            r = finish_r
        else:
            r = radius * (1.25 if label and "." in label and cfg.get("miles") else 1.0)
        _circle(x, y, r, fill)
        if label:
            draw.text((x, y), label, font=_fit_font(draw, label, r), fill=text_color, anchor="mm")


# --- print artifacts -------------------------------------------------------

def read_print_meta(cache_dir: Path, location: str) -> dict:
    with open(Path(cache_dir) / f"{location}_print_meta.json") as f:
        return json.load(f)


def write_print_route(cache_dir: Path, location: str, route_config: dict,
                      geom: RouteGeometry | None = None) -> Path | None:
    """Render <location>_print_route.png at print size from ``route_config``.

    Georeferencing and sizes come from <location>_print_meta.json. Removes the
    PNG and returns None when the config has no GPX.
    """
    cache_dir = Path(cache_dir)
    out = cache_dir / f"{location}_print_route.png"
    if not route_config or not route_config.get("gpx_path"):
        out.unlink(missing_ok=True)
        return None
    meta = read_print_meta(cache_dir, location)
    size = tuple(meta["hillshade_size"])
    if geom is None:
        geom = RouteGeometry.from_gpx(route_config["gpx_path"], meta["dem_bounds"], meta["dem_crs"])
    render_route_layer(size, geom, route_config, scale=print_scale(meta)).save(out)
    return out


def print_scale(meta: dict) -> float:
    """Print pixels per canvas pixel (route_config sizes are canvas pixels)."""
    canvas = meta.get("route_canvas_size") or meta["hillshade_size"]
    return max(meta["hillshade_size"]) / max(canvas)

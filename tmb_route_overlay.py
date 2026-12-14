"""Draw numbered GPX day segments on a georeferenced hillshade PNG.

Odd segments are solid orange. Even segments are white with a thin orange
border, so you can see where one day ends and the next begins. Each segment
gets a numbered circle. Orange segments get a white circle with orange text;
white segments get an orange circle with white text.

Sizes are given in print inches and converted using the map's final printed
width, so lines and markers keep the same physical size on paper.

Usage:
    python tmb_route_overlay.py --hillshade X_print_hillshade.png --meta X_print_meta.json \
        --gpx-dir DIR -o tmb_hillshade_routes.png --map-width-in 9.8
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer

from tmb_segment_stats import list_gpx, read_gpx

ORANGE = (233, 95, 42)  # burnt orange, same as interactive_mesh.TRAIL_COLOR
WHITE = (255, 255, 255)

FONT_CANDIDATES = {
    "bold": [("/System/Library/Fonts/Avenir Next.ttc", "Bold"),
             ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", None)],
    "demi": [("/System/Library/Fonts/Avenir Next.ttc", "Demi Bold"),
             ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", None)],
    "regular": [("/System/Library/Fonts/Avenir Next.ttc", "Regular"),
                ("/System/Library/Fonts/Supplemental/Arial.ttf", None)],
    "italic": [("/System/Library/Fonts/Avenir Next.ttc", "Medium Italic"),
               ("/System/Library/Fonts/Supplemental/Arial Italic.ttf", None)],
    "medium": [("/System/Library/Fonts/Avenir Next.ttc", "Medium"),
               ("/System/Library/Fonts/Supplemental/Arial.ttf", None)],
}


@lru_cache(maxsize=None)
def _ttc_index(path: str, style: str) -> int:
    for i in range(32):
        try:
            f = ImageFont.truetype(path, 10, index=i)
        except OSError:
            break
        if f.getname()[1] == style:
            return i
    return 0


def get_font(kind: str, size_px: int) -> ImageFont.FreeTypeFont:
    for path, style in FONT_CANDIDATES[kind]:
        if Path(path).exists():
            idx = _ttc_index(path, style) if style else 0
            return ImageFont.truetype(path, size_px, index=idx)
    return ImageFont.load_default(size_px)


def project(pts, crs: str, bounds, size):
    """lon/lat -> pixel, linear from DEM bounds to image size (as maps_main does)."""
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = tr.transform([p[0] for p in pts], [p[1] for p in pts])
    l, b, r, t = bounds
    w, h = size
    px = (np.asarray(xs) - l) / (r - l) * w
    py = (t - np.asarray(ys)) / (t - b) * h
    return np.column_stack([px, py])


def thin(xy: np.ndarray, min_step: float) -> np.ndarray:
    """Drop vertices closer than min_step px to the previous kept one (smoother strokes)."""
    keep = [0]
    for i in range(1, len(xy)):
        if np.hypot(*(xy[i] - xy[keep[-1]])) >= min_step:
            keep.append(i)
    if keep[-1] != len(xy) - 1:
        keep.append(len(xy) - 1)
    return xy[keep]


def marker_position(xy: np.ndarray, placed: list, min_dist: float) -> np.ndarray:
    """Point near the middle of the track, nudged along it to avoid other markers."""
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    for frac in [0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74, 0.18, 0.82]:
        i = int(np.searchsorted(cum, cum[-1] * frac))
        p = xy[min(i, len(xy) - 1)]
        if all(np.hypot(*(p - q)) >= min_dist for q in placed):
            return p
    return xy[len(xy) // 2]


def draw_routes(img: Image.Image, tracks: list[np.ndarray], px_per_in: float,
                line_in=0.028, border_in=0.008, marker_in=0.24, ss=2, return_mask=False,
                marker_offsets: dict | None = None):
    W, H = img.size
    layer = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    s = px_per_in * ss
    lw = max(2, round(line_in * s))
    bw = max(1, round(border_in * s))

    def stroke(xy, color, width):
        pts = [tuple(p) for p in xy * ss]
        d.line(pts, fill=color, width=width, joint="curve")
        r = width / 2  # round caps
        for p in (pts[0], pts[-1]):
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=color)

    thinned = [thin(xy, 1.5 / ss) for xy in tracks]
    # Orange underlays for white segments first, then solid orange segments, then white cores,
    # so orange days sit on top of white-day borders where they meet.
    for i, xy in enumerate(thinned):
        if i % 2 == 1:
            stroke(xy, ORANGE + (255,), lw + 2 * bw)
    for i, xy in enumerate(thinned):
        if i % 2 == 1:
            stroke(xy, WHITE + (255,), lw)
    for i, xy in enumerate(thinned):
        if i % 2 == 0:
            stroke(xy, ORANGE + (255,), lw)

    # Markers
    R = marker_in * s / 2
    ring = max(2, round(0.012 * s))
    font = get_font("bold", int(R * 1.15))
    all_pts = np.vstack(tracks)
    placed = []
    for i, xy in enumerate(tracks):
        orange_seg = i % 2 == 0
        fill, text, edge = (WHITE, ORANGE, ORANGE) if orange_seg else (ORANGE, WHITE, WHITE)
        seg_len = np.hypot(*np.diff(xy, axis=0).T).sum()
        manual = bool(marker_offsets) and (i + 1) in marker_offsets
        if manual and seg_len < 4 * R / ss:
            p = xy[len(xy) // 2] * ss  # nudge is relative to the stub itself
        elif seg_len < 4 * R / ss:
            # Short segment: the circle would hide it. Offset the marker away from all
            # routes and connect it with a leader so the segment's own line stays visible.
            mid = xy[len(xy) // 2]
            best, best_d = None, -1
            for ang in np.radians(np.arange(0, 360, 15)):
                c = mid + np.array([np.cos(ang), np.sin(ang)]) * 3.2 * R / ss
                dmin = min(np.hypot(*(all_pts - c).T).min(),
                           min((np.hypot(*(c - q)) for q in placed), default=1e9))
                if dmin > best_d:
                    best, best_d = c, dmin
            p = best * ss
            col = ORANGE if orange_seg else ORANGE
            d.line([tuple(mid * ss), tuple(p)], fill=col + (255,), width=max(2, round(0.010 * s)))
        else:
            p = marker_position(xy, placed, min_dist=2.3 * R / ss) * ss
        if manual:
            # manual nudge (print inches); leader back to the nearest route point
            dx_in, dy_in = marker_offsets[i + 1]
            p = p + np.array([dx_in, dy_in]) * s
            anchor = xy[np.argmin(np.hypot(*(xy - p / ss).T))] * ss
            d.line([tuple(anchor), tuple(p)], fill=ORANGE + (255,), width=max(2, round(0.010 * s)))
        placed.append(p / ss)
        box = [p[0] - R, p[1] - R, p[0] + R, p[1] + R]
        d.ellipse(box, fill=fill + (255,), outline=edge + (255,), width=ring)
        if not orange_seg:  # thin orange hairline so the white ring reads on light terrain
            d.ellipse([box[0] - bw, box[1] - bw, box[2] + bw, box[3] + bw],
                      outline=ORANGE + (255,), width=bw)
        d.text((p[0], p[1]), str(i + 1), fill=text + (255,), font=font, anchor="mm")

    layer = layer.resize((W, H), Image.Resampling.LANCZOS)
    out = Image.alpha_composite(img.convert("RGBA"), layer)
    if return_mask:  # pixels covered by routes/markers (for label placement)
        return out, np.asarray(layer.getchannel("A")) > 40
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hillshade", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--gpx-dir", required=True, type=Path)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--map-width-in", type=float, default=9.8, help="printed width of the map")
    a = ap.parse_args()

    Image.MAX_IMAGE_PIXELS = None
    img = Image.open(a.hillshade)
    meta = json.loads(Path(a.meta).read_text())
    if "dem_bounds" not in meta:
        raise SystemExit("meta has no dem_bounds; re-run maps_main.py to regenerate print artifacts")
    tracks = []
    for f in list_gpx(a.gpx_dir):
        xy = project(read_gpx(f), meta["dem_crs"], meta["dem_bounds"], img.size)
        inside = ((xy[:, 0] >= 0) & (xy[:, 0] < img.width) & (xy[:, 1] >= 0) & (xy[:, 1] < img.height)).mean()
        print(f"  {f.name}: {len(xy)} pts, {inside * 100:.1f}% inside map")
        tracks.append(xy)
    px_per_in = img.width / a.map_width_in
    out = draw_routes(img, tracks, px_per_in)
    out.save(a.out)
    print(f"Saved {a.out} ({img.width}x{img.height}, {px_per_in:.0f} px/in at {a.map_width_in} in wide)")


if __name__ == "__main__":
    main()

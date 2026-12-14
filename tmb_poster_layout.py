"""Compose the portrait poster: bordered hillshade map (water, routes, towns/peaks),
title, and a compact segment table with country flags.

The layout reserves vertical space for the title and table, then sizes the map
(keeping its aspect ratio) to fit what's left. The table is centered under the map.

Usage:
    python tmb_poster_layout.py --location "Mont Blanc TMB" --gpx-dir DIR \
        --title "Tour du Mont Blanc - Cerks 2026" [--size 11x14] [--metric] [--bridge 3:4]
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, JpegImagePlugin  # noqa: F401 (JPEG needed for PDF save)
from pyproj import Transformer

from tmb_map_features import draw_labels, draw_water, fetch, select_labels
from tmb_route_overlay import ORANGE, WHITE, draw_routes, get_font, project
from tmb_segment_stats import gain_m, haversine_km, list_gpx, read_gpx

INK = (28, 28, 28)
MUTED = (110, 110, 110)
RULE = (200, 200, 200)
SOURCE_COUNTRY = {"ign": "FR", "tinitaly": "IT", "swiss": "CH"}


# ------------------------------------------------------------------ data
def bridge(tracks: list[list], pairs: list[tuple[int, int]], step_km=0.02):
    """Append a straight interpolated connector from end of day a to start of day b."""
    for a, b in pairs:
        p0, p1 = tracks[a - 1][-1], tracks[b - 1][0]
        n = max(2, int(haversine_km([p0, p1]) / step_km))
        e0 = p0[2] if p0[2] is not None else p1[2]
        e1 = p1[2] if p1[2] is not None else e0
        extra = [(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t,
                  None if e0 is None else e0 + (e1 - e0) * t) for t in np.linspace(0, 1, n)[1:]]
        tracks[a - 1] = tracks[a - 1] + extra
        print(f"  bridged day {a} -> day {b}: +{haversine_km([p0, p1]):.2f} km")
    return tracks


def countries_along(track, cache: Path) -> list[str]:
    """Country sequence along a track from the DEM source map (IGN=FR, TINITALY=IT, swiss=CH)."""
    names = json.loads((cache / "dem_sources.json").read_text())["layers"]
    with rasterio.open(cache / "dem_source_map.tif") as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = tr.transform([p[0] for p in track], [p[1] for p in track])
        ids = np.array([v[0] for v in src.sample(zip(xs, ys))])
    seq = [SOURCE_COUNTRY.get(names[i], "?") if i >= 0 else "?" for i in ids]
    # run-length, ignore short runs (border blending / GPS wobble)
    runs, cur, n = [], seq[0], 0
    for c in seq + [None]:
        if c == cur:
            n += 1
            continue
        runs.append((cur, n)); cur, n = c, 1
    min_run = max(20, len(seq) * 0.03)
    out = []
    for c, n in runs:
        if n >= min_run and c != "?" and (not out or out[-1] != c):
            out.append(c)
    return out or ["?"]


# ------------------------------------------------------------------ flags
def draw_flag(d: ImageDraw.ImageDraw, x, y, h, code):
    """Flag of height h with top-left at (x, y). Returns width."""
    if code == "CH":
        w = h
        d.rectangle([x, y, x + w, y + h], fill=(218, 41, 28))
        a, b = h * 0.2, h * 0.8
        t0, t1 = h * 0.4, h * 0.6
        d.rectangle([x + t0, y + a, x + t1, y + b], fill=WHITE)
        d.rectangle([x + a, y + t0, x + b, y + t1], fill=WHITE)
        return w
    w = round(h * 1.5)
    cols = {"FR": [(0, 85, 164), WHITE, (239, 65, 53)],
            "IT": [(0, 146, 70), WHITE, (206, 43, 55)]}.get(code)
    if cols is None:
        return 0
    for k, c in enumerate(cols):
        d.rectangle([x + w * k / 3, y, x + w * (k + 1) / 3, y + h], fill=c)
    d.rectangle([x, y, x + w, y + h], outline=(150, 150, 150), width=1)
    return w


def draw_flags(d, x, ym, h, codes, arrow_font):
    for k, c in enumerate(codes):
        if k:  # hand-drawn arrow (UI fonts often lack U+2192)
            ax0, ax1, lw = x + h * 0.25, x + h * 0.95, max(2, round(h * 0.09))
            d.line([ax0, ym, ax1 - h * 0.1, ym], fill=MUTED, width=lw)
            d.polygon([(ax1, ym), (ax1 - h * 0.3, ym - h * 0.22), (ax1 - h * 0.3, ym + h * 0.22)], fill=MUTED)
            x = ax1 + h * 0.25
        x += draw_flag(d, x, ym - h / 2, h, c)
    return x


def fmt_dist(km, imperial):
    return f"{km * 0.621371:.1f} mi" if imperial else f"{km:.1f} km"


def fmt_vert(m, imperial):
    return f"{m * 3.28084:,.0f} ft" if imperial else f"{m:,.0f} m"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--location", default="Mont Blanc TMB")
    ap.add_argument("--base-dir", default="/Volumes/sandisk1")
    ap.add_argument("--gpx-dir", required=True, type=Path)
    ap.add_argument("--title", default="Tour du Mont Blanc - Cerks 2026")
    ap.add_argument("--size", default="11x14", help="WxH inches, portrait")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="uniform scale vs. the inch-based layout (5x7 from 8x10: 0.7)")
    ap.add_argument("--margin-in", type=float, default=0.6)
    ap.add_argument("--metric", action="store_true", help="km / m instead of mi / ft")
    ap.add_argument("--bridge", nargs="*", default=["3:4"],
                    help="connect end of day A to start of day B, e.g. 3:4")
    ap.add_argument("--table-cols", type=int, default=1, help="side-by-side table blocks")
    ap.add_argument("--row-in", type=float, default=0.205, help="table row height, inches")
    ap.add_argument("--logo", default="/Users/ryankuhn/Desktop/final_map_prints/GradientBounds-transparent.png",
                    help="logo PNG for the bottom-right corner ('' to omit)")
    ap.add_argument("--logo-width-in", type=float, default=0.75)
    ap.add_argument("--marker-offset", nargs="*", default=["4:0.24,-0.06", "7:0.08,-0.30", "8:0.16,-0.05"],
                    help="nudge day markers, N:dx,dy in print inches (+x right, +y down)")
    ap.add_argument("--marker-offset-ref-in", type=float, default=5.47,
                    help="map width (in) the marker offsets were tuned at")
    ap.add_argument("--contrast", type=float, default=1.2, help="relief contrast (1.0 = as rendered)")
    ap.add_argument("--no-water", action="store_true")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--hillshade", help="override hillshade PNG")
    a = ap.parse_args()
    imperial = not a.metric

    Image.MAX_IMAGE_PIXELS = None
    from gb_paths import maps_root, outputs_dir
    cache = maps_root(a.base_dir) / a.location
    meta = json.loads((cache / f"{a.location}_print_meta.json").read_text())
    if a.hillshade:
        hs = Image.open(a.hillshade).convert("RGBA")
    else:
        pkls = sorted(cache.glob(f"{a.location}_hillshade_*.pkl"))
        if pkls:  # full-res; the _print_ PNG is downscaled to fit the shadow canvas
            hs = pickle.loads(pkls[0].read_bytes())
            hs = (hs if isinstance(hs, Image.Image) else Image.fromarray(hs)).convert("RGBA")
        else:
            hs = Image.open(cache / f"{a.location}_print_hillshade.png").convert("RGBA")

    # ---- segments ------------------------------------------------------------
    files = list_gpx(a.gpx_dir)
    tracks = [read_gpx(f) for f in files]
    pairs = [tuple(int(v) for v in b.split(":")) for b in a.bridge]
    tracks = bridge(tracks, pairs)
    segs = []
    for i, t in enumerate(tracks):
        ele = np.array([p[2] if p[2] is not None else np.nan for p in t], dtype=float)
        segs.append(dict(index=i + 1, name=f"Day {i + 1}", file=str(files[i]),
                         distance_km=round(haversine_km(t), 2), gain_m=round(gain_m(ele)),
                         countries=countries_along(t, cache)))
        print(f"  {segs[-1]['name']}: {segs[-1]['distance_km']} km, {segs[-1]['gain_m']} m, "
              f"{' -> '.join(segs[-1]['countries'])}")

    # ---- page geometry -------------------------------------------------------
    W_in, H_in = (float(v) for v in a.size.lower().split("x"))
    # --scale: shrink a reference layout uniformly. Lay out on a (size / scale) page using
    # the same inch-based settings, at dpi * scale, so the output is exactly `size` at
    # `--dpi`, and every element (map, type, margins, table) scales together.
    # e.g. --size 5x7 --scale 0.7 == the 8x10 shrunk to 70%, sides trimmed 8*0.7 -> 5 in.
    W_in, H_in = W_in / a.scale, H_in / a.scale
    dpi = a.dpi * a.scale
    W, H = round(W_in * dpi), round(H_in * dpi)
    M = round(a.margin_in * dpi)
    inch = lambda v: round(v * dpi)
    cols = max(1, a.table_cols)
    per_col = -(-len(segs) // cols)                  # ceil
    blocks = [segs[k * per_col:(k + 1) * per_col] for k in range(cols)]
    n_rows = per_col + 2                              # header + days + total (last block)
    border = max(3, inch(0.014))
    gap_map_title, title_px, gap_title_table = inch(0.16), inch(0.22), inch(0.14)
    row_h = inch(a.row_in)
    # table column widths (inches -> px); a block = swatch | name+flags | distance | vert
    sw_w, gap_sw, name_w, dist_w, vert_w = inch(0.42), inch(0.08), inch(1.05), inch(0.70), inch(0.80)
    block_w = sw_w + gap_sw + name_w + dist_w + vert_w
    block_gap = inch(0.35)
    tw = cols * block_w + (cols - 1) * block_gap
    logo_w = inch(a.logo_width_in) if a.logo and Path(a.logo).exists() else 0
    # Reserve a strip for the logo below the table only if it can't sit beside it.
    # Logo placement: beside a centered table if it fits; otherwise left-align the
    # table to the margin so the logo fits to its right; only as a last resort
    # reserve a strip below the table.
    logo_reserve = 0
    table_left = (W - tw) // 2
    if logo_w and (W - tw) / 2 < logo_w + inch(0.1) + M:
        if W - 2 * M - tw >= logo_w + inch(0.1):
            table_left = M
        else:
            with Image.open(a.logo) as _lg:
                logo_reserve = round(_lg.height * logo_w / _lg.width) + inch(0.08)
    reserved = gap_map_title + title_px + gap_title_table + n_rows * row_h + logo_reserve
    avail_h = H - 2 * M - reserved - 2 * border
    avail_w = W - 2 * M - 2 * border
    aspect = hs.width / hs.height
    map_w = min(avail_w, int(avail_h * aspect))
    map_h = int(map_w / aspect)
    map_x, map_y = (W - map_w) // 2, M + border
    src_ppi = hs.width / (map_w / dpi)
    print(f"Poster {W_in:g}x{H_in:g} in -> map {map_w / dpi:.2f} x {map_h / dpi:.2f} in "
          f"(source {hs.width}x{hs.height}, {src_ppi:.0f} px/in)")

    # ---- map layers (source resolution) ---------------------------------------
    to_px = lambda ll: project([(p[0], p[1]) for p in ll], meta["dem_crs"], meta["dem_bounds"], hs.size)
    bbox = json.loads((cache / "dem_sources.json").read_text())["bbox"]
    pts, water = (None, None) if (a.no_water and a.no_labels) else fetch(bbox, cache / "osm")
    img = hs
    if a.contrast != 1.0:  # stretch tones around mid-gray
        from PIL import ImageEnhance
        img = ImageEnhance.Contrast(img.convert("RGB")).enhance(a.contrast).convert("RGBA")
    if not a.no_water:
        img = draw_water(img, water, to_px, src_ppi)
    xy_tracks = [project(t, meta["dem_crs"], meta["dem_bounds"], hs.size) for t in tracks]
    # nudges are tuned for a 5.47 in wide map (8x10); scale with the printed map size
    k_off = (map_w / dpi) / a.marker_offset_ref_in
    offsets = {int(k): (float(v.split(",")[0]) * k_off, float(v.split(",")[1]) * k_off)
               for k, v in (m.split(":") for m in a.marker_offset)}
    img, occ = draw_routes(img, xy_tracks, px_per_in=src_ppi, return_mask=True, marker_offsets=offsets)
    if not a.no_labels:
        route_ll = np.array([(p[0], p[1]) for t in tracks for p in t])
        labels = select_labels(pts, route_ll)
        img = draw_labels(img, labels, to_px, src_ppi, get_font, occupied=occ, imperial=imperial)
    img.save(cache / "tmb_hillshade_routes.png")
    map_img = img.resize((map_w, map_h), Image.Resampling.LANCZOS)

    poster = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(poster)
    d.rectangle([map_x - border, map_y - border, map_x + map_w + border - 1, map_y + map_h + border - 1],
                fill=(0, 0, 0))
    poster.paste(map_img.convert("RGB"), (map_x, map_y))

    # ---- title -----------------------------------------------------------------
    left, right = map_x - border, map_x + map_w + border
    y = map_y + map_h + border + gap_map_title
    size = title_px
    tfont = get_font("demi", size)
    while d.textlength(a.title, font=tfont) > (right - left) and size > 20:
        size -= 4
        tfont = get_font("demi", size)
    d.text(((left + right) / 2, y + title_px / 2), a.title, fill=INK, font=tfont, anchor="mm")
    y += title_px + gap_title_table

    # ---- table: `cols` side-by-side blocks, each Name | Distance | Vert -----------------
    hfont = get_font("demi", int(row_h * 0.44))
    bfont = get_font("regular", int(row_h * 0.52))
    tbfont = get_font("demi", int(row_h * 0.52))
    nfont = get_font("bold", int(row_h * 0.44))
    afont = get_font("medium", int(row_h * 0.42))
    rule_w = max(2, inch(0.006))
    flag_h = int(row_h * 0.42)
    row_mid = lambda r: y + r * row_h + row_h / 2
    lw, bw, R = max(3, inch(0.028)), max(1, inch(0.008)), inch(0.085)
    tl = table_left
    tr_ = tl + tw

    for bi, block in enumerate(blocks):
        bl = tl + bi * (block_w + block_gap)
        br = bl + block_w
        col_name = bl + sw_w + gap_sw
        col_dist_r = col_name + name_w + dist_w
        col_vert_r = br
        ym = row_mid(0)
        d.text((col_name, ym), "Name", fill=MUTED, font=hfont, anchor="lm")
        d.text((col_dist_r, ym), "Distance", fill=MUTED, font=hfont, anchor="rm")
        d.text((col_vert_r, ym), "Vert", fill=MUTED, font=hfont, anchor="rm")
        d.line([bl, y + row_h, br, y + row_h], fill=INK, width=rule_w)
        for j, s in enumerate(block):
            i = s["index"] - 1
            r = j + 1
            ym = row_mid(r)
            orange_seg = i % 2 == 0
            x0, x1 = bl + inch(0.01), bl + sw_w - inch(0.01)
            if orange_seg:
                d.line([x0, ym, x1, ym], fill=ORANGE, width=lw)
            else:
                d.line([x0, ym, x1, ym], fill=ORANGE, width=lw + 2 * bw)
                d.line([x0 + bw, ym, x1 - bw, ym], fill=WHITE, width=lw)
            cx = (x0 + x1) / 2
            fill, txt = (WHITE, ORANGE) if orange_seg else (ORANGE, WHITE)
            d.ellipse([cx - R, ym - R, cx + R, ym + R], fill=fill, outline=ORANGE, width=max(2, inch(0.01)))
            d.text((cx, ym), str(i + 1), fill=txt, font=nfont, anchor="mm")
            d.text((col_name, ym), s["name"], fill=INK, font=bfont, anchor="lm")
            fx = col_name + d.textlength("Day 0", font=bfont) + inch(0.08)
            draw_flags(d, fx, ym, flag_h, s["countries"], afont)
            d.text((col_dist_r, ym), fmt_dist(s["distance_km"], imperial), fill=INK, font=bfont, anchor="rm")
            d.text((col_vert_r, ym), fmt_vert(s["gain_m"], imperial), fill=INK, font=bfont, anchor="rm")
            if j < len(block) - 1:
                d.line([bl, y + (r + 1) * row_h, br, y + (r + 1) * row_h], fill=RULE, width=1)
        if bi == len(blocks) - 1:  # total row closes the last block
            r = len(block) + 1
            d.line([bl, y + r * row_h, br, y + r * row_h], fill=INK, width=rule_w)
            ym = row_mid(r)
            d.text((col_name, ym), "Total", fill=INK, font=tbfont, anchor="lm")
            d.text((col_dist_r, ym), fmt_dist(sum(s["distance_km"] for s in segs), imperial),
                   fill=INK, font=tbfont, anchor="rm")
            d.text((col_vert_r, ym), fmt_vert(sum(s["gain_m"] for s in segs), imperial),
                   fill=INK, font=tbfont, anchor="rm")
    assert y + n_rows * row_h <= H - M + 2, "layout overflow"

    # ---- logo, bottom-right inside the margin (as in print_layout_editor) ---------
    if a.logo and Path(a.logo).exists():
        logo = Image.open(a.logo).convert("RGBA")
        lw_px = inch(a.logo_width_in)
        logo = logo.resize((lw_px, max(1, round(logo.height * lw_px / logo.width))), Image.Resampling.LANCZOS)
        lx, ly = W - M - logo.width, H - M - logo.height
        if lx < tr_ + inch(0.1) and ly < y + n_rows * row_h:
            print("  warning: logo overlaps table")
        poster.paste(logo, (lx, ly), logo)
    elif a.logo:
        print(f"  warning: logo not found: {a.logo}")

    tag = a.size.lower()
    out_dir = outputs_dir(cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"print_{a.location}_{tag}.png"
    poster.save(out_png, dpi=(a.dpi, a.dpi))
    poster.save(out_png.with_suffix(".pdf"), resolution=a.dpi)
    (cache / "tmb_segments.json").write_text(json.dumps(segs, indent=2))
    print(f"Saved {out_png} (+ .pdf)")


if __name__ == "__main__":
    main()

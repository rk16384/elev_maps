"""
Multi-size print layout tool.

Runs after drop_shadow_editor.py. Takes the latest shadow_*.png for a mountain
and reframes it into multiple landscape print sizes (6x4, 7x5, 10x8, 14x11,
18x12) at 300 DPI. For each size the mountain (with its drop shadow) is scaled
to maximally fill the area above a reserved title band, inside a small margin,
then a two-line title/subtitle is drawn in the band and a logo is composited in
the lower-right corner.

Settings precedence (deep-merged per size):
    print_layout_defaults.json  <-  mesh_settings.json["print_layouts"]

Usage:
    # Titles passed once are saved to mesh_settings.json["print_titles"] and reused.
    # --gpx uses gpx_shadow_*.png -> gpx_print_<name>_<size>.png with its own titles.

    # Interactive editor (tune fonts / placement / logo per size):
    python print_layout_editor.py <name> --title "Mount Baker" \
        --elevation "Elevation - 10,786 ft"

    # Headless batch render of every size using stored/default settings:
    python print_layout_editor.py <name> --auto-accept --title "Mount Baker" \
        --elevation "Elevation - 10,786 ft" [--sizes 10x8,14x11]

    # Export at up to 600 DPI (2x default) for sharper prints without huge files:
    python print_layout_editor.py <name> --auto-accept --max-resolution \
        --title "Mount Baker" --elevation "Elevation - 10,786 ft"

Editor controls:
    - Focus buttons / 'f': cycle the active element (Title / Subtitle / Logo)
    - "Size" slider: title pt, subtitle pt, or logo width % (of active element)
    - "Offset X/Y" sliders + arrow keys: nudge the active element
    - "Band height" slider: vertical room reserved for the title block
    - '[' / ']': previous / next print size
    - 's' or Enter: save the current size's settings into mesh_settings.json
    - 'a': save every size's settings + render outputs/print_<name>_<size>.png for all sizes
    - 'q': quit

The interactive editor previews layout using a downscaled shadow composite; press
'a' (or use --auto-accept) to render final prints from the full-resolution shadow.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Reuse font resolution from the existing title tool so we don't duplicate the
# system-font lookup logic.
from add_mountain_titles import resolve_system_font_path

# Standard OpenType weight values (axis 100..900) for reference / UI snapping.
WEIGHT_NAMES = {
    100: "Thin",
    200: "ExtraLight",
    300: "Light",
    400: "Regular",
    500: "Medium",
    600: "SemiBold",
    700: "Bold",
    800: "ExtraBold",
    900: "Black",
}

# Cache resolved font files + variable-axis lookups keyed by family.
_FONT_PATH_CACHE: dict[str, Path] = {}
_FONT_AXES_CACHE: dict[str, list | None] = {}


def _weight_label(weight: float) -> str:
    """'600' -> 'w600 SemiBold' for editor readouts."""
    w = int(round(weight))
    name = WEIGHT_NAMES.get(w)
    return f"w{w} {name}" if name else f"w{w}"


def _font_path(family: str) -> Path:
    if family not in _FONT_PATH_CACHE:
        _FONT_PATH_CACHE[family] = resolve_system_font_path(family)
    return _FONT_PATH_CACHE[family]


def load_weighted_font(family: str, size: int, weight: float) -> "ImageFont.FreeTypeFont":
    """Load ``family`` at ``size`` and apply ``weight`` via the variable-font
    Weight axis when available (true font weight, not a faux-bold offset).

    Falls back gracefully to the default instance if the font has no weight
    axis or the Pillow/FreeType build can't set variations.
    """
    path = _font_path(family)
    font = ImageFont.truetype(str(path), size=int(size))

    if family not in _FONT_AXES_CACHE:
        try:
            _FONT_AXES_CACHE[family] = font.get_variation_axes()
        except Exception:
            _FONT_AXES_CACHE[family] = None
    axes = _FONT_AXES_CACHE[family]
    if not axes:
        return font

    coords = []
    applied = False
    for axis in axes:
        name = axis.get("name", b"")
        name = name.decode("utf-8", "ignore") if isinstance(name, bytes) else str(name)
        if name.lower() == "weight":
            lo = axis.get("minimum", 100)
            hi = axis.get("maximum", 900)
            coords.append(max(lo, min(hi, float(weight))))
            applied = True
        else:
            coords.append(axis.get("default", 0))
    if applied:
        try:
            font.set_variation_by_axes(coords)
        except Exception:
            pass
    return font


from gb_paths import mountains_root, outputs_dir, print_filename

BASE_DIR = mountains_root()
DEFAULTS_PATH = Path(__file__).resolve().parent / "print_layout_defaults.json"
WHITE_THRESHOLD = 250
# Interactive editor loads the shadow composite downscaled to this longest side.
PREVIEW_SOURCE_MAX = 1200
# Final on-screen preview of the composed print sheet.
PREVIEW_MAX = 680
# Upper bound for --max-resolution (raises DPI up to this, not beyond).
MAX_EXPORT_DPI = 600


def allow_large_images() -> None:
    """Trust local shadow renders — disable Pillow's decompression bomb guard."""
    Image.MAX_IMAGE_PIXELS = None


def load_rgb_image(path: Path, *, max_dimension: int | None = None) -> Image.Image:
    """Load an RGB image, optionally downscaling so longest side <= max_dimension."""
    allow_large_images()
    img = Image.open(path).convert("RGB")
    if max_dimension is not None and max_dimension > 0:
        w, h = img.size
        scale = min(max_dimension / max(w, h), 1.0)
        if scale < 1.0:
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS,
            )
    return img


# Order in which sizes are presented / stepped through in the editor.
SIZE_ORDER = ["6x4", "7x5", "10x8", "14x11", "18x12"]

# Fields that are stored per-size in mesh_settings.json["print_layouts"]["sizes"].
PER_SIZE_FIELDS = [
    "width_in",
    "height_in",
    "title_pt",
    "subtitle_pt",
    "line_spacing_pt",
    "band_in",
    "margin_in",
    "font_family",
    "title_color",
    "subtitle_color",
    "title_weight",
    "subtitle_weight",
    "logo_path",
    "logo_width_pct",
    "logo_margin_in",
    "title_dx",
    "title_dy",
    "subtitle_dx",
    "subtitle_dy",
    "logo_dx",
    "logo_dy",
    "mountain_scale_pct",
    "mountain_dx",
    "mountain_dy",
    "content_scale",
    "dpi",
    "title_position",
]


# ---------------------------------------------------------------------------
# Settings load / merge / save
# ---------------------------------------------------------------------------
def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def load_defaults() -> dict[str, Any]:
    data = load_json(DEFAULTS_PATH)
    if not data:
        raise FileNotFoundError(
            f"print_layout_defaults.json not found or invalid: {DEFAULTS_PATH}"
        )
    return data


def size_keys(defaults: dict[str, Any]) -> list[str]:
    keys = list(defaults.get("sizes", {}).keys())
    ordered = [k for k in SIZE_ORDER if k in keys]
    ordered += [k for k in keys if k not in ordered]
    return ordered


def resolve_config(
    defaults: dict[str, Any],
    mesh_settings: dict[str, Any],
    size_key: str,
) -> dict[str, Any]:
    """Deep-merge defaults <- mesh_settings overrides for one print size.

    Top-level scalar keys form the base, overlaid by the size-specific entry,
    overlaid by the per-mountain overrides in mesh_settings["print_layouts"].
    """
    cfg: dict[str, Any] = {}

    # Base: top-level scalar defaults (exclude the nested "sizes" map).
    for key, value in defaults.items():
        if key == "sizes":
            continue
        cfg[key] = value

    # Size-specific defaults.
    cfg.update(defaults.get("sizes", {}).get(size_key, {}))

    # Per-mountain overrides.
    overrides = mesh_settings.get("print_layouts", {})
    if isinstance(overrides, dict):
        for key, value in overrides.items():
            if key == "sizes":
                continue
            cfg[key] = value
        size_override = overrides.get("sizes", {}).get(size_key, {})
        if isinstance(size_override, dict):
            cfg.update(size_override)

    return cfg


def save_size_config(
    settings_path: Path,
    size_key: str,
    cfg: dict[str, Any],
) -> None:
    """Persist the editable subset of ``cfg`` into mesh_settings.json without
    clobbering unrelated keys."""
    mesh_settings = load_json(settings_path)
    print_layouts = mesh_settings.get("print_layouts")
    if not isinstance(print_layouts, dict):
        print_layouts = {}
    sizes = print_layouts.get("sizes")
    if not isinstance(sizes, dict):
        sizes = {}

    stored = {}
    for field in PER_SIZE_FIELDS:
        if field in cfg:
            stored[field] = cfg[field]
    sizes[size_key] = stored
    print_layouts["sizes"] = sizes
    mesh_settings["print_layouts"] = print_layouts

    with settings_path.open("w", encoding="utf-8") as handle:
        json.dump(mesh_settings, handle, indent=2)
        handle.write("\n")


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def non_white_bbox_np(img: Image.Image, threshold: int = WHITE_THRESHOLD):
    """Fast bounding box of non-white content using numpy.

    Returns (left, top, right, bottom) with right/bottom exclusive, or None.
    """
    arr = np.asarray(img.convert("RGB"))
    # A pixel is "content" if any channel is darker than the white threshold.
    non_white = np.any(arr < threshold, axis=2)
    rows = np.any(non_white, axis=1)
    cols = np.any(non_white, axis=0)
    if not rows.any() or not cols.any():
        return None
    row_idx = np.where(rows)[0]
    col_idx = np.where(cols)[0]
    top, bottom = int(row_idx[0]), int(row_idx[-1])
    left, right = int(col_idx[0]), int(col_idx[-1])
    return (left, top, right + 1, bottom + 1)


def pt_to_px(pt: float, dpi: int) -> int:
    return max(1, int(round(float(pt) * dpi / 72.0)))


def in_to_px(inches: float, dpi: int) -> int:
    return max(0, int(round(float(inches) * dpi)))


def as_rgb(value: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            return (int(value[0]), int(value[1]), int(value[2]))
        except Exception:
            return default
    return default

# Pixel nudges stored in mesh_settings are in canvas pixels at cfg["dpi"].
_PIXEL_OFFSET_KEYS = (
    "mountain_dx",
    "mountain_dy",
    "title_dx",
    "title_dy",
    "subtitle_dx",
    "subtitle_dy",
    "logo_dx",
    "logo_dy",
)


def compute_composite_scale(
    placement: dict[str, Any],
    cfg: dict[str, Any],
    dpi: int,
) -> float:
    """Return the LANCZOS resize factor applied to the shadow composite."""
    margin_px = in_to_px(cfg.get("margin_in", 0.125), dpi)
    band_px = in_to_px(cfg.get("band_in", 1.0), dpi)
    title_position = str(cfg.get("title_position", "bottom")).lower()
    width_px = in_to_px(cfg["width_in"], dpi)
    height_px = in_to_px(cfg["height_in"], dpi)

    area_left = margin_px
    area_right = width_px - margin_px
    if title_position == "top":
        area_top = margin_px + band_px
        area_bottom = height_px - margin_px
    else:
        area_top = margin_px
        area_bottom = height_px - margin_px - band_px

    avail_w = max(1, area_right - area_left)
    avail_h = max(1, area_bottom - area_top)

    comp = placement["comp"]
    comp_w, comp_h = comp.size
    layout_bbox = non_white_bbox_np(comp)
    if layout_bbox is not None:
        l, t, r, b = layout_bbox
        layout_w, layout_h = max(1, r - l), max(1, b - t)
    else:
        layout_w, layout_h = comp_w, comp_h

    base_scale = min(avail_w / layout_w, avail_h / layout_h)
    content_scale = float(cfg.get("content_scale", 1.0))
    return base_scale * content_scale * float(cfg.get("mountain_scale_pct", 100)) / 100.0


def export_dpi_for_max_resolution(
    placement: dict[str, Any],
    cfg: dict[str, Any],
    *,
    max_dpi: int = MAX_EXPORT_DPI,
) -> int:
    """Raise DPI when the layout would downsample the shadow, capped at ``max_dpi``.

    Layout margins and type are in inches/points, so they scale with DPI. Smaller
    print sizes benefit more from a boost than larger ones, but export never
    exceeds ``max_dpi`` (default 600).
    """
    base_dpi = int(cfg.get("dpi", 300))
    scale = compute_composite_scale(placement, cfg, base_dpi)
    if scale >= 1.0:
        return base_dpi
    boosted = max(base_dpi, int(math.ceil(base_dpi / scale)))
    return min(boosted, int(max_dpi))


def cfg_at_dpi(cfg: dict[str, Any], dpi: int) -> dict[str, Any]:
    """Copy cfg with a new DPI and scale pixel nudge fields from the stored DPI."""
    base_dpi = int(cfg.get("dpi", 300))
    out = dict(cfg)
    out["dpi"] = int(dpi)
    if int(dpi) == base_dpi:
        return out
    ratio = float(dpi) / float(base_dpi)
    for key in _PIXEL_OFFSET_KEYS:
        if key in out:
            out[key] = int(round(float(out[key]) * ratio))
    return out


def compose_and_save_print(
    out_path: Path,
    placement: dict[str, Any],
    cfg: dict[str, Any],
    title: str,
    subtitle: str,
    logo_img: Image.Image | None,
    *,
    max_resolution: bool = False,
) -> tuple[Image.Image, int]:
    """Compose one print file; optionally boost DPI up to MAX_EXPORT_DPI."""
    export_dpi = export_dpi_for_max_resolution(placement, cfg) if max_resolution else int(
        cfg.get("dpi", 300)
    )
    render_cfg = cfg_at_dpi(cfg, export_dpi)
    result = compose_print(placement, render_cfg, title, subtitle, logo_img)
    dpi = int(render_cfg.get("dpi", 300))
    result.save(out_path, dpi=(dpi, dpi))
    return result, dpi


# ---------------------------------------------------------------------------
# Core layout
# ---------------------------------------------------------------------------
def compose_print(
    placement: dict[str, Any],
    cfg: dict[str, Any],
    title: str,
    subtitle: str,
    logo_img: Image.Image | None,
) -> Image.Image:
    """Build one final print image from a mountain ``placement``.

    ``placement`` (see ``build_placement``) holds the full shadow composite
    plus the mountain object's center/size within that image, so the mountain
    (not the mountain+shadow) is what gets centered.
    
    Supports ``title_position`` config key: "top" or "bottom" (default: "bottom").
    """
    dpi = int(cfg.get("dpi", 300))
    width_px = in_to_px(cfg["width_in"], dpi)
    height_px = in_to_px(cfg["height_in"], dpi)
    margin_px = in_to_px(cfg.get("margin_in", 0.125), dpi)
    band_px = in_to_px(cfg.get("band_in", 1.0), dpi)
    title_position = str(cfg.get("title_position", "bottom")).lower()
    if isinstance(subtitle, (list, tuple)):
        # GPX stats block is taller than one subtitle line: grow the band to fit.
        needed = stats_block_height_px(cfg, title, list(subtitle), dpi) + in_to_px(0.2, dpi)
        band_px = max(band_px, int(round(needed)))

    canvas = Image.new("RGB", (width_px, height_px), "white")

    # Calculate map area and title band position based on title_position
    area_left = margin_px
    area_right = width_px - margin_px
    
    if title_position == "top":
        # Title band at top: band is below top margin, map area is below band
        band_top_y = margin_px
        band_bottom_y = margin_px + band_px
        area_top = band_bottom_y
        area_bottom = height_px - margin_px
    else:
        # Title band at bottom (default): map area is above band
        area_top = margin_px
        band_top_y = height_px - margin_px - band_px
        band_bottom_y = height_px - margin_px
        area_bottom = band_top_y

    avail_w = max(1, area_right - area_left)
    avail_h = max(1, area_bottom - area_top)

    comp = placement["comp"]
    comp_w, comp_h = comp.size

    # Fit on the solid mountain+shadow extent, not the whole canvas. The canvas
    # carries wide blur padding so the shadow tail can fade out completely;
    # fitting that padding would shrink the mountain. The faint tail beyond this
    # bbox is allowed to run into the margins or off the page.
    layout_bbox = non_white_bbox_np(comp)
    if layout_bbox is not None:
        l, t, r, b = layout_bbox
        layout_w, layout_h = max(1, r - l), max(1, b - t)
    else:
        layout_w, layout_h = comp_w, comp_h

    base_scale = min(avail_w / layout_w, avail_h / layout_h)
    content_scale = float(cfg.get("content_scale", 1.0))
    scale = base_scale * content_scale * float(cfg.get("mountain_scale_pct", 100)) / 100.0

    target_cx = area_left + avail_w / 2.0 + float(cfg.get("mountain_dx", 0))
    target_cy = area_top + avail_h / 2.0 + float(cfg.get("mountain_dy", 0))
    m_cx = float(placement["m_cx"])
    m_cy = float(placement["m_cy"])

    new_w = max(1, int(round(comp_w * scale)))
    new_h = max(1, int(round(comp_h * scale)))
    scaled = comp.resize((new_w, new_h), Image.Resampling.LANCZOS)

    mountain_cx = m_cx * scale
    mountain_cy = m_cy * scale
    paste_x = int(round(target_cx - mountain_cx))
    paste_y = int(round(target_cy - mountain_cy))
    canvas.paste(scaled, (paste_x, paste_y))

    # Title block, centered within the band.
    _draw_title_block(
        canvas,
        cfg,
        title,
        subtitle,
        band_top=band_top_y,
        band_bottom=band_bottom_y,
        dpi=dpi,
    )

    # Logo position depends on title position
    if logo_img is not None:
        _composite_logo(canvas, cfg, logo_img, dpi=dpi, title_position=title_position)

    return canvas


def _draw_title_block(
    canvas: Image.Image,
    cfg: dict[str, Any],
    title: str,
    subtitle: str,
    *,
    band_top: int,
    band_bottom: int,
    dpi: int,
) -> None:
    width_px = canvas.size[0]
    family = str(cfg.get("font_family", "Montserrat"))
    title_px = pt_to_px(cfg.get("title_pt", 30), dpi)
    subtitle_px = pt_to_px(cfg.get("subtitle_pt", 18), dpi)
    line_spacing_px = pt_to_px(cfg.get("line_spacing_pt", 12), dpi)

    title_color = as_rgb(cfg.get("title_color"), (20, 20, 20))
    subtitle_color = as_rgb(cfg.get("subtitle_color"), (130, 130, 130))
    title_weight = float(cfg.get("title_weight", 600))
    subtitle_weight = float(cfg.get("subtitle_weight", 500))

    title_dx = int(cfg.get("title_dx", 0))
    title_dy = int(cfg.get("title_dy", 0))
    subtitle_dx = int(cfg.get("subtitle_dx", 0))
    subtitle_dy = int(cfg.get("subtitle_dy", 0))

    title_font = load_weighted_font(family, title_px, title_weight)
    subtitle_font = load_weighted_font(family, subtitle_px, subtitle_weight)
    draw = ImageDraw.Draw(canvas)

    if isinstance(subtitle, (list, tuple)):
        _draw_title_with_stats(
            draw, cfg, title, list(subtitle), width_px=width_px,
            band_top=band_top, band_bottom=band_bottom, dpi=dpi,
        )
        return

    tbox = draw.textbbox((0, 0), title, font=title_font)
    sbox = draw.textbbox((0, 0), subtitle, font=subtitle_font)
    title_w = tbox[2] - tbox[0]
    title_h = tbox[3] - tbox[1]
    subtitle_w = sbox[2] - sbox[0]

    # Relative vertical layout (mirrors add_mountain_titles).
    line2_rel_y = title_h + line_spacing_px
    min_rel_top = min(tbox[1], line2_rel_y + sbox[1])
    max_rel_bottom = max(tbox[3], line2_rel_y + sbox[3])
    block_h = max_rel_bottom - min_rel_top

    band_center = (band_top + band_bottom) / 2.0
    block_top = band_center - block_h / 2.0

    base_title_y = int(round(block_top - min_rel_top))
    base_title_x = (width_px - title_w) // 2 - tbox[0]
    base_subtitle_y = base_title_y + line2_rel_y
    base_subtitle_x = (width_px - subtitle_w) // 2 - sbox[0]

    title_x = base_title_x + title_dx
    title_y = base_title_y + title_dy
    subtitle_x = base_subtitle_x + subtitle_dx
    subtitle_y = base_subtitle_y + subtitle_dy

    draw.text((title_x, title_y), title, fill=title_color, font=title_font)
    draw.text((subtitle_x, subtitle_y), subtitle, fill=subtitle_color, font=subtitle_font)


# ---------------------------------------------------------------------------
# GPX stats block ("Distance: x mi" lines aligned at the colon)
# ---------------------------------------------------------------------------
STATS_SCALE_DEFAULT = 0.75  # stats font = subtitle_pt * stats_scale
STATS_LINE_PITCH = 1.45  # baseline-to-baseline, in multiples of stats font px


def build_stats_lines(stats: dict[str, Any] | None) -> list[str] | None:
    """Turn stored gpx stats into display lines; None if no stats are set."""
    if not isinstance(stats, dict):
        return None
    lines = []
    if stats.get("distance"):
        lines.append(f"Distance: {stats['distance']} mi")
    if stats.get("vertical"):
        lines.append(f"Vertical: {stats['vertical']} ft")
    if stats.get("summit"):
        lines.append(f"Summit Elevation: {stats['summit']} ft")
    return lines or None


STATS_LAYOUTS = ("aligned", "centered", "inline")
STATS_INLINE_SEP = "  ·  "


def stats_layout_mode(cfg: dict[str, Any]) -> str:
    mode = str(cfg.get("stats_layout", "inline")).lower()
    return mode if mode in STATS_LAYOUTS else "inline"


def _stats_layout(cfg: dict[str, Any], title: str, lines: list[str], dpi: int) -> dict[str, Any]:
    """Fonts + metrics for a title followed by stats lines.

    Modes (cfg["stats_layout"]): "aligned" (colon column), "centered" (each line
    centered), "inline" (all stats joined on one centered line).
    """
    if stats_layout_mode(cfg) == "inline":
        lines = [STATS_INLINE_SEP.join(lines)]
    family = str(cfg.get("font_family", "Montserrat"))
    title_font = load_weighted_font(
        family, pt_to_px(cfg.get("title_pt", 30), dpi), float(cfg.get("title_weight", 600))
    )
    stats_pt = float(cfg.get("subtitle_pt", 18)) * float(cfg.get("stats_scale", STATS_SCALE_DEFAULT))
    stats_px = pt_to_px(stats_pt, dpi)
    stats_font = load_weighted_font(family, stats_px, float(cfg.get("subtitle_weight", 500)))
    line_spacing_px = pt_to_px(cfg.get("line_spacing_pt", 12), dpi)

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    tbox = probe.textbbox((0, 0), title, font=title_font)
    title_h = tbox[3] - tbox[1]
    cap_h = -probe.textbbox((0, 0), "D", font=stats_font, anchor="ls")[1]
    pitch = stats_px * STATS_LINE_PITCH

    labels, values = [], []
    for line in lines:
        label, _, value = line.partition(":")
        labels.append(label + ":")
        values.append(value.strip())
    label_w = max(probe.textlength(t, font=stats_font) for t in labels)
    value_w = max(probe.textlength(t, font=stats_font) for t in values)
    gap = probe.textlength(" ", font=stats_font)

    block_h = title_h + line_spacing_px + cap_h + (len(lines) - 1) * pitch
    return {
        "title_font": title_font, "stats_font": stats_font, "tbox": tbox,
        "title_h": title_h, "cap_h": cap_h, "pitch": pitch,
        "line_spacing_px": line_spacing_px, "labels": labels, "values": values,
        "label_w": label_w, "value_w": value_w, "gap": gap, "block_h": block_h,
        "lines": lines,
    }


def stats_block_height_px(cfg: dict[str, Any], title: str, lines: list[str], dpi: int) -> float:
    return _stats_layout(cfg, title, lines, dpi)["block_h"]


def _draw_title_with_stats(
    draw: ImageDraw.ImageDraw,
    cfg: dict[str, Any],
    title: str,
    lines: list[str],
    *,
    width_px: int,
    band_top: int,
    band_bottom: int,
    dpi: int,
) -> None:
    L = _stats_layout(cfg, title, lines, dpi)
    title_color = as_rgb(cfg.get("title_color"), (20, 20, 20))
    stats_color = as_rgb(cfg.get("subtitle_color"), (130, 130, 130))

    block_top = (band_top + band_bottom) / 2.0 - L["block_h"] / 2.0
    tbox = L["tbox"]
    title_x = (width_px - (tbox[2] - tbox[0])) // 2 - tbox[0] + int(cfg.get("title_dx", 0))
    title_y = int(round(block_top - tbox[1])) + int(cfg.get("title_dy", 0))
    draw.text((title_x, title_y), title, fill=title_color, font=L["title_font"])

    mode = stats_layout_mode(cfg)
    if mode in ("centered", "inline"):
        # Each line centered on the page (inline = one joined line).
        cx = width_px / 2.0 + int(cfg.get("subtitle_dx", 0))
        baseline = (
            block_top + L["title_h"] + L["line_spacing_px"] + L["cap_h"]
            + int(cfg.get("subtitle_dy", 0))
        )
        for line in L["lines"]:
            draw.text((cx, baseline), line, fill=stats_color, font=L["stats_font"], anchor="ms")
            baseline += L["pitch"]
        return

    # Center the whole aligned block; labels right-aligned to the colon column.
    total_w = L["label_w"] + L["gap"] + L["value_w"]
    colon_x = (width_px - total_w) / 2.0 + L["label_w"] + int(cfg.get("subtitle_dx", 0))
    baseline = (
        block_top + L["title_h"] + L["line_spacing_px"] + L["cap_h"]
        + int(cfg.get("subtitle_dy", 0))
    )
    for label, value in zip(L["labels"], L["values"]):
        draw.text((colon_x, baseline), label, fill=stats_color, font=L["stats_font"], anchor="rs")
        draw.text(
            (colon_x + L["gap"], baseline), value, fill=stats_color, font=L["stats_font"], anchor="ls"
        )
        baseline += L["pitch"]


def _composite_logo(
    canvas: Image.Image,
    cfg: dict[str, Any],
    logo_img: Image.Image,
    *,
    dpi: int,
    title_position: str = "bottom",
) -> None:
    """Composite the logo onto the canvas.
    
    By default the logo is placed in the lower-right corner. When title_position
    is "top", the logo remains in the lower-right (opposite corner from title).
    """
    width_px, height_px = canvas.size
    logo_margin_px = in_to_px(cfg.get("logo_margin_in", cfg.get("margin_in", 0.125)), dpi)
    logo_w_target = max(1, int(round(width_px * float(cfg.get("logo_width_pct", 5.0)) / 100.0)))

    lw, lh = logo_img.size
    scale = logo_w_target / lw
    new_w = max(1, int(round(lw * scale)))
    new_h = max(1, int(round(lh * scale)))
    logo_scaled = logo_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    logo_dx = int(cfg.get("logo_dx", 0))
    logo_dy = int(cfg.get("logo_dy", 0))
    x = width_px - logo_margin_px - new_w + logo_dx
    y = height_px - logo_margin_px - new_h + logo_dy

    mask = logo_scaled if logo_scaled.mode == "RGBA" else None
    canvas.paste(logo_scaled, (x, y), mask)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def find_latest_shadow_image(folder: Path, gpx: bool = False) -> Path | None:
    images = list(folder.glob("gpx_shadow_*.png" if gpx else "shadow_*.png"))
    if not images:
        return None
    images.sort(key=lambda p: p.stat().st_mtime)
    return images[-1]


def load_logo(cfg: dict[str, Any]) -> Image.Image | None:
    path = cfg.get("logo_path")
    if not path:
        return None
    logo_path = Path(str(path)).expanduser()
    if not logo_path.exists():
        print(f"Warning: logo not found: {logo_path}")
        return None
    try:
        return Image.open(logo_path).convert("RGBA")
    except Exception as exc:
        print(f"Warning: could not load logo: {exc}")
        return None


def _shadow_gray(mesh_settings: dict[str, Any]) -> int | None:
    """Flat shadow tone (0-255) from mesh_settings, used to isolate the mountain
    from a padded shadow render. Returns None if unavailable."""
    shadow = mesh_settings.get("shadow_settings")
    if isinstance(shadow, dict):
        value = shadow.get("shadow_gray")
        if isinstance(value, (int, float)):
            return int(value)
    return None


def _mesh_render_for_shadow(shadow_path: Path) -> Path | None:
    """Map shadow_<stem>.png back to its source mesh_render_<stem>.png."""
    stem = shadow_path.stem
    if stem.startswith("gpx_shadow_"):
        candidate = shadow_path.parent / f"gpx_{stem[len('gpx_shadow_'):]}.png"
    elif stem.startswith("shadow_"):
        candidate = shadow_path.parent / f"{stem[len('shadow_'):]}.png"
    else:
        return None
    return candidate if candidate.exists() else None


def build_placement(
    shadow_path: Path,
    shadow_gray: int | None = None,
    *,
    max_source_dimension: int | None = None,
) -> dict[str, Any]:
    """Locate the mountain object within a shadow render for print compositing.

    Returns a dict with the full shadow composite plus the mountain object's
    center (m_cx, m_cy) and size (m_w, m_h) in that image's coordinate space.

    Pass ``max_source_dimension`` to load a downscaled composite for interactive
    preview; omit it (or pass None) for full-resolution export.

    Mountain location strategy (first that succeeds):
      1. Matching mesh_render_*.png at the SAME size (legacy unpadded shadows).
      2. ``shadow_gray`` provided: isolate the mountain as pixels darker than the
         flat shadow tone, which the blurred shadow never reaches. This works
         when the shadow render is padded (and so no longer matches the mesh
         render's dimensions).
      3. Fall back to the full canvas so centering still works.

    The composite is not cropped to a non-white bbox: the soft gray tail of the
    blurred drop shadow sits just below WHITE_THRESHOLD and cropping there
    produces a visible hard line where the fade is cut to white.
    """
    shadow_img = load_rgb_image(shadow_path, max_dimension=max_source_dimension)
    full_w, full_h = shadow_img.size

    mountain_bbox: tuple[int, int, int, int] | None = None
    mesh_path = _mesh_render_for_shadow(shadow_path)
    if mesh_path is not None:
        mesh_img = load_rgb_image(mesh_path, max_dimension=max_source_dimension)
        if mesh_img.size == shadow_img.size:
            mountain_bbox = non_white_bbox_np(mesh_img)

    if mountain_bbox is None and shadow_gray is not None:
        # The gaussian-blurred shadow is always >= shadow_gray, so any pixel
        # darker than that tone belongs to the mountain object itself.
        mountain_bbox = non_white_bbox_np(
            shadow_img, threshold=max(1, int(shadow_gray) - 4)
        )

    if mountain_bbox is None:
        mountain_bbox = (0, 0, full_w, full_h)

    ml, mt, mr, mb = mountain_bbox
    return {
        "comp": shadow_img,
        "m_cx": (ml + mr) / 2.0,
        "m_cy": (mt + mb) / 2.0,
        "m_w": mr - ml,
        "m_h": mb - mt,
    }


def _stored_titles(mesh_settings: dict[str, Any], variant: str) -> dict[str, Any]:
    block = mesh_settings.get("print_titles")
    if isinstance(block, dict) and isinstance(block.get(variant), dict):
        return block[variant]
    return {}


def resolve_title_subtitle(
    args: argparse.Namespace,
    mesh_settings: dict[str, Any],
    name: str,
) -> tuple[str, str]:
    """Resolve title/subtitle: CLI args > print_titles[variant] >
    print_titles["nominal"] (gpx only) > title_settings > folder name."""
    variant = "gpx" if getattr(args, "gpx", False) else "nominal"
    candidates = [_stored_titles(mesh_settings, variant)]
    if variant == "gpx":
        candidates.append(_stored_titles(mesh_settings, "nominal"))
    title_settings = mesh_settings.get("title_settings", {})
    if isinstance(title_settings, dict):
        candidates.append(
            {"title": title_settings.get("title"), "subtitle": title_settings.get("elevation_text")}
        )

    def first(key: str) -> str | None:
        for c in candidates:
            v = c.get(key)
            if v:
                return str(v)
        return None

    title = args.title if args.title is not None else (first("title") or name)
    subtitle = args.elevation if args.elevation is not None else (first("subtitle") or "")
    return title, subtitle


def _strip_unit(value: str | None, unit: str) -> str | None:
    """'10.6 mi' / '10.6mi' / '10.6' -> '10.6'."""
    if value is None:
        return None
    v = str(value).strip()
    if v.lower().endswith(unit):
        v = v[: -len(unit)].strip()
    return v or None


def resolve_gpx_stats(args: argparse.Namespace, mesh_settings: dict[str, Any]) -> dict[str, str]:
    """CLI --distance/--vertical/--summit override stored print_titles.gpx.stats."""
    stored = _stored_titles(mesh_settings, "gpx").get("stats")
    stats = dict(stored) if isinstance(stored, dict) else {}
    for key, unit in (("distance", "mi"), ("vertical", "ft"), ("summit", "ft")):
        v = _strip_unit(getattr(args, key, None), unit)
        if v is not None:
            stats[key] = v
    return stats


def save_titles(
    settings_path: Path,
    variant: str,
    title: str,
    subtitle: str,
    stats: dict[str, str] | None = None,
) -> None:
    """Persist title/subtitle (and gpx stats) under mesh_settings["print_titles"][variant]."""
    mesh_settings = load_json(settings_path)
    block = mesh_settings.get("print_titles")
    if not isinstance(block, dict):
        block = {}
    entry = {"title": title, "subtitle": subtitle}
    if stats:
        entry["stats"] = stats
    block[variant] = entry
    mesh_settings["print_titles"] = block
    with settings_path.open("w", encoding="utf-8") as handle:
        json.dump(mesh_settings, handle, indent=2)
        handle.write("\n")


# ---------------------------------------------------------------------------
# Batch mode
# ---------------------------------------------------------------------------
def run_batch(
    name: str,
    folder: Path,
    settings_path: Path,
    title: str,
    subtitle: str,
    sizes: list[str],
    *,
    max_resolution: bool = False,
    gpx: bool = False,
) -> int:
    defaults = load_defaults()
    mesh_settings = load_json(settings_path)

    shadow_path = find_latest_shadow_image(folder, gpx=gpx)
    if shadow_path is None:
        print(f"Error: no {'gpx_' if gpx else ''}shadow_*.png found in {folder}")
        return 1
    print(f"Using: {shadow_path.name}")

    placement = build_placement(shadow_path, shadow_gray=_shadow_gray(mesh_settings))

    for size_key in sizes:
        cfg = resolve_config(defaults, mesh_settings, size_key)
        logo_img = load_logo(cfg)
        out_path = outputs_dir(folder) / print_filename(name, size_key, gpx)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result, export_dpi = compose_and_save_print(
            out_path,
            placement,
            cfg,
            title,
            subtitle,
            logo_img,
            max_resolution=max_resolution,
        )
        print(
            f"Saved: {out_path.name} ({result.size[0]}x{result.size[1]} @ {export_dpi}dpi)"
        )
    return 0


# ---------------------------------------------------------------------------
# Interactive editor
# ---------------------------------------------------------------------------
def run_editor(
    name: str,
    folder: Path,
    settings_path: Path,
    title: str,
    subtitle: str,
    sizes: list[str],
    *,
    max_resolution: bool = False,
    gpx: bool = False,
) -> None:
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    defaults = load_defaults()
    mesh_settings = load_json(settings_path)

    shadow_path = find_latest_shadow_image(folder, gpx=gpx)
    if shadow_path is None:
        print(f"Error: no {'gpx_' if gpx else ''}shadow_*.png found in {folder}")
        return
    print(f"Using: {shadow_path.name}")
    shadow_gray = _shadow_gray(mesh_settings)
    allow_large_images()
    with Image.open(shadow_path) as probe:
        full_shadow_w, full_shadow_h = probe.size
    preview_source_scale = min(PREVIEW_SOURCE_MAX / max(full_shadow_w, full_shadow_h), 1.0)

    # Lightweight shadow composite for interactive layout preview.
    placement = build_placement(
        shadow_path,
        shadow_gray=shadow_gray,
        max_source_dimension=PREVIEW_SOURCE_MAX,
    )

    # Per-size working configs (resolved from defaults + mesh overrides).
    configs: dict[str, dict[str, Any]] = {
        key: resolve_config(defaults, mesh_settings, key) for key in sizes
    }
    logo_cache: dict[str, Image.Image | None] = {}

    def get_logo(cfg: dict[str, Any]) -> Image.Image | None:
        path = str(cfg.get("logo_path", ""))
        if path not in logo_cache:
            logo_cache[path] = load_logo(cfg)
        return logo_cache[path]

    FOCUS_ELEMENTS = ["Mountain", "Title", "Subtitle", "Logo"]

    state = {
        "size_idx": 0,
        "focus_idx": 0,
        "updating": False,  # guard against slider feedback loops
        "max_resolution": max_resolution,
    }

    def current_size() -> str:
        return sizes[state["size_idx"]]

    def current_cfg() -> dict[str, Any]:
        return configs[current_size()]

    def current_focus() -> str:
        return FOCUS_ELEMENTS[state["focus_idx"]]

    def render_preview() -> Image.Image:
        cfg = current_cfg()
        comp = compose_print(placement, cfg, title, subtitle, get_logo(cfg))
        w, h = comp.size
        scale = min(PREVIEW_MAX / w, PREVIEW_MAX / h, 1.0)
        preview = comp.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.LANCZOS,
        )
        # Overlay dashed margin rectangle and band line in preview space.
        dpi = int(cfg.get("dpi", 300))
        margin_px = in_to_px(cfg.get("margin_in", 0.125), dpi) * scale
        band_px = in_to_px(cfg.get("band_in", 1.0), dpi) * scale
        title_position = str(cfg.get("title_position", "bottom")).lower()
        pw, ph = preview.size
        draw = ImageDraw.Draw(preview)
        _dashed_rect(
            draw,
            (margin_px, margin_px, pw - margin_px, ph - margin_px),
            color=(200, 60, 60),
        )
        # Draw band separator line based on title position
        if title_position == "top":
            band_line_y = margin_px + band_px
        else:
            band_line_y = ph - margin_px - band_px
        _dashed_line(
            draw,
            (margin_px, band_line_y, pw - margin_px, band_line_y),
            color=(60, 120, 200),
        )
        return preview

    def refresh_display() -> None:
        preview = render_preview()
        photo = ImageTk.PhotoImage(preview)
        image_label.configure(image=photo)
        image_label.image = photo
        _update_info()

    def _update_info() -> None:
        cfg = current_cfg()
        dpi = int(cfg.get("dpi", 300))
        w = in_to_px(cfg["width_in"], dpi)
        h = in_to_px(cfg["height_in"], dpi)
        size_var.set(f"Size: {current_size()}  ({w}x{h}px @ {dpi}dpi)")
        focus_var.set(f"Editing: {current_focus()}")

        title_pt = float(cfg.get("title_pt", 0))
        sub_pt = float(cfg.get("subtitle_pt", 0))
        tw = float(cfg.get("title_weight", 600))
        sw = float(cfg.get("subtitle_weight", 500))
        readout_var.set(
            f"Mountain: {float(cfg.get('mountain_scale_pct', 100)):g}%   "
            f"Title: {title_pt:g}pt ({pt_to_px(title_pt, dpi)}px) {_weight_label(tw)}   "
            f"Subtitle: {sub_pt:g}pt ({pt_to_px(sub_pt, dpi)}px) {_weight_label(sw)}   "
            f"Logo: {float(cfg.get('logo_width_pct', 0)):g}%   "
            f"Band: {float(cfg.get('band_in', 0)):g}in"
        )

    def _sync_sliders_to_focus() -> None:
        cfg = current_cfg()
        focus = current_focus()
        state["updating"] = True
        try:
            # Weight slider only applies to text elements.
            if focus == "Title":
                weight_slider.configure(state="normal")
                weight_slider.set(float(cfg.get("title_weight", 600)))
            elif focus == "Subtitle":
                weight_slider.configure(state="normal")
                weight_slider.set(float(cfg.get("subtitle_weight", 500)))
            else:
                weight_slider.configure(state="disabled")

            if focus == "Mountain":
                size_slider.configure(from_=20, to=250, label="Mountain scale (%)")
                size_slider.set(float(cfg.get("mountain_scale_pct", 100)))
                offx_slider.set(int(cfg.get("mountain_dx", 0)))
                offy_slider.set(int(cfg.get("mountain_dy", 0)))
            elif focus == "Title":
                size_slider.configure(from_=6, to=120, label="Title size (pt)")
                size_slider.set(float(cfg.get("title_pt", 30)))
                offx_slider.set(int(cfg.get("title_dx", 0)))
                offy_slider.set(int(cfg.get("title_dy", 0)))
            elif focus == "Subtitle":
                size_slider.configure(from_=6, to=90, label="Subtitle size (pt)")
                size_slider.set(float(cfg.get("subtitle_pt", 18)))
                offx_slider.set(int(cfg.get("subtitle_dx", 0)))
                offy_slider.set(int(cfg.get("subtitle_dy", 0)))
            else:  # Logo
                size_slider.configure(from_=1, to=30, label="Logo width (%)")
                size_slider.set(float(cfg.get("logo_width_pct", 5.0)))
                offx_slider.set(int(cfg.get("logo_dx", 0)))
                offy_slider.set(int(cfg.get("logo_dy", 0)))
            band_slider.set(float(cfg.get("band_in", 1.0)))
        finally:
            state["updating"] = False

    # --- slider callbacks -------------------------------------------------
    def on_size(value: str) -> None:
        if state["updating"]:
            return
        cfg = current_cfg()
        focus = current_focus()
        v = float(value)
        if focus == "Mountain":
            cfg["mountain_scale_pct"] = round(v, 1)
        elif focus == "Title":
            cfg["title_pt"] = round(v, 1)
        elif focus == "Subtitle":
            cfg["subtitle_pt"] = round(v, 1)
        else:
            cfg["logo_width_pct"] = round(v, 2)
        refresh_display()

    def on_offx(value: str) -> None:
        if state["updating"]:
            return
        cfg = current_cfg()
        focus = current_focus()
        v = int(float(value))
        key = {
            "Mountain": "mountain_dx",
            "Title": "title_dx",
            "Subtitle": "subtitle_dx",
            "Logo": "logo_dx",
        }[focus]
        cfg[key] = v
        refresh_display()

    def on_offy(value: str) -> None:
        if state["updating"]:
            return
        cfg = current_cfg()
        focus = current_focus()
        v = int(float(value))
        key = {
            "Mountain": "mountain_dy",
            "Title": "title_dy",
            "Subtitle": "subtitle_dy",
            "Logo": "logo_dy",
        }[focus]
        cfg[key] = v
        refresh_display()

    def on_band(value: str) -> None:
        if state["updating"]:
            return
        current_cfg()["band_in"] = round(float(value), 3)
        refresh_display()

    def on_weight(value: str) -> None:
        if state["updating"]:
            return
        focus = current_focus()
        if focus not in ("Title", "Subtitle"):
            return
        key = "title_weight" if focus == "Title" else "subtitle_weight"
        current_cfg()[key] = int(round(float(value)))
        refresh_display()

    # --- navigation -------------------------------------------------------
    def cycle_focus(_event=None) -> None:
        state["focus_idx"] = (state["focus_idx"] + 1) % len(FOCUS_ELEMENTS)
        _sync_sliders_to_focus()
        _update_info()

    def set_focus(idx: int) -> None:
        state["focus_idx"] = idx
        _sync_sliders_to_focus()
        _update_info()

    def step_size(delta: int) -> None:
        state["size_idx"] = (state["size_idx"] + delta) % len(sizes)
        _sync_sliders_to_focus()
        refresh_display()

    def save_all_configs() -> None:
        for size_key in sizes:
            save_size_config(settings_path, size_key, configs[size_key])

    def save_current() -> None:
        size_key = current_size()
        save_size_config(settings_path, size_key, current_cfg())
        status_var.set(f"Saved {size_key} settings to mesh_settings.json")
        root.after(2500, lambda: status_var.set(_default_status()))

    def render_all() -> None:
        save_all_configs()
        status_var.set("Rendering full-resolution prints…")
        root.update_idletasks()
        full_placement = build_placement(shadow_path, shadow_gray=shadow_gray)
        for size_key in sizes:
            cfg = configs[size_key]
            logo_img = get_logo(cfg)
            out_path = outputs_dir(folder) / print_filename(name, size_key, gpx)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result, export_dpi = compose_and_save_print(
                out_path,
                full_placement,
                cfg,
                title,
                subtitle,
                logo_img,
                max_resolution=state["max_resolution"],
            )
            print(
                f"Saved: {out_path.name} ({result.size[0]}x{result.size[1]} @ {export_dpi}dpi)"
            )
        status_var.set(
            f"Saved {len(sizes)} size settings + rendered {'gpx_' if gpx else ''}print_{name}_*.png"
        )
        root.after(3000, lambda: status_var.set(_default_status()))

    def on_key(event) -> None:
        key = event.keysym
        step = 5
        if key == "bracketleft":
            step_size(-1)
        elif key == "bracketright":
            step_size(1)
        elif key == "f":
            cycle_focus()
        elif key in ("s", "Return"):
            save_current()
        elif key == "a":
            render_all()
        elif key == "q":
            root.quit()
        elif key in ("Left", "Right", "Up", "Down"):
            cfg = current_cfg()
            focus = current_focus()
            dxk = {
                "Mountain": "mountain_dx",
                "Title": "title_dx",
                "Subtitle": "subtitle_dx",
                "Logo": "logo_dx",
            }[focus]
            dyk = {
                "Mountain": "mountain_dy",
                "Title": "title_dy",
                "Subtitle": "subtitle_dy",
                "Logo": "logo_dy",
            }[focus]
            if key == "Left":
                cfg[dxk] = int(cfg.get(dxk, 0)) - step
            elif key == "Right":
                cfg[dxk] = int(cfg.get(dxk, 0)) + step
            elif key == "Up":
                cfg[dyk] = int(cfg.get(dyk, 0)) - step
            elif key == "Down":
                cfg[dyk] = int(cfg.get(dyk, 0)) + step
            _sync_sliders_to_focus()
            refresh_display()

    def _default_status() -> str:
        return (
            "'f' focus | '[' ']' size | arrows nudge | 's' save | 'a' render all | 'q' quit"
        )

    # --- build UI ---------------------------------------------------------
    root = tk.Tk()
    root.title(f"Print layout editor - {name}")
    root.bind("<KeyPress>", on_key)
    root.focus_set()

    main = ttk.Frame(root, padding=10)
    main.grid(row=0, column=0, sticky="nsew")

    size_var = tk.StringVar()
    focus_var = tk.StringVar()
    readout_var = tk.StringVar()
    status_var = tk.StringVar(value=_default_status())

    # Two columns: preview on the left, controls on the right, so the window
    # stays short enough to show every slider without scrolling.
    left = ttk.Frame(main)
    left.grid(row=0, column=0, sticky="n", padx=(0, 12))
    controls = ttk.Frame(main)
    controls.grid(row=0, column=1, sticky="n")

    image_label = ttk.Label(left)
    image_label.grid(row=0, column=0)
    if preview_source_scale < 1.0:
        ttk.Label(
            left,
            text=(
                f"Preview source {preview_source_scale * 100:.0f}% of shadow "
                f"({full_shadow_w}x{full_shadow_h}) — 'a' renders full resolution"
            ),
            wraplength=420,
            justify="left",
        ).grid(row=1, column=0, pady=(6, 0))

    r = 0
    ttk.Label(controls, textvariable=size_var).grid(row=r, column=0, sticky="w")
    r += 1
    ttk.Label(controls, textvariable=focus_var).grid(row=r, column=0, sticky="w")
    r += 1
    ttk.Label(controls, textvariable=readout_var, wraplength=380, justify="left").grid(
        row=r, column=0, sticky="w", pady=(0, 6)
    )
    r += 1

    # Focus buttons
    btns = ttk.Frame(controls)
    btns.grid(row=r, column=0, sticky="w", pady=(0, 6))
    r += 1
    for i, label in enumerate(FOCUS_ELEMENTS):
        ttk.Button(btns, text=label, width=8, command=lambda idx=i: set_focus(idx)).grid(
            row=0, column=i, padx=1
        )
    nav = ttk.Frame(controls)
    nav.grid(row=r, column=0, sticky="w", pady=(0, 6))
    r += 1
    ttk.Button(nav, text="< prev size", command=lambda: step_size(-1)).grid(row=0, column=0, padx=2)
    ttk.Button(nav, text="next size >", command=lambda: step_size(1)).grid(row=0, column=1, padx=2)

    SLIDER_LEN = 360
    size_slider = tk.Scale(
        controls, from_=6, to=120, orient=tk.HORIZONTAL, length=SLIDER_LEN,
        resolution=0.5, label="Title size (pt)", command=on_size,
    )
    size_slider.grid(row=r, column=0, sticky="ew")
    r += 1

    offx_slider = tk.Scale(
        controls, from_=-3000, to=3000, orient=tk.HORIZONTAL, length=SLIDER_LEN,
        label="Offset X (px)", command=on_offx,
    )
    offx_slider.grid(row=r, column=0, sticky="ew")
    r += 1

    offy_slider = tk.Scale(
        controls, from_=-3000, to=3000, orient=tk.HORIZONTAL, length=SLIDER_LEN,
        label="Offset Y (px)", command=on_offy,
    )
    offy_slider.grid(row=r, column=0, sticky="ew")
    r += 1

    band_slider = tk.Scale(
        controls, from_=0.0, to=4.0, orient=tk.HORIZONTAL, length=SLIDER_LEN,
        resolution=0.05, label="Band height (in)", command=on_band,
    )
    band_slider.grid(row=r, column=0, sticky="ew")
    r += 1

    weight_slider = tk.Scale(
        controls, from_=100, to=900, orient=tk.HORIZONTAL, length=SLIDER_LEN,
        resolution=50, label="Text weight (Title/Subtitle)", command=on_weight,
    )
    weight_slider.grid(row=r, column=0, sticky="ew")
    r += 1

    # Title position toggle
    title_pos_frame = ttk.Frame(controls)
    title_pos_frame.grid(row=r, column=0, sticky="w", pady=(6, 0))
    r += 1
    ttk.Label(title_pos_frame, text="Title position:").grid(row=0, column=0, padx=(0, 10))
    title_pos_var = tk.StringVar(value=current_cfg().get("title_position", "bottom"))
    
    def on_title_position_change() -> None:
        current_cfg()["title_position"] = title_pos_var.get()
        refresh_display()
    
    ttk.Radiobutton(
        title_pos_frame, text="Bottom", variable=title_pos_var, value="bottom",
        command=on_title_position_change
    ).grid(row=0, column=1, padx=2)
    ttk.Radiobutton(
        title_pos_frame, text="Top", variable=title_pos_var, value="top",
        command=on_title_position_change
    ).grid(row=0, column=2, padx=2)
    
    def _sync_title_pos_to_cfg() -> None:
        title_pos_var.set(current_cfg().get("title_position", "bottom"))
    
    # Hook into size stepping to sync title position
    original_step_size = step_size
    def step_size_with_title_sync(delta: int) -> None:
        original_step_size(delta)
        _sync_title_pos_to_cfg()
    
    # Update the nav buttons to use the synced version
    for child in nav.winfo_children():
        child.destroy()
    ttk.Button(nav, text="< prev size", command=lambda: step_size_with_title_sync(-1)).grid(row=0, column=0, padx=2)
    ttk.Button(nav, text="next size >", command=lambda: step_size_with_title_sync(1)).grid(row=0, column=1, padx=2)

    actions = ttk.Frame(controls)
    actions.grid(row=r, column=0, sticky="w", pady=(6, 0))
    r += 1
    ttk.Button(actions, text="Save size", command=save_current).grid(row=0, column=0, padx=2)
    ttk.Button(actions, text="Render all", command=render_all).grid(row=0, column=1, padx=2)

    ttk.Label(controls, textvariable=status_var, wraplength=380, justify="left").grid(
        row=r, column=0, pady=(8, 0), sticky="w"
    )

    _sync_sliders_to_focus()
    refresh_display()
    root.mainloop()


def _dashed_rect(draw: ImageDraw.ImageDraw, box, color, dash: int = 10) -> None:
    x0, y0, x1, y1 = box
    _dashed_line(draw, (x0, y0, x1, y0), color, dash)
    _dashed_line(draw, (x0, y1, x1, y1), color, dash)
    _dashed_line(draw, (x0, y0, x0, y1), color, dash)
    _dashed_line(draw, (x1, y0, x1, y1), color, dash)


def _dashed_line(draw: ImageDraw.ImageDraw, line, color, dash: int = 10) -> None:
    x0, y0, x1, y1 = line
    length = max(1.0, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
    steps = int(length // dash)
    for i in range(steps + 1):
        if i % 2 == 1:
            continue
        t0 = (i * dash) / length
        t1 = min(1.0, ((i + 1) * dash) / length)
        sx = x0 + (x1 - x0) * t0
        sy = y0 + (y1 - y0) * t0
        ex = x0 + (x1 - x0) * t1
        ey = y0 + (y1 - y0) * t1
        draw.line((sx, sy, ex, ey), fill=color, width=1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_sizes(value: str | None, defaults: dict[str, Any]) -> list[str]:
    available = size_keys(defaults)
    if not value:
        return available
    requested = [s.strip() for s in value.split(",") if s.strip()]
    unknown = [s for s in requested if s not in available]
    if unknown:
        raise ValueError(
            f"Unknown size(s): {', '.join(unknown)}. Available: {', '.join(available)}"
        )
    return requested


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reframe a shadow render into multiple print sizes with titles + logo.",
    )
    parser.add_argument(
        "name",
        help="Folder name within /Volumes/sandisk1/gradientbounds/mountains/",
    )
    parser.add_argument("--title", help="Main title text (line 1).")
    parser.add_argument("--elevation", help="Subtitle text (line 2).")
    parser.add_argument(
        "--sizes",
        help="Comma-separated subset of sizes (e.g. 10x8,14x11). Default: all.",
    )
    parser.add_argument(
        "--auto-accept",
        action="store_true",
        help="Render all sizes headlessly using stored/default settings.",
    )
    parser.add_argument(
        "--max-resolution",
        action="store_true",
        help=(
            f"Raise export DPI when the layout would downsample the shadow, "
            f"capped at {MAX_EXPORT_DPI} (default export stays 300 DPI)."
        ),
    )
    parser.add_argument(
        "--gpx",
        action="store_true",
        help=(
            "Use the latest gpx_shadow_*.png, save gpx_print_<name>_<size>.png, and "
            "read/save titles under print_titles.gpx (falls back to nominal titles)."
        ),
    )
    parser.add_argument(
        "--distance",
        help="GPX prints: trail distance in miles (e.g. 10.6). Shown as 'Distance: 10.6 mi'.",
    )
    parser.add_argument(
        "--vertical",
        help="GPX prints: vertical gain in feet (e.g. 6,505). Shown as 'Vertical: 6,505 ft'.",
    )
    parser.add_argument(
        "--summit",
        help="GPX prints: summit elevation in feet (e.g. 11,331). Shown as 'Summit Elevation: 11,331 ft'.",
    )
    args = parser.parse_args()
    if not args.gpx and any(v is not None for v in (args.distance, args.vertical, args.summit)):
        print("Error: --distance/--vertical/--summit only apply with --gpx.")
        return 1

    folder = BASE_DIR / args.name
    if not folder.exists():
        print(f"Error: folder not found: {folder}")
        return 1

    settings_path = folder / "mesh_settings.json"
    mesh_settings = load_json(settings_path)

    try:
        defaults = load_defaults()
        sizes = parse_sizes(args.sizes, defaults)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    title, subtitle = resolve_title_subtitle(args, mesh_settings, args.name)
    if not subtitle:
        print(
            "Warning: no subtitle resolved (provide --elevation or set "
            "title_settings.elevation_text)."
        )
    if not title:
        print(
            "Warning: no title resolved (provide --title or set "
            "title_settings.title)."
        )
        return 1

    stats = resolve_gpx_stats(args, mesh_settings) if args.gpx else None

    # Remember titles so later runs don't need --title / --elevation / stats.
    save_titles(settings_path, "gpx" if args.gpx else "nominal", title, subtitle, stats)

    # GPX prints with stats replace the one-line subtitle with aligned stat lines.
    stats_lines = build_stats_lines(stats)
    if stats_lines:
        subtitle = stats_lines

    if args.auto_accept:
        return run_batch(
            args.name,
            folder,
            settings_path,
            title,
            subtitle,
            sizes,
            max_resolution=args.max_resolution,
            gpx=args.gpx,
        )

    run_editor(
        args.name,
        folder,
        settings_path,
        title,
        subtitle,
        sizes,
        max_resolution=args.max_resolution,
        gpx=args.gpx,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

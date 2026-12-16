"""
Multi-size print layout tool for maps.

Runs after maps_main.py. Loads print-ready artifacts (hillshade, shadow, offsets)
from the cache directory and reframes them into multiple print sizes with a title
band and logo. Supports both portrait and landscape maps with auto-orientation.

Settings precedence (deep-merged per size):
    print_layout_maps_defaults.json  <-  <location>_print_layout_settings.json

Usage:
    # Interactive editor (tune fonts / placement / logo per size):
    python maps_print_layout.py Utah --title "Utah" --subtitle "Elevation Map"

    # Headless batch render of every size using stored/default settings:
    python maps_print_layout.py Utah --auto-accept --title "Utah" --subtitle "Elevation Map"

    # Specific sizes only:
    python maps_print_layout.py Utah --sizes 20x30,24x32 --title "Utah"

Editor controls:
    - Focus buttons / 'f': cycle the active element (Map / Title / Subtitle / Logo)
    - "Size" slider: map scale %, title pt, subtitle pt, or logo width % (per element)
    - "Offset X/Y" sliders + arrow keys: nudge the active element
    - "Band height" slider: vertical room reserved for the title block
    - '[' / ']': previous / next print size
    - 's' or Enter: save the current size's settings
    - 'a': save every size's settings + render print_<location>_<size>.png for all sizes
    - 'q': quit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from print_layout_editor import (
    compose_print,
    in_to_px,
    _dashed_rect,
    _dashed_line,
    load_json,
    PER_SIZE_FIELDS,
)


from gb_paths import DEFAULT_BASE_DIR, maps_root, outputs_dir, print_filename
DEFAULTS_PATH = Path(__file__).resolve().parent / "print_layout_maps_defaults.json"

SIZE_ORDER = ["6x4", "7x5", "10x8", "14x11", "18x12", "18x24", "20x30", "24x32", "30x20"]


def load_defaults() -> dict[str, Any]:
    data = load_json(DEFAULTS_PATH)
    if not data:
        raise FileNotFoundError(
            f"print_layout_maps_defaults.json not found or invalid: {DEFAULTS_PATH}"
        )
    return data


def size_keys(defaults: dict[str, Any]) -> list[str]:
    keys = list(defaults.get("sizes", {}).keys())
    ordered = [k for k in SIZE_ORDER if k in keys]
    ordered += [k for k in keys if k not in ordered]
    return ordered


def load_print_artifacts(cache_dir: Path, location: str) -> dict[str, Any]:
    """Load the print-ready artifacts from the cache directory.
    
    Returns dict with: hillshade (Image), shadow (Image), meta (dict)
    """
    hillshade_path = cache_dir / f"{location}_print_hillshade.png"
    shadow_path = cache_dir / f"{location}_print_shadow.png"
    meta_path = cache_dir / f"{location}_print_meta.json"
    
    if not hillshade_path.exists():
        raise FileNotFoundError(f"Hillshade not found: {hillshade_path}")
    if not shadow_path.exists():
        raise FileNotFoundError(f"Shadow not found: {shadow_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata not found: {meta_path}")
    
    hillshade = Image.open(hillshade_path).convert("RGBA")
    shadow = Image.open(shadow_path).convert("RGBA")
    
    with open(meta_path, "r") as f:
        meta = json.load(f)
    
    return {
        "hillshade": hillshade,
        "shadow": shadow,
        "meta": meta,
    }


def build_placement_maps(
    hillshade: Image.Image,
    shadow: Image.Image,
    offsets: tuple[int, int],
    shadow_strength: float = 1.0,
) -> dict[str, Any]:
    """Build a placement dict for compose_print from hillshade + shadow.

    shadow_strength scales how far the shadow sits below white:
    1.0 = as rendered, 1.5 = 50% darker, 0.5 = half as dark.
    
    Composites the shadow onto a white canvas, pastes the hillshade at offsets
    using its alpha, and returns the same dict structure that compose_print expects.
    
    The map center (not the shadow center) is used for centering in the final print.
    """
    sh_w, sh_h = shadow.size
    hs_w, hs_h = hillshade.size
    off_x, off_y = offsets
    
    canvas_w = max(sh_w, hs_w + off_x)
    canvas_h = max(sh_h, hs_h + off_y)
    
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    
    if shadow.mode == "RGBA":
        canvas.paste(shadow.convert("RGB"), (0, 0), shadow.split()[3])
    else:
        canvas.paste(shadow, (0, 0))
    
    if shadow_strength != 1.0:
        dark = 255.0 - np.asarray(canvas, dtype=np.float32)
        canvas = Image.fromarray(
            np.clip(255.0 - dark * shadow_strength, 0, 255).astype(np.uint8), "RGB"
        )
    
    if hillshade.mode == "RGBA":
        canvas.paste(hillshade.convert("RGB"), (off_x, off_y), hillshade.split()[3])
    else:
        canvas.paste(hillshade, (off_x, off_y))
    
    # Keep the full composite — do not crop to non_white_bbox. The soft gray
    # tail of the blurred drop shadow sits just below WHITE_THRESHOLD (250) and
    # cropping there produces a visible hard line where the fade is cut to white.
    return {
        "comp": canvas,
        "m_cx": off_x + hs_w / 2.0,
        "m_cy": off_y + hs_h / 2.0,
        "m_w": hs_w,
        "m_h": hs_h,
    }


def orient_size_config(
    cfg: dict[str, Any],
    map_aspect: float,
) -> dict[str, Any]:
    """Auto-orient the size configuration to match the map's aspect ratio.
    
    If the map is portrait (aspect < 1) and the size is landscape (w > h),
    swap width and height. And vice versa.
    """
    cfg = cfg.copy()
    w = cfg["width_in"]
    h = cfg["height_in"]
    size_aspect = w / h
    
    map_is_portrait = map_aspect < 1.0
    size_is_portrait = size_aspect < 1.0
    
    if map_is_portrait != size_is_portrait:
        cfg["width_in"] = h
        cfg["height_in"] = w
    
    return cfg


def load_location_settings(settings_path: Path) -> dict[str, Any]:
    """Load per-location print layout settings."""
    if not settings_path.exists():
        return {}
    try:
        with open(settings_path, "r") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_location_size_config(
    settings_path: Path,
    size_key: str,
    cfg: dict[str, Any],
) -> None:
    """Persist the editable subset of cfg into the location settings file."""
    settings = load_location_settings(settings_path)
    sizes = settings.get("sizes", {})
    
    stored = {}
    for field in PER_SIZE_FIELDS:
        if field in cfg:
            stored[field] = cfg[field]
    sizes[size_key] = stored
    settings["sizes"] = sizes
    
    with open(settings_path, "w") as f:
        json.dump(settings, f, indent=2)
        f.write("\n")


def resolve_shadow_strength(defaults: dict[str, Any], location_settings: dict[str, Any]) -> float:
    """Shadow darkness: location settings file overrides print_layout_maps_defaults.json."""
    value = location_settings.get("shadow_strength", defaults.get("shadow_strength", 1.0))
    return float(value)


def resolve_title_text(
    settings_path: Path,
    location: str,
    cli_title: str | None,
    cli_subtitle: str | None,
) -> tuple[str, str]:
    """Title/subtitle: CLI args win and are saved; otherwise reuse the saved text.

    Pass --subtitle "" to clear a saved subtitle.
    """
    settings = load_location_settings(settings_path)
    changed = False
    if cli_title is not None and settings.get("title") != cli_title:
        settings["title"] = cli_title
        changed = True
    if cli_subtitle is not None and settings.get("subtitle") != cli_subtitle:
        settings["subtitle"] = cli_subtitle
        changed = True
    if changed:
        with open(settings_path, "w") as f:
            json.dump(settings, f, indent=2)
            f.write("\n")
        print(f"Saved title/subtitle to {settings_path.name}")

    title = settings.get("title") or location
    subtitle = settings.get("subtitle", "")
    print(f"Title: {title!r}   Subtitle: {subtitle!r}")
    return title, subtitle


def save_shadow_strength(settings_path: Path, value: float) -> None:
    settings = load_location_settings(settings_path)
    settings["shadow_strength"] = round(float(value), 3)
    with open(settings_path, "w") as f:
        json.dump(settings, f, indent=2)
        f.write("\n")


def resolve_maps_config(
    defaults: dict[str, Any],
    location_settings: dict[str, Any],
    size_key: str,
) -> dict[str, Any]:
    """Deep-merge defaults <- location_settings overrides for one print size."""
    cfg: dict[str, Any] = {}
    
    for key, value in defaults.items():
        if key == "sizes":
            continue
        cfg[key] = value
    
    cfg.update(defaults.get("sizes", {}).get(size_key, {}))
    
    if isinstance(location_settings, dict):
        for key, value in location_settings.items():
            if key == "sizes":
                continue
            cfg[key] = value
        size_override = location_settings.get("sizes", {}).get(size_key, {})
        if isinstance(size_override, dict):
            cfg.update(size_override)
    
    return cfg


def load_logo(cfg: dict[str, Any]) -> Image.Image | None:
    """Load logo image from path in config."""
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


def run_batch(
    location: str,
    cache_dir: Path,
    output_dir: Path,
    settings_path: Path,
    title: str,
    subtitle: str,
    sizes: list[str],
) -> int:
    """Headless batch render of all sizes."""
    defaults = load_defaults()
    location_settings = load_location_settings(settings_path)
    
    print(f"Loading print artifacts from: {cache_dir}")
    artifacts = load_print_artifacts(cache_dir, location)
    
    offsets = tuple(artifacts["meta"].get("shadow_offsets", [0, 0]))
    shadow_strength = resolve_shadow_strength(defaults, location_settings)
    print(f"Shadow darkness: {shadow_strength:.2f}")
    placement = build_placement_maps(
        artifacts["hillshade"],
        artifacts["shadow"],
        offsets,
        shadow_strength,
    )
    
    map_aspect = artifacts["hillshade"].width / artifacts["hillshade"].height
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for size_key in sizes:
        cfg = resolve_maps_config(defaults, location_settings, size_key)
        cfg = orient_size_config(cfg, map_aspect)
        logo_img = load_logo(cfg)
        result = compose_print(placement, cfg, title, subtitle, logo_img)
        
        out_path = output_dir / print_filename(location, size_key)
        dpi = int(cfg.get("dpi", 300))
        result.save(out_path, dpi=(dpi, dpi))
        print(f"Saved: {out_path.name} ({result.size[0]}x{result.size[1]})")
    
    return 0


def run_editor(
    location: str,
    cache_dir: Path,
    output_dir: Path,
    settings_path: Path,
    title: str,
    subtitle: str,
    sizes: list[str],
) -> None:
    """Run the interactive tkinter editor."""
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk, ImageDraw
    
    defaults = load_defaults()
    location_settings = load_location_settings(settings_path)
    
    print(f"Loading print artifacts from: {cache_dir}")
    artifacts = load_print_artifacts(cache_dir, location)
    
    offsets = tuple(artifacts["meta"].get("shadow_offsets", [0, 0]))
    
    full_hillshade = artifacts["hillshade"]
    full_shadow = artifacts["shadow"]
    map_aspect = full_hillshade.width / full_hillshade.height
    
    shadow_state = {"strength": resolve_shadow_strength(defaults, location_settings), "built": None}
    
    PREVIEW_MAX = 680
    PREVIEW_DOWNSCALE = 4
    
    preview_hs = full_hillshade.resize(
        (max(1, full_hillshade.width // PREVIEW_DOWNSCALE),
         max(1, full_hillshade.height // PREVIEW_DOWNSCALE)),
        Image.Resampling.LANCZOS,
    )
    preview_sh = full_shadow.resize(
        (max(1, full_shadow.width // PREVIEW_DOWNSCALE),
         max(1, full_shadow.height // PREVIEW_DOWNSCALE)),
        Image.Resampling.LANCZOS,
    )
    preview_offsets = (offsets[0] // PREVIEW_DOWNSCALE, offsets[1] // PREVIEW_DOWNSCALE)
    preview_placement = build_placement_maps(
        preview_hs, preview_sh, preview_offsets, shadow_state["strength"]
    )
    
    def full_placement_now() -> dict[str, Any]:
        """Full-res placement at the current shadow darkness (built on demand)."""
        if shadow_state["built"] is None or shadow_state["built"][0] != shadow_state["strength"]:
            shadow_state["built"] = (
                shadow_state["strength"],
                build_placement_maps(full_hillshade, full_shadow, offsets, shadow_state["strength"]),
            )
        return shadow_state["built"][1]
    
    configs: dict[str, dict[str, Any]] = {
        key: orient_size_config(
            resolve_maps_config(defaults, location_settings, key),
            map_aspect,
        )
        for key in sizes
    }
    logo_cache: dict[str, Image.Image | None] = {}
    
    def get_logo(cfg: dict[str, Any]) -> Image.Image | None:
        path = str(cfg.get("logo_path", ""))
        if path not in logo_cache:
            logo_cache[path] = load_logo(cfg)
        return logo_cache[path]
    
    FOCUS_ELEMENTS = ["Map", "Title", "Subtitle", "Logo"]
    
    state = {
        "size_idx": 0,
        "focus_idx": 0,
        "updating": False,
    }
    
    def current_size() -> str:
        return sizes[state["size_idx"]]
    
    def current_cfg() -> dict[str, Any]:
        return configs[current_size()]
    
    def current_focus() -> str:
        return FOCUS_ELEMENTS[state["focus_idx"]]
    
    def render_preview() -> Image.Image:
        cfg = current_cfg()
        comp = compose_print(preview_placement, cfg, title, subtitle, get_logo(cfg))
        w, h = comp.size
        scale = min(PREVIEW_MAX / w, PREVIEW_MAX / h, 1.0)
        preview = comp.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.LANCZOS,
        )
        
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
        readout_var.set(
            f"Map: {float(cfg.get('mountain_scale_pct', 100)):g}%   "
            f"Title: {title_pt:g}pt   "
            f"Subtitle: {sub_pt:g}pt   "
            f"Logo: {float(cfg.get('logo_width_pct', 0)):g}%   "
            f"Band: {float(cfg.get('band_in', 0)):g}in"
        )
    
    def _sync_sliders_to_focus() -> None:
        cfg = current_cfg()
        focus = current_focus()
        state["updating"] = True
        try:
            if focus == "Title":
                weight_slider.configure(state="normal")
                weight_slider.set(float(cfg.get("title_weight", 600)))
            elif focus == "Subtitle":
                weight_slider.configure(state="normal")
                weight_slider.set(float(cfg.get("subtitle_weight", 500)))
            else:
                weight_slider.configure(state="disabled")
            
            if focus == "Map":
                size_slider.configure(from_=20, to=250, label="Map scale (%)")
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
            else:
                size_slider.configure(from_=1, to=30, label="Logo width (%)")
                size_slider.set(float(cfg.get("logo_width_pct", 5.0)))
                offx_slider.set(int(cfg.get("logo_dx", 0)))
                offy_slider.set(int(cfg.get("logo_dy", 0)))
            band_slider.set(float(cfg.get("band_in", 1.0)))
        finally:
            state["updating"] = False
    
    def on_size(value: str) -> None:
        if state["updating"]:
            return
        cfg = current_cfg()
        focus = current_focus()
        v = float(value)
        if focus == "Map":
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
            "Map": "mountain_dx",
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
            "Map": "mountain_dy",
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
        save_shadow_strength(settings_path, shadow_state["strength"])
        for size_key in sizes:
            save_location_size_config(settings_path, size_key, configs[size_key])
    
    def save_current() -> None:
        size_key = current_size()
        save_location_size_config(settings_path, size_key, current_cfg())
        save_shadow_strength(settings_path, shadow_state["strength"])
        status_var.set(f"Saved {size_key} settings to {settings_path.name}")
        root.after(2500, lambda: status_var.set(_default_status()))
    
    def render_all() -> None:
        save_all_configs()
        output_dir.mkdir(parents=True, exist_ok=True)
        for size_key in sizes:
            cfg = configs[size_key]
            logo_img = get_logo(cfg)
            result = compose_print(full_placement_now(), cfg, title, subtitle, logo_img)
            out_path = output_dir / print_filename(location, size_key)
            dpi = int(cfg.get("dpi", 300))
            result.save(out_path, dpi=(dpi, dpi))
            print(f"Saved: {out_path.name} ({result.size[0]}x{result.size[1]})")
        status_var.set(
            f"Saved {len(sizes)} size settings + rendered print_{location}_*.png"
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
                "Map": "mountain_dx",
                "Title": "title_dx",
                "Subtitle": "subtitle_dx",
                "Logo": "logo_dx",
            }[focus]
            dyk = {
                "Map": "mountain_dy",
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
    
    root = tk.Tk()
    root.title(f"Maps print layout editor - {location}")
    root.bind("<KeyPress>", on_key)
    root.focus_set()
    
    main = ttk.Frame(root, padding=10)
    main.grid(row=0, column=0, sticky="nsew")
    
    size_var = tk.StringVar()
    focus_var = tk.StringVar()
    readout_var = tk.StringVar()
    status_var = tk.StringVar(value=_default_status())
    
    left = ttk.Frame(main)
    left.grid(row=0, column=0, sticky="n", padx=(0, 12))
    controls = ttk.Frame(main)
    controls.grid(row=0, column=1, sticky="n")
    
    image_label = ttk.Label(left)
    image_label.grid(row=0, column=0)
    
    r = 0
    ttk.Label(controls, textvariable=size_var).grid(row=r, column=0, sticky="w")
    r += 1
    ttk.Label(controls, textvariable=focus_var).grid(row=r, column=0, sticky="w")
    r += 1
    ttk.Label(controls, textvariable=readout_var, wraplength=380, justify="left").grid(
        row=r, column=0, sticky="w", pady=(0, 6)
    )
    r += 1
    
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
    
    def on_shadow(value: str) -> None:
        nonlocal preview_placement
        strength = float(value)
        if abs(strength - shadow_state["strength"]) < 1e-9:
            return
        shadow_state["strength"] = strength
        preview_placement = build_placement_maps(preview_hs, preview_sh, preview_offsets, strength)
        refresh_display()
    
    shadow_slider = tk.Scale(
        controls, from_=0.0, to=3.0, orient=tk.HORIZONTAL, length=SLIDER_LEN,
        resolution=0.05, label="Shadow darkness (all sizes; 1 = as rendered)", command=on_shadow,
    )
    shadow_slider.set(shadow_state["strength"])
    shadow_slider.grid(row=r, column=0, sticky="ew")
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
        description="Reframe map hillshade/shadow into multiple print sizes with titles + logo.",
    )
    parser.add_argument(
        "location",
        help="Location name (must match a key in location_configs.json that was run through maps_main.py)",
    )
    parser.add_argument(
        "--base-dir",
        default=str(DEFAULT_BASE_DIR),
        help=f"Base directory for cache/output (default: {DEFAULT_BASE_DIR})",
    )
    parser.add_argument("--title", help="Main title text (line 1). Saved for next time.")
    parser.add_argument("--subtitle", help="Subtitle text (line 2). Saved for next time; pass \"\" to clear.")
    parser.add_argument(
        "--sizes",
        help="Comma-separated subset of sizes (e.g. 20x30,24x32). Default: all.",
    )
    parser.add_argument(
        "--auto-accept",
        action="store_true",
        help="Render all sizes headlessly using stored/default settings.",
    )
    args = parser.parse_args()
    
    base_dir = Path(args.base_dir)
    cache_dir = maps_root(base_dir) / args.location
    output_dir = outputs_dir(cache_dir)
    settings_path = cache_dir / f"{args.location}_print_layout_settings.json"
    
    if not cache_dir.exists():
        print(f"Error: cache directory not found: {cache_dir}")
        print(f"Run maps_main.py {args.location} first to generate print artifacts.")
        return 1
    
    try:
        defaults = load_defaults()
        sizes = parse_sizes(args.sizes, defaults)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
    
    title, subtitle = resolve_title_text(settings_path, args.location, args.title, args.subtitle)
    
    if args.auto_accept:
        return run_batch(
            args.location, cache_dir, output_dir, settings_path, title, subtitle, sizes
        )
    
    run_editor(
        args.location, cache_dir, output_dir, settings_path, title, subtitle, sizes
    )
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

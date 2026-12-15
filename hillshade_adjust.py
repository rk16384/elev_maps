"""
Hillshade brightness and contrast adjustment editor.

Runs at the end of maps_main.py, or on its own. Adjusts the land only;
the GPX route is kept on a separate layer and composited on top afterwards,
so the line and mile markers keep their colors, and water pixels (from the
water mask) are restored from the base, so the water color is never re-toned.

Files in gradientbounds/maps/<location>/ (written by maps_main.py):
    <location>_print_hillshade_base.png  terrain, unadjusted, no route
    <location>_print_route.png           route + markers on transparent (optional)
    <location>_print_water.png           water mask, white = water (optional)
    <location>_hillshade_adjust.json     saved brightness / contrast
    <location>_print_hillshade.png       = adjust(land of base) + route  (used by maps_print_layout.py)

The adjustment always starts from the base, so saving repeatedly never stacks.

Usage:
    python hillshade_adjust.py Utah
    python hillshade_adjust.py Utah --base-dir /Volumes/sandisk1
    python hillshade_adjust.py Utah --auto-accept  # Apply saved settings without GUI

Controls:
    - Brightness slider: adjust overall lightness (1.0 = unchanged)
    - Contrast slider: adjust contrast (1.0 = unchanged)
    - 's' or Enter: save adjusted hillshade and settings
    - 'r': reset to original (no adjustments)
    - 'o' or the checkbox: flip between the original and the adjusted preview
    - The window is resizable; the preview refits to it
    - 'q': quit without saving
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance


from gb_paths import DEFAULT_BASE_DIR, maps_root


def load_adjustment_settings(settings_path: Path) -> dict[str, Any]:
    """Load saved adjustment settings for a location."""
    if not settings_path.exists():
        return {}
    try:
        with open(settings_path, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_adjustment_settings(settings_path: Path, settings: dict[str, Any]) -> None:
    """Save adjustment settings for a location."""
    with open(settings_path, "w") as f:
        json.dump(settings, f, indent=2)
        f.write("\n")


def apply_adjustments(
    img: Image.Image,
    brightness: float = 1.0,
    contrast: float = 1.0,
) -> Image.Image:
    """Apply brightness and contrast adjustments to an image.
    
    Args:
        img: Input image (RGB or RGBA)
        brightness: Brightness factor (1.0 = unchanged, >1 = brighter, <1 = darker)
        contrast: Contrast factor (1.0 = unchanged, >1 = more contrast, <1 = less)
    
    Returns:
        Adjusted image (same mode as input)
    """
    original_mode = img.mode
    has_alpha = img.mode == "RGBA"
    
    if has_alpha:
        alpha = img.split()[3]
        rgb = img.convert("RGB")
    else:
        rgb = img.convert("RGB")
        alpha = None
    
    if brightness != 1.0:
        rgb = ImageEnhance.Brightness(rgb).enhance(brightness)
    
    if contrast != 1.0:
        rgb = ImageEnhance.Contrast(rgb).enhance(contrast)
    
    if has_alpha:
        rgb = rgb.convert("RGBA")
        rgb.putalpha(alpha)
    
    return rgb


def _paths(cache_dir: Path, location: str) -> dict[str, Path]:
    return {
        "base": cache_dir / f"{location}_print_hillshade_base.png",
        "route": cache_dir / f"{location}_print_route.png",
        "water": cache_dir / f"{location}_print_water.png",
        "settings": cache_dir / f"{location}_hillshade_adjust.json",
        "out": cache_dir / f"{location}_print_hillshade.png",
    }


def _load_base_and_route(
    cache_dir: Path, location: str
) -> tuple[Image.Image, Image.Image | None, Image.Image | None]:
    """Return (base RGBA, route RGBA or None, water mask L or None), all at the base size."""
    paths = _paths(cache_dir, location)
    if not paths["base"].exists():
        if not paths["out"].exists():
            raise FileNotFoundError(
                f"{paths['base']} not found. Run: python maps_main.py \"{location}\""
            )
        # Older run: only the combined image exists. Use it as the base once so
        # adjustments don't stack; any route in it gets adjusted too until
        # maps_main.py is rerun.
        print(f"Note: no {paths['base'].name}; using {paths['out'].name} as the base. "
              f"Rerun maps_main.py to keep the route out of the adjustment.")
        Image.open(paths["out"]).save(paths["base"])
    base = Image.open(paths["base"]).convert("RGBA")
    route = Image.open(paths["route"]).convert("RGBA") if paths["route"].exists() else None
    if route is not None and route.size != base.size:
        route = route.resize(base.size, Image.Resampling.LANCZOS)
    water = Image.open(paths["water"]).convert("L") if paths["water"].exists() else None
    if water is not None and water.size != base.size:
        water = water.resize(base.size, Image.Resampling.NEAREST)
    return base, route, water


def _compose(base: Image.Image, route: Image.Image | None, brightness: float, contrast: float,
             water: Image.Image | None = None) -> Image.Image:
    img = apply_adjustments(base, brightness, contrast)
    if water is not None and (brightness, contrast) != (1.0, 1.0):
        img = Image.composite(base, img, water)  # water keeps its unadjusted color
    return Image.alpha_composite(img, route) if route is not None else img


def compose_print_hillshade(cache_dir: Path, location: str) -> Path:
    """Write <location>_print_hillshade.png = adjust(base) + route, using saved settings."""
    paths = _paths(cache_dir, location)
    base, route, water = _load_base_and_route(cache_dir, location)
    settings = load_adjustment_settings(paths["settings"])
    b = float(settings.get("brightness", 1.0))
    c = float(settings.get("contrast", 1.0))
    if (b, c) != (1.0, 1.0):
        print(f"Applying hillshade adjustments: brightness={b:.2f}, contrast={c:.2f}")
    _compose(base, route, b, c, water).save(paths["out"])
    return paths["out"]


def run_editor(
    location: str,
    cache_dir: Path,
    settings_path: Path | None = None,
) -> None:
    """Run the interactive tkinter editor for brightness/contrast adjustment."""
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    paths = _paths(cache_dir, location)
    settings_path = settings_path or paths["settings"]
    hillshade_path = paths["out"]
    try:
        original, route, water = _load_base_and_route(cache_dir, location)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return

    settings = load_adjustment_settings(settings_path)

    state = {
        "brightness": float(settings.get("brightness", 1.0)),
        "contrast": float(settings.get("contrast", 1.0)),
        "updating": False,
        "preview_size": None,
        "resize_job": None,
    }

    # Mid-size copies so refitting the preview on window resize stays quick.
    w, h = original.size
    work_scale = min(2000 / w, 2000 / h, 1.0)
    work_size = (max(1, int(w * work_scale)), max(1, int(h * work_scale)))
    work_original = original.resize(work_size, Image.Resampling.LANCZOS)
    work_route = route.resize(work_size, Image.Resampling.LANCZOS) if route is not None else None
    work_water = water.resize(work_size, Image.Resampling.NEAREST) if water is not None else None
    previews = {"original": None, "route": None, "water": None}

    def fit_preview(max_w: int, max_h: int) -> None:
        s = min(max_w / work_size[0], max_h / work_size[1], 1.0)
        size = (max(1, int(work_size[0] * s)), max(1, int(work_size[1] * s)))
        if size == state["preview_size"]:
            return
        state["preview_size"] = size
        previews["original"] = work_original.resize(size, Image.Resampling.LANCZOS)
        previews["route"] = (work_route.resize(size, Image.Resampling.LANCZOS)
                             if work_route is not None else None)
        previews["water"] = (work_water.resize(size, Image.Resampling.NEAREST)
                             if work_water is not None else None)

    def render_preview() -> Image.Image:
        if show_original.get():
            return _compose(previews["original"], previews["route"], 1.0, 1.0)
        return _compose(previews["original"], previews["route"], state["brightness"], state["contrast"],
                        previews["water"])

    def refresh_display() -> None:
        photo = ImageTk.PhotoImage(render_preview())
        image_label.configure(image=photo)
        image_label.image = photo
        _update_info()

    def _update_info() -> None:
        if show_original.get():
            info_var.set("Showing ORIGINAL (press 'o' to go back)")
        else:
            info_var.set(f"Brightness: {state['brightness']:.2f}   Contrast: {state['contrast']:.2f}")

    def on_brightness(value: str) -> None:
        if state["updating"]:
            return
        state["brightness"] = float(value)
        show_original.set(False)
        refresh_display()

    def on_contrast(value: str) -> None:
        if state["updating"]:
            return
        state["contrast"] = float(value)
        show_original.set(False)
        refresh_display()

    def toggle_original() -> None:
        show_original.set(not show_original.get())
        refresh_display()

    def reset_values() -> None:
        state["updating"] = True
        state["brightness"] = 1.0
        state["contrast"] = 1.0
        brightness_slider.set(1.0)
        contrast_slider.set(1.0)
        state["updating"] = False
        refresh_display()
        status_var.set("Reset to original values")
        root.after(2000, lambda: status_var.set(_default_status()))

    def save_result() -> None:
        _compose(original, route, state["brightness"], state["contrast"], water).save(hillshade_path)

        settings = {
            "brightness": state["brightness"],
            "contrast": state["contrast"],
        }
        save_adjustment_settings(settings_path, settings)

        status_var.set("Saved adjusted hillshade and settings")
        root.after(2500, lambda: status_var.set(_default_status()))
        print(f"Saved: {hillshade_path}")
        print(f"Settings saved to: {settings_path}")

    def on_key(event) -> None:
        if event.keysym in ("s", "Return"):
            save_result()
        elif event.keysym == "r":
            reset_values()
        elif event.keysym == "o":
            toggle_original()
        elif event.keysym == "q":
            root.quit()

    def _default_status() -> str:
        return "'o' before/after | 's' save | 'r' reset | 'q' quit"

    root = tk.Tk()
    root.title(f"Hillshade adjustment - {location}")
    root.bind("<KeyPress>", on_key)
    root.focus_set()
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    show_original = tk.BooleanVar(value=False)
    info_var = tk.StringVar()
    status_var = tk.StringVar(value=_default_status())

    # Preview on the left (grows with the window), controls on the right so the
    # buttons stay visible however tall the map is.
    main = ttk.Frame(root, padding=10)
    main.grid(row=0, column=0, sticky="nsew")
    main.columnconfigure(0, weight=1)
    main.rowconfigure(0, weight=1)

    image_frame = ttk.Frame(main)
    image_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
    image_frame.columnconfigure(0, weight=1)
    image_frame.rowconfigure(0, weight=1)
    image_label = ttk.Label(image_frame, anchor="center")
    image_label.grid(row=0, column=0, sticky="nsew")

    panel = ttk.Frame(main)
    panel.grid(row=0, column=1, sticky="n")

    ttk.Label(panel, textvariable=info_var, width=38).grid(row=0, column=0, sticky="w", pady=(0, 10))

    SLIDER_LEN = 280

    ttk.Label(panel, text="Brightness / exposure:").grid(row=1, column=0, sticky="w")
    brightness_slider = tk.Scale(
        panel, from_=0.2, to=2.0, orient=tk.HORIZONTAL, length=SLIDER_LEN,
        resolution=0.01, command=on_brightness,
    )
    brightness_slider.set(state["brightness"])
    brightness_slider.grid(row=2, column=0, sticky="ew", pady=(0, 6))

    ttk.Label(panel, text="Contrast:").grid(row=3, column=0, sticky="w")
    contrast_slider = tk.Scale(
        panel, from_=0.2, to=2.0, orient=tk.HORIZONTAL, length=SLIDER_LEN,
        resolution=0.01, command=on_contrast,
    )
    contrast_slider.set(state["contrast"])
    contrast_slider.grid(row=4, column=0, sticky="ew", pady=(0, 6))

    ttk.Checkbutton(panel, text="Show original (before tweaks)  [o]", variable=show_original,
                    command=refresh_display).grid(row=5, column=0, sticky="w", pady=(6, 0))

    actions = ttk.Frame(panel)
    actions.grid(row=6, column=0, pady=(14, 0), sticky="w")
    ttk.Button(actions, text="Save", command=save_result).grid(row=0, column=0, padx=(0, 5))
    ttk.Button(actions, text="Reset", command=reset_values).grid(row=0, column=1, padx=5)
    ttk.Button(actions, text="Quit", command=root.quit).grid(row=0, column=2, padx=5)

    ttk.Label(panel, textvariable=status_var, wraplength=SLIDER_LEN).grid(
        row=7, column=0, sticky="w", pady=(10, 0))

    # Initial size: fit the screen (minus room for the controls and menu bar).
    root.update_idletasks()
    panel_w = panel.winfo_reqwidth()
    max_w = max(200, min(900, root.winfo_screenwidth() - panel_w - 80))
    max_h = max(200, min(800, root.winfo_screenheight() - 220))
    fit_preview(max_w, max_h)
    root.minsize(panel_w + 240, panel.winfo_reqheight() + 30)

    def on_resize(event) -> None:
        # Debounce: refit once the user stops dragging.
        if state["resize_job"] is not None:
            root.after_cancel(state["resize_job"])
        state["resize_job"] = root.after(120, lambda: _refit(event.width, event.height))

    def _refit(fw: int, fh: int) -> None:
        state["resize_job"] = None
        before = state["preview_size"]
        fit_preview(max(50, fw - 4), max(50, fh - 4))
        if state["preview_size"] != before:
            refresh_display()

    refresh_display()
    # Pin the window size so a new preview image never resizes the window (which
    # would refit the preview again); from here on only the user's drag does.
    root.update_idletasks()
    root.geometry(f"{root.winfo_width()}x{root.winfo_height()}")
    image_label.grid_propagate(False)
    image_frame.grid_propagate(False)
    image_frame.bind("<Configure>", on_resize)
    root.mainloop()


def run_auto_accept(
    location: str,
    cache_dir: Path,
    settings_path: Path,
) -> int:
    """Apply saved adjustments non-interactively."""
    try:
        out = compose_print_hillshade(cache_dir, location)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    print(f"Saved: {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Adjust hillshade brightness and contrast.",
    )
    parser.add_argument(
        "location",
        help="Location name (must match a location that was run through maps_main.py)",
    )
    parser.add_argument(
        "--base-dir",
        default=str(DEFAULT_BASE_DIR),
        help=f"Base directory for cache (default: {DEFAULT_BASE_DIR})",
    )
    parser.add_argument(
        "--auto-accept",
        action="store_true",
        help="Apply saved adjustments non-interactively.",
    )
    args = parser.parse_args()
    
    base_dir = Path(args.base_dir)
    cache_dir = maps_root(base_dir) / args.location
    settings_path = cache_dir / f"{args.location}_hillshade_adjust.json"
    
    if not cache_dir.exists():
        print(f"Error: cache directory not found: {cache_dir}")
        print(f"Run maps_main.py {args.location} first.")
        return 1
    
    if args.auto_accept:
        return run_auto_accept(args.location, cache_dir, settings_path)
    
    run_editor(args.location, cache_dir, settings_path)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

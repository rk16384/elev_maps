"""
Drop shadow editor for mesh render images.

Run after the interactive mesh viewer. Loads a mesh_render_*.png (mostly white
with grayscale object), adds an adjustable light-gray drop shadow, and lets the
user save the composite at full resolution.

The interactive editor uses a downscaled preview (~800 px) for speed. Shadow offset
and blur are stored as fractions of image size so they scale with render resolution.
Press 's' to composite and save at the source mesh render size.

Usage:
    python drop_shadow_editor.py <name>
    python drop_shadow_editor.py <name> --auto-accept
    python drop_shadow_editor.py <name> --gpx   # gpx_mesh_render_* -> gpx_shadow_*

    Where <name> is a folder within /Volumes/sandisk1/data_cache/mountain_mesh_data/ (e.g., mt-baker).
    The script will find and use the most recent mesh_render_*.png in that folder.

Controls:
    - Sliders: Offset X, Offset Y, Blur (diffusion)
    - Arrow keys: Move shadow (same as sliders)
    - 's' or Return: Save full-resolution image with shadow
    - 'q' or close window: Quit
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageFilter

# Luminance threshold: pixels darker than this are "object" for the mask
OBJECT_LUMINANCE_THRESHOLD = 255
# Light gray for shadow (RGB)
SHADOW_COLOR = (200, 200, 200)
# Legacy default render size used to derive normalized defaults and migrate old JSON.
LEGACY_REF_WIDTH = 8192
LEGACY_REF_HEIGHT = 6135

DEFAULT_SHADOW_SETTINGS = {
    "offset_x_pct": 175 / LEGACY_REF_WIDTH,
    "offset_y_pct": 311 / LEGACY_REF_HEIGHT,
    "blur_pct": 52.59938837920489 / min(LEGACY_REF_WIDTH, LEGACY_REF_HEIGHT),
    "shadow_gray": 172,
}
BASE_DIR = Path("/Volumes/sandisk1/data_cache/mountain_mesh_data")
# Interactive preview cap; full-resolution composite runs only on save.
PREVIEW_MAX = 800


def allow_large_images() -> None:
    """Trust local mesh renders — disable Pillow's decompression bomb guard."""
    Image.MAX_IMAGE_PIXELS = None


def load_image(path: Path, *, max_dimension: int | None = None) -> Image.Image:
    """Load image as RGB. Optionally downscale so longest side <= max_dimension."""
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


def preview_scale(full_w: int, full_h: int, preview_max: int = PREVIEW_MAX) -> float:
    return min(preview_max / max(full_w, full_h), 1.0)


def build_object_mask(img: Image.Image) -> Image.Image:
    """Build a mask of non-white (object) pixels. Returns L mode 0/255."""
    import numpy as np
    arr = np.array(img)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    mask = (luminance < OBJECT_LUMINANCE_THRESHOLD).astype("uint8") * 255
    return Image.fromarray(mask, mode="L")


def build_image_mask(img: Image.Image, block_size: int = 1) -> Image.Image:
    """Build an image mask using flood-fill from edges with block-based sampling.
    
    This creates a closed polygon mask around the entire object by finding
    all background pixels connected to the image edges. Uses block averaging
    to prevent flood fill from leaking through small gaps.
    
    Args:
        img: Input image
        block_size: Size of pixel blocks for flood fill (default 15x15).
                   Gaps smaller than this won't let flood fill through.
    """
    import numpy as np
    from scipy import ndimage
    
    arr = np.array(img)
    h_orig, w_orig = arr.shape[:2]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    
    # Downsample luminance using block averaging
    # Pad to make dimensions divisible by block_size
    h_pad = (block_size - h_orig % block_size) % block_size
    w_pad = (block_size - w_orig % block_size) % block_size
    luminance_padded = np.pad(luminance, ((0, h_pad), (0, w_pad)), mode='edge')
    
    # Reshape and take mean of each block
    h_padded, w_padded = luminance_padded.shape
    h_blocks = h_padded // block_size
    w_blocks = w_padded // block_size
    
    luminance_blocks = luminance_padded.reshape(h_blocks, block_size, w_blocks, block_size)
    luminance_downsampled = luminance_blocks.mean(axis=(1, 3))
    
    # Create a binary image at block resolution: True where block is "background-like"
    is_background_color = luminance_downsampled >= OBJECT_LUMINANCE_THRESHOLD
    
    # Create edge mask at block resolution
    h_ds, w_ds = is_background_color.shape
    edge_mask = np.zeros((h_ds, w_ds), dtype=bool)
    edge_mask[0, :] = True
    edge_mask[-1, :] = True
    edge_mask[:, 0] = True
    edge_mask[:, -1] = True
    
    # Seeds: edge blocks that are background-colored
    seeds = edge_mask & is_background_color
    
    # Label connected components of background-colored blocks
    labeled, num_features = ndimage.label(is_background_color)
    
    # Find which labels touch the edges (are true background)
    edge_labels = set(labeled[seeds].flatten()) - {0}
    
    # Background is any block whose label is in edge_labels
    background_ds = np.isin(labeled, list(edge_labels))
    
    # Upscale back to original resolution
    background_upscaled = np.repeat(np.repeat(background_ds, block_size, axis=0), block_size, axis=1)
    # Crop back to original size
    background = background_upscaled[:h_orig, :w_orig]
    
    # Object mask is everything NOT background
    mask = (~background).astype("uint8") * 255
    return Image.fromarray(mask, mode="L")


def offset_mask(mask: Image.Image, dx: int, dy: int) -> Image.Image:
    """Shift mask by (dx, dy); pixels that shift off edge are lost (0)."""
    w, h = mask.size
    out = Image.new("L", (w, h), 0)
    if dx == 0 and dy == 0:
        return mask.copy()
    box_src = (
        max(0, -dx),
        max(0, -dy),
        min(w, w - dx),
        min(h, h - dy),
    )
    box_dst = (
        max(0, dx),
        max(0, dy),
        max(0, dx) + box_src[2] - box_src[0],
        max(0, dy) + box_src[3] - box_src[1],
    )
    if box_src[2] <= box_src[0] or box_src[3] <= box_src[1]:
        return out
    out.paste(mask.crop(box_src), box_dst)
    return out


def shadow_padding(offset_x: int, offset_y: int, blur_radius: float) -> tuple[int, int]:
    """Per-axis padding (px) needed so the offset, blurred shadow never clips.

    Room is reserved for the mask shift plus enough clear margin that PIL's
    GaussianBlur kernel is not truncated at the canvas edge (~8 radii).
    """
    blur_pad = int(max(0.0, float(blur_radius)) * 8.0) + 32
    pad_x = abs(int(offset_x)) + blur_pad
    pad_y = abs(int(offset_y)) + blur_pad
    return pad_x, pad_y


def build_shadow_layer(
    original: Image.Image,
    mask: Image.Image,
    offset_x: int,
    offset_y: int,
    blur_radius: float,
    shadow_gray: int = 200,
) -> tuple[Image.Image, tuple[int, int]]:
    """Build shadow layer: white bg with gray blurred shadow.

    The layer is rendered on a canvas padded by :func:`shadow_padding` so the
    offset + blurred shadow fades to white before the edge instead of being
    clipped. Returns ``(shadow_layer, (pad_x, pad_y))`` where ``(pad_x, pad_y)``
    is the inset at which the original object should be pasted.
    """
    w, h = original.size
    pad_x, pad_y = shadow_padding(offset_x, offset_y, blur_radius)
    cw, ch = w + 2 * pad_x, h + 2 * pad_y

    # Place the object mask on the padded canvas, then apply the user offset.
    padded_mask = Image.new("L", (cw, ch), 0)
    padded_mask.paste(mask, (pad_x, pad_y))
    shifted = offset_mask(padded_mask, offset_x, offset_y)
    if blur_radius > 0.5:
        shifted = shifted.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    shadow_layer = Image.new("RGB", (cw, ch), (255, 255, 255))
    shadow_color = (shadow_gray, shadow_gray, shadow_gray)
    gray_img = Image.new("RGB", (cw, ch), shadow_color)
    shadow_layer.paste(gray_img, (0, 0), mask=shifted)
    return shadow_layer, (pad_x, pad_y)


def composite_with_shadow(
    original: Image.Image,
    offset_x: int,
    offset_y: int,
    blur_radius: float,
    shadow_gray: int = 200,
) -> Image.Image:
    """Full pipeline: object mask for shadow, image mask for compositing."""
    shadow_mask = build_object_mask(original)
    image_mask = build_image_mask(original)
    shadow_layer, (pad_x, pad_y) = build_shadow_layer(
        original, shadow_mask, offset_x, offset_y, blur_radius, shadow_gray
    )
    result = shadow_layer.copy()
    result.paste(original, (pad_x, pad_y), mask=image_mask)
    return result


def load_mesh_settings(settings_path: Path) -> dict:
    """Load mesh settings JSON if present, otherwise return empty dict."""
    if not settings_path.exists():
        return {}
    try:
        with open(settings_path, "r") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def normalize_shadow_settings(raw: dict | None) -> dict:
    """Return shadow settings as fractions of image width/height (resolution-independent)."""
    settings = DEFAULT_SHADOW_SETTINGS.copy()
    if not isinstance(raw, dict):
        return settings

    if isinstance(raw.get("offset_x_pct"), (int, float)):
        settings["offset_x_pct"] = float(raw["offset_x_pct"])
    if isinstance(raw.get("offset_y_pct"), (int, float)):
        settings["offset_y_pct"] = float(raw["offset_y_pct"])
    if isinstance(raw.get("blur_pct"), (int, float)):
        settings["blur_pct"] = float(raw["blur_pct"])

    # Migrate legacy absolute-pixel settings using stored or default reference size.
    ref_w = int(raw.get("reference_width", LEGACY_REF_WIDTH))
    ref_h = int(raw.get("reference_height", LEGACY_REF_HEIGHT))
    ref_min = max(1, min(ref_w, ref_h))
    if "offset_x_pct" not in raw and isinstance(raw.get("offset_x"), (int, float)):
        settings["offset_x_pct"] = float(raw["offset_x"]) / ref_w
    if "offset_y_pct" not in raw and isinstance(raw.get("offset_y"), (int, float)):
        settings["offset_y_pct"] = float(raw["offset_y"]) / ref_h
    if "blur_pct" not in raw and isinstance(raw.get("blur_radius"), (int, float)):
        settings["blur_pct"] = float(raw["blur_radius"]) / ref_min

    if isinstance(raw.get("shadow_gray"), (int, float)):
        settings["shadow_gray"] = int(raw["shadow_gray"])
    settings["shadow_gray"] = max(0, min(255, settings["shadow_gray"]))
    return settings


def shadow_settings_to_pixels(
    settings: dict,
    image_width: int,
    image_height: int,
) -> dict:
    """Convert normalized shadow settings to pixel values for a given image size."""
    width = max(1, int(image_width))
    height = max(1, int(image_height))
    min_side = min(width, height)
    return {
        "offset_x": int(round(float(settings["offset_x_pct"]) * width)),
        "offset_y": int(round(float(settings["offset_y_pct"]) * height)),
        "blur_radius": float(settings["blur_pct"]) * min_side,
        "shadow_gray": int(settings["shadow_gray"]),
    }


def parse_shadow_settings(mesh_settings: dict, image_width: int, image_height: int) -> dict:
    """Return shadow settings in pixels for the given image dimensions."""
    normalized = normalize_shadow_settings(mesh_settings.get("shadow_settings"))
    pixels = shadow_settings_to_pixels(normalized, image_width, image_height)
    pixels.update(normalized)
    return pixels


def save_shadow_settings(
    settings_path: Path,
    state: dict,
    *,
    image_width: int,
    image_height: int,
) -> None:
    """Persist resolution-independent shadow settings into mesh_settings.json."""
    mesh_settings = load_mesh_settings(settings_path)
    mesh_settings["shadow_settings"] = {
        "offset_x_pct": float(state["offset_x_pct"]),
        "offset_y_pct": float(state["offset_y_pct"]),
        "blur_pct": float(state["blur_pct"]),
        "shadow_gray": int(state["shadow_gray"]),
        "reference_width": int(image_width),
        "reference_height": int(image_height),
    }
    with open(settings_path, "w") as handle:
        json.dump(mesh_settings, handle, indent=2)


def run_editor(image_path: Path, settings_path: Path) -> None:
    """Run the tkinter GUI for adjusting and saving the drop shadow."""
    import tkinter as tk
    from tkinter import ttk

    allow_large_images()
    with Image.open(image_path) as probe:
        full_w, full_h = probe.size

    # Lightweight preview assets — full-res composite only on save.
    scale = preview_scale(full_w, full_h)
    preview_img = load_image(image_path, max_dimension=PREVIEW_MAX)
    shadow_mask = build_object_mask(preview_img)
    image_mask = build_image_mask(preview_img)

    # Slider ranges scale with image size so shadow tuning stays proportional.
    offset_range_x = max(50, int(round(0.061 * full_w)))
    offset_range_y = max(50, int(round(0.082 * full_h)))
    blur_max = max(10.0, min(full_w, full_h) * 0.0165)
    arrow_step_x = max(1, int(round(0.00037 * full_w)))
    arrow_step_y = max(1, int(round(0.00049 * full_h)))

    mesh_settings = load_mesh_settings(settings_path)
    norm = normalize_shadow_settings(mesh_settings.get("shadow_settings"))

    state = {
        "offset_x_pct": float(norm["offset_x_pct"]),
        "offset_y_pct": float(norm["offset_y_pct"]),
        "blur_pct": float(norm["blur_pct"]),
        "shadow_gray": int(norm["shadow_gray"]),
        "preview": preview_img,
        "shadow_mask": shadow_mask,
        "image_mask": image_mask,
        "preview_scale": scale,
    }

    def full_res_pixels() -> dict:
        return shadow_settings_to_pixels(state, full_w, full_h)

    def preview_shadow_params() -> tuple[int, int, float]:
        px = shadow_settings_to_pixels(state, full_w, full_h)
        s = state["preview_scale"]
        return (
            int(round(px["offset_x"] * s)),
            int(round(px["offset_y"] * s)),
            px["blur_radius"] * s,
        )

    def recompute_preview() -> Image.Image:
        px, py, blur = preview_shadow_params()
        shadow_layer, (pad_x, pad_y) = build_shadow_layer(
            state["preview"],
            state["shadow_mask"],
            px,
            py,
            blur,
            state["shadow_gray"],
        )
        result = shadow_layer.copy()
        result.paste(state["preview"], (pad_x, pad_y), mask=state["image_mask"])
        return result

    def update_display() -> None:
        comp = recompute_preview()
        from PIL import ImageTk
        photo = ImageTk.PhotoImage(comp)
        label.configure(image=photo)
        label.image = photo

    def on_offset_x(v: float) -> None:
        state["offset_x_pct"] = float(v) / full_w
        update_display()

    def on_offset_y(v: float) -> None:
        state["offset_y_pct"] = float(v) / full_h
        update_display()

    def on_blur(v: float) -> None:
        state["blur_pct"] = float(v) / min(full_w, full_h)
        update_display()

    def on_shadow_gray(v: float) -> None:
        # Invert: slider 0=light (gray 255), slider 255=dark (gray 0)
        state["shadow_gray"] = 255 - int(float(v))
        update_display()

    def on_key(event: tk.Event) -> None:
        px = full_res_pixels()
        if event.keysym == "Left":
            px["offset_x"] = max(-offset_range_x, px["offset_x"] - arrow_step_x)
            state["offset_x_pct"] = px["offset_x"] / full_w
            slider_x.set(px["offset_x"])
        elif event.keysym == "Right":
            px["offset_x"] = min(offset_range_x, px["offset_x"] + arrow_step_x)
            state["offset_x_pct"] = px["offset_x"] / full_w
            slider_x.set(px["offset_x"])
        elif event.keysym == "Up":
            px["offset_y"] = max(-offset_range_y, px["offset_y"] - arrow_step_y)
            state["offset_y_pct"] = px["offset_y"] / full_h
            slider_y.set(px["offset_y"])
        elif event.keysym == "Down":
            px["offset_y"] = min(offset_range_y, px["offset_y"] + arrow_step_y)
            state["offset_y_pct"] = px["offset_y"] / full_h
            slider_y.set(px["offset_y"])
        elif event.keysym in ("s", "Return"):
            save_result()
            return
        elif event.keysym == "q":
            root.quit()
            return
        update_display()

    def save_result() -> None:
        status_var.set("Saving full-resolution shadow…")
        root.update_idletasks()
        full_original = load_image(image_path)
        px = full_res_pixels()
        out = composite_with_shadow(
            full_original,
            px["offset_x"],
            px["offset_y"],
            px["blur_radius"],
            px["shadow_gray"],
        )
        out_path = shadow_output_path(image_path)
        out.save(out_path)
        save_shadow_settings(settings_path, state, image_width=full_w, image_height=full_h)
        status_var.set(f"Saved: {out_path.name} ({out.size[0]}x{out.size[1]})")
        root.after(5000, lambda: status_var.set("Press 's' or Enter to save | Arrow keys move shadow"))

    root = tk.Tk()
    root.title("Drop shadow editor")
    root.bind("<KeyPress>", on_key)
    root.focus_set()

    main = ttk.Frame(root, padding=10)
    main.grid(row=0, column=0, sticky="nsew")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    # Preview (already at PREVIEW_MAX scale)
    initial = recompute_preview()
    from PIL import ImageTk
    photo = ImageTk.PhotoImage(initial)
    label = ttk.Label(main, image=photo)
    label.image = photo
    label.grid(row=0, column=0, columnspan=2, pady=(0, 10))

    if scale < 1.0:
        ttk.Label(
            main,
            text=f"Preview at {scale * 100:.0f}% — save writes full {full_w}x{full_h} output",
        ).grid(row=6, column=0, columnspan=2, pady=(0, 4))

    initial_px = full_res_pixels()

    # Sliders (values shown/applied at full resolution, stored as fractions)
    ttk.Label(main, text="Offset X (left/right):").grid(row=1, column=0, sticky="w", pady=2)
    slider_x = ttk.Scale(
        main,
        from_=-offset_range_x,
        to=offset_range_x,
        orient=tk.HORIZONTAL,
        length=300,
        command=lambda v: on_offset_x(v),
    )
    slider_x.set(initial_px["offset_x"])
    slider_x.grid(row=1, column=1, sticky="ew", pady=2)

    ttk.Label(main, text="Offset Y (up/down):").grid(row=2, column=0, sticky="w", pady=2)
    slider_y = ttk.Scale(
        main,
        from_=-offset_range_y,
        to=offset_range_y,
        orient=tk.HORIZONTAL,
        length=300,
        command=lambda v: on_offset_y(v),
    )
    slider_y.set(initial_px["offset_y"])
    slider_y.grid(row=2, column=1, sticky="ew", pady=2)

    ttk.Label(main, text="Blur (diffusion):").grid(row=3, column=0, sticky="w", pady=2)
    slider_blur = ttk.Scale(
        main,
        from_=0,
        to=blur_max,
        orient=tk.HORIZONTAL,
        length=300,
        command=lambda v: on_blur(v),
    )
    slider_blur.set(initial_px["blur_radius"])
    slider_blur.grid(row=3, column=1, sticky="ew", pady=2)

    ttk.Label(main, text="Shadow darkness:").grid(row=4, column=0, sticky="w", pady=2)
    slider_gray = ttk.Scale(
        main,
        from_=0,
        to=255,
        orient=tk.HORIZONTAL,
        length=300,
        command=lambda v: on_shadow_gray(v),
    )
    # Invert for display: gray 180 -> slider position 75
    slider_gray.set(255 - state["shadow_gray"])
    slider_gray.grid(row=4, column=1, sticky="ew", pady=2)

    main.columnconfigure(1, weight=1)

    status_var = tk.StringVar(value="Press 's' or Enter to save | Arrow keys move shadow | 'q' to quit")
    ttk.Label(main, textvariable=status_var).grid(row=5, column=0, columnspan=2, pady=10)

    root.mainloop()


def run_auto_accept(image_path: Path, settings_path: Path) -> None:
    """Save a shadow image using persisted settings (or defaults if missing)."""
    allow_large_images()
    with Image.open(image_path) as probe:
        full_w, full_h = probe.size

    mesh_settings = load_mesh_settings(settings_path)
    raw_shadow = mesh_settings.get("shadow_settings")
    norm = normalize_shadow_settings(raw_shadow)
    shadow_settings = parse_shadow_settings(mesh_settings, full_w, full_h)

    # Upgrade legacy pixel-only settings to proportional storage.
    if isinstance(raw_shadow, dict) and "offset_x_pct" not in raw_shadow:
        save_shadow_settings(
            settings_path,
            norm,
            image_width=full_w,
            image_height=full_h,
        )

    original = load_image(image_path)
    out = composite_with_shadow(
        original,
        int(shadow_settings["offset_x"]),
        int(shadow_settings["offset_y"]),
        float(shadow_settings["blur_radius"]),
        int(shadow_settings["shadow_gray"]),
    )
    out_path = shadow_output_path(image_path)
    out.save(out_path)
    print(f"Saved: {out_path.name}")


def shadow_output_path(image_path: Path) -> Path:
    """shadow_<stem>.png, or gpx_shadow_<rest>.png for gpx_mesh_render_* inputs."""
    stem = image_path.stem
    if stem.startswith("gpx_"):
        return image_path.parent / f"gpx_shadow_{stem[len('gpx_'):]}.png"
    return image_path.parent / f"shadow_{stem}.png"


def find_most_recent_mesh_render(folder: Path, gpx: bool = False) -> Path | None:
    """Find the most recent mesh_render_*.png (or gpx_mesh_render_*.png) in the folder."""
    pattern = "gpx_mesh_render_*.png" if gpx else "mesh_render_*.png"
    renders = list(folder.glob(pattern))
    if not renders:
        return None
    # Sort by modification time, most recent last
    renders.sort(key=lambda p: p.stat().st_mtime)
    return renders[-1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Add an adjustable drop shadow to a mesh render image.",
    )
    parser.add_argument(
        "name",
        nargs="?",
        default="tetons",
        help="Folder name within /Volumes/sandisk1/data_cache/mountain_mesh_data/ (e.g., mt-baker)",
    )
    parser.add_argument(
        "--auto-accept",
        action="store_true",
        help="Run non-interactively and save output using persisted shadow settings.",
    )
    parser.add_argument(
        "--gpx",
        action="store_true",
        help="Use the latest gpx_mesh_render_*.png and save as gpx_shadow_*.png.",
    )
    args = parser.parse_args()
    
    # Build path to the mountain_mesh_data folder
    mesh_folder = BASE_DIR / args.name
    settings_path = mesh_folder / "mesh_settings.json"
    
    if not mesh_folder.exists():
        print(f"Error: folder not found: {mesh_folder}")
        return 1
    
    # Find most recent mesh render
    path = find_most_recent_mesh_render(mesh_folder, gpx=args.gpx)
    if path is None:
        pattern = "gpx_mesh_render_*.png" if args.gpx else "mesh_render_*.png"
        print(f"Error: no {pattern} found in {mesh_folder}")
        return 1
    
    print(f"Using: {path.name}")
    if args.auto_accept:
        run_auto_accept(path, settings_path)
    else:
        run_editor(path, settings_path)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

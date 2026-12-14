#!/usr/bin/env python3
"""
Composite a mountain's print image into every frame mask for a ratio.

Picks the print_<name>_WxH.png whose size reduces to the requested ratio
(e.g. 5x4 -> print_<name>_10x8.png), optionally opens a GUI to save a square
zoomed-in crop, then runs make_mockups.py for every mask in
/Volumes/sandisk1/gradientbounds/frame_masks/<ratio>/.

Example:
    python place_mountain.py mt-baker 5x4
    python place_mountain.py mt-baker 5x4 --no-zoom
    python place_mountain.py mt-baker 5x4 --zoom-only
    python place_mountain.py timp-east 5x4 --gpx   # GPX trail version
    python place_mountain.py "St. George Marathon" 3x4   # map from maps_print_layout
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from gb_paths import frame_masks_root, mockups_dir, maps_root, mountains_root, outputs_dir

MOUNTAIN_ROOT = mountains_root()
MAPS_ROOT = maps_root()
SEARCH_ROOTS = (MOUNTAIN_ROOT, MAPS_ROOT)
MASK_ROOT = frame_masks_root()
SUPPORTED_MASK_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
RATIO_PATTERN = re.compile(r"(\d+)x(\d+)")
PRINT_SIZE_PATTERN = re.compile(r"_(\d+)x(\d+)$")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Place the mountain's print image matching the requested ratio "
            "into all frame masks for that ratio."
        )
    )
    parser.add_argument(
        "mountain",
        help=(
            "Mountain slug (e.g. mt-baker) or map location name "
            "(e.g. 'St. George Marathon'); searched in gradientbounds/mountains/ then gradientbounds/maps/."
        ),
    )
    parser.add_argument("ratio", help="Ratio folder name, e.g. 5x4")
    parser.add_argument(
        "--no-zoom",
        action="store_true",
        help="Skip the interactive square zoom-crop selector.",
    )
    parser.add_argument(
        "--zoom-only",
        action="store_true",
        help="Only run the zoom-crop selector; skip the frame mockups.",
    )
    parser.add_argument(
        "--zoom-size",
        type=int,
        default=0,
        help="Resize the zoom crop to this many pixels square (default: keep native resolution).",
    )
    parser.add_argument(
        "--output-suffix",
        default="_realistic",
        help="Output folder suffix: <mountain>/<ratio><suffix>. Use '' to write to <ratio>/.",
    )
    parser.add_argument(
        "--classic",
        action="store_true",
        help="Use the original flat compositor instead of the photoreal one.",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="Skip writing old|new side-by-side images to <ratio>_compare/.",
    )
    parser.add_argument(
        "--gpx",
        action="store_true",
        help=(
            "Use the gpx_print_*.png images; outputs go to gpx_<ratio><suffix>/ "
            "with gpx_ file names."
        ),
    )
    return parser


def _mask_overrides(mask_dir: Path, mask_path: Path) -> list[str]:
    """CLI flags from optional frame_masks/<ratio>/mask_settings.json.

    Format: {"masking.008.jpeg": {"shadow-strength": 0.3, "glass": 0.04}, "*": {...}}
    """
    settings_file = mask_dir / "mask_settings.json"
    if not settings_file.is_file():
        return []
    data = json.loads(settings_file.read_text())
    merged = {**data.get("*", {}), **data.get(mask_path.name, {})}
    flags: list[str] = []
    for key, value in merged.items():
        if isinstance(value, bool):
            if value:
                flags.append(f"--{key}")
        else:
            flags += [f"--{key}", str(value)]
    return flags


def _write_compare(old_path: Path, new_path: Path, compare_path: Path) -> None:
    from PIL import Image

    old, new = Image.open(old_path).convert("RGB"), Image.open(new_path).convert("RGB")
    if old.size != new.size:
        old = old.resize(new.size)
    gap = 24
    canvas = Image.new("RGB", (new.width * 2 + gap, new.height), "white")
    canvas.paste(old, (0, 0))
    canvas.paste(new, (new.width + gap, 0))
    canvas.save(compare_path)


def _existing_dir(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"{label} directory not found: {resolved}")
    return resolved


def _find_subject_dir(name: str) -> Path:
    """Locate a mountain (mesh) or map (maps_print_layout) folder by name."""
    for root in SEARCH_ROOTS:
        candidate = (root / name).expanduser()
        if candidate.is_dir():
            return candidate.resolve()
    tried = ", ".join(str(root / name) for root in SEARCH_ROOTS)
    raise FileNotFoundError(f"No mountain or map folder found. Tried: {tried}")


def _parse_ratio(ratio: str) -> tuple[int, int]:
    match = RATIO_PATTERN.fullmatch(ratio.strip().lower())
    if not match:
        raise ValueError(f"Invalid ratio '{ratio}'. Expected WIDTHxHEIGHT, e.g. 5x4.")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid ratio '{ratio}': dimensions must be positive.")
    return width, height


def _reduce_ratio(width: int, height: int) -> tuple[int, int]:
    divisor = math.gcd(width, height)
    return width // divisor, height // divisor


def _print_image_for_ratio(mountain_dir: Path, ratio: str, gpx: bool = False) -> Path:
    """Find the print_*_WxH.png whose dimensions reduce to the requested ratio.

    e.g. ratio 5x4 matches print_snowbasin_10x8.png. If several sizes share the
    ratio, the largest print size wins. ``gpx`` uses gpx_print_*.png instead.
    """
    target = _reduce_ratio(*_parse_ratio(ratio))
    matches: list[tuple[int, Path]] = []
    available: list[str] = []
    for file_path in outputs_dir(mountain_dir).glob("gpx_print_*.png" if gpx else "print_*.png"):
        if file_path.name.startswith("._"):
            continue
        size_match = PRINT_SIZE_PATTERN.search(file_path.stem)
        if not size_match:
            continue
        width, height = int(size_match.group(1)), int(size_match.group(2))
        available.append(f"{width}x{height}")
        if _reduce_ratio(width, height) == target:
            matches.append((width * height, file_path))

    if not matches:
        found = ", ".join(sorted(available)) or "none"
        kind = "gpx print" if gpx else "print"
        raise FileNotFoundError(
            f"No {kind} image in {outputs_dir(mountain_dir)} matches ratio {ratio} "
            f"(reduced {target[0]}x{target[1]}). Available sizes: {found}."
        )
    matches.sort(key=lambda item: (item[0], item[1].stat().st_mtime), reverse=True)
    return matches[0][1]


def _mask_files(mask_dir: Path) -> list[Path]:
    files = sorted(
        [
            file_path
            for file_path in mask_dir.iterdir()
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_MASK_EXTENSIONS
        ],
        key=lambda file_path: file_path.name.lower(),
    )
    if not files:
        raise FileNotFoundError(
            f"No supported mask images found in {mask_dir}. "
            f"Supported extensions: {', '.join(sorted(SUPPORTED_MASK_EXTENSIONS))}"
        )
    return files


def _output_path(output_dir: Path, print_image: Path, mask_path: Path) -> Path:
    safe_mask_stem = mask_path.stem.replace(" ", "_")
    return output_dir / f"{print_image.stem}__{safe_mask_stem}.png"


def _select_square_crop(print_image: Path) -> tuple[int, int, int] | None:
    """Open an interactive window to pick a square region of the print.

    Click-drag to draw a square (side = larger of the drag extents), drag inside
    it to move, scroll to resize, Enter/s to save, Esc/q to skip.
    Returns (left, top, side) in full-resolution pixels, or None if skipped.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(print_image) as img:
        full_img = img.convert("RGB")
    full_w, full_h = full_img.size
    preview = full_img.copy()
    preview.thumbnail((2000, 2000))
    scale = full_w / preview.width
    pw, ph = preview.size
    max_side = min(pw, ph)

    state: dict = {"sq": None, "mode": None, "anchor": None, "offset": None, "done": False}

    fig, (ax, zax) = plt.subplots(
        1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [pw / ph, 1]}
    )
    fig.canvas.manager.set_window_title(f"Zoom crop: {print_image.name}")
    ax.imshow(preview)
    ax.set_axis_off()
    zax.set_axis_off()
    zax.set_title("Crop preview (full resolution on release)", fontsize=10)
    zoom_artist = None

    def update_preview(full_res: bool) -> None:
        nonlocal zoom_artist
        if state["sq"] is None:
            return
        x, y, side = state["sq"]
        if full_res:
            fs = min(int(round(side * scale)), full_w, full_h)
            l = min(max(0, int(round(x * scale))), full_w - fs)
            t = min(max(0, int(round(y * scale))), full_h - fs)
            crop = full_img.crop((l, t, l + fs, t + fs))
            if fs > 1200:
                crop = crop.resize((1200, 1200), Image.LANCZOS)
        else:
            crop = preview.crop((int(x), int(y), int(x + side), int(y + side)))
        if zoom_artist is None:
            zoom_artist = zax.imshow(crop)
        else:
            zoom_artist.set_data(crop)
            zoom_artist.set_extent((-0.5, crop.width - 0.5, crop.height - 0.5, -0.5))
        zax.set_xlim(-0.5, crop.width - 0.5)
        zax.set_ylim(crop.height - 0.5, -0.5)
        fig.canvas.draw_idle()

    ax.set_title(
        "Drag to draw square · drag inside to move · scroll to resize\n"
        "Enter/s = save   Esc/q = skip",
        fontsize=10,
    )
    rect = Rectangle((0, 0), 0, 0, fill=False, edgecolor="red", linewidth=2, visible=False)
    ax.add_patch(rect)
    info = fig.text(0.5, 0.01, "", ha="center", fontsize=9)

    def clamp(x: float, y: float, side: float) -> tuple[float, float, float]:
        side = max(4.0, min(side, max_side))
        x = min(max(0.0, x), pw - side)
        y = min(max(0.0, y), ph - side)
        return x, y, side

    def redraw() -> None:
        if state["sq"] is None:
            return
        x, y, side = state["sq"]
        rect.set_bounds(x, y, side, side)
        rect.set_visible(True)
        px = int(round(side * scale))
        info.set_text(f"Crop: {px}x{px} px of {full_w}x{full_h}")
        fig.canvas.draw_idle()

    def inside(x: float, y: float) -> bool:
        if state["sq"] is None:
            return False
        sx, sy, side = state["sq"]
        return sx <= x <= sx + side and sy <= y <= sy + side

    def on_press(event) -> None:
        if event.inaxes != ax or event.xdata is None:
            return
        if inside(event.xdata, event.ydata):
            sx, sy, _ = state["sq"]
            state["mode"] = "move"
            state["offset"] = (event.xdata - sx, event.ydata - sy)
        else:
            state["mode"] = "draw"
            state["anchor"] = (event.xdata, event.ydata)

    def on_motion(event) -> None:
        if state["mode"] is None or event.inaxes != ax or event.xdata is None:
            return
        if state["mode"] == "move":
            _, _, side = state["sq"]
            ox, oy = state["offset"]
            state["sq"] = clamp(event.xdata - ox, event.ydata - oy, side)
        else:
            ax0, ay0 = state["anchor"]
            dx, dy = event.xdata - ax0, event.ydata - ay0
            side = max(abs(dx), abs(dy))
            x = ax0 if dx >= 0 else ax0 - side
            y = ay0 if dy >= 0 else ay0 - side
            state["sq"] = clamp(x, y, side)
        redraw()
        update_preview(full_res=False)

    def on_release(event) -> None:
        if state["mode"] is not None:
            update_preview(full_res=True)
        state["mode"] = None

    def on_scroll(event) -> None:
        if state["sq"] is None:
            return
        x, y, side = state["sq"]
        factor = 1.1 if event.button == "up" else 1 / 1.1
        new_side = side * factor
        cx, cy = x + side / 2, y + side / 2
        state["sq"] = clamp(cx - new_side / 2, cy - new_side / 2, new_side)
        redraw()
        update_preview(full_res=True)

    def on_key(event) -> None:
        if event.key in ("enter", "s"):
            if state["sq"] is not None:
                state["done"] = True
                plt.close(fig)
        elif event.key in ("escape", "q"):
            state["sq"] = None
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()

    if not state["done"] or state["sq"] is None:
        return None
    x, y, side = state["sq"]
    full_side = min(int(round(side * scale)), full_w, full_h)
    left = min(max(0, int(round(x * scale))), full_w - full_side)
    top = min(max(0, int(round(y * scale))), full_h - full_side)
    return left, top, full_side


def make_zoom_crop(print_image: Path, output_dir: Path, zoom_size: int = 0) -> Path | None:
    from PIL import Image

    selection = _select_square_crop(print_image)
    if selection is None:
        print("Zoom crop skipped.")
        return None
    left, top, side = selection
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(print_image) as img:
        crop = img.crop((left, top, left + side, top + side))
        if zoom_size > 0 and zoom_size != side:
            crop = crop.resize((zoom_size, zoom_size), Image.LANCZOS)
        output_path = output_dir / f"{print_image.stem}__zoom.png"
        crop.save(output_path)
    print(f"Zoom crop ({side}px square at {left},{top}) saved: {output_path}")
    return output_path


def run_for_mountain(
    mountain: str,
    ratio: str,
    zoom: bool = True,
    zoom_only: bool = False,
    zoom_size: int = 0,
    output_suffix: str = "_realistic",
    photoreal: bool = True,
    compare: bool = True,
    gpx: bool = False,
) -> int:
    project_root = Path(__file__).resolve().parent
    make_mockups_script = project_root / "make_mockups.py"
    if not make_mockups_script.is_file():
        raise FileNotFoundError(f"Required script not found: {make_mockups_script}")

    mountain_dir = _find_subject_dir(mountain)
    mask_dir = _existing_dir(MASK_ROOT / ratio, "Mask ratio")
    print_image = _print_image_for_ratio(mountain_dir, ratio, gpx=gpx)

    prefix = "gpx_" if gpx else ""
    mockup_root = mockups_dir(mountain_dir)
    baseline_dir = mockup_root / f"{prefix}{ratio}"
    output_dir = mockup_root / f"{prefix}{ratio}{output_suffix}"
    compare_dir = mockup_root / f"{prefix}{ratio}_compare"
    compare = compare and bool(output_suffix) and photoreal
    output_dir.mkdir(parents=True, exist_ok=True)

    if zoom or zoom_only:
        make_zoom_crop(print_image, output_dir, zoom_size)
        if zoom_only:
            return 0

    masks = _mask_files(mask_dir)

    print(f"Mountain: {mountain}")
    print(f"Ratio: {ratio}")
    print(f"Print image: {print_image}")
    print(f"Masks found: {len(masks)}")
    print(f"Output directory: {output_dir}")

    failures: list[tuple[Path, str]] = []
    for index, mask_path in enumerate(masks, start=1):
        output_path = _output_path(output_dir, print_image, mask_path)
        cmd = [
            sys.executable,
            str(make_mockups_script),
            "--image",
            str(print_image),
            "--mockup",
            str(mask_path),
            "--output",
            str(output_path),
        ]
        if photoreal:
            cmd += ["--photoreal", *_mask_overrides(mask_dir, mask_path)]
        print(f"[{index}/{len(masks)}] Processing mask: {mask_path.name}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            error_text = (result.stderr or result.stdout or "").strip()
            failures.append((mask_path, error_text or "Unknown error"))
            print(f"  Failed: {mask_path.name}")
            continue
        print(f"  Saved: {output_path.name}")
        baseline = baseline_dir / output_path.name
        if compare and baseline.is_file():
            compare_dir.mkdir(parents=True, exist_ok=True)
            _write_compare(baseline, output_path, compare_dir / output_path.name)

    success_count = len(masks) - len(failures)
    print(
        f"Finished {mountain} ({ratio}): {success_count} succeeded, {len(failures)} failed."
    )
    if failures:
        for mask_path, reason in failures:
            print(f"  - {mask_path.name}: {reason}")
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return run_for_mountain(
            args.mountain,
            args.ratio,
            zoom=not args.no_zoom,
            zoom_only=args.zoom_only,
            zoom_size=args.zoom_size,
            output_suffix=args.output_suffix,
            photoreal=not args.classic,
            compare=not args.no_compare,
            gpx=args.gpx,
        )
    except Exception as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

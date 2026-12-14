"""
Create framed room mockups by replacing a magenta placeholder.

This module can be imported by other code or executed as a CLI script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage


def _validate_path(path_value: str | Path, label: str) -> Path:
    path = Path(path_value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def _find_magenta_component(
    mockup_rgb: Image.Image,
    lower_hsv: Sequence[int],
    upper_hsv: Sequence[int],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    hsv = np.asarray(mockup_rgb.convert("HSV"), dtype=np.uint8)
    h = hsv[..., 0]
    s = hsv[..., 1]
    v = hsv[..., 2]

    h_min, s_min, v_min = [int(x) for x in lower_hsv]
    h_max, s_max, v_max = [int(x) for x in upper_hsv]

    if h_min <= h_max:
        h_ok = (h >= h_min) & (h <= h_max)
    else:
        # Hue wraparound support (e.g. 250..20).
        h_ok = (h >= h_min) | (h <= h_max)

    raw_mask = h_ok & (s >= s_min) & (s <= s_max) & (v >= v_min) & (v <= v_max)

    structure = np.ones((3, 3), dtype=bool)
    cleaned = ndimage.binary_opening(raw_mask, structure=structure, iterations=1)
    cleaned = ndimage.binary_closing(cleaned, structure=structure, iterations=2)
    cleaned = ndimage.binary_fill_holes(cleaned)

    labels, count = ndimage.label(cleaned)
    if count == 0:
        raise ValueError(
            "Could not find a magenta placeholder mask. "
            "Try adjusting --lower-hsv/--upper-hsv."
        )

    areas = ndimage.sum(cleaned, labels, index=np.arange(1, count + 1))
    largest_idx = int(np.argmax(areas)) + 1
    largest = labels == largest_idx

    y_coords, x_coords = np.where(largest)
    y_min, y_max = int(y_coords.min()), int(y_coords.max())
    x_min, x_max = int(x_coords.min()), int(x_coords.max())

    bbox = (x_min, y_min, x_max + 1, y_max + 1)
    return largest, bbox


def _compute_channel_stats(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if mask is None:
        pixels = rgb.reshape(-1, 3)
    else:
        pixels = rgb[mask]
    if pixels.size == 0:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32), np.array(
            [40.0, 40.0, 40.0], dtype=np.float32
        )
    return pixels.mean(axis=0), pixels.std(axis=0)


def _adjust_for_scene_lighting(
    poster_rgb: Image.Image,
    mockup_rgb: Image.Image,
    placeholder_mask: np.ndarray,
    realism_strength: float,
) -> Image.Image:
    realism_strength = float(np.clip(realism_strength, 0.0, 1.0))
    if realism_strength <= 0:
        return poster_rgb

    ring_width = max(6, int(min(mockup_rgb.size) * 0.008))
    ring_mask = ndimage.binary_dilation(placeholder_mask, iterations=ring_width) & (~placeholder_mask)

    mockup_arr = np.asarray(mockup_rgb, dtype=np.float32)
    poster_arr = np.asarray(poster_rgb, dtype=np.float32)

    target_mean, target_std = _compute_channel_stats(mockup_arr, ring_mask)
    source_mean, source_std = _compute_channel_stats(poster_arr)

    contrast_scale = target_std / np.maximum(source_std, 1.0)
    contrast_scale = np.clip(contrast_scale, 0.75, 1.35)
    brightness_shift = target_mean - (source_mean * contrast_scale)
    brightness_shift = np.clip(brightness_shift, -30.0, 30.0)

    adjusted = poster_arr * contrast_scale + brightness_shift
    adjusted = np.clip(adjusted, 0.0, 255.0).astype(np.uint8)
    adjusted_img = Image.fromarray(adjusted, mode="RGB")

    # Match saturation conservatively so the inserted print feels less pasted-on.
    poster_hsv = np.asarray(poster_rgb.convert("HSV"), dtype=np.float32)
    ring_hsv = np.asarray(mockup_rgb.convert("HSV"), dtype=np.float32)
    source_sat = float(poster_hsv[..., 1].mean()) + 1e-6
    target_sat = float(ring_hsv[..., 1][ring_mask].mean()) if np.any(ring_mask) else source_sat
    sat_factor = float(np.clip(target_sat / source_sat, 0.85, 1.15))
    adjusted_img = ImageEnhance.Color(adjusted_img).enhance(sat_factor)

    return Image.blend(poster_rgb, adjusted_img, realism_strength)


def _luma(arr: np.ndarray) -> np.ndarray:
    return arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114


def _plate_path(mockup_path: Path) -> Path | None:
    """Optional sidecar: same photo with a blank white/gray print, e.g. masking.008_plate.jpeg."""
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        candidate = mockup_path.with_name(f"{mockup_path.stem}_plate{ext}")
        if candidate.is_file():
            return candidate
    return None


def _shading_map(
    mockup_arr: np.ndarray,
    mask: np.ndarray,
    plate_arr: np.ndarray | None,
) -> np.ndarray:
    """Return a full-image multiplicative light map (~1.0 mean inside mask).

    With a plate, use its low-passed luminance inside the mask. Otherwise, fit a
    quadratic surface to the wall luminance in a ring beyond the frame and
    extrapolate it across the print.
    """
    h, w = mask.shape
    if plate_arr is not None:
        lum = _luma(plate_arr)
        lum = ndimage.gaussian_filter(lum, sigma=max(h, w) * 0.01)
        return lum / 255.0

    dist = ndimage.distance_transform_edt(~mask)
    span = max(h, w)
    ring = (dist > span * 0.025) & (dist < span * 0.09)
    lum = _luma(mockup_arr)
    if ring.sum() < 500:
        return np.ones_like(lum)
    # Keep wall-like pixels (drop dark frame/decor outliers).
    vals = lum[ring]
    keep = ring.copy()
    keep[ring] = (vals >= np.percentile(vals, 35)) & (vals <= np.percentile(vals, 99.5))
    ys, xs = np.nonzero(keep)
    if len(xs) < 200:
        return np.full_like(lum, float(np.median(vals)) / 255.0)
    step = max(1, len(xs) // 20000)
    ys, xs = ys[::step], xs[::step]
    z = lum[ys, xs]
    xn, yn = xs / w, ys / h
    design = np.stack([np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn], axis=1)
    coef, *_ = np.linalg.lstsq(design, z, rcond=None)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx /= w
    gy /= h
    field = (
        coef[0] + coef[1] * gx + coef[2] * gy + coef[3] * gx * gx + coef[4] * gy * gy + coef[5] * gx * gy
    )
    # Absolute exposure: white paper reads about as bright as the surrounding wall.
    return np.clip(field / 255.0, 0.55, 1.1)


def _fit_quad(mask: np.ndarray) -> np.ndarray | None:
    """Fit 4 corners (TL, TR, BR, BL) to the mask; None if not quad-like."""
    try:
        import cv2
    except ImportError:
        return None
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
            s = pts.sum(axis=1)
            d = np.diff(pts, axis=1).ravel()
            return np.array(
                [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                dtype=np.float32,
            )
    return None


def _warp_to_quad(poster_arr: np.ndarray, quad: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    ph, pw = poster_arr.shape[:2]
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)
    # Quad corners are pixel centers on the mask edge; expand by half a pixel.
    q = quad.copy()
    q[[1, 2], 0] += 1
    q[[2, 3], 1] += 1
    matrix = cv2.getPerspectiveTransform(src, q)
    return cv2.warpPerspective(
        poster_arr, matrix, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
    )


def _inner_shadow(mask: np.ndarray, shading: np.ndarray, strength: float) -> np.ndarray:
    """Multiplier (<=1) darkening the print near the frame lip, biased away from the light."""
    if strength <= 0:
        return np.ones(mask.shape, dtype=np.float32)
    span = max(mask.shape)
    radius = max(3.0, span * 0.006)
    # Light direction from the shading gradient: shadow falls on the side away from light.
    gy, gx = np.gradient(ndimage.gaussian_filter(shading, sigma=span * 0.05))
    mx, my = float(gx[mask].mean()), float(gy[mask].mean())
    norm = (mx * mx + my * my) ** 0.5
    base_offset = radius * 0.6
    dx, dy = (0.0, base_offset) if norm < 1e-7 else (-mx / norm * base_offset, -my / norm * base_offset)
    # Default: light from above -> shadow along top edge (shift occluder down).
    outside = (~mask).astype(np.float32)
    shifted = ndimage.shift(outside, (abs(dy) if norm < 1e-7 else dy, dx), order=1, mode="nearest")
    occl = ndimage.gaussian_filter(np.maximum(outside, shifted), sigma=radius)
    return 1.0 - strength * np.clip(occl, 0.0, 1.0)


def _paper_texture(shape: tuple[int, int], amount: float, seed: int = 7) -> np.ndarray:
    if amount <= 0:
        return np.zeros(shape, dtype=np.float32)
    rng = np.random.default_rng(seed)
    fine = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), 0.8)
    coarse = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), 6.0)
    tex = fine / (fine.std() + 1e-6) + 0.5 * coarse / (coarse.std() + 1e-6)
    return tex * amount


def _ring_noise_and_blur(mockup_arr: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Estimate scene grain (std of high-pass) and softness in wall pixels near the frame."""
    span = max(mask.shape)
    dist = ndimage.distance_transform_edt(~mask)
    ring = (dist > span * 0.03) & (dist < span * 0.12)
    lum = _luma(mockup_arr)
    hp = lum - ndimage.gaussian_filter(lum, 1.5)
    flat = ring & (np.abs(ndimage.sobel(ndimage.gaussian_filter(lum, 2.0))) < 4.0)
    noise = float(np.std(hp[flat])) if flat.sum() > 200 else 1.0
    lap = ndimage.laplace(lum)
    sharp = float(np.var(lap[ring])) if ring.sum() > 200 else 50.0
    # Map sharpness to a blur radius: soft photos (low variance) get more blur.
    blur = float(np.clip(1.2 - np.log10(max(sharp, 1.0)) * 0.35, 0.3, 1.2))
    if noise < 0.3:  # Featureless/synthetic surround: sharpness estimate is unreliable.
        blur = 0.5
    return noise, blur


def _glass_sheen(mask: np.ndarray, bbox: tuple[int, int, int, int], amount: float) -> np.ndarray:
    if amount <= 0:
        return np.zeros(mask.shape, dtype=np.float32)
    left, top, right, bottom = bbox
    h, w = mask.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = ((gx - left) / max(right - left, 1) + (gy - top) / max(bottom - top, 1)) / 2.0
    band = np.exp(-((u - 0.32) ** 2) / 0.006) * 0.8 + np.exp(-((u - 0.42) ** 2) / 0.002) * 0.5
    return band * amount * 255.0 * mask


def _despill(output_arr: np.ndarray, edge_zone: np.ndarray) -> np.ndarray:
    """Pull magenta-ish pixels in the edge zone toward neutral."""
    r, g, b = output_arr[..., 0], output_arr[..., 1], output_arr[..., 2]
    spill = np.clip(((r + b) / 2.0 - g) - 25.0, 0, None) / 120.0
    spill = np.clip(spill, 0, 1) * edge_zone
    gray = _luma(output_arr)[..., None]
    return output_arr * (1 - spill[..., None]) + gray * spill[..., None]


def create_realistic_mockup(
    image_path: str | Path,
    mockup_path: str | Path,
    output_path: str | Path | None = None,
    *,
    lower_hsv: tuple[int, int, int] = (185, 70, 70),
    upper_hsv: tuple[int, int, int] = (240, 255, 255),
    color_match_strength: float = 0.25,
    shading_strength: float = 1.0,
    shadow_strength: float = 0.15,
    paper_grain: float = 1.6,
    grain: float = 1.0,
    glass: float = 0.0,
    warp: bool = True,
    paper_white: float = 1.25,
    paper_floor: float = 0.96,
    feather_px: float = 1.0,
    debug: bool = False,
) -> Image.Image:
    """Composite a print into a magenta placeholder with lighting, shadow, texture and camera match."""
    source_path = _validate_path(image_path, "Input image")
    frame_path = _validate_path(mockup_path, "Mockup image")
    mockup_rgb = Image.open(frame_path).convert("RGB")
    poster_rgb = Image.open(source_path).convert("RGB")

    mask, bbox = _find_magenta_component(mockup_rgb, lower_hsv, upper_hsv)
    # Grow 1px so the composite covers the anti-aliased magenta fringe.
    mask_cover = ndimage.binary_dilation(mask, iterations=1)
    left, top, right, bottom = bbox
    W, H = mockup_rgb.size

    mockup_arr = np.asarray(mockup_rgb, dtype=np.float32)
    plate_file = _plate_path(frame_path)
    plate_arr = (
        np.asarray(Image.open(plate_file).convert("RGB").resize((W, H)), dtype=np.float32)
        if plate_file
        else None
    )
    shading = _shading_map(mockup_arr, mask, plate_arr) * paper_white
    dark_backdrop = plate_arr is None and float(shading[mask].mean()) < paper_floor

    if color_match_strength > 0 and not dark_backdrop:
        poster_rgb = _adjust_for_scene_lighting(poster_rgb, mockup_rgb, mask, color_match_strength)
    elif color_match_strength > 0:
        # Dark backdrop: color match for tint only, so white paper isn't pulled toward the wall.
        before = np.asarray(poster_rgb, dtype=np.float32)
        matched = np.asarray(
            _adjust_for_scene_lighting(poster_rgb, mockup_rgb, mask, color_match_strength),
            dtype=np.float32,
        )
        ratio = (_luma(before) + 1.0) / (_luma(matched) + 1.0)
        poster_rgb = Image.fromarray(
            np.clip(matched * ratio[..., None], 0, 255).astype(np.uint8), mode="RGB"
        )

    # Geometry: warp to fitted quad, or stretch to bbox.
    quad = _fit_quad(mask) if warp else None
    if quad is not None:
        placed = _warp_to_quad(np.asarray(poster_rgb, dtype=np.float32), quad, (W, H))
    else:
        placed = np.zeros_like(mockup_arr)
        resized = poster_rgb.resize((right - left, bottom - top), Image.Resampling.LANCZOS)
        placed[top:bottom, left:right] = np.asarray(resized, dtype=np.float32)

    noise, blur = _ring_noise_and_blur(mockup_arr, mask)

    # Camera softness first (applies to printed content, not the lighting).
    placed = ndimage.gaussian_filter(placed, sigma=(blur, blur, 0))

    # Lighting.
    # Dark backdrops (wood, dark paint) shouldn't make white paper look gray:
    # keep the wall's gradient but lift the mean to paper_floor.
    if dark_backdrop:
        shading = shading * (paper_floor / max(float(shading[mask].mean()), 1e-3))
    shading = 1.0 + (shading - 1.0) * shading_strength
    light = shading * _inner_shadow(mask, shading, shadow_strength)
    placed = placed * light[..., None]

    # Paper grain (luminance, scaled by local brightness so it reads on light areas).
    tex = _paper_texture((H, W), paper_grain / 255.0)
    placed = placed * (1.0 + tex[..., None])

    # Glass sheen.
    placed = placed + _glass_sheen(mask, bbox, glass)[..., None]

    # Sensor grain matched to the wall.
    if grain > 0:
        rng = np.random.default_rng(11)
        sensor = rng.standard_normal((H, W)).astype(np.float32) * noise * grain
        placed = placed + sensor[..., None]

    placed = np.clip(placed, 0, 255)

    alpha = mask_cover.astype(np.float32)
    if feather_px > 0:
        alpha = ndimage.gaussian_filter(alpha, feather_px)
        alpha = np.where(mask, np.maximum(alpha, 0.999), alpha)
    out = mockup_arr * (1 - alpha[..., None]) + placed * alpha[..., None]

    edge_zone = ndimage.binary_dilation(mask, iterations=4) & ~ndimage.binary_erosion(mask, iterations=1)
    out = _despill(out, edge_zone.astype(np.float32))

    output = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    if output_path is not None:
        target = Path(output_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        output.save(target)
    if debug:
        print(
            f"bbox={bbox} quad={'yes' if quad is not None else 'no'} plate={plate_file} "
            f"noise={noise:.2f} blur={blur:.2f} shading=[{shading[mask].min():.3f},{shading[mask].max():.3f}]"
        )
    return output


def create_mockup(
    image_path: str | Path,
    mockup_path: str | Path,
    output_path: str | Path | None = None,
    *,
    lower_hsv: tuple[int, int, int] = (185, 70, 70),
    upper_hsv: tuple[int, int, int] = (240, 255, 255),
    realism: bool = True,
    realism_strength: float = 0.45,
    feather_px: float = 1.75,
    debug: bool = False,
) -> Image.Image:
    """
    Replace the magenta placeholder in a mockup with the provided image.

    The inserted image is intentionally stretched to fit the mask bounding box.
    """
    source_path = _validate_path(image_path, "Input image")
    frame_path = _validate_path(mockup_path, "Mockup image")

    mockup_rgb = Image.open(frame_path).convert("RGB")
    poster_rgb = Image.open(source_path).convert("RGB")

    placeholder_mask, bbox = _find_magenta_component(
        mockup_rgb=mockup_rgb,
        lower_hsv=lower_hsv,
        upper_hsv=upper_hsv,
    )

    left, top, right, bottom = bbox
    width = right - left
    height = bottom - top
    if width <= 1 or height <= 1:
        raise ValueError(f"Detected mask is too small to use: bbox={bbox}")

    if realism:
        poster_rgb = _adjust_for_scene_lighting(
            poster_rgb=poster_rgb,
            mockup_rgb=mockup_rgb,
            placeholder_mask=placeholder_mask,
            realism_strength=realism_strength,
        )

    poster_resized = poster_rgb.resize((width, height), Image.Resampling.LANCZOS).convert("RGBA")

    local_mask = placeholder_mask[top:bottom, left:right]
    mask_img = Image.fromarray((local_mask.astype(np.uint8) * 255), mode="L")
    if feather_px > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=float(feather_px)))
    poster_resized.putalpha(mask_img)

    output = mockup_rgb.convert("RGBA")
    output.alpha_composite(poster_resized, dest=(left, top))

    if output_path is not None:
        target = Path(output_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        output.save(target)
        if debug:
            print(f"Saved mockup: {target}")
    elif debug:
        print("Generated mockup image in memory (not saved).")

    if debug:
        print(f"Detected placeholder bbox: {bbox}")

    return output


def create_mockups_batch(
    jobs: Sequence[dict[str, Any]],
    *,
    lower_hsv: tuple[int, int, int] = (185, 70, 70),
    upper_hsv: tuple[int, int, int] = (240, 255, 255),
    realism: bool = True,
    realism_strength: float = 0.45,
    feather_px: float = 1.75,
    continue_on_error: bool = True,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """
    Create multiple mockups in sequence.

    Each job dict must include: image, mockup, output.
    Optional per-job overrides:
      - lower_hsv (list/tuple of 3 ints)
      - upper_hsv (list/tuple of 3 ints)
      - realism (bool)
      - realism_strength (float)
      - feather_px (float)
    """
    results: list[dict[str, Any]] = []
    for index, job in enumerate(jobs):
        if not isinstance(job, dict):
            msg = f"Job {index} is not a dict."
            if continue_on_error:
                results.append({"index": index, "status": "error", "error": msg, "job": job})
                continue
            raise ValueError(msg)

        image = job.get("image")
        mockup = job.get("mockup")
        output = job.get("output")
        if not image or not mockup or not output:
            msg = f"Job {index} requires image, mockup, and output."
            if continue_on_error:
                results.append({"index": index, "status": "error", "error": msg, "job": job})
                continue
            raise ValueError(msg)

        try:
            create_mockup(
                image_path=image,
                mockup_path=mockup,
                output_path=output,
                lower_hsv=tuple(job.get("lower_hsv", lower_hsv)),
                upper_hsv=tuple(job.get("upper_hsv", upper_hsv)),
                realism=bool(job.get("realism", realism)),
                realism_strength=float(job.get("realism_strength", realism_strength)),
                feather_px=float(job.get("feather_px", feather_px)),
                debug=debug,
            )
            results.append(
                {
                    "index": index,
                    "status": "ok",
                    "output": str(Path(output).expanduser().resolve()),
                }
            )
        except Exception as exc:
            item = {"index": index, "status": "error", "error": str(exc), "job": job}
            results.append(item)
            if not continue_on_error:
                raise

    return results


def _load_batch_manifest(path_value: str | Path) -> list[dict[str, Any]]:
    manifest_path = _validate_path(path_value, "Batch manifest")
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Batch manifest must be a JSON list of jobs.")
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Insert a poster image into a magenta mask placeholder mockup."
    )
    parser.add_argument("--image", help="Path to poster image (png/jpeg/etc).")
    parser.add_argument("--mockup", help="Path to mockup image with magenta placeholder.")
    parser.add_argument("--output", help="Path for output composited image.")
    parser.add_argument(
        "--batch-manifest",
        help="Path to JSON list of jobs. Each job needs image, mockup, output.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="In batch mode, stop immediately on first failed job.",
    )
    parser.add_argument(
        "--no-realism",
        action="store_true",
        help="Disable lighting/color realism matching for the inserted image.",
    )
    parser.add_argument(
        "--realism-strength",
        type=float,
        default=0.1,
        help="Blend amount for realism adjustments (0.0 to 1.0). Default: 0.45",
    )
    parser.add_argument(
        "--feather-px",
        type=float,
        default=1.75,
        help="Edge feather blur radius for mask in pixels. Default: 1.75",
    )
    parser.add_argument(
        "--lower-hsv",
        type=int,
        nargs=3,
        metavar=("H", "S", "V"),
        default=(185, 70, 70),
        help="Lower HSV threshold for magenta mask detection (0-255 each).",
    )
    parser.add_argument(
        "--upper-hsv",
        type=int,
        nargs=3,
        metavar=("H", "S", "V"),
        default=(240, 255, 255),
        help="Upper HSV threshold for magenta mask detection (0-255 each).",
    )
    parser.add_argument("--debug", action="store_true", help="Print extra diagnostic output.")
    real = parser.add_argument_group("photoreal mode")
    real.add_argument("--photoreal", action="store_true", help="Use the photoreal compositor.")
    real.add_argument("--shading-strength", type=float, default=1.0)
    real.add_argument("--shadow-strength", type=float, default=0.15)
    real.add_argument("--paper-grain", type=float, default=1.6)
    real.add_argument("--grain", type=float, default=1.0, help="Multiplier on wall-matched sensor noise.")
    real.add_argument("--glass", type=float, default=0.0, help="Glass sheen amount, e.g. 0.04.")
    real.add_argument("--no-warp", action="store_true", help="Stretch to bbox instead of quad warp.")
    real.add_argument("--color-match", type=float, default=0.25)
    real.add_argument("--paper-floor", type=float, default=0.96, help="Minimum paper brightness (0-1) on dark backdrops.")
    real.add_argument("--paper-white", type=float, default=1.25, help="Paper brightness relative to the wall.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.batch_manifest:
            if args.image or args.mockup or args.output:
                raise ValueError(
                    "Use either --batch-manifest or --image/--mockup/--output, not both."
                )
            jobs = _load_batch_manifest(args.batch_manifest)
            results = create_mockups_batch(
                jobs=jobs,
                lower_hsv=tuple(args.lower_hsv),
                upper_hsv=tuple(args.upper_hsv),
                realism=not args.no_realism,
                realism_strength=args.realism_strength,
                feather_px=args.feather_px,
                continue_on_error=not args.stop_on_error,
                debug=args.debug,
            )

            ok_count = sum(1 for item in results if item["status"] == "ok")
            err_count = len(results) - ok_count
            print(f"Batch finished: {ok_count} succeeded, {err_count} failed.")
            if err_count > 0:
                for item in results:
                    if item["status"] == "error":
                        print(f"  - Job {item['index']} failed: {item['error']}")
                return 1
            return 0

        if not args.image or not args.mockup or not args.output:
            raise ValueError(
                "Single mode requires --image, --mockup, and --output. "
                "Or provide --batch-manifest for batch mode."
            )

        if args.photoreal:
            create_realistic_mockup(
                image_path=args.image,
                mockup_path=args.mockup,
                output_path=args.output,
                lower_hsv=tuple(args.lower_hsv),
                upper_hsv=tuple(args.upper_hsv),
                color_match_strength=0.0 if args.no_realism else args.color_match,
                shading_strength=args.shading_strength,
                shadow_strength=args.shadow_strength,
                paper_grain=args.paper_grain,
                grain=args.grain,
                glass=args.glass,
                warp=not args.no_warp,
                paper_white=args.paper_white,
                paper_floor=args.paper_floor,
                debug=args.debug,
            )
            return 0

        create_mockup(
            image_path=args.image,
            mockup_path=args.mockup,
            output_path=args.output,
            lower_hsv=tuple(args.lower_hsv),
            upper_hsv=tuple(args.upper_hsv),
            realism=not args.no_realism,
            realism_strength=args.realism_strength,
            feather_px=args.feather_px,
            debug=args.debug,
        )
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

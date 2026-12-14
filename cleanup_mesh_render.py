"""
Clean up mesh render images by replacing near-white background with pure white.

This script fixes artifacts where the background isn't perfectly white, which
causes issues with drop shadow generation. It uses flood-fill from edges to
identify background regions and replaces them with pure white.

Usage:
    python cleanup_mesh_render.py <name>
    python cleanup_mesh_render.py <name> --threshold 250
    python cleanup_mesh_render.py /path/to/image.png

    Where <name> is a folder within /Volumes/sandisk1/data_cache/mountain_mesh_data/
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

BASE_DIR = Path("/Volumes/sandisk1/data_cache/mountain_mesh_data")


def find_background_mask(img: Image.Image, threshold: int = 245) -> np.ndarray:
    """Find background pixels using flood-fill from image edges.
    
    Args:
        img: Input RGB image
        threshold: Luminance threshold - pixels >= this are considered potential background
        
    Returns:
        Boolean mask where True = background pixel
    """
    arr = np.array(img)
    h, w = arr.shape[:2]
    
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    
    is_light = luminance >= threshold
    
    edge_mask = np.zeros((h, w), dtype=bool)
    edge_mask[0, :] = True
    edge_mask[-1, :] = True
    edge_mask[:, 0] = True
    edge_mask[:, -1] = True
    
    seeds = edge_mask & is_light
    
    labeled, _ = ndimage.label(is_light)
    edge_labels = set(labeled[seeds].flatten()) - {0}
    
    background = np.isin(labeled, list(edge_labels))
    return background


def cleanup_image(
    img: Image.Image,
    threshold: int = 245,
    feather: int = 0,
) -> Image.Image:
    """Replace background with pure white.
    
    Args:
        img: Input RGB image
        threshold: Luminance threshold for background detection
        feather: Optional feathering radius for smoother transition
        
    Returns:
        Cleaned image with pure white background
    """
    arr = np.array(img).astype(np.float32)
    background = find_background_mask(img, threshold)
    
    if feather > 0:
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(~background)
        blend = np.clip(dist / feather, 0, 1)
        blend = blend[:, :, np.newaxis]
        white = np.full_like(arr, 255.0)
        arr = arr * blend + white * (1 - blend)
    else:
        arr[background] = 255.0
    
    return Image.fromarray(arr.astype(np.uint8))


def find_most_recent_mesh_render(folder: Path) -> Path | None:
    """Find the most recent mesh_render_*.png in the given folder."""
    renders = list(folder.glob("mesh_render_*.png"))
    if not renders:
        return None
    renders.sort(key=lambda p: p.stat().st_mtime)
    return renders[-1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean up mesh render by replacing background with pure white.",
    )
    parser.add_argument(
        "name",
        help="Folder name in mountain_mesh_data, or direct path to image",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=245,
        help="Luminance threshold for background detection (default: 245)",
    )
    parser.add_argument(
        "--feather",
        type=int,
        default=0,
        help="Feathering radius for smoother edge transition (default: 0)",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output path (default: overwrites input)",
    )
    args = parser.parse_args()
    
    input_path = Path(args.name)
    if input_path.is_file():
        image_path = input_path
    else:
        mesh_folder = BASE_DIR / args.name
        if not mesh_folder.exists():
            print(f"Error: folder not found: {mesh_folder}")
            return 1
        image_path = find_most_recent_mesh_render(mesh_folder)
        if image_path is None:
            print(f"Error: no mesh_render_*.png found in {mesh_folder}")
            return 1
    
    print(f"Processing: {image_path}")
    
    img = Image.open(image_path).convert("RGB")
    cleaned = cleanup_image(img, threshold=args.threshold, feather=args.feather)
    
    output_path = Path(args.output) if args.output else image_path
    cleaned.save(output_path)
    print(f"Saved: {output_path}")
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

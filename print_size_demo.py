"""
Print size demo / type specimen.

Generates a 2-page document sized for letter paper (8.5 x 11 in) at 300 DPI so
everything prints at true physical size, to help choose the title font size and
logo width before committing to a print layout.

Sample pages: the title text rendered at a range of sizes (each labeled), once
per requested font weight, followed by the logo at a range of widths. Each
weight starts on its own sheet. Uses the same font family and color as
print_layout_defaults.json so the samples match real output.
    - Title sizes:   8..20 pt in steps of 2, then steps of 6 up to 64 pt
    - Title weights: 300 and 350 by default (one sheet each)
    - Logo widths:   0.5 .. 1.0 in (default step 0.1 in), shown in a row

Final page (rectangles): nested, centered rectangles at 4x6, 5x7, and 8x10
inches so you can see the physical footprint of each common print size.

Output: a multi-page PDF plus a PNG of each page.

Usage:
    python print_size_demo.py --title "Mount Baker"
    python print_size_demo.py --weights 300,350 --landscape --out-dir ~/Desktop
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

# Reuse settings + font helpers so the specimen matches real layout output.
from print_layout_editor import (
    as_rgb,
    in_to_px,
    load_defaults,
    load_weighted_font,
    pt_to_px,
)

DPI = 300
LETTER_W_IN = 8.5
LETTER_H_IN = 11.0
MARGIN_IN = 0.4
ITEM_GAP_IN = 0.06
SECTION_GAP_IN = 0.22
LABEL_GUTTER_IN = 0.55
LOGO_GAP_IN = 0.22
LABEL_PT = 9

LABEL_COLOR = (140, 140, 140)
HEADER_COLOR = (40, 40, 40)
RECT_COLORS = [(40, 40, 40), (90, 90, 90), (150, 150, 150)]

RECT_SIZES_IN = [(8.0, 10.0), (5.0, 7.0), (4.0, 6.0)]


def title_sizes() -> list[int]:
    """8..20 step 2, then step 6 up to (and including) 64."""
    sizes = list(range(8, 21, 2))  # 8,10,12,14,16,18,20
    s = 26
    while s <= 64:
        sizes.append(s)
        s += 6
    if 64 not in sizes:
        sizes.append(64)
    return sizes


def logo_widths_in(min_in: float, max_in: float, step_in: float) -> list[float]:
    widths = []
    n = int(round((max_in - min_in) / step_in)) if step_in > 0 else 0
    for i in range(n + 1):
        widths.append(round(min_in + i * step_in, 4))
    if widths and abs(widths[-1] - max_in) > 1e-6:
        widths.append(round(max_in, 4))
    return widths


def _measure(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int, int, int]:
    return draw.textbbox((0, 0), text, font=font)


def make_text_item(
    text: str,
    label: str,
    size_pt: float,
    weight: float,
    color: tuple[int, int, int],
    family: str,
    gutter_px: int,
    pad_px: int,
    label_font,
    measure_draw: ImageDraw.ImageDraw,
) -> dict[str, Any]:
    """Render one labeled text sample to a tightly-sized RGBA strip."""
    font = load_weighted_font(family, pt_to_px(size_pt, DPI), weight)
    l, t, r, b = _measure(measure_draw, text, font)
    text_w = r - l
    text_h = b - t

    ll, lt, lr, lb = _measure(measure_draw, label, label_font)
    label_h = lb - lt

    strip_h = max(text_h, label_h) + pad_px
    strip_w = gutter_px + text_w + pad_px
    strip = Image.new("RGBA", (max(1, strip_w), max(1, strip_h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    d.text((gutter_px - l, -t), text, fill=color, font=font)
    # Label, bottom-aligned with the sample's bottom.
    d.text((0 - ll, text_h - label_h - lt), label, fill=LABEL_COLOR, font=label_font)
    return {"img": strip, "w": strip_w, "h": strip_h}


def make_header(text: str, family: str, measure_draw: ImageDraw.ImageDraw) -> dict[str, Any]:
    font = load_weighted_font(family, pt_to_px(12, DPI), 700)
    l, t, r, b = _measure(measure_draw, text, font)
    w = r - l
    h = b - t
    pad = in_to_px(0.05, DPI)
    strip = Image.new("RGBA", (max(1, w + pad), h + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    d.text((-l, pad - t), text, fill=HEADER_COLOR, font=font)
    return {"img": strip, "w": w, "h": h + 2 * pad}


def build_logo_row(
    logo: Image.Image,
    widths: list[float],
    label_font,
    measure_draw: ImageDraw.ImageDraw,
) -> Image.Image:
    """Lay the logo out at each width in a single bottom-aligned row, labeled."""
    gap = in_to_px(LOGO_GAP_IN, DPI)
    label_gap = in_to_px(0.06, DPI)

    scaled = []
    for w_in in widths:
        tw = max(1, in_to_px(w_in, DPI))
        th = max(1, int(round(logo.size[1] * (tw / logo.size[0]))))
        scaled.append((w_in, logo.resize((tw, th), Image.Resampling.LANCZOS)))

    max_logo_h = max(s.size[1] for _, s in scaled)
    _, lt, _, lb = _measure(measure_draw, '0.00"', label_font)
    label_h = lb - lt

    total_w = sum(s.size[0] for _, s in scaled) + gap * (len(scaled) - 1)
    row_h = max_logo_h + label_gap + label_h
    row = Image.new("RGBA", (max(1, total_w), max(1, row_h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(row)

    x = 0
    for w_in, s in scaled:
        sw, sh = s.size
        y = max_logo_h - sh  # bottom-align logos
        row.paste(s, (x, y), s if s.mode == "RGBA" else None)
        label = f'{w_in:g}"'
        lbb = _measure(d, label, label_font)
        lw = lbb[2] - lbb[0]
        d.text(
            (x + (sw - lw) // 2 - lbb[0], max_logo_h + label_gap - lbb[1]),
            label,
            fill=LABEL_COLOR,
            font=label_font,
        )
        x += sw + gap
    return row


def build_sample_pages(
    title: str,
    defaults: dict[str, Any],
    weights: list[float],
    logo: Image.Image | None,
    widths: list[float],
    page_w: int,
    page_h: int,
) -> list[Image.Image]:
    """Build one or more sample sheets, paginating as content overflows.

    Each title weight starts on a fresh sheet; the logo row follows the last
    weight section. Everything is rendered at true physical size.
    """
    family = str(defaults.get("font_family", "Montserrat"))
    title_color = as_rgb(defaults.get("title_color"), (20, 20, 20))

    margin = in_to_px(MARGIN_IN, DPI)
    gap = in_to_px(ITEM_GAP_IN, DPI)
    section_gap = in_to_px(SECTION_GAP_IN, DPI)
    gutter = in_to_px(LABEL_GUTTER_IN, DPI)
    pad = in_to_px(0.04, DPI)
    usable_w = page_w - 2 * margin
    bottom = page_h - margin

    scratch = Image.new("RGBA", (8, 8))
    md = ImageDraw.Draw(scratch)
    label_font = load_weighted_font(family, pt_to_px(LABEL_PT, DPI), 500)

    # Build an ordered list of blocks; weight headers force a new sheet.
    blocks: list[dict[str, Any]] = []
    for w in weights:
        header = make_header(f"TITLE  w{w:g}  (pt)", family, md)
        header["new_page_before"] = True
        blocks.append(header)
        for sz in title_sizes():
            blocks.append(
                make_text_item(
                    title, f"{sz}pt", sz, w, title_color, family,
                    gutter, pad, label_font, md,
                )
            )
    if logo is not None and widths:
        blocks.append({"spacer": True, "h": section_gap})
        blocks.append(make_header("LOGO  (width in)", family, md))
        row = build_logo_row(logo, widths, label_font, md)
        blocks.append({"img": row, "w": row.size[0], "h": row.size[1]})

    pages: list[Image.Image] = []
    page = Image.new("RGB", (page_w, page_h), "white")
    y = margin
    has_content = False
    overflow = 0

    def new_page() -> None:
        nonlocal page, y, has_content
        pages.append(page)
        page = Image.new("RGB", (page_w, page_h), "white")
        y = margin
        has_content = False

    for b in blocks:
        bh = b["h"]
        if b.get("spacer"):
            if has_content:
                y += bh
            continue
        if has_content and (b.get("new_page_before") or (y + bh) > bottom):
            new_page()
        page.paste(b["img"], (margin, y), b["img"])
        if b["w"] > usable_w + 1:
            overflow += 1
        y += bh + gap
        has_content = True

    if has_content:
        pages.append(page)

    if overflow:
        print(
            f"Note: {overflow} sample(s) are wider than the page; shorten --title "
            "or use --landscape."
        )
    return pages


def build_rectangles_page(family: str, page_w: int, page_h: int) -> Image.Image:
    page = Image.new("RGB", (page_w, page_h), "white")
    draw = ImageDraw.Draw(page)

    cx, cy = page_w / 2, page_h / 2
    label_font = load_weighted_font(family, pt_to_px(11, DPI), 600)
    line_w = max(2, in_to_px(0.012, DPI))

    for (w_in, h_in), color in zip(RECT_SIZES_IN, RECT_COLORS):
        w = in_to_px(w_in, DPI)
        h = in_to_px(h_in, DPI)
        x0 = int(round(cx - w / 2))
        y0 = int(round(cy - h / 2))
        draw.rectangle([x0, y0, x0 + w, y0 + h], outline=color, width=line_w)
        label = f"{w_in:g} x {h_in:g} in"
        lb = draw.textbbox((0, 0), label, font=label_font)
        lw = lb[2] - lb[0]
        draw.text(
            (int(cx - lw / 2 - lb[0]), y0 + in_to_px(0.08, DPI) - lb[1]),
            label,
            fill=color,
            font=label_font,
        )

    return page


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a print size demo / type specimen for letter paper.",
    )
    parser.add_argument("--title", default="Mount Baker", help="Title sample text.")
    parser.add_argument(
        "--weights",
        default="300,350",
        help="Comma-separated title font weights, one sheet each (e.g. 300,350).",
    )
    parser.add_argument("--logo-min", type=float, default=0.5, help="Min logo width (in).")
    parser.add_argument("--logo-max", type=float, default=1.0, help="Max logo width (in).")
    parser.add_argument("--logo-step", type=float, default=0.1, help="Logo width step (in).")
    parser.add_argument(
        "--landscape", action="store_true", help="Use 11 x 8.5 instead of 8.5 x 11."
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent),
        help="Directory to write the demo files into.",
    )
    parser.add_argument("--name", default="print_size_demo", help="Output file stem.")
    args = parser.parse_args()

    try:
        defaults = load_defaults()
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
    family = str(defaults.get("font_family", "Montserrat"))

    logo = None
    logo_path = defaults.get("logo_path")
    if logo_path and Path(str(logo_path)).expanduser().exists():
        try:
            logo = Image.open(Path(str(logo_path)).expanduser()).convert("RGBA")
        except Exception as exc:
            print(f"Warning: could not load logo: {exc}")
    elif logo_path:
        print(f"Warning: logo not found: {logo_path}")

    try:
        weights = [float(w.strip()) for w in args.weights.split(",") if w.strip()]
    except ValueError:
        print(f"Error: invalid --weights '{args.weights}'")
        return 1
    if not weights:
        weights = [300.0]

    widths = logo_widths_in(args.logo_min, args.logo_max, args.logo_step)

    if args.landscape:
        page_w = in_to_px(LETTER_H_IN, DPI)
        page_h = in_to_px(LETTER_W_IN, DPI)
    else:
        page_w = in_to_px(LETTER_W_IN, DPI)
        page_h = in_to_px(LETTER_H_IN, DPI)

    sample_pages = build_sample_pages(
        args.title, defaults, weights, logo, widths, page_w, page_h
    )
    rects = build_rectangles_page(family, page_w, page_h)
    all_pages = sample_pages + [rects]

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{args.name}.pdf"

    for i, pg in enumerate(sample_pages, start=1):
        png = out_dir / f"{args.name}_samples_p{i}.png"
        pg.save(png, dpi=(DPI, DPI))
        print(f"Saved: {png}")
    sizes_png = out_dir / f"{args.name}_sizes.png"
    rects.save(sizes_png, dpi=(DPI, DPI))
    print(f"Saved: {sizes_png}")

    all_pages[0].save(
        pdf, "PDF", resolution=float(DPI), save_all=True, append_images=all_pages[1:]
    )
    print(f"Saved: {pdf}  ({len(all_pages)} pages, {page_w}x{page_h}px @ {DPI}dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

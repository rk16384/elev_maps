"""
Route style editor: redraw the GPX route and mile markers without rerunning maps_main.py.

Reads route_config from location_configs.json and the georeferencing in
<location>_print_meta.json, shows a live preview over the toned terrain, and on
save:
    - writes <location>_print_route.png
    - recomposes <location>_print_hillshade.png (terrain + hillshade_adjust.py
      settings + route), which maps_print_layout.py uses
    - writes the settings back into route_config in location_configs.json

Also picks up a changed GPX file. Settings are documented in route_overlay.py.

Usage:
    python route_adjust.py crusher
    python route_adjust.py crusher --auto-accept   # redraw from the config, no GUI
    python route_adjust.py crusher --base-dir /Volumes/sandisk1

Keys: Cmd+S save, Cmd+Q quit (or use the buttons). Needs PySide6 (in setup_env.sh);\nthe Qt window draws the preview at full Retina resolution, which Tk 8.6 can't.
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

from PIL import Image

from config_io import CONFIG_PATH, load_configs, save_configs
from gb_paths import DEFAULT_BASE_DIR, maps_root
from hillshade_adjust import (_compose, _load_base_and_route,
                              compose_print_hillshade, load_adjustment_settings)
from route_overlay import (RouteGeometry, default_line_width, default_marker_radius,
                           print_scale, read_print_meta, render_route_layer, write_print_route)

REPO_DIR = os.path.dirname(os.path.abspath(__file__))


def _num(x: float, nd: int = 1):
    """Round, and write whole numbers as ints (24, not 24.0) in the config."""
    x = round(float(x), nd)
    return int(x) if x.is_integer() else x


def _route_config(configs: dict, location: str) -> dict:
    if location not in configs:
        raise SystemExit(f"'{location}' not found in {CONFIG_PATH}")
    rc = configs[location].get("route_config")
    if not rc or not rc.get("gpx_path"):
        raise SystemExit(f"'{location}' has no route_config.gpx_path in {CONFIG_PATH}")
    return rc


def _gpx_path(rc: dict) -> str:
    p = rc["gpx_path"]
    p = p if os.path.isabs(p) else os.path.join(REPO_DIR, p)
    if not os.path.exists(p):
        raise SystemExit(f"GPX not found: {p}")
    return p


def _check_meta(meta: dict, location: str) -> None:
    if "dem_bounds" not in meta:
        raise SystemExit(f"{location}_print_meta.json has no georeferencing; "
                         f"rerun: python maps_main.py \"{location}\"")
    if "route_canvas_size" not in meta:
        print("Note: print_meta.json predates route_canvas_size; assuming the route was drawn at "
              "print size. If line widths look off, rerun maps_main.py once.")


def run_auto_accept(location: str, cache_dir: Path) -> int:
    rc = _route_config(load_configs(), location)
    rc = {**rc, "gpx_path": _gpx_path(rc)}
    _check_meta(read_print_meta(cache_dir, location), location)
    print(f"Saved: {write_print_route(cache_dir, location, rc)}")
    print(f"Saved: {compose_print_hillshade(cache_dir, location)}")
    return 0


def _pil_to_qpixmap(img: Image.Image, dpr: float):
    from PySide6.QtGui import QImage, QPixmap
    img = img.convert("RGBA")
    qimg = QImage(img.tobytes("raw", "RGBA"), img.width, img.height, 4 * img.width,
                  QImage.Format.Format_RGBA8888).copy()
    pm = QPixmap.fromImage(qimg)
    pm.setDevicePixelRatio(dpr)  # draw at full Retina resolution, not 2x2 blocks
    return pm


def run_editor(location: str, cache_dir: Path, preview_max: int) -> None:
    import sys
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QKeySequence, QShortcut
    from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDoubleSpinBox,
                                   QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                                   QRadioButton, QSlider, QVBoxLayout, QWidget)

    configs = load_configs()
    rc = copy.deepcopy(_route_config(configs, location))
    gpx_path = _gpx_path(rc)
    meta = read_print_meta(cache_dir, location)
    _check_meta(meta, location)

    geom = RouteGeometry.from_gpx(gpx_path, meta["dem_bounds"], meta["dem_crs"])
    print(f"Route: {len(geom.uv)} points, {geom.gps_miles:.2f} mi GPS, from {gpx_path}")
    pscale = print_scale(meta)  # print px per canvas px
    print_w, print_h = meta["hillshade_size"]

    base, _, water = _load_base_and_route(cache_dir, location)
    adj = load_adjustment_settings(cache_dir / f"{location}_hillshade_adjust.json")
    # Same terrain as the final print: land re-toned, water kept at its own color.
    base = _compose(base, None, float(adj.get("brightness", 1.0)), float(adj.get("contrast", 1.0)), water)

    app = QApplication.instance() or QApplication(sys.argv)
    dpr = app.primaryScreen().devicePixelRatio()  # 2.0 on Retina

    # Preview views: whole map, or a window around the route.
    u, v = geom.uv[:, 0], geom.uv[:, 1]
    pad = 0.08 * max(u.max() - u.min(), v.max() - v.min())
    views = {
        "Route": (max(0.0, u.min() - pad), max(0.0, v.min() - pad),
                  min(1.0, u.max() + pad), min(1.0, v.max() + pad)),
        "Full map": (0.0, 0.0, 1.0, 1.0),
    }
    bg_cache: dict[str, tuple] = {}

    def _background(view_name):
        """Terrain for a view at device-pixel size, and output px per canvas px."""
        if view_name not in bg_cache:
            u0, v0, u1, v1 = views[view_name]
            box = (round(u0 * print_w), round(v0 * print_h), round(u1 * print_w), round(v1 * print_h))
            crop = base.crop(box)
            s = min(preview_max / crop.width, preview_max / crop.height) * dpr
            size = (max(1, round(crop.width * s)), max(1, round(crop.height * s)))
            bg = Image.new("RGBA", size, (236, 236, 236, 255))
            bg.alpha_composite(crop.resize(size, Image.Resampling.LANCZOS))
            bg_cache[view_name] = (bg, s * pscale)
        return bg_cache[view_name]

    mm = rc.get("mile_markers")
    markers_on = bool(mm) and (not isinstance(mm, dict) or mm.get("enabled", True))
    mm = copy.deepcopy(mm) if isinstance(mm, dict) else {}
    canvas_size = (print_w / pscale, print_h / pscale)
    line_w = rc.get("line_width_px") or default_line_width(canvas_size)
    radius = mm.get("radius_px") or default_marker_radius(line_w)
    total_default = mm.get("total_miles")
    start_color = mm.get("start_color") or [40, 160, 70]
    outline_color = rc.get("outline_color") or [255, 255, 255]

    # --- window ---
    win = QWidget()
    win.setWindowTitle(f"Route style - {location}")
    outer = QHBoxLayout(win)
    image_label = QLabel()
    image_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    outer.addWidget(image_label, 1)
    panel = QVBoxLayout()
    outer.addLayout(panel)

    timer = QTimer(win)
    timer.setSingleShot(True)
    refresh = lambda *_: timer.start(30)  # coalesce rapid slider moves into one redraw

    def section(title):
        lbl = QLabel(f"<b>{title}</b>")
        lbl.setContentsMargins(0, 10, 0, 0)
        panel.addWidget(lbl)
        form = QFormLayout()
        panel.addLayout(form)
        return form

    class Num:
        """Slider + spin box for one numeric setting."""
        def __init__(self, form, label, value, lo, hi, step, decimals=0):
            self.step = step
            row = QHBoxLayout()
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(round(lo / step), round(hi / step))
            self.slider.setMinimumWidth(220)
            self.spin = QDoubleSpinBox()
            self.spin.setRange(lo, hi)
            self.spin.setSingleStep(step)
            self.spin.setDecimals(decimals)
            self.spin.setValue(float(value))
            self.slider.setValue(round(float(value) / step))
            self.slider.valueChanged.connect(lambda i: self.spin.setValue(i * self.step))
            self.spin.valueChanged.connect(self._spin_changed)
            row.addWidget(self.slider)
            row.addWidget(self.spin)
            self.label = QLabel(label)
            form.addRow(self.label, row)

        def _spin_changed(self, x):
            self.slider.blockSignals(True)
            self.slider.setValue(round(x / self.step))
            self.slider.blockSignals(False)
            refresh()

        def get(self):
            return self.spin.value()

        def setEnabled(self, on):
            for w in (self.slider, self.spin, self.label):
                w.setEnabled(on)

    def check(form, text, value):
        cb = QCheckBox(text)
        cb.setChecked(bool(value))
        cb.toggled.connect(refresh)
        form.addRow(cb)
        return cb

    def text_entry(form, label, value, placeholder=""):
        e = QLineEdit(value)
        e.setPlaceholderText(placeholder)
        e.textChanged.connect(refresh)
        form.addRow(label, e)
        return e

    form = section("Preview")
    view_row = QHBoxLayout()
    view_group = QButtonGroup(win)
    for i, name in enumerate(views):
        rb = QRadioButton(name)
        rb.setChecked(i == 0)
        view_group.addButton(rb)
        view_row.addWidget(rb)
        rb.toggled.connect(refresh)
    form.addRow(view_row)
    current_view = lambda: view_group.checkedButton().text()

    form = section("Line")
    line_width = Num(form, "Width (px)", line_w, 1, 120, 1)
    opacity = Num(form, "Opacity", int(rc.get("opacity", 255)), 0, 255, 1)
    outline_on = check(form, "White outline", rc.get("outline_color") is not None)
    outline_auto = check(form, "Auto outline width", rc.get("outline_width_px") is None)
    outline_width = Num(form, "Outline width (px)",
                        rc.get("outline_width_px") or line_w + max(2, round(line_w * 0.6)), 1, 200, 1)

    form = section("Markers")
    markers = check(form, "Show markers", markers_on)
    show_miles = check(form, "Mile circles", mm.get("show_miles", "miles" not in mm))
    interval = Num(form, "Every (mi)", float(mm.get("interval", 1.0)), 0.5, 20, 0.5, 1)
    marker_radius = Num(form, "Circle radius (px)", radius, 5, 250, 1)
    label_miles = check(form, "Numbers in circles", mm.get("label_miles", True))
    total_miles = text_entry(form, "Total miles",
                             "" if total_default is None else f"{total_default:g}",
                             f"blank = GPS {geom.gps_miles:.1f}")

    form = section("Start / finish")
    start_on = check(form, "Start dot", bool(mm.get("start_color")))
    start_radius = Num(form, "Start radius (px)", mm.get("start_radius_px") or radius * 0.8, 5, 250, 1)
    show_finish = check(form, "Finish marker", mm.get("show_finish", True))
    finish_auto = check(form, "Finish text = total distance", mm.get("finish_label") is None)
    finish_label = text_entry(form, "Finish text", mm.get("finish_label") or "")
    finish_radius = Num(form, "Finish radius (px)", mm.get("finish_radius_px") or radius * 0.8, 5, 250, 1)

    def current_config() -> dict:
        """route_config built from the controls (what gets saved)."""
        out = copy.deepcopy(rc)
        out["line_width_px"] = _num(line_width.get())
        out["outline_color"] = outline_color if outline_on.isChecked() else None
        out["outline_width_px"] = None if outline_auto.isChecked() else _num(outline_width.get())
        out["opacity"] = int(opacity.get())
        m = copy.deepcopy(mm)
        m["enabled"] = markers.isChecked()
        m["show_miles"] = show_miles.isChecked()
        if m["show_miles"] and m.get("miles") == []:
            m.pop("miles")  # legacy "no intermediate markers" switch, superseded by show_miles
        m["interval"] = _num(interval.get(), 2)
        m["label_miles"] = label_miles.isChecked()
        m["radius_px"] = _num(marker_radius.get())
        try:
            tm = float(total_miles.text())
        except ValueError:
            tm = 0
        if tm > 0:
            m["total_miles"] = tm
        else:
            m.pop("total_miles", None)
        m["show_finish"] = show_finish.isChecked()
        if finish_auto.isChecked():
            m.pop("finish_label", None)
        else:
            m["finish_label"] = finish_label.text()
        m["finish_radius_px"] = _num(finish_radius.get())
        m["start_color"] = start_color if start_on.isChecked() else None
        m["start_radius_px"] = _num(start_radius.get())
        out["mile_markers"] = m
        return out

    DEFAULT_STATUS = "Cmd+S save  |  Cmd+Q quit"
    status = QLabel(DEFAULT_STATUS)

    def redraw():
        outline_width.setEnabled(not outline_auto.isChecked())
        finish_label.setEnabled(not finish_auto.isChecked())
        bg, s = _background(current_view())
        try:
            # PIL draws without antialiasing; draw at SS x and downsample to smooth edges.
            SS = 2
            big = (bg.width * SS, bg.height * SS)
            layer = render_route_layer(big, geom, current_config(), scale=s * SS, view=views[current_view()])
            layer = layer.resize(bg.size, Image.Resampling.LANCZOS)
        except Exception as exc:  # bad value mid-typing etc.
            status.setText(f"Preview error: {exc}")
            return
        image_label.setPixmap(_pil_to_qpixmap(Image.alpha_composite(bg, layer), dpr))

    timer.timeout.connect(redraw)

    def save():
        new_rc = current_config()
        fresh = load_configs()  # don't clobber edits made to other entries meanwhile
        fresh[location]["route_config"] = new_rc
        save_configs(fresh)
        write_print_route(cache_dir, location, {**new_rc, "gpx_path": gpx_path}, geom=geom)
        out = compose_print_hillshade(cache_dir, location)
        status.setText("Saved route, print hillshade and config")
        QTimer.singleShot(2500, lambda: status.setText(DEFAULT_STATUS))
        print(f"Saved: {out}")
        print(f"route_config saved to {CONFIG_PATH}")

    buttons = QHBoxLayout()
    save_btn = QPushButton("Save")
    save_btn.clicked.connect(save)
    quit_btn = QPushButton("Quit")
    quit_btn.clicked.connect(win.close)
    buttons.addWidget(save_btn)
    buttons.addWidget(quit_btn)
    panel.addSpacing(12)
    panel.addLayout(buttons)
    panel.addWidget(status)
    note = QLabel(f"Sizes are in map px (print = {pscale:.2f} x)")
    note.setStyleSheet("color: gray")
    panel.addWidget(note)
    panel.addStretch(1)

    QShortcut(QKeySequence.StandardKey.Save, win, activated=save)
    QShortcut(QKeySequence.StandardKey.Quit, win, activated=win.close)

    redraw()
    win.show()
    app.exec()


def main() -> int:
    parser = argparse.ArgumentParser(description="Redraw and restyle the GPX route without rerunning maps_main.py.")
    parser.add_argument("location", help="Location name (key in location_configs.json)")
    parser.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR),
                        help=f"Base directory for cache (default: {DEFAULT_BASE_DIR})")
    parser.add_argument("--auto-accept", action="store_true",
                        help="Redraw from the saved route_config without the GUI.")
    parser.add_argument("--preview", type=int, default=780, help="Preview size in points (default 780)")
    args = parser.parse_args()

    cache_dir = maps_root(Path(args.base_dir)) / args.location
    if not (cache_dir / f"{args.location}_print_meta.json").exists():
        print(f"Error: {cache_dir / (args.location + '_print_meta.json')} not found.")
        print(f"Run: python maps_main.py \"{args.location}\" first.")
        return 1
    if args.auto_accept:
        return run_auto_accept(args.location, cache_dir)
    run_editor(args.location, cache_dir, args.preview)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

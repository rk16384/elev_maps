"""Interactive area picker: draw a polygon on a terrain map and save it as polygon.json.

Replaces the geojson.io -> copy -> new folder -> paste workflow.

Usage:
    python polygon_picker.py                 # opens the picker in your browser
    python polygon_picker.py lotoja          # load lotoja's current area (and route) to edit
    python polygon_picker.py --base-dir /Volumes/sandisk1
    python polygon_picker.py --port 8765 --no-browser

In the browser:
    - Basemaps: Satellite, Topo (contours), Esri Topo, Streets, plus a Hillshade overlay.
    - Modes:
        Rectangle  drag to draw, locked to the chosen aspect ratio + orientation.
                   Drag the center handle to move it and the corner handle to resize.
        Polygon    click to add points; click the first point, double-click or press
                   Enter to close. Backspace removes the last point. Drag points to edit.
        Circle     press at the center and drag out to the radius. Drag inside it or the
                   center handle to move it, drag the east handle to change the radius.
    - Type a folder name, pick Mountain or Map, and press Save.

The file goes to <base>/gradientbounds/mountains/<name>/polygon.json or
<base>/gradientbounds/maps/<name>/polygon.json, as a FeatureCollection with one
Polygon feature (the same format geojson.io exports). A circle is saved as its center
followed by a point on the circle due east (see circle_area.py), which is what
`python interactive_mesh.py <name> radius` reads; reopening it shows the circle again.

With a name, the picker opens on that location's current area: its polygon.json, or
for a map without one, the coordinates in location_configs.json. A map's GPX route
is drawn for reference. Saving a map that already has a location_configs.json entry
also updates that entry's coordinates (maps_main.py only reads polygon.json when it
first creates an entry), so the next maps_main.py run uses the new area.

Needs only the Python standard library. The page loads Leaflet and map tiles from the web.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import xml.etree.ElementTree as ET
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import circle_area
import config_io
import gb_paths

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]*$")


def build_feature_collection(ring: list[list[float]], properties: dict | None = None) -> dict:
    """GeoJSON FeatureCollection matching the geojson.io export format."""
    ring = [[float(lon), float(lat)] for lon, lat in ring]
    if ring[0] != ring[-1]:
        ring.append(list(ring[0]))
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": properties or {},
                "geometry": {"coordinates": [ring], "type": "Polygon"},
            }
        ],
    }


def target_dir(kind: str, name: str, base: str | None) -> Path:
    root = gb_paths.mountains_root(base) if kind == "mountain" else gb_paths.maps_root(base)
    return root / name


def validate_ring(ring) -> str | None:
    if not isinstance(ring, list) or len(ring) < 3:
        return "Polygon needs at least 3 points."
    for pt in ring:
        if not (isinstance(pt, list) and len(pt) == 2):
            return "Bad coordinate in polygon."
        lon, lat = pt
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            return f"Coordinate out of range: {pt}"
    return None


def validate_circle(circle) -> str | None:
    if not isinstance(circle, dict):
        return "Bad circle."
    c, r = circle.get("center"), circle.get("radius_m")
    if not (isinstance(c, list) and len(c) == 2 and -180 <= c[0] <= 180 and -85 <= c[1] <= 85):
        return "Bad circle center."
    if not (isinstance(r, (int, float)) and 1 <= r <= 500_000):
        return "Circle radius must be between 1 m and 500 km."
    return None


def _read_ring_lonlat(path: Path) -> list[list[float]]:
    """Outer ring of a GeoJSON polygon file as [lon, lat] pairs."""
    gj = json.loads(path.read_text())
    if gj.get("type") == "FeatureCollection":
        gj = gj["features"][0]
    if gj.get("type") == "Feature":
        gj = gj["geometry"]
    if gj.get("type") == "MultiPolygon":
        return gj["coordinates"][0][0]
    if gj.get("type") == "Polygon":
        return gj["coordinates"][0]
    raise ValueError(f"{path}: expected a Polygon, got {gj.get('type')}")


def _read_gpx_latlon(path: Path, max_points: int = 3000) -> list[list[float]]:
    """Track (or route) points of a GPX file as [lat, lon], thinned for display."""
    pts = []
    for el in ET.parse(path).getroot().iter():
        if el.tag.rsplit("}", 1)[-1] in ("trkpt", "rtept"):
            pts.append([float(el.get("lat")), float(el.get("lon"))])
    step = max(1, len(pts) // max_points)
    return pts[::step]


def load_initial(name: str, kind: str | None, base: str | None) -> dict:
    """What the page opens on for `python polygon_picker.py <name>`."""
    configs = config_io.load_configs()
    entry = configs.get(name)
    if kind is None:
        if target_dir("map", name, base).exists() or entry is not None:
            kind = "map"
        elif target_dir("mountain", name, base).exists():
            kind = "mountain"
        else:
            kind = "map"
    init = {"name": name, "kind": kind, "ring": None, "circle": None, "source": None, "route": None}

    poly_path = target_dir(kind, name, base) / "polygon.json"
    if poly_path.exists():
        circle = circle_area.read_circle(json.loads(poly_path.read_text()))
        if circle:
            init["circle"] = {"center": circle[0], "radius_m": circle[1]}
        else:
            init["ring"] = _read_ring_lonlat(poly_path)
        init["source"] = str(poly_path)
    elif kind == "map" and entry and entry.get("coordinates"):
        init["ring"] = [[lon, lat] for lat, lon in entry["coordinates"]]
        init["source"] = f"location_configs.json ({name})"

    gpx = ((entry or {}).get("route_config") or {}).get("gpx_path")
    if kind == "map" and not gpx:
        # No configured route: fall back to a GPX sitting in the map's folder.
        map_dir = target_dir(kind, name, base)
        found = sorted(p for p in map_dir.glob("*.gpx") if not p.name.startswith("._")) \
            if map_dir.exists() else []
        if found:
            gpx = str(found[0])
    if kind == "map" and gpx:
        gpx_path = Path(gpx)
        if not gpx_path.is_absolute():
            gpx_path = Path(__file__).resolve().parent / gpx_path
        if gpx_path.exists():
            try:
                init["route"] = _read_gpx_latlon(gpx_path)
            except (ET.ParseError, TypeError, ValueError) as e:
                print(f"Could not read route {gpx_path}: {e}")
    return init


def update_config_coordinates(name: str, ring: list[list[float]]) -> bool:
    """Point an existing map entry in location_configs.json at the saved area."""
    configs = config_io.load_configs()
    entry = configs.get(name)
    if entry is None or entry.get("type") != "coordinates":
        return False
    coords = [[round(lat, 6), round(lon, 6)] for lon, lat in ring]
    if coords[0] != coords[-1]:
        coords.append(list(coords[0]))
    entry["coordinates"] = coords
    config_io.save_configs(configs)
    return True


def make_handler(base: str | None, stop_event: threading.Event, initial: dict | None = None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/initial":
                self._json(200, initial or {})
            elif self.path == "/info":
                self._json(200, {
                    "gb_root": str(gb_paths.gb_root(base)),
                    "mounted": gb_paths.gb_root(base).exists(),
                })
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._json(400, {"ok": False, "error": "Bad request body."})

            if self.path == "/quit":
                self._json(200, {"ok": True})
                stop_event.set()
                return

            if self.path not in ("/check", "/save"):
                return self._json(404, {"ok": False, "error": "not found"})

            kind = data.get("kind")
            name = (data.get("name") or "").strip()
            if kind not in ("mountain", "map"):
                return self._json(400, {"ok": False, "error": "Pick Mountain or Map."})
            if not NAME_RE.match(name) or ".." in name:
                return self._json(400, {
                    "ok": False,
                    "error": "Folder name: letters, numbers, space, . _ - only.",
                })
            if not gb_paths.gb_root(base).exists():
                return self._json(400, {
                    "ok": False,
                    "error": f"{gb_paths.gb_root(base)} not found. Is the drive mounted?",
                })

            folder = target_dir(kind, name, base)
            poly_path = folder / "polygon.json"

            if self.path == "/check":
                return self._json(200, {
                    "ok": True,
                    "path": str(poly_path),
                    "folder_exists": folder.exists(),
                    "polygon_exists": poly_path.exists(),
                })

            circle = data.get("circle")
            if circle is not None:
                err = validate_circle(circle)
                if not err:
                    r_m = float(circle["radius_m"])
                    ring = circle_area.circle_ring(circle["center"], r_m)
                    props = {"shape": "circle", "radius_m": round(r_m, 1)}
                    outline = circle_area.circle_outline(circle["center"], r_m)
            else:
                ring = data.get("ring")
                err = validate_ring(ring)
                props, outline = None, None
            if err:
                return self._json(400, {"ok": False, "error": err})
            if poly_path.exists() and not data.get("overwrite"):
                return self._json(409, {
                    "ok": False, "exists": True,
                    "error": f"{poly_path} already exists.",
                })

            folder.mkdir(parents=True, exist_ok=True)
            fc = build_feature_collection(ring, props)
            poly_path.write_text(json.dumps(fc, indent=2))
            if props:
                print(f"Saved {poly_path}  (circle, radius {props['radius_m'] / 1000:.2f} km)")
            else:
                print(f"Saved {poly_path}  ({len(fc['features'][0]['geometry']['coordinates'][0]) - 1} points)")
            config_updated = False
            if kind == "map":
                try:
                    config_updated = update_config_coordinates(
                        name, outline or fc["features"][0]["geometry"]["coordinates"][0])
                except Exception as e:  # polygon.json is saved either way
                    print(f"Could not update location_configs.json: {e}")
                if config_updated:
                    print(f"Updated coordinates of '{name}' in location_configs.json")
            return self._json(200, {"ok": True, "path": str(poly_path), "config_updated": config_updated})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Draw an area on a map and save polygon.json.")
    parser.add_argument("name", nargs="?", default=None,
                        help="Existing map or mountain to open and edit (e.g. lotoja).")
    parser.add_argument("--kind", choices=("map", "mountain"), default=None,
                        help="With a name: whether it is a map or a mountain (default: detect).")
    parser.add_argument("--base-dir", default=None,
                        help="Drive root (default: $ELEV_MAPS_BASE_DIR or /Volumes/sandisk1).")
    parser.add_argument("--port", type=int, default=0, help="Port (default: any free port).")
    parser.add_argument("--no-browser", action="store_true", help="Don't open a browser.")
    args = parser.parse_args()

    initial = None
    if args.name:
        initial = load_initial(args.name, args.kind, args.base_dir)
        if initial["ring"] or initial["circle"]:
            print(f"Loaded {initial['kind']} '{args.name}' from {initial['source']}")
        else:
            print(f"No saved area for '{args.name}'; draw one and Save.")
        if initial["route"]:
            print(f"Showing route ({len(initial['route'])} points)")

    stop_event = threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.base_dir, stop_event, initial))
    url = f"http://127.0.0.1:{server.server_address[1]}/"

    root = gb_paths.gb_root(args.base_dir)
    print(f"Polygon picker running at {url}")
    print(f"Saving under {root}" + ("" if root.exists() else "  (NOT FOUND: mount the drive)"))
    print("Press Ctrl+C or the Quit button to stop.")

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    if not args.no_browser:
        webbrowser.open(url)
    try:
        stop_event.wait()
    except KeyboardInterrupt:
        pass
    server.shutdown()
    print("Stopped.")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Polygon picker</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #1d1d1f; }
  #app { display: flex; height: 100%; }
  #panel { width: 290px; flex: none; padding: 14px; overflow-y: auto; background: #f6f6f4; border-right: 1px solid #ddd; }
  #map { flex: 1; }
  h1 { font-size: 15px; margin: 0 0 12px; }
  .sec { margin-bottom: 16px; }
  .lbl { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; color: #666; margin-bottom: 6px; }
  .seg { display: flex; border: 1px solid #bbb; border-radius: 6px; overflow: hidden; }
  .seg button { flex: 1; border: 0; padding: 7px 4px; background: #fff; cursor: pointer; font: inherit; }
  .seg button + button { border-left: 1px solid #bbb; }
  .seg button.on { background: #2b5d8a; color: #fff; }
  select, input[type=text] { width: 100%; padding: 6px 8px; font: inherit; border: 1px solid #bbb; border-radius: 6px; background: #fff; }
  .row { display: flex; gap: 6px; }
  .btn { padding: 7px 10px; font: inherit; border: 1px solid #bbb; border-radius: 6px; background: #fff; cursor: pointer; }
  .btn:hover { background: #eee; }
  .btn.primary { width: 100%; background: #2b5d8a; border-color: #2b5d8a; color: #fff; font-weight: 600; padding: 9px; }
  .btn.primary:disabled { background: #9ab; border-color: #9ab; cursor: default; }
  .hint { color: #555; font-size: 12px; margin-top: 6px; }
  .mono { font-family: ui-monospace, Menlo, monospace; font-size: 11px; word-break: break-all; }
  #msg { margin-top: 8px; font-size: 12px; }
  #msg.err { color: #b00020; } #msg.ok { color: #1b7a3a; }
  .hidden { display: none; }
  .vtx { background: #fff; border: 2px solid #e8590c; border-radius: 50%; }
  .vtx.first { background: #e8590c; }
  .handle { background: #fff; border: 2px solid #2b5d8a; border-radius: 3px; }
  .handle.move { border-radius: 50%; cursor: move; }
  .leaflet-container.drawing { cursor: crosshair; }
  .leaflet-container.panning, .leaflet-container.panning * { cursor: grab !important; }
  path.shape { cursor: move; }
</style>
</head>
<body>
<div id="app">
  <div id="panel">
    <h1>Polygon picker</h1>

    <div class="sec">
      <div class="lbl">Go to</div>
      <div class="row">
        <input type="text" id="search" placeholder="Place name or lat, lon">
        <button class="btn" id="searchBtn">Go</button>
      </div>
      <div id="searchMsg" class="hint"></div>
    </div>

    <div class="sec">
      <div class="lbl">Draw</div>
      <div class="seg" id="modes">
        <button data-mode="rect" class="on">Rectangle</button>
        <button data-mode="poly">Polygon</button>
        <button data-mode="circle">Circle</button>
      </div>
      <div id="rectOpts" style="margin-top:8px">
        <div class="row">
          <select id="ratio">
            <option value="1:1">1:1 square</option>
            <option value="5:4" selected>5:4 (10x8)</option>
            <option value="4:3">4:3 (24x32)</option>
            <option value="14:11">14:11</option>
            <option value="7:5">7:5</option>
            <option value="3:2">3:2 (6x4, 18x12, 20x30)</option>
            <option value="16:9">16:9</option>
            <option value="2:1">2:1 panorama</option>
            <option value="free">Free</option>
          </select>
        </div>
        <div class="seg" id="orient" style="margin-top:6px">
          <button data-o="landscape" class="on">Landscape</button>
          <button data-o="portrait">Portrait</button>
        </div>
      </div>
      <div class="hint" id="modeHint"></div>
      <div class="row" style="margin-top:8px">
        <button class="btn" id="clearShape">Clear shape</button>
      </div>
      <div class="hint" id="stats"></div>
    </div>

    <div class="sec">
      <div class="lbl">Save to</div>
      <div class="seg" id="kind">
        <button data-k="mountain" class="on">Mountain</button>
        <button data-k="map">Map</button>
      </div>
      <input type="text" id="name" placeholder="folder name, e.g. mt-baker" style="margin-top:8px">
      <div class="hint mono" id="pathPreview"></div>
    </div>

    <button class="btn primary" id="save" disabled>Save polygon.json</button>
    <div id="msg"></div>

    <div class="sec" style="margin-top:24px">
      <button class="btn" id="copy">Copy GeoJSON</button>
      <button class="btn" id="quit">Quit</button>
    </div>
  </div>
  <div id="map"></div>
</div>

<script>
// ---------- map + layers ----------
const map = L.map('map', { doubleClickZoom: false, scrollWheelZoom: false, zoomSnap: 0, zoomDelta: 1 })
  .setView([40.4, -111.7], 9);

// Trackpad: two-finger scroll pans, pinch (sent by the browser as ctrl+wheel) zooms.
map.getContainer().addEventListener('wheel', e => {
  e.preventDefault();
  if (e.ctrlKey || e.metaKey) {
    const z = Math.max(map.getMinZoom(), Math.min(map.getMaxZoom(), map.getZoom() - e.deltaY * 0.01));
    map.setZoomAround(map.mouseEventToContainerPoint(e), z, { animate: false });
  } else {
    const k = e.deltaMode === 1 ? 16 : 1;   // lines -> px
    map.panBy([e.deltaX * k, e.deltaY * k], { animate: false });
  }
}, { passive: false });

// Hold Space and drag to pan in any mode.
let spaceDown = false;
document.addEventListener('keydown', e => {
  if (e.code === 'Space' && e.target.tagName !== 'INPUT' && e.target.tagName !== 'SELECT') {
    e.preventDefault();
    if (!spaceDown) { spaceDown = true; map.getContainer().classList.add('panning'); }
  }
});
document.addEventListener('keyup', e => {
  if (e.code === 'Space') { spaceDown = false; map.getContainer().classList.remove('panning'); }
});
const esri = 'https://server.arcgisonline.com/ArcGIS/rest/services/';
const base = {
  'Satellite': L.tileLayer(esri + 'World_Imagery/MapServer/tile/{z}/{y}/{x}', { maxZoom: 19, attribution: 'Esri, Maxar' }),
  'Topo (contours)': L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png', { maxZoom: 17, attribution: '&copy; OpenTopoMap, OSM' }),
  'Esri Topo': L.tileLayer(esri + 'World_Topo_Map/MapServer/tile/{z}/{y}/{x}', { maxZoom: 19, attribution: 'Esri' }),
  'Streets': L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '&copy; OpenStreetMap' }),
};
const hillshade = L.tileLayer(esri + 'Elevation/World_Hillshade/MapServer/tile/{z}/{y}/{x}', { maxZoom: 16, opacity: 0.45, attribution: 'Esri' });
const labels = L.tileLayer(esri + 'Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}', { maxZoom: 19 });
base['Satellite'].addTo(map); hillshade.addTo(map); labels.addTo(map);
L.control.layers(base, { 'Hillshade': hillshade, 'Labels': labels }, { collapsed: false }).addTo(map);
L.control.scale({ imperial: true, metric: true }).addTo(map);

// ---------- state ----------
let mode = 'rect', orient = 'landscape', kind = 'mountain';
let shapeLayer = null;      // L.polygon of the final shape
let rect = null;            // {s,w,n,e} for rectangle mode
let polyPts = [];           // [L.LatLng] for polygon mode
let polyClosed = false;
let circ = null;            // {c: L.LatLng center, r: radius in metres} for circle mode
let handles = L.layerGroup().addTo(map);
let dragState = null;
const SHAPE_STYLE = { color: '#e8590c', weight: 2.5, fillOpacity: 0.12, className: 'shape', bubblingMouseEvents: false };
const LINE_STYLE = { color: '#e8590c', weight: 2.5, dashArray: '6 4', interactive: false };

const $ = id => document.getElementById(id);
const HINTS = {
  rect: 'Drag on the map to draw. Drag inside it to move, drag any ■ corner to resize. Ratio is in ground distance.',
  poly: 'Click to add points. Click the first point, double-click or Enter to close. Backspace undoes. Drag points to edit, drag inside to move. Clear shape to start over.',
  circle: 'Press at the center and drag out to the radius. Drag inside it to move, drag the ■ east handle to resize. Saved as center + a point due east.',
};

function segment(id, attr, cb) {
  $(id).querySelectorAll('button').forEach(b => b.onclick = () => {
    $(id).querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    cb(b.dataset[attr]);
  });
}
segment('modes', 'mode', m => setMode(m));
segment('orient', 'o', o => { orient = o; if (rect) { rect = reshape(rect); redraw(); } });
segment('kind', 'k', k => { kind = k; checkPath(); });
$('ratio').onchange = () => { if (rect) { rect = reshape(rect); redraw(); } };

function setMode(m) {
  mode = m;
  $('rectOpts').classList.toggle('hidden', m !== 'rect');
  $('modeHint').textContent = HINTS[m];
  map.getContainer().classList.add('drawing');
  // switching between rect and poly converts nothing; keep current shape until a new one is drawn
  if (m === 'poly' && rect) { /* keep rectangle visible until user clicks */ }
}
setMode('rect');

// ---------- geometry helpers ----------
// local equirectangular metres around a latitude
// Metres per degree on the WGS84 ellipsoid at a given latitude. A degree of longitude
// shrinks with cos(lat), so all ratios are worked out in metres, never in degrees.
const WGS_A = 6378137, WGS_E2 = 6.69437999014e-3, RAD = Math.PI / 180;
const mLat = lat => { const s = Math.sin(lat * RAD); return RAD * WGS_A * (1 - WGS_E2) / Math.pow(1 - WGS_E2 * s * s, 1.5); };
const mLon = lat => { const s = Math.sin(lat * RAD); return RAD * WGS_A * Math.cos(lat * RAD) / Math.sqrt(1 - WGS_E2 * s * s); };

// Circle distances use the same flat factor as interactive_mesh.load_radius_from_geojson
// (and circle_area.py), so the radius saved here reads back identically there.
const M_PER_DEG = 111320;
const cLon = lat => M_PER_DEG * Math.cos(lat * RAD);
const eastOf = (c, r) => L.latLng(c.lat, c.lng + r / cLon(c.lat));
const radiusTo = (c, p) => Math.hypot((p.lng - c.lng) * cLon(c.lat), (p.lat - c.lat) * M_PER_DEG);

// current shape, to restore if a new drag is too small to count
const snapshot = () => ({ rect, polyPts, polyClosed, circ });
function restore(s) { ({ rect, polyPts, polyClosed, circ } = s); }

function ratioValue() {
  const v = $('ratio').value;
  if (v === 'free') return null;
  const [a, b] = v.split(':').map(Number);
  const r = Math.max(a, b) / Math.min(a, b);
  return orient === 'landscape' ? r : 1 / r;   // width / height
}

// fit rectangle {s,w,n,e} to ratio keeping center and area
function reshape(r) {
  const R = ratioValue(); if (!R) return r;
  const cLat = (r.s + r.n) / 2, cLon = (r.w + r.e) / 2;
  const wm = (r.e - r.w) * mLon(cLat), hm = (r.n - r.s) * mLat(cLat);
  const area = wm * hm;
  const nh = Math.sqrt(area / R), nw = nh * R;
  const dLat = nh / mLat(cLat) / 2, dLon = nw / mLon(cLat) / 2;
  return { s: cLat - dLat, n: cLat + dLat, w: cLon - dLon, e: cLon + dLon };
}

// rectangle from fixed anchor corner to a dragged point, honoring ratio
function rectFrom(anchor, p) {
  const R = ratioValue();
  let dLat = p.lat - anchor.lat, dLon = p.lng - anchor.lng;
  if (R) {
    const sLat = Math.sign(dLat || 1), sLon = Math.sign(dLon || 1);
    const midLat = anchor.lat + dLat / 2;
    let wm = Math.abs(dLon) * mLon(midLat), hm = Math.abs(dLat) * mLat(midLat);
    if (wm / R > hm) hm = wm / R; else wm = hm * R;
    // the center latitude depends on the height, so settle it with a few passes
    for (let i = 0; i < 4; i++) {
      const c = anchor.lat + sLat * (Math.abs(dLat) / 2);
      dLat = sLat * hm / mLat(c);
      dLon = sLon * wm / mLon(anchor.lat + dLat / 2);
    }
  }
  const a = anchor.lat, b = anchor.lat + dLat, c = anchor.lng, d = anchor.lng + dLon;
  return { s: Math.min(a, b), n: Math.max(a, b), w: Math.min(c, d), e: Math.max(c, d) };
}

function rectRing(r) { return [[r.s, r.w], [r.n, r.w], [r.n, r.e], [r.s, r.e]]; }

function ringLonLat() {
  let pts;
  if (rect) pts = rectRing(rect).map(([lat, lon]) => [lon, lat]);
  else if (polyClosed && polyPts.length >= 3) pts = polyPts.map(p => [p.lng, p.lat]);
  else return null;
  // counter-clockwise (RFC 7946 exterior ring)
  let a = 0;
  for (let i = 0; i < pts.length; i++) { const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % pts.length]; a += x1 * y2 - x2 * y1; }
  if (a < 0) pts.reverse();
  pts.push([...pts[0]]);
  return pts;
}

function circleStats() {
  const r = circ.r / 1000;
  return `Circle radius ${r.toFixed(2)} km (${(r / 1.609).toFixed(2)} mi) · ` +
         `diameter ${(2 * r).toFixed(1)} km · area ${(Math.PI * r * r).toFixed(1)} km²`;
}

function areaStats(ring) {
  if (!ring) return '';
  const lats = ring.map(p => p[1]), lons = ring.map(p => p[0]);
  const cLat = (Math.min(...lats) + Math.max(...lats)) / 2;
  const w = (Math.max(...lons) - Math.min(...lons)) * mLon(cLat) / 1000;
  const h = (Math.max(...lats) - Math.min(...lats)) * mLat(cLat) / 1000;
  let a = 0;
  for (let i = 0; i < ring.length - 1; i++) {
    const x1 = ring[i][0] * mLon(cLat), y1 = ring[i][1] * mLat(cLat), x2 = ring[i+1][0] * mLon(cLat), y2 = ring[i+1][1] * mLat(cLat);
    a += x1 * y2 - x2 * y1;
  }
  const km2 = Math.abs(a) / 2 / 1e6;
  const r = w >= h ? `${(w / h).toFixed(3)}:1 landscape` : `1:${(h / w).toFixed(3)} portrait`;
  return `Extent ${w.toFixed(1)} × ${h.toFixed(1)} km (${(w/1.609).toFixed(1)} × ${(h/1.609).toFixed(1)} mi) · ` +
         `ground ratio ${r} · ` +
         `area ${km2.toFixed(1)} km² · ${ring.length - 1} pts`;
}

// ---------- drawing ----------
function icon(cls) { return L.divIcon({ className: cls, iconSize: [12, 12] }); }

function redraw() {
  if (shapeLayer) { map.removeLayer(shapeLayer); shapeLayer = null; }
  handles.clearLayers();
  if (rect) {
    shapeLayer = L.polygon(rectRing(rect), SHAPE_STYLE).addTo(map);
    // each corner resizes against the opposite corner
    const corners = [[rect.s, rect.w, rect.n, rect.e], [rect.s, rect.e, rect.n, rect.w],
                     [rect.n, rect.w, rect.s, rect.e], [rect.n, rect.e, rect.s, rect.w]];
    corners.forEach(([lat, lon, aLat, aLon]) => {
      const anchor = L.latLng(aLat, aLon);
      L.marker([lat, lon], { icon: icon('handle'), draggable: true }).addTo(handles)
        .on('drag', e => { rect = rectFrom(anchor, e.target.getLatLng()); shapeLayer.setLatLngs(rectRing(rect)); updateStatus(); })
        .on('dragend', redraw);
    });
  } else if (circ) {
    shapeLayer = L.circle(circ.c, { ...SHAPE_STYLE, radius: circ.r }).addTo(map);
    const edge = L.marker(eastOf(circ.c, circ.r), { icon: icon('handle'), draggable: true }).addTo(handles)
      .on('drag', e => { circ.r = radiusTo(circ.c, e.target.getLatLng()); shapeLayer.setRadius(circ.r); updateStatus(); })
      .on('dragend', redraw);   // snaps the handle back to due east
    L.marker(circ.c, { icon: icon('handle move'), draggable: true }).addTo(handles)
      .on('drag', e => { circ.c = e.target.getLatLng(); shapeLayer.setLatLng(circ.c); edge.setLatLng(eastOf(circ.c, circ.r)); updateStatus(); })
      .on('dragend', redraw);
  } else if (polyPts.length) {
    if (polyClosed) {
      shapeLayer = L.polygon(polyPts, SHAPE_STYLE).addTo(map);
    } else {
      shapeLayer = L.polyline(polyPts, LINE_STYLE).addTo(map);
    }
    polyPts.forEach((p, i) => {
      const m = L.marker(p, { icon: icon('vtx' + (i === 0 ? ' first' : '')), draggable: true }).addTo(handles);
      m.on('drag', e => { polyPts[i] = e.target.getLatLng(); shapeLayer.setLatLngs(polyPts); updateStatus(); });
      m.on('click', () => { if (i === 0 && !polyClosed && polyPts.length >= 3) closePoly(); });
    });
  }
  updateStatus();
}

// Drag the whole shape. Offsets are kept in ground metres so the size doesn't change
// when it moves north or south.
function startMove(e) {
  if (circ) {
    dragState = { type: 'cmove', start: e.latlng, c0: circ.c };
    handles.clearLayers();
    map.dragging.disable();
    L.DomEvent.preventDefault(e.originalEvent);
    return;
  }
  const pts = rect ? rectRing(rect).map(([lat, lon]) => L.latLng(lat, lon)) : polyPts;
  const b = L.latLngBounds(pts), c = b.getCenter();
  const offs = pts.map(p => [(p.lng - c.lng) * mLon(c.lat), (p.lat - c.lat) * mLat(c.lat)]);
  dragState = { type: 'move', start: e.latlng, c, offs, isRect: !!rect };
  handles.clearLayers();
  map.dragging.disable();
  L.DomEvent.preventDefault(e.originalEvent);
}

function startCircle(ll) {
  dragState = { type: 'circle', prev: snapshot() };
  rect = null; polyPts = []; polyClosed = false;
  circ = { c: ll, r: 0 };
  redraw();
  map.dragging.disable();
}

function closePoly() { polyClosed = true; redraw(); }

function clearShape() { rect = null; polyPts = []; polyClosed = false; circ = null; redraw(); }

function onShapeTarget(ev) {
  return ev.target instanceof Element && ev.target.closest('path.shape');
}
map.on('mousedown', e => {
  if (spaceDown || e.originalEvent.button !== 0) return;
  // presses on a corner/vertex handle belong to the handle's own drag
  if (e.originalEvent.target instanceof Element && e.originalEvent.target.closest('.leaflet-marker-icon')) return;
  if (shapeLayer && onShapeTarget(e.originalEvent) && (rect || polyClosed || circ)) return startMove(e);
  if (mode === 'rect') {
    dragState = { type: 'rect', anchor: e.latlng, prev: snapshot() };
    map.dragging.disable();
  } else if (mode === 'circle') {
    startCircle(e.latlng);
  }
});
// rubber band while placing polygon points
map.on('mousemove', e => {
  if (!dragState && mode === 'poly' && polyPts.length && !polyClosed && shapeLayer) shapeLayer.setLatLngs([...polyPts, e.latlng]);
});
// drags are tracked on the document so they keep working over the shape and off the map
document.addEventListener('mousemove', ev => {
  if (!dragState) return;
  const ll = map.mouseEventToLatLng(ev);
  if (dragState.type === 'rect') {
    polyPts = []; polyClosed = false; circ = null;
    rect = rectFrom(dragState.anchor, ll);
    if (!shapeLayer || !(shapeLayer instanceof L.Polygon)) redraw();
    handles.clearLayers(); shapeLayer.setLatLngs(rectRing(rect)); updateStatus();
  } else if (dragState.type === 'circle') {
    circ.r = radiusTo(circ.c, ll);
    shapeLayer.setRadius(circ.r); handles.clearLayers(); updateStatus();
  } else if (dragState.type === 'cmove') {
    const d = dragState;
    circ.c = L.latLng(d.c0.lat + ll.lat - d.start.lat, d.c0.lng + ll.lng - d.start.lng);
    shapeLayer.setLatLng(circ.c); updateStatus();
  } else if (dragState.type === 'move') {
    const d = dragState;
    const c = L.latLng(d.c.lat + ll.lat - d.start.lat, d.c.lng + ll.lng - d.start.lng);
    const pts = d.offs.map(([dx, dy]) => L.latLng(c.lat + dy / mLat(c.lat), c.lng + dx / mLon(c.lat)));
    if (d.isRect) {
      const b = L.latLngBounds(pts);
      rect = { s: b.getSouth(), n: b.getNorth(), w: b.getWest(), e: b.getEast() };
      shapeLayer.setLatLngs(rectRing(rect));
    } else {
      polyPts = pts; shapeLayer.setLatLngs(polyPts);
    }
    updateStatus();
  }
});
document.addEventListener('mouseup', () => {
  if (!dragState) return;
  if (dragState.type === 'rect') {
    const px = rect && map.latLngToContainerPoint([rect.n, rect.e]).distanceTo(map.latLngToContainerPoint([rect.s, rect.w]));
    if (!rect || px < 8) restore(dragState.prev);
    redraw();
  } else if (dragState.type === 'circle') {
    const px = map.latLngToContainerPoint(circ.c).distanceTo(map.latLngToContainerPoint(eastOf(circ.c, circ.r)));
    if (px < 8) restore(dragState.prev);
    redraw();
  } else if (dragState.type === 'move' || dragState.type === 'cmove') {
    redraw();
  }
  dragState = null;
  map.dragging.enable();
});
map.on('click', e => {
  if (mode !== 'poly' || spaceDown) return;
  if (rect || polyClosed || circ) { msg('Press "Clear shape" to start a new polygon.', 'err'); return; }
  polyPts.push(e.latlng); redraw();
});
map.on('dblclick', () => {
  if (mode !== 'poly' || polyClosed) return;
  // the dblclick also fired two clicks; drop the duplicate point
  if (polyPts.length >= 2 && map.distance(polyPts.at(-1), polyPts.at(-2)) < 1e-3 * 1000) polyPts.pop();
  if (polyPts.length >= 3) closePoly();
});
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (mode === 'poly' && !polyClosed) {
    if (e.key === 'Enter' && polyPts.length >= 3) closePoly();
    if (e.key === 'Backspace' && polyPts.length) { polyPts.pop(); redraw(); e.preventDefault(); }
  }
  if (e.key === 'Escape') { if (mode === 'poly' && !polyClosed) clearShape(); }
});
$('clearShape').onclick = clearShape;

// ---------- search ----------
async function search() {
  const q = $('search').value.trim(); if (!q) return;
  const m = q.match(/^\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (m) { map.setView([+m[1], +m[2]], 12); $('searchMsg').textContent = ''; return; }
  $('searchMsg').textContent = 'Searching…';
  try {
    const r = await fetch('https://nominatim.openstreetmap.org/search?format=json&limit=1&q=' + encodeURIComponent(q));
    const j = await r.json();
    if (!j.length) { $('searchMsg').textContent = 'Not found.'; return; }
    const [s, n, w, e] = j[0].boundingbox.map(Number);
    map.fitBounds([[s, w], [n, e]], { maxZoom: 13 });
    $('searchMsg').textContent = j[0].display_name;
  } catch (err) { $('searchMsg').textContent = 'Search failed: ' + err; }
}
$('searchBtn').onclick = search;
$('search').onkeydown = e => { if (e.key === 'Enter') search(); };

// ---------- save ----------
function msg(text, cls) { $('msg').textContent = text; $('msg').className = cls || ''; }

async function post(path, body) {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  return [r.status, await r.json()];
}

let checkTimer = null;
function checkPath() {
  clearTimeout(checkTimer);
  const name = $('name').value.trim();
  if (!name) { $('pathPreview').textContent = ''; updateStatus(); return; }
  checkTimer = setTimeout(async () => {
    const [, j] = await post('/check', { kind, name });
    if (!j.ok) $('pathPreview').innerHTML = '<span style="color:#b00020">' + j.error + '</span>';
    else $('pathPreview').textContent = j.path + (j.polygon_exists ? '  (exists: will ask to overwrite)' : j.folder_exists ? '  (folder exists)' : '');
    updateStatus();
  }, 200);
}
$('name').oninput = checkPath;

function updateStatus() {
  const ring = ringLonLat();
  $('stats').textContent = circ ? circleStats() : areaStats(ring);
  $('save').disabled = !((ring || circ) && $('name').value.trim());
}

// What /save gets: a circle as center + radius (the server writes center + east point),
// anything else as its ring.
function shapeBody() {
  if (circ) return { circle: { center: [circ.c.lng, circ.c.lat], radius_m: circ.r } };
  const ring = ringLonLat();
  return ring ? { ring } : null;
}

// Same layout circle_area.circle_ring writes: center, due east, due north, center.
function circleRingLonLat() {
  const { c, r } = circ;
  return [[c.lng, c.lat], [eastOf(c, r).lng, c.lat], [c.lng, c.lat + r / M_PER_DEG], [c.lng, c.lat]];
}

$('save').onclick = async () => {
  const shape = shapeBody(); const name = $('name').value.trim();
  if (!shape || !name) return;
  let [status, j] = await post('/save', { kind, name, ...shape });
  if (status === 409 && j.exists) {
    if (!confirm(j.error + '\n\nOverwrite it?')) { msg('Not saved.', 'err'); return; }
    [status, j] = await post('/save', { kind, name, ...shape, overwrite: true });
  }
  if (j.ok) {
    msg('Saved ' + j.path + (j.config_updated ? ' and updated location_configs.json' : ''), 'ok');
    checkPath();
  } else msg(j.error, 'err');
};

$('copy').onclick = async () => {
  const ring = circ ? circleRingLonLat() : ringLonLat(); if (!ring) { msg('Draw a shape first.', 'err'); return; }
  const props = circ ? { shape: 'circle', radius_m: Math.round(circ.r * 10) / 10 } : {};
  const fc = { type: 'FeatureCollection', features: [{ type: 'Feature', properties: props, geometry: { coordinates: [ring], type: 'Polygon' } }] };
  await navigator.clipboard.writeText(JSON.stringify(fc, null, 2));
  msg('GeoJSON copied to clipboard.', 'ok');
};

$('quit').onclick = async () => {
  try { await post('/quit', {}); } catch (e) {}
  document.body.innerHTML = '<p style="padding:20px;font:15px sans-serif">Picker stopped. You can close this tab.</p>';
};

fetch('/info').then(r => r.json()).then(j => { if (!j.mounted) msg(j.gb_root + ' not found. Mount the drive before saving.', 'err'); });

// ---------- open an existing location (python polygon_picker.py <name>) ----------
function setSeg(id, attr, val) {
  $(id).querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset[attr] === val));
}

// The ratio option matching a rectangle's ground ratio (within 0.5%), or 'free'.
function matchRatio(r) {
  const R = Math.max(r, 1 / r);
  for (const o of $('ratio').options) {
    if (o.value === 'free') continue;
    const [a, b] = o.value.split(':').map(Number);
    if (Math.abs(Math.max(a, b) / Math.min(a, b) / R - 1) < 0.005) return o.value;
  }
  return 'free';
}

fetch('/initial').then(r => r.json()).then(init => {
  if (!init.name) return;
  kind = init.kind; setSeg('kind', 'k', kind);
  $('name').value = init.name; checkPath();
  const bounds = L.latLngBounds([]);
  if (init.route && init.route.length) {
    L.polyline(init.route, { color: '#1c7ed6', weight: 3, opacity: 0.9, interactive: false }).addTo(map);
    init.route.forEach(p => bounds.extend(p));
  }
  if (init.circle) {
    const [lon, lat] = init.circle.center;
    circ = { c: L.latLng(lat, lon), r: init.circle.radius_m };
    setSeg('modes', 'mode', 'circle'); setMode('circle');
    redraw();
    bounds.extend(shapeLayer.getBounds());
    msg('Loaded ' + init.name + ' (circle) from ' + init.source + '. Edit it and Save to overwrite.', 'ok');
  } else if (init.ring && init.ring.length >= 3) {
    let pts = init.ring.map(([lon, lat]) => L.latLng(lat, lon));
    if (pts.length > 1 && pts[0].equals(pts.at(-1))) pts = pts.slice(0, -1);
    const lats = [...new Set(pts.map(p => p.lat.toFixed(7)))], lons = [...new Set(pts.map(p => p.lng.toFixed(7)))];
    if (pts.length === 4 && lats.length === 2 && lons.length === 2) {
      const b = L.latLngBounds(pts);
      rect = { s: b.getSouth(), n: b.getNorth(), w: b.getWest(), e: b.getEast() };
      const cLat = (rect.s + rect.n) / 2;
      const r = (rect.e - rect.w) * mLon(cLat) / ((rect.n - rect.s) * mLat(cLat));
      orient = r >= 1 ? 'landscape' : 'portrait'; setSeg('orient', 'o', orient);
      $('ratio').value = matchRatio(r);
      setSeg('modes', 'mode', 'rect'); setMode('rect');
    } else {
      polyPts = pts; polyClosed = true;
      setSeg('modes', 'mode', 'poly'); setMode('poly');
    }
    pts.forEach(p => bounds.extend(p));
    redraw();
    msg('Loaded ' + init.name + ' from ' + init.source + '. Edit it and Save to overwrite.', 'ok');
  }
  if (bounds.isValid()) map.fitBounds(bounds, { padding: [30, 30] });
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()

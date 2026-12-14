"""Top-down overview map of a folder of GPX tracks (one file per segment/day).

Writes a standalone Leaflet HTML map with a topo basemap (towns + peaks labeled),
each track drawn in its own color and labeled at its midpoint.

Usage:
    python gpx_overview_map.py /Volumes/sandisk1/data_cache/mountain_mesh_data/cerk-montblanc
    python gpx_overview_map.py <gpx_dir> -o out.html
"""
import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
          "#a65628", "#f781bf", "#17becf", "#bcbd22", "#000000"]


def read_gpx(path):
    root = ET.parse(path).getroot()
    ns = {"g": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {"g": ""}
    pts = [(float(p.get("lat")), float(p.get("lon")))
           for p in root.iter(f"{{{ns['g']}}}trkpt" if ns["g"] else "trkpt")]
    return pts


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gpx_dir", type=Path)
    ap.add_argument("-o", "--out", type=Path)
    args = ap.parse_args()

    files = sorted([f for f in args.gpx_dir.iterdir()
                    if f.is_file() and not f.name.startswith(".")], key=natural_key)
    tracks = []
    for i, f in enumerate(files):
        try:
            pts = read_gpx(f)
        except ET.ParseError:
            continue
        if not pts:
            continue
        step = max(1, len(pts) // 2000)  # thin for a light HTML file
        pts = pts[::step] + [pts[-1]]
        tracks.append({"name": f.stem, "color": COLORS[i % len(COLORS)], "pts": pts})
        print(f"{f.name}: {len(pts)} pts")

    out = args.out or args.gpx_dir / "overview_map.html"
    html = TEMPLATE.replace("__TRACKS__", json.dumps(tracks)).replace(
        "__TITLE__", args.gpx_dir.name)
    out.write_text(html)
    print(f"Wrote {out}")


TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body,#map{height:100%;margin:0}
 .seg-label{background:#fff;border:2px solid;border-radius:4px;padding:1px 5px;
   font:bold 12px sans-serif;white-space:nowrap}
</style></head><body><div id="map"></div>
<script>
const tracks = __TRACKS__;
const map = L.map('map');
L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png', {
  maxZoom: 17, attribution: '&copy; OpenStreetMap contributors, SRTM | &copy; OpenTopoMap (CC-BY-SA)'
}).addTo(map);
const all = [];
tracks.forEach(t => {
  L.polyline(t.pts, {color: t.color, weight: 4, opacity: 0.9}).addTo(map).bindPopup(t.name);
  const mid = t.pts[Math.floor(t.pts.length / 2)];
  L.marker(mid, {icon: L.divIcon({className: '', html:
    `<span class="seg-label" style="border-color:${t.color};color:${t.color}">${t.name}</span>`,
    iconAnchor: [20, 10]})}).addTo(map);
  all.push(...t.pts);
});
map.fitBounds(all, {padding: [30, 30]});
</script></body></html>
"""

if __name__ == "__main__":
    main()

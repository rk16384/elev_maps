"""OSM map features for the poster: towns, peaks, lakes, major rivers.

Fetches from Overpass (cached as JSON) and draws onto a georeferenced image:
  - lakes filled black, major rivers as thin black lines
  - towns/peaks: black dot + label (white halo); peaks get elevation

Selection rules (see select_labels):
  - towns/cities in the bbox
  - villages within NEAR_KM of the route
  - the highest peaks in the bbox and peaks within NEAR_KM of the route,
    thinned with a minimum spacing, plus an always-include list
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter",
             "https://overpass.private.coffee/api/interpreter"]
UA = {"User-Agent": "elev-maps-poster/1.0"}

ALWAYS_PEAKS = {"Mont Blanc", "Grandes Jorasses", "Aiguille Verte", "Dent du Géant",
                "Aiguille du Midi", "Mont Dolent", "Aiguille de Bionnassay", "Le Brévent"}
SKIP_PLACES: set[str] = set()


def overpass(query: str, cache: Path, tries: int = 8) -> dict:
    if cache.exists():
        try:
            return json.loads(cache.read_text())
        except json.JSONDecodeError:
            pass
    delay = 15
    for i in range(tries):
        url = ENDPOINTS[i % len(ENDPOINTS)]
        try:
            r = requests.post(url, data={"data": query}, headers=UA, timeout=400)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(r.text)
                return r.json()
            print(f"  overpass {url}: HTTP {r.status_code}, retry in {delay}s")
        except requests.RequestException as e:
            print(f"  overpass {url}: {e}, retry in {delay}s")
        time.sleep(delay)
        delay = min(delay * 2, 120)
    raise RuntimeError("Overpass unavailable")


def fetch(bbox, cache_dir: Path) -> tuple[dict, dict]:
    W, S, E, N = bbox
    b = f"{S},{W},{N},{E}"
    pts = overpass(f'[out:json][timeout:180];(node[place~"^(city|town|village)$"]({b});'
                   f'node[natural=peak][ele]({b}););out body;', cache_dir / "points.json")
    water = overpass(f'[out:json][timeout:300];(way[natural=water]({b});relation[natural=water]({b});'
                     f'way[waterway=river]({b}););out geom;', cache_dir / "water.json")
    return pts, water


def _km(lon1, lat1, lon2, lat2):
    x = math.radians(lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
    return 6371.0 * math.hypot(x, math.radians(lat2 - lat1))


def dist_to_route_km(lon, lat, route_ll: np.ndarray) -> float:
    c = math.cos(math.radians(lat))
    d = np.hypot((route_ll[:, 0] - lon) * c, route_ll[:, 1] - lat)
    return float(d.min() * 111.2)


def select_labels(pts: dict, route_ll: np.ndarray, near_km=1.5, n_high=3, peak_near_km=1.5,
                  n_near=5, min_sep_km=3.0, peak_sep_km=6.0,
                  pass_near_km=0.3, pass_sep_km=2.0) -> list[dict]:
    els = pts["elements"]
    labels = []
    for e in els:
        t = e.get("tags", {})
        name = t.get("name:en") or t.get("name")
        if not name or name in SKIP_PLACES:
            continue
        lon, lat = e["lon"], e["lat"]
        if t.get("place") in ("city", "town"):
            labels.append(dict(kind="town", name=name, lon=lon, lat=lat, prio=3))
        elif t.get("place") == "village" and dist_to_route_km(lon, lat, route_ll) <= near_km:
            labels.append(dict(kind="town", name=name, lon=lon, lat=lat, prio=2.8))
    # peaks
    peaks = []
    for e in els:
        t = e.get("tags", {})
        if t.get("natural") != "peak" or not t.get("name"):
            continue
        try:
            ele = float(str(t["ele"]).replace(",", ".").split()[0])
        except (ValueError, KeyError):
            continue
        peaks.append(dict(kind="peak", name=t.get("name"), lon=e["lon"], lat=e["lat"], ele=ele,
                          near=dist_to_route_km(e["lon"], e["lat"], route_ll)))
    peaks.sort(key=lambda p: -p["ele"])
    # OSM names are often bilingual/compound ("Mont Blanc / Monte Bianco",
    # "Grandes Jorasses - Pointe Walker"): match by prefix, show the short name.
    for p in peaks:
        for short in ALWAYS_PEAKS:
            if p["name"] == short or p["name"].startswith(short + " "):
                p["name"] = short
    chosen = [p for p in peaks if p["name"] in ALWAYS_PEAKS]
    chosen = [p for k, p in enumerate(chosen) if p["name"] not in {q["name"] for q in chosen[:k]}]
    seen = {p["name"] for p in chosen}
    chosen = [p for p in chosen if not any(q is not p and q["name"] == p["name"] and q["ele"] > p["ele"]
                                           for q in chosen)]
    highs = [p for p in peaks if p["name"] not in seen][:n_high]
    near = sorted((p for p in peaks if p["near"] <= peak_near_km and p["name"] not in seen),
                  key=lambda p: -p["ele"])[:n_near]
    for p in chosen:
        p["prio"] = 3
    for p in highs:
        p["prio"] = 2
    for p in near:
        p["prio"] = 1
    # passes actually crossed (named saddle/pass within pass_near_km of the route)
    passes = []
    for e in els:
        t = e.get("tags", {})
        if not t.get("name") or not (t.get("mountain_pass") == "yes" or t.get("natural") == "saddle"):
            continue
        dkm = dist_to_route_km(e["lon"], e["lat"], route_ll)
        if dkm > pass_near_km:
            continue
        try:
            ele = float(str(t.get("ele", "nan")).replace(",", ".").split()[0])
        except ValueError:
            ele = float("nan")
        passes.append(dict(kind="pass", name=t["name"], lon=e["lon"], lat=e["lat"], ele=ele, prio=2.5))
    print(f"  passes on route: {[p['name'] for p in passes]}")
    cand = chosen + passes + highs + near
    # spacing thinning (towns first, then higher-priority peaks)
    out: list[dict] = []
    for lab in sorted(labels, key=lambda l: -l["prio"]) + cand:
        must = lab["kind"] == "peak" and lab.get("prio") == 3  # signature peaks always shown
        same_sep = {"peak": peak_sep_km, "pass": pass_sep_km}.get(lab["kind"], min_sep_km)
        sep = lambda o: same_sep if lab["kind"] == o["kind"] else 1.2
        if not must and any(_km(lab["lon"], lab["lat"], o["lon"], o["lat"]) < sep(o) for o in out):
            continue
        if any(o["name"] == lab["name"] for o in out):
            continue
        out.append(lab)
    return out


# ------------------------------------------------------------------ drawing
def draw_water(img: Image.Image, water: dict, to_px, px_per_in: float,
               river_in=0.0045, min_lake_px=40, color=(0, 0, 0),
               min_river_km=6.0, river_alpha=165) -> Image.Image:
    """Lakes filled, major rivers stroked, in `color`."""
    W, H = img.size
    layer = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(layer)
    rw = max(2, round(river_in * px_per_in))

    def ring(geom):
        ll = np.array([(g["lon"], g["lat"]) for g in geom])
        return to_px(ll)

    # "major" rivers = named rivers with >= min_river_km of mapped length in the bbox
    length = {}
    for e in water["elements"]:
        t = e.get("tags", {})
        if t.get("waterway") == "river" and t.get("name") and "geometry" in e:
            g = e["geometry"]
            length[t["name"]] = length.get(t["name"], 0) + sum(
                _km(a["lon"], a["lat"], b["lon"], b["lat"]) for a, b in zip(g, g[1:]))
    major = {n for n, L in length.items() if L >= min_river_km}
    print(f"  major rivers: {sorted(major)}")

    n_lake = n_river = 0
    for e in water["elements"]:
        t = e.get("tags", {})
        if t.get("waterway") == "river" and "geometry" in e and t.get("name") in major:
            xy = ring(e["geometry"])
            d.line([tuple(p) for p in xy], fill=river_alpha, width=rw, joint="curve")
            n_river += 1
        elif t.get("natural") == "water" and t.get("water") not in ("river", "stream", "canal", "wastewater"):
            rings = []
            if e["type"] == "way" and "geometry" in e:
                rings = [(ring(e["geometry"]), True)]
            elif e["type"] == "relation":
                rings = [(ring(m["geometry"]), m.get("role") != "inner")
                         for m in e.get("members", []) if "geometry" in m]
            for xy, outer in rings:
                if len(xy) < 3:
                    continue
                span = np.ptp(xy, axis=0)
                if outer and max(span) < min_lake_px:
                    continue
                d.polygon([tuple(p) for p in xy], fill=255 if outer else 0)
                n_lake += outer
    print(f"  water: {n_lake} lakes, {n_river} river ways")
    # mask value = opacity: rivers ~65% black (subtle), lakes solid
    out = img.convert("RGBA")
    solid = Image.new("RGBA", (W, H), color + (255,))
    out.paste(solid, (0, 0), layer.filter(ImageFilter.GaussianBlur(0.5)))
    return out


def draw_labels(img: Image.Image, labels: list[dict], to_px, px_per_in: float, font_fn,
                occupied: np.ndarray | None = None, imperial=True) -> Image.Image:
    """Black dot + label with white halo, placed to avoid routes/markers/other labels."""
    W, H = img.size
    out = img.convert("RGBA")
    d = ImageDraw.Draw(out)
    occ = np.zeros((H, W), bool) if occupied is None else occupied.copy()
    dot_r = max(3, round(0.026 * px_per_in))
    town_font = font_fn("demi", round(0.118 * px_per_in))
    peak_font = font_fn("medium", round(0.104 * px_per_in))
    ele_font = font_fn("regular", round(0.086 * px_per_in))
    pass_font = font_fn("italic", round(0.098 * px_per_in))
    halo = max(2, round(0.014 * px_per_in))
    gap = round(0.03 * px_per_in)
    # reserve every dot first so no label is drawn over another feature's marker
    for lab in labels:
        x, y = to_px(np.array([[lab["lon"], lab["lat"]]]))[0]
        r = int(dot_r * 1.6)
        occ[max(0, int(y) - r):int(y) + r, max(0, int(x) - r):int(x) + r] = True
    placed = 0
    for lab in sorted(labels, key=lambda l: -l.get("prio", 0)):
        x, y = to_px(np.array([[lab["lon"], lab["lat"]]]))[0]
        if not (0 <= x < W and 0 <= y < H):
            continue
        name = lab["name"]
        f = {"town": town_font, "pass": pass_font}.get(lab["kind"], peak_font)
        sub = None
        if lab["kind"] in ("peak", "pass") and math.isfinite(lab.get("ele", float("nan"))):
            sub = (f"{lab['ele'] * 3.28084:,.0f} ft" if imperial else f"{lab['ele']:,.0f} m")
        tw = d.textlength(name, font=f)
        th = f.size
        sw = d.textlength(sub, font=ele_font) if sub else 0
        bw, bh = max(tw, sw), th + (ele_font.size + 2 if sub else 0)
        cands = [(x + dot_r + gap, y - bh / 2, "l"), (x - dot_r - gap - bw, y - bh / 2, "r"),
                 (x - bw / 2, y - dot_r - gap - bh, "c"), (x - bw / 2, y + dot_r + gap, "c"),
                 (x + dot_r + gap, y - bh - dot_r / 2, "l"), (x + dot_r + gap, y + dot_r / 2, "l"),
                 (x - dot_r - gap - bw, y - bh - dot_r / 2, "r"), (x - dot_r - gap - bw, y + dot_r / 2, "r")]
        key_town = lab["kind"] == "town" and lab.get("prio", 0) >= 2.8
        far = 3 * gap + dot_r  # second ring for key on-route towns only (keeps peaks tight)
        cands += [] if not key_town else [(x + far, y - bh / 2, "l"), (x - far - bw, y - bh / 2, "r"),
                  (x - bw / 2, y - far - bh, "c"), (x - bw / 2, y + far, "c"),
                  (x + far, y - bh - far / 2, "l"), (x - far - bw, y + far / 2, "r"),
                  (x + far, y + far / 2, "l"), (x - far - bw, y - bh - far / 2, "r")]
        best, best_score = None, None
        for bx, by, al in cands:
            x0, y0, x1, y1 = int(bx), int(by), int(bx + bw), int(by + bh)
            if x0 < 4 or y0 < 4 or x1 > W - 4 or y1 > H - 4:
                continue
            score = occ[y0:y1, x0:x1].mean()
            if best_score is None or score < best_score:
                best, best_score = (bx, by, al), score
            if score == 0:
                break
        if best is None or best_score > (0.15 if key_town else 0.02):
            continue  # nowhere sensible; skip rather than collide
        bx, by, al = best
        if lab["kind"] == "pass":  # diamond = pass / col
            k = dot_r * 1.25
            d.polygon([(x, y - k), (x + k, y), (x, y + k), (x - k, y)], fill=(0, 0, 0, 255),
                      outline=(255, 255, 255, 255), width=max(1, dot_r // 3))
        else:
            d.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=(0, 0, 0, 255),
                      outline=(255, 255, 255, 255), width=max(1, dot_r // 3))
        ax = {"l": bx, "r": bx + bw, "c": bx + bw / 2}[al]
        anc = {"l": "la", "r": "ra", "c": "ma"}[al]
        d.text((ax, by), name, font=f, fill=(0, 0, 0, 255), anchor=anc,
               stroke_width=halo, stroke_fill=(255, 255, 255, 235))
        if sub:
            d.text((ax, by + th + 2), sub, font=ele_font, fill=(40, 40, 40, 255), anchor=anc,
                   stroke_width=halo, stroke_fill=(255, 255, 255, 235))
        occ[max(0, int(by) - halo):int(by + bh) + halo, max(0, int(bx) - halo):int(bx + bw) + halo] = True
        occ[int(y - dot_r):int(y + dot_r), int(x - dot_r):int(x + dot_r)] = True
        placed += 1
    print(f"  labels: placed {placed}/{len(labels)}")
    return out

"""Circle areas in polygon.json.

The polygon picker saves a circle as a Polygon whose first point is the center and
whose second point lies on the circle due east of it, the layout
``interactive_mesh.py <name> radius`` expects. A third point (due north, on the
circle) and the closing point only make the ring a valid GeoJSON polygon. The
feature's properties say ``"shape": "circle"``, so readers can tell it from a
real polygon and expand it with ``circle_outline``.

Distances use the same flat factor as interactive_mesh.load_radius_from_geojson
(111320 m per degree, longitude scaled by cos(lat)), so a radius saved here reads
back identically there. Standard library only: the picker needs no other packages.
"""
from __future__ import annotations

import math

M_PER_DEG = 111320.0


def _m_per_deg_lon(lat: float) -> float:
    return M_PER_DEG * math.cos(math.radians(lat))


def radius_m(center: list[float], edge: list[float]) -> float:
    """Ground distance in metres from center to edge, both [lon, lat]."""
    dx = (edge[0] - center[0]) * _m_per_deg_lon(center[1])
    dy = (edge[1] - center[1]) * M_PER_DEG
    return math.hypot(dx, dy)


def circle_ring(center: list[float], r_m: float) -> list[list[float]]:
    """[center, east, north, center] as [lon, lat]: the saved layout of a circle."""
    lon, lat = float(center[0]), float(center[1])
    east = [lon + r_m / _m_per_deg_lon(lat), lat]
    north = [lon, lat + r_m / M_PER_DEG]
    return [[lon, lat], east, north, [lon, lat]]


def circle_outline(center: list[float], r_m: float, n: int = 100) -> list[list[float]]:
    """Closed ring of n points tracing the circle, as [lon, lat]."""
    lon, lat = float(center[0]), float(center[1])
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / (n - 1)  # last point repeats the first
        pts.append([lon + r_m * math.cos(t) / _m_per_deg_lon(lat),
                    lat + r_m * math.sin(t) / M_PER_DEG])
    return pts


def feature_of(gj: dict) -> dict | None:
    """The first Feature of a FeatureCollection, or the Feature itself."""
    if gj.get("type") == "FeatureCollection":
        feats = gj.get("features") or []
        return feats[0] if feats else None
    return gj if gj.get("type") == "Feature" else None


def read_circle(gj: dict) -> tuple[list[float], float] | None:
    """(center [lon, lat], radius in metres) if this GeoJSON is a saved circle."""
    feat = feature_of(gj)
    if not feat or (feat.get("properties") or {}).get("shape") != "circle":
        return None
    ring = feat["geometry"]["coordinates"][0]
    return list(ring[0]), radius_m(ring[0], ring[1])

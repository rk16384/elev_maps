#!/usr/bin/env python3
"""
Find Pitkin County 2016 LiDAR delivery tiles (3,000 ft × 3,000 ft) that intersect a polygon,
using the same ArcGIS feature layer as the county Hub / GIS services.

Tile index (FeatureServer layer 6):
  https://maps.pitkincounty.com/arcgis/rest/services/Hosted/Contour_and_LiDAR_Index_(HFV)/FeatureServer/6

Each tile has a NAME like LD25051515 (used for DEM / contour file naming in county deliveries).

Downloading DEM GeoTIFFs
------------------------
The Explore app and county docs point to file delivery; there is no single public REST URL pattern
documented here. Typical workflows:

  1. Data Download / Hub — select tiles or use county "Clip N' Ship" (see Clip_N_Ship GP on their server).
  2. After you have a folder of per-tile .tif files, mosaic with GDAL (below).

Mosaic example (run after placing all tiles in ./pitkin_tifs/):

  gdalbuildvrt pitkin_mosaic.vrt pitkin_tifs/*.tif
  gdalwarp -co COMPRESS=LZW -co TILED=YES pitkin_mosaic.vrt extracted_dem_pitkin.tif

Or with rasterio merge (inside conda env):

  rio merge pitkin_tifs/*.tif extracted_dem_pitkin.tif
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as shp_transform, unary_union

# Either endpoint works for /query (same layer 6 index).
FEATURESERVER_QUERY_URL = (
    "https://maps.pitkincounty.com/arcgis/rest/services/Hosted/"
    "Contour_and_LiDAR_Index_(HFV)/FeatureServer/6/query"
)
MAPSERVER_QUERY_URL = (
    "https://maps.pitkincounty.com/arcgis/rest/services/MapsAndMore/"
    "Contour_and_LiDAR_Index/MapServer/6/query"
)

# MapServer layer 6 omits x_val / y_val (present on Hosted FeatureServer view).
OUT_FIELDS_FEATURESERVER = "name,xmin_,xmax_,ymin,ymax,x_val,y_val,objectid"
OUT_FIELDS_MAPSERVER = "name,xmin_,xmax_,ymin,ymax,objectid"


def _geom_to_esri_polygon(geom, crs_wkid: int = 3857) -> dict:
    """Shapely polygon/multipolygon -> Esri JSON for ArcGIS REST."""
    g = geom
    if g.geom_type == "MultiPolygon":
        rings_list = []
        for poly in g.geoms:
            rings_list.extend(_polygon_to_esri_rings(poly))
        return {"rings": rings_list, "spatialReference": {"wkid": crs_wkid}}
    if g.geom_type == "Polygon":
        return {"rings": _polygon_to_esri_rings(g), "spatialReference": {"wkid": crs_wkid}}
    raise ValueError(f"Unsupported geometry type: {g.geom_type}")


def _polygon_to_esri_rings(poly) -> list:
    rings = [list(poly.exterior.coords)]
    for hole in poly.interiors:
        rings.append(list(hole.coords))
    return rings


def load_union_polygon(geojson_path: Path):
    with open(geojson_path, encoding="utf-8") as f:
        data = json.load(f)
    geoms = []
    if data.get("type") == "FeatureCollection":
        for feat in data.get("features", []):
            geoms.append(shape(feat["geometry"]))
    elif data.get("type") == "Feature":
        geoms.append(shape(data["geometry"]))
    else:
        geoms.append(shape(data))
    geom = unary_union(geoms)
    if geom.is_empty:
        raise ValueError("Empty geometry in GeoJSON")
    to_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    geom_3857 = shp_transform(lambda x, y: to_3857.transform(x, y), geom)
    return geom_3857


def query_intersecting_tiles(
    geom_3857,
    *,
    query_url: str,
    out_fields: str,
    return_geometry: bool = False,
) -> list[dict]:
    esri_geom = _geom_to_esri_polygon(geom_3857)
    params = {
        "f": "json",
        "where": "1=1",
        "geometry": json.dumps(esri_geom),
        "geometryType": "esriGeometryPolygon",
        "inSR": "3857",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": out_fields,
        "returnGeometry": "true" if return_geometry else "false",
        "outSR": "3857",
    }
    # POST avoids URL length limits; MapServer returns 400 on GET for large polygons.
    r = requests.post(query_url, data=params, timeout=120)
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise RuntimeError(data["error"])
    return data.get("features", [])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="List Pitkin County LiDAR index tiles intersecting a GeoJSON polygon."
    )
    parser.add_argument(
        "geojson",
        type=Path,
        help="Path to polygon GeoJSON (FeatureCollection or single Feature).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to write a CSV of tile names and extents.",
    )
    parser.add_argument(
        "--use-mapserver",
        action="store_true",
        help="Use MapsAndMore/Contour_and_LiDAR_Index/MapServer/6/query instead of FeatureServer.",
    )
    parser.add_argument(
        "--names-only",
        action="store_true",
        help="Print one tile NAME per line (for scripts); suppresses table.",
    )
    args = parser.parse_args()

    path = args.geojson.expanduser().resolve()
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 1

    query_url = MAPSERVER_QUERY_URL if args.use_mapserver else FEATURESERVER_QUERY_URL
    out_fields = OUT_FIELDS_MAPSERVER if args.use_mapserver else OUT_FIELDS_FEATURESERVER
    geom = load_union_polygon(path)
    feats = query_intersecting_tiles(geom, query_url=query_url, out_fields=out_fields)
    if not feats:
        print("No intersecting tiles returned.", file=sys.stderr)
        return 0

    if args.names_only:
        for f in feats:
            n = f["attributes"].get("name") or ""
            if n:
                print(n)
        if args.csv:
            import csv

            args.csv = args.csv.expanduser().resolve()
            fieldnames = ["name", "xmin_", "xmax_", "ymin", "ymax", "x_val", "y_val", "objectid"]
            with open(args.csv, "w", newline="") as fp:
                w = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
                w.writeheader()
                for f in feats:
                    w.writerow(f["attributes"])
            print(f"Wrote: {args.csv}", file=sys.stderr)
        return 0

    rows = []
    print(f"Query URL: {query_url}")
    print(f"Intersecting tiles: {len(feats)}\n")
    print(f"{'NAME':<16} {'XMIN':>12} {'XMAX':>12} {'YMIN':>12} {'YMAX':>12}")
    print("-" * 64)
    for f in feats:
        a = f["attributes"]
        name = a.get("name") or ""
        rows.append(a)
        print(
            f"{name:<16} {a.get('xmin_', 0):>12.3f} {a.get('xmax_', 0):>12.3f} "
            f"{a.get('ymin', 0):>12.3f} {a.get('ymax', 0):>12.3f}"
        )

    print(
        "\nThese NAME values (e.g. LD…) match Pitkin’s 3,000 ft delivery tiles. "
        "Use them when downloading DEMs from the county or Clip N’ Ship."
    )

    if args.csv:
        import csv

        args.csv = args.csv.expanduser().resolve()
        fieldnames = ["name", "xmin_", "xmax_", "ymin", "ymax", "x_val", "y_val", "objectid"]
        with open(args.csv, "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for f in feats:
                w.writerow(f["attributes"])
        print(f"\nWrote: {args.csv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

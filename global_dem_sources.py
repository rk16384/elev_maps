"""Multi-source DEM fetcher for areas outside USGS 3DEP coverage.

Each provider fetches elevation for a bbox and returns a list of local GeoTIFF
paths. Every source is warped onto one shared target grid (Web Mercator, so the
result plugs straight into maps_main's pipeline). The sources are then layered
lowest priority first. Each higher-resolution source is feathered in over what
is already there, so the hillshade shows no step at country borders.

Providers (highest priority last in the composite = wins):
    glo30     Copernicus GLO-30, global 30 m (AWS open data, anonymous)
    ign       IGN RGE ALTI, France 1-5 m (Geoplateforme WMS-R)
    tinitaly  INGV TINITALY 1.1, Italy 10 m (WCS)
    swiss     swisstopo swissALTI3D, Switzerland 2 m (STAC COGs)
    usgs3dep  USGS 3DEP, US (wraps extract_dem_data.fetch_dem_from_3dep)

Usage:
    python global_dem_sources.py --polygon <polygon.json> --location "Mont Blanc TMB" --res 10
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy.ndimage import distance_transform_edt

NODATA = -9999.0
UA = {"User-Agent": "elev-maps-dem-fetcher/1.0"}


# --------------------------------------------------------------------------- utils
def _download(url: str, dest: Path, timeout: int = 180, retries: int = 3,
              expect_tiff: bool = True) -> Path | None:
    """Download url -> dest (cached). Returns None on a non-TIFF / failed response."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200 and (not expect_tiff or r.content[:2] in (b"II", b"MM")):
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return dest
            if r.status_code in (404, 400):
                return None
        except requests.RequestException as e:
            print(f"    retry {attempt + 1}: {e}")
        time.sleep(2 * (attempt + 1))
    return None


def _tiles(x0, y0, x1, y1, step):
    xs = np.arange(x0, x1, step)
    ys = np.arange(y0, y1, step)
    for x in xs:
        for y in ys:
            yield x, y, min(x + step, x1), min(y + step, y1)


@dataclass
class Grid:
    crs: str
    transform: rasterio.Affine
    width: int
    height: int

    @property
    def shape(self):
        return (self.height, self.width)


def make_target_grid(bbox_ll, res_m: float, crs: str = "EPSG:3857") -> Grid:
    """Grid exactly covering bbox_ll (W,S,E,N) with ~res_m ground pixels."""
    w, s, e, n = transform_bounds("EPSG:4326", crs, *bbox_ll)
    lat_mid = (bbox_ll[1] + bbox_ll[3]) / 2
    px = res_m / math.cos(math.radians(lat_mid)) if crs == "EPSG:3857" else res_m
    width = int(round((e - w) / px))
    height = int(round((n - s) / px))
    return Grid(crs, from_origin(w, n, px, px), width, height)


# ----------------------------------------------------------------------- providers
class Provider:
    name = "base"
    native_res = 30.0

    def __init__(self, cache_root: Path):
        self.cache = cache_root / self.name

    def covers(self, bbox_ll) -> bool:
        return True

    def fetch(self, bbox_ll) -> list[Path]:
        raise NotImplementedError


class Glo30(Provider):
    """Copernicus DEM GLO-30 1x1 degree COGs from the AWS open-data bucket."""
    name, native_res = "glo30", 30.0
    URL = ("https://copernicus-dem-30m.s3.amazonaws.com/"
           "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")

    def fetch(self, bbox_ll):
        out = []
        for lat in range(math.floor(bbox_ll[1]), math.floor(bbox_ll[3]) + 1):
            for lon in range(math.floor(bbox_ll[0]), math.floor(bbox_ll[2]) + 1):
                ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
                url = self.URL.format(ns=ns, lat=abs(lat), ew=ew, lon=abs(lon))
                p = _download(url, self.cache / Path(url).name)
                if p:
                    out.append(p)
        return out


class IGNRgeAlti(Provider):
    """IGN RGE ALTI via Geoplateforme WMS-R (raw float GeoTIFF), Lambert-93."""
    name, native_res = "ign", 5.0
    URL = ("https://data.geopf.fr/wms-r?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
           "&LAYERS=ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES&STYLES=&CRS=EPSG:2154"
           "&BBOX={x0},{y0},{x1},{y1}&WIDTH={w}&HEIGHT={h}&FORMAT=image/geotiff")
    FRANCE = (-5.5, 41.2, 9.8, 51.2)

    def covers(self, b):
        F = self.FRANCE
        return not (b[2] < F[0] or b[0] > F[2] or b[3] < F[1] or b[1] > F[3])

    def fetch(self, bbox_ll, res=5.0, tile_px=4000):
        x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:2154", *bbox_ll)
        x0, y0 = math.floor(x0 / 1000) * 1000, math.floor(y0 / 1000) * 1000
        x1, y1 = math.ceil(x1 / 1000) * 1000, math.ceil(y1 / 1000) * 1000
        out = []
        for tx0, ty0, tx1, ty1 in _tiles(x0, y0, x1, y1, tile_px * res):
            w, h = int((tx1 - tx0) / res), int((ty1 - ty0) / res)
            url = self.URL.format(x0=tx0, y0=ty0, x1=tx1, y1=ty1, w=w, h=h)
            raw = _download(url, self.cache / f"ign_{int(tx0)}_{int(ty0)}_{res:g}m_raw.tif")
            if raw:
                out.append(self._fix(raw, (tx0, ty0, tx1, ty1), w, h))
        return out

    @staticmethod
    def _fix(raw: Path, bounds, w, h) -> Path:
        """The WMS GeoTIFF has a broken geokey block; rewrite with explicit georef."""
        fixed = raw.with_name(raw.name.replace("_raw", ""))
        if fixed.exists():
            return fixed
        with rasterio.open(raw) as src:
            a = src.read(1).astype(np.float32)
        a[(a <= -1000) | ~np.isfinite(a)] = NODATA
        prof = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32",
                    crs="EPSG:2154", nodata=NODATA, compress="deflate", tiled=True,
                    transform=from_origin(bounds[0], bounds[3],
                                          (bounds[2] - bounds[0]) / w,
                                          (bounds[3] - bounds[1]) / h))
        with rasterio.open(fixed, "w", **prof) as dst:
            dst.write(a, 1)
        return fixed


class SwissAlti3D(Provider):
    """swissALTI3D 2 m tiles (1 km, LV95) listed through the geo.admin.ch STAC API."""
    name, native_res = "swiss", 2.0
    STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items"
    CH = (5.9, 45.8, 10.5, 47.85)

    def covers(self, b):
        C = self.CH
        return not (b[2] < C[0] or b[0] > C[2] or b[3] < C[1] or b[1] > C[3])

    def fetch(self, bbox_ll):
        index = self.cache / f"index_{'_'.join(f'{v:.3f}' for v in bbox_ll)}.json"
        if index.exists():
            hrefs = json.loads(index.read_text())
        else:
            items = {}
            url = f"{self.STAC}?bbox={','.join(map(str, bbox_ll))}&limit=100"
            while url:
                d = requests.get(url, headers=UA, timeout=60).json()
                for f in d["features"]:
                    tile = f["id"].rsplit("_", 1)[-1]          # e.g. 2564-1094
                    year = int(f["id"].split("_")[1])
                    for k, a in f["assets"].items():
                        if k.endswith(".tif") and "_2_2056_" in k:
                            if tile not in items or year > items[tile][0]:
                                items[tile] = (year, a["href"])
                url = next((l["href"] for l in d.get("links", []) if l["rel"] == "next"), None)
            hrefs = [v[1] for v in items.values()]
            index.parent.mkdir(parents=True, exist_ok=True)
            index.write_text(json.dumps(hrefs))
        print(f"    swissALTI3D: {len(hrefs)} tiles")
        out = []
        for i, h in enumerate(hrefs):
            p = _download(h, self.cache / Path(h).name)
            if p:
                out.append(p)
        return out


class Tinitaly(Provider):
    """INGV TINITALY 1.1 10 m DEM via WCS 2.0.1 (EPSG:32632)."""
    name, native_res = "tinitaly", 10.0
    URL = ("https://tinitaly.pi.ingv.it/TINItaly_1_1/wcs?service=WCS&version=2.0.1"
           "&request=GetCoverage&coverageId=TINItaly_1_1__tinitaly_dem&format=image/tiff"
           "&subset=E({x0},{x1})&subset=N({y0},{y1})")
    IT = (6.6, 36.6, 18.6, 47.1)

    def covers(self, b):
        I = self.IT
        return not (b[2] < I[0] or b[0] > I[2] or b[3] < I[1] or b[1] > I[3])

    def fetch(self, bbox_ll, step=20000):
        x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:32632", *bbox_ll)
        x0, y0 = math.floor(x0 / 1000) * 1000, math.floor(y0 / 1000) * 1000
        x1, y1 = math.ceil(x1 / 1000) * 1000, math.ceil(y1 / 1000) * 1000
        out = []
        for tx0, ty0, tx1, ty1 in _tiles(x0, y0, x1, y1, step):
            url = self.URL.format(x0=int(tx0), y0=int(ty0), x1=int(tx1), y1=int(ty1))
            p = _download(url, self.cache / f"tinitaly_{int(tx0)}_{int(ty0)}.tif")
            if p:
                out.append(p)
        return out


class Usgs3dep(Provider):
    """Adapter so US areas also go through this chain (reuses extract_dem_data)."""
    name, native_res = "usgs3dep", 10.0
    US = (-125.0, 24.0, -66.0, 49.5)

    def covers(self, b):
        U = self.US
        return not (b[2] < U[0] or b[0] > U[2] or b[3] < U[1] or b[1] > U[3])

    def fetch(self, bbox_ll):
        from extract_dem_data import fetch_dem_from_3dep
        p = self.cache / f"3dep_{'_'.join(f'{v:.3f}' for v in bbox_ll)}.tif"
        if not p.exists():
            da = fetch_dem_from_3dep(tuple(bbox_ll), int(self.native_res))
            p.parent.mkdir(parents=True, exist_ok=True)
            da.rio.to_raster(p)
        return [p]


# Composite order: first = base layer, last = top priority.
# National sources are only trustworthy inside their own country: IGN RGE ALTI extends
# past the French border with coarse, striped filler, while TINITALY / swissALTI3D are
# nodata outside Italy / Switzerland. So the narrower-extent sources sit above IGN.
DEFAULT_CHAIN = [Glo30, Usgs3dep, IGNRgeAlti, Tinitaly, SwissAlti3D]


# ------------------------------------------------------------------------ mosaic
def warp_to_grid(paths: list[Path], grid: Grid, native_res: float) -> np.ndarray:
    """Warp all source files onto grid; NaN where no data."""
    dst = np.full(grid.shape, np.nan, dtype=np.float32)
    target_res = abs(grid.transform.a)
    rs = Resampling.average if native_res < target_res * 0.7 else Resampling.bilinear
    for p in paths:
        with rasterio.open(p) as src:
            tmp = np.full(grid.shape, np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1), destination=tmp,
                src_nodata=src.nodata, dst_nodata=np.nan,
                dst_transform=grid.transform, dst_crs=grid.crs, resampling=rs,
            )
        # Out-of-range values and exact 0.0 (TINITALY's fill outside Italy) are nodata.
        bad = (tmp < -500) | (tmp > 9000) | (tmp == 0.0)
        tmp[bad] = np.nan
        fill = np.isnan(dst) & ~np.isnan(tmp)
        dst[fill] = tmp[fill]
    return drop_spikes(dst)


def drop_spikes(a: np.ndarray, thresh_m: float = 200.0, size: int = 5) -> np.ndarray:
    """NaN-out isolated pits/spikes (> thresh_m from local median) so lower layers fill them."""
    from scipy.ndimage import median_filter
    valid = ~np.isnan(a)
    if not valid.any():
        return a
    filled = np.where(valid, a, np.nanmedian(a))
    spikes = valid & (np.abs(filled - median_filter(filled, size=size)) > thresh_m)
    # don't flag the edge of the valid region (median there is pulled by the fill value)
    spikes &= distance_transform_edt(valid) > size
    if spikes.any():
        print(f"    dropped {int(spikes.sum())} spike/pit pixels")
        a = a.copy()
        a[spikes] = np.nan
    return a


def composite(layers: list[tuple[str, np.ndarray]], feather_px: int = 15):
    """Layer arrays (base first). Higher layers feather in over lower ones."""
    out = np.full(layers[0][1].shape, np.nan, dtype=np.float32)
    source_id = np.full(out.shape, -1, dtype=np.int8)
    for i, (name, a) in enumerate(layers):
        valid = ~np.isnan(a)
        if not valid.any():
            continue
        # Erode a 1-px rim (resampling edge artifacts), then ramp weights inward.
        dist = distance_transform_edt(valid)
        w = np.clip((dist - 1) / feather_px, 0, 1).astype(np.float32)
        base_nan = np.isnan(out)
        w[base_nan & valid] = 1.0  # nothing underneath -> take it fully
        blend = valid & (w > 0)
        out[blend] = np.where(base_nan[blend], a[blend],
                              w[blend] * a[blend] + (1 - w[blend]) * out[blend])
        source_id[blend & (w >= 0.5)] = i
    return out, source_id


def build_dem(bbox_ll, res_m: float, cache_root: Path, chain=DEFAULT_CHAIN,
              crs: str = "EPSG:3857"):
    grid = make_target_grid(bbox_ll, res_m, crs)
    print(f"Target grid: {grid.width} x {grid.height} px @ {res_m} m ({grid.crs})")
    layers, raw = [], {}
    for cls in chain:
        prov = cls(cache_root)
        if not prov.covers(bbox_ll):
            continue
        print(f"[{prov.name}] fetching (native {prov.native_res} m)...")
        t0 = time.time()
        try:
            paths = prov.fetch(bbox_ll)
        except Exception as e:  # a dead source must not kill the chain
            print(f"  [{prov.name}] failed: {e}")
            continue
        if not paths:
            print(f"  [{prov.name}] no data")
            continue
        arr = warp_to_grid(paths, grid, prov.native_res)
        cov = (~np.isnan(arr)).mean() * 100
        print(f"  [{prov.name}] {len(paths)} files, coverage {cov:.1f}% ({time.time() - t0:.0f}s)")
        if cov > 0:
            layers.append((prov.name, arr))
            raw[prov.name] = arr
    dem, src_id = composite(layers)
    names = [n for n, _ in layers]
    return dem, src_id, names, grid, raw


def write_geotiff(path: Path, arr: np.ndarray, grid: Grid, nodata=NODATA, dtype="float32"):
    a = np.where(np.isnan(arr), nodata, arr).astype(dtype) if dtype == "float32" else arr.astype(dtype)
    prof = dict(driver="GTiff", width=grid.width, height=grid.height, count=1, dtype=dtype,
                crs=grid.crs, transform=grid.transform, nodata=nodata,
                compress="deflate", tiled=True, BIGTIFF="IF_SAFER")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(a, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polygon", required=True, help="GeoJSON polygon file (lon/lat)")
    ap.add_argument("--location", required=True, help="location_configs.json key (cache name)")
    ap.add_argument("--res", type=float, default=10.0, help="target ground resolution, m")
    ap.add_argument("--base-dir", default="/Volumes/sandisk1")
    args = ap.parse_args()

    from shapely.geometry import shape
    gj = json.loads(Path(args.polygon).read_text())
    geom = gj["features"][0]["geometry"] if gj.get("type") == "FeatureCollection" else gj
    bbox = shape(geom).bounds

    from gb_paths import maps_root
    cache_dir = maps_root(args.base_dir) / args.location
    dem, src_id, names, grid, raw = build_dem(bbox, args.res, cache_dir / "tile_cache_global")

    holes = np.isnan(dem)
    if holes.any():
        from dem_raster_utils import fill_invalid_nearest
        print(f"Filling {holes.sum():,} remaining holes (nearest)...")
        dem = fill_invalid_nearest(dem)

    # Exact path MapData.get_cache_path('dem') resolves to, so maps_main loads it as cache.
    bbox_str = f"{bbox[0]:.3f}_{bbox[1]:.3f}_{bbox[2]:.3f}_{bbox[3]:.3f}"
    out = cache_dir / f"{args.location}_dem_{bbox_str}.tif"
    write_geotiff(out, dem, grid)
    write_geotiff(cache_dir / "dem_source_map.tif", src_id, grid, nodata=-1, dtype="int8")
    if "glo30" in raw:  # kept for validation cross-checks
        write_geotiff(cache_dir / "dem_glo30_reference.tif", raw["glo30"], grid)
    for n, a in raw.items():
        if n != "glo30":
            write_geotiff(cache_dir / f"dem_layer_{n}.tif", a, grid)
    (cache_dir / "dem_sources.json").write_text(json.dumps({"layers": names, "res_m": args.res,
                                                            "bbox": bbox}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

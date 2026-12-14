# DEM Data: What We Fetch, How, and What We Save

## Summary

The codebase has two distinct DEM acquisition paths that both produce the same output artifact: a single-band **float32 GeoTIFF** named `extracted_dem.tif` (or an alternate filename stored in `mesh_settings.json` under `dem_filename`). This file lives inside a per-location folder under the base directory (`/Volumes/sandisk1/data_cache/mountain_mesh_data/<location>/`).

---

## Path 1: USGS 3DEP (default, automatic)

Triggered by `interactive_mesh.py` when `extracted_dem.tif` does not exist. Calls `extract_dem_mosaic_from_geojson()` in [`extract_dem_data.py`](extract_dem_data.py).

### What is requested

- **Endpoint:** `https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage`
- **Parameters sent:**
  - `bbox` — WGS84 lon/lat bounding box derived from the polygon
  - `bboxSR=4326`, `imageSR=4326`
  - `format=tiff`, `pixelType=F32`, `noData=-9999`
  - `interpolation=RSP_BilinearInterpolation`
  - `size={width},{height}` — computed from bbox extent and resolution using `deg_to_m = 111320`
- **Resolutions tried (in order):** 1 m, 3 m, 10 m
- **Adaptive tiling:** if a single request is too large (>16M pixels) or fails validation (<90% valid data), the bbox is recursively subdivided into quadrants down to a minimum tile size of ~0.01 degrees

### What comes back from the server

- Raw TIFF bytes (single-band float32, EPSG:4326)
- Opened in-memory via `rioxarray.open_rasterio(io.BytesIO(response.content))`, yielding an `xarray.DataArray`
- Nodata is `-9999` (server convention and explicit request parameter)

### What validation happens

- Minimum 90% valid pixels (non-NaN, non-nodata)
- Elevation range must span > 1 meter (rejects flat/empty tiles)
- Tiles that fail are retried or subdivided

### What gets merged and saved

- Multiple tiles are merged via `rasterio.merge` (method `first`), resampling mixed-resolution tiles to the highest resolution
- The merged raster is clipped to the original bounding box
- If the longest dimension exceeds `max_dimension` (default 4000 px), it is downsampled with `scipy.ndimage.zoom` (bilinear, order=1)
- Final output: `xarray.DataArray.rio.to_raster(output_path)` which writes a **single-band float32 GeoTIFF**

### Saved GeoTIFF properties (USGS path)

| Property | Value |
|---|---|
| Bands | 1 |
| Dtype | float32 |
| CRS | EPSG:4326 (geographic, degrees) |
| Pixel values | Elevation in meters (float) |
| Nodata | -9999 (or NaN after tile processing) |
| Pixel size | ~1 m equivalent at the latitude (expressed in degrees, e.g. ~9e-6 degrees) |
| Max dimension | 4000 px (configurable) |
| Compression | Default rioxarray behavior (uncompressed or deflate) |

---

## Path 2: Pitkin County LiDAR (manual pipeline)

Triggered by running [`pitkin_dem_pipeline.py`](pitkin_dem_pipeline.py) manually. Used for the Aspen area where Pitkin County publishes 2016 classified LAS at 1 m resolution.

### What is fetched

- LAS 1.4 files from `https://maps.pitkincounty.com/downloads/elevation/2016_LiDAR/Classified_LAS1.4/2016-{NAME}.las`
- Tile names are discovered by querying a Pitkin County FeatureServer for tiles intersecting the polygon

### How LAS becomes a DEM

- Ground-class points only (classification == 2) are extracted via `laspy`
- Rasterized to a grid: min-z per cell, resolution default 1 m (in US survey feet coordinate space)
- Native CRS: **EPSG:6428** (NAD83(2011) / Colorado Central, US survey feet)
- Z values converted from US survey feet to meters: `z_meters = z_feet * 0.3048006096012192`
- Grid is flipped (`np.flipud`) so row 0 = north (standard GeoTIFF orientation)

### What gets merged and saved

- Per-tile GeoTIFFs merged via `rasterio.merge` (all in EPSG:6428), or via `gdalbuildvrt` + `gdalwarp` if GDAL CLI is available
- Output is a single merged GeoTIFF (e.g. `extracted_dem_pitkin.tif`)

### Optional postprocessing ([`pitkin_dem_postprocess.py`](pitkin_dem_postprocess.py))

- **`smooth`**: Gaussian blur in ground-meter units (sigma default 1.0 m), mimicking USGS bilinear smoothness
- **`match-grid`**: Reprojects/resamples the Pitkin DEM onto the exact grid (CRS, transform, dimensions) of a USGS reference GeoTIFF, so both DEMs are pixel-aligned

### Saved GeoTIFF properties (Pitkin path)

| Property | Value |
|---|---|
| Bands | 1 |
| Dtype | float32 |
| CRS | EPSG:6428 (projected, US survey feet) — unless postprocessed to match USGS grid |
| Pixel values | Elevation in meters (float), converted from feet during rasterization |
| Nodata | NaN |
| Pixel size | ~3.28 US survey feet (~1 m) per pixel |
| Compression | LZW, tiled, BIGTIFF=IF_SAFER |

---

## How `interactive_mesh.py` Loads the DEM

Regardless of which path produced it, the DEM is loaded identically:

1. **`resolve_dem_path()`** checks `mesh_settings.json` for a `dem_filename` override; defaults to `extracted_dem.tif`
2. **`rasterio.open(dem_path)`** reads band 1 as `float32`
3. **Nodata cleanup** (`_dem_invalid_to_nan`): converts the file's declared nodata value and the sentinel `-9999` to `NaN`
4. **Downsampling for interactive use**: if the longest dimension exceeds 2000 px, `scipy.ndimage.zoom` (bilinear) shrinks it, and the affine transform is scaled to match
5. The DEM array, affine transform, bounds, and CRS are stored on the viewer instance

For high-resolution rendering (press 'p'), the full-resolution DEM is reloaded from disk (up to 4000 px max dimension).

### Meter-per-pixel calculation

The viewer computes physical pixel size in meters from the affine transform + CRS:

- **Geographic CRS (EPSG:4326):** `pixel_m = degrees * 111320 * cos(center_lat)`
- **Projected CRS (e.g. EPSG:6428):** checks axis unit name; if "foot" is found, applies `0.3048` conversion; otherwise assumes meters

This pixel size drives the real-world coordinate grid for the 3D mesh.

---

## File Layout Per Location

```
/Volumes/sandisk1/data_cache/mountain_mesh_data/<location>/
  polygon.json              # GeoJSON FeatureCollection (WGS84 lon/lat)
  extracted_dem.tif          # The DEM (float32 GeoTIFF) — primary artifact
  mesh_settings.json         # Viewer params, camera, optional dem_filename override
  tile_cache/                # Cached USGS mosaic tiles (auto-created)
  mesh_render_*.png          # Rendered outputs
```

---

## Path 3: Multi-Source 1m DEM (Colorado AWS + Pitkin LiDAR + USGS backup)

Built by [`build_aspen_1m_dem.py`](build_aspen_1m_dem.py). Used when the USGS 3DEP raster API only has 10m data for part of the polygon, but higher-resolution source data exists as pre-built 1m DEM tiles on AWS.

### Data sources (priority order)

1. **USGS 1m DEM tiles** from `s3://colorado-public-elevation-data/USGS_one_meter_dem/`
   - Two survey projects cover the Aspen area with complementary coverage:
     - `CO_WestCentral_2019_A19` (strong in southern tiles)
     - `CO_SanLuisJuanMiguel_2020_D20` (strong in central/northern tiles)
   - Native CRS: EPSG:26913 (UTM zone 13N), 1m resolution
   - Tile naming: `USGS_1M_13_x{easting/10000}y{northing/10000}_CO_{project}.tif`
   - Tiles needed for Aspen: x33y432 through x34y435

2. **Pitkin County LiDAR** (existing `backuptifs/extracted_dem_usgs_style_1m.tif`)
   - 2016 classified LAS rasterized to 1m in EPSG:6428
   - Fills gaps where USGS 1m tiles have no coverage

3. **USGS 3m raster backup** (existing `backuptifs/extracted_dem_usgs_backup_*.tif`)
   - From the USGS 3DEP ImageServer API at ~3m resolution
   - Covers the northern portion of the polygon (39.088-39.215 lat)

### Merge strategy

All sources are reprojected to EPSG:4326 on a common grid. Gaps are filled in priority order (1m first, then Pitkin, then USGS 3m). Remaining tiny holes are closed with nearest-neighbor interpolation (max 25px search radius).

### Result (Aspen polygon)

| Property | Value |
|---|---|
| Shape | 18348 x 14166 |
| Resolution | 0.84 m/pixel |
| CRS | EPSG:4326 |
| Valid inside polygon | 98.9% |
| Elevation range | 2325.7 - 4154.7 m |
| Coverage breakdown | North: 99.9%, Middle: 100%, South: 95.8% |

---

## Key Data Contract

Any DEM file used by `interactive_mesh.py` must satisfy:

- Single-band GeoTIFF, readable by `rasterio`
- Pixel values are **elevation in meters** (float32)
- Has a valid CRS (geographic or projected) so meter-per-pixel can be derived
- Nodata represented as NaN or -9999 (both are handled)
- Reasonable dimensions (ideally under 4000 px on the longest side for the saved file; the viewer further downsamples to 2000 px for interactive use)

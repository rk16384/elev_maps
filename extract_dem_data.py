"""
Extract DEM data for a polygon defined in GeoJSON format.

Downloads the highest available resolution DEM from USGS 3DEP service
and saves it as a GeoTIFF file.

Can be used as a standalone script or imported as a module.
"""

import io
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import rasterio
import requests
import rioxarray
import xarray
from rasterio.errors import RasterioIOError
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge
from shapely.geometry import box, shape

from utils import bbox_to_land_area, land_area_to_resolution


def fetch_dem_from_3dep(bbox: tuple, resolution: int, timeout: int = 120, max_retries: int = 3,
                        size: tuple | None = None):
    """
    Fetch DEM data from USGS 3DEP service with retry logic.
    
    Args:
        bbox: (west, south, east, north) bounding box in EPSG:4326
        resolution: Resolution in meters
        timeout: Request timeout in seconds (default 120s for larger requests)
        max_retries: Maximum number of retry attempts for timeout/network errors
        size: Optional explicit (width, height) in pixels. When given, it is used
              as-is so callers can request an exact, grid-aligned pixel layout.
        
    Returns:
        xarray.DataArray of DEM data
        
    Raises:
        ValueError: If the request fails or returns invalid data
    """
    base_url = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
    
    # Calculate image size from resolution
    deg_to_m = 111320  # Approximation for degrees to meters at mid-latitudes
    if size is not None:
        width, height = int(size[0]), int(size[1])
    else:
        width = int((bbox[2] - bbox[0]) * deg_to_m / resolution)
        height = int((bbox[3] - bbox[1]) * deg_to_m / resolution)
    
    # Limit to ~16 million pixels to avoid server errors
    ignore_server_errors = True
    if not ignore_server_errors:
        if width * height > 16000000:
            raise ValueError(f"Requested image size ({width}x{height}) is too large for {resolution}m resolution.")
        
    params = {
        "bbox": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
        "bboxSR": "4326",
        "size": f"{width},{height}",
        "imageSR": "4326",
        "format": "tiff",
        "pixelType": "F32",
        "noData": -9999,
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    
    print(f"  Requesting {width}x{height} pixels...")
    
    # Retry loop for timeout and network errors
    last_exception = None
    for attempt in range(max_retries):
        try:
            response = requests.get(base_url, params=params, timeout=timeout)
            response.raise_for_status()
            
            # Check if the response is actually an image
            content_type = response.headers.get("Content-Type", "")
            if "image" not in content_type:
                raise ValueError(f"Server did not return an image. Content-Type: {content_type}")
            
            # Read the image data into rioxarray
            with rioxarray.open_rasterio(io.BytesIO(response.content)) as rds:
                dem_data = rds.squeeze(drop=True).copy()
            
            # Validate the data
            if dem_data.ndim < 2 or min(dem_data.shape) < 2:
                raise ValueError(f"Invalid DEM data shape: {dem_data.shape}")
            
            return dem_data
            
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last_exception = e
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) * 5  # Exponential backoff: 5s, 10s, 20s
                print(f"  Timeout/connection error, retrying in {wait_time}s (attempt {attempt + 2}/{max_retries})...")
                time.sleep(wait_time)
            else:
                print(f"  All {max_retries} attempts failed.")
                raise
        except requests.exceptions.HTTPError as e:
            # Retry on 502 Bad Gateway and 504 Gateway Timeout (transient server issues)
            if e.response is not None and e.response.status_code in (502, 504):
                last_exception = e
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) * 10  # Longer backoff for server errors: 10s, 20s, 40s
                    print(f"  Server timeout ({e.response.status_code}), retrying in {wait_time}s (attempt {attempt + 2}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"  All {max_retries} attempts failed with server timeout.")
                    raise
            else:
                # Don't retry other HTTP errors (4xx, 500, etc.)
                raise
        except ValueError:
            # Don't retry validation errors - the data is bad, not the connection
            raise
    
    # Should not reach here, but just in case
    if last_exception:
        raise last_exception


def extract_dem_for_polygon(polygon, output_path: str):
    """
    Download DEM data for a polygon and save to file.
    
    Args:
        polygon: Shapely Polygon geometry
        output_path: Path to save the output GeoTIFF
        
    Returns:
        Path to the saved file, or None if failed
    """
    bbox = polygon.bounds  # (minx, miny, maxx, maxy)
    print(f"Bounding box: {bbox}")
    
    # Calculate land area and determine resolutions to try
    land_area = bbox_to_land_area(polygon)
    print(f"Estimated area: {land_area / 1e6:.2f} km²")
    
    resolutions = land_area_to_resolution(land_area)
    print(f"Resolutions to try (in order): {list(resolutions)}")
    
    dem_data = None
    used_resolution = None
    
    for resolution in resolutions:
        try:
            print(f"\nAttempting to fetch DEM at {resolution}m resolution...")
            dem_data = fetch_dem_from_3dep(bbox, resolution)
            used_resolution = resolution
            print(f"Success! Downloaded DEM at {resolution}m resolution")
            print(f"  Shape: {dem_data.shape}")
            print(f"  Elevation range: {float(np.nanmin(dem_data.values)):.1f} to {float(np.nanmax(dem_data.values)):.1f} meters")
            break
            
        except requests.exceptions.HTTPError as e:
            print(f"  HTTP error: {e}")
            continue
        except ValueError as e:
            print(f"  Validation error: {e}")
            continue
        except requests.exceptions.RequestException as e:
            print(f"  Network error: {e}")
            continue
        except Exception as e:
            print(f"  Unexpected error: {e}")
            continue
    
    if dem_data is None:
        print("\nFailed to fetch DEM at any resolution.")
        return None
    
    # Save to file
    print(f"\nSaving DEM to: {output_path}")
    dem_data.rio.to_raster(output_path)
    print(f"Saved successfully. File size: {os.path.getsize(output_path) / 1024:.1f} KB")
    
    return output_path


def extract_dem_from_geojson(geojson_data: dict, output_path: str, polygon_coords: list = None):
    """
    Extract DEM data from a GeoJSON FeatureCollection.
    
    Args:
        geojson_data: GeoJSON dict with FeatureCollection containing a Polygon
        output_path: Path to save the output GeoTIFF
        polygon_coords: Optional list of (lon, lat) tuples defining the extraction bounds.
                        If provided, uses these coordinates instead of geojson_data for bounds.
        
    Returns:
        Tuple of (output_path, polygon) or (None, None) if failed
    """
    from shapely.geometry import Polygon
    
    # Use provided polygon_coords if available, otherwise extract from geojson
    if polygon_coords is not None:
        polygon = Polygon(polygon_coords)
    else:
        first_feature = geojson_data["features"][0]
        polygon = shape(first_feature["geometry"])
    
    print("=" * 60)
    print("DEM Extraction")
    print("=" * 60)
    print(f"Output path: {output_path}")
    print(f"Polygon vertices: {len(polygon.exterior.coords)}")
    print()
    
    result = extract_dem_for_polygon(polygon, output_path)
    
    if result:
        print("\n" + "=" * 60)
        print("Extraction complete!")
        print(f"DEM saved to: {Path(result).absolute()}")
        print("=" * 60)
        return result, polygon
    else:
        print("\nExtraction failed.")
        return None, None


# ============================================================================
# Mosaic DEM extraction for small areas (adaptive tiling)
# ============================================================================

def extract_dem_mosaic(polygon, output_path: str, resolutions: list = None, 
                       min_tile_size: float = 0.01, use_cache: bool = True,
                       max_dimension: int = 4000, allow_gaps: bool = False,
                       gap_retry_rounds: int = 2):
    """
    Extract DEM using adaptive tiling/mosaicking approach.
    
    This function tries to fetch the highest resolution data available by:
    1. Attempting to fetch the whole area at each resolution (1m, 3m, 10m)
    2. If a fetch fails, subdividing into smaller tiles
    3. Merging all tiles together at the end
    4. Downsampling if the result exceeds max_dimension
    
    Args:
        polygon: Shapely Polygon geometry
        output_path: Path to save the output GeoTIFF
        resolutions: List of resolutions to try in order (default: [1, 3, 10])
        min_tile_size: Minimum tile size in degrees before giving up (~1km)
        use_cache: Whether to use/save cached tiles
        max_dimension: Maximum dimension (width or height) for final output.
                       If the merged DEM exceeds this, it will be downsampled.
                       Set to None to disable downsampling. Default: 4000 pixels.
        allow_gaps: Save the DEM even if some tiles could not be fetched (their area
                    is nodata). By default nothing is saved: the fetched tiles stay
                    in tile_cache, so a rerun only requests the missing ones.
        gap_retry_rounds: Extra passes over failed tiles, with a growing pause
                          between them, before giving up.
        
    Returns:
        Path to the saved file, or None if failed
    """
    from shapely.geometry import Polygon
    
    bbox = polygon.bounds  # (minx, miny, maxx, maxy)
    minx, miny, maxx, maxy = bbox
    
    # Default resolutions prioritizing highest first
    if resolutions is None:
        resolutions = [1, 3, 10]
    
    print(f"Bounding box: {bbox}")
    land_area = bbox_to_land_area(polygon)
    print(f"Estimated area: {land_area / 1e6:.2f} km²")
    print(f"Resolutions to try (in order): {resolutions}")
    print(f"Min tile size: {min_tile_size}° (~{min_tile_size * 111:.1f} km)")
    
    # Cache directory for tiles
    cache_dir = Path(output_path).parent / "tile_cache"
    if use_cache:
        cache_dir.mkdir(exist_ok=True)
    
    processed_tiles = []
    failed_tiles = []  # (idx, tile_id) of minimum-size tiles no resolution could fetch
    max_tile_pixels = 16_000_000
    max_fetch_retries = 3
    retryable_status_codes = {429, 500, 502, 503, 504}
    non_retryable_status_codes = {400, 401, 403, 404, 422}
    deg_to_m = 111320  # Approximate conversion at mid-latitudes

    # ------------------------------------------------------------------
    # Global pixel grid shared by every tile.
    #
    # Tiles are described by integer (col0, row0, col1, row1) indices in
    # "base pixels" (1 base px = 1 m worth of degrees, square in degrees,
    # anchored at the bbox's NW corner). Every resolution r uses the grid
    # x0 + k*r*base_px, so all tiles at all resolutions land on the same
    # lattice and merge without resampling or sub-pixel shifts. Without
    # this, each request got its own truncated pixel size/origin and
    # stitching produced visible seams (a "checkerboard" in hillshade).
    # ------------------------------------------------------------------
    base_px = 1.0 / deg_to_m
    grid_x0, grid_y0 = minx, maxy
    total_cols = int(np.ceil((maxx - minx) / base_px))
    total_rows = int(np.ceil((maxy - miny) / base_px))
    tile_pad_px = 8  # padding (in output pixels) to avoid server edge artifacts
    grid_tag = "g2"  # bump to invalidate cached tiles from older layouts

    def _idx_to_bounds(c0, r0, c1, r1):
        """Grid indices -> (west, south, east, north) degrees."""
        return (grid_x0 + c0 * base_px, grid_y0 - r1 * base_px,
                grid_x0 + c1 * base_px, grid_y0 - r0 * base_px)

    def _snap_to_res(idx, resolution):
        """Snap tile indices outward to the grid of a given resolution."""
        c0, r0, c1, r1 = idx
        r = int(resolution)
        return ((c0 // r) * r, (r0 // r) * r, -(-c1 // r) * r, -(-r1 // r) * r)

    def _get_tile_cache_path(idx, resolution):
        """Generate cache path for a tile."""
        c0, r0, c1, r1 = idx
        return cache_dir / (
            f"tile_{grid_tag}_{grid_x0:.6f}_{grid_y0:.6f}_{c0}_{r0}_{c1}_{r1}_{resolution}m.tif"
        )

    def _estimate_pixel_count(idx, resolution):
        """Request pixel count (including padding) for a tile at a given resolution."""
        c0, r0, c1, r1 = _snap_to_res(idx, resolution)
        r = int(resolution)
        width = (c1 - c0) // r + 2 * tile_pad_px
        height = (r1 - r0) // r + 2 * tile_pad_px
        return width, height, width * height

    def _fetch_aligned_tile(idx, resolution):
        """
        Fetch a tile exactly on the global grid at the given resolution.

        Requests the tile padded by tile_pad_px on each side, verifies the
        returned georeferencing matches the expected grid (resampling onto it
        if the server deviated), then crops the padding off.
        """
        from affine import Affine

        r = int(resolution)
        c0, r0, c1, r1 = _snap_to_res(idx, r)
        pad = tile_pad_px * r
        pc0, pr0, pc1, pr1 = c0 - pad, r0 - pad, c1 + pad, r1 + pad
        req_bounds = _idx_to_bounds(pc0, pr0, pc1, pr1)
        width, height = (pc1 - pc0) // r, (pr1 - pr0) // r
        px = r * base_px

        dem = fetch_dem_from_3dep(req_bounds, r, max_retries=1, size=(width, height))

        expected = Affine(px, 0.0, req_bounds[0], 0.0, -px, req_bounds[3])
        got = dem.rio.transform()
        aligned = (
            dem.shape == (height, width)
            and abs(got.a - px) < 1e-6 * px
            and abs(got.e + px) < 1e-6 * px
            and abs(got.c - expected.c) < 0.01 * px
            and abs(got.f - expected.f) < 0.01 * px
        )
        if not aligned:
            print(
                f"    Warning: server grid deviated (shape {dem.shape} vs {(height, width)}, "
                f"px {got.a:.4e} vs {px:.4e}); resampling onto global grid."
            )
            nodata_val = dem.rio.nodata if dem.rio.nodata is not None else -9999
            dem = dem.rio.write_nodata(nodata_val).rio.reproject(
                dem.rio.crs, shape=(height, width), transform=expected,
                resampling=Resampling.bilinear, nodata=nodata_val,
            )
        else:
            # Snap to the exact expected transform (removes float round-off)
            dem = dem.rio.write_transform(expected)

        dem = dem.isel(y=slice(tile_pad_px, height - tile_pad_px),
                       x=slice(tile_pad_px, width - tile_pad_px))
        inner = Affine(px, 0.0, grid_x0 + c0 * base_px, 0.0, -px, grid_y0 - r0 * base_px)
        ny, nx = dem.shape
        dem = dem.assign_coords(
            x=inner.c + (np.arange(nx) + 0.5) * px,
            y=inner.f - (np.arange(ny) + 0.5) * px,
        ).rio.write_transform(inner)
        return dem

    def _is_decode_error(exc):
        """Detect raster decode/open errors for in-memory TIFF responses."""
        msg = str(exc).lower()
        return (
            isinstance(exc, RasterioIOError)
            or "not recognized as being in a supported file format" in msg
            or ("/vsimem/" in msg and "supported file format" in msg)
        )

    def _classify_fetch_error(exc):
        """Classify errors as retryable or non-retryable for mosaic flow."""
        status_code = getattr(getattr(exc, "response", None), "status_code", None)

        if status_code in non_retryable_status_codes:
            return "non_retryable", status_code
        if status_code in retryable_status_codes:
            return "retryable", status_code

        if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
            return "retryable", status_code
        if isinstance(exc, requests.exceptions.RequestException):
            return "retryable", status_code
        if _is_decode_error(exc):
            return "retryable", status_code
        if isinstance(exc, ValueError) and "server did not return an image" in str(exc).lower():
            return "retryable", status_code

        return "non_retryable", status_code
    
    def _process_tile(idx, tile_id, depth=0):
        """
        Recursively process a tile (grid indices), subdividing if necessary.
        
        Returns list of successfully fetched DEM DataArrays.
        """
        tile_bounds = _idx_to_bounds(*idx)
        tile_width = tile_bounds[2] - tile_bounds[0]
        tile_height = tile_bounds[3] - tile_bounds[1]
        is_min_size = tile_width < min_tile_size or tile_height < min_tile_size
        
        indent = "  " * depth
        print(f"{indent}Tile {tile_id}: {tile_width:.4f}° x {tile_height:.4f}°")
        
        for resolution in resolutions:
            # Check cache first
            cache_path = _get_tile_cache_path(idx, resolution)
            if use_cache and cache_path.exists():
                print(f"{indent}  Loading cached tile at {resolution}m...")
                with rioxarray.open_rasterio(cache_path) as rds:
                    dem_data = rds.squeeze(drop=True).copy()
                print(f"{indent}  Loaded from cache: {dem_data.shape}")
                return [dem_data]

            req_width, req_height, pixel_count = _estimate_pixel_count(idx, resolution)
            if pixel_count > max_tile_pixels:
                if not is_min_size:
                    print(
                        f"{indent}  {resolution}m request too large "
                        f"({req_width}x{req_height}={pixel_count:,} px), subdividing before request..."
                    )
                    return _subdivide_tile(idx, tile_id, depth)
                print(
                    f"{indent}  {resolution}m request too large "
                    f"({req_width}x{req_height}={pixel_count:,} px) at minimum tile size, trying next resolution."
                )
                continue

            print(f"{indent}  Trying {resolution}m resolution...")

            for attempt in range(1, max_fetch_retries + 1):
                try:
                    dem_data = _fetch_aligned_tile(idx, resolution)

                    # Validate the data
                    data_values = dem_data.values
                    nodata_val = dem_data.rio.nodata or -9999

                    # Check for nodata/invalid pixels
                    valid_mask = ~np.isnan(data_values) & ~np.isclose(data_values, nodata_val)
                    valid_ratio = np.count_nonzero(valid_mask) / data_values.size

                    if valid_ratio < 0.90:  # Less than 90% valid data
                        raise ValueError(f"Tile has only {valid_ratio*100:.1f}% valid data")

                    # Check for flat/empty tiles
                    valid_data = data_values[valid_mask]
                    if len(valid_data) > 0 and (np.max(valid_data) - np.min(valid_data)) < 1:
                        raise ValueError("Tile appears flat/empty")

                    # Success! Save to cache and return
                    if use_cache:
                        dem_data.rio.to_raster(str(cache_path))

                    print(f"{indent}  Success at {resolution}m! Shape: {dem_data.shape}")
                    return [dem_data]

                except Exception as e:
                    err_msg = str(e)

                    if isinstance(e, ValueError) and "valid data" in err_msg:
                        if not is_min_size:
                            print(f"{indent}  {err_msg}, subdividing...")
                            return _subdivide_tile(idx, tile_id, depth)
                        print(f"{indent}  {err_msg} at minimum tile size, trying next resolution.")
                        break

                    if isinstance(e, ValueError) and "flat/empty" in err_msg:
                        print(f"{indent}  {err_msg}, trying next resolution.")
                        break

                    classification, error_code = _classify_fetch_error(e)
                    is_retryable = classification == "retryable"

                    if is_retryable and attempt < max_fetch_retries:
                        sleep_seconds = 2 ** attempt
                        err_label = error_code or type(e).__name__
                        print(
                            f"{indent}  Failed at {resolution}m (error: {err_label}); "
                            f"retrying ({attempt + 1}/{max_fetch_retries}) in {sleep_seconds}s..."
                        )
                        time.sleep(sleep_seconds)
                        continue

                    err_label = error_code or type(e).__name__
                    if is_retryable:
                        if not is_min_size:
                            print(
                                f"{indent}  Failed at {resolution}m after {max_fetch_retries} attempts "
                                f"(error: {err_label}), subdividing..."
                            )
                            return _subdivide_tile(idx, tile_id, depth)
                        print(
                            f"{indent}  Failed at {resolution}m after {max_fetch_retries} attempts "
                            f"(error: {err_label}) at minimum tile size, trying next resolution."
                        )
                    else:
                        print(
                            f"{indent}  Non-retryable failure at {resolution}m "
                            f"(error: {err_label}), trying next resolution."
                        )
                    break
        
        # All resolutions failed
        if is_min_size:
            print(f"{indent}  Tile at minimum size, skipping.")
            failed_tiles.append((idx, tile_id))
        else:
            print(f"{indent}  All resolutions failed, subdividing as last resort...")
            return _subdivide_tile(idx, tile_id, depth)
        
        return []
    
    # Split points are multiples of this so children stay aligned to every
    # resolution's grid (lcm of the integer resolutions).
    split_align = int(np.lcm.reduce([int(r) for r in resolutions]))

    def _split(a, b):
        mid = (a + b) // 2
        snapped = int(round(mid / split_align)) * split_align
        return snapped if a < snapped < b else mid

    def _subdivide_tile(idx, tile_id, depth):
        """Subdivide a tile into 4 grid-aligned quadrants and process each."""
        c0, r0, c1, r1 = idx
        mc, mr = _split(c0, c1), _split(r0, r1)
        
        child_dems = []
        # NW, NE, SW, SE quadrants (rows increase southward)
        child_dems.extend(_process_tile((c0, r0, mc, mr), f"{tile_id}.1", depth + 1))
        child_dems.extend(_process_tile((mc, r0, c1, mr), f"{tile_id}.2", depth + 1))
        child_dems.extend(_process_tile((c0, mr, mc, r1), f"{tile_id}.3", depth + 1))
        child_dems.extend(_process_tile((mc, mr, c1, r1), f"{tile_id}.4", depth + 1))
        return child_dems
    
    # Start processing from the whole area
    print("\n" + "-" * 40)
    print("Starting mosaic extraction...")
    print("-" * 40)
    
    processed_tiles = _process_tile((0, 0, total_cols, total_rows), "1", depth=0)

    # Failures are often transient (3DEP timeouts, 5xx): go back for the missing tiles.
    for round_no in range(1, gap_retry_rounds + 1):
        if not failed_tiles:
            break
        pending = list(failed_tiles)
        failed_tiles.clear()
        wait = 30 * round_no
        print(f"\n{len(pending)} tile(s) failed; retrying them in {wait}s "
              f"(round {round_no}/{gap_retry_rounds})...")
        time.sleep(wait)
        for idx, tile_id in pending:
            processed_tiles.extend(_process_tile(idx, tile_id, depth=1))

    if failed_tiles:
        print(f"\nWARNING: {len(failed_tiles)} tile(s) could not be fetched; "
              f"the DEM would have holes there:")
        for idx, tile_id in failed_tiles:
            w, s_, e, n = _idx_to_bounds(*idx)
            print(f"  tile {tile_id}: lon {w:.5f}..{e:.5f}, lat {s_:.5f}..{n:.5f}")
        if not allow_gaps:
            print("Not saving a DEM with holes. Fetched tiles are cached in "
                  f"{cache_dir}; run again to retry only the missing ones "
                  "(or pass allow_gaps=True to save it anyway).")
            return None

    if not processed_tiles:
        print("\nFailed to fetch any DEM tiles.")
        return None
    
    print(f"\nSuccessfully fetched {len(processed_tiles)} tile(s)")
    
    # Merge tiles if we have multiple
    if len(processed_tiles) == 1:
        final_dem = processed_tiles[0]
        print("Single tile, no merging needed.")
    else:
        print(f"Merging {len(processed_tiles)} tiles...")
        final_dem = _merge_tiles(processed_tiles)
    
    # Clip to original bounding box
    final_dem = final_dem.rio.clip_box(minx, miny, maxx, maxy)
    
    # Downsample if exceeds max_dimension
    if max_dimension is not None:
        current_max = max(final_dem.shape)
        if current_max > max_dimension:
            scale_factor = max_dimension / current_max
            new_height = int(final_dem.shape[0] * scale_factor)
            new_width = int(final_dem.shape[1] * scale_factor)
            
            print(f"\nDownsampling from {final_dem.shape[1]}x{final_dem.shape[0]} to {new_width}x{new_height}...")
            print(f"  (max_dimension={max_dimension}, scale={scale_factor:.3f})")
            
            final_dem = _downsample_dem(final_dem, new_width, new_height)
    
    # Save to file
    print(f"\nSaving DEM to: {output_path}")
    final_dem.rio.to_raster(output_path)
    file_size = os.path.getsize(output_path) / 1024
    print(f"Saved successfully. File size: {file_size:.1f} KB")
    print(f"  Shape: {final_dem.shape}")
    print(f"  Elevation range: {float(np.nanmin(final_dem.values)):.1f} to {float(np.nanmax(final_dem.values)):.1f} meters")
    
    return output_path


def _merge_tiles(tiles: list):
    """
    Merge multiple DEM tiles into a single DataArray.
    
    Tiles are expected to lie on a shared pixel grid (see extract_dem_mosaic),
    so same-resolution tiles are placed exactly with no resampling. Coarser
    fallback tiles are bilinearly upsampled onto the finest grid; finer tiles
    take priority where they overlap.
    """
    if len(tiles) == 1:
        return tiles[0]
    
    # Finest tiles first so method='first' prefers high-resolution data
    tiles = sorted(tiles, key=lambda dem: abs(dem.rio.resolution()[0]))
    
    # Check if we have multiple resolutions (compare with tolerance)
    res_values = [abs(dem.rio.resolution()[0]) for dem in tiles]
    finest = res_values[0]
    if any(abs(r - finest) > 1e-6 * finest for r in res_values):
        target_res = finest
        print(f"  Multiple resolutions found, upsampling coarse tiles to finest ({target_res:.8e}°)")
    else:
        target_res = None
    
    nodata_val = tiles[0].rio.nodata if tiles[0].rio.nodata is not None else -9999
    
    # Use temporary files for rasterio merge
    temp_files = []
    try:
        for i, dem in enumerate(tiles):
            with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as temp_f:
                dem.rio.write_nodata(nodata_val).rio.to_raster(temp_f.name)
                temp_files.append(temp_f.name)
        
        # Open and merge
        srcs = [rasterio.open(f) for f in temp_files]
        try:
            if target_res:
                mosaic_arr, out_trans = rio_merge(
                    srcs, method='first', res=target_res, nodata=nodata_val,
                    resampling=Resampling.bilinear,
                )
            else:
                mosaic_arr, out_trans = rio_merge(srcs, method='first', nodata=nodata_val)
        finally:
            for src in srcs:
                src.close()
        
        # Convert back to xarray DataArray
        first_tile = tiles[0]
        merged_da = xarray.DataArray(
            mosaic_arr[0],
            dims=("y", "x"),
            coords={
                "y": (("y",), out_trans.f + (np.arange(mosaic_arr.shape[1]) + 0.5) * out_trans.e),
                "x": (("x",), out_trans.c + (np.arange(mosaic_arr.shape[2]) + 0.5) * out_trans.a),
            },
            attrs=first_tile.attrs
        ).rio.write_crs(first_tile.rio.crs).rio.write_transform(out_trans).rio.write_nodata(nodata_val)
        
        return merged_da
        
    finally:
        # Clean up temporary files
        for f in temp_files:
            try:
                os.remove(f)
            except Exception:
                pass


def _downsample_dem(dem_data, new_width: int, new_height: int):
    """
    Downsample a DEM DataArray to the specified dimensions.
    
    Uses bilinear interpolation to preserve elevation accuracy.
    """
    from scipy.ndimage import zoom
    from affine import Affine
    
    original_shape = dem_data.shape
    data = dem_data.values
    
    # Handle nodata values
    nodata_val = dem_data.rio.nodata or -9999
    nodata_mask = np.isclose(data, nodata_val) | np.isnan(data)
    
    # Replace nodata with nan for interpolation
    data_float = data.astype(np.float64)
    data_float[nodata_mask] = np.nan
    
    # Calculate zoom factors
    zoom_y = new_height / original_shape[0]
    zoom_x = new_width / original_shape[1]
    
    # Downsample using bilinear interpolation (order=1)
    # Use mode='nearest' for edges
    downsampled = zoom(data_float, (zoom_y, zoom_x), order=1, mode='nearest')
    
    # Restore nodata values
    downsampled = np.nan_to_num(downsampled, nan=nodata_val)
    
    # Update transform
    original_transform = dem_data.rio.transform()
    new_transform = Affine(
        original_transform.a / zoom_x,  # pixel width
        original_transform.b,
        original_transform.c,            # origin x
        original_transform.d,
        original_transform.e / zoom_y,  # pixel height (negative)
        original_transform.f             # origin y
    )
    
    # Create new coordinates
    new_y_coords = np.linspace(dem_data.y.values[0], dem_data.y.values[-1], new_height)
    new_x_coords = np.linspace(dem_data.x.values[0], dem_data.x.values[-1], new_width)
    
    # Create new DataArray
    downsampled_da = xarray.DataArray(
        downsampled.astype(np.float32),
        dims=("y", "x"),
        coords={"y": new_y_coords, "x": new_x_coords},
        attrs=dem_data.attrs
    ).rio.write_crs(dem_data.rio.crs).rio.write_transform(new_transform)
    
    if nodata_val is not None:
        downsampled_da = downsampled_da.rio.write_nodata(nodata_val)
    
    return downsampled_da


def extract_dem_mosaic_from_geojson(geojson_data: dict, output_path: str, 
                                    polygon_coords: list = None,
                                    resolutions: list = None,
                                    max_dimension: int = 4000,
                                    allow_gaps: bool = False):
    """
    Extract DEM using mosaic approach from a GeoJSON FeatureCollection.
    
    This is the recommended function for small mountain areas as it will
    attempt to fetch the highest resolution data available using adaptive tiling.
    
    Args:
        geojson_data: GeoJSON dict with FeatureCollection containing a Polygon
        output_path: Path to save the output GeoTIFF
        polygon_coords: Optional list of (lon, lat) tuples defining the extraction bounds.
        resolutions: List of resolutions to try (default: [1, 3, 10])
        max_dimension: Maximum dimension (width or height) for final output.
                       If the merged DEM exceeds this, it will be downsampled.
                       Set to None to disable downsampling. Default: 4000 pixels.
        
    Returns:
        Tuple of (output_path, polygon) or (None, None) if failed
    """
    from shapely.geometry import Polygon
    
    # Use provided polygon_coords if available, otherwise extract from geojson
    if polygon_coords is not None:
        polygon = Polygon(polygon_coords)
    else:
        first_feature = geojson_data["features"][0]
        polygon = shape(first_feature["geometry"])
    
    print("=" * 60)
    print("DEM Mosaic Extraction")
    print("=" * 60)
    print(f"Output path: {output_path}")
    print(f"Polygon vertices: {len(polygon.exterior.coords)}")
    print(f"Max dimension: {max_dimension} pixels")
    print()
    
    result = extract_dem_mosaic(polygon, output_path, resolutions=resolutions, 
                                max_dimension=max_dimension, allow_gaps=allow_gaps)
    
    if result:
        print("\n" + "=" * 60)
        print("Mosaic extraction complete!")
        print(f"DEM saved to: {Path(result).absolute()}")
        print("=" * 60)
        return result, polygon
    else:
        print("\nMosaic extraction failed.")
        return None, None


# ============================================================================
# Standalone script functionality
# ============================================================================

# https://geojson.io/
# Hardcoded GeoJSON polygon for standalone use
STANDALONE_GEOJSON = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {},
            "geometry": {
                "coordinates": [
                    [
                        [-111.58072504396681, 40.60547782150721],
                        [-111.59448985040217, 40.59977301879928],
                        [-111.60087443557845, 40.59714453532348],
                        [-111.59190143550231, 40.58468146058149],
                        [-111.57402039001227, 40.578819784950355],
                        [-111.5614048491994, 40.583129435795826],
                        [-111.55732946278928, 40.58923175584971],
                        [-111.5574483052459, 40.59509878407255],
                        [-111.58072504396681, 40.60547782150721],
                    ]
                ],
                "type": "Polygon",
            },
        }
    ],
}

STANDALONE_OUTPUT_DIR = "/Volumes/sandisk1/gradientbounds/mountains/standalone"
STANDALONE_OUTPUT_FILENAME = "extracted_dem.tif"


def main():
    """Standalone script entry point."""
    # Create output directory
    output_dir = Path(STANDALONE_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / STANDALONE_OUTPUT_FILENAME
    
    result, polygon = extract_dem_from_geojson(STANDALONE_GEOJSON, str(output_path))
    
    if result:
        # Save polygon.json for reference
        polygon_path = output_dir / "polygon.json"
        with open(polygon_path, "w") as f:
            json.dump(STANDALONE_GEOJSON, f, indent=2)
        print(f"Saved polygon.json to: {polygon_path}")
        return 0
    else:
        return 1


if __name__ == "__main__":
    exit(main())

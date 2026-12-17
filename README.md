# elev_maps

Two print-product pipelines from elevation data:

- **Mountains** — 3D terrain mesh posters (PyVista render → drop shadow → titles / print sizes)
- **States** — top-down hillshade posters of states and custom regions (`maps_main.py` → print layout)

Most scripts expect an external drive at `/Volumes/sandisk1`. All runtime data lives under `/Volumes/sandisk1/gradientbounds/`:

```
gradientbounds/
  mountains/<name>/            mesh data (polygon.json, mesh_settings.json, renders, shadows)
    outputs/print_<name>_<W>x<H>.png
    mockups/<ratio>/           e.g. mockups/5x4/, mockups/5x4_realistic/
  maps/<Location>/             map cache (DEM, hillshade, _print_* artifacts, settings)
    outputs/print_<Location>_<W>x<H>.png
    mockups/<ratio>/
  frame_masks/<ratio>/         frame mask images used by place_mountain.py
  maps/_shared/                caches shared by all maps (state_boundary/, water_features/)
  _legacy_output/              old loose outputs from before this layout
```

Print files use one naming pattern for both pipelines: `print_<name>_<W>x<H>.png` (e.g. `print_alta_18x12.png`). Paths are defined in `gb_paths.py`. The `mountain_mesh_data/` folder in this repo is settings/templates, not the runtime cache.

---

## Environment

Use the conda env **`rvt_env`** (Python 3.11). An older `elev` env exists on this machine; do not use it for new work.

### Enter the env

```bash
conda activate rvt_env
```

Leave it with `conda deactivate`. Run a single command without switching shells:

```bash
conda run -n rvt_env python maps_main.py Utah
```

### Create the env

From the repo root:

```bash
conda create -n rvt_env python=3.11 -c conda-forge --strict-channel-priority
conda activate rvt_env
conda install -c conda-forge gdal rasterio xdem libnetcdf netcdf4 geopandas pyproj numpy scipy pillow
python -m pip install --upgrade pip setuptools wheel
pip install rvt-py py3dep pynhd pygeohydro laspy
```

Or run `bash setup_env.sh`, which **deletes and rebuilds** `rvt_env`.

Also needed, not all listed in `requirements.txt`:

| Extra | Used for |
|---|---|
| `pyvista` | Mountain mesh viewer / STL export |
| Montserrat (system font) | Titles on both pipelines |
| [Blender](https://www.blender.org/) at `/Applications/Blender.app/Contents/MacOS/Blender` | State maps with `"render_method": "blender"` |

```bash
conda activate rvt_env
pip install pyvista
```

---

## Mountains

Perspective 3D mesh of a peak, then shadow and titles. Each step picks the **latest** matching PNG in the mountain folder by modification time.

```
polygon.json + DEM
        ↓
interactive_mesh.py          →  mesh_render_*.png + mesh_settings.json
        ↓
drop_shadow_editor.py        →  shadow_mesh_render_*.png
        ↓
add_mountain_titles.py       →  title_shadow_*.png          (titles on the image)
   or
print_layout_editor.py       →  outputs/print_<name>_<size>.png  (multi-size print files)
        ↓
place_mountain.py            →  mockups/<ratio>/  (room mockups)
```

### 1. Set up a location

```bash
mkdir -p /Volumes/sandisk1/gradientbounds/mountains/my-peak
```

Add `polygon.json` (GeoJSON FeatureCollection, WGS84). [geojson.io](https://geojson.io/) works. For **radius** mode, two points are enough: center + a point on the circle.

If `extracted_dem.tif` is missing, `interactive_mesh.py` downloads a USGS 3DEP mosaic automatically.

Repo copies of `mesh_settings.json` / `polygon.json` live in `mountain_mesh_data/<name>/` (examples: `mt-rainier`, `tetons`, `aspen`, `brighton`).

### 2. Interactive mesh

```bash
python interactive_mesh.py mt-rainier polygon
python interactive_mesh.py cayambe radius
python interactive_mesh.py mt-rainier --auto-accept          # re-render from saved settings
python interactive_mesh.py aspen --dem-file extracted_dem_denoised.tif
```

- Mouse: rotate / pan / zoom
- Sliders: vertical exaggeration, smoothing, light, Z rotation
- **`p`**: queue save + high-res render
- **`q`**: quit (runs the queued render)

Writes `mesh_render_<timestamp>.png` and updates `mesh_settings.json` (camera, lighting, exaggeration).

Optional 3D-print export:

```bash
python interactive_mesh.py aspen --auto-accept --export-stl --min-pixel-size-m 10
python reduce_stl_mesh.py /Volumes/sandisk1/gradientbounds/mountains/aspen/terrain_mesh_*.stl --target-faces 150000
```

If the white background is dirty after render:

```bash
python cleanup_mesh_render.py mt-rainier
```

### 3. Drop shadow

```bash
python drop_shadow_editor.py mt-rainier
python drop_shadow_editor.py mt-rainier --auto-accept
```

Sliders / arrow keys move the shadow. **`s`** or Enter saves `shadow_mesh_render_<timestamp>.png`. Settings go into `mesh_settings.json` → `shadow_settings`.

### 4. Titles and final products

Two title paths. Use **A** for a titled image (and mockups). Use **B** for production print sizes with a title band and logo.

**A. Titles on the shadow image**

```bash
python add_mountain_titles.py mt-rainier \
  --title "Mt. Rainier" \
  --elevation "Elevation - 14,411 ft"
```

Writes `title_<shadow_stem>.png`. Typography is percent-of-height so it scales with render resolution.

Then room mockups (needs masks in `/Volumes/sandisk1/gradientbounds/frame_masks/<ratio>/`):

```bash
python place_mountain.py mt-rainier 5x4   # -> mountains/mt-rainier/mockups/5x4_realistic/
```

**B. Multi-size print layouts**

```bash
python print_layout_editor.py mt-rainier \
  --title "Mount Rainier" \
  --elevation "Elevation - 14,411 ft"

python print_layout_editor.py mt-rainier --auto-accept \
  --title "Mount Rainier" \
  --elevation "Elevation - 14,411 ft" \
  --sizes 10x8,14x11
```

Sizes (300 DPI, from `print_layout_defaults.json`): `6x4`, `7x5`, `10x8`, `14x11`, `18x12`.

- **`f`**: cycle Title / Subtitle / Logo
- **`[` / `]`**: previous / next size
- **`s`**: save current size
- **`a`**: save all sizes and write every `outputs/print_<name>_<size>.png`

Per-size overrides are stored in `mesh_settings.json` → `print_layouts`.

`--title` / `--elevation` are saved to `mesh_settings.json` → `print_titles.nominal`. On later runs you can leave them off and the saved text is used.

### GPX trail prints

Draws a GPX track on the mesh as a burnt-orange ribbon. Each step takes `--gpx`, and every file it writes starts with `gpx_`. The gpx files sit beside the plain ones, and each step only picks up its own kind.

```
interactive_mesh.py --gpx <file>   →  gpx_mesh_render_*.png
drop_shadow_editor.py --gpx        →  gpx_shadow_mesh_render_*.png
print_layout_editor.py --gpx       →  outputs/gpx_print_<name>_<size>.png
place_mountain.py <name> <ratio> --gpx  →  mockups/gpx_<ratio>_realistic/gpx_print_*__<mask>.png (+ __zoom.png)
```

Example (`twinpeaks`, with `Broad-Fork-Twin.gpx` in the folder):

```bash
python interactive_mesh.py twinpeaks --gpx Broad-Fork-Twin.gpx
python drop_shadow_editor.py twinpeaks --gpx
python print_layout_editor.py twinpeaks --gpx \
  --title "Twin Peaks, UT - Via Ferguson Canyon" \
  --distance 10.6 --vertical 6,505 --summit 11,331
```

**Mesh** (`interactive_mesh.py`)
- `--gpx` takes a filename in the location folder or an absolute path.
- The trail is laid flat along the route at the terrain height and thickened equally up and down. It follows the vertical exaggeration, smoothing and Z-rotation sliders.
- `--gpx-width-m` sets the ribbon width in meters. The default is 0.5% of the mesh's longest side. The thickness is half the width.
- The GPX path is not saved to `mesh_settings.json`, so pass `--gpx` on every run, including `--auto-accept`.

**Shadow** (`drop_shadow_editor.py`): uses the same `shadow_settings` as the plain render.

**Print** (`print_layout_editor.py`)
- `--distance` (mi), `--vertical` (ft) and `--summit` (ft) replace the subtitle with one centered line in a smaller font:

  ```
  Distance: 10.6 mi  ·  Vertical: 6,505 ft  ·  Summit Elevation: 11,331 ft
  ```

- For a three-line layout instead, set `stats_layout` in `print_layouts`: `"centered"` centers each line, `"aligned"` lines them up on the colon. The default is `"inline"`.

- Pass plain numbers; units are added for you, and `10.6 mi` is also accepted.
- The stats are 75% of the size's `subtitle_pt`. Set `stats_scale` in `print_layouts` to change that.
- The title band grows if the stats don't fit in `band_in`.
- The title and stats are saved to `mesh_settings.json` → `print_titles.gpx` (`title` and `stats`), separate from the plain print's titles. Later runs need only `--gpx`, and passing one stat updates just that value.
- If the gpx entry has no title yet, the plain print's title is used.
- Per-size layout settings (`print_layouts`) are shared between plain and gpx prints.

### Headless re-run

```bash
python interactive_mesh.py mt-rainier --auto-accept
python drop_shadow_editor.py mt-rainier --auto-accept
python print_layout_editor.py mt-rainier --auto-accept   # titles from print_titles

# GPX version
python interactive_mesh.py twinpeaks --auto-accept --gpx Broad-Fork-Twin.gpx
python drop_shadow_editor.py twinpeaks --auto-accept --gpx
python print_layout_editor.py twinpeaks --auto-accept --gpx
```

Batch helpers in `mountain_mesh_data/` (`run_meshes.sh`, `run_shadows.sh`, `run_auto_pipeline.sh`, `run_place_mockups.sh`) call the same scripts. Run them from that folder.

### Optional high-res DEM (Aspen / Pitkin)

For a custom DEM instead of the automatic USGS fetch: `pitkin_dem_pipeline.py`, `denoise_dem.py`, `build_aspen_1m_dem.py`, then:

```bash
python interactive_mesh.py aspen --dem-file extracted_dem_denoised.tif
```

---

## States

Top-down elevation posters: DEM → hillshade (or Blender clay) → water + shadow → framed print sizes.

```
location_configs.json
        ↓
maps_main.py                 →  <Location>_print_hillshade.png  (opens tone sliders at end)
                                <Location>_print_shadow.png
        ↓  (optional)
hillshade_adjust.py          →  re-tone later without rerunning maps_main
route_adjust.py              →  restyle / redraw the GPX route (race posters)
        ↓
maps_print_layout.py         →  maps/<Location>/outputs/print_<Location>_<size>.png
```

Configured locations include **Oregon**, **Michigan**, **Utah**, **Utah_hillshade**, **Minnesota**, **Idaho**, plus custom boxes (**Priest Lake**, **Astoria**, **St. George Marathon**, **BigCottonwoodMarathon**).

Utah, Idaho, Priest Lake, and the race posters use Blender (`"render_method": "blender"` in `location_configs.json`).

### 1. Generate the map

```bash
python maps_main.py Utah
python maps_main.py "St. George Marathon" --base-dir /Volumes/sandisk1
python maps_main.py Michigan --debug-grid
```

`--base-dir` defaults to `/Volumes/sandisk1`. Override with `--base-dir` or `ELEV_MAPS_BASE_DIR`.

Writes to `<base-dir>/gradientbounds/maps/<Location>/`:

- `<Location>_print_hillshade.png`
- `<Location>_print_shadow.png`
- `<Location>_print_meta.json`

Debug JPGs also land in the repo `output/` folder.

To try different hillshade settings without re-downloading DEM/water:

```bash
python setup_location_cache.py Utah Utah_hillshade --base-dir /Volumes/sandisk1
python maps_main.py Utah_hillshade
```

### 2. Hillshade tone (brightness / contrast)

At the end of `maps_main.py`, a window opens with **Brightness / exposure** and **Contrast** sliders. **`o`** (or the *Show original* checkbox) flips between the untouched terrain and your adjusted version, **`s`** or Enter saves, **`r`** resets, **`q`** closes. The window is resizable and the preview refits to it. Pass `--no-adjust` to skip the window; saved settings still apply.

To adjust again without regenerating the map:

```bash
python hillshade_adjust.py Utah
python hillshade_adjust.py Utah --auto-accept   # reapply saved settings, no window
```

Only the terrain is adjusted. The GPX route and mile markers sit on their own layer and are drawn on top afterwards, so their colors don't change. Files in `gradientbounds/maps/<Location>/`:

- `<Location>_print_hillshade_base.png`: terrain, unadjusted, no route
- `<Location>_print_route.png`: route layer, for race posters only
- `<Location>_hillshade_adjust.json`: slider values
- `<Location>_print_hillshade.png`: adjusted terrain plus route; this is what `maps_print_layout.py` uses

Each save starts from the base image, so saving more than once doesn't stack. After adjusting, rerun only the print layout step.

### 3. Full posters

```bash
python maps_print_layout.py Utah --title "Utah" --subtitle "Elevation Map"

python maps_print_layout.py Utah --auto-accept \
  --title "Utah" --subtitle "Elevation Map" \
  --sizes 20x30,24x32
```

Writes `<base-dir>/gradientbounds/maps/<Location>/outputs/print_<Location>_<size>.png`.

Sizes (300 DPI, from `print_layout_maps_defaults.json`): `6x4`, `7x5`, `10x8`, `14x11`, `18x12`, `18x24`, `20x30`, `24x32`, `30x20`.

Editor: **`f`** cycles Map / Title / Subtitle / Logo, **`[` / `]`** change size, **`s`** saves, **`a`** renders all sizes.

Per-location layout overrides: `<base-dir>/gradientbounds/maps/<Location>/<Location>_print_layout_settings.json`.

**Drop shadow darkness.** Use the **Shadow darkness** slider in the editor. It applies to every print size: `1.0` is as rendered, `1.5` is 50% darker, `0.5` is half as dark. Pressing `s` or `a` saves it as `"shadow_strength"` in that location's `_print_layout_settings.json`. The default for all locations is `"shadow_strength"` in `print_layout_maps_defaults.json`, and a location's own value overrides it. `--auto-accept` uses the saved value. No need to rerun `maps_main.py`.

### Adding a location

Edit `location_configs.json`. Each entry inherits from `"default"`.

| `type` | Geometry |
|---|---|
| `state` | Natural Earth admin boundary (`state_name` if the folder name differs) |
| `coordinates` | Explicit lat/lon ring |
| `center_point` | Square around `[lat, lon]` + `radius` |

Useful keys: `common.do_hillshade`, `hillshade_config` (sun, exaggeration, `render_method`), `shadow_config`, `cache` (DEM / water / hillshade reuse), `route_config` (GPX, St. George).

### Race posters (GPX route on a state-style map)

Examples: **St. George Marathon**, **BigCottonwoodMarathon**. Same flow as States, plus a GPX route with mile markers.

1. **Folder:** `/Volumes/sandisk1/gradientbounds/maps/<Location>/` with the race `.gpx`. `<Location>` must match the config key exactly, because cache and output paths are built from it.
2. **Config:** nothing to do. On the first run `maps_main.py` sees that `<Location>` is not in `location_configs.json`, copies the `"St. George Marathon"` entry, fills it in and saves it:
   - `coordinates`: from `polygon.json` in the folder (swapped to lat first for you), or else the GPX bounding box padded 15% (`--pad`).
   - `route_config.gpx_path`: the only `.gpx` in the folder.
   - `mile_markers.total_miles`: the GPS distance unless you pass `--total-miles`.

   Override any of these with `--gpx`, `--polygon`, `--total-miles` or `--template` on that first run. After that the flags are ignored; edit the entry in `location_configs.json` to change it.
3. **Run:**

   ```bash
   python maps_main.py BigCottonwoodMarathon            # Blender render + route, then tone sliders
   python hillshade_adjust.py BigCottonwoodMarathon     # optional: re-tone later, route stays on top
   python route_adjust.py BigCottonwoodMarathon         # optional: restyle the route / markers
   python maps_print_layout.py BigCottonwoodMarathon \
     --title "Big Cottonwood Marathon" --subtitle "2026"
   python place_mountain.py BigCottonwoodMarathon 5x4   # mockups/5x4_realistic/ from outputs/print_*_10x8.png
   ```

`place_mountain.py` looks in `gradientbounds/mountains/` and then `gradientbounds/maps/` (reading each folder's `outputs/`), so it accepts map location names too. Don't pass `--gpx` here: that flag is for mountain `gpx_print_*` files, and race prints are plain `print_*` files.

**Changing the box.** Edit `coordinates` in the config, not just `polygon.json`. Cache files have the box's corners in their names, so a new box gets a fresh download and render automatically, with no cache to delete. To redo the same box, delete its `<Location>_dem_*`, `_hillshade_*.pkl` and `_shadow_*.pkl` files. The elevation tiles in `elevation_dem/tiles/` can stay.

**Route style (`route_adjust.py`).** Redraws the route in about a second, without rerunning `maps_main.py`. It opens a Qt window (PySide6, so the preview is Retina-sharp) with a live preview with controls for line width, outline, opacity, mile circles (on/off, spacing, radius, numbers), total miles, the start dot, and the finish marker's text and size. **Save** (Cmd+S) writes `<Location>_print_route.png`, rebuilds `<Location>_print_hillshade.png` (keeping the `hillshade_adjust.py` tone) and saves the settings into `route_config` in `location_configs.json`. It reads the GPX each time, so it also picks up a replaced or edited GPX. `--auto-accept` redraws from the config with no window, for when you edit the JSON by hand. Then rerun `maps_print_layout.py`. All the `route_config` / `mile_markers` keys are listed at the top of `route_overlay.py`. Sizes are in map pixels; the print scale is shown in the window.

**Mile markers.** By default the green start dot and the finish circle (e.g. "26.2") are both 0.8 × `radius_px` (override with `start_radius_px` / `finish_radius_px`). Other mile markers use `radius_px`.

**Memory.** A marathon-sized box downloads at 1 m resolution, about 35,000 × 14,000 px. Stitching the tiles peaks around 18 GB of memory on a 16 GB Mac, so it's slow but finishes. If it's too slow, set `"dem_resolution_m": 3` in the location's `common` section. That uses about 9× less memory, at lower detail.

**Gray hillshade?** Check the time on `<Location>_print_hillshade.png` first: an old file means the run didn't finish. If the image is new but flat gray, the elevation data is empty, so delete that box's `_dem_*`, `_hillshade_*.pkl` and `_shadow_*.pkl` files and rerun. A new stitch that comes out mostly empty now stops with an error instead of saving.

The paper's orientation follows the map's shape, so a wide race box gets landscape sheets. Don't copy another race's `<Location>_print_layout_settings.json` unless the map shapes match. St. George's is portrait.

### City maps: buildings and bridges (OSM)

USGS 3DEP is bare earth, so it has no buildings and no bridge decks. Over a river, the gap where a bridge was then gets painted as water. `osm_layer.py` adds both back from OpenStreetMap. Turn it on per location in `location_configs.json`:

```json
"osm_config": {"enabled": true, "building_exaggeration": 1.0},
"water_mask_config": {"prefer_large_scale": true}
```

- **Bridges** become land at the height of the ground at each end, so the deck spans the river (or the expressway trench). Bridge pixels are taken out of the water mask. Road and rail bridges are used by default (`"bridge_kinds": ["highway", "railway"]`). Ways tagged as tunnels or indoor, like the Chicago Pedway, are skipped.
- **Buildings** use the OSM `height` tag, or `building:levels` × `level_height_m` (3.5), or `default_building_height_m` (8). Each footprint is flattened to its ground level in the DEM.
- **`building_exaggeration`** sets building height relative to the map's width: `1.0` is true proportion. It is separate from the terrain's `vertical_exaggeration` / `z_scale`, because a flat city needs far more terrain exaggeration than its buildings can take.
- Features are downloaded from Overpass in tiles (`"tiles": 4` → 16 building requests) and cached in `maps/<Location>/osm_features/`. Delete that folder to download them again.
- The hillshade cache name includes a hash of these settings, so changing them re-renders the map without you deleting anything.

**Shadows from buildings only.** A flat city gets exaggerated about 100× to fill the relief, so a 5 m rail embankment throws a shadow hundreds of meters long. Set `"cast_shadows": "buildings"` in `hillshade_config.blender_config` to stop that: the terrain is still shaded by slope but casts no shadows, and only buildings cast them on land. Water still gets the land's shadows. They're computed in `sun_shadow.py` from the same sun and sun-disc size, and darkened by `land_shadow_on_water` (default `0.40`, which matches Blender's own shadow-to-lit ratio). The default `"all"` renders the way it always has.

**River width.** NHD returns river *area* polygons, which are never buffered; only centerlines get a width (`river_line_buffer_m` 100 / `stream_line_buffer_m` 50 in `water_mask_config`). NHD also returns a coarse medium-resolution copy of most rivers and lakes. `"prefer_large_scale": true` drops those copies wherever a high-resolution polygon overlaps them.

---

## Which print tool is which

| | Mountains | States |
|---|---|---|
| Generate art | `interactive_mesh.py` | `maps_main.py` |
| Print frames | `print_layout_editor.py` | `maps_print_layout.py` |
| Defaults | `print_layout_defaults.json` | `print_layout_maps_defaults.json` |
| Settings | `mesh_settings.json` | `<Location>_print_layout_settings.json` |

---

## Notes

- Drive paths come from `gb_paths.py` (`/Volumes/sandisk1/gradientbounds/`, overridable with `ELEV_MAPS_BASE_DIR`). The `mountain_mesh_data/` folder in git is templates/settings.
- Logo path is in the print-layout JSON files (`logo_path`).
- Frame mockups are not in the repo; `place_mountain.py` reads `/Volumes/sandisk1/gradientbounds/frame_masks/<ratio>/`.
- Elevation and water come from public USGS 3DEP / NHD. No API keys.
- `debug_map.py Utah` visualizes DEM tile coverage if a state mosaic looks wrong.

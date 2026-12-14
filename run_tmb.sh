#!/usr/bin/env bash
# Tour du Mont Blanc poster, end to end.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/rvt_env/bin/python}
LOC="Mont Blanc TMB"
SRC=/Volumes/sandisk1/gradientbounds/mountains/cerk-montblanc
CACHE="/Volumes/sandisk1/gradientbounds/maps/$LOC"
DEM=$(ls "$CACHE/${LOC}_dem_"*.tif 2>/dev/null | head -1 || true)

# 1. multi-source DEM (France IGN / Swiss swissALTI3D / Italy TINITALY / Copernicus fallback)
if [[ -z "$DEM" ]]; then
  $PY global_dem_sources.py --polygon "$SRC/polygon.json" --location "$LOC" --res 10
  DEM=$(ls "$CACHE/${LOC}_dem_"*.tif | head -1)
fi

# 2. validation (stops on failure)
$PY validate_dem.py "$DEM" --polygon "$SRC/polygon.json" --gpx-dir "$SRC"

# 3. Blender clay hillshade through the standard pipeline (loads the DEM from cache)
$PY tmb_render.py "$LOC"

# 4-6. routes + table + poster
$PY tmb_poster_layout.py --location "$LOC" --gpx-dir "$SRC" \
    --title "Tour du Mont Blanc - Cerks 2026" --size 8x10 --margin-in 0.4 "$@"

#!/usr/bin/env bash
# Full Pitkin LAS download + DEM merge, then replace extracted_dem.tif on the cache volume.
set -euo pipefail

REPO="/Users/ryankuhn/Documents/python_projects/elev_maps"
ASPEN="/Volumes/sandisk1/data_cache/mountain_mesh_data/aspen"
POLYGON="$REPO/mountain_mesh_data/aspen/polygon.json"
WORK="$ASPEN/pitkin_work"
NEW_DEM="$ASPEN/extracted_dem.tif.new"
LOG="$ASPEN/pitkin_full_run.log"
CONDA_ENV="${CONDA_ENV:-rvt_env}"

if [[ ! -f "$POLYGON" ]]; then
  echo "Missing polygon: $POLYGON" >&2
  exit 1
fi
if [[ ! -d "$ASPEN" ]]; then
  echo "Missing Aspen cache dir: $ASPEN" >&2
  exit 1
fi

mkdir -p "$ASPEN"
if [[ -f "$ASPEN/extracted_dem.tif" ]]; then
  BAK="$ASPEN/extracted_dem_usgs_backup_$(date +%Y%m%d_%H%M%S).tif"
  echo "Backing up current DEM to $BAK"
  cp -f "$ASPEN/extracted_dem.tif" "$BAK"
fi

echo "Starting full pipeline (see $LOG)"
export PYTHONUNBUFFERED=1
{
  echo "==== $(date -Iseconds) start ===="
  conda run --no-capture-output -n "$CONDA_ENV" python "$REPO/pitkin_dem_pipeline.py" \
    "$POLYGON" \
    --output-dir "$WORK" \
    --merge "$NEW_DEM"
  echo "==== $(date -Iseconds) pipeline exit $? ===="
  if [[ -f "$NEW_DEM" ]] && [[ -s "$NEW_DEM" ]]; then
    mv -f "$NEW_DEM" "$ASPEN/extracted_dem.tif"
    echo "Replaced $ASPEN/extracted_dem.tif"
    # Optional: USGS-like planar smooth (set POSTPROCESS_USGS_STYLE=1)
    if [[ "${POSTPROCESS_USGS_STYLE:-0}" == "1" ]]; then
      conda run --no-capture-output -n "$CONDA_ENV" python "$REPO/pitkin_dem_postprocess.py" smooth \
        "$ASPEN/extracted_dem.tif" "$ASPEN/extracted_dem_usgs_style_1m.tif" --sigma-m 1.0
      echo "Wrote $ASPEN/extracted_dem_usgs_style_1m.tif (use mesh_settings dem_filename or --dem-file)"
    fi
    echo "==== $(date -Iseconds) done ===="
  else
    echo "ERROR: merge output missing or empty: $NEW_DEM" >&2
    exit 1
  fi
} >>"$LOG" 2>&1

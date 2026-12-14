#!/usr/bin/env bash
# List Pitkin County LiDAR index tiles (REST /query) that intersect a GeoJSON polygon.
#
# Exact commands (from repo root):
#
#   chmod +x run_pitkin_tile_query.sh
#   ./run_pitkin_tile_query.sh /Volumes/sandisk1/gradientbounds/mountains/aspen/polygon.json
#
#   ./run_pitkin_tile_query.sh /Volumes/sandisk1/gradientbounds/mountains/aspen/polygon.json --csv pitkin_tiles.csv
#
#   ./run_pitkin_tile_query.sh /Volumes/sandisk1/gradientbounds/mountains/aspen/polygon.json --use-mapserver
#
#   ./run_pitkin_tile_query.sh /Volumes/sandisk1/gradientbounds/mountains/aspen/polygon.json --names-only
#
# Requires: conda env "rvt_env" (or set CONDA_ENV). Dependencies: python, requests, pyproj, shapely
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${CONDA_ENV:-rvt_env}"
PY="${SCRIPT_DIR}/pitkin_lidar_tiles.py"

if [[ ! -f "$PY" ]]; then
  echo "Missing $PY" >&2
  exit 1
fi

exec conda run --no-capture-output -n "$CONDA_ENV" python "$PY" "$@"

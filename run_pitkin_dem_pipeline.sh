#!/usr/bin/env bash
# Wrapper for pitkin_dem_pipeline.py (LAS download + 1 m DEM + optional merge).
#
# Test with one tile:
#   ./run_pitkin_dem_pipeline.sh /Volumes/sandisk1/gradientbounds/mountains/aspen/polygon.json \\
#     --output-dir /Volumes/sandisk1/gradientbounds/mountains/aspen/pitkin_work --max-tiles 1 \\
#     --merge /Volumes/sandisk1/gradientbounds/mountains/aspen/extracted_dem_pitkin.tif
#
# Full AOI (many GB of LAS — use only if you mean it):
#   ./run_pitkin_dem_pipeline.sh /Volumes/sandisk1/gradientbounds/mountains/aspen/polygon.json \\
#     --output-dir /Volumes/sandisk1/gradientbounds/mountains/aspen/pitkin_work \\
#     --merge /Volumes/sandisk1/gradientbounds/mountains/aspen/extracted_dem_pitkin.tif
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${CONDA_ENV:-rvt_env}"
exec conda run --no-capture-output -n "$CONDA_ENV" python "$SCRIPT_DIR/pitkin_dem_pipeline.py" "$@"

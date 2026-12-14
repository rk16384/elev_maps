#!/usr/bin/env bash
# Builds the rvt_env conda environment used by maps_main.py and related scripts.
#
# WARNING: this DELETES and recreates rvt_env from scratch. Do not `source` it
# just to activate the env; use `conda activate rvt_env` for that.
# Run it as `bash setup_env.sh`; it asks before deleting (pass --yes to skip).
set -euo pipefail

ENV_NAME="rvt_env"
PYTHON_VERSION="3.11"

if [[ "${1:-}" != "--yes" ]]; then
  read -r -p "This deletes and rebuilds the '${ENV_NAME}' conda env. Continue? [y/N] " reply
  [[ "${reply}" =~ ^[Yy]$ ]] || { echo "Aborted."; exit 1; }
fi

conda env remove -n "${ENV_NAME}" -y || true
conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -c conda-forge --strict-channel-priority -y

# Install by env name instead of `conda activate`, which fails in non-interactive shells.
conda install -y -n "${ENV_NAME}" -c conda-forge --strict-channel-priority \
  gdal \
  rasterio \
  xdem \
  libnetcdf \
  netcdf4 \
  geopandas \
  pyproj \
  numpy \
  scipy \
  pillow \
  richdem

PY="$(conda run -n "${ENV_NAME}" which python)"
"${PY}" -m pip install --upgrade pip setuptools wheel
"${PY}" -m pip install \
  rvt-py \
  py3dep \
  pynhd \
  pygeohydro \
  pyvista \
  opencv-python \
  laspy \
  scikit-image \
  mitsuba \
  PySide6

"${PY}" -c "import xdem, rasterio, rvt, pyvista, cv2, laspy, skimage, richdem; print('${ENV_NAME} ready')"

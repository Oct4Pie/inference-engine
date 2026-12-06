#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${IE_PYTHON_BIN:-$PWD/.venv/bin/python}"
build_dir="${IE_BUILD_DIR:-build}"
cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
  "-DPython_EXECUTABLE=$python_bin" \
  "-Dpybind11_DIR=$("$python_bin" -m pybind11 --cmakedir)" "$@"
cmake --build "$build_dir" --parallel "${IE_JOBS:-8}"

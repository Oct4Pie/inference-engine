#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --inexact --locked --python 3.12 --managed-python --no-dev --group build
export PATH="$PWD/.venv/bin:$PATH"
./scripts/download-model.sh
./scripts/build.sh -DIE_TESTS=OFF -DIE_CUDA=OFF
export PYTHONPATH="${IE_BUILD_DIR:-build}:python"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${IE_BLAS_THREADS:-8}"
exec .venv/bin/python -m server "$@"

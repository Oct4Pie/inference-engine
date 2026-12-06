#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --locked --python 3.12 --managed-python
export PATH="$PWD/.venv/bin:$PATH"
./scripts/download-model.sh
.venv/bin/ruff check python tests
.venv/bin/ruff format --check python tests
.venv/bin/mypy python
for script in scripts/*.sh; do bash -n "$script"; done
./scripts/build.sh -DIE_TESTS=ON -DIE_CUDA=OFF -DIE_PYTHON=ON "$@"
ctest --test-dir "${IE_BUILD_DIR:-build}" --output-on-failure --no-tests=error
export PYTHONPATH="${IE_BUILD_DIR:-build}:python"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${IE_BLAS_THREADS:-8}"
export HF_HUB_OFFLINE=1
.venv/bin/pytest -q -s --basetemp "${IE_BUILD_DIR:-build}/pytest-tmp"

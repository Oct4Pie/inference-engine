#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts
export PYTHONPATH="${IE_BUILD_DIR:-build}:python"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${IE_BLAS_THREADS:-8}"
for format in fp32 int8 int4; do
  .venv/bin/python -m bench_native --format "$format" --corpus benchmarks/corpus.txt "$@" \
    | tee "artifacts/native-$format.json"
done

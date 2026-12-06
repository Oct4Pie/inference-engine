#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm --platform linux/arm64 -v "$PWD:/workspace" -w /workspace \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 bash -ec '
    apt-get update -qq
    apt-get install -y -qq cmake g++ git libopenblas-dev python3-dev python3-venv
    python3 -m venv build-cuda-arm64/venv
    build-cuda-arm64/venv/bin/pip install -q pybind11==2.13.6 triton==3.5.1
    cmake -S . -B build-cuda-arm64 -DIE_CUDA=ON -DIE_TESTS=ON -DIE_PYTHON=ON \
      -DPython_EXECUTABLE=/workspace/build-cuda-arm64/venv/bin/python \
      -Dpybind11_DIR="$(build-cuda-arm64/venv/bin/python -m pybind11 --cmakedir)" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
    cmake --build build-cuda-arm64 --parallel 8
    ctest --test-dir build-cuda-arm64 --output-on-failure
    PYTHONPATH=build-cuda-arm64:python CUDA_CACHE_PATH=/workspace/build-cuda-arm64/nvidia-cache \
      TRITON_CACHE_DIR=/workspace/build-cuda-arm64/triton-cache \
      build-cuda-arm64/venv/bin/python -m triton_rms --compile-only artifacts/triton
  '

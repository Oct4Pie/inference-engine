#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-cpu}"
case "$mode" in
  cpu) cuda=OFF; precision=f32 ;;
  cuda) cuda=ON; precision=bf16 ;;
  *) echo "Usage: $0 [cpu|cuda]" >&2; exit 2 ;;
esac
tag=b10488
revision=9d77fa17254e1dee4b9e92504c91611a60b1359f
mkdir -p deps
source_dir="deps/llama.cpp-$tag"
if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
  curl -qfLSs --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/$tag" \
    -o "deps/llama-$tag.tar.gz"
  tar -xzf "deps/llama-$tag.tar.gz" -C deps
fi
uv sync --inexact --locked --python 3.12 --managed-python
export PATH="$PWD/.venv/bin:$PATH"
./scripts/download-model.sh
uv pip install --python .venv/bin/python --target deps/llama-python sentencepiece==0.2.1 protobuf==6.33.5
gguf="models/qwen2.5-0.5b-$precision.gguf"
if [[ ! -s "$gguf" ]]; then
  PYTHONPATH=deps/llama-python HF_HUB_OFFLINE=1 \
    .venv/bin/python "$source_dir/convert_hf_to_gguf.py" models/qwen2.5-0.5b \
    --outtype "$precision" --outfile "$gguf.part"
  mv "$gguf.part" "$gguf"
fi
build_dir="${IE_LLAMA_BUILD_DIR:-build-llama-$mode-$tag}"
cmake -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_NUMBER="${tag#b}" -DLLAMA_BUILD_COMMIT="$revision" \
  -DGGML_CUDA="$cuda" -DGGML_METAL=OFF -DGGML_BLAS=ON -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$build_dir" --target llama-server --parallel "${IE_JOBS:-8}"

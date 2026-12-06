#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-cpu}"
case "$mode" in
  cpu) cuda=OFF; precision=f32 ;;
  cuda) cuda=ON; precision=bf16 ;;
  *) echo "Usage: $0 [cpu|cuda]" >&2; exit 2 ;;
esac
tag=b12977
revision=1579b02545274244eb159d204218d8dfab37baf0
checksum=1c4ba891dd2411e1f09cf1b3c914439a272a0aaffd13f7314a1e1aea1b1e2f8d
mkdir -p deps
source_dir="deps/llama.cpp-$tag"
if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
  archive="deps/llama-$tag.tar.gz"
  if command -v sha256sum >/dev/null; then
    hash=(sha256sum)
  else
    hash=(shasum -a 256)
  fi
  verify_archive() {
    local measured
    measured=$("${hash[@]}" "$1") || return
    [[ "${measured%% *}" == "$checksum" ]]
  }
  if [[ ! -f "$archive" ]] || ! verify_archive "$archive"; then
    temporary=$(mktemp "$archive.XXXXXX")
    trap 'rm -f "$temporary"' EXIT
    curl -qfLSs --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/$tag" \
      -o "$temporary"
    verify_archive "$temporary" || { echo "llama.cpp archive checksum mismatch" >&2; exit 1; }
    mv "$temporary" "$archive"
    trap - EXIT
  fi
  tar -xzf "$archive" -C deps
fi
uv sync --inexact --locked --python 3.12 --managed-python
export PATH="$PWD/.venv/bin:$PATH"
./scripts/download-model.sh
uv pip install --python .venv/bin/python --target deps/llama-python sentencepiece==0.2.1 protobuf==6.33.5
gguf="models/qwen2.5-0.5b-$tag-$precision.gguf"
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

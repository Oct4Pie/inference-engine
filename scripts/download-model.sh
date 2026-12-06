#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=060db6499f32faf8b98477b0a26969ef7d8b9987
destination=models/qwen2.5-0.5b
mkdir -p "$destination"
for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  if [[ ! -s "$destination/$file" ]]; then
    curl -q --fail --location --retry 3 --silent --show-error \
      "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/$revision/$file" \
      -o "$destination/$file.part"
    mv "$destination/$file.part" "$destination/$file"
  fi
done

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=060db6499f32faf8b98477b0a26969ef7d8b9987
destination=models/qwen2.5-0.5b
mkdir -p "$destination"
if command -v sha256sum >/dev/null; then
  hash=(sha256sum)
else
  hash=(shasum -a 256)
fi
check_file() {
  local stated
  stated=$("${hash[@]}" "$2")
  [[ "${stated%% *}" == "$1" ]]
}
temporary=
trap '[[ -z "$temporary" ]] || rm -f "$temporary"' EXIT
while read -r checksum file; do
  if [[ -f "$destination/$file" ]] && check_file "$checksum" "$destination/$file"; then
    continue
  fi
  temporary=$(mktemp "$destination/.$file.XXXXXX")
  curl -q --fail --location --retry 3 --silent --show-error \
    "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/$revision/$file" \
    -o "$temporary"
  if ! check_file "$checksum" "$temporary"; then
    echo "Checksum mismatch for $file" >&2
    exit 1
  fi
  mv "$temporary" "$destination/$file"
  temporary=
done < scripts/model-sha256.txt

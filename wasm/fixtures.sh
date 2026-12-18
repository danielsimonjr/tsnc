#!/usr/bin/env bash
# Fetch only the SDK bundles needed for the compatibility tests.
set -euo pipefail
cd "$(dirname "$0")/.."
for file in tests/data/test{1,2}.tsnc; do
  hash=$(git show "HEAD:$file" | sed -n 's/^oid sha256://p')
  [[ $hash =~ ^[a-f0-9]{64}$ ]]
  if echo "$hash  $file" | sha256sum -c --status; then continue; fi
  git show "HEAD:$file" | cmp - "$file"
  temp=$(mktemp)
  trap 'rm -f "$temp"' EXIT
  curl -fsSL --retry 3 "https://media.githubusercontent.com/media/intel/tsnc/36d994ae983f498a7c32dc63e65a80ea7866103b/$file" -o "$temp"
  echo "$hash  $temp" | sha256sum -c -
  mv "$temp" "$file"
done

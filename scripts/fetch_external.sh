#!/usr/bin/env bash
# Clone third-party code at the exact commits used (see code/external/SOURCES.txt).
set -euo pipefail
cd "$(dirname "$0")/../code/external"
while read -r url commit _; do
  [ -z "$url" ] && continue
  name=$(basename "$url" .git)
  [ -d "$name/.git" ] || git clone -q "$url" "$name"
  git -C "$name" fetch -q --depth 1 origin "$commit" 2>/dev/null || git -C "$name" fetch -q origin
  git -C "$name" checkout -q "$commit"
  echo "$name @ $(git -C "$name" rev-parse --short HEAD)"
done < SOURCES.txt

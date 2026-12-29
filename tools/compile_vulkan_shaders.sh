#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:-$ROOT/AstraTTS.Vulkan/Shaders/src}"
OUT="${2:-$ROOT/AstraTTS.Vulkan/Shaders/spv}"
GLSLC="${GLSLC:-glslc}"
if ! command -v "$GLSLC" >/dev/null 2>&1; then
  echo "glslc not found; install Vulkan SDK or set GLSLC" >&2
  exit 1
fi
mkdir -p "$OUT"
shopt -s nullglob
files=("$SRC"/*.comp)
if [ ${#files[@]} -eq 0 ]; then echo "No .comp shaders found in $SRC" >&2; exit 1; fi
for f in "${files[@]}"; do
  name="$(basename "$f" .comp)"
  "$GLSLC" -O -fshader-stage=compute --target-env=vulkan1.2 "$f" -o "$OUT/$name.spv"
  echo "$name -> $OUT/$name.spv"
done

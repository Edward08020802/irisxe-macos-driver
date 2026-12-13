#!/bin/sh
# Build the Metal 3D render smoke test. Output binary "irisxergl". Shares isapatch.h with the compute tool.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(cd "$HERE/../.." && pwd)/build/irisxe_rendertest
mkdir -p "$OUT"
clang -fobjc-arc -O2 -fmodules -mmacosx-version-min=12.0 \
      -I"$HERE/../irisxe_mtltest" \
      -framework Foundation -framework Metal \
      "$HERE/rendertest.m" -o "$OUT/irisxemtl"
echo "built $OUT/irisxemtl"

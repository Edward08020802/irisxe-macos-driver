#!/bin/sh
# Build the framework shakedown test (Core Image + MPS). Output binary must be "irisxemtl" (kext client gate).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(cd "$HERE/../.." && pwd)/build/irisxe_fwtest
mkdir -p "$OUT"
clang -fobjc-arc -O2 -fmodules -mmacosx-version-min=12.0 \
      -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework CoreImage \
      -framework CoreGraphics \
      "$HERE/fwtest.m" -o "$OUT/irisxemtl"
echo "built $OUT/irisxemtl"

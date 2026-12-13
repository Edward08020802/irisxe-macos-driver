#!/bin/sh
# Build the Metal compute smoke test. Output binary is named "irisxemtl" so IrisXeAccel's stage-2 client gate
# (boot-arg irisxe-client=irisxemtl) lets only this process open an IntelAccelerator user client.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(cd "$HERE/../.." && pwd)/build/irisxe_mtltest
mkdir -p "$OUT"
clang -fobjc-arc -O2 -fmodules -mmacosx-version-min=12.0 \
      -framework Foundation -framework Metal \
      "$HERE/mtltest.m" -o "$OUT/irisxemtl"
echo "built $OUT/irisxemtl"

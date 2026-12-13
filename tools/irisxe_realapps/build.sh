#!/bin/sh
# Build the real-engine test (SceneKit / SpriteKit / Vision / Core Image photo / MPSGraph). The binary must be named
# "irisxemtl" (the kext's client gate).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(cd "$HERE/../.." && pwd)/build/irisxe_realapps
mkdir -p "$OUT"
swiftc -O -suppress-warnings "$HERE/realapps.swift" -o "$OUT/irisxemtl"
echo "built $OUT/irisxemtl"

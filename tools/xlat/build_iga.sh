#!/bin/sh
# Build Intel's IGA (ext/igc/visa/iga, with patches/iga/*.patch applied) into build/iga. Only the static library
# build/iga/IGALibrary/libiga_s64.a is built: tools/xlat/build.sh links it. Needs cmake and ninja: set CMAKE / NINJA
# to their paths, or have them on PATH (./install.sh build puts both in build/.venv when they are missing).
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CMAKE=${CMAKE:-cmake}
NINJA=${NINJA:-ninja}
[ -d "$ROOT/ext/igc/visa/iga" ] || { echo "missing ext/igc/visa/iga (see SOURCES.md, or run ./install.sh build)"; exit 1; }
NINJA_PATH=$(command -v "$NINJA") || { echo "ninja not found"; exit 1; }
"$CMAKE" -S "$ROOT/ext/igc/visa/iga" -B "$ROOT/build/iga" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA_PATH" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-I$ROOT/tools/compat" -DCMAKE_CXX_FLAGS="-I$ROOT/tools/compat"
"$NINJA_PATH" -C "$ROOT/build/iga" IGA_SLIB
echo "built $ROOT/build/iga/IGALibrary/libiga_s64.a"

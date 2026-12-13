#!/bin/sh
# Build gen11to12 against our patched IGA (build/iga, see patches/iga/).
# Flags mirror the IGA library build so headers see the same struct layouts.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
IGA=$ROOT/ext/igc/visa/iga
B=$ROOT/build/iga
mkdir -p "$ROOT/build/xlat"
FLAGS="-std=gnu++17 -O2 -g -fno-strict-aliasing -msse4.1 -fpermissive \
  -Wno-unused-function -DLINUX -DGED_external -DIGA_BUILDING_LIB \
  -DIGA_DISABLE_ENCODER_EXCEPTIONS \
  -I$ROOT/tools/compat \
  -I$IGA/IGALibrary -I$IGA/include -I$IGA/../../inc \
  -I$IGA/GEDLibrary/GED_external/build/autogen-intel64 \
  -I$IGA/GEDLibrary/GED_external/Source/common \
  -I$IGA/GEDLibrary/GED_external/Source/ged \
  -I$IGA/GEDLibrary/GED_external/Source"
# command-line tool
c++ $FLAGS "$ROOT/tools/xlat/gen11to12.cpp" "$B/IGALibrary/libiga_s64.a" \
  -o "$ROOT/build/xlat/gen11to12"
echo "built $ROOT/build/xlat/gen11to12"
# library (xlat_gen11_to_gen12), for the compiler-plugin wrapper
c++ $FLAGS -DXLAT_NO_MAIN -dynamiclib -install_name @rpath/libxlat.dylib \
  "$ROOT/tools/xlat/gen11to12.cpp" "$B/IGALibrary/libiga_s64.a" \
  -o "$ROOT/build/xlat/libxlat.dylib"
echo "built $ROOT/build/xlat/libxlat.dylib"

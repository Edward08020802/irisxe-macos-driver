#!/bin/sh
# Build build/irisxe_plugin/libMTLIGCCompilerPlugin.dylib — the IrisXe Gen11->Gen12 compiler-plugin wrapper that
# stands in for Apple's libMTLIGCCompilerPlugin.dylib. It forwards every export to Apple's real plugin (dlopen'd
# from IRISXE_PLUGIN_REAL or the system path) and rewrites the compiled kernels in the reply to Gen12 via libxlat.
# libxlat.dylib is copied next to it (the plugin dlopen's it from its own directory). x86_64 only (naked asm thunks).
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$ROOT/build/irisxe_plugin
mkdir -p "$OUT"
[ -f "$ROOT/build/xlat/libxlat.dylib" ] || sh "$ROOT/tools/xlat/build.sh"
cp "$ROOT/build/xlat/libxlat.dylib" "$OUT/libxlat.dylib"
clang++ -std=c++17 -O2 -g -arch x86_64 -dynamiclib -fvisibility=hidden \
  -install_name /System/Library/Extensions/AppleIntelGraphicsShared.bundle/Contents/MacOS/libMTLIGCCompilerPlugin.dylib \
  "$ROOT/tools/irisxe_plugin/plugin.cpp" -o "$OUT/libMTLIGCCompilerPlugin.dylib"
echo "built $OUT/libMTLIGCCompilerPlugin.dylib (+ libxlat.dylib)"
# sanity: we must export exactly Apple's symbol set. Compare counts against the real plugin.
REAL=${IRISXE_PLUGIN_REAL:-/System/Library/Extensions/AppleIntelGraphicsShared.bundle/Contents/MacOS/libMTLIGCCompilerPlugin.dylib}
if [ -f "$REAL" ]; then
  ours=$(nm -gU "$OUT/libMTLIGCCompilerPlugin.dylib" | awk '{print $3}' | grep -c '^_AIRNT\|^_MTLCompiler\|^_Get')
  theirs=$(nm -gU "$REAL" | awk '{print $3}' | grep -c '^_AIRNT\|^_MTLCompiler\|^_Get')
  echo "exports: ours=$ours theirs=$theirs (expect equal)"
fi

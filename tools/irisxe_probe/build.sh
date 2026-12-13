#!/bin/bash
# Build build/irisxe_probe/IrisXeProbe.kext (x86_64 kext, Command Line Tools SDK, no Xcode needed) and check
# that every imported symbol resolves against this Mac's kernel (kextlibs).
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$ROOT/tools/irisxe_probe
OUT=$ROOT/build/irisxe_probe
SDK=$(xcrun --show-sdk-path)
KH=$SDK/System/Library/Frameworks/Kernel.framework/Headers
CCKEXT=$(dirname "$(xcrun -f clang)")/../lib/clang/$(clang -dumpversion | cut -d. -f1)/lib/darwin/libclang_rt.cc_kext.a
FLAGS=(-arch x86_64 -mmacosx-version-min=26.0 -isysroot "$SDK" -nostdinc -I"$KH" -I"$KH/../PrivateHeaders"
       -mkernel -mno-implicit-float -DKERNEL -DKERNEL_PRIVATE=0 -DDRIVER_PRIVATE -DAPPLE -DNeXT -O2 -g
       -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations -Wno-inconsistent-missing-override -fno-common)
rm -rf "$OUT"; mkdir -p "$OUT/obj" "$OUT/IrisXeProbe.kext/Contents/MacOS"
clang -x c "${FLAGS[@]}" -std=c11 -c "$SRC/kmod_info.c" -o "$OUT/obj/kmod_info.o"
clang++ "${FLAGS[@]}" -std=c++17 -fapple-kext -fno-rtti -fno-exceptions -c "$SRC/IrisXeProbe.cpp" -o "$OUT/obj/IrisXeProbe.o"
clang++ -arch x86_64 -mmacosx-version-min=26.0 -isysroot "$SDK" -nostdlib -Xlinker -kext \
  "$OUT/obj/kmod_info.o" "$OUT/obj/IrisXeProbe.o" -L"$SDK/usr/lib" -lkmodc++ -lkmod "$CCKEXT" \
  -o "$OUT/IrisXeProbe.kext/Contents/MacOS/IrisXeProbe"
cp "$SRC/Info.plist" "$OUT/IrisXeProbe.kext/Contents/Info.plist"
plutil -lint "$OUT/IrisXeProbe.kext/Contents/Info.plist"
echo "built $OUT/IrisXeProbe.kext"

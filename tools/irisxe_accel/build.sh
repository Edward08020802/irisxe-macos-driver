#!/bin/bash
# Build build/irisxe_accel/IrisXeAccel.kext (Lilu plugin, x86_64, Command Line Tools SDK) against the Lilu 1.7.2
# headers in ext/lilu (same version as the Lilu.kext in OpenCore), then check every imported symbol against this
# Mac's kernel + the Lilu.kext binary that OpenCore injects.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$ROOT/tools/irisxe_accel
OUT=$ROOT/build/irisxe_accel
LILU=$ROOT/ext/lilu/Lilu
SDK=$(xcrun --show-sdk-path)
KH=$SDK/System/Library/Frameworks/Kernel.framework/Headers
CCKEXT=$(dirname "$(xcrun -f clang)")/../lib/clang/$(clang -dumpversion | cut -d. -f1)/lib/darwin/libclang_rt.cc_kext.a
FLAGS=(-arch x86_64 -mmacosx-version-min=26.0 -isysroot "$SDK" -nostdinc -I"$KH" -I"$LILU"
       -mkernel -mno-implicit-float -DKERNEL -DKERNEL_PRIVATE=0 -DDRIVER_PRIVATE -DAPPLE -DNeXT -O2 -g
       -DPRODUCT_NAME=IrisXeAccel -DMODULE_VERSION=1.0.0 -D__ACIDANTHERA_MAC_SDK -fvisibility=hidden
       -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations -Wno-inconsistent-missing-override
       -Wno-missing-field-initializers -Wno-sign-conversion -Wno-shadow -fno-common)
CXX=(-std=c++17 -fapple-kext -fno-rtti -fno-exceptions -fno-cxx-modules)
rm -rf "$OUT"; mkdir -p "$OUT/obj" "$OUT/IrisXeAccel.kext/Contents/MacOS"
clang -x c "${FLAGS[@]}" -std=c11 -c "$SRC/kmod_info.c" -o "$OUT/obj/kmod_info.o"
clang++ "${FLAGS[@]}" "${CXX[@]}" -c "$LILU/Library/plugin_start.cpp" -o "$OUT/obj/plugin_start.o"
clang++ "${FLAGS[@]}" "${CXX[@]}" -c "$SRC/IrisXeAccel.cpp" -o "$OUT/obj/IrisXeAccel.o"
clang++ -arch x86_64 -mmacosx-version-min=26.0 -isysroot "$SDK" -nostdlib -Xlinker -kext \
  "$OUT/obj/kmod_info.o" "$OUT/obj/plugin_start.o" "$OUT/obj/IrisXeAccel.o" -L"$SDK/usr/lib" -lkmodc++ -lkmod "$CCKEXT" \
  -o "$OUT/IrisXeAccel.kext/Contents/MacOS/IrisXeAccel" 2>&1 | grep -v 'was built for newer' || true
cp "$SRC/Info.plist" "$OUT/IrisXeAccel.kext/Contents/Info.plist"
plutil -lint "$OUT/IrisXeAccel.kext/Contents/Info.plist" > /dev/null
echo "built $OUT/IrisXeAccel.kext"

# import check: kernel exports + Lilu exports (+ IOPCIFamily is not used)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
LILUKEXT=${LILUKEXT:-/Volumes/OPENCORE/EFI/OC/Kexts/Lilu.kext/Contents/MacOS/Lilu}
nm -arch x86_64 -gU /System/Library/Kernels/kernel | awk '{print $3}' > "$TMP/have"
[ -f "$LILUKEXT" ] && nm -gU "$LILUKEXT" | awk '{print $3}' >> "$TMP/have" || echo "warning: $LILUKEXT missing, Lilu symbols unchecked"
sort -u "$TMP/have" -o "$TMP/have"
nm -u "$OUT/IrisXeAccel.kext/Contents/MacOS/IrisXeAccel" | sort -u > "$TMP/need"
# without a Lilu.kext binary, leave Lilu's own symbols (KernelPatcher::, LiluAPI::, _lilu*) out of the check
[ -f "$LILUKEXT" ] || { grep -v -E '^(__ZN13KernelPatcher|__ZNK13KernelPatcher|__ZN7LiluAPI|_lilu)' "$TMP/need" > "$TMP/need2" || true; mv "$TMP/need2" "$TMP/need"; }
missing=$(comm -23 "$TMP/need" "$TMP/have")
if [ -n "$missing" ]; then echo "UNRESOLVED imports:"; echo "$missing" | c++filt; exit 1; fi
echo "imports: $(wc -l < "$TMP/need" | tr -d ' ') symbols, all resolved (kernel$([ -f "$LILUKEXT" ] && echo " + Lilu"))"

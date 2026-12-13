#!/bin/bash
# Build Mesa's gentool (src/intel/compiler/gen) standalone on macOS.
# gentool disassembles Intel EU binaries and runs Mesa's gen_validate, an
# independent check of the hardware rules for our Gen12 (TGL) output.
# Needs Python >= 3.10 with mako for Mesa's generators (.venv312).
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
M=$ROOT/ext/mesa
G=$ROOT/build/mesa-gen
OUT=$ROOT/build/gentool
P=$ROOT/.venv312/bin/python
mkdir -p "$G/gen" "$G/dev" "$G/intel" "$OUT/obj"
# generated dev headers are included as both dev/... and intel/dev/...
ln -sfn ../dev "$G/intel/dev"

GD=$M/src/intel/compiler/gen
$P "$GD/gen_opcodes_gen.py" --public-header "$G/gen/gen_opcodes.h" \
  --private-header "$G/gen/gen_opcodes_private.h" --code "$G/gen/gen_opcodes.cpp"
$P "$GD/gen_inst_info.py" --json="$GD/pre_xe.json" --json="$GD/xe.json" \
  --output-dir="$G/gen" --cpp
$P "$M/src/intel/dev/gen_wa_helpers.py" "$M/src/intel/dev/mesa_defs.json" \
  "$G/dev/intel_wa.h" "$G/dev/intel_wa.c"
$P "$M/src/intel/dev/intel_device_info_gen_h.py" "$G/dev/intel_device_info_gen.h"

INC=(-I"$M/include" -I"$M/src" -I"$M/src/intel" -I"$M/src/intel/compiler"
     -I"$GD" -I"$G" -I"$G/gen" -I"$G/dev" -I"$M/src/gallium/include"
     -I"$ROOT/tools/gentool/compat")
DEF=(-DHAVE_PTHREAD -DHAVE_STRUCT_TIMESPEC -DHAVE_DLFCN_H -DNDEBUG)
# what Mesa's meson would detect for clang (GCC attributes/builtins;
# OPTIMIZE and ADD_OVERFLOW_P/SUB_OVERFLOW_P are GCC-only)
for a in COLD CONST FLATTEN FORMAT MALLOC NORETURN PACKED PURE \
         RETURNS_NONNULL UNUSED WARN_UNUSED_RESULT; do
  DEF+=(-DHAVE_FUNC_ATTRIBUTE_$a)
done
for b in ADD_OVERFLOW BSWAP32 BSWAP64 CLZ CLZLL EXPECT FFS FFSLL POPCOUNT \
         POPCOUNTLL TYPES_COMPATIBLE_P UNREACHABLE; do
  DEF+=(-DHAVE___BUILTIN_$b)
done

SRCS=(
  "$GD/gen_names.c" "$GD/gen_compact.cpp" "$GD/gen_control_flow.cpp"
  "$GD/gen_parse.cpp" "$GD/gen_print.cpp" "$GD/gen_encoding.cpp"
  "$GD/gen_encoding_pre_xe.cpp" "$GD/gen_validate.cpp" "$GD/gentool.cpp"
  "$G/gen/gen_opcodes.cpp"
  "$M/src/intel/dev/intel_device_info.c" "$G/dev/intel_wa.c"
  "$M/src/util/ralloc.c" "$M/src/util/lut.c"
  "$M/src/util/log.c" "$M/src/util/os_misc.c" "$M/src/util/hash_table.c"
  "$M/src/util/simple_mtx.c" "$M/src/util/u_call_once.c" "$M/src/util/u_debug.c"
  "$M/src/util/u_process.c" "$M/src/c11/impl/threads_posix.c" "$M/src/c11/impl/time.c"
  "${EXTRA_SRCS[@]}"
)
for s in "${SRCS[@]}" "$ROOT"/tools/gentool/compat/*.c; do
  [ -f "$s" ] || continue
  o="$OUT/obj/$(basename "$s").o"
  case "$s" in
    *.c) cc -std=gnu11 -O1 -g "${DEF[@]}" "${INC[@]}" -c "$s" -o "$o" ;;
    *) c++ -std=gnu++20 -O1 -g "${DEF[@]}" "${INC[@]}" -c "$s" -o "$o" ;;
  esac
done
c++ -o "$OUT/gentool" "$OUT"/obj/*.o
echo "built $OUT/gentool"

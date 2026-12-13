#!/bin/bash
# Translate both Gen11 corpora, validate the output with Mesa's gentool and print a summary.
#   mtl: 280 compute kernels from Apple's ICL Metal driver (re/kernels/mtl/*.krn)
#   ws:  WindowServer/CoreDisplay VS/PS kernels compiled by Apple's Intel compiler
#        (re/kernels/ws/*.krn, made by tools/airc/build_ws_corpus.sh)
# Expected today: mtl OK 280 FAIL 0, gentool 69 errors (the known ":uv" vector-immediate rule, also
# present in Apple's originals); ws (SkyLight+CoreDisplay+QuartzCore) OK 439 FAIL 0, gentool 12 (same
# ":uv" rule); jmpi left 0; every mutant FAIL.
#   tools/xlat/run_corpus.sh            full run; per corpus writes re/kernels/<c>.gen12, <c>.asm12,
#                                       <c>.validate (mtl: mtl.gen12, mtl.asm12, validate/, xlat.log)
#   tools/xlat/run_corpus.sh --mutants  also run every mutation self-test (all must FAIL)
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
X=$ROOT/build/xlat/gen11to12
G=$ROOT/build/gentool/gentool
K=$ROOT/re/kernels

# corpus <name> <src dir> <out prefix> <validate dir> <log>
corpus() {
  local name=$1 src=$2 pre=$3 val=$4 log=$5
  [ -d "$src" ] || { echo "$name: $src missing (skipped)"; return; }
  mkdir -p "$pre.gen12" "$pre.asm12" "$val"
  rm -f "$pre".gen12/* "$pre".asm12/* "$val"/*.tgl.txt "$log"
  for f in "$src"/*.krn; do
    n=$(basename "$f" .krn)
    # dispatch width from the kernel name where known (ws: *_ps8/16/32, *_vs = SIMD8), as the
    # compiler-plugin wrapper passes it
    simd=()
    case $n in *_ps8) simd=(--simd 8);; *_ps16) simd=(--simd 16);; *_ps32) simd=(--simd 32);; *_vs) simd=(--simd 8);; esac
    "$X" ${simd[@]+"${simd[@]}"} -o "$pre.gen12/$n.bin" --asm12 "$pre.asm12/$n.asm" "$f" >> "$log" 2>&1
  done
  echo "$name translate: OK $(grep -c '^OK  ' "$log") FAIL $(grep -c '^FAIL' "$log")   (details: ${log#$ROOT/})"
  grep '^FAIL' "$log" | sed 's/ in=.*//'
  for f in "$pre".gen12/*.bin; do
    n=$(basename "$f" .bin)
    "$G" disasm -p tgl "$f" > "$val/$n.tgl.txt" 2>&1
  done
  echo "$name gentool:   $(grep -h 'ERROR' "$val"/*.tgl.txt | wc -l | tr -d ' ') errors"
  grep -h 'ERROR' "$val"/*.tgl.txt | sort | uniq -c
  echo "$name jmpi left: $(cat "$pre".asm12/*.asm | grep -c 'jmpi')"
}

corpus mtl "$K/mtl" "$K/mtl" "$K/validate" "$K/xlat.log"
corpus ws "$K/ws" "$K/ws" "$K/ws.validate" "$K/ws.log"

mut() { # mut <kernel file> <VAR=value>
  printf "  %-28s %-30s " "$(basename "$1" .krn | cut -c1-28)" "$2"
  env "$2" "$X" --quiet "$1" | cut -c1-4
}
if [ "${1:-}" = "--mutants" ]; then
  echo "mutation self-tests (each line must say FAIL):"
  for k in 0139987_icb_compute_patch 04d4540_CopyMsaaBufferToImage8Bpp_Unaligned; do
    kf=$K/mtl/$k.krn
    for m in 0 7; do
      mut "$kf" XLAT_TEST_MUTATE=$m
      mut "$kf" XLAT_TEST_MUTATE_GUARD=$m
    done
    for m in inv:0 slot:0 order:0 order:2; do mut "$kf" XLAT_TEST_MUTATE_FUSED=$m; done
    for m in jip:0 join:0 inv:0 imm:0 keep:0; do mut "$kf" XLAT_TEST_MUTATE_CF=$m; done
  done
  # rules added for real VS/PS code (NF retype, pow lowering, unreachable code)
  W=$K/ws
  if [ -d "$W" ]; then
    for m in XLAT_TEST_MUTATE_NF=0 XLAT_TEST_MUTATE_NF=3 XLAT_TEST_MUTATE_POW=0 XLAT_TEST_MUTATE_DCE=5 \
             XLAT_TEST_MUTATE=3; do
      mut "$W/skylight_030_RippleFragment_ps8.krn" $m
    done
    mut "$W/skylight_026_SimpleColorFragment_ps16.krn" XLAT_TEST_MUTATE_NF=1
    mut "$W/skylight_008_UberCompositeVertex_nofc_vs.krn" XLAT_TEST_MUTATE_DCE=0
    mut "$W/skylight_008_UberCompositeVertex_nofc_vs.krn" XLAT_TEST_MUTATE=5
    # temporaries taken from dead bytes; cross-block uniform jmpi predicates
    mut "$W/quartzcore_132_narrow_blur_11_frag_lph_ps32.krn" XLAT_TEST_MUTATE_TEMP=0
    mut "$W/quartzcore_132_narrow_blur_11_frag_lph_ps32.krn" XLAT_TEST_MUTATE_TEMP=5
    mut "$W/quartzcore_062_glass_background_lpf_ps32.krn" XLAT_TEST_MUTATE_UNIF=1
  fi
  mut "$K/mtl/0139987_icb_compute_patch.krn" XLAT_TEST_MUTATE_UNIF=1
fi

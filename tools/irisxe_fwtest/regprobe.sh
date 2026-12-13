#!/bin/sh
# Read the render-engine registers that differ between Apple's Ice Lake setup and what Tiger Lake expects (via the
# kext's MI_STORE_REGISTER_MEM probe, fwtest --regread). Names from Linux i915 intel_gt_regs.h / intel_workarounds.c.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
"$ROOT/build/irisxe_fwtest/irisxemtl" --regread \
  e5f4 b118 b140 b004 b404 e4f4 e48c e18c 7034 b134 7004 e194 \
  b064 b08c 408c 40dc c88c c8dc 2>&1 | grep "REG " | sed 's/^.*REG //' | while read r eq v; do
  case $r in
    0e5f4) n="ICL_HDC_MODE (bit4 HDC_FORCE_NON_COHERENT, ICL-only WA)";;
    0b118) n="L3SQCREG4 (bit6 LQSC_CLEAN_EVICT_DISABLE icl, bit21 FLUSH_COHERENT_LINES)";;
    0b140) n="SCRATCH2 (bit19 COHERENT_PARTIAL_WRITE_MERGE, icl clears)";;
    0b004) n="GARBCNTL (icl bank hash)";;   0b404) n="GLBLINVL (icl bank hash)";;
    0e4f4) n="ROW_CHICKEN2 (bit14 DISABLE_EARLY_READ tgl)";;  0e48c) n="ROW_CHICKEN4";;  0e18c) n="SAMPLER_MODE";;
    07034) n="L3CNTLREG (gen11)";;  0b134) n="L3ALLOC (gen12)";;  07004) n="CACHE_MODE_1";; 0e194) n="?HALF_SLICE_CHICKEN";;
    0b064) n="LNCFCMOCS[34/35] (texture MOCS idx 35 = high half)";; 0b08c) n="LNCFCMOCS[54/55] (buffer idx 55 = high half)";;
    0408c) n="GLOBAL_MOCS[35] (gen12)";; 040dc) n="GLOBAL_MOCS[55] (gen12)";; 0c88c) n="RCS MOCS[35] (gen11)";; 0c8dc) n="RCS MOCS[55] (gen11)";;
    *) n="";;
  esac
  echo "$r = $v  $n"
done

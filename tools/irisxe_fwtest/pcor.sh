#!/bin/sh
# Sweep raw PIPE_CONTROL bits ORed into every stalling PIPE_CONTROL of compute batches (kext sysctls
# debug.irisxe_pcor1 = dw1 bits, debug.irisxe_pcor0 = dw0 bits) against fwtest --cs-dep counter probe.
# Default order goes from harmless to riskier (VF invalidate / depth flush last); a GPU hang wedges until reboot.
# Usage: sh tools/irisxe_fwtest/pcor.sh [dw1:dw0 ...]
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
for p in ${*:-0x1000:0 0x8:0 0x4:0 0x800:0 0x40000:0 0x0:0x400 0x10001000:0x600 0x10:0 0x2001:0 0x101074B9:0x600}; do
    d1=${p%%:*}; d0=${p##*:}
    sysctl -w debug.irisxe_pcor1=$((d1)) debug.irisxe_pcor0=$((d0)) > /dev/null || { echo "cannot set sysctl"; exit 1; }
    r=$(IRISXE_DEP=counter perl -e 'alarm 120; exec @ARGV' "$ROOT/build/irisxe_fwtest/irisxemtl" --cs-dep 2>&1 |
        grep -o "read() bad [0-9]*" | awk '{printf "%s ", $3}')
    echo "dw1|=$d1 dw0|=$d0  read()-bad per round: ${r:-<no result: hang or crash>}"
    [ -n "$r" ] || break
done
sysctl -w debug.irisxe_pcor1=0 debug.irisxe_pcor0=0 > /dev/null

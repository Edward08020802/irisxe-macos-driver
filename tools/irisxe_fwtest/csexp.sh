#!/bin/sh
# Compute-surface experiments (kext sysctl debug.irisxe_csexp, see ccsComputeFix): run fwtest --cs-dep counter probe
# with aux stripped (0), aux kept (1), and on a linear texture, then print the CCSFIX-CS surface lines of each run.
# Usage: sh tools/irisxe_fwtest/csexp.sh [csexp values...]   (default: 0 1)
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LOG=/var/log/IrisXeAccel.log
run() {   # $1 = label, rest = env assignments
    l0=$(wc -l < $LOG); label=$1; shift
    r=$(env "$@" IRISXE_DEP=counter perl -e 'alarm 120; exec @ARGV' "$ROOT/build/irisxe_fwtest/irisxemtl" --cs-dep 2>&1 |
        grep -o "read() bad [0-9]*" | awk '{printf "%s ", $3}')
    echo "== $label  read()-bad per round: $r"
    tail -n +$((l0 + 1)) $LOG | grep "CCSFIX-CS" | sed 's/^[0-9.]* //' | cut -c1-200 | sort -u -t' ' -k4 | head -8
}
for v in ${*:-0 1}; do sysctl -w debug.irisxe_csexp=$v > /dev/null; run "csexp=$v private texture" X=1; done
sysctl -w debug.irisxe_csexp=1 > /dev/null; run "linear texture (csexp=1)" IRISXE_TEX=linear
sysctl -w debug.irisxe_csexp=0 > /dev/null

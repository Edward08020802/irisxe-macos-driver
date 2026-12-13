#!/bin/sh
# Sweep the kext's Gen12 PIPE_CONTROL experiments (sysctl debug.irisxe_pcexp, see IrisXeAccel.cpp gPcExp) against
# fwtest --cs-dep (compute write -> sample -> read in one command buffer). One line per setting: bad pixels per round.
# Usage: sh tools/irisxe_fwtest/pcexp.sh [values...]   (default: each single bit, then all)
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
for v in ${*:-0 2048 4096 8192}; do
    sysctl -w debug.irisxe_pcexp=$v > /dev/null || { echo "cannot set debug.irisxe_pcexp"; exit 1; }
    r=$(perl -e 'alarm 120; exec @ARGV' "$ROOT/build/irisxe_fwtest/irisxemtl" --cs-dep 2>&1 | grep -o "sampled bad [0-9]*" | awk '{printf "%s ", $3}')
    echo "pcexp=$v  sampled-bad per round: $r"
done
sysctl -w debug.irisxe_pcexp=0 > /dev/null

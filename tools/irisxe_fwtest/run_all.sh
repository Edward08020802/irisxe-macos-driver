#!/bin/sh
# Run every framework shakedown mode in its own process, stopping at the first GPU hang (a hung process blocks in the
# kernel and ignores signals, so each run is watched rather than waited on). Per mode: the test output, and the new
# kernel-trail lines minus idle MMIO snapshots. Results in build/irisxe_fwtest/results/.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BIN=$ROOT/build/irisxe_fwtest/irisxemtl
OUT=$ROOT/build/irisxe_fwtest/results
LOG=/var/log/IrisXeAccel.log
mkdir -p "$OUT"
MODES=${*:-"--cs-dep --rt-dep --cs --mps-conv --mps-blur --mps-scale --mps-gemm --ci --ci-tex --blit"}
for m in $MODES; do
    n=${m#--}
    l0=$(wc -l < $LOG)
    "$BIN" $m > "$OUT/$n.txt" 2>&1 &
    pid=$!
    t=0
    while kill -0 $pid 2>/dev/null && [ $t -lt 90 ]; do sleep 1; t=$((t + 1)); done
    tail -n +$((l0 + 1)) $LOG | grep -v "MMIO HEAD=0 TAIL=0" | grep -v " CSB \|   H  \|   -> " > "$OUT/$n.kernel.txt"
    unk=$(grep -c "unknown" "$OUT/$n.kernel.txt")
    if kill -0 $pid 2>/dev/null; then
        echo "$m HANG (still running after ${t}s; unknown PS=$unk) -- reboot needed; later modes not run"
        exit 1
    fi
    wait $pid
    echo "$m rc=$? (${t}s, unknown PS=$unk) $(tail -1 "$OUT/$n.txt" | cut -c1-120)"
done

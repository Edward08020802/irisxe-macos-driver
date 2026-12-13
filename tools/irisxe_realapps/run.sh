#!/bin/sh
# Run every real-engine mode in its own process, watched (a GPU hang blocks the process in the kernel), with the
# compiler-plugin log captured (refused kernels = "HEX" lines, translation failures). Per mode: <mode>.txt (test
# output) and <mode>.kernel.txt (new kext trail lines). Results in build/irisxe_realapps/results/.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BIN=$ROOT/build/irisxe_realapps/irisxemtl
OUT=$ROOT/build/irisxe_realapps/results
LOG=/var/log/IrisXeAccel.log
mkdir -p "$OUT"
: > "$OUT/plugin.txt"
# line-by-line + fsync (synclog.py): a plain redirect is block-buffered and a machine freeze lost all of it
# IRISXE_NOLOGSTREAM=1: no unified-log stream at all (2026-10-31: every machine freeze so far had a `log stream`
# running -- two hit the moment one started, with no GPU work -- and none of the freeze-free tests had one).
LP=
if [ -z "$IRISXE_NOLOGSTREAM" ]; then
    /usr/bin/log stream --style compact --predicate 'eventMessage CONTAINS "irisxe-plugin"' 2>&1 | python3 -u "$HERE/synclog.py" "$OUT/plugin.txt" &
    LP=$!
    sleep 2
fi
MODES=${*:-"--mpsgraph --spritekit --scenekit --ciphoto --vision"}
for m in $MODES; do
    n=${m#--}
    l0=$(wc -l < $LOG)
    h0=$(sysctl -n debug.irisxe_stolenhits 2>/dev/null || echo 0)
    "$BIN" $m > "$OUT/$n.txt" 2>&1 &
    pid=$!
    t=0
    while kill -0 $pid 2>/dev/null && [ $t -lt 120 ]; do sleep 1; t=$((t + 1)); done
    tail -n +$((l0 + 1)) $LOG | grep -v "MMIO HEAD=0 TAIL=0" | grep -v " CSB \|   H  \|   -> " > "$OUT/$n.kernel.txt"
    if kill -0 $pid 2>/dev/null; then
        echo "$m HANG (still running after ${t}s) -- reboot needed; later modes not run"
        pkill -f "synclog.py $OUT/plugin.txt"; pkill -f "log stream --style compact --predicate eventMessage CONTAINS"; [ -n "$LP" ] && kill $LP
        exit 1
    fi
    wait $pid
    rc=$?
    echo "$m rc=$rc (${t}s) stolen-memory accesses refused: $(( $(sysctl -n debug.irisxe_stolenhits 2>/dev/null || echo 0) - h0 )) $(tail -1 "$OUT/$n.txt" | cut -c1-120)"
done
sleep 1
pkill -f "synclog.py $OUT/plugin.txt"; pkill -f "log stream --style compact --predicate eventMessage CONTAINS"; [ -n "$LP" ] && kill $LP
echo "plugin: $(grep -c HEX "$OUT/plugin.txt") refused-kernel HEX lines, $(grep -ci 'fail' "$OUT/plugin.txt") fail lines"

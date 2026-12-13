#!/bin/sh
# Loop every framework and render test to catch the rare one-off failures (the --msaa miss, the cbnowait round 5).
# Usage: stress.sh [iterations]  (default 20); STRESS_ONLY="name ..." runs only those (e.g. "r-stencil r-mips").
# Every test picks a new random seed per run (printed first in its output; IRISXE_SEED=<n> replays it). Each run is watched like run_all.sh: a GPU hang stops the loop (reboot
# needed). A failing run keeps its output and kernel-trail slice in build/irisxe_fwtest/results-stress/; passing runs
# keep only a line in summary.txt.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
FW=$ROOT/build/irisxe_fwtest/irisxemtl
RT=$ROOT/build/irisxe_rendertest/irisxemtl
OUT=$ROOT/build/irisxe_fwtest/results-stress
LOG=/var/log/IrisXeAccel.log
N=${1:-20}
mkdir -p "$OUT"
SUM=$OUT/summary.txt
S0=$(($(wc -l < "$SUM" 2>/dev/null || echo 0) + 1))   # this run's first summary line (counts below are per run)
echo "=== stress start $(date '+%F %T') iterations=$N kext=$(md5 -q /Volumes/IRISXE/EFI/OC/Kexts/IrisXeAccel.kext/Contents/MacOS/IrisXeAccel | cut -c1-8)" >> "$SUM"

# name|env|binary|args
RUNS="cs-dep||$FW|--cs-dep
cs-dep-cbnowait|IRISXE_DEP=cbnowait|$FW|--cs-dep
rt-dep||$FW|--rt-dep
cs||$FW|--cs
mps-conv||$FW|--mps-conv
mps-blur||$FW|--mps-blur
mps-scale||$FW|--mps-scale
mps-gemm||$FW|--mps-gemm
ci||$FW|--ci
ci-tex||$FW|--ci-tex
blit||$FW|--blit
r-default||$RT|
r-full||$RT|--full
r-blend||$RT|--blend
r-formats||$RT|--formats
r-sizes||$RT|--sizes
r-mips||$RT|--mips
r-stencil||$RT|--stencil
r-msaa||$RT|--msaa"

fails=0
i=1
while [ $i -le $N ]; do
    echo "$RUNS" | while IFS='|' read -r name envs bin args; do
        [ -n "$STRESS_ONLY" ] && ! echo " $STRESS_ONLY " | grep -q " $name " && continue
        l0=$(wc -l < $LOG)
        tmp=$OUT/.cur.txt
        env $envs "$bin" $args > "$tmp" 2>&1 &
        pid=$!
        t=0
        while kill -0 $pid 2>/dev/null && [ $t -lt 90 ]; do sleep 1; t=$((t + 1)); done
        if kill -0 $pid 2>/dev/null; then
            d=$OUT/$i-$name-HANG; mkdir -p "$d"; cp "$tmp" "$d/out.txt"
            tail -n +$((l0 + 1)) $LOG > "$d/kernel.txt"
            echo "iter $i $name HANG after ${t}s -- reboot needed" | tee -a "$SUM"
            exit 9
        fi
        wait $pid; rc=$?
        if [ $rc -ne 0 ] || grep -q "FAIL\|MISMATCH\|[1-9] check failures" "$tmp"; then
            d=$OUT/$i-$name-rc$rc; mkdir -p "$d"; cp "$tmp" "$d/out.txt"
            tail -n +$((l0 + 1)) $LOG > "$d/kernel.txt"
            echo "iter $i $name FAIL rc=$rc (${t}s) $(grep -m1 "FAIL\|MISMATCH\|bad [1-9]\| no$" "$tmp" | cut -c1-140)" | tee -a "$SUM"
        else
            echo "iter $i $name ok (${t}s)" >> "$SUM"
        fi
    done
    [ $? -eq 9 ] && exit 1
    echo "iter $i done $(date '+%T'): $(tail -n +$S0 "$SUM" | grep -c "^iter $i .*FAIL") fails" | tee -a "$SUM"
    i=$((i + 1))
done
echo "=== stress end $(date '+%F %T'): $(tail -n +$S0 "$SUM" | grep -c "FAIL") fail lines this run" | tee -a "$SUM"

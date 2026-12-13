#!/bin/sh
# Bisect a machine freeze in a real-app mode with failpoints (kext 2026-10-31). Usage:
#   failpoint.sh clients N [mode]   -- refuse + SIGKILL the app at its Nth GPU client (CLIENT # counted from this run)
#   failpoint.sh submits N [mode]   -- SIGKILL the app N GPU submits after it starts
#   failpoint.sh time S [mode]      -- kill -9 the app S seconds after it starts (no kext support needed)
#   failpoint.sh blits N [mode]     -- SIGKILL the app right after its Nth blitter (E2) submit (that blit runs)
#   failpoint.sh net N [mode]       -- SIGKILL at the first render submit holding >= N batches (Vision's network ~15)
#   failpoint.sh netskip N [mode]   -- same, and that submit's batches become MI_BATCH_BUFFER_END
#   failpoint.sh skip N [mode]      -- like submits, but the render batches of submit N (and any later ones until the
#                                      failpoint is cleared) become MI_BATCH_BUFFER_END, so they never run
# mode defaults to --vision. Prints KILLED-AT-FAILPOINT (freeze lies after the point) or COMPLETED; a freeze means it
# lies before. Everything (unified log, vm_stat, kext trail tail) goes to hang-vision-freeze/cap-<time>/ via freezecap.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
kind=$1; n=$2; mode=${3:---vision}
L=/var/log/IrisXeAccel.log
MARK=$ROOT/build/irisxe_realapps/failpoint-time.mark; rm -f "$MARK"
sysctl -w debug.irisxe_failclients=0 debug.irisxe_failsubmits=0 debug.irisxe_failfired=0 debug.irisxe_failstate=0 debug.irisxe_failskip=0 debug.irisxe_failengine=255 debug.irisxe_failbigq=0 >/dev/null 2>&1
case $kind in
  clients) c0=$(sysctl -n debug.irisxe_allowed); sysctl -w debug.irisxe_failclients=$((c0 + n)) >/dev/null
           echo "failpoint: client index $((c0 + n)) (this run's client $n)";;
  net|netskip) [ $kind = netskip ] && sysctl -w debug.irisxe_failskip=1 >/dev/null
           sysctl -w debug.irisxe_failbigq=$n >/dev/null; echo "failpoint: first submit with >= $n batches ($kind)";;
  blits)   sysctl -w debug.irisxe_failengine=2 >/dev/null
           s0=$(sysctl -n debug.irisxe_engsubmits); sysctl -w debug.irisxe_failsubmits=$((s0 + n)) >/dev/null
           echo "failpoint: blitter submit $((s0 + n)) (this run's blit $n)";;
  skip)    sysctl -w debug.irisxe_failskip=1 >/dev/null
           s0=$(sysctl -n debug.irisxe_submits); sysctl -w debug.irisxe_failsubmits=$((s0 + n)) >/dev/null
           echo "failpoint: submit $((s0 + n)) (this run's submit $n), its batches SKIPPED";;
  submits) s0=$(sysctl -n debug.irisxe_submits); sysctl -w debug.irisxe_failsubmits=$((s0 + n)) >/dev/null
           echo "failpoint: submit $((s0 + n)) (this run's submit $n)";;
  time)    echo "failpoint: kill after ${n}s"
           ( p=; for i in $(seq 1 100); do p=$(pgrep -x irisxemtl) && break; sleep 0.2; done
             [ -n "$p" ] && { sleep "$n"; kill -9 $p 2>/dev/null && echo "time failpoint: killed pid $p" > "$MARK"; }; ) &;;
  *) echo "usage: failpoint.sh clients|submits|blits|net|netskip|skip|time N [mode]"; exit 64;;
esac
l0=$(wc -l < $L)
sh "$HERE/freezecap.sh" "$mode"
fired=$(sysctl -n debug.irisxe_failfired 2>/dev/null || echo 0)
sysctl -w debug.irisxe_failclients=0 debug.irisxe_failsubmits=0 debug.irisxe_failskip=0 debug.irisxe_failengine=255 debug.irisxe_failbigq=0 >/dev/null 2>&1
tail -n +$((l0 + 1)) $L | grep "FAILPOINT"
[ -s "$MARK" ] && cat "$MARK"
if [ "$fired" != 0 ] || [ -s "$MARK" ]; then echo "RESULT: KILLED-AT-FAILPOINT ($kind $n) -- no freeze before it"; else echo "RESULT: COMPLETED without reaching the failpoint"; fi
rm -f "$MARK"

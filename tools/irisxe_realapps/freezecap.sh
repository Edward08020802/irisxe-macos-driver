#!/bin/sh
# Run one real-app mode (default --vision) with everything that might explain a silent machine freeze written to disk
# line by line (synclog.py fsyncs each line): the app's and MTLCompilerService's unified log (debug level), all kernel
# messages, and vm_stat every second (memory pressure). Output: build/irisxe_realapps/hang-vision-freeze/cap-<time>/.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
C=$ROOT/build/irisxe_realapps/hang-vision-freeze/cap-$(date +%H%M)
mkdir -p "$C"
/usr/bin/log stream --level debug --style compact --predicate 'process == "irisxemtl" OR process == "MTLCompilerService" OR process == "kernel"' 2>&1 | python3 -u "$HERE/synclog.py" "$C/log.txt" &
vm_stat 1 2>&1 | python3 -u "$HERE/synclog.py" "$C/vmstat.txt" &
sleep 3
sysctl -w debug.irisxe_tracebatch=1 > /dev/null
sh "$HERE/run.sh" ${*:-"--vision"} 2>&1 | python3 -u "$HERE/synclog.py" "$C/run.txt"
sleep 2
pkill -f "synclog.py $C/"
echo "capture in $C"

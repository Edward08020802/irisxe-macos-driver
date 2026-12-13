#!/bin/bash
# Collect the results of an IrisXeAccel test boot into re/accel/<timestamp>/ and print a summary.
#   tools/irisxe_accel/check.sh
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$ROOT/re/accel/$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"
sysctl -n kern.bootargs > "$OUT/bootargs.txt"
kextstat 2>/dev/null | grep -i -E 'lilu|irisxe|ICLGraphics|IOAcceleratorFamily2|IOGPU|itlwm' > "$OUT/kexts.txt"
ioreg -r -n IGPU -l -w0 > "$OUT/ioreg-igpu.txt" 2>&1
ioreg -r -c IntelAccelerator -l -w0 > "$OUT/ioreg-accel.txt" 2>&1
ioreg -r -n IGPU -a -l > "$OUT/ioreg-igpu.plist" 2>/dev/null
/usr/bin/log show --last boot --style compact --predicate 'eventMessage CONTAINS "[IGPU]" OR eventMessage CONTAINS "IrisXeAccel" OR eventMessage CONTAINS "IntelAccelerator" OR sender == "AppleIntelICLGraphics"' > "$OUT/log-igpu.txt" 2>&1
/usr/bin/log show --last boot --style compact --predicate 'process == "WindowServer" AND (eventMessage CONTAINS[c] "accel" OR eventMessage CONTAINS[c] "metal")' > "$OUT/log-windowserver.txt" 2>&1
# the test boot is usually the PREVIOUS boot (it resets): take IrisXeAccel lines from the last 3 hours
/usr/bin/log show --last 3h --style compact --predicate 'eventMessage CONTAINS "IrisXeAccel"' > "$OUT/log-irisxeaccel-3h.txt" 2>&1
ls -lt /Volumes/IRISXE /Volumes/OPENCORE 2>/dev/null | grep -i -E 'panic|opencore-' | head > "$OUT/esp-files.txt"
ls -t /Library/Logs/DiagnosticReports 2>/dev/null | head -10 > "$OUT/diag.txt"
echo "== boot-args: $(cat "$OUT/bootargs.txt")"
echo "== kexts:"; sed 's/^ *[0-9]* *[0-9]* *0x[0-9a-f]* *0x[0-9a-f]* *0x[0-9a-f]* *//' "$OUT/kexts.txt"
echo "== IrisXeAccel status:"; python3 - "$OUT/ioreg-igpu.plist" <<'PY'
import plistlib, sys
try:
    e = plistlib.load(open(sys.argv[1], "rb"))
except Exception as x:
    print("  (no IGPU plist)", x); sys.exit()
s = e[0].get("IrisXeAccel") if e else None
if not s: print("  no IrisXeAccel property (plugin not loaded or start never reached)"); sys.exit()
for k, v in s.items():
    if isinstance(v, dict):
        print("  %s:" % k)
        for kk, vv in v.items(): print("    %-16s %s" % (kk, vv))
    else:
        print("  %-20s %s" % (k, v))
print("  device-id property:", e[0].get("device-id", b"").hex())
PY
echo "== accelerator in registry: $(grep -c 'class IntelAccelerator' "$OUT/ioreg-accel.txt")"
echo "== [IGPU]/IrisXeAccel log lines: $(grep -c . "$OUT/log-igpu.txt")   (first 40 below, all in ${OUT#$ROOT/}/log-igpu.txt)"
grep -v '^Timestamp' "$OUT/log-igpu.txt" | head -40
echo "== IrisXeAccel trail, last 3 h (last 30 lines; full: ${OUT#$ROOT/}/log-irisxeaccel-3h.txt):"
grep -v '^Timestamp' "$OUT/log-irisxeaccel-3h.txt" | tail -30
echo "== panic/diagnostic files:"; cat "$OUT/esp-files.txt" "$OUT/diag.txt" | head -12

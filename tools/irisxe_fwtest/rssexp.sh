#!/bin/sh
# Surface-state bit experiments for the Y-tiled compute write -> sampler read bug (kext 134d0ec4+:
# debug.irisxe_rssdump / rssdw / rssor / rssclr). Usage: rssexp.sh [dw:or:clr ...]
# Default: dump the 2D compute RSS, then try RENDER_SURFACE_STATE dw0 bit9 (Sampler L2 Bypass Mode Disable) and
# bit8 (Render Cache Read Write Mode) set and cleared.
cd "$(dirname "$0")/../.." || exit 1
T=build/irisxe_fwtest/irisxemtl
k() { sysctl -w "$1=$2" >/dev/null; }
k debug.irisxe_rssdump 4; k debug.irisxe_rssor 0; k debug.irisxe_rssclr 0
echo "---- baseline (+ RSS dump)"
IRISXE_ROUNDS=2 IRISXE_DEP=none $T --cs-dep 2>&1 | grep -E 'round [0-9] k=' | sed 's/.*round/round/'
grep RSS2D /private/var/log/IrisXeAccel.log | tail -4 | cut -d' ' -f2-
EXPS=${*:-"0:0x200:0 0:0:0x200 0:0x100:0 0:0:0x100"}
for e in $EXPS; do
  dw=${e%%:*}; r=${e#*:}; or=${r%%:*}; clr=${r#*:}
  k debug.irisxe_rssdw $dw; k debug.irisxe_rssor $((or)); k debug.irisxe_rssclr $((clr)); k debug.irisxe_rsslog 2
  echo "---- dw$dw |= $or &= ~$clr"
  IRISXE_ROUNDS=2 IRISXE_DEP=none $T --cs-dep 2>&1 | grep -E 'round [0-9] k=' | sed 's/.*round/round/'
  grep RSSEXP /private/var/log/IrisXeAccel.log | tail -2 | cut -d' ' -f2-
done
k debug.irisxe_rssor 0; k debug.irisxe_rssclr 0

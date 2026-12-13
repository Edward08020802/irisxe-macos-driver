#!/bin/sh
# Gen12 MOCS test (kext with debug.irisxe_mmiord/mmiowr/mocs). Apple's ICL driver programs its MOCS table into the
# Gen11 per-engine registers (0xc800, absent on Gen12) and leaves Gen12 GLOBAL_MOCS (0x4000) at 0. This reads the
# tables over MMIO (forcewake) and from a batch (SRM), runs --cs-dep as is, programs Apple's tables into the Gen12
# locations, reads them back, reruns --cs-dep, then checks after 10 s idle (RC6) whether the values survive.
cd "$(dirname "$0")/../.." || exit 1
T=build/irisxe_fwtest/irisxemtl
R="4000 4004 408c 40dc b020 b064 b08c b118 c800 a278 a188 d84 130044"
echo "---- MMIO before"; $T --mmio $R
echo "---- SRM before"; $T --regread 4000 408c b064 2>&1 | grep REG
echo "---- cs-dep before"; IRISXE_DEP=none $T --cs-dep 2>&1 | grep -E 'round [0-9] k=' | head -3
echo "---- program MOCS+L3CC"; $T --mocs 3
echo "---- MMIO after"; $T --mmio 4000 408c 40dc b064 b08c
echo "---- SRM after"; $T --regread 4000 408c b064 2>&1 | grep REG
echo "---- cs-dep after"; IRISXE_DEP=none $T --cs-dep 2>&1 | grep -E 'round [0-9] k=|MISMATCH|ok' | head -8
sleep 10
echo "---- after 10 s idle"; $T --mmio 4000 408c b064
$T --regread 408c b064 2>&1 | grep REG
grep -E 'MOCS|MMIOWR' /private/var/log/IrisXeAccel.log | tail -5

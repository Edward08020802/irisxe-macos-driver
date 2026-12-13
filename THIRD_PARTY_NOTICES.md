# Third-party notices

This project's own code is under the MIT license (`LICENSE`). The parts below come from, or build on, other
projects and keep those projects' licenses. Full license texts are in `LICENSES/`.

## Intel Graphics Compiler (IGA): MIT

https://github.com/intel/intel-graphics-compiler, Copyright (C) Intel Corporation.
`patches/iga/0001-swsb-wa-1407528679-nomask-producer.patch` changes IGA's SWSB analysis and is under IGC's license.
`tools/xlat/gen11to12.cpp` links against IGA (built from a local checkout, not included).
License: `LICENSES/Intel-IGC-LICENSE.md`.

## Mesa: MIT

https://gitlab.freedesktop.org/mesa/mesa. `tools/gentool/compat/u_printf_length.c` and
`tools/gentool/compat/intel_debug_stub.c` are taken from Mesa (`src/util/u_printf.c`, `src/intel/dev/intel_debug.c`);
`tools/gentool` builds Mesa's Intel EU tools from a local checkout. Field layouts and hardware facts in the
translator follow Mesa's Intel compiler. License: `LICENSES/Mesa-license.rst`.

## Linux i915: MIT

https://github.com/torvalds/linux, `drivers/gpu/drm/i915`, Copyright (c) Intel Corporation. Register addresses,
field layouts and init sequences in `tools/irisxe_probe`, `tools/irisxe_accel` and the decoders come from i915's
headers. License: `LICENSES/Linux-i915-LICENSE.txt`.

## Lilu: BSD-3-Clause

https://github.com/acidanthera/Lilu, Copyright (c) 2016-2018 vit9696. IrisXeAccel.kext is a Lilu plugin and builds
against Lilu's SDK (not included). License: `LICENSES/Lilu-LICENSE.txt`.

## Apple

No Apple code or binaries are included. The kext and the plugin wrapper hook Apple's own components by symbol at
run time on the user's machine. `tools/irisxe_accel/psblobs.h` is a stub; see `README.md`.

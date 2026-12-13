# Upstream sources (ext/)

All are shallow clones; `sparse` lists the directories checked out (cone mode). To recreate:
`git clone --depth 1 --filter=blob:none --sparse <url> ext/<name>`, `git -C ext/<name> fetch --depth 1 origin <commit>`,
`git -C ext/<name> checkout <commit>`, `git -C ext/<name> sparse-checkout add <dirs>`.
Then apply `patches/iga/*.patch` to ext/igc (base commit in patches/iga/BASE_COMMIT).

| dir | url | commit | sparse |
|---|---|---|---|
| ext/igc | https://github.com/intel/intel-graphics-compiler.git | 4d1fff53ee252f32b6738824aa7b268785763bbe | IGC/AdaptorOCL/ocl_igc_shared/executable_format external/llvm inc visa/iga visa/include  |
| ext/lilu | https://github.com/acidanthera/Lilu.git | 0515f40b7f2a096adc85e832a4c6104fbd07f936 |  |
| ext/linux | https://github.com/torvalds/linux.git | 602042bf29f6efde39cfb5fdd9289bf4854bc0c5 | drivers/gpu/drm/i915  |
| ext/mesa | https://gitlab.freedesktop.org/mesa/mesa.git | f7a9510280096eb223cfa954bb87d34ee41e9953 | include src/c11 src/compiler src/intel/common src/intel/compiler src/intel/dev src/intel/genxml src/intel/isl src/nouveau/compiler src/util  |
| ext/whatevergreen | https://github.com/acidanthera/WhateverGreen.git | 093e76fec5655001f38b367dd22459c756ee89fa |  |

Local builds (not backed up; rebuild from the above):
- `build/iga`: cmake/ninja build of ext/igc/visa/iga with CXX flags `-I tools/compat` (Release). `.venv/bin/cmake`.
- `build/xlat/gen11to12`: `tools/xlat/build.sh`.
- `build/gentool/gentool`: `tools/gentool/build.sh` (needs `.venv312` with mako).
- `re/`: extracted Apple binaries (kexts from the kernel collection, dyld shared cache, kernel corpus). Regenerate with
  `tools/kcdump.py`, `tools/dsc_extract`, `tools/oclbin.py`; not copied off this Mac.

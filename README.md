# Iris Xe (Tiger Lake, Gen12) Metal acceleration on macOS

Experimental work to run Apple's Metal stack on Intel Iris Xe graphics (Tiger Lake, Gen12) under macOS Tahoe,
on an OpenCore install. macOS has no Gen12 driver, so instead of writing a Metal driver from scratch this project
reuses Apple's complete Ice Lake (Gen11) graphics stack, which Tahoe still ships, and patches only what differs on
Gen12.

> Unofficial hobby project. Not affiliated with or endorsed by Intel or Apple. It hooks Apple's kernel extensions
> and replaces a system library, which needs SIP off and a writable system volume. It can freeze or panic your Mac.

Developed on a ThinkPad T14 Gen 2i (i5-1135G7, Iris Xe 80 EU, PCI `8086:9A49`), macOS Tahoe 26.7.1 (25G241).

## How it works

| Layer | Apple component (Gen11) | What breaks on Gen12 | This project |
|---|---|---|---|
| Kernel GPU | `AppleIntelICLGraphics.kext` (`IntelAccelerator`) | fuse registers (SKU panic), GT init, forcewake, MOCS, context image, CSB format, workarounds, clocks | `tools/irisxe_accel`: Lilu plugin that hooks Apple's functions |
| Shader compiler | `libMTLIGCCompilerPlugin.dylib` / `libigc.dylib` (gen9/gen11 only) | Gen12 has a new instruction encoding and software scoreboarding (SWSB) | `tools/xlat`: Gen11-to-Gen12 ISA translator built on Intel's open-source IGA; `tools/irisxe_plugin`: wrapper that translates every shader compiled for the Intel GPU |
| Metal driver | `AppleIntelICLGraphicsMTLDriver` | some state packets | covered by the plugin and the kext's batch fixes |
| Display | `AppleIntelICLLPGraphicsFramebuffer.kext` | TGL display engine and PHYs | not done: the display stays on the firmware framebuffer (`irisxe-headless=1`) |

## Status (development paused on 2026-11-07, when the test laptop was replaced)

- Kernel bring-up is done and stable: Apple's accelerator starts on Gen12 with host-side execlists (no GuC).
- The full Metal user-space stack comes up on the Iris Xe. Test apps render (VS/PS translated by the plugin),
  compute passes long GPU stress runs, and GPU clocks reach full speed (fixed 2026-10-31).
- Open bug: some real-app workloads (the Vision framework) freeze the whole machine, even while the GPU is idle.
  The bisection notes are in `docs/PLAN.md`.

## Layout

| path | what |
|---|---|
| `tools/irisxe_accel/` | IrisXeAccel.kext (Lilu plugin) and the batch/context decoders |
| `tools/irisxe_probe/` | IrisXeProbe.kext: read-only hardware probe (fuses, forcewake, engines) |
| `tools/irisxe_plugin/` | compiler-plugin wrapper; `INSTALL.md` and `rollback.sh` |
| `tools/xlat/` | `gen11to12` translator (needs IGA built with `patches/iga/`) |
| `tools/gentool/` | Mesa's EU disassembler/validator built standalone on macOS |
| `tools/airc/` | compile one AIR function with Apple's own Intel Metal compiler plugin (builds the Gen11 corpora the translator is tested on) |
| `tools/irisxe_fwtest/`, `tools/irisxe_mtltest/`, `tools/irisxe_rendertest/`, `tools/irisxe_realapps/` | GPU, Metal, render and real-app tests |
| `tools/kcdump.py`, `tools/kext.py`, `tools/metallib.py`, `tools/oclbin.py`, `tools/igcreply.py`, `tools/dsc_extract.c` | reverse-engineering helpers (read kernel collections, metallibs, IGC binaries, the dyld cache) |
| `tools/compat/` | tiny shims so IGA builds on macOS |
| `patches/iga/` | patch for Intel's IGA (SWSB workaround), base commit in `BASE_COMMIT` |
| `docs/PLAN.md` | design, findings and the full history |

## Building

The sources need upstream checkouts that are not in this repository; `SOURCES.md` lists the URL and commit of
each. Put them in `ext/` at the repository root: `ext/igc` (IGA, with `patches/iga/*.patch` applied), `ext/lilu`,
`ext/mesa` and `ext/linux` (`drivers/gpu/drm/i915`, register reference). Lilu plugins also
need acidanthera's MacKernelSDK. Each tool has a `build.sh`.

`tools/irisxe_accel/psblobs.h` is a stub. The real file holds the exact bytes of Apple's Metal-internal pixel
shaders, so it is not published; generate it from your own dumps with `tools/irisxe_accel/gen_psblobs.py`. With the
stub, the `irisxe-fixps=1` path does nothing.

No Apple binaries, extracted Apple code, Intel documentation or OpenCore configurations are included.

Comments that point to `HANDOFF.md` refer to the author's private work log, which is not published; dates in them
identify the entry.

## Licenses

This project's own code is MIT (`LICENSE`). Code derived from other projects keeps its license; see
`THIRD_PARTY_NOTICES.md` and `LICENSES/`.

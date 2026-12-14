# Iris Xe (Tiger Lake, Gen12) Metal acceleration on macOS

Experimental work to run Apple's Metal stack on Intel Iris Xe graphics (Tiger Lake, Gen12) under macOS Tahoe,
on an OpenCore install. macOS has no Gen12 driver, so instead of writing a Metal driver from scratch this project
reuses Apple's complete Ice Lake (Gen11) graphics stack, which Tahoe still ships, and patches only what differs on
Gen12.

> Unofficial hobby project. Not affiliated with or endorsed by Intel or Apple. It hooks Apple's kernel extensions
> and replaces a system library, which needs SIP off and a writable system volume. It can freeze or panic your Mac.

Developed on a ThinkPad T14 Gen 2i (i5-1135G7, Iris Xe 80 EU, PCI `8086:9A49`), macOS Tahoe 26.7.1 (25G241).

## Install

Needs: a Tiger Lake laptop (11th gen Core with Iris Xe) running macOS Tahoe 26 from OpenCore, with Lilu in the
OpenCore config, and Apple's Command Line Tools (`xcode-select --install`). The installer builds everything from
source first (it downloads Intel's IGC and acidanthera's Lilu at the commits in `SOURCES.md`, plus cmake and ninja
from PyPI if you do not have them).

```bash
git clone https://github.com/Edward08020802/irisxe-macos-driver.git
cd irisxe-macos-driver
./install.sh
```

`./install.sh` shows the status and asks what to do. The install has two parts, with a reboot after each:

1. **opencore**: copies `IrisXeAccel.kext` into your OpenCore folder and changes its `config.plist`: the kext entry,
   IGPU `device-id` 0x8A50, the driver's boot-args, `csr-active-config` FF0F0000 (SIP and authenticated root off)
   and `SecureBootModel` Disabled. A dated backup of `config.plist` is kept next to it.
2. **plugin** (after the reboot, `./install.sh install plugin`): installs the shader-compiler wrapper on the macOS
   system volume and blesses a new boot snapshot. A macOS update removes it; run the command again after updates.

Then `./install.sh test` runs the demos: a compute kernel, a 3D triangle and (`--full`) a depth + texture scene.
By default only those demos may use the Intel GPU (boot-arg `irisxe-client=irisxemtl`). The desktop stays on the
firmware framebuffer, so WindowServer, the Dock and normal apps are not accelerated. `--client all` lets every
process use the GPU, but that is where the freezes in "Status" happen.

Other commands: `./install.sh status`, `./install.sh build`, `./install.sh uninstall` (the plugin first, then the
OpenCore changes), and `--dry-run` on any of them to see every change without writing anything. `--help` lists them
all.

If macOS does not boot after the plugin step: start macOS Recovery, open Terminal and run
`bless --mount "/Volumes/<your macOS volume>" --bootefi --last-sealed-snapshot`, which goes back to Apple's
untouched system snapshot.

## How it works

| Layer | Apple component (Gen11) | What breaks on Gen12 | This project |
|---|---|---|---|
| Kernel GPU | `AppleIntelICLGraphics.kext` (`IntelAccelerator`) | fuse registers (SKU panic), GT init, forcewake, MOCS, context image, CSB format, workarounds, clocks | `tools/irisxe_accel`: Lilu plugin that hooks Apple's functions |
| Shader compiler | `libMTLIGCCompilerPlugin.dylib` / `libigc.dylib` (gen9/gen11 only) | Gen12 has a new instruction encoding and software scoreboarding (SWSB) | `tools/xlat`: Gen11-to-Gen12 ISA translator built on Intel's open-source IGA; `tools/irisxe_plugin`: wrapper that translates every shader compiled for the Intel GPU |
| Metal driver | `AppleIntelICLGraphicsMTLDriver` | some state packets | covered by the plugin and the kext's batch fixes |
| Display | `AppleIntelICLLPGraphicsFramebuffer.kext` | TGL display engine and PHYs | not done: the display stays on the firmware framebuffer (`irisxe-headless=1`) |

## Status (development paused on 2026-11-07, when the test laptop was replaced)

The end result, what blocks it and how to continue: **[docs/STATUS.md](docs/STATUS.md)**.

- Kernel bring-up is done and stable: Apple's accelerator starts on Gen12 with host-side execlists (no GuC).
- The full Metal user-space stack comes up on the Iris Xe. Test apps render (VS/PS translated by the plugin),
  compute passes long GPU stress runs, and GPU clocks reach full speed (fixed 2026-10-31).
- Rendered offscreen (into textures): triangles, depth + texture scenes, blending, pixel formats, mipmaps, stencil,
  MSAA, a SceneKit scene with shadows, SpriteKit with a stencil buffer, Core Image filters and MPS convolution,
  Gaussian blur, scaling and matrix multiply (228 random stress runs passed on 2026-10-31). Known wrong: MPSGraph
  matrix multiply, SpriteKit shape fills without stencil, very tall/narrow mipmaps.
- No accelerated desktop: there is no Tiger Lake display driver, and when WindowServer adopts the screen through the
  accelerator it hangs. The driver therefore runs headless (`irisxe-headless=1`): the screen stays on the firmware
  framebuffer and WindowServer, the Dock and normal apps do not use the GPU.
- Open bug: some real-app workloads (the Vision framework) freeze the whole machine, even while the GPU is idle.
  What is known about it: `docs/STATUS.md`.

## Layout

| path | what |
|---|---|
| `install.sh`, `tools/installer/` | the installer (see Install) |
| `tools/irisxe_accel/` | IrisXeAccel.kext (Lilu plugin) and the batch/context decoders |
| `tools/irisxe_probe/` | IrisXeProbe.kext: read-only hardware probe (fuses, forcewake, engines) |
| `tools/irisxe_plugin/` | compiler-plugin wrapper; `do-install.sh`, `revert-sealed.sh`, `rollback.sh` and the older manual `INSTALL.md` |
| `tools/xlat/` | `gen11to12` translator (needs IGA built with `patches/iga/`) |
| `tools/gentool/` | Mesa's EU disassembler/validator built standalone on macOS |
| `tools/airc/` | compile one AIR function with Apple's own Intel Metal compiler plugin (builds the Gen11 corpora the translator is tested on) |
| `tools/irisxe_fwtest/`, `tools/irisxe_mtltest/`, `tools/irisxe_rendertest/`, `tools/irisxe_realapps/` | GPU, Metal, render and real-app tests |
| `tools/kcdump.py`, `tools/kext.py`, `tools/metallib.py`, `tools/oclbin.py`, `tools/igcreply.py`, `tools/dsc_extract.c` | reverse-engineering helpers (read kernel collections, metallibs, IGC binaries, the dyld cache) |
| `tools/compat/` | tiny shims so IGA builds on macOS |
| `patches/iga/` | patch for Intel's IGA (SWSB workaround), base commit in `BASE_COMMIT` |
| `docs/STATUS.md` | end result, blockers, how to continue |
| `docs/PLAN.md` | design, findings and the full history |

## Building

The sources need upstream checkouts that are not in this repository; `SOURCES.md` lists the URL and commit of
each. Put them in `ext/` at the repository root: `ext/igc` (IGA, with `patches/iga/*.patch` applied), `ext/lilu`,
`ext/mesa` and `ext/linux` (`drivers/gpu/drm/i915`, register reference). Each tool has a `build.sh`;
`./install.sh build` fetches what the driver needs (`ext/igc`, `ext/lilu`) and runs them in order (IGA with
`tools/xlat/build_iga.sh`, then the translator, the plugin, the kext and the demos).

`tools/irisxe_accel/psblobs.h` is a stub. The real file holds the exact bytes of Apple's Metal-internal pixel
shaders, so it is not published; generate it from your own dumps with `tools/irisxe_accel/gen_psblobs.py`. With the
stub, the `irisxe-fixps=1` path does nothing.

No Apple binaries, extracted Apple code, Intel documentation or OpenCore configurations are included.

Comments that point to `HANDOFF.md` refer to the author's private work log, which is not published; dates in them
identify the entry.

## Licenses

This project's own code is MIT (`LICENSE`). Code derived from other projects keeps its license; see
`THIRD_PARTY_NOTICES.md` and `LICENSES/`.

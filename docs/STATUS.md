# Status and how to continue

Written 2026-12-14. Development stopped on 2026-11-07, when the test laptop (ThinkPad T14 Gen 2i, i5-1135G7, Iris Xe
80 EU `8086:9A49`, macOS Tahoe 26.7.1 25G241) was replaced; the last debugging session was 2026-11-03. Everything
below was tested on that laptop only. `docs/PLAN.md` has the design and the full history.

## In one paragraph

Apple's Ice Lake (Gen11) graphics stack runs on the Tiger Lake (Gen12) GPU: the kernel driver starts and runs GPU
work, Metal compute is correct, and 3D rendering works offscreen, including SceneKit, SpriteKit, Core Image and MPS
(blur, convolution). Two things stop it from being a usable driver: there is **no accelerated desktop** (no Tiger
Lake display driver, so WindowServer, the Dock and normal apps stay on the unaccelerated firmware framebuffer), and
**one real-world workload (the Vision framework) freezes the whole machine**, cause still unknown.

## What works

| Area | Result |
|---|---|
| Kernel | `AppleIntelICLGraphics` (`IntelAccelerator`) starts on Gen12 with host-side execlists (no GuC), reports a valid SKU, retires GPU work, reaches full GPU clock (1100 MHz; was stuck at 100 MHz until 2026-10-31). Boots to the desktop with the accelerator loaded. |
| Shaders | Every shader Apple's compiler builds for the Intel GPU (vertex, fragment, compute) is translated Gen11 -> Gen12 by the plugin (`tools/irisxe_plugin` + `tools/xlat`). |
| Compute | Metal compute kernels give correct results, including long dependent chains and many command buffers in flight. |
| 3D (offscreen) | triangle; depth buffer + sampled texture over 3 frames; blending; pixel formats; render-target sizes; mipmaps + array slices; stencil; MSAA; vertex descriptors and indexed draws. |
| Frameworks | SceneKit scene (no shadows and omni cube-map shadows, no AA and 4x MSAA); SpriteKit with a stencil attachment; Core Image filters (GPU vs Core Image's software renderer, compared by PSNR); MPS convolution, Gaussian blur, scale and matrix multiply. |
| Stability | `tools/irisxe_fwtest/stress.sh`: 12 iterations, 228 randomized runs of every test above, all OK, no freeze (2026-10-31). |

All of it renders into textures (headless) and is checked by reading the pixels back; nothing is drawn on the screen.
By default only processes named `irisxemtl` (the test tools) may use the GPU (boot-arg `irisxe-client=irisxemtl`);
every other process sees no Metal device.

## What does not work

### 1. No accelerated desktop (WindowServer, Dock, apps)

macOS has no Tiger Lake display driver. The device-id is spoofed to 0x8A50 so that Apple's Ice Lake accelerator
attaches but the Ice Lake framebuffer does not, and the screen stays on the firmware (VESA/GOP) framebuffer.

When WindowServer starts, `IOAcceleratorFamily2` adopts that framebuffer into an `IOAccelDisplayPipe`.
`IOAccelDisplayPipe::display_change_handler` event 2 never completes, because there is no real Ice Lake framebuffer
behind the pipe. WindowServer then never publishes `com.apple.windowserver.active`, every GUI client waits for it,
and the machine sits on the verbose text console. The workaround is `irisxe-headless=1`: IrisXeAccel makes
`IOAccelDisplayMachine::found_framebuffer` return false, so no pipe is built and WindowServer uses the firmware
framebuffer like a normal boot. The desktop comes up, but WindowServer, the Dock and every app render in software.
`irisxe-client=all` lets other processes onto the GPU but does not change this, and brings back the freeze below.

### 2. Machine freeze in real apps (Vision framework)

`tools/irisxe_realapps/run.sh --vision` (text recognition with `VNRecognizeTextRequest`) freezes the whole machine
within ~10 s of almost every GPU-capable run. A stall-watchdog self-test proved that all CPUs are wedged, not just
the GPU. What is known (2026-10-30 .. 11-03):

- The freeze needs the Intel GPU device: the same Vision binary with no GPU access completed 4 runs of 4.
- It needs no GPU execution: several freezes happened with zero submits. `usesCPUOnly` with the device present
  still freezes: Vision opens ~85 command queues and submits blits and compute anyway.
- The freeze window is Espresso building its MPS network for layers 0-15 while opening ~20 command queues
  (`CLIENT #2..#20`), 0.4-1 s after the "Kernel validation warning (Engine: MPS)" log line.
- Ruled out: our GT register reads, power and thermal load, memory pressure, the aperture, stolen-memory
  allocations, VA clients, the translated MPS pooling kernel, a running `log stream` (it froze without one), and
  resource or command-queue churn alone (an unpublished reproducer created 16,200 resources and 2,027 queues
  without a freeze).
- What makes Vision different from the passing tests is heavy resource churn that Apple tears down later on its
  own threads (`IGGarbageCollector`, `IGHardwarePerProcessPageTable64::unmapRange/shrink`, `IGPagePool::prune`).
  The last kext build traces these (`BG>` / `BG<` lines, `debug.irisxe_bgcalls`) but was never run on a fresh boot.

### 3. Smaller known bugs

- **Context id 0x7FF:** after about 2,047 GPU contexts in one boot, Apple hands out software context id 0x7FF, the
  Gen12 "idle" id in the context-status buffer, so that job's completion is lost and the command buffer never
  completes (the process hangs, the machine is fine). Fix idea: skip or wrap the id before 0x7FF in the submit hook
  or in Apple's id allocator.
- **Wrong results:** MPSGraph matrix multiply (max error 1.78) and relu + softmax (0.034); `CIComicEffect` 0.42% off;
  SpriteKit `SKShapeNode` fill without a stencil attachment; very tall, narrow mipmaps.
- **Plugin gaps:** the AIRNT emitters for pipeline images, dynamic libraries and builtins are refused, so those
  Metal paths fail cleanly instead of running.
- **psblobs.h is a stub** in this repository (it would contain Apple's shader bytes). The T14 ran with the real file
  and `irisxe-fixps=1`; whether everything still renders without it is untested. If an internal clear/blit draw
  fails, generate the file from your own dumps with `tools/irisxe_accel/gen_psblobs.py` and add `irisxe-fixps=1`.

## Not verified since publishing

- `./install.sh` was written after the T14 was gone. It was tested on another Mac: a clean build from scratch, and
  install/uninstall of the OpenCore part on a copy of the T14's OpenCore folder (exact restore). The plugin part
  runs the same `do-install.sh` the T14 used, but through the installer only as a dry run.
- Only macOS 26.7.1 (25G241) was tested. If Apple's code differs, IrisXeAccel is meant to refuse to start rather than
  patch blind (check `/var/log/IrisXeAccel.log`), but no other build was ever tried.
- Only the 80 EU Iris Xe (`9A49`). The kext reports Apple's "ICL 1x6x8" SKU (48 EU) on any Tiger Lake GPU.

## How to continue

### What you need

A Tiger Lake laptop on macOS Tahoe 26.7.1 with OpenCore and Lilu, a second way to boot (a USB OpenCore or a separate
boot entry without this driver, plus macOS Recovery), and ideally SSH from another computer: freezes leave no
screen to read.

### Set up

```bash
./install.sh                 # build, OpenCore part, reboot, then: ./install.sh install plugin, reboot
./install.sh status
./install.sh test --full     # compute, triangle, depth + texture scene
```

### Test tools (all binaries are named `irisxemtl` so the client gate lets them in)

| Tool | What it runs |
|---|---|
| `tools/irisxe_fwtest/run_all.sh`, `stress.sh [n]` | every framework and render test, watched; `stress.sh` randomizes seeds (`IRISXE_SEED=<n>` replays one) |
| `tools/irisxe_rendertest` | `--full --blend --formats --sizes --mips --stencil --msaa --scene` |
| `tools/irisxe_realapps/run.sh [--mpsgraph --spritekit --scenekit --ciphoto --vision]` | Apple's engines inside the gate, 120 s watchdog per mode, results in `build/irisxe_realapps/results/` |
| `tools/irisxe_realapps/failpoint.sh`, `freezecap.sh` | kill a real-app run at its Nth GPU client, submit, blit or second (bisects a freeze); capture state up to a freeze |
| `tools/irisxe_accel/check.sh` | collect boot-args, kexts, ioreg, logs of a test boot into `re/accel/<time>/` |

Build them with each folder's `build.sh` (`./install.sh build` builds only the driver and the two demos).

### Where to look

- `/var/log/IrisXeAccel.log`: the kext's file trail, written with fsync, so it survives a hard reset.
- `ioreg -r -n IGPU -l` (or the Intel display device): property `IrisXeAccel` = state, stage, SKU, counters.
- The plugin logs `irisxe-plugin` lines to the unified log (translated or refused kernels).
- sysctls (writable by any user): `debug.irisxe_uclog` (trail every user-client call), `debug.irisxe_tracebatch`,
  `debug.irisxe_bgcalls` (Apple's background teardown), `debug.irisxe_stallms` (panic if the trail flusher stalls
  that long, to catch a freeze), `debug.irisxe_fail*` (failpoints). Every boot-arg is documented in the comment
  block at the top of `tools/irisxe_accel/IrisXeAccel.cpp`.
- The translator has its own offline test: `tools/xlat/run_corpus.sh --mutants` (corpora built with `tools/airc`).

### Next steps, in order

1. **Vision freeze.** Fresh boot with the current kext, `sysctl debug.irisxe_uclog=1 debug.irisxe_tracebatch=1`,
   then `IRISXE_NOLOGSTREAM=1 sh tools/irisxe_realapps/run.sh --vision`. After the reset, read the end of
   `/var/log/IrisXeAccel.log`: a `BG>` line without its `BG<` points at the teardown path that hangs. Then compare
   that path's page-table and page-pool handling (Gen11 PPGTT vs Gen12) with i915 (`ext/linux`).
2. **Context id 0x7FF** (see above): small and self-contained.
3. **Translator correctness:** MPSGraph matmul, relu/softmax, CIComicEffect. Capture the failing kernels from the
   plugin log, add them to a corpus, and diff GPU output against the CPU.
4. **More apps on the GPU:** once 1 is fixed, replace the single-name client gate with an allow list, then try
   `irisxe-client=all` with WindowServer still headless.
5. **Accelerated desktop**, two possible routes, neither tried:
   - Keep the firmware framebuffer, but let the accelerator's display pipe work with it: complete
     `display_change_handler` event 2 (or emulate what the Ice Lake framebuffer answers) so WindowServer composites
     with Metal and the result is copied to the firmware framebuffer. The headless hook is in IrisXeAccel.cpp.
   - A real Tiger Lake framebuffer: make `AppleIntelICLLPGraphicsFramebuffer` drive the Gen12 display engine
     (DDI, transcoder, PHY and power-well differences; the GOP's eDP setup is recorded in PLAN.md "Hardware facts").
     Much larger; i915's `display/` code is the reference.

### Rules that kept the test laptop recoverable

- Test new kexts from a separate OpenCore (its own boot entry); keep a known-good OpenCore that never gets them.
- Keep the client gate until a workload is proven: WindowServer on an untested path means no desktop.
- Before any system-volume change, know the way back:
  `bless --mount "/Volumes/<macOS volume>" --bootefi --last-sealed-snapshot` from Recovery.

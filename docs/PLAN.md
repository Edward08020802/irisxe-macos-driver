# IrisXeMetal: Metal acceleration for Iris Xe (Tiger Lake, Gen12) on macOS Tahoe

> Start with `HANDOFF.md` (short, current summary). This file keeps the full detail and history; where a
> section below was superseded later, it says so.

Target machine: ThinkPad T14 Gen 2i, i5-1135G7, Iris Xe 80 EU, PCI `8086:9A49`, subsys `17AA:22C9`.
OS: macOS Tahoe 26.7.1 (25G241), OpenCore 1.0.8 from the USB stick, currently `-igfxvesa` (no GPU kext).

Context from the earlier install work: `/Volumes/DATA/CLAUDE-HANDOFF-iris-xe-driver.md` and
`/Volumes/DATA/REPORT - macOS on ThinkPad T14 Gen 2i.txt`.

## Approach: Gen11 -> Gen12 compatibility layer on Apple's Ice Lake stack

Writing a Metal driver from scratch means re-implementing Apple's private Metal driver interface and
a shader compiler from Apple's AIR to Intel ISA. Instead we reuse Apple's complete Ice Lake (Gen11)
stack, which Tahoe still ships (MacBookPro16,2), and fix only what differs on Gen12:

| Layer | Apple component (Gen11) | What breaks on Gen12 | Our piece |
|---|---|---|---|
| Display | `AppleIntelICLLPGraphicsFramebuffer.kext` | TGL display engine / PHY / connector differences; panel stays black | WhateverGreen properties + Lilu patches (`IrisXeFB`) |
| Kernel GPU | `AppleIntelICLGraphics.kext` (`IntelAccelerator`) | fuse registers (SKU panic), GT init, forcewake, MOCS, context image, CSB format, workarounds | Lilu plugin kext (`IrisXeAccel`) hooking Apple's functions |
| Metal driver | `AppleIntelICLGraphicsMTLDriver` (dyld shared cache) | 3DSTATE / surface-state / compute-walker packet layouts | user-space hooks (`IrisXeMTL`) |
| Shader compiler | `libigc.dylib` (Apple IGC build; gen9 / gen11 / gen11lp only) | Gen12 has a new instruction encoding and software scoreboarding (SWSB) | **Gen11 -> Gen12 ISA translator** built on Intel's open-source IGA |

## Findings so far

- `libigc.dylib` targets only gen9, gen11 and gen11lp; workaround tables stop at ICL. No hidden Gen12 path.
  Exports a C API: `CreateShaderCompilerAIR`, `CompileVSAIRFn`, `CompilePSAIRFn`, `CompileCSAIRFn`,
  `CompileTessAIRFn`, `iga_assemble`.
- `AppleIntelICLGraphics.kext` keeps its symbols (4,248). It has two schedulers:
  - `IGScheduler4` + `IGHardwareCommandStreamer5`: host-side execlists with context-status-buffer
    (CSB) parsing (`processContextStatusBuffer`, `csbProcess*`). TGL can run execlists without GuC,
    as Linux i915 does by default. **This is the path to use.** The Gen12 CSB format differs and must be patched.
  - `IGScheduler5` + `IGGuC` / `IGHardwareGuC`: GuC firmware submission (Apple's ICL GuC blob; won't fit TGL).
- "Unsupported ICL Sku" panic: `IntelAccelerator::getGPUInfo()` reads `0x913C` as the Gen11
  *subslice-disable* fuse and popcounts the inverse. On Gen12, `0x913C` is `GT_DSS_ENABLE` (an enable mask),
  so the count is nonsense and no SKU case matches. Fix: hook `getGPUInfo` and fill the fields from Gen12 fuses.
  It also reads `0x9138` (slice), `0x9134` (EU disable), `0x9140` (VDBox/VEBox fuses), `0x9120` (SKU) and `0x145948/94/98` (freq).
- The framebuffer kext keeps 17,913 symbols; IOAcceleratorFamily2 and IOGPUFamily also keep theirs.
- **Hardware facts from IrisXeProbe (first GPU test boot, 2026-10-08 08:17; raw data re/probe/probe-20261008-082237.plist,
  decode with tools/irisxe_probe/decode.py):** 8086:9A49 rev 1, subsystem 17aa:22c9. Forcewake GT + render
  handshake works (acks 1, released). Without forcewake every GT/render register reads 0 (GT power-gated; RC6
  not enabled: RC_CONTROL 0). Fuses (under forcewake): GT_DSS_ENABLE 0x913C = **0x1f** (5 DSS x 16 EU = 80 EUs,
  matches spec), EU_DISABLE 0x9134 = 0, GT_SLICE_ENABLE 0x9138 = 1, VEBOX_VDBOX_DISABLE 0x9140 = 0x000e00fa (VCS0 +
  VCS2, VECS0), FUSE2 0x9120 = 0x90000004, MIRROR_FUSE3 0x9118 = 0x88. Apple's Gen11 reading of 0x913C would give
  popcount(~0x1f & 0xff) = 3 subslices -> no SKU match -> panic (confirmed mechanism). RP_STATE_CAP 0x145998 =
  0x0002081a: RP0 1300 / RP1 400 / RPn 100 MHz; RP_STATE_LIMITS 0x145994 = 0xff; GT_PERF_STATUS/RPSTAT1 0x00c06122.
  RPM_CONFIG0 0x80000014: crystal 38.4 MHz, CS timestamp 19.2 MHz. Stolen: GGC 0x02c1 = 64 MB DSM at 0x9c800000
  (BDSM, = MMIO DSMBASE), GGTT 8 MB (GSM at 0x9c000000); OpRegion (ASLS) 0x94d88018. Render ring idle and zeroed
  (MI_MODE 0x200 = idle, EXECLIST_STATUS_LO 1). Display as GOP left it: DC states off, PWR_WELL_CTL2 0xff (PW1-4
  on), transcoder A 2104x1116 total / 1920x1080 active, TRANS_DDI_FUNC_CTL_A 0x8a000002 = DDI A, DP SST (eDP), 8 bpc,
  DDI_BUF_CTL_A 0x80000003 (x2 lanes), plane 1A XRGB8888 linear, stride 7680, surface at GGTT 0 (the VESA
  framebuffer = start of the BAR2 aperture), panel power on. FPGA_DBG 0x80000001 already set before the probe ran.
  IOLog lines from early boot do not show up in `log show`; the registry property is the record.

## Milestone 2 design: Apple's IntelAccelerator on TGL (analysis 2026-10-08, Tahoe 26.7.1 kexts)

Facts from `AppleIntelICLGraphics.kext` (re/kexts/com.apple.driver.AppleIntelICLGraphics, `tools/kext.py ... dis`):
- Matching: IntelAccelerator, IOMatchCategory `IOAccelerator`, IOPCIPrimaryMatch 0xff02/0xff05/0x8A50/51/5C/5D/52/53/5A/
  5B/70/71. The ICL-LP framebuffer (AppleIntelFramebufferController, category IOFramebuffer, score 80000) lists the
  same ids EXCEPT 0x8A50 and 0xff02, and no other kext in /S/L/E lists 8A50. => **device-id spoof 0x8A50 starts the
  accelerator only; VESA (IONDRVFramebuffer) keeps the display.** WhateverGreen has no TigerLake case (does nothing
  for this iGPU; -igfxvesa is effectively a no-op here).
- `probe`: `-noig` boot-arg = refuse (kill switch). Reads REAL config space: dword 0 (0x9A498086) -> +0x1148,
  revision -> +0x1140, byte 0x1f -> +0x1144. If revision <= 2 (TGL = 1) and id not 0xff02/0xff05: requires `-allow3d`
  else "Failing probe (-allow3d is NOT set in boot-arg)!" (graceful, no HW access) => without -allow3d = free
  stage 0. Logs "Found device with ID 0x%08x, revision ...".
- `start` order: initLog, registerWithFramebufferController (waitForMatchingService("AppleIntelFramebufferController",
  30 s); none -> "Could not register with IOFB! Working standalone (IONDRVSupport)", initLocalCallbackSupport =
  supported standalone mode), InitIclLpWaTable(wa, sku, ?, devid, rev), vtable+0x5d0 (configureDevice ->
  IGMemoryManager::withAccelerator, MMIO base -> +0x1270, getGPUInfo), scheduler create, HWS page, indirect ctx BB,
  setAsyncSliceCount(IGSliceConfig), startGraphicsEngine, MetalPluginName..., initSysctl.
- `populateAccelConfig`: "GraphicsSchedulerSelect" (Development dict) valid 0/3/4/5; 5 = host preemptive (execlists,
  no GuC) = what we want (WEG uses 5 for FW_DISABLE on >= 10.15). Boot-arg `-disablegfxfirmware` disables firmware.
- `getGPUInfo` (0x140fe57c): SafeForceWake(1,5); reads 0x145948/94/98, 0x229c, 0x7000-8, 0x9138 (slices), **0x913C**,
  0x9134 (EU dis), 0x911c, 0x9120 (sku = >>28 -> +0x1150), 0x9118, 0x9140 (VD/VE fuses), 0xd00; SafeForceWake(0,5).
  NumSubSlices (+0x1188) = popcount(~0x913C) over **32 bits** (ICL reads 0xffffff00-style disable masks); raw
  -> +0x118c; slices (+0x1190, +0x12cc) = popcount(0x9138 & 0xff) if +0x1140 (revision) != 0 else 1; EU/SS (+0x11a0) =
  8 - popcount(0x9134 & 0xff); EUs (+0x1154); RP0 MHz (+0x1180) = (cap & 0xff)*50, RPn (+0x1184); SKU switch:
  2 slices: 8 SS -> "ICL GT2 HP" (sku 1); 1 slice: 1 SS (sku 15), 4 SS (sku 11), 6 SS (sku 9, "1x6x8 LP", L3 banks
  6), 8 SS (sku 8, "GT2 LP", L3 8); else **"Unsupported ICL Sku!" panic** (IntelAccelerator.cpp:0x1605). SKU
  mismatch -> "TEMP HACK: Forcing GPU Sku" (the 1x8 mismatch path forces sku = raw 0x913C: Apple bug). Then
  timestamp from 0xd00 (TGL decodes right: 19.2 MHz), L3BankCount (+0x1198), initHardwareCaps().
  On TGL: 0x913C = 0x1f -> 27 subslices -> panic. VD/VE fuse decode (0xf00ff mask) and engine mask work on TGL.
  TGL FUSE2 0x9120 = 0x90000004 -> sku 9 = the "1x6x8 LP" case.
- **Fix (IrisXeAccel, Lilu plugin):** patch `mov ecx, [rax+0x913c]` (8b 88 3c 91 00 00) in getGPUInfo to
  `mov ecx, 0xffffffc0; nop` (ICL-style disable mask, 6 subslices -> sku 9 matches FUSE2, 48 EUs reported). Real HW
  has 5 DSS = 10 SS x 8 = 80 EUs: under-reporting is fine for attach; revisit for scratch-space sizing (FFTID uses
  physical ids) and RPCS (setAsyncSliceCount; Gen12 counts DSS) at milestones 5/6.
- accel1 test plan (IRISXE only): DeviceProperties IGPU device-id 0x8A50; boot-args + `-allow3d -disablegfxfirmware`;
  IrisXeAccel: getGPUInfo patch, start wrapper (GraphicsSchedulerSelect=5 in Development dict; stage gate boot-arg
  `irisxeaccel=0` -> start returns false), refuse all user clients (no Metal/2D clients can submit GPU work yet),
  publish status properties. Expect a 30 s wait for the framebuffer, then standalone mode.

## Community prior art (web research 2026-10-08)

- InsanelyMac "Iris Xe iGPU on Tiger Lake successfully loaded ICLLP framebuffer..." (topic 358305, shl628, from
  Dec 2023, 33 pages; SAME CPU i5-1135G7): Catalina/Big Sur/Ventura, modified WhateverGreen (TGL mapped to ICLLP
  framebuffer, 0x9A49 -> 0x8A52, platform-ids 0x8A710000/1, 0x8A510002), -igfxcdc (CD clock panic), DVMT 64-160 MB.
  -allow3d -> "Unsupported ICL Sku" panic; bypassed by redirecting the panic branch to the GT2 LP path (sku 8).
  Accelerator then tried "Apple Firmware Scheduler" -> "Failed to load graphics firmware binary, STATUS = 0x840000EC"
  -> "Failed to start graphics engine". No working acceleration; built-in panel black / second connector. No report
  of our hard reset.
- NootedGreen (github.com/sgiammori/NootedGreen, InsanelyMac topic 362634; successor of jalavoui's NootedBlue; license
  "Thou Shalt Not Profit 1.0"): Lilu plugin for Gen11/Gen12/RPL; TGL ~90% (untested on real TGL), main dev on RPL-P,
  Sonoma 14.7.1, Tahoe not mentioned. Uses Apple *TGL* kexts (AppleIntelTGLGraphics(Framebuffer).kext) placed in
  /Library/Extensions (not shipped in public macOS; provenance unclear -> we do NOT use them), ICL kexts as fallback;
  device-id 0x9A49; boot-args -disablegfxfirmware, ngreenSched=5 (host preemptive), -allow3d. Notes relevant to us:
  forcewake via hooked SafeForceWakeMultithreaded (MultiForceWakeSelect) because RPL acks fail on the native path;
  loadGuCBinary stubbed; topology (L3 banks/EU/subslices) hardcoded; BCS init skipped on RPL; execlist hang from
  LRCA page1; "userspace watchdog timeout" panics from a resetGraphicsEngine storm. No hard resets described.
- OSXLatitude (2023): "no support for Intel iGPUs beyond 10th gen CML/ICL".

## Shader translator spec (milestone 4) — researched 2026-10-07

Corpus: 280 Gen11 kernels embedded in Apple's MTL driver (`re/kernels/mtl/*.krn`), disassembled in
`re/kernels/mtl.asm11/`. ~37 mnemonics used. Only `sends` and `wait` are gone on Gen12 (TGL = IGA `Platform::XE`, "12p1").
Integer `math` (idiv/irem/iqot) still exists on TGL (removed only on Gen12.5+).

Translation steps:
1. Decode Gen11 with IGA (GED decoder) into IGA IR.
2. Legalize for Gen12:
   - `sends`/`sendsc` -> `send`/`sendc` with src0 + src1; SFID moves from ex_desc[3:0] to its own field.
   - `wait n0` (barrier wait) -> `sync.bar`.
   - Integer `mul` DW x lower-precision: no source modifiers (Wa_1604601757). Not hit by the corpus; check anyway.
3. Re-encode for `Platform::XE` with IGA auto-deps (SWSBAnalyzer) to generate software scoreboarding.
4. TGL workarounds (from Mesa `brw`, all TGL steppings):
   - Wa_14015360517: first instruction must have non-zero emask -> prepend `(W) mov (8) null:ud 0:ud`
     unless first inst is NoMask or exec size == dispatch width.
   - Wa_14010017096: if the accumulator is used, `(W) mov (16) acc0:f 0.0` before the EOT send.
   - Wa_14013672992: EOT send must use `@1` SWSB; move any other dependency to a `sync.nop` before it.
   - Wa_1407528679 (EU fusion), part A: under divergent control flow, NoMask sends get predicated on
     `any8h/any16h/any32h` of ce0 (flag must be free). [Superseded: ALL NoMask instructions at depth >= 1
     are guarded, IGC-style, see below and "PRM findings".]
   - Wa_1407528679, part B: a masked instruction must not carry an SWSB dependency on a NoMask producer;
     resolve it with a separate `(W) sync.nop`. **IGA's SWSBAnalyzer does not implement this** -> patch our copy.
   - Wa_14017468336 (dual-source blend + SIMD32 hangs): pipeline-state issue, handled in the MTL driver layer.
5. Found while building the translator:
   - Untracked ARFs (sp, sr0, cr0, ip, tm0, dbg0, acc2-9, mme): explicit use needs RegDist `@1`
     (replaces Gen11 `{Switch}`); a cr0 write is followed by `sync.nop @1` (Mesa).
   - Wa_14014617373 (TGL): acc dst at offset 0 must have hstride 1. Check only.
   - Accumulator implicit deps (mul acc0 -> mach) need no SWSB on TGL: single in-order pipe (Mesa).
   - **`math.fdiv` does not exist on Gen12** (GED: valid gen7-11 only). Lower to `math.inv` + `mul`;
     needs a temp GRF when dst overlaps src0.
   - Register ExDesc (a0.#): SFID recovered from the immediate moved/or'ed into a0.# (Mesa still ORs
     SFID|EOT<<5 into a0 on Gfx12). Corpus has none; real Metal shaders may.
   - Open question: Apple's Gen11 code writes `:uv` vector immediates to dword lanes
     (`mov (2) r16:ud 0x400:uv`), which breaks the documented word-stride rule on both ICL and TGL.
     Need a hardware test before relying on it.

   - **Wa_1407528679 part A must follow IGC, not Mesa.** Mesa's database lists Wa_1808850743 for TGL,
     all steppings; IGC (`visa/SWWA.cpp`, "[NoMask WA]") then predicates *every* NoMask
     instruction under nested divergence with a "WA flag" (`(W&fN.any16h)`), saving/restoring the
     flag when none is free. Mesa only predicates NoMask sends at depth >= 1. Apple's Gen11 code has
     no such guard (ICL has no EU fusion). Corpus: 10,150 NoMask instructions at depth >= 2 in 72
     kernels; most of those kernels already use all four flag subregisters, so save/restore through a
     scratch GRF dword is required. **Implemented** (see Status).
     Candidate shapes in the corpus (10,150): plain instructions ~9,700 (about 200 with a nonzero
     channel offset, which needs IGC's "all ones" flag mode instead of `anyNh`); 367 that move a whole
     flag register to/from a GRF; 37 flag-setting `cmp ... null` (IGC case 1: save P to a temp,
     restore it when the guard is off); 4 predicated `cmp`; 3 `(W&f1.0) sel` (IGC writes `sel` to a
     temp, then a guarded `mov`). IGC always saves/restores the guard flag. Every special case needs a
     temp dword, so the open problem is finding a temp in kernels that use all 128 GRFs (7 kernels) or
     use indirect access (14 kernels).
     How it was solved (`waNoMaskFusedEu`):
     - Exact flag-bit model: a predicate/condmod reads bit (named subregister + channel), so
       `(16|M16) (eq)f0.0` writes f0.1; a guarded M16 instruction names the subregister below its guard.
     - Flag and dword-granular GRF liveness over a superset CFG. The off thread can only resume at a
       branch target / fall-through inside the union of divergent regions around the instruction, so a
       flag or temp only has to be dead there (kernel-wide "dead at every branch" left nothing in the
       big `icb_compute_patch` kernel).
     - Runs: consecutive candidates in a branch-free stretch share one guard; the flag is borrowed if
       dead, else saved to a dead dword and restored. `anyNh` mode, or IGC's all-ones mode when a
       guarded instruction has a channel offset.
     - Special shapes (IGC's equivalents): NoMask flag write with null dst -> save the written
       subregisters, restore them on the off thread `(W&~g)` (SAVEF); predicated `sel` -> write a dead
       dword, guarded mov to the real dst (DSTT); scalar `cmp` with both flag and GRF dst -> both (SAVEFD); flag-to-flag op with every flag busy -> borrow its fN,
       point the operand at the saved copy (REDIRECT); flag writes no resume point can see are left alone.
     - Verifier: every guarded instruction must be preceded by a complete guard sequence in the same
       stretch; every save has a same-slot restore, saves the program's value, and the slot is not
       overwritten. Mutation switches `XLAT_TEST_MUTATE_GUARD=n` and
       `XLAT_TEST_MUTATE_FUSED=inv|dstt|slot|order:n` confirm each rule fires.
   - **`jmpi` (resolved, see "jmpi conversion design").** IGC turns scalar jumps off whenever the NoMask WA is on ("there is no wa for jmpi")
     and converts `jmpi` to `goto`/`join` (`FlowGraph::convertJmpiToGoto`); Mesa never emits `jmpi`.
     Apple's corpus has 891. Need to establish what TGL does when fused threads disagree on a `jmpi`
     before choosing between converting and keeping them.
     Research so far (2026-10-07): IGC sets `vISA_noMaskWA` and turns off scalar jumps when
     Wa_1808850743 or Wa_1409909237 applies (`visa/BuildCISAIRImpl.cpp` `AddWAOptions`); Mesa's database
     lists Wa_1808850743 for TGL, all steppings, so IGC never emits `jmpi` on TGL. IGC's conversion:
     `(P) jmpi L` -> optional `P' = P & mask` (to widen a narrow predicate) then `(P'.anyN) goto (N) L`,
     and the structurizer adds joins. Mesa's brw does not emit `jmpi` at all (only opcode tables and
     encoder/validator support). Intel's patent US10699362 ("Divergent control flow for fused EUs")
     covers serializing divergent *calls* across fused EUs, not `jmpi`. No public statement yet of what
     the hardware does with a divergent `jmpi`; working assumption: unsafe, convert like IGC.
     Our current divergence analysis treats `jmpi` as uniform (opens no region); if `jmpi` is kept,
     that assumption must be revisited.
     Corpus: 891 `jmpi` in 88 kernels, 858 forward / 33 backward. 352 are unpredicated `(W) jmpi`
     (both fused threads always jump together: safe to keep). 539 are `(W&[~]fX.Y) jmpi` (one flag bit;
     can differ between fused threads): these are the conversion candidates.
     Converting needs IGC-style JIPs: a goto's JIP is the nearest pending reconvergence point, and
     existing endif/join JIPs between the goto and its join that jump past the join must be retargeted.
     Authoritative semantics: Gen12 Xe-LP PRM for DG1 (same ISA as TGL) at
     https://xorg.freedesktop.org/docs/intel/DG1/ : vol02a instructions (goto/join/jmpi, 18 MB),
     vol09 render engine (EU fusion, 12 MB), vol14 workarounds (0.5 MB). Downloaded 2026-10-07 to
     `docs/prm-dg1/` (PDF + extracted .txt via `tools/pdf2txt.py`).
   - **`jmpi` conversion design (2026-10-07; adapts IGC `convertJmpiToGoto` + `processGoto`):**
     Corpus (predicated): 539 = 506 fwd + 33 bwd; 452 at depth 0; 371 ranges crossed by another jmpi,
     0 crossed by structured CF (if/else/endif/while); 88 have no dead flag for a widened predicate.
     [Steps 1, 3 and 4 below are the first draft; the "Status"/"Done" paragraphs after them describe what
     was actually built: ALL jmpi converted, joins at the start of the target block, static parking points.]
     1. Every predicated `jmpi` becomes a `goto` with exec size = dispatch width W.
        Forward: UIP = a NEW join block inserted right before the target L (only converted gotos target
        it; Apple's branches keep targeting L, so an `else`/`endif` at L keeps its meaning).
        Backward (loop): BranchCtrl ON (IGC encodes backward gotos that way), UIP = L, JIP = fall-through,
        join inserted at the fall-through. Gen12: predicate-true channels take the goto.
     2. Uniform predicate: a jmpi reads one bit; the goto needs all W bits equal. If the flag bits were
        written in the same block by NoMask, unpredicated instructions with only scalar/immediate sources
        covering all W bits, use `(P.anyWh)` directly; else `(W) and (1) fT P 0x1` into a dead flag fT and
        `(fT.anyWh)`. Inversion is applied after the any-reduction (PRM vol09), so `(~P)` stays `(~..)`.
     3. Unconditional `(W) jmpi`: kept, unless it would jump over a pending join (then an unpredicated goto).
     4. JIPs: walk in order with the sorted list of pending joins. A goto's JIP = first pending join;
        a new join's JIP = next pending join, else the next instruction (IGC does that). Apple's
        endif/join/goto/break/cont whose "no active channel" JIP skips a pending join get that join as
        JIP; an if/else that would need it -> do not convert (none in corpus).
     5. The fused-EU pass runs after this, so NoMask instructions inside new goto regions get guarded.
     6. Verifier: converted gotos/joins/`and` accepted only in these shapes; UIPs unchanged except for
        converted gotos; a JIP may only move to an inserted join between the instruction and its old
        JIP; independent check that no JIP jumps over a join that a goto before it left pending.
     Status: pass `convertJmpi` written (tools/xlat/gen11to12.cpp), refined after reading the PRM:
     ALL jmpi are converted (also unconditional, as IGC does on TGL), joins go at the start of the
     target block (IGC insertJoinToBB) in a block of their own, JIPs use static parking points from
     every branch (if: JIP+UIP; else/break/cont/goto: UIP; backward goto/while: fall-through), Apple's
     endif/join/goto/break/cont JIPs are retargeted only when they would pass one of OUR parking points.
     Dispatch width = exec size of structured control flow (must cover all channels), else coverage.
     **Done 2026-10-07:** all 891 corpus jmpi converted (539 predicated: 498 with provably uniform flag
     bits read directly, 41 widened with `(W) and (1) fT P bit`; 352 unconditional); 0 of Apple's JIPs
     needed retargeting; 0 jmpi left in the output. Verifier: goto shape/predicate vs the jmpi, uniform
     flag bits re-proven on the output (stops at the block start; skips off-thread-only SAVEF restores),
     widening `and` (also when the fused-EU pass guarded/redirected it), UIP = jmpi target, forward
     gotos park at a join, backward gotos have BranchCtrl + fall-through join as JIP, and the
     independent rule "no no-active-channel jump passes a parking point" (channels parked at IP+1
     block the jump, per PRM pseudocode) — which holds for all 280 of Apple's ORIGINAL kernels too.
     Mutation switch `XLAT_TEST_MUTATE_CF=jip|join|inv|imm|keep:n`: every applied mutation is caught.
     Bug found by the verifier: the uniformity scan walked into a previous block when the jmpi itself
     started a block (loop head); fixed.
   - **PRM findings (DG1 = Gen12 Xe-LP, same EU as TGL):**
     - vol02a `jmpi`: "Jmpi instruction with non-uniform predicates or reg32 source cannot be used when
       EU Fusion is enabled." -> unpredicated `(W) jmpi imm` is fine; predicated ones must be provably
       uniform across the fused pair or converted to goto/join.
     - vol14 Wa_1808850743 (TGL/DG1, permanent): "hardware is able to turn off channels at goto but unable
       to change fuse mask correctly" -> predicate NoMask instructions with (ce0 & dispatch mask).anyNh.
       "This workaround is needed for all NoMask instructions inside branching instruction blocks where
       EUs can diverge" -> **guard at divergence depth >= 1**, not only nested (IGC's comment says
       nested; Intel's text is broader, follow Intel). For NoMask exec size wider than the block, Intel
       widens the flag (our all-ones mode does the same).
     - vol14 Wa_1407528679: "while loop cases causing issues in jeu fused mask"; IGC's fix is to avoid
       structured control flow; Mesa ships structured CF + NoMask predication on TGL. We follow Mesa
       (keep Apple's if/while) with the broader guard above.
     - vol09: execution model is per-channel IP: "each channel has its own per-channel instruction
       pointer (PcIP[n]) and only executes an instruction when IP == PcIP[n]"; NoMask skips that check.
       vol02a goto (BranchCtrl clear): predicated active channels get PcIP = UIP, other active channels
       continue; if none continue, jump to JIP. join: channels whose PcIP is the join's IP become active;
       if none are active afterwards, jump to JIP ("JIP must point to a Flow Control Instruction").
       "Hardware does not provide native checks or reconvergence."
     - vol02a MEDIA_VFE_STATE DW3 bit 6 "Fused EU Dispatch": 1 = "Legacy Mode, threads are not fused"
       (compute only; Mesa leaves it 0, its gen120.xml does not even name the bit). No global fusion
       switch in Linux i915; 3D threads are always fused (vol09: "FreeThread ... first thread of a set of
       fused threads", "SPF mode must be set to 0 in Fused threads"). Plan: MTL layer sets the bit for
       compute as a second line of defence; the translator still guards everything because 3D shaders
       run fused.
     - vol14 Wa_16011163337: GS timer, GEN12_FF_MODE2 (0x6604) bits 31:24 = 224 (Linux also sets
       TDS timer 128, write-only, readback untrusted). Kernel side: port Linux
       `gen12_ctx_workarounds_init` and the TGL GT/engine workaround lists in
       `ext/linux/drivers/gpu/drm/i915/gt/intel_workarounds.c`.

### Status (2026-10-07)

- `tools/xlat/gen11to12.cpp` (build: `tools/xlat/build.sh`): all 280 corpus kernels translate,
  encode, re-decode and pass the built-in equivalence check (step 7: re-decoded Gen12 output is compared
  instruction by instruction with the Gen11 original, including branch targets; a mutation self-test,
  `XLAT_TEST_MUTATE=n`, confirms it catches a changed register). `math.fdiv` is lowered to `math.inv` +
  `mul` (224 sites; 112 use a scratch GRF, chosen from registers the kernel never touches; one kernel
  relies on the assumption that indirect `r[a0]` reads stay within 4 GRFs of the a0 base).
  Wa_1407528679 / Wa_1808850743 guards implemented at divergence depth >= 1 (Intel's wording):
  2,730 guard runs, 14,808 guarded instructions, 1,754 flag saves, 148 harmless flag writes left
  alone, plus SAVEF/DSTT/SAVEFD/REDIRECT rewrites; all 280 kernels pass translation, equivalence and
  guard soundness checks, and every mutation switch is caught (2026-10-07). `jmpi` -> goto/join done
  (see above). Milestone 4 (offline translator) is feature-complete for the corpus; what remains for it
  is real Metal shaders (VS/PS/CS compiled by Apple's libigc at run time) as a second corpus, and the
  open `:uv` question, which needs hardware.
- `tools/gentool/build.sh`: Mesa's `gentool` (src/intel/compiler/gen) built standalone; its
  `gen_validate` checks our Gen12 output against Mesa's TGL rules. Only finding: the `:uv` case above
  (69 in our output, the same 69 as in Apple's originals checked as ICL; unchanged after the fused-EU
  work). Results in `re/kernels/validate/`.
- `patches/iga/0001-swsb-wa-1407528679-nomask-producer.patch`: IGA SWSB fix (part B).

### Next: second corpus = real Metal shaders (offline)

No Metal device on this Mac and no `metal` CLI (Xcode-only). But the pieces are on disk:
- `MTLCompiler.framework` / `GPUCompiler.framework` (private, in the shared cache; extracted copies in
  `re/dsc/System/Library/PrivateFrameworks/`): Metal source -> AIR front end.
- `AppleIntelGraphicsShared.bundle/Contents/MacOS/libMTLIGCCompilerPlugin.dylib`: Apple's Intel backend
  plugin for MTLCompilerService, exporting an "AIRNT" plugin API (`AIRNTInit`, `AIRNTInitCompilationContext`,
  `AIRNTEmitExecutableImage`, `AIRNTEmitPipelineImage(s)`, `AIRNTGetSupportedArchs`, ...), on top of `libigc.dylib`.
Plan: a host tool that (1) gets AIR from MTLCompiler.framework, (2) calls the AIRNT plugin to emit Gen11
vertex/fragment/compute binaries, (3) runs them through gen11to12. Gives the translator real VS/PS code
(the corpus so far is compute only).

**Progress 2026-10-07 (evening, after compaction): the harness works.**
- Source of real shaders: the system's own `.metallib` files hold AIR bitcode per function. WindowServer's
  shaders are `SkyLight.framework/Versions/A/Resources/SkyLightShaders.air64.metallib` (31 functions: 7 vertex,
  24 fragment) and `CoreDisplay.framework/.../default.metallib` (4). `tools/metallib.py list|extract` parses the
  MTLB container (header: u16 platform, u16 ver 2.9, u8 type, u8 os, u16 os 26.7, u64 file size at 0x10, then
  (off,size) x4 at 0x18: function list, public md, private md, bitcode; function entries = u32 size incl.
  itself + tags NAME/TYPE/HASH/OFFT/MDSZ/VERS/... until ENDT). Extracted to `re/air/skylight`, `re/air/coredisplay`.
- `tools/airc/airc.cpp` (build: `clang++ -std=c++17 -arch x86_64 tools/airc/airc.cpp -o build/airc/airc`):
  1. dlopen GPUCompiler's `libGPUCompiler.dylib` RTLD_GLOBAL (pulls `libLLVM.dylib`; the plugin imports
     `llvm::parseBitcodeFile` etc. from the flat namespace, as MTLCompilerService provides them).
  2. Parse the AIR with the LLVM C API (`LLVMParseBitcodeInContext2`; `LLVMPrintModuleToString` for `--ll`).
  3. Specialize function constants (`@name.MTL_FC_INIT_<idx>_<type>` in section "air.fc_initializer"):
     set initializer, not externally initialized, constant; `LLVMRunPasses("globalopt,function(instcombine)")`;
     replace `air.normalize_function_constant_predicate(c)` by `c != 0`; then sccp/instcombine/simplifycfg/adce/
     globaldce. Without this the plugin fails silently (all 9 uber/blur shaders use function constants).
  4. `MTLWriteAIRBitcodeToMemoryBuffer(mod, 4)` (libGPUCompiler): rewrites the module in the old bitcode
     format. libigc's LLVM is ~4.0/7.0 and cannot read AIR 2.8; the plugin's
     `AIRNTGetSupportedBitcodeVersion()` = 0xf3e, which MTLCompiler's `getSerializedModule` maps to
     MTLBitcodeVersion 4 (0xeda -> 3, 0x7919 -> 5, 0x7d17 -> 6).
  5. Plugin: `AIRNTInit()` (IGPluginCtx, 7 archs), `AIRNTGetSupportedArchs` -> cputype 0x1000015, ICL subtypes
     0x110807 (8A51 rev 7) and 0x110607 (8A5C); `AIRNTEmitExecutableImage(ctx, bc, size, 0, 0, subtype,
     scriptRootTable, 0, &reply, &replySize, &err)`. The script is an `Air::FunctionScript` flatbuffer and the
     argument is the ROOT TABLE pointer: field 2 = union type (1 vertex, 2 fragment, 3 compute, 5/6 visible),
     field 3 = stage table; an empty stage table gives defaults. Internally: `createDeviceWithSubType` ->
     MTLIGAccelDevice (static hw info, no IOKit) -> MTLIntelCompiler (dlopen libigc, dlsym CreateShaderCompilerAIR,
     CompileVS/PS/CSAIRFn, readBitcode, loadSplitBuiltinModuleFromFile, ...) -> `FunctionCtx` builds a 0x60-byte
     MTLIntelCompilerInput key (u32 type 0 VS / 2 PS / 3 CS, small option fields) ->
     `MTLCompilerBuildRequestWithSerializedBitcode` (legacy plugin API) -> libigc.
- Result: all 35 WindowServer/CoreDisplay shaders compile for ICL (9 with function constants, as all-0 and
  all-1 variants). Reply = {u32 1, u32 type (2 = PS), u32 0x10, u32 total} + serialized
  `SSerializedCompilerOutput<...>`; kernel pointers are offsets from reply+0x10. PS example
  (SimpleColorFragment): table at serialized 0x52f0: u32 1, u64 off SIMD8/16/32, u32 sizes 0xc0/0x140/0x240.
- New Gen11 patterns seen (not in the compute corpus): plane interpolation `(W) mad acc0:nf ...` then
  `mad dst acc0:nf ...` (NF type), `(W) mov dbg0.0 0 {Switch}`, `sendsc` render-target write with EOT,
  SIMD32 PS split into two SIMD16 RT writes.
- Kernel extraction (`tools/igcreply.py`): field offsets from AppleIntelICLGraphicsMTLDriver's
  `deserialize_elements_base<>`/`deserialize_elements<>` (pointer fields = offsets from reply+0x10;
  common: 0x8, 0x14, 0x20, 0x2c, 0x4f61, 0x50d8, 0x50e0, 0x50ec[3], 0x5110[3], 0x5134, 0x52c6) and
  `-[MTLIGFunctionVariant extractVS/PSCompilerOutput]`: VS kernel ptr 0x4f61 / u32 size 0x4f69; PS kernels
  ptr 0x52f8[3] (SIMD8/16/32) / sizes 0x5310[3]. Kernels are zero-padded to 64 bytes (trimmed).
  CS (`decodeCompilerOutputCS`) not mapped yet.
- `tools/airc/build_ws_corpus.sh` rebuilds everything (5 s): 46 compiles (function-constant shaders as
  all0/all1, plus unspecialized where the compiler accepts it: only UberCompositeVertex) -> 107 kernels
  in `re/kernels/ws` (9 VS, 98 PS). Without `--fc` airc leaves the module unspecialized.
- Translator additions for real VS/PS code (all verified; mutation switch each):
  * NF accumulator type (Gen11 only: Mesa allows NF iff ver == 11; IGA XE flags it): Apple's plane
    interpolation `(W) mad acc0:nf c0 dx a; mad dst acc0:nf dy b` -> both acc operands retyped `:f`
    (868 operands). Gen12 3-src accepts acc0:f (Apple's code already uses it; Mesa encodes MAD with acc
    on Gfx12). Precondition `checkNfAcc`: an NF value is only read as NF, in the same block, no implicit
    acc use in between. Only the extra internal precision is lost (Mesa computes this in fp32 too).
    `XLAT_TEST_MUTATE_NF=n` (retype to :hf).
  * `math.pow` -> `math.log t a; mul t t b; math.exp d t` (GED's TGL model, ged_model_tgl.cpp, uses the
    math-FC table without FDIV 9 and POW 10; Mesa sets `lower_fpow = ver >= 12`; Mesa's validator text
    "POW/FDIV not supported on Gfx12.5+" is looser than its own compiler). `XLAT_TEST_MUTATE_POW=n`.
  * Unreachable code dropped (`unreachableInsts`: reachability from entry over fall-through and label
    targets; stops after unpredicated EOT send / jmpi; any reachable register-target branch disables
    it). Case: unspecialized UberCompositeVertex has a 23-instruction stub after the EOT ending in
    `jmpi r1.0` (computed return; a64 byte read + write to 0x6E10CA2E... = debug/instrumentation code).
    Verifier recomputes the set and requires the same count. `XLAT_TEST_MUTATE_DCE=n` (drop a live inst).
- Result 2026-10-07: `tools/xlat/run_corpus.sh --mutants`: mtl OK 280 (gentool 69 known), ws OK 107,
  gentool 0 errors, 0 jmpi, all 34 mutants FAIL.
- **QuartzCore (CoreAnimation) added, 2026-10-07 late evening.** Its default.metallib is a universal
  Mach-O (0xCAFEBABE): an air64 slice (cputype 0x01000017, subtype 12) + precompiled applegpu slices, no
  Intel slice (Intel Macs compile the AIR at run time). 180 functions (119 PS, 37 VS, 24 CS).
  Findings while adding it:
  * **AIR downgrade is required**: libGPUCompiler `MTLDowngradeAIRModule(mod, VersionTuple, flags)`; the
    version argument is an llvm::VersionTuple word (major | minor << 32). The plugin's
    `AIRNTGetPreferredAIRArch` maps macOS 13 -> air64 subtype 9, 14 -> 10 (AIR 2.6) and nothing newer, so
    airc now downgrades to AIR 2.6 by default (`--air M.m|none`). Without it libigc hung (ScalarizeFunction
    zeroing ~150 GB) on a 5-instruction CS: AIR 2.8 `read_texture` takes a sampler operand. The SkyLight/
    CoreDisplay kernels came out byte-identical with and without the downgrade.
  * Function-constant specialization extended: `air.is_function_constant_defined` -> true;
    `air.normalize_function_constant_predicate(c)` -> `zext(c != 0)` (predicates computed from several
    constants in a static ctor are folded by the passes afterwards; 3 rounds).
  * Compute replies: the SCompilerOutputComputeShader struct's kernel pointers stay 0; the kernel comes as an
    Intel OpenCL-style program binary ("INTC" magic, patch tokens) after it -> igcreply.py uses oclbin.py.
  * The CS stage table field 1 (-> MTLIntelCompilerInput+0x24) gets `--max-threads` (default 1024).
  * Still failing to compile (24): 18 Apple-GPU-only shaders (tile_*, *_agx2, imageblock/tile memory),
    variable_blur compute (2), CoreAnimation `fixed_vert_*` (4, segfault in libigc's constant folder even
    after specialization; needs realistic function-constant values). build_ws_corpus.sh runs every
    compile under a 60 s watchdog.
  Translator changes forced by the new code (all verified + mutation switches):
  * fdiv/pow temporaries: the dst region itself when packed at any subregister (`(8|M8) r10.8:hf`), else
    unused GRFs, else **bytes dead after the instruction** (dword liveness of the Gen11 input, same analysis
    as the fused-EU pass; `deadTemp`). The verifier checks every temp against Gen11 liveness and that the
    fdiv temp never overlaps the dividend (`XLAT_TEST_MUTATE_TEMP=n` hands out a live temp).
  * NF check: implicit accumulator users (mac etc.) only conflict with NF values in the acc registers
    their channels map to (channel offset * type size / 32 B; Apple writes acc1 explicitly before a
    `mac (16|M16) :hf`).
  * jmpi -> goto: `flagBitsUniformCfg` proves predicate bits uniform across blocks (every path back
    reaches ONE full-width NoMask unpredicated condmod with scalar sources; looks through fused-EU guard
    save/restore pairs). `XLAT_TEST_MUTATE_UNIF=1` makes the translator side always say "uniform".
- Result: `tools/xlat/run_corpus.sh --mutants`: mtl OK 280 (gentool 69 known), ws OK 439 / 439
  (SkyLight 31 + CoreDisplay 4 + QuartzCore 174 compiles -> 439 VS/PS/CS kernels; gentool 12, the same
  `:uv` rule), 0 jmpi, all 38 mutants FAIL.
- Next for this corpus: realistic function-constant values (what WindowServer/CoreAnimation really
  use), real pipeline state in the FunctionScript stage tables (vertex descriptors, render-target formats),
  CoreImage/MPS for more compute.

### Compiler-plugin wrapper (milestone 5 prototype, offline) — 2026-10-07

- Translator as a library: `build/xlat/libxlat.dylib` (`tools/xlat/build.sh` builds it next to the tool),
  C entry `xlat_gen11_to_gen12(in, len, simd, &out, &outLen, &log)` -> 1 only if translated and verified.
- `tools/irisxe_plugin/plugin.cpp` -> `build/irisxe_plugin/libMTLIGCCompilerPlugin.dylib` (+ libxlat.dylib
  next to it). Exports the same 46 symbols as Apple's plugin; plain ones are naked tail-jump forwarders,
  `AIRNTEmitExecutableImage` and `MTLCompilerBuildRequestWithSerializedBitcode` call Apple's code and then
  replace the kernels in the reply (VS ptr 0x4f61/size 0x4f69, PS 0x52f8[3]/0x5310[3]; new kernels
  appended, padded to 64, size words updated). Any kernel that fails translation turns into a compile
  failure. Not handled yet (refused, never passes Gen11 code through): compute replies, the other AIRNT
  emitters (PipelineImage(s), DylibImage, BuiltinExecutableImage).
- Test: `build/airc/airc --plugin build/irisxe_plugin/libMTLIGCCompilerPlugin.dylib ...`
  (IRISXE_PLUGIN_LOG=1 logs each kernel). All WindowServer/CoreDisplay/CoreAnimation VS/PS compiles
  go through; the 431 extracted kernels are byte-identical to `run_corpus.sh` output (which now passes the
  same --simd as the wrapper: _ps8/16/32 -> 8/16/32, _vs -> 8).
- Open: how MTLCompilerService would load it at run time (plugin path comes from the driver; SSV/SIP
  questions are the user's decision at milestone 8); which entry point Tahoe's MTLCompiler uses for Intel.

## Lessons learned (keep these; earlier sessions lost work)

Process
- Sessions get cut off. Save to disk after every meaningful step and keep this file current; one earlier
  session's translator code was never written to disk and had to be redone.
- Before trusting a log of an earlier session, check the files on disk (timestamps, grep).
- A backup of `PLAN.md`, `HANDOFF.md`, `SOURCES.md`, `tools/` and `patches/` goes to
  `/Volumes/DATA/IrisXeMetal-backup/` on the USB stick (command in HANDOFF.md section 5).
- Full corpus check: `tools/xlat/run_corpus.sh --mutants`.

Environment (this Mac)
- No Homebrew. System Python is 3.9 (`.venv`, has capstone/lief/cmake/ninja). Mesa's generators need
  Python >= 3.10: `.venv312` (CPython 3.12 installed with uv into `build/python`, has mako).
- The default shell is zsh: an unquoted `$VAR` holding several flags is passed as ONE word. Put
  multi-flag builds in bash scripts with arrays (`tools/gentool/build.sh`).
- `ext/mesa` and `ext/igc` are shallow, sparse clones (no history). Add directories with
  `git sparse-checkout add <dir>` (directories only).
- IGA's `Operand` is not copyable; read the fields into locals before calling a `set*` on the same
  instruction.

Translator technique
- Validate the output three ways: re-decode, instruction-by-instruction equivalence with the Gen11
  original (incl. branch targets), and Mesa's `gen_validate`. Every new rewrite gets a verifier rule and
  a mutation switch that proves the rule fires.
- Flags: a predicate or condmod addresses bit (named subregister + channel), so channel offsets move
  the bits into the next subregister. Liveness must use this bit model, not register names.
- Fused EUs: the "off" thread re-joins only at branch targets/fall-throughs inside the divergent
  regions around an instruction; liveness at those points is what it can lose. Kernel-wide
  "live at any branch" is too conservative for large kernels.
- Scratch registers: a dword is only usable if dead at the window start, untouched in the window, and
  dead at every resume point; never reuse a run's save slot inside the run.
- Lookup tables keyed by register location must also include what the location stands for: one dword
  is reused for different purposes at different times.

## Milestones (each one is testable on its own)

0. **Tooling (done, except Lilu SDK build)**: KC dumper (`tools/kcdump.py`), static-analysis helper
   (`tools/kext.py`), shared-cache extractor (`tools/dsc_extract`), IGA for macOS (`build/iga`), Mesa
   gentool (`tools/gentool`), Mesa genxml + i915 sources in `ext/`, Intel PRM in `docs/prm-dg1`.
1. **Safe test loop**: (user has no spare stick; chosen 2026-10-07:) 1 GB FAT32 partition IRISXE on the same
   USB stick (DATA split; OPENCORE untouched), holding a separate test OpenCore that the normal OpenCore menu
   lists and chainloads; test config: WriteFlash false, AllowSetDefault false, marker boot-arg. Panic logs via
   OpenCore ApplePanic + OC DEBUG file logs. OpenCore cannot be chainloaded from OpenCore ("Found previous
   image"), so the test OC is started by a firmware entry (Boot0001 "IrisXe TEST", added from Linux with
   boot/linux-scripts/add-irisxe-boot-entry.sh, last in BootOrder). **Done 2026-10-07: dry run booted macOS via
   F12 -> IrisXe TEST.** See HANDOFF.md 2b.
2. **Accelerator attaches without panicking**: device-id spoof to an ICL id, `IrisXeAccel` fixes `getGPUInfo`,
   gets through `IntelAccelerator::start` with `-igfxvesa` display still in place.
3. **First GPU command executes**: an MI_STORE_DATA_IMM batch on the render engine via Apple's execlist path
   (Gen12 CSB parsing patched). Proves the kernel side works.
4. **ISA translator (offline, no hardware risk)**: Gen11 binary -> IGA IR -> legalize for Gen12 ->
   encode for TGL with automatic SWSB. **Feature-complete for the 280-kernel corpus (2026-10-07)**; next: a
   second corpus of real Metal VS/PS/CS from Apple's libigc (see "Next: second corpus").
5. **Metal compute**: a command-line Metal compute test (buffer add) runs correctly on the GPU.
   Needs translator hooked into the compile path plus compute-walker / interface-descriptor fixes.
6. **Metal render**: triangle test; 3DSTATE packet fixes; surface state; depth/stencil; no compression (disable CCS).
7. **Display**: ICL framebuffer lights the eDP panel (handoff goal 1); brightness; sleep.
8. **WindowServer on Metal**: requires installing the hooks system-wide (root patch, SIP partly off). Decide later.

## Rules for this project

- Never inject experimental kexts from the USB stick's OpenCore. The stick stays known-good.
- Every hardware test has an automatic recovery path (watchdog reboot / fallback boot entry).
- Changes to SIP or the sealed system volume are the user's decision, made explicitly at milestone 8.

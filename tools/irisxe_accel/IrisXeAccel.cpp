// IrisXeAccel: Lilu plugin that lets Apple's Ice Lake accelerator (AppleIntelICLGraphics, IntelAccelerator) start on
// the Tiger Lake iGPU. Milestone 2 ("accelerator attaches without panicking"); see PLAN.md "Milestone 2 design".
//
// Prerequisites in the test OpenCore (IRISXE only): IGPU device-id spoofed to 0x8A50 (matched by the accelerator but
// not by the ICL framebuffer, so VESA keeps the display) and boot-args -allow3d (TGL revision 1 counts as a
// pre-production ICL stepping) and -disablegfxfirmware (never load ICL GuC/HuC firmware on TGL).
//
// What it does:
//  1. getGPUInfo: Apple counts subslices as popcount(~reg[0x913C]) over 32 bits (ICL: a subslice DISABLE mask with
//     the unused upper bits set). On TGL 0x913C is GT_DSS_ENABLE (0x1f here) -> 27 subslices -> "Unsupported ICL
//     Sku" panic. The single load `mov ecx, [rax+0x913c]` becomes `mov ecx, <ICL-style mask>; nop` (default 6
//     subslices = the "ICL 1x6x8 LP" SKU, which is also what TGL's FUSE2 SKU field (9) selects).
//  2. IntelAccelerator::start: stage gate, GraphicsSchedulerSelect = 5 (host execlists, no GuC), status report.
//     If the getGPUInfo patch is not in place, start is refused (never run into the known panic).
//  3. IOGraphicsAccelerator2::newUserClient: refuses every user-space client of IntelAccelerator below stage 2, so
//     nothing (Metal, WindowServer, VideoToolbox) can submit GPU work yet. Metal/GL/GVA plugin properties are also
//     removed from the accelerator so user space does not try.
//  4. HEADLESS (2026-10-09): on this box the accelerator starts fine and the GPU retires work, but when WindowServer
//     brings up the display, IOAcceleratorFamily2 adopts the (VESA) framebuffer into an IOAccelDisplayPipe and
//     IOAccelDisplayPipe::display_change_handler event 2 never completes (no real ICL framebuffer behind the pipe) ->
//     WindowServer never publishes com.apple.windowserver.active, every GUI client spins on WaitForWindowServerPort,
//     the machine is stuck on the verbose console. Proven from logs: start() returns 1, GPUWrangler registers the IG
//     GPU, then display_change_handler event<1> completes / event<2> hangs; a normal (no-accel) boot never loads
//     IOAcceleratorFamily2 and reaches the desktop. gRefused==0: WindowServer never even reached newUserClient, so
//     stage=2 would not have helped. Fix: keep the accelerator (for compute) but make it HEADLESS so no display pipe
//     is built. IOAccelDisplayMachine::found_framebuffer only creates a pipe while pipe_index < [accel+0xcb0]
//     (a max-display-pipe count that initializeConfigStructure hard-sets to 1 during start). headless=1 hooks
//     found_framebuffer to return false (its own "no room" path); headless=2 zeroes [accel+0xcb0] after start.
//
// Boot-args: irisxeaccel=0 (start refused: Apple's code never touches the GPU) | 1 (default: start runs, clients
//            refused) | 2 (clients allowed: later milestones); irisxeaccel-ss=1|4|6|8 (subslices reported, default 6);
//            -irisxeacceloff disables the plugin (Lilu).
//            irisxeaccel-delay=<ms> pause before each logged step of IntelAccelerator::start (default 2000, 0 = none).
//            irisxe-headless=0 (off: adopt the display pipe — hangs WindowServer) | 1 (default: refuse
//            found_framebuffer) | 2 (zero the max-display-pipe count after start). Keeps the accelerator for compute.
//            irisxe-client=<procname> (default "irisxemtl"): at stage 2, only a process with this name may open an
//            IntelAccelerator user client (so WindowServer/system stay off the Intel GPU and the desktop can't
//            re-hang while we test one tool). "all" = allow any process.
//            irisxe-fixps=1: at each render submit, rewrite Metal's known Gen11 internal PS in place with their Gen12
//            translations (psblobs.h, Step 2; trail lines "FIXPS"). Default 0 = off. Also dumps each render batch
//            (fixbatch*.bin) and any unknown internal PS (fixunk*.bin).
//            irisxe-fixnullps=1: Step 3 experiment -- repoint the first primitive's null-KSP PS dispatch to the user
//            fmain of the same width (trail "FIXNULL"); isolates a garbage shader dispatch from a 3D command stall.
//            irisxe-skipclear=1: Step 3 c2 -- NOP the first 3DPRIMITIVE (the clear) per render batch (trail
//            "SKIPCLEAR"); tests whether the wedge is specific to the clear draw or hits every 3D primitive.
//            irisxe-pctest=1: Step 3 c2 -- strip the stall bits from every render-batch PIPE_CONTROL (trail "PCTEST");
//            tests whether the post-draw pipeline-idle wait hangs vs the draw never retiring.
//            irisxe-urbfix=1: translate the legacy 3DSTATE_URB_VS/HS/DS/GS block -> all four Gen12 3DSTATE_URB_ALLOC_*
//            via a relocated 2nd-level batch (trail "URBFIX"); pairs with l3fix. irisxe-urbscope=<ctxid> (default 6)
//            restricts it to one render context so the system contexts (WindowServer) are not wedged; 0 = all.
//            irisxe-l3fix=1: Step 3 ROOT FIX -- retarget Apple's Gen11 L3 split write (MI_LRI L3CNTLREG 0x7034) to the
//            Gen12 L3ALLOC register 0xB134 with a validated TGL split (trail "L3FIX"); without it the URB/push-constant
//            area is never allocated on TGL and every 3D draw hangs in the vertex/URB stage.
//            irisxe-dsfix=1: Step 3 render FIX -- TGL Wa_1409600907: OR Depth Stall (dw1 bit13) into every render-batch
//            PIPE_CONTROL that flushes the depth cache without it (trail "DSFIX"); the CS wedges on such a flush on Gen12
//            (Apple's ICL driver omits the stall). Scoped by irisxe-urbscope like urbfix. Pair with fixps/l3fix/urbfix.
//            irisxe-depthfix=1: Step 3 render FIX -- repack Apple's Gen9/11-layout 3DSTATE_DEPTH_BUFFER into the Gen12
//            layout (format, width/height/LOD, array element/depth moved); Gen12 otherwise reads format 0 and a
//            2041x511 surface for a 256x256 D32_FLOAT (trail "DEPTHFIX"). HiZ is left on. Scoped by irisxe-urbscope.
//            irisxe-stencilfix=1: Step 3 render FIX -- rebuild an enabled Gen9/11 5-dw 3DSTATE_STENCIL_BUFFER as the
//            Gen12 8-dw command (type/size/stencil-write from the preceding DEPTH_BUFFER), relocated via a 2nd-level
//            batch (trail "STENCILFIX"). Must run before depthfix (reads the Gen11 depth fields). Scoped by urbscope.
//            Y-major pitch align(w,128); when that would overrun Apple's W-major allocation the stencil moves to a
//            kext-owned 16 MB pool mapped at GPU VA 0x7f8000000000 (else NULL). =2: Apple's pitch, unchecked.
//            irisxe-ccsfix=1: Step 3 render FIX -- disable the RT's Ice-Lake-style CCS compression (RENDER_SURFACE_STATE
//            Auxiliary Surface Mode -> AUX_NONE, zero aux/clear-value addrs) and clear 3DSTATE_PS RT-fast-clear so Gen12
//            never walks the unprogrammed AUX translation table (the EIR=4 page-fault hang). Scoped by irisxe-urbscope.
//            irisxe-clearfix=1: Step 3 render FIX -- CPU-side clear (pairs with ccsfix): for a batch with a fast clear,
//            fill that draw's render target with the clear colour read from its clear-value address and NOP its
//            3DPRIMITIVE, since the fast clear has no PS once CCS is off (trail "CLEARFIX"). Scoped by irisxe-urbscope.
// Results: property "IrisXeAccel" on the IGPU PCI device (ioreg -r -n IGPU -l) and log lines "IrisXeAccel: ..." both
// on the verbose boot screen (IOLog) and in the unified log (os_log; IOLog is not persisted on Tahoe):
//   /usr/bin/log show --last boot --predicate 'eventMessage CONTAINS "IrisXeAccel"'
// Every step of IntelAccelerator::start is logged on entry/exit; on the start thread each entry is followed by a pause
// so the line reaches disk before the step runs. The unified log still lost ~50 s before the hard resets of accel1/2,
// so the start thread also appends every event to /private/var/log/IrisXeAccel.log with IO_SYNC + fsync (survives a
// reset; read it with `cat /var/log/IrisXeAccel.log` in the next boot).

#include <Headers/plugin_start.hpp>
#include <sys/sysctl.h>
#include <Headers/kern_api.hpp>
#include <Headers/kern_patcher.hpp>
#include <Headers/kern_util.hpp>
#include <IOKit/IOService.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOUserClient.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <libkern/c++/OSBoolean.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <os/log.h>
#include <sys/vnode.h>
#include <sys/fcntl.h>
#include <sys/mount.h>
#include <stdarg.h>

#include <sys/proc.h>
// get_bsdtask_info is a kernel export but not declared in the CLT kernel headers; proc_pid/proc_name come from above.
extern "C" void *get_bsdtask_info(task_t);

// Physical-memory reads for the Step-1c PPGTT walker (exported by the kernel, undeclared in the CLT headers). The GPU
// MMU walks its page tables straight out of system RAM, so ml_phys_read_* lets us follow that same 4-level walk from a
// context's PML4 root to the live ring / batch / instruction-heap pages. Read-only here (writes exist too, for Step 2).
extern "C" unsigned long long ml_phys_read_double_64(unsigned long long paddr);
// Step 2 writes the translated internal PS straight into the instruction heap's phys pages (fixInternalPs).
extern "C" void ml_phys_write_double_64(unsigned long long paddr, unsigned long long data);
// Step 3 experiment (irisxe-fixnullps): repoint a null-KSP (garbage) PS dispatch by poking a 32-bit KSP in the batch.
extern "C" void ml_phys_write_word_64(unsigned long long paddr, unsigned int data);

#include "psblobs.h"   // generated by gen_psblobs.py: Metal-internal PS, Gen11 bytes + Gen12 translations

// Same text on the verbose boot screen (IOLog) and in the persisted unified log (os_log). No %s in fmt: os_log would
// redact it; strings go through logStr.
#define XLOG(fmt, ...) do { \
	IOLog("IrisXeAccel: " fmt "\n", ##__VA_ARGS__); \
	os_log(OS_LOG_DEFAULT, "IrisXeAccel: " fmt, ##__VA_ARGS__); \
} while (0)

namespace {

const char *pathICL[] {"/System/Library/Extensions/AppleIntelICLGraphics.kext/Contents/MacOS/AppleIntelICLGraphics"};
const char *pathAccel2[] {"/System/Library/Extensions/IOAcceleratorFamily2.kext/Contents/MacOS/IOAcceleratorFamily2"};

KernelPatcher::KextInfo kexts[] {
	{"com.apple.driver.AppleIntelICLGraphics", pathICL, arrsize(pathICL), {}, {}, KernelPatcher::KextInfo::Unloaded},
	{"com.apple.iokit.IOAcceleratorFamily2", pathAccel2, arrsize(pathAccel2), {}, {}, KernelPatcher::KextInfo::Unloaded},
};
enum { KextICL, KextAccel2 };

const char *symGetGPUInfo = "__ZN16IntelAccelerator10getGPUInfoEv";
const char *symStart = "__ZN16IntelAccelerator5startEP9IOService";
const char *symNewUserClient = "__ZN22IOGraphicsAccelerator213newUserClientEP4taskPvjPP12IOUserClient";
// IOAccelDisplayMachine::found_framebuffer(IOFramebuffer*): adopts a framebuffer into a display pipe. Hooked so the
// accelerator never drives the display (headless): see note 4 in the header.
const char *symFoundFramebuffer = "__ZN21IOAccelDisplayMachine17found_framebufferEP13IOFramebuffer";
// Local (file-static) symbol in AppleIntelICLGraphics; present in the kext symtab so Lilu can route it.
const char *symCsbValidate = "__ZL27ContextStatusBufferValidateRK15IGHwCsExecList5PK28SGfxContextStatusBufferEntry";
const char *symProcessCsb = "__ZN26IGHardwareCommandStreamer526processContextStatusBufferEj";
// Diagnostics for the submission investigation (irisxe-tracetail=1): log the ring HEAD/TAIL/START/CTL written into
// the context image, so we can see whether the submitted context actually has work (TAIL>HEAD) with a valid ring.
const char *symUpdateRingTail = "__ZN17IGHardwareContext14updateRingTailEj";
const char *symGetVA = "__ZNK20IGSharedMappedBuffer17getVirtualAddressEv";

// getGPUInfo (Tahoe 26.7.1) reads three fuse registers whose values decide the SKU. On TGL Apple's SafeForceWake
// does not reliably wake the GT, so these come back 0 -> NumSlices 0 / no SKU case -> "Unsupported ICL Sku" panic
// (confirmed: Kernel-2026-10-08-104055.panic, getGPUInfo+0x556). We replace each MMIO read with an equal-length
// instruction that loads this chip's real value (from IrisXeProbe), so the SKU resolves to "ICL 1x6x8 LP"
// regardless of forcewake. Simulated against Apple's exact decision tree: NumSlices 1, NumSubSlices 6, EU/SS 8,
// 48 EUs, SKU 9. Each `find` is the whole read instruction (unique in getGPUInfo) and is also checked at `off`.
struct FusePatch { const char *name; size_t off; uint8_t len; uint8_t find[7]; uint8_t repl[7]; };
FusePatch gFuse[] {
	// mov r13d, [rax+0x9138] -> mov r13d, 1 ; nop        (GT_SLICE_ENABLE: NumSlices = popcount&0xff = 1)
	{"slices 0x9138", 0x57, 7, {0x44,0x8b,0xa8,0x38,0x91,0x00,0x00}, {0x41,0xbd,0x01,0x00,0x00,0x00,0x90}},
	// mov ecx,  [rax+0x913c] -> mov ecx, <mask> ; nop    (GT_DSS_ENABLE read as ICL subslice-disable mask; set at start)
	{"dss 0x913c",    0x5e, 6, {0x8b,0x88,0x3c,0x91,0x00,0x00},      {0xb9,0xc0,0xff,0xff,0xff,0x90,0x00}},
	// mov r15d, [rax+0x9120] -> mov r15d, 0x90000004 ; nop  (FUSE2: SKU = >>28 = 9 = 1x6x8 LP)
	{"sku 0x9120",    0x76, 7, {0x44,0x8b,0xb8,0x20,0x91,0x00,0x00}, {0x41,0xbf,0x04,0x00,0x00,0x90,0x90}},
};
enum { FuseSlices, FuseDss, FuseSku };

// IntelAccelerator fields written by getGPUInfo (offsets from its disassembly, Tahoe 26.7.1)
struct Field { uint32_t off; const char *name; };
const Field kFields[] {
	{0x1150, "Sku"}, {0x1188, "NumSubSlices"}, {0x118c, "SubSliceFuse"}, {0x1190, "NumSlices"},
	{0x11a0, "EUPerSubSlice"}, {0x1154, "EUCount"}, {0x1180, "RP0MHz"}, {0x1184, "RPnMHz"},
	{0x1198, "L3Banks"}, {0x11bc, "TimestampHz"},
};

uint32_t gStage = 1;
uint32_t gSubSlices = 6;
uint32_t gDelayMs = 2000;
uint32_t gHeadless = 1;        // 0 off, 1 refuse found_framebuffer, 2 zero [accel+0xcb0] after start
uint32_t gHeadlessHits = 0;
// Stage-2 client gate: only a process whose name matches gClientName may open an IntelAccelerator user client, so the
// system (WindowServer etc.) stays off the Intel GPU and cannot re-hang the desktop while we test. "all" = allow any.
char gClientName[32] = "irisxemtl";
// Offset of the max-display-pipe count inside IOGraphicsAccelerator2 (initializeConfigStructure stores 1 there;
// found_framebuffer builds a pipe only while pipe_index < this). IntelAccelerator derives from it base-first.
constexpr uint32_t kMaxPipesOff = 0xcb0;
thread_t gStartThread = nullptr;
uint32_t gStepCount = 0;
uint32_t gRouted = 0;
bool gPatchOK = false;
mach_vm_address_t gGetGPUInfo = 0;
mach_vm_address_t orgStart = 0;
mach_vm_address_t orgNewUserClient = 0;
mach_vm_address_t orgFoundFramebuffer = 0;
mach_vm_address_t orgCsbValidate = 0;
mach_vm_address_t orgProcessCsb = 0;
// idle->active is resolved and called directly (always safe: it only writes the slot). element-switch and
// active->idle are ROUTED through guarded wrappers (orgElementSwitch / orgActiveToIdle hold Apple's originals), so
// both our synth path AND Apple's own processContextStatusBuffer loop (mode 3) are protected from the null slot.
mach_vm_address_t addrIdleActive = 0;
mach_vm_address_t orgElementSwitch = 0, orgActiveToIdle = 0, orgPreempted = 0;
mach_vm_address_t orgSubmitExecList = 0;
bool gStarted = false;          // set true after Apple's IntelAccelerator::start returns
mach_vm_address_t orgUpdateRingTail = 0;
mach_vm_address_t addrGetVA = 0;
uint32_t gTraceTail = 0;        // irisxe-tracetail=1: record ring HEAD/TAIL/START/CTL from the context image
uint32_t gCsbBoot = 0;          // irisxecsb-boot=<mode>: CSB mode until start returns (0 = same as irisxecsb)
void gtInstall();
uint8_t *gAccel = nullptr;      // the IntelAccelerator (MMIO base at +0x1270) for the register snapshots
uint32_t gLastDw0[6], gLastDw1[6];   // per HWSP slot: last entry we already translated (avoid reprocessing)

// ---- Step 1 (render): read-only LRC dump at submit --------------------------------------------------------------
// irisxe-dumpisa=N: SYNCHRONOUS capture of the first N post-start submits. For each, memcpy the context image (the
// LRC: PPHWSP page + register-state page, which holds RING_HEAD/TAIL/START/CTL *and* the PPGTT root PML4/PDP that
// programs the GPU MMU) plus the raw IGHardwareContext head, and write it to a file RIGHT THERE in the submit hook,
// before the original submitExecList runs -> the dump is on disk + fsync'd before the GPU ever executes the batch,
// so it survives even if that batch faults and Apple's fault-recovery path panics within the next millisecond (an
// async 100 ms flusher loses that race; proven 2026-10-25, boot C). Pure memcpy of buffers that are already CPU-mapped
// (context image via the proven ctx+0x98 -> getVirtualAddress path; ctx is a live object) + a blocking vnode write on
// a thread context (submitExecList runs on the start thread / interrupt workloop, never primary interrupt). Default
// 0 = entirely inert. ANY context's LRC reveals the register-state layout + PPGTT-root format needed offline, so we
// capture the benign COMPUTE path (never faults), not the faulting render -> no wedge, no panic. The result is the
// PML4 base + RING_BUFFER_START needed to build the Step-1c PPGTT walker that reads the live instruction heap.
uint32_t gDumpIsa = 0;
constexpr uint32_t kLrcCopy = 0x2000;   // LRC floor: PPHWSP page + register-state page (covers ring regs + PDP/PML4)
constexpr uint32_t kCtxCopy = 0x100;    // raw IGHardwareContext head (to spot the ring/resource-list pointer fields)
uint8_t gDumpBuf[kLrcCopy + kCtxCopy];
volatile SInt32 gDumpBusy = 0;          // 0 free, 1 held: serializes the single staging buffer across engines
uint32_t gDumpDone = 0;                 // dumps written so far (guarded by gDumpBusy); also the file sequence number
// Step 1c walk staging per RCS dump: [0x0000 PML4 root][0x1000 ring page][0x2000 batch, 4 pages][0x6000 instr heap,
// 8 pages from Instruction Base]. The wide batch/heap windows mean one (possibly panic-inducing) render-test boot
// captures the whole command stream + every shader stage's ISA, whichever KSP faults. Reused under gDumpBusy (same
// critical section as gDumpBuf), so one static buffer is safe. Decoded offline from .walk<seq>.bin via decode_walk.py.
constexpr uint32_t kWalkBatchPg = 4, kWalkHeapPg = 8;
uint8_t gWalkBuf[0x2000 + (kWalkBatchPg + kWalkHeapPg) * 0x1000];  // 0xE000

// ---- Step 2 (render): irisxe-fixps=1 rewrites Metal's Gen11 internal PS in place at submit (fixInternalPs) --------
// Default 0 = inert. Uses gWalkBuf under gDumpBusy, so it composes with irisxe-dumpisa (dump first, then patch).
uint32_t gFixPs = 0;
uint32_t gFixUnkDumpCap = 8, gFixUnknownCap = 24;   // debug.irisxe_unkdumpcap / unklogcap: re-arm the two caps below
uint32_t gFixSeq = 0, gFixPatched = 0, gFixUnknown = 0;   // trail line number, kernels patched, unknown lines logged
uint32_t gFixUnkDumped = 0;                               // unknown-PS blobs written to /var/log (capped)
uint32_t gFixDumped = 0;
uint32_t gFixDumpCap = 32;   // debug.irisxe_fixdumpcap: raise it past debug.irisxe_fixdumped to re-arm batch dumps                                  // whole render batches (batch+heap) dumped to /var/log (capped)
volatile uint32_t gFixBusySkip = 0;                       // render submits that found gDumpBusy taken (not checked)
uint32_t gFixBusyWaited = 0;                              // render submits that waited for gDumpBusy and got it
uint32_t gFixWaitUs = 50000;                              // debug.irisxe_fixwaitus: how long a render submit waits for it
SYSCTL_UINT(_debug, OID_AUTO, irisxe_fixwaitus, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFixWaitUs, 0,
			"IrisXe: max us a render submit waits for the fixers' staging buffers before going out unchecked (0 = old skip)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_fixbusyskip, CTLFLAG_RD | CTLFLAG_ANYBODY, const_cast<uint32_t *>(&gFixBusySkip), 0,
			"IrisXe: render submits that went out UNCHECKED (staging buffers busy)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_fixbusywaited, CTLFLAG_RD | CTLFLAG_ANYBODY, &gFixBusyWaited, 0,
			"IrisXe: render submits that waited for the staging buffers");
// Step 3 isolation experiment: irisxe-fixnullps=1 repoints the first render primitive's null-KSP (en=010, KSP=0 ->
// garbage before the first real shader) PS dispatch to the user fmain of the SAME width in the SAME batch, a known
// valid Gen12 kernel (offsets below). If the wedge clears, the null-KSP dispatch was the fault (shader-level); if not,
// the stall is in the 3D command pipeline (candidate b). Default 0 = inert.
uint32_t gFixNullPs = 0, gFixNullDone = 0;
uint32_t gFaultProbeCap = 12;   // debug.irisxe_faultprobecap: raise past debug.irisxe_faultprobed to re-arm
uint32_t gFaultProbed = 0;                                // render batches whose resource VAs we logged (capped)
// Step 3 candidate c2 isolation: irisxe-skipclear=1 NOPs the FIRST 3DPRIMITIVE (the full-screen draw-based clear) in
// each render batch, to test whether the wedge is specific to that clear primitive or hits every 3D draw. Default 0.
uint32_t gSkipClear = 0, gSkipClearDone = 0;
// Step 3 candidate c2 test: irisxe-pctest=1 strips the STALL bits (CS Stall 0x100000, Stall-at-Pixel-Scoreboard 0x2,
// Depth Stall 0x2000) from every PIPE_CONTROL in a render batch, leaving the cache flushes. If the draw is only
// blocked by the pipeline-idle wait, the ring then retires (and the RT flush may make pixels visible); if the draw
// itself never finishes, it still wedges. Default 0.
uint32_t gPcTest = 0, gPcTestDone = 0;
constexpr uint32_t kPcStallBits = 0x00100000u | 0x2u | 0x2000u;
// Step 3 candidate FIX: irisxe-urbfix=1 translates Apple's legacy Gen8-11 3DSTATE_URB_VS/HS/DS/GS (0x7830-0x7833) into
// the Gen12 3DSTATE_URB_ALLOC_VS/HS/DS/GS (0x7858-0x785b) the TGL hardware needs to allocate the URB. Without it the
// vertex stage gets no URB and every draw hangs (re HANDOFF Step 3). Mesa genX(emit_urb_config) emits ALL FOUR ALLOC
// on GFX_VER>=12, and the data proves it: a VS-only rewrite (HS/DS/GS NOP'd) wedges the CS on the very next command
// after the block (push-const alloc / STATE_BASE_ADDRESS), so the whole Gen12 URB_ALLOC set must be present. Four
// ALLOC cmds are 12 dw and the legacy block is 8 dw, so they don't fit in place: relocate them (+ MI_BATCH_BUFFER_END)
// into free padding past the batch's MI_BATCH_BUFFER_END and replace the legacy block with a 2nd-level
// MI_BATCH_BUFFER_START that calls into them, NOP'ing the 5 leftover legacy dwords. See urbFix() for the mechanics.
// irisxe-urbscope=<ctxid> (default 6, the render-test context) restricts the rewrite to that one context: URB is
// global pipelined state and patching the system render contexts (WindowServer etc., ctx 8/a/b/c) wedges them too, so
// the desktop stays out of it during testing. Set irisxe-urbscope=0 to patch every render context.
uint32_t gUrbFix = 0, gUrbFixDone = 0, gUrbScope = 6;
// Step 3 ROOT-CAUSE FIX: irisxe-l3fix=1 retargets Apple's legacy Gen11 L3 split write. The render batch does
// MI_LOAD_REGISTER_IMM to L3CNTLREG = 0x7034 (value 0xa0000420), the Gen8-11 L3 control register. Gen12/TGL EXCLUDES
// 0x7034 and allocates L3 via L3ALLOC = 0xB134 (verified: Mesa gen120.xml). So on TGL the L3 is never partitioned ->
// the URB and 3DSTATE_PUSH_CONSTANT_ALLOC get no space -> every 3D draw hangs in the vertex/URB stage (INSTDONE bit21);
// compute is unaffected (no URB). Fix: rewrite the LRI to reg 0xB134, value 0xD0000020 = Mesa's validated TGL config
// tgl_l3_configs[1] {URB=16 ways, All=104 ways} packed into L3ALLOC (URB bits7:1, All bits31:25, full-way bit9 off).
uint32_t gL3Fix = 0, gL3FixDone = 0;
// Step 3 render FIX: irisxe-dsfix=1 applies Tiger Lake Wa_1409600907 -- any PIPE_CONTROL that flushes the depth cache
// (dw1 bit0 = Depth Cache Flush Enable) MUST also set Depth Stall (dw1 bit13 = 0x2000). Apple's Ice Lake driver omits
// it (ICL predates the Wa), so on Gen12 the command streamer wedges right after each such flush. Verified: every
// recorded hang parks at a rule-breaking PIPE_CONTROL + 0x18 (40b8a000 +0xe44/+0x1198, 40e7f000 +0x48c/+0x7e0; two per
// render batch), and INSTDONE bit21 = CS Done means the draws DID retire -- only the CS is stalled on the flush. Fix:
// OR in Depth Stall (one in-place dw1 poke, no relocation). Mesa refs: mesa_defs.json Wa_1409600907 lists TGL;
// gen120.xml Depth Cache Flush = dw1 bit0, Depth Stall = dw1 bit13. Scoped by gUrbScope (ctx6 default) like urbfix.
uint32_t gDsFix = 0, gDsFixDone = 0;
// irisxe-hdcfix=1: Gen12 compute->compute visibility. Apple's ICL driver separates dependent dispatches with
// PIPE_CONTROL(DC Flush | CS Stall | Texture Cache Invalidate), but on Gen12 a DC flush does not wait for data-port
// (HDC) writes still in flight -- Mesa (anv_private.h): "HDC_PIPELINE_FLUSH is a precise way to ensure prior data
// cache work has completed. Available on Gfx12+"; iris maps every DATA_WRITE flush to it. Without it the next walker
// reads stale texels/buffers (fwtest --cs-dep: write->sample->read in one command buffer sees the previous round;
// MPS multi-pass blur = garbage on first use). Fix: (1) every PIPE_CONTROL with DC Flush (dw1 bit5) also sets HDC
// Pipeline Flush (dw0 bit9, a Gen12-only field, reserved on Gen11); (2) in batches that hold a GPGPU_WALKER, a
// PIPE_CONTROL with Texture Cache Invalidate (dw1 bit10) also sets CS Stall (dw1 bit20) -- "Requires stall bit ([20]
// of DW) set for all GPGPU Workloads" (SKL+ PRM, Mesa anv/iris). Runs LAST: (1) changes the 0x7a000004 header the
// other PIPE_CONTROL fixers match on.
uint32_t gHdcFix = 0, gHdcFixDone = 0;
// debug.irisxe_pcexp (sysctl, writable by ANY user, so one boot can try every combination; boot-arg irisxe-pcexp
// sets the start value): extra Gen12 flush experiments in compute->compute sync, applied by hdcFlushFix.
//   1  DC flush         -> + HDC Pipeline Flush (dw0 bit9)       [= hdcfix part 1]
//   2  GPGPU TC inval   -> + CS Stall (dw1 bit20)                [= hdcfix part 2]
//   4  TC inval         -> + L3 Read-Only Cache Invalidate (dw0 bit10)
//   8  DC flush         -> + L3 Fabric Flush (dw1 bit30)
//   16 DC flush         -> + Tile Cache Flush (dw1 bit28)
//   32 DC flush         -> + Flush LLC (dw1 bit26)
//   64 GPGPU CS-stall PC-> + DC flush + HDC flush (every stalling PIPE_CONTROL in a compute batch flushes data)
//   128 GPGPU_WALKER    -> + MEDIA_STATE_FLUSH after it (Mesa iris gfx<12.5 emits one after every walker;
//                          Apple's ICL batches have none) -- walker relocated to a 2nd-level block. FAILS in practice:
//                          Apple appends submissions back to back in one batch buffer, so there is no zero padding.
//   256 in place: Apple follows every walker with TWO identical PIPE_CONTROLs (dw1 001044a0, same dummy post-sync
//                          write to 0x40000010); the first becomes MEDIA_STATE_FLUSH + 4 MI_NOOP, the second still
//                          flushes + stalls. (fwtest --cs-dep: the read walkers otherwise OVERLAP the write walker:
//                          only last-round/this-round values appear, the correct ones scattered in later rows.)
//   512 like 256, with MEDIA_STATE_FLUSH "Flush to GO" (dw1 bit7)
//   1024 both post-walker PIPE_CONTROLs + Generic Media State Clear (dw1 bit16), as Apple's end-of-batch PC has
//   2048/4096/8192: the first post-walker PC slot -> MI_LOAD_REGISTER_IMM of Gen12 render-engine workarounds that
//        Apple's ICL driver never programs (Linux i915 intel_workarounds.c rcs_engine_wa_init, tgl):
//        2048 ROW_CHICKEN2 0xe4f4 |= DISABLE_EARLY_READ bit14 (Wa_1606931601)
//        4096 ROW_CHICKEN2 DISABLE_EARLY_READ + SAMPLER_MODE 0xe18c ENABLE_SMALLPL bit15 (Wa_1406941453)
//        8192 ROW_CHICKEN2 DISABLE_EARLY_READ|PUSH_CONST_DEREF_HOLD_DIS bit8 (Wa_1409804808)
//             + ROW_CHICKEN4 0xe48c DISABLE_TDL_PUSH bit9 (Wa_14010229206)
//        (masked registers: value = bits | bits<<16). fwtest --cs-dep: a compute write to a Y-TILED texture is not
//        seen by the next walker's sampler reads in the same batch (linear textures, buffers fine; no PIPE_CONTROL
//        bit helps; a batch boundary does).
uint32_t gPcExp = 0, gPcExpDone = 0;
// debug.irisxe_pcor1 / debug.irisxe_pcor0 (sysctl, any user): raw bits ORed into dw1 / dw0 of every STALLING
// (CS Stall, dw1 bit20) PIPE_CONTROL in a GPGPU_WALKER batch -- generic sweep of the Gen12 flush/invalidate bits that
// Apple's between-batch ring PIPE_CONTROLs (10105021 / 00104598) set but its in-batch ones do not.
uint32_t gPcOr1 = 0, gPcOr0 = 0;
// Runtime register probe/poke from user space (sysctls, any user; fwtest --regread / --cs-dep with IRISXE_LRI):
// in GPGPU batches, the redundant first post-walker PIPE_CONTROL slots (6 dw each) become
//   walker 0: MI_LOAD_REGISTER_IMM debug.irisxe_lrireg = debug.irisxe_lrival   (if lrireg != 0)
//   next free walker: MI_STORE_REGISTER_MEM debug.irisxe_srmreg -> PPGTT VA (irisxe_srmhi:irisxe_srmlo)  (if srmreg)
// so a test can read any engine register into its own buffer and try a register setting between two walkers,
// without a reboot. Used to find the L3/HDC configuration that makes Y-tiled compute writes visible.
uint32_t gLriReg = 0, gLriVal = 0, gSrmReg = 0, gSrmLo = 0, gSrmHi = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_lrireg, CTLFLAG_RW | CTLFLAG_ANYBODY, &gLriReg, 0, "IrisXe: LRI register");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_lrival, CTLFLAG_RW | CTLFLAG_ANYBODY, &gLriVal, 0, "IrisXe: LRI value");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_srmreg, CTLFLAG_RW | CTLFLAG_ANYBODY, &gSrmReg, 0, "IrisXe: SRM register");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_srmlo, CTLFLAG_RW | CTLFLAG_ANYBODY, &gSrmLo, 0, "IrisXe: SRM address lo");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_srmhi, CTLFLAG_RW | CTLFLAG_ANYBODY, &gSrmHi, 0, "IrisXe: SRM address hi");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_pcor1, CTLFLAG_RW | CTLFLAG_ANYBODY, &gPcOr1, 0, "IrisXe: OR into GPGPU stalling PIPE_CONTROL dw1");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_pcor0, CTLFLAG_RW | CTLFLAG_ANYBODY, &gPcOr0, 0, "IrisXe: OR into GPGPU stalling PIPE_CONTROL dw0");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_pcexp, CTLFLAG_RW | CTLFLAG_ANYBODY, &gPcExp, 0, "IrisXe Gen12 PIPE_CONTROL experiments");
uint32_t gDepthFix = 0, gDepthFixDone = 0;
// debug.irisxe_tracebatch=1: a trail line before every fixer step of every batch. Queued (see trail), so the last
// <= 100 ms before a hard freeze can be lost; the watchdog below covers that case.
uint32_t gTraceBatch = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_tracebatch, CTLFLAG_RW | CTLFLAG_ANYBODY, &gTraceBatch, 0,
			"IrisXe: trail each fixer step of each batch (freeze diagnosis)");
// Hook watchdog: what the submit hook (slot 0) and the CSB handler (slot 1) are doing right now. The flusher panics
// when one has been inside for more than debug.irisxe_watchdogms (0 = off), naming the step: a stuck hook (interrupts
// off, or holding Apple's locks) otherwise freezes the machine with no report (Vision 2026-10-30 21:18 and 22:23:00,
// both with the GPU idle and every batch complete). Panic reports are saved on this machine (Kernel-*.panic).
struct HookWd { volatile uint64_t start; const char *volatile what; volatile uint32_t ctx; volatile uint64_t bb; };
HookWd gWd[2];
uint32_t gWdMs = 300;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_watchdogms, CTLFLAG_RW | CTLFLAG_ANYBODY, &gWdMs, 0,
			"IrisXe: panic if a hook stays inside one call this many ms (0 = off)");
inline void wdStep(uint32_t s, const char *what, uint32_t ctx = 0, uint64_t bb = 0) {
	gWd[s].what = what; gWd[s].ctx = ctx; gWd[s].bb = bb;
}
struct WdScope {   // nesting-safe: an inner scope on the same slot leaves the outer start time in place
	uint32_t s; bool outer;
	WdScope(uint32_t slot, const char *what) : s(slot), outer(!gWd[slot].start) {
		if (outer) { wdStep(s, what); gWd[s].start = mach_absolute_time(); }
	}
	~WdScope() { if (outer) gWd[s].start = 0; }
};
#define TB(step) do { wdStep(0, step, ctxid, q[i]); if (gTraceBatch) trail("TB ctx=%x bb=%llx %s", ctxid, q[i], step); } while (0)
uint32_t gStencilFix = 0, gStencilFixDone = 0, gStencilNull = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_stencilfix, CTLFLAG_RW | CTLFLAG_ANYBODY, &gStencilFix, 0,
			"IrisXe: stencil fix (1 sized / NULL if it would overrun, 2 unchecked)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_stencilnull, CTLFLAG_RD | CTLFLAG_ANYBODY, &gStencilNull, 0,
			"IrisXe: stencil buffers replaced by NULL (Y-major would overrun Apple's W-major allocation)");
// Next free byte for relocated blocks in the CURRENT batch (urbFix, stencilFix share it; the caller resets it per
// batch). The staged copy does not see our pokes, so without a shared cursor two fixers would pick the same slot.
uint32_t gRelocNext = 0;
// Staged offset where the CURRENT batch starts (its VA & 0xfff): readBatch stages from the page base, and Metal packs
// several submissions into one page, so the per-batch fixers scan from here, not from 0 -- from 0 they acted on (or
// were satisfied by) an earlier submission's commands (clearFix, fixKernels' dedupe; fwtest --rt-dep hang).
uint32_t gBatchOff = 0;
// ... and where it ends: just past its first MI_BATCH_BUFFER_END at or after gBatchOff (else the staged window's
// end). Without it a fixer ran on into the NEXT submission Apple had already written behind this one: ccsFix stripped
// the next batch's fast-clear bit, so clearFix never saw that clear when its own batch was submitted (--rt-dep hang).
uint32_t gBatchEnd = kWalkBatchPg * 0x1000;
// The render fixers patch EVERY matching batch (they are needed on every frame -- a per-boot cap once stopped ccsFix
// mid-test and the next frame faulted); only their trail output is throttled: the first 64 patches, then every 256th.
bool logPatch(uint32_t n) { return n <= 64 || (n % 256) == 0; }
// Step 3 render FIX: irisxe-ccsfix=1 disables the render target's CCS compression. Apple sets the RT up CCS-compressed
// the Ice Lake way -- RENDER_SURFACE_STATE Auxiliary Surface Mode (dw6[2:0]) = CCS_D/CCS_E with a Gen11 aux surface in
// dw10/11 and a clear-value address in dw12/13. On Gen12 CCS is located ONLY through the AUX translation table
// (GFX_AUX_TABLE_BASE_ADDR 0x4200), which no batch programs, so every compressed-RT access walks an unset table ->
// EIR=4 Page Table Error and the post-draw flush never completes (the render hang). Confirmed by the RSS dumps:
// ss+10040 aux=1 (fast clear), ss+10080 aux=5 (triangle), ss+100c0 aux=5 (blit sampling the RT). Fix (avoid the AUX-TT):
// for each binding-table surface state with a CCS aux mode, set dw6[2:0]=AUX_NONE and zero the aux base (dw10/11) and
// clear-value address (dw12/13); and clear 3DSTATE_PS dw6 bit8 (RT Fast Clear Enable) on the clear draw so it writes
// real pixels. Scoped by gUrbScope (ctx6). See ccsFix().
uint32_t gCcsFix = 0, gCcsFixDone = 0;
// Step 3 render FIX: irisxe-clearfix=1 supplies the clear colour that ccsfix's AUX_NONE leaves missing. The clear was a
// fast clear (colour applied via CCS); with CCS off, draw1's PS is KSP0=0 (no kernel) so it writes nothing and the
// background stays 0 instead of blue. Instead of synthesizing a Gen12 clear shader, clear from the CPU: fill the render
// target's backing memory with the Metal clear colour (read from the surface's clear-value address) before the GPU
// runs, and NOP the clear's 3DPRIMITIVE so it cannot overwrite it. The triangle (draw2) then paints the centre red and
// the blit (draw3) copies the result -> centre red, corner = clear colour. Tiling-independent (the surface's backing
// pages are contiguous). Pairs with ccsfix (must run before it); scoped by gUrbScope. See clearFix().
uint32_t gClearFix = 0, gClearFixDone = 0;
const uint32_t kDrawKsp[3] = {0x40, 0x180, 0xc0};         // user fmain SIMD8/16/32 offsets (this render test's layout)

// Reliable event trace (accel21). Kernel os_log is lossy here and the hooks run in interrupt context, so every hook
// claims a fixed record in a lock-free ring (compare-and-swap on the head, never overwriting unflushed records) and a
// kernel thread (flusherMain) formats and appends them to the file trail every 100 ms in one write + fsync. The same
// thread snapshots the live render-engine registers (MMIO, read-only) every 500 ms.
enum : uint16_t { EvCsb = 1, EvHandler, EvHandlerAfter, EvSubmit, EvTail, EvWpBad, EvEmpty, EvValidate };
struct EvRec {
	volatile uint32_t ready;   // seq + 1 once the record is complete
	uint16_t kind, eng;
	uint64_t t;                // clock_get_uptime
	uint32_t idx, s0, s1;      // execlist state: cs->[0x50], active ids (lo|hi<<16), pending ids (lo|hi<<16)
	uint32_t v[8];
};
constexpr SInt32 kEvN = 8192;
EvRec gEv[kEvN];
volatile SInt32 gEvHead = 0, gEvFlushed = 0, gEvTotal = 0, gEvDropped = 0;
// Per-kind counters for the 1 s STAT line (cheap, kept even when the record itself is sampled out).
volatile SInt32 gCntCsb[4], gCntAct[4], gCntSub = 0, gCntTail = 0, gCntWpBad = 0, gCntEmpty = 0, gCntValBad = 0;
volatile SInt32 gCntStaleWait = 0, gCntStaleMmio = 0;   // CSB entries that had not landed (TGL erratum, see readCsbEntry)
// irisxecsb: how Gen12 context-status-buffer entries reach Apple's Gen11 state machine (see wrapProcessCsb). 4 =
// faithful loop (accel21 default), 3 = rewrite-in-place (accel20), 2 = synth, 1 = swallow, 0 = Apple's original.
// Apple's ContextStatusBufferValidate is never called unless irisxecsb=0 (it panics on a mismatch).
uint32_t gCsbCapture = 4;
void trail(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void startFlusher();
void shadowAlloc();
extern uint32_t gNonRamHits;
extern uint64_t gNonRamFirst[8];
extern IOBufferMemoryDescriptor *gShadowMem;
extern uint64_t gShadowPhys[];
extern uint64_t gStolenLo;
extern "C" boolean_t pmap_valid_page(ppnum_t pn);

uint32_t gRefused = 0;
uint32_t gAllowed = 0;

uint64_t nowMs() {
	uint64_t abs = 0, ns = 0;
	clock_get_uptime(&abs);
	absolutetime_to_nanoseconds(abs, &ns);
	return ns / 1000000;
}

const char *kTrailPath = "/private/var/log/IrisXeAccel.log";
// File writes use the KERNEL's credentials: vfs_context_create(nullptr) copies the calling thread's, so a write
// triggered from a sysctl a normal user ran (debug.irisxe_redump, irisxe_mmiowr's trail line) was denied silently.
extern "C" vfs_context_t vfs_context_kernel(void);
bool gTrailErrLogged = false;

bool onStartThread() { return gStartThread && current_thread() == gStartThread; }
thread_t gFlusher = nullptr;
// Synchronous file writes (vnode write + fsync) only on these two threads. Everything else -- above all the batch
// fixers inside submitExecList, which Apple also reaches from its CSB interrupt path -- queues for the flusher: a
// blocking write there froze the whole machine (2026-10-30 22:11, seconds after debug.irisxe_tracebatch=1, before
// one TB line reached disk; likely also the 21:18 Vision freeze, whose trail ended where the fixers' lines start).
bool mayBlock() { return onStartThread() || (gFlusher && current_thread() == gFlusher); }

// Flusher progress for the stall watchdog (stallMain): beat = last loop pass, step = what it is doing right now,
// io* = the trail chunk being written (still in its buffer if the write never returns).
volatile uint64_t gFlBeat = 0, gFlStepMs = 0;
const char *volatile gFlStep = "idle";
const char *volatile gFlIoBuf = nullptr;
volatile size_t gFlIoLen = 0;
inline void flStep(const char *what) { gFlStep = what; gFlStepMs = nowMs(); }

// Append raw bytes to the trail file and force them to disk before returning. Blocking: thread context only (the
// start thread or the flusher thread; the root and data volumes are mounted by then).
void trailWrite(const char *buf, size_t len) {
	bool fl = gFlusher && current_thread() == gFlusher;
	vfs_context_t ctx = vfs_context_create(vfs_context_kernel());
	if (!ctx) return;
	if (fl) { gFlIoBuf = buf; gFlIoLen = len; flStep("io-open"); }
	vnode_t vp = nullptr;
	errno_t err = vnode_open(kTrailPath, O_CREAT | FWRITE | O_APPEND | O_NOFOLLOW, 0644, 0, &vp, ctx);
	if (!err) {
		int resid = 0;
		if (fl) flStep("io-write");
		err = vn_rdwr(UIO_WRITE, vp, const_cast<char *>(buf), static_cast<int>(len), 0, UIO_SYSSPACE,
					  IO_APPEND | IO_SYNC | IO_UNIT | IO_NOCACHE, vfs_context_ucred(ctx), &resid, vfs_context_proc(ctx));
		if (fl) flStep("io-fsync");
		VNOP_FSYNC(vp, MNT_WAIT, ctx);
		if (fl) flStep("io-close");
		vnode_close(vp, FWRITE, ctx);
	}
	vfs_context_rele(ctx);
	if (fl) { gFlIoBuf = nullptr; flStep("loop"); }
	if (err && !gTrailErrLogged) {
		gTrailErrLogged = true;
		XLOG("trail file write failed: errno %d", err);
	}
}

// Write buf to an absolute path (create + truncate) and force it to disk.
// Used for the Step-1 binary LRC/context dumps; a fresh file per dump so each stands alone for offline decode.
// Off the blocking threads it copies into one of kRawN slots for the flusher (all busy = dropped + counted).
constexpr uint32_t kRawN = 2, kRawMax = 0xE000;
struct RawRec { volatile SInt32 state; uint32_t len; char path[96]; uint8_t buf[kRawMax]; };   // 0 free 1 fill 2 ready
RawRec gRaw[kRawN];
volatile SInt32 gRawDropped = 0;
void writeRawNow(const char *path, const void *buf, size_t len);
void writeRaw(const char *path, const void *buf, size_t len) {
	if (mayBlock()) { writeRawNow(path, buf, len); return; }
	for (uint32_t i = 0; i < kRawN; i++) {
		RawRec &r = gRaw[i];
		if (len > kRawMax || !OSCompareAndSwap(0, 1, &r.state)) continue;
		strlcpy(r.path, path, sizeof(r.path));
		memcpy(r.buf, buf, len);
		r.len = static_cast<uint32_t>(len);
		__sync_synchronize();
		r.state = 2;
		return;
	}
	OSIncrementAtomic(&gRawDropped);
}
void writeRawNow(const char *path, const void *buf, size_t len) {
	vfs_context_t ctx = vfs_context_create(vfs_context_kernel());
	if (!ctx) return;
	vnode_t vp = nullptr;
	errno_t err = vnode_open(path, O_CREAT | O_TRUNC | FWRITE | O_NOFOLLOW, 0644, 0, &vp, ctx);
	if (!err) {
		int resid = 0;
		err = vn_rdwr(UIO_WRITE, vp, const_cast<char *>(reinterpret_cast<const char *>(buf)), static_cast<int>(len), 0,
					  UIO_SYSSPACE, IO_SYNC | IO_UNIT | IO_NOCACHE, vfs_context_ucred(ctx), &resid, vfs_context_proc(ctx));
		VNOP_FSYNC(vp, MNT_WAIT, ctx);
		vnode_close(vp, FWRITE, ctx);
	}
	vfs_context_rele(ctx);
	if (err) XLOG("dump file write failed: errno %d (seq %u)", err, gDumpDone);
}

// trail(): append one line (calendar time first) to the trail file. On the start/flusher thread it is on disk when
// trail returns; lines from any other thread are QUEUED here and written by the flusher (<= 100 ms later).
// Same claim/ready protocol as gEv: multi-producer, the flusher is the single consumer, full = dropped + counted.
constexpr uint32_t kTxtN = 1024, kTxtLen = 224;
struct TxtRec { volatile uint32_t ready; char s[kTxtLen]; };
TxtRec gTxt[kTxtN];
volatile SInt32 gTxtHead = 0, gTxtFlushed = 0, gTxtDropped = 0;

void trail(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void trail(const char *fmt, ...) {
	if (!mayBlock()) {
		SInt32 seq = OSIncrementAtomic(&gTxtHead);
		if (seq - gTxtFlushed >= static_cast<SInt32>(kTxtN)) { OSIncrementAtomic(&gTxtDropped); return; }
		TxtRec &r = gTxt[seq % kTxtN];
		clock_sec_t sec = 0;
		clock_usec_t usec = 0;
		clock_get_calendar_microtime(&sec, &usec);
		int n = snprintf(r.s, kTxtLen, "%lu.%03u ", static_cast<unsigned long>(sec), usec / 1000);
		va_list ap;
		va_start(ap, fmt);
		vsnprintf(r.s + n, kTxtLen - static_cast<size_t>(n) - 1, fmt, ap);
		va_end(ap);
		__sync_synchronize();
		r.ready = static_cast<uint32_t>(seq) + 1;
		return;
	}
	char line[224];
	clock_sec_t sec = 0;
	clock_usec_t usec = 0;
	clock_get_calendar_microtime(&sec, &usec);
	int n = snprintf(line, sizeof(line), "%lu.%03u ", static_cast<unsigned long>(sec), usec / 1000);
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(line + n, sizeof(line) - static_cast<size_t>(n) - 1, fmt, ap);
	va_end(ap);
	size_t len = strlen(line);
	line[len++] = '\n';
	trailWrite(line, len);
}

void logStr(const char *what, const char *name, uint64_t v) {
	IOLog("IrisXeAccel: %s %s 0x%llx\n", what, name, v);
	os_log(OS_LOG_DEFAULT, "IrisXeAccel: %{public}s %{public}s 0x%llx", what, name, v);
}

void put(OSDictionary *d, const char *key, uint64_t v) {
	if (!d) return;
	if (auto n = OSNumber::withNumber(v, 64)) { d->setObject(key, n); n->release(); }
}

void putStr(OSDictionary *d, const char *key, const char *s) {
	if (!d) return;
	if (auto str = OSString::withCString(s)) { d->setObject(key, str); str->release(); }
}

// Status dictionary on the IGPU PCI device; replaced as a whole each time (registry property updates are atomic).
void publish(IOService *provider, OSDictionary *d) {
	if (provider && d) provider->setProperty("IrisXeAccel", d);
}

OSDictionary *baseStatus(const char *state) {
	auto d = OSDictionary::withCapacity(24);
	put(d, "stage", gStage);
	put(d, "subslices_reported", gSubSlices);
	if (d) d->setObject("getGPUInfo_patched", gPatchOK ? kOSBooleanTrue : kOSBooleanFalse);
	putStr(d, "state", state);
	return d;
}

void setScheduler(IOService *that) {
	// Same mechanism as WhateverGreen's applyDevelopmentPatches: populateAccelConfig reads the Development dict.
	auto dev = OSDynamicCast(OSDictionary, that->getProperty("Development"));
	auto copy = dev ? OSDictionary::withDictionary(dev) : OSDictionary::withCapacity(1);
	if (!copy) return;
	if (auto n = OSNumber::withNumber(5, 32)) { copy->setObject("GraphicsSchedulerSelect", n); n->release(); }
	that->setProperty("Development", copy);
	copy->release();
}

void hideFromUserSpace(IOService *that) {
	static const char *props[] {"MetalPluginName", "MetalPluginClassName", "MetalStatisticsName", "IOGLBundleName",
		"IODVDBundleName", "IOGVACodec", "IOGVABGRAEnc", "IOGVAHEVCDecode", "IOGVAHEVCEncode", "IOCFPlugInTypes",
		"GPURawCounterBundleName", "GPURawCounterPluginClassName"};
	for (auto p : props) that->removeProperty(p);
}


// Steps of IntelAccelerator::start (in call order) that are logged on entry and exit. Wrappers pass all argument and
// return registers through untouched (uint64_t), so the exact C++ types do not matter.
struct Step { const char *sym; const char *name; mach_vm_address_t org; };
Step gSteps[] {
	{"__ZN16IntelAccelerator33registerWithFramebufferControllerEv", "registerWithFramebufferController", 0},
	{"__Z16InitIclLpWaTableP9_WA_TABLEP18_SKU_FEATURE_TABLEjtt", "InitIclLpWaTable", 0},
	{"__ZN16IntelAccelerator15configureDeviceEP11IOPCIDevice", "configureDevice", 0},
	{"__ZN15IGMemoryManager15withAcceleratorEP16IntelAccelerator", "IGMemoryManager::withAccelerator", 0},
	{"__ZN16IntelAccelerator10getGPUInfoEv", "getGPUInfo", 0},
	{"__ZN16IntelAccelerator16initHardwareCapsEv", "initHardwareCaps", 0},
	{"__ZN16IntelAccelerator19populateAccelConfigEP13IOAccelConfig", "populateAccelConfig", 0},
	{"__ZN16IntelAccelerator19initInterruptBridgeEv", "initInterruptBridge", 0},
	{"__ZN11IGScheduler6createEP16IntelAccelerator", "IGScheduler::create", 0},
	{"__ZN16IntelAccelerator28initHardwareStatusPageMemoryEv", "initHardwareStatusPageMemory", 0},
	{"__ZN16IntelAccelerator30initIndirectContextBatchBufferEv", "initIndirectContextBatchBuffer", 0},
	{"__ZN16IntelAccelerator19startGraphicsEngineEv", "startGraphicsEngine", 0},
	{"__ZN16IntelAccelerator23blockFenceCreateManagerEv", "blockFenceCreateManager", 0},
	{"__ZN16IntelAccelerator10initSysctlEv", "initSysctl", 0},
};
constexpr size_t kStepGetGPUInfo = 4;

void stepEnter(size_t n) {
	uint32_t k = static_cast<uint32_t>(OSIncrementAtomic(reinterpret_cast<volatile SInt32 *>(&gStepCount))) + 1;
	logStr("enter", gSteps[n].name, k);
	// Pause and write the trail only on the thread running IntelAccelerator::start: Apple already blocks there (30 s
	// framebuffer wait), so sleeping and file I/O are allowed; other callers (power management, display changes) are
	// only logged.
	if (onStartThread()) {
		trail("enter %s (#%u)", gSteps[n].name, k);
		if (gDelayMs) IOSleep(gDelayMs);
	}
}

void stepExit(size_t n, uint64_t self, uint64_t ret) {
	logStr("exit ", gSteps[n].name, ret);
	bool t = onStartThread();
	if (t) trail("exit  %s -> 0x%llx", gSteps[n].name, ret);
	if (n == kStepGetGPUInfo && self)
		for (auto &fld : kFields) {
			uint32_t v = *reinterpret_cast<uint32_t *>(self + fld.off);
			logStr("gpuinfo", fld.name, v);
			if (t) trail("gpuinfo %s = %u (0x%x)", fld.name, v, v);
		}
}

template <size_t N> uint64_t wrapA1(uint64_t a) {
	stepEnter(N);
	uint64_t r = reinterpret_cast<uint64_t (*)(uint64_t)>(gSteps[N].org)(a);
	stepExit(N, a, r);
	return r;
}

template <size_t N> uint64_t wrapA2(uint64_t a, uint64_t b) {
	stepEnter(N);
	uint64_t r = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t)>(gSteps[N].org)(a, b);
	stepExit(N, a, r);
	return r;
}

template <size_t N> uint64_t wrapA5(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e) {
	stepEnter(N);
	uint64_t r = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)>(gSteps[N].org)(a, b, c, d, e);
	stepExit(N, 0, r);
	return r;
}

bool wrapStart(IOService *that, IOService *provider) {
	gStartThread = current_thread();
	gAccel = reinterpret_cast<uint8_t *>(that);
	trail("=== IntelAccelerator::start: stage %u, getGPUInfo patched %d, %u subslices, %u ms pause, %u steps routed",
		  gStage, gPatchOK, gSubSlices, gDelayMs, gRouted);
	trail("accel21: csb mode %u (boot %u), tracetail %u, submit hook %d, preempt hook %d, dumpisa %u, fixps %u (%u blobs) fixnullps %u",
		  gCsbCapture, gCsbBoot ? gCsbBoot : gCsbCapture, gTraceTail, orgSubmitExecList != 0, orgPreempted != 0, gDumpIsa,
		  gFixPs, static_cast<uint32_t>(arrsize(kPsBlobs)), gFixNullPs);
	startFlusher();   // event trace -> trail file, from its own kernel thread (also covers the boot submissions)
	if (gStencilFix) shadowAlloc();   // kext-owned stencil pool (stencilBufferFix, sizes Apple under-allocated)
	if (gShadowMem)   // managed-RAM self-test: our own wired pages must pass; the stolen base / PCI hole must not
		trail("RAMCHECK: pool page %llx valid=%d, stolen base %llx valid=%d, 0xfed00000 valid=%d, 0xe0000000 valid=%d",
			  gShadowPhys[0], pmap_valid_page(static_cast<ppnum_t>(gShadowPhys[0] >> 12)), gStolenLo,
			  pmap_valid_page(static_cast<ppnum_t>(gStolenLo >> 12)), pmap_valid_page(0xfed00), pmap_valid_page(0xe0000));
	if (gStage == 0 || !gPatchOK) {
		XLOG("IntelAccelerator::start refused (stage %u, getGPUInfo patched %d)", gStage, gPatchOK);
		trail("start refused (stage %u, patched %d): Apple's start not called", gStage, gPatchOK);
		gStartThread = nullptr;
		auto d = baseStatus(gPatchOK ? "start refused: stage 0" : "start refused: getGPUInfo patch missing");
		publish(provider, d);
		OSSafeReleaseNULL(d);
		return false;
	}
	setScheduler(that);
	{
		auto d = baseStatus("in IntelAccelerator::start");
		publish(provider, d);
		OSSafeReleaseNULL(d);
	}
	XLOG("calling IntelAccelerator::start (stage %u, %u subslices, %u ms pause per step)", gStage, gSubSlices, gDelayMs);
	trail("calling Apple's IntelAccelerator::start");
	if (gDelayMs) IOSleep(gDelayMs);
	uint64_t t0 = nowMs();
	bool ok = FunctionCast(wrapStart, orgStart)(that, provider);
	uint64_t dt = nowMs() - t0;
	trail("IntelAccelerator::start returned %d after %llu ms", ok, dt);
	gStartThread = nullptr;
	gStarted = true;   // from here, CSB mode 3 may let Apple retire (boot used the proven synth path)
	gtInstall();
	XLOG("IntelAccelerator::start returned %d after %llu ms", ok, dt);

	auto d = baseStatus(ok ? "started" : "start failed");
	put(d, "start_ms", dt);
	if (d) d->setObject("start_ok", ok ? kOSBooleanTrue : kOSBooleanFalse);
	auto f = OSDictionary::withCapacity(16);
	for (auto &fld : kFields) {
		uint32_t v = *reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(that) + fld.off);
		put(f, fld.name, v);
	}
	if (d && f) d->setObject("gpuinfo", f);
	OSSafeReleaseNULL(f);
	if (ok && gStage < 2) hideFromUserSpace(that);
	if (ok && gHeadless == 2) {
		// Alternate headless mechanism: max display pipes = 0, so found_framebuffer never builds a pipe.
		auto p = reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(that) + kMaxPipesOff);
		uint32_t was = *p;
		*p = 0;
		XLOG("headless(2): max display pipes [+0x%x] %u -> 0", kMaxPipesOff, was);
		trail("headless(2): max display pipes [+0x%x] %u -> 0", kMaxPipesOff, was);
	}
	put(d, "headless", gHeadless);
	put(d, "clients_refused", gRefused);
	publish(provider, d);
	OSSafeReleaseNULL(d);
	return ok;
}

// Name of the process asking for a client, into buf (<= 31 chars kept). Empty on failure.
void taskName(task_t task, char *buf, int len) {
	buf[0] = '\0';
	if (!task) return;
	proc_t p = reinterpret_cast<proc_t>(get_bsdtask_info(task));
	if (p) proc_name(proc_pid(p), buf, len);
}
bool sameName(const char *a, const char *b) {
	for (int i = 0; i < 31; i++) { if (a[i] != b[i]) return false; if (a[i] == '\0') return true; }
	return true;
}
// debug.irisxe_refuseva (default 1): refuse user-client types >= 0x100 (Apple's video-acceleration clients, opened
// by Vision via VideoToolbox right before the 22:36 freeze; their media kernels are MEDIABLOCKed anyway, so they can
// only give wrong results). The app then falls back to its non-VA path.
uint32_t gRefuseVa = 1, gRefusedVa = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_refuseva, CTLFLAG_RW | CTLFLAG_ANYBODY, &gRefuseVa, 0,
			"IrisXe: refuse video-acceleration user clients (type >= 0x100)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_refusedva, CTLFLAG_RD | CTLFLAG_ANYBODY, &gRefusedVa, 0,
			"IrisXe: video-acceleration user clients refused");
// Failpoints, to bisect where in a test app a machine freeze starts: a run either ends in a clean SIGKILL at the
// failpoint (the freeze lies after it) or freezes before reaching it. Only freezes cost a reboot.
//  debug.irisxe_failclients=N: the allowed client with index >= N (the CLIENT #n numbering of the trail) is refused
//    and its process SIGKILLed, before Apple's newUserClient runs.
//  debug.irisxe_failsubmits=N: when the submit counter (debug.irisxe_submits, every engine) reaches N, the flusher
//    SIGKILLs the process of the last allowed client within ~2 ms (the submit itself still goes out).
//  debug.irisxe_failfired: 0 = not reached, 1 = client failpoint fired, 2 = submit failpoint fired.
uint32_t gFailClients = 0, gFailSubmits = 0, gFailFired = 0;
// debug.irisxe_failskip=1: from the submit failpoint on, every render batch is turned into MI_BATCH_BUFFER_END before it
// runs (FAILSKIP trail lines) -- "skipped -> no freeze, run -> freeze" names the batch.
uint32_t gFailSkip = 0;
// debug.irisxe_failengine: count only submits on this engine for the submit failpoint (0xff = all; 2 = blitter E2).
// debug.irisxe_engsubmits: that engine's submit counter (what failsubmits compares against when an engine is set).
uint32_t gFailEngine = 0xff;
// debug.irisxe_failbigq=N: the submit failpoint fires on the first render submit whose ring window holds >= N batches.
uint32_t gFailBigQ = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_failbigq, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFailBigQ, 0,
			"IrisXe failpoint: fire on a render submit with >= this many batches (0 = off)");
volatile SInt32 gEngSub = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_failengine, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFailEngine, 0,
			"IrisXe failpoint: count only this engine's submits (0xff all, 0 render, 2 blitter)");
SYSCTL_INT(_debug, OID_AUTO, irisxe_engsubmits, CTLFLAG_RD | CTLFLAG_ANYBODY, const_cast<SInt32 *>(&gEngSub), 0,
		   "IrisXe: submits counted on debug.irisxe_failengine");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_failskip, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFailSkip, 0,
			"IrisXe failpoint: also turn the failpoint submit's render batches into MI_BATCH_BUFFER_END");
volatile int gFailPid = 0;
volatile SInt32 gFailKill = 0;   // 1 = the flusher must kill gFailPid, 2 = done
SYSCTL_UINT(_debug, OID_AUTO, irisxe_failclients, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFailClients, 0,
			"IrisXe failpoint: refuse + SIGKILL at this allowed-client index (0 = off)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_failsubmits, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFailSubmits, 0,
			"IrisXe failpoint: SIGKILL the client process when the submit counter reaches this (0 = off)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_failfired, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFailFired, 0,
			"IrisXe failpoint fired: 1 client, 2 submit");
SYSCTL_INT(_debug, OID_AUTO, irisxe_failstate, CTLFLAG_RW | CTLFLAG_ANYBODY, const_cast<SInt32 *>(&gFailKill), 0,
		   "IrisXe submit failpoint state: 0 armed, 1 kill pending, 2 done (write 0 to re-arm)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_allowed, CTLFLAG_RD | CTLFLAG_ANYBODY, &gAllowed, 0,
			"IrisXe: user clients allowed so far (next CLIENT # in the trail)");
SYSCTL_INT(_debug, OID_AUTO, irisxe_submits, CTLFLAG_RD | CTLFLAG_ANYBODY, const_cast<SInt32 *>(&gCntSub), 0,
		   "IrisXe: submitExecList calls so far (all engines)");
bool clientAllowed(task_t task) {
	if (sameName(gClientName, "all")) return true;
	char nm[32]; taskName(task, nm, sizeof(nm));
	return sameName(nm, gClientName);
}

IOReturn wrapNewUserClient(IOService *that, task_t task, void *securityID, UInt32 type, IOUserClient **handler) {
	bool isAccel = that && that->metaCast("IntelAccelerator");
	if (isAccel && gStage < 2) {
		uint32_t n = OSIncrementAtomic(&gRefused) + 1;
		if (n <= 20) XLOG("refused user client type %u (#%u)", type, n);
		return kIOReturnNotPermitted;
	}
	if (isAccel && gStage >= 2) {
		char nm[32]; taskName(task, nm, sizeof(nm));
		if (!clientAllowed(task)) {
			uint32_t n = OSIncrementAtomic(&gRefused) + 1;
			if (n <= 40) { logStr("stage2 refused client proc", nm, type); }
			return kIOReturnNotPermitted;
		}
		if (gRefuseVa && type >= 0x100) {
			uint32_t n = OSIncrementAtomic(&gRefusedVa) + 1;
			if (n <= 50) trail("CLIENT proc=%s type=%u (0x%x) REFUSED (video acceleration, #%u)", nm, type, type, n);
			return kIOReturnNotPermitted;
		}
		if (gFailClients && gAllowed >= gFailClients) {
			int pid = proc_selfpid();
			gFailFired = 1;
			trail("FAILPOINT client #%u (>= %u) proc=%s pid=%d type=%u: refused + SIGKILL", gAllowed, gFailClients, nm, pid, type);
			proc_signal(pid, SIGKILL);
			return kIOReturnNotPermitted;
		}
		gFailPid = proc_selfpid();
		uint32_t n = OSIncrementAtomic(&gAllowed);
		if (n < 40) logStr("stage2 ALLOWED client proc", nm, type);
		if (n < 200) trail("CLIENT #%u proc=%s type=%u (0x%x) allowed", n, nm, type, type);   // log show is broken here
	}
	return FunctionCast(wrapNewUserClient, orgNewUserClient)(that, task, securityID, type, handler);
}

// User-client call trace (2026-10-31). Vision freezes the machine with NO GPU submit at all (CLIENT #20, 2026-10-31
// 14:00), so the trigger is a kernel call it makes on its accelerator clients. debug.irisxe_uclog=1 logs every
// externalMethod of the five IOAcceleratorFamily2 user-client classes Metal uses: "UC> cls sN in=scalars/struct a0 a1"
// on entry, "UC< cls sN rc us" on return. After a freeze the last UC> without its UC< is the call that never came back;
// if all returned, the last ones are what Vision was doing.
uint32_t gUcLog = 0, gUcCalls = 0;
struct UcHook { const char *sym; const char *cls; mach_vm_address_t org; };
UcHook gUc[] {
	{"__ZN14IOAccelDevice214externalMethodEjP25IOExternalMethodArgumentsP24IOExternalMethodDispatchP8OSObjectPv", "dev", 0},
	{"__ZN24IOAccelSharedUserClient214externalMethodEjP25IOExternalMethodArgumentsP24IOExternalMethodDispatchP8OSObjectPv", "shr", 0},
	{"__ZN19IOAccelCommandQueue14externalMethodEjP25IOExternalMethodArgumentsP24IOExternalMethodDispatchP8OSObjectPv", "cq", 0},
	{"__ZN15IOAccelContext214externalMethodEjP25IOExternalMethodArgumentsP24IOExternalMethodDispatchP8OSObjectPv", "ctx", 0},
	{"__ZN27IOAccelMemoryInfoUserClient14externalMethodEjP25IOExternalMethodArgumentsP24IOExternalMethodDispatchP8OSObjectPv", "mem", 0},
};
template <size_t N>
IOReturn wrapUcExt(OSObject *self, uint32_t sel, IOExternalMethodArguments *a, IOExternalMethodDispatch *disp, OSObject *tgt, void *ref) {
	using Fn = IOReturn (*)(OSObject *, uint32_t, IOExternalMethodArguments *, IOExternalMethodDispatch *, OSObject *, void *);
	if (!gUcLog) return reinterpret_cast<Fn>(gUc[N].org)(self, sel, a, disp, tgt, ref);
	uint32_t n = OSIncrementAtomic(&gUcCalls) + 1;
	uint32_t sc = a ? a->scalarInputCount : 0, ss = a ? a->structureInputSize : 0;
	uint64_t a0 = a && sc > 0 ? a->scalarInput[0] : 0, a1 = a && sc > 1 ? a->scalarInput[1] : 0;
	trail("UC> #%u %s %p s%u in=%u/%u a0=%llx a1=%llx", n, gUc[N].cls, self, sel, sc, ss, a0, a1);
	uint64_t t0 = mach_absolute_time(), ns = 0;
	IOReturn rc = reinterpret_cast<Fn>(gUc[N].org)(self, sel, a, disp, tgt, ref);
	absolutetime_to_nanoseconds(mach_absolute_time() - t0, &ns);
	trail("UC< #%u %s s%u rc=%x %lluus", n, gUc[N].cls, sel, rc, ns / 1000);
	// shr s0 = s_new_resource: what kind of resource (descriptor head) and what came back (output head), so Vision's
	// resource mix can be diffed against the freeze-free tests (storm/res/stress).
	if (N == 1 && sel == 0 && a && a->structureInput && ss >= 64) {
		const uint32_t *d = static_cast<const uint32_t *>(a->structureInput);
		trail("NEWRES #%u in %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x", n,
			  d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]);
		if (a->structureOutput && a->structureOutputSize >= 32) {
			const uint32_t *q = static_cast<const uint32_t *>(a->structureOutput);
			trail("NEWRES #%u out(%u) %08x %08x %08x %08x %08x %08x %08x %08x", n, a->structureOutputSize,
				  q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
		}
	}
	return rc;
}
// Aperture / fence trace (2026-11-02). The Vision freeze hits between driver calls with the GPU idle and stops every
// CPU (the stall watchdog, proven to panic, never fires) -- the classic cause is a CPU access through the GTT aperture
// (BAR2, 512 MB at 0x4000000000, with BAR0's registers + GTT right after it) behind a bad mapping/fence. These log
// Apple's aperture paths: IGAccelResource::addToAperture / removeFromAperture / getApertureMemoryDescriptor,
// IGFenceAllocator::allocate (the IGAddressRange = GTT start/size), IOAccelResource2::lock_vidmem. Counted always
// (debug.irisxe_apercalls); trail lines with debug.irisxe_uclog=1.
uint32_t gAperCalls = 0;
inline void *apPtr(void *p, uint32_t off) { return *reinterpret_cast<void **>(static_cast<uint8_t *>(p) + off); }
mach_vm_address_t orgAddToAperture = 0, orgRemoveFromAperture = 0, orgGetApertureMD = 0, orgFenceAlloc = 0, orgLockVidmem = 0;
bool wrapAddToAperture(void *res) {
	OSIncrementAtomic(&gAperCalls);
	if (gUcLog) trail("APER> add res=%p size=%llx", res, *reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(res) + 0xc8));
	bool ok = reinterpret_cast<bool (*)(void *)>(orgAddToAperture)(res);
	if (gUcLog) trail("APER< add res=%p ok=%d range=%p fence=%p", res, ok, apPtr(res, 0x230), apPtr(res, 0x238));
	return ok;
}
void wrapRemoveFromAperture(void *res) {
	OSIncrementAtomic(&gAperCalls);
	if (gUcLog) trail("APER> remove res=%p range=%p fence=%p", res, apPtr(res, 0x230), apPtr(res, 0x238));
	reinterpret_cast<void (*)(void *)>(orgRemoveFromAperture)(res);
	if (gUcLog) trail("APER< remove res=%p", res);
}
void *wrapGetApertureMD(void *res, uint64_t *off) {
	OSIncrementAtomic(&gAperCalls);
	void *md = reinterpret_cast<void *(*)(void *, uint64_t *)>(orgGetApertureMD)(res, off);
	if (gUcLog) trail("APER md res=%p -> md=%p off=%llx", res, md, off ? *off : ~0ull);
	return md;
}
void *wrapFenceAlloc(void *fa, const uint64_t *range, unsigned long pitch, uint32_t tile) {
	OSIncrementAtomic(&gAperCalls);
	void *f = reinterpret_cast<void *(*)(void *, const uint64_t *, unsigned long, uint32_t)>(orgFenceAlloc)(fa, range, pitch, tile);
	if (gUcLog) trail("FENCE alloc range=[%llx %llx] pitch=%lx tile=%u -> %p", range ? range[0] : 0, range ? range[1] : 0, pitch, tile, f);
	return f;
}
// Background paths (2026-11-03): Vision's machine freeze hits BETWEEN driver calls while it churns resources (766
// new_resource, 309 shr s1 = delete). Deletion returns in ~2 us, so the teardown (page-table unmap/shrink, page-pool
// prune, the garbage collector's timer) runs later on Apple's own threads. BG> / BG< lines (uclog) + debug.irisxe_bgcalls
// show whether one of them was running -- and never returned -- at the freeze. Arg 1 (an IGAddressRange& where
// noted) is logged as [start size].
struct BgHook { const char *sym; const char *name; bool range; mach_vm_address_t org; };
BgHook gBg[] {
	{"__ZN18IGGarbageCollector20handleTimerInterruptEP18IOTimerEventSource", "gc-timer", false, 0},
	{"__ZN18IGGarbageCollector7collectEv", "gc-collect", false, 0},
	{"__ZN18IGGarbageCollector12forceCollectEv", "gc-force", false, 0},
	{"__ZN31IGHardwarePerProcessPageTable6410unmapRangeERK14IGAddressRange", "pt-unmap", true, 0},
	{"__ZN31IGHardwarePerProcessPageTable6411shrinkRangeERK14IGAddressRange", "pt-shrinkrange", true, 0},
	{"__ZN31IGHardwarePerProcessPageTable646shrinkE19GTTVirtualAddress64", "pt-shrink", false, 0},
	{"__ZN10IGPagePool5pruneEj", "pool-prune", false, 0},
};
uint32_t gBgCalls = 0;
template <size_t N> uint64_t wrapBg(uint64_t a, uint64_t b, uint64_t c) {
	OSIncrementAtomic(&gBgCalls);
	if (!gUcLog) return reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t)>(gBg[N].org)(a, b, c);
	const uint64_t *r = gBg[N].range && b ? reinterpret_cast<const uint64_t *>(b) : nullptr;
	if (r) trail("BG> %s this=%llx [%llx %llx]", gBg[N].name, a, r[0], r[1]);
	else trail("BG> %s this=%llx arg=%llx", gBg[N].name, a, b);
	uint64_t t0 = mach_absolute_time(), ns = 0;
	uint64_t rc = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t)>(gBg[N].org)(a, b, c);
	absolutetime_to_nanoseconds(mach_absolute_time() - t0, &ns);
	trail("BG< %s rc=%llx %lluus", gBg[N].name, rc & 0xff, ns / 1000);
	return rc;
}
SYSCTL_UINT(_debug, OID_AUTO, irisxe_bgcalls, CTLFLAG_RD | CTLFLAG_ANYBODY, &gBgCalls, 0, "IrisXe: GC/page-table/pool calls");
// Apple's stolen-memory pool hands out sub-ranges of the GPU's stolen memory (DSM 64 MB @0x9c800000 here) as "vidmem";
// on Gen12 the CPU may not touch DSM (the 2026-10-30 MCE). Counted in debug.irisxe_stolenallocs, logged with uclog.
uint32_t gStolenAllocs = 0;
mach_vm_address_t orgStolenAlloc = 0;
void *wrapStolenAlloc(void *pool, unsigned long size) {
	uint32_t n = OSIncrementAtomic(&gStolenAllocs) + 1;
	void *md = reinterpret_cast<void *(*)(void *, unsigned long)>(orgStolenAlloc)(pool, size);
	if (gUcLog || n <= 20) trail("STOLEN alloc #%u size=%lx -> %p", n, size, md);
	return md;
}
SYSCTL_UINT(_debug, OID_AUTO, irisxe_stolenallocs, CTLFLAG_RD | CTLFLAG_ANYBODY, &gStolenAllocs, 0, "IrisXe: Apple stolen-pool allocations");
IOReturn wrapLockVidmem(void *res, task_t task, uint32_t opt) {
	OSIncrementAtomic(&gAperCalls);
	if (gUcLog) trail("LOCKV> res=%p opt=%x", res, opt);
	IOReturn rc = reinterpret_cast<IOReturn (*)(void *, task_t, uint32_t)>(orgLockVidmem)(res, task, opt);
	if (gUcLog) trail("LOCKV< res=%p rc=%x", res, rc);
	return rc;
}
SYSCTL_UINT(_debug, OID_AUTO, irisxe_apercalls, CTLFLAG_RD | CTLFLAG_ANYBODY, &gAperCalls, 0, "IrisXe: aperture/fence/lock_vidmem calls");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_uclog, CTLFLAG_RW | CTLFLAG_ANYBODY, &gUcLog, 0,
			"IrisXe: trail every accelerator user-client externalMethod (boot-arg irisxe-uclog)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_uccalls, CTLFLAG_RD | CTLFLAG_ANYBODY, &gUcCalls, 0, "IrisXe: user-client calls traced");

// headless=1: never let the accelerator adopt a framebuffer into a display pipe. Returning false is the driver's own
// "no room for another pipe" result (the state when a display arrives and [accel+0xcb0] pipes are already in use), so
// the caller handles it; no IOAccelDisplayPipe is created and display_change_handler never runs. The accelerator still
// attaches and registers with GPUWrangler, so it remains available for compute.
bool wrapFoundFramebuffer(IOService *that, IOService *fb) {
	if (gHeadless == 1) {
		uint32_t n = OSIncrementAtomic(&gHeadlessHits) + 1;
		if (n <= 8) XLOG("headless(1): refusing display-pipe adoption of framebuffer %p (#%u)", fb, n);
		return false;
	}
	return FunctionCast(wrapFoundFramebuffer, orgFoundFramebuffer)(that, fb);
}

// ---- Execlist state (accel21) --------------------------------------------------------------------------------------
// IGHardwareCommandStreamer5 keeps a dual-port execlist: cs->[0x50] = index of the ACTIVE port (0/1); port p's two
// elements are IGHwCsWorkItem5* at cs+p*16+0x30 / +0x38; the other port is PENDING (filled by the scheduler, written to
// the ELSQ by submitExecList). item->[0] = IGHardwareContext; ctx+0x7c = its SW context id (what the CSB reports),
// ctx+0x89 = its execlist descriptor, ctx+0x98 = its context image. Every read below is one Apple's own code makes on
// the same objects, and every pointer is null-checked first.
inline uint8_t *rdp(const void *p, uint32_t off) {
	return *reinterpret_cast<uint8_t *const volatile *>(reinterpret_cast<const uint8_t *>(p) + off);
}
inline uint32_t rd32(const void *p, uint32_t off) {
	return *reinterpret_cast<const volatile uint32_t *>(reinterpret_cast<const uint8_t *>(p) + off);
}
uint8_t *slotItem(void *cs, uint32_t port, uint32_t elem) { return rdp(cs, port * 16 + 0x30 + elem * 8); }
uint32_t itemCtxId(const uint8_t *item) {
	if (!item) return 0xffff;
	const uint8_t *ctx = rdp(item, 0);
	return ctx ? (rd32(ctx, 0x7c) & 0xffff) : 0xfffe;
}
uint16_t engOf(void *cs) { const uint8_t *e = rdp(cs, 0x28); return e ? *e : 0xff; }

// Claim a record (nullptr = sampled out or ring full). The execlist state is captured at claim time.
EvRec *evClaim(uint16_t kind, void *cs, SInt32 &seq) {
	SInt32 total = OSIncrementAtomic(&gEvTotal);
	if (total >= 60000 && (total & 1023)) return nullptr;   // a storm: keep 1 in 1024 after the first 60000
	SInt32 h;
	do {
		h = gEvHead;
		if (h - gEvFlushed >= kEvN) { OSIncrementAtomic(&gEvDropped); return nullptr; }
	} while (!OSCompareAndSwap(h, h + 1, &gEvHead));
	EvRec &r = gEv[h % kEvN];
	r.kind = kind;
	r.eng = cs ? engOf(cs) : 0xff;
	clock_get_uptime(&r.t);
	r.idx = 0xff; r.s0 = r.s1 = 0xffffffff;
	if (cs) {
		uint32_t idx = rd32(cs, 0x50);
		r.idx = idx;
		if (idx <= 1) {
			r.s0 = itemCtxId(slotItem(cs, idx, 0)) | itemCtxId(slotItem(cs, idx, 1)) << 16;
			r.s1 = itemCtxId(slotItem(cs, 1 - idx, 0)) | itemCtxId(slotItem(cs, 1 - idx, 1)) << 16;
		}
	}
	for (auto &x : r.v) x = 0;
	seq = h;
	return &r;
}
void evCommit(EvRec *r, SInt32 seq) {
	__asm__ volatile("" ::: "memory");   // x86 stores are ordered; keep the compiler from sinking the fills
	r->ready = static_cast<uint32_t>(seq) + 1;
}
// Claim + fill + commit in one call for the common case.
void ev(uint16_t kind, void *cs, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0, uint32_t e = 0,
		uint32_t f = 0, uint32_t g = 0, uint32_t h = 0) {
	SInt32 seq = 0;
	EvRec *r = evClaim(kind, cs, seq);
	if (!r) return;
	r->v[0] = a; r->v[1] = b; r->v[2] = c; r->v[3] = d; r->v[4] = e; r->v[5] = f; r->v[6] = g; r->v[7] = h;
	evCommit(r, seq);
}

const char *kTypName[] {"idle>act", "preempt", "elemsw", "act>idle"};
const char *kActName[] {"org", "FALLBACK->idle>act", "FALLBACK->act>idle", "SKIP(slot empty)"};

size_t clampn(int k, size_t n) { return k < 0 ? 0 : (static_cast<size_t>(k) >= n ? n - 1 : static_cast<size_t>(k)); }

size_t fmtEv(char *o, size_t n, const EvRec &r, SInt32 seq) {
	uint64_t ns = 0;
	absolutetime_to_nanoseconds(r.t, &ns);
	unsigned long ms = static_cast<unsigned long>(ns / 1000000);
	unsigned us = static_cast<unsigned>((ns / 1000) % 1000);
	char st[64];
	snprintf(st, sizeof(st), "x%u A=%x,%x P=%x,%x", r.idx, r.s0 & 0xffff, r.s0 >> 16, r.s1 & 0xffff, r.s1 >> 16);
	const uint32_t *v = r.v;
	int k = 0;
	switch (r.kind) {
	case EvCsb:
		k = snprintf(o, n, "u%lu.%03u #%d E%u CSB r%u wp%u dw0=%08x dw1=%08x -> %s g0=%x g1=%x | %s\n", ms, us, seq,
					 r.eng, v[5], v[6], v[0], v[1], kTypName[v[2] & 3], v[3], v[4], st);
		break;
	case EvHandler:
	case EvHandlerAfter:
		k = snprintf(o, n, "u%lu.%03u #%d E%u %s %s %s | %s\n", ms, us, seq, r.eng,
					 r.kind == EvHandler ? "  H " : "  ->", kTypName[v[0] & 3], kActName[v[1] & 3], st);
		break;
	case EvSubmit:
		k = snprintf(o, n, "u%lu.%03u #%d E%u SUBMIT arg=%x desc0=%08x:%08x desc1=%08x:%08x img0 HEAD=%x TAIL=%x stamp0=%x | %s\n",
					 ms, us, seq, r.eng, v[0], v[2], v[1], v[4], v[3], v[6], v[5], v[7], st);
		break;
	case EvTail:
		k = snprintf(o, n, "u%lu.%03u #%d TAIL ctx=%x(id %x) tail=%x img HEAD=%x TAIL=%x START=%x CTL=%x\n",
					 ms, us, seq, v[6], v[0], v[1], v[2], v[3], v[4], v[5]);
		break;
	case EvWpBad:
		k = snprintf(o, n, "u%lu.%03u #%d E%u CSB-WP-OUT-OF-RANGE wp=%u ridx=%u (Apple's loop would bail) | %s\n",
					 ms, us, seq, r.eng, v[0], v[1], st);
		break;
	case EvEmpty:
		k = snprintf(o, n, "u%lu.%03u #%d E%u CSB-EMPTY r%u wp%u dw0=%08x dw1=%08x | %s\n", ms, us, seq, r.eng, v[0], v[1],
					 v[2], v[3], st);
		break;
	case EvValidate:
		k = snprintf(o, n, "u%lu.%03u #%d VALIDATE-MISMATCH g0=%x g1=%x id=%x expected=%x\n", ms, us, seq, v[0], v[1],
					 v[3], v[2]);
		break;
	default:
		k = snprintf(o, n, "u%lu.%03u #%d ?kind %u\n", ms, us, seq, r.kind);
	}
	return clampn(k, n);
}

// Live render (and blitter) engine registers. Read-only MMIO, no forcewake: while an engine is busy or hung its
// domain is awake; when asleep the reads return 0 (which itself says "idle"). Gen12 moved the GPU page-fault register
// to 0xcec4 (Apple's Gen11 code only knows 0x4094), so both are read.
struct Reg { uint32_t off; const char *name; bool key; };
const Reg kRegs[] {
	{0x2034, "HEAD", true}, {0x2030, "TAIL", true}, {0x2038, "START", true}, {0x203c, "CTL", false},
	{0x2074, "ACTHD", true}, {0x205c, "ACTHDu", false}, {0x2140, "BB", true}, {0x2168, "BBu", false},
	{0x2234, "ELS_LO", true}, {0x2238, "ELS_HI", true}, {0x23a0, "CSPTR", true}, {0x2064, "IPEIR", true},
	{0x2068, "IPEHR", true}, {0x20b0, "EIR", true}, {0x20b8, "ESR", true}, {0x209c, "MIMODE", false},
	{0x206c, "INSTDONE", false}, {0x2078, "DMAFADD", false}, {0xcec4, "FAULT12", true}, {0xceb8, "TLB0", true},
	{0xcebc, "TLB1", true}, {0x4094, "FAULT8", true}, {0xb134, "L3ALLOC", true}, {0x190010, "MSTRIRQ", false}, {0x190018, "GTIDW0", false},
	{0x22034, "bHEAD", true}, {0x22030, "bTAIL", true}, {0x22234, "bELS", true},
	{0xe4f4, "ROWCHK2", true}, {0xe48c, "ROWCHK4", true}, {0xe18c, "SMPMODE", true},   // Gen12 rcs WA registers
};
constexpr size_t kNRegs = sizeof(kRegs) / sizeof(kRegs[0]);
uint32_t gRegPrev[kNRegs];
// GT power management, logged on every change (flusher: each 100 ms tick, every 2 ms with tracebatch). Vision leaves the
// machine to freeze seconds to a minute AFTER its GPU work (2026-10-31: killed at client 150, froze ~60 s later, idle),
// which points at power management (Apple's ICL code: setGTFrequencyMMIO / changeFrequencyWait write RPNSWREQ 0xa008
// and poll GT_PERF_STATUS 0x145948). The last PM line before a freeze shows what the power side was doing.
const Reg kPmRegs[] {
	{0xa008, "RPNSWREQ", true}, {0xa01c, "RPSTAT1", true}, {0x145948, "PERFSTS", false}, {0xa090, "RCCTL", true},
	{0xa094, "RCSTATE", true}, {0x138124, "PCODEMB", true}, {0x138128, "PCODED0", true}, {0xa168, "PMIMR", true},
	{0x130044, "FWACKGT", true}, {0xd84, "FWACKRN", true},
};
constexpr size_t kNPm = sizeof(kPmRegs) / sizeof(kPmRegs[0]);
uint32_t gPmPrev[kNPm];
// GT register reads from the flusher (2026-10-31). Apple never touches GT registers without forcewake
// (IntelAccelerator::SafeForceWakeMultithreaded: masked bit into 0xa278/0xa188, poll the 0xd84/0x130044 acks; 300 x
// 0.3 s retries, then panic). Our snapshots read ~45 GT registers every 100 ms (every 2 ms with tracebatch) blind since
// boot, through every RC6 / power-gate entry and exit -- the prime suspect for the silent whole-machine freezes (they
// hit with the GPU idle, before Vision even started, never under steady load). debug.irisxe_mmiopoll: 0 (default) =
// only while the GT is already awake (an ack bit set), holding our own forcewake bit for the reads; 1 = the old blind
// reads; 2 = never. Always-on registers (acks, MCHBAR mirror, pcode, master IRQ) are read regardless.
uint32_t gMmioPoll = 0;
uint32_t gGtSkipped = 0;
inline bool aonReg(uint32_t off) { return off >= 0x130000 || off == 0xd84; }
int gtReadBegin(uint8_t *mmio);
void gtReadEnd(uint8_t *mmio, int how);
size_t pmLine(char *o, size_t n) {
	uint8_t *mmio = gAccel && gStarted ? rdp(gAccel, 0x1270) : nullptr;
	if (!mmio || n < 300) return 0;
	uint32_t cur[kNPm];
	bool changed = false;
	int gt = gtReadBegin(mmio);
	for (size_t i = 0; i < kNPm; i++) {
		cur[i] = gt || aonReg(kPmRegs[i].off) ? rd32(mmio, kPmRegs[i].off) : 0;
		if (kPmRegs[i].key && cur[i] != gPmPrev[i]) changed = true;
	}
	gtReadEnd(mmio, gt);
	if (!changed) return 0;
	size_t len = clampn(snprintf(o, n, "u%llu PM%s", static_cast<unsigned long long>(nowMs()), gt ? "" : " (GT asleep)"), n);
	for (size_t i = 0; i < kNPm && len + 24 < n; i++) {
		len += clampn(snprintf(o + len, n - len, " %s=%x", kPmRegs[i].name, cur[i]), n - len);
		gPmPrev[i] = cur[i];
	}
	if (len + 1 < n) o[len++] = '\n';
	return len;
}
uint32_t gMmioLines = 0, gMmioTick = 0;

volatile bool gFaultSeen = false;   // snapMmio saw a page fault (FAULT12 valid) or an instruction error (ESR)
bool redumpLast(const char *why);   // defined with dumpFixBatch
size_t snapMmio(char *o, size_t n) {
	uint8_t *mmio = gAccel && gStarted ? rdp(gAccel, 0x1270) : nullptr;   // only once start() has returned
	if (!mmio || n < 400) return 0;
	uint32_t cur[kNRegs];
	bool changed = gMmioLines == 0;
	int gt = gtReadBegin(mmio);
	for (size_t i = 0; i < kNRegs; i++) {
		cur[i] = gt || aonReg(kRegs[i].off) ? rd32(mmio, kRegs[i].off) : 0;
		if (kRegs[i].key && cur[i] != gRegPrev[i]) changed = true;
	}
	gtReadEnd(mmio, gt);
	gMmioTick++;
	// Every change for the first 1500 lines; after that one line per ~10 s so a hang is still visible.
	if (!changed && gMmioTick % 20) return 0;
	if (gMmioLines >= 1500 && gMmioTick % 20) return 0;
	gMmioLines++;
	uint64_t abs = 0, ns = 0;
	clock_get_uptime(&abs);
	absolutetime_to_nanoseconds(abs, &ns);
	size_t len = clampn(snprintf(o, n, "u%lu.%03u MMIO", static_cast<unsigned long>(ns / 1000000),
								 static_cast<unsigned>((ns / 1000) % 1000)), n);
	uint32_t f12 = 0, t0 = 0, t1 = 0;
	for (size_t i = 0; i < kNRegs && len + 32 < n; i++) {
		len += clampn(snprintf(o + len, n - len, " %s=%x", kRegs[i].name, cur[i]), n - len);
		if (kRegs[i].off == 0xcec4) f12 = cur[i];
		else if (kRegs[i].off == 0xceb8) t0 = cur[i];
		else if (kRegs[i].off == 0xcebc) t1 = cur[i];
		gRegPrev[i] = cur[i];
	}
	for (size_t i = 0; i < kNRegs; i++)
		if ((kRegs[i].off == 0xcec4 && (cur[i] & 1)) || (kRegs[i].off == 0x20b8 && cur[i])) gFaultSeen = true;
	// Decode the Gen12 page-fault VA from RING_FAULT_REG(0xcec4).valid + FAULT_TLB_DATA0/1 (0xceb8/0xcebc):
	// addr = (DATA1[3:0] << 44) | (DATA0 << 12)  (i915 gen8_report_fault). Only meaningful while the valid bit is set.
	if ((f12 & 1) && len + 40 < n) {
		uint64_t va = ((static_cast<uint64_t>(t1) & 0xf) << 44) | (static_cast<uint64_t>(t0) << 12);
		len += clampn(snprintf(o + len, n - len, " FAULTVA=%llx", va), n - len);
	}
	if (len + 1 < n) o[len++] = '\n';
	return len;
}

// ---- Forcewake MMIO access + the Gen12 MOCS tables (fwtest --mmio / --mocs) ----------------------------------------
// Apple's ICL driver programs its 64-entry MOCS table into the Gen11 PER-ENGINE registers 0xc800 + engine*0x100
// (IGMemoryManager, TEXT 0x140858d6; table at 0x1410ecf0) and its L3 control table into LNCFCMOCS 0xb020..0xb09c
// (0x1408587e, table 0x1410ec70). Gen12 has no per-engine MOCS: every surface's MOCS index looks up GLOBAL_MOCS
// 0x4000 + idx*4, which nobody programs on this machine (an SRM from a user batch reads 0 for all 64; LNCFCMOCS too).
// So every surface runs with control 0 / L3 control 0 ("direct") whatever index Apple put in its RENDER_SURFACE_STATE.
// kAppleMocs/kAppleL3cc are Apple's tables verbatim; debug.irisxe_mocs writes them to the Gen12 locations.
const uint32_t kAppleMocs[64] = {
	0x00000051, 0x00000050, 0x00000057, 0x00000017, 0x00000077, 0x00000037, 0x0000005b, 0x0000001b,
	0x0000007b, 0x0000003b, 0x00000053, 0x00000013, 0x00000070, 0x00000030, 0x0000005f, 0x0000001f,
	0x0000007f, 0x0000003f, 0x00000027, 0x0000002b, 0x00000020, 0x00000010, 0x0000006f, 0x00000060,
	0x00010037, 0x00010077, 0x00008037, 0x00000050, 0x00000050, 0x00000050, 0x00000050, 0x00000050,
	0x00000051, 0x00000010, 0x00000057, 0x00000017, 0x00000077, 0x00000035, 0x0000005b, 0x0000001b,
	0x0000007b, 0x0000003b, 0x00000053, 0x00000013, 0x00000070, 0x00000030, 0x0000005f, 0x0000001f,
	0x0000007f, 0x0000003f, 0x0000006f, 0x0000002b, 0x00000020, 0x00000050, 0x00000027, 0x00010037,
	0x00000037, 0x00000060, 0x00000050, 0x00000050, 0x00000050, 0x00000050, 0x00000050, 0x00000050,
};
const uint32_t kAppleL3cc[32] = {   // two 16-bit entries per register: 0x10 = L3 uncached, 0x30 = L3 write-back
	0x00100010, 0x00100010, 0x00100010, 0x00100010, 0x00100010, 0x00100010, 0x00100010, 0x00100010,
	0x00100010, 0x00100010, 0x00100010, 0x00100010, 0x00100010, 0x00100010, 0x00100010, 0x00100010,
	0x00300030, 0x00300030, 0x00300030, 0x00300030, 0x00300030, 0x00300030, 0x00300030, 0x00300030,
	0x00300030, 0x00300030, 0x00300030, 0x00300030, 0x00300030, 0x00100010, 0x00100010, 0x00100010,
};
// Our own forcewake request bit (Apple's SafeForceWake uses its own bit in the same masked registers; the hardware
// stays awake while any bit is set, so the two never fight). Render 0xa278 (ack 0xd84), GT 0xa188 (ack 0x130044).
constexpr uint32_t kFwBit = 1u << 7;
inline void wr32(void *p, uint32_t off, uint32_t v) {
	*reinterpret_cast<volatile uint32_t *>(reinterpret_cast<uint8_t *>(p) + off) = v;
}
bool fwGet(uint8_t *mmio) {
	wr32(mmio, 0xa278, kFwBit << 16 | kFwBit);
	wr32(mmio, 0xa188, kFwBit << 16 | kFwBit);
	for (int i = 0; i < 500; i++) {   // ~5 ms
		if ((rd32(mmio, 0xd84) & kFwBit) && (rd32(mmio, 0x130044) & kFwBit)) return true;
		IODelay(10);
	}
	return false;
}
void fwPut(uint8_t *mmio) {
	wr32(mmio, 0xa278, kFwBit << 16);
	wr32(mmio, 0xa188, kFwBit << 16);
}
// 0 = do not read GT registers now, 1 = read blind (mmiopoll 1), 2 = read, our forcewake held (release in gtReadEnd)
int gtReadBegin(uint8_t *mmio) {
	if (gMmioPoll == 1) return 1;
	if (gMmioPoll >= 2) return 0;
	if (!(rd32(mmio, 0xd84) & 0xffff) || !(rd32(mmio, 0x130044) & 0xffff)) { gGtSkipped++; return 0; }   // asleep
	if (!fwGet(mmio)) { fwPut(mmio); gGtSkipped++; return 0; }
	return 2;
}
void gtReadEnd(uint8_t *mmio, int how) { if (how == 2) fwPut(mmio); }
// GT clock (2026-10-31). Apple asks the framebuffer driver what to put in RPNSWREQ 0xa008: submitExecList,
// csbProcessElementSwitch and the change-frequency timer call accel[+0xdf8] callback table slot +0x40,
// pmNotify(prioIdx, 1, u64 *tbl, u32 *out), and on return 0 write *out to 0xa008 (the real one,
// AppleIntelFramebufferController::pmNotify, returns (ratio50MHz * 3) << 23). With no ICL framebuffer loaded Apple
// runs standalone ("Could not register with IOFB!") and initLocalCallbackSupport fills that slot with _pmNotify, a stub
// that returns 0 without touching *out: every render submit wrote 0 and the GPU sat at RPn (100 MHz, RP0 1300). We
// swap the slot for gtPmNotify: render engine active within gGtHoldMs (render submit, render CSB event, or ACTHD moved)
// -> request gGtMhz (default RP0); idle -> we write the idle request ourselves and return an error, so Apple neither
// overwrites it nor re-arms its 4-40 ms timer (handleChangeFrequencyInterrupt only re-arms on success).
uint32_t gGtMhz = 0xffffffffu;   // busy request; 0xffffffff = RP0, 0 = leave Apple's stub (boot-arg irisxe-gtmhz)
uint32_t gGtIdleMhz = 0;         // idle request; 0 = RPn
uint32_t gGtHoldMs = 100;
uint32_t gGtCalls = 0, gGtIdles = 0, gGtInstalled = 0;
volatile uint64_t gGtLastMs = 0;
volatile bool gGtHigh = false;   // our last request was the busy one
mach_vm_address_t addrPmStub = 0;
void gtActive() { gGtLastMs = nowMs(); }
uint32_t gtReq(uint8_t *mmio, uint32_t mhz, bool wantMax) {
	uint32_t cap = rd32(mmio, 0x145998);   // RP_STATE_CAP: RP0 bits 7:0, RPn bits 23:16, 50 MHz units
	uint32_t rp0 = cap & 0xff, rpn = (cap >> 16) & 0xff;
	uint32_t r = (wantMax ? mhz == 0xffffffffu : mhz == 0) ? (wantMax ? rp0 : rpn) : mhz / 50;
	if (r > rp0) r = rp0;
	if (r < rpn) r = rpn;
	return (r * 3) << 23;   // GEN9_FREQUENCY: 16.67 MHz units in bits 31:23
}
int gtPmNotify(uint32_t, uint32_t, uint64_t *, uint32_t *out) {
	uint8_t *mmio = (gAccel && gStarted ? rdp(gAccel, 0x1270) : nullptr);
	if (!mmio || !out) return 0;
	OSIncrementAtomic(&gGtCalls);
	if (nowMs() - gGtLastMs <= gGtHoldMs) {
		*out = gtReq(mmio, gGtMhz, true);   // RP_STATE_CAP 0x145998 is MCHBAR (always on)
		gGtHigh = true;
		return 0;
	}
	return 0xe00002d5;   // kIOReturnNotReady: Apple skips its write and stops its timer; gtIdleCheck lowers the clock
}
// Flusher, every 100 ms: GT idle for gGtHoldMs and still at the busy request -> idle request, under forcewake (Apple's
// timer is NOT running when the GT goes idle, so it never asks; measured 2026-10-31: stayed at 1100 MHz while idle).
void gtIdleCheck() {
	uint8_t *mmio = gAccel && gStarted ? rdp(gAccel, 0x1270) : nullptr;
	if (!mmio || !gGtInstalled || !gGtHigh || nowMs() - gGtLastMs <= gGtHoldMs) return;
	gGtHigh = false;
	bool awake = fwGet(mmio);
	if (awake) wr32(mmio, 0xa008, gtReq(mmio, gGtIdleMhz, false));
	fwPut(mmio);
	if (awake) OSIncrementAtomic(&gGtIdles);
	else gGtHigh = true;   // retry next tick
}
// Called once Apple's start has returned (the callback table exists by then).
void gtInstall() {
	if (!gGtMhz || !gAccel || !addrPmStub) { trail("GTFREQ: not installed (gtmhz %u, stub %d)", gGtMhz, addrPmStub != 0); return; }
	auto tbl = reinterpret_cast<mach_vm_address_t *>(rdp(gAccel, 0xdf8));
	if (!tbl) { trail("GTFREQ: no callback table at accel+0xdf8"); return; }
	if (tbl[8] != addrPmStub) {   // a real framebuffer registered: its pmNotify knows better
		trail("GTFREQ: slot +0x40 is %llx, not the standalone stub %llx: left alone", tbl[8], addrPmStub);
		return;
	}
	tbl[8] = reinterpret_cast<mach_vm_address_t>(gtPmNotify);
	gGtInstalled = 1;
	uint8_t *mmio = (gAccel && gStarted ? rdp(gAccel, 0x1270) : nullptr);
	uint32_t cap = mmio ? rd32(mmio, 0x145998) : 0;
	trail("GTFREQ: pmNotify stub replaced; RP_STATE_CAP %x (RP0 %u MHz, RPn %u MHz), busy %u idle %u hold %u ms", cap,
		  (cap & 0xff) * 50, ((cap >> 16) & 0xff) * 50, gGtMhz, gGtIdleMhz, gGtHoldMs);
}
SYSCTL_UINT(_debug, OID_AUTO, irisxe_gtmhz, CTLFLAG_RW | CTLFLAG_ANYBODY, &gGtMhz, 0,
			"IrisXe: GT busy clock request MHz (0xffffffff = RP0; boot-arg irisxe-gtmhz=0 keeps Apple's stub)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_gtidlemhz, CTLFLAG_RW | CTLFLAG_ANYBODY, &gGtIdleMhz, 0, "IrisXe: GT idle clock MHz (0 = RPn)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_gtholdms, CTLFLAG_RW | CTLFLAG_ANYBODY, &gGtHoldMs, 0, "IrisXe: GT busy hold ms");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_gtcalls, CTLFLAG_RD | CTLFLAG_ANYBODY, &gGtCalls, 0, "IrisXe: pmNotify calls");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_gtidles, CTLFLAG_RD | CTLFLAG_ANYBODY, &gGtIdles, 0, "IrisXe: idle requests");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_mmiopoll, CTLFLAG_RW | CTLFLAG_ANYBODY, &gMmioPoll, 0,
			"IrisXe: GT register snapshots 0 = only while awake, under forcewake; 1 = blind (old); 2 = never (boot-arg irisxe-mmiopoll)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_gtskipped, CTLFLAG_RD | CTLFLAG_ANYBODY, &gGtSkipped, 0, "IrisXe: snapshots skipped, GT asleep");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_gtinstalled, CTLFLAG_RD | CTLFLAG_ANYBODY, &gGtInstalled, 0, "IrisXe: pmNotify replaced");
// Writes are limited to cache/L3 control: GLOBAL_MOCS, LNCFCMOCS, the L3 SQC block, the render chicken registers.
bool mmioWritable(uint32_t r) {
	return (r >= 0x4000 && r < 0x4100) || (r >= 0xb000 && r < 0xb200) || (r >= 0xb400 && r < 0xb500) ||
		   (r >= 0x7000 && r < 0x7400) || (r >= 0xe000 && r < 0xe800);
}
uint32_t gMmioVal = 0, gMocs = 0, gMocsDone = 0;
uint8_t *liveMmio() { return gAccel && gStarted ? rdp(gAccel, 0x1270) : nullptr; }
// debug.irisxe_mmiord = reg: read it (under forcewake) into debug.irisxe_mmioval (0xffffffff if not awake/invalid)
int sysctlMmioRd(struct sysctl_oid *oidp, void *, int, struct sysctl_req *req) {
	uint32_t r = 0;
	int err = sysctl_handle_int(oidp, &r, 0, req);
	if (err || !req->newptr) return err;
	uint8_t *mmio = liveMmio();
	if (!mmio || (r & 3) || r >= 0x200000) { gMmioVal = 0xffffffffu; return EINVAL; }
	bool awake = fwGet(mmio);
	gMmioVal = awake ? rd32(mmio, r) : 0xffffffffu;
	fwPut(mmio);
	return awake ? 0 : EBUSY;
}
// debug.irisxe_mmiowr = reg: write debug.irisxe_mmioval to it (under forcewake), then read it back into mmioval
int sysctlMmioWr(struct sysctl_oid *oidp, void *, int, struct sysctl_req *req) {
	uint32_t r = 0;
	int err = sysctl_handle_int(oidp, &r, 0, req);
	if (err || !req->newptr) return err;
	uint8_t *mmio = liveMmio();
	if (!mmio || (r & 3) || !mmioWritable(r)) return EPERM;
	bool awake = fwGet(mmio);
	uint32_t v = gMmioVal;
	if (awake) { wr32(mmio, r, v); gMmioVal = rd32(mmio, r); }
	fwPut(mmio);
	trail("MMIOWR %05x = %08x -> reads %08x%s", r, v, gMmioVal, awake ? "" : " (NO FORCEWAKE ACK, not written)");
	return awake ? 0 : EBUSY;
}
// Program Apple's tables into the Gen12 locations. bit0 GLOBAL_MOCS 0x4000 (64 entries), bit1 LNCFCMOCS 0xb020.
bool programMocs(uint32_t what) {
	uint8_t *mmio = liveMmio();
	if (!mmio || !fwGet(mmio)) { if (mmio) fwPut(mmio); trail("MOCS %x: no MMIO / forcewake", what); return false; }
	uint32_t bad = 0;
	if (what & 1)
		for (uint32_t i = 0; i < 64; i++) { wr32(mmio, 0x4000 + i * 4, kAppleMocs[i]); bad += rd32(mmio, 0x4000 + i * 4) != kAppleMocs[i]; }
	if (what & 2)
		for (uint32_t i = 0; i < 32; i++) { wr32(mmio, 0xb020 + i * 4, kAppleL3cc[i]); bad += rd32(mmio, 0xb020 + i * 4) != kAppleL3cc[i]; }
	uint32_t m35 = rd32(mmio, 0x4000 + 35 * 4), l35 = rd32(mmio, 0xb020 + 17 * 4);
	fwPut(mmio);
	gMocsDone++;
	trail("MOCS %x programmed (#%u): %u readback mismatches; GLOBAL_MOCS[35]=%08x LNCFCMOCS[34/35]=%08x", what, gMocsDone, bad, m35, l35);
	return !bad;
}
// debug.irisxe_mocs = bits: program now (see programMocs); boot-arg irisxe-mocs=bits does it at the first submission
int sysctlMocs(struct sysctl_oid *oidp, void *, int, struct sysctl_req *req) {
	uint32_t v = gMocs;
	int err = sysctl_handle_int(oidp, &v, 0, req);
	if (err || !req->newptr) return err;
	gMocs = v;
	return !v || programMocs(v) ? 0 : EIO;
}
SYSCTL_PROC(_debug, OID_AUTO, irisxe_mmiord, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_ANYBODY, nullptr, 0, sysctlMmioRd, "IU",
			"IrisXe: read MMIO reg into irisxe_mmioval");
SYSCTL_PROC(_debug, OID_AUTO, irisxe_mmiowr, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_ANYBODY, nullptr, 0, sysctlMmioWr, "IU",
			"IrisXe: write irisxe_mmioval to a cache-control MMIO reg");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_mmioval, CTLFLAG_RW | CTLFLAG_ANYBODY, &gMmioVal, 0, "IrisXe: MMIO value");
SYSCTL_PROC(_debug, OID_AUTO, irisxe_mocs, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_ANYBODY, nullptr, 0, sysctlMocs, "IU",
			"IrisXe: program Apple's MOCS (1) / L3CC (2) tables into the Gen12 registers");

uint32_t gStatSig = 0;
size_t statLine(char *o, size_t n) {
	uint32_t sig = static_cast<uint32_t>(gEvTotal) * 31 + static_cast<uint32_t>(gEvDropped) * 7 + gCntSub + gCntTail;
	if (sig == gStatSig) return 0;
	gStatSig = sig;
	uint64_t abs = 0, ns = 0;
	clock_get_uptime(&abs);
	absolutetime_to_nanoseconds(abs, &ns);
	return clampn(snprintf(o, n,
		"u%lu STAT csb[ia,pre,es,ai]=%d,%d,%d,%d act[org,fb-ia,fb-ai,skip]=%d,%d,%d,%d submit=%d tail=%d wpbad=%d empty=%d "
		"valbad=%d stale[wait,mmio]=%d,%d events=%d dropped=%d\n", static_cast<unsigned long>(ns / 1000000), gCntCsb[0],
		gCntCsb[1], gCntCsb[2], gCntCsb[3], gCntAct[0], gCntAct[1], gCntAct[2], gCntAct[3], gCntSub, gCntTail, gCntWpBad,
		gCntEmpty, gCntValBad, gCntStaleWait, gCntStaleMmio, gEvTotal, gEvDropped), n);
}

char gFlushBuf[160 * 1024];
extern uint32_t gFailFired;
extern volatile int gFailPid;
extern volatile SInt32 gFailKill;
// Submit failpoint (see gFailSubmits): the submit hook only flags it; proc_signal needs thread context.
void failKillCheck() {
	if (gFailKill != 1 || !gFailPid) return;
	gFailFired = 2;
	proc_signal(gFailPid, SIGKILL);
	trail("FAILPOINT: SIGKILL sent to pid %d", gFailPid);
	gFailKill = 2;
}
char gFastBuf[32 * 1024];
// Append the trail() lines queued from other threads (see trail) to buf, single consumer (the flusher).
size_t drainTxt(char *buf, size_t size, size_t len, size_t cap) {
	while (gTxtFlushed != gTxtHead && len < cap) {
		SInt32 seq = gTxtFlushed;
		TxtRec &r = gTxt[seq % kTxtN];
		if (r.ready != static_cast<uint32_t>(seq) + 1) break;
		len += clampn(snprintf(buf + len, size - len, "%s\n", r.s), size - len);
		r.ready = 0;
		gTxtFlushed = seq + 1;
	}
	return len;
}
void flusherMain(void *, wait_result_t) {
	{
		clock_sec_t sec = 0; clock_usec_t usec = 0;
		clock_get_calendar_microtime(&sec, &usec);
		trail("FLUSHER start (accel21 event trace): calendar %lu.%03u = uptime u%llu ms", static_cast<unsigned long>(sec),
			  usec / 1000, static_cast<unsigned long long>(nowMs()));
	}
	for (uint32_t tick = 1;; tick++) {
		gFlBeat = nowMs();
		flStep("loop");
		failKillCheck();
		if (gTraceBatch) {   // freeze diagnosis: queued lines (TB steps) reach disk within ~2 ms instead of 100
			for (int t = 0; t < 50; t++) {
				IOSleep(2);
				gFlBeat = nowMs();
				failKillCheck();
				size_t n = drainTxt(gFastBuf, sizeof(gFastBuf), 0, sizeof(gFastBuf) - 1024);
				flStep("mmio-pm");
				n += pmLine(gFastBuf + n, sizeof(gFastBuf) - n);
				flStep("mmio-prog");
				// GPU position: render ACTHD + current batch address. A machine freeze inside one submit (Vision: 15
				// batches, 371 dispatches) leaves the last PROG line = the command the GPU was on, within ~2 ms.
				uint8_t *pm = gAccel && gStarted ? rdp(gAccel, 0x1270) : nullptr;
				if (int gt = pm ? gtReadBegin(pm) : 0) {
					uint8_t *mmio = pm;
					static uint64_t lastHd = 0, lastBb = 0;
					uint64_t hd = static_cast<uint64_t>(rd32(mmio, 0x205c)) << 32 | rd32(mmio, 0x2074);
					uint64_t bb = static_cast<uint64_t>(rd32(mmio, 0x2168)) << 32 | rd32(mmio, 0x2140);
					gtReadEnd(mmio, gt);
					if (hd != lastHd || bb != lastBb) {
						lastHd = hd; lastBb = bb;
						n += clampn(snprintf(gFastBuf + n, sizeof(gFastBuf) - n, "u%llu PROG acthd=%llx bb=%llx\n",
											 static_cast<unsigned long long>(nowMs()), hd, bb), sizeof(gFastBuf) - n);
					}
				}
				flStep("loop");
				if (n) trailWrite(gFastBuf, n);
			}
		} else IOSleep(100);
		size_t len = 0, cap = sizeof(gFlushBuf) - 1024;
		while (gEvFlushed != gEvHead && len < cap) {
			SInt32 seq = gEvFlushed;
			EvRec &r = gEv[seq % kEvN];
			if (r.ready != static_cast<uint32_t>(seq) + 1) break;   // writer still filling it: next tick
			len += fmtEv(gFlushBuf + len, sizeof(gFlushBuf) - len, r, seq);
			r.ready = 0;
			gEvFlushed = seq + 1;                                    // single consumer
		}
		len = drainTxt(gFlushBuf, sizeof(gFlushBuf), len, cap);
		static SInt32 txtDropLogged = 0;
		if (gTxtDropped != txtDropLogged) {
			txtDropLogged = gTxtDropped;
			len += clampn(snprintf(gFlushBuf + len, sizeof(gFlushBuf) - len, "TRAILQ: %d queued lines dropped (queue full)\n",
								   txtDropLogged), sizeof(gFlushBuf) - len);
		}
		flStep("mmio-snap");
		gtIdleCheck();
		if (tick % 5 == 0) len += snapMmio(gFlushBuf + len, sizeof(gFlushBuf) - len);
		len += pmLine(gFlushBuf + len, sizeof(gFlushBuf) - len);
		flStep("loop");
		if (tick % 10 == 0) len += statLine(gFlushBuf + len, sizeof(gFlushBuf) - len);
		static uint32_t nrLogged = 0;   // physSane's non-RAM refusals: report the first addresses once they appear
		if (tick % 10 == 0 && gNonRamHits != nrLogged) {
			nrLogged = gNonRamHits;
			trail("NONRAM: %u phys accesses refused (not managed RAM); first %llx %llx %llx %llx", gNonRamHits,
				  gNonRamFirst[0], gNonRamFirst[1], gNonRamFirst[2], gNonRamFirst[3]);
		}
		for (uint32_t s = 0; gWdMs && s < arrsize(gWd); s++) {
			uint64_t st = gWd[s].start, ns = 0;
			if (!st) continue;
			absolutetime_to_nanoseconds(mach_absolute_time() - st, &ns);
			if (ns / 1000000 > gWdMs)
				panic("IrisXeAccel watchdog: %s hook inside one call %llu ms, step '%s' ctx %x bb %llx", s ? "CSB" : "submit",
					  ns / 1000000, gWd[s].what ? gWd[s].what : "?", gWd[s].ctx, gWd[s].bb);
		}
		if (len) trailWrite(gFlushBuf, len);
		for (uint32_t i = 0; i < kRawN; i++) {   // binary dumps queued by writeRaw from other threads
			if (gRaw[i].state != 2) continue;
			flStep("io-raw");
			writeRawNow(gRaw[i].path, gRaw[i].buf, gRaw[i].len);
			flStep("loop");
			trail("RAWQ: wrote %s (%u bytes, queued)", gRaw[i].path, gRaw[i].len);
			gRaw[i].state = 0;
		}
		static SInt32 rawDropLogged = 0;
		if (gRawDropped != rawDropLogged) { rawDropLogged = gRawDropped; trail("RAWQ: %d dumps dropped (slots busy)", rawDropLogged); }
		// first fault seen: re-read the last dumped batch NOW, before Apple's GPU-restart handling frees/clears it
		// (a manual debug.irisxe_redump after the hang only ever found zeros)
		if (gFaultSeen) { gFaultSeen = false; redumpLast("fault"); }
	}
}
// Stall watchdog (2026-10-31). The Vision freezes stop every disk logger at once while the screen still runs, and the
// hook watchdog above never fired -- it lives in the flusher, which blocks in its own disk write when I/O hangs. This
// thread does no I/O and no MMIO: if the flusher makes no progress for gStallMs it panics with what never reached
// disk (the chunk being written + the queued lines) and the flusher's step (io-* = disk hang, mmio-* = register
// read hang = GT/fabric). The panic report survives the reboot. If even this never fires, all CPUs are wedged.
uint32_t gStallMs = 5000;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_stallms, CTLFLAG_RW | CTLFLAG_ANYBODY, &gStallMs, 0,
			"IrisXe: panic if the trail flusher makes no progress this many ms (0 = off; boot-arg irisxe-stallms)");
char gStallBuf[12 * 1024];
size_t stallTail(char *o, size_t n, const char *src, size_t len, size_t keep) {
	if (!src || !len || n < 2) return 0;
	size_t from = len > keep ? len - keep : 0;
	while (from && from < len && src[from - 1] != '\n') from++;   // start on a line boundary
	size_t k = len - from < n - 1 ? len - from : n - 1;
	memcpy(o, src + from, k);
	o[k] = 0;
	return k;
}
void stallMain(void *, wait_result_t) {
	for (;;) {
		IOSleep(250);
		uint64_t beat = gFlBeat, now = nowMs();
		// armed once Apple's start returned and boot I/O has settled (a slow boot-time write must not panic the boot)
		if (!gStallMs || !beat || !gStarted || now < 60000 || now - beat <= gStallMs) continue;
		size_t n = 0, cap = sizeof(gStallBuf);
		uint64_t subMs = 0;
		if (uint64_t st = gWd[0].start) { uint64_t ns = 0; absolutetime_to_nanoseconds(mach_absolute_time() - st, &ns); subMs = ns / 1000000; }
		n += clampn(snprintf(gStallBuf + n, cap - n,
							 "IrisXeAccel STALL: flusher no progress %llu ms; step '%s' for %llu ms; u%llu; submit hook %s (%llu ms, '%s' ctx %x)"
							 " CSB hook %s; subs %d allowed %u; txt head %d flushed %d dropped %d\n--- in-flight write (%lu bytes), tail:\n",
							 now - beat, gFlStep ? gFlStep : "?", now - gFlStepMs, now, gWd[0].start ? "IN" : "out", subMs,
							 gWd[0].what ? gWd[0].what : "-", gWd[0].ctx, gWd[1].start ? "IN" : "out", gCntSub, gAllowed,
							 gTxtHead, gTxtFlushed, gTxtDropped, static_cast<unsigned long>(gFlIoBuf ? gFlIoLen : 0)), cap - n);
		n += stallTail(gStallBuf + n, cap - n, gFlIoBuf, gFlIoBuf ? gFlIoLen : 0, 4000);
		n += clampn(snprintf(gStallBuf + n, cap - n, "\n--- queued, not written:\n"), cap - n);
		SInt32 head = gTxtHead, from = gTxtFlushed;
		if (head - from > 30) from = head - 30;
		for (SInt32 q = from; q != head && n + kTxtLen + 2 < cap; q++) {
			TxtRec &r = gTxt[q % kTxtN];
			if (r.ready != static_cast<uint32_t>(q) + 1) continue;
			n += clampn(snprintf(gStallBuf + n, cap - n, "%.*s\n", static_cast<int>(kTxtLen), r.s), cap - n);
		}
		panic("%s", gStallBuf);
	}
}
void startFlusher() {
	if (gFlusher) return;
	thread_t th = nullptr;
	if (kernel_thread_start(flusherMain, nullptr, &th) == KERN_SUCCESS) {
		gFlusher = th;
		thread_deallocate(th);
	} else trail("FLUSHER: kernel_thread_start failed");
	thread_t st = nullptr;
	if (kernel_thread_start(stallMain, nullptr, &st) == KERN_SUCCESS) thread_deallocate(st);
	else trail("STALL watchdog: kernel_thread_start failed");
}

// ---- CSB handlers ------------------------------------------------------------------------------------------------
// Apple's four handlers (pfnCsbProcessContextSwitchType, indexed by bsf(dw0 & 0xf)) and what they dereference:
//   0 csbProcessIdleToActive  : toggles cs->[0x50], clears the old port, no deref of the slots -> always safe.
//   1 csbProcessPreempted     : derefs active +0x30; if active +0x38 is set also derefs pending +0x30. Requeues the
//                               preempted items (unless LITE_RESTORE bit15 / COMPLETE bit4), then toggles the port.
//   2 csbProcessElementSwitch : derefs active +0x30 AND +0x38; retires +0x30, shifts +0x38 into +0x30.
//   3 csbProcessActiveToIdle  : derefs active +0x30; retires it (requeues +0x38 if any), clears the port.
// The wrappers check exactly those pointers and fall back to the nearest safe handler instead of faulting.
void callIdleActive(void *cs, const void *entry) {
	if (addrIdleActive) reinterpret_cast<void (*)(void *, const void *)>(addrIdleActive)(cs, entry);
}
uint32_t gCsbSkipped = 0;
bool slotSafe(void *cs, bool needPair) {
	if (!cs) return false;
	uint32_t idx = rd32(cs, 0x50);
	if (idx > 1) return false;                                   // dual-port execlist: index must be 0 or 1
	if (!slotItem(cs, idx, 0)) return false;
	if (needPair && !slotItem(cs, idx, 1)) return false;
	return true;
}
void noteAction(void *cs, int typ, int act) {
	OSIncrementAtomic(&gCntAct[act & 3]);
	ev(EvHandler, cs, static_cast<uint32_t>(typ), static_cast<uint32_t>(act));
}
void noteAfter(void *cs, int typ, int act) { ev(EvHandlerAfter, cs, static_cast<uint32_t>(typ), static_cast<uint32_t>(act)); }

void wrapActiveToIdle(void *cs, const void *entry) {
	if (engOf(cs) == 0) gtActive();
	if (!slotSafe(cs, false)) { OSIncrementAtomic(&gCsbSkipped); noteAction(cs, 3, 3); return; }
	noteAction(cs, 3, 0);
	FunctionCast(wrapActiveToIdle, orgActiveToIdle)(cs, entry);
	noteAfter(cs, 3, 0);
}
void wrapPreempted(void *cs, const void *entry) {
	uint32_t idx = cs ? rd32(cs, 0x50) : 2;
	bool ok = orgPreempted && idx <= 1 && slotItem(cs, idx, 0) && (!slotItem(cs, idx, 1) || slotItem(cs, 1 - idx, 0));
	if (!ok) {   // nothing (consistent) to preempt: the promote itself is idle->active
		noteAction(cs, 1, 1);
		callIdleActive(cs, entry);
		noteAfter(cs, 1, 1);
		return;
	}
	noteAction(cs, 1, 0);
	FunctionCast(wrapPreempted, orgPreempted)(cs, entry);
	noteAfter(cs, 1, 0);
}
void wrapElementSwitch(void *cs, const void *entry) {
	if (engOf(cs) == 0) gtActive();
	if (!slotSafe(cs, false)) { OSIncrementAtomic(&gCsbSkipped); noteAction(cs, 2, 3); return; }
	if (!slotSafe(cs, true)) {   // no second element to switch to: the active element simply completed
		noteAction(cs, 2, 2);
		FunctionCast(wrapActiveToIdle, orgActiveToIdle)(cs, entry);
		noteAfter(cs, 2, 2);
		return;
	}
	noteAction(cs, 2, 0);
	FunctionCast(wrapElementSwitch, orgElementSwitch)(cs, entry);
	noteAfter(cs, 2, 0);
}

// Gen12 CSB entry -> the Gen11 entry Apple's handlers read (accel21; replaces the 2-way classify of accel20).
// Gen12 (i915 intel_execlists_submission.c): dw0[25:15] = ctx switched TO, dw1[25:15] = ctx switched AWAY from,
// 0x7ff = idle; dw0 bit0 = SWITCHED_TO_NEW_QUEUE; dw1[3:0] = switch detail (0 complete, 1-4 waits, 5 preempted).
// i915 reduces every entry to PROMOTE (!away_valid || new_queue: the pending execlist became active) or COMPLETE
// (active element 0 finished, advance to element 1). Apple's Gen11 state machine needs the finer gen8 event, which
// the pair (away, to, new_queue) determines exactly:
//   away idle                     -> IDLE_ACTIVE    0x1                      (typ 0)
//   away valid, new_queue         -> PREEMPTED      0x2 [|COMPLETE if detail 0] [|LITE_RESTORE 0x8000 if to==away] (typ 1)
//   away valid, !new_queue, to ok -> ELEMENT_SWITCH 0x4 [|COMPLETE]          (typ 2: element 1 of the SAME execlist)
//   away valid, !new_queue, idle  -> ACTIVE_IDLE    0x8 [|COMPLETE]          (typ 3)
// Wait details map to the gen8 bits Apple tests (semaphore = bit7 -> requeue to the wait queue).
// dw1 = away (or to) id << 5, which also satisfies ContextStatusBufferValidate ((dw1>>5)&0x7ff == ctx+0x7c).
// accel20 mapped "element 0 complete, element 1 now running" to ACTIVE_IDLE: Apple then cleared BOTH slots and
// requeued element 1 while it was still running on the GPU -> lite-restore loop + the 50k-event CSB storm on ctx 6.
bool gen12ToGen11(uint32_t dw0, uint32_t dw1, uint32_t &g0, uint32_t &g1, int &typ) {
	uint32_t toId = (dw0 >> 15) & 0x7ff, awayId = (dw1 >> 15) & 0x7ff;
	bool toValid = dw0 && toId != 0x7ff, awayValid = dw1 && awayId != 0x7ff;
	if (!toValid && !awayValid) return false;
	bool newq = dw0 & 1;
	uint32_t detail = dw1 & 0xf;
	uint32_t wait = detail == 1 ? 0x20 : detail == 2 ? 0x40 : detail == 4 ? 0x80 : detail == 3 ? 0x100 : 0;
	uint32_t complete = detail == 0 ? 0x10 : 0;
	if (!awayValid)  { typ = 0; g0 = 0x1; g1 = toId << 5; }
	else if (newq)   { typ = 1; g0 = 0x2 | complete | wait | (toValid && toId == awayId ? 0x8000 : 0); g1 = awayId << 5; }
	else if (toValid){ typ = 2; g0 = 0x4 | complete | wait; g1 = awayId << 5; }
	else             { typ = 3; g0 = 0x8 | complete | wait; g1 = awayId << 5; }
	return true;
}

void dispatchCsb(void *cs, int typ, const uint32_t *g) {
	OSIncrementAtomic(&gCntCsb[typ & 3]);
	switch (typ) {
	case 0: noteAction(cs, 0, 0); callIdleActive(cs, g); noteAfter(cs, 0, 0); break;
	case 1: wrapPreempted(cs, g); break;
	case 2: wrapElementSwitch(cs, g); break;
	default: wrapActiveToIdle(cs, g); break;
	}
}

// irisxecsb=4: Apple's HWSP-mode processContextStatusBuffer (0x140b1abe) reimplemented. wp = [hwsp+0xbc] (bail if
// > 5, as Apple does); while ridx (cs[0x1c04]) != wp: ridx = (ridx+1) % 6, store it, translate the Gen12 entry at
// hwsp+0x40+ridx*8 into a LOCAL Gen11 entry and dispatch it. Nothing is written to the status page, so there is no
// rewrite race with the GPU and no stale entry is ever replayed (accel20 re-dispatched the boot entries post-start).
// Tiger Lake erratum (i915 csb_read/wa_csb_read, tgl:HSDES#22011248461 + #22011327657): the GPU can publish the new
// write pointer before the entry itself is globally visible, so a fresh pointer can come with a STALE entry. i915
// consumes every entry by overwriting it with all-ones, spins up to 10 us when it reads all-ones, then falls back to
// the MMIO copy (engine base + 0x370 + idx*8). Same here; an all-zero slot (never written: a real Gen12 entry always
// carries a ctx id or the 0x7ff idle id) is treated as not-landed too. Apple's ICL code has no such workaround.
void readCsbEntry(void *cs, uint8_t *hwsp, uint32_t r, uint32_t &dw0, uint32_t &dw1) {
	auto ep = reinterpret_cast<volatile uint32_t *>(hwsp + 0x40 + r * 8);
	dw0 = ep[0]; dw1 = ep[1];
	auto unlanded = [](uint32_t a, uint32_t b) { return (a == 0xffffffff && b == 0xffffffff) || (a == 0 && b == 0); };
	if (unlanded(dw0, dw1)) {
		for (int us = 0; us < 100 && unlanded(dw0, dw1); us++) { IODelay(1); dw0 = ep[0]; dw1 = ep[1]; }
		if (!unlanded(dw0, dw1)) OSIncrementAtomic(&gCntStaleWait);
		else {
			uint8_t *eng = rdp(cs, 0x28);   // engine info: +0x29 = CSB buffer MMIO offset (Apple's MMIO-mode reader)
			uint8_t *mmio = gAccel ? rdp(gAccel, 0x1270) : nullptr;
			if (eng && mmio) {
				uint32_t off = rd32(eng, 0x29) + r * 8;
				if (off < 0x400000) { dw0 = rd32(mmio, off); dw1 = rd32(mmio, off + 4); }
			}
			OSIncrementAtomic(&gCntStaleMmio);
		}
	}
	ep[0] = 0xffffffff; ep[1] = 0xffffffff;   // consume, so a future stale read is detectable
}

void processCsbFaithful(void *cs, uint8_t *hwsp) {
	auto pr = reinterpret_cast<volatile uint32_t *>(reinterpret_cast<uint8_t *>(cs) + 0x1c04);
	uint32_t wp = rd32(hwsp, 0xbc);
	if (wp > 5) { OSIncrementAtomic(&gCntWpBad); ev(EvWpBad, cs, wp, *pr); return; }
	for (int guard = 0; *pr != wp && guard < 7; guard++) {
		uint32_t r = *pr + 1;
		if (r >= 6) r = 0;
		*pr = r;
		uint32_t dw0 = 0, dw1 = 0;
		readCsbEntry(cs, hwsp, r, dw0, dw1);
		uint32_t g[2] = {0, 0};
		int typ = 0;
		if (!gen12ToGen11(dw0, dw1, g[0], g[1], typ)) {
			OSIncrementAtomic(&gCntEmpty);
			ev(EvEmpty, cs, r, wp, dw0, dw1);
			continue;
		}
		ev(EvCsb, cs, dw0, dw1, static_cast<uint32_t>(typ), g[0], g[1], r, wp);
		dispatchCsb(cs, typ, g);
	}
}

// Pure-logging hook on updateRingTail: after Apple writes the ring tail into the context image, record the ring
// registers from that image (HEAD 0x1014 / TAIL 0x101c / START 0x1024 / CTL 0x102c). ctx+0x98 = the image buffer.
void wrapUpdateRingTail(void *ctx, uint32_t tail) {
	FunctionCast(wrapUpdateRingTail, orgUpdateRingTail)(ctx, tail);
	if (!gTraceTail || !ctx || !addrGetVA) return;
	OSIncrementAtomic(&gCntTail);
	void *smb = rdp(ctx, 0x98);
	uint8_t *img = smb ? reinterpret_cast<uint8_t *>(reinterpret_cast<void *(*)(void *)>(addrGetVA)(smb)) : nullptr;
	ev(EvTail, nullptr, rd32(ctx, 0x7c) & 0xffff, tail, img ? rd32(img, 0x1014) : 0xffffffff,
	   img ? rd32(img, 0x101c) : 0xffffffff, img ? rd32(img, 0x1024) : 0, img ? rd32(img, 0x102c) : 0,
	   static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ctx)));
}

// Step 1c PPGTT walker ------------------------------------------------------------------------------------------------
// A translated phys must be a non-zero, page-aligned RAM address within a sane ceiling before we ml_phys_read it, so a
// mis-parsed PTE can never send the read at a device MMIO aperture. 0x20_0000_0000 = 128 GiB, well above any iGPU box.
//
// NEVER inside the GPU's stolen memory [GSM, DSM end): the hardware fences it off from the CPU, and a CPU access there
// is an uncorrectable machine check (kernel panic 2026-10-30 15:52: MC8/MC9 ADDR 0x9c800000/0x9c800040 = DSM base,
// during an MPSGraph compute run). Apple's PPGTT maps every UNMAPPED GPU VA (VA 0 included) to a dummy page at the DSM
// base, so a translation of an unmapped VA landed there and the fixers read / poked it. findStolen() fills the range
// from the GPU's MMIO mirrors of the IGD config the first time MMIO is available.
uint64_t gStolenLo = 0x9c000000ULL, gStolenHi = 0xa0800000ULL;   // this machine (PLAN.md) until findStolen runs
bool gStolenRead = false;
uint32_t gStolenHits = 0;   // debug.irisxe_stolenhits: translations refused because they landed in stolen memory
// ... and NEVER outside managed RAM: a garbage translation below the 128 GiB ceiling can still land in a device's
// registers (the PCI hole under 4 GiB: NVMe/AHCI/xHCI BARs, some with read-to-clear status). Vision's first run past
// the MPSCNNPooling translator gap froze the whole machine -- disk writes stopped (no flusher output for minutes), no
// panic report -- right where its first batches would have been fixed. pmap_valid_page = xnu's "managed RAM page".
extern "C" boolean_t pmap_valid_page(ppnum_t pn);
uint32_t gNonRamHits = 0;   // debug.irisxe_nonramhits: translations refused because they are not managed RAM
uint64_t gNonRamFirst[8];
uint32_t gRamCheck = 1;     // debug.irisxe_ramcheck=0 turns the managed-RAM test off (if it ever refuses real GPU memory)
static inline bool physSane(uint64_t p) {
	if (p >= gStolenLo && p < gStolenHi) { gStolenHits++; return false; }
	if (!p || p >= 0x2000000000ULL) return false;
	if (gRamCheck && !pmap_valid_page(static_cast<ppnum_t>(p >> 12))) {
		if (gNonRamHits < arrsize(gNonRamFirst)) gNonRamFirst[gNonRamHits] = p;
		gNonRamHits++;
		return false;
	}
	return true;
}
// GPU stolen memory from the MMIO mirrors of the IGD PCI config (no IOPCIFamily link needed): GGC at 0x108040 (bits
// 15:8 GMS = DSM size, 7:6 GGMS = GGTT size), DSMBASE at 0x1080c0/c4 (= BDSM). The GGTT block (GSM) sits right below
// DSM. Keeps the default if the mirrors read 0 or do not decode. Once per boot.
void findStolen(volatile uint8_t *mmio) {
	if (gStolenRead || !mmio) return;
	gStolenRead = true;
	uint32_t ggc = *reinterpret_cast<volatile uint32_t *>(mmio + 0x108040) & 0xffff;
	uint64_t bdsm = (static_cast<uint64_t>(*reinterpret_cast<volatile uint32_t *>(mmio + 0x1080c4)) << 32) |
	                (*reinterpret_cast<volatile uint32_t *>(mmio + 0x1080c0) & ~0xfffffU);
	uint32_t gms = ggc >> 8, ggms = (ggc >> 6) & 3;
	uint64_t dsmMB = gms == 0 ? 0 : gms <= 0x10 ? gms * 32ULL : gms == 0x20 ? 1024 : gms == 0x30 ? 1536 : gms == 0x40 ? 2048
	               : gms >= 0xf0 ? (gms - 0xef) * 4ULL : 0;
	uint64_t gsmMB = ggms ? (1ULL << ggms) : 0;   // 1 -> 2 MB, 2 -> 4 MB, 3 -> 8 MB
	if (!bdsm || !dsmMB || bdsm < (gsmMB << 20)) {
		trail("STOLEN: GGC %04x DSMBASE %llx not decodable -- keeping default %llx-%llx", ggc, bdsm, gStolenLo, gStolenHi);
		return;
	}
	gStolenLo = bdsm - (gsmMB << 20);
	gStolenHi = bdsm + (dsmMB << 20);
	trail("STOLEN: GGC %04x (DSM %llu MB, GGTT %llu MB) DSMBASE %llx -> CPU never touches %llx-%llx", ggc, dsmMB, gsmMB,
		  bdsm, gStolenLo, gStolenHi);
}

// Follow this context's 4-level legacy-48b PPGTT (PML4 -> PDP -> PD -> PT, 9 bits each, 4 KiB pages) for one GPU VA.
// Entry format is x86-like: bit0 = present/valid, bits[47:12] = next-level/page phys frame. Returns 0 if any level is
// absent or lands out of range (so the caller never dereferences a bad phys). PS/large-page bits are ignored (Gen PPGTT
// maps these ring/batch/heap ranges with 4 KiB leaves).
uint64_t ppgttTranslate(uint64_t pml4, uint64_t va) {
	uint64_t tbl = pml4 & ~0xfffULL;
	for (int lvl = 0; lvl < 4; lvl++) {
		if (!physSane(tbl)) return 0;
		uint32_t ix = static_cast<uint32_t>((va >> (39 - lvl * 9)) & 0x1ff);
		uint64_t e = ml_phys_read_double_64(tbl + ix * 8);
		if (!(e & 1)) return 0;
		tbl = e & 0x0000fffffffff000ULL;
	}
	return physSane(tbl) ? ((tbl & ~0xfffULL) | (va & 0xfff)) : 0;
}

// Translate a GLOBAL GTT (GGTT) VA via the GTT aperture in the register BAR: GTTMMADR + 0x800000 is a flat array of
// 8-byte PTEs (bit0 = valid, bits[47:12] = phys frame), one per 4 KiB, covering the low 4 GiB. Ring buffers are
// GGTT-mapped (unlike per-context PPGTT batches), so a context whose RING_BUFFER_START does not resolve in its PPGTT
// resolves here. `mmio` is the accelerator's register base (rdp(gAccel,0x1270)); PTEs are read as two 32-bit halves to
// match how the driver programs them. rawpte (optional) returns the unmasked entry for diagnosis. Returns 0 if absent.
uint64_t ggttTranslate(uint8_t *mmio, uint64_t va, uint64_t *rawpte) {
	if (rawpte) *rawpte = 0;
	uint64_t idx = va >> 12;
	if (!mmio || idx >= 0x100000) return 0;   // 4 GiB GTT bound (8 MiB of PTEs)
	uint32_t o = 0x800000 + static_cast<uint32_t>(idx * 8);
	uint64_t pte = (static_cast<uint64_t>(rd32(mmio, o + 4)) << 32) | rd32(mmio, o);
	if (rawpte) *rawpte = pte;
	if (!(pte & 1)) return 0;
	uint64_t phys = (pte & 0x0000fffffffff000ULL) | (va & 0xfff);
	return physSane(phys) ? phys : 0;
}

// Copy one 4 KiB phys page into dst via 8-byte phys reads. Caller guarantees physSane(phys).
void physReadPage(uint64_t phys, uint8_t *dst) {
	uint64_t base = phys & ~0xfffULL;
	for (uint32_t o = 0; o < 0x1000; o += 8)
		*reinterpret_cast<uint64_t *>(dst + o) = ml_phys_read_double_64(base + o);
}

// Resolve one GPU VA to phys, preferring the context's own PPGTT but falling back to the GGTT. A PPGTT walk that lands
// on `scratchFrame` (the driver's dummy fill, == PML4[1]'s target) means the VA is not mapped in this PPGTT -- which is
// the case for ring buffers (GGTT-only) and for the render context's batch/heap -- so we then translate via the GGTT
// aperture. WindowServer-style contexts mirror their ring into PPGTT, so the PPGTT result is used directly there.
uint64_t xlateVA(uint8_t *mmio, uint64_t pml4, uint64_t scratchFrame, uint64_t va) {
	uint64_t p = ppgttTranslate(pml4, va);
	if (p && (p & ~0xfffULL) != scratchFrame) return p;
	return ggttTranslate(mmio, va, nullptr);
}

// One RCS context's translation chain, from its LRC image to the batch (rcsFetch) -- shared by the Step-1 dump
// (walkRcs) and the Step-2 internal-PS rewrite (fixInternalPs).
struct RcsWalk {
	uint32_t lo, hi, head, tail;   // head/tail: the staged ring window at gWalkBuf+0x1000 (0, its length)
	uint32_t ringHead, ringTail;   // the real ring offsets (for the log)
	bool haveLo, haveHi;
	uint8_t *mmio;
	uint64_t pml4, scratchFrame, ringva, ringphys, bbva, batchphys, instrbase;
};

// The ring is RING_BUFFER_CTL pages long (8 here: 0x7001), and the live window [head,tail) moves through all of it.
// Staging only the ring's FIRST page missed every submission once a context had written 4 KB of ring: those batches
// went to the GPU with no fixes at all (untranslated state) -- the long random rendertest runs hung the GPU this
// way (rendertest --mips array pass, --stencil, 2x/8x --msaa). Copy the window itself, page crossings and wrap
// included, to gWalkBuf+0x1000 and make w.head/w.tail window-relative; the newest 4 KB if it is longer.
static uint8_t gRingPg[0x1000];   // under gDumpBusy, like gWalkBuf
// The command streamer always fetches the ring through the GGTT. xlateVA (PPGTT first) only gave the same page while
// every context shared one address space (PML4 3b34f9000); Vision's context has its OWN PPGTT, where the ring's VA
// is some other object -> the kext scanned the wrong page, queued no batch, and Vision's batches went to the GPU
// with no fixes at all (hang on a MEDIA_OBJECT_WALKER, FIXQ nq=0). GGTT first, the old path only as a fallback.
uint64_t ringXlate(const RcsWalk &w, uint64_t va) {
	uint64_t g = ggttTranslate(w.mmio, va, nullptr);
	return physSane(g) ? g : xlateVA(w.mmio, w.pml4, w.scratchFrame, va);
}
void stageRingWindow(RcsWalk &w, const uint8_t *img) {
	uint32_t rsz = (((rd32(img, 0x102c) >> 12) & 0x1ff) + 1) * 0x1000;   // RING_BUFFER_CTL value: pages - 1
	uint32_t h = (w.head & 0x1ffffcU) % rsz, t = (w.tail & 0x1ffff8U) % rsz;
	w.ringHead = h; w.ringTail = t;
	uint32_t len = t >= h ? t - h : rsz - h + t;
	if (len > 0x1000) { h = (t + rsz - 0x1000) % rsz; len = 0x1000; }
	uint32_t done = 0, curPg = ~0U;
	bool okPg = false;
	while (done < len) {
		uint32_t off = (h + done) % rsz, pg = off & ~0xfffU, n = MIN(len - done, 0x1000 - (off & 0xfff));
		if (pg != curPg) {
			uint64_t pa = ringXlate(w, w.ringva + pg);
			okPg = physSane(pa);
			if (okPg) physReadPage(pa, gRingPg);
			curPg = pg;
		}
		if (okPg) memcpy(gWalkBuf + 0x1000 + done, gRingPg + (off & 0xfff), n);
		done += n;
	}
	w.head = 0;
	w.tail = len;
}

// Resolve img's PML4 root, ring and first MI_BATCH_BUFFER_START target; stage the ring window at gWalkBuf+0x1000 and
// kWalkBatchPg batch pages to gWalkBuf+0x2000 (rest of gWalkBuf zeroed), and pull Instruction Base out of the batch's
// STATE_BASE_ADDRESS. Returns false (w.lo/hi/have* filled for the log) if the context has no usable PML4.
// Caller holds gDumpBusy (owns gWalkBuf). Read-only against GPU memory.
bool rcsFetch(uint8_t *img, RcsWalk &w) {
	// 1. PML4 root from the register-state image: the PDP0 LDW(0x2270)/UDW(0x2274) LRI pair (order-independent scan,
	//    skipping LRI headers) -- stored UDW-then-LDW on this engine, so match by register address, not slot order.
	memset(&w, 0, sizeof(w));
	for (uint32_t o = 0x1000; o + 8 <= 0x1300;) {
		uint32_t a = rd32(img, o);
		if ((a >> 23) == 0x22 || (a & 0xff000000) == 0x11000000) { o += 4; continue; }  // MI_LOAD_REGISTER_IMM header
		if (a == 0x2270) { w.lo = rd32(img, o + 4); w.haveLo = true; }
		else if (a == 0x2274) { w.hi = rd32(img, o + 4); w.haveHi = true; }
		o += 8;
	}
	w.pml4 = (static_cast<uint64_t>(w.hi) << 32) | w.lo;
	w.head = rd32(img, 0x1014), w.tail = rd32(img, 0x101c);
	w.ringva = rd32(img, 0x1024);  // RING_BUFFER_START is a 32-bit-low GPU VA in this (4 GiB-windowed) PPGTT
	if (!w.haveLo || !w.haveHi || !physSane(w.pml4)) return false;

	// Ring buffers are GGTT-mapped; batches/heap are per-context PPGTT (but the render context's are unmapped in its
	// PPGTT, so they fall back to GGTT too). xlateVA handles both: real PPGTT first, else the GGTT aperture. scratchFrame
	// is the PPGTT dummy-fill target (PML4[1]) that marks an unmapped VA. mmio = gAccel's register base, as snapMmio uses.
	w.mmio = (gAccel && gStarted) ? rdp(gAccel, 0x1270) : nullptr;
	findStolen(w.mmio);
	w.scratchFrame = ml_phys_read_double_64((w.pml4 & ~0xfffULL) + 8) & 0x0000fffffffff000ULL;

	memset(gWalkBuf, 0, sizeof(gWalkBuf));
	w.ringphys = ringXlate(w, w.ringva);   // the ring's first page (logged); GGTT, as the CS fetches it
	if (physSane(w.ringphys)) stageRingWindow(w, img);

	// 2. scan the live ring window [head,tail) for MI_BATCH_BUFFER_START (opcode bits[28:23]=0x31); its dw1/dw2 are the
	//    batch GPU VA (lo bits[31:2], hi bits[47:32]). Dword-step scan -- the window is tiny, false hits are negligible.
	if (physSane(w.ringphys)) {
		uint32_t lim = (w.tail > w.head && w.tail <= 0x1000) ? w.tail : 0x1000;
		for (uint32_t o = w.head & ~3U; o + 12 <= lim; o += 4) {
			uint32_t dw = *reinterpret_cast<uint32_t *>(gWalkBuf + 0x1000 + o);
			if (((dw >> 23) & 0x3f) == 0x31) {
				uint32_t blo = *reinterpret_cast<uint32_t *>(gWalkBuf + 0x1000 + o + 4);
				uint32_t bhi = *reinterpret_cast<uint32_t *>(gWalkBuf + 0x1000 + o + 8);
				w.bbva = (static_cast<uint64_t>(bhi) << 32) | (blo & ~3U);
				break;
			}
		}
		if (w.bbva) {
			w.batchphys = xlateVA(w.mmio, w.pml4, w.scratchFrame, w.bbva);  // first page (logged); capture kWalkBatchPg
			for (uint32_t pg = 0; pg < kWalkBatchPg; pg++) {
				uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, w.bbva + pg * 0x1000);
				if (physSane(pa)) physReadPage(pa, gWalkBuf + 0x2000 + pg * 0x1000);
			}
		}
	}

	// 3. Instruction Base from the batch's STATE_BASE_ADDRESS (0x6101, DW10/11, bits[47:12]).
	if (physSane(w.batchphys)) {
		uint8_t *b = gWalkBuf + 0x2000;
		for (uint32_t o = 0; o + 48 <= kWalkBatchPg * 0x1000 && !w.instrbase; o += 4) {
			if ((rd32(b, o) >> 16) != 0x6101) continue;
			uint32_t ilo = rd32(b, o + 10 * 4), ihi = rd32(b, o + 11 * 4);
			w.instrbase = (static_cast<uint64_t>(ihi & 0xffff) << 32) | (ilo & ~0xfffU);
		}
	}
	return true;
}

// Walk the RCS context captured in the LRC image `img` and write [PML4 page][ring page][batch][heap] to
// .walk<seq>.bin, logging the translation chain. Validates the page walk end-to-end (the ring page must hold real GPU
// commands) and hands the batch bytes offline so STATE_BASE_ADDRESS / 3DSTATE_*S KSP offsets can be located for 1c-C.
// Runs inside captureLrcDump's gDumpBusy section (owns gWalkBuf) and is read-only against GPU memory.
void walkRcs(uint8_t *img, uint32_t seq, uint16_t eng) {
	RcsWalk w;
	if (!rcsFetch(img, w)) {
		trail("WALK #%u eng=%x no-pml4 (lo=%x hi=%x have=%d%d)", seq, eng, w.lo, w.hi, w.haveLo, w.haveHi);
		return;
	}
	uint8_t *mmio = w.mmio;
	uint64_t pml4 = w.pml4, scratchFrame = w.scratchFrame, ringva = w.ringva, ringphys = w.ringphys;
	uint64_t bbva = w.bbva, batchphys = w.batchphys;
	uint32_t head = w.ringHead, tail = w.ringTail;   // real ring offsets; the staged window starts at 0

	// 3. parse the batch (all kWalkBatchPg pages) for every shader stage's Kernel Start Pointer lo dword (DW1): VS
	//    0x7810, HS 0x781b, DS 0x781d, GS 0x7811, PS 0x7820. The KSP is a 64-byte-aligned offset from Instruction Base,
	//    so whichever stage faults, its ISA lies within the kWalkHeapPg-page heap window we dump from Instruction Base.
	uint64_t instrbase = w.instrbase, instrphys0 = 0;
	uint32_t kVS = 0, kHS = 0, kDS = 0, kGS = 0, kPS = 0;
	const uint32_t batchlen = kWalkBatchPg * 0x1000;
	if (physSane(batchphys)) {
		uint8_t *b = gWalkBuf + 0x2000;
		for (uint32_t o = 0; o + 48 <= batchlen; o += 4) {
			uint32_t key = rd32(b, o) >> 16;
			if (key == 0x7810 && !kVS) kVS = rd32(b, o + 4);
			else if (key == 0x781b && !kHS) kHS = rd32(b, o + 4);
			else if (key == 0x781d && !kDS) kDS = rd32(b, o + 4);
			else if (key == 0x7811 && !kGS) kGS = rd32(b, o + 4);
			else if (key == 0x7820 && !kPS) kPS = rd32(b, o + 4);
		}
		if (instrbase) {
			for (uint32_t pg = 0; pg < kWalkHeapPg; pg++) {
				uint64_t pa = xlateVA(mmio, pml4, scratchFrame, instrbase + pg * 0x1000);
				if (physSane(pa)) physReadPage(pa, gWalkBuf + 0x6000 + pg * 0x1000);
				if (pg == 0) instrphys0 = pa;
			}
		}
	}

	// 4. also stash the PML4 root page itself (slot 0..0x1000) for offline sanity-checking of the top level.
	if (physSane(pml4)) physReadPage(pml4, gWalkBuf);

	char p[80];
	snprintf(p, sizeof(p), "/private/var/log/IrisXeAccel.walk%u.bin", seq);
	writeRaw(p, gWalkBuf, sizeof(gWalkBuf));
	uint64_t ringphysG = ggttTranslate(mmio, ringva, nullptr);  // for the log: which route resolved the ring
	trail("WALK #%u eng=%x pml4=%llx scratch=%llx ringva=%llx ringphys=%llx (ggtt=%llx) head=%x tail=%x bbva=%llx batchphys=%llx",
		  seq, eng, pml4, scratchFrame, ringva, ringphys, ringphysG, head, tail, bbva, batchphys);
	trail("WALK #%u instrbase=%llx instrphys0=%llx ksp(vs=%x hs=%x ds=%x gs=%x ps=%x) -> %s", seq, instrbase,
		  instrphys0, kVS, kHS, kDS, kGS, kPS, p);
}

// Step 2: in-place rewrite of Metal's INTERNAL pixel shaders ------------------------------------------------------
// Metal's internal PS (a textured blit, 3DSTATE_PS with 8-pixel dispatch off) are precompiled Gen11 blobs that bypass
// the compiler plugin and fault on Gen12 EUs (re/step1-render). psblobs.h carries each one's exact Gen11 bytes and its
// Gen12 translation (re/step2-xlat; both are smaller, so they fit in place). At submit, before the GPU runs the batch,
// every enabled KSP of every 3DSTATE_PS is hashed (FNV-1a-64 over the blob's Gen11 length); on a hash + full-compare
// hit the kernel is overwritten through its phys pages with the Gen12 bytes, zero-filled to the Gen11 length, flushed
// out of the CPU caches and read back. A kernel already holding the padded Gen12 bytes (the heap is reused across
// submits) is left alone. Matching is by content, not by KSP slot, so a wrong width guess cannot misapply a blob.

uint64_t fnv1a64(const uint8_t *p, uint32_t n) {
	uint64_t h = 0xcbf29ce484222325ULL;
	for (uint32_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ULL;
	return h;
}

// Copy len bytes between buf and Instruction Base + off through the walk's translation (PPGTT, else GGTT), 8 bytes at
// a time. Every page is resolved before the first access, so a write either touches nothing or the whole range. off
// and len must be 8-byte multiples (KSPs are 64-byte aligned, blob lengths are 16-byte multiples); len <= 3 pages.
bool heapXfer(const RcsWalk &w, uint64_t base, uint32_t off, uint8_t *buf, uint32_t len, bool write) {
	uint64_t va0 = base + off, pg0 = va0 >> 12;
	uint32_t npg = static_cast<uint32_t>(((va0 + len - 1) >> 12) - pg0 + 1);
	uint64_t phys[4];
	if (!base || (off | len) & 7 || !len || npg > 4) return false;
	for (uint32_t i = 0; i < npg; i++) {
		phys[i] = xlateVA(w.mmio, w.pml4, w.scratchFrame, (pg0 + i) << 12) & ~0xfffULL;
		if (!physSane(phys[i])) return false;
	}
	for (uint32_t o = 0; o < len; o += 8) {
		uint64_t va = va0 + o, pa = phys[(va >> 12) - pg0] | (va & 0xfff);
		uint64_t *q = reinterpret_cast<uint64_t *>(buf + o);
		if (write) ml_phys_write_double_64(pa, *q);
		else *q = ml_phys_read_double_64(pa);
	}
	if (write) {
		// write the new lines back to RAM, so a GPU read that does not snoop the CPU caches sees them
		for (uint32_t i = 0; i < npg; i++) {
			uint64_t s = i ? (pg0 + i) << 12 : va0, e = ((pg0 + i + 1) << 12) < va0 + len ? (pg0 + i + 1) << 12 : va0 + len;
			flush_dcache64(phys[i] | (s & 0xfff), static_cast<unsigned>(e - s), 1);
		}
	}
	return true;
}

// Dump up to 0x400 bytes at base+ksp of an UNKNOWN internal PS to /var/log, so it can be translated offline and
// added to psblobs.h. Capped (gFixUnkDumped) so a loop of submits can't fill the disk. Returns the bytes read.
uint32_t dumpUnknownPs(const RcsWalk &w, uint64_t base, uint32_t ksp, uint32_t ctxid) {
	static uint8_t ub[0x400];   // under gDumpBusy
	if (gFixUnkDumped >= gFixUnkDumpCap || !heapXfer(w, base, ksp, ub, sizeof(ub), false)) return 0;
	char p[96];
	snprintf(p, sizeof(p), "/private/var/log/IrisXeAccel.fixunk%u_%x_%x.bin", gFixUnkDumped++, ctxid, ksp);
	writeRaw(p, ub, sizeof(ub));
	return sizeof(ub);
}

// Write one 32-bit dword into a live batch at bb+byteoff (resolve its page, poke, flush). For the fixnullps KSP poke.
bool batchPoke(const RcsWalk &w, uint64_t bb, uint32_t byteoff, uint32_t val) {
	uint64_t va = bb + byteoff;
	uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, va & ~0xfffULL);
	if (!physSane(pa)) return false;
	pa = (pa & ~0xfffULL) | (va & 0xfff);
	ml_phys_write_word_64(pa, val);
	flush_dcache64(pa, 4, 1);
	return true;
}

// Slot for ctxid in a per-context table: its own entry, else a new one, else (table full) the next entry round-robin,
// cleared. Contexts come and go (one per process), and these tables used to be append-only: after 32 contexts in a
// boot, new ones were never tracked -- SceneKit's chained continuation batches (no STATE_BASE_ADDRESS of their own)
// then found no surface base, kept a CCS_E sampled surface and reset the GPU on every run late in a long boot.
template <typename T, size_t N> uint32_t ctxSlot(T (&tab)[N], uint32_t &n, uint32_t ctxid) {
	for (uint32_t i = 0; i < n; i++)
		if (tab[i].ctx == ctxid) return i;
	static uint32_t rr = 0;
	uint32_t i = n < N ? n++ : rr++ % N;
	tab[i] = T{};
	tab[i].ctx = ctxid;
	return i;
}
struct CtxIb { uint32_t ctx; uint64_t ib; };
CtxIb gCtxIb[32];                         // per-context last Instruction Base seen by fixKernels
uint32_t gCtxIbN = 0;
// Scan one batch (staged in gWalkBuf+0x2000 by readBatch) for 3DSTATE_PS and patch known internal PS. Tracks the
// CURRENT Instruction Base from each STATE_BASE_ADDRESS (0x6101) as it walks, so a PS is matched to the base that
// precedes it (a batch may carry several). MI_BATCH_BUFFER_START (op 0x31) targets are appended to the chain queue
// (deduped by the caller). Logs a line per hit and per unknown 8-pixel-disabled PS (the internal-shader signature).
void fixKernels(const RcsWalk &w, uint32_t ctxid, uint64_t bbva, uint64_t *q, uint32_t *nq, uint32_t qcap) {
	static uint8_t cur[2048], want[2048]; // under gDumpBusy, like gWalkBuf; >= every kPsBlobs len (gen_psblobs.py checks)
	uint64_t seen[16];                    // kernel VAs (instruction base + KSP) already handled in this batch
	uint32_t nseen = 0;
	// Instruction base of the most recent STATE_BASE_ADDRESS -- starting from this context's last one: a batch
	// without its own SBA (Metal's internal blit submissions, staged from their page base) inherits it.
	uint32_t ci = 0;
	while (ci < gCtxIbN && gCtxIb[ci].ctx != ctxid) ci++;
	uint64_t ib = ci < gCtxIbN ? gCtxIb[ci].ib : 0;
	uint8_t *b = gWalkBuf + 0x2000;
	for (uint32_t o = 0; o + 48 <= kWalkBatchPg * 0x1000; o += 4) {
		uint32_t hdr = rd32(b, o);
		if ((hdr >> 16) == 0x6101) {                           // STATE_BASE_ADDRESS: DW10/11 = Instruction Base
			uint32_t ilo = rd32(b, o + 40), ihi = rd32(b, o + 44);
			if (ilo & 1) ib = (static_cast<uint64_t>(ihi & 0xffff) << 32) | (ilo & ~0xfffU);  // bit0 = modify-enable
			continue;
		}
		if ((hdr >> 29) == 0 && ((hdr >> 23) & 0x3f) == 0x31) {  // MI_BATCH_BUFFER_START -> chain/2nd-level target
			uint64_t t = (static_cast<uint64_t>(rd32(b, o + 8)) << 32) | (rd32(b, o + 4) & ~3U);
			bool dup = t == bbva;
			for (uint32_t i = 0; i < *nq; i++) dup |= q[i] == t;
			if (t && !dup && *nq < qcap) q[(*nq)++] = t;
			continue;
		}
		if (hdr != 0x7820000aU) continue;                      // 3DSTATE_PS, 12 dwords
		uint32_t d6 = rd32(b, o + 24);
		// KSP0/1/2 = dw1/dw8/dw10; enable bits dw6[0..2] = SIMD8/16/32. Which slot holds which width depends on the
		// enable combination (8+16: KSP0=SIMD8, KSP2=SIMD16; 16+32: KSP1=SIMD32, KSP2=SIMD16; ...), so every
		// non-null slot of a PS with any width enabled is checked -- kernels are matched by an exact hash anyway. (A
		// slot-per-width mapping missed the SIMD16 kernel of the MSAA clear PS, 8+16 enabled, and it ran as Gen11.)
		const uint32_t dw[3] = {1, 8, 10};
		if (!(d6 & 7u)) continue;                           // no dispatch width enabled
		for (uint32_t s = 0; s < 3; s++) {
			uint32_t ksp = rd32(b, o + dw[s] * 4) & ~0x3fU;
			if (!ksp && !((d6 >> s) & 1)) continue;         // unused slot
			// KSP 0 with its width enabled is a REAL kernel at Instruction Base + 0, not a null one: Metal's internal
			// blit PS heap (ctx of the render-target clears/blits) puts intps_blit_simd16 at offset 0 and
			// intps_blit_simd32 at 0x100. Skipping it ran Gen11 ISA on Gen12 -> page fault at a garbage VA (fwtest
			// --rt-dep round 2 hang, render pass sampling a render target). So it is matched like any other KSP.
			if (!ksp && gFixNullPs) {                        // old experiment (irisxe-fixnullps): repoint it instead
				bool ok = batchPoke(w, bbva, o + dw[s] * 4, kDrawKsp[s]);
				if (ok) gFixNullDone++;
				trail("FIXNULL #%u ctx=%x bb=%llx ib=%llx PS@+%x width%u KSP->%x -> %s (nulldone %u)", gFixSeq++,
					  ctxid, bbva, ib, o, s, kDrawKsp[s], ok ? "REPOINTED" : "POKE-FAIL", gFixNullDone);
				continue;
			}
			// Dedupe on the kernel's VA, not the KSP: KSP 0 of an earlier submission's PS with no SBA yet, staged
			// in front of this batch, used to hide this batch's own KSP 0 kernel (fwtest --rt-dep: the
			// untranslated intps_blit_simd16 at Instruction Base + 0 hung the GPU).
			bool dup = false;
			for (uint32_t i = 0; ib && i < nseen; i++) dup |= seen[i] == ib + ksp;
			if (dup || nseen == arrsize(seen)) continue;
			if (ib) seen[nseen++] = ib + ksp;
			const char *state = nullptr, *name = "";
			for (const PsBlob &k : kPsBlobs) {
				if (k.len > sizeof(cur) || !heapXfer(w, ib, ksp, cur, k.len, false)) continue;
				uint64_t h = fnv1a64(cur, k.len);
				name = k.name;
				if (h == k.h12pad) { state = "already-gen12"; break; }
				if (h != k.h11 || memcmp(cur, k.g11, k.len)) continue;
				memset(want, 0, k.len);
				memcpy(want, k.g12, k.len12);
				if (!heapXfer(w, ib, ksp, want, k.len, true)) { state = "WRITE-UNMAPPED"; break; }
				bool ok = heapXfer(w, ib, ksp, cur, k.len, false) && fnv1a64(cur, k.len) == k.h12pad;
				state = ok ? "PATCHED" : "VERIFY-FAIL";
				if (ok) gFixPatched++;
				break;
			}
			if (!state && (d6 & 1)) continue;                   // a draw PS (SIMD8 on): the plugin's own Gen12 code
			uint32_t dumped = 0;
			if (!state && !ib) state = "no-SBA";                // a PS before any STATE_BASE_ADDRESS: can't resolve
			else if (!state) dumped = dumpUnknownPs(w, ib, ksp, ctxid);  // unknown internal PS: save it for offline xlat
			if (!state && gFixUnknown++ >= gFixUnknownCap) continue;
			trail("FIXPS #%u ctx=%x bb=%llx ib=%llx PS@+%x en=%u%u%u KSP%u=%x -> %s %s dump=%u (patched %u, skip %u)",
				  gFixSeq++, ctxid, bbva, ib, o, d6 & 1, (d6 >> 1) & 1, (d6 >> 2) & 1, s, ksp,
				  state ? state : "unknown", state ? name : "", dumped, gFixPatched, gFixBusySkip);
		}
	}
	if (ib) {
		gCtxIb[ctxSlot(gCtxIb, gCtxIbN, ctxid)].ib = ib;
	}
}

// Read kWalkBatchPg pages of batch VA bbva into gWalkBuf+0x2000 (zero-fill unmapped pages). Returns true if the
// first page resolved (a real batch). Same staging region rcsFetch uses, so call under gDumpBusy.
bool readBatch(const RcsWalk &w, uint64_t bbva) {
	memset(gWalkBuf + 0x2000, 0, kWalkBatchPg * 0x1000);
	uint64_t first = xlateVA(w.mmio, w.pml4, w.scratchFrame, bbva);
	for (uint32_t pg = 0; pg < kWalkBatchPg; pg++) {
		uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, bbva + pg * 0x1000);
		if (physSane(pa)) physReadPage(pa, gWalkBuf + 0x2000 + pg * 0x1000);
	}
	return physSane(first);
}

// Dump a render batch (staged in gWalkBuf+0x2000) plus its PML4 root, ring and 8-page instruction heap to a
// walk-compatible file, so decode_walk.py can read the whole command stream + EVERY shader stage (VS/HS/DS/GS/PS)
// offline -- needed because walkRcs only ever dumps the first batch, and the internal-blit batch (its own SBA/base)
// is not it. Only batches that carry a 3DSTATE_PS are dumped (render, not compute); capped so a retry storm cannot
// fill /var/log. Reads the heap AFTER fixKernels ran, but the internal VS we are hunting is never patched, so its
// Gen11 bytes are intact here. Ring is still at +0x1000 from rcsFetch; readBatch left the batch at +0x2000.
RcsWalk gLastDumpW;   // the last dumpFixBatch's context walk + batch, for debug.irisxe_redump
uint64_t gLastDumpBb = 0;
uint32_t gLastDumpCtx = 0, gLastDumpN = 0;
void dumpFixBatch(const RcsWalk &w, uint32_t ctxid, uint64_t bb) {
	if (gFixDumped >= gFixDumpCap) return;   // capped; raise debug.irisxe_fixdumpcap for more (e.g. one test's batches)
	uint8_t *b = gWalkBuf + 0x2000;
	uint64_t ib = 0;
	bool hasPS = false, hasMW = false;   // a 3DSTATE_PS (render) or a MEDIA_OBJECT_WALKER (0x7103) in this batch
	for (uint32_t o = 0; o + 48 <= kWalkBatchPg * 0x1000; o += 4) {
		uint32_t hdr = rd32(b, o);
		if ((hdr >> 16) == 0x6101 && !ib) {
			uint32_t ilo = rd32(b, o + 40), ihi = rd32(b, o + 44);
			if (ilo & 1) ib = (static_cast<uint64_t>(ihi & 0xffff) << 32) | (ilo & ~0xfffU);
		} else if (hdr == 0x7820000aU) hasPS = true;
		else if (hdr == 0x7103000fU && o >= gBatchOff && o < gBatchEnd && !hasMW) {
			hasMW = true;
			trail("MEDIAWALKER ctx=%x bb=%llx +%x dw1-4 %08x %08x %08x %08x", ctxid, bb, o, rd32(b, o + 4), rd32(b, o + 8),
				  rd32(b, o + 12), rd32(b, o + 16));
		}
	}
	if (!hasPS && !hasMW) return;
	memset(gWalkBuf + 0x6000, 0, kWalkHeapPg * 0x1000);
	if (ib)
		for (uint32_t pg = 0; pg < kWalkHeapPg; pg++) {
			uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, ib + pg * 0x1000);
			if (physSane(pa)) physReadPage(pa, gWalkBuf + 0x6000 + pg * 0x1000);
		}
	if (physSane(w.pml4)) physReadPage(w.pml4, gWalkBuf);
	// re-read the batch pages from memory: the file then holds what the GPU will execute -- the fixers' pokes and
	// relocated blocks included (the staged copy is pre-fix). SpriteKit's stencil batch ran off a relocated block into
	// the instruction heap; only the post-fix bytes can show why.
	readBatch(w, bb);
	char p[96];
	snprintf(p, sizeof(p), "/private/var/log/IrisXeAccel.fixbatch%u_%x_%llx.bin", gFixDumped++, ctxid, bb);
	writeRaw(p, gWalkBuf, sizeof(gWalkBuf));
	trail("FIXDUMP #%u ctx=%x bb=%llx ib=%llx -> %s", gFixDumped - 1, ctxid, bb, ib, p);
	gLastDumpW = w; gLastDumpBb = bb; gLastDumpCtx = ctxid; gLastDumpN = gFixDumped - 1;
}

// debug.irisxe_redump=1: re-read the LAST dumped batch's pages from memory now (works after a GPU hang -- the CPU side
// is fine) into fixbatchN_later.bin. Compared with the submit-time fixbatchN.bin it shows whether something rewrote
// the batch between submit and execution -- e.g. the relocated blocks the fixers place in the "free" space after the
// batch's MI_BATCH_BUFFER_END, which Apple's batch sub-allocator may hand to the NEXT command buffer.
// Also run automatically by the flusher thread on the first fault it sees (once per dumped batch).
uint32_t gRedumpedN = ~0U;
bool redumpLast(const char *why) {
	if (!gLastDumpBb || (!strcmp(why, "fault") && gRedumpedN == gLastDumpN)) return false;
	if (!OSCompareAndSwap(0, 1, &gDumpBusy)) return false;
	memset(gWalkBuf, 0, sizeof(gWalkBuf));
	readBatch(gLastDumpW, gLastDumpBb);
	char p[112];
	snprintf(p, sizeof(p), "/private/var/log/IrisXeAccel.fixbatch%u_%x_%llx_%s.bin", gLastDumpN, gLastDumpCtx, gLastDumpBb, why);
	writeRaw(p, gWalkBuf, sizeof(gWalkBuf));
	gRedumpedN = gLastDumpN;
	gDumpBusy = 0;
	trail("REDUMP (%s) fixbatch%u bb=%llx -> %s", why, gLastDumpN, gLastDumpBb, p);
	return true;
}
int sysctlRedump(struct sysctl_oid *oidp, void *, int, struct sysctl_req *req) {
	uint32_t v = 0;
	int err = sysctl_handle_int(oidp, &v, 0, req);
	if (err || !req->newptr || !v) return err;
	return redumpLast("later") ? 0 : EBUSY;
}
SYSCTL_PROC(_debug, OID_AUTO, irisxe_redump, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_ANYBODY, nullptr, 0, sysctlRedump, "IU",
			"IrisXe: re-read the last dumped batch now");

// Read one 32-bit dword from a render-context GPU VA (resolve via xlateVA, then an 8-byte phys read, pick the half).
// Returns 0 and sets ok=false if the VA does not map. For the candidate-c1 binding-table -> surface-state walk.
uint32_t rdVA(const RcsWalk &w, uint64_t va, bool &ok) {
	uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, va & ~0xfffULL);
	if (!physSane(pa)) { ok = false; return 0; }
	pa = (pa & ~0xfffULL) | (va & 0xfff);
	uint64_t q = ml_phys_read_double_64(pa & ~7ULL);
	ok = true;
	return static_cast<uint32_t>(q >> ((pa & 4) * 8));
}

// Step 3 candidate (b): resolve, in the render context's own translation (xlateVA, exactly what the GPU MMU does),
// the memory bases the first 3DPRIMITIVE touches -- the STATE_BASE_ADDRESS bases (general/surface/dynamic/instruction/
// bindless) and the 3DSTATE_VERTEX_BUFFERS VB0 -- and log which ones DON'T map. The page fault (EIR=4, FAULT12 valid)
// is a GPU access to one of these at a VA unmapped on Gen12; this names it without decoding the hardware fault latch.
// Reads the batch rcsFetch/readBatch staged in gWalkBuf+0x2000. Capped so a retry storm cannot flood the trail.
void faultProbe(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gFaultProbed >= gFaultProbeCap) return;   // 4 system ctx batches come first; raise the cap for later tests
	uint8_t *b = gWalkBuf + 0x2000;
	uint32_t sba = 0, vbc = 0;
	for (uint32_t o = 0; o + 48 <= kWalkBatchPg * 0x1000; o += 4) {
		uint32_t k = rd32(b, o) >> 16;
		if (k == 0x6101 && !sba) sba = o;
		else if (k == 0x7808 && !vbc) vbc = o;   // 3DSTATE_VERTEX_BUFFERS
	}
	if (!sba) return;
	gFaultProbed++;
	// SBA base = {lo,hi} pair; bit0 of lo is the modify-enable. Gen12 dwords: general dw1, surface dw4, dynamic dw6,
	// instruction dw10, bindless-surface dw16.
	struct { const char *nm; uint32_t dw; } B[] = {{"general", 1}, {"surface", 4}, {"dynamic", 6}, {"instr", 10}, {"bindless", 16}};
	for (auto &e : B) {
		uint32_t lo = rd32(b, sba + e.dw * 4), hi = rd32(b, sba + (e.dw + 1) * 4);
		if (!(lo & 1)) { trail("FAULTPROBE ctx=%x bb=%llx %s=disabled", ctxid, bbva, e.nm); continue; }
		uint64_t va = (static_cast<uint64_t>(hi & 0xffff) << 32) | (lo & ~0xfffU);
		uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, va);
		uint64_t gg = ggttTranslate(w.mmio, va, nullptr);
		trail("FAULTPROBE ctx=%x bb=%llx %s=%llx -> phys=%llx (ppgtt=%llx ggtt=%llx) %s", ctxid, bbva, e.nm, va, pa,
			  ppgttTranslate(w.pml4, va), gg, physSane(pa) ? "MAPPED" : "UNMAPPED");
	}
	if (vbc) {
		uint64_t va = (static_cast<uint64_t>(rd32(b, vbc + 12)) << 32) | rd32(b, vbc + 8);
		uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, va);
		trail("FAULTPROBE ctx=%x bb=%llx VB0=%llx -> phys=%llx (ppgtt=%llx ggtt=%llx) %s", ctxid, bbva, va, pa,
			  ppgttTranslate(w.pml4, va), ggttTranslate(w.mmio, va, nullptr), physSane(pa) ? "MAPPED" : "UNMAPPED");
	}
	// candidate c1: follow each 3DSTATE_BINDING_TABLE_POINTERS_PS (0x782a) to the render-target surface and resolve its
	// backing address: surface_state_base + BT-ptr -> binding-table entry0 (surface-state byte offset) ->
	// RENDER_SURFACE_STATE dw8/9 = Surface Base Address. This is the clear's RT write target, the one access not yet
	// probed. All reads are in the (mapped) surface-state heap; the RT page is what might be unmapped.
	uint32_t slo = rd32(b, sba + 4 * 4), shi = rd32(b, sba + 5 * 4);
	uint64_t ssb = (slo & 1) ? ((static_cast<uint64_t>(shi & 0xffff) << 32) | (slo & ~0xfffU)) : 0;
	uint32_t nbt = 0;
	for (uint32_t o = 0; o + 8 <= kWalkBatchPg * 0x1000 && nbt < 3; o += 4) {
		if ((rd32(b, o) >> 16) != 0x782aU) continue;         // 3DSTATE_BINDING_TABLE_POINTERS_PS
		uint32_t btoff = rd32(b, o + 4) & ~0x1fU;
		nbt++;
		if (!ssb) { trail("FAULTPROBE ctx=%x bb=%llx RT: no surface base", ctxid, bbva); break; }
		bool ok = false;
		uint32_t e0 = rdVA(w, ssb + btoff, ok);              // binding-table entry 0 = surface-state byte offset
		if (!ok) { trail("FAULTPROBE ctx=%x bb=%llx RT BT@%llx UNMAPPED", ctxid, bbva, ssb + btoff); continue; }
		uint64_t ss = ssb + (e0 & ~0x3fU);
		bool o8 = false, o9 = false;
		uint32_t s8 = rdVA(w, ss + 32, o8), s9 = rdVA(w, ss + 36, o9);
		if (!o8 || !o9) { trail("FAULTPROBE ctx=%x bb=%llx RT SS@%llx UNMAPPED", ctxid, bbva, ss); continue; }
		uint64_t rt = ((static_cast<uint64_t>(s9) << 32) | s8) & ~0xfffULL;
		uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, rt);
		trail("FAULTPROBE ctx=%x bb=%llx RT(bt+%x ss+%x)=%llx -> phys=%llx (ppgtt=%llx ggtt=%llx) %s", ctxid, bbva, btoff,
			  e0 & ~0x3fU, rt, pa, ppgttTranslate(w.pml4, rt), ggttTranslate(w.mmio, rt, nullptr),
			  physSane(pa) ? "MAPPED" : "UNMAPPED");
		// CCS confirm (read-only): dump the full 16-dw RENDER_SURFACE_STATE of binding-table entries 0..3 -- RT and any
		// surface the blit samples -- to read Auxiliary Surface Mode (dw6[2:0]: 1=CCS_D 5=CCS_E), the aux base
		// (dw10/11) and the Gen11 inline clear colour (dw12-15), which Gen12 reinterprets as a Clear Value Address.
		for (uint32_t k = 0; k < 4; k++) {
			bool okE = false;
			uint32_t ek = rdVA(w, ssb + btoff + k * 4, okE);
			if (!okE || !ek) continue;
			uint64_t sk = ssb + (ek & ~0x3fU);
			uint32_t s[16];
			bool all = true;
			for (uint32_t j = 0; j < 16; j++) { bool oj = false; s[j] = rdVA(w, sk + j * 4, oj); all &= oj; }
			if (!all) { trail("RSS ctx=%x bb=%llx bt+%x[%u] ss+%x UNMAPPED", ctxid, bbva, btoff, k, ek & ~0x3fU); continue; }
			trail("RSS ctx=%x bb=%llx bt+%x[%u] ss+%x aux=%u dw0-7 %08x %08x %08x %08x %08x %08x %08x %08x", ctxid, bbva,
				  btoff, k, ek & ~0x3fU, s[6] & 7, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
			trail("RSS ctx=%x bb=%llx bt+%x[%u] dw8-15 %08x %08x %08x %08x %08x %08x %08x %08x", ctxid, bbva, btoff, k,
				  s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]);
		}
		// the PS samplers in effect: the last 3DSTATE_SAMPLER_STATE_POINTERS_PS (0x782f) before this binding table,
		// relative to the dynamic state base; SAMPLER_STATE is 4 dw each (dw2 = border colour pointer)
		uint32_t dlo = rd32(b, sba + 6 * 4), dhi = rd32(b, sba + 7 * 4);
		uint64_t dsb = (dlo & 1) ? ((static_cast<uint64_t>(dhi & 0xffff) << 32) | (dlo & ~0xfffU)) : 0;
		uint32_t spo = 0;
		for (uint32_t p2 = 0; p2 < o; p2 += 4) if ((rd32(b, p2) >> 16) == 0x782fU) spo = rd32(b, p2 + 4) & ~0x1fU;
		if (dsb && spo)
			for (uint32_t k = 0; k < 2; k++) {
				uint32_t sm[4];
				bool all = true;
				for (uint32_t j = 0; j < 4; j++) { bool oj = false; sm[j] = rdVA(w, dsb + spo + k * 16 + j * 4, oj); all &= oj; }
				trail("SAMPLER ctx=%x bb=%llx dyn=%llx +%x [%u] %08x %08x %08x %08x%s", ctxid, bbva, dsb, spo, k, sm[0], sm[1],
					  sm[2], sm[3], all ? "" : " UNMAPPED");
			}
	}
}

// candidate c2 isolation: NOP the first 3DPRIMITIVE (the clear) in the staged batch, in place (10 dwords -> MI_NOOP).
// The state commands stay, so later draws keep their setup; only the clear draw is removed. If the wedge clears and
// the triangle renders, the fault is the clear primitive specifically; if it still hangs, every 3D draw hangs.
void skipFirstPrim(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gSkipClearDone >= 4) return;
	uint8_t *b = gWalkBuf + 0x2000;
	for (uint32_t o = gBatchOff; o + 40 <= kWalkBatchPg * 0x1000 && o < gBatchEnd; o += 4) {
		if ((rd32(b, o) >> 29) != 3 || ((rd32(b, o) >> 16) & 0xffff) != 0x7b00) continue;  // 3DPRIMITIVE
		uint32_t ln = (rd32(b, o) & 0xff) + 2;
		bool ok = true;
		for (uint32_t i = 0; i < ln; i++) ok &= batchPoke(w, bbva, o + i * 4, 0);  // MI_NOOP x ln
		gSkipClearDone++;
		trail("SKIPCLEAR #%u ctx=%x bb=%llx 3DPRIMITIVE@+%x (%u dw) -> MI_NOOP %s", gSkipClearDone, ctxid, bbva, o, ln,
			  ok ? "ok" : "POKE-FAIL");
		return;
	}
}

// BTSCAN (debug.irisxe_btscancap, default 0 = off): for every 3DSTATE_BINDING_TABLE_POINTERS_VS/PS (0x7826/0x782a)
// in THIS batch, each non-zero binding-table entry's RENDER_SURFACE_STATE -- type, format, size, base and whether the
// first and last byte map -- and the PS samplers in effect with their border-colour pointer resolved. SceneKit's
// first frame hangs on a page fault at a garbage VA with no shadow map bound; its plugin-compiled PSes pull constants
// through BTI 19 (oword block reads), which no passing test does, so a surface (or border colour) that does not map
// names the culprit. A batch with no STATE_BASE_ADDRESS of its own uses the context's last one (gCtxSb).
uint32_t gBtScanCap = 0, gBtScanned = 0;
struct CtxSb { uint32_t ctx; uint64_t ssb, dsb; };
CtxSb gCtxSb[32];
uint32_t gCtxSbN = 0;
bool vaMaps(const RcsWalk &w, uint64_t va) { return physSane(xlateVA(w.mmio, w.pml4, w.scratchFrame, va & ~0xfffULL)); }
void btScan(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	uint8_t *b = gWalkBuf + 0x2000;
	uint32_t ci = ctxSlot(gCtxSb, gCtxSbN, ctxid);
	uint64_t ssb = ci < gCtxSbN ? gCtxSb[ci].ssb : 0, dsb = ci < gCtxSbN ? gCtxSb[ci].dsb : 0;
	uint32_t spo = 0, nbt = 0, seen[8];
	bool scanned = false;
	for (uint32_t o = 0; o + 48 <= kWalkBatchPg * 0x1000 && o < gBatchEnd; o += 4) {
		uint32_t d = rd32(b, o), k = d >> 16;
		if ((d >> 29) != 3) continue;
		if (k == 0x6101 && (d & 0xff) >= 0x10) {        // STATE_BASE_ADDRESS (also one earlier in the staged page)
			uint32_t slo = rd32(b, o + 16), shi = rd32(b, o + 20), dlo = rd32(b, o + 24), dhi = rd32(b, o + 28);
			if (slo & 1) ssb = (static_cast<uint64_t>(shi & 0xffff) << 32) | (slo & ~0xfffU);
			if (dlo & 1) dsb = (static_cast<uint64_t>(dhi & 0xffff) << 32) | (dlo & ~0xfffU);
			continue;
		}
		if (o < gBatchOff || gBtScanned >= gBtScanCap) continue;
		if (k == 0x782f && (d & 0xff) == 0) { spo = rd32(b, o + 4) & ~0x1fU; continue; }
		if ((k != 0x782a && k != 0x7826) || (d & 0xff) != 0) continue;
		uint32_t btoff = rd32(b, o + 4) & ~0x1fU;
		bool dup = !btoff;
		for (uint32_t i = 0; i < nbt; i++) dup |= seen[i] == btoff;
		if (dup || nbt == arrsize(seen)) continue;
		seen[nbt++] = btoff;
		scanned = true;
		if (!ssb) { trail("BTSCAN ctx=%x bb=%llx +%x: no surface state base", ctxid, bbva, o); continue; }
		const char *st = k == 0x7826 ? "VS" : "PS";
		for (uint32_t j = 0; j < 32; j++) {
			bool ok = false;
			uint32_t e = rdVA(w, ssb + btoff + j * 4, ok);
			if (!ok) { trail("BTSCAN ctx=%x bb=%llx %s bt+%x[%u] BT UNMAPPED", ctxid, bbva, st, btoff, j); break; }
			if (!e) continue;
			if (e >= 0x1000000u) break;                  // past the table: neighbouring data (floats), not an SS offset
			uint32_t s[16];
			bool all = true;
			for (uint32_t i = 0; i < 16; i++) { bool oi = false; s[i] = rdVA(w, ssb + (e & ~0x3fU) + i * 4, oi); all &= oi; }
			if (!all) { trail("BTSCAN ctx=%x bb=%llx %s bt+%x[%u] ss+%x SS UNMAPPED", ctxid, bbva, st, btoff, j, e & ~0x3fU); continue; }
			uint32_t type = s[0] >> 29, fmt = (s[0] >> 18) & 0x1ff, wd = (s[2] & 0x3fff) + 1, ht = ((s[2] >> 16) & 0x3fff) + 1;
			uint32_t dp = (s[3] >> 21) + 1, pitch = (s[3] & 0x3ffff) + 1;
			uint64_t base = (static_cast<uint64_t>(s[9]) << 32) | s[8], size = 0;
			if (type == 4) size = ((s[2] & 0x7f) | (((s[2] >> 16) & 0x3fff) << 7) | (static_cast<uint64_t>(s[3] >> 21) << 21)) + 1;
			else size = static_cast<uint64_t>(pitch) * ht;
			bool m0 = vaMaps(w, base), m1 = vaMaps(w, base + (size ? size - 1 : 0));
			trail("BTSCAN ctx=%x bb=%llx %s bt+%x[%u] ss+%x type=%u fmt=%x %ux%ux%u pitch=%u base=%llx size=%llx %s/%s "
				  "aux=%u dw1=%08x dw7=%08x", ctxid, bbva, st, btoff, j, e & ~0x3fU, type, fmt, wd, ht, dp, pitch, base, size,
				  m0 ? "map" : "UNMAPPED", m1 ? "map" : "UNMAPPED", s[6] & 7, s[1], s[7]);
		}
		if (k != 0x782a || !dsb || !spo) continue;
		for (uint32_t i = 0; i < 4; i++) {          // SAMPLER_STATE, 4 dw each; dw2[23:6] = border colour (dynamic-relative)
			uint32_t sm[4];
			bool all = true;
			for (uint32_t j = 0; j < 4; j++) { bool oj = false; sm[j] = rdVA(w, dsb + spo + i * 16 + j * 4, oj); all &= oj; }
			if (all && !(sm[0] | sm[1] | sm[2] | sm[3])) continue;
			uint64_t bc = dsb + (sm[2] & 0xffffc0U);
			trail("BTSCAN ctx=%x bb=%llx PS sampler dyn+%x[%u] %08x %08x %08x %08x border=%llx %s%s", ctxid, bbva, spo, i,
				  sm[0], sm[1], sm[2], sm[3], bc, vaMaps(w, bc) ? "map" : "UNMAPPED", all ? "" : " SAMPLER UNMAPPED");
		}
	}
	if (ci < gCtxSbN) { gCtxSb[ci].ssb = ssb; gCtxSb[ci].dsb = dsb; }
	if (scanned) gBtScanned++;
}
SYSCTL_UINT(_debug, OID_AUTO, irisxe_btscancap, CTLFLAG_RW | CTLFLAG_ANYBODY, &gBtScanCap, 0, "IrisXe: BTSCAN batch cap");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_btscanned, CTLFLAG_RD | CTLFLAG_ANYBODY, &gBtScanned, 0, "IrisXe: BTSCAN batches");

// MEDIABLOCK (debug.irisxe_mediablock, default 1): MEDIA_OBJECT_WALKER (0x7103, 17 dw) -> 17 x MI_NOOP. The only
// media-pipeline work seen is AppleIntelICLGraphicsVADriver's (VideoToolbox pixel transfer, used by Vision): Gen11
// ISA linked at run time from dozens of KDLL fragments in its kernel library (re/step6-media/), never seen by the
// compiler plugin, so it runs untranslated on Gen12 and faults at a garbage VA -> GPU hang. Dropping the dispatch keeps
// the GPU alive (that one result is wrong) until the VA driver's clients are refused and VideoToolbox falls back.
uint32_t gMediaBlock = 1, gMediaBlocked = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_mediablock, CTLFLAG_RW | CTLFLAG_ANYBODY, &gMediaBlock, 0, "IrisXe: NOP media walkers");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_mediablocked, CTLFLAG_RD | CTLFLAG_ANYBODY, &gMediaBlocked, 0, "IrisXe: media walkers NOPed");
void mediaBlock(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	uint8_t *b = gWalkBuf + 0x2000;
	uint32_t psel = 0;
	for (uint32_t o = gBatchOff; o + 68 <= kWalkBatchPg * 0x1000 && o < gBatchEnd; o += 4) {
		uint32_t d = rd32(b, o);
		if ((d >> 16) == 0x6904u) psel = d;                  // PIPELINE_SELECT (for the log)
		if (d != 0x7103000fu) continue;
		bool ok = true;
		for (uint32_t i = 0; i < 17; i++) ok &= batchPoke(w, bbva, o + i * 4, 0);
		gMediaBlocked++;
		if (gMediaBlocked <= 40)
			trail("MEDIABLOCK #%u ctx=%x bb=%llx MEDIA_OBJECT_WALKER@+%x (pipeline select %08x) -> 17 x MI_NOOP %s", gMediaBlocked,
				  ctxid, bbva, o, psel, ok ? "ok" : "POKE-FAIL");
		o += 64;
	}
}

// candidate c2 test: clear the stall bits in every PIPE_CONTROL (0x7a00) dw1 of the staged batch, in place, keeping
// the cache-flush/invalidate bits. Isolates "the post-draw pipeline-idle wait hangs" from "the draw never retires".
void pcStripStall(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gPcTestDone >= 8) return;
	uint8_t *b = gWalkBuf + 0x2000;
	uint32_t n = 0;
	for (uint32_t o = gBatchOff; o + 8 <= kWalkBatchPg * 0x1000 && o < gBatchEnd; o += 4) {
		uint32_t d = rd32(b, o);
		if ((d >> 29) != 3 || ((d >> 16) & 0xffff) != 0x7a00) continue;   // PIPE_CONTROL
		uint32_t f = rd32(b, o + 4);
		if (!(f & kPcStallBits)) continue;
		if (batchPoke(w, bbva, o + 4, f & ~kPcStallBits)) n++;
	}
	if (n) { gPcTestDone++; trail("PCTEST #%u ctx=%x bb=%llx stripped stall bits from %u PIPE_CONTROLs", gPcTestDone, ctxid, bbva, n); }
}

// candidate FIX: find the legacy 4-command URB block (3DSTATE_URB_VS/HS/DS/GS = 0x7830-0x7833, 8 dw) in the staged
// batch and replace it with the Gen12 equivalent, emitting ALL FOUR 3DSTATE_URB_ALLOC_VS/HS/DS/GS (0x7858-0x785b).
// Each legacy data dw: Number of Entries[15:0], Entry Alloc Size[24:16] (already size-1), Starting Address[31:25].
// Each Gen12 ALLOC: dw1 = Entry Alloc Size[9:0] | Start Slice0[17:10] | Start SliceN[28:21]; dw2 = Entries Slice0[15:0]
// | Entries SliceN[31:16] (slice0 replicated to sliceN) -- a 1:1 field copy (verified: start8/size3/896 -> a1=01002003
// a2=03800380). Four ALLOC cmds (12 dw) + MI_BATCH_BUFFER_END don't fit the 8-dw legacy block, so they are RELOCATED:
// written into the free padding just past the batch's MI_BATCH_BUFFER_END, and the legacy block is overwritten with a
// 2nd-level MI_BATCH_BUFFER_START that calls into them (BB_END returns to the parent right after it); the 5 leftover
// legacy dwords become MI_NOOP. The relocated block is written FIRST and only if every poke lands do we repoint the
// parent, so a failure leaves the batch at baseline (legacy URB) rather than a dangling jump. The 2nd-level
// MI_BATCH_BUFFER_START's address-space bit is set to match how xlateVA resolves the target VA (PPGTT unless the walk
// hits the scratch fill, else GGTT) so the command streamer reads the same phys page batchPoke writes. Two readbacks
// (via rdVA, from phys -- not the staged copy) confirm the writes actually landed, since batchPoke is write-issued-only.
uint32_t gUrbInPlace = 0;   // debug.irisxe_urbinplace (sysctl, any user): 1 = always the compact in-place URB form
SYSCTL_UINT(_debug, OID_AUTO, irisxe_urbinplace, CTLFLAG_RW | CTLFLAG_ANYBODY, &gUrbInPlace, 0, "IrisXe: in-place URB fix");
// Render-batch dumps (dumpFixBatch, /var/log/IrisXeAccel.fixbatch*.bin): count so far, and the cap (default 32).
extern uint32_t gMipWiden;   // mipWidenFix (defined with it)
SYSCTL_UINT(_debug, OID_AUTO, irisxe_mipwiden, CTLFLAG_RW | CTLFLAG_ANYBODY, &gMipWiden, 0, "IrisXe: narrow mip RT widen");
// Unknown internal PS: fixunk*.bin dumps (count, cap 8) and "-> unknown" trail lines (count, cap 24). Raise a cap
// past its count to capture a new internal shader (e.g. the 2x/8x MSAA resolve) later in a boot.
extern uint32_t gFixUnkDumped;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_unkdumped, CTLFLAG_RD | CTLFLAG_ANYBODY, &gFixUnkDumped, 0, "IrisXe: unknown PS dumped");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_unkdumpcap, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFixUnkDumpCap, 0, "IrisXe: unknown PS dump cap");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_unklogged, CTLFLAG_RD | CTLFLAG_ANYBODY, &gFixUnknown, 0, "IrisXe: unknown PS lines");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_unklogcap, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFixUnknownCap, 0, "IrisXe: unknown PS line cap");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_faultprobed, CTLFLAG_RD | CTLFLAG_ANYBODY, &gFaultProbed, 0, "IrisXe: render batches probed");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_faultprobecap, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFaultProbeCap, 0, "IrisXe: fault probe cap");
extern uint32_t gStolenHits;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_stolenhits, CTLFLAG_RD | CTLFLAG_ANYBODY, &gStolenHits, 0, "IrisXe: stolen-memory accesses refused");
extern uint32_t gNonRamHits, gRamCheck;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_ramcheck, CTLFLAG_RW | CTLFLAG_ANYBODY, &gRamCheck, 0,
			"IrisXe: physSane also requires managed RAM (pmap_valid_page)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_nonramhits, CTLFLAG_RD | CTLFLAG_ANYBODY, &gNonRamHits, 0,
			"IrisXe: phys accesses refused (not managed RAM)");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_fixdumped, CTLFLAG_RD | CTLFLAG_ANYBODY, &gFixDumped, 0, "IrisXe: render batches dumped");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_fixdumpcap, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFixDumpCap, 0, "IrisXe: render batch dump cap");
void urbFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gUrbScope && ctxid != gUrbScope) return;   // test scope: leave the system render contexts (WindowServer) alone
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;
	// A batch can carry SEVERAL legacy URB blocks (40b8a000: +0x40 before the clear AND +0xeb4 before the triangle
	// draw, with different values), so every block is rewritten -- an unpatched later block re-programs legacy URB.
	for (uint32_t o = gBatchOff; o + 32 <= blockLen && o < gBatchEnd; o += 4) {
		if ((rd32(b, o) >> 16) != 0x7830u) continue;         // start of the legacy URB block (3DSTATE_URB_VS)

		// Pack each stage (VS/HS/DS/GS) from its legacy data dw into the Gen12 ALLOC dw1/dw2. A stage whose header is
		// not the expected 0x7830+i (should not happen -- Apple emits all four) is programmed disabled (0 entries).
		uint32_t a1[4], a2[4], ent[4];
		for (uint32_t i = 0; i < 4; i++) {
			uint32_t leg = ((rd32(b, o + i * 8) >> 16) == 0x7830u + i) ? rd32(b, o + i * 8 + 4) : 0;
			uint32_t entries = leg & 0xffff, size = (leg >> 16) & 0x1ff, start = (leg >> 25) & 0x7f;
			a1[i] = (size & 0x3ff) | ((start & 0xff) << 10) | ((start & 0xff) << 21);
			a2[i] = (entries & 0xffff) | ((entries & 0xffff) << 16);
			ent[i] = entries;
		}

		// Find free, mapped, still-zero padding just past this batch's MI_BATCH_BUFFER_END for the relocated block.
		// Keep it inside BB_END's own page (that page is mapped -- it holds the command stream), 64 B-aligned.
		uint32_t bbEnd = 0;
		for (uint32_t p = o; p + 4 <= blockLen; p += 4)
			if (rd32(b, p) == 0x05000000u) { bbEnd = p; break; }   // MI_BATCH_BUFFER_END
		const uint32_t kBlkDw = 13;                                // 4 x URB_ALLOC (3 dw) + MI_BATCH_BUFFER_END (1 dw)
		uint32_t tgt = (bbEnd + 4 + 63u) & ~63u;
		if (tgt < gRelocNext) tgt = gRelocNext;               // don't overwrite an earlier block's relocated copy
		uint32_t pageEnd = (bbEnd & ~0xfffu) + 0x1000u;
		bool room = bbEnd && tgt + kBlkDw * 4 <= pageEnd && tgt + kBlkDw * 4 <= blockLen;
		bool clear = room;
		for (uint32_t k = 0; clear && k < kBlkDw; k++) clear = rd32(b, tgt + k * 4) == 0;
		// IN-PLACE (compact) form, when there is no free padding to relocate into (Apple appends the next submission
		// right behind BB_END: fwtest --rt-dep, two render passes in one cb) or always with debug.irisxe_urbinplace=1.
		// Apple follows the legacy URB block with 3DSTATE_PUSH_CONSTANT_ALLOC_VS/HS/DS/GS/PS (0x7912-0x7916, 2 dw
		// each). When HS/DS/GS have 0 URB entries AND 0 push constants (Metal never uses them), the 18 dw are rewritten
		// as the four 3DSTATE_URB_ALLOC (12 dw) + PUSH_CONSTANT_ALLOC_VS + _PS (4 dw) + 2 MI_NOOP. All four URB
		// stages must be programmed: a VS-only rewrite (kext 7f7218b2) hung, because HS/DS/GS start addresses left
		// in the context by an earlier block (start 8) overlapped the new VS range (4..48).
		bool compact = !ent[1] && !ent[2] && !ent[3] && o + 72 <= blockLen;
		for (uint32_t i = 0; compact && i < 5; i++) compact = rd32(b, o + 32 + i * 8) == ((0x7912u + i) << 16);
		for (uint32_t i = 1; compact && i < 4; i++) compact = rd32(b, o + 36 + i * 8) == 0;
		if ((!room || !clear || gUrbInPlace) && compact) {
			uint32_t pcVs = rd32(b, o + 36), pcPs = rd32(b, o + 68);
			bool ok = true;
			for (uint32_t i = 0; i < 4; i++) {
				ok &= batchPoke(w, bbva, o + i * 12 + 0, 0x78580001u + (i << 16));  // 3DSTATE_URB_ALLOC_VS+i
				ok &= batchPoke(w, bbva, o + i * 12 + 4, a1[i]);
				ok &= batchPoke(w, bbva, o + i * 12 + 8, a2[i]);
			}
			ok &= batchPoke(w, bbva, o + 48, 0x79120000u);       // 3DSTATE_PUSH_CONSTANT_ALLOC_VS
			ok &= batchPoke(w, bbva, o + 52, pcVs);
			ok &= batchPoke(w, bbva, o + 56, 0x79160000u);       // 3DSTATE_PUSH_CONSTANT_ALLOC_PS
			ok &= batchPoke(w, bbva, o + 60, pcPs);
			ok &= batchPoke(w, bbva, o + 64, 0) & batchPoke(w, bbva, o + 68, 0);
			bool r0 = false;
			uint32_t rb = rdVA(w, bbva + o + 36, r0);
			gUrbFixDone++;
			if (logPatch(gUrbFixDone)) trail("URBFIX #%u ctx=%x bb=%llx URB@+%x IN-PLACE compact (room=%d clear=%d) VS a1=%08x a2=%08x HS-start a1=%08x pc vs=%08x ps=%08x readback GS=%08x(%d) %s",
				  gUrbFixDone, ctxid, bbva, o, room, clear, a1[0], a2[0], a1[1], pcVs, pcPs, r0 ? rb : 0xffffffffu, r0, ok ? "ok" : "POKE-FAIL");
			o += 68;
			continue;
		}
		// IN-PLACE clear-batch form: Metal's internal clear batches start PIPE_CONTROL (no flags at all, 6 dw) +
		// PIPELINE_SELECT (1) + MI_LRI 1 reg (3) + the legacy URB block (8) and have no PUSH_CONSTANT_ALLOC after it,
		// and Apple keeps surface state right behind their BB_END (no relocation room either): fwtest --rt-dep hung
		// in round 2 in this batch. The flag-less PIPE_CONTROL does nothing, so the 18 dw become PIPELINE_SELECT +
		// LRI (moved up 6 dw, read from phys so l3fix's retarget -- it runs first -- is kept) + 4 x URB_ALLOC + 2 NOOP.
		bool pre = !ent[1] && !ent[2] && !ent[3] && o >= 40 && rd32(b, o - 40) == 0x7a000004u &&
				   (rd32(b, o - 16) >> 16) == 0x6904u && rd32(b, o - 12) == 0x11000001u;
		for (uint32_t i = 1; pre && i < 6; i++) pre = rd32(b, o - 40 + i * 4) == 0;
		if ((!room || !clear || gUrbInPlace) && pre) {
			uint32_t mv[4];
			bool ok = true;
			for (uint32_t i = 0; i < 4; i++) { bool oi = false; mv[i] = rdVA(w, bbva + o - 16 + i * 4, oi); ok &= oi; }
			if (ok) {
				for (uint32_t i = 0; i < 4; i++) ok &= batchPoke(w, bbva, o - 40 + i * 4, mv[i]);
				for (uint32_t i = 0; i < 4; i++) {
					ok &= batchPoke(w, bbva, o - 24 + i * 12 + 0, 0x78580001u + (i << 16));   // 3DSTATE_URB_ALLOC_VS+i
					ok &= batchPoke(w, bbva, o - 24 + i * 12 + 4, a1[i]);
					ok &= batchPoke(w, bbva, o - 24 + i * 12 + 8, a2[i]);
				}
				ok &= batchPoke(w, bbva, o + 24, 0) & batchPoke(w, bbva, o + 28, 0);
			}
			bool r0 = false;
			uint32_t rb = rdVA(w, bbva + o - 40, r0);
			gUrbFixDone++;
			if (logPatch(gUrbFixDone)) trail("URBFIX #%u ctx=%x bb=%llx URB@+%x IN-PLACE clear-batch (room=%d clear=%d) VS a1=%08x a2=%08x moved %08x %08x %08x %08x readback=%08x(%d) %s",
				  gUrbFixDone, ctxid, bbva, o, room, clear, a1[0], a2[0], mv[0], mv[1], mv[2], mv[3], r0 ? rb : 0xffffffffu, r0,
				  ok ? "ok" : "POKE-FAIL");
			o += 28;
			continue;
		}
		if (!room || !clear) {
			trail("URBFIX ctx=%x bb=%llx URB@+%x no free slot (bbEnd=+%x tgt=+%x room=%d clear=%d) -- not applied",
				  ctxid, bbva, o, bbEnd, tgt, room, clear);
			return;
		}

		// Address-space indicator for the 2nd-level MI_BATCH_BUFFER_START (bit 8: 1=PPGTT, 0=GGTT), matching xlateVA.
		uint64_t tgtva = bbva + tgt;
		uint64_t pp = ppgttTranslate(w.pml4, tgtva);
		uint32_t asi = (pp && (pp & ~0xfffULL) != w.scratchFrame) ? 1u : 0u;

		// 1) relocated block first (every poke must land before we touch the parent).
		bool ok = true;
		for (uint32_t i = 0; i < 4; i++) {
			ok &= batchPoke(w, bbva, tgt + i * 12 + 0, 0x78580001u + (i << 16));  // 3DSTATE_URB_ALLOC_VS+i (len 3)
			ok &= batchPoke(w, bbva, tgt + i * 12 + 4, a1[i]);
			ok &= batchPoke(w, bbva, tgt + i * 12 + 8, a2[i]);
		}
		ok &= batchPoke(w, bbva, tgt + 48, 0x05000000u);     // MI_BATCH_BUFFER_END -> return to the parent batch
		if (!ok) {
			trail("URBFIX ctx=%x bb=%llx URB@+%x relocated-block poke FAILED (tgt=+%x) -- parent untouched",
				  ctxid, bbva, o, tgt);
			return;
		}

		// 2) repoint the parent: legacy URB block -> 2nd-level MI_BATCH_BUFFER_START, then NOP the 5 leftover dwords.
		uint32_t bbs = 0x18C00001u | (asi << 8);             // op 0x31, 2nd-level (bit22), len 1 (48-bit addr)
		ok &= batchPoke(w, bbva, o + 0, bbs);
		ok &= batchPoke(w, bbva, o + 4, static_cast<uint32_t>(tgtva) & ~3u);
		ok &= batchPoke(w, bbva, o + 8, static_cast<uint32_t>(tgtva >> 32) & 0xffffu);
		for (uint32_t i = 3; i < 8; i++) ok &= batchPoke(w, bbva, o + i * 4, 0);

		// 3) read the two key dwords back from phys (not the staged copy) to prove the writes landed.
		bool r0 = false, r1 = false;
		uint32_t rbStart = rdVA(w, bbva + o, r0), rbAlloc = rdVA(w, tgtva, r1);

		gUrbFixDone++;
		if (logPatch(gUrbFixDone)) trail("URBFIX #%u ctx=%x bb=%llx URB@+%x -> BBS(2nd asi=%u)->+%x ent=%u/%u/%u/%u %s", gUrbFixDone, ctxid, bbva,
			  o, asi, tgt, ent[0], ent[1], ent[2], ent[3], ok ? "ok" : "POKE-FAIL");
		if (logPatch(gUrbFixDone)) trail("URBFIX #%u VS a1=%08x a2=%08x | readback start=%08x(%d want %08x) alloc=%08x(%d want 78580001)",
			  gUrbFixDone, a1[0], a2[0], r0 ? rbStart : 0xffffffffu, r0, bbs, r1 ? rbAlloc : 0xffffffffu, r1);
		gRelocNext = (tgt + kBlkDw * 4 + 63u) & ~63u;
		o += 28;                                              // skip the rest of this (now rewritten) 8-dw block
	}
}

// ROOT-CAUSE FIX: find the render batch's MI_LOAD_REGISTER_IMM to the Gen11 L3 register 0x7034 (L3CNTLREG) and
// retarget it to the Gen12 L3ALLOC register 0xB134 with a validated TGL L3 split, so the URB/push-constant area is
// actually allocated. Two pokes: the register-offset dword and the value dword. Scans the whole batch (several LRIs).
void l3fix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	uint8_t *b = gWalkBuf + 0x2000;
	for (uint32_t o = gBatchOff; o + 12 <= kWalkBatchPg * 0x1000 && o < gBatchEnd; o += 4) {
		if (rd32(b, o) != 0x11000001u || (rd32(b, o + 4) & 0x00ffffffu) != 0x7034u) continue;  // MI_LRI -> L3CNTLREG
		uint32_t oldv = rd32(b, o + 8);
		bool ok = batchPoke(w, bbva, o + 4, 0x0000B134u)        // 0x7034 (L3CNTLREG) -> 0xB134 (L3ALLOC)
				& batchPoke(w, bbva, o + 8, 0xD0000020u);        // tgl_l3_configs[1]: URB=16 ways, All=104 ways
		gL3FixDone++;
		if (logPatch(gL3FixDone)) trail("L3FIX #%u ctx=%x bb=%llx LRI@+%x 0x7034=%08x -> 0xB134=D0000020 %s", gL3FixDone, ctxid, bbva, o, oldv,
			  ok ? "ok" : "POKE-FAIL");
	}
}

// Relocate: write blk[0..n) (which must end in MI_BATCH_BUFFER_END) into free zero padding past this batch's
// MI_BATCH_BUFFER_END (shared cursor gRelocNext, 64 B-aligned, same page), then replace the `oldDw`-dword command at
// staged offset `o` with a 2nd-level MI_BATCH_BUFFER_START to it + MI_NOOPs. The block is written first; the parent
// is repointed only if every poke landed. Returns the block's batch offset, or 0 on failure (parent untouched).
uint32_t relocateCmd(const RcsWalk &w, uint64_t bbva, uint32_t o, uint32_t oldDw, const uint32_t *blk, uint32_t n) {
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;
	if (oldDw < 3) return 0;
	uint32_t bbEnd = 0;
	for (uint32_t p = o; p + 4 <= blockLen; p += 4)
		if (rd32(b, p) == 0x05000000u) { bbEnd = p; break; }
	uint32_t tgt = (bbEnd + 4 + 63u) & ~63u;
	if (tgt < gRelocNext) tgt = gRelocNext;
	uint32_t pageEnd = (bbEnd & ~0xfffu) + 0x1000u;
	bool room = bbEnd && tgt + n * 4 <= pageEnd && tgt + n * 4 <= blockLen;
	for (uint32_t k = 0; room && k < n; k++) room = rd32(b, tgt + k * 4) == 0;
	// No room left in BB_END's page (Apple pads some batches to BB_END at +0xfec: rendertest --stencil with a heap):
	// use the start of the next page if it is mapped in the context's PPGTT and still all zero there. The whole
	// command buffer is written before submit, so an all-zero page is not about to receive a later pass.
	bool nextPage = false;
	if (!room && bbEnd && pageEnd + 0x1000u <= blockLen) {
		uint32_t t2 = pageEnd > gRelocNext ? pageEnd : gRelocNext;
		uint64_t pn = ppgttTranslate(w.pml4, bbva + pageEnd);
		bool zero = t2 + n * 4 <= pageEnd + 0x1000u && pn && (pn & ~0xfffULL) != w.scratchFrame;
		for (uint32_t k = pageEnd; zero && k < pageEnd + 0x1000u; k += 4) zero = rd32(b, k) == 0;
		if (zero) { tgt = t2; room = nextPage = true; }
	}
	if (!room) return 0;
	uint64_t tgtva = bbva + tgt;
	uint64_t pp = ppgttTranslate(w.pml4, tgtva);
	uint32_t asi = (pp && (pp & ~0xfffULL) != w.scratchFrame) ? 1u : 0u;
	if (nextPage && !asi) return 0;
	bool ok = true;
	for (uint32_t k = 0; k < n; k++) ok &= batchPoke(w, bbva, tgt + k * 4, blk[k]);
	if (!ok) return 0;
	ok &= batchPoke(w, bbva, o + 0, 0x18C00001u | (asi << 8));   // 2nd-level MI_BATCH_BUFFER_START
	ok &= batchPoke(w, bbva, o + 4, static_cast<uint32_t>(tgtva) & ~3u);
	ok &= batchPoke(w, bbva, o + 8, static_cast<uint32_t>(tgtva >> 32) & 0xffffu);
	for (uint32_t k = 3; k < oldDw; k++) ok &= batchPoke(w, bbva, o + k * 4, 0);
	gRelocNext = (tgt + n * 4 + 63u) & ~63u;
	return ok ? tgt : 0;
}

// ---- Shadow stencil: kext-owned stencil memory for sizes whose Y-major layout does not fit Apple's allocation ----
// A 16 MB pool of wired pages is mapped, through the kext's own PDP / PD / 8 PTs, at GPU VA 0x7f8000000000 = PML4 slot
// 255 of any context that needs it. Apple's per-process VA is low (0x4xxxxxxx) and its page-table code
// (IGHardwarePerProcessPageTable64::free / shrinkLevel) walks only its own software LevelEntry arrays, skipping slots
// whose software entry is null, so it never sees or frees the hardware PML4 entry added here. The slot is taken only
// while it still holds Apple's scratch entry (= PML4[1], what RcsWalk::scratchFrame is read from). Entry flags are
// copied level by level from Apple's own chain for the stencil VA; unused PDP/PD entries get Apple's scratch values.
// TGL has an LLC, so the GPU's page walks see these CPU writes without flushes (as for batchPoke). Slots are keyed by
// (PML4, Apple stencil VA) so a stencil keeps its contents across batches; the pool is reset when it is full.
constexpr uint64_t kShadowVA = 0x7f8000000000ULL;
constexpr uint32_t kShadowPml4Ix = 255, kShadowPages = 4096, kShadowPTs = kShadowPages / 512;
IOBufferMemoryDescriptor *gShadowMem = nullptr, *gShadowTbl = nullptr;
uint64_t gShadowPhys[kShadowPages];          // pool page frames
uint64_t gShadowTblPhys[2 + kShadowPTs];     // [0] PDP, [1] PD, [2..] PTs
uint64_t gShadowPml4e = 0;                   // the PML4 entry written into each context (PDP | Apple's flags)
bool gShadowReady = false;                   // tables filled (needs one Apple chain to copy flags from)
struct ShadowSlot { uint64_t pml4, base; uint32_t off, pages; };
ShadowSlot gShadowSlot[16];
uint32_t gShadowSlots = 0, gShadowNext = 0, gShadowUsed = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_shadowstencil, CTLFLAG_RD | CTLFLAG_ANYBODY, &gShadowUsed, 0,
			"IrisXe: stencil buffers moved to the kext's shadow pool");

extern "C" task_t kernel_task;
void shadowAlloc() {
	if (gShadowMem) return;
	const mach_vm_address_t mask = 0x0000fffffffff000ULL;
	gShadowMem = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task, kIODirectionInOut,
																  kShadowPages * 0x1000ULL, mask);
	gShadowTbl = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task, kIODirectionInOut,
																  (2 + kShadowPTs) * 0x1000ULL, mask);
	bool ok = gShadowMem && gShadowTbl && gShadowMem->prepare() == kIOReturnSuccess &&
			  gShadowTbl->prepare() == kIOReturnSuccess;
	for (uint32_t i = 0; ok && i < kShadowPages; i++) {
		gShadowPhys[i] = gShadowMem->getPhysicalSegment(i * 0x1000ULL, nullptr, kIOMemoryMapperNone) & ~0xfffULL;
		ok = physSane(gShadowPhys[i]);
	}
	for (uint32_t i = 0; ok && i < 2 + kShadowPTs; i++) {
		gShadowTblPhys[i] = gShadowTbl->getPhysicalSegment(i * 0x1000ULL, nullptr, kIOMemoryMapperNone) & ~0xfffULL;
		ok = physSane(gShadowTblPhys[i]);
	}
	if (ok) {
		bzero(gShadowMem->getBytesNoCopy(), kShadowPages * 0x1000ULL);
		bzero(gShadowTbl->getBytesNoCopy(), (2 + kShadowPTs) * 0x1000ULL);
	}
	trail("SHADOW: pool %u pages %s (pdp %llx pd %llx pt0 %llx page0 %llx)", kShadowPages, ok ? "allocated" : "FAILED",
		  gShadowTblPhys[0], gShadowTblPhys[1], gShadowTblPhys[2], gShadowPhys[0]);
	if (!ok) {
		if (gShadowMem) { gShadowMem->release(); gShadowMem = nullptr; }
		if (gShadowTbl) { gShadowTbl->release(); gShadowTbl = nullptr; }
	}
}

// Raw entries of the 4-level walk for va (e[0] = PML4E .. e[3] = PTE); false if a level is absent.
bool ppgttEntries(uint64_t pml4, uint64_t va, uint64_t e[4]) {
	uint64_t tbl = pml4 & ~0xfffULL;
	for (int lvl = 0; lvl < 4; lvl++) {
		if (!physSane(tbl)) return false;
		e[lvl] = ml_phys_read_double_64(tbl + ((va >> (39 - lvl * 9)) & 0x1ff) * 8);
		if (!(e[lvl] & 1)) return false;
		tbl = e[lvl] & 0x0000fffffffff000ULL;
	}
	return true;
}

// Fill the kext's PDP / PD / PTs once, copying Apple's per-level flags from the chain that maps appleVa, and map the
// pool into this context's PML4 slot 255. Returns the shadow VA for `pages` pages keyed by (pml4, appleVa), or 0.
uint64_t shadowFor(const RcsWalk &w, uint64_t appleVa, uint32_t pages) {
	if (!gShadowMem || !pages || pages > kShadowPages) return 0;
	uint64_t pml4 = w.pml4 & ~0xfffULL;
	uint64_t e[4];
	if (!ppgttEntries(pml4, appleVa, e)) return 0;
	uint64_t scratch4 = ml_phys_read_double_64(pml4 + 8);           // PML4[1]: Apple's scratch entry
	if (!gShadowReady) {
		uint64_t s3 = 0, s2 = 0, sp = scratch4 & 0x0000fffffffff000ULL;
		if (!(scratch4 & 1) || !physSane(sp)) return 0;
		s3 = ml_phys_read_double_64(sp);                                // scratch PDP[0] -> scratch PD
		uint64_t sd = s3 & 0x0000fffffffff000ULL;
		if (!(s3 & 1) || !physSane(sd)) return 0;
		s2 = ml_phys_read_double_64(sd);                                // scratch PD[0] -> scratch PT
		uint64_t *pdp = reinterpret_cast<uint64_t *>(gShadowTbl->getBytesNoCopy());
		uint64_t *pd = pdp + 512, *pt = pdp + 1024;
		// Directory flags: only bits 6:0 (present/RW/user/PWT/PCD/accessed) -- never PS (bit 7, 1G/2M page) or Gen12's
		// PDE IPS (bit 11, 64K page table), which would make the GPU read our 4 KB PTs in another format.
		for (uint32_t i = 0; i < 512; i++) {
			pdp[i] = i ? s3 : (gShadowTblPhys[1] | (e[1] & 0x7fULL));
			pd[i] = i < kShadowPTs ? (gShadowTblPhys[2 + i] | (e[2] & 0x7fULL)) : s2;
		}
		uint64_t pteFlags = e[3] & 0xfff0000000000fffULL;
		for (uint32_t i = 0; i < kShadowPages; i++) pt[i] = gShadowPhys[i] | pteFlags;
		gShadowPml4e = gShadowTblPhys[0] | (e[0] & 0x7fULL);
		gShadowReady = true;
		trail("SHADOW: tables filled from VA %llx chain: pml4e %llx pdpe %llx pde %llx pte %llx | scratch %llx %llx %llx -> "
			  "pml4[%u] = %llx", appleVa, e[0], e[1], e[2], e[3], scratch4, s3, s2, kShadowPml4Ix, gShadowPml4e);
	}
	uint64_t cur = ml_phys_read_double_64(pml4 + kShadowPml4Ix * 8);
	if (cur != gShadowPml4e) {
		if (cur != scratch4) {
			trail("SHADOW: pml4 %llx slot %u holds %llx (not scratch %llx) -- not used", pml4, kShadowPml4Ix, cur, scratch4);
			return 0;
		}
		ml_phys_write_double_64(pml4 + kShadowPml4Ix * 8, gShadowPml4e);
		trail("SHADOW: pml4 %llx slot %u -> %llx", pml4, kShadowPml4Ix, gShadowPml4e);
	}
	for (uint32_t i = 0; i < gShadowSlots; i++)
		if (gShadowSlot[i].pml4 == pml4 && gShadowSlot[i].base == appleVa && gShadowSlot[i].pages >= pages)
			return kShadowVA + gShadowSlot[i].off * 0x1000ULL;
	if (gShadowNext + pages > kShadowPages || gShadowSlots == arrsize(gShadowSlot)) {
		trail("SHADOW: pool full (%u slots, %u pages) -- reset", gShadowSlots, gShadowNext);
		gShadowNext = gShadowSlots = 0;
	}
	gShadowSlot[gShadowSlots++] = {pml4, appleVa, gShadowNext, pages};
	uint64_t va = kShadowVA + gShadowNext * 0x1000ULL;
	gShadowNext += pages;
	return va;
}

// Gen11 -> Gen12 3DSTATE_STENCIL_BUFFER (irisxe-stencilfix=1). Gen9/11: 5 dw, dw1 = Stencil Buffer Enable(31) |
// MOCS(28:22) | pitch(16:0), dw2/3 address, dw4 QPitch; type/size come from the DEPTH_BUFFER and Stencil Write Enable
// is DEPTH_BUFFER dw1 bit27. Gen12: 8 dw with its own Surface Type(31:29) / Stencil Write Enable(28) / pitch in dw1,
// Width/Height in dw4, MOCS + array in dw5, QPitch in dw7 -- TGL otherwise read Apple's 828000ff as a BUFFER-type,
// compressed stencil and every stencil test failed. The longer command is relocated (relocateCmd). Disabled (null)
// Gen11 stencil buffers are left alone. Must run BEFORE depthBufferFix (reads the Gen11 DEPTH_BUFFER from the
// staged copy, which does not see depthBufferFix's pokes anyway).
// Size: Apple allocated the stencil W-major (64x64-byte tiles, pitch = 2 x align(w,64), align(h,64)/2 rows), but TGL's
// depth/stencil unit addresses it Y-major (128 B x 32-row tiles). Apple's W pitch read as Y needs pitch x align(h,32):
// SpriteKit's 320x240 stencil (0x14000 allocated) then reached 0x28000, and the stencil clear zeroed the batch that
// followed it in GPU VA -> CS ran NOPs into the instruction heap and hung. Mode 1 programs the smallest Y pitch,
// align(w,128), and uses the stencil in place when align(w,128) x align(h,32) fits the W allocation; otherwise it
// moves it to the kext's shadow pool (shadowFor), and if that fails (or for arrays / MSAA, not sized here) it emits a
// NULL stencil so nothing is written (no stencil effect, no overrun).
// Mode 2 is the old unchecked repack (Apple's pitch as-is) for experiments.
void stencilBufferFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gUrbScope && ctxid != gUrbScope) return;
	uint8_t *b = gWalkBuf + 0x2000;
	uint32_t dd1 = 0, dd4 = 0, dd5 = 0;
	bool haveDepth = false;
	for (uint32_t o = gBatchOff; o + 32 <= kWalkBatchPg * 0x1000 && o < gBatchEnd; o += 4) {
		uint32_t h = rd32(b, o);
		if (h == 0x78050006u) {                                  // remember the latest Gen11 DEPTH_BUFFER
			dd1 = rd32(b, o + 4); dd4 = rd32(b, o + 16); dd5 = rd32(b, o + 20);
			haveDepth = ((dd1 >> 24) & 7u) == 0;                 // still Gen11-encoded
			continue;
		}
		if (h != 0x78060003u) continue;                          // Gen11 3DSTATE_STENCIL_BUFFER (5 dw)
		uint32_t d1 = rd32(b, o + 4);
		if (!(d1 >> 31)) continue;                               // stencil disabled
		// Apple emits STENCIL_BUFFER, HIER_DEPTH_BUFFER, DEPTH_BUFFER as one group (stencil first): prefer a
		// DEPTH_BUFFER within the next 64 dwords, else the latest one before.
		for (uint32_t p = o + 20; p + 32 <= kWalkBatchPg * 0x1000 && p < o + 256; p += 4)
			if (rd32(b, p) == 0x78050006u) {
				uint32_t n1 = rd32(b, p + 4);
				if (((n1 >> 24) & 7u) == 0) { dd1 = n1; dd4 = rd32(b, p + 16); dd5 = rd32(b, p + 20); haveDepth = true; }
				break;
			}
		if (!haveDepth) {
			trail("STENCILFIX ctx=%x bb=%llx STENCIL@+%x no Gen11 DEPTH_BUFFER before it -- not applied", ctxid, bbva, o);
			continue;
		}
		uint32_t type = dd1 >> 29;
		if (type == 7u) type = 1u;                               // depth NULL but stencil on: 2D
		uint32_t sw = (dd1 >> 27) & 1u;
		uint32_t wd = (dd4 >> 4) & 0x3fffu, ht = (dd4 >> 18) & 0x3fffu;
		uint32_t mae = (dd5 >> 10) & 0x7ffu, dep = (dd5 >> 21) & 0x7ffu;
		uint32_t pw = (d1 & 0x1ffffu) + 1, pitch = pw;                   // Apple's W-major pitch (bytes)
		uint32_t wa = ((wd + 1) + 63u) & ~63u, py = ((wd + 1) + 127u) & ~127u;
		uint64_t wAlloc = static_cast<uint64_t>(pw) * ((((ht + 1) + 63u) & ~63u) / 2);
		uint64_t yNeed = static_cast<uint64_t>(py) * (((ht + 1) + 31u) & ~31u);
		bool single = dep == 0 && pw == wa * 2;                          // one layer, no MSAA widening
		bool fit = gStencilFix == 2 || (single && yNeed <= wAlloc);
		if (gStencilFix != 2) pitch = py;
		uint64_t appleVa = rd32(b, o + 8) | (static_cast<uint64_t>(rd32(b, o + 12) & 0xffffu) << 32);
		uint64_t shadow = !fit && single && gStencilFix == 1
						  ? shadowFor(w, appleVa, static_cast<uint32_t>((yNeed + 0xfffu) >> 12)) : 0;
		uint64_t base = shadow ? shadow : appleVa;
		if (shadow) { fit = true; gShadowUsed++; }
		uint32_t blk[9] = {
			0x78060006u,                                         // 3DSTATE_STENCIL_BUFFER, Gen12 (8 dw)
			fit ? ((pitch - 1) & 0x1ffffu) | (sw << 28) | (type << 29) : 7u << 29,   // else SURFTYPE_NULL, no write
			fit ? static_cast<uint32_t>(base) : 0u, fit ? static_cast<uint32_t>(base >> 32) : 0u,
			fit ? (wd << 1) | (ht << 17) : 0u,
			fit ? ((d1 >> 22) & 0x7fu) | (mae << 8) | (dep << 20) : 0u,
			0,
			fit ? rd32(b, o + 16) & 0x7fffu : 0u,
			0x05000000u,                                         // MI_BATCH_BUFFER_END -> back to the parent
		};
		uint32_t tgt = relocateCmd(w, bbva, o, 5, blk, 9);
		gStencilFixDone++;
		if (!fit) gStencilNull++;
		if (logPatch(gStencilFixDone) || !fit || (shadow && gShadowUsed <= 32))
			trail("STENCILFIX #%u ctx=%x bb=%llx STENCIL@+%x %ux%u sw=%u | W pitch %u alloc %llx, Y pitch %u need %llx%s -> %s"
				  " | dw1 %08x->%08x dw4->%08x dw5->%08x -> +%x %s",
				  gStencilFixDone, ctxid, bbva, o, wd + 1, ht + 1, sw, pw, wAlloc, py, yNeed, single ? "" : " (array/MSAA)",
				  gStencilFix == 2 ? "RAW (mode 2, unchecked)" : shadow ? "NO FIT: SHADOW" : fit ? "fits" : "NO FIT: NULL stencil",
				  d1, blk[1], blk[4], blk[5], tgt, tgt ? "ok" : "NO-SLOT/POKE-FAIL");
		o += 16;
	}
}

// Gen11 -> Gen12 3DSTATE_DEPTH_BUFFER repack (irisxe-depthfix=1). Apple's ICL driver emits the Gen9/11 layout
// (gen90.xml, inherited by gen110); Gen12 (gen120.xml) moved fields, so TGL read the --full test's 256x256 D32_FLOAT
// depth buffer as format 0 and 2041x511, and every draw behind the first was depth-rejected. Field moves:
//   dw1  Surface Format 20:18 -> 26:24; bit27 (Gen11 Stencil Write Enable, gone; Gen12 Null Page Coherency) dropped;
//        pitch 17:0, HiZ enable 22, depth write 28, surface type 31:29 unchanged
//   dw4  LOD 3:0 -> dw7 19:16; Width 17:4 -> 14:1; Height 31:18 -> 30:17
//   dw5  MOCS 6:0 unchanged; Minimum Array Element 20:10 -> 18:8; Depth 31:21 -> 30:20
//   dw7  QPitch 14:0 and Render Target View Extent 31:21 unchanged, + LOD
// Only repacks a still-Gen11 command (format at 20:18, nothing at 26:24) so a re-read batch is never repacked twice;
// NULL surfaces are left alone.
void depthBufferFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gUrbScope && ctxid != gUrbScope) return;
	uint8_t *b = gWalkBuf + 0x2000;
	for (uint32_t o = gBatchOff; o + 32 <= kWalkBatchPg * 0x1000 && o < gBatchEnd; o += 4) {
		if (rd32(b, o) != 0x78050006u) continue;              // 3DSTATE_DEPTH_BUFFER (8 dw)
		uint32_t d1 = rd32(b, o + 4), d4 = rd32(b, o + 16), d5 = rd32(b, o + 20), d7 = rd32(b, o + 28);
		uint32_t type = d1 >> 29, fmt = (d1 >> 18) & 7u;
		if (type == 7u || !fmt || ((d1 >> 24) & 7u)) continue;   // NULL, or already Gen12-encoded
		uint32_t lod = d4 & 0xfu, wd = (d4 >> 4) & 0x3fffu, ht = (d4 >> 18) & 0x3fffu;
		uint32_t mae = (d5 >> 10) & 0x7ffu, dep = (d5 >> 21) & 0x7ffu;
		uint32_t n1 = (d1 & 0x3ffffu) | (fmt << 24) | (d1 & (1u << 22)) | (d1 & (1u << 28)) | (type << 29);
		uint32_t n4 = (wd << 1) | (ht << 17);
		uint32_t n5 = (d5 & 0x7fu) | (mae << 8) | (dep << 20);
		uint32_t n7 = (d7 & ~(0xfu << 16)) | (lod << 16);
		bool ok = batchPoke(w, bbva, o + 4, n1) & batchPoke(w, bbva, o + 16, n4) & batchPoke(w, bbva, o + 20, n5) &
				  batchPoke(w, bbva, o + 28, n7);
		gDepthFixDone++;
		if (logPatch(gDepthFixDone)) trail("DEPTHFIX #%u ctx=%x bb=%llx DEPTH_BUFFER@+%x fmt=%u %ux%u hiz=%u | dw1 %08x->%08x dw4 %08x->%08x "
			  "dw5 %08x->%08x dw7 %08x->%08x %s", gDepthFixDone, ctxid, bbva, o, fmt, wd + 1, ht + 1, (d1 >> 22) & 1u,
			  d1, n1, d4, n4, d5, n5, d7, n7, ok ? "ok" : "POKE-FAIL");
	}
}

// Tiger Lake Wa_1409600907 (irisxe-dsfix=1): a PIPE_CONTROL that flushes the depth cache must also set Depth Stall.
// Every PIPE_CONTROL header in these batches is exactly 0x7a000004 (len 6), so match that exact header (precise, like
// l3fix) and dword-step. dw1 is at o+4: if Depth Cache Flush Enable (bit0) is set and Depth Stall (bit13 = 0x2000) is
// clear, OR in Depth Stall -- one in-place poke, no relocation. Scoped by gUrbScope (ctx6 default) so the first boot
// does not alter the system render contexts; irisxe-urbscope=0 applies it to every render context (as Mesa does).
void depthStallFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gUrbScope && ctxid != gUrbScope) return;   // shared render-rewrite test scope (see urbFix)
	uint8_t *b = gWalkBuf + 0x2000;
	for (uint32_t o = gBatchOff; o + 8 <= kWalkBatchPg * 0x1000 && o < gBatchEnd; o += 4) {
		if (rd32(b, o) != 0x7a000004u) continue;            // PIPE_CONTROL (len 6)
		uint32_t f = rd32(b, o + 4);
		if (!(f & 1u) || (f & 0x2000u)) continue;           // only depth-cache-flush WITHOUT Depth Stall
		bool ok = batchPoke(w, bbva, o + 4, f | 0x2000u);
		gDsFixDone++;
		if (logPatch(gDsFixDone)) trail("DSFIX #%u ctx=%x bb=%llx PIPE_CONTROL@+%x dw1 %08x -> %08x %s", gDsFixDone, ctxid, bbva, o, f,
			  f | 0x2000u, ok ? "ok" : "POKE-FAIL");
	}
}

// irisxe-hdcfix=1 (see gHdcFix): HDC Pipeline Flush on DC flushes; CS Stall on GPGPU texture-cache invalidates.
// Unscoped: it only adds flush/stall bits Mesa sets on every Gen12 batch.
void hdcFlushFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t n = kWalkBatchPg * 0x1000;
	const uint32_t x = gPcExp | (gHdcFix ? 3u : 0u) | ((gPcOr1 | gPcOr0) ? 0x80000000u : 0u);
	bool gpgpu = false;
	for (uint32_t o = gBatchOff; o + 4 <= n && !gpgpu && o < gBatchEnd; o += 4) gpgpu = (rd32(b, o) >> 16) == 0x7105u || rd32(b, o) == 0x7103000fu;   // GPGPU_WALKER / MEDIA_OBJECT_WALKER
	for (uint32_t o = gBatchOff; o + 8 <= n && o < gBatchEnd; o += 4) {
		if (rd32(b, o) != 0x7a000004u) continue;            // PIPE_CONTROL (len 6)
		uint32_t f = rd32(b, o + 4), nf = f, h = 0x7a000004u;
		if (gpgpu && (x & 64) && (f & 0x100000u)) nf |= 0x20u;                 // stalling PC also flushes data
		bool dc = (nf & 0x20u) != 0, tc = (nf & 0x400u) != 0;
		if (dc && (x & 1)) h |= 0x200u;                                        // HDC Pipeline Flush
		if (gpgpu && tc && (x & 2) && !(nf & 0x100000u)) nf |= 0x100000u;     // CS Stall
		if (tc && (x & 4)) h |= 0x400u;                                        // L3 RO invalidate
		if (dc && (x & 8)) nf |= 0x40000000u;                                  // L3 Fabric Flush
		if (dc && (x & 16)) nf |= 0x10000000u;                                 // Tile Cache Flush
		if (dc && (x & 32)) nf |= 0x04000000u;                                 // Flush LLC
		if (nf & 0x20u) h |= (x & 1) ? 0x200u : 0;                             // (bit 64 added a DC flush)
		if (gpgpu && (nf & 0x100000u)) { nf |= gPcOr1; h |= gPcOr0 & 0x0000ff00u; }   // raw sweep knobs
		if (h == 0x7a000004u && nf == f) continue;
		bool ok = true;
		if (h != 0x7a000004u) ok &= batchPoke(w, bbva, o, h);
		if (nf != f) ok &= batchPoke(w, bbva, o + 4, nf);
		gHdcFixDone++;
		if (logPatch(gHdcFixDone)) trail("HDCFIX #%u x=%x ctx=%x bb=%llx%s PIPE_CONTROL@+%x dw0 7a000004 -> %08x dw1 %08x -> %08x %s",
			  gHdcFixDone, x, ctxid, bbva, gpgpu ? " (gpgpu)" : "", o, h, f, nf, ok ? "ok" : "POKE-FAIL");
	}
	if (gLriReg || gSrmReg) {
		bool lriDone = !gLriReg, srmDone = !gSrmReg;
		for (uint32_t o = gBatchOff; o + 60 + 48 <= n && !(lriDone && srmDone) && o < gBatchEnd; o += 4) {
			if (rd32(b, o) != 0x7105000du) continue;            // GPGPU_WALKER (15 dw)
			uint32_t p1 = o + 60, p2 = o + 84;
			if (rd32(b, p1) != 0x7a000004u || rd32(b, p2) != 0x7a000004u) continue;
			bool same = true;
			for (uint32_t k = 4; k < 24; k += 4) same &= rd32(b, p1 + k) == rd32(b, p2 + k);
			if (!same) continue;
			bool ok = true;
			const char *what;
			if (!lriDone) {
				ok &= batchPoke(w, bbva, p1, 0x11000001u);           // MI_LOAD_REGISTER_IMM (1 register)
				ok &= batchPoke(w, bbva, p1 + 4, gLriReg & 0x7ffffcu);
				ok &= batchPoke(w, bbva, p1 + 8, gLriVal);
				for (uint32_t k = 12; k < 24; k += 4) ok &= batchPoke(w, bbva, p1 + k, 0);
				lriDone = true; what = "LRI";
			} else {
				ok &= batchPoke(w, bbva, p1, 0x12000002u);           // MI_STORE_REGISTER_MEM (PPGTT address)
				ok &= batchPoke(w, bbva, p1 + 4, gSrmReg & 0x7ffffcu);
				ok &= batchPoke(w, bbva, p1 + 8, gSrmLo & ~3u);
				ok &= batchPoke(w, bbva, p1 + 12, gSrmHi & 0xffffu);
				ok &= batchPoke(w, bbva, p1 + 16, 0);
				ok &= batchPoke(w, bbva, p1 + 20, 0);
				srmDone = true; what = "SRM";
			}
			gPcExpDone++;
			trail("REGPROBE ctx=%x bb=%llx GPGPU_WALKER@+%x %s lri %x=%08x srm %x->%x:%08x %s", ctxid, bbva, o, what, gLriReg,
				  gLriVal, gSrmReg, gSrmHi, gSrmLo, ok ? "ok" : "POKE-FAIL");
			o += 56;
		}
		return;   // the probe owns the post-walker slots for this batch
	}
	if (x & (256 | 512 | 1024 | 2048 | 4096 | 8192)) {
		for (uint32_t o = gBatchOff; o + 60 + 48 <= n && o < gBatchEnd; o += 4) {
			if (rd32(b, o) != 0x7105000du) continue;            // GPGPU_WALKER (15 dw)
			uint32_t p1 = o + 60, p2 = o + 84;
			if (rd32(b, p1) != 0x7a000004u || rd32(b, p2) != 0x7a000004u) continue;
			bool same = true;
			for (uint32_t k = 4; k < 24; k += 4) same &= rd32(b, p1 + k) == rd32(b, p2 + k);
			bool ok = true;
			const char *what = "";
			if ((x & (2048 | 4096 | 8192)) && same) {
				uint32_t r2 = 0x40004000u | ((x & 8192) ? 0x01000100u : 0u);
				uint32_t ra = (x & 4096) ? 0xe18cu : 0xe48cu, va = (x & 4096) ? 0x80008000u : 0x02000200u;
				bool two = (x & (4096 | 8192)) != 0;
				ok &= batchPoke(w, bbva, p1, two ? 0x11000003u : 0x11000001u);    // MI_LOAD_REGISTER_IMM
				ok &= batchPoke(w, bbva, p1 + 4, 0xe4f4u);
				ok &= batchPoke(w, bbva, p1 + 8, r2);
				ok &= batchPoke(w, bbva, p1 + 12, two ? ra : 0u);
				ok &= batchPoke(w, bbva, p1 + 16, two ? va : 0u);
				ok &= batchPoke(w, bbva, p1 + 20, 0u);
				what = (x & 4096) ? "PC1->LRI(earlyread+smallpl)" : (x & 8192) ? "PC1->LRI(earlyread+pushhold+tdl)" : "PC1->LRI(earlyread)";
			} else if ((x & (256 | 512)) && same) {
				ok &= batchPoke(w, bbva, p1, 0x70040000u);                       // MEDIA_STATE_FLUSH
				ok &= batchPoke(w, bbva, p1 + 4, (x & 512) ? 0x80u : 0u);        // (Flush to GO)
				for (uint32_t k = 8; k < 24; k += 4) ok &= batchPoke(w, bbva, p1 + k, 0);   // MI_NOOP x4
				what = (x & 512) ? "PC1->MSF(GO)" : "PC1->MSF";
			} else if (x & 1024) {
				ok &= batchPoke(w, bbva, p1 + 4, rd32(b, p1 + 4) | 0x10000u);
				what = "PC1+GMSC";
			}
			if (x & 1024) ok &= batchPoke(w, bbva, p2 + 4, rd32(b, p2 + 4) | 0x10000u);
			gPcExpDone++;
			if (logPatch(gPcExpDone)) trail("PCEXP #%u x=%x ctx=%x bb=%llx GPGPU_WALKER@+%x %s%s same=%d %s", gPcExpDone, x, ctxid,
				  bbva, o, what, (x & 1024) ? " PC2+GMSC" : "", same, ok ? "ok" : "POKE-FAIL");
			o += 56;
		}
	}
	if (!(x & 128)) return;
	for (uint32_t o = gBatchOff; o + 60 <= n && o < gBatchEnd; o += 4) {
		if (rd32(b, o) != 0x7105000du) continue;            // GPGPU_WALKER (15 dw)
		uint32_t blk[18];
		for (uint32_t k = 0; k < 15; k++) blk[k] = rd32(b, o + k * 4);
		blk[15] = 0x70040000u; blk[16] = 0;                 // MEDIA_STATE_FLUSH
		blk[17] = 0x05000000u;                               // MI_BATCH_BUFFER_END (back to the parent)
		uint32_t at = relocateCmd(w, bbva, o, 15, blk, 18);
		gPcExpDone++;
		if (logPatch(gPcExpDone)) trail("PCEXP #%u ctx=%x bb=%llx GPGPU_WALKER@+%x -> +MEDIA_STATE_FLUSH (block +%x) %s", gPcExpDone,
			  ctxid, bbva, o, at, at ? "ok" : "RELOC-FAIL");
		o += 56;
	}
}

// Surface State Base in effect at staged-batch offset `upto`: the LAST STATE_BASE_ADDRESS before it whose surface
// base modify-enable (dw4 bit0) is set -- a batch can carry several SBAs, and the first may not set the surface base
// at all (seen: a FAST_CLEAR_0 batch whose 2nd SBA points the surface base at the batch buffer itself, with the
// RENDER_SURFACE_STATE inline). If the batch sets none before `upto`, use the last one seen for this context (SBA is
// context state). The batch's final surface base is remembered per context for later batches.
struct CtxSsb { uint32_t ctx; uint64_t ssb; };
CtxSsb gCtxSsb[32];
uint32_t gCtxSsbN = 0;
uint64_t surfaceStateBase(uint32_t ctxid, uint32_t upto) {
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;
	uint64_t at = 0, last = 0;
	for (uint32_t o = 0; o + 24 <= blockLen; o += 4) {
		if ((rd32(b, o) >> 16) != 0x6101u) continue;           // STATE_BASE_ADDRESS
		uint32_t slo = rd32(b, o + 16), shi = rd32(b, o + 20);
		if (!(slo & 1)) continue;                                // this SBA leaves the surface base alone
		last = (static_cast<uint64_t>(shi & 0xffff) << 32) | (slo & ~0xfffU);
		if (o < upto) at = last;
	}
	uint32_t i = 0;
	while (i < gCtxSsbN && gCtxSsb[i].ctx != ctxid) i++;
	uint64_t prev = i < gCtxSsbN ? gCtxSsb[i].ssb : 0;
	if (last) {
		gCtxSsb[ctxSlot(gCtxSsb, gCtxSsbN, ctxid)].ssb = last;
	}
	return at ? at : prev;
}

// Gen12 CCS fix (irisxe-ccsfix=1): disable the render target's Ice-Lake-style CCS compression so Gen12 never has to
// walk the unprogrammed AUX translation table (the EIR=4 Page Table Error hang). Two parts, both scoped to gUrbScope:
//  (1) 3DSTATE_PS dw6 bit8 = RENDER TARGET FAST CLEAR ENABLE on the clear draw -> clear it (one in-place batch poke),
//      so the first draw writes real clear pixels into the (now uncompressed) RT instead of only its CCS.
//  (2) walk every 3DSTATE_BINDING_TABLE_POINTERS_PS (0x782a) -> binding table (in the surface-state heap at
//      surface_state_base + BTptr) -> entries 0..3 -> RENDER_SURFACE_STATE; for each with a CCS Auxiliary Surface Mode
//      (dw6[2:0] != 0) set it to AUX_NONE and zero the aux base (dw10/11) and clear-value address (dw12/13). Reads via
//      rdVA and pokes via batchPoke to the absolute surface-state VA (surface_state_base + ss offset). dw6 is read
//      back from phys to prove the write landed. Verified field layout: gen120.xml Aux Surface Mode dw6[2:0], Clear
//      Value Address Enable dw10 bit10, Clear Value Address dw12[47:6]; dw7 Memory Compression Enable (bit30) is not
//      set in these states, so the CCS aux path is the only compression in play.
void ccsFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gUrbScope && ctxid != gUrbScope) return;   // shared render-rewrite test scope (see urbFix)
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;

	// (1) clear RENDER TARGET FAST CLEAR ENABLE (dw6 bit8) and Render Target Resolve Type (dw6[7:6]: partial/full
	// resolve or FAST_CLEAR_0) on every PS that has them -- all of these operate on the CCS, which no longer exists.
	for (uint32_t o = gBatchOff; o + 48 <= blockLen && o < gBatchEnd; o += 4) {
		if (rd32(b, o) != 0x7820000au) continue;              // 3DSTATE_PS (12 dw)
		uint32_t dw6 = rd32(b, o + 24);
		if (!(dw6 & 0x1c0u)) continue;
		bool ok = batchPoke(w, bbva, o + 24, dw6 & ~0x1c0u);
		gCcsFixDone++;
		if (logPatch(gCcsFixDone)) trail("CCSFIX #%u ctx=%x bb=%llx fast-clear/resolve PS@+%x dw6 %08x -> %08x %s", gCcsFixDone, ctxid, bbva, o, dw6,
			  dw6 & ~0x1c0u, ok ? "ok" : "POKE-FAIL");
	}

	// (2) for every binding-table pointer: the surface base in effect there (see surfaceStateBase), then disable CCS on
	// each surface it binds. Dedupe by absolute surface-state VA (the base can differ between pointers).
	// All 32 entries, not the first 4: SceneKit's box PS samples the floor-reflection RGBA16F target (CCS_E) through
	// BTI 20, which kept AUX mode 5 -> the Gen12 sampler walked a never-set AUX table -> fault at a garbage VA (the
	// SceneKit first-frame hang, shadows on or off).
	uint64_t seen[64];
	uint32_t nseen = 0;
	for (uint32_t o = gBatchOff; o + 8 <= blockLen && o < gBatchEnd; o += 4) {
		if ((rd32(b, o) >> 16) != 0x782au) continue;          // 3DSTATE_BINDING_TABLE_POINTERS_PS
		if (!(rd32(b, o + 4) & ~0x1fU)) continue;             // null pointer: binds nothing
		uint64_t ssb = surfaceStateBase(ctxid, o);            // the surface base in effect at THIS pointer
		if (!ssb) {
			trail("CCSFIX ctx=%x bb=%llx BTP_PS@+%x: no surface-state base (none in batch or earlier for this ctx)",
				  ctxid, bbva, o);
			continue;
		}
		uint32_t btoff = rd32(b, o + 4) & ~0x1fU;
		for (uint32_t k = 0; k < 32; k++) {
			bool okE = false;
			uint32_t ek = rdVA(w, ssb + btoff + k * 4, okE);
			if (!okE || !ek) continue;
			if (ek & 0x3fU) continue;                         // entries are 64-byte aligned SS offsets; not one
			uint32_t ssoff = ek & ~0x3fU;                     // binding-table entry = surface-state byte offset
			// a binding table has only as many entries as the PS declares; past them is other data (seen: vertex data
			// 0x40000000 right after a 1-entry table). Real offsets are small and land on a RENDER_SURFACE_STATE.
			if (ssoff >= 0x100000u) continue;
			bool okt = false;
			uint32_t st = rdVA(w, ssb + ssoff, okt) >> 29;   // dw0 Surface Type: 1D/2D/3D/CUBE/BUFFER(4)/NULL(7)
			if (!okt || (st > 4 && st != 7)) continue;
			bool dup = false;
			for (uint32_t i = 0; i < nseen; i++) dup |= seen[i] == ssb + ssoff;
			if (dup || nseen >= arrsize(seen)) continue;
			seen[nseen++] = ssb + ssoff;
			bool okd = false;
			uint32_t dw6 = rdVA(w, ssb + ssoff + 24, okd);    // dw6 = Auxiliary Surface Mode in bits[2:0]
			if (!okd || !(dw6 & 7u)) continue;                // unmapped, or already AUX_NONE -> leave it
			bool ok = true;
			ok &= batchPoke(w, ssb, ssoff + 24, dw6 & ~7u);   // dw6 Auxiliary Surface Mode -> AUX_NONE
			ok &= batchPoke(w, ssb, ssoff + 40, 0u);          // dw10 aux base lo + Clear Value Address Enable
			ok &= batchPoke(w, ssb, ssoff + 44, 0u);          // dw11 aux base hi
			ok &= batchPoke(w, ssb, ssoff + 48, 0u);          // dw12 Clear Value Address lo
			ok &= batchPoke(w, ssb, ssoff + 52, 0u);          // dw13 Clear Value Address hi
			bool rbok = false;
			uint32_t rb = rdVA(w, ssb + ssoff + 24, rbok);
			gCcsFixDone++;
			if (logPatch(gCcsFixDone)) trail("CCSFIX #%u ctx=%x bb=%llx ss+%x aux=%u -> AUX_NONE %s | dw6 readback=%08x(%d want %08x)", gCcsFixDone,
				  ctxid, bbva, ssoff, dw6 & 7u, ok ? "ok" : "POKE-FAIL", rbok ? rb : 0xffffffffu, rbok, dw6 & ~7u);
		}
	}
}

// Dynamic State Base in effect at staged-batch offset `upto` (STATE_BASE_ADDRESS dw6/7, modify-enable dw6 bit0). Like
// surfaceStateBase: a batch that sets none before `upto` uses the last one seen for this context.
CtxSsb gCtxDsb[32];
uint32_t gCtxDsbN = 0;
uint64_t dynamicStateBase(uint32_t ctxid, uint32_t upto) {
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;
	uint64_t at = 0, last = 0;
	for (uint32_t o = 0; o + 32 <= blockLen; o += 4) {
		if ((rd32(b, o) >> 16) != 0x6101u) continue;           // STATE_BASE_ADDRESS
		uint32_t lo = rd32(b, o + 24), hi = rd32(b, o + 28);
		if (!(lo & 1)) continue;
		last = (static_cast<uint64_t>(hi & 0xffff) << 32) | (lo & ~0xfffU);
		if (o < upto) at = last;
	}
	uint32_t i = 0;
	while (i < gCtxDsbN && gCtxDsb[i].ctx != ctxid) i++;
	uint64_t prev = i < gCtxDsbN ? gCtxDsb[i].ssb : 0;
	if (last) {
		gCtxDsb[ctxSlot(gCtxDsb, gCtxDsbN, ctxid)].ssb = last;
	}
	return at ? at : prev;
}

// debug.irisxe_csexp (sysctl, any user): ccsComputeFix experiments. bit0 = do NOT strip aux (log only);
// bits 15:8 = if nonzero, force RENDER_SURFACE_STATE dw1 MOCS (bits 30:24) of every 2D compute surface to (v-1).
uint32_t gCsExp = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_csexp, CTLFLAG_RW | CTLFLAG_ANYBODY, &gCsExp, 0, "IrisXe compute surface experiments");
// debug.irisxe_rssdump = n: log the next n 2D compute RENDER_SURFACE_STATEs in full (RSS2D lines).
// debug.irisxe_rssdw / rssor / rssclr: in every 2D compute surface state, dword rssdw = (dw & ~rssclr) | rssor
// (fwtest --cs-dep: find the Gen11 surface-state bit that keeps Y-tiled typed writes invisible to the sampler).
uint32_t gCohFixDone = 0;   // surfaces whose Coherency Type ccsComputeFix switched to GPU-coherent
uint32_t gRssDump = 8, gRssDw = 0, gRssOr = 0, gRssClr = 0, gRssLog = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_rssdump, CTLFLAG_RW | CTLFLAG_ANYBODY, &gRssDump, 0, "IrisXe: log next n 2D compute RSS");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_rssdw, CTLFLAG_RW | CTLFLAG_ANYBODY, &gRssDw, 0, "IrisXe: RSS experiment dword");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_rssor, CTLFLAG_RW | CTLFLAG_ANYBODY, &gRssOr, 0, "IrisXe: RSS experiment OR");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_rssclr, CTLFLAG_RW | CTLFLAG_ANYBODY, &gRssClr, 0, "IrisXe: RSS experiment clear");
SYSCTL_UINT(_debug, OID_AUTO, irisxe_rsslog, CTLFLAG_RW | CTLFLAG_ANYBODY, &gRssLog, 0, "IrisXe: log next n RSS experiment pokes");

// Compute half of irisxe-ccsfix: the same Gen11-style CCS (AUX) on the surfaces a GPGPU walker binds. fwtest
// --cs-dep IRISXE_DEP=counter showed a compute texture write -> read in ONE command buffer reads stale texels even
// though every write thread had finished (atomic counter = 4096 in every reader), while a LINEAR (buffer-backed)
// texture is always right -> the private texture's aux/tiling path. Walk MEDIA_INTERFACE_DESCRIPTOR_LOAD
// (0x70020002: dw2 length, dw3 IDD offset from Dynamic State Base) -> each 32-byte INTERFACE_DESCRIPTOR_DATA ->
// dw4 Binding Table Pointer [15:5] + entry count [4:0] (relative to Surface State Base) -> entries -> RSS; any aux
// mode -> AUX_NONE (as ccsFix). Every bound RSS is also logged (tiling dw0[13:12], MOCS dw1[30:24], aux dw6[2:0],
// dw7) so the next step is visible whether or not aux was set.
// Apple's generateMipmaps for a NARROW texture (base width <= 8) renders every level into the texture's own memory
// through ONE single-level 2D render-target view (8 x 32 for an 8x8 RGBA8 chain), placing level n by vertex position
// where the sampler expects it. With the texture's HALIGN_8, level 2 starts at x=8 -- outside the view's 8-px width.
// Gen11 still lets those writes through; Gen12 drops writes past the surface width, so levels >= 2 were never written
// (fwtest --mipalias maps it). Fix: in a binding table whose entry 0 (RT) and entry 1 (source) are the same tiled 2D
// surface -- RT single-level, source mipmapped -- widen the RT to its full pitch. The extra columns are the chain's
// own memory (one tile row), so nothing outside the texture is written. debug.irisxe_mipwiden=0 turns it off.
uint32_t gMipWiden = 1, gMipWidenDone = 0;
static uint32_t rssBpp(uint32_t fmt) {   // bytes per texel by SURFACE_FORMAT range (0 = unknown, skip)
	return fmt < 0x40 ? 16 : fmt >= 0x80 && fmt < 0xc0 ? 8 : fmt >= 0xc0 && fmt < 0x100 ? 4 : fmt >= 0x100 && fmt < 0x140 ? 2
	     : fmt >= 0x140 && fmt < 0x180 ? 1 : 0;
}
void mipWidenFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;
	uint64_t seen[8];
	uint32_t nseen = 0;
	for (uint32_t o = gBatchOff; o + 8 <= blockLen && o < gBatchEnd; o += 4) {
		if ((rd32(b, o) >> 16) != 0x782au) continue;          // 3DSTATE_BINDING_TABLE_POINTERS_PS
		uint32_t btoff = rd32(b, o + 4) & ~0x1fU;
		if (!btoff) continue;
		uint64_t ssb = surfaceStateBase(ctxid, o);
		if (!ssb) continue;
		bool ok0 = false, ok1 = false;
		uint32_t e0 = rdVA(w, ssb + btoff, ok0) & ~0x3fU, e1 = rdVA(w, ssb + btoff + 4, ok1) & ~0x3fU;
		if (!ok0 || !ok1 || !e0 || !e1 || e0 >= 0x100000u || e1 >= 0x100000u) continue;
		uint32_t rt[10], sr[10];
		bool all = true;
		for (uint32_t j = 0; j < 10; j++) {
			bool a = false, c = false;
			rt[j] = rdVA(w, ssb + e0 + j * 4, a); sr[j] = rdVA(w, ssb + e1 + j * 4, c);
			all &= a && c;
		}
		if (!all) continue;
		if ((rt[0] >> 29) != 1 || (sr[0] >> 29) != 1) continue;                  // both SURFTYPE_2D
		if (rt[8] != sr[8] || rt[9] != sr[9] || !(rt[8] & ~0xfffU)) continue;    // same base address
		if (((rt[0] >> 12) & 3) == 0) continue;                                  // RT tiled
		if ((rt[5] & 0xf) || !(sr[5] & 0xf)) continue;                           // RT one level, source mipmapped
		uint32_t bpp = rssBpp((rt[0] >> 18) & 0x1ff);
		if (!bpp) continue;
		uint32_t width = (rt[2] & 0x3fff) + 1, pitchPx = ((rt[3] & 0x3ffff) + 1) / bpp;
		if (width >= pitchPx || pitchPx > 16384) continue;
		bool dup = false;
		for (uint32_t i = 0; i < nseen; i++) dup |= seen[i] == ssb + e0;
		if (dup || nseen >= arrsize(seen)) continue;
		seen[nseen++] = ssb + e0;
		uint32_t dw2 = (rt[2] & ~0x3fffU) | (pitchPx - 1);
		bool ok = batchPoke(w, ssb, e0 + 8, dw2);
		gMipWidenDone++;
		if (logPatch(gMipWidenDone))
			trail("MIPWIDEN #%u ctx=%x bb=%llx BTP@+%x RT ss+%x base %llx: width %u -> %u (pitch), source ss+%x mips %u %s",
				  gMipWidenDone, ctxid, bbva, o, e0, (static_cast<uint64_t>(rt[9]) << 32) | (rt[8] & ~0xfffU), width,
				  pitchPx, e1, sr[5] & 0xf, ok ? "ok" : "POKE-FAIL");
	}
}

void ccsComputeFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;
	uint64_t seen[32];
	uint32_t nseen = 0;
	for (uint32_t o = gBatchOff; o + 16 <= blockLen && o < gBatchEnd; o += 4) {
		if (rd32(b, o) != 0x70020002u) continue;              // MEDIA_INTERFACE_DESCRIPTOR_LOAD (4 dw)
		uint32_t idlen = rd32(b, o + 8), idoff = rd32(b, o + 12) & ~0x3fU;
		uint64_t dsb = dynamicStateBase(ctxid, o), ssb = surfaceStateBase(ctxid, o);
		if (!dsb || !ssb || !idlen || idlen > 0x1000u) {
			trail("CCSFIX-CS ctx=%x bb=%llx IDL@+%x: dsb=%llx ssb=%llx len=%x -- skipped", ctxid, bbva, o, dsb, ssb, idlen);
			continue;
		}
		// the descriptors actually used: GPGPU_WALKER dw1[5:0] = Interface Descriptor Offset (index), for every walker
		// up to the next MEDIA_INTERFACE_DESCRIPTOR_LOAD. MEDIA_OBJECT_WALKER (0x7103, 17 dw; Vision's dispatches) keeps
		// the index in the same field -- missing it left Vision's bound surfaces CCS on Gen12 -> fault at a garbage VA.
		uint64_t used = 0;
		for (uint32_t q = o + 16; q + 8 <= blockLen && rd32(b, q) != 0x70020002u; q += 4)
			if (rd32(b, q) == 0x7105000du || rd32(b, q) == 0x7103000fu) used |= 1ULL << (rd32(b, q + 4) & 0x3fu);
		for (uint32_t d = 0; d + 32 <= idlen; d += 32) {
			if (!(used & (1ULL << (d / 32)))) continue;
			if (gTraceBatch) {   // which kernel each dispatch runs (KSP + thread/SLM dwords), to name a freezing kernel
				bool k0 = false, k1 = false, k5 = false, k6 = false;
				uint32_t d0 = rdVA(w, dsb + idoff + d, k0), d1 = rdVA(w, dsb + idoff + d + 4, k1);
				uint32_t d5 = rdVA(w, dsb + idoff + d + 20, k5), d6 = rdVA(w, dsb + idoff + d + 24, k6);
				trail("CSK ctx=%x bb=%llx IDL@+%x IDD+%x ksp=%x dw1=%x dw5=%x dw6=%x%s", ctxid, bbva, o, d, d0, d1, d5, d6,
					  k0 && k1 && k5 && k6 ? "" : " (partly unreadable)");
			}
			bool okI = false;
			uint32_t dw4 = rdVA(w, dsb + idoff + d + 16, okI);
			if (!okI) continue;
			uint32_t btoff = dw4 & 0xffe0u, cnt = dw4 & 0x1fu;
			if (!btoff) continue;
			if (!cnt || cnt > 16) cnt = 16;                   // count 0 = "no prefetch", the table still exists
			for (uint32_t k = 0; k < cnt; k++) {
				bool okE = false;
				uint32_t ek = rdVA(w, ssb + btoff + k * 4, okE);
				if (!okE || !ek) continue;
				uint32_t ssoff = ek & ~0x3fU;
				if (ssoff >= 0x100000u) continue;
				bool ok0 = false, ok1 = false, ok6 = false, ok7 = false;
				uint32_t s0 = rdVA(w, ssb + ssoff, ok0);
				uint32_t st = s0 >> 29;
				if (!ok0 || (st > 4 && st != 7)) continue;
				bool dup = false;
				for (uint32_t i = 0; i < nseen; i++) dup |= seen[i] == ssb + ssoff;
				if (dup || nseen >= arrsize(seen)) continue;
				seen[nseen++] = ssb + ssoff;
				uint32_t s1 = rdVA(w, ssb + ssoff + 4, ok1), s6 = rdVA(w, ssb + ssoff + 24, ok6), s7 = rdVA(w, ssb + ssoff + 28, ok7);
				bool aux = ok6 && (s6 & 7u) && !(gCsExp & 1u);
				bool ok = true;
				uint32_t mocsv = (gCsExp >> 8) & 0xffu;
				// THE compute fix: Apple's ICL driver sets RSS dw5 bit14 Coherency Type = IA-coherent on (private!)
				// textures. On Gen12 that makes typed writes to a Y-tiled texture stay in L3 as coherent lines that
				// the post-walker DC flush never writes back, while the next walker's sampler reads memory: the read
				// sees the PRE-WRITE texels (fwtest --cs-dep, MPS blur). GPU-coherent (0) fixes every mode.
				// Not for buffers (type 4: their dw5 is not this layout). debug.irisxe_csexp bit1 = keep it (A/B).
				if (st >= 1 && st <= 3 && !(gCsExp & 2u)) {
					bool o5 = false;
					uint32_t s5 = rdVA(w, ssb + ssoff + 20, o5);
					if (o5 && (s5 & 0x4000u)) { ok &= batchPoke(w, ssb, ssoff + 20, s5 & ~0x4000u); gCohFixDone++; }
				}
				if (gRssDump && st == 1) {   // full RENDER_SURFACE_STATE of a 2D compute surface, as Apple wrote it
					gRssDump--;
					uint32_t v[16]; bool okv = true;
					for (uint32_t i = 0; i < 16; i++) { bool oi = false; v[i] = rdVA(w, ssb + ssoff + i * 4, oi); okv &= oi; }
					trail("RSS2D ctx=%x bb=%llx IDD+%x bt[%u] ss+%x%s: %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x",
						  ctxid, bbva, d, k, ssoff, okv ? "" : " (READ-FAIL)", v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8],
						  v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
				}
				if ((gRssOr || gRssClr) && st == 1 && gRssDw < 16) {   // debug.irisxe_rssdw/rssor/rssclr experiment
					bool oi = false;
					uint32_t cur = rdVA(w, ssb + ssoff + gRssDw * 4, oi);
					uint32_t nv = (cur & ~gRssClr) | gRssOr;
					if (oi && nv != cur) ok &= batchPoke(w, ssb, ssoff + gRssDw * 4, nv);
					if (oi && gRssLog) { gRssLog--; trail("RSSEXP ss+%x dw%u %08x -> %08x", ssoff, gRssDw, cur, nv); }
				}
				if (mocsv && ok1 && st == 1 /* 2D */) {
					uint32_t n1 = (s1 & ~(0x7fu << 24)) | (((mocsv - 1) & 0x7fu) << 24);
					if (n1 != s1) ok &= batchPoke(w, ssb, ssoff + 4, n1);
				}
				if (aux) {
					ok &= batchPoke(w, ssb, ssoff + 24, s6 & ~7u);
					ok &= batchPoke(w, ssb, ssoff + 40, 0u);
					ok &= batchPoke(w, ssb, ssoff + 44, 0u);
					ok &= batchPoke(w, ssb, ssoff + 48, 0u);
					ok &= batchPoke(w, ssb, ssoff + 52, 0u);
				}
				gCcsFixDone++;
				if (logPatch(gCcsFixDone)) trail("CCSFIX-CS #%u x=%x ctx=%x bb=%llx IDD+%x bt[%u] ss+%x type=%u fmt=%x tile=%u mocs=%x aux=%u dw7=%08x coh-fixed=%u%s %s",
					  gCcsFixDone, gCsExp, ctxid, bbva, d, k, ssoff, st, (s0 >> 18) & 0x1ffu, (s0 >> 12) & 3u, (s1 >> 24) & 0x7fu,
					  ok6 ? (s6 & 7u) : 9u, ok7 ? s7 : 0xffffffffu, gCohFixDone, aux ? " -> AUX_NONE" : "", ok ? "ok" : "POKE-FAIL");
			}
		}
	}
}

// IEEE-754 single -> UNORM8 with integer math only (kexts build with -mno-implicit-float): clamp to [0,1], round.
uint32_t f32ToUnorm8(uint32_t f) {
	if (f & 0x80000000u) return 0;                                // negative (or -0) -> 0
	uint32_t e = (f >> 23) & 0xffu;
	if (e >= 127) return 255;                                     // >= 1.0 (also inf/NaN) -> 255
	if (e == 0) return 0;                                         // zero / denormal
	uint64_t m = 0x800000u | (f & 0x7fffffu);                     // value = m * 2^(e-150)
	uint32_t sh = 150 - e;                                        // >= 24
	if (sh >= 63) return 0;
	return static_cast<uint32_t>((m * 255 + (1ULL << (sh - 1))) >> sh);
}

// IEEE-754 single -> half with integer math only (round to nearest, ties up; overflow -> inf, tiny -> 0/denormal).
uint32_t f32ToF16(uint32_t f) {
	uint32_t sign = (f >> 16) & 0x8000u, e = (f >> 23) & 0xffu, m = f & 0x7fffffu;
	if (e == 0xffu) return sign | 0x7c00u | (m ? 0x200u : 0);       // inf / NaN
	int ne = static_cast<int>(e) - 127 + 15;
	if (ne >= 31) return sign | 0x7c00u;                              // overflow -> inf
	if (ne <= 0) {                                                    // denormal or zero
		if (ne < -10) return sign;
		m |= 0x800000u;
		uint32_t sh = static_cast<uint32_t>(14 - ne);
		return sign | ((m + (1u << (sh - 1))) >> sh);
	}
	uint32_t h = sign | (static_cast<uint32_t>(ne) << 10) | (m >> 13);
	if (m & 0x1000u) h++;                                             // round (carry into the exponent is correct)
	return h;
}

// Clear-colour fix (irisxe-clearfix=1): CPU-side clear, because once ccsfix turns CCS off the fast clear has no shader
// (its PS is KSP0 -> an all-zero slot) and nothing would write the colour. Only acts on a batch that really contains a
// FAST CLEAR (a 3DSTATE_PS with dw6 bit8 in the staged copy -- ccsFix clears it in phys, so this must run BEFORE
// ccsFix, which also zeroes the clear-value address we read here). For that draw: the next
// 3DSTATE_BINDING_TABLE_POINTERS_PS -> entry 0 = its RT; the colour comes from the RT's clear-value address (dw10 bit10
// + dw12/13; 4 x float32 RGBA as Apple stored it), packed for R8G8B8A8 / B8G8R8A8 UNORM(_SRGB); the RT backing pages
// are filled with that pixel (tiling-independent), and the draw's own 3DPRIMITIVE is NOPed. Other formats: no fill
// (logged). Reads the RT's first dword back to prove the fill landed.
// A fast-clear draw whose RT/colour cannot be resolved: NOP its 3DPRIMITIVE anyway. With CCS off the draw has no
// meaning, and running it executes the blit PS against a binding table that is garbage for this kind of pass
// (fwtest --rt-dep: page fault at a garbage VA, GPU hang). Not clearing is a wrong colour; running it is a hang.
void clearNopOnly(const RcsWalk &w, uint32_t ctxid, uint64_t bbva, uint32_t psOff, uint32_t primOff, const char *why) {
	uint8_t *b = gWalkBuf + 0x2000;
	uint32_t ln = (rd32(b, primOff) & 0xff) + 2;
	bool ok = true;
	for (uint32_t i = 0; i < ln; i++) ok &= batchPoke(w, bbva, primOff + i * 4, 0);
	gClearFixDone++;
	trail("CLEARFIX #%u ctx=%x bb=%llx fast clear PS@+%x: %s -- NO FILL, prim@+%x NOPed %s", gClearFixDone, ctxid, bbva,
		  psOff, why, primOff, ok ? "ok" : "POKE-FAIL");
}

void clearOne(const RcsWalk &w, uint32_t ctxid, uint64_t bbva, uint32_t psOff) {
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;
	// the fast-clear draw: its PS, then the binding-table pointer and 3DPRIMITIVE that follow it
	uint32_t btpOff = 0xffffffffu, primOff = 0xffffffffu;
	for (uint32_t o = psOff; o + 8 <= blockLen; o += 4) {
		uint32_t h = rd32(b, o);
		if (btpOff == 0xffffffffu && (h >> 16) == 0x782au) btpOff = o;
		if ((h >> 29) == 3 && ((h >> 16) & 0xffffu) == 0x7b00u) { primOff = o; break; }
	}
	if (primOff == 0xffffffffu) {
		trail("CLEARFIX ctx=%x bb=%llx fast clear PS@+%x: no 3DPRIMITIVE after it -- not applied", ctxid, bbva, psOff);
		return;
	}
	if (btpOff == 0xffffffffu || btpOff > primOff) return clearNopOnly(w, ctxid, bbva, psOff, primOff, "no BTP_PS before its draw");

	uint64_t ssb = surfaceStateBase(ctxid, btpOff);
	if (!ssb) return clearNopOnly(w, ctxid, bbva, psOff, primOff, "no surface-state base");

	// the clear draw's RT surface state (read from phys -- ccsFix has not run yet, so dw10-13 are intact)
	bool okE = false;
	uint32_t e0 = rdVA(w, ssb + (rd32(b, btpOff + 4) & ~0x1fU), okE);
	if (!okE || !e0) return clearNopOnly(w, ctxid, bbva, psOff, primOff, "binding table entry 0 unreadable/0");
	uint64_t ss = ssb + (e0 & ~0x3fU);
	uint32_t s[16];
	for (uint32_t j = 0; j < 16; j++) {
		bool oj = false;
		s[j] = rdVA(w, ss + j * 4, oj);
		if (!oj) return clearNopOnly(w, ctxid, bbva, psOff, primOff, "RT surface state unreadable");
	}
	uint64_t rtva = (static_cast<uint64_t>(s[9]) << 32) | s[8];
	uint32_t rtw = (s[2] & 0x3fffu) + 1, rth = ((s[2] >> 16) & 0x3fffu) + 1;
	uint32_t pitch = (s[3] & 0x3ffffu) + 1, fmt = (s[0] >> 18) & 0x1ffu;
	bool tiled = ((s[0] >> 12) & 3u) != 0;                        // dw0 Tile Mode: 0 = linear
	if (!rtva) return clearNopOnly(w, ctxid, bbva, psOff, primOff, "RT base 0");

	// clear colour: 4 raw float32 at the clear-value address (dw10 bit10 enable, dw12/13 address), else inline dw12-15
	// Apple writes the colour INTO the clear-value buffer from the GPU, in this batch, just before the clear: MI_ATOMIC
	// (op 0x2f) with Inline Data, ATOMIC_MOVE8 (0x24; QWORD = Operand1 dw3 | dw5<<32) or MOVE4 (0x04; dw3) -- so at
	// submit time the buffer still holds the PREVIOUS frame's colour (zeros on the first frame). Take those inline
	// operands; memory is only the fallback. Resolve Type FAST_CLEAR_0 (dw6[7:6] == 2) means colour 0.
	uint32_t raw[4] = {s[12], s[13], s[14], s[15]};
	bool viaAddr = (s[10] & 0x400u) != 0;
	const char *src = "inline";
	if (((rd32(b, psOff + 24) >> 6) & 3u) == 2u) {
		raw[0] = raw[1] = raw[2] = raw[3] = 0;
		src = "fastclear0";
	} else if (viaAddr) {
		uint64_t cva = ((static_cast<uint64_t>(s[13] & 0xffffu) << 32) | s[12]) & ~0x3fULL;
		for (uint32_t c = 0; c < 4; c++) {
			bool oc = false;
			raw[c] = rdVA(w, cva + c * 4, oc);
			if (!oc) return clearNopOnly(w, ctxid, bbva, psOff, primOff, "clear-value address unreadable");
		}
		src = "mem";
		for (uint32_t o = gBatchOff; o + 24 <= primOff && o < gBatchEnd; o += 4) {
			uint32_t h = rd32(b, o);
			if ((h >> 23) != 0x2fu || !(h & (1u << 18))) continue;          // MI_ATOMIC with Inline Data
			uint32_t op = (h >> 8) & 0xffu;
			uint64_t va = (static_cast<uint64_t>(rd32(b, o + 8) & 0xffffu) << 32) | rd32(b, o + 4);
			if (va < cva || va >= cva + 16 || (va & 3)) continue;
			uint32_t idx = static_cast<uint32_t>(va - cva) / 4;
			if (op == 0x24u && idx <= 2) { raw[idx] = rd32(b, o + 12); raw[idx + 1] = rd32(b, o + 20); src = "batch"; }
			else if (op == 0x04u) { raw[idx] = rd32(b, o + 12); src = "batch"; }
		}
	}
	uint32_t r = f32ToUnorm8(raw[0]), g = f32ToUnorm8(raw[1]), bl = f32ToUnorm8(raw[2]), a = f32ToUnorm8(raw[3]);
	uint32_t px = 0;
	uint64_t q = 0;                                               // the 8-byte fill pattern
	bool known = true;
	if (fmt == 0xc7u || fmt == 0xc8u) px = r | (g << 8) | (bl << 16) | (a << 24);        // R8G8B8A8_UNORM(_SRGB)
	else if (fmt == 0xc0u || fmt == 0xc1u) px = bl | (g << 8) | (r << 16) | (a << 24);   // B8G8R8A8_UNORM(_SRGB)
	else if (fmt == 0x140u) px = r * 0x01010101u;                                      // R8_UNORM: 1 byte/pixel
	else if (fmt == 0x84u) {                                                           // R16G16B16A16_FLOAT
		q = static_cast<uint64_t>(f32ToF16(raw[0])) | (static_cast<uint64_t>(f32ToF16(raw[1])) << 16) |
			(static_cast<uint64_t>(f32ToF16(raw[2])) << 32) | (static_cast<uint64_t>(f32ToF16(raw[3])) << 48);
		px = static_cast<uint32_t>(q);
	} else known = false;
	if (known && fmt != 0x84u) q = (static_cast<uint64_t>(px) << 32) | px;

	// fill the RT backing pages with the packed pixel (pitch x height, rows padded to a 32-row tile when tiled)
	uint32_t npg = 0, filled = 0;
	if (known) {
		uint64_t rows = tiled ? ((rth + 31u) & ~31u) : rth;
		uint64_t size = static_cast<uint64_t>(pitch) * rows;
		npg = static_cast<uint32_t>((size + 0xfffu) >> 12);
		if (npg > 16384) npg = 16384;                             // 64 MiB sanity cap (a 4K RGBA8 target is ~32 MiB)
		for (uint32_t pg = 0; pg < npg; pg++) {
			uint64_t pa = xlateVA(w.mmio, w.pml4, w.scratchFrame, (rtva & ~0xfffULL) + pg * 0x1000) & ~0xfffULL;
			if (!physSane(pa)) continue;
			for (uint32_t o = 0; o < 0x1000; o += 8) ml_phys_write_double_64(pa + o, q);
			flush_dcache64(pa, 0x1000, 1);
			filled++;
		}
	}

	// NOP the clear draw's 3DPRIMITIVE so its empty PS cannot touch the RT
	uint32_t ln = (rd32(b, primOff) & 0xff) + 2;
	bool primOk = true;
	for (uint32_t i = 0; i < ln; i++) primOk &= batchPoke(w, bbva, primOff + i * 4, 0);

	bool rbok = false;
	uint32_t rb = rdVA(w, rtva, rbok);
	gClearFixDone++;
	if (logPatch(gClearFixDone)) trail("CLEARFIX #%u ctx=%x bb=%llx RT=%llx %ux%u fmt=%x colour(%s)=%08x %08x %08x %08x px=%08x%s", gClearFixDone, ctxid,
		  bbva, rtva, rtw, rth, fmt, src, raw[0], raw[1], raw[2], raw[3], px,
		  known ? "" : " UNSUPPORTED-FORMAT(no fill)");
	if (logPatch(gClearFixDone)) trail("CLEARFIX #%u filled=%u/%u prim@+%x nop=%d | rt[0] readback=%08x(%d want %08x)", gClearFixDone, filled, npg,
		  primOff, primOk, rbok ? rb : 0xffffffffu, rbok, px);
}

// Every fast clear (3DSTATE_PS dw6 bit8 in the staged copy) of THIS batch, from its own start: batches are staged
// from their page base, and Metal packs several submissions into one page -- taking the first match in the page
// handled only the page's first submission (fwtest --rt-dep: the later clears ran, round 2 hung).
void clearFix(const RcsWalk &w, uint32_t ctxid, uint64_t bbva) {
	if (gUrbScope && ctxid != gUrbScope) return;
	uint8_t *b = gWalkBuf + 0x2000;
	const uint32_t blockLen = kWalkBatchPg * 0x1000;
	for (uint32_t o = gBatchOff; o + 48 <= blockLen && o < gBatchEnd; o += 4)
		if (rd32(b, o) == 0x7820000au && (rd32(b, o + 24) & 0x100u)) clearOne(w, ctxid, bbva, o);
}

// A batch the fixers could not stage (readBatch: its first page did not resolve through the context's PPGTT -- e.g.
// to Apple's dummy page at the stolen-memory base, which physSane refuses) went to the GPU with NO fixes and, until
// now, no trace: Vision's compute batch at 40004000 hung on a MEDIA_OBJECT_WALKER the kext never saw. Log it with the
// MI_BATCH_BUFFER_START dw0 (bit 8: 1 = PPGTT, 0 = GGTT) and both translations, and dump it READ-ONLY through the GGTT
// (what an ASI=GGTT start fetches) to skipbatch*.bin for offline decode. Nothing is patched there. Capped.
uint32_t gSkipLogged = 0;
// FIXQ (debug.irisxe_fixqcap, default 0 = off): one trail line per submitted context the fixers look at -- rcsFetch
// result, PML4, ring head/tail, and every batch queued (+ readBatch ok). Vision's hung batch (40004000) produced no
// fixer line, no MEDIAWALKER and no BATCHSKIP, so it was never queued: this says whether rcsFetch failed for that
// context or its ring window held no MI_BATCH_BUFFER_START to it.
uint32_t gFixQCap = 0, gFixQLogged = 0;
SYSCTL_UINT(_debug, OID_AUTO, irisxe_fixqcap, CTLFLAG_RW | CTLFLAG_ANYBODY, &gFixQCap, 0, "IrisXe: FIXQ line cap");
void skippedBatch(const RcsWalk &w, uint32_t ctxid, uint64_t bb, uint32_t bbs0) {
	if (gSkipLogged >= 16) return;
	uint32_t n = gSkipLogged++;
	uint64_t pp = ppgttTranslate(w.pml4, bb), gg = ggttTranslate(w.mmio, bb, nullptr);
	trail("BATCHSKIP #%u ctx=%x bb=%llx MI_BB_START dw0=%08x (%s) ppgtt=%llx ggtt=%llx scratch=%llx -- NOT fixed", n, ctxid,
		  bb, bbs0, bbs0 == ~0U ? "chained" : (bbs0 & 0x100) ? "PPGTT" : "GGTT", pp, gg, w.scratchFrame);
	if (!physSane(gg)) return;
	memset(gWalkBuf + 0x2000, 0, kWalkBatchPg * 0x1000);
	for (uint32_t pg = 0; pg < kWalkBatchPg; pg++) {
		uint64_t pa = ggttTranslate(w.mmio, (bb & ~0xfffULL) + pg * 0x1000, nullptr);
		if (physSane(pa)) physReadPage(pa, gWalkBuf + 0x2000 + pg * 0x1000);
	}
	char p[96];
	snprintf(p, sizeof(p), "/private/var/log/IrisXeAccel.skipbatch%u_%x_%llx.bin", n, ctxid, bb);
	writeRaw(p, gWalkBuf, sizeof(gWalkBuf));
	trail("BATCHSKIP #%u ggtt view -> %s", n, p);
}

// irisxe-fixps=1 entry, from wrapSubmitExecList under gDumpBusy (owns gWalkBuf), render engine only, before the
// original submit runs. For BOTH pending-port elements: resolve the context, enumerate EVERY MI_BATCH_BUFFER_START in
// its ring window plus the batches those chain to, and patch the internal PS in each. rcsFetch leaves the ring page
// at gWalkBuf+0x1000, which we scan for the top-level batch VAs before reusing +0x2000 for each batch's pages.
void fixInternalPs(void *cs, uint32_t idx) {
	for (uint32_t el = 0; el < 2; el++) {
		uint8_t *item = slotItem(cs, 1 - idx, el);
		uint8_t *ctx = item ? rdp(item, 0) : nullptr;
		if (!ctx) continue;
		void *smb = rdp(ctx, 0x98);
		uint8_t *img = smb && addrGetVA ? reinterpret_cast<uint8_t *>(reinterpret_cast<void *(*)(void *)>(addrGetVA)(smb)) : nullptr;
		RcsWalk w;
		uint32_t ctxid = rd32(ctx, 0x7c) & 0xffff;
		wdStep(0, "rcsFetch", ctxid);
		if (!img || !rcsFetch(img, w)) {
			static uint32_t nFail = 0;   // always logged (first 50): this context's batches go out UNFIXED
			if (++nFail <= 50 || gFixQLogged < gFixQCap) {
				gFixQLogged++;
				trail("FIXQ ctx=%x el=%u rcsFetch FAILED img=%p lo=%x(%u) hi=%x(%u) pml4=%llx", ctxid, el, img, w.lo, w.haveLo,
					  w.hi, w.haveHi, w.pml4);
			}
			continue;
		}

		// seed the queue with every MI_BATCH_BUFFER_START in the live ring window [head,tail)
		uint64_t q[16];
		uint32_t nq = 0, qs0[16];   // qs0: the ring MI_BATCH_BUFFER_START dw0 of each seeded batch (for BATCHSKIP)
		uint8_t *ring = gWalkBuf + 0x1000;
		uint32_t lim = (w.tail > w.head && w.tail <= 0x1000) ? w.tail : 0x1000;
		for (uint32_t o = w.head & ~3U; o + 12 <= lim && nq < arrsize(q); o += 4) {
			uint32_t dw = rd32(ring, o);
			if ((dw >> 29) != 0 || ((dw >> 23) & 0x3f) != 0x31) continue;
			uint64_t t = (static_cast<uint64_t>(rd32(ring, o + 8)) << 32) | (rd32(ring, o + 4) & ~3U);
			bool dup = false;
			for (uint32_t i = 0; i < nq; i++) dup |= q[i] == t;
			if (t && !dup) { qs0[nq] = dw; q[nq++] = t; }
		}
		for (uint32_t i = nq; i < arrsize(qs0); i++) qs0[i] = ~0U;   // chained batches appended by fixKernels
		if (gFixQLogged < gFixQCap) {
			gFixQLogged++;
			trail("FIXQ ctx=%x el=%u ring=%llx phys=%llx head=%x tail=%x (win %x) pml4=%llx nq=%u q0=%llx(%08x) q1=%llx q2=%llx",
				  ctxid, el, w.ringva, w.ringphys, w.ringHead, w.ringTail, w.tail, w.pml4, nq, nq ? q[0] : 0, nq ? qs0[0] : 0,
				  nq > 1 ? q[1] : 0, nq > 2 ? q[2] : 0);
		}

		// big-submit failpoint (Vision's network = one submit with ~15 batches): kill, and with failskip blank them all
		if (gFailBigQ && nq >= gFailBigQ && OSCompareAndSwap(0, 1, &gFailKill))
			trail("FAILPOINT big submit ctx=%x nq=%u (>= %u): flusher will SIGKILL pid %d%s", ctxid, nq, gFailBigQ, gFailPid,
				  gFailSkip ? ", batches SKIPPED" : "");

		// process the queue; fixKernels may append chained batches (bounded by arrsize(q))
		for (uint32_t i = 0; i < nq; i++) {
			if (gFailSkip && gFailKill) {   // submit failpoint reached with skip mode: this batch never runs
				bool ok = batchPoke(w, q[i], 0, 0x05000000u);   // MI_BATCH_BUFFER_END at its first dword
				trail("FAILSKIP ctx=%x bb=%llx -> MI_BATCH_BUFFER_END %s", ctxid, q[i], ok ? "ok" : "POKE FAILED");
				continue;
			}
			TB("readBatch");
			if (!readBatch(w, q[i])) { skippedBatch(w, ctxid, q[i], qs0[i]); continue; }
			TB("fixKernels");
			fixKernels(w, ctxid, q[i], q, &nq, arrsize(q));
			TB("faultProbe");
			faultProbe(w, ctxid, q[i]);     // Step 3 (b): which resource VAs of this batch don't map on Gen12
			// readBatch staged from the PAGE base of q[i], so staged offsets are page-relative: the batch pokers must
			// address from the page base too, or a batch starting mid-page (40e7e0a0) is patched 0xa0 too far.
			const uint64_t pg = q[i] & ~0xfffULL;
			gRelocNext = 0;                                // relocated-block cursor is per batch
			gBatchOff = static_cast<uint32_t>(q[i] & 0xfffULL) & ~3u;   // the fixers below scan this batch only
			gBatchEnd = kWalkBatchPg * 0x1000;
			for (uint32_t o = gBatchOff; o + 4 <= kWalkBatchPg * 0x1000; o += 4)
				if (rd32(gWalkBuf + 0x2000, o) == 0x05000000u) { gBatchEnd = o + 4; break; }
			TB("btScan");
			btScan(w, ctxid, q[i]);                        // Apple's binding tables/samplers, before any fixer edits
			TB("mediaBlock");
			if (gMediaBlock) mediaBlock(w, ctxid, pg);     // VA driver's untranslated Gen11 media kernels: never dispatch
			TB("skipFirstPrim");
			if (gSkipClear) skipFirstPrim(w, ctxid, pg);   // Step 3 (c2): NOP the clear primitive to isolate it
			TB("pcStripStall");
			if (gPcTest) pcStripStall(w, ctxid, pg);       // Step 3 (c2): strip PIPE_CONTROL stall bits
			TB("l3fix");
			if (gL3Fix) l3fix(w, ctxid, pg);               // Step 3 ROOT FIX: L3CNTLREG 0x7034 -> L3ALLOC 0xB134
			TB("urbFix");
			if (gUrbFix) urbFix(w, ctxid, pg);             // Step 3: legacy URB block -> all four Gen12 URB_ALLOC_*
			                                               // (AFTER l3fix: the clear form moves l3fix's LRI)
			TB("depthStallFix");
			if (gDsFix) depthStallFix(w, ctxid, pg);       // Step 3 render FIX: TGL Wa_1409600907 depth-flush Depth Stall
			TB("stencilBufferFix");
			if (gStencilFix) stencilBufferFix(w, ctxid, pg);   // Gen11 5-dw 3DSTATE_STENCIL_BUFFER -> Gen12 8-dw (relocated)
			TB("depthBufferFix");
			if (gDepthFix) depthBufferFix(w, ctxid, pg);   // Step 3 render FIX: Gen11-layout 3DSTATE_DEPTH_BUFFER -> Gen12
			TB("clearFix");
			if (gClearFix) clearFix(w, ctxid, pg);         // Step 3 render FIX: CPU-side clear (BEFORE ccsFix: reads clear addr)
			TB("ccsFix");
			if (gCcsFix) ccsFix(w, ctxid, pg);
			TB("ccsComputeFix");
			if (gCcsFix) ccsComputeFix(w, ctxid, pg);
			TB("mipWidenFix");
			if (gMipWiden) mipWidenFix(w, ctxid, pg);      // narrow-texture generateMipmaps: RT view -> full pitch      // the same for GPGPU walkers' bound surfaces (+ RSS log)             // Step 3 render FIX: disable Gen11-style RT CCS (needs Gen12 AUX-TT)
			if (gMocs && !gMocsDone) programMocs(gMocs);   // irisxe-mocs: Apple's MOCS/L3CC tables -> Gen12 GLOBAL_MOCS
			TB("hdcFlushFix");
			if (gHdcFix || gPcExp || gPcOr1 || gPcOr0 || gLriReg || gSrmReg) hdcFlushFix(w, ctxid, pg);       // Gen12 HDC flush + GPGPU TC-invalidate stall (LAST: edits PC headers)
			TB("dumpFixBatch");
			dumpFixBatch(w, ctxid, q[i]);   // capture batch+heap for offline decode (render batches only, capped)
		}
	}
}

// Step 1: capture one LRC + raw-context dump and WRITE IT OUT synchronously (caller holds gDumpBusy; thread context).
// Uses element 0 of the PENDING port (1 - cs->[0x50]) -- the context about to run -- exactly like the submit record
// below. memcpy of CPU-mapped buffers (context image via getVirtualAddress; ctx is live), then writeRaw + two trail
// lines, all before the caller lets the original submit proceed -> on disk before the GPU runs the batch. kLrcCopy is
// the LRC size floor, so the memcpy never runs past the context image. Bumps gDumpDone on success.
void captureLrcDump(void *cs, uint32_t idx, uint32_t arg) {
	uint8_t *item = slotItem(cs, 1 - idx, 0);
	uint8_t *ctx = item ? rdp(item, 0) : nullptr;
	if (!ctx) return;
	void *smb = rdp(ctx, 0x98);
	uint8_t *img = smb && addrGetVA ? reinterpret_cast<uint8_t *>(reinterpret_cast<void *(*)(void *)>(addrGetVA)(smb)) : nullptr;
	if (!img) return;
	uint32_t seq = gDumpDone;
	uint16_t eng = engOf(cs);
	uint32_t ctxid = rd32(ctx, 0x7c) & 0xffff, d0 = rd32(ctx, 0x89), d1 = rd32(ctx, 0x8d);
	uint32_t head = rd32(img, 0x1014), tail = rd32(img, 0x101c), start = rd32(img, 0x1024), ctl = rd32(img, 0x102c);
	memcpy(gDumpBuf, img, kLrcCopy);
	memcpy(gDumpBuf + kLrcCopy, ctx, kCtxCopy);
	char p[80];
	snprintf(p, sizeof(p), "/private/var/log/IrisXeAccel.lrc%u.bin", seq);
	writeRaw(p, gDumpBuf, kLrcCopy + kCtxCopy);
	trail("DUMP #%u eng=%x ctx=%x desc=%08x:%08x HEAD=%x TAIL=%x START=%x CTL=%x arg=%x", seq, eng, ctxid, d0, d1,
		  head, tail, start, ctl, arg);
	trail("DUMP #%u imgva=%llx ctxptr=%llx len=%u (lrc[0,%x) ctx[%x,%x)) synchronous -> %s", seq,
		  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(img)), static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx)),
		  kLrcCopy + kCtxCopy, kLrcCopy, kLrcCopy, kLrcCopy + kCtxCopy, p);
	// Step 1c: on the render engine, follow this context's PPGTT from the LRC and dump the ring/batch pages it maps.
	if (eng == 0) walkRcs(img, seq, eng);
	gDumpDone++;
}

// Pure-logging hook on submitExecList(cs, arg): the PENDING port (1 - cs->[0x50]) is what gets written to the ELSQ.
// Records both elements' context ids (in the state fields), descriptors, element 0's image HEAD/TAIL and its stamp.
void wrapSubmitExecList(void *cs, uint32_t arg) {
	SInt32 nsub = OSIncrementAtomic(&gCntSub) + 1;
	if (gFailEngine != 0xff) nsub = engOf(cs) == gFailEngine ? OSIncrementAtomic(&gEngSub) + 1 : 0;
	if (gFailSubmits && nsub >= static_cast<SInt32>(gFailSubmits) && OSCompareAndSwap(0, 1, &gFailKill))
		trail("FAILPOINT submit #%d (>= %u) eng=%x arg=%x: flusher will SIGKILL pid %d", nsub, gFailSubmits, engOf(cs), arg, gFailPid);
	// Step 1: synchronously capture+write the first gDumpIsa post-start submits (benign compute path), before the
	// original submit runs. gStarted keeps us off the boot/golden contexts and on the stable post-start path.
	// Step 2 (irisxe-fixps): then rewrite any known Gen11 internal PS in the render batch, in the same section (the
	// dump, if any, keeps the pre-patch bytes as evidence).
	WdScope wd(0, "submit");
	if (engOf(cs) == 0) gtActive();
	bool wantDump = gDumpIsa && gStarted && gDumpDone < gDumpIsa;
	bool wantFix = gFixPs && gStarted && engOf(cs) == 0;
	bool got = (wantDump || wantFix) && OSCompareAndSwap(0, 1, &gDumpBusy);
	if (!got && wantFix && gFixWaitUs) {
		// Another submit (other CPU, or the CSB interrupt path) is inside the fixers. Skipping used to send this render
		// submit to the GPU UNFIXED (raw Gen11 commands on Gen12) -- Vision's network chunk #213 ran that way right before
		// a delayed freeze (2026-10-31 03:24). Wait for the staging buffers instead; bounded, so a holder this interrupt
		// preempted on the same CPU only costs the wait and the old skip.
		uint64_t t0 = mach_absolute_time();
		wdStep(0, "busy-wait");
		for (uint32_t us = 0; us < gFixWaitUs && !got; us += 10) { IODelay(10); got = OSCompareAndSwap(0, 1, &gDumpBusy); }
		uint64_t ns = 0;
		absolutetime_to_nanoseconds(mach_absolute_time() - t0, &ns);
		if (got && ++gFixBusyWaited <= 50) trail("FIXQ busy-wait #%u arg=%x: got the staging buffers after %llu us", gFixBusyWaited, arg, ns / 1000);
	}
	if (got) {
		uint32_t idx = rd32(cs, 0x50);
		if (wantDump && gDumpDone < gDumpIsa && idx <= 1) { wdStep(0, "captureLrcDump"); captureLrcDump(cs, idx, arg); }
		if (wantFix && idx <= 1) fixInternalPs(cs, idx);
		gDumpBusy = 0;
	} else if (wantFix) {
		gFixBusySkip++;   // the staging buffers stayed taken: this render submit goes out unchecked
		if (gFixBusySkip <= 100) trail("FIXQ busy-skip #%u arg=%x -- render submit NOT checked (waited %u us)", gFixBusySkip, arg, gFixWaitUs);
	}
	SInt32 seq = 0;
	EvRec *r = evClaim(EvSubmit, cs, seq);
	if (r) {
		r->v[0] = arg;
		uint32_t idx = rd32(cs, 0x50);
		if (idx <= 1) {
			for (uint32_t el = 0; el < 2; el++) {
				uint8_t *item = slotItem(cs, 1 - idx, el);
				uint8_t *ctx = item ? rdp(item, 0) : nullptr;
				if (!ctx) continue;
				r->v[1 + el * 2] = rd32(ctx, 0x89);
				r->v[2 + el * 2] = rd32(ctx, 0x8d);
				if (el == 0) {
					void *smb = rdp(ctx, 0x98);
					uint8_t *img = smb && addrGetVA ? reinterpret_cast<uint8_t *>(reinterpret_cast<void *(*)(void *)>(addrGetVA)(smb)) : nullptr;
					r->v[5] = img ? rd32(img, 0x101c) : 0xffffffff;
					r->v[6] = img ? rd32(img, 0x1014) : 0xffffffff;
					r->v[7] = rd32(item, 0x10);
				}
			}
		}
		evCommit(r, seq);
	}
	wdStep(0, "apple-submitExecList");
	FunctionCast(wrapSubmitExecList, orgSubmitExecList)(cs, arg);
}

// Runs in INTERRUPT context. Apple's original panics if (dw1>>5)&0x7ff != ctx+0x7c. With the accel21 translation the
// id is the real one, so a mismatch now means our model is wrong: record it (never panic).
void wrapCsbValidate(void *execList, const uint32_t *entry) {
	uint32_t g0 = entry ? entry[0] : 0, g1 = entry ? entry[1] : 0;
	uint32_t expected = 0xffffffffu;
	uint8_t *item = execList ? rdp(execList, 0) : nullptr;
	uint8_t *ctx = item ? rdp(item, 0) : nullptr;
	if (ctx) expected = rd32(ctx, 0x7c);
	uint32_t id = (g1 >> 5) & 0x7ff;
	if (id != expected) { OSIncrementAtomic(&gCntValBad); ev(EvValidate, nullptr, g0, g1, expected, id); }
	if (!gCsbCapture)
		FunctionCast(wrapCsbValidate, orgCsbValidate)(execList, entry);
}

// Hook of the whole CSB reader (processContextStatusBuffer). Modes (irisxecsb, irisxecsb-boot before start returns):
// 4 = faithful loop above (accel21 default); 3 = accel20 rewrite-in-place + Apple's loop; 2 = per-slot synth (the
// accel10-20 boot path); 1 = swallow (log only). Every mode needs the HWSP; MMIO-mode CSB falls back to synth.
void wrapProcessCsb(void *cs, uint32_t arg) {
	WdScope wd(1, "csb");
	uint32_t mode = (!gStarted && gCsbBoot) ? gCsbBoot : gCsbCapture;
	if (!mode) { FunctionCast(wrapProcessCsb, orgProcessCsb)(cs, arg); return; }
	uint8_t *b = reinterpret_cast<uint8_t *>(cs);
	uint8_t *hwsp = b ? rdp(b, 0x68) : nullptr;
	if (!hwsp || mode == 1) return;
	bool hwspMode = true;
	if (uint8_t *cfg = rdp(b, 0x10)) hwspMode = (*reinterpret_cast<volatile uint8_t *>(cfg + 0x11c0) & 0x80) == 0;
	if (mode == 4 && hwspMode) { processCsbFaithful(cs, hwsp); return; }

	// accel20 2-way classify (promote -> idle->active, complete -> active->idle), kept for modes 2/3.
	auto classify = [](uint32_t dw0, uint32_t dw1, int &typ, uint32_t &id) -> bool {
		uint32_t toId = (dw0 >> 15) & 0x7ff, awayId = (dw1 >> 15) & 0x7ff;
		bool toValid = dw0 && toId != 0x7ff, awayValid = dw1 && awayId != 0x7ff;
		if (!toValid && !awayValid) return false;
		bool newq = dw0 & 1;
		if (!awayValid || newq) { typ = 0; id = toValid ? toId : awayId; }
		else                    { typ = 3; id = awayId; }
		return true;
	};
	uint8_t *e = hwsp + 0x40;
	if (mode == 3 && gStarted && hwspMode) {
		for (int i = 0; i < 6; i++) {
			uint32_t dw0 = rd32(e, i * 8), dw1 = rd32(e, i * 8 + 4);
			if (dw0 < 0x8000 && dw1 < 0x8000) continue;   // only fresh Gen12 records (ours are < 0x8000)
			int typ = 0; uint32_t id = 0;
			if (!classify(dw0, dw1, typ, id)) continue;
			*reinterpret_cast<volatile uint32_t *>(e + i * 8)     = 1u << typ;
			*reinterpret_cast<volatile uint32_t *>(e + i * 8 + 4) = id << 5;
		}
		FunctionCast(wrapProcessCsb, orgProcessCsb)(cs, arg);
		return;
	}
	// mode 2 (and mode 3 during boot): per changed slot, synth a Gen11 entry and dispatch via the guarded wrappers.
	// Afterwards Apple's read index is synced to the write pointer, so a later switch to the faithful loop (mode 4
	// post-start with irisxecsb-boot=2) starts after the entries handled here instead of replaying them.
	for (int i = 0; i < 6; i++) {
		uint32_t dw0 = rd32(e, i * 8), dw1 = rd32(e, i * 8 + 4);
		if (dw0 == gLastDw0[i] && dw1 == gLastDw1[i]) continue;   // unchanged -> already handled
		gLastDw0[i] = dw0; gLastDw1[i] = dw1;
		int typ = 0; uint32_t id = 0;
		if (!classify(dw0, dw1, typ, id)) continue;
		uint32_t synth[2] = { 1u << typ, id << 5 };
		ev(EvCsb, cs, dw0, dw1, static_cast<uint32_t>(typ), synth[0], synth[1], static_cast<uint32_t>(i), 0xff);
		if (typ == 0) callIdleActive(cs, synth);
		else if (typ == 3) wrapActiveToIdle(cs, synth);
		else               wrapElementSwitch(cs, synth);
	}
	uint32_t wp = rd32(hwsp, 0xbc);
	if (wp <= 5) *reinterpret_cast<volatile uint32_t *>(b + 0x1c04) = wp;
}

void routeSteps(KernelPatcher &patcher, size_t index, mach_vm_address_t address, size_t size);

void processICL(KernelPatcher &patcher, size_t index, mach_vm_address_t address, size_t size) {
	gGetGPUInfo = patcher.solveSymbol(index, symGetGPUInfo, address, size);
	patcher.clearError();
	if (gGetGPUInfo) {
		gPatchOK = true;
		for (auto &fp : gFuse) {
			auto at = reinterpret_cast<uint8_t *>(gGetGPUInfo) + fp.off;
			if (memcmp(at, fp.find, fp.len) != 0) {
				XLOG("getGPUInfo+0x%lx (%s): unexpected bytes %02x %02x %02x %02x %02x %02x %02x (other macOS build?)",
					 fp.off, fp.name, at[0], at[1], at[2], at[3], at[4], at[5], fp.len > 6 ? at[6] : 0);
				gPatchOK = false;
				continue;
			}
			KernelPatcher::LookupPatch patch {&kexts[KextICL], fp.find, fp.repl, fp.len, 1};
			patcher.applyLookupPatch(&patch, reinterpret_cast<uint8_t *>(gGetGPUInfo), 0x100);
			if (patcher.getError() != KernelPatcher::Error::NoError) {
				XLOG("getGPUInfo %s lookup patch failed %d", fp.name, patcher.getError());
				patcher.clearError();
			}
			bool ok = memcmp(at, fp.repl, fp.len) == 0;
			XLOG("getGPUInfo patch %s: %d", fp.name, ok);
			gPatchOK = gPatchOK && ok;
		}
	} else {
		XLOG("getGPUInfo not found");
		gPatchOK = false;
	}
	XLOG("getGPUInfo all patches applied: %d", gPatchOK);

	KernelPatcher::RouteRequest req(symStart, wrapStart, orgStart);
	if (!patcher.routeMultiple(index, &req, 1, address, size)) {
		// Without the start wrapper nothing guards the known panic: make sure the patch is the only path left.
		XLOG("routing IntelAccelerator::start failed %d", patcher.getError());
		patcher.clearError();
		return;
	}
	XLOG("IntelAccelerator::start routed");
	if (gStage > 0) {
		routeSteps(patcher, index, address, size);
		// Hook processContextStatusBuffer + validate, and ROUTE the two slot-dereferencing handlers through guarded
		// wrappers so Apple's own loop (mode 3) and our synth (mode 2) are both crash-safe. idle->active is only
		// resolved (always safe, called directly for synth).
		KernelPatcher::RouteRequest creqs[] {
			{symCsbValidate, wrapCsbValidate, orgCsbValidate},
			{symProcessCsb, wrapProcessCsb, orgProcessCsb},
			{"__ZN26IGHardwareCommandStreamer523csbProcessElementSwitchEPK28SGfxContextStatusBufferEntry", wrapElementSwitch, orgElementSwitch},
			{"__ZN26IGHardwareCommandStreamer522csbProcessActiveToIdleEPK28SGfxContextStatusBufferEntry", wrapActiveToIdle, orgActiveToIdle},
			{symUpdateRingTail, wrapUpdateRingTail, orgUpdateRingTail},
		};
		if (!patcher.routeMultiple(index, creqs, address, size)) {
			XLOG("routing CSB hooks failed %d", patcher.getError());
			patcher.clearError();
		} else XLOG("CSB hooks routed (capture %u): validate + processCsb + elementSwitch + activeToIdle", gCsbCapture);
		addrIdleActive = patcher.solveSymbol(index, "__ZN26IGHardwareCommandStreamer522csbProcessIdleToActiveEPK28SGfxContextStatusBufferEntry", address, size); patcher.clearError();
		addrGetVA = patcher.solveSymbol(index, symGetVA, address, size); patcher.clearError();
		addrPmStub = patcher.solveSymbol(index, "__ZL9_pmNotifyjjPyPj", address, size); patcher.clearError();
		// accel21 additions, routed separately so a failure here can never take the CSB hooks above down with it.
		// wrapPreempted falls back to idle->active while orgPreempted is 0.
		KernelPatcher::RouteRequest xreqs[] {
			{"__ZN26IGHardwareCommandStreamer519csbProcessPreemptedEPK28SGfxContextStatusBufferEntry", wrapPreempted, orgPreempted},
			{"__ZN26IGHardwareCommandStreamer514submitExecListEj", wrapSubmitExecList, orgSubmitExecList},
		};
		if (!patcher.routeMultiple(index, xreqs, address, size)) {
			XLOG("routing preempted/submitExecList failed %d", patcher.getError());
			patcher.clearError();
		}
		KernelPatcher::RouteRequest areqs[] {   // aperture trace: separate, a failure only loses the trace
			{"__ZN15IGAccelResource13addToApertureEv", wrapAddToAperture, orgAddToAperture},
			{"__ZN15IGAccelResource18removeFromApertureEv", wrapRemoveFromAperture, orgRemoveFromAperture},
			{"__ZN15IGAccelResource27getApertureMemoryDescriptorEPy", wrapGetApertureMD, orgGetApertureMD},
			{"__ZN16IGFenceAllocator8allocateERK14IGAddressRangem19GFX3DSTATE_TILEMODE", wrapFenceAlloc, orgFenceAlloc},
			{"__ZN18IGStolenMemoryPool8allocateEm", wrapStolenAlloc, orgStolenAlloc},
		};
		KernelPatcher::RouteRequest bgreqs[] {
			{gBg[0].sym, wrapBg<0>, gBg[0].org}, {gBg[1].sym, wrapBg<1>, gBg[1].org}, {gBg[2].sym, wrapBg<2>, gBg[2].org},
			{gBg[3].sym, wrapBg<3>, gBg[3].org}, {gBg[4].sym, wrapBg<4>, gBg[4].org}, {gBg[5].sym, wrapBg<5>, gBg[5].org},
			{gBg[6].sym, wrapBg<6>, gBg[6].org},
		};
		static_assert(arrsize(bgreqs) == arrsize(gBg), "every background hook needs a route");
		if (!patcher.routeMultiple(index, bgreqs, address, size)) {
			XLOG("routing background hooks failed %d", patcher.getError());
			patcher.clearError();
		}
		if (!patcher.routeMultiple(index, areqs, address, size)) {
			XLOG("routing aperture hooks failed %d", patcher.getError());
			patcher.clearError();
		}
		XLOG("CSB handlers: idle->act %d preempt(org) %d elemSw(org) %d act->idle(org) %d submit(org) %d tracetail(ringtail %d getVA %d)=%u",
			 addrIdleActive != 0, orgPreempted != 0, orgElementSwitch != 0, orgActiveToIdle != 0, orgSubmitExecList != 0,
			 orgUpdateRingTail != 0, addrGetVA != 0, gTraceTail);
	}
}

void routeSteps(KernelPatcher &patcher, size_t index, mach_vm_address_t address, size_t size) {
	KernelPatcher::RouteRequest reqs[] {
		{gSteps[0].sym, wrapA1<0>, gSteps[0].org},
		{gSteps[1].sym, wrapA5<1>, gSteps[1].org},
		{gSteps[2].sym, wrapA2<2>, gSteps[2].org},
		{gSteps[3].sym, wrapA1<3>, gSteps[3].org},
		{gSteps[4].sym, wrapA1<4>, gSteps[4].org},
		{gSteps[5].sym, wrapA1<5>, gSteps[5].org},
		{gSteps[6].sym, wrapA2<6>, gSteps[6].org},
		{gSteps[7].sym, wrapA1<7>, gSteps[7].org},
		{gSteps[8].sym, wrapA1<8>, gSteps[8].org},
		{gSteps[9].sym, wrapA1<9>, gSteps[9].org},
		{gSteps[10].sym, wrapA1<10>, gSteps[10].org},
		{gSteps[11].sym, wrapA1<11>, gSteps[11].org},
		{gSteps[12].sym, wrapA1<12>, gSteps[12].org},
		{gSteps[13].sym, wrapA1<13>, gSteps[13].org},
	};
	static_assert(arrsize(reqs) == arrsize(gSteps), "every step needs a route");
	// Separate from the start route: a failure here only loses logging, never the start gate.
	if (!patcher.routeMultiple(index, reqs, address, size)) {
		XLOG("routing start steps failed %d (logging incomplete)", patcher.getError());
		patcher.clearError();
	}
	for (auto &st : gSteps) gRouted += st.org != 0;
	XLOG("start steps routed: %u of %lu", gRouted, arrsize(gSteps));
}

void processAccel2(KernelPatcher &patcher, size_t index, mach_vm_address_t address, size_t size) {
	KernelPatcher::RouteRequest reqs[] {
		{symNewUserClient, wrapNewUserClient, orgNewUserClient},
		{symFoundFramebuffer, wrapFoundFramebuffer, orgFoundFramebuffer},
	};
	if (!patcher.routeMultiple(index, reqs, address, size)) {
		XLOG("routing IOAcceleratorFamily2 hooks failed %d", patcher.getError());
		patcher.clearError();
	} else XLOG("IOAcceleratorFamily2 hooks routed: newUserClient + found_framebuffer (headless %u)", gHeadless);
	KernelPatcher::RouteRequest ucreqs[] {
		{gUc[0].sym, wrapUcExt<0>, gUc[0].org},
		{gUc[1].sym, wrapUcExt<1>, gUc[1].org},
		{gUc[2].sym, wrapUcExt<2>, gUc[2].org},
		{gUc[3].sym, wrapUcExt<3>, gUc[3].org},
		{gUc[4].sym, wrapUcExt<4>, gUc[4].org},
	};
	static_assert(arrsize(ucreqs) == arrsize(gUc), "every user-client class needs a route");
	KernelPatcher::RouteRequest lreq("__ZN16IOAccelResource211lock_vidmemEP4taskj", wrapLockVidmem, orgLockVidmem);
	if (!patcher.routeMultiple(index, &lreq, 1, address, size)) {
		XLOG("routing lock_vidmem failed %d", patcher.getError());
		patcher.clearError();
	}
	if (!patcher.routeMultiple(index, ucreqs, address, size)) {   // separate: a failure only loses the trace
		XLOG("routing user-client externalMethod hooks failed %d", patcher.getError());
		patcher.clearError();
	}
}

void pluginStart() {
	PE_parse_boot_argn("irisxeaccel", &gStage, sizeof(gStage));
	PE_parse_boot_argn("irisxeaccel-ss", &gSubSlices, sizeof(gSubSlices));
	PE_parse_boot_argn("irisxeaccel-delay", &gDelayMs, sizeof(gDelayMs));
	PE_parse_boot_argn("irisxecsb", &gCsbCapture, sizeof(gCsbCapture));
	PE_parse_boot_argn("irisxe-headless", &gHeadless, sizeof(gHeadless));
	if (gHeadless > 2) gHeadless = 1;
	PE_parse_boot_argn("irisxe-client", gClientName, sizeof(gClientName));
	gClientName[sizeof(gClientName) - 1] = '\0';
	PE_parse_boot_argn("irisxe-tracetail", &gTraceTail, sizeof(gTraceTail));
	PE_parse_boot_argn("irisxecsb-boot", &gCsbBoot, sizeof(gCsbBoot));
	PE_parse_boot_argn("irisxe-dumpisa", &gDumpIsa, sizeof(gDumpIsa));
	if (gDumpIsa > 32) gDumpIsa = 32;   // cap: each dump writes a ~8.5 KB file to /var/log
	PE_parse_boot_argn("irisxe-fixps", &gFixPs, sizeof(gFixPs));
	PE_parse_boot_argn("irisxe-gtmhz", &gGtMhz, sizeof(gGtMhz));
	PE_parse_boot_argn("irisxe-stallms", &gStallMs, sizeof(gStallMs));
	PE_parse_boot_argn("irisxe-mmiopoll", &gMmioPoll, sizeof(gMmioPoll));
	PE_parse_boot_argn("irisxe-uclog", &gUcLog, sizeof(gUcLog));
	PE_parse_boot_argn("irisxe-fixnullps", &gFixNullPs, sizeof(gFixNullPs));
	PE_parse_boot_argn("irisxe-skipclear", &gSkipClear, sizeof(gSkipClear));
	PE_parse_boot_argn("irisxe-pctest", &gPcTest, sizeof(gPcTest));
	PE_parse_boot_argn("irisxe-urbfix", &gUrbFix, sizeof(gUrbFix));
	PE_parse_boot_argn("irisxe-urbscope", &gUrbScope, sizeof(gUrbScope));   // ctxid to restrict urbfix to (0 = all); default 6
	PE_parse_boot_argn("irisxe-l3fix", &gL3Fix, sizeof(gL3Fix));
	PE_parse_boot_argn("irisxe-hdcfix", &gHdcFix, sizeof(gHdcFix));
	PE_parse_boot_argn("irisxe-pcexp", &gPcExp, sizeof(gPcExp));
	sysctl_register_oid(&sysctl__debug_irisxe_pcexp);
	sysctl_register_oid(&sysctl__debug_irisxe_gtmhz);
	sysctl_register_oid(&sysctl__debug_irisxe_stallms);
	sysctl_register_oid(&sysctl__debug_irisxe_mmiopoll);
	sysctl_register_oid(&sysctl__debug_irisxe_uclog);
	sysctl_register_oid(&sysctl__debug_irisxe_apercalls);
	sysctl_register_oid(&sysctl__debug_irisxe_stolenallocs);
	sysctl_register_oid(&sysctl__debug_irisxe_bgcalls);
	sysctl_register_oid(&sysctl__debug_irisxe_uccalls);
	sysctl_register_oid(&sysctl__debug_irisxe_gtskipped);
	sysctl_register_oid(&sysctl__debug_irisxe_gtidlemhz);
	sysctl_register_oid(&sysctl__debug_irisxe_gtholdms);
	sysctl_register_oid(&sysctl__debug_irisxe_gtcalls);
	sysctl_register_oid(&sysctl__debug_irisxe_gtidles);
	sysctl_register_oid(&sysctl__debug_irisxe_gtinstalled);
	sysctl_register_oid(&sysctl__debug_irisxe_csexp);
	sysctl_register_oid(&sysctl__debug_irisxe_pcor1);
	sysctl_register_oid(&sysctl__debug_irisxe_pcor0);
	sysctl_register_oid(&sysctl__debug_irisxe_lrireg);
	sysctl_register_oid(&sysctl__debug_irisxe_lrival);
	sysctl_register_oid(&sysctl__debug_irisxe_srmreg);
	sysctl_register_oid(&sysctl__debug_irisxe_srmlo);
	sysctl_register_oid(&sysctl__debug_irisxe_urbinplace);
	sysctl_register_oid(&sysctl__debug_irisxe_fixdumped);
	sysctl_register_oid(&sysctl__debug_irisxe_stolenhits);
	sysctl_register_oid(&sysctl__debug_irisxe_nonramhits);
	sysctl_register_oid(&sysctl__debug_irisxe_ramcheck);
	sysctl_register_oid(&sysctl__debug_irisxe_mipwiden);
	sysctl_register_oid(&sysctl__debug_irisxe_faultprobed);
	sysctl_register_oid(&sysctl__debug_irisxe_btscancap);
	sysctl_register_oid(&sysctl__debug_irisxe_fixqcap);
	sysctl_register_oid(&sysctl__debug_irisxe_redump);
	sysctl_register_oid(&sysctl__debug_irisxe_stencilfix);
	sysctl_register_oid(&sysctl__debug_irisxe_tracebatch);
	sysctl_register_oid(&sysctl__debug_irisxe_watchdogms);
	sysctl_register_oid(&sysctl__debug_irisxe_refuseva);
	sysctl_register_oid(&sysctl__debug_irisxe_failclients);
	sysctl_register_oid(&sysctl__debug_irisxe_failsubmits);
	sysctl_register_oid(&sysctl__debug_irisxe_failfired);
	sysctl_register_oid(&sysctl__debug_irisxe_failstate);
	sysctl_register_oid(&sysctl__debug_irisxe_failskip);
	sysctl_register_oid(&sysctl__debug_irisxe_failengine);
	sysctl_register_oid(&sysctl__debug_irisxe_failbigq);
	sysctl_register_oid(&sysctl__debug_irisxe_fixwaitus);
	sysctl_register_oid(&sysctl__debug_irisxe_fixbusyskip);
	sysctl_register_oid(&sysctl__debug_irisxe_fixbusywaited);
	sysctl_register_oid(&sysctl__debug_irisxe_engsubmits);
	sysctl_register_oid(&sysctl__debug_irisxe_allowed);
	sysctl_register_oid(&sysctl__debug_irisxe_submits);
	sysctl_register_oid(&sysctl__debug_irisxe_refusedva);
	sysctl_register_oid(&sysctl__debug_irisxe_stencilnull);
	sysctl_register_oid(&sysctl__debug_irisxe_shadowstencil);
	sysctl_register_oid(&sysctl__debug_irisxe_mediablock);
	sysctl_register_oid(&sysctl__debug_irisxe_mediablocked);
	sysctl_register_oid(&sysctl__debug_irisxe_btscanned);
	sysctl_register_oid(&sysctl__debug_irisxe_unkdumped);
	sysctl_register_oid(&sysctl__debug_irisxe_unkdumpcap);
	sysctl_register_oid(&sysctl__debug_irisxe_unklogged);
	sysctl_register_oid(&sysctl__debug_irisxe_unklogcap);
	sysctl_register_oid(&sysctl__debug_irisxe_faultprobecap);
	sysctl_register_oid(&sysctl__debug_irisxe_fixdumpcap);
	sysctl_register_oid(&sysctl__debug_irisxe_rssdump);
	sysctl_register_oid(&sysctl__debug_irisxe_rssdw);
	sysctl_register_oid(&sysctl__debug_irisxe_rssor);
	sysctl_register_oid(&sysctl__debug_irisxe_rssclr);
	sysctl_register_oid(&sysctl__debug_irisxe_rsslog);
	sysctl_register_oid(&sysctl__debug_irisxe_mmiord);
	sysctl_register_oid(&sysctl__debug_irisxe_mmiowr);
	sysctl_register_oid(&sysctl__debug_irisxe_mmioval);
	sysctl_register_oid(&sysctl__debug_irisxe_mocs);
	PE_parse_boot_argn("irisxe-mocs", &gMocs, sizeof(gMocs));
	sysctl_register_oid(&sysctl__debug_irisxe_srmhi);   // debug.irisxe_csexp, ccsComputeFix experiments   // debug.irisxe_pcexp, any user may write (experiments)   // Gen12: DC flush += HDC Pipeline Flush; GPGPU TC inval += CS stall
	PE_parse_boot_argn("irisxe-dsfix", &gDsFix, sizeof(gDsFix));   // TGL Wa_1409600907: depth-flush PIPE_CONTROL += Depth Stall
	PE_parse_boot_argn("irisxe-depthfix", &gDepthFix, sizeof(gDepthFix));   // Gen11 -> Gen12 3DSTATE_DEPTH_BUFFER repack
	PE_parse_boot_argn("irisxe-stencilfix", &gStencilFix, sizeof(gStencilFix));   // Gen11 -> Gen12 STENCIL_BUFFER
	PE_parse_boot_argn("irisxe-ccsfix", &gCcsFix, sizeof(gCcsFix)); // disable Gen11-style RT CCS compression (no Gen12 AUX-TT)
	PE_parse_boot_argn("irisxe-clearfix", &gClearFix, sizeof(gClearFix)); // CPU-side clear colour (fill RT, NOP the clear draw)
	if (gCsbCapture > 4) gCsbCapture = 4;
	if (gCsbBoot > 4) gCsbBoot = 0;
	if (gDelayMs > 10000) gDelayMs = 10000;
	if (gSubSlices != 1 && gSubSlices != 4 && gSubSlices != 6 && gSubSlices != 8) gSubSlices = 6;
	uint32_t mask = 0xffffffffu << gSubSlices;   // ICL-style subslice disable mask (~mask has gSubSlices bits set)
	gFuse[FuseDss].repl[1] = mask & 0xff; gFuse[FuseDss].repl[2] = (mask >> 8) & 0xff;
	gFuse[FuseDss].repl[3] = (mask >> 16) & 0xff; gFuse[FuseDss].repl[4] = mask >> 24;
	XLOG("loaded: stage %u, reporting %u subslices, step pause %u ms, headless %u", gStage, gSubSlices, gDelayMs, gHeadless);
	logStr("stage2 client gate (proc name)", gClientName, gStage);
	lilu.onKextLoadForce(kexts, arrsize(kexts),
		[](void *, KernelPatcher &patcher, size_t index, mach_vm_address_t address, size_t size) {
			if (index == kexts[KextICL].loadIndex) processICL(patcher, index, address, size);
			else if (index == kexts[KextAccel2].loadIndex) processAccel2(patcher, index, address, size);
		}, nullptr);
}

const char *bootargOff[] {"-irisxeacceloff"};
const char *bootargDebug[] {"-irisxeacceldbg"};
const char *bootargBeta[] {"-irisxeaccelbeta"};

} // namespace

PluginConfiguration ADDPR(config) {
	xStringify(PRODUCT_NAME),
	parseModuleVersion(xStringify(MODULE_VERSION)),
	LiluAPI::AllowNormal,
	bootargOff,
	arrsize(bootargOff),
	bootargDebug,
	arrsize(bootargDebug),
	bootargBeta,
	arrsize(bootargBeta),
	KernelVersion::Tahoe,
	KernelVersion::Tahoe,
	pluginStart
};

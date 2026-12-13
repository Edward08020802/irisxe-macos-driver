#!/usr/bin/env python3
# Decode an IrisXeAccel.lrc<seq>.bin dump (Step 1a) to locate, for the Step-1c PPGTT walker:
#   (1) the LRC register-state layout (anchored on the known ring HEAD/TAIL/START/CTL from the DUMP log line),
#   (2) the PPGTT root (PDP0..3 / PML4) physical base the GPU MMU is programmed with,
#   (3) RING_BUFFER_START (GPU VA) + RING_BUFFER_CONTROL (size),
#   (4) kernel-pointer-looking fields in the raw IGHardwareContext head (ring/resource-list object candidates).
# File layout (see IrisXeAccel.cpp stageLrcDump): [0x0000,0x2000) = context image (LRC); [0x2000,0x2200) = raw ctx.
# Usage: decode_lrc.py <file.lrc.bin> [--head HEX --tail HEX --start HEX --ctl HEX]  (the HEX anchors are optional but
# make the register-slot identification exact; take them from the matching `DUMP #n ... HEAD=.. TAIL=.. START=.. CTL=..`
# line in /var/log/IrisXeAccel.log).
import sys, struct

LRC = 0x2000
CTXOFF = 0x2000

# Intel RCS (render) MMIO register offsets that appear in the LRC register-state context (reg-address dwords).
REGNAME = {
    0x2244: "CTX_CONTROL", 0x2034: "RING_HEAD", 0x2030: "RING_TAIL", 0x2038: "RING_BUFFER_START",
    0x203c: "RING_BUFFER_CONTROL", 0x2168: "BB_HEAD_U", 0x2140: "BB_HEAD_L", 0x2110: "BB_STATE",
    0x211c: "SECOND_BB_HEAD_U", 0x2114: "SECOND_BB_HEAD_L", 0x2118: "SECOND_BB_STATE",
    0x21c0: "INDIRECT_CTX", 0x21c4: "INDIRECT_CTX_OFFSET", 0x2244: "CTX_CONTROL",
    # Page-directory pointers: legacy 4x2 (32-bit PPGTT) or PDP0 pair = PML4 for 48-bit full PPGTT (Gen8+).
    0x2270: "PDP0_LDW(PML4_LO)", 0x2274: "PDP0_UDW(PML4_HI)", 0x2278: "PDP1_LDW", 0x227c: "PDP1_UDW",
    0x2280: "PDP2_LDW", 0x2284: "PDP2_UDW", 0x2288: "PDP3_LDW", 0x228c: "PDP3_UDW",
}


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    anchors = {}
    args = sys.argv[1:]
    path = args[0]
    i = 1
    while i < len(args) - 1:
        if args[i] in ("--head", "--tail", "--start", "--ctl"):
            anchors[args[i][2:]] = int(args[i + 1], 16)
            i += 2
        else:
            i += 1
    data = open(path, "rb").read()
    print(f"# {path}: {len(data)} bytes (lrc 0x0..0x{LRC:x}, ctx 0x{CTXOFF:x}..0x{len(data):x})")

    # ---- 1. ring registers at the offsets the kext uses (anchor check) -------------------------------------------
    rr = {"HEAD": 0x1014, "TAIL": 0x101c, "START": 0x1024, "CTL": 0x102c}
    print("\n== ring regs at kext-known image offsets ==")
    for n, off in rr.items():
        v = u32(data, off)
        tag = ""
        if n.lower() in anchors:
            tag = " <- MATCHES DUMP anchor" if v == anchors[n.lower()] else f" != anchor {anchors[n.lower()]:#x} (!!)"
        print(f"  {n:6} @0x{off:04x} = 0x{v:08x}{tag}")

    # ---- 2. walk the register-state image as (reg-addr, value) LRI pairs ------------------------------------------
    # Gen8+ LRC regstate begins ~0x1000 with an MI_LOAD_REGISTER_IMM header (0x11xx_10xx); then addr/value dwords.
    # Build reg{addr:(image_off,value)} order-independently so the PDP/PML4 pair below reconstructs regardless of
    # whether the LRC stores each UDW:LDW ascending or descending (this engine's LRC stores them UDW-then-LDW).
    print("\n== register-state slots 0x1000..0x1300 (addr -> value) ==")
    reg = {}
    o = 0x1000
    end = 0x1300
    while o + 8 <= end:
        a = u32(data, o)
        v = u32(data, o + 4)
        # An LRI header has the top bits 0x11xxxxxx (MI_INSTR 0x08 << 23 | load_reg_imm). Print it and keep going.
        if (a >> 23) == 0x22 or (a & 0xff000000) == 0x11000000:
            print(f"  0x{o:04x}: [LRI header 0x{a:08x}]")
            o += 4
            continue
        nm = REGNAME.get(a, "")
        star = " *" if nm else ""
        print(f"  0x{o:04x}: reg 0x{a:04x} = 0x{v:08x}  {nm}{star}")
        if a:
            reg[a] = (o, v)
        o += 8

    # ---- 3. PDP/PML4 reconstruction (64-bit phys base from the UDW:LDW pairs) -------------------------------------
    # Legacy-48b PPGTT puts the single PML4 phys base in the PDP0 LDW/UDW pair; PDP1..3 stay zero. Look each LDW's
    # matching UDW up by register address (base+4), not by slot adjacency.
    print("\n== PPGTT root candidates (PDP/PML4 LDW+UDW pairs) ==")
    found = []
    for base in (0x2270, 0x2278, 0x2280, 0x2288):
        if base not in reg:
            continue
        lo_off, lo = reg[base]
        hi_off, hi = reg.get(base + 4, (None, 0))
        phys = (hi << 32) | lo
        found.append((base, phys))
        hoff = f"img 0x{hi_off:04x}" if hi_off is not None else "img ----"
        print(f"  {REGNAME.get(base, hex(base)):18} phys base = 0x{phys:012x}  "
              f"(lo 0x{lo:08x}@img 0x{lo_off:04x}  hi 0x{hi:08x}@{hoff})")
    live = [(b, p) for b, p in found if p]
    if not live:
        print("  (no non-zero PDP/PML4 pair found in 0x1000..0x1300 — widen the scan or check the anchor offsets)")
    elif len(live) == 1 and live[0][0] == 0x2270:
        print(f"  -> legacy-48b PPGTT: single PML4 root @ phys 0x{live[0][1]:012x} (walker entry point)")

    # ---- 4. raw IGHardwareContext head: flag kernel-pointer fields -------------------------------------------------
    ctxend = min(0x200, len(data) - CTXOFF)
    print(f"\n== raw ctx[0,0x{ctxend:x}): 8-byte slots, kernel pointers (0xffffff8...) flagged ==")
    o = 0
    while o + 8 <= ctxend:
        v = u64(data, CTXOFF + o)
        kp = (v >> 40) == 0xffffff or (v & 0xffff000000000000) == 0xffff000000000000
        if kp or v and o in (0x78, 0x88, 0x98, 0xa0):  # 0x7c/0x89/0x8d/0x98 are known fields; show their neighborhood
            print(f"  ctx+0x{o:03x} = 0x{v:016x}{'  <- kernel ptr' if kp else ''}")
        o += 8


if __name__ == "__main__":
    sys.exit(main() or 0)

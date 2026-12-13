#!/usr/bin/env python3
# Decode an IrisXeAccel.walk<seq>.bin dump (Step 1c) produced by walkRcs(). The kext followed one RCS context's
# legacy-48b PPGTT and stacked three 4 KiB phys pages it visited:
#   [0x0000,0x1000) = PML4 root page   (phys = pml4    from the WALK log line)
#   [0x1000,0x2000) = ring page        (phys = ringphys, the page holding RING_BUFFER_START; walk [head,tail) here)
#   [0x2000,0x6000) = batch (4 pages)  (from batchphys, the MI_BATCH_BUFFER_START target; 0s if none was found)
#   [0x6000,0xe000) = instruction heap (8 pages from Instruction Base; heap offset == InstructionBase+KSP; live ISA)
# This decoder: (1) confirms the top-level page walk (present PML4 entries), (2) decodes the live ring window as GPU
# commands and re-derives the batch GPU VA, (3) hexdumps the batch and flags STATE_BASE_ADDRESS / 3DSTATE_VS / 3DSTATE_PS
# (+ GPGPU interface) headers so the Instruction Base + KSP offsets for the 1c-C ISA read can be read off real bytes.
# Usage: decode_walk.py <file.walk.bin> [--head HEX --tail HEX --bbva HEX --pml4 HEX]  (anchors from the matching
#   `WALK #n ... pml4=.. head=.. tail=.. bbva=..` line in /var/log/IrisXeAccel.log; optional but make the decode exact).
import sys, struct

PML4, RING, BATCH, HEAP = 0x0000, 0x1000, 0x2000, 0x6000
BATCH_LEN, HEAP_LEN = 0x4000, 0x8000  # batch = 4 pages, instruction-heap window = 8 pages (from Instruction Base)
# KSP-bearing shader-stage opcodes (top-16 key) -> (label, KSP-lo dword index). KSP is a byte offset from
# Instruction Base (DW1 bits[31:6], 64-byte aligned); DW2 adds bits[47:32], ~always 0 in this 4 GiB-windowed PPGTT.
STAGE_KSP = {0x7810: ("VS", 1), 0x781b: ("HS", 1), 0x781d: ("DS", 1), 0x7811: ("GS", 1), 0x7820: ("PS", 1)}


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


# MI (type 0) opcodes seen on the render ring (opcode = bits[28:23]).
MI = {
    0x00: "MI_NOOP", 0x04: "MI_FLUSH", 0x05: "MI_ARB_CHECK", 0x08: "MI_ARB_ON_OFF", 0x0A: "MI_BATCH_BUFFER_END",
    0x0B: "MI_PREDICATE", 0x11: "MI_DISPLAY_FLIP", 0x14: "MI_LOAD_SCAN_LINES_INCL", 0x18: "MI_SET_CONTEXT",
    0x1A: "MI_SUSPEND_FLUSH", 0x1C: "MI_SEMAPHORE_WAIT", 0x20: "MI_STORE_DATA_IMM", 0x22: "MI_LOAD_REGISTER_IMM",
    0x24: "MI_STORE_REGISTER_MEM", 0x26: "MI_FLUSH_DW", 0x29: "MI_LOAD_REGISTER_MEM", 0x2E: "MI_BATCH_BUFFER_START_1",
    0x31: "MI_BATCH_BUFFER_START",
}

# Type-3 (3D / GPGPU) render commands by (pipeline[28:27], opcode[26:24], subopcode[23:16]) packed as the top 16 bits.
# KSP-bearing state packets are flagged so the batch scan surfaces them; lengths come from bits[7:0]+2 at runtime.
CMD3 = {
    0x6101: "STATE_BASE_ADDRESS",
    0x7800: "3DSTATE_PIPELINE_SELECT?", 0x7808: "3DSTATE_VF_STATISTICS",
    0x7810: "3DSTATE_VS *KSP", 0x7811: "3DSTATE_GS *KSP", 0x7812: "3DSTATE_CLIP",
    0x7813: "3DSTATE_SF", 0x7814: "3DSTATE_WM", 0x7815: "3DSTATE_CONSTANT_VS", 0x7816: "3DSTATE_CONSTANT_GS",
    0x7817: "3DSTATE_CONSTANT_PS", 0x781B: "3DSTATE_HS *KSP", 0x781C: "3DSTATE_TE", 0x781D: "3DSTATE_DS *KSP",
    0x7820: "3DSTATE_PS *KSP", 0x7821: "3DSTATE_SBE", 0x7822: "3DSTATE_PS_EXTRA", 0x782C: "3DSTATE_PS_BLEND",
    0x7900: "3DSTATE_DRAWING_RECTANGLE", 0x7a00: "PIPE_CONTROL",
    # GPGPU / compute kernel-pointer carriers:
    0x7005: "MEDIA_VFE_STATE", 0x7002: "MEDIA_INTERFACE_DESCRIPTOR_LOAD", 0x7007: "MEDIA_STATE_FLUSH",
    0x7020: "GPGPU_WALKER", 0x7021: "COMPUTE_WALKER", 0x7008: "GPGPU_CSR_BASE_ADDRESS",
}


def cmd_name(dw):
    typ = dw >> 29
    if typ == 0:
        op = (dw >> 23) & 0x3f
        return MI.get(op, f"MI_op{op:#04x}"), typ, op
    key = (dw >> 16) & 0xffff
    return CMD3.get(key, f"T{typ}_{key:#06x}"), typ, key


def cmd_len(dw):
    name, typ, _ = cmd_name(dw)
    if typ == 0:
        op = (dw >> 23) & 0x3f
        if op in (0x00, 0x0A):      # NOOP / BB_END are single-dword
            return 1
        if op in (0x31, 0x2E):      # BATCH_BUFFER_START: header + 64-bit addr
            return (dw & 0xff) + 2
        return (dw & 0x3f) + 2      # most MI encode length in bits[5:0]
    return (dw & 0xff) + 2          # type-2/3 encode length in bits[7:0]


def parse_anchors(argv):
    a = {}
    i = 2
    while i < len(argv) - 1:
        if argv[i] in ("--head", "--tail", "--bbva", "--pml4"):
            a[argv[i][2:]] = int(argv[i + 1], 16)
            i += 2
        else:
            i += 1
    return a


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    path = sys.argv[1]
    anc = parse_anchors(sys.argv)
    data = open(path, "rb").read()
    if len(data) < 0x3000:
        print(f"# WARNING: {path} is {len(data)} bytes, expected 0x3000")
    print(f"# {path}: {len(data)} bytes  [PML4 0x0..0x1000][ring 0x1000..0x2000][batch 0x2000..0x3000]")

    # ---- 1. PML4 root page: present entries (bit0) -> next-level phys frame (bits 47:12) --------------------------
    print("\n== PML4 root page: present entries ==")
    any_pml4 = False
    for i in range(512):
        e = u64(data, PML4 + i * 8)
        if e & 1:
            any_pml4 = True
            print(f"  [{i:3}] = 0x{e:016x}  -> next 0x{e & 0x0000fffffffff000:012x}")
    if not any_pml4:
        print("  (no present entries -- page walk root looks wrong, or the page read came back empty)")

    # ---- 2. ring window [head,tail): decode as GPU commands ------------------------------------------------------
    head = anc.get("head", 0)
    tail = anc.get("tail", 0x1000)
    if not (0 <= head < tail <= 0x1000):
        head, tail = 0, 0x100
    print(f"\n== ring commands [0x{head:x},0x{tail:x}) ==")
    o = head & ~3
    bbva = 0
    while o + 4 <= tail:
        dw = u32(data, RING + o)
        name, typ, key = cmd_name(dw)
        ln = cmd_len(dw)
        extra = ""
        if typ == 0 and ((dw >> 23) & 0x3f) in (0x31, 0x2E) and o + 12 <= 0x1000:
            lo, hi = u32(data, RING + o + 4), u32(data, RING + o + 8)
            bbva = (hi << 32) | (lo & ~3)
            extra = f"  -> batch GPU VA 0x{bbva:012x}"
        words = " ".join(f"{u32(data, RING + o + 4 * k):08x}" for k in range(min(ln, 6)) if o + 4 * (k + 1) <= 0x1000)
        print(f"  +0x{o:03x}: {dw:08x} [{ln}dw] {name}{extra}")
        if ln > 1:
            print(f"           {words}")
        o += ln * 4
    if "bbva" in anc and bbva:
        print(f"  (ring-derived bbva 0x{bbva:x} {'== ' if bbva == anc['bbva'] else '!= '}WALK anchor 0x{anc['bbva']:x})")

    # ---- 3. batch (all 4 pages): scan for STATE_BASE_ADDRESS + every shader stage's KSP ---------------------------
    blen = min(BATCH_LEN, max(0, len(data) - BATCH))
    print(f"\n== batch scan [0x{BATCH:x},0x{BATCH + blen:x}) (STATE_BASE_ADDRESS / 3DSTATE_*S / GPGPU) ==")
    o = 0
    hits = 0
    instrbase = 0
    ksps = {}  # label -> ksp byte offset from Instruction Base
    while o + 4 <= blen:
        dw = u32(data, BATCH + o)
        name, typ, key = cmd_name(dw)
        if typ in (2, 3) and key in CMD3:
            ln = cmd_len(dw)
            words = " ".join(f"{u32(data, BATCH + o + 4 * k):08x}" for k in range(min(ln, 12)) if o + 4 * (k + 1) <= blen)
            print(f"  +0x{o:04x}: {name} [{ln}dw]")
            print(f"           {words}")
            if key == 0x6101 and not instrbase and o + 12 * 4 <= blen:   # STATE_BASE_ADDRESS: DW10/11 = Instruction Base
                ilo, ihi = u32(data, BATCH + o + 10 * 4), u32(data, BATCH + o + 11 * 4)
                instrbase = ((ihi & 0xffff) << 32) | (ilo & ~0xfff)
                print(f"           -> Instruction Base Address = 0x{instrbase:012x}  (DW10 0x{ilo:08x} DW11 0x{ihi:08x})")
            if key in STAGE_KSP and o + 12 <= blen:
                label, kdw = STAGE_KSP[key]
                if label not in ksps:
                    klo, khi = u32(data, BATCH + o + 4 * kdw), u32(data, BATCH + o + 4 * (kdw + 1))
                    ksps[label] = ((khi & 0xffff) << 32) | (klo & ~0x3f)
                    print(f"           -> {label} KSP = 0x{ksps[label]:x} (offset from Instruction Base)")
            hits += 1
            o += max(ln, 1) * 4
            continue
        o += 4
    if not hits:
        print("  (no known state packets found -- batch may be empty/zero, or START pointed elsewhere; see hexdump)")
        for o in range(0, 0x200, 16):
            print(f"  +0x{o:04x}: " + " ".join(f"{u32(data, BATCH + o + 4 * k):08x}" for k in range(4)))

    # ---- 4. instruction-heap window [HEAP, HEAP+HEAP_LEN): the live shader ISA (heap offset == InstructionBase+KSP) --
    hlen = min(HEAP_LEN, max(0, len(data) - HEAP))
    if hlen >= 0x1000 and instrbase:
        print(f"\n== instruction heap [0x{HEAP:x},0x{HEAP + hlen:x}) = InstructionBase 0x{instrbase:x} .. +0x{hlen:x} ==")
        for label, ksp in sorted(ksps.items(), key=lambda kv: kv[1]):
            if ksp + 0x40 > hlen:
                print(f"  {label}: KSP 0x{ksp:x} is beyond the captured heap window -- widen kWalkHeapPg")
                continue
            start = HEAP + ksp
            nz = any(u32(data, start + k) for k in range(0, 0x40, 4))
            tag = "" if nz else "  (zero -- stage unused or KSP scratch)"
            print(f"  {label} @ heap +0x{ksp:x} (file 0x{start:x}){tag}")
            if nz:
                for k in range(0, 0x30, 16):
                    print(f"      +0x{k:02x}: " + " ".join(f"{u32(data, start + k + 4 * j):08x}" for j in range(4)))
        print("  -> disassemble a stage with:  "
              f"dd if=<walk.bin> bs=1 skip=$((0x{HEAP:x}+KSP)) count=4096 of=k.bin ; "
              "build/iga/IGAExe/iga64 k.bin -p=11 -d  (vs -p=12p1 to confirm it is Gen11)")
    elif not instrbase:
        print("\n== instruction heap: no Instruction Base parsed from batch (STATE_BASE_ADDRESS not found) ==")


if __name__ == "__main__":
    sys.exit(main() or 0)

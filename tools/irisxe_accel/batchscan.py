#!/usr/bin/env python3
# List the draw-relevant commands in a fixbatch dump (dumpFixBatch: batch pages at 0x2000..0x6000, staged from the
# batch's PAGE base, so offsets are page-relative and one page can hold several submissions).
# Usage: batchscan.py <IrisXeAccel.fixbatchN_ctx_bb.bin> [--all]   (--all also lists PIPE_CONTROLs)
import struct
import sys

NAMES = {0x7900: "DRAWING_RECT", 0x782a: "BT_PTRS_PS", 0x7821: "VP_SF_CLIP", 0x7823: "VP_CC", 0x7b00: "3DPRIMITIVE",
         0x6101: "SBA", 0x7820: "3DSTATE_PS", 0x780f: "SCISSOR_PTRS", 0x7a00: "PIPE_CONTROL", 0x7905: "DEPTH_BUF",
         0x7906: "STENCIL_BUF", 0x790e: "CLEAR_PARAMS", 0x7808: "VERTEX_BUFFERS", 0x782f: "SAMPLER_PTRS_PS",
         0x7824: "BLEND_PTRS", 0x7825: "DS_PTRS", 0x784d: "PS_BLEND", 0x784e: "WM_HZ_OP"}
b = open(sys.argv[1], 'rb').read()[0x2000:0x6000]
u = lambda o: struct.unpack_from('<I', b, o)[0]
o = 0
while o + 4 <= len(b):
    d = u(o)
    if d == 0x05000000:
        print(f"+{o:04x} BATCH_END")
        o += 4
        continue
    k = d >> 16
    if k in NAMES and (d >> 29) == 3:
        n = (d & 0xff) + 2
        if k != 0x7a00 or '--all' in sys.argv:
            dws = [u(o + 4 * i) for i in range(n) if o + 4 * i + 4 <= len(b)]
            print(f"+{o:04x} {NAMES[k]:15s} " + " ".join(f"{x:08x}" for x in dws[:12]))
        o += 4 * n
        continue
    o += 4

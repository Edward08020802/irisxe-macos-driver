#!/usr/bin/env python3
"""Extract Gen11 kernels from a libMTLIGCCompilerPlugin reply (written by build/airc/airc).

Usage:
  igcreply.py <reply> [<outdir>]   print the kernel table; with outdir write <outdir>/<stem>_<kind>.krn

Reply layout: {u32 1, u32 type (0 VS, 1 tess, 2 PS, 3 CS), u32 0x10, u32 total} followed by a serialized
AIR::SCompilerOutput<Stage> struct. Pointer fields hold offsets from the start of the serialized struct
(reply + 0x10); AppleIntelICLGraphicsMTLDriver's Deserialize<>() adds the base. Field offsets come from the
driver's deserialize_elements_base<> / deserialize_elements<> and -[MTLIGFunctionVariant extract*CompilerOutput]:
  common: pointers at 0x8, 0x14, 0x20, 0x2c, 0x4f61, 0x50d8, 0x50e0, 0x50ec[3], 0x5110[3], 0x5134, 0x52c6
  VS kernel: ptr 0x4f61, u32 size 0x4f69
  PS kernels: ptr 0x52f8[3] (SIMD8, SIMD16, SIMD32), u32 sizes 0x5310[3]
  CS: the SCompilerOutputComputeShader struct (its own kernel pointers stay 0 in plugin replies) is
      followed by an Intel OpenCL-style program binary ("INTC" magic, patch tokens; the same format as the
      MTL driver's built-in kernels), parsed with tools/oclbin.py -> "cs<simd>" per kernel.
"""
import os, re, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oclbin  # compute replies carry an Intel OpenCL-style program binary ("INTC" patch tokens)

STAGES = {0: "vs", 1: "tess", 2: "ps", 3: "cs"}


def kernels(path):
    d = open(path, "rb").read()
    ver, typ, off, total = struct.unpack_from("<4I", d, 0)
    if ver != 1 or off != 0x10:
        raise ValueError(f"{path}: unexpected reply header {ver} {typ} {off:#x}")
    b = d[off:]
    out = []
    if typ == 0:
        p, = struct.unpack_from("<Q", b, 0x4F61)
        n, = struct.unpack_from("<I", b, 0x4F69)
        if p and n:
            out.append(("vs", p, n))
    elif typ == 2:
        ps = struct.unpack_from("<3Q", b, 0x52F8)
        ns = struct.unpack_from("<3I", b, 0x5310)
        for simd, p, n in zip((8, 16, 32), ps, ns):
            if p and n:
                out.append((f"ps{simd}", p, n))
    elif typ == 3:
        found = []
        for m in re.finditer(re.escape(struct.pack("<I", oclbin.MAGIC)), b):
            prog = oclbin.parse_program(b, m.start())
            if prog:
                for k in prog["kernels"]:
                    found.append((f"cs{k['simd'] or ''}", k["isa"], m.start()))
        if not found:
            raise ValueError(f"{path}: compute reply without an INTC program")
        return "cs", [(kind, trim(isa), off) for kind, isa, off in found]
    else:
        raise ValueError(f"{path}: stage {STAGES.get(typ, typ)} not supported yet")
    for kind, p, n in out:
        if p + n > len(b):
            raise ValueError(f"{path}: {kind} kernel {p:#x}+{n:#x} past end {len(b):#x}")
    return STAGES.get(typ, str(typ)), [(k, trim(b[p:p + n]), p) for k, p, n in out]


def trim(code):
    """Drop the zero padding after the last instruction (kernels are padded to 64 bytes; an all-zero
    8-byte chunk can never be an instruction: opcode 0 is illegal)."""
    n = len(code)
    while n >= 8 and code[n - 8:n] == bytes(8):
        n -= 8
    return code[:n]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    stage, ks = kernels(sys.argv[1])
    stem = os.path.basename(sys.argv[1]).rsplit(".", 1)[0]
    for kind, code, p in ks:
        print(f"{stem}: {kind} at {p:#x}, {len(code)} bytes")
        if len(sys.argv) > 2:
            os.makedirs(sys.argv[2], exist_ok=True)
            open(os.path.join(sys.argv[2], f"{stem}_{kind}.krn"), "wb").write(code)


if __name__ == "__main__":
    main()

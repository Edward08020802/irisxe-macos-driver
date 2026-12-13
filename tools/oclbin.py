#!/usr/bin/env python3
"""Find and unpack Intel OpenCL program binaries ('CTNI' magic, IGC patch-token format).

Layout (packed, IGC executable_format/patch_list.h):
  SProgramBinaryHeader      Magic Version Device GPUPointerSizeInBytes NumberOfKernels SteppingId PatchListSize
  program patch list        PatchListSize bytes
  per kernel:
    SKernelBinaryHeaderCommon CheckSum ShaderHashCode(u64) KernelNameSize PatchListSize
                              KernelHeapSize GeneralStateHeapSize DynamicStateHeapSize SurfaceStateHeapSize KernelUnpaddedSize
    name, kernel heap (ISA), general/dynamic/surface state heaps, patch list

Usage: oclbin.py <binary> <outdir>    writes <outdir>/<prog>_<kernel>.krn (unpadded ISA) and index.tsv
"""
import os, re, struct, sys

MAGIC = 0x494E5443
PROG_HDR = struct.Struct("<7I")
KERN_HDR = struct.Struct("<IQIIIIIII")
PATCH_TOKEN_EXECUTION_ENVIRONMENT = 23


def parse_patch_list(buf):
    toks, o = [], 0
    while o + 8 <= len(buf):
        tok, size = struct.unpack_from("<II", buf, o)
        if size < 8:
            break
        toks.append((tok, buf[o:o + size]))
        o += size
    return toks


def simd_size(toks):
    # SPatchExecutionEnvironment: header(8) + RequiredWorkGroupSize[3] + CompiledSIMD32 + ... ; LargestCompiledSIMDSize at +36
    for tok, b in toks:
        if tok == PATCH_TOKEN_EXECUTION_ENVIRONMENT and len(b) >= 40:
            return struct.unpack_from("<I", b, 36)[0]
    return 0


def parse_program(data, off):
    magic, ver, dev, ptrsz, nk, step, plsz = PROG_HDR.unpack_from(data, off)
    if magic != MAGIC or nk > 4096 or ptrsz not in (4, 8):
        return None
    o = off + PROG_HDR.size + plsz
    kernels = []
    for _ in range(nk):
        if o + KERN_HDR.size > len(data):
            return None
        cks, h, namesz, kplsz, heap, gsh, dsh, ssh, unpadded = KERN_HDR.unpack_from(data, o)
        o += KERN_HDR.size
        name = data[o:o + namesz].split(b"\0")[0].decode("latin1", "replace")
        o += namesz
        isa = data[o:o + (unpadded or heap)]
        o += heap + gsh + dsh + ssh
        toks = parse_patch_list(data[o:o + kplsz])
        o += kplsz
        kernels.append(dict(name=name, isa=isa, heap=heap, ssh=ssh, simd=simd_size(toks), ntoks=len(toks)))
    return dict(off=off, version=ver, device=dev, stepping=step, kernels=kernels, end=o)


def main(path, outdir):
    data = open(path, "rb").read()
    os.makedirs(outdir, exist_ok=True)
    idx = open(os.path.join(outdir, "index.tsv"), "w")
    idx.write("file\tprog_off\tversion\tdevice\tsimd\tisa_bytes\tkernel\n")
    progs = 0
    for m in re.finditer(re.escape(struct.pack("<I", MAGIC)), data):
        p = parse_program(data, m.start())
        if not p:
            continue
        progs += 1
        for i, k in enumerate(p["kernels"]):
            safe = re.sub(r"[^A-Za-z0-9_]+", "_", k["name"])[:80] or f"k{i}"
            fn = f"{p['off']:07x}_{safe}.krn"
            open(os.path.join(outdir, fn), "wb").write(k["isa"])
            idx.write(f"{fn}\t{p['off']:#x}\t{p['version']}\t{p['device']}\t{k['simd']}\t{len(k['isa'])}\t{k['name']}\n")
    print(f"{progs} programs unpacked into {outdir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

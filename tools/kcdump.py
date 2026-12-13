#!/usr/bin/env python3
"""Dump kexts from a macOS kernel collection (MH_FILESET).

For each requested bundle id, writes into re/kexts/<id>/:
  symbols.txt   address + mangled name, sorted by address
  segments.json segment/section layout (vmaddr, size, KC file offset)
  <seg>.bin     raw segment bytes, so other tools can disassemble without lief
"""
import json, os, sys
import lief

lief.logging.disable()
KC = "/System/Library/KernelCollections/SystemKernelExtensions.kc"

def main(ids, outroot):
    kc = lief.MachO.parse(KC).at(0)
    raw = open(KC, "rb")
    for fs in kc.filesets:
        name = fs.fileset_name
        if name not in ids:
            continue
        out = os.path.join(outroot, name)
        os.makedirs(out, exist_ok=True)
        segs = []
        for seg in fs.segments:
            secs = [dict(name=s.name, addr=s.virtual_address, size=s.size, offset=s.offset)
                    for s in seg.sections]
            segs.append(dict(name=seg.name, vmaddr=seg.virtual_address, vmsize=seg.virtual_size,
                             fileoff=seg.file_offset, filesize=seg.file_size, sections=secs))
            if seg.name != "__LINKEDIT" and seg.file_size:
                raw.seek(seg.file_offset)
                open(os.path.join(out, seg.name.strip("_") + ".bin"), "wb").write(raw.read(seg.file_size))
        json.dump(segs, open(os.path.join(out, "segments.json"), "w"), indent=1)
        syms = sorted((s.value, s.name) for s in fs.symbols if s.value)
        with open(os.path.join(out, "symbols.txt"), "w") as f:
            for v, n in syms:
                f.write(f"{v:016x} {n}\n")
        print(f"{name}: {len(syms)} symbols, segments {[s['name'] for s in segs]}")

if __name__ == "__main__":
    main(set(sys.argv[2:]), sys.argv[1])
